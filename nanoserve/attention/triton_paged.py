"""Paged decode attention as one Triton kernel.

The reference path gathers each sequence's context into a fresh tensor before the
softmax. This kernel reads the KV pool where it lies: for a decode step (one new token per
sequence) it walks the sequence's block table and runs an online softmax over the blocks,
so nothing is gathered.

The kernel this one replaces, in the first version of the engine, had two faults. It looped
over the tokens of a block one scalar at a time, so each K and V row was a separate small
load. And it read the number of KV heads from ``key.shape[2]``, which is ``head_dim``; the
reference has always read ``key.shape[1]``. This one loads a whole block of K and of V
with one masked load each (D1), and takes both head counts from axis 1.

**Layout.** The grid is ``(num_seqs, num_kv_heads)``. A program owns one KV head of one
sequence and the ``group = num_query_heads // num_kv_heads`` query heads that share it,
``kvh * group + g``: the same pairing as the reference's ``repeat_interleave``. It loads
the query tile once, then for each logical block the window can reach it loads the K tile
and the V tile ``(block_size, head_dim)``, scores all ``group`` heads against the block at
once, and folds the block into a running maximum, a running sum and an accumulator, all in
float32. ``group``, ``head_dim`` and ``block_size`` are padded up to powers of two (Triton's
``arange`` needs them), and the padded lanes are masked in the loads and in the scores, so
none of them reads outside its block or its head.

**Sliding window (D2).** A decode query sits at ``p = seq_len - 1`` and sees the keys ``c``
with ``p - w < c <= p``, so the window starts at ``max(0, seq_len - w)`` and the loop starts
at the block that holds that key. With no window the kernel is given a window as long as a
block table can describe, which starts at 0 for every valid ``seq_len``.

**Dispatch.** Only a step in which every sequence contributes one token runs the kernel. A
step with any prefill row runs ``paged_attention_reference``; that is the one designed
fallback. A decode call that cannot run the kernel raises, as it has no silent fallback.

Triton is imported inside the first launch (``_load_kernel``), never at import time, so
``import nanoserve`` works without it and without a GPU.
"""

from __future__ import annotations

import functools

import torch

from nanoserve.attention.paged_attention import (
    AttentionMetadata,
    _validate,
    paged_attention_reference,
)
from nanoserve.kv.cache import KVCache

# Warps per program. Fixed, with no autotuning (D1).
_NUM_WARPS = 4

# Triton 3.9.0 (seen on a Tesla T4, capability (7, 5), with torch 2.15.0+cu132) warns that its
# default for fused multiply-add changes from enabled to disabled in Triton 3.10 unless
# TRITON_DEFAULT_FP_FUSION is set. ``enable_fp_fusion`` is a compile option of the CUDA backend
# (``CUDAOptions``) that a launch accepts like ``num_warps``. The kernel passes it, so the
# numbers do not depend on the Triton version's default.


def _pad_to_power_of_two(n: int) -> int:
    """The smallest power of two that is at least ``n`` (``n >= 1``)."""
    return 1 << (n - 1).bit_length()


@functools.cache
def _load_kernel():
    """Import Triton and define the jitted kernel, once.

    The kernel is defined here and not at module level so that importing this module does
    not import Triton. Triton looks names up in the module globals of the function it
    compiles, not in the enclosing scope, so ``tl`` is put there.
    """
    import triton
    import triton.language as tl

    globals()["tl"] = tl

    @triton.jit
    def _paged_decode_kernel(
        q_ptr,  # (num_seqs, num_query_heads, head_dim), any strides
        k_pool_ptr,  # (num_slots, num_kv_heads, head_dim), last axis contiguous
        v_pool_ptr,  # same shape and strides as the K pool
        out_ptr,  # (num_seqs, num_query_heads, head_dim), last axis contiguous
        block_tables_ptr,  # (num_seqs, max_blocks) int32 physical block ids
        seq_lens_ptr,  # (num_seqs,) int32
        scale,
        window,  # keys visible to the query: p - window < c <= p
        stride_qn,
        stride_qh,
        stride_qd,
        stride_ps,  # pool stride over slots
        stride_ph,  # pool stride over KV heads
        stride_on,
        stride_oh,
        stride_bt,  # block_tables row stride
        GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        G_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BS_PAD: tl.constexpr,
    ):
        seq = tl.program_id(0)
        kvh = tl.program_id(1)
        seq_len = tl.load(seq_lens_ptr + seq)

        g = tl.arange(0, G_PAD)
        d = tl.arange(0, D_PAD)
        t = tl.arange(0, BS_PAD)
        g_ok = g < GROUP
        d_ok = d < HEAD_DIM
        qh = kvh * GROUP + g  # the query heads that share this KV head

        # The query tile, [G_PAD, D_PAD]; padded rows and columns load 0.
        q_off = (
            seq.to(tl.int64) * stride_qn
            + qh[:, None].to(tl.int64) * stride_qh
            + d[None, :] * stride_qd
        )
        q = tl.load(q_ptr + q_off, mask=g_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)

        # First live key of the window. It lies in block first_block, and seq_len - 1 is
        # live, so every block of the loop holds at least one live key.
        start = tl.maximum(seq_len - window, 0)
        first_block = start // BLOCK_SIZE
        num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)

        m = tl.full([G_PAD], float("-inf"), tl.float32)  # running max
        l = tl.zeros([G_PAD], dtype=tl.float32)  # running sum of exp
        acc = tl.zeros([G_PAD, D_PAD], dtype=tl.float32)

        for b in range(first_block, num_blocks):
            phys = tl.load(block_tables_ptr + seq.to(tl.int64) * stride_bt + b).to(tl.int64)
            pos = b * BLOCK_SIZE + t
            # t < BLOCK_SIZE drops the padded lanes, whose pos belongs to the next block.
            live = (t < BLOCK_SIZE) & (pos < seq_len) & (pos >= start)

            slot = phys * BLOCK_SIZE + t
            kv_off = slot[:, None] * stride_ps + kvh.to(tl.int64) * stride_ph + d[None, :]
            kv_mask = live[:, None] & d_ok[None, :]
            k = tl.load(k_pool_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)
            v = tl.load(v_pool_ptr + kv_off, mask=kv_mask, other=0.0).to(tl.float32)

            s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale  # [G_PAD, BS_PAD]
            s = tl.where(live[None, :], s, float("-inf"))

            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
            m = m_new

        o = acc / l[:, None]
        o_off = seq.to(tl.int64) * stride_on + qh[:, None].to(tl.int64) * stride_oh + d[None, :]
        tl.store(
            out_ptr + o_off,
            o.to(out_ptr.dtype.element_ty),
            mask=g_ok[:, None] & d_ok[None, :],
        )

    return _paged_decode_kernel


def _launch(
    query: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    out: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    block_size: int,
    sliding_window: int | None,
):
    """Launch the decode kernel and return Triton's compiled-kernel handle.

    ``out`` is written in place. The pools are the ``KVCache`` tensors, contiguous, so only
    the slot and head strides are passed; ``out`` is contiguous. ``query`` may have any
    strides. The window is clamped to what a block table row can describe: a longer one
    sees the same keys, and it keeps the value inside int32 whatever the caller passed.
    """
    kernel = _load_kernel()
    num_seqs, num_query_heads, head_dim = query.shape
    num_kv_heads = k_pool.shape[1]
    group = num_query_heads // num_kv_heads
    max_context = block_tables.shape[1] * block_size
    window = max_context if sliding_window is None else min(sliding_window, max_context)
    return kernel[(num_seqs, num_kv_heads)](
        query,
        k_pool,
        v_pool,
        out,
        block_tables,
        seq_lens,
        scale,
        window,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        out.stride(0),
        out.stride(1),
        block_tables.stride(0),
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        G_PAD=_pad_to_power_of_two(group),
        D_PAD=_pad_to_power_of_two(head_dim),
        BS_PAD=_pad_to_power_of_two(block_size),
        num_warps=_NUM_WARPS,
        enable_fp_fusion=True,
    )


def _check_launch_tables(
    block_tables: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    num_seqs: int,
    pool_device: torch.device,
) -> None:
    """Raise ``ValueError`` naming the argument if a launch input is missing or malformed.

    Only metadata is read, so no device sync; the values are not checked.
    """
    if block_tables is None:
        raise ValueError("block_tables is required for a decode step, and is None")
    if seq_lens is None:
        raise ValueError("seq_lens is required for a decode step, and is None")
    if block_tables.dtype is not torch.int32:
        raise ValueError(f"block_tables must be int32, got {block_tables.dtype}")
    if block_tables.ndim != 2:
        raise ValueError(
            f"block_tables must be 2-D (num_seqs, max_blocks), got shape "
            f"{tuple(block_tables.shape)}"
        )
    if block_tables.shape[0] != num_seqs:
        raise ValueError(
            f"block_tables has {block_tables.shape[0]} rows but the batch has {num_seqs} sequences"
        )
    if block_tables.shape[1] < 1:
        raise ValueError("block_tables must have at least 1 column, got 0")
    if not block_tables.is_contiguous():
        raise ValueError("block_tables must be contiguous")
    if block_tables.device != pool_device:
        raise ValueError(
            f"block_tables is on {block_tables.device}, but the pool is on {pool_device}"
        )
    if seq_lens.dtype is not torch.int32:
        raise ValueError(f"seq_lens must be int32, got {seq_lens.dtype}")
    if seq_lens.ndim != 1:
        raise ValueError(f"seq_lens must be 1-D, got shape {tuple(seq_lens.shape)}")
    if seq_lens.shape[0] != num_seqs:
        raise ValueError(
            f"seq_lens has {seq_lens.shape[0]} entries but the batch has {num_seqs} sequences"
        )
    if not seq_lens.is_contiguous():
        raise ValueError("seq_lens must be contiguous")
    if seq_lens.device != pool_device:
        raise ValueError(f"seq_lens is on {seq_lens.device}, but the pool is on {pool_device}")


def paged_attention_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: KVCache,
    layer: int,
    meta: AttentionMetadata,
    scale: float,
    *,
    sliding_window: int | None = None,
    block_tables: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged causal attention for one decoder layer, with a Triton kernel for decode.

    Same arguments, shapes and result dtype as ``paged_attention_reference``, plus the
    kernel's two inputs:

    - ``block_tables``: ``(num_seqs, max_blocks)`` int32, contiguous, on the pool's device.
      Row ``i`` holds the physical block ids of sequence ``i`` in order; unused entries may
      be anything valid as an index, such as 0.
    - ``seq_lens``: ``(num_seqs,)`` int32, contiguous, on the pool's device. The context
      length of each sequence, including the token written this step.

    A step in which any sequence contributes more than one token returns
    ``paged_attention_reference(...)``: the one designed fallback, and the tables are not
    read. Otherwise this writes the new keys and values to the pool and runs the kernel.
    ``query`` may be non-contiguous. The pool tensors are contiguous by construction. The
    output is in ``query``'s dtype. BF16 goes through the kernel but is not tested on the T4.

    Raises:
        ValueError: for everything ``paged_attention_reference`` rejects, with the same
            message; for a decode step whose ``block_tables`` or ``seq_lens`` is missing
            or malformed (the message names the argument); and for a decode step whose pool
            is not on CUDA ("needs CUDA tensors"). All checks read tensor metadata only and
            run before the pool is written. The values inside ``block_tables`` and
            ``seq_lens`` are not checked, because that would sync the device on every layer:
            a wrong block id reads another block, and a ``seq_lens`` entry past its row of
            ``block_tables`` reads outside the table.
    """
    _validate(query, key, value, kv_cache, layer, meta, sliding_window)
    if any(q_len > 1 for q_len in meta.query_lens):
        return paged_attention_reference(
            query, key, value, kv_cache, layer, meta, scale, sliding_window=sliding_window
        )

    k_pool = kv_cache.k_cache[layer]
    _check_launch_tables(block_tables, seq_lens, meta.num_seqs, k_pool.device)
    if k_pool.device.type != "cuda":
        raise ValueError(
            f"paged_attention_triton needs CUDA tensors for a decode step, but the pool "
            f"is on {k_pool.device.type}"
        )

    kv_cache.write(layer, meta.slot_mapping, key, value)
    out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    _launch(
        query,
        k_pool,
        kv_cache.v_cache[layer],
        out,
        block_tables,
        seq_lens,
        scale,
        kv_cache.block_size,
        sliding_window,
    )
    return out
