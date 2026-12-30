"""Shared fixtures for the paged-attention tests: a batch builder and a dense oracle.

``build_batch`` lays sequences out in a real KV pool through real block tables, so the
physical blocks are scattered. ``dense_oracle`` computes the same attention from plain
per-sequence tensors, without touching the pool or the block tables.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nanoserve.attention import AttentionMetadata
from nanoserve.kv import BlockAllocator, BlockTable, KVCache

# (num_query_heads, num_kv_heads, head_dim). Every case has head_dim != num_kv_heads, so
# a reference that reads the head count from the wrong axis cannot pass by coincidence.
# The (4, 4, 8) case has group size 1, where reading the wrong axis goes unnoticed.
HEAD_CASES = [(4, 4, 8), (4, 2, 8), (16, 8, 16), (8, 1, 4), (16, 2, 8)]

# Group sizes 2 and 8 are the ones that expose a wrong head count (Qwen3 uses 2 for its
# 16/8 heads). This fails at import time if an edit to HEAD_CASES drops either of them.
assert {hq // hkv for hq, hkv, _ in HEAD_CASES} >= {2, 8}

HEAD_CASE_IDS = [f"hq{hq}-hkv{hkv}-d{d}-g{hq // hkv}" for hq, hkv, d in HEAD_CASES]


@dataclass
class Batch:
    """One step of work: the pool, the metadata, and this step's tensors.

    ``query``, ``key`` and ``value`` hold only this step's new tokens, on ``device`` in
    ``dtype``. ``q_full``, ``k_full`` and ``v_full`` hold each sequence's whole
    context plus new tokens, on the CPU in float32, rounded through ``dtype`` so the
    oracle sees the same values as the pool.
    """

    kv: KVCache
    meta: AttentionMetadata
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    scale: float
    q_full: list[torch.Tensor]
    k_full: list[torch.Tensor]
    v_full: list[torch.Tensor]


def build_batch(
    specs: list[tuple[int, int]],
    *,
    hq: int,
    hkv: int,
    d: int,
    dtype: torch.dtype,
    device: str,
    block_size: int = 4,
    interleave: bool = True,
    seed: int = 0,
    num_layers: int = 1,
    layer: int = 0,
    magnitude: float = 1.0,
) -> Batch:
    """Build a pool and metadata for sequences given as ``(ctx_len, q_len)`` pairs.

    ``ctx_len`` tokens are already in the pool, and ``q_len`` tokens are new this
    step. With ``interleave`` the tables grow one block at a time in round-robin
    order, so physical blocks of different sequences alternate. Without it, each
    sequence takes all of its blocks in turn. Before any table grows, every block is
    allocated and then freed in an order drawn from a generator seeded with
    ``seed + 1``, so the free list is a random permutation of the pool. A single
    sequence therefore gets its blocks in a scrambled order, and four extra blocks
    stay unused.

    The pool has ``num_layers`` layers. The context rows are written to ``layer`` and
    the other layers stay zero, so a test can fill them itself. ``magnitude`` scales
    the queries and keys, which makes the attention scores large.
    """
    gen = torch.Generator().manual_seed(seed)

    def rounded(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(dtype).float()

    totals = [ctx + q for ctx, q in specs]
    q_full = [rounded(total, hq, d, scale=magnitude) for total in totals]
    k_full = [rounded(total, hkv, d, scale=magnitude) for total in totals]
    v_full = [rounded(total, hkv, d) for total in totals]

    extra_blocks = 4  # never needed by any sequence, so some slots stay untouched
    num_blocks = sum(-(-total // block_size) for total in totals) + extra_blocks
    kv = KVCache(num_layers, num_blocks, block_size, hkv, d, dtype, device)
    allocator = BlockAllocator(num_blocks)

    # The allocator hands out blocks in the order they were freed. Allocate all of them
    # and free them in a seeded random order. A separate generator keeps the random
    # q/k/v data independent of this order.
    order = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(seed + 1))
    blocks = [allocator.allocate() for _ in range(num_blocks)]
    for index in order.tolist():
        allocator.free(blocks[index])

    tables = [BlockTable(allocator, block_size) for _ in specs]
    if interleave:
        grown = [0] * len(specs)
        while grown != totals:
            for i, total in enumerate(totals):
                step = min(block_size, total - grown[i])
                if step:
                    tables[i].allocate_for(step)
                    grown[i] += step
    else:
        for table, total in zip(tables, totals):
            table.allocate_for(total)

    def on_device(slots: list[int]) -> torch.Tensor:
        return torch.tensor(slots, dtype=torch.int64, device=device)

    for table, (ctx, _), k, v in zip(tables, specs, k_full, v_full):
        if ctx:
            kv.write(
                layer,
                on_device(table.slots_for_range(0, ctx)),
                k[:ctx].to(device=device, dtype=dtype),
                v[:ctx].to(device=device, dtype=dtype),
            )

    context_slots = [
        on_device(table.slots_for_range(0, total)) for table, total in zip(tables, totals)
    ]
    new_slots = [slots[ctx:] for slots, (ctx, _) in zip(context_slots, specs)]
    meta = AttentionMetadata(
        slot_mapping=torch.cat(new_slots),
        query_lens=[q for _, q in specs],
        context_slots=context_slots,
    )

    def new_rows(full: list[torch.Tensor]) -> torch.Tensor:
        rows = [t[ctx:] for t, (ctx, _) in zip(full, specs)]
        return torch.cat(rows).to(device=device, dtype=dtype)

    return Batch(
        kv=kv,
        meta=meta,
        query=new_rows(q_full),
        key=new_rows(k_full),
        value=new_rows(v_full),
        scale=d**-0.5,
        q_full=q_full,
        k_full=k_full,
        v_full=v_full,
    )


def dense_oracle(batch: Batch, sliding_window: int | None = None) -> torch.Tensor:
    """Dense causal attention for the batch, independent of paging.

    Each sequence runs through ``scaled_dot_product_attention`` on the CPU in float32
    over its whole context plus new tokens, and only the last ``q_len`` rows are kept.
    Returns a float32 CPU tensor of shape ``(num_tokens, hq, d)``.

    With ``sliding_window`` set, the query at position ``p`` attends only to the keys
    ``max(0, p - window + 1)`` through ``p`` (its own key and the ``window - 1`` before
    it). This is written as one softmax per query row over an explicit slice of the keys,
    with the grouped KV heads expanded by ``repeat_interleave``, not as a mask, so it
    shares no formulation with the code under test.
    """
    outputs = []
    for q, k, v, q_len in zip(batch.q_full, batch.k_full, batch.v_full, batch.meta.query_lens):
        if sliding_window is None:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k.transpose(0, 1),
                v.transpose(0, 1),
                is_causal=True,
                scale=batch.scale,
                enable_gqa=True,
            )
            outputs.append(out.transpose(0, 1)[-q_len:])
            continue
        total = q.shape[0]
        group = q.shape[1] // k.shape[1]
        rows = []
        for pos in range(total - q_len, total):
            lo = max(0, pos - sliding_window + 1)
            k_win = k[lo : pos + 1].repeat_interleave(group, dim=1)  # (n, hq, d)
            v_win = v[lo : pos + 1].repeat_interleave(group, dim=1)
            row = F.scaled_dot_product_attention(
                q[pos].unsqueeze(1),  # (hq, 1, d)
                k_win.transpose(0, 1),  # (hq, n, d)
                v_win.transpose(0, 1),
                scale=batch.scale,
            )
            rows.append(row.squeeze(1))  # (hq, d)
        outputs.append(torch.stack(rows))
    return torch.cat(outputs)


def replace_meta(batch, **changes):
    return {"meta": dataclasses.replace(batch.meta, **changes)}


# Each case maps a valid batch (specs [(5, 1), (0, 4)], so the pool holds context rows) to
# the keyword arguments of one bad call, plus a fragment of the expected message.
MALFORMED = {
    "query-not-3d": (lambda b: {"query": b.query[0]}, "3-D"),
    "key-not-3d": (lambda b: {"key": b.key[0], "value": b.value[0]}, "3-D"),
    "value-not-3d": (lambda b: {"value": b.value[0]}, "3-D"),
    "key-value-shape-differ": (lambda b: {"value": b.value[:, :1]}, "same shape"),
    "query-key-token-count-differ": (
        lambda b: {"key": b.key[:-1], "value": b.value[:-1]},
        "tokens",
    ),
    "query-key-head-dim-differ": (lambda b: {"query": b.query[..., :4]}, "head_dim"),
    "zero-key-heads": (
        lambda b: {"key": b.key[:, :0], "value": b.value[:, :0]},
        "at least 1 head",
    ),
    "zero-query-heads": (lambda b: {"query": b.query[:, :0]}, "at least 1 head"),
    "query-not-floating-point": (lambda b: {"query": b.query.long()}, "floating-point"),
    "query-on-another-device": (lambda b: {"query": b.query.to("meta")}, "query is on"),
    "query-len-not-an-integer": (
        lambda b: replace_meta(b, query_lens=[1.0, 4.0]),
        "integer",
    ),
    "context-slots-int32": (
        lambda b: replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1].int()]
        ),
        "int64",
    ),
    "context-slots-float": (
        lambda b: replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1].float()]
        ),
        "int64",
    ),
    "context-slots-on-another-device": (
        lambda b: replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1].to("meta")]
        ),
        "context_slots.1. is on",
    ),
    "query-heads-not-multiple-of-kv-heads": (lambda b: {"query": b.query[:, :3]}, "multiple"),
    "cache-kv-head-count-differs": (
        lambda b: {"key": b.key[:, :1], "value": b.value[:, :1]},
        "num_kv_heads",
    ),
    "cache-head-dim-differs": (
        lambda b: {
            "query": b.query[..., :4],
            "key": b.key[..., :4],
            "value": b.value[..., :4],
        },
        "head_dim",
    ),
    "key-dtype-differs-from-cache": (lambda b: {"key": b.key.double()}, "dtype"),
    "value-dtype-differs-from-cache": (lambda b: {"value": b.value.double()}, "dtype"),
    "layer-out-of-range": (lambda b: {"layer": 1}, "layer"),
    "layer-negative": (lambda b: {"layer": -1}, "layer"),
    "empty-batch": (lambda b: replace_meta(b, query_lens=[], context_slots=[]), "empty"),
    "query-lens-and-context-slots-differ": (
        lambda b: replace_meta(b, context_slots=b.meta.context_slots[:1]),
        "context_slots",
    ),
    "query-lens-sum-differs-from-tokens": (
        lambda b: replace_meta(b, query_lens=[1, 3]),
        "sum",
    ),
    "slot-mapping-wrong-length": (
        lambda b: replace_meta(b, slot_mapping=b.meta.slot_mapping[:-1]),
        "slot_mapping",
    ),
    "zero-query-len": (lambda b: replace_meta(b, query_lens=[0, 5]), "at least 1"),
    "query-len-exceeds-context": (
        lambda b: replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1][-2:]]
        ),
        "exceeds",
    ),
    "context-slots-not-1d": (
        lambda b: replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1][:, None]]
        ),
        "1-D",
    ),
}


# One group size of each kind: 1 (plain MHA), 2 (Qwen3's), 8 (large). All have
# head_dim != num_kv_heads.
WINDOW_HEAD_CASES = [(4, 4, 8), (4, 2, 8), (16, 2, 8)]
WINDOW_HEAD_IDS = ["hq4-hkv4-d8-g1", "hq4-hkv2-d8-g2", "hq16-hkv2-d8-g8"]


def window_specs(window):
    """``(ctx_len, q_len)`` specs that cross a window of ``window`` keys.

    The last four specs have a total context of exactly ``window`` and ``window + 1``, for
    decode (``(window - 1, 1)`` and ``(window, 1)``) and for prefill (``(0, window)`` and
    ``(0, window + 1)``), so the off-by-one in both directions is covered.
    """
    return {
        "prefill-12": [(0, 12)],
        "decode-at-11": [(11, 1)],
        "decode-at-30": [(30, 1)],
        "chunk-9-7": [(9, 7)],
        "mixed-three": [(0, 10), (13, 1), (6, 5)],
        "decode-total-w": [(window - 1, 1)],
        "decode-total-w+1": [(window, 1)],
        "prefill-total-w": [(0, window)],
        "prefill-total-w+1": [(0, window + 1)],
    }


WINDOW_CASES = [(w, name) for w in (2, 3, 5, 8) for name in window_specs(w)]


def block_tables_for(batch: Batch, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's inputs for a batch: ``(block_tables, seq_lens)``, both int32.

    Row ``i`` of ``block_tables`` holds the physical block ids of sequence ``i`` in order,
    ``slots[::block_size] // block_size`` of its context slots, padded with 0 to the longest
    row. ``seq_lens[i]`` is the context length including this step's token. Both are on the
    device of the batch's query.
    """
    rows = [(slots[::block_size] // block_size).tolist() for slots in batch.meta.context_slots]
    width = max(len(row) for row in rows)
    padded = [row + [0] * (width - len(row)) for row in rows]
    seq_lens = [slots.shape[0] for slots in batch.meta.context_slots]
    device = batch.query.device
    return (
        torch.tensor(padded, dtype=torch.int32, device=device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
    )
