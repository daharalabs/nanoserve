"""Reference paged attention must match a dense causal attention over the same tensors.

The paged path writes this step's keys and values into scattered pool slots and gathers
each sequence's context back before the softmax. If it is correct, only the memory layout
differs from an ordinary dense attention, so every test here compares the two. The oracle
is in ``paged_helpers.py``.
"""

import dataclasses

import pytest
import torch
from paged_helpers import (
    HEAD_CASE_IDS,
    HEAD_CASES,
    MALFORMED,
    WINDOW_CASES,
    WINDOW_HEAD_CASES,
    WINDOW_HEAD_IDS,
    build_batch,
    dense_oracle,
    window_specs,
)

from nanoserve.attention import AttentionMetadata, paged_attention_reference
from nanoserve.config import default_dtype

MIXED_SPECS = [(0, 6), (9, 1), (7, 3), (1, 1)]
ATOL, RTOL = 1e-5, 1e-4

head_cases = pytest.mark.parametrize("hq, hkv, d", HEAD_CASES, ids=HEAD_CASE_IDS)


def run(batch, layer=0):
    return paged_attention_reference(
        batch.query, batch.key, batch.value, batch.kv, layer, batch.meta, batch.scale
    )


def check_against_oracle(specs, hq, hkv, d):
    batch = build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device="cpu")
    out = run(batch)
    assert out.dtype is torch.float32
    torch.testing.assert_close(out, dense_oracle(batch), atol=ATOL, rtol=RTOL)
    return batch


@head_cases
def test_prefill_matches_dense(hq, hkv, d):
    check_against_oracle([(0, 6)], hq, hkv, d)


@head_cases
def test_decode_matches_dense(hq, hkv, d):
    check_against_oracle([(5, 1)], hq, hkv, d)


@head_cases
def test_chunked_prefill_matches_dense(hq, hkv, d):
    # The query is shorter than the context and has several rows, so this exercises the
    # offset of the causal mask.
    check_against_oracle([(7, 3)], hq, hkv, d)


@head_cases
def test_mixed_prefill_and_decode_batch_matches_dense(hq, hkv, d):
    batch = check_against_oracle(MIXED_SPECS, hq, hkv, d)
    assert batch.meta.query_lens == [6, 1, 3, 1]


def test_gqa_uses_kv_head_count_not_head_dim():
    """Eight query heads share two KV heads of size four, so the group size is 4.

    The first version of the reference read the KV head count from ``key.shape[2]``,
    which is ``head_dim`` (4). It computed a group of 2, expanded the KV heads to 4, and
    failed with a matmul shape error against the 8 query heads.
    """
    check_against_oracle(MIXED_SPECS, hq=8, hkv=2, d=4)


def test_build_batch_scrambles_physical_blocks():
    """The helper must hand out blocks out of order, or paging would go untested.

    A sequence of three blocks must not sit in ascending, consecutive blocks, which is
    what an unshuffled free list produces. This is checked for seeds 0 (the default), 1
    and 2.
    """
    block_size = 4
    for seed in (0, 1, 2):
        batch = build_batch(
            [(0, 12)],
            hq=4,
            hkv=2,
            d=8,
            dtype=torch.float32,
            device="cpu",
            block_size=block_size,
            seed=seed,
        )
        blocks = (batch.meta.context_slots[0][::block_size] // block_size).tolist()
        assert len(blocks) == 3
        assert blocks != sorted(blocks), f"seed {seed}: blocks {blocks} are ascending"


def test_output_does_not_depend_on_block_layout():
    outputs = []
    for interleave in (True, False):
        batch = build_batch(
            MIXED_SPECS,
            hq=4,
            hkv=2,
            d=8,
            dtype=torch.float32,
            device="cpu",
            interleave=interleave,
        )
        outputs.append(run(batch))
    assert torch.equal(outputs[0], outputs[1])


def test_write_stores_new_kv_at_slot_mapping():
    batch = build_batch(MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    run(batch)

    keys, values = batch.kv.gather(0, batch.meta.slot_mapping)
    assert torch.equal(keys, batch.key)
    assert torch.equal(values, batch.value)

    owned = torch.zeros(batch.kv.num_slots, dtype=torch.bool)
    for slots in batch.meta.context_slots:
        owned[slots] = True
    assert not batch.kv.k_cache[0][~owned].any()
    assert not batch.kv.v_cache[0][~owned].any()


def test_output_dtype_follows_query_dtype():
    batch = build_batch(MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.bfloat16, device="cpu")
    out = run(batch)
    assert out.dtype is torch.bfloat16
    torch.testing.assert_close(out.float(), dense_oracle(batch), atol=3e-2, rtol=3e-2)


def test_float16_with_large_scores_stays_finite_and_matches_dense():
    """Scores in the millions overflow float16, so the softmax must not run in it.

    Queries and keys are scaled to a magnitude of 1000, which float16 can store. Their
    scores are far above the float16 maximum, so the output is finite only if the
    scores are computed and normalised in float32.
    """
    batch = build_batch(
        MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.float16, device="cpu", magnitude=1000.0
    )
    out = run(batch)
    assert out.dtype is torch.float16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), dense_oracle(batch), atol=1e-2, rtol=1e-2)


def test_attention_uses_the_requested_layer():
    """Attention on layer 1 must read and write layer 1 only.

    Layers 0 and 2 hold unrelated random K/V at the same slots. If the function used
    another layer's pool, the output would differ from the oracle or those layers
    would change.
    """
    batch = build_batch(
        MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu", num_layers=3, layer=1
    )
    kv = batch.kv
    all_slots = torch.cat(batch.meta.context_slots)
    gen = torch.Generator().manual_seed(123)
    for other in (0, 2):
        shape = (all_slots.shape[0], kv.num_kv_heads, kv.head_dim)
        kv.write(
            other,
            all_slots,
            torch.randn(shape, generator=gen),
            torch.randn(shape, generator=gen),
        )
    before = {other: (kv.k_cache[other].clone(), kv.v_cache[other].clone()) for other in (0, 2)}

    out = run(batch, layer=1)

    torch.testing.assert_close(out, dense_oracle(batch), atol=ATOL, rtol=RTOL)
    for other, (k_before, v_before) in before.items():
        assert torch.equal(kv.k_cache[other], k_before), f"layer {other} keys changed"
        assert torch.equal(kv.v_cache[other], v_before), f"layer {other} values changed"
    keys, values = kv.gather(1, batch.meta.slot_mapping)
    assert torch.equal(keys, batch.key)
    assert torch.equal(values, batch.value)


def test_attention_metadata_num_seqs():
    slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    meta = AttentionMetadata(
        slot_mapping=slots[:2], query_lens=[1, 1], context_slots=[slots, slots]
    )
    assert meta.num_seqs == 2


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_rejects_malformed_batches(case):
    build_kwargs, message = MALFORMED[case]
    batch = build_batch([(5, 1), (0, 4)], hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    k_before = batch.kv.k_cache[0].clone()
    v_before = batch.kv.v_cache[0].clone()

    call = {
        "query": batch.query,
        "key": batch.key,
        "value": batch.value,
        "kv_cache": batch.kv,
        "layer": 0,
        "meta": batch.meta,
        "scale": batch.scale,
    }
    call.update(build_kwargs(batch))
    with pytest.raises(ValueError, match=message):
        paged_attention_reference(**call)

    # A rejected call must leave the pool exactly as it was, context rows included.
    assert torch.equal(batch.kv.k_cache[0], k_before)
    assert torch.equal(batch.kv.v_cache[0], v_before)


@pytest.mark.mps
def test_mps_rejects_cpu_context_slots_without_writing():
    batch = build_batch([(5, 1), (0, 4)], hq=4, hkv=2, d=8, dtype=torch.float32, device="mps")
    k_before = batch.kv.k_cache[0].clone()
    v_before = batch.kv.v_cache[0].clone()
    cpu_slots = [slots.cpu() for slots in batch.meta.context_slots]
    meta = dataclasses.replace(batch.meta, context_slots=cpu_slots)

    with pytest.raises(ValueError, match="is on"):
        paged_attention_reference(batch.query, batch.key, batch.value, batch.kv, 0, meta, 1.0)

    assert torch.equal(batch.kv.k_cache[0], k_before)
    assert torch.equal(batch.kv.v_cache[0], v_before)


@pytest.mark.mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
@head_cases
def test_mps_mixed_batch_matches_dense(hq, hkv, d, dtype):
    if dtype is torch.bfloat16 and default_dtype("mps") is not torch.bfloat16:
        pytest.skip("this MPS build does not support bfloat16")
    batch = build_batch(MIXED_SPECS, hq=hq, hkv=hkv, d=d, dtype=dtype, device="mps")
    out = run(batch)
    assert out.device.type == "mps"
    assert out.dtype is dtype
    tolerance = (1e-4, 1e-4) if dtype is torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(
        out.float().cpu(), dense_oracle(batch), atol=tolerance[0], rtol=tolerance[1]
    )


# --- Sliding window -----------------------------------------------------------------------
#
# A query at absolute position p attends to the keys c with p - window < c <= p: its own key
# and the window - 1 before it (the rule transformers' Gemma 3 uses). Window 1 is the query
# alone, and a window at least as long as the context is ordinary causal attention.

# Tolerance against the oracle, set from a measurement (S05 R11). The maximum absolute
# difference over every case of the boundary test (4 windows x 9 specs x 3 head cases,
# float32) was 4.77e-07 on the CPU and 4.77e-07 on MPS, so the tolerance is the smallest
# one-digit number at least 10x larger, 5e-6, with no relative term. Window 1 is exact: the
# measured difference was 0 on both devices, so that test uses ``torch.equal``.
SW_CPU_ATOL = 5e-6
SW_MPS_ATOL = 5e-6

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("mps", marks=pytest.mark.mps, id="mps"),
]


def run_windowed(batch, sliding_window, layer=0):
    return paged_attention_reference(
        batch.query,
        batch.key,
        batch.value,
        batch.kv,
        layer,
        batch.meta,
        batch.scale,
        sliding_window=sliding_window,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hq, hkv, d", [(4, 2, 8), (16, 2, 8)], ids=["group2", "group8"])
def test_sliding_window_one_attends_only_to_itself(hq, hkv, d, device):
    specs = [(0, 12), (11, 1), (9, 7), (30, 1)]
    batch = build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device=device)
    out = run_windowed(batch, 1)
    assert out.device.type == device

    group = hq // hkv
    expected = torch.cat(
        [
            v[-q_len:].repeat_interleave(group, dim=1)
            for v, q_len in zip(batch.v_full, batch.meta.query_lens)
        ]
    )
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hq, hkv, d", WINDOW_HEAD_CASES, ids=WINDOW_HEAD_IDS)
@pytest.mark.parametrize("window, name", WINDOW_CASES, ids=[f"w{w}-{n}" for w, n in WINDOW_CASES])
def test_sliding_window_boundary_matches_dense_oracle(window, name, hq, hkv, d, device):
    specs = window_specs(window)[name]
    batch = build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device=device)
    out = run_windowed(batch, window)
    assert out.device.type == device
    assert out.dtype is torch.float32
    atol = SW_CPU_ATOL if device == "cpu" else SW_MPS_ATOL
    torch.testing.assert_close(
        out.cpu(), dense_oracle(batch, sliding_window=window), atol=atol, rtol=0
    )


@pytest.mark.parametrize("hq, hkv, d", WINDOW_HEAD_CASES, ids=WINDOW_HEAD_IDS)
@pytest.mark.parametrize(
    "specs",
    [[(0, 12), (11, 1), (9, 7), (30, 1)], [(0, 12)]],
    ids=["mixed_batch", "prefill_window_is_s_len"],
)
def test_sliding_window_at_least_context_equals_full_attention(specs, hq, hkv, d):
    # The longest context is s_len for the last query, so the first window is exactly
    # s_len (12 for the lone prefill: the last query's window just reaches key 0).
    longest = max(ctx + q for ctx, q in specs)
    full = run(build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device="cpu"))
    for window in (longest, longest + 1, 4 * longest):
        batch = build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device="cpu")
        assert torch.equal(run_windowed(batch, window), full), f"window {window}"


@pytest.mark.parametrize(
    "bad", [0, -1, True, 2.0, "3"], ids=["zero", "negative", "bool", "float", "str"]
)
def test_sliding_window_rejects_bad_values_before_writing(bad):
    batch = build_batch([(5, 1), (0, 4)], hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    k_before = batch.kv.k_cache[0].clone()
    v_before = batch.kv.v_cache[0].clone()

    with pytest.raises(ValueError, match="sliding_window"):
        run_windowed(batch, bad)

    assert torch.equal(batch.kv.k_cache[0], k_before)
    assert torch.equal(batch.kv.v_cache[0], v_before)


@pytest.mark.parametrize("device", DEVICES)
def test_from_context_slots_takes_the_last_entries(device):
    # Contexts of 6, 9 and 2 slots, every value distinct, with 1, 4 and 2 new tokens.
    contexts = [
        [10, 11, 12, 13, 14, 15],
        [20, 21, 22, 23, 24, 25, 26, 27, 28],
        [30, 31],
    ]
    context_slots = [torch.tensor(c, dtype=torch.int64, device=device) for c in contexts]

    meta = AttentionMetadata.from_context_slots(context_slots, [1, 4, 2])

    expected = [15, 25, 26, 27, 28, 30, 31]
    assert meta.slot_mapping.tolist() == expected
    assert meta.slot_mapping.dtype is torch.int64
    assert meta.slot_mapping.device.type == device
    assert meta.query_lens == [1, 4, 2]
    assert all(a is b for a, b in zip(meta.context_slots, context_slots))

    # The independent derivation: build_batch takes the new slots from the block tables.
    batch = build_batch(
        [(5, 1), (5, 4), (0, 2)], hq=4, hkv=2, d=8, dtype=torch.float32, device=device
    )
    assert [s.shape[0] for s in batch.meta.context_slots] == [6, 9, 2]
    rebuilt = AttentionMetadata.from_context_slots(batch.meta.context_slots, [1, 4, 2])
    assert torch.equal(rebuilt.slot_mapping, batch.meta.slot_mapping)


def _slots(*values):
    return torch.tensor(values, dtype=torch.int64)


FROM_SLOTS_MALFORMED = {
    "empty-batch": ([], [], "empty"),
    "more-query-lens-than-contexts": ([_slots(1, 2)], [1, 1], "context_slots"),
    "more-contexts-than-query-lens": ([_slots(1, 2), _slots(3)], [1], "context_slots"),
    "zero-query-len": ([_slots(1, 2), _slots(3, 4)], [0, 1], "at least 1"),
    "negative-query-len": ([_slots(1, 2)], [-1], "at least 1"),
    "query-len-exceeds-context": ([_slots(1, 2), _slots(3, 4)], [1, 3], "exceeds"),
    "int32-slots": ([torch.tensor([1, 2], dtype=torch.int32)], [1], "int64"),
    "float-slots": ([torch.tensor([1.0, 2.0])], [1], "int64"),
    "2-d-slots": ([_slots(1, 2)[:, None]], [1], "1-D"),
    "0-d-slots": ([torch.tensor(1, dtype=torch.int64)], [1], "1-D"),
    "bool-query-len": ([_slots(1, 2)], [True], "integer"),
    "float-query-len": ([_slots(1, 2)], [1.0], "integer"),
    "slots-on-different-devices": ([_slots(1, 2), _slots(3, 4).to("meta")], [1, 1], "device"),
}


@pytest.mark.parametrize("case", FROM_SLOTS_MALFORMED, ids=list(FROM_SLOTS_MALFORMED))
def test_from_context_slots_rejects(case):
    context_slots, query_lens, message = FROM_SLOTS_MALFORMED[case]
    with pytest.raises(ValueError, match=message):
        AttentionMetadata.from_context_slots(context_slots, query_lens)
