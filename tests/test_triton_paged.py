"""The Triton paged-decode kernel must match the reference, and refuse what it cannot run.

The CPU tests cover dispatch and argument checks, which run before any kernel. The ``cuda``
tests run the kernel on a GPU and compare its output with ``paged_attention_reference`` on a
twin batch. They need Triton, so they run on the Kaggle T4 (``make kaggle-cuda``). The bfloat16
cases skip on the T4 (no native bfloat16) and run on the A100 (S11), where they only record
``measure_*_bfloat16``; their tolerances are pinned by R11 from the A100 measurement.
"""

import pytest
import torch
from paged_helpers import (
    HEAD_CASES,
    MALFORMED,
    WINDOW_CASES,
    block_tables_for,
    build_batch,
    window_specs,
)
from scheduler_helpers import make_scheduler

from nanoserve.attention import paged_attention_reference, paged_attention_triton, triton_paged
from nanoserve.config import SamplingParams
from nanoserve.engine.model_runner import ModelRunner
from nanoserve.kv import KVCache
from nanoserve.model import build_model
from nanoserve.scheduler import Sequence
from tests.engine_helpers import write_tiny_engine_checkpoint
from tests.t4_helpers import skip_unless_native_bf16
from tests.tiny_model import TINY_GEMMA_DIMS, random_token_ids

# Measured on a Kaggle Tesla T4 (capability (7, 5), driver 580.178.04, torch 2.15.0+cu132,
# Triton 3.9.0): the largest |kernel - reference| over 98 cases per dtype was 4.8828125e-4 in
# float16 (75 of the 98 were exactly 0.0) and 1.430511474609375e-6 in float32. Each tolerance is the smallest one-digit number at least 10 times that maximum
# (S04 R11).
KERNEL_TOL = {torch.float16: 5e-3, torch.float32: 2e-5}

# Measured on the same Kaggle Tesla T4 (capability (7, 5), driver 580.178.04, torch 2.15.0+cu132,
# Triton 3.9.0): the largest |triton - reference| over the logits of all 9 steps (one prefill, 8
# teacher-forced decode steps) was 3.90625e-3 in float16 and 4.291534423828125e-6 in float32, over
# 2 cases per dtype (the tiny Qwen3 and the tiny Gemma 3). Each tolerance is the smallest one-digit
# number at least 10 times that maximum (S04 R11).
MODEL_TOL = {torch.float16: 4e-2, torch.float32: 5e-5}

# bfloat16 (S11 D7): the Kaggle T4 has no native bfloat16, so these cases skip there (the gate asks
# torch.cuda.is_bf16_supported(including_emulation=False)); the first run was the A100's.
# Measured on 2027-01-02 on Modal, NVIDIA A100-SXM4-40GB (40960 MiB, capability (8, 0), driver
# 620.70.10, torch 2.15.0+cu132 (CUDA 13.2), Triton 3.9.0), from the per-test records of
# artifacts/modal/results/preflight-69094d051f-20270102T083952Z/junit-tests-cuda.xml (its
# preflight.json keeps one value per name, not the maximum): the largest |kernel - reference| over
# the 97 bfloat16 kernel cases was 2.44140625e-4 (measure_kernel_bfloat16; 90 of the 97 were
# exactly 0.0, the largest is the Qwen3 head shape hq16-hkv8-d128, block size 5), so the tolerance
# is the smallest one-digit number at least 10 times that maximum (S04 R11): 10 * 2.44140625e-4 =
# 2.44e-3 gives 3e-3. The largest |triton - reference| over the logits of the tiny Qwen3 and the
# tiny Gemma 3 was exactly 0.0 for both (measure_model_bfloat16), so by R11 that comparison is
# torch.equal (assert_within with tolerance 0) and one differing element fails. The same run
# measured float16 at 9.765625e-4 (kernel) and 3.90625e-3 (model), inside the T4 bounds above.
KERNEL_TOL_BF16 = {torch.bfloat16: 3e-3}
MODEL_TOL_BF16 = {torch.bfloat16: 0}
KERNEL_TOLS = KERNEL_TOL | KERNEL_TOL_BF16
MODEL_TOLS = MODEL_TOL | MODEL_TOL_BF16


def assert_within(difference, exact, tolerance):
    """R11: a tolerance of 0 (a measured 0) is ``torch.equal``, passed in as ``exact``; any other
    tolerance bounds the maximum absolute ``difference``."""
    if tolerance == 0:
        assert exact, f"max abs diff {difference}"
    else:
        assert difference <= tolerance


DTYPES = [torch.float16, torch.float32, torch.bfloat16]
DTYPE_IDS = ["float16", "float32", "bfloat16"]

# The head shapes of Qwen3-0.6B (16 query heads, 8 KV heads, head_dim 128) and Gemma 3 1B (4, 1,
# 256) from their configs, and a shape whose group (3) and head_dim (24) are not powers of two.
REAL_MODEL_CASES = [(16, 8, 128), (4, 1, 256)]
KERNEL_HEAD_CASES = HEAD_CASES + REAL_MODEL_CASES + [(6, 2, 24)]
KERNEL_HEAD_IDS = [f"hq{hq}-hkv{hkv}-d{d}-g{hq // hkv}" for hq, hkv, d in KERNEL_HEAD_CASES]
BLOCK_SIZES = [4, 5, 12, 16]

MIXED_SPECS = [(0, 6), (9, 1), (7, 3), (1, 1)]
DECODE_SPECS = [(5, 1), (9, 1)]  # contexts of 6 and 10 tokens


@pytest.fixture(autouse=True)
def skip_bfloat16_without_native_support(request):
    """A test parametrized with dtype bfloat16 skips on a GPU that lacks it (the T4)."""
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    skip_unless_native_bf16(params.get("dtype"))


def kernel_inputs(batch, block_size, **overrides):
    block_tables, seq_lens = block_tables_for(batch, block_size)
    call = {
        "query": batch.query,
        "key": batch.key,
        "value": batch.value,
        "kv_cache": batch.kv,
        "layer": 0,
        "meta": batch.meta,
        "scale": batch.scale,
        "block_tables": block_tables,
        "seq_lens": seq_lens,
    }
    call.update(overrides)
    return call


def run_triton(batch, block_size, **overrides):
    return paged_attention_triton(**kernel_inputs(batch, block_size, **overrides))


def test_a_tolerance_of_zero_is_torch_equal_and_a_bound_is_a_bound():
    """R11: a measured 0 is compared with ``torch.equal``, so one ulp fails it; any other
    tolerance bounds the maximum absolute difference."""
    one = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    ulp = torch.nextafter(one, torch.tensor(3.0, dtype=torch.bfloat16))
    difference = (one.float() - ulp.float()).abs().max().item()
    assert difference > 0
    assert_within(0.0, torch.equal(one, one.clone()), 0)
    with pytest.raises(AssertionError, match="max abs diff"):
        assert_within(difference, torch.equal(one, ulp), 0)
    assert_within(difference, torch.equal(one, ulp), 1)
    with pytest.raises(AssertionError):
        assert_within(difference, torch.equal(one, ulp), difference / 2)


def cpu_decode_batch():
    return build_batch(DECODE_SPECS, hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")


def pool_snapshot(batch):
    return batch.kv.k_cache[0].clone(), batch.kv.v_cache[0].clone()


def assert_pool_unchanged(batch, snapshot):
    assert torch.equal(batch.kv.k_cache[0], snapshot[0])
    assert torch.equal(batch.kv.v_cache[0], snapshot[1])


# --- CPU: dispatch and argument checks ------------------------------------------------------


@pytest.mark.parametrize("sliding_window", [None, 3], ids=["full", "window3"])
def test_mixed_batch_uses_reference(monkeypatch, sliding_window):
    launches = []
    monkeypatch.setattr(triton_paged, "_launch", lambda *args, **kwargs: launches.append(1))
    kwargs = {"hq": 4, "hkv": 2, "d": 8, "dtype": torch.float32, "device": "cpu"}
    batch = build_batch(MIXED_SPECS, **kwargs)
    twin = build_batch(MIXED_SPECS, **kwargs)

    out = paged_attention_triton(
        batch.query,
        batch.key,
        batch.value,
        batch.kv,
        0,
        batch.meta,
        batch.scale,
        sliding_window=sliding_window,
    )
    expected = paged_attention_reference(
        twin.query,
        twin.key,
        twin.value,
        twin.kv,
        0,
        twin.meta,
        twin.scale,
        sliding_window=sliding_window,
    )

    assert launches == []
    assert torch.equal(out, expected)
    assert torch.equal(batch.kv.k_cache[0], twin.kv.k_cache[0])
    assert torch.equal(batch.kv.v_cache[0], twin.kv.v_cache[0])


def test_decode_on_cpu_raises_needs_cuda():
    batch = cpu_decode_batch()
    snapshot = pool_snapshot(batch)
    with pytest.raises(ValueError, match="needs CUDA tensors"):
        run_triton(batch, 4)
    assert_pool_unchanged(batch, snapshot)


@pytest.mark.parametrize("missing", ["block_tables", "seq_lens"])
def test_decode_without_tables_raises(missing):
    batch = cpu_decode_batch()
    snapshot = pool_snapshot(batch)
    with pytest.raises(ValueError, match=missing):
        run_triton(batch, 4, **{missing: None})
    assert_pool_unchanged(batch, snapshot)


# Each case maps a valid table to a bad one. The valid tables are int32, (2, 3) and contiguous.
BAD_BLOCK_TABLES = {
    "int64": lambda t: t.long(),
    "1-d": lambda t: t[0],
    "wrong-row-count": lambda t: t[:1],
    "zero-columns": lambda t: t[:, :0],
    "non-contiguous": lambda t: t.t().contiguous().t(),
    "other-device-type": lambda t: t.to("meta"),
}

BAD_SEQ_LENS = {
    "int64": lambda s: s.long(),
    "2-d": lambda s: s[:, None],
    "wrong-length": lambda s: s[:1],
    "non-contiguous": lambda s: torch.stack([s, s], dim=1)[:, 0],
    "other-device-type": lambda s: s.to("meta"),
}


@pytest.mark.parametrize("case", BAD_BLOCK_TABLES, ids=list(BAD_BLOCK_TABLES))
def test_rejects_bad_block_tables(case):
    batch = cpu_decode_batch()
    snapshot = pool_snapshot(batch)
    block_tables, _ = block_tables_for(batch, 4)
    assert block_tables.shape == (2, 3) and block_tables.is_contiguous()
    with pytest.raises(ValueError, match="block_tables"):
        run_triton(batch, 4, block_tables=BAD_BLOCK_TABLES[case](block_tables))
    assert_pool_unchanged(batch, snapshot)


@pytest.mark.parametrize("case", BAD_SEQ_LENS, ids=list(BAD_SEQ_LENS))
def test_rejects_bad_seq_lens(case):
    batch = cpu_decode_batch()
    snapshot = pool_snapshot(batch)
    _, seq_lens = block_tables_for(batch, 4)
    with pytest.raises(ValueError, match="seq_lens"):
        run_triton(batch, 4, seq_lens=BAD_SEQ_LENS[case](seq_lens))
    assert_pool_unchanged(batch, snapshot)


# A mixed batch goes to the reference after validation; a decode-only batch reaches the table
# checks, so only it shows that `_validate` runs first (before block_tables and seq_lens, which
# these calls leave out).
BASE_BATCHES = {"mixed": [(5, 1), (0, 4)], "decode-only": [(5, 1), (3, 1)]}
# This case cuts a 4-token query's context short, which a one-token query survives.
NOT_ON_DECODE_ONLY = {"query-len-exceeds-context"}
VALIDATION_CASES = [
    pytest.param(case, base, id=f"{case}-{base}")
    for case in MALFORMED
    for base in BASE_BATCHES
    if not (base == "decode-only" and case in NOT_ON_DECODE_ONLY)
]


@pytest.mark.parametrize(("case", "base"), VALIDATION_CASES)
def test_validation_matches_reference(case, base):
    build_kwargs, _ = MALFORMED[case]
    batch = build_batch(BASE_BATCHES[base], hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    snapshot = pool_snapshot(batch)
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

    with pytest.raises(ValueError) as from_reference:
        paged_attention_reference(**call)
    with pytest.raises(ValueError) as from_kernel:
        paged_attention_triton(**call)

    assert str(from_kernel.value) == str(from_reference.value)
    assert_pool_unchanged(batch, snapshot)


# --- CUDA: the kernel against the reference -------------------------------------------------


def dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def cuda_kwargs(hq, hkv, d, dtype, block_size):
    return {
        "hq": hq,
        "hkv": hkv,
        "d": d,
        "dtype": dtype,
        "device": "cuda",
        "block_size": block_size,
    }


def decode_specs(context_lens):
    """Specs of a decode-only batch: each sequence has ``context_lens[i]`` tokens, the last new."""
    return [(length - 1, 1) for length in context_lens]


def compare_with_reference(
    record_property, specs, hq, hkv, d, dtype, block_size, sliding_window=None
):
    """Run the kernel and the reference on twin batches; record and bound the difference."""
    kwargs = cuda_kwargs(hq, hkv, d, dtype, block_size)
    batch = build_batch(specs, **kwargs)
    twin = build_batch(specs, **kwargs)
    snapshot = pool_snapshot(batch)

    out = run_triton(batch, block_size, sliding_window=sliding_window)
    ref = paged_attention_reference(
        twin.query,
        twin.key,
        twin.value,
        twin.kv,
        0,
        twin.meta,
        twin.scale,
        sliding_window=sliding_window,
    )

    assert out.shape == ref.shape
    assert out.dtype is dtype and out.device.type == "cuda"
    assert torch.isfinite(out).all()
    difference = (out.float() - ref.float()).abs().max().item()
    record_property(f"measure_kernel_{dtype_name(dtype)}", difference)
    assert difference <= KERNEL_TOLS[dtype]
    return batch, twin, snapshot


@pytest.mark.cuda
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("hq, hkv, d", KERNEL_HEAD_CASES, ids=KERNEL_HEAD_IDS)
def test_kernel_matches_reference(record_property, hq, hkv, d, dtype, block_size):
    # Context lengths 1, a full block, a block and one token, three full blocks, and 1000: the
    # padded tail of the last block and the padded lanes of a block size that is not a power of
    # two (5, 12) are all exercised, with blocks scrambled across the pool.
    lengths = [1, block_size, block_size + 1, 3 * block_size, 1000]
    compare_with_reference(record_property, decode_specs(lengths), hq, hkv, d, dtype, block_size)


def explicit_window_cases():
    """Windows that start mid-block, on a block boundary, equal 1, or exceed the context."""
    cases = []
    for block_size in BLOCK_SIZES:
        longest = 3 * block_size + 1  # the sequence the named windows are built around
        lengths = [longest, 1, block_size, block_size + 1, 3 * block_size, 40]
        named = {
            "one": 1,
            # the window starts at key 2 * block_size + 1, the second key of the third block
            "mid-block-start": longest - (2 * block_size + 1),
            # the window starts at key 2 * block_size, the first key of the third block
            "block-boundary-start": longest - 2 * block_size,
            "longer-than-context": 10 * 40,
        }
        for name, window in named.items():
            cases.append(
                pytest.param(decode_specs(lengths), window, block_size, id=f"bs{block_size}-{name}")
            )
    return cases


def reference_suite_window_cases():
    """The decode-only window cases of ``test_paged_attention``, at a block size of 5."""
    cases = []
    for window, name in WINDOW_CASES:
        specs = window_specs(window)[name]
        if all(q_len == 1 for _, q_len in specs):
            cases.append(pytest.param(specs, window, 5, id=f"bs5-w{window}-{name}"))
    return cases


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("hq, hkv, d", [(4, 2, 8), (16, 2, 8)], ids=["group2", "group8"])
@pytest.mark.parametrize(
    "specs, window, block_size", explicit_window_cases() + reference_suite_window_cases()
)
def test_kernel_window_matches_reference(
    record_property, specs, window, block_size, hq, hkv, d, dtype
):
    compare_with_reference(
        record_property, specs, hq, hkv, d, dtype, block_size, sliding_window=window
    )


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_kernel_writes_pool_like_reference(record_property, dtype):
    batch, twin, snapshot = compare_with_reference(
        record_property, decode_specs([1, 8, 9, 33]), 4, 2, 8, dtype, 8
    )
    assert torch.equal(batch.kv.k_cache[0], twin.kv.k_cache[0])
    assert torch.equal(batch.kv.v_cache[0], twin.kv.v_cache[0])
    # The step did write something, so the equality above is not two untouched pools.
    assert not torch.equal(batch.kv.k_cache[0], snapshot[0])
    assert not torch.equal(batch.kv.v_cache[0], snapshot[1])


def noncontiguous_variants(query):
    """Copies of ``query`` with the same values and different strides."""
    n, heads, d = query.shape
    wide = torch.zeros(n, heads, 2 * d, dtype=query.dtype, device=query.device)
    wide[..., ::2] = query  # last axis has stride 2
    head_major = query.transpose(0, 1).contiguous().transpose(0, 1)  # head axis before token axis
    return {"strided-head-dim": wide[..., ::2], "head-major": head_major}


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["strided-head-dim", "head-major"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_kernel_noncontiguous_query(dtype, variant):
    kwargs = cuda_kwargs(16, 8, 16, dtype, 5)
    specs = decode_specs([1, 5, 6, 40])
    batch = build_batch(specs, **kwargs)
    contiguous = build_batch(specs, **kwargs)
    strided = noncontiguous_variants(batch.query)[variant]
    assert not strided.is_contiguous()
    assert torch.equal(strided, batch.query)

    out = run_triton(batch, 5, query=strided)
    expected = run_triton(contiguous, 5)
    assert torch.equal(out, expected)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "pool_dtype, query_dtype",
    [(torch.float16, torch.float32), (torch.float32, torch.float16)],
    ids=["pool16-query32", "pool32-query16"],
)
def test_kernel_output_dtype_follows_query(record_property, pool_dtype, query_dtype):
    kwargs = cuda_kwargs(4, 2, 8, pool_dtype, 4)
    specs = decode_specs([1, 4, 5, 30])
    batch = build_batch(specs, **kwargs)
    twin = build_batch(specs, **kwargs)
    query = batch.query.to(query_dtype)

    out = run_triton(batch, 4, query=query)
    ref = paged_attention_reference(
        twin.query.to(query_dtype), twin.key, twin.value, twin.kv, 0, twin.meta, twin.scale
    )

    assert out.dtype is query_dtype and ref.dtype is query_dtype
    assert torch.isfinite(out).all()
    difference = (out.float() - ref.float()).abs().max().item()
    record_property(f"measure_kernel_{dtype_name(query_dtype)}", difference)
    assert difference <= KERNEL_TOLS[query_dtype]


@pytest.mark.cuda
def test_decode_launches_the_kernel_once(monkeypatch):
    launches = []
    real_launch = triton_paged._launch

    def counting(*args, **kwargs):
        launches.append(1)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(triton_paged, "_launch", counting)
    batch = build_batch(decode_specs([3, 9]), **cuda_kwargs(4, 2, 8, torch.float32, 4))
    run_triton(batch, 4)
    assert launches == [1]


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("hq, hkv, d", REAL_MODEL_CASES, ids=["hq16-hkv8-d128", "hq4-hkv1-d256"])
def test_kernel_resources(monkeypatch, record_property, hq, hkv, d, dtype):
    handles = []
    real_launch = triton_paged._launch

    def capturing(*args, **kwargs):
        handle = real_launch(*args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(triton_paged, "_launch", capturing)
    batch = build_batch(decode_specs([1, 16, 17, 48, 1000]), **cuda_kwargs(hq, hkv, d, dtype, 16))
    run_triton(batch, 16)

    assert len(handles) == 1
    compiled = handles[0]
    if compiled.n_regs is None and hasattr(compiled, "_init_handles"):
        compiled._init_handles()  # the numbers are read when the binary is loaded
    n_regs, n_spills = compiled.n_regs, compiled.n_spills
    assert isinstance(n_regs, int) and isinstance(n_spills, int)
    tag = f"hq{hq}_hkv{hkv}_d{d}_{dtype_name(dtype)}"
    record_property(f"measure_n_regs_{tag}", n_regs)
    record_property(f"measure_n_spills_{tag}", n_spills)


# --- CUDA: the whole model, through the runner ----------------------------------------------

MODEL_BLOCK = 4
MODEL_BLOCKS = 40
# The second prompt is longer than Gemma's window of 7; decoding takes the first past it.
MODEL_PROMPTS = [5, 9]
MODEL_DECODE_STEPS = 8


def model_world(path, backend, dtype):
    """A model on the T4 with its own pool, a scrambled allocator, a scheduler and a runner."""
    model, _, _ = build_model(str(path), device="cuda", dtype=dtype, attention_backend=backend)
    kv = KVCache(
        model.num_layers,
        MODEL_BLOCKS,
        MODEL_BLOCK,
        model.num_kv_heads,
        model.head_dim,
        model.dtype,
        model.device,
    )
    scheduler = make_scheduler(
        MODEL_BLOCKS, 64, max_num_batched_tokens=64, block_size=MODEL_BLOCK, max_num_seqs=4
    )
    allocator = scheduler.allocator
    order = torch.randperm(MODEL_BLOCKS, generator=torch.Generator().manual_seed(11))
    blocks = [allocator.allocate() for _ in range(MODEL_BLOCKS)]
    for index in order.tolist():
        allocator.free(blocks[index])
    seqs = []
    for number, length in enumerate(MODEL_PROMPTS):
        seq = Sequence(random_token_ids(length, seed=20 + number), SamplingParams(max_tokens=16))
        scheduler.add_sequence(seq)
        seqs.append(seq)
    return model, scheduler, ModelRunner(model, kv), seqs


def model_step(world, tokens):
    """Schedule and run one step; return its logits, then advance and append ``tokens``."""
    _, scheduler, runner, _ = world
    scheduled = scheduler.schedule().scheduled
    out = runner.execute(scheduled)
    for item, token in zip(scheduled, tokens):
        samples = item.seq.will_sample_this_step()
        item.seq.advance_computed()
        if samples:
            item.seq.append_output_token(token)
    return out.logits


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_tiny_models_triton_matches_reference(record_property, monkeypatch, tmp_path, arch, dtype):
    """Two runners over one checkpoint, one per backend, fed the same ids on the same schedule.

    One prefill step of both prompts (reference on both sides: the kernel is not launched), then
    eight decode steps. The Gemma checkpoint is untied, because a tied tiny Gemma repeats one
    token and would hide a wrong logit under it.
    """
    tie = {"tie_word_embeddings": False} if arch == "gemma3" else {}
    path = write_tiny_engine_checkpoint(tmp_path, arch=arch, seed=3, **tie)

    launches = []
    real_launch = triton_paged._launch

    def counting(*args, **kwargs):
        launches.append(1)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(triton_paged, "_launch", counting)

    worlds = {name: model_world(path, name, dtype) for name in ("reference", "triton")}
    counts = {"reference": 0, "triton": 0}
    steps = [[7, 8]] + [[(3 * step + 1) % 90, (5 * step + 2) % 90] for step in range(8)]
    assert len(steps) == 1 + MODEL_DECODE_STEPS
    difference = 0.0
    exact = True
    for number, tokens in enumerate(steps):
        logits = {}
        for name, world in worlds.items():
            before = len(launches)
            logits[name] = model_step(world, tokens)
            counts[name] += len(launches) - before
            if name == "triton" and number == 0:
                assert len(launches) == before  # a prefill step never reaches the kernel
        assert logits["triton"].shape == logits["reference"].shape
        assert logits["triton"].dtype is dtype
        # Python's max() drops a NaN, so both sides must be finite before the difference is taken.
        assert torch.isfinite(logits["reference"]).all()
        assert torch.isfinite(logits["triton"]).all()
        step_difference = (logits["triton"].float() - logits["reference"].float()).abs().max()
        difference = max(difference, step_difference.item())
        exact = exact and torch.equal(logits["triton"], logits["reference"])

    layers = worlds["triton"][0].num_layers
    assert counts == {"reference": 0, "triton": MODEL_DECODE_STEPS * layers}
    # the contexts cross Gemma's window: the short prompt is inside it and grows past it, the long
    # one starts past it
    window = TINY_GEMMA_DIMS["sliding_window"]
    assert min(MODEL_PROMPTS) <= window < min(MODEL_PROMPTS) + MODEL_DECODE_STEPS
    assert max(MODEL_PROMPTS) > window
    record_property(f"measure_model_{dtype_name(dtype)}", difference)
    assert_within(difference, exact, MODEL_TOLS[dtype])
