"""The engine on the CUDA device: the KV pool sized from CUDA memory, and the Triton backend
against the reference through the whole engine (tiny checkpoints, so no weights are needed).

Every test carries ``cuda`` and runs on the Kaggle T4 (``make kaggle-cuda``); none can run on the
Mac. The Triton backend's logits are held to the teacher-forced bound ``MODEL_TOL`` of
``tests/test_triton_paged.py``; here the question is the one a user asks, whether the greedy ids
come out the same, so a mismatch fails with the first differing step and both logits rows rather
than being rerun or retried.
"""

import gc
import math

import pytest
import torch

from nanoserve.engine.llm_engine import LLMEngine, _free_kv_bytes
from nanoserve.kv import compute_num_kv_blocks
from tests.engine_helpers import greedy, tiny_config, write_tiny_engine_checkpoint
from tests.t4_helpers import count_launches, free_cuda, spy_runner

pytestmark = pytest.mark.cuda

NEW_TOKENS = 24
BLOCK_SIZE = 4
POOL_BLOCKS = 64
# Token ids that are not special in the tiny tokenizer; every request runs with ignore_eos anyway.
PROMPTS = {
    "a": [20, 31, 42, 53, 64, 25],
    "b": [30, 41, 52, 63, 24, 35, 46, 57, 68, 29, 40],
    "c": [50, 61, 72, 23, 34, 45, 56, 67],
}
STEPS_BEFORE_THIRD = 3


def test_free_kv_bytes_on_cuda(record_property):
    """S07 to-do 3: the sizing input on a real device is a positive int no larger than the card."""
    free = _free_kv_bytes("cuda")
    total = torch.cuda.get_device_properties(0).total_memory
    assert isinstance(free, int)
    assert 0 < free <= total
    record_property("measure_cuda_free_kv_bytes", free)


def test_engine_sizes_pool_from_cuda_memory(tmp_path, record_property):
    path = write_tiny_engine_checkpoint(tmp_path)
    config = tiny_config(
        path,
        device="cuda",
        dtype=torch.float16,
        num_kv_blocks=None,
        gpu_memory_utilization=0.05,
        block_size=16,
        max_num_batched_tokens=64,
    )
    engine = LLMEngine(config)
    try:
        model = engine.model
        bytes_per_token = (
            2 * model.num_layers * model.num_kv_heads * model.head_dim * torch.float16.itemsize
        )
        assert engine.kv_budget_bytes is not None
        assert 0 < engine.kv_budget_bytes <= torch.cuda.get_device_properties(0).total_memory
        expected = compute_num_kv_blocks(engine.kv_budget_bytes, 0.05, bytes_per_token, 16)
        assert engine.config.num_kv_blocks == expected
        record_property("measure_cuda_engine_kv_budget_bytes", engine.kv_budget_bytes)
        record_property("measure_cuda_pool_blocks", expected)
        assert engine.allocator.num_free_blocks == expected
        assert engine.kv_cache.num_blocks == expected
        assert engine.kv_cache.bytes_per_token() == bytes_per_token
        # the pool takes at most the fraction of what was free
        assert expected * 16 * bytes_per_token <= 0.05 * engine.kv_budget_bytes
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def run_engine(path, backend, records):
    """Greedy run of two prompts, the third added after ``STEPS_BEFORE_THIRD`` steps.

    Returns the ids of each request and, per engine step, its ``(request_id, token_id)`` pairs.
    """
    engine = LLMEngine(
        tiny_config(
            path,
            device="cuda",
            dtype=torch.float32,
            attention_backend=backend,
            block_size=BLOCK_SIZE,
            max_num_seqs=4,
            max_num_batched_tokens=64,
            num_kv_blocks=POOL_BLOCKS,
        )
    )
    first_record = len(records)
    per_step: list[list[tuple[str, int]]] = []
    ids: dict[str, list[int]] = {name: [] for name in PROMPTS}
    try:
        for name in ("a", "b"):
            engine.add_request(
                prompt_token_ids=PROMPTS[name],
                sampling_params=greedy(NEW_TOKENS, ignore_eos=True),
                request_id=name,
            )
        while engine.has_unfinished() or len(per_step) <= STEPS_BEFORE_THIRD:
            if len(per_step) == STEPS_BEFORE_THIRD:
                engine.add_request(
                    prompt_token_ids=PROMPTS["c"],
                    sampling_params=greedy(NEW_TOKENS, ignore_eos=True),
                    request_id="c",
                )
            assert len(per_step) < 200, "the engine did not finish"
            outputs = engine.step()
            per_step.append([(o.request_id, o.token_id) for o in outputs])
            for out in outputs:
                ids[out.request_id].append(out.token_id)
        num_layers = engine.model.num_layers
    finally:
        del engine
        free_cuda()
    assert len(records) - first_record == len(per_step)  # one execute per step
    return ids, per_step, num_layers


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_engine_triton_matches_reference_ids_tiny(monkeypatch, tmp_path, record_property, arch):
    tie = {"tie_word_embeddings": False} if arch == "gemma3" else {}
    path = write_tiny_engine_checkpoint(tmp_path, arch=arch, seed=3, **tie)
    launches = count_launches(monkeypatch)
    records = spy_runner(monkeypatch, launches)

    results = {}
    spans = {}
    for backend in ("reference", "triton"):
        start = len(records)
        results[backend] = run_engine(path, backend, records)
        spans[backend] = records[start:]
    (ref_ids, ref_steps, layers), (tri_ids, tri_steps, _) = results["reference"], results["triton"]

    # the kernel ran for the triton engine and never for the reference engine
    assert sum(r.launched for r in spans["reference"]) == 0
    tri_launched = sum(r.launched for r in spans["triton"])
    assert tri_launched > 0
    # a step that admits the third request mixes prefill and decode rows: the whole step runs the
    # reference and the kernel is not launched (Review Focus 1); a pure decode step launches once
    # per layer
    mixed = [r for r in spans["triton"] if r.mixed]
    assert mixed, "no step mixed prefill and decode rows: the test did not exercise the fallback"
    assert all(r.launched == 0 for r in mixed)
    decode = [r for r in spans["triton"] if r.pure_decode]
    assert decode and all(r.launched == layers for r in decode)
    assert all(r.mixed == q.mixed for r, q in zip(spans["triton"], spans["reference"], strict=True))
    record_property(f"measure_engine_{arch}_launches", tri_launched)
    record_property(f"measure_engine_{arch}_mixed_steps", len(mixed))

    # the ids: on a mismatch, name the first differing step with both logits rows
    for step, (want, got) in enumerate(zip(ref_steps, tri_steps, strict=True)):
        if want != got:
            ref_rec, tri_rec = spans["reference"][step], spans["triton"][step]
            gap = (tri_rec.logits - ref_rec.logits).abs().max().item()
            pytest.fail(
                f"{arch}: the greedy ids differ at engine step {step} (0-based).\n"
                f"reference outputs {want}, triton outputs {got}\n"
                f"rows {ref_rec.request_ids} vs {tri_rec.request_ids}, max |triton - reference| "
                f"over the step's logits {gap}\n"
                f"reference logits rows: {ref_rec.logits.tolist()}\n"
                f"triton logits rows: {tri_rec.logits.tolist()}\n"
                "Judge it by the teacher-forced bound MODEL_TOL, not by a rerun.",
                pytrace=False,
            )
    for name in PROMPTS:
        assert len(ref_ids[name]) == NEW_TOKENS
        assert ref_ids[name] == tri_ids[name]
    assert all(math.isfinite(float(v)) for r in spans["triton"] for v in r.logits.flatten())
