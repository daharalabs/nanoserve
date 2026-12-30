"""Golden greedy token ids of the real models (Qwen3-0.6B, Gemma 3 1B) on CPU, MPS and the T4.

The ids live in ``tests/golden/<model>.<device>.<dtype>.json`` and are recorded by
``scripts/record_golden.py`` (regenerated only on purpose). They are exact only on the machine and
the torch and transformers versions named in each file's ``machine_note``: another machine or
version that changes an id means re-record, not loosen. Each pair's cases ran in ONE engine
together, so the tests run them together as well (MPS BF16 depends on the batch). A CUDA file
also carries an ``env`` entry (torch, CUDA, Triton, GPU, driver); a mismatch names every field
that differs from the running host. The CUDA files gate the reference backend (D12); the Triton
backend's ids are only reported against them (``test_triton_ids_against_golden_report``).

Real-model tests carry ``parity`` and run with ``make test-golden``; a missing checkpoint or
golden file is a setup ERROR with the command, never a skip. MPS cases carry ``mps`` and pass
``device="mps"`` explicitly; CUDA cases carry ``cuda`` and run only on the T4. The tests that read
the JSON files only (``test_golden_files_cover_every_case``, ``test_every_golden_file_has_a_pair``)
have no ``parity`` marker and run in CI.
"""

from __future__ import annotations

import dataclasses
import functools
import json

import pytest
import torch

from nanoserve.model.loader import load_config
from nanoserve.tokenizer import Tokenizer
from scripts import record_golden
from scripts.record_golden import (
    BLOCK_SIZE,
    MAX_NUM_BATCHED_TOKENS,
    MAX_TOKENS,
    MIN_HF_MATCH,
    NUM_KV_BLOCKS,
    SEED,
    case_specs,
    check_hf_matches,
    checkpoint_path,
    golden_path,
    hf_greedy_ids,
    run_engine,
)
from tests import golden_helpers
from tests.engine_helpers import write_tiny_engine_checkpoint
from tests.golden_helpers import (
    GEMMA,
    QWEN,
    RECORD,
    checkpoint,
    engine_config,
    env_differences,
    first_difference,
    golden_dtype,
    read_golden,
)

PAIRS = [
    pytest.param(QWEN, "cpu", id="qwen3-cpu"),
    pytest.param(QWEN, "mps", id="qwen3-mps", marks=pytest.mark.mps),
    pytest.param(GEMMA, "cpu", id="gemma3-cpu"),
    pytest.param(GEMMA, "mps", id="gemma3-mps", marks=pytest.mark.mps),
    pytest.param(QWEN, "cuda", id="qwen3-cuda", marks=pytest.mark.cuda),
    pytest.param(GEMMA, "cuda", id="gemma3-cuda", marks=pytest.mark.cuda),
]
PAIR_KEYS = [pair.values for pair in PAIRS]  # (model, device) of every committed golden file
CUDA_PAIRS = [pair for pair in PAIRS if pair.values[1] == "cuda"]
TAG = {QWEN: "qwen3", GEMMA: "gemma3"}
SCHEMA_KEYS = {
    "model",
    "device",
    "dtype",
    "torch",
    "transformers",
    "machine_note",
    "max_tokens",
    "engine",
    "batch",
    "hf_match_len",
    "cases",
}
ENV_KEYS = {"torch", "cuda", "triton", "gpu", "driver"}
"""The ``env`` entry of a CUDA file (D12): optional for the schema, required when the device is cuda."""
RECORDED_ENGINE = {
    "block_size": BLOCK_SIZE,
    "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
    "num_kv_blocks": NUM_KV_BLOCKS,
    "seed": SEED,
}
"""The engine fields the recorder writes; a stored file must hold exactly these values."""
GEMMA_BOS_ID = 2
CASE_KEYS = {"name", "max_tokens", "prompt_token_ids", "output_token_ids", "finish_reason"}


def check_schema(golden: dict) -> None:
    """The top-level keys of a golden file: ``SCHEMA_KEYS``, plus ``env`` which a CUDA file must
    carry and any file may."""
    assert set(golden) - {"env"} == SCHEMA_KEYS
    if golden["device"] == "cuda":
        assert "env" in golden, "a CUDA golden file must record the environment it came from"
    if "env" in golden:
        assert set(golden["env"]) == ENV_KEYS
        assert all(isinstance(v, str) and v for v in golden["env"].values())


@functools.cache
def engine_run(model: str, device: str) -> list[tuple[list[int], str | None]]:
    """The recorded batch run on the stored prompt ids (once per pair, shared by the tests)."""
    golden = read_golden(model, device)
    cases = golden["cases"]
    return run_engine(
        engine_config(model, device, golden),
        [case["prompt_token_ids"] for case in cases],
        [case["max_tokens"] for case in cases],
    )


@pytest.mark.parity
@pytest.mark.parametrize(("model", "device"), PAIRS)
def test_golden_ids_match(model, device):
    golden = read_golden(model, device)
    tokenizer = Tokenizer(checkpoint(model))
    note = f" (recorded on: {golden['machine_note']})"
    if device == "cuda" and (differing := env_differences(golden)):
        note += f" (the environment differs from this host: {differing})"
    for case in golden["cases"]:  # the tokenizer must not have drifted
        if "messages" in case:
            ids = tokenizer.apply_chat_template(case["messages"])
        else:
            ids = tokenizer.encode(case["prompt_text"])
        assert ids == case["prompt_token_ids"], f"{case['name']}: prompt ids changed"
    for case, (ids, reason) in zip(golden["cases"], engine_run(model, device), strict=True):
        assert ids == case["output_token_ids"], f"{case['name']}: output ids differ{note}"
        assert reason == case["finish_reason"], f"{case['name']}: finish_reason {reason}{note}"


@pytest.mark.parity
@pytest.mark.parametrize(("model", "device"), PAIRS)
def test_chat_case_stops_on_an_eos_id(model, device):
    golden = read_golden(model, device)
    path = checkpoint(model)
    eos = load_config(path).eos_token_ids
    index = next(i for i, case in enumerate(golden["cases"]) if case["name"] == "chat")
    stored = golden["cases"][index]
    # The stored case and a fresh engine run must both end on an EOS id with reason "stop".
    for what, ids, reason in (
        ("stored", stored["output_token_ids"], stored["finish_reason"]),
        ("engine", *engine_run(model, device)[index]),
    ):
        assert reason == "stop", f"{what}: finish_reason {reason}"
        assert ids[-1] in eos, f"{what}: the last id {ids[-1]} is not an EOS id"
        assert not set(ids[:-1]) & set(eos), f"{what}: an EOS id appears before the last token"
        if model == GEMMA:  # the id that is neither the first of the list nor the tokenizer's EOS
            assert ids[-1] == 106
            assert ids[-1] != eos[0]
            assert ids[-1] != Tokenizer(path).eos_token_id


@pytest.mark.parity
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_gemma_prompts_have_one_bos(device):
    """The stored ids of the text and chat cases start with exactly one BOS (reads the file only,
    so no device is touched)."""
    golden = read_golden(GEMMA, device)
    bos = Tokenizer(checkpoint(GEMMA)).hf.bos_token_id
    assert bos == 2
    for case in golden["cases"]:
        ids = case["prompt_token_ids"]
        assert ids[0] == bos and ids.count(bos) == 1, f"{case['name']}: BOS not exactly once"


@pytest.mark.parity
@pytest.mark.parametrize("model", [QWEN, GEMMA], ids=["qwen3", "gemma3"])
def test_engine_matches_hf_greedy_fp32_cpu(model):
    """The engine against HF ``generate`` (float32, CPU, KV cache) on the first ``hf_match_len``
    ids of every case: the independent oracle for the stored CPU ids."""
    golden = read_golden(model, "cpu")
    length = golden["hf_match_len"]
    assert isinstance(length, int) and length >= MIN_HF_MATCH
    cases = golden["cases"]
    hf = hf_greedy_ids(
        checkpoint(model),
        [case["prompt_token_ids"] for case in cases],
        [case["max_tokens"] for case in cases],
    )
    for case, (ids, _), hf_ids in zip(cases, engine_run(model, "cpu"), hf, strict=True):
        assert ids[:length] == hf_ids[:length], f"{case['name']}: engine differs from HF"


def test_golden_files_cover_every_case():
    """CI-safe: the six files exist, parse, hold the schema, and cover every case."""
    for model, device in PAIR_KEYS:
        specs = case_specs(model)
        dtype = golden_dtype(model, device)
        path = golden_path(model, device, dtype)
        assert path.is_file(), f"{path} is missing; record it with " + RECORD.format(
            model=model, device=device
        )
        golden = json.loads(path.read_text())
        check_schema(golden)
        assert (golden["model"], golden["device"], golden["dtype"]) == (model, device, dtype)
        assert golden["batch"] == "all cases submitted together"
        assert golden["machine_note"] and golden["torch"] and golden["transformers"]
        assert golden["engine"] == RECORDED_ENGINE, path.name
        assert golden["max_tokens"] == MAX_TOKENS, path.name
        if device == "cpu":
            assert golden["hf_match_len"] >= MIN_HF_MATCH
        else:
            assert golden["hf_match_len"] is None
        assert [c["name"] for c in golden["cases"]] == [s["name"] for s in specs]
        for case, spec in zip(golden["cases"], specs, strict=True):
            assert CASE_KEYS <= set(case), (path.name, case["name"])
            for key in ("messages", "prompt_text"):
                assert case.get(key) == spec.get(key), (path.name, case["name"], key)
            assert case["max_tokens"] == spec["max_tokens"]
            assert case["prompt_token_ids"] and case["output_token_ids"]
            assert case["finish_reason"] in ("stop", "length")
            assert len(case["output_token_ids"]) <= case["max_tokens"]
            if case["finish_reason"] == "length":
                assert len(case["output_token_ids"]) == case["max_tokens"]


def test_every_golden_file_has_a_pair():
    """CI-safe: ``PAIRS`` and ``tests/golden`` name the same files, so a file nobody tests and a
    pair without a file both fail."""
    on_disk = {path.name for path in golden_path(QWEN, "cpu", "x").parent.glob("*.json")}
    paired = {
        golden_path(model, device, golden_dtype(model, device)).name for model, device in PAIR_KEYS
    }
    assert on_disk == paired
    assert len(PAIR_KEYS) == len(set(PAIR_KEYS)), "a pair is listed twice"


def test_first_difference():
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert first_difference([1, 2, 3], [1, 2]) == 2  # one is a prefix of the other
    assert first_difference([1, 2], [1, 2, 3]) == 2
    assert first_difference([], [4]) == 0


def test_env_differences_names_every_field_that_differs(monkeypatch):
    env = {
        "torch": "2.15.0+cu132",
        "cuda": "13.2",
        "triton": "3.9.0",
        "gpu": "Tesla T4",
        "driver": "580",
    }
    monkeypatch.setattr(golden_helpers, "cuda_env", lambda: dict(env))
    assert env_differences({"env": dict(env)}) == ""
    assert env_differences({}) == ""
    host_changed = {**env, "driver": "999", "triton": "4.0"}
    monkeypatch.setattr(golden_helpers, "cuda_env", lambda: host_changed)
    message = env_differences({"env": env})
    assert "driver: recorded '580', this host '999'" in message
    assert "triton: recorded '3.9.0', this host '4.0'" in message
    assert "gpu" not in message


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_gemma_golden_prompts_start_with_one_bos_id(device):
    """CI-safe, weights-free: every stored Gemma prompt starts with exactly one BOS id (2), so a
    doubled BOS (a chat rendered to text and encoded again) is caught without the tokenizer.
    ``test_gemma_prompts_have_one_bos`` is the tokenizer-based variant and needs the weights."""
    path = golden_path(GEMMA, device, golden_dtype(GEMMA, device))
    golden = json.loads(path.read_text())
    for case in golden["cases"]:
        ids = case["prompt_token_ids"]
        assert ids[0] == GEMMA_BOS_ID, f"{case['name']}: does not start with BOS"
        assert ids.count(GEMMA_BOS_ID) == 1, f"{case['name']}: BOS appears more than once"


@functools.cache
def triton_run(model: str) -> list[tuple[list[int], str | None]]:
    """The recorded batch run of the CUDA golden pair with the Triton backend (once per model)."""
    golden = read_golden(model, "cuda")
    cases = golden["cases"]
    config = dataclasses.replace(engine_config(model, "cuda", golden), attention_backend="triton")
    return run_engine(
        config,
        [case["prompt_token_ids"] for case in cases],
        [case["max_tokens"] for case in cases],
    )


@pytest.mark.cuda
@pytest.mark.parity
@pytest.mark.parametrize("model", [QWEN, GEMMA], ids=["qwen3", "gemma3"])
def test_triton_ids_against_golden_report(model, record_property):
    """D12: the Triton backend's greedy ids against the reference's golden file, REPORTED and not
    asserted (two correct kernels can differ at a near-tie in FP16; the bound is D13b's
    teacher-forced test). For each case the properties say whether the ids and the finish reason
    match in full, and the first differing step when they do not; the totals say how many cases
    match. The only assertion is that the run covered every case."""
    golden = read_golden(model, "cuda")
    results = triton_run(model)
    assert len(results) == len(golden["cases"])
    tag = TAG[model]
    matching = 0
    for case, (ids, reason) in zip(golden["cases"], results, strict=True):
        step = first_difference(case["output_token_ids"], ids)
        same = step is None and reason == case["finish_reason"]
        matching += same
        record_property(f"measure_triton_golden_match_{tag}_{case['name']}", int(same))
        if step is not None:
            record_property(f"measure_triton_golden_first_diff_{tag}_{case['name']}", step)
    record_property(f"measure_triton_golden_cases_matching_{tag}", matching)
    record_property(f"measure_triton_golden_cases_run_{tag}", len(results))


def test_check_hf_matches_refuses_short_matches():
    # (common prefix, engine length, HF length)
    check_hf_matches({"a": (24, 24, 24), "b": (12, 24, 30), "c": (8, 8, 8)})  # all fine
    for matches in (
        {"x": (8, 24, 24)},  # diverges early
        {"x": (8, 8, 24)},  # the engine stopped short and HF went on
        {"x": (8, 24, 8)},  # HF stopped short and the engine went on
        {"ok": (24, 24, 24), "x": (11, 11, 12)},  # one bad case is enough
    ):
        with pytest.raises(SystemExit, match="nothing written"):
            check_hf_matches(matches)


def test_checkpoint_path_honours_model_dir_and_names_the_download_command(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as info:
        checkpoint_path(QWEN)
    message = str(info.value)
    assert str(tmp_path / "Qwen__Qwen3-0.6B") in message
    assert f"uv run python scripts/download_model.py --model {QWEN}" in message
    assert ".env" not in message
    with pytest.raises(SystemExit) as info:
        checkpoint_path(GEMMA)
    assert f"uv run --env-file .env python scripts/download_model.py --model {GEMMA}" in str(
        info.value
    )

    weights = tmp_path / "Qwen__Qwen3-0.6B"
    weights.mkdir()
    (weights / "model.safetensors").touch()
    assert checkpoint_path(QWEN) == str(weights)


def test_hf_oracle_stops_on_the_engines_eos_ids(monkeypatch, tmp_path):
    """``hf_greedy_ids`` passes the engine's EOS ids to ``generate`` explicitly."""
    path = write_tiny_engine_checkpoint(tmp_path, eos_ids=[11, 13, 7])
    seen: dict = {}

    class FakeHF:
        def eval(self):
            return self

        def generate(self, tensor, **kwargs):
            seen.update(kwargs)
            return torch.cat([tensor, torch.tensor([[5, 6]])], dim=1)

    monkeypatch.setattr(
        record_golden.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: FakeHF()
    )
    assert hf_greedy_ids(str(path), [[1, 2, 3]], [4]) == [[5, 6]]
    assert seen["eos_token_id"] == load_config(str(path)).eos_token_ids
    assert sorted(seen["eos_token_id"]) == [7, 11, 13]


def test_golden_env_key():
    """The schema accepts ``env`` and requires it for a cuda file."""
    base = json.loads(golden_path(QWEN, "cpu", golden_dtype(QWEN, "cpu")).read_text())
    check_schema(base)  # a file without env is a valid cpu file
    env = {"torch": "2.15.0", "cuda": "13.2", "triton": "3.9.0", "gpu": "Tesla T4", "driver": "580"}
    check_schema({**base, "env": env})  # env is accepted on any device
    cuda = {**base, "device": "cuda", "dtype": "float16"}
    with pytest.raises(AssertionError, match="must record the environment"):
        check_schema(cuda)
    check_schema({**cuda, "env": env})
    for broken in (
        {**env, "extra": "x"},
        {k: v for k, v in env.items() if k != "gpu"},
        {**env, "gpu": ""},
    ):
        with pytest.raises(AssertionError):
            check_schema({**cuda, "env": broken})
    with pytest.raises(AssertionError):
        check_schema({**base, "unknown": 1})


def test_record_golden_dtype_flag(monkeypatch, tmp_path):
    """``--device cuda`` and ``--dtype`` are accepted; without ``--dtype`` the dtype is
    ``default_dtype(device)``; the file name carries the dtype."""
    seen = []
    monkeypatch.setattr(
        record_golden, "record", lambda *args, **kwargs: seen.append(args) or tmp_path / "x.json"
    )
    argv = ["--model", QWEN, "--out-dir", str(tmp_path)]
    assert record_golden.main([*argv, "--device", "cuda", "--dtype", "float16"]) == 0
    assert record_golden.main([*argv, "--device", "cpu"]) == 0
    assert [(a[1], a[3]) for a in seen] == [("cuda", "float16"), ("cpu", None)]
    for bad in (["--device", "tpu"], ["--device", "cuda", "--dtype", "float8"]):
        with pytest.raises(SystemExit):
            record_golden.main([*argv, *bad])

    asked = []
    monkeypatch.setattr(
        record_golden, "default_dtype", lambda device: asked.append(device) or torch.bfloat16
    )
    assert record_golden.resolve_dtype("cuda", None) is torch.bfloat16
    assert asked == ["cuda"]
    assert record_golden.resolve_dtype("cuda", "float16") is torch.float16
    assert asked == ["cuda"]  # an explicit dtype does not ask
    monkeypatch.undo()
    assert record_golden.resolve_dtype("cpu", None) is torch.float32
    name = record_golden.dtype_name(record_golden.resolve_dtype("cuda", "float16"))
    assert golden_path(QWEN, "cuda", name, tmp_path).name == "Qwen__Qwen3-0.6B.cuda.float16.json"


def test_recorder_names_the_gpu_and_empties_the_cuda_cache(monkeypatch):
    monkeypatch.setattr(record_golden.sys, "platform", "linux")
    monkeypatch.setattr(record_golden, "gpu_name", lambda: "Tesla T4")
    assert "Tesla T4" in record_golden.machine_note()
    monkeypatch.setattr(record_golden, "gpu_name", lambda: None)
    assert "Tesla T4" not in record_golden.machine_note()

    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    record_golden.free("cpu")
    assert emptied == []
    record_golden.free("cuda")
    assert emptied == [1]

    class Done:
        stdout = "580.178.04\n"

    monkeypatch.setattr(record_golden.subprocess, "run", lambda *a, **k: Done())
    assert record_golden.driver_version() == "580.178.04"
    monkeypatch.setattr(record_golden, "gpu_name", lambda: "Tesla T4")
    env = record_golden.cuda_env()
    assert set(env) == ENV_KEYS
    assert env["gpu"] == "Tesla T4" and env["driver"] == "580.178.04"
    assert env["torch"] == torch.__version__
