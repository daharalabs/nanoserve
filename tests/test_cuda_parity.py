"""The real Qwen3-0.6B and Gemma 3 1B on the Kaggle T4, in the dtype of ``T4_DTYPE`` (D13).

Two checks per model, both measured and bounded:

* ``test_first_token_logits_vs_hf_fp16_cuda`` (D13a): our first-token logits against Hugging Face
  transformers in the same dtype with eager attention on the same device. The maximum absolute
  difference is recorded as ``measure_hf_fp16_<model>`` and bounded by ``HF_FP16_TOL``.
* ``test_teacher_forced_triton_vs_reference_fp16`` (D13b): one prompt is prefilled with each
  backend, then the reference's own greedy ids are fed one step at a time to both. Every step's
  logits are compared (``measure_teacher_<model>``, bounded by ``TEACHER_TOL``), the greedy argmax
  must agree at every step where the reference's top-two gap exceeds the bound, and the
  ``_launch`` counter shows the kernel ran on the triton side and not on the reference side.
  Gemma's prompt is longer than its 512-token window, so the real window is crossed.

They need the real weights in ``./models`` and a CUDA device, so they carry ``cuda`` and
``parity``; a missing checkpoint is a setup error with the download command.

Qwen3 also has a bfloat16 case of each check (S11 D7, ``..._bf16``): bfloat16 is what nanoserve runs
on the A100, which is the first device to run it, and the T4 has no native bfloat16, so they skip
there with a capability reason. They record ``measure_hf_bf16_*`` and ``measure_teacher_bf16_*``
and bound them by ``HF_BF16_TOL`` and ``TEACHER_BF16_TOL``, pinned by R11 from the A100
measurement. Gemma is gated and not benchmarked, so it has no bfloat16 case.

Each tolerance is the smallest one-digit number at least 10 times the maximum measured on the T4
(S04 R11); the measurement and the platform are in the comment next to the table.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from nanoserve.model import build_model
from nanoserve.model.loader import load_config
from nanoserve.tokenizer import Tokenizer
from scripts.record_golden import GEMMA_WINDOW, WINDOW_NOTES, numbered_notes
from tests.golden_helpers import GEMMA, QWEN, T4_DTYPE, checkpoint
from tests.model_helpers import PagedRunner, blocks_for, hf_last_logits
from tests.t4_helpers import (
    all_finite,
    count_launches,
    finite_max,
    free_cuda,
    skip_unless_native_bf16,
    teacher_forced_run,
    top_two_gap,
)

pytestmark = [pytest.mark.cuda, pytest.mark.parity]

MODELS = [pytest.param(QWEN, id="qwen3"), pytest.param(GEMMA, id="gemma3")]
BF16_MODELS = [pytest.param(QWEN, id="qwen3")]  # Gemma is gated and not benchmarked (S11)
TAG = {QWEN: "qwen3", GEMMA: "gemma3"}
BLOCK = 16
TEACHER_STEPS = 16
FIRST_TOKEN_NOTES = 6  # about a hundred tokens

# Measured on a Kaggle Tesla T4 (capability (7, 5), driver 580.178.04, torch 2.15.0+cu132,
# Triton 3.9.0), run 11, float16, real weights. D13a: the largest |ours - HF| over the
# full-vocabulary first-token logits of the prompt above was 0.037109375 for Qwen3-0.6B and
# 0.03125 for Gemma 3 1B (the argmax was equal in both, and the reference's top-two gaps were
# 4.078125 and 1.140625, so the argmax assertion stays meaningful: each gap is above the bound).
# The tolerance is the smallest one-digit number at least 10 times the larger maximum (S04 R11),
# one value for both models.
HF_FP16_TOL = {QWEN: 0.4, GEMMA: 0.4}

# Measured on the same T4 and run: D13b, the largest |triton - reference| over the logits of the
# 17 steps (the prefill and 16 teacher-forced decode steps) was 0.0546875 for Qwen3-0.6B (a
# 611-token prompt) and 0.078125 for Gemma 3 1B (595 tokens); the prefill difference was 0.0 for
# both (the prefill runs the reference on both sides), there were 0 argmax flips, and the
# smallest top-two gap of the reference was 3.265625 and 6.15625. Each tolerance is the smallest
# one-digit number at least 10 times that model's own maximum (S04 R11): 10 * 0.0546875 = 0.547
# gives 0.6 for Qwen3 and 10 * 0.078125 = 0.781 gives 0.8 for Gemma 3. Both are below the
# model's smallest measured gap, so an argmax flip at any step with a gap above it fails.
TEACHER_TOL = {QWEN: 0.6, GEMMA: 0.8}

# bfloat16 on the A100 (S11 D7). Measured on 2027-01-02 on Modal, NVIDIA A100-SXM4-40GB (40960
# MiB, driver 620.70.10, torch 2.15.0+cu132 (CUDA 13.2), Triton 3.9.0), real Qwen3-0.6B weights,
# from artifacts/modal/results/preflight-69094d051f-20270102T083952Z/junit-tests-parity-qwen3.xml
# (and preflight.json, key measures). D13a: the largest |ours - HF| over the full-vocabulary
# first-token logits was 0.25 (measure_hf_bf16_qwen3), the argmax was equal and the reference's
# top-two gap was 4.125. D13b: the largest |triton - reference| over the logits of the 17 steps
# (611-token prompt) was 0.25 (measure_teacher_bf16_qwen3), the prefill difference was 0.0, there
# were 0 argmax flips, and the smallest top-two gap of the reference was 3.375. Each tolerance is
# the smallest one-digit number at least 10 times the maximum (S04 R11): 10 * 0.25 = 2.5 gives 3.
# The argmax assertions apply only where the gap exceeds the tolerance, and both measured gaps
# (4.125 and 3.375) do, so they stay meaningful. The same run measured float16 at 0.04296875 (HF)
# and 0.046875 (teacher-forced), inside the T4 bounds above.
HF_BF16_TOL = {QWEN: 3}
TEACHER_BF16_TOL = {QWEN: 3}


def assert_one_leading_bos(model: str, ids: list[int]) -> None:
    """Gemma's prompt starts with exactly one BOS (the one its config names), not none or two."""
    if model != GEMMA:
        return
    bos = json.loads(Path(checkpoint(model), "config.json").read_text())["bos_token_id"]
    assert ids[0] == bos and ids[1] != bos, ids[:3]


def first_token_ids(model: str) -> list[int]:
    ids = Tokenizer(checkpoint(model)).encode(numbered_notes(FIRST_TOKEN_NOTES))
    assert_one_leading_bos(model, ids)
    return ids


def teacher_prompt(model: str) -> list[int]:
    """The ~600-token notes prompt of the golden past-window case: past Gemma's window."""
    ids = Tokenizer(checkpoint(model)).encode(numbered_notes(WINDOW_NOTES[GEMMA]))
    assert_one_leading_bos(model, ids)
    if model == GEMMA:
        assert len(ids) > GEMMA_WINDOW
    return ids


def check_first_token_logits(model, dtype, tolerance, kind, record_property):
    """D13a in ``dtype``: ours against Hugging Face's eager attention on the same device; records
    ``measure_hf_<kind>_*`` and bounds the difference by ``tolerance[model]``."""
    path = checkpoint(model)
    ids = first_token_ids(model)
    ours_model, _, _ = build_model(path, device="cuda", dtype=dtype)
    runner = PagedRunner(
        ours_model, num_blocks=blocks_for(BLOCK, len(ids)), block_size=BLOCK, seed=1
    )
    ours = runner.step({0: ids})[0]
    del runner, ours_model
    free_cuda()  # only one copy of the weights lives on the device at a time

    hf = (
        AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
        .eval()
        .to("cuda")
    )
    expected = hf_last_logits(hf, ids)
    del hf  # before the asserts: a failing test must not keep the weights alive
    free_cuda()

    assert ours.shape == expected.shape
    assert all_finite(ours) and all_finite(expected), f"a non-finite logit ({kind} overflow?)"
    difference = finite_max([(ours - expected).abs().max().item()])
    tag = TAG[model]
    record_property(f"measure_hf_{kind}_{tag}", difference)
    record_property(
        f"measure_hf_{kind}_argmax_equal_{tag}", int(ours.argmax() == expected.argmax())
    )
    record_property(f"measure_hf_{kind}_top_two_gap_{tag}", top_two_gap(expected))
    assert difference <= tolerance[model], f"{model}: max abs diff {difference}"
    if top_two_gap(expected) > tolerance[model]:
        assert ours.argmax() == expected.argmax()


def check_teacher_forced(model, dtype, tolerance, kind, monkeypatch, record_property):
    """D13b in ``dtype``: the reference's own greedy ids are fed to both backends step by step;
    records ``measure_teacher_<kind>_*`` (``fp16`` keeps its original, unprefixed names) and bounds
    each step by ``tolerance[model]``."""
    path = checkpoint(model)
    prompt = teacher_prompt(model)
    launches = count_launches(monkeypatch)

    ref_rows, choices = teacher_forced_run(path, "reference", dtype, prompt, TEACHER_STEPS)
    assert len(launches) == 0, "the reference backend launched the kernel"
    forced = choices[:TEACHER_STEPS]
    tri_rows, _ = teacher_forced_run(path, "triton", dtype, prompt, TEACHER_STEPS, forced=forced)
    num_layers = load_config(path).num_hidden_layers
    # the prefill step runs the reference; each of the 16 decode steps launches once per layer
    assert len(launches) == TEACHER_STEPS * num_layers

    assert len(ref_rows) == len(tri_rows) == TEACHER_STEPS + 1
    for step, (ref, tri) in enumerate(zip(ref_rows, tri_rows, strict=True)):
        assert all_finite(ref), f"step {step}: non-finite reference logits"
        assert all_finite(tri), f"step {step}: non-finite triton logits"
    differences = [(t - r).abs().max().item() for r, t in zip(ref_rows, tri_rows, strict=True)]
    difference = finite_max(differences)
    tag = TAG[model]
    flips = [
        step
        for step, (r, t) in enumerate(zip(ref_rows, tri_rows, strict=True))
        if int(r.argmax()) != int(t.argmax())
    ]
    gaps = [top_two_gap(r) for r in ref_rows]
    prefix = "teacher" if kind == "fp16" else f"teacher_{kind}"
    record_property(f"measure_{prefix}_{tag}", difference)
    record_property(f"measure_{prefix}_prefill_{tag}", differences[0])
    record_property(f"measure_{prefix}_argmax_flips_{tag}", len(flips))
    record_property(f"measure_{prefix}_min_top_two_gap_{tag}", min(gaps))
    record_property(f"measure_{prefix}_prompt_tokens_{tag}", len(prompt))

    assert difference <= tolerance[model], f"{model}: per-step max abs diffs {differences}"
    for step in flips:
        assert gaps[step] <= tolerance[model], (
            f"{model}: step {step} greedy ids differ although the reference's top-two gap "
            f"{gaps[step]} exceeds the bound {tolerance[model]}"
        )


@pytest.mark.parametrize("model", MODELS)
def test_first_token_logits_vs_hf_fp16_cuda(model, record_property):
    check_first_token_logits(model, T4_DTYPE[model], HF_FP16_TOL, "fp16", record_property)


@pytest.mark.parametrize("model", MODELS)
def test_teacher_forced_triton_vs_reference_fp16(model, monkeypatch, record_property):
    check_teacher_forced(model, T4_DTYPE[model], TEACHER_TOL, "fp16", monkeypatch, record_property)


@pytest.mark.parametrize("model", BF16_MODELS)
def test_first_token_logits_vs_hf_bf16_cuda(model, record_property):
    skip_unless_native_bf16(torch.bfloat16)
    check_first_token_logits(model, torch.bfloat16, HF_BF16_TOL, "bf16", record_property)


@pytest.mark.parametrize("model", BF16_MODELS)
def test_teacher_forced_triton_vs_reference_bf16(model, monkeypatch, record_property):
    skip_unless_native_bf16(torch.bfloat16)
    check_teacher_forced(
        model, torch.bfloat16, TEACHER_BF16_TOL, "bf16", monkeypatch, record_property
    )
