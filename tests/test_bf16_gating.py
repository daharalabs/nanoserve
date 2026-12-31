"""The bfloat16 CUDA cases (S11, D7): gated by capability, measured, never given a literal bound.

The cases run on the A100 (S11 Task 7, visit A); the Kaggle T4 has no native bfloat16, so they
skip there with a reason that names the capability. Nothing here needs a GPU: the gating helper is
driven with a fake ``torch.cuda``, the collection is read from ``pytest --collect-only``, and the
tolerance rules are read from the test sources (no test module imports another).
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests import t4_helpers

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
CUDA_FILES = ["test_triton_paged.py", "test_cuda_parity.py"]


# --- the gate ---------------------------------------------------------------------------------


def fake_cuda(monkeypatch, *, available=True, native=True):
    calls = []

    def is_bf16_supported(including_emulation=True):
        calls.append(including_emulation)
        return True if including_emulation else native  # a T4 says yes to emulation

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", is_bf16_supported)
    return calls


def test_a_gpu_without_native_bfloat16_skips_with_the_capability_as_the_reason(monkeypatch):
    calls = fake_cuda(monkeypatch, native=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        t4_helpers.skip_unless_native_bf16(torch.bfloat16)
    assert "native bfloat16" in str(skipped.value)
    assert calls == [False]  # including_emulation=False: the T4 would say True to emulation


def test_a_gpu_with_native_bfloat16_does_not_skip(monkeypatch):
    calls = fake_cuda(monkeypatch, native=True)
    t4_helpers.skip_unless_native_bf16(torch.bfloat16)
    assert calls == [False]


def test_no_cuda_at_all_skips_without_asking_the_driver(monkeypatch):
    calls = fake_cuda(monkeypatch, available=False)
    with pytest.raises(pytest.skip.Exception, match="CUDA"):
        t4_helpers.skip_unless_native_bf16(torch.bfloat16)
    assert calls == []


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, None])
def test_other_dtypes_are_never_skipped_by_the_gate(monkeypatch, dtype):
    calls = fake_cuda(monkeypatch, native=False)
    t4_helpers.skip_unless_native_bf16(dtype)
    assert calls == []


def test_the_emulated_answer_alone_would_have_let_the_t4_through(monkeypatch):
    # The fact the gate rests on: with the default, torch.cuda.is_bf16_supported() is True on a
    # T4 (emulation); only including_emulation=False reports the hardware.
    fake_cuda(monkeypatch, native=False)
    assert torch.cuda.is_bf16_supported() is True
    assert torch.cuda.is_bf16_supported(including_emulation=False) is False


# --- what is collected ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def collected():
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",  # pyproject's addopts already has -q: one node id per line
            "-p",
            "no:cacheprovider",
            "-m",
            "cuda",
            *[str(TESTS / name) for name in CUDA_FILES],
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return [line for line in done.stdout.splitlines() if "::" in line]


def names(ids, file):
    return {i.split("::")[1].split("[")[0] for i in ids if i.startswith(f"tests/{file}")}


def test_the_kernel_and_tiny_model_cases_have_a_bfloat16_variant(collected):
    triton = [i for i in collected if i.startswith("tests/test_triton_paged.py")]
    bf16 = [i for i in triton if "bfloat16" in i]
    assert bf16, "no bfloat16 case is collected from test_triton_paged.py"
    for name in (
        "test_kernel_matches_reference",
        "test_kernel_window_matches_reference",
        "test_kernel_writes_pool_like_reference",
        "test_kernel_noncontiguous_query",
        "test_kernel_resources",
        "test_tiny_models_triton_matches_reference",
    ):
        assert name in names(bf16, "test_triton_paged.py"), name
    # the float16 and float32 cases are still there, with the same ids
    assert any("float16" in i and "bfloat16" not in i for i in triton)
    assert any("float32" in i for i in triton)


def test_the_real_model_parity_has_bfloat16_cases_for_qwen3_only(collected):
    parity = [i for i in collected if i.startswith("tests/test_cuda_parity.py")]
    bf16 = [i for i in parity if "bf16" in i.split("::")[1].split("[")[0]]
    assert {i.split("::")[1].split("[")[0] for i in bf16} == {
        "test_first_token_logits_vs_hf_bf16_cuda",
        "test_teacher_forced_triton_vs_reference_bf16",
    }
    assert all(i.endswith("[qwen3]") for i in bf16), bf16  # Gemma is gated and not benchmarked
    # the float16 cases of both models are untouched
    assert any(i.endswith("test_first_token_logits_vs_hf_fp16_cuda[gemma3]") for i in parity)


# --- the tolerances ---------------------------------------------------------------------------


def numeric_bounds(path: Path) -> list[tuple[int, str]]:
    """Every ordering comparison against a float literal anywhere in the file."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Compare):
            continue
        if not any(isinstance(op, ast.Lt | ast.LtE | ast.Gt | ast.GtE) for op in node.ops):
            continue
        for side in [node.left, *node.comparators]:
            if (
                isinstance(side, ast.Constant)
                and isinstance(side.value, float)
                or isinstance(side, ast.UnaryOp)
                and isinstance(side.operand, ast.Constant)
                and isinstance(side.operand.value, float)
            ):
                found.append((node.lineno, ast.unparse(node)))
    return found


@pytest.mark.parametrize("name", CUDA_FILES)
def test_no_cuda_test_compares_against_a_float_literal(name):
    # A bound is a table entry (measured, with its comment), never a number typed into a test.
    assert numeric_bounds(TESTS / name) == []


def test_the_scan_finds_a_literal_bound(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text("def test_x(difference):\n    assert difference <= 0.5\n")
    assert numeric_bounds(sample) == [(2, "difference <= 0.5")]
    sample.write_text("def test_x(difference):\n    assert difference <= TOL[0]\n")
    assert numeric_bounds(sample) == []
