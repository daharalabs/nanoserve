"""No test tolerance may stay at infinity after its measurement (Ruling T4b).

A measurement commit holds ``float("inf")`` in a tolerance table so the CUDA run only records the
measurement; the next commit must replace it. This test reads the table definitions from the test
sources (a test module never imports another one) and fails for any table whose value expression
contains an infinity. It also fails when a table it expects is not found, so a rename cannot make
it pass vacuously.
"""

import ast
import json
import pathlib

import pytest

TESTS = pathlib.Path(__file__).resolve().parent
TABLES = {
    "test_triton_paged.py": ["KERNEL_TOL", "MODEL_TOL"],
    "test_sampler.py": ["TEMP_TOL", "TOPK_TOL", "TOPP_TOL", "THIRDS_TOL"],
    "test_cuda_parity.py": ["HF_FP16_TOL", "TEACHER_TOL"],
}


def is_infinity(node: ast.AST) -> bool:
    """``float("inf")``, ``math.inf``, or a bare ``inf``."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "float":
        return any(
            isinstance(a, ast.Constant) and str(a.value).lower() in ("inf", "+inf")
            for a in node.args
        )
    if isinstance(node, ast.Attribute):
        return node.attr == "inf"
    return isinstance(node, ast.Name) and node.id == "inf"


def table_values(path: pathlib.Path, name: str) -> ast.AST:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
    raise AssertionError(f"{path.name} defines no table {name}")


# TEMPORARY (S11 Task 5 to Task 7). The bfloat16 tables hold infinity on purpose: the first
# bfloat16 CUDA run is the A100's (visit A, Task 7), the T4 skips these cases, and the tests only
# record measure_* until the maximum is measured. Task 7 pins each bound by R11 in the same commit
# that empties this dict, and moves each name into TABLES above. A table in this dict that is no
# longer infinite fails below, so it cannot stay listed after it is pinned.
PENDING_MEASUREMENT = {
    "test_triton_paged.py": ["KERNEL_TOL_BF16", "MODEL_TOL_BF16"],
    "test_cuda_parity.py": ["HF_BF16_TOL", "TEACHER_BF16_TOL"],
}

CASES = [(file, name) for file, names in TABLES.items() for name in names]
PENDING = [(file, name) for file, names in PENDING_MEASUREMENT.items() for name in names]


def holds_infinity(file, name):
    return any(is_infinity(node) for node in ast.walk(table_values(TESTS / file, name)))


@pytest.mark.parametrize(("file", "name"), CASES, ids=[f"{f}:{n}" for f, n in CASES])
def test_tolerance_table_is_not_infinite(file, name):
    assert not holds_infinity(file, name), (
        f"{file}:{name} still holds infinity: set it from its measurement"
    )


@pytest.mark.parametrize(("file", "name"), PENDING, ids=[f"{f}:{n}" for f, n in PENDING])
def test_pending_table_is_still_waiting_for_its_measurement(file, name):
    assert holds_infinity(file, name), (
        f"{file}:{name} is pinned: remove it from PENDING_MEASUREMENT and add it to TABLES"
    )


def test_the_tables_are_not_listed_twice():
    listed = {f"{f}:{n}" for f, n in CASES}
    assert not listed & {f"{f}:{n}" for f, n in PENDING}


# --- the pending list expires (S11 ruling T5b) --------------------------------------------------
#
# PR 3 cannot require the bfloat16 tolerances to be pinned: the A100 visit that measures them comes
# after it. What it can require is that they are pinned by the time the A100 results are committed.
# So the list above must be empty as soon as a result file of the reported A100 run is in
# bench/results/ (an engine "vllm", or a hardware label containing "a100"), which is the PR that
# carries the baseline; and every bfloat16 table must be guarded one way or the other.

RESULTS = TESTS.parent / "bench" / "results"
# Every bfloat16 table there is. A name in neither TABLES nor PENDING_MEASUREMENT is unguarded.
BF16_TABLES = {
    "test_triton_paged.py": ["KERNEL_TOL_BF16", "MODEL_TOL_BF16"],
    "test_cuda_parity.py": ["HF_BF16_TOL", "TEACHER_BF16_TOL"],
}


def a100_results(results_dir: pathlib.Path) -> list[pathlib.Path]:
    """The ``*.json`` files of ``results_dir`` that are a vLLM result or name an A100."""
    found = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("engine") == "vllm" or "a100" in str(data.get("hardware", "")).lower():
            found.append(path)
    return found


def pending_that_should_be_pinned(pending, results_dir) -> str | None:
    """A message when ``pending`` is not empty although an A100 result is committed, else None."""
    results = a100_results(results_dir)
    if not pending or not results:
        return None
    names = ", ".join(f"{f}:{n}" for f, ns in pending.items() for n in ns)
    return (
        f"the A100 result {results[0].name} is committed but PENDING_MEASUREMENT still lists "
        f"{names}: pin the bfloat16 tolerances by R11 from the A100 measurement (smallest "
        "one-digit number at least 10 times the measured maximum), move them into TABLES and "
        "empty PENDING_MEASUREMENT"
    )


def unguarded(all_tables, tables, pending) -> list[str]:
    guarded = {(f, n) for source in (tables, pending) for f, ns in source.items() for n in ns}
    return [f"{f}:{n}" for f, ns in all_tables.items() for n in ns if (f, n) not in guarded]


def test_the_pending_list_is_empty_once_an_a100_result_is_committed():
    assert pending_that_should_be_pinned(PENDING_MEASUREMENT, RESULTS) is None


def test_every_bfloat16_table_is_guarded_as_pending_or_in_tables():
    assert unguarded(BF16_TABLES, TABLES, PENDING_MEASUREMENT) == []


def test_the_expiry_check_fires_on_an_a100_result(tmp_path):
    pending = {"test_x.py": ["BF16_TOL"]}
    assert pending_that_should_be_pinned(pending, tmp_path) is None  # no results at all
    (tmp_path / "nanoserve__mac.json").write_text(
        json.dumps({"engine": "nanoserve", "hardware": "Apple M6"})
    )
    assert pending_that_should_be_pinned(pending, tmp_path) is None  # a Mac row does not expire it
    (tmp_path / "nanoserve__a100.json").write_text(
        json.dumps({"engine": "nanoserve", "hardware": "NVIDIA A100-SXM4-40GB"})
    )
    message = pending_that_should_be_pinned(pending, tmp_path)
    assert message and "R11" in message and "BF16_TOL" in message
    assert pending_that_should_be_pinned({}, tmp_path) is None  # emptied: fine


def test_a_vllm_result_expires_the_list_too(tmp_path):
    pending = {"test_x.py": ["BF16_TOL"]}
    (tmp_path / "vllm__x.json").write_text(json.dumps({"engine": "vllm", "hardware": "unknown"}))
    assert pending_that_should_be_pinned(pending, tmp_path)


def test_a_label_in_any_case_and_a_damaged_file_are_handled(tmp_path):
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "list.json").write_text("[]")
    assert a100_results(tmp_path) == []
    (tmp_path / "upper.json").write_text(json.dumps({"hardware": "NVIDIA a100-sxm4-40gb"}))
    assert [p.name for p in a100_results(tmp_path)] == ["upper.json"]


def test_a_table_removed_from_pending_but_not_added_to_tables_is_caught():
    bf16 = {"test_x.py": ["A_BF16", "B_BF16"]}
    assert unguarded(bf16, {"test_x.py": ["A_BF16"]}, {"test_x.py": ["B_BF16"]}) == []
    assert unguarded(bf16, {"test_x.py": ["A_BF16"]}, {}) == ["test_x.py:B_BF16"]
    assert unguarded(bf16, {}, {}) == ["test_x.py:A_BF16", "test_x.py:B_BF16"]
