"""No test tolerance may stay at infinity after its measurement (Ruling T4b).

A measurement commit holds ``float("inf")`` in a tolerance table so the CUDA run only records the
measurement; the next commit must replace it. This test reads the table definitions from the test
sources (a test module never imports another one) and fails for any table whose value expression
contains an infinity. It also fails when a table it expects is not found, so a rename cannot make
it pass vacuously.
"""

import ast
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
