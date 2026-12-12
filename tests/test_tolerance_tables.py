"""No test tolerance may stay at infinity after its measurement (Ruling T4b).

A measurement commit holds ``float("inf")`` in a tolerance table so the CUDA run only records the
measurement; the next commit must replace it. This test reads the table definitions from the test
sources (a test module never imports another one) and fails for any table whose value expression
contains an infinity, unless the table is on ``STILL_PENDING``. It also fails when a table it
expects is not found, so a rename cannot make it pass vacuously.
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
# Tables that may still hold infinity, and why. Take an entry out when its value is measured.
STILL_PENDING = {
    # No T4 run has measured the real models yet (Gemma could not mount on Kaggle).
    ("test_cuda_parity.py", "HF_FP16_TOL"),
    ("test_cuda_parity.py", "TEACHER_TOL"),
    # The measured maximum 3.075e-3 gives 4e-2 by R11, which breaks the separation check
    # (4 * 4e-2 = 0.16 is above the 0.1375 distance of the wrong variant); waiting for a ruling.
    ("test_sampler.py", "TOPP_TOL"),
}


def is_infinity(node: ast.AST) -> bool:
    """``float("inf")``, ``math.inf``, a name that stands for them (``CUDA_PENDING``)."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "float":
        return any(
            isinstance(a, ast.Constant) and str(a.value).lower() in ("inf", "+inf")
            for a in node.args
        )
    if isinstance(node, ast.Attribute):
        return node.attr == "inf"
    return isinstance(node, ast.Name) and node.id in {"CUDA_PENDING", "inf"}


def table_values(path: pathlib.Path, name: str) -> ast.AST:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return node.value
    raise AssertionError(f"{path.name} defines no table {name}")


CASES = [(file, name) for file, names in TABLES.items() for name in names]


@pytest.mark.parametrize(("file", "name"), CASES, ids=[f"{f}:{n}" for f, n in CASES])
def test_tolerance_table_is_not_infinite(file, name):
    value = table_values(TESTS / file, name)
    infinite = any(is_infinity(node) for node in ast.walk(value))
    if (file, name) in STILL_PENDING:
        assert infinite, f"{name} is measured now: take it off STILL_PENDING"
    else:
        assert not infinite, f"{file}:{name} still holds infinity: set it from its measurement"
