import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLOCKED = ("triton", "flash_attn", "flashinfer", "vllm")
SCRIPT = """
import importlib, pkgutil, sys
for name in {blocked!r}:
    sys.modules[name] = None  # any `import <name>` now raises ImportError
import torch
import nanoserve
for info in pkgutil.walk_packages(nanoserve.__path__, "nanoserve."):
    importlib.import_module(info.name)
assert not torch.cuda.is_initialized(), "importing nanoserve initialized CUDA"
"""


def test_import_without_triton():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(blocked=BLOCKED)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# Triton is not blocked here, so this checks the real condition on a CUDA host: nothing in the
# package imports it or touches CUDA at import time (it is imported inside the first launch).
CUDA_SCRIPT = """
import importlib, pkgutil, sys
import torch
assert torch.cuda.is_available()
import nanoserve
for info in pkgutil.walk_packages(nanoserve.__path__, "nanoserve."):
    importlib.import_module(info.name)
assert not torch.cuda.is_initialized(), "importing nanoserve initialized CUDA"
assert "triton" not in sys.modules, "importing nanoserve imported triton"
"""


@pytest.mark.cuda
def test_import_does_not_initialize_cuda_on_cuda():
    proc = subprocess.run(
        [sys.executable, "-c", CUDA_SCRIPT],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_triton_launches_on_this_gpu(dtype):
    from tests.cuda_helpers import add_with_triton

    a = torch.arange(1000, device="cuda", dtype=dtype)
    b = torch.ones(1000, device="cuda", dtype=dtype)
    assert torch.equal(add_with_triton(a, b), a + b)
