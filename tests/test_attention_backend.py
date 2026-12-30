"""``attention_backend`` is checked against the device and Triton, at both places that take it.

``build_model`` checks the *resolved* device before the checkpoint is located, and the
constructors check their own ``device`` argument. These tests run on every host: they never
launch a kernel, and where a test needs Triton to look absent or present it patches
``importlib.util.find_spec``, which is what ``_check_attention_backend`` asks.
"""

import importlib.util

import pytest
import torch

import nanoserve.model as model_package
from nanoserve.model import Gemma3ForCausalLM, Qwen3ForCausalLM, build_model
from nanoserve.model.base import _check_attention_backend
from nanoserve.model.loader import load_config, load_weights
from tests.engine_helpers import write_tiny_engine_checkpoint

ARCHS = {"qwen3": Qwen3ForCausalLM, "gemma3": Gemma3ForCausalLM}


@pytest.fixture(scope="module", params=list(ARCHS))
def arch(request):
    return request.param


@pytest.fixture(scope="module")
def checkpoint(arch, tmp_path_factory):
    return write_tiny_engine_checkpoint(tmp_path_factory.mktemp(arch), arch=arch, seed=3)


def construct(arch, path, device, backend):
    config = load_config(path)
    weights = load_weights(path, "cpu", torch.float32)
    return ARCHS[arch](weights, config, device, torch.float32, backend)


def forbid_loading(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the checkpoint was located or loaded")

    monkeypatch.setattr(model_package, "resolve_model_path", forbidden)
    monkeypatch.setattr(model_package, "load_weights", forbidden)


def pretend_triton(monkeypatch, installed):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "triton":
            return object() if installed else None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_triton_backend_needs_cuda(arch, checkpoint, monkeypatch):
    forbid_loading(monkeypatch)
    with pytest.raises(ValueError, match="cuda"):
        build_model(str(checkpoint), device="cpu", dtype=torch.float32, attention_backend="triton")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="cuda"):
        construct(arch, checkpoint, "cpu", "triton")


def test_triton_backend_checks_resolved_device(checkpoint, monkeypatch):
    """``device=None`` is resolved first, and the resolved device is what gets checked."""
    forbid_loading(monkeypatch)
    monkeypatch.setattr(model_package, "resolve_device", lambda device: "cpu")
    with pytest.raises(ValueError, match="cuda"):
        build_model(str(checkpoint), device=None, dtype=torch.float32, attention_backend="triton")


def test_triton_backend_needs_triton(checkpoint, monkeypatch):
    forbid_loading(monkeypatch)
    pretend_triton(monkeypatch, installed=False)
    monkeypatch.setattr(model_package, "resolve_device", lambda device: "cuda")
    with pytest.raises(ImportError, match="triton"):
        build_model(str(checkpoint), device="cuda", dtype=torch.float32, attention_backend="triton")
    with pytest.raises(ImportError, match="triton"):
        _check_attention_backend("triton", "cuda")


def test_triton_backend_accepts_a_cuda_device_string(monkeypatch):
    pretend_triton(monkeypatch, installed=True)
    _check_attention_backend("triton", "cuda")
    _check_attention_backend("triton", "cuda:0")
    _check_attention_backend("reference", "cpu")
    _check_attention_backend("reference", "cuda")


def test_unknown_backend_lists_both(checkpoint, monkeypatch):
    for device in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="'reference' or 'triton'"):
            _check_attention_backend("flash", device)
    forbid_loading(monkeypatch)
    with pytest.raises(ValueError, match="flash.*'reference' or 'triton'"):
        build_model(str(checkpoint), device="cpu", dtype=torch.float32, attention_backend="flash")
