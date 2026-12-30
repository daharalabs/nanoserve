"""Helpers of the golden tests, shared with the real-model server tests.

``checkpoint`` finds a real checkpoint (a missing one fails the test as a setup error with the
download command), ``read_golden`` reads a recorded golden file (a missing one fails with the
record command), ``engine_config`` builds the engine configuration recorded in it, and
``golden_dtype`` names the dtype of each (model, device) file. ``first_difference`` and
``env_differences`` serve the CUDA golden tests. They live here so that no test module imports
another one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from nanoserve.config import EngineConfig, default_dtype
from scripts.record_golden import cuda_env, dtype_name, golden_path

REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN = "Qwen/Qwen3-0.6B"
GEMMA = "google/gemma-3-1b-it"
DTYPE_OF = {"cpu": "float32", "mps": "bfloat16"}  # default_dtype(device) on the Mac
# The dtype of each model on the Kaggle T4 (D13): the CUDA tests and the T4 golden files use it.
# Gemma 3 has been reported to overflow FP16; if the probe's check says so, that one entry
# becomes torch.float32 and nothing else in the tests changes (the --dtype of the recording
# command in scripts/kaggle_run.py changes with it, which test_kaggle_run.py checks, and the
# golden file is recorded again).
T4_DTYPE = {QWEN: torch.float16, GEMMA: torch.float16}
RECORD = "uv run python scripts/record_golden.py --model {model} --device {device}"


def checkpoint(model: str) -> str:
    """The checkpoint directory under ``$MODEL_DIR`` (else ``<repo>/models``); a missing one
    fails the test as a setup error."""
    model_dir = os.environ.get("MODEL_DIR") or str(REPO_ROOT / "models")
    path = os.path.join(model_dir, model.replace("/", "__"))
    if not os.path.isfile(os.path.join(path, "model.safetensors")):
        gated = model == GEMMA
        command = "uv run --env-file .env python" if gated else "uv run python"
        pytest.fail(
            f"the real {model} weights are missing: expected {path}/model.safetensors. "
            f"Download them with: {command} scripts/download_model.py --model {model} "
            f"--model-dir {model_dir}.",
            pytrace=False,
        )
    return path


def golden_dtype(model: str, device: str) -> str:
    """The dtype name in the golden file of ``(model, device)``: the device's default dtype on
    the Mac (``DTYPE_OF``), ``T4_DTYPE`` on cuda."""
    if device == "cuda":
        return dtype_name(T4_DTYPE[model])
    return DTYPE_OF[device]


def read_golden(model: str, device: str) -> dict:
    path = golden_path(model, device, golden_dtype(model, device))
    if not path.is_file():
        pytest.fail(
            f"the golden file {path} is missing. Record it with: "
            + RECORD.format(model=model, device=device),
            pytrace=False,
        )
    return json.loads(path.read_text())


def engine_config(model: str, device: str, golden: dict) -> EngineConfig:
    """The recorded configuration: the stored engine fields, with the device explicit."""
    dtype = getattr(torch, golden["dtype"])
    if device == "cuda":  # a T4 file records the dtype of T4_DTYPE, not a device default (D12)
        assert dtype == T4_DTYPE[model], "the file's dtype is not this model's T4 dtype"
    else:
        assert dtype == default_dtype(device), "the file's dtype is not this device's default dtype"
    return EngineConfig(model=checkpoint(model), device=device, dtype=dtype, **golden["engine"])


def env_differences(golden: dict) -> str:
    """The ``env`` fields of a CUDA golden file that differ from the running host, as text for a
    failure message (``""`` when none differ), so an image or driver change reads as one."""
    host = cuda_env()
    differing = [
        f"{key}: recorded {value!r}, this host {host[key]!r}"
        for key, value in golden.get("env", {}).items()
        if host.get(key) != value
    ]
    return "; ".join(differing)


def first_difference(expected: list[int], actual: list[int]) -> int | None:
    """The first step at which two id lists differ, or ``None`` when they are equal. When one is
    a prefix of the other, the step is the length of the shorter one."""
    for step, (a, b) in enumerate(zip(expected, actual, strict=False)):
        if a != b:
            return step
    return None if len(expected) == len(actual) else min(len(expected), len(actual))
