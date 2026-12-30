import math

import numpy as np
import pytest
import torch

from nanoserve import config
from nanoserve.config import EngineConfig, SamplingParams, default_dtype, resolve_device


def _devices(monkeypatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_device_autoselect(monkeypatch, cuda, mps, expected):
    _devices(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device(None) == expected
    assert resolve_device("auto") == expected


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_explicit_unavailable_device_raises(monkeypatch, device):
    _devices(monkeypatch, cuda=False, mps=False)
    with pytest.raises(ValueError, match=f"'{device}' was requested but is not available"):
        resolve_device(device)


def test_explicit_cpu_is_kept_when_accelerators_exist(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=True)
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("bad", ["gpu", "CUDA", "cuda:0", ""])
def test_unknown_device_raises(bad):
    with pytest.raises(ValueError, match="expected one of auto, cuda, mps, cpu"):
        resolve_device(bad)


def test_unknown_device_message_shows_the_value_with_its_type():
    with pytest.raises(ValueError, match=r"unknown device 'gpu'"):
        resolve_device("gpu")
    with pytest.raises(ValueError, match=r"unknown device device\(type='cuda'\)"):
        resolve_device(torch.device("cuda"))


def test_default_dtype_cuda_without_native_bf16_is_fp32(monkeypatch):
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)  # T4, sm75
    assert default_dtype("cuda") is torch.float32
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: True)  # A100, sm80
    assert default_dtype("cuda") is torch.bfloat16


def test_cuda_native_bf16_check_excludes_emulation(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return False

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake)
    assert config._cuda_has_native_bf16() is False
    # torch defaults to including_emulation=True, which would make a T4 report BF16.
    assert seen["including_emulation"] is False


def test_default_dtype_mps_follows_bf16_support(monkeypatch):
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    assert default_dtype("mps") is torch.bfloat16
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: False)
    assert default_dtype("mps") is torch.float32


def test_default_dtype_cpu_and_unknown():
    assert default_dtype("cpu") is torch.float32
    with pytest.raises(ValueError, match="unknown device 'auto'; expected one of cuda, mps, cpu"):
        default_dtype("auto")


@pytest.mark.mps
def test_mps_smoke_with_explicit_device():
    device = resolve_device("mps")
    assert device == "mps"
    _skip_unless_mps_has_bf16()
    # The skip above comes from an inline matmul, not from the cached probe under test. When
    # BF16 works here, R1 requires BF16, so a probe that wrongly returns False fails this line.
    dtype = default_dtype(device)
    assert dtype is torch.bfloat16
    x = torch.randn(8, 8, device=device, dtype=dtype)
    assert torch.isfinite(x @ x).all().item()


def _skip_unless_mps_has_bf16() -> None:
    """Skip when a BF16 matmul on MPS fails, judged without the code under test."""
    try:
        x = torch.ones(2, 2, device="mps", dtype=torch.bfloat16)
        (x @ x).cpu()
    except (RuntimeError, TypeError) as exc:
        pytest.skip(f"this MPS build cannot run a BF16 matmul ({exc}), so R1 correctly picks FP32")


@pytest.mark.mps
def test_real_mps_bf16_probe_agrees_with_an_inline_matmul():
    _skip_unless_mps_has_bf16()
    config._mps_supports_bf16.cache_clear()  # look at the real probe, not an earlier result
    assert config._mps_supports_bf16() is True


ENV_VARS = (
    "MODEL_ID",
    "MODEL_DIR",
    "NANOSERVE_DEVICE",
    "NANOSERVE_BLOCK_SIZE",
    "NANOSERVE_MAX_NUM_SEQS",
    "NANOSERVE_MAX_NUM_BATCHED_TOKENS",
    "NANOSERVE_GPU_MEMORY_UTILIZATION",
    "NANOSERVE_ATTENTION_BACKEND",
)


@pytest.fixture
def cpu_only(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=False)
    for name in ENV_VARS:  # a developer's shell must not leak into these tests
        monkeypatch.delenv(name, raising=False)


def test_engine_config_resolves_auto_on_a_mac(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=True)
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("mps", torch.bfloat16)


def test_engine_config_t4_defaults_to_fp32(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("cuda", torch.float32)


def test_engine_config_keeps_explicit_dtype(cpu_only):
    assert EngineConfig(dtype=torch.bfloat16).dtype is torch.bfloat16
    assert EngineConfig(dtype=torch.float16).device == "cpu"


def test_engine_config_unavailable_device_raises(cpu_only):
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig(device="cuda")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"block_size": 0}, "block_size"),
        ({"max_num_seqs": 0}, "max_num_seqs"),
        ({"block_size": 32, "max_num_batched_tokens": 16}, "max_num_batched_tokens"),
        ({"max_model_len": 0}, "max_model_len"),
        ({"gpu_memory_utilization": 0.0}, "gpu_memory_utilization"),
        ({"gpu_memory_utilization": 1.5}, "gpu_memory_utilization"),
        ({"num_kv_blocks": 0}, "num_kv_blocks"),
        ({"gpu_memory_utilization": math.nan}, "gpu_memory_utilization"),
        ({"preemption_mode": "swap"}, "not implemented"),  # R3
        ({"preemption_mode": "bogus"}, "preemption_mode must be 'recompute', got 'bogus'"),
        ({"attention_backend": "flash"}, "attention_backend"),
        ({"attention_backend": "triton"}, "needs device 'cuda'"),  # R4; resolved device is cpu
        ({"dtype": torch.float64}, "dtype"),
        ({"dtype": "bfloat16"}, "got 'bfloat16'"),
        # Integer fields reject bool, non-integer numbers, and strings, all as ValueError.
        ({"block_size": True}, "block_size must be an integer"),
        ({"block_size": 16.0}, "block_size must be an integer"),
        ({"block_size": "16"}, "block_size must be an integer"),
        ({"block_size": torch.tensor(16)}, "block_size must be an integer"),
        ({"max_num_seqs": 2.5}, "max_num_seqs must be an integer"),
        ({"max_num_batched_tokens": False}, "max_num_batched_tokens must be an integer"),
        ({"max_model_len": 1.5}, "max_model_len must be an integer"),
        ({"num_kv_blocks": True}, "num_kv_blocks must be an integer"),
        ({"seed": 1.5}, "seed must be an integer"),
        ({"seed": "abc"}, "seed must be an integer"),
        ({"seed": True}, "seed must be an integer"),
        ({"seed": None}, "seed must be an integer"),
        # What torch.Generator.manual_seed accepts is -2**63 up to 2**64 - 1.
        ({"seed": 2**70}, "seed must be between"),
        ({"seed": 2**64}, "seed must be between"),
        ({"seed": -(2**63) - 1}, "seed must be between"),
        ({"gpu_memory_utilization": "0.9"}, "gpu_memory_utilization must be a number"),
        ({"gpu_memory_utilization": True}, "gpu_memory_utilization must be a number"),
        ({"gpu_memory_utilization": None}, "gpu_memory_utilization must be a number"),
        ({"enable_preemption": "no"}, "enable_preemption must be a bool"),
        ({"enable_preemption": 1}, "enable_preemption must be a bool"),
        ({"enable_preemption": None}, "enable_preemption must be a bool"),
    ],
)
def test_engine_config_rejects_invalid(cpu_only, kwargs, match):
    with pytest.raises(ValueError, match=match):
        EngineConfig(**kwargs)


def test_engine_config_accepts_numpy_integers_and_stores_plain_ints(cpu_only):
    cfg = EngineConfig(block_size=np.int64(16), max_num_seqs=np.int32(4), seed=np.int64(7))
    assert (cfg.block_size, cfg.max_num_seqs, cfg.seed) == (16, 4, 7)
    assert all(type(v) is int for v in (cfg.block_size, cfg.max_num_seqs, cfg.seed))


def test_engine_config_seed_range_matches_torch_generator(cpu_only):
    # Every accepted seed must also be accepted by manual_seed, and the first rejected one
    # on each side must be rejected by both.
    generator = torch.Generator()
    for seed in (-(2**63), -1, 0, 2**63, 2**64 - 1):
        assert EngineConfig(seed=seed).seed == seed
        generator.manual_seed(seed)
    for seed in (-(2**63) - 1, 2**64):
        with pytest.raises(ValueError, match="seed must be between"):
            EngineConfig(seed=seed)
        with pytest.raises(ValueError, match="Overflow"):
            generator.manual_seed(seed)


def test_from_env_reads_variables(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "32")
    monkeypatch.setenv("NANOSERVE_DEVICE", "cpu")
    monkeypatch.setenv("NANOSERVE_GPU_MEMORY_UTILIZATION", "0.5")
    cfg = EngineConfig.from_env(max_num_seqs=4)
    assert (cfg.block_size, cfg.device, cfg.gpu_memory_utilization, cfg.max_num_seqs) == (
        32,
        "cpu",
        0.5,
        4,
    )


def test_from_env_overrides_are_validated(cpu_only):
    with pytest.raises(ValueError, match="block_size"):
        EngineConfig.from_env(block_size=0)
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig.from_env(device="cuda")
    with pytest.raises(TypeError):
        EngineConfig.from_env(no_such_field=1)


def test_from_env_bad_number_names_the_variable(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_MAX_NUM_SEQS", "many")
    with pytest.raises(ValueError, match="NANOSERVE_MAX_NUM_SEQS must be an integer"):
        EngineConfig.from_env()


def test_from_env_says_integer_for_int_variables_and_number_for_floats(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "16.0")
    with pytest.raises(ValueError, match="NANOSERVE_BLOCK_SIZE must be an integer, got '16.0'"):
        EngineConfig.from_env()
    monkeypatch.delenv("NANOSERVE_BLOCK_SIZE")
    monkeypatch.setenv("NANOSERVE_GPU_MEMORY_UTILIZATION", "high")
    with pytest.raises(ValueError, match="NANOSERVE_GPU_MEMORY_UTILIZATION must be a number"):
        EngineConfig.from_env()


def test_sampling_params_greedy():
    assert SamplingParams().is_greedy is False
    assert SamplingParams(temperature=0.0).is_greedy is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": math.nan}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.01}, "top_p"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": -2}, "top_k"),
        ({"top_k": 2.5}, "top_k must be an integer"),
        ({"top_k": True}, "top_k must be an integer"),
        ({"top_k": 2**70}, "top_k must be at most"),  # would overflow an int64 tensor
        ({"top_k": 2**63}, "top_k must be at most"),
        ({"max_tokens": 1.5}, "max_tokens must be an integer"),
        ({"max_tokens": True}, "max_tokens must be an integer"),
        ({"stop": "\n"}, "stop"),  # a bare string would become per-character stops
        ({"stop": [""]}, "stop"),
        ({"stop_token_ids": [-1]}, "stop_token_ids"),
        ({"stop_token_ids": [True]}, "stop_token_ids"),
        # Wrong-type numbers raise ValueError naming the field, not a bare TypeError.
        ({"temperature": "0.7"}, "temperature must be a number"),
        ({"temperature": None}, "temperature must be a number"),
        ({"temperature": True}, "temperature must be a number"),
        ({"top_p": None}, "top_p must be a number"),
        ({"top_p": "0.9"}, "top_p must be a number"),
        ({"top_p": False}, "top_p must be a number"),
        ({"ignore_eos": "no"}, "ignore_eos must be a bool"),
        ({"ignore_eos": 0}, "ignore_eos must be a bool"),
        ({"ignore_eos": None}, "ignore_eos must be a bool"),
        # The seed feeds torch.Generator.manual_seed, which rejects all of these.
        ({"seed": 1.5}, "seed must be an integer"),
        ({"seed": "abc"}, "seed must be an integer"),
        ({"seed": True}, "seed must be an integer"),
        ({"seed": 2**70}, "seed must be between"),
        ({"seed": -(2**63) - 1}, "seed must be between"),
        # Token ids are non-negative and must fit an int64 tensor.
        ({"stop_token_ids": [2**63]}, "stop_token_ids"),
        ({"stop_token_ids": [1.0]}, "stop_token_ids"),
        ({"stop_token_ids": [np.bool_(True)]}, "stop_token_ids"),
        ({"stop_token_ids": [torch.tensor(3)]}, "stop_token_ids"),  # has __index__, is no int
        ({"stop_token_ids": [torch.tensor(True)]}, "stop_token_ids"),  # must not pass as an int
        ({"stop_token_ids": 5}, "stop_token_ids"),
        ({"max_tokens": torch.tensor(8)}, "max_tokens must be an integer"),
        ({"seed": torch.tensor(True)}, "seed must be an integer"),
    ],
)
def test_sampling_params_reject_invalid(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SamplingParams(**kwargs)


def test_sampling_params_seed_range_matches_torch_generator():
    generator = torch.Generator()
    for seed in (None, -(2**63), -1, 0, 2**63, 2**64 - 1):
        assert SamplingParams(seed=seed).seed == seed
        if seed is not None:
            generator.manual_seed(seed)
    assert SamplingParams(top_k=2**63 - 1).top_k == 2**63 - 1  # the largest int64


def test_sampling_params_accept_integer_like_values_and_numpy_scalars():
    class MyInt(int):
        pass

    params = SamplingParams(max_tokens=np.int64(8), top_k=MyInt(5), seed=np.int64(3))
    assert (params.max_tokens, params.top_k, params.seed) == (8, 5, 3)
    assert all(type(v) is int for v in (params.max_tokens, params.top_k, params.seed))
    assert SamplingParams(temperature=np.float32(0.5), top_p=np.float64(0.9)).top_p == 0.9
    ids = SamplingParams(stop_token_ids=[np.int64(2), MyInt(7), 2**63 - 1]).stop_token_ids
    assert ids == [2, 7, 2**63 - 1]
    assert all(type(i) is int for i in ids)


def test_engine_config_triton_is_accepted_on_cuda(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: True)
    assert EngineConfig(attention_backend="triton").attention_backend == "triton"


def test_from_env_empty_means_default_and_overrides_win(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "")
    monkeypatch.setenv("NANOSERVE_MAX_NUM_SEQS", "8")
    cfg = EngineConfig.from_env(max_num_seqs=4)
    assert (cfg.block_size, cfg.max_num_seqs) == (16, 4)


def test_from_env_bad_env_value_is_validated(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_ATTENTION_BACKEND", "flash")
    with pytest.raises(ValueError, match="attention_backend"):
        EngineConfig.from_env()


@pytest.mark.cuda
def test_default_dtype_on_t4_is_float32():
    # The T4 (capability 7.5) has no native BF16; is_bf16_supported() alone would say True
    # because it counts emulation (see _cuda_has_native_bf16).
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("not a T4")
    assert default_dtype("cuda") is torch.float32
