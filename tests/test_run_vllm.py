"""The vLLM runner: the argv, the startup log, the stamp, the shared server stop path (S11, Task 4).

vLLM cannot run here, so a throwaway child stands in for it: a script that prints the startup
lines (the ones the tests below document as UNVERIFIED against vLLM 0.36.0), records the argv it
was given, and serves ``tests.bench_helpers.FakeBench`` with an empty 200 on ``/health`` as vLLM
does. ``venv_python`` is a one-line shell wrapper that runs that script, so the argv the runner
builds is the argv the child sees. The shared stop path is tested with a fake process that records
the signals sent to its group, and once with a real child that ignores SIGTERM.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import signal
import stat
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

import pytest

from bench import pins, run_ours, run_vllm
from bench.report import load_results
from bench.sweep import run_sweep
from bench.workloads.sharegpt import WorkItem, workload_meta
from tests.bench_helpers import FakeBench
from tests.server_helpers import UvicornServer, within

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sharegpt_fixture.json"

# UNVERIFIED against vLLM 0.36.0 (the dry run on the A100 will verify): the shape of the lines
# vLLM prints at startup, written from the log format of earlier V1 releases. Only three facts
# are read from them: the resolved dtype, the KV cache size in tokens and the KV memory in GiB.
SAMPLE_LOG = textwrap.dedent(
    """\
    INFO 12-30 10:00:01 [utils.py:253] non-default args: {'model': 'Qwen/Qwen3-0.6B', 'port': 8001}
    INFO 12-30 10:00:09 [config.py:1234] Using max model len 40960
    INFO 12-30 10:00:12 [core.py:77] Initializing a V1 LLM engine (v0.36.0) with config: model='Qwen/Qwen3-0.6B', speculative_config=None, tokenizer='Qwen/Qwen3-0.6B', skip_tokenizer_init=False, tokenizer_mode=auto, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=40960, download_dir=None, load_format=auto, tensor_parallel_size=1, kv_cache_dtype=auto, seed=0, served_model_name=Qwen/Qwen3-0.6B, enable_prefix_caching=True
    INFO 12-30 10:00:40 [gpu_worker.py:200] Available KV cache memory: 28.12 GiB
    INFO 12-30 10:00:40 [kv_cache_utils.py:900] GPU KV cache size: 263,296 tokens
    INFO 12-30 10:00:40 [kv_cache_utils.py:904] Maximum concurrency for 40,960 tokens per request: 6.43x
    INFO 12-30 10:01:20 [gpu_model_runner.py:3000] Graph capturing finished in 38 secs, took 0.45 GiB
    INFO:     Application startup complete.
    """
)


def sample_log(dtype: str = "torch.bfloat16") -> str:
    return SAMPLE_LOG.replace("dtype=torch.bfloat16", f"dtype={dtype}")


VENV_INFO = {"vllm_version": pins.VLLM_VERSION, "torch": "2.14.0+cu129", "cuda": "12.9"}


# --- the argv ----------------------------------------------------------------------------------


def test_vllm_argv_has_exactly_the_matched_flags():
    argv = run_vllm.vllm_argv(
        "Qwen/Qwen3-0.6B",
        8001,
        max_model_len=40960,
        gpu_memory_utilization=0.9,
        venv_python="/opt/vllm-venv/bin/python",
    )
    assert argv == [
        "/opt/vllm-venv/bin/python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        "Qwen/Qwen3-0.6B",
        "--port",
        "8001",
        "--max-model-len",
        "40960",
        "--gpu-memory-utilization",
        "0.9",
    ]
    flags = {part for part in argv if part.startswith("--")}
    assert flags == {"--model", "--port", "--max-model-len", "--gpu-memory-utilization"}


def test_the_matched_settings_are_the_pins():
    assert run_vllm.DEFAULT_MAX_MODEL_LEN == pins.MAX_MODEL_LEN
    assert run_vllm.DEFAULT_GPU_MEMORY_UTILIZATION == pins.GPU_MEMORY_UTILIZATION


def test_the_startup_timeout_is_900_seconds_for_the_first_compile():
    assert run_vllm.VLLM_STARTUP_TIMEOUT_S == 900


# --- the startup log -----------------------------------------------------------------------------


def test_the_sample_log_gives_dtype_and_kv_capacity():
    info = run_vllm.parse_startup_log(SAMPLE_LOG)
    assert info.dtype == "torch.bfloat16"
    assert info.kv_cache_tokens == 263296
    assert info.kv_cache_gib == 28.12


@pytest.mark.parametrize(
    "written, expected",
    [
        ("torch.bfloat16", "torch.bfloat16"),
        ("torch.float16", "torch.float16"),
        ("torch.float32", "torch.float32"),
        ("bfloat16", "torch.bfloat16"),
        ("float16", "torch.float16"),
        ("half", "torch.float16"),
        ("float32", "torch.float32"),
        ("float", "torch.float32"),
        ("'torch.bfloat16'", "torch.bfloat16"),
    ],
)
def test_vllms_dtype_is_translated_to_nanoserves_str_of_a_torch_dtype(written, expected):
    assert run_vllm.parse_startup_log(sample_log(written)).dtype == expected


def test_a_dtype_that_is_not_resolved_fails_and_so_does_a_missing_one():
    for text in (sample_log("auto"), "INFO nothing about the model here\n", ""):
        with pytest.raises(run_vllm.StampError, match="dtype"):
            run_vllm.parse_startup_log(text)


@pytest.mark.parametrize("written", ["float8_e4m3fn", "torch.int8", "bf16", "BF16", "Bfloat16"])
def test_an_unrecognised_dtype_name_fails_instead_of_passing_through(written):
    with pytest.raises(run_vllm.StampError, match="dtype"):
        run_vllm.parse_startup_log(sample_log(written))


def test_a_log_that_names_two_different_dtypes_fails():
    text = sample_log() + sample_log("torch.float16")
    with pytest.raises(run_vllm.StampError, match="dtype"):
        run_vllm.parse_startup_log(text)


def test_the_same_dtype_named_twice_is_fine_and_other_dtype_settings_are_not_read():
    text = SAMPLE_LOG + "INFO again: dtype=torch.bfloat16, kv_cache_dtype=torch.float16\n"
    assert run_vllm.parse_startup_log(text).dtype == "torch.bfloat16"
    # kv_cache_dtype and similar names are not the model's dtype
    only_kv = "INFO config: kv_cache_dtype=torch.float16, quant_dtype=float8\n"
    with pytest.raises(run_vllm.StampError):
        run_vllm.parse_startup_log(only_kv)


def test_the_kv_capacity_is_best_effort():
    without = "\n".join(line for line in SAMPLE_LOG.splitlines() if "KV cache" not in line)
    info = run_vllm.parse_startup_log(without)
    assert info.dtype == "torch.bfloat16"
    assert info.kv_cache_tokens is None and info.kv_cache_gib is None


def test_ansi_colour_codes_in_the_log_do_not_hide_the_dtype():
    coloured = SAMPLE_LOG.replace("dtype=", "\x1b[0mdtype=")
    assert run_vllm.parse_startup_log(coloured).dtype == "torch.bfloat16"


# --- the stamp -------------------------------------------------------------------------------------


def build(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "log_text": SAMPLE_LOG,
        "argv": ["/opt/vllm-venv/bin/python", "-m", "x", "--port", "1"],
        "venv_info": VENV_INFO,
        "max_model_len": 40960,
        "gpu_memory_utilization": 0.9,
        **overrides,
    }
    return run_vllm.build_stamp(**kwargs)


def test_the_stamp_holds_the_d13_fields():
    stamp = build()
    assert set(stamp) == {"engine", "env"}
    engine = stamp["engine"]
    assert engine["dtype"] == "torch.bfloat16"
    assert engine["max_model_len"] == 40960
    assert engine["gpu_memory_utilization"] == 0.9
    assert engine["argv"] == ["/opt/vllm-venv/bin/python", "-m", "x", "--port", "1"]
    assert engine["vllm_version"] == pins.VLLM_VERSION
    assert engine["torch"] == "2.14.0+cu129"
    assert engine["torch_cuda"] == "12.9"
    assert engine["kv_cache_tokens"] == 263296
    assert engine["kv_cache_gib"] == 28.12
    assert stamp["env"]["vllm"] == pins.VLLM_VERSION
    assert stamp["env"]["torch"] == "2.14.0+cu129"
    json.dumps(stamp, allow_nan=False)  # strict JSON, so --stamp-json and the result can hold it


def test_the_kv_capacity_may_be_none_but_the_dtype_never_is():
    stamp = build(log_text="INFO dtype=torch.float16\n")
    assert stamp["engine"]["kv_cache_tokens"] is None
    assert stamp["engine"]["kv_cache_gib"] is None
    assert stamp["engine"]["dtype"] == "torch.float16"
    with pytest.raises(run_vllm.StampError):
        build(log_text="INFO no dtype here\n")


@pytest.mark.parametrize("dtype", ["torch.bfloat16", "torch.float16", "torch.float32"])
def test_the_dtype_is_written_exactly_as_str_of_a_torch_dtype(dtype):
    """``headline_ratio`` compares the string: ``auto``, ``bfloat16`` or ``BF16`` are never written."""
    written = build(log_text=sample_log(dtype))["engine"]["dtype"]
    assert written == dtype
    assert written in {"torch.bfloat16", "torch.float16", "torch.float32"}


def test_the_dtype_form_is_nanoserves_str_of_the_torch_dtype():
    import torch

    assert build()["engine"]["dtype"] == str(torch.bfloat16)
    assert build(log_text=sample_log("half"))["engine"]["dtype"] == str(torch.float16)
    assert build(log_text=sample_log("float"))["engine"]["dtype"] == str(torch.float32)


def test_the_stamp_has_no_attention_backend_key():
    """Its presence would make the pair not comparable with nanoserve's triton."""
    log_with_backend = SAMPLE_LOG + "INFO [cuda.py:300] Using Flash Attention backend on V1\n"
    stamp = build(log_text=log_with_backend)
    assert "attention_backend" not in stamp["engine"]
    assert "attention_backend" not in stamp["env"]


def test_extra_env_is_merged_but_cannot_replace_a_measured_key():
    stamp = build(env_extra={"cpu": 8, "memory_mib": 32768, "gpu_name": "NVIDIA A100-SXM4-40GB"})
    assert stamp["env"]["cpu"] == 8 and stamp["env"]["gpu_name"] == "NVIDIA A100-SXM4-40GB"
    with pytest.raises(run_vllm.StampError, match="vllm"):
        build(env_extra={"vllm": "9.9.9"})


def test_a_venv_with_another_vllm_version_fails():
    with pytest.raises(run_vllm.StampError, match="0.36.0"):
        build(venv_info={**VENV_INFO, "vllm_version": "0.35.9"})


def test_the_stamp_travels_through_the_stamp_json_loader(tmp_path):
    path = tmp_path / "stamp.json"
    path.write_text(json.dumps(build()), encoding="utf-8")
    assert run_ours.load_stamp(path) == build()


def test_the_stamp_pair_with_a_nanoserve_result_is_comparable_in_dtype():
    """A result written with this stamp gives a ratio against a nanoserve one (same dtype form)."""
    from bench.report import headline_ratio

    def result(engine: str, server: dict[str, Any]) -> dict[str, Any]:
        return {
            "engine": engine,
            "hardware": "NVIDIA A100-SXM4-40GB",
            "workload": {"workload_sha256": "w"},
            "slo": {"ttft_ms": 2000.0, "tpot_ms": 200.0},
            "request": {"endpoint": "/v1/completions"},
            "points": [{"request_rate": 1.0}],
            "seed": 0,
            "warmup": 4,
            "model_label": "m",
            "client_settings": {"request_timeout_s": 600.0},
            "server": server,
            "headline": {"throughput_at_slo": {"output_throughput": 10.0}},
        }

    ours = result(
        "nanoserve", {"engine": {"dtype": "torch.bfloat16", "attention_backend": "triton"}}
    )
    theirs = result("vllm", build())
    ratio, reason = headline_ratio(ours, theirs)
    assert reason == "" and ratio == 1.0


def test_the_venv_probe_reads_versions_in_a_subprocess_and_names_a_missing_vllm():
    with pytest.raises(run_vllm.StampError, match="vllm"):
        run_vllm.probe_venv(sys.executable)  # this environment has torch but no vllm
    with pytest.raises(run_vllm.StampError, match="venv"):
        run_vllm.probe_venv("/nonexistent/venv/bin/python")


# --- the stand-in for vLLM -----------------------------------------------------------------------

FAKE_VLLM = textwrap.dedent(
    """
    import json, os, subprocess, sys
    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route
    from tests.bench_helpers import FakeBench

    argv = sys.argv[1:]
    with open(os.environ["FAKE_ARGV_FILE"], "w") as handle:
        json.dump(argv, handle)
    port = int(argv[argv.index("--port") + 1])
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["FAKE_PIDFILE"], "w") as handle:
        json.dump({"server": os.getpid(), "grandchild": grandchild.pid}, handle)
    print(os.environ["FAKE_LOG"], flush=True)
    app = Starlette(
        routes=[
            Route("/health", lambda request: Response(status_code=200)),  # vLLM: empty 200
            Mount("/", app=FakeBench().app),
        ]
    )
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    """
)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_gone(pid: int, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return not alive(pid)


@pytest.fixture
def fake_vllm(tmp_path, monkeypatch):
    """A ``venv_python`` that runs the stand-in; returns it with the files the child writes."""
    script = tmp_path / "fake_vllm.py"
    script.write_text(FAKE_VLLM)
    wrapper = tmp_path / "venv-python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("FAKE_ARGV_FILE", str(tmp_path / "argv.json"))
    monkeypatch.setenv("FAKE_PIDFILE", str(tmp_path / "pids.json"))
    monkeypatch.setenv("FAKE_LOG", SAMPLE_LOG)
    monkeypatch.setattr(run_vllm, "probe_venv", lambda venv_python: dict(VENV_INFO))
    monkeypatch.setattr(run_ours, "STARTUP_POLL_S", 0.05)
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    return wrapper


def serve(tmp_path: pathlib.Path, wrapper: pathlib.Path, **extra: Any):
    return run_vllm.serve_vllm(
        "Qwen/Qwen3-0.6B",
        run_ours.free_port(),
        max_model_len=40960,
        gpu_memory_utilization=0.9,
        venv_python=str(wrapper),
        log_path=tmp_path / "vllm.log",
        startup_timeout=60.0,
        **extra,
    )


def test_serve_vllm_starts_the_child_with_the_matched_flags_and_stamps_it(tmp_path, fake_vllm):
    with serve(tmp_path, fake_vllm) as server:
        argv = json.loads((tmp_path / "argv.json").read_text())
        assert argv == [
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--port",
            str(server.port),
            "--max-model-len",
            "40960",
            "--gpu-memory-utilization",
            "0.9",
        ]
        assert server.argv == [str(fake_vllm), *argv]
        assert server.base_url == f"http://127.0.0.1:{server.port}"
        assert server.stamp["engine"]["dtype"] == "torch.bfloat16"
        assert server.stamp["engine"]["argv"] == server.argv
        pids = json.loads((tmp_path / "pids.json").read_text())
        assert alive(pids["server"]) and alive(pids["grandchild"])
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])
    assert "dtype=torch.bfloat16" in (tmp_path / "vllm.log").read_text()


def test_serve_vllm_fails_and_stops_the_child_when_the_dtype_cannot_be_read(
    tmp_path, fake_vllm, monkeypatch
):
    monkeypatch.setenv("FAKE_LOG", "INFO the model config line is missing\n")
    with pytest.raises(run_vllm.StampError, match="dtype"), serve(tmp_path, fake_vllm):
        raise AssertionError("the run went on without a resolved dtype")
    pids = json.loads((tmp_path / "pids.json").read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])


def test_serve_vllm_refuses_a_busy_port_before_starting(tmp_path, fake_vllm):
    busy_server = UvicornServer(FakeBench().app)
    with (
        busy_server as busy,
        pytest.raises(run_ours.ServerError, match=str(busy.port)),
        run_vllm.serve_vllm(
            "m",
            busy.port,
            max_model_len=1,
            gpu_memory_utilization=0.5,
            venv_python=str(fake_vllm),
            log_path=tmp_path / "vllm.log",
        ),
    ):
        pass
    assert not (tmp_path / "pids.json").exists()


# --- the command line -----------------------------------------------------------------------------------


def cli(tmp_path: pathlib.Path, wrapper: pathlib.Path, *extra: str) -> list[str]:
    return [
        "--serve",
        "Qwen/Qwen3-0.6B",
        "--venv-python",
        str(wrapper),
        "--hardware",
        "NVIDIA A100-SXM4-40GB",
        "--dataset-path",
        str(FIXTURE),
        "--dataset-sha256",
        "none",
        "--num-requests",
        "2",
        "--rates",
        "inf",
        "--warmup",
        "1",
        "--out-dir",
        str(tmp_path / "out"),
        "--server-log",
        str(tmp_path / "vllm.log"),
        "--health-interval",
        "0.05",
        "--model-label",
        "label x",
        "--startup-timeout",
        "60",
        *extra,
    ]


def test_the_command_writes_a_vllm_result_with_the_stamp(tmp_path, fake_vllm, capsys):
    code = run_vllm.main(cli(tmp_path, fake_vllm))
    out = capsys.readouterr()
    assert code == 0, out.err
    files = list((tmp_path / "out").glob("*.json"))
    assert [f.name for f in files] == ["vllm__nvidia-a100-sxm4-40gb__label-x__sharegpt.json"]
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["engine"] == "vllm"
    assert data["hardware"] == "NVIDIA A100-SXM4-40GB"
    engine = data["server"]["engine"]
    assert engine["dtype"] == "torch.bfloat16"
    assert engine["max_model_len"] == pins.MAX_MODEL_LEN
    assert engine["gpu_memory_utilization"] == pins.GPU_MEMORY_UTILIZATION
    assert engine["vllm_version"] == pins.VLLM_VERSION
    assert engine["torch"] == VENV_INFO["torch"] and engine["torch_cuda"] == VENV_INFO["cuda"]
    assert engine["kv_cache_tokens"] == 263296
    assert "attention_backend" not in engine
    assert data["server_env_overrides"] is None
    assert load_results(tmp_path / "out")
    assert "rate inf" in out.out and "2/2 ok" in out.out
    pids = json.loads((tmp_path / "pids.json").read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])


def test_the_matched_flags_default_to_the_pins_and_are_overridable(tmp_path, fake_vllm, capsys):
    args = cli(tmp_path, fake_vllm, "--max-model-len", "2048", "--gpu-memory-utilization", "0.5")
    assert run_vllm.main(args) == 0, capsys.readouterr().err
    argv = json.loads((tmp_path / "argv.json").read_text())
    assert argv[argv.index("--max-model-len") + 1] == "2048"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.5"
    data = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert data["server"]["engine"]["max_model_len"] == 2048
    assert data["server"]["engine"]["gpu_memory_utilization"] == 0.5


def test_shared_sweep_flags_reach_the_sweep(tmp_path, fake_vllm, capsys):
    """The workload, resume, overwrite and checkpoint flags are the ones of ``bench.run_ours``."""
    sizes = ["--workload", "fixed_len", "--prompt-tokens", "5", "--output-tokens", "3"]
    ckpt = ["--checkpoint-dir", str(tmp_path / "ckpt")]
    assert run_vllm.main(cli(tmp_path, fake_vllm, *sizes, *ckpt)) == 0, capsys.readouterr().err
    assert [f.name for f in (tmp_path / "out").glob("*.json")] == [
        "vllm__nvidia-a100-sxm4-40gb__label-x__fixed-len.json"
    ]
    assert (
        tmp_path / "ckpt" / "vllm__nvidia-a100-sxm4-40gb__label-x__fixed-len.partial.json"
    ).exists()
    # the final file exists: a second run is refused unless --overwrite
    capsys.readouterr()
    assert run_vllm.main(cli(tmp_path, fake_vllm, *sizes, *ckpt)) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert run_vllm.main(cli(tmp_path, fake_vllm, *sizes, *ckpt, "--overwrite")) == 0


def test_hardware_is_required(tmp_path, fake_vllm, capsys):
    args = cli(tmp_path, fake_vllm)
    at = args.index("--hardware")
    without = args[:at] + args[at + 2 :]
    with pytest.raises(SystemExit) as stopped:
        run_vllm.main(without)
    assert stopped.value.code == 2
    assert "--hardware" in capsys.readouterr().err
    assert not (tmp_path / "pids.json").exists()  # nothing was started


@pytest.mark.parametrize("label", ["", "   "])
def test_a_blank_hardware_label_is_refused_and_nothing_starts(tmp_path, fake_vllm, capsys, label):
    args = cli(tmp_path, fake_vllm)
    args[args.index("--hardware") + 1] = label
    assert run_vllm.main(args) == 1
    assert "--hardware" in capsys.readouterr().err
    assert not (tmp_path / "pids.json").exists()


def test_the_command_fails_when_the_dtype_cannot_be_read(tmp_path, fake_vllm, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_LOG", sample_log("auto"))
    assert run_vllm.main(cli(tmp_path, fake_vllm)) == 1
    assert "dtype" in capsys.readouterr().err
    assert list((tmp_path / "out").glob("*.json")) == []
    pids = json.loads((tmp_path / "pids.json").read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])


def test_the_command_refuses_a_stamp_file_and_a_base_url(tmp_path, fake_vllm):
    for flag, value in (
        ("--stamp-json", "x.json"),
        ("--base-url", "http://x"),
        ("--engine", "vllm"),
    ):
        with pytest.raises(SystemExit) as stopped:
            run_vllm.main([*cli(tmp_path, fake_vllm), flag, value])
        assert stopped.value.code == 2  # not a flag of this command: the stamp is built, not given


def test_env_json_adds_the_modal_resources_to_the_env_stamp(tmp_path, fake_vllm, capsys):
    extra = tmp_path / "env.json"
    extra.write_text(json.dumps({"cpu": 8, "memory_mib": 32768}), encoding="utf-8")
    assert run_vllm.main(cli(tmp_path, fake_vllm, "--env-json", str(extra))) == 0
    data = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert data["server"]["env"]["cpu"] == 8 and data["server"]["env"]["memory_mib"] == 32768
    assert data["server"]["env"]["vllm"] == pins.VLLM_VERSION


def test_env_json_must_be_an_object(tmp_path, fake_vllm, capsys):
    bad = tmp_path / "env.json"
    bad.write_text("[1]", encoding="utf-8")
    assert run_vllm.main(cli(tmp_path, fake_vllm, "--env-json", str(bad))) == 1
    assert "--env-json" in capsys.readouterr().err
    assert not (tmp_path / "pids.json").exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_the_command_stops_the_vllm_group(tmp_path, fake_vllm, sig):
    """The signal handling is the one of ``bench.run_ours``: the whole group of the child dies."""
    driver = textwrap.dedent(
        """
        import asyncio, os, sys
        from bench import pins, run_ours, run_vllm

        run_ours.tokenizer_encoder = lambda model: str.split
        run_vllm.probe_venv = lambda venv_python: {
            "vllm_version": pins.VLLM_VERSION, "torch": "2", "cuda": "12"
        }

        async def hang(*args, **kwargs):
            print("SWEEP STARTED", flush=True)
            await asyncio.sleep(600)

        run_ours.run_sweep = hang
        sys.exit(run_vllm.main(sys.argv[1:]))
        """
    )
    (tmp_path / "driver.py").write_text(driver)
    out_path = tmp_path / "driver.out"
    with open(out_path, "w") as stdout:
        proc = subprocess.Popen(
            [sys.executable, str(tmp_path / "driver.py"), *cli(tmp_path, fake_vllm)],
            cwd=ROOT,
            env=os.environ.copy(),
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 60
        while "SWEEP STARTED" not in out_path.read_text() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert "SWEEP STARTED" in out_path.read_text(), out_path.read_text()
        proc.send_signal(sig)
        assert proc.wait(30) == 128 + sig
        pids = json.loads((tmp_path / "pids.json").read_text())
        assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)


# --- checks that run before anything is spawned ------------------------------------------------------

DRIFTED = {**VENV_INFO, "vllm_version": "0.35.9"}


def forbid_spawn(monkeypatch) -> list[Any]:
    """Replace the process starter of ``serve_vllm`` by one that fails the test when it is called."""
    calls: list[Any] = []

    def spawn(*args: Any, **kwargs: Any):
        calls.append((args, kwargs))
        raise AssertionError("a process was started before the checks passed")

    monkeypatch.setattr(run_vllm, "serve_process", spawn)
    return calls


def test_a_drifted_vllm_venv_is_refused_before_anything_is_spawned(
    tmp_path, fake_vllm, monkeypatch
):
    calls = forbid_spawn(monkeypatch)
    monkeypatch.setattr(run_vllm, "probe_venv", lambda venv_python: dict(DRIFTED))
    with pytest.raises(run_vllm.StampError) as caught, serve(tmp_path, fake_vllm):
        raise AssertionError("vLLM was started")
    assert "0.35.9" in str(caught.value) and pins.VLLM_VERSION in str(caught.value)
    assert calls == []
    assert not (tmp_path / "pids.json").exists()
    assert not (tmp_path / "vllm.log").exists()


def test_the_command_refuses_a_drifted_vllm_venv_before_it_starts_vllm(
    tmp_path, fake_vllm, monkeypatch, capsys
):
    monkeypatch.setattr(run_vllm, "probe_venv", lambda venv_python: dict(DRIFTED))
    assert run_vllm.main(cli(tmp_path, fake_vllm)) == 1
    err = capsys.readouterr().err
    assert "0.35.9" in err and pins.VLLM_VERSION in err
    assert not (tmp_path / "pids.json").exists()
    assert list((tmp_path / "out").glob("*.json")) == []


def test_an_env_json_key_the_runner_measures_is_refused_before_anything_starts(
    tmp_path, fake_vllm, capsys
):
    clash = tmp_path / "env.json"
    clash.write_text(json.dumps({"cpu": 8, "torch_cuda": "12.9"}), encoding="utf-8")
    assert run_vllm.main(cli(tmp_path, fake_vllm, "--env-json", str(clash))) == 1
    assert "torch_cuda" in capsys.readouterr().err
    assert not (tmp_path / "pids.json").exists()  # vLLM never started


def test_check_arguments_refuses_an_env_json_that_replaces_a_measured_key(tmp_path, fake_vllm):
    clash = tmp_path / "env.json"
    clash.write_text(json.dumps({"vllm": "9.9.9"}), encoding="utf-8")
    args = run_vllm.build_parser().parse_args(cli(tmp_path, fake_vllm, "--env-json", str(clash)))
    args.engine, args.stamp_json = "vllm", None
    with pytest.raises(run_vllm.StampError, match="vllm"):
        run_vllm.check_arguments(args)


def test_an_existing_result_file_is_refused_before_vllm_starts(tmp_path, fake_vllm, capsys):
    out = tmp_path / "out"
    out.mkdir()
    existing = out / "vllm__nvidia-a100-sxm4-40gb__label-x__sharegpt.json"
    existing.write_text("{}", encoding="utf-8")
    assert run_vllm.main(cli(tmp_path, fake_vllm)) == 1
    err = capsys.readouterr().err
    assert existing.name in err and "--overwrite" in err
    assert not (tmp_path / "pids.json").exists()  # vLLM never started
    assert existing.read_text(encoding="utf-8") == "{}"
    assert run_vllm.main(cli(tmp_path, fake_vllm, "--overwrite")) == 0  # the flag lifts it


def test_the_result_file_name_check_follows_the_workload_and_the_model_when_no_label_is_given(
    tmp_path, fake_vllm, capsys
):
    out = tmp_path / "out"
    out.mkdir()
    (out / "vllm__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__fixed-len.json").write_text("{}")
    args = cli(tmp_path, fake_vllm, "--workload", "fixed_len")
    del args[args.index("--model-label") : args.index("--model-label") + 2]
    args += ["--prompt-tokens", "8", "--output-tokens", "4"]
    assert run_vllm.main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert not (tmp_path / "pids.json").exists()


@pytest.mark.parametrize("port", ["-1", "65536", "70000"])
def test_a_port_outside_1_to_65535_is_a_clean_argument_error(tmp_path, fake_vllm, capsys, port):
    assert run_vllm.main(cli(tmp_path, fake_vllm, "--port", port)) == 1
    err = capsys.readouterr().err
    assert "--port" in err and "Traceback" not in err
    assert not (tmp_path / "pids.json").exists()


@pytest.mark.parametrize("port", [0, -1, 65536])
def test_serve_vllm_called_with_a_bad_port_raises_at_once(tmp_path, fake_vllm, monkeypatch, port):
    calls = forbid_spawn(monkeypatch)
    began = time.monotonic()
    with (
        pytest.raises(ValueError, match="port"),
        run_vllm.serve_vllm(
            "m",
            port,
            max_model_len=1,
            gpu_memory_utilization=0.5,
            venv_python=str(fake_vllm),
            log_path=tmp_path / "vllm.log",
        ),
    ):
        raise AssertionError("vLLM was started")
    assert time.monotonic() - began < 5 and calls == []


def test_the_startup_timeout_default_of_the_command_is_the_constant(tmp_path, fake_vllm):
    args = cli(tmp_path, fake_vllm)
    at = args.index("--startup-timeout")
    parsed = run_vllm.build_parser().parse_args(args[:at] + args[at + 2 :])
    assert parsed.startup_timeout == run_vllm.VLLM_STARTUP_TIMEOUT_S == 900


FAKE_HANG = textwrap.dedent(
    """
    import json, os, subprocess, sys, time

    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["FAKE_PIDFILE"], "w") as handle:
        json.dump({"server": os.getpid(), "grandchild": grandchild.pid}, handle)
    time.sleep(600)  # never answers /health: the runner is in its startup wait
    """
)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_during_the_startup_wait_stops_the_child_and_its_grandchild(
    tmp_path, fake_vllm, sig
):
    (tmp_path / "fake_vllm.py").write_text(FAKE_HANG)  # the wrapper of the fixture runs this
    driver = textwrap.dedent(
        """
        import sys
        from bench import pins, run_ours, run_vllm

        run_ours.tokenizer_encoder = lambda model: str.split
        run_vllm.probe_venv = lambda venv_python: {
            "vllm_version": pins.VLLM_VERSION, "torch": "2", "cuda": "12"
        }
        sys.exit(run_vllm.main(sys.argv[1:]))
        """
    )
    (tmp_path / "driver.py").write_text(driver)
    proc = subprocess.Popen(
        [sys.executable, str(tmp_path / "driver.py"), *cli(tmp_path, fake_vllm)],
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        pidfile = tmp_path / "pids.json"
        deadline = time.monotonic() + 60
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pidfile.exists(), "the stand-in child never started"
        time.sleep(0.5)  # let the runner settle into its wait on /health
        proc.send_signal(sig)
        assert proc.wait(30) == 128 + sig
        pids = json.loads(pidfile.read_text())
        assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)


# --- the shared stop path ------------------------------------------------------------------------------


class FakeProc:
    """A process that ignores SIGTERM: ``wait(timeout)`` times out until SIGKILL reaches it."""

    pid = 424242

    def __init__(self, dies_on: set[int]) -> None:
        self.dies_on = dies_on
        self.dead = False
        self.waits: list[float | None] = []

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        if self.dead:
            return 0
        if timeout is None:
            raise AssertionError("wait() without a timeout on a live process would block forever")
        raise subprocess.TimeoutExpired("fake", timeout)


def test_the_stop_path_is_sigterm_then_sigkill_to_the_whole_group(monkeypatch):
    sent: list[tuple[int, int]] = []
    proc = FakeProc({signal.SIGKILL})

    def killpg(pid: int, sig: int) -> None:
        sent.append((pid, sig))
        if sig in proc.dies_on:
            proc.dead = True

    monkeypatch.setattr(run_ours.os, "killpg", killpg)
    monkeypatch.setattr(run_ours, "KILL_GRACE_S", 7.0)
    run_ours.stop_server(proc)
    assert sent == [(proc.pid, signal.SIGTERM), (proc.pid, signal.SIGKILL)]
    assert proc.waits[0] == 7.0  # the grace period is waited between the two
    assert proc.dead


def test_the_sigkill_goes_to_the_group_even_when_the_leader_left_on_sigterm(monkeypatch):
    sent: list[int] = []
    proc = FakeProc({signal.SIGTERM, signal.SIGKILL})

    def killpg(pid: int, sig: int) -> None:
        sent.append(sig)
        proc.dead = True  # the leader exits at once; a member may still be alive

    monkeypatch.setattr(run_ours.os, "killpg", killpg)
    run_ours.stop_server(proc)
    assert sent == [signal.SIGTERM, signal.SIGKILL]


FAKE_PLAIN = textwrap.dedent(
    """
    import json, os, signal, subprocess, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["FAKE_PIDFILE"], "w") as handle:
        json.dump({"server": os.getpid(), "grandchild": grandchild.pid}, handle)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", int(os.environ["PORT"])), Handler).serve_forever()
    """
)


def test_a_real_child_that_ignores_sigterm_leaves_no_live_process_group(tmp_path, monkeypatch):
    script = tmp_path / "plain.py"
    script.write_text(FAKE_PLAIN)
    pidfile = tmp_path / "pids.json"
    port = run_ours.free_port()
    monkeypatch.setattr(run_ours, "KILL_GRACE_S", 0.5)
    monkeypatch.setattr(run_ours, "STARTUP_POLL_S", 0.05)
    env = {**os.environ, "FAKE_PIDFILE": str(pidfile), "PORT": str(port)}
    # A stop path without the SIGKILL would wait forever: the watchdog turns that into a failure.
    started: list[int] = []
    watchdog = threading.Timer(
        30.0, lambda: [os.killpg(pid, signal.SIGKILL) for pid in started if alive(pid)]
    )
    watchdog.start()
    try:
        began = time.monotonic()
        with run_ours.serve_process(
            [sys.executable, str(script)],
            env,
            tmp_path / "plain.log",
            f"http://127.0.0.1:{port}/health",
            30.0,
            on_start=lambda proc: started.append(proc.pid),
        ) as proc:
            assert proc.poll() is None
        assert time.monotonic() - began < 20, "the stop waited for the watchdog"
    finally:
        watchdog.cancel()
    pids = json.loads(pidfile.read_text())
    assert wait_gone(pids["server"]) and wait_gone(pids["grandchild"])
    with pytest.raises((ProcessLookupError, PermissionError)):
        os.killpg(pids["server"], 0)  # no process group is left


def test_serve_process_reports_a_child_that_exits_during_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ours, "STARTUP_POLL_S", 0.05)
    child = [sys.executable, "-c", "import sys; print('no'); sys.exit(3)"]
    url = "http://127.0.0.1:9/health"
    with (
        pytest.raises(run_ours.ServerError, match="exited with code 3"),
        run_ours.serve_process(child, dict(os.environ), tmp_path / "x.log", url, 30.0),
    ):
        pass


def test_serve_process_times_out_and_stops_the_child(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ours, "STARTUP_POLL_S", 0.05)
    monkeypatch.setattr(run_ours, "KILL_GRACE_S", 0.5)
    spawned: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def spy(argv, **kwargs):
        proc = real_popen(argv, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(run_ours.subprocess, "Popen", spy)
    child = [sys.executable, "-c", "import time; time.sleep(600)"]
    url = "http://127.0.0.1:9/health"
    with (
        pytest.raises(run_ours.ServerError, match="did not finish within 1 s"),
        run_ours.serve_process(child, dict(os.environ), tmp_path / "x.log", url, 1.0),
    ):
        pass
    assert len(spawned) == 1 and wait_gone(spawned[0].pid)


# --- the sweep side: an injected vLLM stamp is what the file records -----------------------------------------


@pytest.mark.asyncio
async def test_a_built_stamp_is_written_into_the_result_of_a_sweep():
    items = [WorkItem(prompt=f"p {i}", prompt_len=2, max_tokens=7) for i in range(3)]
    with UvicornServer(FakeBench(health=[{}]).app) as server:
        result = await within(
            60,
            run_sweep(
                server.url,
                engine="vllm",
                items=items,
                workload=workload_meta(items, seed=3, path_sha256=None),
                rates=[math.inf],
                seed=3,
                temperature=0.0,
                slo_ttft_ms=2000.0,
                slo_tpot_ms=200.0,
                warmup=1,
                request_timeout=30.0,
                health_interval=0.02,
                model_label="m",
                hardware="NVIDIA A100-SXM4-40GB",
                server_stamp=build(),
            ),
        )
    assert result["engine"] == "vllm"
    assert result["server"]["engine"]["dtype"] == "torch.bfloat16"
    assert "attention_backend" not in result["server"]["engine"]


def test_importing_run_vllm_imports_no_vllm_modal_matplotlib_or_triton_and_starts_nothing():
    code = (
        "import sys, bench.run_vllm;"
        "bad = [m for m in ('vllm', 'modal', 'matplotlib', 'triton') if m in sys.modules];"
        "assert not bad, bad"
    )
    done = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, capture_output=True)
    assert done.returncode == 0, done.stderr.decode()
