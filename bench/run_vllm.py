"""Benchmark a pinned, stock vLLM with the same harness as nanoserve.

    python -m bench.run_vllm --serve Qwen/Qwen3-0.6B --venv-python /opt/vllm-venv/bin/python \\
        --hardware "NVIDIA A100-SXM4-40GB" --num-requests 100 --rates 1,2,4,inf

The command starts vLLM from its own virtual environment (``--venv-python``: vLLM 0.36.0 needs
torch 2.14.0, nanoserve 2.15.0, so one Python environment cannot hold both), as

    <venv_python> -m vllm.entrypoints.openai.api_server --model MODEL --port PORT \\
        --max-model-len N --gpu-memory-utilization F

and nothing else (design section 7: only these two settings are matched to nanoserve; CUDA graphs
and prefix caching stay on, so there is no ``--enable-prefix-caching``, ``--enforce-eager``,
``--max-num-seqs`` or any other tuning flag). It waits for ``/health``, reads what vLLM resolved
from its startup log, builds the server stamp (``build_stamp``: the dtype written as
``str(torch.dtype)`` as nanoserve's stamp writes it, ``max_model_len``, ``gpu_memory_utilization``,
the argv, the versions of vLLM and of its torch and CUDA, the KV capacity vLLM logged) and runs the
sweep of ``bench.run_ours`` with ``engine="vllm"``, then stops vLLM's whole process group
(``bench.run_ours.serve_process``: SIGTERM, then SIGKILL after the grace period).

The stamp has no ``attention_backend``: nanoserve's result names ``triton`` and a vLLM value would
make the pair not comparable (``bench.report.headline_ratio`` compares the key when both sides
carry it). If the dtype cannot be read from the log the run fails before the warmup; there is no
default.

The sample and sweep flags are those of ``bench.run_ours`` (``add_sweep_arguments``); ``--hardware``
is required, because vLLM's ``/health`` carries no stamp to take the label from. ``--env-json``
adds keys (the Modal resources, the GPU name and driver) to the stamp's ``env``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from bench import pins
from bench.run_ours import (
    HOST,
    ServerError,
    add_sweep_arguments,
    free_port,
    port_in_use,
    prepare,
    serve_process,
    sweep_and_write,
    unwind_on_stop_signals,
    validate_settings,
)
from bench.sweep import result_file_name

# vLLM's first start compiles the model and captures CUDA graphs, which takes far longer than
# nanoserve's. 900 s is a chosen bound, not a measurement. The measured start time on the A100
# (the dry run, S11 Task 7) goes here: UNMEASURED.
VLLM_STARTUP_TIMEOUT_S = 900
DEFAULT_MAX_MODEL_LEN = pins.MAX_MODEL_LEN
DEFAULT_GPU_MEMORY_UTILIZATION = pins.GPU_MEMORY_UTILIZATION
DEFAULT_SERVER_LOG = Path("artifacts/bench/vllm-server.log")
# Seconds the venv probe may take (importing torch from a cold disk) (a chosen bound).
PROBE_TIMEOUT_S = 180.0


class StampError(RuntimeError):
    """What vLLM resolved cannot be read, so the result could not say what ran: the run fails."""


# --- the argv ----------------------------------------------------------------------------------------


def vllm_argv(
    model_id: str,
    port: int,
    *,
    max_model_len: int,
    gpu_memory_utilization: float,
    venv_python: str,
) -> list[str]:
    """The command that starts stock vLLM: the matched flags and no others (design section 7)."""
    return [
        venv_python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_id,
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]


# --- the startup log ------------------------------------------------------------------------------------

# The lines of vLLM's startup log that carry what the stamp needs. UNVERIFIED against vLLM 0.36.0
# (the dry run on the A100 verifies them); they follow the log format of earlier V1 releases:
#
#   Initializing a V1 LLM engine (v0.36.0) with config: model='Qwen/Qwen3-0.6B', ...,
#       dtype=torch.bfloat16, max_seq_len=40960, ..., kv_cache_dtype=auto, ...
#   Available KV cache memory: 28.12 GiB
#   GPU KV cache size: 263,296 tokens
#
# The dtype is read from ``dtype=<name>`` where ``dtype`` is a whole word (``kv_cache_dtype=`` is
# not it). The parser is tolerant about the rest of the line and strict about the dtype.
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DTYPE = re.compile(r"(?<![A-Za-z0-9_])dtype=['\"]?([A-Za-z0-9_.]+)")
_KV_TOKENS = re.compile(r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens")
_KV_GIB = re.compile(r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB")
# vLLM's names for a resolved dtype, in nanoserve's ``str(torch.dtype)`` form. ``auto`` is what
# was asked for, not what was resolved, so it is not here. Anything else is refused.
_DTYPES = {
    "torch.bfloat16": "torch.bfloat16",
    "bfloat16": "torch.bfloat16",
    "torch.float16": "torch.float16",
    "float16": "torch.float16",
    "half": "torch.float16",
    "torch.float32": "torch.float32",
    "float32": "torch.float32",
    "float": "torch.float32",
}


@dataclasses.dataclass(frozen=True)
class StartupInfo:
    """What vLLM's startup log says: the resolved dtype, and the KV capacity when it is logged."""

    dtype: str
    kv_cache_tokens: int | None
    kv_cache_gib: float | None


def parse_startup_log(text: str) -> StartupInfo:
    """Read the resolved dtype and the KV capacity out of vLLM's startup log.

    Raises ``StampError`` unless exactly one dtype is named, as one of ``_DTYPES``: a log with
    no ``dtype=`` (or only ``auto``), with a name this runner does not know, or with two
    different dtypes is refused rather than defaulted. The same dtype named twice is one dtype.
    The KV capacity is best-effort: None when its line is absent.
    """
    text = _ANSI.sub("", text)
    names = [name for name in _DTYPE.findall(text) if name != "auto"]
    unknown = sorted({name for name in names if name not in _DTYPES})
    if unknown:
        raise StampError(f"vLLM's log names a dtype this runner does not know: {unknown}")
    resolved = {_DTYPES[name] for name in names}
    if not resolved:
        raise StampError("the resolved dtype is not in vLLM's startup log (no 'dtype=<name>' line)")
    if len(resolved) > 1:
        raise StampError(f"vLLM's startup log names more than one dtype: {sorted(resolved)}")
    tokens = _KV_TOKENS.search(text)
    gib = _KV_GIB.search(text)
    return StartupInfo(
        dtype=resolved.pop(),
        kv_cache_tokens=int(tokens.group(1).replace(",", "")) if tokens else None,
        kv_cache_gib=float(gib.group(1)) if gib else None,
    )


# --- the stamp ------------------------------------------------------------------------------------------

# Run in the vLLM venv: its versions, without initializing CUDA (``torch.version.cuda`` is a
# string compiled into the wheel).
_PROBE = (
    "import importlib.metadata as m, json, torch; "
    "print(json.dumps({'vllm_version': m.version('vllm'), 'torch': torch.__version__, "
    "'cuda': torch.version.cuda}))"
)


def probe_venv(venv_python: str) -> dict[str, Any]:
    """The versions in the vLLM venv: ``vllm_version``, ``torch`` and ``cuda`` (a string or None).

    Raises ``StampError`` when the interpreter cannot run, torch or vLLM is not installed there,
    or the output is not what the probe prints.
    """
    try:
        done = subprocess.run(
            [venv_python, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise StampError(f"cannot run the vLLM venv's python {venv_python!r}: {error}") from error
    if done.returncode != 0:
        tail = done.stderr.strip().splitlines()[-1:] or ["no output"]
        raise StampError(f"the vllm venv {venv_python!r} cannot report its versions: {tail[0]}")
    try:
        info = json.loads(done.stdout.strip().splitlines()[-1])
        return {key: info[key] for key in ("vllm_version", "torch", "cuda")}
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise StampError(f"the vllm venv's probe printed {done.stdout!r}") from error


# The ``env`` keys the runner measures; ``--env-json`` may not set them.
MEASURED_ENV_KEYS = ("vllm", "torch", "torch_cuda")


def check_vllm_version(venv_info: dict[str, Any]) -> None:
    """``StampError`` unless the probed venv holds the pinned vLLM (checked before vLLM starts)."""
    found = venv_info.get("vllm_version")
    if found != pins.VLLM_VERSION:
        raise StampError(
            f"the vLLM venv has vllm {found!r}, the baseline is pinned to {pins.VLLM_VERSION}"
        )


def check_env_extra(env_extra: dict[str, Any] | None) -> None:
    """``StampError`` when ``--env-json`` names a key the runner measures itself."""
    for key in env_extra or {}:
        if key in MEASURED_ENV_KEYS:
            raise StampError(f"--env-json may not set {key!r}: the runner measures it")


def check_port(port: int) -> None:
    """``ValueError`` unless ``port`` is 1..65535 (the callers map ``--port 0`` to a free port)."""
    if not 1 <= port <= 65535:
        raise ValueError(f"port must be in 1..65535, got {port}")


def build_stamp(
    *,
    log_text: str,
    argv: list[str],
    venv_info: dict[str, Any],
    max_model_len: int,
    gpu_memory_utilization: float,
    env_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The server stamp of a vLLM run: ``{"engine": {...}, "env": {...}}`` (D13).

    ``engine``: ``dtype`` (nanoserve's ``str(torch.dtype)`` form; ``StampError`` when the log does
    not give it), ``max_model_len``, ``gpu_memory_utilization``, ``argv``, ``vllm_version``,
    ``torch`` and ``torch_cuda`` (the vLLM venv's), and the KV capacity the log gave
    (``kv_cache_tokens``, ``kv_cache_gib``; None when not logged). There is no
    ``attention_backend``. ``env``: ``vllm``, ``torch`` and ``torch_cuda`` again, plus
    ``env_extra`` (the Modal resources, the GPU name and driver; it cannot replace a key set here).
    A venv whose vLLM is not ``bench.pins.VLLM_VERSION`` raises ``StampError``.
    """
    check_vllm_version(venv_info)
    info = parse_startup_log(log_text)
    engine = {
        "dtype": info.dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "argv": list(argv),
        "vllm_version": venv_info["vllm_version"],
        "torch": venv_info.get("torch"),
        "torch_cuda": venv_info.get("cuda"),
        "kv_cache_tokens": info.kv_cache_tokens,
        "kv_cache_gib": info.kv_cache_gib,
    }
    env: dict[str, Any] = {
        "vllm": venv_info["vllm_version"],
        "torch": venv_info.get("torch"),
        "torch_cuda": venv_info.get("cuda"),
    }
    check_env_extra(env_extra)
    env.update(env_extra or {})
    return {"engine": engine, "env": env}


# --- the server ------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VllmServer:
    """A running vLLM: its process, address, argv and the stamp built from its startup log."""

    proc: subprocess.Popen
    port: int
    argv: list[str]
    stamp: dict[str, Any]

    @property
    def base_url(self) -> str:
        return f"http://{HOST}:{self.port}"


@contextlib.contextmanager
def serve_vllm(
    model_id: str,
    port: int,
    *,
    max_model_len: int,
    gpu_memory_utilization: float,
    venv_python: str,
    log_path: Path,
    startup_timeout: float = VLLM_STARTUP_TIMEOUT_S,
    env_extra: dict[str, Any] | None = None,
    announce: Any = None,
) -> Iterator[VllmServer]:
    """Start vLLM, wait for ``/health``, build its stamp and yield; stop its group on exit.

    The venv's versions are read first, and a wrong or broken venv (any vllm but
    ``bench.pins.VLLM_VERSION``) fails before anything is spawned, so no GPU time is spent on it.
    The stamp is built once ``/health`` answers; if the dtype cannot be read the block is never
    entered and vLLM is stopped (``StampError``). A ``port`` outside 1..65535 (0 is not a free
    port here) raises ``ValueError`` and a busy one ``ServerError``, both before anything starts.
    ``announce`` is called with a line of text when the process is running.
    """
    check_port(port)
    if port_in_use(port):
        raise ServerError(f"port {port} on {HOST} is already in use; pick another or use --port 0")
    venv_info = probe_venv(venv_python)
    check_vllm_version(venv_info)
    argv = vllm_argv(
        model_id,
        port,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        venv_python=venv_python,
    )
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def started(proc: subprocess.Popen) -> None:
        if announce is not None:
            announce(
                f"serving {model_id} with vLLM {pins.VLLM_VERSION} on {HOST}:{port} "
                f"(pid {proc.pid}, log {log_path})"
            )

    with serve_process(
        argv, env, log_path, f"http://{HOST}:{port}/health", startup_timeout, on_start=started
    ) as proc:
        stamp = build_stamp(
            log_text=log_path.read_text(encoding="utf-8", errors="replace"),
            argv=argv,
            venv_info=venv_info,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            env_extra=env_extra,
        )
        yield VllmServer(proc=proc, port=port, argv=argv, stamp=stamp)


# --- the command line ---------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--serve", metavar="MODEL", required=True, help="the model vLLM serves")
    parser.add_argument(
        "--venv-python",
        required=True,
        help="the python of the vLLM venv, e.g. /opt/vllm-venv/bin/python",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"matched to nanoserve (default {DEFAULT_MAX_MODEL_LEN}, bench.pins)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help=f"matched to nanoserve (default {DEFAULT_GPU_MEMORY_UTILIZATION}, bench.pins)",
    )
    parser.add_argument(
        "--hardware", required=True, help="the hardware label (vLLM's /health carries none)"
    )
    parser.add_argument("--port", type=int, default=0, help="0 asks the OS (default)")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=VLLM_STARTUP_TIMEOUT_S,
        help=f"seconds (default {VLLM_STARTUP_TIMEOUT_S}: the first start compiles)",
    )
    parser.add_argument(
        "--server-log",
        type=Path,
        default=DEFAULT_SERVER_LOG,
        help="where vLLM's output goes (read for the stamp)",
    )
    parser.add_argument(
        "--env-json",
        type=Path,
        help="a JSON object whose keys are added to the stamp's env (Modal cpu and memory, GPU)",
    )
    add_sweep_arguments(parser)
    return parser


def load_env_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"--env-json {path} is not readable JSON ({error})") from error
    if not isinstance(data, dict):
        raise ValueError(f"--env-json {path} must be a JSON object")  # noqa: TRY004
    return data


def check_arguments(args: argparse.Namespace) -> dict[str, Any] | None:
    """Refuse bad settings before anything starts; returns the ``--env-json`` object."""
    if not args.hardware.strip():
        raise ValueError("--hardware must not be blank: the label names the file and the pair")
    if args.max_model_len < 1:
        raise ValueError(f"--max-model-len must be 1 or more, got {args.max_model_len}")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError(
            f"--gpu-memory-utilization must be in (0, 1], got {args.gpu_memory_utilization:g}"
        )
    if args.port:
        try:
            check_port(args.port)
        except ValueError as error:
            raise ValueError(f"--port: {error}") from error
    env_extra = load_env_json(args.env_json)
    check_env_extra(env_extra)
    shared = argparse.Namespace(
        **{**vars(args), "serve": None, "engine": "vllm", "stamp_json": None}
    )
    validate_settings(shared)
    refuse_existing_result(args)
    return env_extra


def refuse_existing_result(args: argparse.Namespace) -> None:
    """Refuse an existing results file now, not after the vLLM start (unless ``--overwrite``).

    The name is the one ``run_sweep`` will use: the label is ``--model-label`` or, without it, the
    model vLLM serves (``--serve``).
    """
    name = result_file_name("vllm", args.hardware, args.model_label or args.serve, args.workload)
    target = args.out_dir / name
    if target.exists() and not args.overwrite:
        raise FileExistsError(f"{target} already exists; pass --overwrite to replace it")


async def serve_and_run(args: argparse.Namespace, env_extra: dict[str, Any] | None) -> int:
    """Every check that can fail runs before vLLM starts; then start, stamp, sweep, stop."""
    port = args.port or free_port()
    items, workload = prepare(args, args.tokenizer or args.serve)
    with serve_vllm(
        args.serve,
        port,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        venv_python=args.venv_python,
        log_path=args.server_log,
        startup_timeout=args.startup_timeout,
        env_extra=env_extra,
        announce=lambda line: print(line, flush=True),
    ) as server:
        return await sweep_and_write(
            args, server.base_url, items, workload, None, server_stamp=server.stamp
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.engine = "vllm"
    args.stamp_json = None
    try:
        env_extra = check_arguments(args)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with unwind_on_stop_signals():
            return asyncio.run(serve_and_run(args, env_extra))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
