"""Benchmark an OpenAI-compatible server: sample the workload, sweep the rates, write the JSON.

    python -m bench.run_ours --serve ./models/Qwen__Qwen3-0.6B --num-requests 100 --rates 1,2,4,inf
    python -m bench.run_ours --base-url http://127.0.0.1:8000 --num-requests 100 --rates 1,2,4,inf
    python -m bench.run_ours --base-url http://127.0.0.1:8001 --engine vllm --hardware "NVIDIA A100" \\
        --stamp-json vllm-stamp.json --num-requests 100 --rates 1,2,4,inf

With ``--serve MODEL_ID`` the command starts ``python -m nanoserve.server.api`` itself, on a free
port, in its own process group, with its output in ``<out-dir>/server.log`` (never a pipe nobody
reads), waits for ``/health``, and stops the whole group when the run ends for any reason:
SIGTERM, then SIGKILL after ``KILL_GRACE_S``. With ``--base-url`` it uses a server that is already
running and stops before the warmup unless that server's ``/health`` answers 200.

The sample is ``warmup + num_requests * len(rates)`` ShareGPT items (``bench.sweep`` splits it),
or with ``--workload fixed_len`` that many prompts of exactly ``--prompt-tokens`` tokens asking for
``--output-tokens`` (``bench.workloads.fixed_len``); the results go to ``--out-dir`` under the name
``bench.sweep.result_file_name`` gives, and an existing file is refused (before the warmup) unless
``--overwrite`` is given.

``--engine vllm`` names the results for vLLM. This command never starts vLLM (``--serve`` is
refused; ``python -m bench.run_vllm`` starts it, builds the stamp and calls the same sweep code,
and both engines are started by ``serve_process``), and vLLM's ``/health`` carries no stamp, so ``--hardware`` and ``--stamp-json`` (a JSON
object with ``engine`` and ``env``, each an object or null) supply what the file records about
the server. After every point the partial result is written to
``<checkpoint-dir>/<name>.partial.json`` (default ``<out-dir>/.checkpoints``); ``--resume`` keeps
the points of such a file when it is the same run and runs the rest.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx

from bench.harness import SIDE_TIMEOUT, read_health, served_model
from bench.sweep import check_open_files, parse_rates, run_sweep, write_results
from bench.workloads.fixed_len import (
    build_from_prompts,
    check_fixed_len_totals,
    fixed_len_meta,
    tokenizer_codec,
)
from bench.workloads.sharegpt import (
    SHAREGPT_SHA256,
    WorkItem,
    dataset_meta,
    download_sharegpt,
    iter_sharegpt,
    sample_sharegpt,
    tokenizer_encoder,
    workload_meta,
)

ENGINES = ("nanoserve", "vllm")
WORKLOADS = ("sharegpt", "fixed_len")
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
HOST = "127.0.0.1"
SERVER_ARGV = [sys.executable, "-m", "nanoserve.server.api"]
# Seconds between SIGTERM and SIGKILL when the server is stopped (a chosen value).
KILL_GRACE_S = 30.0
# Seconds between two ``/health`` polls while the server starts (a chosen value).
STARTUP_POLL_S = 0.5
# Signals that stop a ``--serve`` run; the exit code is 128 plus the number, as a shell reports it
# (130 for SIGINT, whose default handler is replaced so it takes the same path as the others).
HANDLED_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
STOP_SIGNALS = HANDLED_SIGNALS
# Where the checkpoints of a run go by default, under ``--out-dir``: a subdirectory, so that the
# results glob (``*.json``) never reads one, and one that git ignores for ``bench/results``.
CHECKPOINT_SUBDIR = ".checkpoints"
# Where a result that could not be written is saved (ignored by git).
FAILED_DIR = Path("artifacts/bench")


class ServerError(RuntimeError):
    """The server this command started did not come up."""


def free_port() -> int:
    """A port the OS has just handed out (``bind`` to port 0). It is free until someone takes it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def port_in_use(port: int) -> bool:
    """True when something accepts connections on ``127.0.0.1:port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        return sock.connect_ex((HOST, port)) == 0


def _signal_group(pid: int, sig: signal.Signals) -> None:
    # ProcessLookupError: no member is left. PermissionError: on macOS ``killpg`` on a group
    # whose only member is an unreaped zombie is EPERM; either way there is nothing to signal.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def _ignore_stop_signals() -> dict[int, Any]:
    """Set every stop signal to ``SIG_IGN``; returns the handlers it replaced."""
    previous_handlers: dict[int, Any] = {}
    for sig in STOP_SIGNALS:
        with contextlib.suppress(ValueError):  # not the main thread: no handlers to swap
            previous_handlers[sig] = signal.signal(sig, signal.SIG_IGN)
    return previous_handlers


@contextlib.contextmanager
def _stop_signals_held() -> Iterator[None]:
    """Ignore the stop signals for the block, then restore their handlers.

    The handlers are set to ``SIG_IGN``, not blocked with ``pthread_sigmask``: a mask covers only
    the calling thread, and with native threads running (torch, the tokenizer) the kernel can
    deliver a second signal to a thread that has not blocked it, which interrupts the wait and
    skips the SIGKILL. An ignored signal is discarded wherever it lands. Nothing is spawned
    inside the block, so no child inherits the ignore (an ignored signal survives ``exec``).
    The run is already stopping, so a signal that arrives meanwhile is dropped.
    """
    previous_handlers = _ignore_stop_signals()
    try:
        yield
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def stop_server(proc: subprocess.Popen) -> None:
    """SIGTERM the server's process group, SIGKILL it after ``KILL_GRACE_S``, and reap it.

    The group is signalled, not just the child, so a process the server started (a uvicorn
    worker, a compile helper) cannot outlive it. The SIGKILL goes to the group even when the
    leader exited on SIGTERM, because a member may have ignored it. The stop signals are ignored
    for the whole teardown, so a second SIGTERM, SIGHUP or SIGINT cannot cut the wait short and
    skip the SIGKILL; a signal that arrives meanwhile is dropped.
    """
    with _stop_signals_held():
        _signal_group(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(KILL_GRACE_S)
        _signal_group(proc.pid, signal.SIGKILL)
        proc.wait()


@contextlib.contextmanager
def serve_process(
    argv: list[str],
    env: dict[str, str],
    log_path: Path,
    ready_url: str,
    startup_timeout: float,
    *,
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> Iterator[subprocess.Popen]:
    """Start a server as a child in its own session, wait until ``ready_url`` answers 200 and
    yield it; stop its whole group on exit, however the block ends.

    Both engines come through here (``--serve`` of this command and ``bench.run_vllm``): the
    caller owns ``argv``, ``env`` and the URL, this function owns the signal discipline and the
    teardown. The output goes to ``log_path`` (a file, never a pipe nobody reads). ``on_start``
    is called with the child once it runs and before the wait, so a caller can print its pid
    while a slow startup is still going. A startup that fails (the child exits, or
    ``startup_timeout`` seconds pass) raises ``ServerError`` after the child has been stopped.

    A stop signal that arrives between the spawn and the ``try`` that guarantees the teardown is
    held back and re-raised inside that ``try``, so it cannot leak the child. The signals are
    held by swapping their handlers for a recorder, not by blocking them with
    ``pthread_sigmask``: a blocked mask is inherited across ``exec``, and the server would then
    ignore the SIGTERM that stops it.
    """
    held: list[int] = []
    handlers: dict[int, Any] = {}
    for sig in STOP_SIGNALS:
        with contextlib.suppress(ValueError):  # not the main thread: nothing to hold back
            handlers[sig] = signal.signal(sig, lambda signum, frame: held.append(signum))

    def release() -> None:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        handlers.clear()
        for signum in held:
            signal.raise_signal(signum)  # the restored handler raises, inside the ``try``

    try:
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except BaseException:
        release()
        raise
    try:
        release()
        if on_start is not None:
            on_start(proc)
        wait_until_ready(proc, ready_url, startup_timeout, log_path)
        yield proc
    finally:
        stop_server(proc)


def wait_until_ready(
    proc: subprocess.Popen, ready_url: str, timeout: float, log_path: Path
) -> None:
    """Wait for ``ready_url`` to answer 200, failing at once if the child has exited.

    The wait blocks the calling thread (nothing else runs on the loop while a server starts, and
    a stop signal's handler still raises out of it). The body of the 200 is not read: vLLM's
    ``/health`` is empty, nanoserve's is a stamp.
    """
    deadline = time.monotonic() + timeout
    while True:
        code = proc.poll()
        if code is not None:
            raise ServerError(f"the server exited with code {code} at startup; see {log_path}")
        try:
            if httpx.get(ready_url, timeout=SIDE_TIMEOUT).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise ServerError(f"server startup did not finish within {timeout:g} s; see {log_path}")
        time.sleep(STARTUP_POLL_S)


def _rate_text(rate: Any) -> str:
    return rate if isinstance(rate, str) else f"{rate:g}"


def _number(value: Any) -> str:
    return "n/a" if value is None else f"{value:g}"


def print_point(point: dict[str, Any]) -> None:
    print(
        f"rate {_rate_text(point['request_rate'])}: {point['num_ok']}/{point['num_requests']} ok, "
        f"{_number(point['output_throughput'])} tok/s, "
        f"p95 TTFT {_number(point['ttft_ms_p95'])} ms, "
        f"{_number(point['duration_s'])} s",
        flush=True,
    )


def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags that describe the sample and the sweep: shared by this command and by
    ``bench.run_vllm``, so both engines are given the same arguments by the same code."""
    parser.add_argument(
        "--dataset-path", help="a ShareGPT JSON file (default: download the pinned one)"
    )
    parser.add_argument(
        "--dataset-sha256",
        help="expected sha256 of --dataset-path (default: the pinned one; 'none' skips the check)",
    )
    parser.add_argument("--tokenizer", help="default: the served model id")
    parser.add_argument("--num-requests", type=int, required=True, help="requests per point")
    parser.add_argument("--rates", type=parse_rates, required=True, help="e.g. 1,2,4,inf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=200.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--health-interval", type=float, default=0.5)
    parser.add_argument("--model-label", help="default: the served model id")
    parser.add_argument("--out-dir", type=Path, default=Path("bench/results"))
    parser.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the finished points of the run's checkpoint if it is the same run",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="where <name>.partial.json is kept (default: <out-dir>/.checkpoints)",
    )
    parser.add_argument(
        "--workload",
        choices=WORKLOADS,
        default="sharegpt",
        help="sharegpt (default) or fixed_len, which needs --prompt-tokens and --output-tokens",
    )
    parser.add_argument("--prompt-tokens", type=int, help="fixed_len: tokens in every prompt")
    parser.add_argument("--output-tokens", type=int, help="fixed_len: tokens every reply asks for")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--base-url", help=f"a running server (default {DEFAULT_BASE_URL})")
    where.add_argument("--serve", metavar="MODEL_ID", help="start the server on this model")
    parser.add_argument("--port", type=int, default=0, help="with --serve; 0 asks the OS (default)")
    parser.add_argument("--startup-timeout", type=float, default=300.0, help="seconds, --serve")
    add_sweep_arguments(parser)
    parser.add_argument(
        "--server-log",
        type=Path,
        default=Path("artifacts/bench/server.log"),
        help="with --serve: where the server's output goes",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="nanoserve",
        help="the engine the results are named for; vllm needs --base-url (default nanoserve)",
    )
    parser.add_argument(
        "--hardware", help="the hardware label, instead of the one the server's /health gives"
    )
    parser.add_argument(
        "--stamp-json",
        type=Path,
        help="a JSON file {'engine': {...}|null, 'env': {...}|null}: the server's stamp, "
        "instead of /health's (vLLM's /health carries none)",
    )
    return parser


def resolve_dataset(args: argparse.Namespace) -> tuple[Path, str | None, str | None]:
    """``(path, expected sha256 for the sampler, sha256 to record)``: the file is hashed once.

    Without ``--dataset-path`` the pinned file is downloaded and verified by
    ``download_sharegpt`` (its one hash), so the sampler is told to skip its own check.
    """
    if args.dataset_path is None:
        if args.dataset_sha256 is not None:
            raise ValueError("--dataset-sha256 needs --dataset-path")
        return download_sharegpt(), None, SHAREGPT_SHA256
    expected = args.dataset_sha256 or SHAREGPT_SHA256
    expected = None if expected == "none" else expected
    return Path(args.dataset_path), expected, expected


def load_stamp(path: Path | None) -> dict[str, Any] | None:
    """The server stamp of ``--stamp-json``: an object with ``engine`` and ``env`` (each an
    object or null) and nothing else; None when no file was given."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"--stamp-json {path} is not readable JSON ({error})") from error
    if not isinstance(data, dict) or not set(data) <= {"engine", "env"}:
        raise ValueError(f"--stamp-json {path} must be an object with only 'engine' and 'env'")
    for key in ("engine", "env"):
        if data.get(key) is not None and not isinstance(data[key], dict):
            raise ValueError(f"--stamp-json {path}: {key!r} must be an object or null")
    return {"engine": data.get("engine"), "env": data.get("env")}


def validate_settings(args: argparse.Namespace) -> None:
    """Reject settings that would fail or give meaningless numbers an hour into the run."""

    def positive(name: str, value: float) -> None:
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number, got {value:g}")

    if args.warmup < 0 or args.num_requests < 1:
        raise ValueError("--warmup must be 0 or more and --num-requests 1 or more")
    positive("--slo-ttft-ms", args.slo_ttft_ms)
    positive("--slo-tpot-ms", args.slo_tpot_ms)
    positive("--request-timeout", args.request_timeout)
    positive("--health-interval", args.health_interval)
    if math.isnan(args.startup_timeout) or args.startup_timeout <= 0:
        raise ValueError(f"--startup-timeout must be positive, got {args.startup_timeout:g}")
    if not (math.isfinite(args.temperature) and args.temperature >= 0):
        raise ValueError(f"--temperature must be 0 or more and finite, got {args.temperature:g}")
    if args.engine == "vllm" and args.serve is not None:
        raise ValueError(
            "--engine vllm cannot be combined with --serve: this command starts only nanoserve; "
            "start vLLM yourself and pass --base-url"
        )
    if args.engine == "vllm" and args.hardware is None:
        raise ValueError(
            "--engine vllm needs --hardware (and usually --stamp-json): the label and the stamp "
            "cannot be read from vLLM's /health, and the file would say hardware unknown"
        )
    if args.stamp_json is not None and args.serve is not None:
        raise ValueError(
            "--stamp-json cannot be combined with --serve: the server this command starts "
            "stamps itself on /health, and the file would silently replace that stamp"
        )
    load_stamp(args.stamp_json)
    if args.workload == "fixed_len":
        for flag, value in (
            ("--prompt-tokens", args.prompt_tokens),
            ("--output-tokens", args.output_tokens),
        ):
            if value is None:
                raise ValueError(f"--workload fixed_len needs {flag}")
            if value < 1:
                raise ValueError(f"{flag} must be 1 or more, got {value}")
    else:
        for flag, value in (
            ("--prompt-tokens", args.prompt_tokens),
            ("--output-tokens", args.output_tokens),
        ):
            if value is not None:
                raise ValueError(f"{flag} belongs to --workload fixed_len")


def prepare(args: argparse.Namespace, tokenizer: str) -> tuple[list[WorkItem], dict[str, Any]]:
    """Everything that can fail before the server starts: the sample and the process limits.

    Samples ``warmup + num_requests * len(rates)`` items (the dataset's JSON is freed on return,
    before any model loads), checks that the open-file limit holds one point, and returns the
    items with the workload record. With ``--workload fixed_len`` the items are fixed-length
    prompts cut from the ShareGPT sample's prompt texts (``bench.workloads.fixed_len``, D5).
    """
    path, expected_sha, recorded_sha = resolve_dataset(args)
    total = args.warmup + args.num_requests * len(args.rates)
    if args.workload == "fixed_len":
        encode, decode = tokenizer_codec(tokenizer)
        prompts = iter_sharegpt(path, seed=args.seed, encode=encode, expected_sha256=expected_sha)
        items, source_sha = build_from_prompts(
            prompts,
            encode,
            decode,
            num_items=total,
            prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens,
            seed=args.seed,
        )
        workload = {
            **dataset_meta(recorded_sha),
            **fixed_len_meta(
                items,
                prompt_tokens=args.prompt_tokens,
                output_tokens=args.output_tokens,
                seed=args.seed,
                source_sha256=source_sha,
            ),
        }
    else:
        items = sample_sharegpt(
            path,
            num_requests=total,
            seed=args.seed,
            encode=tokenizer_encoder(tokenizer),
            expected_sha256=expected_sha,
        )
        workload = workload_meta(items, seed=args.seed, path_sha256=recorded_sha)
    workload["file_name"] = path.name
    workload["verified"] = recorded_sha is not None  # False: --dataset-sha256 none
    if recorded_sha != SHAREGPT_SHA256:
        workload["revision"] = None  # the pinned revision does not describe another file
    check_open_files(args.num_requests)
    return items, workload


def nanoserve_env() -> dict[str, str]:
    """The ``NANOSERVE_*`` variables of this environment, which the server child inherits."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("NANOSERVE_")}


def dump_failed_result(result: dict[str, Any]) -> Path:
    """Save a result that could not be written as strict JSON, so the measurement is not lost."""
    FAILED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = FAILED_DIR / f"failed-{stamp}.json"
    path.write_text(
        json.dumps(result, allow_nan=True, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


async def sweep_and_write(
    args: argparse.Namespace,
    base_url: str,
    items: list[WorkItem],
    workload: dict[str, Any],
    server_env_overrides: dict[str, str] | None,
    server_stamp: dict[str, Any] | None = None,
) -> int:
    """Run the sweep, write the results file, return the exit code.

    ``server_stamp`` (``{"engine": ..., "env": ...}``) is what the file records about the
    server when the caller built it (``bench.run_vllm``); without it the stamp of
    ``--stamp-json`` is used, and without that the server's ``/health``.
    """

    def refuse_existing(name: str) -> None:
        target = args.out_dir / name
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"{target} already exists; pass --overwrite to replace it")

    check_point = None
    if args.workload == "fixed_len":

        def check_point(point: dict[str, Any]) -> None:
            check_fixed_len_totals(
                point,
                num_requests=args.num_requests,
                prompt_tokens=args.prompt_tokens,
                output_tokens=args.output_tokens,
            )

    result = await run_sweep(
        base_url,
        engine=args.engine,
        items=items,
        workload=workload,
        rates=args.rates,
        seed=args.seed,
        temperature=args.temperature,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        warmup=args.warmup,
        request_timeout=args.request_timeout,
        health_interval=args.health_interval,
        model_label=args.model_label,
        server_env_overrides=server_env_overrides,
        check_output=refuse_existing,
        progress=print_point,
        hardware=args.hardware,
        server_stamp=server_stamp if server_stamp is not None else load_stamp(args.stamp_json),
        checkpoint_path=args.checkpoint_dir or args.out_dir / CHECKPOINT_SUBDIR,
        resume=args.resume,
        replace_checkpoint=args.overwrite,
        check_point=check_point,
    )
    try:
        written = write_results(result, args.out_dir, overwrite=args.overwrite)
    except (ValueError, OSError) as error:
        try:
            dumped = dump_failed_result(result)
        except OSError as dump_error:
            print(
                f"error: could not write the results ({error}) and could not save them either "
                f"({dump_error})",
                file=sys.stderr,
            )
            return 1
        print(
            f"error: could not write the results ({error}); saved them to {dumped}", file=sys.stderr
        )
        return 1
    print(f"wrote {written}", flush=True)
    return 0


async def run_against(args: argparse.Namespace, base_url: str) -> int:
    """``--base-url`` mode: the ``/health`` gate, then the sample and checks, then the sweep."""
    async with httpx.AsyncClient() as client:
        if await read_health(client, base_url) is None:
            raise RuntimeError(f"{base_url}/health is not answering 200; the server is not ready")
        model = await served_model(client, base_url)
    items, workload = prepare(args, args.tokenizer or model)
    return await sweep_and_write(args, base_url, items, workload, None)


async def serve_and_run(args: argparse.Namespace) -> int:
    """``--serve`` mode: every check that can fail runs before the server starts."""
    port = args.port or free_port()
    if args.port and port_in_use(port):
        raise ServerError(f"port {port} on {HOST} is already in use; pick another or use --port 0")
    items, workload = prepare(args, args.tokenizer or args.serve)
    base_url = f"http://{HOST}:{port}"
    log_path = args.server_log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = nanoserve_env()
    shown = " ".join(f"{k}={v}" for k, v in env.items()) or "none"
    child_env = {
        **os.environ,
        "MODEL_ID": args.serve,
        "HOST": HOST,
        "PORT": str(port),
        "PYTHONUNBUFFERED": "1",
    }

    def announce(proc: subprocess.Popen) -> None:
        print(
            f"serving {args.serve} on {base_url} (pid {proc.pid}, log {log_path}, "
            f"NANOSERVE_*: {shown})",
            flush=True,
        )

    with serve_process(
        SERVER_ARGV,
        child_env,
        log_path,
        f"{base_url}/health",
        args.startup_timeout,
        on_start=announce,
    ):
        return await sweep_and_write(args, base_url, items, workload, env)


def _on_signal(signum: int, frame: Any) -> None:
    # Ignore every stop signal before unwinding: ``make``, ``uv run`` and python all get the same
    # SIGTERM or SIGINT within a few milliseconds, and a second one landing while the first one's
    # ``SystemExit`` is still unwinding toward ``serve_process``'s finally would cut the unwind
    # short and skip the teardown that stops the server. ``unwind_on_stop_signals`` restores the
    # handlers last.
    _ignore_stop_signals()
    raise SystemExit(128 + signum)  # unwinds through ``serve_process``'s finally


@contextlib.contextmanager
def unwind_on_stop_signals() -> Iterator[None]:
    """For the block, SIGTERM, SIGHUP (a closed terminal) and SIGINT unwind it with exit code
    128 plus the signal number, so a server started inside is stopped; the handlers are restored
    on the way out."""
    previous: dict[int, Any] = {}
    for sig in HANDLED_SIGNALS:
        with contextlib.suppress(ValueError):  # not the main thread: keep the default
            previous[sig] = signal.signal(sig, _on_signal)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_settings(args)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.serve is not None:
            # A signal to this command must stop the server it started, so each one unwinds.
            with unwind_on_stop_signals():
                return asyncio.run(serve_and_run(args))
        return asyncio.run(run_against(args, (args.base_url or DEFAULT_BASE_URL).rstrip("/")))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 128 + signal.SIGINT


if __name__ == "__main__":
    sys.exit(main())
