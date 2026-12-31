"""One benchmark run: warmup, then one sweep point per request rate, then the results JSON.

``run_sweep`` reads the model id and the server's ``/health`` stamp once, sends the warmup
requests one at a time (results discarded), runs ``bench.harness.run_point`` for each rate on its
own slice of the sample, and returns the results dictionary. ``write_results`` writes it as
strict JSON. ``bench.run_ours`` is the command line around both.

The sample is split without reuse (S09 plan D6, D13): the first ``warmup`` items are the warmup,
and point k gets items ``[warmup + k * n, warmup + (k + 1) * n)``, so no prompt is sent twice in
a run (a repeated prompt would be a prefix-cache hit on an engine that has one). Each point
records the ``workload_sha256`` of its slice.

The hardware label (D14) comes from the stamp the server took of itself, never from the client's
platform: the GPU name on CUDA, ``"<chip> (MPS)"`` on MPS, ``"<platform> (CPU)"`` on CPU, and
``"unknown"`` when the server does not say.

Checkpoints and resume (S11 plan, D4). With ``checkpoint_path`` the partial result (the final
shape plus ``"complete": false``) is written after every point, atomically, to
``<result file stem>.partial.json``, and ``on_point`` is called with the point. ``resume=True``
keeps the points of such a file when every field that makes two runs comparable matches the
current run and refuses with ``ResumeError`` otherwise; the warmup runs again, because the server
is cold after a restart. ``bench.report.load_results`` rejects a file marked incomplete, so a
partial that lands in a results directory is an error and never a row.

The client side makes no torch call: ``client_env`` reads the Python and platform strings, the
httpx version and ``git_state``.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import resource
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from bench.harness import POOL_HEADROOM, read_health, run_point, served_model
from bench.metrics import (
    DECIMALS,
    compute_point,
    peak_throughput,
    round_floats,
    throughput_at_slo,
)
from bench.workloads.sharegpt import WorkItem, workload_sha256
from nanoserve.utils.logging import git_state

SCHEMA_VERSION = 1
# Open files kept free beyond one socket per request and the poller's headroom (a chosen margin,
# for the log file, the dataset and whatever else the process holds open).
OPEN_FILE_MARGIN = 64
# The raw ``kv`` readings of the health summary are used for the deltas and not written.
_HEALTH_KEYS_DROPPED = ("kv_before", "kv_after")


# A checkpoint is ``<result file stem>.partial.json``.
PARTIAL_SUFFIX = ".partial.json"
# The fields of the server's stamp that a resume compares, besides the fields of the sweep itself
# (the commit, the versions and the settings the server resolved; a key the stamp does not carry
# is None on both sides). The KV capacity is left out on purpose: it is measured from the free
# memory at start and may differ by a little after a restart.
RESUME_ENGINE_KEYS = (
    "dtype",
    "attention_backend",
    "device",
    "max_model_len",
    "gpu_memory_utilization",
    "vllm_version",
)
RESUME_ENV_KEYS = (
    "git_commit",
    "git_dirty",
    "nanoserve",
    "torch",
    "transformers",
    "vllm",
    "python",
    "gpu_name",
)


class OpenFileLimitError(RuntimeError):
    """The process may open too few files for the number of concurrent requests."""


class ResumeError(ValueError):
    """The checkpoint cannot be resumed: it is unreadable or belongs to another run."""


def parse_rates(text: str) -> list[float]:
    """``"1,2,inf"`` as ``[1.0, 2.0, inf]``. Rejects an empty list, NaN and rates of 0 or less."""
    parts = [part.strip() for part in text.split(",")]
    rates: list[float] = []
    for part in parts:
        try:
            rate = float(part)
        except ValueError:
            raise ValueError(f"not a request rate: {part!r}") from None
        if math.isnan(rate) or rate <= 0:
            raise ValueError(f"a request rate must be positive and not NaN, got {part!r}")
        rates.append(rate)
    return rates


def client_env() -> dict[str, Any]:
    """The client's own stamp: Python, platform, httpx and the git state. No torch call."""
    commit, dirty = git_state()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "httpx": httpx.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
    }


def hardware_label(engine_info: dict[str, Any] | None, env: dict[str, Any] | None) -> str:
    """The D14 label from the server's stamp, or ``"unknown"`` when it cannot say."""
    if not isinstance(engine_info, dict) or not isinstance(env, dict):
        return "unknown"
    device = engine_info.get("device")
    if device == "cuda":
        name = env.get("gpu_name")
        return str(name) if name else "unknown"
    if device == "mps":
        chip = env.get("chip")
        return f"{chip} (MPS)" if chip else "unknown"
    if device == "cpu":
        host = env.get("platform")
        return f"{host} (CPU)" if host else "unknown"
    return "unknown"


def slug(text: str) -> str:
    """Lowercase, runs of non-alphanumerics become ``-``, no ``-`` at either end."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def result_file_name(engine: str, hardware: str, model_label: str, workload: str) -> str:
    """``{engine}__{hardware}__{model_label}__{workload}.json`` with each part slugged."""
    parts = (engine, hardware, model_label, workload)
    return "__".join(slug(part) for part in parts) + ".json"


def check_open_files(num_items: int) -> None:
    """Raise ``OpenFileLimitError`` when the soft open-file limit cannot hold the point.

    A point opens one connection per request plus ``POOL_HEADROOM`` for the poller, and
    ``OPEN_FILE_MARGIN`` more are kept free. The check reads this process's soft limit, which
    can differ from the shell's (see the README, "Benchmark it").
    """
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = num_items + POOL_HEADROOM + OPEN_FILE_MARGIN
    if soft != resource.RLIM_INFINITY and soft < needed:
        raise OpenFileLimitError(
            f"the open-file limit is {soft} but a point of {num_items} requests needs "
            f"{needed}; raise it with `ulimit -n {needed}` and run again"
        )


def _delta(before: dict[str, Any] | None, after: dict[str, Any] | None, key: str) -> int | None:
    if before is None or after is None:
        return None
    start, end = before.get(key), after.get(key)
    numbers = (int, float)
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if not isinstance(start, numbers) or not isinstance(end, numbers):
        return None
    return int(end - start)


def _point(
    records: list,
    summary: dict[str, Any],
    *,
    rate: float,
    slice_items: list[WorkItem],
    slo_ttft_ms: float,
    slo_tpot_ms: float,
) -> dict[str, Any]:
    kv_before, kv_after = summary.get("kv_before"), summary.get("kv_after")
    point = compute_point(
        records,
        request_rate=rate,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
        workload_sha256=workload_sha256(slice_items),
    )
    point.update({k: v for k, v in summary.items() if k not in _HEALTH_KEYS_DROPPED})
    point["preemptions"] = _delta(kv_before, kv_after, "num_preemptions_total")
    point["discarded_tokens"] = _delta(kv_before, kv_after, "num_discarded_tokens_total")
    return point


def checkpoint_file(checkpoint_path: Path, file_name: str) -> Path:
    """Where the partial result of the run named ``file_name`` is kept.

    A path that ends in ``.json`` is the file itself. Any other path is a directory, and the file
    is ``<file_name without .json>.partial.json`` in it. The name is only known after the stamp
    is read (the hardware is part of it), which is why a directory is accepted.
    """
    if checkpoint_path.suffix == ".json":
        return checkpoint_path
    return checkpoint_path / (file_name.removesuffix(".json") + PARTIAL_SUFFIX)


def write_checkpoint(path: Path, partial: dict[str, Any]) -> None:
    """Write ``partial`` as strict JSON, atomically: a kill leaves the old file or the new one."""
    text = json.dumps(round_floats(partial), allow_nan=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _comparable(result: dict[str, Any]) -> dict[str, Any]:
    """The fields that must be equal for a partial result to belong to the current run.

    They are the fields ``bench.report.headline_ratio`` compares, plus the engine, the served
    model, ``workload.num_requests``, the temperature, the client's commit and the server's
    commit and versions (``RESUME_ENGINE_KEYS``, ``RESUME_ENV_KEYS``). Floats are rounded as the
    file stores them. The keys are the names a ``ResumeError`` gives, in the order they are
    compared.
    """
    server = _mapping(result.get("server"))
    engine, env = _mapping(server.get("engine")), _mapping(server.get("env"))
    request, slo = _mapping(result.get("request")), _mapping(result.get("slo"))
    workload = _mapping(result.get("workload"))
    settings = _mapping(result.get("client_settings"))
    view: dict[str, Any] = {
        "engine": result.get("engine"),
        "model": result.get("model"),
        "model_label": result.get("model_label"),
        "hardware": result.get("hardware"),
        "request.endpoint": request.get("endpoint"),
        "request.temperature": request.get("temperature"),
        "request.ignore_eos": request.get("ignore_eos"),
        "slo.ttft_ms": slo.get("ttft_ms"),
        "slo.tpot_ms": slo.get("tpot_ms"),
        "warmup": result.get("warmup"),
        "seed": result.get("seed"),
        "workload.name": workload.get("name"),
        "workload.num_requests": workload.get("num_requests"),
        "workload.workload_sha256": workload.get("workload_sha256"),
        "client_settings.request_timeout_s": settings.get("request_timeout_s"),
        "client_settings.health_interval_s": settings.get("health_interval_s"),
        "client_env.git_commit": _mapping(result.get("client_env")).get("git_commit"),
        "server_env_overrides": result.get("server_env_overrides"),
    }
    view.update({f"server.engine.{key}": engine.get(key) for key in RESUME_ENGINE_KEYS})
    view.update({f"server.env.{key}": env.get(key) for key in RESUME_ENV_KEYS})
    return round_floats(view)


def refuse_to_clobber(path: Path) -> None:
    """Raise ``ResumeError`` when ``path`` is a checkpoint with points, or cannot be read.

    A run that does not resume would overwrite the file at its first new point and lose the
    measured points. A missing file, or a partial with no points, is fine.
    """
    if not path.exists():
        return
    try:
        points = json.loads(path.read_text(encoding="utf-8")).get("points")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as error:
        raise ResumeError(
            f"cannot start: {path} is not readable JSON ({error}); remove it, or resume"
        ) from error
    if points:
        raise ResumeError(
            f"cannot start: {path} holds {len(points)} measured points of an earlier run; "
            f"pass resume (--resume) to continue it, or remove the file to start over"
        )


def _differs(name: str, partial: Any, now: Any, path: Path) -> ResumeError:
    return ResumeError(
        f"cannot resume from {path}: {name} differs (partial {partial!r}, now {now!r}); "
        f"delete the file to start the run over"
    )


def load_checkpoint(
    path: Path,
    current: dict[str, Any],
    *,
    rates: list[float],
    slices: list[list[WorkItem]],
) -> dict[str, Any] | None:
    """The partial result at ``path`` when it belongs to the run ``current`` describes.

    ``current`` is the result dictionary the run would write now, without points. Returns None
    when there is no file. Raises ``ResumeError`` when the file is unreadable, is not marked
    ``"complete": false``, differs from ``current`` in any ``_comparable`` field, holds more points
    than there are rates, or holds a point whose rate or ``workload_sha256`` is not that of the
    point at the same position of this run.
    """
    if not path.exists():
        return None
    try:
        partial = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResumeError(f"cannot resume: {path} is not readable JSON ({error})") from error
    if not isinstance(partial, dict):
        raise ResumeError(f"cannot resume: {path} must contain a JSON object")
    if partial.get("complete") is not False:
        raise ResumeError(f'cannot resume: {path} is not a partial result ("complete": false)')
    before, now = _comparable(partial), _comparable(current)
    for name, value in before.items():
        if value != now[name]:
            raise _differs(name, value, now[name], path)
    points = partial.get("points")
    if not isinstance(points, list) or not all(isinstance(point, dict) for point in points):
        raise ResumeError(f"cannot resume: {path} has no list of points")
    if len(points) > len(rates):
        raise ResumeError(
            f"cannot resume from {path}: it holds {len(points)} points but this run has "
            f"{len(rates)} rates"
        )
    for k, point in enumerate(points):
        expected_rate = "inf" if math.isinf(rates[k]) else round(rates[k], DECIMALS)
        if point.get("request_rate") != expected_rate:
            raise _differs(
                f"points[{k}].request_rate", point.get("request_rate"), expected_rate, path
            )
        expected_hash = workload_sha256(slices[k])
        if point.get("workload_sha256") != expected_hash:
            raise _differs(
                f"points[{k}].workload_sha256", point.get("workload_sha256"), expected_hash, path
            )
    return partial


async def run_sweep(
    base_url: str,
    *,
    engine: str,
    items: list[WorkItem],
    workload: dict[str, Any],
    rates: list[float],
    seed: int,
    temperature: float,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    warmup: int,
    request_timeout: float,
    health_interval: float,
    model_label: str | None,
    server_env_overrides: dict[str, str] | None = None,
    check_output: Callable[[str], None] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    hardware: str | None = None,
    server_stamp: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    on_point: Callable[[dict[str, Any]], None] | None = None,
    resume: bool = False,
    replace_checkpoint: bool = False,
    check_point: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the warmup and every point against ``base_url`` and return the results dictionary.

    ``items`` is the whole sample: ``warmup`` warmup items, then ``n`` items per rate, so its
    length must be ``warmup + n * len(rates)``; ``n`` is recorded as ``workload.num_requests``.
    ``workload`` is ``workload_meta`` of the whole sample. ``server_env_overrides`` is the
    ``NANOSERVE_*`` environment the command gave the server it started (None when it did not
    start the server and cannot know). ``check_output`` is called with the
    results file name after the stamp is read and before the warmup (the CLI refuses an existing
    file there, not after a long run). ``progress`` is called with each finished point.

    ``hardware`` and ``server_stamp`` (``{"engine": dict | None, "env": dict | None}``) replace
    what the server's ``/health`` says: vLLM's healthy ``/health`` is an empty 200, so its caller
    supplies both. Without ``hardware`` the label is made from the stamp in use (``/health``'s or
    the injected one). ``/health`` must still answer 200.

    ``checkpoint_path`` (a directory, or a file name ending in ``.json``; see ``checkpoint_file``)
    makes the run write its partial result after every point and then call ``on_point(point)``.
    ``on_point`` is also called without a checkpoint. With ``resume`` the points of the existing
    partial are kept when it is the same run (``load_checkpoint``) and only the rest is run; the
    warmup runs again unless every point is already done, in which case nothing is sent and the
    result is returned as if it had just been measured. ``on_point`` and ``progress`` see only
    the points this call ran. ``check_point`` is called with each new point before it is
    checkpointed (the fixed-length workload checks its token totals there); a raise stops the run
    and leaves the point out of the checkpoint.

    Without ``resume``, a checkpoint file that already holds points (or cannot be read) is not
    overwritten: the run refuses with ``ResumeError`` before the warmup, because the points cost
    a measurement. ``replace_checkpoint`` overwrites it (the CLI's ``--overwrite``); a partial
    with no points is always replaced.

    Raises ``RuntimeError`` when the server's ``/health`` is not a 200 (the run stops before the
    warmup), ``ResumeError`` when ``resume`` finds a partial that is not this run or a run
    without ``resume`` finds a partial that holds points, and
    ``OpenFileLimitError`` when the process cannot hold a point's connections.
    """
    if not rates:
        raise ValueError("rates must not be empty")
    # The file stores the SLOs rounded and the report recomputes the headline from them, so the
    # headline is picked with the same rounded SLOs.
    slo_ttft_ms, slo_tpot_ms = round(slo_ttft_ms, DECIMALS), round(slo_tpot_ms, DECIMALS)
    if warmup < 0:
        raise ValueError(f"warmup must be 0 or more, got {warmup}")
    per_point, remainder = divmod(len(items) - warmup, len(rates))
    if per_point < 1 or remainder:
        raise ValueError(
            f"{len(items)} items cannot be split into {warmup} warmup items and {len(rates)} "
            f"equal points of at least 1 request"
        )
    started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    slices = [
        items[warmup + k * per_point : warmup + (k + 1) * per_point] for k in range(len(rates))
    ]

    async with httpx.AsyncClient() as client:
        model = await served_model(client, base_url)
        health = await read_health(client, base_url)
    if health is None:
        raise RuntimeError(f"{base_url}/health is not answering 200; the server is not ready")
    if server_stamp is None:
        server = {"engine": health.get("engine") or None, "env": health.get("env") or None}
    else:
        server = {"engine": server_stamp.get("engine"), "env": server_stamp.get("env")}
    if hardware is None:
        hardware = hardware_label(server["engine"], server["env"])
    label = model_label or model
    client = client_env()  # with the stamp, before the load starts
    file_name = result_file_name(engine, hardware, label, workload["name"])
    if check_output is not None:
        check_output(file_name)

    def result_with(points: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "engine": engine,
            "model": model,
            "model_label": label,
            "hardware": hardware,
            "server": server,
            "client_env": client,
            "client_settings": {
                "request_timeout_s": request_timeout,
                "health_interval_s": health_interval,
            },
            "workload": {**workload, "num_requests": per_point},
            "request": {
                "endpoint": "/v1/completions",
                "temperature": temperature,
                "ignore_eos": True,
            },
            "slo": {"ttft_ms": slo_ttft_ms, "tpot_ms": slo_tpot_ms},
            "warmup": warmup,
            "seed": seed,
            "server_env_overrides": (
                None if server_env_overrides is None else dict(sorted(server_env_overrides.items()))
            ),
            "points": points,
            "headline": {
                "throughput_at_slo": throughput_at_slo(points, slo_ttft_ms),
                "peak": peak_throughput(points),
            },
            "started_at": started_at,
        }

    checkpoint = None if checkpoint_path is None else checkpoint_file(checkpoint_path, file_name)
    if checkpoint is not None and not resume and not replace_checkpoint:
        refuse_to_clobber(checkpoint)
    points: list[dict[str, Any]] = []
    if resume and checkpoint is not None:
        partial = load_checkpoint(checkpoint, result_with([]), rates=rates, slices=slices)
        if partial is not None:
            points = round_floats(partial["points"])
            started_at = partial.get("started_at", started_at)
            for point in points:
                if check_point is not None:
                    check_point(point)

    point_args = {
        "seed": seed,
        "temperature": temperature,
        "request_timeout": request_timeout,
        "health_interval": health_interval,
    }
    if len(points) < len(rates):  # a cold server needs its warmup; a finished run sends nothing
        for item in items[:warmup]:  # one at a time, results discarded
            check_open_files(1)
            await run_point(base_url, model, [item], rate=math.inf, **point_args)

    for k in range(len(points), len(rates)):
        slice_items = slices[k]
        check_open_files(len(slice_items))
        records, summary = await run_point(
            base_url, model, slice_items, rate=rates[k], **point_args
        )
        point = _point(
            records,
            summary,
            rate=rates[k],
            slice_items=slice_items,
            slo_ttft_ms=slo_ttft_ms,
            slo_tpot_ms=slo_tpot_ms,
        )
        if check_point is not None:
            try:
                check_point(point)
            except ValueError as error:
                if checkpoint is None or not points:
                    raise
                raise ValueError(
                    f"{error}; the {len(points)} finished point(s) before it are kept in "
                    f"{checkpoint}: fix the cause and run again with resume (--resume), which "
                    f"repeats this point and the ones after it"
                ) from error
        points.append(point)
        if checkpoint is not None:
            write_checkpoint(checkpoint, {**result_with(points), "complete": False})
        if on_point is not None:
            on_point(point)
        if progress is not None:
            progress(point)

    return result_with(points)


def results_path(result: dict[str, Any], out_dir: Path) -> Path:
    name = result_file_name(
        result["engine"], result["hardware"], result["model_label"], result["workload"]["name"]
    )
    return out_dir / name


def write_results(result: dict[str, Any], out_dir: Path, *, overwrite: bool = False) -> Path:
    """Write ``result`` as strict JSON under the D14 file name and return the path.

    Floats are rounded to 3 decimals. The text is built first, so a value that is not valid
    JSON (NaN, infinity) raises ``ValueError`` before a file is touched. An existing file raises
    ``FileExistsError`` unless ``overwrite`` is true.
    """
    text = json.dumps(round_floats(result), allow_nan=False, indent=2, sort_keys=True) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = results_path(result, out_dir)
    with open(path, "w" if overwrite else "x", encoding="utf-8") as handle:
        handle.write(text)
    return path
