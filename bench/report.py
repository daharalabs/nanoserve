"""Render the README results section from the results JSON files, and compare two runs.

``load_results`` reads and checks every ``*.json`` file of a directory (schema 1, written by
``bench.sweep``), ``render_results`` turns the loaded files into Markdown, and
``headline_ratio`` compares a nanoserve file with a vLLM file. ``scripts/readme_sync.py`` calls
the first two. This module uses the standard library only, so the README check stays fast and
never imports torch.

The output is deterministic: no timestamps, files in the order they are given (``load_results``
sorts by file name), and one trailing newline. A missing value (JSON ``null``) prints as ``—``,
the infinite rate (the string ``"inf"``) prints as ``inf``, and floats print with one decimal;
request rates and SLO limits print without a trailing ``.0`` because they name settings, not
measurements.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from bench.metrics import peak_throughput, round_floats, throughput_at_slo

SCHEMA_VERSION = 1
DASH = "—"
NOT_MEASURED = "measure with the harness"

# The keys the report reads, as paths. A path that is absent names the file in the error.
_TOP_KEYS = (
    "engine",
    "model_label",
    "hardware",
    "seed",
    "warmup",
    "request",
    "slo",
    "workload",
    "server",
    "points",
    "headline",
)
_NESTED_KEYS = (
    ("slo", "ttft_ms"),
    ("slo", "tpot_ms"),
    ("workload", "name"),
    ("workload", "num_requests"),
    ("workload", "workload_sha256"),
    ("headline", "throughput_at_slo"),
    ("headline", "peak"),
)
_POINT_KEYS = (
    "request_rate",
    "num_requests",
    "num_ok",
    "num_failed",
    "output_throughput",
    "goodput",
    "ttft_ms_p50",
    "ttft_ms_p95",
    "tpot_ms_p50",
    "tpot_ms_p95",
)
_DISPLAY_ENGINE = {"nanoserve": "nanoserve", "vllm": "vLLM"}

# Where the README links to a results file, relative to the repository root.
RESULTS_DIR = "bench/results"
FILE_KEY = "_file"


class ResultsError(ValueError):
    """A results file is unreadable or does not follow schema 1, or a value cannot be shown."""


# --- loading --------------------------------------------------------------------------------------


def load_results(results_dir: Path) -> list[dict]:
    """Read every ``*.json`` of ``results_dir``, sorted by file name; check the schema.

    A directory that does not exist holds no results. A file marked ``"complete": false`` is a
    checkpoint of an unfinished run (``bench.sweep``) and raises ``ResultsError``. Each returned
    dictionary is the file's content plus ``_file``, the file's name, which the Source column
    links to.
    """
    if not results_dir.is_dir():
        return []
    loaded: list[dict] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
            raise ResultsError(f"{path.name} is not readable JSON ({err})") from err
        if not isinstance(data, dict):
            raise ResultsError(f"{path.name} must contain a JSON object")
        if data.get("complete") is False:
            raise ResultsError(
                f'{path.name} is a partial result ("complete": false), not a finished run; '
                f"resume the run or move the file out of {results_dir}"
            )
        _check_schema(path.name, data)
        loaded.append({**data, FILE_KEY: path.name})
    return loaded


def _check_schema(name: str, data: dict) -> None:
    version = data.get("schema_version")
    if version != SCHEMA_VERSION or isinstance(version, bool):
        raise ResultsError(
            f"{name} has schema_version {version!r}; this report reads schema {SCHEMA_VERSION}"
        )
    for key in _TOP_KEYS:
        if key not in data:
            raise ResultsError(f"{name} is missing key {key!r}")
    for outer, inner in _NESTED_KEYS:
        container = data[outer]
        if not isinstance(container, dict) or inner not in container:
            raise ResultsError(f"{name} is missing key '{outer}.{inner}'")
    for key in ("slo", "workload", "server"):
        if not isinstance(data[key], dict):
            raise ResultsError(f"{name}: {key!r} must be an object")
    for key in ("throughput_at_slo", "peak"):
        value = data["headline"][key]
        if value is not None and not isinstance(value, dict):
            raise ResultsError(f"{name}: 'headline.{key}' must be an object or null")
    points = data["points"]
    if not isinstance(points, list):
        raise ResultsError(f"{name}: 'points' must be a list")
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ResultsError(f"{name}: points[{index}] must be an object")
        for key in _POINT_KEYS:
            if key not in point:
                raise ResultsError(f"{name} is missing key 'points[{index}].{key}'")
    _check_headline(name, data)


def _check_headline(name: str, data: dict) -> None:
    """The stored headline must be what ``bench.metrics`` picks from the stored points.

    The headline is a copy of two of the points' values; a hand edit of either would otherwise
    print a number that no point backs. Floats are compared after the rounding the sweep applies.
    """
    try:
        expected = {
            "throughput_at_slo": throughput_at_slo(data["points"], data["slo"]["ttft_ms"]),
            "peak": peak_throughput(data["points"]),
        }
    except (TypeError, KeyError, ValueError) as err:
        raise ResultsError(f"{name}: the points cannot be ranked ({err})") from err
    for key, value in expected.items():
        if round_floats(value) != round_floats(data["headline"][key]):
            raise ResultsError(
                f"{name}: 'headline.{key}' does not match its points "
                f"(stored {_shorten(data['headline'][key])}, recomputed {_shorten(value)})"
            )


# --- formatting -----------------------------------------------------------------------------------


def _text(value: Any) -> str:
    """The value as one line of text; a newline is an error."""
    text = str(value)
    if "\n" in text or "\r" in text:
        raise ResultsError(f"value {text!r} must be a single line")
    return text


def _cell(value: Any) -> str:
    """Make a value safe inside a Markdown table cell."""
    return _text(value).replace("|", "\\|")


def _num(value: Any, decimals: int = 1) -> str:
    """A measured number: ``decimals`` places for a float, ``inf`` for infinity, ``—`` if missing."""
    if value is None:
        return DASH
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
        return f"{value:.{decimals}f}"
    return _text(value)


def _setting(value: Any) -> str:
    """A setting such as a request rate or an SLO limit: ``4`` for 4.0, ``inf`` for infinity.

    A whole number prints without a decimal and any other float with ``repr``; neither uses an
    exponent for the sizes a rate or an SLO takes.
    """
    if isinstance(value, float) and math.isfinite(value):
        return str(int(value)) if value.is_integer() else repr(value)
    return _num(value)


def _percent(fraction: Any) -> str:
    if isinstance(fraction, int | float) and not isinstance(fraction, bool):
        return _num(float(fraction) * 100)
    return _num(fraction)


def _engine_name(engine: Any) -> str:
    return _DISPLAY_ENGINE.get(engine, str(engine))


def _get(data: Any, *path: str) -> Any:
    """``data[a][b]...``, or None when a step is missing or not a mapping."""
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


# --- the headline ratio ---------------------------------------------------------------------------


def _rates(result: dict) -> list[Any]:
    return [point.get("request_rate") for point in result.get("points") or []]


def _shorten(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _missing(value: Any) -> bool:
    """True for a value the file does not carry: absent (None), or an empty list or object."""
    return value is None or (isinstance(value, list | dict) and not value)


# The labels that read as plurals ("client settings differ"); the others take "differs".
_PLURAL_LABELS = frozenset({"client settings"})


def headline_ratio(ours: dict, theirs: dict) -> tuple[float | None, str]:
    """Our throughput at the SLO over theirs, or ``None`` and the reason it cannot be compared.

    Either run with an unknown ``hardware`` (``"unknown"`` or null) cannot be compared: two
    unknowns would match as equal. The two runs must agree, in this order, on ``hardware``,
    ``workload.workload_sha256``, ``slo``, ``request``, the list of rates, ``seed``, ``warmup``,
    ``model_label`` and ``client_settings`` (the request timeout and health interval, risk 29);
    a field that is missing on both sides is not comparable ("<field> is missing on both
    sides"), because two absences would match as equal. Then ``server.engine.dtype`` must be
    resolved on both sides (a result without one is not comparable, vLLM's included) and equal,
    and ``server.engine.attention_backend`` must be equal when both sides report one. The reason
    names the first field that differs. The ratio is the output throughput at the SLO of
    ``ours`` over that of ``theirs`` (the ``throughput_at_slo`` headline, not the peak).
    """
    if any(result.get("hardware") in (None, "unknown") for result in (ours, theirs)):
        return None, "hardware is unknown"
    checks: list[tuple[str, Any, Any]] = [
        ("hardware", ours.get("hardware"), theirs.get("hardware")),
        (
            "workload.workload_sha256",
            _get(ours, "workload", "workload_sha256"),
            _get(theirs, "workload", "workload_sha256"),
        ),
        ("slo", ours.get("slo"), theirs.get("slo")),
        ("request", ours.get("request"), theirs.get("request")),
        ("request rates", _rates(ours), _rates(theirs)),
        ("seed", ours.get("seed"), theirs.get("seed")),
        ("warmup", ours.get("warmup"), theirs.get("warmup")),
        ("model_label", ours.get("model_label"), theirs.get("model_label")),
        ("client settings", ours.get("client_settings"), theirs.get("client_settings")),
    ]
    for name, ours_value, theirs_value in checks:
        plural = name in _PLURAL_LABELS
        if _missing(ours_value) and _missing(theirs_value):
            return None, f"{name} {'are' if plural else 'is'} missing on both sides"
        if ours_value != theirs_value:
            differ = "differ" if plural else "differs"
            return None, (
                f"{name} {differ} (ours {_shorten(ours_value)}, theirs {_shorten(theirs_value)})"
            )

    our_dtype = _get(ours, "server", "engine", "dtype")
    their_dtype = _get(theirs, "server", "engine", "dtype")
    if our_dtype is None or their_dtype is None:
        side = (
            "both sides"
            if our_dtype is None and their_dtype is None
            else ("ours" if our_dtype is None else "theirs")
        )
        return None, f"server.engine.dtype is missing on {side}"
    our_backend = _get(ours, "server", "engine", "attention_backend")
    their_backend = _get(theirs, "server", "engine", "attention_backend")
    for name, ours_value, theirs_value in (
        ("server.engine.dtype", our_dtype, their_dtype),
        ("server.engine.attention_backend", our_backend, their_backend),
    ):
        if ours_value is not None and theirs_value is not None and ours_value != theirs_value:
            return None, (
                f"{name} differs (ours {_shorten(ours_value)}, theirs {_shorten(theirs_value)})"
            )

    our_throughput = _get(ours, "headline", "throughput_at_slo", "output_throughput")
    their_throughput = _get(theirs, "headline", "throughput_at_slo", "output_throughput")
    if our_throughput is None:
        return None, "ours has no point that met the SLO"
    if their_throughput is None:
        return None, "theirs has no point that met the SLO"
    if their_throughput <= 0:
        return None, "theirs has no throughput at the SLO to divide by"
    return our_throughput / their_throughput, ""


# --- rendering ------------------------------------------------------------------------------------

_PLACEHOLDER_SOURCE = "`make bench` (see Benchmark it)"
_PLACEHOLDER_VLLM_SOURCE = "S11 (A100)"


def _placeholder_table() -> str:
    rows = [
        "| Engine | Hardware | Throughput (tok/s) | p95 TTFT (ms) | Source |",
        "|---|---|---|---|---|",
        f"| nanoserve | any | {NOT_MEASURED} | {NOT_MEASURED} | {_PLACEHOLDER_SOURCE} |",
        (
            f"| vLLM | same GPU, same model | {NOT_MEASURED} | {NOT_MEASURED} "
            f"| {_PLACEHOLDER_VLLM_SOURCE} |"
        ),
    ]
    return "\n".join(rows) + "\n"


_SUMMARY_HEADER = (
    "| Engine | Hardware | Model | Workload | Throughput at p95 TTFT ≤ SLO (tok/s) "
    "| at rate (req/s) | p95 TTFT (ms) | Peak (tok/s) | KV blocks | Source |"
)
_POINT_HEADER = (
    "| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) "
    "| TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) "
    "| KV slot utilisation, max (%) | Preemptions | Discarded tokens |"
)


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _bracket(result: dict, headline: dict) -> str:
    """The rate of the headline and why the next higher rate did not qualify."""
    rate = _setting(headline.get("request_rate"))
    next_rate = headline.get("next_rate")
    if next_rate is None:
        return f"at {rate} req/s; highest rate swept"
    next_text = _setting(next_rate)
    failed = any(
        point.get("request_rate") == next_rate and (point.get("num_failed") or 0) > 0
        for point in result["points"]
    )
    if failed:
        return f"at {rate} req/s; {next_text} req/s had failed requests"
    return (
        f"at {rate} req/s; {next_text} req/s exceeded p95 TTFT ≤ "
        f"{_setting(result['slo']['ttft_ms'])} ms"
    )


def _summary_row(result: dict) -> str:
    at_slo = result["headline"]["throughput_at_slo"]
    peak = result["headline"]["peak"]
    workload = result["workload"]
    if at_slo is None:
        headline_cells = ["no point met the SLO", DASH, DASH]
    else:
        headline_cells = [
            _cell(_num(at_slo.get("output_throughput"))),
            _cell(_bracket(result, at_slo)),
            _cell(_num(at_slo.get("ttft_ms_p95"))),
        ]
    peak_cell = _num(None if peak is None else peak.get("output_throughput"))
    workload_name = workload["name"]
    if workload.get("verified") is False:
        workload_name = f"{workload_name} (unverified file)"
    name = result.get(FILE_KEY)
    source = DASH if name is None else f"[{_cell(name)}]({RESULTS_DIR}/{_cell(name)})"
    return _row(
        [
            _cell(_engine_name(result["engine"])),
            _cell(result["hardware"]),
            _cell(result["model_label"]),
            _cell(f"{workload_name}, {_setting(workload['num_requests'])} requests per point"),
            *headline_cells,
            _cell(peak_cell),
            _cell(_num(_get(result, "server", "engine", "num_kv_blocks"))),
            source,
        ]
    )


def _placeholder_vllm_row() -> str:
    return _row(
        [
            "vLLM",
            DASH,
            DASH,
            DASH,
            NOT_MEASURED,
            DASH,
            NOT_MEASURED,
            NOT_MEASURED,
            DASH,
            _PLACEHOLDER_VLLM_SOURCE,
        ]
    )


def _machine_parts(engine: Any, env: dict) -> list[str]:
    """``device <engine device>`` and the machine's name, labelled GPU or chip."""
    parts: list[str] = []
    device = engine.get("device") if isinstance(engine, dict) else None
    if device is not None:
        parts.append(f"device {_num(device)}")
    if env.get("gpu_name"):
        parts.append(f"GPU {_num(env['gpu_name'])}")
    elif env.get("chip"):
        parts.append(f"chip {_num(env['chip'])}")
    return parts


def _stamp_line(result: dict) -> str:
    env = _get(result, "server", "env")
    engine = _get(result, "server", "engine")
    parts: list[str] = []
    if isinstance(env, dict):
        commit = env.get("git_commit")
        commit_text = DASH if commit is None else str(commit)[:12]
        if commit is not None and env.get("git_dirty") is True:
            commit_text += " (dirty)"
        parts += [
            *_machine_parts(engine, env),
            f"torch {_num(env.get('torch'))}",
            f"nanoserve commit {commit_text}",
        ]
    elif isinstance(engine, dict) and engine.get("device") is not None:
        parts.append(f"device {_num(engine['device'])}")
    if isinstance(engine, dict):
        parts += [
            f"dtype {_num(engine.get('dtype'))}",
            f"num_kv_blocks {_num(engine.get('num_kv_blocks'))}",
            f"kv_budget_bytes {_num(engine.get('kv_budget_bytes'))}",
        ]
    if not parts:
        return "Stamp: not reported by the server."
    return _text("Stamp: " + "; ".join(parts) + ".")


# The KV columns need at least this many ``/health`` polls. The first poll lands at the start of
# the point, before any request is admitted, so a short point's maximum would read as idle. A
# chosen value; a file without ``health_samples`` is shown as it is.
MIN_HEALTH_SAMPLES = 3


def _kv_percent(point: dict, key: str) -> str:
    samples = point.get("health_samples")
    if isinstance(samples, int) and not isinstance(samples, bool) and samples < MIN_HEALTH_SAMPLES:
        return DASH
    return _percent(point.get(key))


def _point_row(point: dict) -> str:
    return _row(
        [
            _cell(_setting(point["request_rate"])),
            _cell(f"{_num(point['num_ok'])} / {_num(point['num_requests'])}"),
            _cell(_num(point["output_throughput"])),
            _cell(_num(point["ttft_ms_p50"])),
            _cell(_num(point["ttft_ms_p95"])),
            _cell(_num(point["tpot_ms_p50"])),
            _cell(_num(point["tpot_ms_p95"])),
            _cell(_num(point["goodput"], 3)),  # req/s: mostly below 1 on this hardware
            _cell(_kv_percent(point, "kv_pool_used_max")),
            _cell(_kv_percent(point, "kv_slot_utilization_max")),
            _cell(_num(point.get("preemptions"))),
            _cell(_num(point.get("discarded_tokens"))),
        ]
    )


MAX_REASON_CHARS = 120


def _reason_text(reason: Any) -> str:
    """A failure reason on one line, shortened, and safe inside the Markdown of a details block."""
    text = " ".join(str(reason).split())
    if len(text) > MAX_REASON_CHARS:
        text = text[: MAX_REASON_CHARS - 3] + "..."
    return html.escape(text, quote=False)


def _failures_line(result: dict) -> str | None:
    """``Failures: <rate> req/s: <reason> ×<n>, ...`` for the points that had any, or None."""
    groups: list[str] = []
    for point in result["points"]:
        reasons = point.get("failure_reasons")
        failed = point.get("num_failed") or 0
        if isinstance(reasons, dict) and reasons:
            counts = ", ".join(f"{_reason_text(key)} ×{_num(n)}" for key, n in reasons.items())
        elif failed:
            counts = f"{_num(failed)} failed"
        else:
            continue
        groups.append(f"{_setting(point['request_rate'])} req/s: {counts}")
    return _text("Failures: " + "; ".join(groups)) if groups else None


def _details(result: dict) -> str:
    slo = result["slo"]
    ttft, tpot = _setting(slo["ttft_ms"]), _setting(slo["tpot_ms"])
    rates = ", ".join(_setting(rate) for rate in _rates(result))
    failures = _failures_line(result)
    title = ", ".join(
        _text(part)
        for part in (_engine_name(result["engine"]), result["hardware"], result["model_label"])
    )
    lines = [
        "<details>",
        f"<summary>{html.escape(title)}: sweep</summary>",
        "",
        _text(
            f"Run: seed {_setting(result['seed'])}, warmup {_setting(result['warmup'])}, "
            f"{_setting(result['workload']['num_requests'])} requests per point, "
            f"rates {rates} req/s."
        ),
        "",
        _text(
            f"SLO: p95 TTFT ≤ {ttft} ms; goodput counts requests with TTFT ≤ {ttft} ms "
            f"and TPOT ≤ {tpot} ms."
        ),
        "",
        _stamp_line(result),
        "",
        _POINT_HEADER,
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(_point_row(point) for point in result["points"]),
        "",
        *([failures, ""] if failures else []),
        "</details>",
    ]
    return "\n".join(lines)


def _sentences(results: list[dict]) -> list[str]:
    """One sentence per comparable nanoserve and vLLM pair."""
    out: list[str] = []
    for ours in results:
        if ours["engine"] != "nanoserve":
            continue
        for theirs in results:
            if theirs["engine"] != "vllm":
                continue
            ratio, _ = headline_ratio(ours, theirs)
            if ratio is None:
                continue
            limit = _setting(ours["slo"]["ttft_ms"])
            out.append(
                _text(
                    f"nanoserve reached {ratio * 100:.1f}% of vLLM's output throughput at equal "
                    f"p95 TTFT (both ≤ {limit} ms) on {ours['hardware']} / {ours['model_label']}."
                )
            )
    return out


def render_results(results: list[dict]) -> str:
    """The README results section for the loaded files, in the order given.

    With no files it is the placeholder table. Otherwise: a sentence per comparable
    nanoserve and vLLM pair, one summary table with a row per file (and a vLLM placeholder row
    while no vLLM file exists), then a ``<details>`` block per file with its sweep.
    """
    if not results:
        return _placeholder_table()
    blocks = _sentences(results)
    rows = [_summary_row(result) for result in results]
    if not any(result["engine"] == "vllm" for result in results):
        rows.append(_placeholder_vllm_row())
    blocks.append("\n".join([_SUMMARY_HEADER, "|---|---|---|---|---|---|---|---|---|---|", *rows]))
    blocks.extend(_details(result) for result in results)
    return "\n\n".join(blocks) + "\n"
