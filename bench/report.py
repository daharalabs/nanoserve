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


# The two settings the design matches between the engines (design section 7). They are compared
# only when both results carry them, because a result from before the stamp held them has neither.
_MATCHED_SETTINGS = ("max_model_len", "gpu_memory_utilization")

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
    and ``server.engine.attention_backend``, ``server.engine.max_model_len`` and
    ``server.engine.gpu_memory_utilization`` must each be equal when both sides report one. The reason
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
        *(
            (
                f"server.engine.{field}",
                _get(ours, "server", "engine", field),
                _get(theirs, "server", "engine", field),
            )
            for field in _MATCHED_SETTINGS
        ),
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


def _vllm_stamp_parts(engine: Any, env: Any) -> list[str]:
    """The stamp of a vLLM result: its version, torch, dtype, matched settings and KV capacity.

    The version and torch come from ``server.engine`` (vLLM's own venv) and fall back to
    ``server.env``; a value the file does not carry prints as a dash.
    """
    engine = engine if isinstance(engine, dict) else {}
    env = env if isinstance(env, dict) else {}
    parts = _machine_parts(engine, env)
    parts += [
        f"vLLM {_num(engine.get('vllm_version', env.get('vllm')))}",
        f"torch {_num(engine.get('torch', env.get('torch')))}",
        f"dtype {_num(engine.get('dtype'))}",
        f"max_model_len {_setting(engine.get('max_model_len'))}",
        f"gpu_memory_utilization {_setting(engine.get('gpu_memory_utilization'))}",
        f"kv_cache_tokens {_setting(engine.get('kv_cache_tokens'))}",
        f"kv_cache_gib {_setting(engine.get('kv_cache_gib'))}",
    ]
    return parts


def _stamp_line(result: dict) -> str:
    env = _get(result, "server", "env")
    engine = _get(result, "server", "engine")
    if result.get("engine") == "vllm":
        if not isinstance(engine, dict) and not isinstance(env, dict):
            return "Stamp: not reported by the server."
        return _text("Stamp: " + "; ".join(_vllm_stamp_parts(engine, env)) + ".")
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
        for part in (
            _engine_name(result["engine"]),
            result["hardware"],
            result["model_label"],
            workload_title(result["workload"]),
        )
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


HEADLINE_WORKLOAD = "sharegpt"


def _workload_phrase(workload: dict) -> str:
    """The workload as the headline sentence names it, for example ``the ShareGPT workload``."""
    name = workload.get("name")
    if name == HEADLINE_WORKLOAD:
        return "the ShareGPT workload (the headline)"
    if name == "fixed_len":
        sizes = [
            f"{_num(workload[key])} {label} tokens"
            for key, label in (("prompt_tokens", "prompt"), ("output_tokens", "output"))
            if workload.get(key) is not None
        ]
        return "the fixed-length workload" + (f" ({', '.join(sizes)})" if sizes else "")
    return f"the {_num(name)} workload"


def _comparable_pairs(results: list[dict]) -> list[tuple[dict, dict, float]]:
    """Every comparable nanoserve and vLLM pair with its ratio, the ShareGPT pairs first."""
    pairs: list[tuple[dict, dict, float]] = []
    for ours in results:
        if ours["engine"] != "nanoserve":
            continue
        for theirs in results:
            if theirs["engine"] != "vllm":
                continue
            ratio, _ = headline_ratio(ours, theirs)
            if ratio is not None:
                pairs.append((ours, theirs, ratio))
    # A stable sort: the pairs of one workload keep the order of the files.
    pairs.sort(key=lambda pair: pair[0]["workload"].get("name") != HEADLINE_WORKLOAD)
    return pairs


def _sentence(ours: dict, ratio: float) -> str:
    limit = _setting(ours["slo"]["ttft_ms"])
    phrase = _workload_phrase(ours["workload"])
    return _text(
        f"On {phrase}, nanoserve reached {ratio * 100:.1f}% of vLLM's output throughput under "
        f"the same p95 TTFT limit (both at or below {limit} ms) on "
        f"{ours['hardware']} / {ours['model_label']}."
    )


def _swept_out_clause(result: dict) -> str | None:
    """Where a result's best point within the limit is the highest rate swept, else None.

    The clause names the rate, the p95 TTFT and, when the point carries them, the request count
    and ``duration_s``, all read from the file. Such a point never had a higher rate to fail the
    limit, so the throughput the engine sustains at the limit itself was not measured.
    """
    at_slo = _get(result, "headline", "throughput_at_slo")
    if not isinstance(at_slo, dict) or at_slo.get("next_rate") is not None:
        return None
    rate = at_slo.get("request_rate")
    point = next((p for p in result["points"] if p.get("request_rate") == rate), {})
    facts = f"p95 TTFT {_num(at_slo.get('ttft_ms_p95'))} ms"
    count, duration = point.get("num_requests"), point.get("duration_s")
    if count is not None and duration is not None:
        facts += f", {_num(count)} requests in {_setting(duration)} s"
    elif count is not None:
        facts += f", {_num(count)} requests"
    limit = _setting(result["slo"]["ttft_ms"])
    return (
        f"{_engine_name(result['engine'])}'s best point within the {limit} ms limit is the "
        f"highest rate swept, {_setting(rate)} req/s ({facts})"
    )


def _bound_note(ours: dict, theirs: dict) -> str | None:
    """Says when the ratio is a bound: a best point at the highest rate swept has no higher rate
    above it, so its engine's throughput at the limit is at least what was measured."""
    ours_clause, theirs_clause = _swept_out_clause(ours), _swept_out_clause(theirs)
    if ours_clause is None and theirs_clause is None:
        return None
    if ours_clause is not None and theirs_clause is not None:
        return _text(
            f"{ours_clause}, and {theirs_clause}. The sweep never reached the limit for either "
            "engine, so the throughput either sustains at the limit was not measured and the "
            "ratio is not a bound in either direction for this sweep."
        )
    if theirs_clause is not None:
        return _text(
            f"{theirs_clause}, so the sweep never reached the limit. The throughput vLLM "
            "sustains at the limit was not measured, and the ratio is an upper bound for this "
            "sweep."
        )
    return _text(
        f"{ours_clause}, so the sweep never reached the limit. The throughput nanoserve "
        "sustains at the limit was not measured, and the ratio is a lower bound for this sweep."
    )


def _pair_blocks(ours: dict, theirs: dict, ratio: float) -> list[str]:
    note = _bound_note(ours, theirs)
    return [_sentence(ours, ratio)] + ([note] if note else [])


def _sentences(results: list[dict]) -> list[str]:
    """The paragraphs of the headline: a sentence per comparable nanoserve and vLLM pair, each
    naming its workload, each followed by a note when the ratio is a bound.

    The ShareGPT sentence is the headline and comes first; the other workloads follow.
    """
    return [
        block
        for ours, theirs, ratio in _comparable_pairs(results)
        for block in _pair_blocks(ours, theirs, ratio)
    ]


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


# --- docs/RESULTS.md ------------------------------------------------------------------------------

PLOT_PATH = "figures/results.svg"  # relative to docs/RESULTS.md
RESULTS_COMMAND = "make results"


def workload_title(workload: dict) -> str:
    """The workload as a heading: ``ShareGPT``, ``Fixed length``, or the name as stored."""
    name = workload.get("name")
    if name == HEADLINE_WORKLOAD:
        return "ShareGPT"
    if name == "fixed_len":
        return "Fixed length"
    return _num(name)


def workload_detail(workload: dict) -> str:
    """The sizes of a fixed-length workload, ``213 prompt, 219 output tokens``, else ``""``."""
    prompt, output = workload.get("prompt_tokens"), workload.get("output_tokens")
    if prompt is None or output is None:
        return ""
    return f"{_num(prompt)} prompt, {_num(output)} output tokens"


def workload_order(results: list[dict]) -> list[str]:
    """The workload names of ``results``, ShareGPT (the headline) first, then by name."""
    names = {result["workload"].get("name") for result in results}
    return sorted(names, key=lambda name: (name != HEADLINE_WORKLOAD, str(name)))


def refuse_partial(results: list[dict]) -> None:
    """A checkpoint of an unfinished run must never reach a published document."""
    for result in results:
        if result.get("complete") is False:
            name = result.get(FILE_KEY, "a result")
            raise ResultsError(f'{name} is a partial result ("complete": false)')


def _label(result: dict) -> str:
    """``nanoserve, NVIDIA A100-SXM4-40GB`` for a heading or a legend."""
    return _text(f"{_engine_name(result['engine'])}, {result['hardware']}")


def _file_link(result: dict) -> str:
    name = result.get(FILE_KEY)
    return DASH if name is None else f"[{_cell(name)}](../{RESULTS_DIR}/{_cell(name)})"


def _same_or_each(results: list[dict], value: Any, unit: str = "") -> str:
    """``600 s for every result``, or each value with the file that carries it."""
    values = [value(result) for result in results]
    suffix = f" {unit}" if unit else ""
    if all(item == values[0] for item in values):
        return f"{_setting(values[0])}{suffix} for every result"
    return ", ".join(
        f"{_setting(item)}{suffix} ({_text(result.get(FILE_KEY, '?'))})"
        for item, result in zip(values, results, strict=True)
    )


def _md_headline(results: list[dict]) -> list[str]:
    pairs = _comparable_pairs(results)
    blocks: list[str] = []
    if not any(result["engine"] == "vllm" for result in results):
        blocks.append(
            "No vLLM result is in bench/results, so this document makes no comparison with vLLM. "
            "The sweeps below are nanoserve's alone."
        )
    elif not pairs:
        blocks.append(
            "No nanoserve result and vLLM result are comparable, so no ratio is given; "
            "the Not compared section says why."
        )
    for ours, theirs, ratio in pairs:
        blocks.extend(_pair_blocks(ours, theirs, ratio))
    if pairs:
        rows = [
            (
                "| Workload | Hardware | nanoserve at SLO (tok/s) | vLLM at SLO (tok/s) "
                "| nanoserve / vLLM | nanoserve peak (tok/s) | vLLM peak (tok/s) |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        at_slo = ("headline", "throughput_at_slo", "output_throughput")
        peak = ("headline", "peak", "output_throughput")
        for ours, theirs, ratio in pairs:
            rows.append(
                _row(
                    [
                        _cell(workload_title(ours["workload"])),
                        _cell(ours["hardware"]),
                        _cell(_num(_get(ours, *at_slo))),
                        _cell(_num(_get(theirs, *at_slo))),
                        f"{ratio * 100:.1f}%",
                        _cell(_num(_get(ours, *peak))),
                        _cell(_num(_get(theirs, *peak))),
                    ]
                )
            )
        blocks.append("\n".join(rows))
        blocks.append(
            "The headline is the highest output throughput among the sweep points of the ShareGPT "
            "workload that had no failed request and a p95 TTFT at or below the SLO, with the "
            "peak output throughput of any point beside it. The fixed-length workload is "
            "reported beside it, not in place of it. Both engines are held to the same p95 TTFT "
            "limit; the p95 TTFT each one measured at its at-SLO point is in the sweeps below "
            "and can be well under the limit. The percentage is arithmetic on the two measured "
            "at-SLO columns, not a separate measurement."
        )
    return blocks


def _md_slo(results: list[dict]) -> list[str]:
    slos = sorted({(r["slo"]["ttft_ms"], r["slo"]["tpot_ms"]) for r in results})
    blocks = []
    for ttft, tpot in slos:
        files = [
            _text(r.get(FILE_KEY, "?"))
            for r in results
            if (r["slo"]["ttft_ms"], r["slo"]["tpot_ms"]) == (ttft, tpot)
        ]
        scope = "" if len(slos) == 1 else f" For {', '.join(files)}:"
        blocks.append(
            f"The SLO is p95 TTFT ≤ {_setting(ttft)} ms.{scope} Goodput counts the requests "
            f"with TTFT ≤ {_setting(ttft)} ms and TPOT ≤ {_setting(tpot)} ms. Both limits are "
            "defaults of the harness, not measurements."
        )
    return blocks


def _engine_dict(result: dict) -> dict:
    engine = _get(result, "server", "engine")
    return engine if isinstance(engine, dict) else {}


def _kv_capacity(result: dict) -> str:
    engine = _engine_dict(result)
    if result["engine"] == "vllm":
        tokens, gib = engine.get("kv_cache_tokens"), engine.get("kv_cache_gib")
        if tokens is None and gib is None:
            return DASH
        return f"{_setting(tokens)} tokens; {_setting(gib)} GiB"
    blocks, budget = engine.get("num_kv_blocks"), engine.get("kv_budget_bytes")
    if blocks is None and budget is None:
        return DASH
    size = engine.get("block_size")
    text = f"{_setting(blocks)} blocks"
    if isinstance(blocks, int) and isinstance(size, int):
        text += f" of {size} tokens = {blocks * size} tokens (blocks x {size}, derived)"
    return f"{text}; kv_budget_bytes {_setting(budget)}"


def _version(result: dict) -> str:
    engine = _engine_dict(result)
    env = _get(result, "server", "env")
    env = env if isinstance(env, dict) else {}
    if result["engine"] == "vllm":
        return f"vLLM {_num(engine.get('vllm_version', env.get('vllm')))}"
    return f"nanoserve {_num(env.get('nanoserve'))}"


def _strip_port(argv: list) -> str:
    """The command line of the vLLM server without ``--port N`` (the port is chosen per run)."""
    kept: list[str] = []
    skip = False
    for item in argv:
        if skip:
            skip = False
        elif item == "--port":
            skip = True
        else:
            kept.append(str(item))
    return " ".join(kept)


def _defaults_note(results: list[dict]) -> str:
    """Only two settings are matched; the rest are each engine's default (or the logged override)."""
    overrides: dict[str, list[str]] = {}
    for result in results:
        env = result.get("server_env_overrides")
        if result["engine"] == "nanoserve" and isinstance(env, dict) and env:
            text = ", ".join(f"{_text(key)}={_text(value)}" for key, value in sorted(env.items()))
            overrides.setdefault(text, []).append(_text(result.get(FILE_KEY, "?")))
    text = (
        "Only max_model_len and gpu_memory_utilization are matched. Every other engine setting, "
        "including the scheduler limits on running sequences and batched tokens, is that "
        "engine's own default: vLLM is started with the command line above"
    )
    if not overrides:
        return text + "."
    for index, (listed, files) in enumerate(overrides.items()):
        scope = "" if len(overrides) == 1 else f" ({', '.join(files)})"
        text += ", and " if index == 0 else "; and "
        text += f"nanoserve{scope} with the environment overrides {listed}"
    return text + "."


def _md_settings(results: list[dict]) -> list[str]:
    engines = [
        (
            "| Engine | Hardware | Workload | Version | dtype | Attention backend | max_model_len "
            "| gpu_memory_utilization | KV capacity as logged |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    runs = [
        "| Engine | Hardware | Workload | Requests per point | Rates (req/s) | Workload hash |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        engine = _engine_dict(result)
        workload = result["workload"]
        head = [
            _cell(_engine_name(result["engine"])),
            _cell(result["hardware"]),
            _cell(workload_title(workload)),
        ]
        engines.append(
            _row(
                [
                    *head,
                    _cell(_version(result)),
                    _cell(_num(engine.get("dtype"))),
                    _cell(_num(engine.get("attention_backend"))),
                    _cell(_setting(engine.get("max_model_len"))),
                    _cell(_setting(engine.get("gpu_memory_utilization"))),
                    _cell(_kv_capacity(result)),
                ]
            )
        )
        runs.append(
            _row(
                [
                    *head,
                    _cell(_setting(workload["num_requests"])),
                    _cell(", ".join(_setting(rate) for rate in _rates(result))),
                    _cell(str(workload["workload_sha256"])[:12]),
                ]
            )
        )
    timeout = _same_or_each(results, lambda r: _get(r, "client_settings", "request_timeout_s"), "s")
    interval = _same_or_each(
        results, lambda r: _get(r, "client_settings", "health_interval_s"), "s"
    )
    warmup = _same_or_each(results, lambda r: r["warmup"], "requests")
    seed = _same_or_each(results, lambda r: r["seed"])
    blocks = [
        "\n".join(engines),
        (
            "Matched means the same number was passed to both engines (max_model_len and "
            "gpu_memory_utilization), not the same KV capacity: each engine sizes its KV cache from "
            "that number in its own way, and the last column is the capacity each one logged. A "
            "dash means the result file carries no value."
        ),
        "\n".join(runs),
        (
            f"Request timeout: {timeout}.\n\nHealth poll interval: {interval}.\n\n"
            f"Warmup: {warmup}.\n\nSeed: {seed}."
        ),
        (
            "A ratio is given only for a pair that agrees on hardware, workload, SLO, request, "
            "rates, seed, warmup, model label, client settings and dtype. The attention backend, "
            "max_model_len and gpu_memory_utilization must also agree, but each is compared only "
            "when both results carry it "
            "(`bench.report.headline_ratio`)."
        ),
    ]
    commands: dict[str, list[str]] = {}
    for result in results:
        argv = _engine_dict(result).get("argv")
        if result["engine"] == "vllm" and isinstance(argv, list) and argv:
            commands.setdefault(_text(_strip_port(argv)), []).append(
                _text(result.get(FILE_KEY, "?"))
            )
    for command, files in commands.items():
        scope = "" if len(commands) == 1 else f" of {', '.join(files)}"
        blocks.append(f"The vLLM server command line{scope}, without its port: `{command}`.")
    blocks.append(_defaults_note(results))
    return blocks


def _md_sweeps(results: list[dict]) -> list[str]:
    blocks: list[str] = []
    for name in workload_order(results):
        group = [r for r in results if r["workload"].get("name") == name]
        detail = workload_detail(group[0]["workload"])
        title = workload_title(group[0]["workload"])
        blocks.append(f"### {title}" + (f" ({detail})" if detail else ""))
        for result in group:
            blocks.append(
                "\n".join(
                    [
                        f"#### {_label(result)}, {_text(result['model_label'])}",
                        "",
                        _stamp_line(result),
                        "",
                        _POINT_HEADER,
                        "|---|---|---|---|---|---|---|---|---|---|---|---|",
                        *(_point_row(point) for point in result["points"]),
                    ]
                )
            )
    return blocks


def _md_failures(results: list[dict]) -> list[str]:
    lines = []
    for result in results:
        line = _failures_line(result)
        if line is not None:
            lines.append(
                f"- {_label(result)}, {workload_title(result['workload'])}: "
                f"{line[len('Failures: ') :]}"
            )
    if not lines:
        return ["Every request of every sweep point succeeded."]
    return [
        (
            "A point with a failed request is left out of the headline. Each reason is the text the "
            "harness recorded, shortened."
        ),
        "\n".join(lines),
    ]


def _commit_text(commit: Any, dirty: Any) -> str:
    if commit is None:
        return DASH
    return str(commit)[:12] + (" (dirty)" if dirty is True else "")


def _server_software(result: dict) -> str:
    if result["engine"] == "vllm":
        return _version(result)
    commit = _commit_text(
        _get(result, "server", "env", "git_commit"), _get(result, "server", "env", "git_dirty")
    )
    return f"{_version(result)} at commit {commit}"


def _md_produced(results: list[dict]) -> list[str]:
    rows = [
        "| File | Started (UTC) | Hardware | Server software | Benchmark client commit |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        client = _commit_text(
            _get(result, "client_env", "git_commit"), _get(result, "client_env", "git_dirty")
        )
        rows.append(
            _row(
                [
                    _file_link(result),
                    _cell(_num(result.get("started_at"))),
                    _cell(result["hardware"]),
                    _cell(_server_software(result)),
                    _cell(client),
                ]
            )
        )
    return [
        (
            f"`{RESULTS_COMMAND}` writes this file and the plot from the JSON files in bench/results "
            "and from nothing else; run again on the same files it writes the same bytes. "
            "`make results-check` fails when either file no longer matches them."
        ),
        "\n".join(rows),
        (
            "The result files do not record how the run was launched or named; the commit, date and "
            "hardware above are what they carry."
        ),
    ]


def _md_not_compared(results: list[dict]) -> list[str]:
    paired = {id(r) for ours, theirs, _ in _comparable_pairs(results) for r in (ours, theirs)}
    lines: list[str] = []
    for result in results:
        if id(result) in paired:
            continue
        is_ours = result["engine"] == "nanoserve"
        others = [r for r in results if r["engine"] == ("vllm" if is_ours else "nanoserve")]
        reasons: list[str] = []
        for other in others:
            reason = headline_ratio(*((result, other) if is_ours else (other, result)))[1]
            if reason not in reasons:
                reasons.append(reason)
        if not reasons:
            reasons = [f"there is no {'vLLM' if is_ours else 'nanoserve'} result to compare with"]
        name = _text(result.get(FILE_KEY, "?"))
        lines.append(
            f"- {_label(result)}, {workload_title(result['workload'])} ({name}): "
            f"{_text('; '.join(reasons))}"
        )
    if not lines:
        return ["Every result in this file is part of a comparison."]
    return [
        (
            "A comparison needs two results that agree on the machine and on every setting listed "
            "under Engines and settings. A result on another machine is shown in the sweeps and the "
            "plot but is not part of any comparison. In the lines below, ours is nanoserve and "
            "theirs is vLLM."
        ),
        "\n".join(lines),
    ]


def render_results_md(results: list[dict]) -> str:
    """The whole of ``docs/RESULTS.md`` for the loaded files, in the order given.

    Everything in it is read from the files: the numbers, versions, settings and dates. The only
    arithmetic is the ratio of two stored throughputs and the product of a block count and a
    block size, and both are labelled. A partial result raises ``ResultsError``. The output is
    deterministic and ends with one newline.
    """
    refuse_partial(results)
    blocks = [
        "# Results",
        (
            f"This file is generated by `{RESULTS_COMMAND}` from the JSON files in "
            f"[bench/results](../{RESULTS_DIR}); do not edit it."
        ),
    ]
    if not results:
        blocks.append("No result files are in bench/results.")
        return "\n\n".join(blocks) + "\n"
    sections: list[tuple[str, list[str]]] = [
        ("Headline", _md_headline(results)),
        ("SLO", _md_slo(results)),
        ("Engines and settings", _md_settings(results)),
        ("Sweeps", _md_sweeps(results)),
        ("Failures", _md_failures(results)),
        (
            "Plot",
            [
                f"![Output throughput against p95 TTFT, one panel per workload]({PLOT_PATH})",
                (
                    "Each curve is one engine on one machine, with a marker for each swept request "
                    "rate. Both axes are logarithmic. The dashed vertical line is the SLO on p95 "
                    "TTFT, and a cross marks a point with failed requests."
                ),
            ],
        ),
        ("How this was produced", _md_produced(results)),
        ("Not compared", _md_not_compared(results)),
    ]
    for heading, body in sections:
        blocks.append(f"## {heading}")
        blocks.extend(body)
    return "\n\n".join(blocks) + "\n"
