"""The results report: loading, rendering, and the cross-engine headline ratio (S09, Task 8)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.metrics import peak_throughput, throughput_at_slo
from bench.report import ResultsError, headline_ratio, load_results, render_results

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "bench"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _ours() -> dict:
    return _fixture("nanoserve_fixture.json")


def _theirs() -> dict:
    return _fixture("vllm_fixture.json")


def _write(directory: Path, name: str, data: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(data), encoding="utf-8")


def _rederive_headline(data: dict) -> None:
    """Set ``headline`` from ``points`` and ``slo``, as the sweep does, after a test edits them."""
    data["headline"] = {
        "throughput_at_slo": throughput_at_slo(data["points"], data["slo"]["ttft_ms"]),
        "peak": peak_throughput(data["points"]),
    }


def _both(directory: Path) -> list[dict]:
    _write(directory, "nanoserve_fixture.json", _ours())
    _write(directory, "vllm_fixture.json", _theirs())
    return load_results(directory)


# --- rendering ------------------------------------------------------------------------------------


def test_render_matches_expected_markdown():
    expected = (FIXTURES / "expected_results.md").read_text(encoding="utf-8")
    assert render_results(load_results(FIXTURES)) == expected


def test_goodput_shows_three_decimals(tmp_path):
    """Goodput is a rate in req/s, often below 1: 0.041 must not read as 0.0."""
    data = _ours()
    data["points"][0]["goodput"] = 0.041
    _write(tmp_path, "nanoserve_fixture.json", data)
    out = render_results(load_results(tmp_path))
    assert "| 10.0 | 12.0 | 0.041 | 12.5 |" in out


def test_render_is_byte_identical_twice():
    first = render_results(load_results(FIXTURES))
    second = render_results(load_results(FIXTURES))
    assert first == second
    assert first.endswith("\n") and not first.endswith("\n\n")


def test_none_renders_as_a_dash_never_the_word_none():
    out = render_results(load_results(FIXTURES))
    assert "None" not in out and "null" not in out
    assert "| — | — | — | — |" in out  # the vLLM points have no KV fields


def test_files_load_sorted_by_name_whatever_the_directory_order(tmp_path, monkeypatch):
    for name in ("b.json", "c.json", "a.json"):
        data = _ours()
        data["model_label"] = f"model-{name}"
        _write(tmp_path, name, data)
    real_glob = Path.glob
    # A directory listing in reverse name order: the loader must still sort by name.
    monkeypatch.setattr(
        Path, "glob", lambda self, pattern: iter(sorted(real_glob(self, pattern), reverse=True))
    )
    labels = [result["model_label"] for result in load_results(tmp_path)]
    assert labels == ["model-a.json", "model-b.json", "model-c.json"]


def test_empty_results_keep_the_placeholder_table(tmp_path):
    out = render_results(load_results(tmp_path))
    assert "| Engine | Hardware | Throughput (tok/s) | p95 TTFT (ms) | Source |" in out
    assert "measure with the harness" in out
    assert "`make bench` (see Benchmark it)" in out
    assert load_results(tmp_path / "missing") == []


def test_headline_sentence_needs_a_pair_and_vllm_row_is_a_placeholder(tmp_path):
    _write(tmp_path, "nanoserve_fixture.json", _ours())
    out = render_results(load_results(tmp_path))
    assert "reached" not in out
    row = next(line for line in out.splitlines() if line.startswith("| vLLM |"))
    assert row.count("measure with the harness") == 3
    assert row.endswith("| S11 (A100) |")


def test_no_point_meets_slo_renders_words(tmp_path):
    ours = _ours()
    ours["slo"]["ttft_ms"] = 1.0  # no point is that fast
    ours["headline"]["throughput_at_slo"] = None
    _write(tmp_path, "nanoserve_fixture.json", ours)
    _write(tmp_path, "vllm_fixture.json", _theirs())
    out = render_results(load_results(tmp_path))
    row = next(line for line in out.splitlines() if line.startswith("| nanoserve |"))
    assert "no point met the SLO" in row
    assert "reached" not in out  # no ratio without a headline


def test_highest_rate_swept_when_no_higher_rate_exists(tmp_path):
    ours = _ours()
    ours["slo"]["ttft_ms"] = 10000.0  # every point qualifies, so the top rate is the headline
    _rederive_headline(ours)
    _write(tmp_path, "nanoserve_fixture.json", ours)
    out = render_results(load_results(tmp_path))
    assert "at inf req/s; highest rate swept" in out


def test_pipes_are_escaped_in_every_cell(tmp_path):
    ours = _ours()
    ours["hardware"] = "GPU|X"
    ours["model_label"] = "org|model"
    _write(tmp_path, "nanoserve_fixture.json", ours)
    row = next(
        line
        for line in render_results(load_results(tmp_path)).splitlines()
        if line.startswith("| nanoserve |")
    )
    assert "GPU\\|X" in row and "org\\|model" in row
    assert "GPU|X" not in row


@pytest.mark.parametrize("field", ["hardware", "model_label", "engine"])
def test_a_newline_in_a_cell_is_rejected(tmp_path, field):
    ours = _ours()
    ours[field] = "a\nb"
    _write(tmp_path, "nanoserve_fixture.json", ours)
    with pytest.raises(ResultsError, match="single line"):
        render_results(load_results(tmp_path))


# --- loading --------------------------------------------------------------------------------------


def test_load_results_keeps_the_readme_sync_messages(tmp_path):
    (tmp_path / "a.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ResultsError, match="a.json is not readable JSON"):
        load_results(tmp_path)
    (tmp_path / "a.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ResultsError, match="a.json must contain a JSON object"):
        load_results(tmp_path)


def test_bad_schema_names_the_file(tmp_path):
    broken = _ours()
    del broken["hardware"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*'hardware'"):
        load_results(tmp_path)


def test_bad_schema_names_a_missing_nested_key(tmp_path):
    broken = _ours()
    del broken["workload"]["name"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*'workload\.name'"):
        load_results(tmp_path)


def test_bad_schema_names_a_missing_point_key(tmp_path):
    broken = _ours()
    del broken["points"][2]["ttft_ms_p95"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*points\[2\]\.ttft_ms_p95"):
        load_results(tmp_path)


def test_other_schema_version_is_refused(tmp_path):
    other = _ours()
    other["schema_version"] = 2
    _write(tmp_path, "future.json", other)
    with pytest.raises(ResultsError, match=r"future\.json.*schema_version"):
        load_results(tmp_path)


def test_report_imports_no_torch():
    result = subprocess.run(
        [sys.executable, "-c", "import bench.report, sys; assert 'torch' not in sys.modules"],
        check=False,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# --- the headline ratio ---------------------------------------------------------------------------


def test_ratio_computed_when_comparable():
    ratio, reason = headline_ratio(_ours(), _theirs())
    assert ratio == pytest.approx(320.0 / 400.0)
    assert reason == ""


def test_ratio_uses_throughput_at_slo_not_peak():
    # peak/peak would be 400 / 480; the headline is 320 / 400.
    ratio, _ = headline_ratio(_ours(), _theirs())
    assert ratio is not None and ratio != pytest.approx(400.0 / 480.0)


def _change_hardware(d):
    d["hardware"] = "Other GPU"


def _change_workload(d):
    d["workload"]["workload_sha256"] = "0" * 64


def _change_slo(d):
    d["slo"]["ttft_ms"] = 500.0


def _change_request(d):
    d["request"]["temperature"] = 0.7


def _change_rates(d):
    d["points"][0]["request_rate"] = 1.5


def _change_seed(d):
    d["seed"] = 1


def _change_warmup(d):
    d["warmup"] = 8


def _change_label(d):
    d["model_label"] = "other/model"


def _change_client_settings(d):
    d["client_settings"]["request_timeout_s"] = 30.0


def _change_backend(d):
    d["server"]["engine"]["attention_backend"] = "reference"  # the nanoserve fixture says triton


def _change_dtype(d):
    d["server"] = {"engine": {"dtype": "float16"}, "env": None}


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (_change_hardware, "hardware"),
        (_change_workload, "workload.workload_sha256"),
        (_change_slo, "slo"),
        (_change_request, "request"),
        (_change_rates, "request rates"),
        (_change_seed, "seed"),
        (_change_warmup, "warmup"),
        (_change_label, "model_label"),
        (_change_client_settings, "client settings differ"),
        (_change_dtype, "server.engine.dtype"),
    ],
)
def test_ratio_refuses_mismatched_runs(change, name):
    theirs = _theirs()
    ours = _ours()
    change(theirs)
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert name in reason


def test_ratio_names_the_first_differing_field_in_the_stated_order():
    theirs = _theirs()
    _change_seed(theirs)
    _change_workload(theirs)
    _change_hardware(theirs)
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None and "hardware" in reason
    theirs["hardware"] = _ours()["hardware"]
    _, reason = headline_ratio(_ours(), theirs)
    assert "workload.workload_sha256" in reason


def test_ratio_of_the_fixture_pair_is_the_throughput_quotient():
    ratio, reason = headline_ratio(_ours(), _theirs())
    assert reason == ""
    assert ratio == pytest.approx(320.0 / 400.0)


def test_ratio_refuses_a_vllm_result_without_a_resolved_dtype():
    theirs = _theirs()
    theirs["server"] = {"engine": None, "env": None}
    assert headline_ratio(_ours(), theirs) == (None, "server.engine.dtype is missing on theirs")
    theirs["server"] = {"engine": {"num_kv_blocks": 3}, "env": None}  # an engine block, no dtype
    assert headline_ratio(_ours(), theirs) == (None, "server.engine.dtype is missing on theirs")


def test_ratio_refuses_a_nanoserve_result_without_a_resolved_dtype():
    ours = _ours()
    del ours["server"]["engine"]["dtype"]
    assert headline_ratio(ours, _theirs()) == (None, "server.engine.dtype is missing on ours")


def test_ratio_refuses_when_neither_side_has_a_dtype():
    ours, theirs = _ours(), _theirs()
    del ours["server"]["engine"]["dtype"]
    theirs["server"] = {"engine": None, "env": None}
    assert headline_ratio(ours, theirs) == (None, "server.engine.dtype is missing on both sides")


def test_ratio_refuses_different_client_settings():
    theirs = _theirs()
    theirs["client_settings"]["request_timeout_s"] = 30.0
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None
    assert reason == (
        "client settings differ (ours {'health_interval_s': 0.5, 'request_timeout_s': 600.0}, "
        "theirs {'health_interval_s': 0.5, 'request_timeout_s': 30.0})"
    )


def test_ratio_refuses_different_attention_backends():
    theirs = _theirs()
    theirs["server"]["engine"]["attention_backend"] = "reference"
    assert headline_ratio(_ours(), theirs) == (
        None,
        "server.engine.attention_backend differs (ours 'triton', theirs 'reference')",
    )


def test_ratio_ignores_the_backend_when_one_side_does_not_report_it():
    ratio, _ = headline_ratio(_ours(), _theirs())  # the vLLM fixture reports none
    assert ratio is not None
    theirs = _theirs()
    theirs["server"]["engine"]["attention_backend"] = "triton"
    ratio, _ = headline_ratio(_ours(), theirs)
    assert ratio is not None


def _remove_both(path):
    def remove(data):
        for key in path[:-1]:
            data = data[key]
        data.pop(path[-1], None)

    return remove


def _empty_points(data):
    data["points"] = []


_MISSING_ON_BOTH = [
    ("workload.workload_sha256", _remove_both(("workload", "workload_sha256"))),
    ("slo", _remove_both(("slo",))),
    ("request", _remove_both(("request",))),
    ("request rates", _empty_points),
    ("seed", _remove_both(("seed",))),
    ("warmup", _remove_both(("warmup",))),
    ("model_label", _remove_both(("model_label",))),
    ("client settings", _remove_both(("client_settings",))),
]


@pytest.mark.parametrize(("name", "remove"), _MISSING_ON_BOTH, ids=[n for n, _ in _MISSING_ON_BOTH])
def test_a_field_missing_on_both_sides_is_not_comparable(name, remove):
    ours, theirs = _ours(), _theirs()
    remove(ours)
    remove(theirs)
    verb = "are" if name == "client settings" else "is"
    assert headline_ratio(ours, theirs) == (None, f"{name} {verb} missing on both sides")


@pytest.mark.parametrize(("name", "remove"), _MISSING_ON_BOTH, ids=[n for n, _ in _MISSING_ON_BOTH])
def test_a_field_missing_on_one_side_is_a_difference(name, remove):
    theirs = _theirs()
    remove(theirs)
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None
    assert reason.startswith(name) and "missing on both" not in reason


@pytest.mark.parametrize("side", ["ours", "theirs"])
def test_ratio_is_none_with_a_reason_when_a_side_met_no_slo(side):
    ours, theirs = _ours(), _theirs()
    (ours if side == "ours" else theirs)["headline"]["throughput_at_slo"] = None
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert side in reason


def test_ratio_is_none_when_the_other_side_has_zero_throughput():
    theirs = _theirs()
    theirs["headline"]["throughput_at_slo"]["output_throughput"] = 0.0
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None and reason


def test_the_rendered_sentence_uses_the_ratio_of_the_two_headlines(tmp_path):
    results = _both(tmp_path)
    out = render_results(results)
    assert out.startswith(
        "On the ShareGPT workload (the headline), nanoserve reached 80.0% of vLLM's output "
        "throughput under the same p95 TTFT limit (both at or below 2000 ms) on "
        "Test GPU (fixture) / fixture/tiny-model.\n"
    )


def test_an_incomparable_pair_gets_no_sentence(tmp_path):
    theirs = _theirs()
    theirs["workload"]["workload_sha256"] = "f" * 64
    _write(tmp_path, "nanoserve_fixture.json", _ours())
    _write(tmp_path, "vllm_fixture.json", theirs)
    out = render_results(load_results(tmp_path))
    assert "reached" not in out
    assert "| vLLM |" in out  # the row is still listed


# --- review fixes ---------------------------------------------------------------------------------


def _bracket_row(directory: Path, ours: dict) -> str:
    _write(directory, "nanoserve_fixture.json", ours)
    out = render_results(load_results(directory))
    return next(line for line in out.splitlines() if line.startswith("| nanoserve |"))


def test_bracket_says_failed_requests_when_the_next_rate_had_failures(tmp_path):
    ours = _ours()
    ours["points"][3]["num_failed"] = 2
    _rederive_headline(ours)
    row = _bracket_row(tmp_path, ours)
    assert "at 4 req/s; inf req/s had failed requests" in row
    assert "exceeded" not in row


def test_bracket_says_exceeded_ttft_when_the_next_rate_had_no_failures(tmp_path):
    row = _bracket_row(tmp_path, _ours())
    assert "at 4 req/s; inf req/s exceeded p95 TTFT ≤ 2000 ms" in row
    assert "failed" not in row


def test_rates_and_slo_never_use_exponent_form(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"]["request_rate"] = 1e6
    ours["headline"]["throughput_at_slo"]["next_rate"] = 1234567.5
    ours["slo"]["ttft_ms"] = 1e6
    row = next(
        line for line in render_results([ours]).splitlines() if line.startswith("| nanoserve |")
    )
    assert "at 1000000 req/s; 1234567.5 req/s exceeded p95 TTFT ≤ 1000000 ms" in row
    assert "e+" not in row


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("slo",), []),
        (("workload",), "sharegpt"),
        (("server",), 3),
        (("headline",), None),
        (("headline", "throughput_at_slo"), 320.0),
        (("headline", "peak"), "400"),
    ],
)
def test_a_wrong_type_is_a_results_error_not_a_traceback(tmp_path, path, value):
    broken = _ours()
    target = broken
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json"):
        render_results(load_results(tmp_path))


def test_stamp_keeps_the_engine_parts_when_env_is_null(tmp_path):
    ours = _ours()
    ours["server"]["env"] = None
    _write(tmp_path, "nanoserve_fixture.json", ours)
    out = render_results(load_results(tmp_path))
    assert (
        "Stamp: device cuda; dtype torch.bfloat16; num_kv_blocks 256; kv_budget_bytes 1073741824."
    ) in out


def test_stamp_says_not_reported_when_the_server_gave_nothing(tmp_path):
    ours = _ours()
    ours["server"] = {"engine": None, "env": None}
    _write(tmp_path, "nanoserve_fixture.json", ours)
    assert "Stamp: not reported by the server." in render_results(load_results(tmp_path))


def test_summary_text_is_html_escaped(tmp_path):
    ours = _ours()
    ours["model_label"] = "org/<b>model</b> & co"
    _write(tmp_path, "nanoserve_fixture.json", ours)
    out = render_results(load_results(tmp_path))
    summary = next(line for line in out.splitlines() if line.startswith("<summary>"))
    assert "&lt;b&gt;model&lt;/b&gt; &amp; co" in summary
    assert "<b>" not in summary


def _set_engine(data: dict, **fields: object) -> None:
    data["server"]["engine"].update(fields)


_ORDER = [
    ("hardware", _change_hardware),
    ("workload.workload_sha256", _change_workload),
    ("slo", _change_slo),
    ("request", _change_request),
    ("request rates", _change_rates),
    ("seed", _change_seed),
    ("warmup", _change_warmup),
    ("model_label", _change_label),
    ("client settings", _change_client_settings),
    ("server.engine.dtype", _change_dtype),
    ("server.engine.attention_backend", _change_backend),
    ("server.engine.max_model_len", lambda d: _set_engine(d, max_model_len=8192)),
    ("server.engine.gpu_memory_utilization", lambda d: _set_engine(d, gpu_memory_utilization=0.5)),
]


@pytest.mark.parametrize("index", range(len(_ORDER) - 1))
def test_the_comparison_order_is_pinned(index):
    (first, change_first), (_, change_second) = _ORDER[index], _ORDER[index + 1]
    theirs = _theirs()
    change_second(theirs)
    change_first(theirs)
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None
    assert reason.startswith(first)


def _kv_cells(markdown: str, rate: str) -> list[str]:
    """The ``KV pool used`` and ``KV slot utilisation`` cells of the sweep row at ``rate``."""
    row = next(line for line in markdown.splitlines() if line.startswith(f"| {rate} | "))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    return cells[8:10]


@pytest.mark.parametrize(
    ("samples", "shown"),
    [(0, False), (1, False), (2, False), (3, True), (40, True)],
)
def test_kv_columns_need_three_health_samples(tmp_path, samples, shown):
    """The first poll lands before any admission, so a short point would read as idle."""
    data = _ours()
    point = data["points"][0]
    point["health_samples"] = samples
    point["kv_pool_used_max"], point["kv_slot_utilization_max"] = 0.125, 0.5
    _write(tmp_path, "nanoserve_fixture.json", data)
    cells = _kv_cells(render_results(load_results(tmp_path)), "1")
    assert cells == (["12.5", "50.0"] if shown else ["—", "—"])


# --- the second review (PR 56) --------------------------------------------------------------------


def _text_of(directory: Path, data: dict) -> str:
    _write(directory, "nanoserve_fixture.json", data)
    return render_results(load_results(directory))


def test_an_unverified_workload_is_shown_as_such(tmp_path):
    ours = _ours()
    ours["workload"].update({"verified": False, "file_name": "tiny.json", "revision": None})
    row = _bracket_row(tmp_path, ours)
    assert "sharegpt (unverified file), 16 requests per point" in row


@pytest.mark.parametrize("verified", [True, None])
def test_a_verified_or_older_workload_is_not_flagged(tmp_path, verified):
    ours = _ours()
    if verified is not None:
        ours["workload"]["verified"] = verified
    assert "unverified" not in _text_of(tmp_path, ours)


@pytest.mark.parametrize("ours_hw", ["unknown", None])
@pytest.mark.parametrize("side", ["ours", "theirs", "both"])
def test_ratio_refuses_unknown_hardware(ours_hw, side):
    ours, theirs = _ours(), _theirs()
    if side in ("ours", "both"):
        ours["hardware"] = ours_hw
    if side in ("theirs", "both"):
        theirs["hardware"] = ours_hw
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert reason == "hardware is unknown"


def test_two_unknown_hardware_labels_are_not_a_match():
    ours, theirs = _ours(), _theirs()
    ours["hardware"] = theirs["hardware"] = "unknown"
    assert headline_ratio(ours, theirs) == (None, "hardware is unknown")


def test_no_failures_line_when_every_request_succeeded(tmp_path):
    assert "Failures:" not in _text_of(tmp_path, _ours())


def test_failures_are_listed_under_the_sweep_table(tmp_path):
    ours = _ours()
    ours["points"][2].update({"num_failed": 3, "failure_reasons": {"no usage": 1, "timeout": 2}})
    ours["points"][3].update({"num_failed": 1, "failure_reasons": {"HTTP 500": 1}})
    _rederive_headline(ours)
    out = _text_of(tmp_path, ours)
    assert (
        "\nFailures: 4 req/s: no usage ×1, timeout ×2; inf req/s: HTTP 500 ×1\n\n</details>" in out
    )
    assert out.count("Failures:") == 1


def test_a_failure_reason_stays_on_one_line_and_is_escaped(tmp_path):
    ours = _ours()
    ours["points"][3].update({"num_failed": 1, "failure_reasons": {"bad\n<b>x</b>": 1}})
    _rederive_headline(ours)
    line = next(
        line for line in _text_of(tmp_path, ours).splitlines() if line.startswith("Failures:")
    )
    assert line == "Failures: inf req/s: bad &lt;b&gt;x&lt;/b&gt; ×1"


def test_the_stamp_shows_the_engine_device_and_labels_the_gpu(tmp_path):
    out = _text_of(tmp_path, _ours())
    assert (
        "Stamp: device cuda; GPU Test GPU (fixture); torch 0.0.0+fixture; "
        "nanoserve commit 0123456789ab; dtype torch.bfloat16; "
        "num_kv_blocks 256; kv_budget_bytes 1073741824."
    ) in out


def test_a_cpu_run_names_the_chip_as_a_chip_not_as_the_device(tmp_path):
    ours = _ours()
    ours["server"]["engine"]["device"] = "cpu"
    ours["server"]["env"].update({"gpu_name": None, "chip": "Apple M6"})
    out = _text_of(tmp_path, ours)
    assert "Stamp: device cpu; chip Apple M6; torch" in out
    assert "device Apple" not in out


def test_the_placeholder_points_the_vllm_row_at_s11(tmp_path):
    out = render_results(load_results(tmp_path))
    nanoserve = next(line for line in out.splitlines() if line.startswith("| nanoserve |"))
    vllm = next(line for line in out.splitlines() if line.startswith("| vLLM |"))
    assert nanoserve.endswith("| `make bench` (see Benchmark it) |")
    assert vllm.endswith("| S11 (A100) |")
    assert "make bench" not in vllm


def test_a_stored_headline_that_differs_from_the_points_is_refused(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"]["output_throughput"] = 999.0
    _write(tmp_path, "edited.json", ours)
    with pytest.raises(ResultsError, match=r"edited\.json.*headline\.throughput_at_slo"):
        load_results(tmp_path)


def test_a_stored_peak_that_differs_from_the_points_is_refused(tmp_path):
    ours = _ours()
    ours["headline"]["peak"]["request_rate"] = 4.0
    _write(tmp_path, "edited.json", ours)
    with pytest.raises(ResultsError, match=r"edited\.json.*headline\.peak"):
        load_results(tmp_path)


def test_a_headline_of_none_with_a_qualifying_point_is_refused(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"] = None
    _write(tmp_path, "edited.json", ours)
    with pytest.raises(ResultsError, match=r"edited\.json.*headline\.throughput_at_slo"):
        load_results(tmp_path)


def test_a_slo_edit_that_changes_the_headline_is_refused(tmp_path):
    ours = _ours()
    ours["slo"]["ttft_ms"] = 100.0
    _write(tmp_path, "edited.json", ours)
    with pytest.raises(ResultsError, match=r"edited\.json.*headline"):
        load_results(tmp_path)


def test_a_headline_off_by_less_than_the_rounding_is_accepted(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"]["output_throughput"] = 320.0001
    _write(tmp_path, "edited.json", ours)
    assert load_results(tmp_path)


def test_points_that_cannot_be_ranked_are_a_results_error(tmp_path):
    ours = _ours()
    ours["points"][0]["ttft_ms_p95"] = "fast"
    _write(tmp_path, "edited.json", ours)
    with pytest.raises(ResultsError, match=r"edited\.json"):
        load_results(tmp_path)


# --- the dtype string form (a contract with the vLLM stamp) -------------------------------------


def test_nanoserves_dtype_stamp_form_is_str_of_the_torch_dtype():
    import torch

    assert _ours()["server"]["engine"]["dtype"] == str(torch.bfloat16) == "torch.bfloat16"


@pytest.mark.parametrize("form", ["bfloat16", "BF16", "torch.bfloat16 ", "auto", "torch.float16"])
def test_a_vllm_dtype_in_another_form_gives_no_ratio(form):
    """The vLLM stamp (Task 4, ``bench/run_vllm.py``) must write exactly ``str(torch.bfloat16)``,
    ``"torch.bfloat16"``, the form nanoserve stamps: the strings are compared as they are, so any
    other spelling of the same dtype makes the pair not comparable."""
    theirs = _theirs()
    theirs["server"]["engine"]["dtype"] = form
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None
    assert reason == f"server.engine.dtype differs (ours 'torch.bfloat16', theirs {form!r})"


def test_the_identical_dtype_form_gives_a_ratio():
    theirs = _theirs()
    theirs["server"]["engine"]["dtype"] = "torch.bfloat16"
    ratio, reason = headline_ratio(_ours(), theirs)
    assert reason == "" and ratio is not None


# --- S11 Task 8: the workload in the sentence, the vLLM stamp, the matched settings -----------------


def _fixed_len(data: dict, sha: str = "a" * 64) -> dict:
    """The fixture as a fixed-length result (16 prompt tokens, 24 output tokens)."""
    data["workload"].update(
        {"name": "fixed_len", "prompt_tokens": 16, "output_tokens": 24, "workload_sha256": sha}
    )
    return data


def test_the_sharegpt_sentence_names_its_workload_and_is_the_headline(tmp_path):
    out = render_results(_both(tmp_path))
    first = out.splitlines()[0]
    assert "ShareGPT" in first and "(the headline)" in first


def test_the_fixed_length_sentence_names_its_workload_and_its_sizes(tmp_path):
    _write(tmp_path, "nanoserve_fixture.json", _fixed_len(_ours()))
    _write(tmp_path, "vllm_fixture.json", _fixed_len(_theirs()))
    first = render_results(load_results(tmp_path)).splitlines()[0]
    assert first.startswith("On the fixed-length workload (16 prompt tokens, 24 output tokens), ")
    assert "headline" not in first and "ShareGPT" not in first


def test_the_sharegpt_sentence_comes_before_the_fixed_length_one(tmp_path):
    _write(tmp_path, "nanoserve_a_fixed.json", _fixed_len(_ours()))
    _write(tmp_path, "vllm_a_fixed.json", _fixed_len(_theirs()))
    _write(tmp_path, "nanoserve_b_sharegpt.json", _ours())
    _write(tmp_path, "vllm_b_sharegpt.json", _theirs())
    lines = render_results(load_results(tmp_path)).splitlines()
    assert "ShareGPT" in lines[0]
    assert "fixed-length" in lines[2]


def test_a_vllm_result_prints_its_own_stamp_not_a_nanoserve_commit(tmp_path):
    results = _both(tmp_path)
    stamps = [line for line in render_results(results).splitlines() if line.startswith("Stamp:")]
    vllm_stamp = stamps[1]
    assert vllm_stamp == (
        "Stamp: GPU Test GPU (fixture); vLLM 0.0.0+fixture; torch 0.0.0+fixture-vllm; "
        "dtype torch.bfloat16; max_model_len 4096; gpu_memory_utilization 0.9; "
        "kv_cache_tokens 8192; kv_cache_gib 0.5."
    )
    assert "nanoserve commit" not in vllm_stamp
    assert "nanoserve commit" in stamps[0]


def test_a_vllm_result_without_a_stamp_shows_dashes_not_a_nanoserve_field(tmp_path):
    theirs = _theirs()
    theirs["server"] = {"engine": {"dtype": "torch.bfloat16"}, "env": None}
    _write(tmp_path, "vllm_fixture.json", theirs)
    stamp = next(l for l in render_results(load_results(tmp_path)).splitlines() if "Stamp" in l)
    assert stamp.startswith("Stamp: vLLM —; torch —; dtype torch.bfloat16;")
    assert "nanoserve" not in stamp and "num_kv_blocks" not in stamp


@pytest.mark.parametrize(
    ("field", "ours_value", "theirs_value"),
    [("max_model_len", 4096, 8192), ("gpu_memory_utilization", 0.9, 0.5)],
)
def test_ratio_refuses_different_matched_settings(field, ours_value, theirs_value):
    ours, theirs = _ours(), _theirs()
    _set_engine(ours, **{field: ours_value})
    _set_engine(theirs, **{field: theirs_value})
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert reason.startswith(f"server.engine.{field} differs")


@pytest.mark.parametrize("field", ["max_model_len", "gpu_memory_utilization"])
def test_ratio_ignores_a_matched_setting_that_only_one_side_carries(field):
    theirs = _theirs()
    del theirs["server"]["engine"][field]
    ratio, _ = headline_ratio(_ours(), theirs)
    assert ratio is not None
    ours = _ours()
    del ours["server"]["engine"][field]
    ratio, _ = headline_ratio(ours, _theirs())
    assert ratio is not None


@pytest.mark.parametrize("field", ["max_model_len", "gpu_memory_utilization"])
def test_ratio_ignores_a_matched_setting_that_neither_side_carries(field):
    ours, theirs = _ours(), _theirs()
    del ours["server"]["engine"][field]
    del theirs["server"]["engine"][field]
    ratio, _ = headline_ratio(ours, theirs)
    assert ratio is not None


def test_the_summary_of_a_sweep_names_its_workload(tmp_path):
    _write(tmp_path, "nanoserve_a_fixed.json", _fixed_len(_ours()))
    _write(tmp_path, "nanoserve_b_sharegpt.json", _ours())
    summaries = [
        line
        for line in render_results(load_results(tmp_path)).splitlines()
        if line.startswith("<summary>")
    ]
    assert summaries == [
        "<summary>nanoserve, Test GPU (fixture), fixture/tiny-model, Fixed length: sweep</summary>",
        "<summary>nanoserve, Test GPU (fixture), fixture/tiny-model, ShareGPT: sweep</summary>",
    ]


# --- fix round 1: the limit is the same, the measured p95 TTFT is not; a swept-out best point ---------


def _best_is_the_last_point(data: dict, ttft_p95: float, duration_s: float | None) -> dict:
    """Make the last (``inf``) point meet the SLO, so the at-SLO point is the highest rate."""
    point = data["points"][-1]
    point["ttft_ms_p95"] = ttft_p95
    if duration_s is None:
        point.pop("duration_s", None)
    else:
        point["duration_s"] = duration_s
    _rederive_headline(data)
    assert data["headline"]["throughput_at_slo"]["next_rate"] is None
    return data


def _paragraphs(tmp_path, ours: dict, theirs: dict) -> list[str]:
    _write(tmp_path, "nanoserve_fixture.json", ours)
    _write(tmp_path, "vllm_fixture.json", theirs)
    return render_results(load_results(tmp_path)).split("\n\n")


def test_the_sentence_does_not_claim_equal_measured_ttft(tmp_path):
    out = render_results(_both(tmp_path))
    assert "at equal p95 TTFT" not in out
    assert "under the same p95 TTFT limit (both at or below 2000 ms)" in out


def test_when_both_engines_have_a_next_rate_there_is_no_bound_sentence(tmp_path):
    paragraphs = _paragraphs(tmp_path, _ours(), _theirs())
    assert "bound" not in "\n".join(paragraphs[:2])
    assert paragraphs[1].startswith("| Engine |")  # the table follows the one sentence


def test_a_vllm_best_point_at_the_highest_rate_makes_the_ratio_an_upper_bound(tmp_path):
    theirs = _best_is_the_last_point(_theirs(), 1500.0, 2.5)
    paragraphs = _paragraphs(tmp_path, _ours(), theirs)
    note = paragraphs[1]
    assert note == (
        "vLLM's best point within the 2000 ms limit is the highest rate swept, inf req/s "
        "(p95 TTFT 1500.0 ms, 16 requests in 2.5 s), so the sweep never reached the limit. "
        "The throughput vLLM sustains at the limit was not measured, and the ratio is an upper "
        "bound for this sweep."
    )
    assert paragraphs[0].startswith("On the ShareGPT workload (the headline)")


def test_a_nanoserve_best_point_at_the_highest_rate_makes_the_ratio_a_lower_bound(tmp_path):
    ours = _best_is_the_last_point(_ours(), 1900.0, 3.0)
    note = _paragraphs(tmp_path, ours, _theirs())[1]
    assert note.startswith("nanoserve's best point within the 2000 ms limit is the highest rate")
    assert "(p95 TTFT 1900.0 ms, 16 requests in 3 s)" in note
    assert note.endswith("and the ratio is a lower bound for this sweep.")


def test_when_both_best_points_are_the_highest_rate_the_ratio_is_no_bound(tmp_path):
    ours = _best_is_the_last_point(_ours(), 1900.0, 3.0)
    theirs = _best_is_the_last_point(_theirs(), 1500.0, 2.5)
    note = _paragraphs(tmp_path, ours, theirs)[1]
    assert "nanoserve's best point" in note and "vLLM's best point" in note
    assert "not a bound in either direction" in note


def test_the_bound_sentence_leaves_out_a_duration_the_file_does_not_carry(tmp_path):
    theirs = _best_is_the_last_point(_theirs(), 1500.0, None)
    note = _paragraphs(tmp_path, _ours(), theirs)[1]
    assert "(p95 TTFT 1500.0 ms, 16 requests)" in note
    assert " in " not in note.split("(p95")[1].split(")")[0]
