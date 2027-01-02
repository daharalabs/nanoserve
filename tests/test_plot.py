"""docs/figures/results.svg: throughput against p95 TTFT, one panel per workload.

The plot is checked twice: as a figure (what is drawn, from the result points) and as bytes (an
SVG that is the same on every run: fixed hash salt, no date).
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from bench.plot import build_figure, render_plot
from bench.report import ResultsError, load_results

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "bench"
REAL = REPO / "bench" / "results"


def _svg(results: list[dict], path: Path) -> bytes:
    render_plot(results, path)
    return path.read_bytes()


# --- bytes ----------------------------------------------------------------------------------------


def test_the_svg_is_byte_identical_on_a_rerun_of_the_fixtures(tmp_path):
    results = load_results(FIXTURES)
    assert _svg(results, tmp_path / "a.svg") == _svg(results, tmp_path / "b.svg")


def test_the_svg_is_byte_identical_on_a_rerun_of_the_real_files(tmp_path):
    results = load_results(REAL)
    assert _svg(results, tmp_path / "a.svg") == _svg(results, tmp_path / "b.svg")


def test_the_svg_carries_no_date_or_timestamp(tmp_path):
    text = _svg(load_results(FIXTURES), tmp_path / "a.svg").decode("utf-8")
    assert "dc:date" not in text
    assert not re.search(r"\d{4}-\d{2}-\d{2}", text)
    assert not re.search(r"\d{2}:\d{2}:\d{2}", text)


def test_the_svg_is_well_formed_xml(tmp_path):
    from xml.etree import ElementTree

    root = ElementTree.fromstring(_svg(load_results(FIXTURES), tmp_path / "a.svg"))
    assert root.tag.endswith("svg")


def test_the_committed_svg_is_an_svg_of_this_generator():
    committed = (REPO / "docs" / "figures" / "results.svg").read_bytes()
    assert committed.startswith(b"<?xml") and b"<svg" in committed


def test_render_plot_creates_the_missing_directory(tmp_path):
    out = tmp_path / "docs" / "figures" / "results.svg"
    render_plot(load_results(FIXTURES), out)
    assert out.is_file()


def test_importing_bench_plot_does_not_import_matplotlib():
    done = subprocess.run(
        [sys.executable, "-c", "import sys, bench.plot; print('matplotlib' in sys.modules)"],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=True,
    )
    assert done.stdout.strip() == "False"


# --- what is drawn --------------------------------------------------------------------------------


def _curves(ax) -> dict[str, list[tuple[float, float]]]:
    """Label to (x, y) points, for the lines that carry a label."""
    return {
        line.get_label(): list(zip(*line.get_data(), strict=True))
        for line in ax.get_lines()
        if line.get_label() and not line.get_label().startswith("_")
    }


def test_one_panel_per_workload_with_sharegpt_first():
    fig = build_figure(load_results(REAL))
    titles = [ax.get_title() for ax in fig.axes]
    assert titles == ["ShareGPT", "Fixed length (213 prompt, 219 output tokens)"]


def test_each_curve_is_an_engine_on_a_machine_and_its_points_are_the_results_points():
    results = load_results(REAL)
    fig = build_figure(results)
    ax = fig.axes[0]
    curves = _curves(ax)
    ours = next(
        r
        for r in results
        if r["_file"].startswith("nanoserve__nvidia") and "sharegpt" in r["_file"]
    )
    expected = [(p["ttft_ms_p95"], p["output_throughput"]) for p in ours["points"]]
    assert curves["nanoserve, NVIDIA A100-SXM4-40GB"] == expected
    assert "vLLM, NVIDIA A100-SXM4-40GB" in curves
    assert "nanoserve, Apple M6 (MPS)" in curves  # every result in the folder is plotted


def test_the_two_engines_differ_in_colour():
    fig = build_figure(load_results(REAL))
    lines = {line.get_label(): line for line in fig.axes[0].get_lines()}
    assert (
        lines["nanoserve, NVIDIA A100-SXM4-40GB"].get_color()
        != lines["vLLM, NVIDIA A100-SXM4-40GB"].get_color()
    )


def test_the_slo_is_a_vertical_line_on_every_panel_at_the_result_slo():
    fig = build_figure(load_results(REAL))
    for ax in fig.axes:
        slo_lines = [line for line in ax.get_lines() if line.get_label().startswith("SLO")]
        assert len(slo_lines) == 1
        assert list(slo_lines[0].get_xdata()) == [2000.0, 2000.0]
        assert slo_lines[0].get_label() == "SLO: p95 TTFT ≤ 2000 ms"


def test_the_axes_are_logarithmic_and_labelled_with_units():
    fig = build_figure(load_results(REAL))
    for ax in fig.axes:
        assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
        assert ax.get_xlabel() == "p95 TTFT (ms)"
        assert ax.get_ylabel() == "Output throughput (tok/s)"


def test_a_point_with_failed_requests_is_marked_with_a_cross():
    results = load_results(REAL)
    fig = build_figure(results)
    mac = next(r for r in results if "apple" in r["_file"])
    failed = [(p["ttft_ms_p95"], p["output_throughput"]) for p in mac["points"] if p["num_failed"]]
    crosses = [line for line in fig.axes[0].get_lines() if line.get_marker() == "x"]
    assert len(crosses) == 1
    assert list(zip(*crosses[0].get_data(), strict=True)) == failed


def test_a_point_without_a_value_is_left_out_not_plotted_as_zero():
    results = load_results(FIXTURES)
    results[0]["points"][0]["ttft_ms_p95"] = None
    fig = build_figure(results)
    curve = _curves(fig.axes[0])["nanoserve, Test GPU (fixture)"]
    assert len(curve) == len(results[0]["points"]) - 1


def test_a_partial_result_is_refused():
    results = load_results(FIXTURES)
    results[0]["complete"] = False
    with pytest.raises(ResultsError, match="partial"):
        build_figure(results)


def test_no_results_is_an_error():
    with pytest.raises(ResultsError, match="no results"):
        build_figure([])
