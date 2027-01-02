"""The results plot: output throughput against p95 TTFT, one panel per workload (S11).

``render_plot`` writes an SVG that is the same bytes on every run from the same results: the
SVG backend gets a fixed ``svg.hashsalt`` (its element ids come from a hash, random by default),
the date and the creator are left out of the metadata, and the text is drawn as paths so no font
on the viewer's machine changes the file. Whether the bytes are also the same on macOS and Linux
is checked by ``make results-check`` in CI, not assumed.

Each curve is one engine on one machine, with a marker for each swept request rate, in the order
of the file. The colour names the engine (blue and vermillion, two colours of the Okabe and Ito
palette that stay apart for the common forms of colour blindness); the line style and marker name
the machine, so a result on another machine is visibly another series. A point is left out when
it has no p95 TTFT or no throughput above zero, because neither can sit on a logarithmic axis. A
cross marks a point with failed requests. The dashed line is the SLO on p95 TTFT.

This module imports matplotlib inside its functions, so importing ``bench`` stays light. It is
part of the ``bench`` extra (``uv sync --extra bench``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from bench.report import (
    ResultsError,
    _label,
    _setting,
    refuse_partial,
    workload_detail,
    workload_order,
    workload_title,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# A fixed salt for the SVG element ids (any constant does; a change renames every id).
HASH_SALT = "nanoserve-results"
_RC = {
    "svg.hashsalt": HASH_SALT,
    "svg.fonttype": "path",
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.3,
}
ENGINE_COLOURS = {"nanoserve": "#0072B2", "vllm": "#D55E00"}
OTHER_COLOUR = "#009E73"
SLO_COLOUR = "#555555"
STYLES = (("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"))
X_LABEL = "p95 TTFT (ms)"
Y_LABEL = "Output throughput (tok/s)"
FAILED_LABEL = "point with failed requests"


def _hardware_order(results: list[dict]) -> list[str]:
    """Machines by how many results each has (most first), then by name: the main one is solid."""
    counts: dict[str, int] = {}
    for result in results:
        counts[result["hardware"]] = counts.get(result["hardware"], 0) + 1
    return sorted(counts, key=lambda name: (-counts[name], name))


def _usable(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


def build_figure(results: list[dict]) -> Figure:
    """The figure for ``results``: one panel per workload, ShareGPT first."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    refuse_partial(results)
    if not results:
        raise ResultsError("there are no results to plot")
    machines = _hardware_order(results)
    names = workload_order(results)
    with rc_context(_RC):
        fig = Figure(figsize=(5.6 * len(names), 4.8), layout="constrained")
        axes = fig.subplots(1, len(names), squeeze=False)[0]
        for ax, name in zip(axes, names, strict=True):
            group = [r for r in results if r["workload"].get("name") == name]
            _draw_panel(ax, group, machines)
    return fig


def _draw_panel(ax: Any, group: list[dict], machines: list[str]) -> None:
    detail = workload_detail(group[0]["workload"])
    title = workload_title(group[0]["workload"])
    ax.set_title(f"{title} ({detail})" if detail else title, fontsize=10)
    failed: list[tuple[float, float]] = []
    for result in group:
        style, marker = STYLES[machines.index(result["hardware"]) % len(STYLES)]
        colour = ENGINE_COLOURS.get(result["engine"], OTHER_COLOUR)
        xs, ys = [], []
        for point in result["points"]:
            x, y = point.get("ttft_ms_p95"), point.get("output_throughput")
            if not (_usable(x) and _usable(y)):
                continue
            xs.append(float(x))
            ys.append(float(y))
            if (point.get("num_failed") or 0) > 0:
                failed.append((float(x), float(y)))
        ax.plot(
            xs,
            ys,
            color=colour,
            linestyle=style,
            marker=marker,
            markersize=4,
            linewidth=1.4,
            label=_label(result),
        )
    if failed:
        ax.plot(
            [x for x, _ in failed],
            [y for _, y in failed],
            linestyle="none",
            marker="x",
            markersize=9,
            markeredgewidth=1.5,
            color="#000000",
            label=FAILED_LABEL,
        )
    for ttft in sorted({r["slo"]["ttft_ms"] for r in group}):
        ax.axvline(
            float(ttft),
            linestyle="--",
            linewidth=1.0,
            color=SLO_COLOUR,
            label=f"SLO: p95 TTFT ≤ {_setting(ttft)} ms",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        fontsize=7,
        frameon=False,
        ncols=1,
    )


def render_plot(results: list[dict], out_path: Path) -> None:
    """Write the SVG of ``results`` to ``out_path``, creating its directory.

    The bytes depend only on the results (and the matplotlib version): see the module text.
    """
    from matplotlib import rc_context

    fig = build_figure(results)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rc_context(_RC):
        fig.savefig(out_path, format="svg", metadata={"Date": None, "Creator": None})
