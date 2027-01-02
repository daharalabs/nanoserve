"""Write docs/RESULTS.md and docs/figures/results.svg from bench/results/*.json.

Usage:
    python scripts/make_results.py            write both files
    python scripts/make_results.py --check    exit 1 if either file is missing or differs in bytes

``--root`` names the repository root (default: this repository); the tests point it at a scratch
copy. The plot needs matplotlib, which is in the ``bench`` extra:
``uv run --extra bench python scripts/make_results.py``.

Exit codes: 0 up to date (or written), 1 stale or missing file (``--check`` only), 2 unusable
input: no result files, or a result file that is unreadable, follows no schema, or is partial.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_MD = Path("docs") / "RESULTS.md"
PLOT_SVG = Path("docs") / "figures" / "results.svg"


SVG_ONLY_NOTE = (
    "make_results: only the SVG differs. Its bytes depend on the matplotlib build and the platform "
    "(macOS or Linux, the numpy, freetype and kiwisolver builds), not only on the results. "
    "`make results` on the same platform as the committed file reproduces it; on another platform "
    "the numbers in the plot can be the same and the last digits of a coordinate can differ."
)


def build(root: Path, scratch: Path) -> dict[Path, bytes]:
    """The bytes both files should hold: relative path to content. The SVG goes via ``scratch``."""
    from bench.plot import render_plot
    from bench.report import ResultsError, load_results, render_results_md

    results = load_results(root / "bench" / "results")
    if not results:
        raise ResultsError(f"no result files in {root / 'bench' / 'results'}")
    svg = scratch / "results.svg"
    render_plot(results, svg)
    return {
        RESULTS_MD: render_results_md(results).encode("utf-8"),
        PLOT_SVG: svg.read_bytes(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a file is stale")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    from bench.report import ResultsError

    with tempfile.TemporaryDirectory() as scratch:
        try:
            wanted = build(root, Path(scratch))
        except ResultsError as err:
            print(f"make_results: {err}", file=sys.stderr)
            return 2
    if args.check:
        stale = [
            path.as_posix()
            for path, content in wanted.items()
            if not (root / path).is_file() or (root / path).read_bytes() != content
        ]
        if stale:
            print(
                f"make_results: stale or missing: {', '.join(stale)}; run `make results`",
                file=sys.stderr,
            )
            if stale == [PLOT_SVG.as_posix()]:
                print(SVG_ONLY_NOTE, file=sys.stderr)
            return 1
        return 0
    for path, content in wanted.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
