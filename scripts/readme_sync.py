"""Regenerate the marked sections of README.md from docs/progress.yml and bench/results.

Usage:
    python scripts/readme_sync.py            rewrite README.md in place
    python scripts/readme_sync.py --check    exit 1 if any generated section is stale

Exit codes: 0 in sync (or rewritten), 1 stale README (``--check`` only), 2 unusable input
(missing or malformed README, markers, ``docs/progress.yml``, or results JSON).

A generated section sits between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->``.
The sections are ``progress``, ``results``, and ``stack``.
"""

from __future__ import annotations

import argparse
import re
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

# ``bench.report`` lives in the repository root, so a run as ``python scripts/readme_sync.py``
# (where only ``scripts/`` is on the path) puts the root on the path, as make_tiny_checkpoint.py
# does.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO = "daharalabs/nanoserve"
SECTIONS = ("progress", "results", "stack")
STATUS_LABEL = {
    "done": "✅ done",
    "in_progress": "🚧 in progress",
    "todo": "⏳ todo",
}


HEX_COLOR = re.compile(r"[0-9A-Fa-f]{6}")


class MarkerError(ValueError):
    """A section marker is missing or appears more than once."""


class SourceError(ValueError):
    """An input file (progress.yml, a results JSON, README.md) is unusable."""


def _marker(kind: str, name: str) -> str:
    return f"<!-- {kind}:{name} -->"


def render_sections(readme: str, sources: dict[str, str]) -> str:
    """Return ``readme`` with each named section replaced by its source text.

    Every marker pair is validated before anything is replaced, so a bad README
    is reported whole instead of being half rewritten.
    """
    spans: dict[str, tuple[int, int]] = {}
    for name in sources:
        begin, end = _marker("BEGIN", name), _marker("END", name)
        for marker in (begin, end):
            count = readme.count(marker)
            if count != 1:
                raise MarkerError(f"marker {marker!r} must appear exactly once, found {count}")
        start = readme.index(begin) + len(begin)
        stop = readme.index(end)
        if stop < start:
            raise MarkerError(f"marker {end!r} comes before {begin!r}")
        spans[name] = (start, stop)

    ordered = sorted(spans.items(), key=lambda item: item[1][0])
    for (prev_name, (_, prev_end)), (name, (start, _)) in pairwise(ordered):
        if start <= prev_end:
            raise MarkerError(
                f"sections {prev_name!r} and {name!r} overlap; "
                "each BEGIN/END pair must be closed before the next one opens"
            )

    out = readme
    for name, (start, stop) in sorted(spans.items(), key=lambda item: -item[1][0]):
        out = out[:start] + "\n" + sources[name].strip("\n") + "\n" + out[stop:]
    return out


def _cell(value: Any) -> str:
    """Make a value safe inside a Markdown table cell."""
    text = str(value)
    if "\n" in text or "\r" in text:
        raise SourceError(f"value {text!r} must be a single line")
    return text.replace("|", "\\|")


def _need_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourceError(f"{where} must be a non-empty string")
    if "\n" in value or "\r" in value:
        raise SourceError(f"{where} must be a single line (use '>-' for folded YAML text)")
    return value


def _need_list(value: Any, where: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise SourceError(f"{where} must be a list")
    return value


def _need_map(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SourceError(f"{where} must be a mapping")
    return value


def validate_progress(progress: Any) -> dict[str, Any]:
    """Check the shape of docs/progress.yml; raise ``SourceError`` with a one-line message."""
    progress = _need_map(progress, "docs/progress.yml")
    for m_idx, milestone in enumerate(_need_list(progress.get("milestones"), "milestones")):
        mwhere = f"milestones[{m_idx}]"
        milestone = _need_map(milestone, mwhere)
        _need_str(milestone.get("id"), f"{mwhere}.id")
        for s_idx, session in enumerate(
            _need_list(milestone.get("sessions"), f"{mwhere}.sessions")
        ):
            swhere = f"{mwhere}.sessions[{s_idx}]"
            session = _need_map(session, swhere)
            _need_str(session.get("id"), f"{swhere}.id")
            _need_str(session.get("title"), f"{swhere}.title")
            status = session.get("status")
            if status not in STATUS_LABEL:
                raise SourceError(
                    f"{swhere}.status {status!r} is unknown; use one of {', '.join(STATUS_LABEL)}"
                )
            for pr in _need_list(session.get("prs"), f"{swhere}.prs"):
                if not isinstance(pr, int) or isinstance(pr, bool) or pr < 1:
                    raise SourceError(f"{swhere}.prs entry {pr!r} must be a positive integer")
    for idx, item in enumerate(_need_list(progress.get("stack"), "stack")):
        where = f"stack[{idx}]"
        item = _need_map(item, where)
        _need_str(item.get("name"), f"{where}.name")
        color = item.get("color")
        if color is None:
            raise SourceError(f"{where}.color is missing")
        if not isinstance(color, str):
            raise SourceError(
                f"{where}.color {color!r} is not a string; quote it so YAML keeps all six digits"
            )
        if not HEX_COLOR.fullmatch(color):
            raise SourceError(f"{where}.color {color!r} must be six hex digits without '#'")
        for key in ("logo", "logo_color"):
            if item.get(key) is not None:
                _need_str(item[key], f"{where}.{key}")
    return progress


def _pr_links(prs: list[int]) -> str:
    if not prs:
        return "—"
    return ", ".join(f"[#{n}](https://github.com/{REPO}/pull/{n})" for n in prs)


def render_progress(progress: dict[str, Any]) -> str:
    blocks: list[str] = []
    for milestone in progress.get("milestones") or []:
        lines = [
            f"**{milestone['id']}**",
            "",
            "| Session | Goal | Status | PRs |",
            "|---|---|---|---|",
        ]
        for session in milestone.get("sessions") or []:
            status = STATUS_LABEL[session["status"]]
            prs = _pr_links(list(session.get("prs") or []))
            lines.append(
                f"| {_cell(session['id'])} | {_cell(session['title'])} | {status} | {prs} |"
            )
        blocks.append("\n".join(lines))
    if not blocks:
        return "No sessions are listed yet."
    return "\n\n".join(blocks)


def _badge_text(text: str) -> str:
    """Escape text for a shields.io static badge path segment."""
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def render_stack(progress: dict[str, Any]) -> str:
    badges: list[str] = []
    for item in progress.get("stack") or []:
        name = item["name"]
        query = []
        if item.get("logo"):
            query.append(f"logo={item['logo']}")
            query.append(f"logoColor={item.get('logo_color') or 'white'}")
        query.append("style=for-the-badge")
        url = f"https://img.shields.io/badge/{_badge_text(name)}-{item['color']}?" + "&".join(query)
        badges.append(f"![{name}]({url})")
    return "\n".join(badges)


def render_results(results_dir: Path) -> str:
    """The results section: ``bench.report`` renders every results JSON of ``results_dir``."""
    from bench.report import ResultsError, load_results
    from bench.report import render_results as render_report

    try:
        return render_report(load_results(results_dir))
    except ResultsError as err:
        raise SourceError(str(err)) from err


def build_sources(progress: dict[str, Any], results_dir: Path) -> dict[str, str]:
    progress = validate_progress(progress)
    sources = {
        "progress": render_progress(progress),
        "results": render_results(results_dir),
        "stack": render_stack(progress),
    }
    for name, text in sources.items():
        if "<!--" in text:
            raise SourceError(
                f"the {name} section would contain '<!--', which could be read as a marker"
            )
    return sources


def _read(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SourceError(f"{label} not found at {path}") from None
    except (OSError, UnicodeDecodeError) as err:
        raise SourceError(f"{label} is not readable ({err})") from err


def _load_progress(path: Path) -> Any:
    try:
        return yaml.safe_load(_read(path, "docs/progress.yml")) or {}
    except yaml.YAMLError as err:
        first_line = str(err).strip().splitlines()[0] if str(err).strip() else "invalid YAML"
        raise SourceError(f"docs/progress.yml is not valid YAML ({first_line})") from err


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync generated README sections.")
    parser.add_argument("--check", action="store_true", help="exit 1 if the README is stale")
    args = parser.parse_args(argv)

    root = root or ROOT
    readme_path = root / "README.md"
    try:
        current = _read(readme_path, "README.md")
        progress = _load_progress(root / "docs" / "progress.yml")
        sources = build_sources(progress, root / "bench" / "results")
        updated = render_sections(current, sources)
        # The rewritten README must still be readable by this tool, or it is never written.
        if render_sections(updated, sources) != updated:
            raise SourceError("the rendered README does not round-trip through the markers")
    except MarkerError as err:
        print(f"README marker error: {err}", file=sys.stderr)
        return 2
    except SourceError as err:
        print(f"readme_sync error: {err}", file=sys.stderr)
        return 2

    if args.check:
        stale = [
            name for name in SECTIONS if render_sections(current, {name: sources[name]}) != current
        ]
        for name in stale:
            print(f"README section '{name}' is out of date", file=sys.stderr)
        return 1 if stale else 0

    if updated != current:
        readme_path.write_text(updated, encoding="utf-8")
        print("README.md updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
