import json
from pathlib import Path

import pytest

from scripts import readme_sync
from scripts.readme_sync import (
    MarkerError,
    SourceError,
    _badge_text,
    build_sources,
    main,
    render_progress,
    render_sections,
    render_stack,
)

README = "a\n<!-- BEGIN:progress -->\nold\n<!-- END:progress -->\nb\n"


def test_replaces_section():
    out = render_sections(README, {"progress": "new"})
    assert "<!-- BEGIN:progress -->\nnew\n<!-- END:progress -->" in out


def test_idempotent():
    once = render_sections(README, {"progress": "new"})
    assert render_sections(once, {"progress": "new"}) == once


def test_missing_marker_errors():
    with pytest.raises(MarkerError, match="results"):
        render_sections(README, {"results": "x"})


def test_duplicate_marker_errors():
    with pytest.raises(MarkerError, match="progress"):
        render_sections(README + README, {"progress": "x"})


def test_results_placeholder_when_no_runs(tmp_path):
    src = build_sources({"milestones": [], "stack": []}, tmp_path)
    assert "measure with the harness" in src["results"]


def test_check_detects_drift(tmp_path, capsys):
    # main(argv, root) reads root/README.md, root/docs/progress.yml, root/bench/results
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/progress.yml").write_text("milestones: []\nstack: []\n")
    (tmp_path / "README.md").write_text(
        "<!-- BEGIN:progress -->\nstale\n<!-- END:progress -->\n"
        "<!-- BEGIN:results -->\n<!-- END:results -->\n"
        "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
    )
    assert main(["--check"], root=tmp_path) == 1
    assert "README section 'progress' is out of date" in capsys.readouterr().err


def _overlapping(kind: str, first: str, second: str) -> str:
    b1, e1 = f"<!-- BEGIN:{first} -->", f"<!-- END:{first} -->"
    b2, e2 = f"<!-- BEGIN:{second} -->", f"<!-- END:{second} -->"
    if kind == "nested":
        return f"{b1}\n{b2}\nx\n{e2}\n{e1}\n"
    if kind == "crossing":
        return f"{b1}\n{b2}\nx\n{e1}\n{e2}\n"
    # zero gap: the second BEGIN is written directly against the first END
    return f"{b1}\nkeep\n{b2}{e1}\nhand-written\n{e2}\n"


OVERLAPS = [
    pytest.param(kind, first, second, id=f"{kind}-{first}-first")
    for kind in ("nested", "crossing", "zero-gap-crossing")
    for first, second in (("progress", "results"), ("results", "progress"))
]


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_overlapping_markers_error_names_both_sections(kind, first, second):
    readme = _overlapping(kind, first, second)
    with pytest.raises(MarkerError) as err:
        render_sections(readme, {"progress": "a", "results": "b"})
    assert "progress" in str(err.value)
    assert "results" in str(err.value)


def _overlap_repo(root, kind, first, second):
    (root / "docs").mkdir()
    (root / "docs/progress.yml").write_text("milestones: []\nstack: []\n")
    readme = _overlapping(kind, first, second) + "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
    (root / "README.md").write_text(readme)
    return readme


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_write_mode_leaves_overlapping_readme_untouched(tmp_path, kind, first, second):
    readme = _overlap_repo(tmp_path, kind, first, second)
    assert main([], root=tmp_path) == 2
    assert (tmp_path / "README.md").read_bytes() == readme.encode()


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_check_returns_2_for_overlapping_markers(tmp_path, kind, first, second):
    _overlap_repo(tmp_path, kind, first, second)
    assert main(["--check"], root=tmp_path) == 2


def test_adjacent_pairs_with_no_gap_still_render():
    readme = (
        "<!-- BEGIN:progress -->\nold\n<!-- END:progress -->"
        "<!-- BEGIN:results -->\nold\n<!-- END:results -->\n"
    )
    out = render_sections(readme, {"progress": "a", "results": "b"})
    assert out == (
        "<!-- BEGIN:progress -->\na\n<!-- END:progress --><!-- BEGIN:results -->\nb\n"
        "<!-- END:results -->\n"
    )


# --- render_progress / render_stack ------------------------------------------------------------


def test_render_progress_table_and_links():
    progress = {
        "milestones": [
            {
                "id": "v0.1",
                "sessions": [
                    {"id": "S01", "title": "Boot", "status": "done", "prs": [34, 40]},
                    {"id": "S02", "title": "Next", "status": "in_progress", "prs": []},
                    {"id": "S03", "title": "Later", "status": "todo"},
                ],
            }
        ]
    }
    out = render_progress(progress)
    assert out.startswith("**v0.1**\n\n| Session | Goal | Status | PRs |\n|---|---|---|---|\n")
    assert (
        "| S01 | Boot | ✅ done | [#34](https://github.com/daharalabs/nanoserve/pull/34), "
        "[#40](https://github.com/daharalabs/nanoserve/pull/40) |"
    ) in out
    assert "| S02 | Next | 🚧 in progress | — |" in out
    assert "| S03 | Later | ⏳ todo | — |" in out


def test_render_progress_empty():
    assert render_progress({}) == "No sessions are listed yet."


def test_render_progress_escapes_pipes():
    progress = {
        "milestones": [
            {"id": "m", "sessions": [{"id": "S1", "title": "a | b", "status": "todo", "prs": []}]}
        ]
    }
    assert "| S1 | a \\| b | ⏳ todo | — |" in render_progress(progress)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hugging Face", "Hugging%20Face"),
        ("GitHub Actions", "GitHub%20Actions"),
        ("a-b", "a--b"),
        ("a_b", "a__b"),
        ("Apple Silicon", "Apple%20Silicon"),
        ("C++", "C%2B%2B"),
    ],
)
def test_badge_text_escaping(text, expected):
    assert _badge_text(text) == expected


def test_render_stack_badges():
    stack = {
        "stack": [
            {
                "name": "Hugging Face",
                "logo": "huggingface",
                "color": "FFD21E",
                "logo_color": "black",
            },
            {"name": "my-tool_x", "color": "5C5C5C"},
            {"name": "Python", "logo": "python", "color": "3776AB"},
        ]
    }
    lines = render_stack(stack).splitlines()
    assert lines[0] == (
        "![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E"
        "?logo=huggingface&logoColor=black&style=for-the-badge)"
    )
    # no logo: no logo query parameters at all
    assert lines[1] == (
        "![my-tool_x](https://img.shields.io/badge/my--tool__x-5C5C5C?style=for-the-badge)"
    )
    # logoColor defaults to white
    assert "logo=python&logoColor=white&style=for-the-badge" in lines[2]


def test_render_stack_empty():
    assert render_stack({}) == ""


# --- input robustness: exit 2 with a one-line message, README untouched ---------------------------

SECTIONS_README = (
    "intro\n<!-- BEGIN:progress -->\n<!-- END:progress -->\n"
    "<!-- BEGIN:results -->\n<!-- END:results -->\n"
    "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
)
GOOD_STACK = "stack:\n  - {name: Python, color: '3776AB'}\n"


def _project(root, progress_text, readme=SECTIONS_README):
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/progress.yml").write_text(progress_text, encoding="utf-8")
    if readme is not None:
        (root / "README.md").write_text(readme, encoding="utf-8")


def _session(status="todo", prs="[]", title="T"):
    return (
        "milestones:\n  - id: m\n    sessions:\n"
        f"      - {{id: S1, title: '{title}', status: {status}, prs: {prs}}}\n"
    )


BAD_PROGRESS = [
    pytest.param("milestones: [\n", "not valid YAML", id="malformed-yaml"),
    pytest.param("- a\n- b\n", "must be a mapping", id="not-a-mapping"),
    pytest.param(_session(status="finished"), "status 'finished' is unknown", id="unknown-status"),
    pytest.param(_session(prs="[abc]"), "positive integer", id="non-int-pr"),
    pytest.param(_session(prs="[true]"), "positive integer", id="bool-pr"),
    pytest.param(_session(prs="[1.5]"), "positive integer", id="float-pr"),
    pytest.param("stack:\n  - {color: '3776AB'}\n", "name must be", id="stack-no-name"),
    pytest.param("stack:\n  - {name: Python}\n", "color is missing", id="stack-no-color"),
    pytest.param(
        "stack:\n  - {name: Python, color: '#3776AB'}\n", "six hex digits", id="color-with-hash"
    ),
    pytest.param(
        "stack:\n  - {name: Python, color: 'XYZ123'}\n", "six hex digits", id="color-nonhex"
    ),
    pytest.param("stack:\n  - {name: Python, color: 'ABC'}\n", "six hex digits", id="color-short"),
    pytest.param(
        "stack:\n  - {name: Python, color: 555555}\n", "quote it", id="color-unquoted-int"
    ),
    pytest.param("stack: oops\n", "must be a list", id="stack-not-list"),
]


@pytest.mark.parametrize(("progress_text", "message"), BAD_PROGRESS)
@pytest.mark.parametrize("flags", [[], ["--check"]])
def test_bad_progress_exits_2_with_one_line(tmp_path, capsys, progress_text, message, flags):
    _project(tmp_path, progress_text)
    assert main(flags, root=tmp_path) == 2
    err = capsys.readouterr().err
    assert message in err
    assert len(err.strip().splitlines()) == 1
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == SECTIONS_README


def test_missing_progress_yml_exits_2(tmp_path, capsys):
    (tmp_path / "README.md").write_text(SECTIONS_README, encoding="utf-8")
    assert main(["--check"], root=tmp_path) == 2
    assert "docs/progress.yml not found" in capsys.readouterr().err


def test_missing_readme_exits_2(tmp_path, capsys):
    _project(tmp_path, GOOD_STACK, readme=None)
    assert main([], root=tmp_path) == 2
    assert "README.md not found" in capsys.readouterr().err


def test_results_json_must_be_an_object(tmp_path, capsys):
    _project(tmp_path, GOOD_STACK)
    (tmp_path / "bench/results").mkdir(parents=True)
    (tmp_path / "bench/results/a.json").write_text("[1, 2]", encoding="utf-8")
    assert main(["--check"], root=tmp_path) == 2
    assert "a.json must contain a JSON object" in capsys.readouterr().err


def test_results_json_must_parse(tmp_path, capsys):
    _project(tmp_path, GOOD_STACK)
    (tmp_path / "bench/results").mkdir(parents=True)
    (tmp_path / "bench/results/a.json").write_text("{nope", encoding="utf-8")
    assert main(["--check"], root=tmp_path) == 2
    assert "a.json is not readable JSON" in capsys.readouterr().err


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "bench"


def _fixture_results(directory, **changes):
    """Write the schema-1 nanoserve fixture into ``directory`` with top-level fields changed."""
    data = json.loads((FIXTURE_DIR / "nanoserve_fixture.json").read_text(encoding="utf-8"))
    data.update(changes)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "a.json").write_text(json.dumps(data), encoding="utf-8")


def test_results_cells_escape_pipes(tmp_path):
    _fixture_results(tmp_path, hardware="GPU|X")
    out = readme_sync.render_results(tmp_path)
    row = next(line for line in out.splitlines() if line.startswith("| nanoserve |"))
    assert "| nanoserve | GPU\\|X |" in row
    assert "GPU|X" not in row


def test_results_section_uses_bench_report(tmp_path):
    from bench.report import load_results, render_results

    _fixture_results(tmp_path)
    expected = render_results(load_results(tmp_path))
    assert readme_sync.render_results(tmp_path).strip("\n") == expected.strip("\n")
    assert "Test GPU (fixture)" in expected


def test_no_results_keeps_placeholder(tmp_path):
    out = readme_sync.render_results(tmp_path)
    assert out.splitlines() == [
        "| Engine | Hardware | Throughput (tok/s) | p95 TTFT (ms) | Source |",
        "|---|---|---|---|---|",
        (
            "| nanoserve | any | measure with the harness | measure with the harness "
            "| `make bench` (see Benchmark it) |"
        ),
        (
            "| vLLM | same GPU, same model | measure with the harness | measure with the harness "
            "| S11 (A100) |"
        ),
    ]


def test_bad_results_schema_exits_2_naming_the_file(tmp_path, capsys):
    _project(tmp_path, GOOD_STACK)
    (tmp_path / "bench/results").mkdir(parents=True)
    (tmp_path / "bench/results/a.json").write_text('{"engine": "x"}', encoding="utf-8")
    assert main(["--check"], root=tmp_path) == 2
    err = capsys.readouterr().err
    assert "a.json" in err and "schema_version" in err
    assert len(err.strip().splitlines()) == 1


def test_marker_like_source_is_rejected_and_readme_untouched(tmp_path, capsys):
    title = "evil <!-- END:progress --> title"
    _project(tmp_path, _session(title=title) + GOOD_STACK)
    assert main([], root=tmp_path) == 2
    assert "'<!--'" in capsys.readouterr().err
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == SECTIONS_README


@pytest.mark.parametrize("value", ["<!-- x -->", "a <!-- b"])
def test_build_sources_rejects_comment_openers(tmp_path, value):
    progress = {"stack": [{"name": value, "color": "5C5C5C"}]}
    with pytest.raises(SourceError, match="<!--"):
        build_sources(progress, tmp_path)


def test_rendered_readme_is_revalidated_before_writing(tmp_path, monkeypatch, capsys):
    _project(tmp_path, GOOD_STACK)
    sources = {
        "progress": "ok\n<!-- END:progress -->\n<!-- END:progress -->",
        "results": "r",
        "stack": "s",
    }
    monkeypatch.setattr(readme_sync, "build_sources", lambda *_: sources)
    assert main([], root=tmp_path) == 2
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == SECTIONS_README


def test_check_returns_1_only_for_a_stale_readme(tmp_path):
    _project(tmp_path, GOOD_STACK)
    assert main([], root=tmp_path) == 0  # writes the sections
    assert main(["--check"], root=tmp_path) == 0
    readme = tmp_path / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("3776AB", "000000"), encoding="utf-8"
    )
    assert main(["--check"], root=tmp_path) == 1


def test_files_are_read_and_written_as_utf8(tmp_path, monkeypatch):
    _project(tmp_path, _session(status="done", title="caf\u00e9") + GOOD_STACK)
    seen: list[str | None] = []
    real_read, real_write = Path.read_text, Path.write_text

    def read_text(self, *args, **kwargs):
        seen.append(kwargs.get("encoding"))
        return real_read(self, *args, **kwargs)

    def write_text(self, *args, **kwargs):
        seen.append(kwargs.get("encoding"))
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "write_text", write_text)
    assert main([], root=tmp_path) == 0
    assert seen and set(seen) == {"utf-8"}
    assert "✅ done" in (tmp_path / "README.md").read_bytes().decode("utf-8")


# --- empty keys, null logo_color, newlines ------------------------------------------------------


@pytest.mark.parametrize(
    "progress_text",
    [
        "milestones:\nstack:\n",
        "milestones:\n  - id: m\n    sessions:\nstack: []\n",
        "milestones: []\nstack:\n",
    ],
    ids=["empty-milestones-and-stack", "empty-sessions", "empty-stack"],
)
def test_empty_yaml_keys_render_instead_of_crashing(tmp_path, progress_text):
    _project(tmp_path, progress_text)
    assert main([], root=tmp_path) == 0
    assert main(["--check"], root=tmp_path) == 0


def test_render_functions_accept_none_values():
    assert render_progress({"milestones": None}) == "No sessions are listed yet."
    assert "**m**" in render_progress({"milestones": [{"id": "m", "sessions": None}]})
    assert render_stack({"stack": None}) == ""


def test_null_logo_color_means_white():
    stack = {"stack": [{"name": "Python", "logo": "python", "color": "3776AB", "logo_color": None}]}
    out = render_stack(stack)
    assert "logoColor=white" in out
    assert "None" not in out


@pytest.mark.parametrize(
    "progress_text",
    [
        (
            "milestones:\n  - id: m\n    sessions:\n"
            '      - {id: S1, title: "two\\nlines", status: todo}\n'
        ),
        (
            "milestones:\n  - id: m\n    sessions:\n"
            "      - id: S1\n        title: >\n          folded\n          title\n"
            "        status: todo\n"
        ),
        'stack:\n  - {name: "a\\nb", color: "5C5C5C"}\n',
    ],
    ids=["title-newline", "folded-title", "stack-name-newline"],
)
def test_newline_in_a_value_exits_2(tmp_path, capsys, progress_text):
    _project(tmp_path, progress_text)
    assert main([], root=tmp_path) == 2
    err = capsys.readouterr().err
    assert "single line" in err
    assert len(err.strip().splitlines()) == 1
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == SECTIONS_README


def test_newline_in_results_cell_exits_2(tmp_path, capsys):
    _project(tmp_path, GOOD_STACK)
    _fixture_results(tmp_path / "bench/results", model_label="x\ny")
    assert main(["--check"], root=tmp_path) == 2
    assert "single line" in capsys.readouterr().err
