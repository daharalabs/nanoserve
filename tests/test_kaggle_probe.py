"""scripts/kaggle_probe.py on the Mac: the parts that need no GPU."""

import hashlib

import pytest
import torch

from scripts import kaggle_probe, kaggle_run


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(autouse=True)
def default_constants(monkeypatch, tmp_path):
    monkeypatch.setattr(kaggle_run, "GEMMA_DIR", str(tmp_path / "no-gemma-here"))
    monkeypatch.setattr(kaggle_run, "GEMMA_MANIFEST", {})
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", "/nonexistent-kaggle-input")


def test_manifest_comparison(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "bad.json").write_bytes(b"changed")
    (tmp_path / "extra.txt").write_bytes(b"x")
    manifest = {
        "config.json": sha(b"{}"),
        "bad.json": sha(b"original"),
        "gone.json": sha(b"gone"),
    }
    results = kaggle_probe.compare_manifest(tmp_path, manifest)
    assert results == {"config.json": "OK", "bad.json": "MISMATCH", "gone.json": "MISSING"}


def test_manifest_comparison_handles_nested_names(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(b"a")
    assert kaggle_probe.compare_manifest(tmp_path, {"sub/a.bin": sha(b"a")}) == {"sub/a.bin": "OK"}


@pytest.mark.parametrize("names, expected", [([], 0), (["model.safetensors"], 1), (["a", "b"], 2)])
def test_count_safetensors(tmp_path, names, expected):
    for name in names:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(b"w")
    assert kaggle_probe.count_model_safetensors(tmp_path) == expected


def test_tree_is_depth_limited(tmp_path):
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "deep.txt").write_bytes(b"x")
    (tmp_path / "a" / "top.txt").write_bytes(b"x")
    lines = kaggle_probe.tree_lines(tmp_path, max_depth=2)
    text = "\n".join(lines)
    assert "top.txt" in text
    assert "deep.txt" not in text
    assert "c" not in [line.strip().rstrip("/") for line in lines]


def test_exits_zero_without_cuda_and_without_a_gemma_dataset(no_cuda, capsys):
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "Gemma checks skipped" in out
    assert "attaches no Gemma" in out
    assert "FP16 prefill skipped: no Gemma dataset" in out
    assert "CUDA" in out


def test_the_linked_files_are_checked_against_the_manifest(no_cuda, monkeypatch, tmp_path, capsys):
    directory = tmp_path / "gemma"
    directory.mkdir()
    (directory / "config.json").write_bytes(b"{}")
    (directory / "model.safetensors").write_bytes(b"w")
    (directory / "stray.txt").write_bytes(b"x")
    monkeypatch.setattr(kaggle_run, "GEMMA_DIR", str(directory))
    monkeypatch.setattr(
        kaggle_run,
        "GEMMA_MANIFEST",
        {"config.json": sha(b"{}"), "model.safetensors": sha(b"other"), "tokenizer.json": sha(b"")},
    )
    assert kaggle_probe.main([]) == 0  # a mismatch is printed, it never fails the run
    out = capsys.readouterr().out
    assert "OK config.json" in out
    assert "MISMATCH model.safetensors" in out
    assert "MISSING tokenizer.json" in out
    assert "exactly one model.safetensors: yes" in out
    assert "['stray.txt']" in out
    assert (
        "FP16 prefill skipped: CUDA is not available" in out
    )  # the prefill ran on the linked dataset


def test_a_crashing_section_is_logged_and_does_not_change_the_exit_code(
    no_cuda, monkeypatch, capsys
):
    def boom():
        raise RuntimeError("section blew up")

    monkeypatch.setattr(kaggle_probe, "print_environment", boom)
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "section blew up" in out
    assert "Gemma checks skipped" in out  # later sections still run


def test_prompt_is_longer_than_600_tokens_and_deterministic():
    ids = kaggle_probe.prompt_ids()
    assert len(ids) > 600
    assert ids == kaggle_probe.prompt_ids()
    assert min(ids) > 0
