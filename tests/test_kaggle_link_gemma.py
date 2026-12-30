"""scripts/kaggle_link_gemma.py on the Mac: the mount is a tmp tree, no Kaggle, no network."""

import hashlib

import pytest

from scripts import kaggle_link_gemma, kaggle_probe, kaggle_run

SLUG = kaggle_run.GEMMA_DATASET_SLUG
FILES = {"config.json": b"{}", "model.safetensors": b"weights", "tokenizer.json": b"tok"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_dir(path, files=FILES):
    path.mkdir(parents=True)
    for name, data in files.items():
        (path / name).write_bytes(data)
    return path


@pytest.fixture
def setup(monkeypatch, tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", str(root))
    monkeypatch.setattr(kaggle_run, "GEMMA_DIR", str(tmp_path / "models" / "gemma"))
    monkeypatch.setattr(kaggle_run, "GEMMA_MANIFEST", {n: sha(d) for n, d in FILES.items()})
    return root


@pytest.mark.parametrize(
    "layout", [f"{SLUG}", f"datasets/someone/{SLUG}"], ids=["old-layout", "new-layout"]
)
def test_links_and_verifies_the_mount_in_both_layouts(setup, tmp_path, capsys, layout):
    mount = make_dir(setup / layout)
    assert kaggle_link_gemma.main([]) == 0
    link = tmp_path / "models" / "gemma"
    assert link.is_symlink() and link.resolve() == mount.resolve()
    out = capsys.readouterr().out
    assert "OK config.json" in out and "verified" in out


def test_the_slug_must_be_in_the_path(setup, capsys):
    make_dir(setup / "some-other-dataset")
    assert kaggle_link_gemma.main([]) == kaggle_run.GEMMA_UNAVAILABLE_EXIT == 16
    out = capsys.readouterr().out
    assert "not found" in out
    assert str(setup / "some-other-dataset") in out  # the directories that hold weights are listed


def test_an_empty_input_root_exits_16(setup, capsys):
    assert kaggle_link_gemma.main([]) == 16
    assert "none" in capsys.readouterr().out


def test_a_missing_input_root_exits_16(setup, monkeypatch, capsys):
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", str(setup / "gone"))
    assert kaggle_link_gemma.main([]) == 16


def test_a_directory_without_config_json_is_not_the_mount(setup, capsys):
    incomplete = {"model.safetensors": FILES["model.safetensors"]}
    make_dir(setup / SLUG, incomplete)
    assert kaggle_link_gemma.main([]) == 16
    assert str(setup / SLUG) in capsys.readouterr().out  # listed so it can be found by hand


def test_a_complete_mount_wins_over_an_incomplete_one(setup, tmp_path):
    make_dir(setup / "a" / SLUG, {"model.safetensors": b"w"})
    good = make_dir(setup / "b" / SLUG)
    assert kaggle_link_gemma.main([]) == 0
    assert (tmp_path / "models" / "gemma").resolve() == good.resolve()


def test_a_hash_mismatch_is_reported_with_both_hashes_and_exits_1(setup, capsys):
    make_dir(setup / SLUG, {**FILES, "model.safetensors": b"other weights"})
    assert kaggle_link_gemma.main([]) == 1
    out = capsys.readouterr().out
    assert "OK config.json" in out
    assert f"MISMATCH model.safetensors expected {sha(FILES['model.safetensors'])}" in out
    assert f"found {sha(b'other weights')}" in out
    assert "not used" in out


def test_a_missing_file_is_reported_and_exits_1(setup, capsys):
    make_dir(setup / SLUG, {k: v for k, v in FILES.items() if k != "tokenizer.json"})
    assert kaggle_link_gemma.main([]) == 1
    assert "MISSING tokenizer.json" in capsys.readouterr().out


def test_an_older_link_is_replaced(setup, tmp_path):
    old = make_dir(tmp_path / "old")
    target = tmp_path / "models" / "gemma"
    target.parent.mkdir()
    target.symlink_to(old, target_is_directory=True)
    new = make_dir(setup / SLUG)
    assert kaggle_link_gemma.main([]) == 0
    assert target.resolve() == new.resolve()


def test_the_shipped_constants():
    assert len(kaggle_run.GEMMA_MANIFEST) == 8
    assert kaggle_run.GEMMA_DIR == "/tmp/nanoserve/models/google__gemma-3-1b-it"
    assert kaggle_run.GEMMA_DATASET_SLUG == "nanoserve-gemma-3-1b-it"
    assert kaggle_probe.INPUT_ROOT == "/kaggle/input"
