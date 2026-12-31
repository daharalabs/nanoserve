"""``scripts.repo_url``: the https clone URL of ``origin`` (risk 38), and its use by kaggle_run."""

import subprocess

import pytest

from scripts import kaggle_run
from scripts.repo_url import RepoUrlError, clone_url, origin_clone_url

EXPECTED = "https://github.com/o/r.git"


@pytest.mark.parametrize(
    "remote",
    [
        "https://github.com/o/r.git",
        "https://github.com/o/r",
        "https://github.com/o/r/",
        "https://github.com/o/r.git/",
        "  https://github.com/o/r.git\n",
        "git@github.com:o/r.git",
        "git@github.com:o/r",
        "ssh://git@github.com/o/r.git",
        "ssh://git@github.com/o/r",
        "ssh://git@github.com:22/o/r.git",
        "git://github.com/o/r.git",
        "http://github.com/o/r.git",
        "ssh://git@ssh.github.com:443/o/r.git",
    ],
)
def test_forms_of_one_remote_give_one_clone_url(remote):
    assert clone_url(remote) == EXPECTED


def test_other_hosts_and_nested_paths_are_kept():
    assert clone_url("git@gitlab.example.org:group/sub/r.git") == (
        "https://gitlab.example.org/group/sub/r.git"
    )
    assert clone_url("https://github.com/daharalabs/nanoserve") == (
        "https://github.com/daharalabs/nanoserve.git"
    )


def test_credentials_in_the_url_are_not_carried_into_the_clone_url():
    url = clone_url("https://someone:not-a-real-secret@github.com/o/r.git")
    assert url == EXPECTED
    assert "someone" not in url and "secret" not in url


@pytest.mark.parametrize(
    "remote",
    [
        "",
        "   ",
        "\n",
        "/some/local/path/r.git",
        "file:///some/path/r.git",
        "../r.git",
        "github.com",
    ],
)
def test_no_remote_or_an_unclonable_one_raises(remote):
    with pytest.raises(RepoUrlError):
        clone_url(remote)


def test_the_error_is_a_value_error():
    assert issubclass(RepoUrlError, ValueError)


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_origin_clone_url_reads_origin(tmp_path):
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "remote", "add", "origin", "git@github.com:o/r.git")
    assert origin_clone_url(tmp_path) == EXPECTED


def test_a_repository_without_origin_raises(tmp_path):
    git(tmp_path, "init", "--quiet")
    with pytest.raises(RepoUrlError, match="origin"):
        origin_clone_url(tmp_path)


def test_a_directory_that_is_not_a_repository_raises(tmp_path):
    with pytest.raises(RepoUrlError, match="origin"):
        origin_clone_url(tmp_path)


# --- scripts/kaggle_run.py uses it --------------------------------------------------------------

SHA = "a" * 40


def test_kaggle_run_has_no_hard_coded_repository_url():
    assert not hasattr(kaggle_run, "REPO_URL")
    source = (kaggle_run.REPO_ROOT / "scripts" / "kaggle_run.py").read_text()
    assert "github.com/" not in source


def test_the_kernel_clones_the_url_it_is_given():
    files = kaggle_run.build_kernel_files(
        "feat/x", SHA, "cuda", "u", 60, "n1", repo_url="https://example.org/a/b.git"
    )
    assert "git clone --quiet https://example.org/a/b.git " in files["run.py"]


def test_the_default_url_comes_from_origin(monkeypatch):
    monkeypatch.setattr(kaggle_run, "origin_clone_url", lambda root: "https://example.org/c/d.git")
    files = kaggle_run.build_kernel_files("feat/x", SHA, "cuda", "u", 60, "n1")
    assert "git clone --quiet https://example.org/c/d.git " in files["run.py"]


def test_a_repo_url_that_is_not_https_is_refused_by_the_kernel_builder():
    with pytest.raises(ValueError, match="repo_url"):
        kaggle_run.build_kernel_files(
            "feat/x", SHA, "cuda", "u", 60, "n1", repo_url="https://x.org/a b.git; echo"
        )
