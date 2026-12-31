"""``scripts.repo_url``: the https clone URL of ``origin`` (risk 38), and its use by kaggle_run."""

import subprocess

import pytest

from scripts import kaggle_run
from scripts.repo_url import CLONE_URL_RE, RepoUrlError, clone_url, origin_clone_url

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


SECRET = "SECRETTOKEN-9f8e7d"
# shapes that fail, each with a credential in the userinfo or the path
FAILING_WITH_A_SECRET = [
    f"https://user:{SECRET}@github.com/onlyowner",
    f"https://user:{SECRET}@github.com",
    f"https://user:{SECRET}@github.com/",
    f"ftp://u:{SECRET}@h/o/r",
    f"file://u:{SECRET}@h/o/r",
    f"ssh://u:{SECRET}@/o/r",
    f"https://user:{SECRET}@github.com:8443/o/r.git",
    f"https://user:{SECRET}@github.com/o/r;rm -rf",
    f"https://user:{SECRET}@github.com/../r",
    f"https://user:{SECRET}@github.com/o/r.git.git",
    f"user:{SECRET}@github.com",
    f"{SECRET}",
    f"/home/{SECRET}/r.git",
    f"x:{SECRET}@@github.com:o/r.git",
    f"https://user:{SECRET}@gith ub.com/o/r.git",
]


@pytest.mark.parametrize("remote", FAILING_WITH_A_SECRET)
def test_an_error_never_echoes_the_remote_or_its_credentials(remote):
    with pytest.raises(RepoUrlError) as caught:
        clone_url(remote)
    assert SECRET not in str(caught.value)
    assert SECRET not in repr(caught.value)
    assert "user:" not in str(caught.value)


@pytest.mark.parametrize(
    "remote",
    [
        f"https://user:{SECRET}@github.com/o/r.git",
        f"https://x-access-token:{SECRET}@github.com:443/o/r.git/",
        f"ssh://git:{SECRET}@github.com:22/o/r.git",
        f"user:{SECRET}@github.com:o/r.git",
    ],
)
def test_the_clone_url_never_carries_a_credential(remote):
    url = clone_url(remote)
    assert SECRET not in url and "@" not in url
    assert url == EXPECTED


def test_a_failing_origin_does_not_echo_it_either(tmp_path):
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "remote", "add", "origin", f"https://user:{SECRET}@github.com/onlyowner")
    with pytest.raises(RepoUrlError) as caught:
        origin_clone_url(tmp_path)
    assert SECRET not in str(caught.value)


def test_main_does_not_print_a_credential_of_a_bad_origin(monkeypatch, capsys, tmp_path):
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "remote", "add", "origin", f"https://user:{SECRET}@github.com/onlyowner")
    monkeypatch.setattr(kaggle_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(kaggle_run, "origin_clone_url", lambda root: origin_clone_url(tmp_path))
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: name)
    assert kaggle_run.main(["--branch", "feat/x", "--marker", "cuda", "--dry-run"]) == 10
    out, err = capsys.readouterr()
    assert SECRET not in out + err
    assert "cannot name the repository" in err


@pytest.mark.parametrize(
    "remote",
    [
        "https://github.com/o/r;rm -rf",
        "https://github.com/o/r$(id)",
        "https://github.com/o/`id`",
        "https://github.com/o/r'x",
        'https://github.com/o/r"x',
        "https://github.com/o/r r",
        "https://github.com/o/r|x",
        "https://github.com/o/r&x",
        "https://github.com/../r",
        "https://github.com/o/..",
        "https://github.com/./r",
        "https://github.com/o//r",
        "https://github.com/o/r.git.git",
        "https://github.com/o/r.GIT.git",
        "git@github.com:o/r;x.git",
        "git@github.com:../r.git",
        "https://git hub.com/o/r.git",
        "https://github.com;x/o/r.git",
    ],
)
def test_a_remote_that_is_not_a_plain_owner_and_repository_is_refused(remote):
    with pytest.raises(RepoUrlError):
        clone_url(remote)


def test_a_non_default_https_port_is_refused_not_dropped():
    with pytest.raises(RepoUrlError, match="port"):
        clone_url("https://github.com:8443/o/r.git")
    with pytest.raises(RepoUrlError, match="port"):
        clone_url("http://github.com:8080/o/r.git")
    assert clone_url("https://github.com:443/o/r.git") == EXPECTED  # the default is not a change
    assert clone_url("http://github.com:80/o/r.git") == EXPECTED


def test_every_clone_url_matches_the_clone_url_pattern():
    for remote in (
        "git@gitlab.example.org:group/sub/r.git",
        "https://github.com/o/r",
        "ssh://git@github.com/o/r.git",
    ):
        assert CLONE_URL_RE.fullmatch(clone_url(remote))
    assert not CLONE_URL_RE.fullmatch("https://x.org/a b.git")
    assert not CLONE_URL_RE.fullmatch("https://x.org/a/b.git;echo")


def test_kaggle_run_validates_with_the_same_pattern():
    assert kaggle_run._REPO_URL_RE is CLONE_URL_RE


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
