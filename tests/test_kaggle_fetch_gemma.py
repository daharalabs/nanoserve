"""scripts/kaggle_fetch_gemma.py on the Mac: ``snapshot_download`` is replaced, no network."""

import hashlib

import httpx
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

from scripts import kaggle_fetch_gemma, kaggle_run

TOKEN = "hf_" + "Zk4" * 12  # built, so that this file holds no token-like literal
FILES = {"config.json": b"{}", "model.safetensors": b"weights", "tokenizer.json": b"tok"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def http_error(status: int, cls=HfHubHTTPError):
    request = httpx.Request("GET", "https://huggingface.co/google/gemma-3-1b-it")
    return cls("refused", response=httpx.Response(status, request=request))


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(kaggle_run, "GEMMA_DIR", str(tmp_path / "gemma"))
    monkeypatch.setattr(kaggle_run, "GEMMA_MANIFEST", {n: sha(d) for n, d in FILES.items()})
    calls = []

    def fake_download(files=FILES, error=None):
        def snapshot_download(**kwargs):
            calls.append(kwargs)
            if error is not None:
                raise error
            target = tmp_path / "gemma"
            target.mkdir(exist_ok=True)
            for name, data in files.items():
                (target / name).write_bytes(data)
            return str(target)

        monkeypatch.setattr(kaggle_fetch_gemma, "snapshot_download", snapshot_download)

    fake_download.calls = calls
    return fake_download


def test_downloads_the_manifest_files_and_verifies_them(setup, capsys):
    setup()
    assert kaggle_fetch_gemma.main([]) == 0
    (call,) = setup.calls
    assert call["repo_id"] == "google/gemma-3-1b-it"
    assert call["local_dir"] == kaggle_run.GEMMA_DIR
    assert call["allow_patterns"] == list(kaggle_run.GEMMA_MANIFEST)
    assert call["token"] == TOKEN
    out = capsys.readouterr().out
    assert "OK config.json" in out and "verified" in out
    assert TOKEN not in out


def test_the_shipped_manifest_names_the_eight_files_that_are_fetched():
    # the real constants: eight files, no .cache bookkeeping, into the models directory
    assert len(kaggle_run.GEMMA_MANIFEST) == 8
    assert kaggle_run.GEMMA_DIR == "/tmp/nanoserve/models/google__gemma-3-1b-it"
    assert kaggle_run.GEMMA_REPO == "google/gemma-3-1b-it"


def test_no_token_exits_16_without_downloading(setup, monkeypatch, capsys):
    setup()
    monkeypatch.delenv("HF_TOKEN")
    assert kaggle_fetch_gemma.main([]) == 16 == kaggle_run.GEMMA_REFUSED_EXIT
    assert setup.calls == []
    assert "HF_TOKEN" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [
        http_error(401),
        http_error(403),
        http_error(403, GatedRepoError),
        LocalEntryNotFoundError("offline"),
    ],
    ids=["401", "403", "gated", "local-entry"],
)
def test_a_refusal_exits_16_with_one_line_and_no_token(setup, capsys, error):
    setup(error=error)
    assert kaggle_fetch_gemma.main([]) == 16
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 1
    assert "refused" in out and "HF_TOKEN" in out
    assert TOKEN not in out


def test_another_failure_exits_1_and_the_traceback_never_carries_the_token(setup, capsys):
    setup(error=RuntimeError(f"connection reset (Authorization: Bearer {TOKEN})"))
    assert kaggle_fetch_gemma.main([]) == 1
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "connection reset" in out
    assert TOKEN not in out and "<redacted>" in out


def test_a_server_error_is_not_a_refusal(setup):
    setup(error=http_error(500))
    assert kaggle_fetch_gemma.main([]) == 1


def test_a_hash_mismatch_is_reported_with_both_hashes_and_fails(setup, capsys):
    setup(files={**FILES, "model.safetensors": b"other weights"})
    assert kaggle_fetch_gemma.main([]) == 1
    out = capsys.readouterr().out
    assert "OK config.json" in out
    assert f"MISMATCH model.safetensors expected {sha(FILES['model.safetensors'])}" in out
    assert f"found {sha(b'other weights')}" in out
    assert "not used" in out


def test_a_swallowed_refusal_shows_up_as_missing_files(setup, capsys):
    # snapshot_download can return a directory without the weights instead of raising
    setup(files={"config.json": FILES["config.json"]})
    assert kaggle_fetch_gemma.main([]) == 1
    assert "MISSING model.safetensors" in capsys.readouterr().out
