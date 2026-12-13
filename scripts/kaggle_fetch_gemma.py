"""Download Gemma 3 1B from Hugging Face inside the Kaggle kernel and check it against the manifest.

    /tmp/venv/bin/python -m scripts.kaggle_fetch_gemma

``run.py`` runs this with the Kaggle user secret ``HF_TOKEN`` in the environment of this process
alone. The token is read from the environment and passed to the Hub; it is never printed, written
to a file, or put on a command line, and every line this script prints goes through ``scrub``
first, so that an exception text cannot carry it into the log.

Only the files of ``GEMMA_MANIFEST`` are fetched, into ``/tmp/nanoserve/models/google__gemma-3-1b-it``,
and each is compared with its sha256 afterwards. Exit codes:

- 0: all eight files are there and match.
- 1: a file is missing or differs from the manifest (the log says which, with both hashes), or
  the download failed for another reason than a refusal.
- 16: the token is not set, or the Hub refused it (gated repository without the license accepted,
  invalid token, not found). One line says so, without the token.
"""

from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from scripts import kaggle_probe, kaggle_run


def scrub(text: str) -> str:
    """``text`` without the value of ``HF_TOKEN``."""
    token = os.environ.get("HF_TOKEN")
    return text.replace(token, "<redacted>") if token else text


def say(message: str) -> None:
    print(scrub(message), flush=True)


def refused(error: Exception) -> bool:
    """Did the Hub refuse the request (as opposed to a network or disk failure)?"""
    if isinstance(error, GatedRepoError | RepositoryNotFoundError | LocalEntryNotFoundError):
        return True
    return isinstance(error, HfHubHTTPError) and error.response.status_code in (401, 403)


def verify(directory: Path, manifest: dict[str, str]) -> bool:
    """Log every file's state; True when all match. A difference is reported, never repaired."""
    ok = True
    for name, status in kaggle_probe.compare_manifest(directory, manifest).items():
        if status == "OK":
            say(f"OK {name}")
            continue
        ok = False
        found = "-"
        if status == "MISMATCH":
            found = kaggle_probe.sha256_file(directory / name)
        say(f"{status} {name} expected {manifest[name]} found {found}")
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    token = os.environ.get("HF_TOKEN") or None
    if token is None:
        say(
            "Gemma download needs the Kaggle secret HF_TOKEN, and it is not set: attach it to the kernel"
        )
        return kaggle_run.GEMMA_REFUSED_EXIT
    directory = Path(kaggle_run.GEMMA_DIR)
    manifest = kaggle_run.GEMMA_MANIFEST
    try:
        snapshot_download(
            repo_id=kaggle_run.GEMMA_REPO,
            local_dir=str(directory),
            token=token,
            allow_patterns=list(manifest),
        )
    except Exception as error:  # noqa: BLE001 - every failure is reported, none leaks the token
        if refused(error):
            say(
                f"Gemma download refused: Hugging Face did not serve {kaggle_run.GEMMA_REPO} "
                "to the HF_TOKEN secret (license not accepted on that account, or invalid token)"
            )
            return kaggle_run.GEMMA_REFUSED_EXIT
        say(scrub(traceback.format_exc()))
        return 1
    # snapshot_download can swallow a refusal and return a directory without the weights, so the
    # manifest check also catches that.
    if not verify(directory, manifest):
        say("Gemma files differ from GEMMA_MANIFEST: not used")
        return 1
    say(f"Gemma {kaggle_run.GEMMA_REPO} downloaded and verified in {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
