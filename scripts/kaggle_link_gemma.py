"""Link the attached Gemma dataset to the models directory inside the Kaggle kernel and verify it.

    /tmp/venv/bin/python -m scripts.kaggle_link_gemma

The private Kaggle dataset ``<user>/nanoserve-gemma-3-1b-it`` (``GEMMA_DATASET_SLUG``) is attached
to the kernel through ``dataset_sources``. Where it is mounted under ``/kaggle/input`` depends on
Kaggle's layout (``/kaggle/input/<slug>`` or ``/kaggle/input/datasets/<owner>/<slug>``), so this
script searches for a directory that holds ``model.safetensors`` and ``config.json`` and whose
path contains the slug, symlinks it to ``/tmp/nanoserve/models/google__gemma-3-1b-it`` (the path
the tests and the loader use), and compares every file with its sha256 in ``GEMMA_MANIFEST``.
Exit codes:

- 0: the mount was found, linked, and all eight files match.
- 1: a file is missing or differs from the manifest (the log says which, with both hashes), or
  the link could not be made.
- 16: no such directory under ``/kaggle/input``. The log lists the directories that hold a
  ``model.safetensors``, so the mount can be found by hand.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts import kaggle_probe, kaggle_run

WEIGHTS = "model.safetensors"
CONFIG = "config.json"


def say(message: str) -> None:
    print(message, flush=True)


def directories_with_weights(root: Path) -> list[Path]:
    """Every directory under ``root`` that holds a ``model.safetensors``, sorted."""
    return sorted(Path(dirpath) for dirpath, _, filenames in os.walk(root) if WEIGHTS in filenames)


def find_mount(root: Path, slug: str) -> Path | None:
    """The directory under ``root`` with weights and config whose path contains ``slug``."""
    for directory in directories_with_weights(root):
        if slug in str(directory) and (directory / CONFIG).is_file():
            return directory
    return None


def link(mount: Path, target: Path) -> None:
    """Make ``target`` a symlink to ``mount``, replacing an older symlink."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.symlink_to(mount, target_is_directory=True)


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
    root = Path(kaggle_probe.INPUT_ROOT)
    slug = kaggle_run.GEMMA_DATASET_SLUG
    mount = find_mount(root, slug) if root.is_dir() else None
    if mount is None:
        say(
            f"Gemma dataset not found: no directory under {root} has {WEIGHTS} and {CONFIG} "
            f"with {slug!r} in its path (is the dataset attached to this kernel?)"
        )
        found = directories_with_weights(root) if root.is_dir() else []
        say(f"directories under {root} with a {WEIGHTS}: {[str(p) for p in found] or 'none'}")
        return kaggle_run.GEMMA_UNAVAILABLE_EXIT
    target = Path(kaggle_run.GEMMA_DIR)
    try:
        link(mount, target)
    except OSError as error:
        say(f"could not link {mount} to {target}: {error}")
        return 1
    say(f"Gemma dataset found at {mount}, linked to {target}")
    if not verify(target, kaggle_run.GEMMA_MANIFEST):
        say("Gemma files differ from GEMMA_MANIFEST: not used")
        return 1
    say(f"Gemma verified in {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
