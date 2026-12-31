"""The https clone URL of this repository's ``origin`` (risk 38).

``scripts/kaggle_run.py`` used to clone a constant address while it pinned the commit from the
local ``origin``; a fork or a renamed repository gave a commit the clone might not hold. Now both
come from ``origin``. ``clone_url`` is pure; ``origin_clone_url`` runs ``git remote get-url origin``
(local, no network).

The result is always ``https://<host>/<path>.git`` with no user, password or port, so a token
embedded in a remote URL never reaches a script that is pushed to a service. Anything that is not a
network address (a local path, ``file://``) raises ``RepoUrlError``: a Kaggle or Modal machine
could not clone it.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


class RepoUrlError(ValueError):
    """There is no ``origin``, or its address cannot be turned into an https clone URL."""


# GitHub serves ssh over https' port on this host; the https clone address is github.com's.
_SSH_ALIASES = {"ssh.github.com": "github.com"}
# user@host:path (no scheme): the scp-like form git accepts.
_SCP_LIKE = re.compile(r"^(?:[^@/\s]+@)?(?P<host>[A-Za-z0-9.-]+):(?!//)(?P<path>[^\s]+)$")
_NETWORK_SCHEMES = {"https", "http", "ssh", "git", "git+ssh", "ssh+git"}


def _https(host: str, path: str, original: str) -> str:
    host = _SSH_ALIASES.get(host.lower(), host.lower())
    path = path.strip("/").removesuffix(".git").strip("/")
    if not host or not path or "/" not in path:
        raise RepoUrlError(f"cannot read an owner and a repository name from {original!r}")
    return f"https://{host}/{path}.git"


def clone_url(remote_url: str) -> str:
    """The https clone URL of a git remote address (https, ssh, ``git@host:o/r.git``, ``.git`` or not).

    Raises ``RepoUrlError`` for an empty address, a local path, a ``file://`` URL or an address
    with no owner and repository name.
    """
    text = (remote_url or "").strip()
    if not text:
        raise RepoUrlError("no remote URL (is there an 'origin' remote?)")
    if "://" in text:
        parts = urlsplit(text)
        if parts.scheme not in _NETWORK_SCHEMES or not parts.hostname:
            raise RepoUrlError(f"{text!r} is not an address a remote machine can clone")
        return _https(parts.hostname, parts.path, text)
    match = _SCP_LIKE.match(text)
    if match is None:
        raise RepoUrlError(f"{text!r} is not an address a remote machine can clone")
    return _https(match["host"], match["path"], text)


def origin_clone_url(repo_root: Path) -> str:
    """``clone_url`` of ``git -C repo_root remote get-url origin``; ``RepoUrlError`` if there is none."""
    try:
        done = subprocess.run(
            ["git", "-C", str(repo_root), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RepoUrlError(f"cannot run git to read the 'origin' remote: {error}") from error
    if done.returncode != 0:
        raise RepoUrlError(f"{repo_root} has no 'origin' remote (git remote get-url origin failed)")
    return clone_url(done.stdout)
