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
# user@host:path (no scheme): the scp-like form git accepts. The user part is never read.
_SCP_LIKE = re.compile(r"^(?:[^@/\s]+@)?(?P<host>[^@/:\s]+):(?!//)(?P<path>[^@\s]+)$")
_NETWORK_SCHEMES = {"https", "http", "ssh", "git", "git+ssh", "ssh+git"}
_DEFAULT_PORT = {"https": 443, "http": 80}
_HOST = r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?"
_SEGMENT_CHARS = r"[A-Za-z0-9._~-]+"
_SEGMENT_RE = re.compile(_SEGMENT_CHARS)
# What ``clone_url`` returns and what ``scripts/kaggle_run.py`` accepts as an explicit address: a
# plain host and plain path segments, no ``.`` or ``..`` segment, one final ``.git``. Nothing in it
# is special to a shell, so it can sit in a command line.
CLONE_URL_RE = re.compile(
    rf"^https://{_HOST}(?:/(?!\.{{1,2}}(?:/|$)){_SEGMENT_CHARS})+(?<!\.git)\.git$", re.IGNORECASE
)
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]{0,15}$")


# Error messages are built from what was checked, never from the remote itself: a remote may carry
# a password or a token (https://user:token@host/...), and the message is printed and logged.


def _https(host: str, path: str) -> str:
    host = _SSH_ALIASES.get(host.lower(), host.lower())
    if not re.fullmatch(_HOST, host):
        raise RepoUrlError("the host of the remote is not a plain host name")
    path = path.strip("/")
    path = path.removesuffix(".git").strip("/")
    segments = path.split("/") if path else []
    if (
        len(segments) < 2
        or any(not _SEGMENT_RE.fullmatch(seg) or seg in (".", "..") for seg in segments)
        or segments[-1].lower().endswith(".git")
    ):
        raise RepoUrlError(
            f"the path of the remote on {host} is not <owner>/<repository> made of "
            "letters, digits, '.', '_', '-' and '~'"
        )
    url = f"https://{host}/{'/'.join(segments)}.git"
    if not CLONE_URL_RE.fullmatch(url):  # defensive: the checks above should make this impossible
        raise RepoUrlError(f"the remote on {host} does not give a plain https clone URL")
    return url


def clone_url(remote_url: str) -> str:
    """The https clone URL of a git remote address (https, ssh, ``git@host:o/r.git``, ``.git`` or not).

    Always ``https://<host>/<path>.git``: no user, password or port, so a token embedded in the
    remote never reaches a script that is pushed to a service. ``http`` and the ssh and git schemes
    are turned into https (that is the point: a Kaggle or Modal machine clones over https); an ssh
    or git port is dropped, an https or http port other than the default is refused (it names a
    different server). Raises ``RepoUrlError`` for an empty address, a local path, ``file://``, a
    host or path that is not plain, a ``.``/``..`` segment, ``.git.git``, a missing owner or
    repository. The messages never contain the remote.
    """
    text = (remote_url or "").strip()
    if not text:
        raise RepoUrlError("no remote URL (is there an 'origin' remote?)")
    if "://" in text:
        try:
            parts = urlsplit(text)
            host, port = parts.hostname, parts.port
        except ValueError:
            raise RepoUrlError("the remote is not a readable URL") from None
        if parts.scheme not in _NETWORK_SCHEMES or not host:
            scheme = parts.scheme if _SCHEME_RE.fullmatch(parts.scheme) else "unknown"
            raise RepoUrlError(f"a remote with the scheme {scheme!r} cannot be cloned over https")
        if (
            port is not None
            and parts.scheme in _DEFAULT_PORT
            and port != _DEFAULT_PORT[parts.scheme]
        ):
            raise RepoUrlError(
                f"the remote names the port {port}, which is not the default of {parts.scheme}; "
                "the https clone URL cannot carry it"
            )
        return _https(host, parts.path)
    match = _SCP_LIKE.match(text)
    if match is None:
        raise RepoUrlError("the remote is not an address a remote machine can clone")
    return _https(match["host"], match["path"])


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
