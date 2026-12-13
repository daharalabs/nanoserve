"""Run nanoserve's CUDA tests (or the smoke) on a free Kaggle T4 and bring the log back.

    python scripts/kaggle_run.py --branch <name> --marker <cuda|cuda-parity|record-golden|smoke>
        [--gpu t4] [--user <kaggle user>] [--timeout-min 60] [--dry-run]

The script pushes a private Kaggle kernel made of two generated files, polls it, downloads its
output into ``artifacts/kaggle/<slug>/`` and exits with the exit code the kernel recorded. The
kernel (``run.py``, standard library only) clones the repository at the commit that ``--branch``
has on ``origin``, builds a pinned environment in ``/tmp/venv`` (never Kaggle's own torch), and
runs one marker. It writes only ``run.log``, ``junit.xml``, ``exit_code`` and, for
``record-golden``, ``golden/`` into ``/kaggle/working``, and exits 0 itself, so a Kaggle status of
``error`` means an infrastructure failure and never a failing test.

Exit codes:

- 0 to 5: the code of pytest or the smoke, passed through.
- 6: a setup step in the kernel failed (clone, install, the CUDA-build assertion, a download).
- 7: a step in the kernel used up its time budget.
- 10: bad arguments, or the Kaggle CLI or the user name is missing.
- 11: the push failed.
- 12: the local deadline passed (the kernel may still be running on Kaggle).
- 13: Kaggle reported ``error`` or ``cancel*`` (the output is still fetched).
- 14: the downloaded log is stale or foreign (nonce or commit mismatch).
- 15: the log has no exit line (or no log at all).
- 16: the kernel could not get Gemma from Hugging Face: the Kaggle secret ``HF_TOKEN`` is missing
  or not attached, or the Hub refused it (license not accepted, bad token). The kernel reports
  it, and this script passes it through like a pytest code.

Credentials come from the environment (``KAGGLE_API_TOKEN``); the script never prints an
environment value. Every subprocess on this machine goes through ``run``, which the tests replace.

Gemma 3 is gated and the Kaggle model mount does not serve it to our token, so the
``cuda-parity`` and ``record-golden`` kernels download ``google/gemma-3-1b-it`` from Hugging Face
inside the run, with the Kaggle user secret ``HF_TOKEN``. The secret is attached to the kernel by
hand in the Kaggle web UI (the CLI cannot do it), and ``run.py`` reads it at run time and hands it
to the download process only; it is never in the pushed source, a command line, or the log.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/sourav-dhar/nanoserve.git"
ARTIFACTS_DIR = Path("artifacts") / "kaggle"  # relative to the working directory

MARKERS = ("cuda", "cuda-parity", "record-golden", "smoke", "bench")
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_NONCE_RE = re.compile(r"^[0-9A-Za-z]{1,64}$")
TITLE_MAX = 50  # Kaggle's title limit as documented; the probe run confirms it

# The torch of the lock (uv.lock), installed from a PyTorch CUDA wheel index. A test keeps the
# version equal to the lock's.
TORCH_VERSION = "2.15.0"
# The PyTorch wheel index that has torch 2.15.0 for cp312. Confirmed by the probe run of
# 2026-12-07 (T4 driver 580.178.04): the cu126, cu128 and cu130 indexes have no 2.15.0 wheel,
# only cu132 does. It is passed as an extra index (uv prefers extra indexes to PyPI), so torch
# and its CUDA libraries come from it and everything else from PyPI.
TORCH_CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu132"
TORCH_EXPECTED_VERSION = f"{TORCH_VERSION}+cu132"  # what `torch.__version__` must say

# Gemma 3 1B (gated) is downloaded from Hugging Face inside the kernel, with the Kaggle user secret
# HF_TOKEN (see the module docstring); the Kaggle model mount of Gemma does not work for our token.
GEMMA_REPO = "google/gemma-3-1b-it"
GEMMA_SECRET = "HF_TOKEN"
GEMMA_REFUSED_EXIT = 16  # the kernel's exit code when the secret is missing or the Hub refuses
# sha256 of every file of ./models/google__gemma-3-1b-it on the Mac (hidden files and the
# Hugging Face `.cache/` bookkeeping skipped), computed on 2026-12-07: the snapshot behind the
# Mac goldens. Keys are file names relative to that directory.
GEMMA_MANIFEST: dict[str, str] = {
    "added_tokens.json": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
    "config.json": "19cb5d28c97778271ba2b3c3df47bf76bdd6706724777a2318b3522230afe91e",
    "generation_config.json": "fd9324becc53c4be610db39e13a613006f09fd6ef71a95fb6320dc33157490a3",
    "model.safetensors": "3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6",
    "special_tokens_map.json": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
    "tokenizer.json": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
    "tokenizer.model": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c",
    "tokenizer_config.json": "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1",
}
GEMMA_LOCAL_NAME = "google__gemma-3-1b-it"

POLL_SECONDS = 30
TRUST_COMPLETE_SECONDS = 120  # an early "complete" is believed only after this long
QUEUE_MARGIN_SECONDS = 30 * 60  # on top of the push timeout, for the Kaggle queue
RESERVE_SECONDS = 180  # kept in the kernel for writing results
INSTALL_CAP_SECONDS = 15 * 60
PROBE_CAP_SECONDS = 10 * 60
DOWNLOAD_CAP_SECONDS = 15 * 60
MIN_TIMEOUT_MIN = 10

KERNEL_DIR = "/tmp/nanoserve"  # never under /kaggle/working: `kaggle kernels output` fetches it
VENV_PY = "/tmp/venv/bin/python"
GEMMA_DIR = f"{KERNEL_DIR}/models/{GEMMA_LOCAL_NAME}"
WORKING = "/kaggle/working"
JUNIT = f"{WORKING}/junit.xml"

# Run in the venv before pytest: the build must be a CUDA build that has the T4's architecture.
CHECK_SNIPPET = (
    "import sys, torch\n"
    'print("python", sys.version.split()[0], "torch", torch.__version__, '
    '"cuda", torch.version.cuda)\n'
    'assert torch.version.cuda is not None, "torch is not a CUDA build"\n'
    'assert "sm_75" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()\n'
    f'assert torch.__version__ == "{TORCH_EXPECTED_VERSION}", torch.__version__\n'
)


class RunLogError(Exception):
    """The downloaded log cannot be trusted; ``code`` is the D8 exit code (14 or 15)."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _ArgError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise _ArgError(message)


# ---------------------------------------------------------------------------------------------
# The seams the tests replace: one subprocess function, a clock and a sleep.
# ---------------------------------------------------------------------------------------------


def run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run ``cmd`` on this machine, capturing text output. A timeout gives return code 124."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout:g} s")


def clock() -> float:
    return time.monotonic()


def sleep(seconds: float) -> None:
    time.sleep(seconds)


# ---------------------------------------------------------------------------------------------
# The two files of the kernel (pure).
# ---------------------------------------------------------------------------------------------


def kernel_slug(branch: str, marker: str) -> str:
    """Lowercase branch with runs of non-alphanumerics as ``-``, then ``-<marker>``."""
    base = re.sub(r"[^a-z0-9]+", "-", branch.lower()).strip("-")
    return f"{base}-{marker}"


def kernel_title(branch: str, marker: str) -> str:
    title = f"nanoserve-{kernel_slug(branch, marker)}"
    if len(title) > TITLE_MAX:
        raise ValueError(
            f"the kernel title {title!r} is {len(title)} characters, over the {TITLE_MAX} limit; "
            "use a shorter branch name"
        )
    return title


def _check_inputs(branch: str, commit: str, marker: str, nonce: str) -> None:
    if marker == "bench":
        raise ValueError("the Kaggle bench marker arrives in S13")
    if marker not in MARKERS:
        raise ValueError(f"unknown marker {marker!r}; expected one of {', '.join(MARKERS[:4])}")
    if not BRANCH_RE.fullmatch(branch):
        raise ValueError(f"branch {branch!r} does not match {BRANCH_RE.pattern}")
    if not _SHA_RE.fullmatch(commit):
        raise ValueError(f"commit {commit!r} is not a hex sha")
    if not _NONCE_RE.fullmatch(nonce):
        raise ValueError(f"nonce {nonce!r} is not alphanumeric")


def _pytest(expr: str) -> str:
    return (
        f"cd {KERNEL_DIR} && NANOSERVE_REQUIRE_CUDA=1 TRITON_DEFAULT_FP_FUSION=1 {VENV_PY} -m pytest "
        f'-m "{expr}" -rs --junitxml={JUNIT} -o junit_family=xunit1'
    )


def _install_commands(commit: str) -> list[str]:
    uv = "python -m uv"
    pip = f"{uv} pip install --python {VENV_PY}"
    return [
        f"git clone --quiet {REPO_URL} {KERNEL_DIR}",
        f"cd {KERNEL_DIR} && git checkout --quiet {commit}",
        f'cd {KERNEL_DIR} && test "$(git rev-parse HEAD)" = "{commit}"',
        "python -m pip install --quiet uv",
        # Kaggle sets UV_SYSTEM_PYTHON, which makes `uv venv` print a warning about --system.
        f"env -u UV_SYSTEM_PYTHON {uv} venv --python 3.12 /tmp/venv",
        # Every dependency at the lock's version except torch (the lock's torch is the +cpu wheel).
        (
            f"cd {KERNEL_DIR} && {uv} export --frozen --extra dev --extra triton --no-hashes "
            '--no-emit-project | grep -v "^torch==" > /tmp/requirements.txt'
        ),
        f"{pip} -r /tmp/requirements.txt",
        # --no-sources: [tool.uv.sources] would pull the +cpu torch back in.
        f"cd {KERNEL_DIR} && {pip} --no-sources --no-deps -e .",
        (f"{pip} --extra-index-url {TORCH_CUDA_INDEX_URL} torch=={TORCH_VERSION}"),
        f"{VENV_PY} -c {shlex.quote(CHECK_SNIPPET)}",
    ]


def _download_commands(marker: str) -> list[str]:
    if marker not in ("cuda-parity", "record-golden"):
        return []
    return [f"cd {KERNEL_DIR} && {VENV_PY} scripts/download_model.py --model Qwen/Qwen3-0.6B"]


def _gemma_fetch_command(marker: str) -> str | None:
    """The command that downloads Gemma; ``run.py`` runs it with HF_TOKEN set for it alone."""
    if marker not in ("cuda-parity", "record-golden"):
        return None
    return f"cd {KERNEL_DIR} && {VENV_PY} -m scripts.kaggle_fetch_gemma"


def _main_commands(marker: str) -> list[str]:
    if marker == "cuda":
        return [_pytest("cuda and not parity")]
    if marker == "cuda-parity":
        return [_pytest("cuda and parity")]
    if marker == "record-golden":
        return [
            f"cd {KERNEL_DIR} && {VENV_PY} scripts/record_golden.py --model {model} "
            f"--device cuda --dtype float16 --out-dir {WORKING}/golden"
            for model in ("Qwen/Qwen3-0.6B", "google/gemma-3-1b-it")
        ]
    # smoke: the tiny checkpoint checks the server pipeline on CUDA with the Triton backend;
    # the real models are covered by cuda-parity.
    return [
        (
            f"cd {KERNEL_DIR} && NANOSERVE_DEVICE=cuda NANOSERVE_ATTENTION_BACKEND=triton TRITON_DEFAULT_FP_FUSION=1 "
            f"SMOKE_TINY=1 PYTHON={VENV_PY} bash scripts/smoke.sh"
        )
    ]


def _literal(value: object) -> str:
    """A Python literal for a string or a list of strings, one string per line."""
    if isinstance(value, list):
        return "[\n" + "".join(f"    {item!r},\n" for item in value) + "]"
    return repr(value)


_RUN_BODY = '''

SETUP_FAILED = 6
TIMED_OUT = 7
LOG = os.path.join(WORKING, "run.log")


def log(line):
    with open(LOG, "a") as handle:
        handle.write(line + "\\n")
    print(line, flush=True)


def sh(cmd, timeout, env=None):
    """Run ``cmd`` under bash with its output in run.log and on stdout.

    ``env`` is the whole environment of the process (None: this process's own). Returns the exit
    code, or 124 after ``timeout`` seconds, when the whole process group is killed.
    """
    script = "set -o pipefail; ( " + cmd + " ) 2>&1 | tee -a " + shlex.quote(LOG)
    proc = subprocess.Popen(["bash", "-c", script], start_new_session=True, env=env)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=30)
        return 124


def run_phase(name, commands, cap, deadline):
    """Run ``commands`` in order, within ``cap`` seconds in total and before ``deadline``.

    Returns 0, or the code of the first command that failed (124 when the budget ran out).
    """
    now = time.monotonic()
    phase_deadline = deadline if cap is None else min(now + cap, deadline)
    for cmd in commands:
        remaining = phase_deadline - time.monotonic()
        if remaining <= 0:
            log("[" + name + "] time budget used up before: " + cmd)
            return 124
        log("[" + name + "] $ " + cmd)
        code = sh(cmd, remaining)
        log("[" + name + "] exit " + str(code))
        if code != 0:
            return code
    return 0


def read_hf_token():
    """The Kaggle user secret HF_TOKEN, or None. Only the kind of failure is logged."""
    try:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as error:
        log("[download] reading the Kaggle secret failed: " + type(error).__name__)
        return None
    return value or None


def scrub_log(secret):
    """Replace ``secret`` in run.log by a placeholder, should it ever have reached the file."""
    try:
        with open(LOG) as handle:
            text = handle.read()
        if secret in text:
            with open(LOG, "w") as handle:
                handle.write(text.replace(secret, "<redacted>"))
    except OSError:
        pass


def download_phase(deadline):
    """The download commands, then Gemma from Hugging Face with the Kaggle secret.

    The token is read here, at run time, and put into the environment of the one download
    process: not into this process's environment, a command line, a file or the log.
    """
    phase_deadline = min(time.monotonic() + DOWNLOAD_CAP_S, deadline)
    code = run_phase("download", DOWNLOAD, None, phase_deadline)
    if code != 0 or not GEMMA_FETCH:
        return code
    token = read_hf_token()
    if token is None:
        log(
            "[download] the Kaggle secret HF_TOKEN is missing: attach it to this kernel "
            "(Kaggle web UI, Add-ons, Secrets) and run again"
        )
        return GEMMA_REFUSED
    remaining = phase_deadline - time.monotonic()
    if remaining <= 0:
        log("[download] time budget used up before: " + GEMMA_FETCH)
        return 124
    log("[download] $ " + GEMMA_FETCH + " (HF_TOKEN set from the Kaggle secret for this command)")
    code = sh(GEMMA_FETCH, remaining, env=dict(os.environ, HF_TOKEN=token))
    scrub_log(token)
    log("[download] exit " + str(code))
    return code


def pipeline(deadline):
    code = run_phase("install", INSTALL, INSTALL_CAP_S, deadline)
    if code != 0:
        return TIMED_OUT if code == 124 else SETUP_FAILED
    code = download_phase(deadline)
    if code != 0:
        if code == 124:
            return TIMED_OUT
        return GEMMA_REFUSED if code == GEMMA_REFUSED else SETUP_FAILED
    probe_code = run_phase("probe", [PROBE], PROBE_CAP_S, deadline)
    log("[probe] diagnostic only, exit " + str(probe_code) + " does not change the result")
    code = run_phase("run", MAIN, None, deadline)
    return TIMED_OUT if code == 124 else code


def main():
    deadline = time.monotonic() + TIMEOUT_MIN * 60 - RESERVE_S
    os.makedirs(WORKING, exist_ok=True)
    with open(LOG, "w") as handle:
        handle.write("NANOSERVE_KAGGLE_RUN=" + NONCE + " COMMIT=" + COMMIT + "\\n")
    print("NANOSERVE_KAGGLE_RUN=" + NONCE + " COMMIT=" + COMMIT, flush=True)
    code = SETUP_FAILED
    try:
        log("marker=" + MARKER + " branch=" + BRANCH + " timeout_min=" + str(TIMEOUT_MIN))
        for line in MAIN:
            log("command: " + line)
        sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true", 60)
        code = pipeline(deadline)
    except BaseException:
        log(traceback.format_exc())
    finally:
        with open(os.path.join(WORKING, "exit_code"), "w") as handle:
            handle.write(str(code) + "\\n")
        log("NANOSERVE_KAGGLE_EXIT=" + str(code) + " NONCE=" + NONCE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def build_kernel_files(
    branch: str, commit: str, marker: str, user: str, timeout_min: int, nonce: str
) -> dict[str, str]:
    """The two files to push, as ``{file name: content}``. Pure: no clock, no network."""
    _check_inputs(branch, commit, marker, nonce)
    title = kernel_title(branch, marker)
    metadata = {
        "id": f"{user}/{title}",
        "title": title,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    header = [
        '"""Generated by scripts/kaggle_run.py. Clones nanoserve at one commit and runs one marker."""',
        "import os",
        "import shlex",
        "import signal",
        "import subprocess",
        "import sys",
        "import time",
        "import traceback",
        "",
        f"NONCE = {nonce!r}",
        f"COMMIT = {commit!r}",
        f"BRANCH = {branch!r}",
        f"MARKER = {marker!r}",
        f"TIMEOUT_MIN = {int(timeout_min)}",
        f"WORKING = {WORKING!r}",
        f"RESERVE_S = {RESERVE_SECONDS}",
        f"INSTALL_CAP_S = {INSTALL_CAP_SECONDS}",
        f"PROBE_CAP_S = {PROBE_CAP_SECONDS}",
        f"DOWNLOAD_CAP_S = {DOWNLOAD_CAP_SECONDS}",
        f"INSTALL = {_literal(_install_commands(commit))}",
        f"PROBE = {_literal(f'cd {KERNEL_DIR} && {VENV_PY} -m scripts.kaggle_probe')}",
        f"DOWNLOAD = {_literal(_download_commands(marker))}",
        f"GEMMA_FETCH = {_gemma_fetch_command(marker)!r}",
        f"GEMMA_REFUSED = {GEMMA_REFUSED_EXIT}",
        f"MAIN = {_literal(_main_commands(marker))}",
    ]
    return {
        "kernel-metadata.json": json.dumps(metadata, indent=2) + "\n",
        "run.py": "\n".join(header) + "\n" + _RUN_BODY,
    }


# ---------------------------------------------------------------------------------------------
# Reading the result.
# ---------------------------------------------------------------------------------------------

_EXIT_LINE = re.compile(r"^NANOSERVE_KAGGLE_EXIT=(\d+) NONCE=(\S+)\s*$", re.MULTILINE)
_STATUS_WORD = re.compile(r"\b(queued|running|complete|error|cancel\w*|fail\w*)\b", re.IGNORECASE)


def check_run_log(log: str, nonce: str, commit: str) -> int:
    """Return the kernel's exit code if ``log`` belongs to this push, else raise ``RunLogError``.

    The first line must carry this push's nonce and commit (14 otherwise), and the last exit
    line must exist (15) and carry the same nonce (14).
    """
    lines = log.splitlines()
    if not lines:
        raise RunLogError(15, "run.log is empty")
    expected = f"NANOSERVE_KAGGLE_RUN={nonce} COMMIT={commit}"
    if lines[0].strip() != expected:
        raise RunLogError(
            14, "run.log is not from this push: its first line does not carry this nonce and commit"
        )
    matches = _EXIT_LINE.findall(log)
    if not matches:
        raise RunLogError(
            15, "run.log has no NANOSERVE_KAGGLE_EXIT line (the kernel did not finish)"
        )
    code, exit_nonce = matches[-1]
    if exit_nonce != nonce:
        raise RunLogError(14, "run.log's exit line carries another nonce")
    return int(code)


def parse_status(text: str, kernel_id: str) -> str | None:
    """The status word in the CLI's output, lowercased, or None. Case-insensitive.

    Accepts a plain word ("running") and an enum name ("KernelWorkerStatus.COMPLETE"). The
    kernel id is removed first so that a branch named "fix/error-page" is not read as a status.
    """
    found = _STATUS_WORD.search(text.replace(kernel_id, " "))
    if found is None:
        return None
    word = found.group(1).lower()
    if word.startswith("cancel"):
        return "cancel"
    if word.startswith("fail"):
        return "error"
    return word


def measure_properties(junit_path: Path) -> list[tuple[str, str]]:
    """Every ``measure_*`` property of the JUnit file as ``(name, value)``."""
    try:
        root = ET.parse(junit_path).getroot()
    except (OSError, ET.ParseError):
        return []
    return [
        (prop.get("name", ""), prop.get("value", ""))
        for prop in root.iter("property")
        if prop.get("name", "").startswith("measure_")
    ]


# ---------------------------------------------------------------------------------------------
# The local flow.
# ---------------------------------------------------------------------------------------------


def _say(message: str) -> None:
    print(f"kaggle_run: {message}", file=sys.stderr)


def _scrub(text: str) -> str:
    """Remove the values of the credential variables from text before it is shown."""
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "<redacted>")
    return text


def _tail(text: str, lines: int = 3) -> str:
    return _scrub(" | ".join(text.strip().splitlines()[-lines:]))


def _remote_commit(branch: str) -> str | None:
    proc = run(["git", "-C", str(REPO_ROOT), "ls-remote", "--heads", "origin", branch], 60)
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-remote failed: {_tail(proc.stderr)}")
    for line in proc.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if ref.strip() == f"refs/heads/{branch}" and _SHA_RE.fullmatch(sha):
            return sha
    return None


def _fetch_output(cli: str, kernel_id: str, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = run([cli, "kernels", "output", kernel_id, "-p", str(out_dir)], 600)
    if proc.returncode != 0:
        _say(f"could not download the output of {kernel_id}: {_tail(proc.stderr or proc.stdout)}")
        return False
    return True


def _wait(cli: str, kernel_id: str, timeout_min: int) -> str:
    """Poll the status until it is final. Returns complete, error, cancel or deadline."""
    pushed_at = clock()
    deadline = pushed_at + timeout_min * 60 + QUEUE_MARGIN_SECONDS
    seen_active = False
    while True:
        proc = run([cli, "kernels", "status", kernel_id], 60)
        status = parse_status(proc.stdout, kernel_id) if proc.returncode == 0 else None
        print(f"kaggle_run: status {status or 'unknown'}", flush=True)
        if status in ("queued", "running"):
            seen_active = True
        elif status in ("complete", "error", "cancel") and (
            # Right after a push the CLI can still show the previous version's final status.
            seen_active or clock() - pushed_at >= TRUST_COMPLETE_SECONDS
        ):
            return status
        if clock() >= deadline:
            return "deadline"
        sleep(POLL_SECONDS)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__.split("\n")[0])
    parser.add_argument("--branch", required=True)
    parser.add_argument("--marker", required=True, choices=MARKERS)
    parser.add_argument("--gpu", default="t4", choices=("t4",))
    parser.add_argument("--user", default=None)
    parser.add_argument("--timeout-min", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
    except _ArgError as error:
        _say(f"bad arguments: {error}")
        return 10
    if args.marker == "bench":
        _say("the Kaggle bench marker arrives in S13")
        return 10
    if not BRANCH_RE.fullmatch(args.branch) or args.branch.startswith("-"):
        _say(f"branch {args.branch!r} must match {BRANCH_RE.pattern} and not start with '-'")
        return 10
    if args.timeout_min < MIN_TIMEOUT_MIN:
        _say(f"--timeout-min must be at least {MIN_TIMEOUT_MIN}")
        return 10
    user = args.user or os.environ.get("KAGGLE_USERNAME")
    if not user or not re.fullmatch(r"[A-Za-z0-9_.-]+", user):
        _say("no Kaggle user: pass --user or set KAGGLE_USERNAME (it is not a secret)")
        return 10
    try:
        slug = kernel_slug(args.branch, args.marker)
        kernel_title(args.branch, args.marker)
        build_kernel_files(args.branch, "0" * 40, args.marker, user, args.timeout_min, "0" * 32)
    except ValueError as error:
        _say(str(error))
        return 10
    cli = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle")
    if cli is None and not args.dry_run:
        _say("the Kaggle CLI was not found: install it (uv tool install kaggle) or set KAGGLE_CLI")
        return 10

    try:
        commit = _remote_commit(args.branch)
    except RuntimeError as error:
        _say(str(error))
        return 10
    if commit is None:
        _say(f"branch {args.branch!r} is not on origin: push it first")
        return 10
    head = run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], 30)
    if head.returncode == 0 and head.stdout.strip() != commit:
        _say(
            f"warning: local HEAD {head.stdout.strip()[:12]} differs from origin/{args.branch} "
            f"{commit[:12]}; the kernel runs {commit[:12]}"
        )

    nonce = uuid.uuid4().hex
    files = build_kernel_files(args.branch, commit, args.marker, user, args.timeout_min, nonce)
    kernel_id = json.loads(files["kernel-metadata.json"])["id"]
    if args.dry_run:
        directory = Path(tempfile.mkdtemp(prefix="nanoserve-kaggle-"))
        for name, content in files.items():
            (directory / name).write_text(content)
        print(f"dry run: wrote {', '.join(files)} for {kernel_id} to {directory}")
        return 0
    with tempfile.TemporaryDirectory(prefix="nanoserve-kaggle-") as tmp:
        for name, content in files.items():
            (Path(tmp) / name).write_text(content)
        push = run(
            [
                cli,
                "kernels",
                "push",
                "-p",
                tmp,
                "--accelerator",
                "NvidiaTeslaT4",
                "-t",
                str(args.timeout_min * 60),
            ],
            300,
        )
    if push.returncode != 0:
        _say(f"push of {kernel_id} failed: {_tail(push.stderr or push.stdout)}")
        return 11
    print(f"pushed {kernel_id} at commit {commit[:12]}, nonce {nonce}", flush=True)

    outcome = _wait(cli, kernel_id, args.timeout_min)
    if outcome == "deadline":
        _say(f"gave up waiting for {kernel_id}; it may still be running on Kaggle")
        return 12
    out_dir = ARTIFACTS_DIR / slug
    fetched = _fetch_output(cli, kernel_id, out_dir)
    if outcome in ("error", "cancel"):
        _say(f"Kaggle reported {outcome} for {kernel_id}; output in {out_dir}")
        return 13
    log_path = out_dir / "run.log"
    try:
        if not fetched or not log_path.exists():
            raise RunLogError(15, f"no run.log was downloaded for {kernel_id}")
        text = log_path.read_text(errors="replace")
        code = check_run_log(text, nonce, commit)
    except RunLogError as error:
        _say(f"{error} ({kernel_id}, {out_dir})")
        return error.code
    print("\n".join(text.splitlines()[-40:]))
    for name, value in measure_properties(out_dir / "junit.xml"):
        print(f"{name}: {value}")
    print(f"kernel {kernel_id} finished with exit code {code}; log in {log_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
