"""The Modal application that runs nanoserve and then a pinned stock vLLM on one A100-40GB (S11, #14).

One image holds two Python environments (D2): ``/opt/nanoserve-venv`` (torch 2.15.0 from the cu132
index, Triton) and ``/opt/vllm-venv`` (``vllm==0.36.0`` with the torch 2.14.0 it pins). One GPU
function runs the sequence of ``bench.modal_helpers.orchestrate``: GPU check, nanoserve sweeps,
stop and free the GPU, vLLM sweeps, every point committed to the results Volume. The repository
is cloned at the given commit at run time; the image carries only the dependency layers, keyed by
``pyproject.toml`` and ``uv.lock`` (D10).

RUNBOOK (for the controller; every paid step is announced to Sourav and waits for a go-ahead, and
every entrypoint refuses to start without ``--approved-usd`` at least the estimate it prints):

    # 0. read-only; this must print localforindia-10 (the entrypoints refuse any other profile)
    modal profile current

    # 1. assets and the image build (CPU): the model snapshot and the pinned ShareGPT file
    modal run bench/modal_app.py::fetch --commit <40-hex sha> --approved-usd <X>

    # 2. visit A, the preflight (A100): GPU, driver, both torch builds, CUDA tests, vLLM ready line
    modal run bench/modal_app.py::preflight --commit <40-hex sha> --approved-usd <X>

    # 3. visit B (dry run) and visit C (the reported run): both engines on the same A100
    modal run bench/modal_app.py::main --commit <40-hex sha> --plan dry --approved-usd <X>
    modal run bench/modal_app.py::main --commit <40-hex sha> --plan reported --approved-usd <X>

    # after a failed run, everything the container committed is still on the results Volume
    modal volume ls nanoserve-bench-results /
    modal volume get nanoserve-bench-results /<label> artifacts/modal/results/<label>

    # after EVERY visit, successful or not, nothing may be left running: both must list nothing
    modal app list
    modal container list

``<X>`` is the approved total for that run in USD; the entrypoint refuses a value below its own
estimate (GPU + CPU + memory + a startup and teardown allowance, derived from
``bench.modal_helpers.RATES``) and a run that would take spent plus reserved past the $5 cap. Run
every command from the repository root, with the expected profile active and no
``MODAL_TOKEN_ID`` or ``MODAL_TOKEN_SECRET`` in the environment (they override the profile; the
module refuses to import when they are set). Never use ``modal run --detach``: it keeps the last
function alive after Ctrl-C. The entrypoints download the results to
``artifacts/modal/results/<label>`` (never ``bench/results/``); the run label is printed at the
start and is the name of the directory on the Volume.

``modal run`` builds the image before an entrypoint's body runs, so the first ``modal run`` of ANY
entrypoint builds it (CPU time, about the allowance ``fetch`` reserves); ``fetch`` goes first so
that the build is reserved, and the refusals that happen in the body (approval, cap) come after the
build. The profile and token checks run at import, before anything is built.

Re-runs. Modal re-submits an input after an internal failure (a lost input, a preempted worker),
and ``retries=0`` does not stop that. Every paid function therefore starts by reloading the results
Volume and refusing to run when ``/<label>/started.json`` is already there: the second attempt
writes ``started-attempt-2.json`` (then ``-3`` ...) and raises, which costs one container start. A
``started-attempt-*.json`` file on the Volume means the visit was re-run: say so to Sourav, read
``modal container list``, and count the extra container starts. The ledger settles with the larger
of the container's own wall time and the local time since launch.

Every paid function also needs ``approved_usd`` and ``launch_token`` (the entrypoints compute them)
and refuses inside the container without them: ``modal run bench/modal_app.py::run_both_reported``
directly is refused. The ledger is ``~/.nanoserve/modal-ledger.json`` (private, outside every
checkout); ``NANOSERVE_MODAL_LEDGER`` is honoured only together with ``NANOSERVE_MODAL_TESTING=1``.

What is not verified without calling Modal: the spelling ``gpu="A100-40GB"`` (the client checks the
type string on the server), the billing of an image build, the layout of ``Volume.listdir`` paths,
that the image commands build, and every step after the GPU container starts. Visit A is the
first real check of all of them.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import modal

from bench import modal_helpers as mh
from bench import pins

# --- names, paths, pins -------------------------------------------------------------------------

APP_NAME = "nanoserve-bench"
RESULTS_VOLUME_NAME = "nanoserve-bench-results"  # D9
ASSETS_VOLUME_NAME = "nanoserve-bench-assets"
# The profile of the S11 runs (Sourav, 2026-12-30; the design's sanitdhar is superseded).
EXPECTED_PROFILE = "localforindia-10"
GPU = "A100-40GB"  # modal.App.function(gpu=...); the preflight checks what nvidia-smi says
PYTHON_VERSION = "3.12"

REPO_ROOT = Path(__file__).resolve().parents[1]
# Tests (and only tests) point the ledger elsewhere: the override counts only with the test flag.
LEDGER_ENV = "NANOSERVE_MODAL_LEDGER"
TESTING_ENV = "NANOSERVE_MODAL_TESTING"
# An explicit, named override of the profile check at import (must equal the active profile).
PROFILE_OK_ENV = "NANOSERVE_MODAL_PROFILE_OK"
# These override the credentials of the profile without changing its name (modal/config.py reads
# the environment first), so the profile check would prove nothing.
TOKEN_ENV_VARS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
# A local results directory may never be bench/results (partials must not land there).
FORBIDDEN_OUT_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_OUT_ROOT = REPO_ROOT / "artifacts" / "modal" / "results"

RESULTS_MOUNT = "/results"
ASSETS_MOUNT = "/assets"
NANOSERVE_VENV = "/opt/nanoserve-venv"
VLLM_VENV = "/opt/vllm-venv"
BUILD_DIR = "/opt/build"  # pyproject.toml and uv.lock as the image was built from them
WORK_DIR = "/work"  # the clone (outside the results Volume)

MODEL_ID = "Qwen/Qwen3-0.6B"  # ungated: nothing here needs a Hub credential
MODEL_DIR_NAME = MODEL_ID.replace("/", "__")  # nanoserve.model.loader's local directory name
# bench.workloads.sharegpt.SHAREGPT_FILE (a test keeps them equal): that module imports
# huggingface_hub, which the Modal image's own Python does not have.
SHAREGPT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"

TORCH_CUDA_TAG = "cu132"
# The recipe of scripts/kaggle_run.py: uv prefers --extra-index-url over --index-url, and torch
# 2.15.0 for cp312 exists only on the cu132 index (S10 facts).
TORCH_CUDA_INDEX_URL = f"https://download.pytorch.org/whl/{TORCH_CUDA_TAG}"

# The checks of the image build. Each is ONE line of Python (statements joined by ``;``): the check
# is written into a ``RUN`` line of the Dockerfile that Modal generates, where a newline ends the
# instruction (the first ``fetch`` failed the build with "could not parse Dockerfile" because of a
# multi-line check). No GPU on the builder, so nothing here initializes CUDA: the arch list is what
# the wheel was compiled for; the vLLM venv is checked through package metadata (importing vllm on
# a machine without a GPU may fail for reasons that say nothing about the build).
NANOSERVE_BUILD_CHECK = (
    "import torch; "
    'assert torch.version.cuda is not None, "torch is not a CUDA build"; '
    'assert "sm_80" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list(); '
    f'assert torch.__version__ == "{pins.NANOSERVE_TORCH}+{TORCH_CUDA_TAG}", torch.__version__'
)
VLLM_BUILD_CHECK = (
    "import importlib.metadata as m; "
    f'assert m.version("vllm") == "{pins.VLLM_VERSION}", m.version("vllm"); '
    f'assert m.version("torch").startswith("{pins.VLLM_TORCH}"), m.version("torch")'
)
# Run in each venv on the A100 (preflight): the same facts, with the device.
TORCH_PROBE_SNIPPET = (
    "import json, torch\n"
    "print('NANOSERVE_PROBE ' + json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
    "'available': torch.cuda.is_available(), 'arch_list': torch.cuda.get_arch_list()}))\n"
)
# Run by the nanoserve venv in the clone: start vLLM once to its ready line and stop it. The
# startup timeout is bench.run_vllm's own default; the measured ready time goes into the result.
VLLM_READY_SNIPPET = (
    "import json, sys, time\n"
    "from pathlib import Path\n"
    "from bench.run_ours import free_port\n"
    "from bench.run_vllm import serve_vllm\n"
    "model, venv_python, log, max_len, util, start_s = sys.argv[1:7]\n"
    "began = time.monotonic()\n"
    "with serve_vllm(model, free_port(), max_model_len=int(max_len),\n"
    "                gpu_memory_utilization=float(util), venv_python=venv_python,\n"
    "                log_path=Path(log), startup_timeout=float(start_s)) as server:\n"
    "    print('NANOSERVE_PROBE ' + json.dumps({'ready_s': time.monotonic() - began,\n"
    "                                           'stamp': server.stamp}))\n"
)
# Run by the nanoserve venv in the clone: the pinned ShareGPT file, verified, into argv[1].
FETCH_SHAREGPT_SNIPPET = (
    "import sys\n"
    "from huggingface_hub import hf_hub_download\n"
    "from bench.workloads import sharegpt as s\n"
    "path = hf_hub_download(repo_id=s.SHAREGPT_REPO, filename=s.SHAREGPT_FILE,\n"
    "                       revision=s.SHAREGPT_REVISION, repo_type='dataset', local_dir=sys.argv[1])\n"
    "s.verify_sha256(path, s.SHAREGPT_SHA256)\n"
    "print(path)\n"
)

# Chosen bounds, not measurements. The fetch is at most 15 minutes, plus an allowance for the first
# image build (torch and vLLM wheels), priced as CPU time.
FETCH_MAX_MINUTES = 15.0
IMAGE_BUILD_MINUTES = 20.0
FETCH_CPU = 2
FETCH_MEMORY_MIB = 16384  # the plan: memory 16 GiB
# Minutes billed around a function that the function's own clock does not see: container start and
# image pull, teardown, the scaledown window. An allowance, not a measurement: the first visit
# shows what `modal billing` says, and this is then corrected.
OVERHEAD_MINUTES = 2.0
# Bounds on how long a container may take to start (default: the whole timeout) and how long it
# lingers after the function returns (the client's minimum, 2 s; its default is 60 s).
STARTUP_TIMEOUT_S = 300
SCALEDOWN_WINDOW_S = 2
# Every command of the preflight has a bound (seconds); their sum is what the function timeout has
# to cover (D6 had 10 minutes for visit A, which the bounds below do not fit). All are chosen, not
# measured. The checkout is the five commands of ``clone_checkout`` and ``install_checkout``.
CHECKOUT_BOUNDS_S = {"clone": 90, "checkout": 30, "rev-parse": 15, "install": 240, "status": 15}
PREFLIGHT_BOUNDS_S = {
    "gpu": 30,
    "nvidia-smi": 30,
    "checkout": sum(CHECKOUT_BOUNDS_S.values()),
    "torch": 2 * 60,  # the probe in each venv
    "vllm-version": 30,
    "pytest": 2 * 240,
    "vllm-ready": 330,  # of which vLLM's own start is bounded by VLLM_READY_START_S
    "gpu-freed": int(mh.FREE_TIMEOUT_S) + 15,
}
PREFLIGHT_MAX_MINUTES = 25.0  # at least the sum above
VLLM_READY_START_S = 300  # the preflight's bound; the reported run keeps bench.run_vllm's own 900 s
PYTEST_TIMEOUT_S = 240.0
PROBE_TIMEOUT_S = 60.0
SMI_QUERY_TIMEOUT_S = 15.0
# How long the runner waits for the nanoserve server's /health before it gives up (its own startup
# bound is 300 s in bench.run_ours), and between two polls.
HEALTH_WAIT_S = 360.0
HEALTH_POLL_S = 0.5
# Seconds between SIGTERM and SIGKILL for a sweep process: bench.run_ours waits up to its own
# KILL_GRACE_S (30) for the server it started, so this must be longer (a chosen value).
RUNNER_KILL_GRACE_S = 60.0
SERVER_NEEDLE = "nanoserve.server.api"
# The parts of a label (kind, 10 hex of the commit, UTC stamp): the name of a Volume directory.
LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,80}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
REPO_URL_RE = re.compile(r"https://[A-Za-z0-9][A-Za-z0-9.-]*(/[A-Za-z0-9._~-]+){2,}\.git")

Kind = Literal["fetch", "preflight", "dry", "reported"]
PROBE_MARKER = "NANOSERVE_PROBE"


class RefusedError(RuntimeError):
    """The launch was refused before anything was reserved or started."""


def active_profile() -> str:
    """The active profile, as ``modal profile current`` prints it (``modal.config._profile``)."""
    profile = getattr(modal.config, "_profile", None)
    if not isinstance(profile, str):
        raise RefusedError("cannot read the active Modal profile")
    return profile


def refuse_token_environment(environ: Mapping[str, str]) -> None:
    for name in TOKEN_ENV_VARS:
        if environ.get(name):
            raise RefusedError(
                f"{name} is set in the environment: it overrides the Modal profile's credentials, "
                "so the profile check would prove nothing. Unset it."
            )


def enforce_expected_profile(active: str, profile_ok: str) -> None:
    """Refuse any profile but ``EXPECTED_PROFILE``, unless ``profile_ok`` is given and equals the
    active profile (an explicit, named override)."""
    if active != EXPECTED_PROFILE and (not profile_ok or profile_ok != active):
        raise RefusedError(
            f"the active Modal profile is {active!r}, not {EXPECTED_PROFILE!r}; switch profile, "
            "or pass --profile-ok with exactly the active profile's name on purpose"
        )
    if profile_ok and profile_ok != active:
        raise RefusedError(
            f"--profile-ok names {profile_ok!r} but the active profile is {active!r}"
        )


# ``modal run`` builds the image BEFORE the entrypoint's body runs, so a body-level check would
# come after a build in the wrong workspace. Locally (not in a container, which has no profile) the
# profile and the credentials are checked here, at import, before any app or image object exists.
if modal.is_local():
    refuse_token_environment(os.environ)
    enforce_expected_profile(active_profile(), os.environ.get(PROFILE_OK_ENV, ""))


# --- the jobs: resources, estimate, timeout (D8, T6f) ---------------------------------------------


@dataclass(frozen=True)
class Job:
    """What one Modal run asks for. ``estimate_usd`` is what the entrypoint reserves."""

    kind: Kind
    gpu: bool
    cpu: int
    memory_mib: int
    max_minutes: float
    build_minutes: float = 0.0  # an allowance for an image build, priced as CPU time
    what: str = ""

    @property
    def memory_gib(self) -> float:
        return self.memory_mib / 1024

    @property
    def hourly_usd(self) -> float:
        return mh.hourly_usd(gpu=self.gpu, cpu_cores=self.cpu, memory_gib=self.memory_gib)

    @property
    def build_usd(self) -> float:
        return mh.estimate_cost(
            self.build_minutes, gpu=False, cpu_cores=self.cpu, memory_gib=self.memory_gib
        )

    @property
    def overhead_usd(self) -> float:
        """The startup and teardown allowance, priced at this job's rate."""
        return self.cost_usd(OVERHEAD_MINUTES * 60)

    @property
    def estimate_usd(self) -> float:
        """What the entrypoint reserves: the function's time, the allowance around it, and for the
        fetch the image build."""
        return self.cost_usd(self.max_minutes * 60) + self.overhead_usd + self.build_usd

    def cost_usd(self, wall_seconds: float) -> float:
        """The cost of ``wall_seconds`` of this job's container (no build allowance)."""
        return mh.estimate_cost(
            wall_seconds / 60, gpu=self.gpu, cpu_cores=self.cpu, memory_gib=self.memory_gib
        )

    def timeout_s(self, remaining_usd: float) -> int:
        """The function timeout: the job's own time, or what the remaining budget buys at its
        hourly rate once the allowance is paid, whichever is shorter (``CapError`` when nothing
        is left)."""
        affordable = mh.timeout_seconds(remaining_usd - self.overhead_usd, self.hourly_usd)
        return min(int(self.max_minutes * 60), affordable)


def _plan_job(kind: Literal["dry", "reported"]) -> Job:
    plan = mh.sweep_plan(kind)
    what = f"both engines, both workloads, the {kind} plan, on one A100-40GB"
    return Job(kind, True, plan.cpu, plan.memory_mib, plan.max_minutes, what=what)


JOBS: dict[str, Job] = {
    "fetch": Job(
        "fetch", False, FETCH_CPU, FETCH_MEMORY_MIB, FETCH_MAX_MINUTES, IMAGE_BUILD_MINUTES,
        "the model snapshot and the pinned ShareGPT file onto the assets Volume, and the image build",
    ),
    "preflight": Job(
        "preflight", True, mh.MODAL_CPU, mh.MODAL_MEMORY_MIB, PREFLIGHT_MAX_MINUTES,
        what="visit A: GPU, driver, both torch builds, CUDA tests, the vLLM ready line, on one A100-40GB",
    ),
    "dry": _plan_job("dry"),
    "reported": _plan_job("reported"),
}  # fmt: skip


def ledger_path() -> Path:
    """``~/.nanoserve/modal-ledger.json``: one ledger per user, outside every checkout and worktree
    (a fresh clone must not forget the spend). The directory is private (0700), the file 0600.
    ``NANOSERVE_MODAL_LEDGER`` moves it only when ``NANOSERVE_MODAL_TESTING=1`` is set too."""
    override = os.environ.get(LEDGER_ENV)
    if override and os.environ.get(TESTING_ENV) == "1":
        return Path(override)
    directory = Path.home() / ".nanoserve"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    return directory / "modal-ledger.json"


def remaining_budget_usd(cap: float = mh.DEFAULT_CAP_USD) -> float:
    """The cap less what the local ledger holds. In a Modal container there is no ledger file
    (the container never sees one), which reads as an empty ledger: the value is only used when
    the functions are declared, and a container uses the declaration it was created with."""
    return mh.Ledger(ledger_path()).remaining(cap)


# --- the image (D2, D10, T6e) ---------------------------------------------------------------------


def image_commands() -> list[str]:
    """The build steps after the lock and the project file are copied in: two venvs, no repository
    (the clone and ``uv pip install --no-deps -e .`` happen at run time)."""
    nano_py = f"{NANOSERVE_VENV}/bin/python"
    vllm_py = f"{VLLM_VENV}/bin/python"
    return [
        f"uv venv --python {PYTHON_VERSION} {NANOSERVE_VENV}",
        # Every dependency at the lock's version except torch (the lock's torch is the +cpu wheel).
        (
            f"cd {BUILD_DIR} && uv export --frozen --extra dev --extra triton --no-hashes "
            f'--no-emit-project | grep -v "^torch==" > {BUILD_DIR}/requirements.txt'
        ),
        f"test -s {BUILD_DIR}/requirements.txt",
        f"uv pip install --python {nano_py} -r {BUILD_DIR}/requirements.txt",
        (
            f"uv pip install --python {nano_py} --extra-index-url {TORCH_CUDA_INDEX_URL} "
            f"torch=={pins.NANOSERVE_TORCH}"
        ),
        f"{nano_py} -c {shlex.quote(NANOSERVE_BUILD_CHECK)}",
        f"uv venv --python {PYTHON_VERSION} {VLLM_VENV}",
        f"uv pip install --python {vllm_py} vllm=={pins.VLLM_VERSION}",
        f"{vllm_py} -c {shlex.quote(VLLM_BUILD_CHECK)}",
    ]


def build_image(repo_root: Path) -> Any:
    """The one image of every function. The lock and ``pyproject.toml`` are copied INTO a layer
    (``copy=True``), so the layers below are keyed by their content; the local Python source of
    ``bench`` is added last, at container start (``copy=False``), which Modal requires to come
    after every build step."""
    return (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        .apt_install("build-essential", "git")  # Triton compiles a launcher at first use
        .pip_install(f"uv=={pins.UV_IMAGE_TAG}")
        .env({"UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1"})
        .add_local_file(repo_root / "pyproject.toml", f"{BUILD_DIR}/pyproject.toml", copy=True)
        .add_local_file(repo_root / "uv.lock", f"{BUILD_DIR}/uv.lock", copy=True)
        .run_commands(*image_commands())
        .add_local_python_source("bench")
    )


app = modal.App(APP_NAME)
image = build_image(REPO_ROOT)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
assets_volume = modal.Volume.from_name(ASSETS_VOLUME_NAME, create_if_missing=True)


def function_options(job: Job, remaining_usd: float) -> dict[str, Any]:
    """The arguments of ``@app.function`` for ``job``: one container, no retries (a retry would
    spend the same money again), a timeout that cannot spend more than the budget has left."""
    options: dict[str, Any] = {
        "image": image,
        "retries": 0,  # does not stop Modal's own re-runs: see ``begin_attempt``
        "max_containers": 1,
        "timeout": job.timeout_s(remaining_usd),
        "startup_timeout": STARTUP_TIMEOUT_S,
        "scaledown_window": SCALEDOWN_WINDOW_S,
        "cpu": job.cpu,
        "memory": job.memory_mib,
    }
    if job.gpu:
        options["gpu"] = GPU
        options["volumes"] = {
            RESULTS_MOUNT: results_volume,
            ASSETS_MOUNT: assets_volume.read_only(),
        }
    else:
        options["volumes"] = {RESULTS_MOUNT: results_volume, ASSETS_MOUNT: assets_volume}
    return options


# --- the container side: paths, host, commands -----------------------------------------------------


@dataclass
class Completed:
    """``output`` is stdout and stderr together (what the log keeps); ``stdout`` alone is what the
    parsers read, because a warning on stderr must not turn a healthy probe into a failure."""

    returncode: int
    output: str
    stdout: str = ""


def run_command(
    argv: Sequence[Any],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    log: Path | None = None,
    timeout: float | None = None,
) -> Completed:
    """Run a command (an argv list, never a shell string); the output is appended to ``log``."""
    command = [str(part) for part in argv]
    try:
        done = subprocess.run(
            command,
            cwd=cwd,
            env=None if env is None else dict(env),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result = Completed(
            done.returncode, (done.stdout or "") + (done.stderr or ""), done.stdout or ""
        )
    except subprocess.TimeoutExpired:
        result = Completed(124, f"timed out after {timeout} s")
    except OSError as error:
        result = Completed(127, f"cannot run {command[0]}: {error}")
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"$ {shlex.join(command)}\n{result.output}\n[exit {result.returncode}]\n")
    return result


@dataclass(frozen=True)
class Paths:
    """Where things are inside the container; tests point all of them under a temporary directory."""

    results: Path = Path(RESULTS_MOUNT)
    assets: Path = Path(ASSETS_MOUNT)
    work: Path = Path(WORK_DIR)
    build: Path = Path(BUILD_DIR)
    nanoserve_venv: Path = Path(NANOSERVE_VENV)
    vllm_venv: Path = Path(VLLM_VENV)

    @property
    def clone(self) -> Path:
        return self.work / "nanoserve"

    @property
    def nanoserve_python(self) -> Path:
        return self.nanoserve_venv / "bin" / "python"

    @property
    def vllm_python(self) -> Path:
        return self.vllm_venv / "bin" / "python"

    @property
    def vllm_cli(self) -> Path:
        return self.vllm_venv / "bin" / "vllm"

    @property
    def model(self) -> Path:
        return self.assets / "models" / MODEL_DIR_NAME

    @property
    def sharegpt(self) -> Path:
        return self.assets / "sharegpt" / SHAREGPT_FILE

    def run_dir(self, label: str) -> Path:
        return self.results / label


@dataclass
class Host:
    """What the container-side code touches: paths, commands, processes, the clock and the Volumes.
    The defaults are the real ones; tests replace them with fakes that write an event log."""

    paths: Paths = field(default_factory=Paths)
    run: Callable[..., Completed] = run_command
    popen: Callable[..., Any] = subprocess.Popen
    persist: Callable[[], None] = lambda: results_volume.commit()
    persist_assets: Callable[[], None] = lambda: assets_volume.commit()
    reload: Callable[[], None] = lambda: results_volume.reload()
    health: Callable[[int], dict | None] = lambda port: fetch_health(port)
    free_port: Callable[[], int] = lambda: free_local_port()
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    killpg: Callable[[int, int], None] = os.killpg
    kill_grace_s: float = RUNNER_KILL_GRACE_S
    proc_root: Path = Path("/proc")
    say: Callable[[str], None] = lambda line: print(line, flush=True)


def fetch_health(port: int) -> dict | None:
    """GET ``/health`` of the server on ``port``: its JSON (an object, else ``{}``), or None while it
    does not answer 200."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as answer:
            if answer.status != 200:
                return None
            data = json.loads(answer.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else {}


def free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_probe(stdout: str) -> dict | None:
    """The JSON object after the LAST ``NANOSERVE_PROBE`` line of ``stdout``, or None. Only stdout
    is read, and only marked lines: other prints and warnings are ignored."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(PROBE_MARKER + " "):
            try:
                data = json.loads(line[len(PROBE_MARKER) + 1 :])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


def write_json(path: Path, data: Any) -> None:
    """Write ``data`` as JSON by a rename, so a commit never captures half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", "utf-8")
    os.replace(temporary, path)


def describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def nanoserve_environment(base: Mapping[str, str], *, for_tests: bool = False) -> dict[str, str]:
    """The environment of nanoserve on the A100 (D3, T6d): CUDA, the Triton backend, the matched
    memory fraction, no network for the Hub. ``NANOSERVE_GIT_COMMIT`` is removed: set, it makes
    ``git_state()`` return ``git_dirty: None``; the clone's ``.git`` gives the commit and status."""
    env = {k: v for k, v in base.items() if k != "NANOSERVE_GIT_COMMIT"}
    env.update(
        {
            "NANOSERVE_DEVICE": "cuda",
            "NANOSERVE_ATTENTION_BACKEND": "triton",
            "TRITON_DEFAULT_FP_FUSION": "1",
            "NANOSERVE_GPU_MEMORY_UTILIZATION": str(pins.GPU_MEMORY_UTILIZATION),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    if for_tests:
        env["NANOSERVE_REQUIRE_CUDA"] = "1"  # a skip is a failure
    return env


def vllm_environment(base: Mapping[str, str]) -> dict[str, str]:
    """The environment of the vLLM sweep: stock. Nothing of nanoserve's or Triton's settings."""
    env = {
        k: v
        for k, v in base.items()
        if not k.startswith("NANOSERVE_") and k != "TRITON_DEFAULT_FP_FUSION"
    }
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    return env


def git_environment(base: Mapping[str, str]) -> dict[str, str]:
    return {**base, "GIT_TERMINAL_PROMPT": "0"}


# --- processes ---------------------------------------------------------------------------------------


def find_processes(needle: str, proc_root: Path = Path("/proc")) -> list[int]:
    """The pids (other than this process) whose command line contains ``needle``."""
    found: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if needle in raw.replace(b"\0", b" ").decode("utf-8", "replace"):
            found.append(int(entry.name))
    return sorted(found)


def signal_group(host: Host, pid: int, sig: int) -> None:
    # ProcessLookupError: nothing is left in the group. PermissionError: a zombie leader.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        host.killpg(pid, sig)


def terminate_group(host: Host, proc: Any) -> None:
    """SIGTERM the process group, SIGKILL it after ``host.kill_grace_s``, and reap the leader."""
    signal_group(host, proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(host.kill_grace_s)
    signal_group(host, proc.pid, signal.SIGKILL)
    proc.wait()


def parse_memory_used(text: str) -> float:
    """MiB used, from ``nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits``."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        if len(lines) != 1:
            raise ValueError("not one line")
        value = float(lines[0])
        if not (math.isfinite(value) and value >= 0):
            raise ValueError("not a size")
    except ValueError:
        raise ValueError(f"cannot read the GPU memory used from {text!r}") from None
    return value


MEMORY_QUERY_ARGV = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


class SweepError(RuntimeError):
    """A sweep process exited with a failure."""


class ProcessRunner:
    """The real ``mh.Runners``: each sweep is ``python -m bench.run_ours`` or ``bench.run_vllm`` as a
    subprocess in its own session (so a signal reaches its group), its output appended to a log on
    the Volume, and ``on_point`` called for every finished point (a line starting ``rate``, which
    ``bench.run_ours.print_point`` writes after the checkpoint)."""

    def __init__(
        self,
        host: Host,
        plan: mh.SweepPlan,
        gpu: mh.GpuInfo,
        label: str,
        started: float | None = None,
    ) -> None:
        self.host, self.plan, self.gpu, self.label = host, plan, gpu, label
        self.run_dir = host.paths.run_dir(label)
        self.nanoserve_proc: Any = None
        # the container's own start, so progress.json counts the checkout too
        self.started = host.clock() if started is None else started

    # the arguments

    def argv(
        self,
        engine: mh.Engine,
        workload: mh.Workload,
        sweep_args: Sequence[str],
        port: int | None = None,
    ) -> list[str]:
        paths, run_dir = self.host.paths, self.run_dir
        argv = mh.engine_argv(
            self.plan,
            engine,
            workload,
            python=str(paths.nanoserve_python),
            model=str(paths.model),
            model_label=MODEL_ID,
            tokenizer=str(paths.model),
            hardware=self.gpu.name,
            out_dir=str(run_dir / "results"),
            checkpoint_dir=str(run_dir / "checkpoints"),
            venv_python=str(paths.vllm_python) if engine == "vllm" else None,
            env_json=str(run_dir / "env.json") if engine == "vllm" else None,
        )
        if not any(argv[i : i + len(sweep_args)] == list(sweep_args) for i in range(len(argv))):
            raise SweepError("the sweep arguments of the plan are not in the engine's command")
        argv += [
            "--dataset-path",
            str(paths.sharegpt),
            "--server-log",
            str(run_dir / "logs" / f"{engine}-{workload}-server.log"),
        ]
        if port is not None:  # the server listens where the runner will ask /health
            argv += ["--port", str(port)]
        if engine == "vllm":  # explicit, so the command names what it matches (T6c)
            argv += [
                "--max-model-len",
                str(pins.MAX_MODEL_LEN),
                "--gpu-memory-utilization",
                str(pins.GPU_MEMORY_UTILIZATION),
            ]
        return argv

    # the processes

    def _sweeps(self, engine: mh.Engine, sweeps: Sequence[mh.Sweep], on_point: mh.OnPoint) -> None:
        env = (nanoserve_environment if engine == "nanoserve" else vllm_environment)(os.environ)
        for sweep in sweeps:
            port = self.host.free_port() if engine == "nanoserve" else None
            argv = self.argv(engine, sweep.workload, sweep.args, port)
            log_path = self.run_dir / "logs" / f"{engine}-{sweep.workload}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            proc = self.host.popen(
                argv,
                cwd=str(self.host.paths.clone),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            if engine == "nanoserve":
                self.nanoserve_proc = proc
            try:
                if port is not None:
                    self.check_backend(proc, port, sweep.workload)
                with log_path.open("a", encoding="utf-8") as log:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        if line.startswith("rate "):
                            on_point({"line": line.strip()})
                code = proc.wait()
            except BaseException:
                terminate_group(self.host, proc)
                raise
            if code != 0:
                raise SweepError(f"{argv[2]} ({sweep.workload}) exited {code}; see {log_path}")

    def check_backend(self, proc: Any, port: int, workload: str) -> None:
        """Wait for the nanoserve server's ``/health`` and require ``engine.attention_backend`` to be
        ``triton`` (D3, T6d) BEFORE the sweep's points: the runner has just started the server and
        is warming up; a wrong backend would otherwise show only in a paid run's result file. The
        answer is written to the Volume and committed either way; the caller stops the group."""
        host = self.host
        deadline = host.clock() + HEALTH_WAIT_S
        while True:
            health = host.health(port)
            if health is not None:
                break
            code = proc.poll()
            if code is not None:
                raise SweepError(f"the runner exited {code} before the server's /health answered")
            if host.clock() >= deadline:
                raise SweepError(
                    f"/health on port {port} did not answer within {HEALTH_WAIT_S:g} s"
                )
            host.sleep(HEALTH_POLL_S)
        engine = health.get("engine") if isinstance(health, dict) else None
        backend = engine.get("attention_backend") if isinstance(engine, dict) else None
        write_json(
            self.run_dir / f"backend-check-{workload}.json",
            {"port": port, "attention_backend": backend, "expected": "triton"},
        )
        self.persist(f"backend-check-{workload}")
        if backend != "triton":
            raise SweepError(
                f"the nanoserve server reports attention_backend {backend!r}, expected 'triton': "
                "stopped before the sweep"
            )

    def run_nanoserve(self, sweeps: Sequence[mh.Sweep], on_point: mh.OnPoint) -> None:
        self._sweeps("nanoserve", sweeps, on_point)

    def run_vllm(self, sweeps: Sequence[mh.Sweep], on_point: mh.OnPoint) -> None:
        self._sweeps("vllm", sweeps, on_point)

    def stop_nanoserve(self) -> None:
        """Stop the runner's group, then any server it left behind (its own session)."""
        proc = self.nanoserve_proc
        if proc is not None and proc.poll() is None:
            terminate_group(self.host, proc)
        for pid in find_processes(SERVER_NEEDLE, self.host.proc_root):
            signal_group(self.host, pid, signal.SIGKILL)

    def nanoserve_alive(self) -> bool:
        proc = self.nanoserve_proc
        if proc is not None and proc.poll() is None:
            return True
        return bool(find_processes(SERVER_NEEDLE, self.host.proc_root))

    def persist(self, what: str) -> None:
        write_json(
            self.run_dir / "progress.json",
            {"last": what, "wall_seconds": max(0.0, self.host.clock() - self.started)},
        )
        self.host.persist()

    def runners(self) -> mh.Runners:
        return mh.Runners(
            run_nanoserve=self.run_nanoserve,
            stop_nanoserve=self.stop_nanoserve,
            nanoserve_alive=self.nanoserve_alive,
            run_vllm=self.run_vllm,
            persist=self.persist,
        )


# --- the container side: checkout, marker, manifest ---------------------------------------------------


class CheckoutError(RuntimeError):
    """The clone is not the commit and the lock the image was built from."""


def check_inputs(commit: str, repo_url: str, label: str) -> None:
    if not LABEL_RE.fullmatch(label or ""):
        raise ValueError(f"label {label!r} is not a plain run label")
    if not COMMIT_RE.fullmatch(commit or ""):
        raise ValueError("commit is not a full lowercase sha")
    if not REPO_URL_RE.fullmatch(repo_url or ""):  # never echoed: a URL may carry a credential
        raise ValueError("repo_url is not a plain https clone URL ending in .git")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AttemptError(RuntimeError):
    """A paid function started again for a label that already has a marker: Modal re-ran it."""


def begin_attempt(
    host: Host, label: str, job: Job, commit: str, approved_usd: float | None = None
) -> Path:
    """The FIRST thing every paid function does (C1).

    ``retries=0`` does not stop Modal from re-submitting an input after an internal failure (a lost
    input, a preempted worker): each re-run is a new container with a fresh timeout, so one
    preemption of a 45-minute run could mean another 45 minutes. So: reload the results Volume, and
    if ``/<label>/started.json`` is already there, record ``started-attempt-<n>.json``, commit it
    and raise ``AttemptError`` at once (a re-run then costs one container start); otherwise write
    ``started.json`` (``gpu_started`` false) and commit it. A container that starts and finds the
    marker is the evidence that the visit was re-run.
    """
    run_dir = host.paths.run_dir(label)
    host.reload()
    marker = run_dir / "started.json"
    if marker.exists():
        number = len(list(run_dir.glob("started-attempt-*.json"))) + 2
        write_json(
            run_dir / f"started-attempt-{number}.json",
            {"label": label, "kind": job.kind, "attempt": number, "refused": True},
        )
        host.persist()
        raise AttemptError(
            f"attempt {number} of {label} refused: the Volume already holds its started.json, so "
            "Modal re-ran this input; the first attempt's files are on the Volume"
        )
    write_json(
        marker,
        {
            "label": label,
            "kind": job.kind,
            "commit": commit,
            "attempt": 1,
            "approved_usd": approved_usd,
            "gpu_started": False,  # a container started; true once a GPU answered
            "container_started": True,
            "cpu": job.cpu,
            "memory_mib": job.memory_mib,
        },
    )
    host.persist()
    return run_dir


def mark_gpu_started(host: Host, label: str) -> None:
    """``started.json`` again with ``gpu_started`` true, committed: a GPU answered the probe."""
    marker = host.paths.run_dir(label) / "started.json"
    data = json.loads(marker.read_text(encoding="utf-8"))
    data["gpu_started"] = True
    write_json(marker, data)
    host.persist()


def clone_checkout(host: Host, commit: str, repo_url: str) -> Path:
    """Clone ``repo_url`` at ``commit``; the lock must equal the one the image was built from."""
    paths = host.paths
    env = git_environment(os.environ)
    clone = paths.clone
    for argv in (
        ["git", "clone", "--quiet", "--", repo_url, str(clone)],
        ["git", "-C", str(clone), "checkout", "--quiet", commit],
    ):
        bound = CHECKOUT_BOUNDS_S["clone" if argv[1] == "clone" else "checkout"]
        done = host.run(argv, env=env, timeout=bound)
        if done.returncode != 0:
            raise CheckoutError(
                f"{argv[1] if argv[1] != '-C' else argv[3]} failed: {done.output[-300:]}"
            )
    head = host.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        env=env,
        timeout=CHECKOUT_BOUNDS_S["rev-parse"],
    ).stdout.strip()
    if head != commit:
        raise CheckoutError(f"the clone is at commit {head!r}, not {commit}")
    image_lock, clone_lock = sha256_file(paths.build / "uv.lock"), sha256_file(clone / "uv.lock")
    if image_lock != clone_lock:
        raise CheckoutError("uv.lock of the clone differs from the image's: rebuild the image")
    return clone


def install_checkout(host: Host, clone: Path) -> None:
    paths = host.paths
    done = host.run(
        [
            "uv", "pip", "install", "--python", str(paths.nanoserve_python),
            "--no-sources", "--no-deps", "-e", ".",
        ],
        cwd=clone,
        timeout=CHECKOUT_BOUNDS_S["install"],
    )  # fmt: skip
    if done.returncode != 0:
        raise CheckoutError(f"the editable install failed: {done.output[-300:]}")
    status = host.run(
        ["git", "-C", str(clone), "status", "--porcelain", "--untracked-files=no"],
        env=git_environment(os.environ),
        timeout=CHECKOUT_BOUNDS_S["status"],
    )
    if status.stdout.strip():
        raise CheckoutError("the clone is not clean (tracked files changed by the install)")


def prepare_checkout(host: Host, commit: str, repo_url: str) -> Path:
    clone = clone_checkout(host, commit, repo_url)
    install_checkout(host, clone)
    return clone


def write_manifest(host: Host, label: str) -> int:
    """``manifest.json``: every file of the run directory with its size and sha256, so the local
    download can be checked. Returns the number of files."""
    run_dir = host.paths.run_dir(label)
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir).as_posix()
        if path.is_file() and relative not in ("manifest.json",) and not relative.endswith(".tmp"):
            files[relative] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(run_dir / "manifest.json", {"files": files})
    return len(files)


def stage_dicts(stages: Sequence[mh.Stage]) -> list[dict[str, Any]]:
    return [
        {"label": s.label, "wall_seconds": s.wall_seconds, "estimated_usd": s.estimated_usd}
        for s in stages
    ]


# --- run_both ------------------------------------------------------------------------------------------


def gpu_dict(gpu: mh.GpuInfo | None) -> dict[str, Any] | None:
    return (
        None
        if gpu is None
        else {"name": gpu.name, "memory_mib": gpu.memory_mib, "driver": gpu.driver}
    )


def run_both_body(
    kind: Literal["dry", "reported"],
    commit: str,
    repo_url: str,
    label: str,
    spent_usd: float,
    host: Host | None = None,
    *,
    approved_usd: float | None = None,
) -> dict[str, Any]:
    """Visit B or C, inside the GPU container: attempt guard, GPU check, checkout, orchestration.

    Returns a JSON-able result and does not raise for anything that went wrong after the marker
    (``errors`` says what; the wall time and cost are measured either way, which the local side
    settles its reservation with). A wrong GPU, a checkout that is not the commit, a spent budget
    all stop the run before the first sweep.
    """
    host = host or Host()
    job, plan = JOBS[kind], mh.sweep_plan(kind)
    started = host.clock()
    errors: list[str] = []
    stages: list[mh.Stage] = []
    outcome: mh.RunOutcome | None = None
    gpu: mh.GpuInfo | None = None
    if not LABEL_RE.fullmatch(label or ""):
        raise ValueError(f"label {label!r} is not a plain run label")
    run_dir = begin_attempt(host, label, job, commit, approved_usd)  # raises on a re-run
    try:
        check_inputs(commit, repo_url, label)
        mh.assert_within_cap(spent_usd, job.estimate_usd)
        gpu_text = host.run(mh.GPU_QUERY_ARGV, timeout=PREFLIGHT_BOUNDS_S["gpu"]).stdout
        gpu = mh.parse_gpu_report(gpu_text)
        mark_gpu_started(host, label)
        mh.require_a100_40gb(gpu)  # before the clone: a wrong GPU stops here
        for name in ("logs", "results", "checkpoints"):
            (run_dir / name).mkdir(parents=True, exist_ok=True)
        prepare_checkout(host, commit, repo_url)
        write_json(
            run_dir / "env.json",
            {
                "gpu_name": gpu.name,
                "gpu_memory_mib": gpu.memory_mib,
                "driver": gpu.driver,
                "cpu": plan.cpu,
                "memory_mib": plan.memory_mib,
                "modal_gpu_request": GPU,
            },
        )
        runner = ProcessRunner(host, plan, gpu, label, started)
        outcome = mh.orchestrate(
            plan,
            runner.runners(),
            gpu_probe=lambda: host.run(mh.GPU_QUERY_ARGV, timeout=PREFLIGHT_BOUNDS_S["gpu"]).stdout,
            mem_probe=lambda: parse_memory_used(
                host.run(MEMORY_QUERY_ARGV, timeout=SMI_QUERY_TIMEOUT_S).stdout
            ),
            spent_usd=spent_usd,
            on_stage=stages.append,
            clock=host.clock,
            sleep=host.sleep,
        )
        errors += outcome.errors
    except Exception as caught:  # noqa: BLE001 - recorded; the result still goes back
        errors.append(describe(caught))
    wall = max(0.0, host.clock() - started)
    result: dict[str, Any] = {
        "label": label,
        "kind": kind,
        "ok": outcome is not None and outcome.ok and not errors,
        "errors": errors,
        "gpu": gpu_dict(gpu),
        "engines": {
            name: {"ok": e.ok, "error": e.error, "wall_seconds": e.wall_seconds}
            for name, e in (outcome.engines if outcome else {}).items()
        },
        "stages": stage_dicts(outcome.stages if outcome else stages),
        "wall_seconds": wall,
        "estimated_usd": job.cost_usd(wall),
    }
    if gpu is not None:  # the final GPU reading is a record, not a gate
        with contextlib.suppress(Exception):
            result["final_gpu_memory_mib"] = parse_memory_used(
                host.run(MEMORY_QUERY_ARGV, timeout=SMI_QUERY_TIMEOUT_S).stdout
            )
    write_json(run_dir / "outcome.json", result)
    result["manifest_files"] = write_manifest(host, label)
    host.persist()
    return result


# --- the preflight -------------------------------------------------------------------------------------


def parse_junit_measures(path: Path) -> dict[str, str]:
    """Every ``measure_*`` property of a JUnit file (the bfloat16 maxima of D7)."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return {}
    return {
        prop.get("name", ""): prop.get("value", "")
        for prop in root.iter("property")
        if prop.get("name", "").startswith("measure_")
    }


def check_torch_report(report: Mapping[str, Any], *, expect_torch: str) -> str | None:
    """None when the venv's torch is the expected CUDA build that sees the GPU with an sm_80 kernel
    set; else why not."""
    if not str(report.get("torch", "")).startswith(expect_torch):
        return f"torch is {report.get('torch')!r}, expected {expect_torch}"
    if report.get("cuda") is None:
        return "torch is not a CUDA build"
    if not report.get("available"):
        return "torch.cuda.is_available() is false (the driver rejects the wheel's CUDA?)"
    if "sm_80" not in (report.get("arch_list") or []):
        return f"sm_80 is not in the arch list {report.get('arch_list')!r}"
    return None


class Preflight:
    """The checks of visit A, in order; the first failure stops the session (D6(c))."""

    def __init__(self, host: Host, label: str, commit: str, repo_url: str) -> None:
        self.host, self.label, self.commit, self.repo_url = host, label, commit, repo_url
        self.run_dir = host.paths.run_dir(label)
        self.checks: list[dict[str, Any]] = []
        self.measures: dict[str, str] = {}
        self.extra: dict[str, Any] = {}
        self.gpu: mh.GpuInfo | None = None

    def record(self, name: str, problem: str | None, **detail: Any) -> bool:
        """Note a check, and COMMIT the notes: a visit killed later (the platform's timeout, a
        crash) still leaves what it found on the Volume."""
        self.checks.append({"name": name, "ok": problem is None, "problem": problem, **detail})
        self.host.say(f"preflight {name}: {'ok' if problem is None else 'FAILED ' + problem}")
        write_json(
            self.run_dir / "preflight-partial.json",
            {"checks": self.checks, "measures": self.measures, **self.extra},
        )
        self.host.persist()
        return problem is None

    def _torch(self, name: str, python: Path, expect: str) -> bool:
        done = self.host.run(
            [str(python), "-c", TORCH_PROBE_SNIPPET],
            cwd=self.host.paths.clone,
            timeout=PROBE_TIMEOUT_S,
        )
        report = parse_probe(done.stdout)
        if report is None:
            return self.record(
                name, f"the probe printed no {PROBE_MARKER} line: {done.output[-200:]!r}"
            )
        return self.record(name, check_torch_report(report, expect_torch=expect), report=report)

    def _pytest(self, name: str, marker: str, *extra: str) -> bool:
        host, paths = self.host, self.host.paths
        junit = self.run_dir / f"junit-{name}.xml"
        done = host.run(
            [
                str(paths.nanoserve_python), "-m", "pytest", "-m", marker, *extra, "-rs",
                f"--junitxml={junit}", "-o", "junit_family=xunit1",
            ],
            cwd=paths.clone,
            env=nanoserve_environment(os.environ, for_tests=True),
            log=self.run_dir / "logs" / f"pytest-{name}.log",
            timeout=PYTEST_TIMEOUT_S,
        )  # fmt: skip
        self.measures.update(parse_junit_measures(junit))
        tail = done.stdout.strip().splitlines()[-1:] or [""]
        return self.record(
            name, None if done.returncode == 0 else f"pytest exited {done.returncode}", tail=tail[0]
        )

    def _wait_free(self) -> bool:
        host, clock = self.host, self.host.clock
        began = clock()
        used = math.inf
        while True:
            try:
                used = parse_memory_used(
                    host.run(MEMORY_QUERY_ARGV, timeout=SMI_QUERY_TIMEOUT_S).stdout
                )
            except ValueError as error:
                return self.record("gpu-freed", str(error))
            if used <= mh.FREE_BOUND_MIB:
                self.extra["idle_gpu_memory_mib"] = used
                return self.record("gpu-freed", None, used_mib=used, waited_s=clock() - began)
            if clock() - began >= mh.FREE_TIMEOUT_S:
                return self.record(
                    "gpu-freed",
                    f"GPU memory used is {used:g} MiB after vLLM stopped, above {mh.FREE_BOUND_MIB} MiB",
                )
            host.sleep(mh.FREE_POLL_S)

    def go(self) -> None:
        host, paths = self.host, self.host.paths
        check_inputs(self.commit, self.repo_url, self.label)
        gpu_done = host.run(mh.GPU_QUERY_ARGV, timeout=PREFLIGHT_BOUNDS_S["gpu"])
        try:
            self.gpu = mh.parse_gpu_report(gpu_done.stdout)
            mark_gpu_started(host, self.label)  # a GPU answered
            mh.require_a100_40gb(self.gpu)
        except (ValueError, mh.WrongGpuError) as error:
            self.record("gpu", describe(error))
            return
        self.record("gpu", None, gpu=gpu_dict(self.gpu))
        smi = host.run(
            ["nvidia-smi"],
            log=self.run_dir / "logs" / "nvidia-smi.log",
            timeout=PREFLIGHT_BOUNDS_S["nvidia-smi"],
        )
        if not self.record("nvidia-smi", None if smi.returncode == 0 else "nvidia-smi failed"):
            return
        try:
            clone = prepare_checkout(host, self.commit, self.repo_url)
            models = clone / "models"  # gitignored; the parity cases look for the model here
            models.mkdir(exist_ok=True)
            (models / MODEL_DIR_NAME).symlink_to(paths.model)
        except (CheckoutError, OSError) as error:
            self.record("checkout", describe(error))
            return
        self.record("checkout", None)
        if not self._torch("torch-nanoserve", paths.nanoserve_python, f"{pins.NANOSERVE_TORCH}+"):
            return
        if not self._torch("torch-vllm", paths.vllm_python, pins.VLLM_TORCH):
            return
        said = host.run(
            [str(paths.vllm_cli), "--version"], timeout=PREFLIGHT_BOUNDS_S["vllm-version"]
        )
        lines = [line.strip() for line in said.stdout.splitlines()]
        version = pins.VLLM_VERSION if pins.VLLM_VERSION in lines else said.stdout.strip()[-80:]
        if not self.record(
            "vllm-version",
            None if pins.VLLM_VERSION in lines else f"vllm says {version!r}",
            version=version,
        ):
            return
        if not self._pytest("tests-cuda", "cuda and not parity"):
            return
        if not self._pytest("tests-parity-qwen3", "cuda and parity", "-k", "qwen3"):
            return
        ready = host.run(
            [
                str(paths.nanoserve_python), "-c", VLLM_READY_SNIPPET, str(paths.model),
                str(paths.vllm_python), str(self.run_dir / "logs" / "vllm-ready.log"),
                str(pins.MAX_MODEL_LEN), str(pins.GPU_MEMORY_UTILIZATION),
                str(VLLM_READY_START_S),
            ],
            cwd=paths.clone,
            env=vllm_environment(os.environ),
            timeout=PREFLIGHT_BOUNDS_S["vllm-ready"],
        )  # fmt: skip
        info = parse_probe(ready.stdout)
        try:
            self.extra["vllm_ready_s"] = float(info["ready_s"])  # type: ignore[index]
            self.extra["vllm_stamp"] = info.get("stamp")  # type: ignore[union-attr]
            problem = None if ready.returncode == 0 else f"exited {ready.returncode}"
        except (KeyError, TypeError, ValueError):
            problem = f"vLLM did not reach its ready line: {ready.output[-300:]!r}"
        if not self.record("vllm-ready", problem, ready_s=self.extra.get("vllm_ready_s")):
            return
        self._wait_free()


def preflight_body(
    commit: str,
    repo_url: str,
    label: str,
    host: Host | None = None,
    *,
    approved_usd: float | None = None,
) -> dict[str, Any]:
    """Visit A inside the GPU container. After the attempt guard it does not raise for a failed
    check (``ok`` and ``errors``); it commits after every check, so a visit the platform kills
    still leaves what it found."""
    host = host or Host()
    job = JOBS["preflight"]
    started = host.clock()
    if not LABEL_RE.fullmatch(label or ""):
        raise ValueError(f"label {label!r} is not a plain run label")
    run_dir = begin_attempt(host, label, job, commit, approved_usd)  # raises on a re-run
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    session = Preflight(host, label, commit, repo_url)
    error: str | None = None
    try:
        session.go()
    except Exception as caught:  # noqa: BLE001 - recorded
        error = describe(caught)
    failed = [f"{c['name']}: {c['problem']}" for c in session.checks if not c["ok"]]
    errors = failed + ([error] if error else [])
    wall = max(0.0, host.clock() - started)
    result: dict[str, Any] = {
        "label": label,
        "kind": "preflight",
        "ok": not errors and len(session.checks) == 10,
        "errors": errors,
        "checks": session.checks,
        "measures": session.measures,
        "gpu": gpu_dict(session.gpu),
        "wall_seconds": wall,
        "estimated_usd": job.cost_usd(wall),
        **session.extra,
    }
    write_json(run_dir / "preflight.json", result)
    result["manifest_files"] = write_manifest(host, label)
    host.persist()
    return result


# --- fetch_assets --------------------------------------------------------------------------------------


def fetch_assets_body(
    commit: str,
    repo_url: str,
    host: Host | None = None,
    *,
    label: str | None = None,
    approved_usd: float | None = None,
) -> dict[str, Any]:
    """Fill the assets Volume: the ungated Qwen3-0.6B snapshot and the pinned, verified ShareGPT
    file. The download code is the clone's (``scripts/download_model.py``), run by the nanoserve
    venv with the clone on ``PYTHONPATH``; no credential is given to it."""
    host = host or Host()
    paths, job = host.paths, JOBS["fetch"]
    started = host.clock()
    errors: list[str] = []
    if label is not None:
        begin_attempt(host, label, job, commit, approved_usd)  # raises on a re-run
    try:
        if label is not None:
            check_inputs(commit, repo_url, label)
        clone = clone_checkout(host, commit, repo_url)
        env = {**os.environ, "PYTHONPATH": str(clone), "PYTHONUNBUFFERED": "1"}
        model = host.run(
            [
                str(paths.nanoserve_python), "scripts/download_model.py",
                "--model", MODEL_ID, "--model-dir", str(paths.assets / "models"),
            ],
            cwd=clone,
            env=env,
        )  # fmt: skip
        if model.returncode != 0:
            errors.append(f"the model download failed: {model.output[-300:]}")
        data = host.run(
            [
                str(paths.nanoserve_python), "-c", FETCH_SHAREGPT_SNIPPET,
                str(paths.sharegpt.parent),
            ],
            cwd=clone,
            env=env,
        )  # fmt: skip
        if data.returncode != 0:
            errors.append(f"the ShareGPT download failed: {data.output[-300:]}")
        if (
            not list(paths.model.glob("*.safetensors"))
            or not (paths.model / "config.json").exists()
        ):
            errors.append(f"{paths.model} holds no safetensors and config.json")
        if not paths.sharegpt.exists():
            errors.append(f"{paths.sharegpt} does not exist")
    except Exception as caught:  # noqa: BLE001 - recorded
        errors.append(describe(caught))
    host.persist_assets()
    wall = max(0.0, host.clock() - started)
    files = sorted(p.name for p in paths.model.glob("*")) if paths.model.exists() else []
    result = {
        "label": label,
        "kind": "fetch",
        "ok": not errors,
        "errors": errors,
        "model_files": files,
        "sharegpt_bytes": paths.sharegpt.stat().st_size if paths.sharegpt.exists() else None,
        "wall_seconds": wall,
        "estimated_usd": job.cost_usd(wall),
    }
    if label is not None:
        write_json(host.paths.run_dir(label) / "fetch.json", result)
        host.persist()
    return result


# --- the Modal functions -----------------------------------------------------------------------------------

_REMAINING_USD = remaining_budget_usd()  # what the declarations below may spend (fails closed)


def launch_token(kind: str, commit: str, label: str, approved_usd: float) -> str:
    """A deterministic token of what a launch states (kind, commit, label, approval). It is no
    secret and no authentication: it makes a DIRECT call of a paid function (``modal run
    bench/modal_app.py::run_both_reported ...``) a deliberate act that has to state an approval,
    and the container refuses one without it before any work starts."""
    text = f"nanoserve-bench|{kind}|{commit}|{label}|{approved_usd:.4f}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def check_call(kind: str, commit: str, label: str, approved_usd: Any, token: Any) -> None:
    """Inside a paid function, first thing: the token must match, and the approval must cover this
    function's own estimate. ``RefusedError`` otherwise; nothing has started."""
    if not (
        isinstance(approved_usd, int | float)
        and not isinstance(approved_usd, bool)
        and math.isfinite(approved_usd)
    ):
        raise RefusedError(f"{kind}: approved_usd must be a finite number, got {approved_usd!r}")
    expected = launch_token(kind, str(commit), str(label), float(approved_usd))
    if not isinstance(token, str) or not hmac.compare_digest(token, expected):
        raise RefusedError(
            f"{kind}: launch_token missing or wrong: a paid function is started by the entrypoints "
            "(fetch, preflight, main), which state an approval"
        )
    if approved_usd < JOBS[kind].estimate_usd:
        raise RefusedError(
            f"{kind}: approved_usd ${approved_usd:.4f} is below this function's own estimate "
            f"${JOBS[kind].estimate_usd:.4f}"
        )


@app.function(**function_options(JOBS["fetch"], _REMAINING_USD))
def fetch_assets(
    commit: str, repo_url: str, label: str, approved_usd: float, launch_token: str
) -> dict:
    check_call("fetch", commit, label, approved_usd, launch_token)
    return fetch_assets_body(commit, repo_url, label=label, approved_usd=approved_usd)


@app.function(**function_options(JOBS["preflight"], _REMAINING_USD))
def preflight_gpu(
    commit: str, repo_url: str, label: str, approved_usd: float, launch_token: str
) -> dict:
    check_call("preflight", commit, label, approved_usd, launch_token)
    return preflight_body(commit, repo_url, label, approved_usd=approved_usd)


@app.function(**function_options(JOBS["dry"], _REMAINING_USD))
def run_both_dry(
    commit: str, repo_url: str, label: str, spent_usd: float, approved_usd: float, launch_token: str
) -> dict:
    check_call("dry", commit, label, approved_usd, launch_token)
    return run_both_body("dry", commit, repo_url, label, spent_usd, approved_usd=approved_usd)


@app.function(**function_options(JOBS["reported"], _REMAINING_USD))
def run_both_reported(
    commit: str, repo_url: str, label: str, spent_usd: float, approved_usd: float, launch_token: str
) -> dict:
    check_call("reported", commit, label, approved_usd, launch_token)
    return run_both_body("reported", commit, repo_url, label, spent_usd, approved_usd=approved_usd)


# --- the local side: refusals, ledger, download -------------------------------------------------------------


def check_launch(
    job: Job,
    *,
    commit: str,
    approved_usd: float | None,
    profile_ok: str,
    active_profile: str,
    spent_usd: float,
    cap: float = mh.DEFAULT_CAP_USD,
) -> float:
    """The refusals of T6b, in order: the profile, the commit, the approval, the cap. Returns the
    estimate. Nothing is reserved or started here."""
    enforce_expected_profile(active_profile, profile_ok)
    if not COMMIT_RE.fullmatch(commit or ""):
        raise RefusedError("commit must be a full lowercase 40-character sha")
    estimate = job.estimate_usd
    if approved_usd is None:
        raise RefusedError(
            f"--approved-usd is required: it must be at least the estimate, ${estimate:.4f}"
        )
    if not (
        isinstance(approved_usd, int | float) and math.isfinite(approved_usd) and approved_usd >= 0
    ):
        raise RefusedError(
            f"--approved-usd must be a finite number, 0 or more, got {approved_usd!r}"
        )
    if approved_usd < estimate:
        raise RefusedError(
            f"--approved-usd ${approved_usd:.4f} is below the estimate ${estimate:.4f} "
            f"for {job.kind}"
        )
    mh.assert_within_cap(spent_usd, estimate, cap)
    return estimate


def make_label(kind: str, commit: str, now: datetime) -> str:
    return f"{kind}-{commit[:10]}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"


def resolve_out_dir(out_dir: str, label: str) -> Path:
    """``<out_dir>/<label>``, by default under ``artifacts/modal/results``; never ``bench/results``."""
    base = Path(out_dir) if out_dir else DEFAULT_OUT_ROOT
    destination = (base / label).resolve()
    forbidden = FORBIDDEN_OUT_DIR.resolve()
    if destination == forbidden or forbidden in destination.parents:
        raise RefusedError("the output directory may not be inside bench/results")
    return destination


@dataclass
class Deps:
    """What the local launch touches; tests replace every field."""

    ledger: mh.Ledger
    volume: Any
    active_profile: Callable[[], str]
    git_state: Callable[[], tuple[str, bool]]
    clone_url: Callable[[], str]
    say: Callable[[str], None]
    clock: Callable[[], float]
    now: Callable[[], datetime]
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)


# Exceptions the client raises BEFORE anything is scheduled: a bad argument, a bad credential, a
# missing object, or one of this module's own refusals. Only these may release a reservation (the
# Volume showing nothing proves nothing: an import crash or a startup hang in a started container
# leaves no marker and still bills). Matched by name so that no modal import is needed.
RELEASE_SAFE_ERRORS = frozenset(
    {
        "AuthError",
        "InvalidError",
        "NotFoundError",
        "RefusedError",
        "CapError",
        "ValueError",
        "TypeError",
    }
)


def _entry_name(entry: Any) -> str:
    return Path(str(entry.path)).name


def started_state(volume: Any, label: str) -> Literal["started", "absent", "unknown"]:
    """Did a container of this run start? ``absent`` only on proof: the Volume lists, and holds no
    directory for the label at all. A directory without the marker is ``unknown``."""
    try:
        top = {_entry_name(e) for e in volume.listdir("/")}
        if label not in top:
            return "absent"
        inside = {_entry_name(e) for e in volume.listdir(f"/{label}")}
        if "started.json" not in inside:
            return "unknown"
        marker = json.loads(_read_volume_file(volume, f"/{label}/started.json"))
    except Exception:  # noqa: BLE001 - anything unreadable is not proof
        return "unknown"
    return "started" if marker.get("container_started") or marker.get("gpu_started") else "unknown"


def _read_volume_file(volume: Any, path: str) -> bytes:
    return b"".join(volume.read_file(path))


def _progress_wall_seconds(volume: Any, label: str) -> float:
    try:
        value = float(
            json.loads(_read_volume_file(volume, f"/{label}/progress.json"))["wall_seconds"]
        )
    except Exception:  # noqa: BLE001 - no progress file: the local elapsed time stands in
        return 0.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def download_results(volume: Any, label: str, destination: Path) -> list[str]:
    """Copy ``/<label>`` of the results Volume to ``destination``; returns the relative names.
    A path that would land outside ``destination`` is refused (``ValueError``)."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    names: list[str] = []
    for entry in volume.listdir(f"/{label}", recursive=True):
        if getattr(entry.type, "name", str(entry.type)) != "FILE":
            continue
        relative = str(entry.path).lstrip("/")
        relative = relative.removeprefix(f"{label}/")
        target = (destination / relative).resolve()
        if root not in target.parents:
            raise ValueError(f"{entry.path!r} would be written outside {destination}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            for chunk in volume.read_file(f"/{label}/{relative}"):
                handle.write(chunk)
        names.append(relative)
    return names


def verify_download(destination: Path) -> list[str]:
    """Problems found by comparing the downloaded files with the container's ``manifest.json``."""
    manifest_path = destination / "manifest.json"
    if not manifest_path.exists():
        return ["manifest.json was not downloaded: the files cannot be checked"]
    problems: list[str] = []
    files = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
    for name, info in sorted(files.items()):
        path = destination / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif path.stat().st_size != info.get("size") or sha256_file(path) != info.get("sha256"):
            problems.append(f"{name} does not match the manifest (size or sha256)")
    return problems


def _number(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    return None


def execute(
    job: Job,
    remote: Callable[[str, str, float], dict],
    *,
    deps: Deps,
    commit: str,
    approved_usd: float | None,
    profile_ok: str = "",
    out_dir: str = "",
) -> dict[str, Any]:
    """Refuse, announce, reserve, call, settle (or release), download.

    ``remote(label, repo_url, spent_before)`` calls the Modal function. The reservation is written
    BEFORE the call and settled after it with the larger of the container's own wall time and the
    local time since launch (capped at the function's own time), plus the startup allowance and,
    for the fetch, the build allowance: Modal may have re-run the input (``begin_attempt``), and
    the last attempt's wall time alone would hide the first. If the call raises an ``Exception``:
    a marker on the Volume settles the same way; otherwise the reservation is released only for a
    client-side error raised before anything was scheduled (``RELEASE_SAFE_ERRORS``) and kept for
    everything else, whatever the Volume shows. A ``KeyboardInterrupt`` never touches the ledger.
    """
    ledger, say = deps.ledger, deps.say
    refuse_token_environment(deps.environ)
    profile = deps.active_profile()
    estimate = check_launch(
        job,
        commit=commit,
        approved_usd=approved_usd,
        profile_ok=profile_ok,
        active_profile=profile,
        spent_usd=ledger.spent(),
    )
    label = make_label(job.kind, commit, deps.now())
    destination = None if job.kind == "fetch" else resolve_out_dir(out_dir, label)
    head, dirty = deps.git_state()
    if head != commit or dirty:
        note = (
            f"the local tree is at {head[:10] or 'unknown'} (changes: {dirty}), "
            f"the commit is {commit[:10]}"
        )
        if job.kind == "reported":
            raise RefusedError(
                f"a reported run needs the local tree at the commit and clean: {note}"
            )
        say(
            "warning: the local tree differs from the commit; the image's orchestration code is "
            f"the local one ({note})"
        )
    repo_url = deps.clone_url()
    say(
        f"{job.kind}: {job.what}\n"
        f"  profile {profile}; label {label}; commit {commit}; clone URL {repo_url}\n"
        f"  resources: {'A100-40GB, ' if job.gpu else ''}{job.cpu} CPU, {job.memory_gib:g} GiB; "
        f"at most {job.max_minutes:g} min + {OVERHEAD_MINUTES:g} min startup and teardown allowance"
        f"{f' + {job.build_minutes:g} min image build allowance' if job.build_minutes else ''}\n"
        f"  estimate ${estimate:.4f} (derived from the rate card: GPU + CPU + memory); "
        f"approved ${approved_usd:.4f}; already spent or reserved ${ledger.spent():.4f} of "
        f"${mh.DEFAULT_CAP_USD:.2f}"
    )
    spent_before = ledger.spent()
    ledger.reserve(label, estimate)
    started = deps.clock()
    try:
        result = dict(remote(label, repo_url, spent_before))
    except Exception as error:
        _after_failure(job, deps, label, estimate, started, error)
        raise
    wall = _number(result.get("wall_seconds"))
    if wall is None:  # nothing usable came back: the reservation stands
        amount, seconds = estimate, max(0.0, deps.clock() - started)
    else:
        seconds = max(wall, _local_seconds(job, deps, started))
        amount = job.cost_usd(seconds) + job.overhead_usd + job.build_usd
    ledger.settle(label, seconds, amount)
    say(f"settled {label}: ${ledger.spent():.4f} of ${mh.DEFAULT_CAP_USD:.2f} spent or reserved")
    result["label"] = label
    if destination is not None:
        try:
            download_results(deps.volume, label, destination)
            result["downloaded_to"] = str(destination)
            result["download_problems"] = verify_download(destination)
        except Exception as error:  # noqa: BLE001 - the run is settled; say what is missing
            result["download_problems"] = [f"download failed: {describe(error)}"]
            result["downloaded_to"] = str(destination)
        for problem in result["download_problems"]:
            say(f"download: {problem}")
    return result


def _local_seconds(job: Job, deps: Deps, started: float) -> float:
    """The local time since launch, capped at the function's own time (a sleeping laptop is not
    an A100 billed for a day)."""
    return min(max(0.0, deps.clock() - started), job.max_minutes * 60)


def _after_failure(
    job: Job, deps: Deps, label: str, estimate: float, started: float, error: Exception
) -> None:
    ledger, say = deps.ledger, deps.say
    try:
        if started_state(deps.volume, label) == "started":
            seconds = max(
                _progress_wall_seconds(deps.volume, label), _local_seconds(job, deps, started)
            )
            amount = job.cost_usd(seconds) + job.overhead_usd + job.build_usd
            ledger.settle(label, seconds, amount)
            say(f"the run started and then failed; settled {label} at ${amount:.4f}")
        elif type(error).__name__ in RELEASE_SAFE_ERRORS:
            ledger.release(
                label, f"refused on the client side before anything ran ({describe(error)})"
            )
            say(f"released the reservation of {label}: {type(error).__name__} before any container")
        else:
            say(
                f"kept the reservation of {label} (${estimate:.4f}): {type(error).__name__} can "
                "come after a container started, and the Volume does not show one; check "
                "`modal app list`, `modal container list` and the dashboard"
            )
    except Exception as handling:  # noqa: BLE001 - never hide the original failure
        say(f"could not update the ledger for {label}: {describe(handling)}")


# --- the real dependencies and the entrypoints -----------------------------------------------------------------


def local_git_state() -> tuple[str, bool]:
    """``(HEAD, tracked files changed)`` of this checkout; ``("", True)`` when git cannot say."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()  # fmt: skip
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "", True
    return head, bool(status)


def origin_clone_url() -> str:
    from scripts.repo_url import CLONE_URL_RE, RepoUrlError
    from scripts.repo_url import origin_clone_url as read_origin

    try:
        url = read_origin(REPO_ROOT)
    except RepoUrlError as error:
        raise RefusedError(f"cannot find the clone URL of origin: {error}") from error
    if not CLONE_URL_RE.fullmatch(url):
        raise RefusedError("the clone URL of origin is not a plain https URL")
    return url


def real_deps() -> Deps:
    return Deps(
        ledger=mh.Ledger(ledger_path()),
        volume=results_volume,
        active_profile=active_profile,
        git_state=local_git_state,
        clone_url=origin_clone_url,
        say=lambda line: print(line, flush=True),
        clock=time.monotonic,
        now=lambda: datetime.now(UTC),
    )


def _finish(result: dict[str, Any], say: Callable[[str], None]) -> dict[str, Any]:
    if not result.get("ok", False) or result.get("download_problems"):
        for line in [*result.get("errors", []), *result.get("download_problems", [])]:
            say(f"problem: {line}")
        say(f"{result.get('kind')} run {result.get('label')} did not finish cleanly")
        sys.exit(1)
    where = result.get("downloaded_to")
    say(
        f"{result.get('kind')} run {result.get('label')} finished"
        + (f"; results in {where}" if where else "")
    )
    return result


def remote_call(
    kind: str, commit: str, approved_usd: float | None
) -> Callable[[str, str, float], dict]:
    """The call ``execute`` makes once it has reserved: the function of ``kind`` with the approval
    and the token that prove to the container that an entrypoint started it."""
    functions = {
        "fetch": "fetch_assets",
        "preflight": "preflight_gpu",
        "dry": "run_both_dry",
        "reported": "run_both_reported",
    }

    def call(label: str, repo_url: str, spent_before: float) -> dict:
        function = globals()[functions[kind]]
        token = launch_token(kind, commit, label, float(approved_usd))  # checked before reserving
        leading = (commit, repo_url, label) + (
            (spent_before,) if kind in ("dry", "reported") else ()
        )
        return function.remote(*leading, approved_usd=approved_usd, launch_token=token)

    return call


@app.local_entrypoint()
def main(
    commit: str,
    plan: str,
    approved_usd: float | None = None,
    profile_ok: str = "",
    out_dir: str = "",
):
    """Visit B (``--plan dry``) or C (``--plan reported``): both engines on the same A100."""
    if plan not in ("dry", "reported"):
        raise RefusedError(f"plan must be 'dry' or 'reported', got {plan!r}")
    deps = real_deps()
    result = execute(
        JOBS[plan],
        remote_call(plan, commit, approved_usd),
        deps=deps,
        commit=commit,
        approved_usd=approved_usd,
        profile_ok=profile_ok,
        out_dir=out_dir,
    )
    return _finish(result, deps.say)


@app.local_entrypoint()
def preflight(
    commit: str,
    approved_usd: float | None = None,
    profile_ok: str = "",
    out_dir: str = "",
):
    """Visit A: the preflight on the A100."""
    deps = real_deps()
    result = execute(
        JOBS["preflight"],
        remote_call("preflight", commit, approved_usd),
        deps=deps,
        commit=commit,
        approved_usd=approved_usd,
        profile_ok=profile_ok,
        out_dir=out_dir,
    )
    return _finish(result, deps.say)


@app.local_entrypoint()
def fetch(commit: str, approved_usd: float | None = None, profile_ok: str = ""):
    """Fill the assets Volume (and build the image) on CPU."""
    deps = real_deps()
    result = execute(
        JOBS["fetch"],
        remote_call("fetch", commit, approved_usd),
        deps=deps,
        commit=commit,
        approved_usd=approved_usd,
        profile_ok=profile_ok,
    )
    return _finish(result, deps.say)
