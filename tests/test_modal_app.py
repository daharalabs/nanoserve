"""``bench/modal_app.py``: the Modal application that runs nanoserve and then vLLM (S11, Task 6).

Nothing here calls Modal, touches a GPU or uses the network. ``bench/modal_app.py`` does ``import
modal``; the tests inject a small fake ``modal`` module through ``sys.modules`` first. The fake
accepts only the spellings of the installed client (1.6.4) that the app uses (its ``App.function``
takes the real keyword names, its ``Image`` only the methods read in the client's source), so a
misspelt argument fails here, not on the first paid run. What the fake cannot check is what the
Modal servers do with the arguments; the preflight is the first real check of that.

The container-side functions take a ``Host`` (paths, command runner, process launcher, clock), so
the fakes here write an event log and the tests say what ran, in what order, and what did not run.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import types
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from bench import modal_helpers as mh
from bench import pins, run_ours, run_vllm

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bench" / "modal_app.py"

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "f" * 40
REPO_URL = "https://github.com/example/nanoserve.git"
A100_LINE = "NVIDIA A100-SXM4-40GB, 40960, 580.95.05"
A100_80_LINE = "NVIDIA A100-SXM4-80GB, 81920, 580.95.05"
NOW = datetime(2027, 1, 2, 9, 30, 0, tzinfo=UTC)

# --- the fake modal module -----------------------------------------------------------------------

# The keyword arguments of modal.App.function in client 1.6.4 (app.py, read 2026-12-31).
FUNCTION_KWARGS = {
    "image", "schedule", "env", "secrets", "gpu", "serialized", "network_file_systems", "volumes",
    "cpu", "memory", "ephemeral_disk", "min_containers", "max_containers", "buffer_containers",
    "scaledown_window", "proxy", "retries", "timeout", "startup_timeout", "name", "is_generator",
    "cloud", "region", "routing_region", "nonpreemptible", "enable_memory_snapshot",
    "block_network", "restrict_modal_access", "single_use_containers", "i6pn", "include_source",
    "experimental_options", "max_inputs",
}  # fmt: skip
# Image methods (name -> the keyword arguments each takes) in client 1.6.4 (image.pyi).
IMAGE_METHODS = {
    "apt_install": {"force_build", "env", "secrets", "gpu"},
    "pip_install": {
        "find_links", "index_url", "extra_index_url", "pre", "extra_options", "force_build",
        "env", "secrets", "gpu",
    },
    "run_commands": {"env", "secrets", "volumes", "gpu", "force_build"},
    "env": set(),
    "add_local_python_source": {"copy", "ignore"},
    "add_local_file": {"copy"},
    "add_local_dir": {"copy", "ignore"},
    "workdir": set(),
}  # fmt: skip


class FakeImage:
    """Records the chain of calls; refuses a method or keyword the real client does not have."""

    def __init__(self, ops: tuple = ()) -> None:
        self.ops = ops

    @classmethod
    def debian_slim(cls, python_version=None, force_build=False):
        return cls((("debian_slim", (), {"python_version": python_version}),))

    @classmethod
    def from_registry(
        cls, tag, secret=None, *, setup_dockerfile_commands=(), force_build=False, add_python=None
    ):
        return cls((("from_registry", (tag,), {"add_python": add_python}),))

    def __getattr__(self, name):
        if name not in IMAGE_METHODS:
            raise AttributeError(f"modal.Image has no method {name!r} (as far as this fake knows)")

        def method(*args, **kwargs):
            unknown = set(kwargs) - IMAGE_METHODS[name]
            assert not unknown, f"Image.{name} has no keyword {sorted(unknown)}"
            return FakeImage((*self.ops, (name, args, kwargs)))

        return method

    def names(self) -> list[str]:
        return [op[0] for op in self.ops]


class FakeVolume:
    def __init__(self, name: str, **kwargs: Any) -> None:
        self.name = name
        self.kwargs = kwargs
        self.is_read_only = False
        self.files: dict[str, bytes] = {}
        self.error: Exception | None = None
        self.commits = 0

    @classmethod
    def from_name(cls, name, *, environment_name=None, create_if_missing=False, version=None):
        return cls(name, create_if_missing=create_if_missing)

    def read_only(self):
        other = FakeVolume(self.name, **self.kwargs)
        other.is_read_only = True
        other.files = self.files
        return other

    def commit(self):
        self.commits += 1

    def listdir(self, path: str, *, recursive: bool = False):
        if self.error is not None:
            raise self.error
        prefix = path.strip("/")
        names: dict[str, str] = {}
        for key in sorted(self.files):
            if prefix and not key.startswith(prefix + "/"):
                continue
            rest = key[len(prefix) + 1 :] if prefix else key
            if recursive:
                names[key] = "FILE"
            else:
                head = rest.split("/", 1)[0]
                names[f"{prefix}/{head}".strip("/")] = "FILE" if "/" not in rest else "DIRECTORY"
        return [
            types.SimpleNamespace(path=p, type=types.SimpleNamespace(name=kind))
            for p, kind in names.items()
        ]

    def read_file(self, path: str):
        yield self.files[path.strip("/")]


class FakeFunction:
    def __init__(self, raw_f, kwargs):
        self.raw_f = raw_f
        self.kwargs = kwargs
        self.remote_calls: list[tuple] = []

    def remote(self, *args, **kwargs):
        self.remote_calls.append((args, kwargs))
        raise AssertionError("a test must replace .remote; nothing here may call Modal")

    def __call__(self, *args, **kwargs):
        return self.raw_f(*args, **kwargs)


class FakeApp:
    created = 0

    def __init__(
        self, name=None, *, tags=None, image=None, secrets=(), volumes=None, include_source=True
    ):
        FakeApp.created += 1
        self.name = name
        self.functions: dict[str, FakeFunction] = {}
        self.entrypoints: dict[str, Any] = {}

    def function(self, **kwargs):
        unknown = set(kwargs) - FUNCTION_KWARGS
        assert not unknown, f"App.function has no keyword {sorted(unknown)}"

        def decorator(f):
            fake = FakeFunction(f, kwargs)
            self.functions[f.__name__] = fake
            return fake

        return decorator

    def local_entrypoint(self, *, name=None):
        def decorator(f):
            self.entrypoints[name or f.__qualname__] = f
            return f

        return decorator


def make_fake_modal(profile: str = "localforindia-10", is_local: bool = True) -> types.ModuleType:
    fake = types.ModuleType("modal")
    fake.is_local = lambda: is_local
    fake.App = FakeApp
    fake.Image = FakeImage
    fake.Volume = FakeVolume
    fake.config = types.SimpleNamespace(_profile=profile)
    return fake


@pytest.fixture
def load(monkeypatch, tmp_path):
    """``load(spent=0.0, profile=...)``: import bench/modal_app.py fresh against the fake modal."""
    ledger = tmp_path / "ledger.json"
    monkeypatch.setenv("NANOSERVE_MODAL_LEDGER", str(ledger))
    monkeypatch.setenv("NANOSERVE_MODAL_TESTING", "1")  # without it the override is ignored
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "NANOSERVE_MODAL_PROFILE_OK"):
        monkeypatch.delenv(name, raising=False)

    def loader(
        spent: float = 0.0,
        profile: str = "localforindia-10",
        is_local: bool = True,
        source: Path = SOURCE,
    ):
        if spent:
            mh.Ledger(ledger).append("earlier", 1.0, spent)
        monkeypatch.setitem(sys.modules, "modal", make_fake_modal(profile, is_local))
        spec = importlib.util.spec_from_file_location("modal_app_under_test", source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "modal_app_under_test", module)
        spec.loader.exec_module(module)
        module.LEDGER = ledger
        return module

    return loader


@pytest.fixture
def ma(load):
    return load()


# --- import safety and secrets ---------------------------------------------------------------------


def test_importing_bench_does_not_import_modal():
    code = (
        "import sys, bench, bench.pins, bench.modal_helpers, bench.run_ours, bench.run_vllm, "
        "bench.sweep, bench.report; assert 'modal' not in sys.modules, sorted(sys.modules)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_the_module_imports_against_the_fake_and_names_the_app(ma):
    assert ma.app.name == "nanoserve-bench"
    assert set(ma.app.functions) == {
        "fetch_assets",
        "preflight_gpu",
        "run_both_dry",
        "run_both_reported",
    }
    assert set(ma.app.entrypoints) == {"main", "preflight", "fetch"}


SECRET = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-ant-\w{10,}"
    r"|KGAT\w{10,}|AIza\w{20,}|AQ\.\w{10,}|\ba[ks]-[A-Za-z0-9]{16,})"
)


def test_no_hf_token_and_no_token_shaped_literal_in_the_file():
    text = SOURCE.read_text(encoding="utf-8")
    assert "HF_TOKEN" not in text
    assert SECRET.search(text) is None
    assert "token_secret" not in text and "token_id" not in text and ".modal.toml" not in text


def test_no_secret_reaches_the_image_or_a_function(ma):
    assert not any("secrets" in op[2] for op in ma.image.ops)
    for fn in ma.app.functions.values():
        assert "secrets" not in fn.kwargs and "env" not in fn.kwargs
    blob = json.dumps([[op[0], op[1], op[2]] for op in ma.image.ops], default=str).upper()
    for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"):
        assert word not in blob


# --- the image (T6e, D2, D10) ----------------------------------------------------------------------


def commands_of(image) -> str:
    return "\n".join(cmd for op in image.ops if op[0] == "run_commands" for cmd in op[1])


def test_the_image_has_two_pinned_environments_and_the_cuda_build_check(ma):
    text = commands_of(ma.image)
    assert ma.NANOSERVE_VENV == "/opt/nanoserve-venv" and ma.VLLM_VENV == "/opt/vllm-venv"
    assert f"uv venv --python 3.12 {ma.NANOSERVE_VENV}" in text
    assert f"uv venv --python 3.12 {ma.VLLM_VENV}" in text
    assert f"vllm=={pins.VLLM_VERSION}" in text
    assert f"torch=={pins.NANOSERVE_TORCH}" in text
    assert "https://download.pytorch.org/whl/cu132" in text
    assert "--extra-index-url" in text  # uv prefers it over --index-url (S10 facts)
    assert "sm_80" in text and "torch.version.cuda" in text
    assert "--no-emit-project" in text and 'grep -v "^torch=="' in text.replace("'", '"')
    assert VLLM_TORCH_CHECK_MARK in text
    assert "latest" not in text


VLLM_TORCH_CHECK_MARK = f'.startswith("{pins.VLLM_TORCH}")'


def test_the_uv_pin_and_the_cuda_index_agree_with_the_rest_of_the_repository(ma):
    from scripts import kaggle_run

    assert ma.TORCH_CUDA_INDEX_URL == kaggle_run.TORCH_CUDA_INDEX_URL
    assert pins.NANOSERVE_TORCH == kaggle_run.TORCH_VERSION
    pip_ops = [op for op in ma.image.ops if op[0] == "pip_install"]
    assert pip_ops and f"uv=={pins.UV_IMAGE_TAG}" in pip_ops[0][1]


def test_the_dependency_layers_come_from_the_copied_lock_and_the_source_is_last(ma):
    names = ma.image.names()
    files = [op for op in ma.image.ops if op[0] == "add_local_file"]
    assert {Path(op[1][0]).name for op in files} == {"pyproject.toml", "uv.lock"}
    assert all(op[2].get("copy") is True for op in files)  # build steps come after: copy=True
    first_build = names.index("run_commands")
    assert all(names.index("add_local_file") < first_build for _ in files)
    assert max(i for i, n in enumerate(names) if n == "add_local_file") < first_build
    assert names[-1] == "add_local_python_source"
    assert ma.image.ops[-1][1] == ("bench",)
    assert names.count("add_local_python_source") == 1
    assert names[0] == "debian_slim" and ma.image.ops[0][2]["python_version"] == "3.12"
    apt = next(op for op in ma.image.ops if op[0] == "apt_install")
    assert {"build-essential", "git"} <= set(apt[1])


def test_the_two_volumes_are_named_and_mounted_where_the_code_expects_them(ma):
    assert ma.results_volume.name == "nanoserve-bench-results"
    assert ma.results_volume.kwargs["create_if_missing"] is True
    assert ma.assets_volume.name == "nanoserve-bench-assets"
    for name in ("preflight_gpu", "run_both_dry", "run_both_reported"):
        vols = ma.app.functions[name].kwargs["volumes"]
        assert set(vols) == {"/results", "/assets"}
        assert (
            vols["/results"].name == "nanoserve-bench-results" and not vols["/results"].is_read_only
        )
        assert vols["/assets"].name == "nanoserve-bench-assets" and vols["/assets"].is_read_only
    vols = ma.app.functions["fetch_assets"].kwargs["volumes"]
    assert set(vols) == {"/assets", "/results"}  # it writes the assets; the marker goes to results
    assert not vols["/assets"].is_read_only


# --- the function configuration (T6f, D8) ------------------------------------------------------------

GPU_FUNCTIONS = {
    "preflight_gpu": "preflight",
    "run_both_dry": "dry",
    "run_both_reported": "reported",
}


@pytest.mark.parametrize(("name", "kind"), GPU_FUNCTIONS.items())
def test_a_gpu_function_is_one_a100_40gb_container_with_no_retries(ma, name, kind):
    kwargs = ma.app.functions[name].kwargs
    assert kwargs["gpu"] == "A100-40GB"
    assert kwargs["retries"] == 0 and isinstance(kwargs["retries"], int)
    assert kwargs["max_containers"] == 1
    assert kwargs["cpu"] == mh.MODAL_CPU == 8
    assert kwargs["memory"] == mh.MODAL_MEMORY_MIB == 32768
    assert kwargs["image"] is ma.image
    assert kwargs["startup_timeout"] == ma.STARTUP_TIMEOUT_S == 300  # not the whole timeout
    assert kwargs["scaledown_window"] == 2  # the client's minimum (2 <= window <= 3600)
    assert "region" not in kwargs and "cloud" not in kwargs and "schedule" not in kwargs


def test_the_fetch_function_is_cpu_only_with_16_gib_and_no_retries(ma):
    kwargs = ma.app.functions["fetch_assets"].kwargs
    assert "gpu" not in kwargs
    assert kwargs["retries"] == 0 and kwargs["max_containers"] == 1
    assert kwargs["memory"] == 16384
    assert kwargs["startup_timeout"] == 300 and kwargs["scaledown_window"] == 2
    assert kwargs["timeout"] == ma.JOBS["fetch"].timeout_s(mh.DEFAULT_CAP_USD)


@pytest.mark.parametrize("kind", ["dry", "reported"])
def test_the_timeout_is_the_plans_time_when_the_whole_budget_is_left(ma, kind):
    plan = mh.sweep_plan(kind)
    name = f"run_both_{kind}"
    assert ma.app.functions[name].kwargs["timeout"] == int(plan.max_minutes * 60)
    assert ma.app.functions[name].kwargs["timeout"] == mh.plan_timeout_seconds(plan, 5.0)


@pytest.mark.parametrize("kind", ["dry", "reported", "preflight"])
def test_the_timeout_comes_from_the_remaining_budget(load, kind):
    module = load(spent=4.7)  # 0.30 USD left
    job = module.JOBS[kind]
    name = "preflight_gpu" if kind == "preflight" else f"run_both_{kind}"
    timeout = module.app.functions[name].kwargs["timeout"]
    # the startup and teardown allowance is paid out of the budget too, so the timeout gets the rest
    assert timeout == mh.timeout_seconds(0.3 - job.overhead_usd, job.hourly_usd)
    assert timeout < int(job.max_minutes * 60)  # cut below the plan's own time by the budget
    assert timeout * job.hourly_usd / 3600 + job.overhead_usd <= 0.3  # never buys more than is left


def test_a_plan_timeout_is_what_modal_helpers_computes(load):
    module = load(spent=3.0)
    for kind in ("dry", "reported"):
        job, plan = module.JOBS[kind], mh.sweep_plan(kind)
        assert module.app.functions[f"run_both_{kind}"].kwargs["timeout"] == min(
            int(plan.max_minutes * 60), mh.timeout_seconds(2.0 - job.overhead_usd, plan.hourly_usd)
        )


def test_an_exhausted_budget_fails_the_import_closed(load):
    with pytest.raises(mh.CapError):
        load(spent=5.0)


def test_a_damaged_ledger_fails_the_import_closed(load, tmp_path, monkeypatch):
    (tmp_path / "ledger.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(mh.LedgerError):
        load()


def test_the_jobs_are_priced_with_cpu_memory_and_a_startup_allowance_and_fit_the_cap_together(ma):
    dry, reported = mh.sweep_plan("dry"), mh.sweep_plan("reported")
    allowance = ma.OVERHEAD_MINUTES
    assert allowance == 2.0  # chosen: container start, image pull, teardown, scaledown
    gpu_minute = mh.estimate_cost(1.0, gpu=True, cpu_cores=8, memory_gib=32)
    assert ma.JOBS["dry"].estimate_usd == pytest.approx(dry.estimate_usd + allowance * gpu_minute)
    assert ma.JOBS["reported"].estimate_usd == pytest.approx(
        reported.estimate_usd + allowance * gpu_minute
    )
    preflight = ma.JOBS["preflight"]
    assert preflight.max_minutes == 25.0  # D6 said 10: the inner bounds add up to more (fix I7)
    assert preflight.estimate_usd == pytest.approx((25.0 + allowance) * gpu_minute)
    fetch = ma.JOBS["fetch"]
    assert not fetch.gpu
    cpu_minute = mh.estimate_cost(
        1.0, gpu=False, cpu_cores=fetch.cpu, memory_gib=fetch.memory_mib / 1024
    )
    assert fetch.estimate_usd == pytest.approx(
        (fetch.max_minutes + allowance + fetch.build_minutes) * cpu_minute
    )  # the image build allowance is on top
    total = sum(job.estimate_usd for job in ma.JOBS.values())
    assert total <= mh.DEFAULT_CAP_USD  # fetch + A + B + C fit in the $5 of S11
    assert total > 4.0  # and use most of it: the reported plan was shortened only as far as needed


def test_a_settled_job_adds_the_allowance_and_the_build_allowance(ma):
    fetch, dry = ma.JOBS["fetch"], ma.JOBS["dry"]
    assert dry.overhead_usd == pytest.approx(
        mh.estimate_cost(ma.OVERHEAD_MINUTES, gpu=True, cpu_cores=8, memory_gib=32)
    )
    assert fetch.build_usd > 0 and dry.build_usd == 0


# --- the refusals of the entrypoint (T6b) --------------------------------------------------------------


def launch(ma, kind="dry", **overrides):
    args = {
        "commit": COMMIT,
        "approved_usd": ma.JOBS[kind].estimate_usd + 0.01,
        "profile_ok": "",
        "active_profile": "localforindia-10",
        "spent_usd": 0.0,
    }
    args.update(overrides)
    return ma.check_launch(ma.JOBS[kind], **args)


def test_a_launch_inside_every_limit_is_allowed_and_returns_the_estimate(ma):
    assert launch(ma) == pytest.approx(ma.JOBS["dry"].estimate_usd)


def test_no_approved_usd_is_refused(ma):
    with pytest.raises(ma.RefusedError, match="approved-usd"):
        launch(ma, approved_usd=None)


def test_an_approval_below_the_estimate_is_refused(ma):
    estimate = ma.JOBS["dry"].estimate_usd
    with pytest.raises(ma.RefusedError, match="below the estimate"):
        launch(ma, approved_usd=estimate - 0.01)
    with pytest.raises(ma.RefusedError, match="below the estimate"):
        launch(ma, approved_usd=0.0)


def test_an_approval_exactly_at_the_estimate_is_allowed(ma):
    estimate = ma.JOBS["dry"].estimate_usd
    assert launch(ma, approved_usd=estimate) == pytest.approx(estimate)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0])
def test_a_meaningless_approval_is_refused(ma, bad):
    with pytest.raises(ma.RefusedError, match="approved-usd"):
        launch(ma, approved_usd=bad)


def test_the_cap_is_checked_against_what_is_spent_and_reserved(ma):
    spent = mh.DEFAULT_CAP_USD - ma.JOBS["dry"].estimate_usd + 0.01
    with pytest.raises(mh.CapError):
        launch(ma, spent_usd=spent, approved_usd=10.0)
    launch(ma, spent_usd=spent - 0.02)


@pytest.mark.parametrize("profile", ["default", "sanitdhar", "localforindia-100", ""])
def test_a_wrong_profile_is_refused(ma, profile):
    with pytest.raises(ma.RefusedError, match="profile"):
        launch(ma, active_profile=profile)


def test_the_profile_override_must_equal_the_active_profile(ma):
    launch(ma, active_profile="sanitdhar", profile_ok="sanitdhar")  # named on purpose
    with pytest.raises(ma.RefusedError, match="profile"):
        launch(ma, active_profile="sanitdhar", profile_ok="other")
    with pytest.raises(ma.RefusedError, match="profile"):
        launch(ma, active_profile="localforindia-10", profile_ok="other")  # a typo is not ignored


def test_the_expected_profile_is_the_one_in_the_plan(ma):
    assert ma.EXPECTED_PROFILE == "localforindia-10"


@pytest.mark.parametrize(
    "commit",
    ["", "abc", "main", "G" * 40, COMMIT.upper(), COMMIT + "0", "-" + COMMIT[1:], COMMIT[:39]],
)
def test_a_commit_that_is_not_a_full_lowercase_sha_is_refused(ma, commit):
    with pytest.raises(ma.RefusedError, match="commit"):
        launch(ma, commit=commit)


def test_the_profile_is_checked_before_anything_else(ma):
    with pytest.raises(ma.RefusedError, match="profile"):
        launch(ma, active_profile="default", commit="nope", approved_usd=None)


# --- the entrypoints refuse before they reserve or call Modal ------------------------------------------


class Remote:
    """Stands in for ``function.remote``: records calls, returns or raises what the test says."""

    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def install_remote(ma, monkeypatch, name, remote):
    monkeypatch.setattr(ma.app.functions[name], "remote", remote)


def test_main_refuses_without_an_approval_and_calls_nothing(ma, monkeypatch):
    remote = Remote()
    install_remote(ma, monkeypatch, "run_both_dry", remote)
    with pytest.raises(ma.RefusedError, match="approved-usd"):
        ma.main(commit=COMMIT, plan="dry")
    assert remote.calls == []
    assert not ma.LEDGER.exists()  # nothing was reserved


def test_main_refuses_an_unknown_plan(ma):
    with pytest.raises(ma.RefusedError, match="plan"):
        ma.main(commit=COMMIT, plan="huge", approved_usd=9.0)


def test_the_import_refuses_a_wrong_profile_before_any_app_is_made(load):
    before = FakeApp.created
    with pytest.raises(RuntimeError, match="profile"):
        load(profile="default")  # modal run builds the image before the entrypoint: stop here
    assert FakeApp.created == before


def test_the_import_in_a_container_does_not_check_the_profile(load):
    module = load(profile="default", is_local=False)  # a container has no profile at all
    assert module.app.name == "nanoserve-bench"


def test_an_explicit_profile_override_at_import_still_leaves_the_entrypoint_check(
    load, monkeypatch
):
    monkeypatch.setenv("NANOSERVE_MODAL_PROFILE_OK", "default")
    module = load(profile="default")
    remote = Remote()
    install_remote(module, monkeypatch, "run_both_dry", remote)
    with pytest.raises(module.RefusedError, match="profile"):
        module.main(commit=COMMIT, plan="dry", approved_usd=9.0)  # no --profile-ok
    assert remote.calls == [] and not module.LEDGER.exists()


def test_an_override_that_is_not_the_active_profile_is_refused_at_import(load, monkeypatch):
    monkeypatch.setenv("NANOSERVE_MODAL_PROFILE_OK", "something-else")
    with pytest.raises(RuntimeError, match="profile"):
        load(profile="default")


@pytest.mark.parametrize("name", ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"])
def test_a_token_in_the_environment_overrides_the_profile_so_it_is_refused(load, monkeypatch, name):
    monkeypatch.setenv(name, "x")
    with pytest.raises(RuntimeError, match="MODAL_TOKEN"):
        load()
    module = load(is_local=False)  # in a container the variables are Modal's own business
    assert module.app.name == "nanoserve-bench"


def test_the_local_launch_refuses_a_token_in_the_environment_too(world):
    ma = world.ma
    deps = world.deps()
    deps.environ = {"MODAL_TOKEN_ID": "x"}
    remote = Remote(result=ok_result(ma))
    with pytest.raises(ma.RefusedError, match="MODAL_TOKEN"):
        ma.execute(
            ma.JOBS["dry"], remote, deps=deps, commit=COMMIT,
            approved_usd=9.0, profile_ok="", out_dir=str(world.tmp / "out"),
        )  # fmt: skip
    assert remote.calls == [] and not ma.LEDGER.exists()


def test_preflight_and_fetch_refuse_too(ma, monkeypatch):
    for name in ("preflight_gpu", "fetch_assets"):
        install_remote(ma, monkeypatch, name, Remote())
    with pytest.raises(ma.RefusedError):
        ma.preflight(commit=COMMIT)
    with pytest.raises(ma.RefusedError):
        ma.fetch(commit=COMMIT)
    assert not ma.LEDGER.exists()


def test_the_entrypoint_parameters_are_the_ones_the_cli_documents(ma):
    import inspect

    assert list(inspect.signature(ma.main).parameters) == [
        "commit", "plan", "approved_usd", "profile_ok", "out_dir",
    ]  # fmt: skip
    assert list(inspect.signature(ma.preflight).parameters) == [
        "commit", "approved_usd", "profile_ok", "out_dir",
    ]  # fmt: skip
    assert list(inspect.signature(ma.fetch).parameters) == [
        "commit", "approved_usd", "profile_ok",
    ]  # fmt: skip


# --- the local launch: reserve, call, settle or release ------------------------------------------------


@dataclass
class LocalWorld:
    ma: Any
    tmp: Path
    volume: FakeVolume = field(default_factory=lambda: FakeVolume("nanoserve-bench-results"))
    said: list[str] = field(default_factory=list)
    ticks: list[float] = field(default_factory=lambda: [0.0])
    git: tuple[str, bool] = (COMMIT, False)

    def deps(self):
        ma = self.ma
        return ma.Deps(
            ledger=mh.Ledger(ma.LEDGER),
            volume=self.volume,
            active_profile=lambda: "localforindia-10",
            git_state=lambda: self.git,
            clone_url=lambda: REPO_URL,
            say=self.said.append,
            clock=lambda: self.ticks.pop(0) if len(self.ticks) > 1 else self.ticks[0],
            now=lambda: NOW,
            environ={},
        )

    def run(self, kind, remote, **overrides):
        ma = self.ma
        args = {
            "commit": COMMIT,
            "approved_usd": ma.JOBS[kind].estimate_usd + 0.01,
            "profile_ok": "",
            "out_dir": str(self.tmp / "out"),
        }
        args.update(overrides)
        return ma.execute(ma.JOBS[kind], remote, deps=self.deps(), **args)


def ok_result(ma, kind="dry", wall=600.0):
    job = ma.JOBS[kind]
    usd = mh.estimate_cost(wall / 60, gpu=job.gpu, cpu_cores=job.cpu, memory_gib=job.memory_gib)
    return {"ok": True, "errors": [], "wall_seconds": wall, "estimated_usd": usd, "label": None}


@pytest.fixture
def world(ma, tmp_path):
    return LocalWorld(ma, tmp_path)


def test_a_launch_reserves_before_the_call_and_settles_with_the_measured_cost(world):
    ma, seen = world.ma, []

    def remote(label, repo_url, spent_before):
        seen.append((label, repo_url, spent_before, mh.Ledger(ma.LEDGER).spent()))
        return ok_result(ma, wall=600.0)

    result = world.run("dry", remote)
    label, repo_url, spent_before, during = seen[0]
    assert repo_url == REPO_URL and spent_before == 0.0
    assert label == "dry-0123456789-20270102T093000Z"
    assert during == pytest.approx(ma.JOBS["dry"].estimate_usd)  # the reservation is in the file
    ledger = mh.Ledger(ma.LEDGER)
    assert [e.kind for e in ledger.entries()] == ["reserved", "measured"]
    job = ma.JOBS["dry"]
    assert ledger.spent() == pytest.approx(result["estimated_usd"] + job.overhead_usd)
    assert ledger.spent() < during
    assert any(
        "localforindia-10" in line for line in world.said
    )  # the announcement names the profile
    assert any("estimate" in line.lower() for line in world.said)


def test_the_call_gets_the_spend_from_before_the_reservation(world):
    ma = world.ma
    mh.Ledger(ma.LEDGER).append("earlier", 1.0, 0.25)
    spent = []
    world.run("dry", lambda label, url, before: spent.append(before) or ok_result(ma))
    assert spent == [pytest.approx(0.25)]


class InvalidError(Exception):
    """Named like modal.exception.InvalidError: a client-side refusal before anything is scheduled."""


def test_a_client_side_error_before_any_container_releases_the_reservation(world):
    ma = world.ma
    world.volume.files = {
        "some-older-run/started.json": b"{}"
    }  # readable, no directory for the label

    def remote(label, url, before):
        raise InvalidError("Invalid GPU config")

    with pytest.raises(InvalidError):
        world.run("dry", remote)
    ledger = mh.Ledger(ma.LEDGER)
    assert [e.kind for e in ledger.entries()] == ["reserved", "released"]
    assert ledger.spent() == 0.0
    assert "InvalidError" in ledger.entries()[-1].note


@pytest.mark.parametrize(
    "error", [RuntimeError("image build failed"), ConnectionError("down"), OSError("x")]
)
def test_a_missing_volume_directory_is_not_proof_that_nothing_billed(world, error):
    ma = world.ma
    world.volume.files = {"some-older-run/started.json": b"{}"}  # no directory for this label

    def remote(label, url, before):
        raise error

    with pytest.raises(type(error)):
        world.run("dry", remote)
    ledger = mh.Ledger(ma.LEDGER)
    assert [e.kind for e in ledger.entries()] == [
        "reserved"
    ]  # an import crash or a startup hang bills
    assert ledger.spent() == pytest.approx(ma.JOBS["dry"].estimate_usd)


def test_a_whitelisted_error_does_not_release_when_the_volume_shows_a_started_container(world):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    world.volume.files = {f"{label}/started.json": json.dumps({"container_started": True}).encode()}

    def remote(label, url, before):
        raise InvalidError("late")

    with pytest.raises(InvalidError):
        world.run("dry", remote)
    assert [e.kind for e in mh.Ledger(ma.LEDGER).entries()] == ["reserved", "measured"]


def test_a_failure_after_the_container_started_keeps_the_money_counted(world):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    world.volume.files = {
        f"{label}/started.json": json.dumps({"gpu_started": True}).encode(),
        f"{label}/progress.json": json.dumps({"wall_seconds": 300.0}).encode(),
    }
    world.ticks = [0.0, 100.0]  # the local call took 100 s

    def remote(label, url, before):
        raise RuntimeError("the function timed out")

    with pytest.raises(RuntimeError, match="timed out"):
        world.run("dry", remote)
    ledger = mh.Ledger(ma.LEDGER)
    assert [e.kind for e in ledger.entries()] == ["reserved", "measured"]  # settled, not released
    job = ma.JOBS["dry"]
    container = mh.estimate_cost(300 / 60, gpu=True, cpu_cores=job.cpu, memory_gib=job.memory_gib)
    assert ledger.spent() == pytest.approx(
        container + job.overhead_usd
    )  # max(300 s, 100 s) + allowance


def test_a_rerun_is_counted_by_the_local_elapsed_time_not_only_the_last_attempts_wall(world):
    """C1(b): a re-run started a fresh container, whose progress file says little; the local call
    took 18 minutes from launch, and that is what the ledger must hold."""
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    world.volume.files = {
        f"{label}/started.json": json.dumps({"container_started": True}).encode(),
        f"{label}/progress.json": json.dumps({"wall_seconds": 20.0}).encode(),
    }
    world.ticks = [0.0, 1100.0]

    def remote(label, url, before):
        raise RuntimeError("the second attempt refused")

    with pytest.raises(RuntimeError):
        world.run("dry", remote)
    job = ma.JOBS["dry"]
    assert mh.Ledger(ma.LEDGER).spent() == pytest.approx(job.cost_usd(1100.0) + job.overhead_usd)


def test_a_failure_with_no_progress_file_settles_with_the_local_elapsed_time_capped_at_the_plan(
    world,
):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    world.volume.files = {f"{label}/started.json": json.dumps({"gpu_started": True}).encode()}
    world.ticks = [0.0, 10**6]  # a day of waiting (a sleeping laptop): not a day of A100

    def remote(label, url, before):
        raise RuntimeError("lost the connection")

    with pytest.raises(RuntimeError):
        world.run("dry", remote)
    assert mh.Ledger(ma.LEDGER).spent() == pytest.approx(ma.JOBS["dry"].estimate_usd)


def test_a_success_settles_with_the_larger_of_the_containers_and_the_local_time(world):
    ma = world.ma
    world.ticks = [0.0, 1500.0]  # the local call took 25 minutes; the container says 10
    result = world.run("dry", lambda label, url, before: ok_result(ma, wall=600.0))
    job = ma.JOBS["dry"]
    assert mh.Ledger(ma.LEDGER).spent() == pytest.approx(job.cost_usd(1200.0) + job.overhead_usd)
    assert result["label"]  # the local time is capped at the plan's own 20 minutes


def test_a_volume_that_cannot_be_read_keeps_the_reservation(world):
    ma = world.ma
    world.volume.error = OSError("network down")

    def remote(label, url, before):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        world.run("dry", remote)
    ledger = mh.Ledger(ma.LEDGER)
    assert [e.kind for e in ledger.entries()] == ["reserved"]
    assert ledger.spent() == pytest.approx(ma.JOBS["dry"].estimate_usd)
    assert any("reservation" in line for line in world.said)


def test_a_label_directory_without_its_marker_is_not_proof_and_keeps_the_reservation(world):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    world.volume.files = {f"{label}/logs/x.log": b"x"}

    def remote(label, url, before):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        world.run("dry", remote)
    assert [e.kind for e in mh.Ledger(ma.LEDGER).entries()] == ["reserved"]


def test_a_keyboard_interrupt_leaves_the_reservation_untouched(world):
    ma = world.ma

    def remote(label, url, before):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        world.run("dry", remote)
    assert [e.kind for e in mh.Ledger(ma.LEDGER).entries()] == ["reserved"]


def test_a_result_without_a_usable_cost_settles_at_the_reservation(world):
    ma = world.ma
    world.run("dry", lambda label, url, before: {"ok": True, "errors": [], "estimated_usd": "free"})
    assert mh.Ledger(ma.LEDGER).spent() == pytest.approx(ma.JOBS["dry"].estimate_usd)


def test_a_launch_that_does_not_fit_the_cap_reserves_nothing_and_calls_nothing(world):
    ma = world.ma
    mh.Ledger(ma.LEDGER).append("earlier", 1.0, 4.5)
    remote = Remote(result=ok_result(ma))
    with pytest.raises(mh.CapError):
        world.run("dry", remote, approved_usd=9.0)
    assert remote.calls == []
    assert [e.kind for e in mh.Ledger(ma.LEDGER).entries()] == ["spent"]


def test_a_reported_run_from_a_dirty_or_different_tree_is_refused(world):
    ma = world.ma
    remote = Remote(result=ok_result(ma, "reported"))
    for git in [(OTHER_COMMIT, False), (COMMIT, True)]:
        world.git = git
        with pytest.raises(ma.RefusedError, match="local tree"):
            world.run("reported", remote)
    assert remote.calls == [] and not ma.LEDGER.exists()


def test_a_dry_run_from_a_different_tree_only_warns(world):
    ma = world.ma
    world.git = (OTHER_COMMIT, True)
    world.run("dry", lambda label, url, before: ok_result(ma))
    assert any("differs" in line or "not" in line and "tree" in line for line in world.said)


# --- downloading the results ---------------------------------------------------------------------------


def test_results_are_downloaded_outside_bench_results_and_checked_against_the_manifest(world):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    import hashlib

    body = b'{"ok": true}'
    manifest = {
        "files": {"results/a.json": {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}}
    }
    world.volume.files = {
        f"{label}/started.json": b'{"gpu_started": true}',
        f"{label}/results/a.json": body,
        f"{label}/manifest.json": json.dumps(manifest).encode(),
    }
    result = world.run("dry", lambda label, url, before: ok_result(ma))
    out = Path(result["downloaded_to"])
    assert out == world.tmp / "out" / label
    assert (out / "results" / "a.json").read_bytes() == body
    assert result["download_problems"] == []
    assert "bench/results" not in str(out)


def test_a_manifest_mismatch_is_reported(world):
    ma = world.ma
    label = "dry-0123456789-20270102T093000Z"
    manifest = {"files": {"results/a.json": {"size": 3, "sha256": "0" * 64}}}
    world.volume.files = {
        f"{label}/started.json": b"{}",
        f"{label}/results/a.json": b"abc",
        f"{label}/manifest.json": json.dumps(manifest).encode(),
    }
    result = world.run("dry", lambda label, url, before: ok_result(ma))
    assert result["download_problems"] and "sha256" in result["download_problems"][0]


def test_the_output_directory_may_not_be_inside_bench_results(world):
    ma = world.ma
    remote = Remote(result=ok_result(ma))
    with pytest.raises(ma.RefusedError, match="bench/results"):
        world.run("dry", remote, out_dir=str(ROOT / "bench" / "results"))
    with pytest.raises(ma.RefusedError, match="bench/results"):
        world.run("dry", remote, out_dir=str(ROOT / "bench" / "results" / "x" / ".." / "y"))
    assert remote.calls == [] and not ma.LEDGER.exists()


def test_a_volume_path_that_climbs_out_of_the_destination_is_refused(ma, tmp_path):
    volume = FakeVolume("v")
    volume.files = {"run/../../evil": b"x", "run/ok": b"y"}
    with pytest.raises(ValueError, match="outside"):
        ma.download_results(volume, "run", tmp_path / "dest")
    assert not (tmp_path / "evil").exists()


def test_the_default_destination_is_under_artifacts_modal(ma):
    dest = ma.resolve_out_dir("", "dry-x")
    assert dest == ROOT / "artifacts" / "modal" / "results" / "dry-x"


# --- the container side: a world of fakes --------------------------------------------------------------

LOCK = "# uv lock\n"
ENGINE_LINE = "rate 1: 16/16 ok, 100 tok/s, p95 TTFT 50 ms, 20 s\n"


class FakePopen:
    def __init__(self, world, argv, **kwargs):
        self.world, self.argv, self.kwargs = world, argv, kwargs
        self.pid = 1000 + len(world.popens)
        self.returncode = None
        self.killed: list[int] = []
        module = argv[2]
        script = world.scripts.get(module, [ENGINE_LINE, "wrote x.json\n"])
        self.stdout = iter(script)
        self.exit_code = world.exit_codes.get(module, 0)
        world.popens.append(self)
        world.events.append(f"popen {module}")

    def wait(self, timeout=None):
        killed = signal.SIGKILL in self.killed
        if self.pid in self.world.hung and not killed and timeout is not None:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        self.returncode = -9 if killed else self.exit_code
        return self.returncode

    def poll(self):
        return self.returncode


@dataclass
class Completed:
    """``output`` is stdout and stderr together (what the log keeps); ``stdout`` alone is what the
    parsers read. Without an explicit ``stdout`` the two are the same."""

    returncode: int
    output: str
    stdout: str | None = None

    def __post_init__(self):
        if self.stdout is None:
            self.stdout = self.output


def noisy(stdout: str, stderr: str = "UserWarning: something after the result\n") -> Completed:
    """A command whose stdout is right and that also wrote a warning to stderr afterwards."""
    return Completed(0, stdout + stderr, stdout)


class World:
    def __init__(
        self, ma, tmp_path, *, gpu_line=A100_LINE, mem=("30000", "300", "300", "300", "300", "300")
    ):
        self.ma = ma
        self.tmp = tmp_path
        self.events: list[str] = []
        self.commands: list[list[str]] = []
        self.envs: list[dict] = []
        self.popens: list[FakePopen] = []
        self.scripts: dict[str, list[str]] = {}
        self.exit_codes: dict[str, int] = {}
        self.hung: set[int] = set()
        self.kills: list[tuple[int, int]] = []
        self.commits = 0
        self.gpu_line = gpu_line
        self.mem = list(mem)
        self.clone_lock = LOCK
        self.head = COMMIT
        self.dirty = ""
        self.fail: dict[str, Completed] = {}
        self.torch_reports = {}
        self.proc_root = tmp_path / "proc"
        self.proc_root.mkdir(parents=True)
        self.now = 0.0
        self.timeouts: list[float | None] = []
        self.backend = "triton"
        self.health_calls: list[int] = []
        self.health_script: list[Any] = []
        self.ports = iter(range(18000, 18100))
        self.marker_history: list[Any] = []
        self.crash_on: str | None = None
        paths = ma.Paths(
            results=tmp_path / "results",
            assets=tmp_path / "assets",
            work=tmp_path / "work",
            build=tmp_path / "build",
            nanoserve_venv=tmp_path / "nvenv",
            vllm_venv=tmp_path / "vvenv",
        )
        paths.build.mkdir()
        (paths.build / "uv.lock").write_text(LOCK)
        paths.model.mkdir(parents=True)
        (paths.model / "model.safetensors").write_bytes(b"w")
        (paths.model / "config.json").write_text("{}")
        paths.sharegpt.parent.mkdir(parents=True)
        paths.sharegpt.write_bytes(b"[]")
        self.host = ma.Host(
            paths=paths,
            run=self.run,
            popen=lambda argv, **kw: FakePopen(self, argv, **kw),
            persist=self.persist,
            persist_assets=self.persist,
            reload=lambda: self.events.append("reload"),
            health=self.health,
            free_port=lambda: next(self.ports),
            clock=self.clock,
            sleep=self.sleep,
            killpg=lambda pid, sig: self.kills.append((pid, sig)) or self._kill(pid, sig),
            kill_grace_s=0.0,
            proc_root=self.proc_root,
            say=lambda line: self.events.append(f"say {line}"),
        )

    # fakes

    def _kill(self, pid, sig):
        for p in self.popens:
            if p.pid == pid:
                p.killed.append(sig)

    def clock(self):
        self.now += 1.0
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def persist(self):
        self.commits += 1
        self.events.append("persist")
        for run_dir in self.host.paths.results.glob("*"):
            marker = run_dir / "started.json"
            if marker.exists():
                self.marker_history.append(json.loads(marker.read_text())["gpu_started"])
            partial = run_dir / "preflight-partial.json"
            if partial.exists():
                self.events.append(f"partial {len(json.loads(partial.read_text())['checks'])}")

    def health(self, port):
        self.health_calls.append(port)
        if self.health_script:
            return self.health_script.pop(0)
        return {"engine": {"attention_backend": self.backend}, "env": {}}

    def run(self, argv, *, cwd=None, env=None, log=None, timeout=None):
        argv = [str(a) for a in argv]
        self.commands.append(argv)
        self.envs.append(dict(env or {}))
        self.timeouts.append(timeout)
        head = " ".join(argv)
        self.events.append(f"run {head[:70]}")
        if self.crash_on and self.crash_on in head:
            raise SystemExit("killed by the platform")
        for needle, done in self.fail.items():
            if needle in head:
                return done
        if argv[0] == "nvidia-smi" and "name,memory.total" in head:
            return Completed(0, self.gpu_line + "\n")
        if argv[0] == "nvidia-smi" and "memory.used" in head:
            return Completed(0, (self.mem.pop(0) if len(self.mem) > 1 else self.mem[0]) + "\n")
        if argv[:2] == ["git", "clone"]:
            dest = Path(argv[-1])
            dest.mkdir(parents=True)
            (dest / "uv.lock").write_text(self.clone_lock)
            return Completed(0, "")
        if "rev-parse" in argv:
            return Completed(0, self.head + "\n")
        if argv[:2] == ["git", "-C"] and "status" in argv:
            return Completed(0, self.dirty)
        if "-c" in argv and "torch.cuda" in head and "arch_list" in head:
            which = "vllm" if "vvenv" in argv[0] else "nanoserve"
            report = self.torch_reports.get(which) or {
                "torch": "2.15.0+cu132" if which == "nanoserve" else "2.14.0+cu129",
                "cuda": "13.2" if which == "nanoserve" else "12.9",
                "available": True,
                "arch_list": ["sm_75", "sm_80", "sm_90"],
            }
            decoy = 'NANOSERVE_PROBE {"torch": "stderr must not be read"}\n'
            return noisy(f"a stray print\nNANOSERVE_PROBE {json.dumps(report)}\n", decoy)
        if argv[-1] == "--version":
            return noisy(f"INFO importing\n{pins.VLLM_VERSION}\n")
        if "serve_vllm" in head:
            info = {"ready_s": 88.5, "stamp": {"engine": {"dtype": "torch.bfloat16"}}}
            return noisy(f"NANOSERVE_PROBE {json.dumps(info)}\n")
        if " -m pytest " in head:
            return Completed(0, "5 passed\n")
        return Completed(0, "")


@pytest.fixture
def cw(ma, tmp_path):
    return World(ma, tmp_path)


def sweep_popens(world):
    return [p for p in world.popens if p.argv[2] in ("bench.run_ours", "bench.run_vllm")]


def test_the_started_marker_is_the_first_write_and_precedes_every_command(cw):
    ma = cw.ma
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    run_dir = cw.host.paths.results / "dry-a"
    marker = json.loads((run_dir / "started.json").read_text())
    assert marker["gpu_started"] is True and marker["label"] == "dry-a" and marker["kind"] == "dry"
    first_persist = cw.events.index("persist")
    first_command = next(i for i, e in enumerate(cw.events) if e.startswith("run "))
    assert first_persist < first_command  # committed to the Volume before any command ran


def test_a_clean_run_goes_through_the_steps_in_order_and_returns_one_json_result(cw):
    ma = cw.ma
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is True and result["errors"] == []
    json.dumps(result)  # the return value crosses the wire
    kinds = [e for e in cw.events if e.startswith(("run ", "popen "))]
    gpu = next(i for i, e in enumerate(kinds) if "nvidia-smi" in e and "name," in e)
    clone = next(i for i, e in enumerate(kinds) if "git clone" in e)
    install = next(i for i, e in enumerate(kinds) if "pip install" in e)
    sweeps = [i for i, e in enumerate(kinds) if e.startswith("popen")]
    assert gpu < clone < install < min(sweeps)
    engines = [e.split()[1] for e in kinds if e.startswith("popen")]
    assert engines == ["bench.run_ours"] * 2 + ["bench.run_vllm"] * 2
    assert set(result["engines"]) == {"nanoserve", "vllm"}
    assert result["gpu"]["name"] == "NVIDIA A100-SXM4-40GB"
    assert result["estimated_usd"] > 0 and result["wall_seconds"] > 0


def test_each_point_is_committed_and_each_engine_is_committed(cw):
    cw.run_result = cw.ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    # 1 marker + (1 point line + 1 for the engine's end) per sweep... at least one commit per 'rate' line
    assert cw.commits >= 1 + 4  # the marker and the four sweeps' points; engine commits come on top
    assert len(sweep_popens(cw)) == 4


def test_a_wrong_gpu_stops_before_the_clone_and_before_any_sweep(cw, ma):
    cw.gpu_line = A100_80_LINE
    result = ma.run_both_body("reported", COMMIT, REPO_URL, "reported-a", 0.0, cw.host)
    assert result["ok"] is False
    assert any("WrongGpuError" in e and "A100-SXM4-80GB" in e for e in result["errors"])
    assert cw.popens == []
    assert not any("git" in c[0] and "clone" in c for c in cw.commands)
    assert (
        cw.host.paths.results / "reported-a" / "started.json"
    ).exists()  # it did bill: marker kept
    assert result["wall_seconds"] > 0 and result["estimated_usd"] > 0


def test_a_gpu_that_nvidia_smi_cannot_report_stops_the_run(cw, ma):
    cw.gpu_line = "garbage"
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and cw.popens == []


def test_a_spent_budget_stops_the_run_before_the_gpu_probe(cw, ma):
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 4.99, cw.host)
    assert result["ok"] is False and any("CapError" in e for e in result["errors"])
    assert cw.popens == [] and not any(c[0] == "nvidia-smi" for c in cw.commands)


def test_a_lock_that_differs_from_the_images_stops_the_run_before_the_sweeps(cw, ma):
    cw.clone_lock = "# another lock\n"
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and any("uv.lock" in e for e in result["errors"])
    assert cw.popens == []


def test_a_checkout_at_another_commit_or_with_tracked_changes_stops_the_run(cw, ma):
    cw.head = OTHER_COMMIT
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and any("commit" in e for e in result["errors"])
    cw2 = World(ma, cw.tmp / "two")
    cw2.dirty = " M bench/run_ours.py\n"
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw2.host)
    assert result["ok"] is False and any("not clean" in e for e in result["errors"])
    assert cw2.popens == []


def test_the_clone_uses_the_given_url_and_commit_without_a_shell(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    clone = next(c for c in cw.commands if c[:2] == ["git", "clone"])
    assert REPO_URL in clone and clone.index("--") < clone.index(REPO_URL)
    checkout = next(c for c in cw.commands if "checkout" in c)
    assert COMMIT in checkout
    assert all(isinstance(part, str) for c in cw.commands for part in c)
    assert not any(c[0] in ("sh", "bash") for c in cw.commands)
    assert "NANOSERVE_GIT_COMMIT" not in json.dumps(cw.envs)


def test_the_editable_install_is_the_lock_recipe_without_sources_and_deps(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    install = next(c for c in cw.commands if "pip" in c and "-e" in c)
    assert {"--no-sources", "--no-deps"} <= set(install) and install[-2:] == ["-e", "."]
    assert str(cw.host.paths.nanoserve_python) in install


@pytest.mark.parametrize(
    "bad", ["https://evil.example/x.git --upload-pack=x", "-oProxyCommand=x", "ssh://h/x", ""]
)
def test_a_repo_url_that_is_not_a_plain_https_url_is_refused_in_the_container(cw, ma, bad):
    result = ma.run_both_body("dry", COMMIT, bad, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and cw.popens == [] and cw.commands == []


def test_the_nanoserve_environment_is_the_cuda_triton_one_and_nothing_else_is_set(ma):
    env = ma.nanoserve_environment(
        {"PATH": "/bin", "NANOSERVE_GIT_COMMIT": "abc", "NANOSERVE_DEVICE": "cpu"}
    )
    assert env["NANOSERVE_DEVICE"] == "cuda"
    assert env["NANOSERVE_ATTENTION_BACKEND"] == "triton"
    assert env["TRITON_DEFAULT_FP_FUSION"] == "1"
    assert env["NANOSERVE_GPU_MEMORY_UTILIZATION"] == str(pins.GPU_MEMORY_UTILIZATION)
    assert "NANOSERVE_GIT_COMMIT" not in env  # the clone's .git gives the commit and the status
    assert env["HF_HUB_OFFLINE"] == "1" and env["PATH"] == "/bin"
    assert "NANOSERVE_REQUIRE_CUDA" not in env  # that is for test runs
    assert ma.nanoserve_environment({}, for_tests=True)["NANOSERVE_REQUIRE_CUDA"] == "1"


def test_every_sweep_command_parses_with_the_real_parsers(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    plan = mh.sweep_plan("dry")
    seen = set()
    for p in sweep_popens(cw):
        argv, module = p.argv, p.argv[2]
        assert argv[0] == str(cw.host.paths.nanoserve_python)
        if module == "bench.run_ours":
            args = run_ours.build_parser().parse_args(argv[3:])
            run_ours.validate_settings(args)
            assert args.engine == "nanoserve" and args.serve == str(cw.host.paths.model)
        else:
            args = run_vllm.build_parser().parse_args(argv[3:])
            assert args.max_model_len == pins.MAX_MODEL_LEN
            assert args.gpu_memory_utilization == pins.GPU_MEMORY_UTILIZATION
            assert args.venv_python == str(cw.host.paths.vllm_python)
            assert "--max-model-len" in argv and "--gpu-memory-utilization" in argv  # explicit
            assert "--enable-prefix-caching" not in argv and "--enforce-eager" not in argv
        run_dir = cw.host.paths.results / "dry-a"
        assert args.hardware == "NVIDIA A100-SXM4-40GB"
        assert args.model_label == "Qwen/Qwen3-0.6B"
        assert args.tokenizer == str(cw.host.paths.model)
        assert args.out_dir == run_dir / "results"
        assert args.checkpoint_dir == run_dir / "checkpoints"
        assert args.server_log.parent == run_dir / "logs"  # logs outside the clone
        assert str(args.dataset_path) == str(cw.host.paths.sharegpt)
        assert "bench/results" not in " ".join(argv)
        assert args.num_requests == plan.workload(args.workload).num_requests
        seen.add((module, args.workload))
    assert seen == {
        ("bench.run_ours", "sharegpt"), ("bench.run_ours", "fixed_len"),
        ("bench.run_vllm", "sharegpt"), ("bench.run_vllm", "fixed_len"),
    }  # fmt: skip


def test_the_sweeps_run_in_the_clone_and_the_nanoserve_ones_get_the_cuda_environment(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    for p in sweep_popens(cw):
        assert Path(p.kwargs["cwd"]) == cw.host.paths.clone
        assert p.kwargs["start_new_session"] is True
        env = p.kwargs["env"]
        assert "NANOSERVE_GIT_COMMIT" not in env
        if p.argv[2] == "bench.run_ours":
            assert env["NANOSERVE_ATTENTION_BACKEND"] == "triton"
            assert env["NANOSERVE_DEVICE"] == "cuda"
            assert env["TRITON_DEFAULT_FP_FUSION"] == "1"
        else:  # the vLLM baseline is stock: none of nanoserve's or Triton's settings
            assert not [k for k in env if k.startswith("NANOSERVE_")]
            assert "TRITON_DEFAULT_FP_FUSION" not in env


def test_the_vllm_env_json_carries_the_modal_resources_and_the_gpu(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    vllm = next(p for p in cw.popens if p.argv[2] == "bench.run_vllm")
    env_json = Path(vllm.argv[vllm.argv.index("--env-json") + 1])
    data = json.loads(env_json.read_text())
    assert data["cpu"] == 8 and data["memory_mib"] == 32768
    assert data["gpu_name"] == "NVIDIA A100-SXM4-40GB" and data["gpu_memory_mib"] == 40960
    assert data["driver"] == "580.95.05"
    assert not {"vllm", "torch", "torch_cuda"} & set(data)  # the runner measures those itself
    assert env_json.parent == cw.host.paths.results / "dry-a"


def test_a_failed_nanoserve_sweep_does_not_start_vllm_and_the_first_results_are_kept(cw, ma):
    cw.exit_codes["bench.run_ours"] = 3
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False
    assert [p.argv[2] for p in cw.popens] == ["bench.run_ours"]
    assert (cw.host.paths.results / "dry-a" / "manifest.json").exists()
    assert result["engines"]["nanoserve"]["ok"] is False


def test_a_stuck_server_group_is_signalled_term_then_kill_and_the_run_aborts_before_vllm(cw, ma):
    stray = cw.proc_root / "4242"
    stray.mkdir()
    (stray / "cmdline").write_bytes(b"/x/python\0-m\0nanoserve.server.api\0")
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False
    assert any("still alive" in e for e in result["errors"])
    assert [p.argv[2] for p in cw.popens] == ["bench.run_ours"] * 2  # vLLM never started
    assert (4242, signal.SIGKILL) in cw.kills  # a server left behind by the runner is killed


def test_the_gpu_memory_still_held_aborts_before_vllm(ma, tmp_path):
    world = World(ma, tmp_path, mem=("30000",))  # never falls
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, world.host)
    assert result["ok"] is False and any("30000" in e for e in result["errors"])
    assert [p.argv[2] for p in world.popens] == ["bench.run_ours"] * 2


def test_the_process_runner_signals_term_then_kill_and_reaps(cw, ma):
    proc = FakePopen(cw, ["py", "-m", "bench.run_ours"])
    cw.hung.add(proc.pid)  # ignores SIGTERM: wait() times out until killed
    ma.terminate_group(cw.host, proc)
    assert cw.kills == [(proc.pid, signal.SIGTERM), (proc.pid, signal.SIGKILL)]
    assert proc.returncode == -9


def test_find_processes_reads_the_command_lines_under_proc(tmp_path, ma):
    for pid, cmd in ((11, b"a\0nanoserve.server.api\0"), (12, b"b\0other\0"), (13, b"")):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(cmd)
    (tmp_path / "self").mkdir()
    assert ma.find_processes("nanoserve.server.api", tmp_path) == [11]


def test_memory_used_is_read_from_nvidia_smi_and_an_unreadable_reading_raises(ma):
    assert ma.parse_memory_used("  1234 \n") == 1234.0
    for bad in ("", "n/a", "12\n34\n", "-5"):
        with pytest.raises(ValueError, match="memory"):
            ma.parse_memory_used(bad)


def test_the_returned_result_and_the_volume_files_match_the_manifest(cw, ma):
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    run_dir = cw.host.paths.results / "dry-a"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert {"started.json", "env.json", "outcome.json"} <= set(manifest["files"])
    import hashlib

    for name, info in manifest["files"].items():
        data = (run_dir / name).read_bytes()
        assert info == {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert "manifest.json" not in manifest["files"]
    assert result["manifest_files"] == len(manifest["files"])


# --- the preflight -----------------------------------------------------------------------------------


def test_the_preflight_runs_every_check_of_visit_a_in_order(cw, ma):
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is True, result["errors"]
    json.dumps(result)
    names = [c["name"] for c in result["checks"]]
    assert names == [
        "gpu", "nvidia-smi", "checkout", "torch-nanoserve", "torch-vllm", "vllm-version",
        "tests-cuda", "tests-parity-qwen3", "vllm-ready", "gpu-freed",
    ]  # fmt: skip
    assert all(c["ok"] for c in result["checks"])
    assert result["vllm_ready_s"] == 88.5
    assert result["wall_seconds"] > 0 and result["estimated_usd"] > 0


def test_the_preflight_test_runs_require_cuda_and_use_the_lock_recipe_env(cw, ma):
    ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    pytests = [(c, e) for c, e in zip(cw.commands, cw.envs, strict=True) if "pytest" in c]
    assert len(pytests) == 2
    for command, env in pytests:
        assert env["NANOSERVE_REQUIRE_CUDA"] == "1" and env["TRITON_DEFAULT_FP_FUSION"] == "1"
        assert env["NANOSERVE_DEVICE"] == "cuda" and env["NANOSERVE_ATTENTION_BACKEND"] == "triton"
        assert "-o" in command and "junit_family=xunit1" in command
        assert any(a.startswith("--junitxml=") for a in command)
    first, second = (c[c.index("pytest") + 1 :] for c, _ in pytests)
    assert first[:2] == ["-m", "cuda and not parity"]
    assert second[:2] == ["-m", "cuda and parity"] and second[2:4] == ["-k", "qwen3"]


def test_the_preflight_links_the_model_into_the_clone_for_the_parity_cases(cw, ma):
    ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    link = cw.host.paths.clone / "models" / "Qwen__Qwen3-0.6B"
    assert link.is_symlink() and link.resolve() == cw.host.paths.model.resolve()


def test_the_preflight_records_the_measure_properties_of_the_junit_files(cw, ma):
    junit = """<testsuite><testcase name="t"><properties>
      <property name="measure_hf_bf16_qwen3" value="0.125"/><property name="other" value="1"/>
      </properties></testcase></testsuite>"""

    original = cw.run

    def run(argv, **kw):
        for a in argv:
            if str(a).startswith("--junitxml="):
                Path(str(a).split("=", 1)[1]).write_text(junit)
        return original(argv, **kw)

    cw.host = ma.Host(**{**cw.host.__dict__, "run": run})
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["measures"] == {"measure_hf_bf16_qwen3": "0.125"}


@pytest.mark.parametrize(
    ("which", "report", "failing"),
    [
        ("nanoserve", {"torch": "2.15.0+cu132", "cuda": "13.2", "available": False, "arch_list": ["sm_80"]}, "torch-nanoserve"),
        ("nanoserve", {"torch": "2.15.0+cu132", "cuda": "13.2", "available": True, "arch_list": ["sm_75"]}, "torch-nanoserve"),
        ("nanoserve", {"torch": "2.15.0+cpu", "cuda": None, "available": False, "arch_list": []}, "torch-nanoserve"),
        ("vllm", {"torch": "2.14.0", "cuda": "12.9", "available": False, "arch_list": ["sm_80"]}, "torch-vllm"),
        ("vllm", {"torch": "2.13.0", "cuda": "12.9", "available": True, "arch_list": ["sm_80"]}, "torch-vllm"),
    ],
)  # fmt: skip
def test_the_preflight_stops_at_the_first_failed_check_and_runs_nothing_after_it(
    cw, ma, which, report, failing
):
    cw.torch_reports[which] = report
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is False
    assert [c["name"] for c in result["checks"]][-1] == failing
    assert result["checks"][-1]["ok"] is False
    assert not any("pytest" in c for c in cw.commands)
    assert not any("serve_vllm" in " ".join(c) for c in cw.commands)


def test_the_preflight_stops_on_a_wrong_gpu_before_the_checkout(cw, ma):
    cw.gpu_line = A100_80_LINE
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is False and [c["name"] for c in result["checks"]] == ["gpu"]
    assert not any(c[:2] == ["git", "clone"] for c in cw.commands)


def test_the_preflight_stops_on_a_failing_test_run(cw, ma):
    cw.fail[" -m pytest "] = Completed(1, "1 failed\n")
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is False and result["checks"][-1]["name"] == "tests-cuda"
    assert not any("serve_vllm" in " ".join(c) for c in cw.commands)


def test_the_preflight_stops_on_a_wrong_vllm_version(cw, ma):
    cw.fail["--version"] = Completed(0, "0.35.1\n")
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is False and result["checks"][-1]["name"] == "vllm-version"


def test_the_preflight_fails_when_the_gpu_is_not_freed_after_vllm(ma, tmp_path):
    world = World(ma, tmp_path, mem=("30000",))  # never falls
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", world.host)
    assert result["ok"] is False and result["checks"][-1]["name"] == "gpu-freed"


def test_the_preflight_command_for_vllm_uses_the_pinned_settings_in_its_venv(cw, ma):
    ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    ready = next(c for c in cw.commands if "serve_vllm" in " ".join(c))
    assert ready[0] == str(cw.host.paths.nanoserve_python) and ready[1] == "-c"
    assert str(cw.host.paths.vllm_python) in ready
    assert str(pins.MAX_MODEL_LEN) in ready and str(pins.GPU_MEMORY_UTILIZATION) in ready


# --- fetch_assets --------------------------------------------------------------------------------------


def test_fetch_downloads_the_ungated_model_and_the_pinned_dataset_and_commits(cw, ma):
    result = ma.fetch_assets_body(COMMIT, REPO_URL, cw.host)
    joined = [" ".join(c) for c in cw.commands]
    assert any("scripts/download_model.py" in j and "Qwen/Qwen3-0.6B" in j for j in joined)
    assert any("download_sharegpt" in j or "hf_hub_download" in j for j in joined)
    assert cw.commits >= 1
    assert result["ok"] is True
    json.dumps(result)


def test_fetch_gives_the_download_no_credentials(cw, ma):
    ma.fetch_assets_body(COMMIT, REPO_URL, cw.host)
    ambient = set(os.environ)
    for env in cw.envs:  # what the code adds to the environment names no credential
        added = set(env) - ambient
        assert not [k for k in added if "TOKEN" in k.upper() or "KEY" in k.upper()]


# --- the runbook -----------------------------------------------------------------------------------------


def test_the_runbook_names_the_exact_commands():
    text = SOURCE.read_text(encoding="utf-8")
    doc = text.split('"""', 2)[1]
    for command in (
        "modal profile current",
        "modal run bench/modal_app.py::fetch",
        "modal run bench/modal_app.py::preflight",
        "modal run bench/modal_app.py::main",
        "modal volume ls nanoserve-bench-results",
        "modal volume get nanoserve-bench-results",
        "modal app list",
        "modal container list",
        "--approved-usd",
    ):
        assert command in doc, command
    assert "localforindia-10" in doc


def test_the_cli_names_in_the_runbook_are_the_entrypoints_and_flags_of_the_module(ma):
    import inspect

    for name in ("main", "preflight", "fetch"):
        assert name in ma.app.entrypoints
    for name in ("approved_usd", "profile_ok", "commit"):
        assert name in inspect.signature(ma.main).parameters


def test_no_test_module_is_imported_by_this_one():
    text = Path(__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+tests[\s.]", text, re.MULTILINE)


def test_the_sharegpt_file_name_is_the_pinned_one(ma):
    from bench.workloads import sharegpt

    assert ma.SHAREGPT_FILE == sharegpt.SHAREGPT_FILE
    assert ma.MODEL_DIR_NAME == "Qwen__Qwen3-0.6B"


def test_fetch_fails_when_the_model_directory_is_empty(cw, ma):
    for f in cw.host.paths.model.iterdir():
        f.unlink()
    result = ma.fetch_assets_body(COMMIT, REPO_URL, cw.host)
    assert result["ok"] is False and any("safetensors" in e for e in result["errors"])


# =====================================================================================================
# Fix round 1 (review of 443a88d): C1 re-runs, I1 to I8, and two surviving mutants
# =====================================================================================================

# --- C1: a re-run of the same label must cost one container start, not a second run ---------------


def test_the_first_attempt_writes_the_marker_with_gpu_started_false_then_true(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host, approved_usd=2.0)
    assert cw.marker_history[0] is False  # committed before the GPU probe ran
    assert cw.marker_history[-1] is True  # committed once a GPU was seen
    marker = json.loads((cw.host.paths.results / "dry-a" / "started.json").read_text())
    assert marker["attempt"] == 1 and marker["approved_usd"] == 2.0
    assert cw.events.index("reload") < cw.events.index("persist")  # the Volume is reloaded first


def test_a_second_attempt_of_the_same_label_is_refused_before_any_work(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    commands, popens = len(cw.commands), len(cw.popens)
    with pytest.raises(ma.AttemptError, match="attempt 2"):
        ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)  # what a re-submit does
    assert (len(cw.commands), len(cw.popens)) == (commands, popens)  # not even the GPU probe
    run_dir = cw.host.paths.results / "dry-a"
    assert json.loads((run_dir / "started-attempt-2.json").read_text())["attempt"] == 2
    assert cw.events[-1] == "persist"  # the evidence of the re-run is committed


def test_a_third_attempt_is_numbered_three(cw, ma):
    ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    for number in (2, 3):
        with pytest.raises(ma.AttemptError, match=f"attempt {number}"):
            ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert len(list((cw.host.paths.results / "preflight-a").glob("started-attempt-*.json"))) == 2


@pytest.mark.parametrize("body", ["run_both", "preflight", "fetch"])
def test_a_marker_left_by_a_preempted_attempt_stops_every_paid_body(cw, ma, body):
    run_dir = cw.host.paths.results / "x-a"
    run_dir.mkdir(parents=True)
    (run_dir / "started.json").write_text(json.dumps({"gpu_started": True, "attempt": 1}))
    calls = {
        "run_both": lambda: ma.run_both_body("dry", COMMIT, REPO_URL, "x-a", 0.0, cw.host),
        "preflight": lambda: ma.preflight_body(COMMIT, REPO_URL, "x-a", cw.host),
        "fetch": lambda: ma.fetch_assets_body(COMMIT, REPO_URL, cw.host, label="x-a"),
    }
    with pytest.raises(ma.AttemptError):
        calls[body]()
    assert cw.commands == [] and cw.popens == []


# --- I2: a direct call of a paid function states an approval and a token -------------------------------


def test_the_launch_token_is_deterministic_and_depends_on_every_part(ma):
    token = ma.launch_token("dry", COMMIT, "dry-a", 1.5)
    assert token == ma.launch_token("dry", COMMIT, "dry-a", 1.5) and len(token) >= 16
    assert token != ma.launch_token("reported", COMMIT, "dry-a", 1.5)
    assert token != ma.launch_token("dry", OTHER_COMMIT, "dry-a", 1.5)
    assert token != ma.launch_token("dry", COMMIT, "dry-b", 1.5)
    assert token != ma.launch_token("dry", COMMIT, "dry-a", 1.6)


@pytest.mark.parametrize(
    "name", ["fetch_assets", "preflight_gpu", "run_both_dry", "run_both_reported"]
)
def test_a_direct_call_without_the_token_is_refused_before_anything_starts(
    ma, name, cw, monkeypatch
):
    fn = ma.app.functions[name].raw_f
    monkeypatch.setattr(ma, "Host", lambda: pytest.fail("a Host was built: work started"))
    args = [COMMIT, REPO_URL, "x-a"] + ([0.0] if name.startswith("run_both") else [])
    with pytest.raises(ma.RefusedError, match="launch_token"):
        fn(*args, approved_usd=9.0, launch_token="")
    with pytest.raises(ma.RefusedError, match="launch_token"):
        fn(*args, approved_usd=9.0, launch_token="0" * 20)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("fetch_assets", "fetch"),
        ("preflight_gpu", "preflight"),
        ("run_both_dry", "dry"),
        ("run_both_reported", "reported"),
    ],
)
def test_a_valid_token_with_an_approval_below_the_functions_own_estimate_is_refused(
    ma, name, kind, monkeypatch
):
    fn = ma.app.functions[name].raw_f
    monkeypatch.setattr(ma, "Host", lambda: pytest.fail("a Host was built: work started"))
    approved = ma.JOBS[kind].estimate_usd - 0.01
    token = ma.launch_token(kind, COMMIT, "x-a", approved)
    args = [COMMIT, REPO_URL, "x-a"] + ([0.0] if name.startswith("run_both") else [])
    with pytest.raises(ma.RefusedError, match="below"):
        fn(*args, approved_usd=approved, launch_token=token)


def test_the_entrypoints_hand_the_functions_the_approval_and_its_token(ma, monkeypatch):
    seen = {}

    def remote(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs

    for name in ("fetch_assets", "preflight_gpu", "run_both_dry"):
        install_remote(ma, monkeypatch, name, remote)
    for kind, name in (
        ("dry", "run_both_dry"),
        ("preflight", "preflight_gpu"),
        ("fetch", "fetch_assets"),
    ):
        ma.remote_call(kind, COMMIT, 3.0)("dry-lab", REPO_URL, 0.25)
        args = seen["args"]
        assert args[:3] == (COMMIT, REPO_URL, "dry-lab")
        assert seen["kwargs"]["approved_usd"] == 3.0
        assert seen["kwargs"]["launch_token"] == ma.launch_token(kind, COMMIT, "dry-lab", 3.0)
        if kind == "dry":
            assert args[3] == 0.25  # the spend before the reservation


# --- I3: the backend is checked on /health before the sweep --------------------------------------------


def test_the_triton_backend_is_checked_on_health_before_each_nanoserve_sweep_and_not_vllms(cw, ma):
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert len(cw.health_calls) == 2  # the two nanoserve sweeps; the vLLM runner has no such check
    ours = [p for p in cw.popens if p.argv[2] == "bench.run_ours"]
    for p in ours:
        port = int(p.argv[p.argv.index("--port") + 1])
        assert port in cw.health_calls  # the port the server was told to listen on
    check = json.loads(
        (cw.host.paths.results / "dry-a" / "backend-check-sharegpt.json").read_text()
    )
    assert check["attention_backend"] == "triton"


def test_a_server_that_reports_another_backend_stops_the_sweep_and_the_run(cw, ma):
    cw.backend = "reference"
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False
    assert any("attention_backend" in e and "reference" in e for e in result["errors"])
    assert [p.argv[2] for p in cw.popens] == ["bench.run_ours"]  # no second sweep, no vLLM
    assert (cw.popens[0].pid, signal.SIGTERM) in cw.kills  # the group was stopped at once
    check = json.loads(
        (cw.host.paths.results / "dry-a" / "backend-check-sharegpt.json").read_text()
    )
    assert check["attention_backend"] == "reference"  # the error is on the Volume, committed


def test_the_runner_waits_for_health_and_gives_up_when_it_never_answers(cw, ma):
    cw.health_script = [None, None, {"engine": {"attention_backend": "triton"}}]
    ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert len(cw.health_calls) >= 4  # three polls for the first sweep, then the second's
    cw2 = World(ma, cw.tmp / "never")
    cw2.health = lambda port: None
    cw2.host.health = cw2.health
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw2.host)
    assert result["ok"] is False and any("/health" in e for e in result["errors"])
    assert [p.argv[2] for p in cw2.popens] == ["bench.run_ours"]


def test_a_health_answer_without_an_engine_stamp_is_not_a_triton_answer(cw, ma):
    cw.health_script = [{"status": "ok"}]
    result = ma.run_both_body("dry", COMMIT, REPO_URL, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and any("attention_backend" in e for e in result["errors"])


# --- I4: startup timeout -------------------------------------------------------------------------------


def test_the_paid_functions_bound_their_startup_separately(ma):
    for name, fn in ma.app.functions.items():
        assert fn.kwargs["startup_timeout"] == 300 < fn.kwargs["timeout"], name


# --- I6: the ledger lives outside every checkout ---------------------------------------------------------


def test_the_default_ledger_is_in_the_home_directory_and_the_override_needs_the_test_flag(
    ma, monkeypatch, tmp_path
):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("NANOSERVE_MODAL_TESTING", raising=False)
    monkeypatch.setenv("NANOSERVE_MODAL_LEDGER", str(tmp_path / "elsewhere.json"))  # ignored
    path = ma.ledger_path()
    assert path == home / ".nanoserve" / "modal-ledger.json" and path.is_absolute()
    assert ROOT not in path.parents and not path.is_relative_to(ma.REPO_ROOT)
    monkeypatch.setenv("NANOSERVE_MODAL_TESTING", "1")
    assert ma.ledger_path() == tmp_path / "elsewhere.json"


def test_the_ledger_directory_is_private_and_the_file_too(ma, monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("NANOSERVE_MODAL_TESTING", raising=False)
    path = ma.ledger_path()
    assert (home / ".nanoserve").stat().st_mode & 0o777 == 0o700
    mh.Ledger(path).reserve("a", 0.5)
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_second_checkout_sees_the_same_ledger(load, monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("NANOSERVE_MODAL_TESTING", raising=False)
    monkeypatch.delenv("NANOSERVE_MODAL_LEDGER", raising=False)
    (tmp_path / "other" / "bench").mkdir(parents=True)
    other = tmp_path / "other" / "bench" / "modal_app.py"
    other.write_text(SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    first = load()
    mh.Ledger(first.ledger_path()).reserve("dry-x", 1.0)
    second = load(source=other)  # a fresh clone elsewhere
    assert second.REPO_ROOT != first.REPO_ROOT
    assert second.ledger_path() == first.ledger_path()
    assert mh.Ledger(second.ledger_path()).spent() == pytest.approx(1.0)
    assert second.app.functions["run_both_reported"].kwargs["timeout"] == second.JOBS[
        "reported"
    ].timeout_s(4.0)  # and the timeouts see the spend


# --- I7: the preflight commits as it goes and its timeout covers its inner bounds -------------------------


def test_the_preflight_timeout_covers_the_sum_of_its_inner_bounds(ma):
    bounds = ma.PREFLIGHT_BOUNDS_S
    assert sum(bounds.values()) <= ma.JOBS["preflight"].max_minutes * 60
    assert ma.app.functions["preflight_gpu"].kwargs["timeout"] >= sum(bounds.values())


def test_every_command_of_the_preflight_has_a_bound_and_the_bounds_fit_the_timeout(cw, ma):
    ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert None not in cw.timeouts
    waits = mh.FREE_TIMEOUT_S  # the polling loop of the last check is bounded by this
    assert sum(cw.timeouts) + waits <= ma.JOBS["preflight"].max_minutes * 60


def test_the_preflight_commits_after_every_check(cw, ma):
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    partials = [e for e in cw.events if e.startswith("partial ")]
    assert [int(e.split()[1]) for e in partials][:10] == list(range(1, 11))  # one per check
    assert cw.events.index("partial 1") < cw.events.index("partial 2")
    assert result["ok"] is True


def test_a_preflight_killed_in_the_middle_leaves_its_checks_on_the_volume(cw, ma):
    cw.crash_on = " -m pytest "
    with pytest.raises(SystemExit):
        ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    partial = json.loads(
        (cw.host.paths.results / "preflight-a" / "preflight-partial.json").read_text()
    )
    assert [c["name"] for c in partial["checks"]] == [
        "gpu", "nvidia-smi", "checkout", "torch-nanoserve", "torch-vllm", "vllm-version",
    ]  # fmt: skip
    assert cw.events[-2:] != ["persist", "persist"] or cw.commits >= 7
    last_partial = max(i for i, e in enumerate(cw.events) if e.startswith("partial "))
    assert cw.events[last_partial] == "partial 6"  # committed at the 6th check, before the crash


# --- I8: parsers read stdout only, behind a marker -----------------------------------------------------------


def test_the_torch_probe_survives_noise_on_both_streams(cw, ma):
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert (
        result["ok"] is True
    )  # the fake prints a stray line before the marker and warns on stderr after


def test_vllm_version_is_found_among_noisy_output(cw, ma):
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    check = next(c for c in result["checks"] if c["name"] == "vllm-version")
    assert check["ok"] and check["version"] == pins.VLLM_VERSION


def test_a_probe_with_no_marker_line_fails_the_check_with_what_was_printed(cw, ma):
    cw.fail["arch_list"] = Completed(0, "warning only\n", "warning only\n")
    result = ma.preflight_body(COMMIT, REPO_URL, "preflight-a", cw.host)
    assert result["ok"] is False and result["checks"][-1]["name"] == "torch-nanoserve"


def test_the_marker_parser_takes_the_last_marker_line_and_ignores_the_rest(ma):
    text = 'x\nNANOSERVE_PROBE {"a": 1}\n{"b": 2}\nNANOSERVE_PROBE {"a": 3}\nwarn {"c": 4}\n'
    assert ma.parse_probe(text) == {"a": 3}
    assert ma.parse_probe("NANOSERVE_PROBE not json\n") is None
    assert ma.parse_probe("nothing\n") is None
    assert ma.parse_probe("NANOSERVE_PROBE [1]\n") is None  # an object, not a list


def test_the_real_run_command_keeps_stdout_apart_from_stderr(ma, tmp_path):
    done = ma.run_command(
        [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"]
    )
    assert done.stdout.strip() == "out" and "err" in done.output and "out" in done.output


# --- minors: the two surviving mutants and the notes ------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "https://github.com/o/r.git extra",
        "https://github.com/o/r.git\nrm -rf x",
        "https://github.com/o/r.git/",
    ],
)
def test_a_url_with_text_after_the_git_suffix_is_refused_in_the_container(cw, ma, bad):
    result = ma.run_both_body("dry", COMMIT, bad, "dry-a", 0.0, cw.host)
    assert result["ok"] is False and cw.commands == []


def test_the_local_clone_url_check_rejects_text_after_the_suffix(ma, monkeypatch):
    from scripts import repo_url

    # the pattern is anchored with ``$``, which also matches before a final newline: only
    # ``fullmatch`` refuses that one
    for bad in ("https://github.com/o/r.git extra", "https://github.com/o/r.git\n"):
        monkeypatch.setattr(repo_url, "origin_clone_url", lambda root, bad=bad: bad)
        with pytest.raises(ma.RefusedError, match="plain https"):
            ma.origin_clone_url()
    monkeypatch.setattr(repo_url, "origin_clone_url", lambda root: REPO_URL)
    assert ma.origin_clone_url() == REPO_URL


def test_the_runbook_tells_how_to_read_a_rerun_and_what_not_to_do():
    doc = SOURCE.read_text(encoding="utf-8").split('"""', 2)[1]
    assert "started-attempt" in doc and "re-run" in doc
    assert "modal container list" in doc and "nothing" in doc
    assert "--detach" in doc
    assert "MODAL_TOKEN" in doc


# =====================================================================================================
# Fix round 2: the image chain must be valid Dockerfile and shell text (the first `fetch` failed the
# build with "could not parse Dockerfile ... expected EOI, comment, from, arg, label, run ...")
# =====================================================================================================

DOCKERFILE_INSTRUCTION = re.compile(
    r"^(FROM|ARG|LABEL|RUN|ENTRYPOINT|CMD|COPY|ENV|ADD|WORKDIR|USER|EXPOSE|VOLUME|SHELL|HEALTHCHECK"
    r"|ONBUILD|STOPSIGNAL|MAINTAINER)\b|^#"
)


def image_layers(image) -> list[list[str]]:
    """The Dockerfile lines of each layer, the way the client 1.6.4 writes them: ``FROM base`` and one
    ``RUN <command>`` per ``run_commands`` command (modal/_image.py ``run_commands``), one ``ENV k=v``
    per variable, ``COPY`` for a file copied into a layer. The packages of ``apt_install`` and
    ``pip_install`` are rendered by Modal itself (checked by name below); ``debian_slim`` and the
    local source mount add no line of ours."""
    layers: list[list[str]] = []
    for name, args, kwargs in image.ops:
        if name == "run_commands":
            layers.append(["FROM base", *[f"RUN {cmd}" for cmd in args]])
        elif name == "env":
            layers.append(["FROM base", *[f"ENV {k}={v}" for k, v in args[0].items()]])
        elif name == "add_local_file" and kwargs.get("copy"):
            layers.append(["FROM base", "COPY . /"])
    return layers


def dockerfile_problems(text: str) -> list[str]:
    """Lines that are neither an instruction, a comment, a blank line nor the continuation of a
    line that ends in a backslash."""
    problems, continued = [], False
    for number, line in enumerate(text.splitlines(), start=1):
        if continued or not line.strip():
            continued = line.rstrip().endswith("\\")
            continue
        if not DOCKERFILE_INSTRUCTION.match(line):
            problems.append(f"line {number}: {line[:60]!r}")
        continued = line.rstrip().endswith("\\")
    return problems


def test_the_rendered_layer_that_failed_the_first_build_had_a_lone_quote_on_line_11():
    """The reproduction of the failure, on the text the client rendered for commit 1598870."""
    broken = """FROM base
RUN uv venv --python 3.12 /opt/nanoserve-venv
RUN cd /opt/build && uv export --frozen
RUN test -s /opt/build/requirements.txt
RUN uv pip install --python /opt/nanoserve-venv/bin/python -r /opt/build/requirements.txt
RUN uv pip install --python /opt/nanoserve-venv/bin/python torch==2.15.0
RUN /opt/nanoserve-venv/bin/python -c 'import torch
assert torch.version.cuda is not None, "torch is not a CUDA build"
assert "sm_80" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
assert torch.__version__ == "2.15.0+cu132", torch.__version__
'"""
    problems = dockerfile_problems(broken)
    assert problems and problems[-1].startswith('line 11: "\'"')  # the parser's "11:1 '"


def test_no_run_command_and_no_env_value_holds_a_newline(ma):
    for name, args, kwargs in ma.image.ops:
        if name == "run_commands":
            for command in args:
                assert "\n" not in command and "\r" not in command, command[:80]
        if name == "env":
            assert all("\n" not in f"{k}{v}" for k, v in args[0].items())
    for command in ma.image_commands():
        assert command == command.strip() and command


def test_every_line_of_the_rendered_dockerfile_is_an_instruction_or_a_continuation(ma):
    layers = image_layers(ma.image)
    assert len(layers) >= 3
    for lines in layers:
        assert lines[0] == "FROM base"
        assert dockerfile_problems("\n".join(lines)) == []
    run_lines = [line for lines in layers for line in lines if line.startswith("RUN ")]
    assert len(run_lines) == len(ma.image_commands())  # one RUN per command, none split


def test_every_run_command_is_valid_shell_syntax_checked_not_run(ma):
    for command in ma.image_commands():
        done = subprocess.run(
            ["bash", "-n", "-c", command], capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, (command[:100], done.stderr)


def test_the_python_checks_of_the_build_are_valid_single_line_python(ma):
    import ast

    for check in (ma.NANOSERVE_BUILD_CHECK, ma.VLLM_BUILD_CHECK):
        assert "\n" not in check
        ast.parse(check)  # the statements, separated by ';'
    command = next(c for c in ma.image_commands() if "torch.version.cuda" in c)
    assert shlex.split(command)[1:3] == ["-c", ma.NANOSERVE_BUILD_CHECK]  # one quoted argument


def test_the_package_names_of_the_apt_and_pip_steps_are_plain_specs(ma):
    for name, args, _ in ma.image.ops:
        if name == "apt_install":
            assert all(re.fullmatch(r"[a-z0-9][a-z0-9.+-]*", pkg) for pkg in args)
        if name == "pip_install":
            assert all(re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][0-9.]*", pkg) for pkg in args)


def test_the_uv_export_step_runs_offline_on_the_real_lock_and_leaves_no_torch_pin(ma, tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH")
    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    (tmp_path / "uv.lock").write_bytes((ROOT / "uv.lock").read_bytes())
    export = next(c for c in ma.image_commands() if "uv export" in c)
    command = export.replace(ma.BUILD_DIR, str(tmp_path)).replace(
        "uv export", "uv export --offline"
    )
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    lines = (tmp_path / "requirements.txt").read_text().splitlines()
    assert any(line.startswith("fastapi==") for line in lines)
    assert any(line.startswith("triton==") for line in lines)  # the triton extra
    assert not any(line.startswith("torch==") for line in lines)  # torch comes from the cu132 index
    assert not any(line.startswith("-") for line in lines)  # no index option the install would obey


MODAL_TOOL_PYTHON = Path.home() / ".local" / "share" / "uv" / "tools" / "modal" / "bin" / "python"


@pytest.mark.skipif(not MODAL_TOOL_PYTHON.exists(), reason="the Modal client tool is not installed")
@pytest.mark.parametrize("builder_version", ["2025.06", "2026.10"])
def test_the_real_clients_rendering_of_the_image_is_valid_dockerfile_text(
    tmp_path, builder_version
):
    """Runs scripts/render_modal_image.py with the installed client in a subprocess: no Modal API
    call, and no credentials (a nonexistent config file, the expected profile by name)."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "MODAL_CONFIG_PATH": str(tmp_path / "none.toml"),
        "MODAL_PROFILE": "localforindia-10",
        "NANOSERVE_MODAL_TESTING": "1",
        "NANOSERVE_MODAL_LEDGER": str(tmp_path / "ledger.json"),
    }
    done = subprocess.run(
        [str(MODAL_TOOL_PYTHON), str(ROOT / "scripts" / "render_modal_image.py"), builder_version],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-800:]
    text = "\n".join(line for line in done.stdout.splitlines() if not line.startswith("#---"))
    assert "RUN uv venv --python 3.12 /opt/nanoserve-venv" in text
    assert dockerfile_problems(text) == []
