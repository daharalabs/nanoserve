"""scripts/kaggle_run.py on the Mac: no network, no real Kaggle CLI, no real clock.

``kaggle_run.run`` is replaced by a scripted fake, and ``clock`` and ``sleep`` by a fake clock.
"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import kaggle_run
from scripts.record_golden import dtype_name
from tests.golden_helpers import T4_DTYPE

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "feat/16-triton-decode"
SLUG = "feat-16-triton-decode-cuda"
SHA = "a" * 40
OTHER_SHA = "b" * 40
KERNEL_ID = f"u/nanoserve-{SLUG}"


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def log_text(nonce: str, commit: str = SHA, code: int | None = 0, exit_nonce: str | None = None):
    lines = [f"NANOSERVE_KAGGLE_RUN={nonce} COMMIT={commit}", "[run] output"]
    if code is not None:
        lines.append(f"NANOSERVE_KAGGLE_EXIT={code} NONCE={exit_nonce or nonce}")
    return "\n".join(lines) + "\n"


def junit_text(value: str) -> str:
    return (
        '<testsuites><testsuite name="pytest"><testcase name="t">'
        f'<properties><property name="measure_kernel_fp16" value="{value}"/></properties>'
        "</testcase></testsuite></testsuites>"
    )


class FakeKaggle:
    """A scripted ``run``: git answers, then the Kaggle CLI's push, status and output."""

    def __init__(
        self,
        *,
        statuses=("running", "complete"),
        remote=SHA,
        head=SHA,
        exit_code: int | None = 0,
        log_nonce: str | None = None,
        log_commit: str = SHA,
        exit_nonce: str | None = None,
        push_code: int = 0,
        push_stderr: str = "",
        junit: str | None = None,
        status_style: str = 'has status "{}"',
    ) -> None:
        self.statuses = list(statuses)
        self.remote, self.head = remote, head
        self.exit_code, self.log_nonce, self.log_commit = exit_code, log_nonce, log_commit
        self.exit_nonce = exit_nonce
        self.push_code, self.push_stderr = push_code, push_stderr
        self.junit = junit
        self.status_style = status_style
        self.calls: list[list[str]] = []
        self.nonce = ""
        self.status_calls = 0

    def kinds(self) -> list[str]:
        return [c[1] if c[0] != "git" else c[3] for c in self.calls]

    def __call__(self, cmd, timeout):
        assert timeout > 0
        self.calls.append(list(cmd))
        done = kaggle_run.subprocess.CompletedProcess
        if cmd[0] == "git":
            if "ls-remote" in cmd:
                out = f"{self.remote}\trefs/heads/{cmd[-1]}\n" if self.remote else ""
                return done(cmd, 0, out, "")
            return done(cmd, 0, self.head + "\n", "")
        action = cmd[2]
        if action == "push":
            pushed = (Path(cmd[cmd.index("-p") + 1]) / "run.py").read_text()
            self.nonce = re.search(r"NONCE = '([0-9a-f]+)'", pushed).group(1)
            return done(cmd, self.push_code, "", self.push_stderr)
        if action == "status":
            word = self.statuses[min(self.status_calls, len(self.statuses) - 1)]
            self.status_calls += 1
            return done(cmd, 0, f"{KERNEL_ID} {self.status_style.format(word)}\n", "")
        if action == "output":
            out_dir = Path(cmd[cmd.index("-p") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            nonce = self.log_nonce or self.nonce
            (out_dir / "run.log").write_text(
                log_text(nonce, self.log_commit, self.exit_code, self.exit_nonce)
            )
            if self.junit is not None:
                (out_dir / "junit.xml").write_text(self.junit)
            return done(cmd, 0, "", "")
        raise AssertionError(f"unexpected command {cmd}")


@pytest.fixture(autouse=True)
def fixed_clone_url(monkeypatch):
    """The kernel's clone URL is read from the local origin (risk 38); a checkout without an origin
    must not fail these tests, so the answer is fixed (tests/test_repo_url.py tests the reading)."""
    monkeypatch.setattr(kaggle_run, "origin_clone_url", lambda root: "https://example.org/o/r.git")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    monkeypatch.setenv("KAGGLE_CLI", "kaggle-fake")
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: name)  # the binary exists
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    clock = Clock()
    monkeypatch.setattr(kaggle_run, "clock", clock.clock)
    monkeypatch.setattr(kaggle_run, "sleep", clock.sleep)
    return clock


def go(monkeypatch, fake, *extra, marker="cuda", branch=BRANCH):
    monkeypatch.setattr(kaggle_run, "run", fake)
    return kaggle_run.main(["--branch", branch, "--marker", marker, *extra])


def script_of(marker="cuda", nonce="f" * 32):
    files = kaggle_run.build_kernel_files(BRANCH, SHA, marker, "u", 60, nonce)
    return files["run.py"]


def load_script(source: str) -> dict:
    namespace = {"__name__": "run_py"}
    exec(compile(source, "run.py", "exec"), namespace)  # noqa: S102 - defines names only: main() is guarded
    return namespace


# --- names and arguments ----------------------------------------------------------------------


def test_slug():
    assert kaggle_run.kernel_slug(BRANCH, "cuda") == SLUG
    assert kaggle_run.kernel_slug("Fix//A_b..c", "smoke") == "fix-a-b-c-smoke"


def test_clock_is_wall_time_so_the_deadline_fires_after_the_mac_sleeps(monkeypatch):
    # time.monotonic() stands still while macOS sleeps, so a deadline built on it never fires
    # after a closed lid (seen on 2026-12-07); the wall clock keeps running.
    monkeypatch.setattr(kaggle_run.time, "time", lambda: 1000.0)
    monkeypatch.setattr(kaggle_run.time, "monotonic", lambda: 5.0)
    assert kaggle_run.clock() == 1000.0


def test_title_too_long_rejected(env, monkeypatch):
    long_branch = "feat/" + "x" * 60
    with pytest.raises(ValueError, match="characters"):
        kaggle_run.build_kernel_files(long_branch, SHA, "cuda", "u", 60, "n1")
    fake = FakeKaggle()
    assert go(monkeypatch, fake, branch=long_branch) == 10
    assert fake.calls == []


def test_branch_name_rejected(env, monkeypatch):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, branch="x; rm -rf /") == 10
    assert fake.calls == []


def test_unknown_branch_rejected(env, monkeypatch, capsys):
    fake = FakeKaggle(remote="")
    assert go(monkeypatch, fake) == 10
    assert "not on origin" in capsys.readouterr().err
    assert "push" not in fake.kinds()


def test_ls_remote_matches_the_exact_branch_only(env, monkeypatch):
    # `git ls-remote --heads origin main` also lists refs/heads/other/main
    def fake(cmd, timeout):
        done = kaggle_run.subprocess.CompletedProcess
        out = f"{SHA}\trefs/heads/other/{BRANCH}\n" if "ls-remote" in cmd else ""
        return done(cmd, 0, out, "")

    assert go(monkeypatch, fake) == 10


def test_head_differs_warns(env, monkeypatch, capsys):
    fake = FakeKaggle(head=OTHER_SHA)
    assert go(monkeypatch, fake) == 0
    assert "differs" in capsys.readouterr().err


def test_bench_marker_names_s13(env, monkeypatch, capsys):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, marker="bench") == 10
    assert "S13" in capsys.readouterr().err
    assert fake.calls == []


def test_bad_arguments_exit_10(env, monkeypatch):
    monkeypatch.setattr(kaggle_run, "run", FakeKaggle())
    assert kaggle_run.main(["--branch", BRANCH, "--marker", "nope"]) == 10
    assert kaggle_run.main(["--marker", "cuda"]) == 10
    assert kaggle_run.main(["--branch", BRANCH, "--marker", "cuda", "--timeout-min", "2"]) == 10
    assert kaggle_run.main(["--branch", "-x", "--marker", "cuda"]) == 10


def test_missing_cli(env, monkeypatch, capsys):
    monkeypatch.delenv("KAGGLE_CLI")
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: None)
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 10
    assert "install" in capsys.readouterr().err
    assert fake.calls == []


def test_kaggle_cli_override_that_does_not_exist_is_10_not_a_traceback(env, monkeypatch, capsys):
    monkeypatch.setenv("KAGGLE_CLI", "/opt/missing/kaggle")
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: None)
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 10
    err = capsys.readouterr().err
    assert "/opt/missing/kaggle" in err
    assert fake.calls == []


def test_kaggle_cli_override(env, monkeypatch):
    monkeypatch.setenv("KAGGLE_CLI", "/opt/custom/kaggle")
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 0
    kaggle_calls = [c for c in fake.calls if c[0] != "git"]
    assert kaggle_calls
    assert {c[0] for c in kaggle_calls} == {"/opt/custom/kaggle"}


def test_cli_found_on_path(env, monkeypatch):
    monkeypatch.delenv("KAGGLE_CLI")
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: "/usr/bin/kaggle")
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 0
    assert fake.calls[-1][0] == "/usr/bin/kaggle"


def test_missing_user(env, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME")
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 10
    assert fake.calls == []


def test_malformed_user_is_named_as_malformed(env, monkeypatch, capsys):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, "--user", "not a user") == 10
    err = capsys.readouterr().err
    assert "not a valid Kaggle user name" in err
    assert "no Kaggle user" not in err
    assert fake.calls == []
    monkeypatch.delenv("KAGGLE_USERNAME")
    assert go(monkeypatch, fake) == 10
    assert "no Kaggle user" in capsys.readouterr().err


def test_user_flag_beats_environment(env, monkeypatch):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, "--user", "other") == 0
    assert any("other/nanoserve" in " ".join(c) for c in fake.calls if "status" in c)


# --- the two generated files ------------------------------------------------------------------


def test_metadata():
    files = kaggle_run.build_kernel_files(BRANCH, SHA, "cuda", "u", 60, "n1")
    meta = json.loads(files["kernel-metadata.json"])
    assert meta["id"] == KERNEL_ID
    assert meta["title"] == f"nanoserve-{SLUG}"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["code_file"] == "run.py"
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["dataset_sources"] == []  # the cuda marker needs no Gemma
    assert meta["kernel_sources"] == []


@pytest.mark.parametrize("marker", ["cuda-parity", "record-golden"])
def test_gemma_markers_attach_the_private_dataset_of_the_user(marker):
    files = kaggle_run.build_kernel_files(BRANCH, SHA, marker, "someone", 60, "n1")
    meta = json.loads(files["kernel-metadata.json"])
    assert meta["dataset_sources"] == ["someone/nanoserve-gemma-3-1b-it"]
    assert meta["is_private"] is True
    assert "model_sources" not in meta
    assert not any("secret" in key or "token" in key for key in meta)


@pytest.mark.parametrize("marker", ["cuda", "smoke"])
def test_other_markers_attach_no_dataset(marker):
    files = kaggle_run.build_kernel_files(BRANCH, SHA, marker, "someone", 60, "n1")
    meta = json.loads(files["kernel-metadata.json"])
    assert meta["dataset_sources"] == []
    assert "model_sources" not in meta


def test_the_dataset_owner_is_the_runners_user(env, monkeypatch, capsys):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, "--user", "other", "--dry-run", marker="cuda-parity") == 0
    directory = Path(capsys.readouterr().out.rsplit(" to ", 1)[1].strip())
    meta = json.loads((directory / "kernel-metadata.json").read_text())
    assert meta["id"].startswith("other/")
    assert meta["dataset_sources"] == ["other/nanoserve-gemma-3-1b-it"]


def test_the_constants_of_the_dataset_route():
    for name in (
        "GEMMA_MODEL_VERSION",
        "GEMMA_MOUNT_DIR",
        "GEMMA_MODEL_SOURCE",
        "GEMMA_SECRET",
        "GEMMA_REPO",
        "GEMMA_REFUSED_EXIT",
    ):
        assert not hasattr(kaggle_run, name), name
    assert kaggle_run.GEMMA_DATASET_SLUG == "nanoserve-gemma-3-1b-it"
    assert kaggle_run.GEMMA_UNAVAILABLE_EXIT == 16
    assert kaggle_run.GEMMA_DIR == f"{kaggle_run.KERNEL_DIR}/models/{kaggle_run.GEMMA_LOCAL_NAME}"


def test_shipped_gemma_manifest_covers_the_snapshot_files():
    manifest = kaggle_run.GEMMA_MANIFEST
    assert {
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    } == set(manifest)
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in manifest.values())
    assert not any(name.startswith(".") or "/." in name for name in manifest)


def test_torch_version_matches_lock():
    lock = (ROOT / "uv.lock").read_text()
    assert f'{{ name = "torch", version = "{kaggle_run.TORCH_VERSION}"' in lock


def test_run_script_installs_from_lock():
    source = script_of()
    install = load_script(source)["INSTALL"]
    text = "\n".join(install)
    assert "uv export --frozen" in text
    assert "--extra triton" in text
    assert 'grep -v "^torch=="' in text  # torch is dropped from the exported requirements
    assert "--no-sources --no-deps -e ." in text
    # the PyTorch index is the preferred extra index (uv prefers extra indexes to PyPI), and
    # PyPI stays the default one; the probe of 2026-12-07 found torch 2.15.0 only on cu132
    assert kaggle_run.TORCH_CUDA_INDEX_URL == "https://download.pytorch.org/whl/cu132"
    assert f"--extra-index-url {kaggle_run.TORCH_CUDA_INDEX_URL}" in text
    assert "--index-url" not in text.replace("--extra-index-url", "")
    assert kaggle_run.TORCH_EXPECTED_VERSION == f"{kaggle_run.TORCH_VERSION}+cu132"
    assert f'torch.__version__ == "{kaggle_run.TORCH_EXPECTED_VERSION}"' in text
    assert f"torch=={kaggle_run.TORCH_VERSION}" in text
    assert "sm_75" in text
    assert "uv run" not in source
    # the export, then the requirements, then the project, then torch, then the build check
    positions = [
        text.index(part)
        for part in (
            "uv export",
            "-r /tmp/requirements.txt",
            "--no-sources",
            "--extra-index-url",
            "sm_75",
        )
    ]
    assert positions == sorted(positions)


def test_uv_venv_ignores_kaggles_uv_system_python():
    # Kaggle's environment sets UV_SYSTEM_PYTHON; `uv venv` warns about the resulting --system
    # flag. Our commands never pass --system themselves.
    source = script_of()
    install = load_script(source)["INSTALL"]
    (venv,) = [c for c in install if " venv " in c]
    assert venv.startswith("env -u UV_SYSTEM_PYTHON ")
    assert "--system" not in source


@pytest.mark.parametrize("marker", ["cuda", "cuda-parity", "smoke"])
def test_triton_fp_fusion_is_set_explicitly(marker):
    (command,) = load_script(script_of(marker))["MAIN"]
    assert "TRITON_DEFAULT_FP_FUSION=1" in command


def test_cuda_helper_launch_requests_fp_fusion_explicitly():
    # Triton 3.9 (nvidia backend options): enable_fp_fusion is a launch option; leaving it out
    # warns that the default changes in 3.10. The helper imports triton, so read it as text.
    assert "enable_fp_fusion=True" in (ROOT / "tests" / "cuda_helpers.py").read_text()


def test_run_script_pins_commit_and_command():
    nonce = "c" * 32
    source = script_of(nonce=nonce)
    compile(source, "run.py", "exec")
    for part in (
        SHA,
        f"git checkout --quiet {SHA}",
        "/tmp/nanoserve",
        "NANOSERVE_REQUIRE_CUDA=1",
        '-m "cuda and not parity"',
        "-rs",
        "--junitxml=/kaggle/working/junit.xml",
        "-o junit_family=xunit1",  # record_property warns under the default xunit2
        nonce,
        "NANOSERVE_KAGGLE_EXIT=",
    ):
        assert part in source, part
    # every subprocess call has a timeout: one Popen, waited on with one, and sh() always has one
    tree = ast.parse(source)
    popens = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and getattr(n.func.value, "id", "") == "subprocess"
    ]
    assert [n.func.attr for n in popens] == ["Popen"]
    waits = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "wait"
    ]
    assert waits
    assert all(any(k.arg == "timeout" for k in w.keywords) for w in waits)
    sh_calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "sh"
    ]
    assert sh_calls
    assert all(len(n.args) == 2 for n in sh_calls)


def test_run_script_runs_install_download_probe_then_the_command():
    ns = load_script(script_of())
    assert ns["PROBE"].endswith("-m scripts.kaggle_probe")
    assert ns["PROBE"].startswith("cd /tmp/nanoserve && /tmp/venv/bin/python")
    body = script_of()
    # the probe checks the downloaded Gemma, so it runs after the download
    order = [body.index(f'run_phase("{name}"') for name in ("install", "probe", "run")]
    assert order == sorted(order)
    assert body.index("download_phase(deadline)") < body.index('run_phase("probe"')


@pytest.mark.parametrize("marker", ["cuda-parity", "record-golden"])
def test_gemma_markers_download_qwen_then_link_the_gemma_dataset(marker):
    ns = load_script(script_of(marker))
    (qwen,) = ns["DOWNLOAD"]
    assert "scripts/download_model.py --model Qwen/Qwen3-0.6B" in qwen
    assert (
        ns["GEMMA_LINK"] == "cd /tmp/nanoserve && /tmp/venv/bin/python -m scripts.kaggle_link_gemma"
    )
    assert ns["GEMMA_UNAVAILABLE"] == 16


def test_parity_marker_command():
    (command,) = load_script(script_of("cuda-parity"))["MAIN"]
    assert '-m "cuda and parity"' in command
    assert "NANOSERVE_REQUIRE_CUDA=1" in command


@pytest.mark.parametrize("marker", ["cuda", "smoke"])
def test_other_markers_download_nothing(marker):
    ns = load_script(script_of(marker))
    assert ns["DOWNLOAD"] == []
    assert ns["GEMMA_LINK"] is None


@pytest.mark.parametrize("marker", ["cuda-parity", "record-golden"])
def test_gemma_markers_push_with_the_dataset_attached(env, monkeypatch, marker):
    kaggle_run.build_kernel_files(BRANCH, SHA, marker, "u", 60, "n1")
    fake = FakeKaggle()
    assert go(monkeypatch, fake, marker=marker) == 0
    assert any("push" in c for c in fake.calls)


def test_record_golden_marker_writes_to_working():
    ns = load_script(script_of("record-golden"))
    main = ns["MAIN"]
    assert len(main) == 2
    for command, model in zip(main, ("Qwen/Qwen3-0.6B", "google/gemma-3-1b-it")):
        assert f"scripts/record_golden.py --model {model}" in command
        assert "--device cuda --dtype float16 --out-dir /kaggle/working/golden" in command
        assert "/tmp/venv/bin/python" in command


def test_record_golden_dtype_is_the_t4_dtype_of_each_model():
    # one source of truth: the tests' T4_DTYPE; the recording command must name the same dtype
    main = load_script(script_of("record-golden"))["MAIN"]
    recorded = {
        re.search(r"--model (\S+)", command).group(1): re.search(r"--dtype (\S+)", command).group(1)
        for command in main
    }
    assert recorded == {model: dtype_name(dtype) for model, dtype in T4_DTYPE.items()}


def test_smoke_marker_command():
    ns = load_script(script_of("smoke"))
    (command,) = ns["MAIN"]
    assert "NANOSERVE_ATTENTION_BACKEND=triton" in command
    assert "NANOSERVE_DEVICE=cuda" in command
    assert "SMOKE_TINY=1" in command
    assert "PYTHON=/tmp/venv/bin/python bash scripts/smoke.sh" in command
    assert ns["DOWNLOAD"] == []


def test_build_rejects_bad_inputs():
    with pytest.raises(ValueError, match="sha"):
        kaggle_run.build_kernel_files(BRANCH, "x; echo", "cuda", "u", 60, "n1")
    with pytest.raises(ValueError, match="nonce"):
        kaggle_run.build_kernel_files(BRANCH, SHA, "cuda", "u", 60, "n 1")
    with pytest.raises(ValueError, match="S13"):
        kaggle_run.build_kernel_files(BRANCH, SHA, "bench", "u", 60, "n1")


def test_each_build_embeds_its_own_nonce():
    assert "NONCE = 'n1'" in script_of(nonce="n1")
    assert "NONCE = 'n2'" in script_of(nonce="n2")


# --- run.py itself, executed with trivial commands --------------------------------------------


def exec_script(tmp_path: Path, **overrides) -> dict:
    nonce = "d" * 32
    source = script_of(nonce=nonce).replace(
        f"WORKING = {kaggle_run.WORKING!r}", f"WORKING = {str(tmp_path)!r}"
    )
    namespace = load_script(source)
    namespace.update(overrides)
    assert namespace["main"]() == 0  # the kernel always exits 0 itself
    return namespace


def test_run_script_passes_the_command_code_through(tmp_path):
    exec_script(tmp_path, INSTALL=["echo installed"], PROBE="exit 9", DOWNLOAD=[], MAIN=["exit 3"])
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 3
    assert (tmp_path / "exit_code").read_text().strip() == "3"
    assert "installed" in text
    assert "diagnostic only, exit 9" in text  # a failing probe does not change the result


def test_run_script_setup_failure_is_6_and_skips_the_rest(tmp_path):
    exec_script(
        tmp_path, INSTALL=["exit 1"], PROBE="echo probe-ran", DOWNLOAD=[], MAIN=["echo ran"]
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 6
    assert "probe-ran" not in text
    assert "[run] $" not in text


def test_run_script_kills_a_step_that_outlives_the_budget(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["true"],
        PROBE="true",
        DOWNLOAD=[],
        MAIN=["sleep 60"],
        TIMEOUT_MIN=1,
        RESERVE_S=57,
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 7


def test_run_script_budget_split_caps_install(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["sleep 60"],
        PROBE="true",
        DOWNLOAD=[],
        MAIN=["true"],
        INSTALL_CAP_S=1,
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 7


# --- the Gemma dataset link ------------------------------------------------------------------


@pytest.mark.parametrize("marker", ["cuda", "cuda-parity", "record-golden", "smoke"])
def test_no_secret_route_is_left_in_run_py(marker):
    source = script_of(marker)
    for word in (
        "kaggle_secrets",
        "UserSecretsClient",
        "get_secret",
        "HF_TOKEN",
        "snapshot_download",
        "scrub_log",
        "GEMMA_FETCH",
        "GEMMA_REFUSED",
    ):
        assert word not in source, word
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", source)


def test_no_script_names_the_secret_route():
    assert not (ROOT / "scripts" / "kaggle_fetch_gemma.py").exists()
    for name in ("kaggle_run.py", "kaggle_link_gemma.py", "kaggle_probe.py"):
        text = (ROOT / "scripts" / name).read_text()
        for word in ("kaggle_secrets", "UserSecretsClient", "snapshot_download", "HF_TOKEN"):
            assert word not in text, (name, word)
    assert "Kaggle user secret" not in (ROOT / "Makefile").read_text()


def test_a_missing_gemma_dataset_exits_16_with_the_line_the_link_prints(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["true"],
        PROBE="echo probe-ran",
        DOWNLOAD=[],
        GEMMA_LINK="echo 'Gemma dataset not found'; exit 16",
        MAIN=["echo main-ran"],
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 16
    assert (tmp_path / "exit_code").read_text().strip() == "16"
    assert "Gemma dataset not found" in text
    assert "\nmain-ran\n" not in text and "\nprobe-ran\n" not in text


def test_a_manifest_mismatch_is_a_setup_failure(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["true"],
        PROBE="true",
        DOWNLOAD=[],
        GEMMA_LINK="echo MISMATCH model.safetensors; exit 1",
        MAIN=["echo main-ran"],
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 6
    assert "\nmain-ran\n" not in text


def test_a_failing_qwen_download_skips_the_gemma_link(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["true"],
        PROBE="true",
        DOWNLOAD=["exit 1"],
        GEMMA_LINK="echo link-ran",
        MAIN=["true"],
    )
    text = (tmp_path / "run.log").read_text()
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 6
    assert "\nlink-ran\n" not in text


def test_the_gemma_link_runs_before_the_probe_and_the_command(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["echo step-install"],
        PROBE="echo step-probe",
        DOWNLOAD=["echo step-qwen"],
        GEMMA_LINK="echo step-gemma",
        MAIN=["echo step-main"],
    )
    text = (tmp_path / "run.log").read_text()
    # the line a command prints, not its echo in the log
    steps = [
        text.index(f"\nstep-{name}\n") for name in ("install", "qwen", "gemma", "probe", "main")
    ]
    assert steps == sorted(steps)
    assert kaggle_run.check_run_log(text, "d" * 32, SHA) == 0


def test_the_gemma_link_shares_the_download_budget(tmp_path):
    exec_script(
        tmp_path,
        INSTALL=["true"],
        PROBE="true",
        DOWNLOAD=[],
        GEMMA_LINK="sleep 60",
        MAIN=["true"],
        DOWNLOAD_CAP_S=1,
    )
    assert kaggle_run.check_run_log((tmp_path / "run.log").read_text(), "d" * 32, SHA) == 7


def test_the_exit_code_table_documents_16():
    doc = kaggle_run.__doc__
    assert "- 16:" in doc
    assert "dataset" in doc.split("- 16:")[1].split("\n\n")[0]
    assert "HF_TOKEN" not in doc
    assert kaggle_run.GEMMA_UNAVAILABLE_EXIT == 16
    taken = {int(m) for m in re.findall(r"^- (\d+)(?: to \d+)?:", doc, re.MULTILINE)}
    assert {10, 11, 12, 13, 14, 15} <= taken
    assert "manifest" in doc.split("- 6:")[1].split("\n- ")[0]


# --- the local flow ---------------------------------------------------------------------------


def test_push_uses_t4_accelerator(env, monkeypatch):
    fake = FakeKaggle()
    assert go(monkeypatch, fake) == 0
    (push,) = [c for c in fake.calls if "push" in c]
    assert push[:3] == ["kaggle-fake", "kernels", "push"]
    joined = " ".join(push)
    assert "--accelerator NvidiaTeslaT4" in joined
    assert "-t 3600" in joined
    assert sys.executable not in joined


def test_push_failure_is_11(env, monkeypatch, capsys):
    fake = FakeKaggle(push_code=1, push_stderr="quota exceeded")
    assert go(monkeypatch, fake) == 11
    assert "quota exceeded" in capsys.readouterr().err
    assert "status" not in fake.kinds()


def test_poll_until_complete_then_fetch_log(env, monkeypatch, tmp_path):
    fake = FakeKaggle(statuses=("queued", "running", "complete"), exit_code=0)
    assert go(monkeypatch, fake) == 0
    out = tmp_path / "artifacts" / "kaggle" / SLUG
    assert (out / "run.log").exists()
    assert fake.status_calls == 3
    assert env.now == 60  # two sleeps of 30 s
    fake = FakeKaggle(statuses=("queued", "running", "complete"), exit_code=1)
    assert go(monkeypatch, fake) == 1


@pytest.mark.parametrize("code", [0, 1, 2, 5])
def test_pytest_codes_pass_through(env, monkeypatch, code):
    assert go(monkeypatch, FakeKaggle(exit_code=code)) == code


@pytest.mark.parametrize("code", [8, 10, 12, 15, 127, 137])
def test_a_kernel_code_outside_the_table_cannot_pose_as_a_local_code(
    env, monkeypatch, capsys, code
):
    assert go(monkeypatch, FakeKaggle(exit_code=code)) == 1
    assert f"exit code {code}" in capsys.readouterr().err


@pytest.mark.parametrize("code", [6, 7, 16])
def test_the_kernels_own_codes_pass_through(env, monkeypatch, code):
    assert go(monkeypatch, FakeKaggle(exit_code=code)) == code


def test_status_parsing_is_case_insensitive(env, monkeypatch):
    fake = FakeKaggle(
        statuses=("KernelWorkerStatus.RUNNING", "KernelWorkerStatus.COMPLETE"),
        status_style="has status {}",
    )
    assert go(monkeypatch, fake) == 0
    assert fake.status_calls == 2
    assert kaggle_run.parse_status('x has status "QUEUED"', "x") == "queued"
    assert kaggle_run.parse_status('x has status "cancelAcknowledged"', "x") == "cancel"
    assert kaggle_run.parse_status("nothing here", "x") is None


def test_kernel_id_is_not_read_as_a_status():
    kernel = "u/nanoserve-fix-error-page-cuda"
    assert kaggle_run.parse_status(f'{kernel} has status "running"', kernel) == "running"


def test_complete_before_running_is_not_trusted(env, monkeypatch):
    # right after a push the CLI can still show the previous version's "complete"
    fake = FakeKaggle(statuses=("complete",))
    assert go(monkeypatch, fake) == 0
    assert env.now >= 120
    assert fake.status_calls == 5


def test_stale_error_status_is_not_trusted(env, monkeypatch):
    # right after a push the CLI can still show the previous version's "error"
    fake = FakeKaggle(statuses=("error", "running", "complete"))
    assert go(monkeypatch, fake) == 0
    assert fake.status_calls == 3


@pytest.mark.parametrize("word", ["error", "cancelAcknowledged"])
def test_error_or_cancel_is_believed_after_the_trust_window(env, monkeypatch, word):
    fake = FakeKaggle(statuses=(word,))
    assert go(monkeypatch, fake) == 13
    assert env.now >= 120


def test_stale_log_rejected(env, monkeypatch, capsys):
    assert go(monkeypatch, FakeKaggle(log_nonce="0" * 32)) == 14
    assert go(monkeypatch, FakeKaggle(log_commit=OTHER_SHA)) == 14
    assert go(monkeypatch, FakeKaggle(exit_nonce="0" * 32)) == 14
    assert "not from this push" in capsys.readouterr().err


def test_an_older_runs_files_are_not_shown_under_a_new_run(env, monkeypatch, capsys, tmp_path):
    out = tmp_path / "artifacts" / "kaggle" / SLUG
    out.mkdir(parents=True)
    (out / "junit.xml").write_text(junit_text("stale-value"))
    (out / "old.txt").write_text("from an earlier run")
    assert go(monkeypatch, FakeKaggle()) == 0  # this run's output has no junit.xml
    assert "stale-value" not in capsys.readouterr().out
    assert not (out / "old.txt").exists()


def test_error_status_fails(env, monkeypatch, capsys, tmp_path):
    fake = FakeKaggle(statuses=("running", "error"))
    assert go(monkeypatch, fake) == 13
    err = capsys.readouterr().err
    assert KERNEL_ID in err
    assert (tmp_path / "artifacts" / "kaggle" / SLUG / "run.log").exists()
    assert go(monkeypatch, FakeKaggle(statuses=("cancelAcknowledged",))) == 13


def test_poll_times_out(env, monkeypatch, capsys):
    fake = FakeKaggle(statuses=("running",))
    assert go(monkeypatch, fake, "--timeout-min", "10") == 12
    err = capsys.readouterr().err
    assert KERNEL_ID in err
    assert "may still be running" in err
    assert env.now >= 10 * 60 + kaggle_run.QUEUE_MARGIN_SECONDS
    assert "output" not in fake.kinds()


def test_missing_exit_line_fails(env, monkeypatch):
    assert go(monkeypatch, FakeKaggle(exit_code=None)) == 15


def test_no_log_at_all_fails(env, monkeypatch):
    fake = FakeKaggle()
    original = fake.__call__

    def no_log(cmd, timeout):
        proc = original(cmd, timeout)
        if cmd[0] != "git" and cmd[2] == "output":
            (Path(cmd[cmd.index("-p") + 1]) / "run.log").unlink()
        return proc

    assert go(monkeypatch, no_log) == 15


def test_check_run_log_directly():
    assert kaggle_run.check_run_log(log_text("n1", code=4), "n1", SHA) == 4
    with pytest.raises(kaggle_run.RunLogError) as info:
        kaggle_run.check_run_log("", "n1", SHA)
    assert info.value.code == 15
    # the last exit line wins, and an earlier one from a retry does not
    text = log_text("n1", code=1).rstrip() + "\nNANOSERVE_KAGGLE_EXIT=0 NONCE=n1\n"
    assert kaggle_run.check_run_log(text, "n1", SHA) == 0


def test_the_exit_line_must_be_the_last_non_empty_line():
    text = log_text("n1", code=3)
    assert kaggle_run.check_run_log(text + "\n\n", "n1", SHA) == 3
    with pytest.raises(kaggle_run.RunLogError) as info:
        kaggle_run.check_run_log(text + "written after the exit line\n", "n1", SHA)
    assert info.value.code == 15
    assert "last" in str(info.value)


def test_no_env_value_printed(env, monkeypatch, capsys):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "sekret-value")
    fake = FakeKaggle(push_code=1, push_stderr="401 for token sekret-value")
    assert go(monkeypatch, fake) == 11
    assert go(monkeypatch, FakeKaggle(junit=junit_text("1"))) == 0
    out, err = capsys.readouterr()
    assert "sekret-value" not in out + err
    assert "KAGGLE_USERNAME" not in out + err


def test_dry_run_pushes_nothing(env, monkeypatch, capsys):
    fake = FakeKaggle()
    assert go(monkeypatch, fake, "--dry-run") == 0
    assert "push" not in fake.kinds()
    assert "status" not in fake.kinds()
    out = capsys.readouterr().out
    directory = Path(out.strip().rsplit(" ", 1)[-1])
    assert (directory / "run.py").exists()
    assert (directory / "kernel-metadata.json").exists()
    compile((directory / "run.py").read_text(), "run.py", "exec")


def test_measure_properties_printed(env, monkeypatch, capsys):
    fake = FakeKaggle(junit=junit_text("0.125"))
    assert go(monkeypatch, fake) == 0
    assert "measure_kernel_fp16: 0.125" in capsys.readouterr().out


@pytest.mark.parametrize("marker", ["cuda", "cuda-parity"])
def test_pytest_commands_use_junit_xunit1(marker):
    (command,) = load_script(script_of(marker))["MAIN"]
    assert "-o junit_family=xunit1" in command


def test_measure_properties_found_in_real_xunit1_output(tmp_path):
    # the layout pytest writes with `-o junit_family=xunit1` and record_property
    test_file = tmp_path / "test_x.py"
    test_file.write_text(
        "def test_a(record_property):\n"
        "    record_property('measure_kernel_fp16', '0.125')\n"
        "    record_property('other', 'x')\n"
    )
    junit = tmp_path / "junit.xml"
    inner_env = {
        k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")
    }
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=",
         "-o", "junit_family=xunit1", f"--junitxml={junit}", str(test_file)],
        cwd=tmp_path, capture_output=True, text=True, check=False, timeout=120, env=inner_env,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout
    assert "incompatible with junit_family" not in proc.stdout
    assert kaggle_run.measure_properties(junit) == [("measure_kernel_fp16", "0.125")]


def test_last_forty_log_lines_printed(env, monkeypatch, capsys):
    assert go(monkeypatch, FakeKaggle()) == 0
    out = capsys.readouterr().out
    assert "NANOSERVE_KAGGLE_EXIT=0" in out
