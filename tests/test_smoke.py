"""The smoke script (``scripts/smoke.sh``), its response checks and the tiny-checkpoint helper.

The unit tests feed ``scripts/smoke_check.py`` good bodies and deliberately broken ones: every
check must reject what it is meant to reject, so a broken usage chunk cannot pass. The shell
tests run the real script against the real server over a tiny CPU checkpoint (no network, no
weights). Every wait is bounded: a run that outlasts its test-level timeout has its whole process
group sent SIGTERM (which runs the script's cleanup trap), then SIGKILL, so no server survives a
timeout. The script's own bounds (``SMOKE_HEALTH_TIMEOUT``, ``SMOKE_KILL_GRACE``) are shrunk by
the tests that exercise them.

Hygiene: the child's environment is built from the parent's without ``MODEL_ID``, ``HOST``,
``PORT`` and any ``NANOSERVE_*`` variable, so a developer's shell cannot leak into a run.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest

from scripts import make_tiny_checkpoint, smoke_check
from scripts.smoke_check import SmokeCheckError

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMOKE = ROOT / "scripts" / "smoke.sh"
MODEL = "tiny-model"

needs_tools = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("curl") is None,
    reason="smoke.sh needs bash and curl",
)

USAGE = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}


def models_body() -> dict:
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


def completion_body() -> dict:
    return {
        "id": "cmpl-1",
        "object": "text_completion",
        "model": MODEL,
        "choices": [{"index": 0, "text": " Paris", "finish_reason": "length"}],
        "usage": dict(USAGE),
    }


def chat_body() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": dict(USAGE),
    }


def sse(events: list, *, done: bool = True) -> str:
    lines = [f"data: {json.dumps(e)}\n\n" if not isinstance(e, str) else e for e in events]
    return "".join(lines) + ("data: [DONE]\n\n" if done else "")


def stream_events() -> list[dict]:
    def chunk(text: str, finish: str | None, id_: str = "cmpl-1") -> dict:
        choice = {"index": 0, "text": text, "finish_reason": finish}
        return {"id": id_, "object": "text_completion", "choices": [choice], "usage": None}

    return [
        chunk(" Paris", None),
        chunk(" is", None),
        chunk("", "length"),
        {"id": "cmpl-1", "object": "text_completion", "choices": [], "usage": dict(USAGE)},
    ]


def oversize_body() -> dict:
    return {"error": {"message": "too long", "type": "invalid_request_error", "param": None}}


# --- the good fixtures pass ------------------------------------------------------------------


def test_good_fixtures_pass():
    smoke_check.check_models(models_body(), MODEL)
    smoke_check.check_completion(completion_body())
    smoke_check.check_chat(chat_body())
    smoke_check.check_stream(sse(stream_events()))
    smoke_check.check_oversize(400, oversize_body())


def chat_stream_events() -> list[dict]:
    def chunk(delta: dict, finish: str | None) -> dict:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        return {"id": "c1", "object": "chat.completion.chunk", "choices": [choice], "usage": None}

    return [
        chunk({"role": "assistant", "content": "Hi"}, None),
        chunk({"content": " there"}, None),
        chunk({}, "stop"),
        {"id": "c1", "object": "chat.completion.chunk", "choices": [], "usage": dict(USAGE)},
    ]


def test_chat_stream_fixture_passes():
    smoke_check.check_stream(sse(chat_stream_events()), chat=True)


def test_a_role_chunk_with_empty_content_passes():
    events = chat_stream_events()
    events[0]["choices"][0]["delta"] = {"role": "assistant", "content": ""}
    smoke_check.check_stream(sse(events), chat=True)


# --- check_models ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(data=[]),
        lambda b: b.update(data=[{"id": "other"}]),
        lambda b: b.update(data="nope"),
        lambda b: b.pop("data"),
    ],
    ids=["empty", "wrong-id", "not-a-list", "no-data"],
)
def test_check_models_rejects(mutate):
    body = models_body()
    mutate(body)
    with pytest.raises(SmokeCheckError, match="models"):
        smoke_check.check_models(body, MODEL)


def test_check_models_rejects_a_non_object():
    with pytest.raises(SmokeCheckError):
        smoke_check.check_models([], MODEL)


# --- check_completion ------------------------------------------------------------------------


def _set(path: list, value):
    def mutate(body):
        target = body
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


BROKEN_COMPLETIONS = {
    "empty-text": _set(["choices", 0, "text"], ""),
    "no-finish": _set(["choices", 0, "finish_reason"], None),
    "no-choices": _set(["choices"], []),
    "zero-completion": lambda b: b["usage"].update(completion_tokens=0, total_tokens=5),
    "bad-total": _set(["usage", "total_tokens"], 99),
    "no-usage": lambda b: b.pop("usage"),
    "string-count": _set(["usage", "completion_tokens"], "3"),
}


@pytest.mark.parametrize("name", list(BROKEN_COMPLETIONS))
def test_check_completion_rejects(name):
    body = completion_body()
    BROKEN_COMPLETIONS[name](body)
    with pytest.raises(SmokeCheckError):
        smoke_check.check_completion(body)


# --- check_chat ------------------------------------------------------------------------------

BROKEN_CHATS = {
    "empty-content": _set(["choices", 0, "message", "content"], ""),
    "blank-content": _set(["choices", 0, "message", "content"], " \n"),
    "null-content": _set(["choices", 0, "message", "content"], None),
    "wrong-role": _set(["choices", 0, "message", "role"], "user"),
    "no-message": lambda b: b["choices"][0].pop("message"),
    "no-finish": _set(["choices", 0, "finish_reason"], None),
    "bad-total": _set(["usage", "total_tokens"], 1),
    "no-usage": lambda b: b.pop("usage"),
    "zero-completion": lambda b: b["usage"].update(completion_tokens=0, total_tokens=5),
}


@pytest.mark.parametrize("name", list(BROKEN_CHATS))
def test_check_chat_rejects(name):
    body = chat_body()
    BROKEN_CHATS[name](body)
    with pytest.raises(SmokeCheckError):
        smoke_check.check_chat(body)


# --- check_stream ----------------------------------------------------------------------------


def broken_streams() -> dict[str, str]:
    base = stream_events()
    out: dict[str, str] = {}
    out["no-done"] = sse(base, done=False)
    out["empty"] = ""
    out["not-sse-line"] = "hello\n\n" + sse(base)
    out["bad-json"] = sse(["data: {oops\n\n"] + base)
    out["data-after-done"] = sse(base) + sse(base[:1], done=False)
    no_usage = copy.deepcopy(base)[:-1]
    out["no-usage-chunk"] = sse(no_usage)
    bad_total = copy.deepcopy(base)
    bad_total[-1]["usage"]["total_tokens"] = 99
    out["usage-does-not-add-up"] = sse(bad_total)
    zero = copy.deepcopy(base)
    zero[-1]["usage"].update(completion_tokens=0, total_tokens=5)
    out["usage-zero-completion"] = sse(zero)
    missing = copy.deepcopy(base)
    del missing[-1]["usage"]["prompt_tokens"]
    out["usage-missing-count"] = sse(missing)
    with_choices = copy.deepcopy(base)
    with_choices[-1]["choices"] = [{"index": 0, "text": "x", "finish_reason": None}]
    out["usage-chunk-has-choices"] = sse(with_choices)
    not_last = copy.deepcopy(base)
    not_last[-1], not_last[-2] = not_last[-2], not_last[-1]
    out["usage-before-finish"] = sse(not_last)
    two_usage = copy.deepcopy(base) + [copy.deepcopy(base[-1])]
    out["two-usage-chunks"] = sse(two_usage)
    no_finish = copy.deepcopy(base)
    no_finish[2]["choices"][0]["finish_reason"] = None
    out["no-finish-chunk"] = sse(no_finish)
    other_id = copy.deepcopy(base)
    other_id[1]["id"] = "cmpl-2"
    out["id-changes"] = sse(other_id)
    leaky = copy.deepcopy(base)
    leaky[0]["usage"] = dict(USAGE)
    out["usage-on-a-content-chunk"] = sse(leaky)
    out["error-event"] = sse([{"error": {"message": "boom"}}])
    empty = copy.deepcopy(base)
    for event in empty[:-1]:
        event["choices"][0]["text"] = ""
    out["no-text-at-all"] = sse(empty)
    blank = copy.deepcopy(base)
    for event in blank[:-1]:
        event["choices"][0]["text"] = " \n"
    out["blank-text"] = sse(blank)
    return out


@pytest.mark.parametrize("name", list(broken_streams()))
def test_check_stream_rejects(name):
    with pytest.raises(SmokeCheckError):
        smoke_check.check_stream(broken_streams()[name])


def broken_chat_streams() -> dict[str, str]:
    base = chat_stream_events()
    out: dict[str, str] = {}
    no_role = copy.deepcopy(base)
    del no_role[0]["choices"][0]["delta"]["role"]
    out["missing-role-chunk"] = sse(no_role)
    wrong_role = copy.deepcopy(base)
    wrong_role[0]["choices"][0]["delta"]["role"] = "user"
    out["wrong-role"] = sse(wrong_role)
    late_role = copy.deepcopy(base)
    del late_role[0]["choices"][0]["delta"]["role"]
    late_role[1]["choices"][0]["delta"]["role"] = "assistant"
    out["role-not-first"] = sse(late_role)
    for index, name in [(0, "first"), (1, "middle"), (3, "usage")]:
        wrong = copy.deepcopy(base)
        wrong[index]["object"] = "text_completion"
        out[f"wrong-object-on-the-{name}-chunk"] = sse(wrong)
    no_object = copy.deepcopy(base)
    del no_object[1]["object"]
    out["no-object"] = sse(no_object)
    for event in (silent := copy.deepcopy(base))[:-1]:
        event["choices"][0]["delta"].pop("content", None)
    out["no-text-at-all"] = sse(silent)
    completion_shaped = copy.deepcopy(base)
    for event in completion_shaped[:-1]:
        choice = event["choices"][0]
        choice["text"] = choice.pop("delta").get("content", "")
    out["completion-shaped-chunks"] = sse(completion_shaped)
    out["no-done"] = sse(base, done=False)
    bad_total = copy.deepcopy(base)
    bad_total[-1]["usage"]["total_tokens"] = 99
    out["usage-does-not-add-up"] = sse(bad_total)
    no_finish = copy.deepcopy(base)
    no_finish[2]["choices"][0]["finish_reason"] = None
    out["no-finish-chunk"] = sse(no_finish)
    other_id = copy.deepcopy(base)
    other_id[1]["id"] = "c2"
    out["id-changes"] = sse(other_id)
    return out


@pytest.mark.parametrize("name", list(broken_chat_streams()))
def test_check_stream_chat_rejects(name):
    with pytest.raises(SmokeCheckError):
        smoke_check.check_stream(broken_chat_streams()[name], chat=True)


def test_a_completion_stream_is_not_a_chat_stream():
    with pytest.raises(SmokeCheckError, match="delta"):
        smoke_check.check_stream(sse(stream_events()), chat=True)


def test_a_chat_stream_is_not_a_completion_stream():
    """The completion check reads ``text``: a chat stream has none, so it is rejected."""
    with pytest.raises(SmokeCheckError, match="text"):
        smoke_check.check_stream(sse(chat_stream_events()))


def test_check_stream_catches_a_broken_usage_chunk_by_name():
    with pytest.raises(SmokeCheckError, match="usage"):
        smoke_check.check_stream(broken_streams()["usage-does-not-add-up"])


# --- check_oversize --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, oversize_body()),
        (500, oversize_body()),
        (422, oversize_body()),
        (400, {"detail": "x"}),
        (400, {"error": {"message": "x", "type": "server_error"}}),
        (400, {"error": "x"}),
        (400, "text"),
    ],
)
def test_check_oversize_rejects(status, body):
    with pytest.raises(SmokeCheckError):
        smoke_check.check_oversize(status, body)


# --- the CLI ---------------------------------------------------------------------------------


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "smoke_check.py"), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )


def test_cli_passes_good_and_fails_broken(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(completion_body()))
    bad = tmp_path / "bad.json"
    broken = completion_body()
    broken["usage"]["total_tokens"] = 1
    bad.write_text(json.dumps(broken))
    ok = run_cli("completion", str(good))
    assert ok.returncode == 0, ok.stderr
    failed = run_cli("completion", str(bad))
    assert failed.returncode == 1
    assert "FAILED" in failed.stderr and "total_tokens" in failed.stderr


def test_cli_models_oversize_and_stream(tmp_path):
    models = tmp_path / "m.json"
    models.write_text(json.dumps(models_body()))
    assert run_cli("models", str(models), "--served", MODEL).returncode == 0
    assert run_cli("models", str(models), "--served", "other").returncode == 1
    over = tmp_path / "o.json"
    over.write_text(json.dumps(oversize_body()))
    assert run_cli("oversize", "400", str(over)).returncode == 0
    assert run_cli("oversize", "200", str(over)).returncode == 1
    stream = tmp_path / "s.txt"
    stream.write_text(sse(stream_events()))
    assert run_cli("stream", str(stream)).returncode == 0
    assert run_cli("stream", str(stream), "--chat").returncode == 1
    chat_stream = tmp_path / "cs.txt"
    chat_stream.write_text(sse(chat_stream_events()))
    assert run_cli("stream", str(chat_stream), "--chat").returncode == 0
    assert run_cli("stream", str(chat_stream)).returncode == 1


def test_cli_chat_flag_belongs_to_stream_only(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(chat_body()))
    result = run_cli("chat", str(path), "--chat")
    assert result.returncode == 2
    assert "--chat" in result.stderr


def test_cli_reports_an_unreadable_file(tmp_path):
    result = run_cli("completion", str(tmp_path / "missing.json"))
    assert result.returncode == 1
    assert "FAILED" in result.stderr


def test_cli_rejects_a_body_that_is_not_json(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("<html>")
    result = run_cli("chat", str(path))
    assert result.returncode == 1
    assert "JSON" in result.stderr


# --- make_tiny_checkpoint --------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["qwen3", "gemma3"])
def test_make_tiny_checkpoint_writes_a_loadable_checkpoint(tmp_path, arch, capsys):
    target = tmp_path / "ckpt"
    assert make_tiny_checkpoint.main([str(target), "--arch", arch]) == 0
    assert capsys.readouterr().out.strip() == str(target)
    assert (target / "config.json").is_file()
    assert list(target.glob("*.safetensors"))


def test_make_tiny_checkpoint_runs_as_a_script_from_any_directory(tmp_path):
    target = tmp_path / "ckpt"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_tiny_checkpoint.py"), str(target)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(target)
    assert (target / "config.json").is_file()


# --- smoke.sh --------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def clean_env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "MODEL_ID",
            "HOST",
            "PORT",
            "SMOKE_TINY",
            "SMOKE_SERVER_CMD",
            "SMOKE_HEALTH_TIMEOUT",
            "SMOKE_KILL_GRACE",
        }
        and not k.startswith("NANOSERVE_")
    }
    env["PYTHON"] = sys.executable
    env.update(extra)
    return env


STARTED: list[subprocess.Popen] = []


@pytest.fixture(autouse=True)
def reap_started_groups():
    """Whatever a test leaves in a script's process group is killed at teardown."""
    yield
    for proc in STARTED:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.poll()
    STARTED.clear()


def start_smoke(env: dict[str, str], cwd: pathlib.Path = ROOT) -> subprocess.Popen:
    """Start ``smoke.sh`` as the leader of its own session, so its whole process group can be
    signalled (the group id is ``proc.pid``)."""
    proc = subprocess.Popen(
        ["bash", str(SMOKE)],
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    STARTED.append(proc)
    return proc


def group_alive(proc: subprocess.Popen) -> bool:
    """Whether any process of the script's group is left (zombies of a reaped leader aside)."""
    proc.poll()
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # a group id reused by another user's processes
        return False
    return True


def stop_group(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """SIGTERM the group (the script's trap runs), wait up to ``grace`` s, then SIGKILL it."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while group_alive(proc) and time.monotonic() < deadline:
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.communicate()


def finish_smoke(proc: subprocess.Popen, timeout: float) -> subprocess.CompletedProcess:
    """Wait for the script; past ``timeout`` stop its whole group and raise ``TimeoutExpired``."""
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_group(proc)
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def run_smoke(
    env: dict[str, str], timeout: float, cwd: pathlib.Path = ROOT
) -> subprocess.CompletedProcess:
    return finish_smoke(start_smoke(env, cwd), timeout)


def wait_listening(proc: subprocess.Popen, port: int, timeout: float = 90.0) -> None:
    """Block until ``port`` accepts connections, i.e. the script got as far as starting the server."""
    deadline = time.monotonic() + timeout
    while not listening(port):
        assert proc.poll() is None, "the script ended before the server came up"
        assert time.monotonic() < deadline, "the server never came up"
        time.sleep(0.1)


def hang_server_command(port: int, *, ignore_sigterm: bool = False, wrapped: bool = False) -> str:
    """A server that accepts connections and never answers a request, optionally ignoring SIGTERM.

    ``wrapped`` starts it as a child of a shell that dies on SIGTERM, which leaves the real server
    orphaned unless the cleanup kills the tree it saw before the first signal.
    """
    code = (
        f"import socket; s = socket.create_server(('127.0.0.1', {port})); "
        "[c for c in iter(s.accept, None)]"
    )
    run = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    if ignore_sigterm:
        run = f"trap '' TERM; {run}"
    return f"({run}) & wait" if wrapped else run


@needs_tools
def test_smoke_tiny_passes():
    port = free_port()
    env = clean_env(SMOKE_TINY="1", PORT=str(port), HF_HUB_OFFLINE="1")  # nothing may need the Hub
    result = run_smoke(env, timeout=240)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "SMOKE OK" in result.stdout, out
    for step in range(1, 9):
        assert f"== {step}/8 " in result.stdout, out
    assert not listening(port), "the server outlived the script"


@needs_tools
def test_smoke_tiny_device_defaults_to_cpu_and_the_backend_is_passed_on():
    """Without NANOSERVE_DEVICE the tiny smoke runs on cpu; the environment the server inherits
    carries the device and NANOSERVE_ATTENTION_BACKEND as the script exported or was given."""
    port = free_port()
    command = (
        "echo seen-by-server device=$NANOSERVE_DEVICE backend=$NANOSERVE_ATTENTION_BACKEND; exit 3"
    )
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD=command,
        NANOSERVE_ATTENTION_BACKEND="reference",
        HF_HUB_OFFLINE="1",
    )
    result = run_smoke(env, timeout=240)
    out = result.stdout + result.stderr
    assert "tiny checkpoint at" in out and ", device cpu, " in out, out
    assert "seen-by-server device=cpu backend=reference" in result.stderr, out


@needs_tools
def test_smoke_tiny_honours_the_device_it_is_given():
    """NANOSERVE_DEVICE and NANOSERVE_ATTENTION_BACKEND are used as set (the Kaggle T4 smoke sets
    cuda and triton). Only the announcement is checked: a host without CUDA fails right after it,
    in the offline step."""
    port = free_port()
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD="exit 3",
        NANOSERVE_DEVICE="cuda",
        NANOSERVE_ATTENTION_BACKEND="triton",
        HF_HUB_OFFLINE="1",
    )
    result = run_smoke(env, timeout=240)
    out = result.stdout + result.stderr
    assert "device cuda, attention backend triton" in result.stdout, out
    assert "device cpu" not in result.stdout, out
    assert not listening(port)


@needs_tools
def test_smoke_fails_when_the_server_dies():
    port = free_port()
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD="echo the-server-says-goodbye; exit 3",
    )
    start = time.monotonic()
    result = run_smoke(env, timeout=120)
    elapsed = time.monotonic() - start
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert elapsed < 60, f"took {elapsed:.0f}s: the health poll did not stop at once"
    assert "server exited" in out, out
    # the log tail (the command line is echoed too, so look for the tail's own header)
    assert "last lines of the server log" in result.stderr, out
    assert "the-server-says-goodbye" in result.stderr.split("last lines of the server log")[1]
    assert "SMOKE OK" not in out


@needs_tools
def test_smoke_fails_on_unreachable_model(tmp_path):
    """A path-like ``MODEL_ID`` that is not a directory fails in the script's own ``case`` before
    any Python runs, so ``HF_HUB_OFFLINE`` is not what this test exercises: it checks the message
    and that no server or Hub download is attempted."""
    port = free_port()
    missing = tmp_path / "no-such-model"
    env = clean_env(MODEL_ID=str(missing), PORT=str(port), HF_HUB_OFFLINE="1")
    result = run_smoke(env, timeout=120)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "SMOKE OK" not in out
    assert str(missing) in out, out
    assert "does not exist" in out or "not found" in out.lower(), out
    assert "huggingface.co" not in out, "the Hub was contacted"
    assert not listening(port)


@needs_tools
def test_leftover_server_is_killed(tmp_path):
    """A run that fails after the server came up must not leave the server listening.

    The server command serves another tiny model than the script's ``MODEL_ID``, so the script
    gets as far as ``/v1/models``, finds the wrong id and fails, with the server still running.
    """
    from tests.engine_helpers import write_tiny_engine_checkpoint

    port = free_port()
    other = write_tiny_engine_checkpoint(tmp_path / "other")
    command = (
        f"{shlex.quote(sys.executable)} examples/serve.py --model {shlex.quote(str(other))} "
        f"--host 127.0.0.1 --port {port}"
    )
    env = clean_env(
        SMOKE_TINY="1", PORT=str(port), SMOKE_SERVER_CMD=command, NANOSERVE_DEVICE="cpu"
    )
    result = run_smoke(env, timeout=240)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "server healthy" in out, out  # the server did come up before the failure
    assert "models" in out and "FAILED" in out, out
    deadline = time.monotonic() + 10
    while listening(port) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not listening(port), "the server outlived the failed script"


@needs_tools
def test_a_timed_out_run_leaves_no_process_behind(tmp_path):
    """The test-level timeout stops the script's whole process group, server included."""
    port = free_port()
    command = f"{shlex.quote(sys.executable)} -m http.server {port} --bind 127.0.0.1 -d {tmp_path}"
    env = clean_env(SMOKE_TINY="1", PORT=str(port), SMOKE_SERVER_CMD=command)
    proc = start_smoke(env)
    wait_listening(proc, port)  # the server is up and answers /health with 404: the script polls
    with pytest.raises(subprocess.TimeoutExpired):
        finish_smoke(proc, timeout=2)
    assert not group_alive(proc), "a process of the script's group outlived the timeout"
    assert not listening(port), "the server outlived the timeout"


@needs_tools
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_a_signal_to_the_script_alone_stops_the_server_too(tmp_path, sig):
    """Only the script's pid is signalled (not its group, unlike the timeout test above), while it
    waits for ``/health``: the script's own trap must stop the server it started."""
    port = free_port()
    command = f"{shlex.quote(sys.executable)} -m http.server {port} --bind 127.0.0.1 -d {tmp_path}"
    env = clean_env(SMOKE_TINY="1", PORT=str(port), SMOKE_SERVER_CMD=command)
    proc = start_smoke(env)
    wait_listening(proc, port)  # up, and /health answers 404: the script is in its health wait
    os.kill(proc.pid, sig)
    try:
        proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the script did not exit after {sig.name}")
    deadline = time.monotonic() + 5
    while (listening(port) or group_alive(proc)) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not listening(port), f"the server outlived the script after {sig.name}"
    assert not group_alive(proc), f"a process of the script's group outlived {sig.name}"


@needs_tools
def test_a_failed_check_shows_the_server_log(tmp_path):
    """When a check fails while the server is up, the end of its log is printed before the
    cleanup removes it: here the server answers 500 on ``/v1/completions`` and says why on stderr."""
    stub = tmp_path / "stub_server.py"
    stub.write_text(
        "import http.server, json, os, sys\n"
        "class Handler(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, *args):\n"
        "        pass\n"
        "    def reply(self, status, body):\n"
        "        data = json.dumps(body).encode()\n"
        "        self.send_response(status)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(data)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(data)\n"
        "    def do_GET(self):\n"
        "        if self.path == '/health':\n"
        "            self.reply(200, {'status': 'ok'})\n"
        "        else:\n"
        "            self.reply(200, {'object': 'list', 'data': [{'id': os.environ['MODEL_ID']}]})\n"
        "    def do_POST(self):\n"
        "        print('stub-server-log-line: completions exploded', file=sys.stderr, flush=True)\n"
        "        self.reply(500, {'error': {'message': 'boom'}})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()\n"
    )
    port = free_port()
    command = f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))} {port}"
    env = clean_env(SMOKE_TINY="1", PORT=str(port), SMOKE_SERVER_CMD=command)
    result = run_smoke(env, timeout=120)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "SMOKE FAILED" in result.stderr and "HTTP 500" in result.stderr, out
    assert "stub-server-log-line: completions exploded" in result.stderr, out
    assert "SMOKE OK" not in out
    assert not listening(port), "the server outlived the script"


@needs_tools
def test_the_download_hint_names_the_model_id(tmp_path):
    """A missing local model directory named after a Hub id gets that id in the hint."""
    port = free_port()
    missing = tmp_path / "models" / "Some-Org__Some-Model-7B"
    env = clean_env(MODEL_ID=str(missing), PORT=str(port), HF_HUB_OFFLINE="1")
    result = run_smoke(env, timeout=120)
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "--model Some-Org/Some-Model-7B" in out, out
    assert "Qwen" not in out, out


@needs_tools
def test_the_health_wait_is_a_deadline_in_seconds():
    """A server that accepts connections but never answers ``/health`` fails the script at about
    ``SMOKE_HEALTH_TIMEOUT`` seconds. (Counting poll ticks instead takes about 2.5 s per tick,
    because each ``curl`` probe waits up to 2 s, and so five times as long.)"""
    port = free_port()
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD=hang_server_command(port),
        SMOKE_HEALTH_TIMEOUT="4",
    )
    proc = start_smoke(env)
    wait_listening(proc, port)
    start = time.monotonic()
    result = finish_smoke(proc, timeout=40)
    elapsed = time.monotonic() - start
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "did not answer within 4s" in out, out
    assert 3 <= elapsed < 10, f"failed after {elapsed:.1f}s, expected about 4s"
    assert not listening(port)


@needs_tools
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "behind-a-shell"])
def test_cleanup_kills_a_server_that_ignores_sigterm(wrapped):
    """After ``SMOKE_KILL_GRACE`` seconds the cleanup SIGKILLs a server that ignores SIGTERM,
    also when it is the child of a shell that the SIGTERM did stop."""
    port = free_port()
    command = hang_server_command(port, ignore_sigterm=True, wrapped=wrapped)
    env = clean_env(
        SMOKE_TINY="1",
        PORT=str(port),
        SMOKE_SERVER_CMD=command,
        SMOKE_HEALTH_TIMEOUT="2",
        SMOKE_KILL_GRACE="2",
    )
    proc = start_smoke(env)
    wait_listening(proc, port)
    start = time.monotonic()
    result = finish_smoke(proc, timeout=30)  # a cleanup that waits for the server never returns
    elapsed = time.monotonic() - start
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert "did not answer within 2s" in out, out
    assert elapsed < 15, f"the script took {elapsed:.1f}s to exit"
    assert not listening(port), "the server that ignores SIGTERM outlived the script"
    assert not group_alive(proc)


@needs_tools
def test_a_relative_model_directory_works_from_another_directory(tmp_path):
    """``MODEL_ID=rel-model`` names a directory of the caller's working directory, not of the
    repository: the script resolves it before it changes into the repository."""
    from tests.engine_helpers import write_tiny_engine_checkpoint

    here = tmp_path.resolve()
    write_tiny_engine_checkpoint(here / "rel-model")
    port = free_port()
    env = clean_env(
        MODEL_ID="rel-model", PORT=str(port), NANOSERVE_DEVICE="cpu", HF_HUB_OFFLINE="1"
    )
    result = run_smoke(env, timeout=240, cwd=here)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "SMOKE OK" in result.stdout, out
    assert f"using the local directory {here / 'rel-model'}" in out, out
    assert not listening(port)
