"""Per-point checkpoints and resume of ``run_sweep`` (S11, Task 3, plan D4).

The server is the scripted fake of ``tests/bench_helpers.py`` under a real uvicorn. A run is
interrupted by an ``on_point`` callback that raises after a chosen number of points; the partial
file is then what a dead Modal container would leave on its Volume. Tampering with a field of
that file and resuming stands in for "the run was started with another setting".
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from bench.report import ResultsError, load_results
from bench.sweep import ResumeError, run_sweep, write_results
from bench.workloads.sharegpt import WorkItem, workload_meta
from tests.bench_helpers import FakeBench
from tests.server_helpers import UvicornServer, within

TIMEOUT = 30.0
MAX_TOKENS = 7
WARMUP = 2
PER_POINT = 3
RATES = [math.inf, math.inf, math.inf, math.inf]
HARDWARE = "Test A100 40GB"
NAME = "nanoserve__test-a100-40gb__fake__sharegpt"
STAMP = {
    "engine": {
        "device": "cuda",
        "dtype": "torch.bfloat16",
        "attention_backend": "triton",
        "max_model_len": 40960,
        "gpu_memory_utilization": 0.9,
        "vllm_version": None,
        "num_kv_blocks": 1000,
    },
    "env": {
        "git_commit": "a" * 40,
        "git_dirty": False,
        "nanoserve": "0.1.0.dev0",
        "torch": "2.15.0",
        "transformers": "5.22.2",
        "vllm": None,
        "python": "3.12.0",
        "gpu_name": "NVIDIA A100-SXM4-40GB",
    },
}
BASE = {
    "engine": "nanoserve",
    "seed": 3,
    "temperature": 0.0,
    "slo_ttft_ms": 2000.0,
    "slo_tpot_ms": 200.0,
    "request_timeout": TIMEOUT,
    "health_interval": 0.02,
    "model_label": "fake",
    "warmup": WARMUP,
    "rates": RATES,
    "hardware": HARDWARE,
    "server_stamp": STAMP,
}


class Interrupted(Exception):
    """Stands for a container that died after a point."""


def make_items(count: int, tag: str = "p") -> list[WorkItem]:
    return [
        WorkItem(prompt=f"{tag} prompt {i}", prompt_len=2, max_tokens=MAX_TOKENS)
        for i in range(count)
    ]


def full_items(tag: str = "p") -> list[WorkItem]:
    return make_items(WARMUP + PER_POINT * len(RATES), tag)


async def sweep(
    checkpoint: Path,
    *,
    fake: FakeBench | None = None,
    items: list[WorkItem] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    items = items if items is not None else full_items()
    args = {**BASE, **overrides}
    fake = fake if fake is not None else FakeBench()
    with UvicornServer(fake.app) as server:
        return await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                items=items,
                workload=workload_meta(items, seed=args["seed"], path_sha256=None),
                checkpoint_path=checkpoint,
                **args,
            ),
        )


def stop_after(count: int):
    seen: list[dict[str, Any]] = []

    def on_point(point: dict[str, Any]) -> None:
        seen.append(point)
        if len(seen) == count:
            raise Interrupted

    return on_point


def partial_file(directory: Path) -> Path:
    return directory / f"{NAME}.partial.json"


def read_partial(directory: Path) -> dict[str, Any]:
    return json.loads(partial_file(directory).read_text(encoding="utf-8"))


async def interrupt_after(directory: Path, count: int, **overrides: Any) -> None:
    with pytest.raises(Interrupted):
        await sweep(directory, on_point=stop_after(count), **overrides)


# --- what the checkpoint holds ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interruption_leaves_a_partial_file_with_the_finished_points(tmp_path):
    await interrupt_after(tmp_path, 2)
    partial = read_partial(tmp_path)
    assert partial["complete"] is False
    assert len(partial["points"]) == 2
    assert partial["hardware"] == HARDWARE
    assert partial["server"] == STAMP
    assert partial["engine"] == "nanoserve"
    assert set(partial["headline"]) == {"throughput_at_slo", "peak"}


@pytest.mark.asyncio
async def test_the_partial_has_the_final_files_shape_plus_complete(tmp_path):
    await interrupt_after(tmp_path, 1)
    result = await sweep(tmp_path / "other")
    assert set(read_partial(tmp_path)) == set(result) | {"complete"}
    assert "complete" not in result


@pytest.mark.asyncio
async def test_the_partial_is_written_before_on_point_is_called_after_every_point(tmp_path):
    counts: list[int] = []

    def on_point(point: dict[str, Any]) -> None:
        counts.append(len(read_partial(tmp_path)["points"]))

    await sweep(tmp_path, on_point=on_point)
    assert counts == [1, 2, 3, 4]
    assert read_partial(tmp_path)["complete"] is False  # a finished run leaves its last partial


@pytest.mark.asyncio
async def test_a_checkpoint_path_ending_in_json_is_the_file(tmp_path):
    target = tmp_path / "state" / "mine.json"
    target.parent.mkdir()
    await interrupt_after(target, 1)
    assert json.loads(target.read_text(encoding="utf-8"))["complete"] is False
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.asyncio
async def test_no_temporary_file_is_left_beside_the_partial(tmp_path):
    await sweep(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [partial_file(tmp_path).name]


@pytest.mark.asyncio
async def test_without_a_checkpoint_path_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    items = full_items()
    with UvicornServer(FakeBench().app) as server:
        await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                items=items,
                workload=workload_meta(items, seed=3, path_sha256=None),
                **BASE,
            ),
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_a_point_that_fails_check_point_is_not_checkpointed(tmp_path):
    def refuse(point: dict[str, Any]) -> None:
        raise ValueError("wrong length")

    with pytest.raises(ValueError, match="wrong length"):
        await sweep(tmp_path, check_point=refuse)
    assert not partial_file(tmp_path).exists()


# --- on_point ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_on_point_is_called_once_per_point_with_the_point(tmp_path):
    seen: list[dict[str, Any]] = []
    result = await sweep(tmp_path, on_point=seen.append)
    assert len(seen) == len(RATES)
    assert seen == result["points"]


@pytest.mark.asyncio
async def test_on_point_works_without_a_checkpoint_path():
    seen: list[dict[str, Any]] = []
    items = full_items()
    with UvicornServer(FakeBench().app) as server:
        await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                items=items,
                workload=workload_meta(items, seed=3, path_sha256=None),
                on_point=seen.append,
                **BASE,
            ),
        )
    assert len(seen) == len(RATES)


# --- resume ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_runs_only_the_remaining_points(tmp_path):
    items = full_items()
    await interrupt_after(tmp_path, 2)
    kept = read_partial(tmp_path)["points"]

    fake = FakeBench()
    seen: list[dict[str, Any]] = []
    result = await sweep(tmp_path, fake=fake, resume=True, on_point=seen.append)

    sent = [body["prompt"] for body in fake.bodies]
    warmup = [item.prompt for item in items[:WARMUP]]
    rest = [item.prompt for item in items[WARMUP + 2 * PER_POINT :]]
    assert sent[:WARMUP] == warmup  # the warmup always re-runs: the server is cold
    assert sorted(sent[WARMUP:]) == sorted(rest)
    assert len(seen) == 2  # on_point reports only the points this call ran
    assert result["points"][:2] == kept

    uninterrupted = await sweep(tmp_path / "fresh")
    assert [p["workload_sha256"] for p in result["points"]] == [
        p["workload_sha256"] for p in uninterrupted["points"]
    ]
    assert [p["request_rate"] for p in result["points"]] == ["inf"] * 4
    assert set(result) == set(uninterrupted)
    assert result["workload"] == uninterrupted["workload"]
    assert result["headline"]["peak"] is not None
    assert "complete" not in result


@pytest.mark.asyncio
async def test_a_resumed_run_checkpoints_the_new_points_too(tmp_path):
    await interrupt_after(tmp_path, 1)
    await interrupt_after_resume(tmp_path, 2)  # two new points on top of the one kept
    assert len(read_partial(tmp_path)["points"]) == 3
    result = await sweep(tmp_path, resume=True)
    assert len(result["points"]) == 4


async def interrupt_after_resume(directory: Path, count: int) -> None:
    with pytest.raises(Interrupted):
        await sweep(directory, resume=True, on_point=stop_after(count))


@pytest.mark.asyncio
async def test_resume_with_every_point_done_sends_nothing_but_returns_the_result(tmp_path):
    first = await sweep(tmp_path)
    fake = FakeBench()
    again = await sweep(tmp_path, fake=fake, resume=True)
    assert fake.bodies == []
    assert again["points"] == json.loads(json.dumps(first["points"]))
    assert again["headline"] == first["headline"]
    # the caller still writes the final file from it
    path = write_results(again, tmp_path / "final")
    assert load_results(tmp_path / "final")[0]["points"] == again["points"]
    assert path.name == f"{NAME}.json"


@pytest.mark.asyncio
async def test_resume_without_a_partial_starts_fresh(tmp_path):
    fake = FakeBench()
    result = await sweep(tmp_path, fake=fake, resume=True)
    assert len(result["points"]) == 4
    assert len(fake.bodies) == WARMUP + PER_POINT * 4


@pytest.mark.asyncio
async def test_without_resume_a_partial_with_points_is_not_overwritten(tmp_path):
    await interrupt_after(tmp_path, 3)
    before = partial_file(tmp_path).read_text(encoding="utf-8")
    fake = FakeBench()
    with pytest.raises(ResumeError, match="resume") as error:
        await sweep(tmp_path, fake=fake)
    assert str(partial_file(tmp_path)) in str(error.value)
    assert "remove" in str(error.value)
    assert fake.bodies == []  # refused before the warmup
    assert partial_file(tmp_path).read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_replace_checkpoint_starts_over(tmp_path):
    await interrupt_after(tmp_path, 3)
    fake = FakeBench()
    with pytest.raises(Interrupted):
        await sweep(tmp_path, fake=fake, replace_checkpoint=True, on_point=stop_after(1))
    assert len(fake.bodies) == WARMUP + PER_POINT  # everything again, from the warmup
    assert len(read_partial(tmp_path)["points"]) == 1


@pytest.mark.asyncio
async def test_an_empty_partial_may_be_overwritten(tmp_path):
    await sweep(tmp_path, items=full_items(), on_point=None)
    partial = read_partial(tmp_path)
    partial["points"] = []
    partial_file(tmp_path).write_text(json.dumps(partial), encoding="utf-8")
    result = await sweep(tmp_path)
    assert len(result["points"]) == 4


@pytest.mark.asyncio
async def test_an_unreadable_partial_is_not_overwritten_either(tmp_path):
    partial_file(tmp_path).write_text("{ not json", encoding="utf-8")
    with pytest.raises(ResumeError, match="not readable"):
        await sweep(tmp_path)
    assert partial_file(tmp_path).read_text(encoding="utf-8") == "{ not json"


# --- resume refuses a partial that is not the same run ---------------------------------------------

TAMPERED = [
    (("engine",), "other"),
    (("model",), "other-model"),
    (("model_label",), "other/label"),
    (("hardware",), "Other GPU"),
    (("slo", "ttft_ms"), 500.0),
    (("slo", "tpot_ms"), 50.0),
    (("request", "temperature"), 0.7),
    (("request", "endpoint"), "/v1/chat/completions"),
    (("request", "ignore_eos"), False),
    (("server_env_overrides",), {"NANOSERVE_KV_BLOCKS": "9"}),
    (("warmup",), 9),
    (("seed",), 9),
    (("workload", "num_requests"), 99),
    (("workload", "workload_sha256"), "0" * 64),
    (("workload", "name"), "other"),
    (("client_settings", "request_timeout_s"), 5.0),
    (("client_settings", "health_interval_s"), 3.0),
    (("client_env", "git_commit"), "b" * 40),
    (("server", "engine", "dtype"), "torch.float16"),
    (("server", "engine", "attention_backend"), "reference"),
    (("server", "engine", "device"), "mps"),
    (("server", "engine", "max_model_len"), 2048),
    (("server", "engine", "gpu_memory_utilization"), 0.5),
    (("server", "engine", "vllm_version"), "0.36.0"),
    (("server", "env", "git_commit"), "b" * 40),
    (("server", "env", "git_dirty"), True),
    (("server", "env", "nanoserve"), "9.9.9"),
    (("server", "env", "torch"), "2.0.0"),
    (("server", "env", "transformers"), "1.0.0"),
    (("server", "env", "vllm"), "0.36.0"),
    (("server", "env", "python"), "3.9.0"),
    (("server", "env", "gpu_name"), "Other GPU"),
    (("points", 0, "request_rate"), 1.5),
    (("points", 1, "workload_sha256"), "0" * 64),
]


def set_path(data: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


def dotted(path: tuple[Any, ...]) -> str:
    """The name ``ResumeError`` gives a field: ``slo.ttft_ms``, ``points[1].request_rate``."""
    text = ""
    for key in path:
        text += f"[{key}]" if isinstance(key, int) else ("." if text else "") + key
    return text


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "value"), TAMPERED, ids=[dotted(p) for p, _ in TAMPERED])
async def test_resume_refuses_a_partial_whose_field_differs(tmp_path, path, value):
    await interrupt_after(tmp_path, 2)
    partial = read_partial(tmp_path)
    set_path(partial, path, value)
    partial_file(tmp_path).write_text(json.dumps(partial), encoding="utf-8")
    before = partial_file(tmp_path).read_text(encoding="utf-8")

    fake = FakeBench()
    with pytest.raises(ResumeError) as error:
        await sweep(tmp_path, fake=fake, resume=True)
    assert fake.bodies == []  # nothing was sent, not even the warmup
    assert partial_file(tmp_path).read_text(encoding="utf-8") == before
    message = str(error.value)
    assert "cannot resume" in message
    assert str(partial_file(tmp_path)) in message
    assert f"{dotted(path)} differs" in message


RUN_CHANGES = [
    ({"hardware": "Other GPU"}, "hardware"),
    ({"server_env_overrides": {"NANOSERVE_KV_BLOCKS": "9"}}, "server_env_overrides"),
    ({"seed": 4}, "seed"),
    ({"warmup": 3, "items": make_items(3 + PER_POINT * 4)}, "warmup"),
    ({"temperature": 0.5}, "request.temperature"),
    ({"slo_ttft_ms": 1000.0}, "slo.ttft_ms"),
    ({"slo_tpot_ms": 100.0}, "slo.tpot_ms"),
    ({"request_timeout": 10.0}, "client_settings.request_timeout_s"),
    ({"health_interval": 0.05}, "client_settings.health_interval_s"),
    ({"model_label": "another"}, "model_label"),
    ({"engine": "vllm"}, "engine"),
    ({"items": full_items("q")}, "workload.workload_sha256"),
    ({"items": make_items(WARMUP + 4 * len(RATES))}, "workload.num_requests"),
    ({"rates": [math.inf, 2.0, 2.0, 2.0]}, "points[1].request_rate"),
    (
        {"server_stamp": {**STAMP, "env": {**STAMP["env"], "git_commit": "c" * 40}}},
        "server.env.git_commit",
    ),
    (
        {"server_stamp": {**STAMP, "engine": {**STAMP["engine"], "dtype": "torch.float16"}}},
        "server.engine.dtype",
    ),
    (
        {
            "server_stamp": {
                **STAMP,
                "engine": {**STAMP["engine"], "attention_backend": "reference"},
            }
        },
        "server.engine.attention_backend",
    ),
    ({"server_stamp": {**STAMP, "env": {**STAMP["env"], "torch": "2.14.0"}}}, "server.env.torch"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("change", "name"), RUN_CHANGES, ids=[name for _, name in RUN_CHANGES])
async def test_resume_refuses_a_run_started_with_another_setting(tmp_path, change, name):
    # An exact checkpoint file: the engine, hardware and label are part of the default file name,
    # so with a directory a run of another name would simply have no partial to resume.
    state = tmp_path / "state.json"
    await interrupt_after(state, 2)
    fake = FakeBench()
    with pytest.raises(ResumeError, match=f"{re.escape(name)} differs"):
        await sweep(state, fake=fake, resume=True, **change)
    assert fake.bodies == []


@pytest.mark.asyncio
async def test_a_run_of_another_name_has_its_own_checkpoint_and_starts_fresh(tmp_path):
    await interrupt_after(tmp_path, 2)
    fake = FakeBench()
    result = await sweep(tmp_path, fake=fake, resume=True, hardware="Other GPU")
    assert len(result["points"]) == 4
    assert len(fake.bodies) == WARMUP + PER_POINT * 4
    assert len(read_partial(tmp_path)["points"]) == 2  # the first run's file is untouched


@pytest.mark.asyncio
async def test_resume_refuses_a_partial_that_is_not_json(tmp_path):
    partial_file(tmp_path).write_text("{ not json", encoding="utf-8")
    with pytest.raises(ResumeError, match="not readable"):
        await sweep(tmp_path, resume=True)


@pytest.mark.asyncio
async def test_resume_refuses_a_file_that_is_not_marked_incomplete(tmp_path):
    await interrupt_after(tmp_path, 2)
    partial = read_partial(tmp_path)
    del partial["complete"]
    partial_file(tmp_path).write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ResumeError, match="complete"):
        await sweep(tmp_path, resume=True)


@pytest.mark.asyncio
async def test_resume_refuses_more_points_than_rates(tmp_path):
    await sweep(tmp_path)
    partial = read_partial(tmp_path)
    partial["points"].append(partial["points"][0])
    partial_file(tmp_path).write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ResumeError, match="5 points but this run has 4 rates"):
        await sweep(tmp_path, resume=True)


# --- the results glob never reads a partial ----------------------------------------------------------


@pytest.mark.asyncio
async def test_load_results_rejects_a_partial_in_the_results_directory(tmp_path):
    await interrupt_after(tmp_path, 2)
    with pytest.raises(ResultsError, match="complete"):
        load_results(tmp_path)


def test_load_results_rejects_any_file_marked_incomplete(tmp_path):
    data = json.loads(
        (Path(__file__).parent / "fixtures" / "bench" / "nanoserve_fixture.json").read_text()
    )
    (tmp_path / "ok.json").write_text(json.dumps(data), encoding="utf-8")
    assert len(load_results(tmp_path)) == 1
    (tmp_path / "bad.json").write_text(json.dumps({**data, "complete": False}), encoding="utf-8")
    with pytest.raises(ResultsError, match="bad.json.*complete"):
        load_results(tmp_path)
    (tmp_path / "bad.json").write_text(json.dumps({**data, "complete": True}), encoding="utf-8")
    assert len(load_results(tmp_path)) == 2
