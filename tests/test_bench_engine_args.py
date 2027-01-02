"""The engine-agnostic parts of the harness: injected stamps, ``--engine`` and the fixed-length
workload on the command line (S11, Task 3, plan D4 and D5).

The server is the scripted fake of ``tests/bench_helpers.py`` under a real uvicorn; the tokenizer
is a one-token-per-word stand-in, so no weights are read.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import subprocess
from typing import Any

import pytest

from bench import run_ours
from bench.report import load_results
from bench.sweep import run_sweep
from bench.workloads.sharegpt import WorkItem, iter_sharegpt, workload_meta, workload_sha256
from tests.bench_helpers import PROMPT_TOKENS, FakeBench
from tests.server_helpers import UvicornServer, within

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sharegpt_fixture.json"
TIMEOUT = 30.0
MAX_TOKENS = 7
SWEEP = {
    "seed": 3,
    "temperature": 0.0,
    "slo_ttft_ms": 2000.0,
    "slo_tpot_ms": 200.0,
    "request_timeout": TIMEOUT,
    "health_interval": 0.02,
    "model_label": "fake",
}
HEALTH_STAMP = {
    "status": "ok",
    "engine": {"device": "mps", "dtype": "torch.bfloat16"},
    "env": {"chip": "Apple M6", "platform": "macOS-client-like", "git_commit": "abc"},
}
INJECTED = {
    "engine": {"dtype": "torch.bfloat16", "vllm_version": "0.36.0"},
    "env": {"gpu_name": "NVIDIA A100-SXM4-40GB", "vllm": "0.36.0"},
}


def make_items(count: int) -> list[WorkItem]:
    return [
        WorkItem(prompt=f"prompt {i}", prompt_len=2, max_tokens=MAX_TOKENS) for i in range(count)
    ]


async def sweep(fake: FakeBench, engine: str = "nanoserve", **extra: Any) -> dict[str, Any]:
    items = make_items(1 + 2)
    with UvicornServer(fake.app) as server:
        return await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                engine=engine,
                items=items,
                workload=workload_meta(items, seed=3, path_sha256=None),
                rates=[math.inf],
                warmup=1,
                **{**SWEEP, **extra},
            ),
        )


# --- injected hardware and stamp ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_injected_stamp_and_hardware_replace_the_health_ones():
    result = await sweep(
        FakeBench(health=[HEALTH_STAMP]),
        engine="vllm",
        hardware="A100 label",
        server_stamp=INJECTED,
    )
    assert result["engine"] == "vllm"
    assert result["hardware"] == "A100 label"
    assert result["server"] == INJECTED
    assert "Apple M6" not in json.dumps(result["server"])


@pytest.mark.asyncio
async def test_an_injected_hardware_alone_keeps_the_health_stamp():
    result = await sweep(FakeBench(health=[HEALTH_STAMP]), hardware="A100 label")
    assert result["hardware"] == "A100 label"
    assert result["server"]["engine"] == HEALTH_STAMP["engine"]


@pytest.mark.asyncio
async def test_an_injected_stamp_alone_gives_the_hardware_label_from_it():
    stamp = {
        "engine": {"device": "cuda"},
        "env": {"gpu_name": "NVIDIA A100-SXM4-40GB"},
    }
    result = await sweep(FakeBench(health=[HEALTH_STAMP]), server_stamp=stamp)
    assert result["hardware"] == "NVIDIA A100-SXM4-40GB"
    assert result["server"] == stamp


@pytest.mark.asyncio
async def test_an_injected_stamp_may_have_no_engine_or_env():
    result = await sweep(FakeBench(), hardware="H", server_stamp={"engine": None, "env": None})
    assert result["server"] == {"engine": None, "env": None}


@pytest.mark.asyncio
async def test_without_injection_the_health_stamp_is_used_as_before():
    result = await sweep(FakeBench(health=[HEALTH_STAMP]))
    assert result["hardware"] == "Apple M6 (MPS)"
    assert result["server"]["env"] == HEALTH_STAMP["env"]


@pytest.mark.asyncio
async def test_the_server_must_still_answer_health_with_injection():
    with pytest.raises(RuntimeError, match="not ready"):
        await sweep(FakeBench(health=[503]), hardware="H", server_stamp=INJECTED)


# --- the command line ---------------------------------------------------------------------------------


def cli(tmp_path: pathlib.Path, *extra: str, rates: str = "inf", ckpt: bool = True) -> list[str]:
    return [
        "--dataset-path",
        str(FIXTURE),
        "--dataset-sha256",
        "none",
        "--num-requests",
        "2",
        "--rates",
        rates,
        "--warmup",
        "1",
        "--out-dir",
        str(tmp_path / "out"),
        *(["--checkpoint-dir", str(tmp_path / "ckpt")] if ckpt else []),
        "--server-log",
        str(tmp_path / "server.log"),
        "--health-interval",
        "0.05",
        "--model-label",
        "label x",
        *extra,
    ]


@pytest.fixture
def words(monkeypatch):
    """One token per word, in place of the tokenizer: no weights are read."""
    monkeypatch.setattr(run_ours, "tokenizer_encoder", lambda model: str.split)
    monkeypatch.setattr(run_ours, "tokenizer_codec", lambda model: (str.split, " ".join))


def test_engine_vllm_names_the_file_and_the_json_vllm(tmp_path, words, capsys):
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps(INJECTED), encoding="utf-8")
    fake = FakeBench()
    with UvicornServer(fake.app) as server:
        code = run_ours.main(
            [
                "--base-url",
                server.url,
                "--engine",
                "vllm",
                "--hardware",
                "NVIDIA A100-SXM4-40GB",
                "--stamp-json",
                str(stamp),
                *cli(tmp_path),
            ]
        )
    assert code == 0, capsys.readouterr().err
    files = list((tmp_path / "out").glob("*.json"))
    assert [f.name for f in files] == ["vllm__nvidia-a100-sxm4-40gb__label-x__sharegpt.json"]
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["engine"] == "vllm"
    assert data["hardware"] == "NVIDIA A100-SXM4-40GB"
    assert data["server"] == INJECTED
    assert load_results(tmp_path / "out")


def test_the_default_engine_is_nanoserve(tmp_path, words, capsys):
    fake = FakeBench()
    with UvicornServer(fake.app) as server:
        assert run_ours.main(["--base-url", server.url, *cli(tmp_path)]) == 0
    capsys.readouterr()
    assert [f.name for f in (tmp_path / "out").glob("*.json")] == [
        "nanoserve__unknown__label-x__sharegpt.json"
    ]


def test_the_checkpoint_goes_under_the_out_dir_and_the_results_glob_skips_it(tmp_path, words):
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(["--base-url", server.url, *cli(tmp_path, ckpt=False)])
    assert code == 0
    checkpoints = list((tmp_path / "out" / ".checkpoints").glob("*.partial.json"))
    assert [c.name for c in checkpoints] == ["nanoserve__unknown__label-x__sharegpt.partial.json"]
    assert json.loads(checkpoints[0].read_text(encoding="utf-8"))["complete"] is False
    assert len(load_results(tmp_path / "out")) == 1  # the checkpoint is not a result


def test_hardware_alone_names_the_file_of_a_nanoserve_run(tmp_path, words):
    fake = FakeBench()
    with UvicornServer(fake.app) as server:
        code = run_ours.main(["--base-url", server.url, "--hardware", "Some GPU", *cli(tmp_path)])
    assert code == 0
    assert [f.name for f in (tmp_path / "out").glob("*.json")] == [
        "nanoserve__some-gpu__label-x__sharegpt.json"
    ]


def test_engine_vllm_with_serve_is_refused_and_nothing_starts(tmp_path, words, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(run_ours.subprocess, "Popen", refuse)
    code = run_ours.main(["--serve", "some-model", "--engine", "vllm", *cli(tmp_path)])
    assert code == 1
    err = capsys.readouterr().err
    assert "--engine vllm" in err and "--serve" in err


def test_engine_vllm_with_a_stamp_but_no_hardware_is_refused(tmp_path, words, capsys):
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps(INJECTED), encoding="utf-8")
    code = run_ours.main(
        ["--base-url", "http://127.0.0.1:9", "--engine", "vllm", "--stamp-json", str(stamp)]
        + cli(tmp_path)
    )
    assert code == 1
    assert "--hardware" in capsys.readouterr().err


def test_engine_vllm_needs_a_hardware_label_or_a_stamp_file(tmp_path, words, capsys):
    # Neither: the file would say hardware "unknown" and carry no dtype, so no ratio is possible.
    code = run_ours.main(["--base-url", "http://127.0.0.1:9", "--engine", "vllm", *cli(tmp_path)])
    assert code == 1
    assert "--hardware" in capsys.readouterr().err


def test_a_hardware_label_alone_is_enough_for_engine_vllm(tmp_path, words):
    with UvicornServer(FakeBench().app) as server:
        args = ["--base-url", server.url, "--engine", "vllm", "--hardware", "A100"]
        assert run_ours.main([*args, *cli(tmp_path)]) == 0


def test_stamp_json_with_serve_is_refused_and_nothing_starts(tmp_path, words, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(run_ours.subprocess, "Popen", refuse)
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps(INJECTED), encoding="utf-8")
    code = run_ours.main(["--serve", "some-model", "--stamp-json", str(stamp), *cli(tmp_path)])
    assert code == 1
    err = capsys.readouterr().err
    assert "--stamp-json" in err and "--serve" in err


@pytest.mark.parametrize(
    "content",
    ["{ not json", "[1, 2]", '{"engine": 3}', '{"env": "x"}', '{"other": {}}'],
)
def test_a_bad_stamp_file_is_refused_before_anything_runs(tmp_path, words, capsys, content):
    stamp = tmp_path / "stamp.json"
    stamp.write_text(content, encoding="utf-8")
    code = run_ours.main(
        ["--base-url", "http://127.0.0.1:9", "--hardware", "H", "--stamp-json", str(stamp)]
        + cli(tmp_path)
    )
    assert code == 1
    assert "--stamp-json" in capsys.readouterr().err


def test_a_missing_stamp_file_is_refused(tmp_path, words, capsys):
    code = run_ours.main(
        ["--base-url", "http://127.0.0.1:9", "--hardware", "H", "--stamp-json", "nope.json"]
        + cli(tmp_path)
    )
    assert code == 1
    assert "--stamp-json" in capsys.readouterr().err


def test_resume_finishes_through_the_command_line(tmp_path, words, capsys):
    final = tmp_path / "out" / "nanoserve__h__label-x__sharegpt.json"
    first = FakeBench()
    with UvicornServer(first.app) as server:
        args = ["--base-url", server.url, "--hardware", "H", *cli(tmp_path, rates="inf,inf")]
        assert run_ours.main(args) == 0
    assert (tmp_path / "ckpt" / "nanoserve__h__label-x__sharegpt.partial.json").exists()
    assert capsys.readouterr().out.count("rate inf") == 2

    final.unlink()  # the final file is gone; the checkpoint says every point is done
    second = FakeBench()
    with UvicornServer(second.app) as server:
        args = ["--base-url", server.url, "--hardware", "H", "--resume"]
        code = run_ours.main([*args, *cli(tmp_path, rates="inf,inf")])
    assert code == 0
    assert second.bodies == []  # nothing is sent
    assert final.exists()
    assert len(load_results(tmp_path / "out")[0]["points"]) == 2


def test_resume_that_does_not_match_exits_1_with_the_reason(tmp_path, words, capsys):
    with UvicornServer(FakeBench().app) as server:
        args = ["--base-url", server.url, "--hardware", "H", *cli(tmp_path)]
        assert run_ours.main(args) == 0
    (tmp_path / "out" / "nanoserve__h__label-x__sharegpt.json").unlink()
    capsys.readouterr()
    with UvicornServer(FakeBench().app) as server:
        args = ["--base-url", server.url, "--hardware", "H", "--resume", "--seed", "5"]
        code = run_ours.main([*args, *cli(tmp_path)])
    assert code == 1
    assert "cannot resume" in capsys.readouterr().err


# --- --overwrite reaches the checkpoint, and a failed point names the partial -------------------------


def test_overwrite_lets_a_rerun_replace_the_checkpoint_of_a_finished_run(tmp_path, words, capsys):
    """Partial left, final file gone: refused without ``--overwrite``, runs with it.

    ``--overwrite`` is passed to ``run_sweep`` as ``replace_checkpoint``; without that wiring the
    second run would be refused for the points the old checkpoint holds.
    """
    partial = tmp_path / "ckpt" / "nanoserve__h__label-x__sharegpt.partial.json"
    final = tmp_path / "out" / "nanoserve__h__label-x__sharegpt.json"
    with UvicornServer(FakeBench().app) as server:
        args = ["--base-url", server.url, "--hardware", "H", *cli(tmp_path)]
        assert run_ours.main(args) == 0
        assert partial.exists()
        final.unlink()
        capsys.readouterr()

        again = FakeBench()
        with UvicornServer(again.app) as second:
            args = ["--base-url", second.url, "--hardware", "H", *cli(tmp_path)]
            assert run_ours.main(args) == 1
            err = capsys.readouterr().err
            assert str(partial) in err and "--resume" in err
            assert again.bodies == [] and not final.exists()

            assert run_ours.main([*args, "--overwrite"]) == 0
            assert len(again.bodies) == 1 + 2  # the run was repeated, not resumed
    assert final.exists()


@pytest.mark.asyncio
async def test_a_failed_point_check_names_the_partial_and_the_resume_flag(tmp_path):
    """The point that fails ``check_point`` is not kept, the earlier ones are: say where they are."""
    items = make_items(1 + 2 * 2)
    calls: list[int] = []

    def check(point: dict[str, Any]) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("fixed_len point at rate inf: every request failed (x); nothing")

    with UvicornServer(FakeBench().app) as server, pytest.raises(ValueError) as caught:
        await within(
            TIMEOUT * 2,
            run_sweep(
                server.url,
                engine="nanoserve",
                items=items,
                workload=workload_meta(items, seed=3, path_sha256=None),
                rates=[math.inf, math.inf],
                warmup=1,
                hardware="H",
                checkpoint_path=tmp_path,
                check_point=check,
                **SWEEP,
            ),
        )
    message = str(caught.value)
    partial = tmp_path / "nanoserve__h__fake__sharegpt.partial.json"
    assert message.startswith("fixed_len point at rate inf: every request failed")
    assert str(partial) in message and "--resume" in message and "1 finished point" in message
    assert len(json.loads(partial.read_text())["points"]) == 1


# --- the fixed-length workload ------------------------------------------------------------------------


def parse(tmp_path, *extra: str):
    return run_ours.build_parser().parse_args(["--base-url", "http://x", *cli(tmp_path), *extra])


def test_workload_fixed_len_is_built_by_prepare_from_the_sharegpt_sample(tmp_path, words):
    args = parse(
        tmp_path, "--workload", "fixed_len", "--prompt-tokens", "3", "--output-tokens", "4"
    )
    items, workload = run_ours.prepare(args, "tok")
    assert len(items) == 1 + 2  # warmup plus num_requests * rates
    assert {item.max_tokens for item in items} == {4}
    assert all(len(item.prompt.split()) == 3 for item in items)
    assert workload["name"] == "fixed_len"
    assert workload["prompt_tokens"] == 3 and workload["output_tokens"] == 4
    assert workload["workload_sha256"] == workload_sha256(items)
    assert workload["num_items"] == len(items)
    # D5: the source is the sample's prompts joined with a newline, in the seeded order.
    prompts = [
        item.prompt
        for item in iter_sharegpt(FIXTURE, seed=0, encode=str.split, expected_sha256=None)
    ]
    sources = {
        hashlib.sha256("\n".join(prompts[:k]).encode("utf-8")).hexdigest()
        for k in range(1, len(prompts) + 1)
    }
    assert workload["source_sha256"] in sources
    assert workload["dataset"] and workload["file_name"] == FIXTURE.name
    assert workload["verified"] is False  # --dataset-sha256 none


def test_workload_sharegpt_stays_the_default(tmp_path, words):
    _, workload = run_ours.prepare(parse(tmp_path), "tok")
    assert workload["name"] == "sharegpt"


def test_fixed_len_needs_both_sizes(tmp_path, words, capsys):
    code = run_ours.main(["--workload", "fixed_len", "--prompt-tokens", "3", *cli(tmp_path)])
    assert code == 1
    assert "--output-tokens" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--prompt-tokens", "--output-tokens"])
def test_the_sizes_belong_to_fixed_len_only(tmp_path, words, capsys, flag):
    code = run_ours.main([flag, "3", *cli(tmp_path)])
    assert code == 1
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["0", "-2"])
def test_the_sizes_must_be_positive(tmp_path, words, capsys, bad):
    code = run_ours.main(
        ["--workload", "fixed_len", "--prompt-tokens", bad, "--output-tokens", "3", *cli(tmp_path)]
    )
    assert code == 1
    assert "--prompt-tokens" in capsys.readouterr().err


def test_the_run_checks_the_token_totals_of_a_fixed_len_point(tmp_path, words, capsys):
    """The fake server reports ``PROMPT_TOKENS`` prompt tokens per request: sizes that match pass."""
    sizes = ["--prompt-tokens", str(PROMPT_TOKENS), "--output-tokens", "3"]
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(
            ["--base-url", server.url, "--workload", "fixed_len", *sizes, *cli(tmp_path)]
        )
    assert code == 0, capsys.readouterr().err
    assert [f.name for f in (tmp_path / "out").glob("*.json")] == [
        "nanoserve__unknown__label-x__fixed-len.json"
    ]
    data = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert data["workload"]["name"] == "fixed_len"
    assert data["points"][0]["total_prompt_tokens"] == 2 * PROMPT_TOKENS
    assert data["points"][0]["total_completion_tokens"] == 2 * 3


def test_a_server_that_counts_other_prompt_tokens_fails_the_run(tmp_path, words, capsys):
    sizes = ["--prompt-tokens", "3", "--output-tokens", "3"]  # the fake reports PROMPT_TOKENS
    with UvicornServer(FakeBench().app) as server:
        code = run_ours.main(
            ["--base-url", server.url, "--workload", "fixed_len", *sizes, *cli(tmp_path)]
        )
    assert code == 1
    err = capsys.readouterr().err
    assert "total_prompt_tokens" in err
    assert list((tmp_path / "out").glob("*.json")) == []


def test_importing_bench_starts_no_process_and_no_vllm_import():
    code = (
        "import sys, bench.run_ours, bench.sweep, bench.report, bench.workloads.fixed_len;"
        "bad = [m for m in ('vllm', 'modal', 'matplotlib', 'triton') if m in sys.modules];"
        "assert not bad, bad"
    )
    done = subprocess.run(
        ["uv", "run", "python", "-c", code], check=False, cwd=ROOT, capture_output=True
    )
    assert done.returncode == 0, done.stderr.decode()
