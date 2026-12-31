"""Helpers of the CUDA tests on the T4: a launch counter, a spy on the model runner, and a
teacher-forced run of one checkpoint through the scheduler and the runner.

They live here so that no test module imports another one. Importing this module imports neither
Triton nor CUDA; the functions need a CUDA device when they run.

``count_launches`` wraps ``nanoserve.attention.triton_paged._launch`` (a module global), so a
count above 0 proves the kernel ran and a count of 0 proves the reference ran.
``teacher_forced_run`` prefills one prompt and then feeds a fixed list of ids one step at a time,
which is the method of ``test_tiny_models_triton_matches_reference`` (Task 3) on a real checkpoint.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass

import pytest
import torch

from nanoserve.attention import triton_paged
from nanoserve.config import SamplingParams
from nanoserve.engine.model_runner import ModelRunner
from nanoserve.kv import KVCache
from nanoserve.model import build_model
from nanoserve.scheduler import Sequence
from tests.scheduler_helpers import make_scheduler


def count_launches(monkeypatch) -> list[int]:
    """Wrap ``triton_paged._launch``; the returned list gets one entry per kernel launch."""
    launches: list[int] = []
    real_launch = triton_paged._launch

    def counting(*args, **kwargs):
        launches.append(1)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(triton_paged, "_launch", counting)
    return launches


@dataclass
class StepRecord:
    """One ``ModelRunner.execute`` call: which backend, what it ran, what it launched."""

    backend: str
    mixed: bool  # at least one prefill row and at least one decode row
    pure_decode: bool  # every row is a decode row
    launched: int  # kernel launches during the call
    request_ids: list[str]  # the sampling rows, in row order
    logits: torch.Tensor  # float32 on the CPU, one row per sampling sequence


def spy_runner(monkeypatch, launches: list[int]) -> list[StepRecord]:
    """Record every ``ModelRunner.execute`` call (all runners, in call order)."""
    records: list[StepRecord] = []
    real_execute = ModelRunner.execute

    def spying(self, scheduled):
        # A decode row has its whole prompt in the cache and one token to process.
        decode = [
            item.num_tokens == 1 and item.seq.num_computed_tokens >= item.seq.prompt_len
            for item in scheduled
        ]
        before = len(launches)
        out = real_execute(self, scheduled)
        records.append(
            StepRecord(
                backend=self.model.attention_backend,
                mixed=any(decode) and not all(decode),
                pure_decode=all(decode),
                launched=len(launches) - before,
                request_ids=[seq.request_id for seq in out.sampling_seqs],
                logits=out.logits.float().cpu(),
            )
        )
        return out

    monkeypatch.setattr(ModelRunner, "execute", spying)
    return records


def skip_unless_native_bf16(dtype: torch.dtype | None) -> None:
    """Skip the running test when ``dtype`` is bfloat16 and this GPU has no native bfloat16.

    ``torch.cuda.is_bf16_supported()`` answers True on a Kaggle T4 (it emulates), so the gate asks
    ``including_emulation=False``: the answer is then the hardware's. The skip reason names the
    capability, so a skipped report says why; any other dtype passes through.
    """
    if dtype is not torch.bfloat16:
        return
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device: the bfloat16 cases need one with native bfloat16")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip(
            "this GPU has no native bfloat16 (torch.cuda.is_bf16_supported"
            "(including_emulation=False) is False); the A100 runs these cases"
        )


def free_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def top_two_gap(row: torch.Tensor) -> float:
    """The highest logit minus the second highest of one row."""
    top = row.topk(2).values
    return (top[0] - top[1]).item()


def all_finite(*tensors: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def finite_max(values: list[float]) -> float:
    """The maximum of ``values``, which must all be finite (``max`` would ignore a NaN)."""
    assert all(math.isfinite(v) for v in values), values
    return max(values)


def teacher_forced_run(
    path: str,
    backend: str,
    dtype: torch.dtype,
    prompt_ids: list[int],
    steps: int,
    forced: list[int] | None = None,
    block_size: int = 16,
) -> tuple[list[torch.Tensor], list[int]]:
    """Prefill ``prompt_ids`` in one step, then ``steps`` single-token decode steps.

    Returns the float32 CPU logits row of every step (``steps + 1`` of them: the prefill's, then
    one per decode step) and the id chosen after each step. With ``forced=None`` the choice is
    the row's argmax (the reference run); with ``forced`` (``steps`` ids) the decode steps are
    fed those ids, whatever this backend's own argmax is (teacher forcing).
    """
    model, _, _ = build_model(path, device="cuda", dtype=dtype, attention_backend=backend)
    total = len(prompt_ids) + steps
    num_blocks = -(-total // block_size) + 4
    kv = KVCache(
        model.num_layers,
        num_blocks,
        block_size,
        model.num_kv_heads,
        model.head_dim,
        model.dtype,
        model.device,
    )
    scheduler = make_scheduler(
        num_blocks,
        total + 1,
        max_num_batched_tokens=len(prompt_ids) + block_size,
        block_size=block_size,
        max_num_seqs=1,
    )
    seq = Sequence(list(prompt_ids), SamplingParams(max_tokens=steps + 1))
    scheduler.add_sequence(seq)
    runner = ModelRunner(model, kv)

    rows: list[torch.Tensor] = []
    choices: list[int] = []
    for step in range(steps + 1):
        scheduled = scheduler.schedule().scheduled
        assert [item.seq for item in scheduled] == [seq]
        out = runner.execute(scheduled)
        assert out.logits.shape[0] == 1
        row = out.logits[0].float().cpu()
        choice = int(row.argmax()) if forced is None or step == steps else forced[step]
        rows.append(row)
        choices.append(choice)
        samples = seq.will_sample_this_step()
        seq.advance_computed()
        if samples:
            seq.append_output_token(choice)
    del runner, kv, model, scheduler
    free_cuda()
    return rows, choices
