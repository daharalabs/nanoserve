"""Flatten one scheduler step into the model's tensors and read back the sampling logits.

Continuous batching runs one forward pass over a mix of prefill chunks and decode tokens from
many sequences. ``ModelRunner.execute`` turns the scheduler's decision into the flat batch the
model takes:

- ``input_ids`` and ``positions``: every scheduled token, concatenated across sequences, each
  with its position inside its own sequence;
- ``AttentionMetadata``: each sequence's query length and the physical slots of its whole
  context, with ``slot_mapping`` derived from those slots (``from_context_slots``), so the new
  tokens are written exactly where attention reads them;
- for the Triton backend only, ``block_tables`` and ``seq_lens`` (``build_block_tables``): each
  sequence's blocks and context length as int32 tensors, which the decode kernel reads instead
  of the slots. The reference backend is called without them.

It then projects only the last row of each sequence that samples this step to logits (a
whole prefill's logits are never materialised) and packs those sequences' sampling parameters.

It must be called right after ``Scheduler.schedule()``: each running sequence's block table then
already holds ``num_computed_tokens + num_scheduled_tokens`` tokens. It reads the sequences and
never advances one; the engine does that after sampling.
"""

from __future__ import annotations

from collections.abc import Sequence as Seq
from dataclasses import dataclass

import torch

from nanoserve.attention import AttentionMetadata
from nanoserve.engine.sampler import SamplingMetadata, build_sampling_metadata
from nanoserve.kv import KVCache
from nanoserve.model.base import PagedCausalLM
from nanoserve.scheduler import ScheduledSequence, Sequence


def build_block_tables(
    block_ids: list[list[int]], seq_lens: list[int], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's int32 inputs: ``(num_seqs, max_blocks)`` block ids and ``(num_seqs,)`` lengths.

    ``block_ids[i]`` is the physical blocks sequence ``i`` needs for its context, in logical
    order; a shorter row is right-padded with 0, a block the kernel never reads because it
    stops at ``seq_lens[i]``. Each tensor is built with one host-to-device copy. Raises
    ``ValueError`` for an empty batch or lists of different lengths.
    """
    if not block_ids:
        raise ValueError("block_ids must hold at least one sequence")
    if len(block_ids) != len(seq_lens):
        raise ValueError(
            f"block_ids has {len(block_ids)} rows but seq_lens has {len(seq_lens)} entries"
        )
    width = max(1, max(len(row) for row in block_ids))
    rows = [row + [0] * (width - len(row)) for row in block_ids]
    return (
        torch.tensor(rows, dtype=torch.int32, device=device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
    )


@dataclass
class ModelRunnerOutput:
    """What one forward pass hands back: a logits row per sampling sequence, in schedule order.

    ``logits`` is ``(len(sampling_seqs), vocab)`` in the model dtype, with zero rows allowed
    (every scheduled sequence is mid-prompt). ``sampling_metadata`` has one entry per row.
    """

    logits: torch.Tensor
    sampling_seqs: list[Sequence]
    sampling_metadata: SamplingMetadata


class ModelRunner:
    """Runs the model over a scheduled step, on the model's device, against one KV pool."""

    def __init__(self, model: PagedCausalLM, kv_cache: KVCache) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.device = model.device

    def _tensor(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device=self.device)

    def execute(self, scheduled: Seq[ScheduledSequence]) -> ModelRunnerOutput:
        """Run one forward pass for ``scheduled`` and return the logits of the rows that sample.

        Callers must skip this when nothing is scheduled: an empty batch raises ``ValueError``.
        So does an entry whose ``num_tokens`` differs from its sequence's ``num_scheduled_tokens``
        (the scheduler sets both; a disagreement would read the wrong logits row).
        """
        input_ids: list[int] = []
        positions: list[int] = []
        query_lens: list[int] = []
        context_slots: list[torch.Tensor] = []
        logits_rows: list[int] = []  # flat index of the last token of each sampling sequence
        sampling_seqs: list[Sequence] = []
        block_ids: list[list[int]] = []  # the Triton backend's tables, built from these
        context_lens: list[int] = []

        for item in scheduled:
            seq, chunk = item.seq, item.num_tokens
            if chunk != seq.num_scheduled_tokens:
                raise ValueError(
                    f"{seq.request_id!r} is scheduled for {chunk} tokens but its "
                    f"num_scheduled_tokens is {seq.num_scheduled_tokens}"
                )
            start = seq.num_computed_tokens
            end = start + chunk
            input_ids += seq.tokens_at(start, end)
            positions += range(start, end)
            context_slots.append(self._tensor(seq.block_table.slots_for_range(0, end)))
            needed = -(-end // seq.block_table.block_size)
            block_ids.append(seq.block_table.blocks[:needed])
            context_lens.append(end)
            query_lens.append(chunk)
            if seq.will_sample_this_step():
                logits_rows.append(len(input_ids) - 1)
                sampling_seqs.append(seq)

        meta = AttentionMetadata.from_context_slots(context_slots, query_lens)
        # Host-side work first, so that on CUDA it overlaps the forward pass.
        logits_index = self._tensor(logits_rows)
        sampling_metadata = build_sampling_metadata(
            [seq.sampling_params for seq in sampling_seqs], self.device
        )
        tables = {}
        if self.model.attention_backend == "triton":
            block_tables, seq_lens = build_block_tables(block_ids, context_lens, self.device)
            tables = {"block_tables": block_tables, "seq_lens": seq_lens}
        with torch.no_grad():
            # The reference backend is called with four positional arguments, as before S10.
            hidden = self.model.forward(
                self._tensor(input_ids), self._tensor(positions), self.kv_cache, meta, **tables
            )
            logits = self.model.compute_logits(hidden, logits_index)
        return ModelRunnerOutput(logits, sampling_seqs, sampling_metadata)
