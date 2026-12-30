"""``ModelRunner`` flattens one scheduler step into model tensors and returns sampling logits.

Every test builds a real ``Scheduler`` over a scrambled ``BlockAllocator`` and drives
``schedule()`` by hand, so the block tables are scattered and interleaved, and acts as the engine
between steps (advance, append a token). ``PagedRunner`` replays the same work on its own pool and
is the equality oracle; HF (FP32, CPU) is the independent one. The setup is that of the plan's
mixed step: a sequence that decodes, a fresh 11-token prefill, and a 5-token chunk of a 9-token
prompt that does not finish it, which needs a budget of 17 and a block size of 3 (the plan-wide
budget of 7 would chunk the first prefill).

Tolerances: the observed maximum is in the comment next to each one; the tolerance is the smallest
round number (one significant digit) at least ten times larger, and a measured 0 is ``torch.equal``.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from scheduler_helpers import make_scheduler

from nanoserve.attention import AttentionMetadata
from nanoserve.config import SamplingParams
from nanoserve.engine.model_runner import ModelRunner, ModelRunnerOutput, build_block_tables
from nanoserve.engine.sampler import build_sampling_metadata
from nanoserve.kv import KVCache
from nanoserve.model import build_model
from nanoserve.model.base import PagedCausalLM
from nanoserve.scheduler import ScheduledSequence, Sequence
from tests.engine_helpers import write_tiny_engine_checkpoint
from tests.model_helpers import PagedRunner, assert_close, hf_last_logits
from tests.tiny_model import load_hf_gemma_reference, load_hf_reference, random_token_ids

BLOCK = 3
BUDGET = 17
NUM_BLOCKS = 40
DECODE_PROMPT = 6
DECODE_TOKEN = 17  # the token the decoding sequence "sampled" in its first step
PREFILL_LEN = 11
CHUNK_PROMPT = 9
CHUNK_LEN = 5

ARCHS = ["qwen3", "gemma3"]


@pytest.fixture(scope="module", params=ARCHS)
def arch(request):
    return request.param


@pytest.fixture(scope="module")
def checkpoint(arch, tmp_path_factory):
    return write_tiny_engine_checkpoint(tmp_path_factory.mktemp(arch), arch=arch, seed=3)


@pytest.fixture(scope="module")
def hf_model(arch, checkpoint):
    load = load_hf_reference if arch == "qwen3" else load_hf_gemma_reference
    return load(checkpoint)


class World:
    """A model, its pool, a scheduler over a scrambled allocator, and the runner under test."""

    def __init__(self, path, device="cpu", *, budget=BUDGET, seed=11) -> None:
        self.model, _, _ = build_model(str(path), device=device, dtype=torch.float32)
        self.kv = KVCache(
            self.model.num_layers,
            NUM_BLOCKS,
            BLOCK,
            self.model.num_kv_heads,
            self.model.head_dim,
            self.model.dtype,
            self.model.device,
        )
        self.scheduler = make_scheduler(
            NUM_BLOCKS, 64, max_num_batched_tokens=budget, block_size=BLOCK, max_num_seqs=4
        )
        allocator = self.scheduler.allocator
        order = torch.randperm(NUM_BLOCKS, generator=torch.Generator().manual_seed(seed))
        blocks = [allocator.allocate() for _ in range(NUM_BLOCKS)]
        for index in order.tolist():
            allocator.free(blocks[index])
        self.runner = ModelRunner(self.model, self.kv)

    def add(self, prompt, **sampling) -> Sequence:
        seq = Sequence(prompt, SamplingParams(max_tokens=8, **sampling))
        self.scheduler.add_sequence(seq)
        return seq

    def advance(self, scheduled, token=DECODE_TOKEN) -> None:
        """What the engine does after the runner: advance, and append a token where it sampled."""
        for item in scheduled:
            samples = item.seq.will_sample_this_step()
            item.seq.advance_computed()
            if samples:
                item.seq.append_output_token(token)


@dataclasses.dataclass
class Mixed:
    world: World
    decode: Sequence
    prefill: Sequence
    chunk: Sequence
    scheduled: list
    out: ModelRunnerOutput

    @property
    def prompts(self):
        return {
            "decode": self.decode.prompt_token_ids,
            "prefill": self.prefill.prompt_token_ids,
            "chunk": self.chunk.prompt_token_ids,
        }


def run_mixed(
    path,
    device="cpu",
    *,
    decode_params=None,
    prefill_params=None,
    chunk_params=None,
    order=("decode", "prefill", "chunk"),
):
    """Step 1 prefills the decoding sequence; step 2 is the mixed step, run through the runner.

    ``order`` names the entries handed to the runner (``schedule()`` itself returns decode,
    prefill, chunk): a subset or a permutation of the real output, whose block tables are all
    in place, so a non-sampling sequence can sit between sampling ones, which the scheduler's
    own order never produces (a chunk that stops short of its prompt takes the whole budget).
    """
    world = World(path, device)
    decode = world.add(random_token_ids(DECODE_PROMPT, seed=10), **(decode_params or {}))
    first = world.scheduler.schedule().scheduled
    world.runner.execute(first)
    world.advance(first)
    assert decode.num_computed_tokens == DECODE_PROMPT and decode.output_token_ids == [DECODE_TOKEN]

    prefill = world.add(random_token_ids(PREFILL_LEN, seed=11), **(prefill_params or {}))
    chunk = world.add(random_token_ids(CHUNK_PROMPT, seed=12), **(chunk_params or {}))
    scheduled = world.scheduler.schedule().scheduled
    assert [item.seq for item in scheduled] == [decode, prefill, chunk]
    assert [item.num_tokens for item in scheduled] == [1, PREFILL_LEN, CHUNK_LEN]
    by_name = dict(zip(("decode", "prefill", "chunk"), scheduled))
    scheduled = [by_name[name] for name in order]
    out = world.runner.execute(scheduled)
    return Mixed(world, decode, prefill, chunk, scheduled, out)


# ---------------------------------------------------------------------------------------
# logits: the PagedRunner oracle and HF

# Measured maximum absolute difference of the two sampling rows of the mixed step (three runs each,
# identical every time), on Apple M6, torch 2.15.0, transformers 5.22.2, the default 2 torch threads:
#   against PagedRunner (a different scatter of blocks): exactly 0 on CPU and on MPS, both models.
#     Both are asserted with torch.equal. The MPS file was run 5 more times for this (8 runs in all)
#     and every run was bit-equal; an MPS run that differs would be a finding to measure, not to
#     absorb in a borrowed bound. The oracle projects only the two sampling rows through the head,
#     as the runner does (``oracle_sampling_logits``). It used to call ``PagedRunner.step``, which
#     projects all three rows. This test failed by 7.15e-7 (Qwen3) and 9.54e-7 (Gemma 3) on ubuntu
#     CI runners in runs 47502224793 (PR #51's first CI), 47518751364 and 47514496642; the last two
#     passed on a re-run of the same commit, and the same tests passed on later commits. The
#     likely cause (a hypothesis, not measured on those CPUs) is that the head's last bits depend
#     on the row count and the row's position, and on the CPU. On this Mac (CPU, 2 threads) the
#     dependence exists but not for the mixed-step order: rows 0 and 1 of a 3-row head equal the
#     2-row head exactly, while a 1-row head against a 2-row head differs by 7.15e-7 (Qwen3) and
#     4.77e-7 (Gemma 3) for the order chunk-decode, and the 2 sampling rows of decode-chunk-prefill
#     against the 3-row head by 2.38e-7. ``test_oracle_projects_only_the_sampling_rows`` pins the
#     requirement instead: the oracle's heads have the runner's row counts.
#   against HF (FP32, CPU): CPU 1.8e-6 Qwen3 / 2.4e-6 Gemma 3; MPS 3.1e-6 / 3.2e-6. A mixed batch
#     is not bit-equal to HF's single-sequence run (the CPU prefill-only tests are), so the bounds
#     are the smallest one-digit numbers at least ten times the observed maximum.
VS_PAGED = {"cpu": 0, "mps": 0}
VS_HF = {"cpu": 3e-5, "mps": 4e-5}


def check_mixed_step(checkpoint, hf_model, device):
    mixed = run_mixed(checkpoint, device)
    out = mixed.out
    assert out.sampling_seqs == [mixed.decode, mixed.prefill]
    assert out.logits.shape == (2, mixed.world.model.config.vocab_size)
    assert out.logits.dtype == torch.float32
    assert out.logits.device.type == device

    prompts = mixed.prompts
    expected = oracle_sampling_logits(mixed, ("decode", "prefill", "chunk"))
    for row in range(2):
        assert_close(out.logits[row], expected[row], VS_PAGED[device])

    decode_ids = [*prompts["decode"], DECODE_TOKEN]
    assert_close(out.logits[0], hf_last_logits(hf_model, decode_ids), VS_HF[device])
    assert_close(out.logits[1], hf_last_logits(hf_model, prompts["prefill"]), VS_HF[device])


def check_order(checkpoint, device, order):
    """Sampling rows follow the entries' order and skip the mid-prompt chunk wherever it sits."""
    mixed = run_mixed(checkpoint, device, order=order)
    seqs = {"decode": mixed.decode, "prefill": mixed.prefill, "chunk": mixed.chunk}
    sampling = [name for name in order if name != "chunk"]
    assert mixed.out.sampling_seqs == [seqs[name] for name in sampling]
    assert mixed.out.logits.shape[0] == len(sampling)

    expected = oracle_sampling_logits(mixed, order)
    for row in range(len(sampling)):
        assert_close(mixed.out.logits[row], expected[row], VS_PAGED[device])


def oracle_sampling_logits(mixed, order):
    """``PagedRunner``'s float32 CPU logits of the sampling entries of ``order``, in that order.

    The oracle replays the mixed step on its own pool and projects only the sampling rows through
    the head, as the runner does: ``PagedRunner.step`` would project the chunk's row too, and the
    head's last bits depend on the row count and the row's position (on this Mac, CPU, 2 threads:
    1 row against 2 for chunk-decode differs by 7.15e-7 Qwen3 / 4.77e-7 Gemma 3, the 2 sampling
    rows of decode-chunk-prefill against 3 rows by 2.38e-7, rows 0 and 1 of the mixed step by 0;
    the mixed step failed by 7.15e-7 and 9.54e-7 on CI), which is not the runner's doing.
    """
    prompts = mixed.prompts
    work = {
        "decode": [DECODE_TOKEN],
        "prefill": prompts["prefill"],
        "chunk": prompts["chunk"][:CHUNK_LEN],
    }
    model = mixed.world.model
    oracle = PagedRunner(model, num_blocks=NUM_BLOCKS, block_size=BLOCK, seed=5)
    oracle.step({"decode": prompts["decode"]})
    hidden = oracle.run({name: work[name] for name in order})
    ends = torch.tensor(work_ends(order, work), device=model.device)
    rows = [i for i, name in enumerate(order) if name != "chunk"]
    return model.compute_logits(hidden, ends[rows]).float().cpu()


def work_ends(order, work):
    """Flat index of the last token of each entry, in order."""
    ends, total = [], 0
    for name in order:
        total += len(work[name])
        ends.append(total - 1)
    return ends


@pytest.mark.parametrize(
    "order", [("decode", "chunk", "prefill"), ("chunk", "decode")], ids=lambda o: "-".join(o)
)
def test_non_sampling_sequence_between_sampling_ones(checkpoint, order):
    check_order(checkpoint, "cpu", order)


@pytest.mark.mps
def test_non_sampling_sequence_between_sampling_ones_on_mps(checkpoint):
    check_order(checkpoint, "mps", ("decode", "chunk", "prefill"))


def test_runner_matches_paged_runner_and_hf(arch, checkpoint, hf_model):
    check_mixed_step(checkpoint, hf_model, "cpu")


def test_oracle_projects_only_the_sampling_rows(arch, checkpoint, hf_model, monkeypatch):
    """The oracle's heads have the runner's row counts, so the exact comparison compares like.

    The head's last bits depend on the row count (``VS_PAGED``), and the Mac does not show it for
    the mixed-step order, so this pins the requirement: the oracle's head calls equal the runner's
    (the first step, 1 row; the mixed step, the 2 sampling rows and not 3). The runner's own calls
    are checked too (``[1, 2]``), so a change in both sides does not pass unseen.
    """
    rows_seen = []
    real = PagedCausalLM.compute_logits

    def spy(self, hidden, indices):
        rows_seen.append(len(indices))
        return real(self, hidden, indices)

    monkeypatch.setattr(PagedCausalLM, "compute_logits", spy)
    check_mixed_step(checkpoint, hf_model, "cpu")
    assert rows_seen[:2] == [1, 2]  # the runner under test: the first step, the mixed step
    assert rows_seen[2:] == rows_seen[:2]  # then the oracle's heads, the same row counts


@pytest.mark.mps
def test_runner_matches_paged_runner_and_hf_on_mps(arch, checkpoint, hf_model):
    check_mixed_step(checkpoint, hf_model, "mps")


# ---------------------------------------------------------------------------------------
# the tensors handed to the model


def test_slot_mapping_is_the_tail_of_context_slots(checkpoint, monkeypatch):
    """Spy on ``forward``: the batch is the flat concatenation, and the slots are the tables'."""
    world = World(checkpoint)
    decode = world.add(random_token_ids(DECODE_PROMPT, seed=10))
    first = world.scheduler.schedule().scheduled
    world.runner.execute(first)
    world.advance(first)
    prefill = world.add(random_token_ids(PREFILL_LEN, seed=11))
    chunk = world.add(random_token_ids(CHUNK_PROMPT, seed=12))
    scheduled = world.scheduler.schedule().scheduled

    calls = []
    real_forward = world.model.forward

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(world.model, "forward", spy)
    world.runner.execute(scheduled)

    assert len(calls) == 1
    (input_ids, positions, kv_cache, meta), kwargs = calls[0][0][:4], calls[0][1]
    assert kv_cache is world.kv
    assert kwargs == {} and len(calls[0][0]) == 4  # the reference backend gets no tables (D5)

    # every scheduled token, concatenated, with the positions it holds in its own sequence
    decode_ids = [*decode.prompt_token_ids, DECODE_TOKEN]
    assert input_ids.tolist() == (
        [DECODE_TOKEN] + prefill.prompt_token_ids + chunk.prompt_token_ids[:CHUNK_LEN]
    )
    assert positions.tolist() == (
        [len(decode_ids) - 1] + list(range(PREFILL_LEN)) + list(range(CHUNK_LEN))
    )
    for tensor in (input_ids, positions, meta.slot_mapping, *meta.context_slots):
        assert tensor.dtype == torch.int64
        assert tensor.device.type == world.model.device
    assert meta.query_lens == [1, PREFILL_LEN, CHUNK_LEN]

    ends = [len(decode_ids), PREFILL_LEN, CHUNK_LEN]
    for seq, end, slots in zip((decode, prefill, chunk), ends, meta.context_slots):
        assert slots.tolist() == seq.block_table.slots_for_range(0, end)
    # the invariant: slot_mapping is the concatenation of the last query_lens[i] context slots
    tails = [s[-q:] for s, q in zip(meta.context_slots, meta.query_lens)]
    assert torch.equal(meta.slot_mapping, torch.cat(tails))
    # and it is the slot of each flat token's own position, derived independently
    by_position = [
        seq.block_table.slot_for_position(pos)
        for seq, start, end in (
            (decode, ends[0] - 1, ends[0]),
            (prefill, 0, ends[1]),
            (chunk, 0, ends[2]),
        )
        for pos in range(start, end)
    ]
    assert meta.slot_mapping.tolist() == by_position


# ---------------------------------------------------------------------------------------
# which rows sample


def test_mid_prompt_chunk_does_not_sample(checkpoint):
    mixed = run_mixed(checkpoint)
    assert not mixed.chunk.will_sample_this_step()
    assert mixed.chunk not in mixed.out.sampling_seqs
    assert mixed.out.sampling_seqs == [mixed.decode, mixed.prefill]
    assert mixed.out.logits.shape[0] == 2


def test_step_with_no_sampling_row_runs(checkpoint):
    """Every row is mid-prompt: zero logits rows, the chunk's KV is written, nothing raises."""
    world = World(checkpoint, budget=4)
    a = world.add(random_token_ids(CHUNK_PROMPT, seed=12))
    world.add(random_token_ids(PREFILL_LEN, seed=11))
    scheduled = world.scheduler.schedule().scheduled
    assert [item.num_tokens for item in scheduled] == [4]
    assert not a.will_sample_this_step()

    out = world.runner.execute(scheduled)
    assert out.sampling_seqs == []
    assert out.logits.shape == (0, world.model.config.vocab_size)
    assert out.logits.dtype == world.model.dtype
    for tensor in dataclasses.astuple(out.sampling_metadata):
        assert tensor.shape == (0,)

    written = torch.tensor(a.block_table.slots_for_range(0, 4))
    untouched = torch.tensor(sorted(set(range(world.kv.num_slots)) - set(written.tolist())))
    for layer in range(world.model.num_layers):
        for pool in (world.kv.k_cache[layer], world.kv.v_cache[layer]):
            assert (pool[written] != 0).flatten(1).any(dim=1).all()
            assert not pool[untouched].any()


def test_runner_does_not_advance_sequences(checkpoint):
    world = World(checkpoint)
    seqs = [world.add(random_token_ids(n, seed=n)) for n in (PREFILL_LEN, CHUNK_PROMPT, 4)]
    scheduled = world.scheduler.schedule().scheduled
    before = [
        (s.num_computed_tokens, s.num_scheduled_tokens, list(s.output_token_ids), s.status)
        for s in seqs
    ]
    world.runner.execute(scheduled)
    after = [
        (s.num_computed_tokens, s.num_scheduled_tokens, list(s.output_token_ids), s.status)
        for s in seqs
    ]
    assert after == before
    assert [s.num_computed_tokens for s in seqs] == [0, 0, 0]


def test_sampling_metadata_rows_follow_sampling_seqs(checkpoint):
    """Greedy and seeded rows, in sampling order; the mid-prompt chunk's params are left out."""
    greedy = {"temperature": 0.0}
    seeded = {"temperature": 0.7, "top_k": 5, "top_p": 0.9, "seed": 31337}
    other = {"temperature": 0.3, "top_k": 7, "top_p": 0.5, "seed": 0}
    mixed = run_mixed(checkpoint, decode_params=greedy, prefill_params=seeded, chunk_params=other)
    meta = mixed.out.sampling_metadata
    assert meta.temperatures.tolist() == pytest.approx([0.0, 0.7])
    assert meta.top_k.tolist() == [-1, 5]
    assert meta.top_p.tolist() == pytest.approx([1.0, 0.9])
    assert meta.is_greedy.tolist() == [True, False]
    for tensor in dataclasses.astuple(meta):
        assert tensor.device.type == mixed.world.model.device
    expected = build_sampling_metadata(
        [s.sampling_params for s in mixed.out.sampling_seqs], mixed.world.model.device
    )
    for got, want in zip(dataclasses.astuple(meta), dataclasses.astuple(expected)):
        assert torch.equal(got, want)


# ---------------------------------------------------------------------------------------
# inputs the runner refuses


def test_empty_step_raises(checkpoint):
    with pytest.raises(ValueError, match="empty"):
        World(checkpoint).runner.execute([])


def test_disagreeing_num_tokens_raises(checkpoint):
    world = World(checkpoint)
    seq = world.add(random_token_ids(PREFILL_LEN, seed=11))
    (item,) = world.scheduler.schedule().scheduled
    wrong = ScheduledSequence(seq, item.num_tokens - 1)
    with pytest.raises(ValueError, match="num_scheduled_tokens"):
        world.runner.execute([wrong])


# ---------------------------------------------------------------------------------------
# the block tables of the triton backend (D5)


def test_build_block_tables():
    tables, seq_lens = build_block_tables([[5, 2], [7]], [20, 3], "cpu")
    assert torch.equal(tables, torch.tensor([[5, 2], [7, 0]], dtype=torch.int32))
    assert torch.equal(seq_lens, torch.tensor([20, 3], dtype=torch.int32))
    assert tables.dtype == seq_lens.dtype == torch.int32
    assert tables.is_contiguous() and seq_lens.is_contiguous()


@pytest.mark.parametrize(
    "block_ids, lens",
    [([], []), ([[1], [2]], [3]), ([[1]], [3, 4])],
    ids=["empty", "fewer-lens", "more-lens"],
)
def test_build_block_tables_rejects_a_bad_batch(block_ids, lens):
    with pytest.raises(ValueError):
        build_block_tables(block_ids, lens, "cpu")


def test_runner_passes_tables_only_for_triton(checkpoint, monkeypatch):
    """The triton backend gets each sequence's first ``ceil(end / block_size)`` blocks."""
    world = World(checkpoint)
    decode = world.add(random_token_ids(DECODE_PROMPT, seed=10))
    first = world.scheduler.schedule().scheduled
    world.runner.execute(first)
    world.advance(first)
    prefill = world.add(random_token_ids(PREFILL_LEN, seed=11))
    chunk = world.add(random_token_ids(CHUNK_PROMPT, seed=12))
    scheduled = world.scheduler.schedule().scheduled

    calls = []
    hidden = world.model.config.hidden_size

    def spy(input_ids, *args, **kwargs):
        calls.append((args, kwargs))
        return torch.zeros(input_ids.shape[0], hidden, dtype=world.model.dtype)

    monkeypatch.setattr(world.model, "forward", spy)

    world.runner.execute(scheduled)  # the reference backend: four positional arguments
    (args, kwargs) = calls.pop()
    assert kwargs == {} and len(args) == 3  # input_ids went to the spy's own parameter

    monkeypatch.setattr(world.model, "attention_backend", "triton")
    world.runner.execute(scheduled)
    (args, kwargs) = calls.pop()
    assert len(args) == 3 and set(kwargs) == {"block_tables", "seq_lens"}
    meta = args[2]
    assert isinstance(meta, AttentionMetadata)
    block_tables, seq_lens = kwargs["block_tables"], kwargs["seq_lens"]

    ends = [DECODE_PROMPT + 1, PREFILL_LEN, CHUNK_LEN]
    assert seq_lens.tolist() == ends == [len(slots) for slots in meta.context_slots]
    needed = [-(-end // BLOCK) for end in ends]
    width = max(needed)
    assert tuple(block_tables.shape) == (3, width)
    for row, seq, count in zip(block_tables.tolist(), (decode, prefill, chunk), needed):
        assert row == seq.block_table.blocks[:count] + [0] * (width - count)
    assert block_tables.dtype == seq_lens.dtype == torch.int32
    assert block_tables.device.type == seq_lens.device.type == world.model.device


def test_reference_forward_ignores_tables(checkpoint):
    """On the reference backend ``block_tables`` and ``seq_lens`` change nothing, even if wrong."""
    world = World(checkpoint)
    ids = torch.tensor(random_token_ids(5, seed=3))
    positions = torch.arange(5)
    slots = [8, 9, 10, 20, 21]
    meta = AttentionMetadata.from_context_slots([torch.tensor(slots)], [5])
    plain = world.model.forward(ids, positions, world.kv, meta)
    junk = (torch.tensor([[7, 7]], dtype=torch.int32), torch.tensor([99], dtype=torch.int32))
    with_tables = world.model.forward(
        ids, positions, world.kv, meta, block_tables=junk[0], seq_lens=junk[1]
    )
    assert torch.equal(plain, with_tables)
