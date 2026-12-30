"""``Qwen3ForCausalLM`` over the paged KV cache must match Hugging Face on a tiny checkpoint.

Every test writes (once per module) a random-weight Qwen3 whose dimensions all differ from
each other, loads it into our model and into HF, and compares logits. HF runs on the CPU in
float32 (R14), so an MPS result is checked against an oracle that did not run on MPS. The
KV pool is scattered through ``PagedRunner``. The MPS cases pass ``device="mps"`` and never
fall back.

Every tolerance below was measured: the observed maximum absolute difference is in the
comment next to it, and the tolerance is the smallest round number (one significant digit)
at least ten times larger. A measured difference of exactly 0 is asserted with
``torch.equal``. For scale, the logits of the 17-token prompt of the BF16 test have a standard
deviation of 1.5 and a range of 7.3.
"""

import dataclasses
import json
import math
import re
import shutil

import pytest
import torch

import nanoserve.model as model_package
from nanoserve.attention import AttentionMetadata
from nanoserve.config import default_dtype
from nanoserve.kv import KVCache
from nanoserve.model import Qwen3ForCausalLM, build_model
from nanoserve.model.loader import load_config, load_weights
from tests.model_helpers import PagedRunner, assert_close, blocks_for, hf_last_logits
from tests.tiny_model import TINY_DIMS, load_hf_reference, random_token_ids, write_tiny_checkpoint

HIDDEN = TINY_DIMS["hidden_size"]
VOCAB = TINY_DIMS["vocab_size"]
LAYERS = TINY_DIMS["num_hidden_layers"]
HKV = TINY_DIMS["num_key_value_heads"]
HEAD_DIM = TINY_DIMS["head_dim"]
BLOCK = 4


@pytest.fixture(params=["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def device(request):
    return request.param


@pytest.fixture(params=[True, False], ids=["tied", "untied"])
def tie(request):
    return request.param


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """One tiny checkpoint per ``tie_word_embeddings`` value, keyed by that bool."""
    return {
        tied: write_tiny_checkpoint(
            tmp_path_factory.mktemp("tied" if tied else "untied"), tie_word_embeddings=tied
        )
        for tied in (True, False)
    }


@pytest.fixture(scope="module")
def hf_models(checkpoints):
    return {tied: load_hf_reference(path) for tied, path in checkpoints.items()}


def make_model(path, device, dtype=torch.float32, weights=None, **kwargs):
    config = load_config(path)
    weights = load_weights(path, device, dtype) if weights is None else weights
    return Qwen3ForCausalLM(weights, config, device, dtype, **kwargs)


# ---------------------------------------------------------------------------------------
# logits against HF

# Measured maximum absolute difference against HF (tied / untied; tiny eps 1e-5): on CPU
# exactly 0 / 0 for 1, 5 and 17 tokens, so torch.equal (tolerance 0); measured on Apple M6,
# torch 2.15.0, transformers 5.22.2, the default 2 torch threads. Exact on Apple M6; the Linux
# CI runner is checked by the PR's test job. The earlier 3.0e-7 / 4.8e-7 for 5 and 9.5e-7 /
# 3.9e-7 for 17 predate ``logits_to_keep=1`` in ``hf_last_logits``. On MPS (re-measured, same
# versions) 2.4e-6 / 2.2e-6 for 1, 1.7e-6 / 2.3e-6 for 5, 3.0e-6 / 3.1e-6 for 17.
PREFILL_TOL = {
    ("cpu", 1): 0,
    ("cpu", 5): 0,
    ("cpu", 17): 0,
    ("mps", 1): 3e-5,
    ("mps", 5): 3e-5,
    ("mps", 17): 4e-5,
}


@pytest.mark.parametrize("length", [1, 5, 17])
def test_prefill_logits_match_hf(length, tie, device, checkpoints, hf_models):
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(length, seed=length)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, length), block_size=BLOCK, seed=length)
    actual = runner.step({0: ids})[0]
    assert actual.shape == (VOCAB,)
    assert_close(actual, hf_last_logits(hf_models[tie], ids), PREFILL_TOL[device, length])


# Measured maximum over the five steps (18, 15, then the decodes at 33, 34, 35), tied / untied:
# CPU 3.2e-6 / 3.0e-6; MPS 8.0e-6 / 4.7e-6.
CHUNKED_TOL = {"cpu": 4e-5, "mps": 8e-5}


def test_chunked_prefill_then_decode_matches_hf(tie, device, checkpoints, hf_models):
    """Chunks of 18 and 15 tokens (the second starts mid-block at position 18), then decode."""
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(36, seed=7)
    runner = PagedRunner(model, num_blocks=math.ceil(36 / BLOCK) + 4, block_size=BLOCK, seed=3)
    steps = [(0, 18), (18, 33), (33, 34), (34, 35), (35, 36)]
    for start, end in steps:
        actual = runner.step({0: ids[start:end]})[0]
        expected = hf_last_logits(hf_models[tie], ids[:end])
        assert_close(actual, expected, CHUNKED_TOL[device])


# Measured maximum over the three sequences, tied / untied: CPU 4.4e-6 / 3.8e-6; MPS 4.5e-6 /
# 6.2e-6.
MIXED_TOL = {"cpu": 5e-5, "mps": 7e-5}


def test_mixed_batch_matches_hf(tie, device, checkpoints, hf_models):
    """One flat batch: a decode (9 tokens after the step, 1 new), a fresh prefill (5 new), a chunk
    (7 tokens after the step, 3 new)."""
    model = make_model(checkpoints[tie], device)
    seqs = {
        0: random_token_ids(9, seed=10),  # decoding
        1: random_token_ids(5, seed=11),  # fresh prefill
        2: random_token_ids(7, seed=12),  # chunk
    }
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 9, 5, 7), block_size=BLOCK, seed=5)
    runner.step({0: seqs[0][:8], 2: seqs[2][:4]})
    actual = runner.step({0: seqs[0][8:], 1: seqs[1], 2: seqs[2][4:]})
    assert set(actual) == {0, 1, 2}
    for seq_id, ids in seqs.items():
        assert_close(actual[seq_id], hf_last_logits(hf_models[tie], ids), MIXED_TOL[device])


# Measured maximum over the three sequences, tied / untied: CPU 5.4e-6 / 6.9e-6; MPS 6.3e-6 /
# 7.8e-6.
MID_BLOCK_TOL = {"cpu": 7e-5, "mps": 8e-5}


def test_mixed_batch_with_a_chunk_resuming_mid_block_matches_hf(
    tie, device, checkpoints, hf_models
):
    """The chunk's context holds 6 tokens (a block holds 4), so its 3 new tokens start in the
    middle of a block, between a decode and a fresh prefill."""
    model = make_model(checkpoints[tie], device)
    seqs = {
        0: random_token_ids(9, seed=13),  # decoding
        2: random_token_ids(9, seed=14),  # chunk: 6 tokens, then 3 more
        1: random_token_ids(5, seed=15),  # fresh prefill
    }
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 9, 5, 9), block_size=BLOCK, seed=6)
    runner.step({0: seqs[0][:8], 2: seqs[2][:6]})
    assert runner.tables[2].num_tokens % BLOCK == 2  # the next token lands mid-block
    actual = runner.step({0: seqs[0][8:], 2: seqs[2][6:], 1: seqs[1]})
    assert set(actual) == {0, 1, 2}
    for seq_id, ids in seqs.items():
        assert_close(actual[seq_id], hf_last_logits(hf_models[tie], ids), MID_BLOCK_TOL[device])


# Measured maximum over the prefill and the decode step, tied / untied: CPU 2.9e-6 / 2.6e-6;
# MPS 5.2e-6 / 4.3e-6.
INDEPENDENCE_TOL = {"cpu": 3e-5, "mps": 6e-5}


def test_logits_do_not_depend_on_batch_composition(tie, device, checkpoints):
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(11, seed=20)
    others = {1: random_token_ids(6, seed=21), 2: random_token_ids(13, seed=22)}

    alone = PagedRunner(model, num_blocks=blocks_for(BLOCK, 12), block_size=BLOCK, seed=1)
    beside = PagedRunner(
        model, num_blocks=blocks_for(BLOCK, 12, 6, 13) + 2, block_size=BLOCK, seed=2
    )
    prefill_alone = alone.step({0: ids})[0]
    # Sequence 0 sits between the others, so its rows start at a non-zero offset in the batch.
    prefill_beside = beside.step({1: others[1], 0: ids, 2: others[2]})[0]
    decode_alone = alone.step({0: [5]})[0]
    decode_beside = beside.step({1: [8], 0: [5], 2: [9]})[0]
    assert_close(prefill_beside, prefill_alone, INDEPENDENCE_TOL[device])
    assert_close(decode_beside, decode_alone, INDEPENDENCE_TOL[device])


# Measured maximum absolute difference, tied / untied: CPU 8.3e-7 / 9.5e-7; MPS 5.1e-6 / 4.3e-6.
SELECT_TOL = {"cpu": 1e-5, "mps": 6e-5}


def test_compute_logits_selects_rows(tie, device, checkpoints, hf_models):
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(9, seed=30)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 9), block_size=BLOCK, seed=4)
    hidden = runner.run({0: ids})
    assert hidden.shape == (9, HIDDEN)
    indices = [5, 2, 8, 0]  # not the last row, not sorted
    with torch.no_grad():
        logits = model.compute_logits(hidden, torch.tensor(indices, device=device))
        expected = hf_models[tie](input_ids=torch.tensor([ids])).logits[0, indices]
    assert logits.shape == (4, VOCAB)
    assert logits.dtype == model.dtype
    assert_close(logits.cpu(), expected, SELECT_TOL[device])


# ---------------------------------------------------------------------------------------
# the constructor refuses a config that is not Qwen3's


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        pytest.param(
            {"layer_types": ["full_attention"] * 4 + ["sliding_attention"]},
            "layer_types",
            id="one-sliding-layer",
        ),
        pytest.param({"layer_types": ["linear_attention"]}, "layer_types", id="unknown-type"),
        pytest.param({"sliding_window": 7}, "sliding_window", id="sliding-window"),
    ],
)
def test_qwen3_rejects_sliding_layer_config(changes, field, checkpoints):
    config = dataclasses.replace(load_config(checkpoints[True]), **changes)
    weights = load_weights(checkpoints[True], "cpu", torch.float32)
    with pytest.raises(ValueError, match=field):
        Qwen3ForCausalLM(weights, config, "cpu", torch.float32)


@pytest.mark.parametrize("layer_types", [[], ["full_attention"] * LAYERS])
def test_qwen3_accepts_empty_or_all_full_layer_types(layer_types, checkpoints):
    config = dataclasses.replace(load_config(checkpoints[True]), layer_types=layer_types)
    weights = load_weights(checkpoints[True], "cpu", torch.float32)
    assert Qwen3ForCausalLM(weights, config, "cpu", torch.float32).num_layers == LAYERS


# ---------------------------------------------------------------------------------------
# the language-model head and the weight dict


def test_untied_without_lm_head_raises(checkpoints):
    weights = load_weights(checkpoints[False], "cpu", torch.float32)
    del weights["lm_head.weight"]
    with pytest.raises(ValueError, match="lm_head.weight"):
        make_model(checkpoints[False], "cpu", weights=weights)


# Measured maximum absolute difference against HF: exactly 0 (torch.equal; Apple M6, torch
# 2.15.0, transformers 5.22.2, 2 threads; exact on Apple M6, the Linux CI runner is checked by
# the PR's test job; the earlier 4.8e-7 predates ``logits_to_keep=1`` in ``hf_last_logits``).
EQUAL_HEAD_TOL = 0


def test_tied_checkpoint_with_equal_lm_head_matches_hf(checkpoints, hf_models):
    path = checkpoints[True]
    weights = load_weights(path, "cpu", torch.float32)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    model = make_model(path, "cpu", weights=weights)
    assert "lm_head.weight" not in model.weights
    assert "lm_head.weight" in weights  # the caller's dict is not mutated
    ids = random_token_ids(5, seed=40)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 5), block_size=BLOCK)
    actual = runner.step({0: ids})[0]
    assert_close(actual, hf_last_logits(hf_models[True], ids), EQUAL_HEAD_TOL)
    plain = PagedRunner(make_model(path, "cpu"), num_blocks=blocks_for(BLOCK, 5), block_size=BLOCK)
    assert torch.equal(actual, plain.step({0: ids})[0])


def test_tied_checkpoint_with_different_lm_head_raises(checkpoints):
    path = checkpoints[True]
    weights = load_weights(path, "cpu", torch.float32)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"] + 1.0
    with pytest.raises(ValueError, match=r"tie_word_embeddings.*lm_head\.weight"):
        make_model(path, "cpu", weights=weights)


def test_tied_lm_head_of_the_wrong_shape_or_dtype_raises_a_value_error(checkpoints):
    path = checkpoints[True]
    weights = load_weights(path, "cpu", torch.float32)
    embedding = weights["model.embed_tokens.weight"]
    for head in (embedding[:-1].clone(), embedding.t().contiguous(), embedding.to(torch.float64)):
        bad = {**weights, "lm_head.weight": head}
        with pytest.raises(ValueError, match=r"tie_word_embeddings.*lm_head\.weight"):
            make_model(path, "cpu", weights=bad)


@pytest.mark.mps
def test_tied_lm_head_on_another_device_type_raises_a_value_error(checkpoints):
    path = checkpoints[True]
    weights = load_weights(path, "mps", torch.float32)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].cpu()
    with pytest.raises(ValueError, match=r"lm_head\.weight.*cpu.*mps"):
        make_model(path, "mps", weights=weights)


def _swap_k_norm(weights):
    weights["model.layers.1.self_attn.k_norm.weight"] = torch.ones(HIDDEN)


WEIGHT_CASES = {
    "missing-key": (lambda w: w.pop("model.layers.3.mlp.up_proj.weight"), "layers.3.mlp.up_proj"),
    "missing-embedding": (lambda w: w.pop("model.embed_tokens.weight"), "model.embed_tokens"),
    "transposed-q-proj": (
        lambda w: w.update(
            {
                "model.layers.2.self_attn.q_proj.weight": w[
                    "model.layers.2.self_attn.q_proj.weight"
                ].t()
            }
        ),
        "layers.2.self_attn.q_proj",
    ),
    "k-norm-of-hidden-size": (_swap_k_norm, "layers.1.self_attn.k_norm"),
    "wrong-lm-head-shape": (
        lambda w: w.update({"lm_head.weight": w["lm_head.weight"].t().contiguous()}),
        "lm_head.weight",
    ),
}


@pytest.mark.parametrize("case", WEIGHT_CASES)
def test_missing_or_misshaped_weights_raise(case, checkpoints):
    mutate, key = WEIGHT_CASES[case]
    path = checkpoints[False]  # untied, so lm_head.weight is in the dict
    weights = load_weights(path, "cpu", torch.float32)
    mutate(weights)
    with pytest.raises(ValueError, match=re.escape(key)):
        make_model(path, "cpu", weights=weights)


def test_weight_problems_are_capped_at_five(checkpoints):
    path = checkpoints[False]
    weights = load_weights(path, "cpu", torch.float32)
    for layer in range(LAYERS):
        del weights[f"model.layers.{layer}.mlp.up_proj.weight"]
        del weights[f"model.layers.{layer}.mlp.down_proj.weight"]
    with pytest.raises(ValueError) as info:
        make_model(path, "cpu", weights=weights)
    message = str(info.value)
    assert message.count("model.layers.") == 5
    assert "layers.0.mlp.up_proj" in message
    assert "5 of 10" in message


def test_weights_of_another_dtype_raise(checkpoints):
    weights = load_weights(checkpoints[True], "cpu", torch.float32)
    with pytest.raises(ValueError, match="dtype"):
        make_model(checkpoints[True], "cpu", dtype=torch.bfloat16, weights=weights)


def test_attention_backend_selection(checkpoints):
    path = checkpoints[True]
    assert make_model(path, "cpu").attention_backend == "reference"
    with pytest.raises(ValueError, match="cuda"):
        make_model(path, "cpu", attention_backend="triton")
    with pytest.raises(ValueError, match="flash"):
        make_model(path, "cpu", attention_backend="flash")


def test_build_model_rejects_an_unsupported_backend_before_locating_or_loading(
    checkpoints, monkeypatch
):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("the checkpoint was located or loaded")

    monkeypatch.setattr(model_package, "resolve_model_path", forbidden)
    monkeypatch.setattr(model_package, "load_weights", forbidden)
    path = str(checkpoints[True])
    with pytest.raises(ValueError, match="cuda"):
        build_model(path, device="cpu", dtype=torch.float32, attention_backend="triton")
    with pytest.raises(ValueError, match="flash"):
        build_model(path, device="cpu", dtype=torch.float32, attention_backend="flash")
    assert calls == []


def test_model_exposes_dimensions(checkpoints):
    model = make_model(checkpoints[True], "cpu")
    assert (model.num_layers, model.num_kv_heads, model.num_query_heads, model.head_dim) == (
        LAYERS,
        HKV,
        TINY_DIMS["num_attention_heads"],
        HEAD_DIM,
    )
    assert model.scale == HEAD_DIM**-0.5


# ---------------------------------------------------------------------------------------
# forward validates before it writes


def assert_untouched(kv: KVCache) -> None:
    for tensor in (*kv.k_cache, *kv.v_cache):
        assert not tensor.any()


CACHE_CASES = {
    "too-few-layers": ({"num_layers": LAYERS - 1}, "cache has 4 layers but model has 5 layers"),
    "too-many-layers": ({"num_layers": LAYERS + 1}, "cache has 6 layers but model has 5 layers"),
    "kv-heads": ({"num_kv_heads": HKV + 1}, "cache has 3 KV heads but model has 2 KV heads"),
    "head-dim": (
        {"head_dim": HEAD_DIM // 2},
        "cache has head_dim 8 but model has head_dim 16",
    ),
    "dtype": (
        {"dtype": torch.float16},
        "cache dtype is torch.float16 but model dtype is torch.float32",
    ),
}


@pytest.mark.parametrize("case", CACHE_CASES)
def test_forward_rejects_mismatched_cache_before_writing(case, device, checkpoints):
    override, message = CACHE_CASES[case]
    model = make_model(checkpoints[True], device)
    runner = PagedRunner(model, num_blocks=8, block_size=BLOCK)
    pool = {
        "num_layers": LAYERS,
        "num_blocks": 8,
        "block_size": BLOCK,
        "num_kv_heads": HKV,
        "head_dim": HEAD_DIM,
        "dtype": torch.float32,
        "device": device,
    }
    runner.kv = KVCache(**{**pool, **override})
    with pytest.raises(ValueError, match=message):
        runner.run({0: random_token_ids(5, seed=50)})
    assert_untouched(runner.kv)


def simple_meta(n: int, device: str) -> AttentionMetadata:
    slots = torch.arange(n, device=device)
    return AttentionMetadata(slot_mapping=slots, query_lens=[n], context_slots=[slots])


def test_forward_rejects_bad_inputs(device, checkpoints):
    model = make_model(checkpoints[True], device)
    kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, device)
    ids = torch.tensor(random_token_ids(5, seed=60), device=device)
    positions = torch.arange(5, device=device)
    cases = {
        "input_ids must be 1-D": (ids.reshape(1, 5), positions),
        "positions must be 1-D": (ids, positions.reshape(1, 5)),
        "same length": (ids, positions[:4]),
        "input_ids must be an int32 or int64 tensor": (ids.float(), positions),
        "positions must be an integer tensor": (ids, positions.float()),
        "at least one token": (ids[:0], positions[:0]),
    }
    for message, (bad_ids, bad_positions) in cases.items():
        with pytest.raises(ValueError, match=message):
            model.forward(bad_ids, bad_positions, kv, simple_meta(5, device))
    assert_untouched(kv)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16], ids=str)
def test_forward_rejects_input_ids_the_embedding_cannot_take(dtype, device, checkpoints):
    model = make_model(checkpoints[True], device)
    kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, device)
    ids = torch.tensor(random_token_ids(5, seed=62), dtype=dtype, device=device)
    with pytest.raises(ValueError, match="input_ids must be an int32 or int64 tensor"):
        model.forward(ids, torch.arange(5, device=device), kv, simple_meta(5, device))
    assert_untouched(kv)


def test_forward_accepts_int32_input_ids(device, checkpoints):
    model = make_model(checkpoints[True], device)
    kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, device)
    ids = random_token_ids(5, seed=63)
    out = model.forward(
        torch.tensor(ids, dtype=torch.int32, device=device),
        torch.arange(5, device=device),
        kv,
        simple_meta(5, device),
    )
    assert out.shape == (5, HIDDEN)


@pytest.mark.mps
def test_forward_rejects_other_device_type(checkpoints):
    """A CPU model refuses an MPS pool and MPS tensors, naming its own device."""
    model = make_model(checkpoints[True], "cpu")
    cpu_kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, "cpu")
    mps_kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, "mps")
    ids = torch.tensor(random_token_ids(5, seed=61))
    positions = torch.arange(5)
    with pytest.raises(ValueError, match="cache is on mps but model is on cpu"):
        model.forward(ids, positions, mps_kv, simple_meta(5, "cpu"))
    with pytest.raises(ValueError, match="input_ids are on mps but model is on cpu"):
        model.forward(ids.to("mps"), positions, cpu_kv, simple_meta(5, "cpu"))
    with pytest.raises(ValueError, match="positions are on mps but model is on cpu"):
        model.forward(ids, positions.to("mps"), cpu_kv, simple_meta(5, "cpu"))
    assert_untouched(cpu_kv)
    assert_untouched(mps_kv)


# ---------------------------------------------------------------------------------------
# build_model


# Measured maximum absolute difference against HF: exactly 0 (torch.equal; Apple M6, torch
# 2.15.0, transformers 5.22.2, 2 threads; exact on Apple M6, the Linux CI runner is checked by
# the PR's test job; the earlier 7.2e-7 predates ``logits_to_keep=1`` in ``hf_last_logits``).
BUILD_MODEL_TOL = 0


def test_build_model_from_checkpoint_dir(checkpoints, hf_models):
    path = checkpoints[True]
    model, config, resolved = build_model(str(path), device="cpu", dtype=torch.float32)
    assert isinstance(model, Qwen3ForCausalLM)
    assert resolved == str(path)
    assert config.model_type == "qwen3" and model.config is config
    assert model.device == "cpu" and model.dtype == torch.float32
    ids = random_token_ids(6, seed=70)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 6), block_size=BLOCK)
    assert_close(runner.step({0: ids})[0], hf_last_logits(hf_models[True], ids), BUILD_MODEL_TOL)


def test_build_model_rejects_unsupported_dtype_and_device(checkpoints):
    path = str(checkpoints[True])
    with pytest.raises(ValueError, match="dtype"):
        build_model(path, device="cpu", dtype=torch.float64)
    with pytest.raises(ValueError, match="dtype"):
        build_model(path, device="cpu", dtype=torch.int32)
    with pytest.raises(ValueError, match="device"):
        build_model(path, device="tpu", dtype=torch.float32)


def test_build_model_rejects_unknown_model_type_before_reading_weights(
    checkpoints, tmp_path, monkeypatch
):
    config = json.loads((checkpoints[True] / "config.json").read_text())
    config["model_type"] = "gemma3"
    (tmp_path / "config.json").write_text(json.dumps(config))
    shutil.copy(checkpoints[True] / "model.safetensors", tmp_path / "model.safetensors")

    def no_weights(*args, **kwargs):
        raise AssertionError("the weights were read")

    monkeypatch.setattr(model_package, "load_weights", no_weights)
    with pytest.raises(ValueError, match="qwen3") as info:
        build_model(str(tmp_path), device="cpu", dtype=torch.float32)
    assert "gemma3" in str(info.value)


def test_build_model_resolves_default_device_and_dtype(checkpoints, monkeypatch):
    """Only the CPU is available, so the Mac's MPS and BF16 defaults are never in play."""
    monkeypatch.setattr("nanoserve.config._is_available", lambda device: device == "cpu")
    model, _, _ = build_model(str(checkpoints[True]), device=None, dtype=None)
    assert model.device == "cpu"
    assert model.dtype == default_dtype("cpu") == torch.float32


# ---------------------------------------------------------------------------------------
# bfloat16 smoke test

# Measured against the float32 HF logits on MPS, the maximum absolute difference was 0.0878 on
# a logit range of 7.346 (a fraction of 0.0120) for this prompt. The bound is the smallest
# one-significant-digit fraction at least ten times the measurement.
BF16_FRACTION = 0.2


@pytest.mark.mps
def test_bf16_forward_runs_on_mps(checkpoints, hf_models):
    ids = random_token_ids(17, seed=80)
    model = make_model(checkpoints[True], "mps", dtype=torch.bfloat16)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 17), block_size=BLOCK)
    actual = runner.step({0: ids})[0]
    expected = hf_last_logits(hf_models[True], ids)
    assert torch.isfinite(actual).all()
    span = (expected.max() - expected.min()).item()
    diff = (actual - expected).abs().max().item()
    assert diff <= BF16_FRACTION * span, f"max abs diff {diff} against a logit range of {span}"
