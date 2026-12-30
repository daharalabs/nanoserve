"""``Gemma3ForCausalLM`` over the paged KV cache must match Hugging Face on a tiny checkpoint.

The structure is that of ``tests/test_qwen3.py``. Every test writes (once per module) a
random-weight Gemma 3 whose dimensions all differ from each other (``TINY_GEMMA_DIMS``: a
sliding window of 7, a ``query_pre_attn_scalar`` that is not ``head_dim``, two different rope
thetas, layer types ``[sliding, sliding, full, sliding, full]``), loads it into our model and
into HF, and compares logits. HF runs on the CPU in float32 (R12), so an MPS result is checked
against an oracle that did not run on MPS. The KV pool is scattered through ``PagedRunner``.
The MPS cases pass ``device="mps"`` and never fall back.

Every tolerance below was measured: the observed maximum absolute difference is in the comment
next to it, and the tolerance is the smallest round number (one significant digit) at least ten
times larger. A measured difference of exactly 0 is asserted with ``torch.equal``.
"""

import dataclasses
import re

import pytest
import torch
from transformers import Gemma3ForCausalLM as HFGemma3
from transformers import Gemma3TextConfig

import nanoserve.model as model_package
from nanoserve.attention import AttentionMetadata
from nanoserve.kv import KVCache
from nanoserve.model import Gemma3ForCausalLM, Qwen3ForCausalLM, build_model
from nanoserve.model.loader import load_config, load_weights
from tests.model_helpers import PagedRunner, assert_close, blocks_for, hf_last_logits
from tests.tiny_model import (
    TINY_DIMS,
    TINY_GEMMA_DIMS,
    load_hf_gemma_reference,
    random_token_ids,
    write_tiny_checkpoint,
    write_tiny_gemma_checkpoint,
)

HIDDEN = TINY_GEMMA_DIMS["hidden_size"]
VOCAB = TINY_GEMMA_DIMS["vocab_size"]
LAYERS = TINY_GEMMA_DIMS["num_hidden_layers"]
HKV = TINY_GEMMA_DIMS["num_key_value_heads"]
HEAD_DIM = TINY_GEMMA_DIMS["head_dim"]
WINDOW = TINY_GEMMA_DIMS["sliding_window"]
LAYER_TYPES = TINY_GEMMA_DIMS["layer_types"]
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
        tied: write_tiny_gemma_checkpoint(
            tmp_path_factory.mktemp("tied" if tied else "untied"), tie_word_embeddings=tied
        )
        for tied in (True, False)
    }


@pytest.fixture(scope="module")
def published_checkpoints(tmp_path_factory):
    """The same, in the format of the published ``google/gemma-3-1b-it`` config (R10)."""
    return {
        tied: write_tiny_gemma_checkpoint(
            tmp_path_factory.mktemp("published-tied" if tied else "published-untied"),
            tie_word_embeddings=tied,
            config_style="published",
        )
        for tied in (True, False)
    }


@pytest.fixture(scope="module")
def hf_models(checkpoints):
    return {tied: load_hf_gemma_reference(path) for tied, path in checkpoints.items()}


def make_model(path, device, dtype=torch.float32, weights=None, **kwargs):
    config = load_config(path)
    weights = load_weights(path, device, dtype) if weights is None else weights
    return Gemma3ForCausalLM(weights, config, device, dtype, **kwargs)


# ---------------------------------------------------------------------------------------
# logits against HF

# Measured maximum absolute difference against HF, tied / untied, per prompt length:
#   CPU: exactly 0 at every length (1, 5, 6, 7, 8, 9, 17, 36), tied and untied, so these are
#     asserted with torch.equal (tolerance 0). Measured on Apple M6, torch 2.15.0, transformers
#     5.22.2, the default 2 torch threads. Exact on Apple M6; the Linux CI runner is a different
#     platform and is checked by the PR's test job. An earlier version of this comment recorded
#     3.6e-7 to 9.5e-7: that was before ``hf_last_logits`` passed ``logits_to_keep=1``, which
#     makes HF's last-row head the same matrix product as ours.
#   MPS (re-measured, same versions): 1.4e-6 / 1.5e-6 for 1, 2.4e-6 / 2.1e-6 for 5, 4.1e-6 /
#     3.1e-6 for 6, 2.6e-6 / 2.3e-6 for 7, 2.1e-6 / 2.4e-6 for 8, 2.0e-6 / 1.7e-6 for 9,
#     1.5e-6 / 2.3e-6 for 17, 2.4e-6 / 1.4e-6 for 36 (MPS varies in the last digit between runs).
PREFILL_TOL = {
    ("cpu", 1): 0,
    ("cpu", 5): 0,
    ("cpu", 6): 0,
    ("cpu", 7): 0,
    ("cpu", 8): 0,
    ("cpu", 9): 0,
    ("cpu", 17): 0,
    ("cpu", 36): 0,
    ("mps", 1): 2e-5,
    ("mps", 5): 3e-5,
    ("mps", 6): 5e-5,
    ("mps", 7): 3e-5,
    ("mps", 8): 3e-5,
    ("mps", 9): 2e-5,
    ("mps", 17): 3e-5,
    ("mps", 36): 3e-5,
}


@pytest.mark.parametrize("length", [1, 5, 6, 7, 8, 9, 17, 36])
def test_prefill_logits_match_hf(length, tie, device, checkpoints, hf_models):
    """Lengths around the window of 7 (6, 7 and 8 straddle it) and past four windows (36)."""
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(length, seed=length)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, length), block_size=BLOCK, seed=length)
    actual = runner.step({0: ids})[0]
    assert actual.shape == (VOCAB,)
    assert_close(actual, hf_last_logits(hf_models[tie], ids), PREFILL_TOL[device, length])


# Measured maximum over the five steps (18, 15, then the decodes at 33, 34, 35), tied / untied:
# CPU 3.0e-6 / 2.6e-6; MPS 3.3e-6 / 2.6e-6.
CHUNKED_TOL = {"cpu": 3e-5, "mps": 4e-5}


def test_chunked_prefill_then_decode_matches_hf(tie, device, checkpoints, hf_models):
    """Chunks of 18 and 15 tokens (the second starts mid-block at position 18), then decode
    one token at a time, every step past the window."""
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(36, seed=7)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 36) + 4, block_size=BLOCK, seed=3)
    steps = [(0, 18), (18, 33), (33, 34), (34, 35), (35, 36)]
    for start, end in steps:
        actual = runner.step({0: ids[start:end]})[0]
        expected = hf_last_logits(hf_models[tie], ids[:end])
        assert_close(actual, expected, CHUNKED_TOL[device])


# Measured maximum over the three sequences, tied / untied: CPU 2.4e-6 /
# 1.9e-6; MPS 1.9e-6 / 1.9e-6.
MIXED_TOL = {"cpu": 3e-5, "mps": 2e-5}


def test_mixed_batch_matches_hf(tie, device, checkpoints, hf_models):
    """One flat batch of three sequences, all longer than the window of 7: a decode (14 tokens
    after the step, 1 new), a fresh prefill (9 new) and a chunk (16 tokens after the step, 6
    new, resuming mid-block at position 10)."""
    model = make_model(checkpoints[tie], device)
    seqs = {
        0: random_token_ids(14, seed=10),  # decoding
        1: random_token_ids(9, seed=11),  # fresh prefill
        2: random_token_ids(16, seed=12),  # chunk
    }
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 14, 9, 16), block_size=BLOCK, seed=5)
    runner.step({0: seqs[0][:13], 2: seqs[2][:10]})
    assert runner.tables[2].num_tokens % BLOCK == 2  # the chunk resumes mid-block
    actual = runner.step({0: seqs[0][13:], 1: seqs[1], 2: seqs[2][10:]})
    assert set(actual) == {0, 1, 2}
    for seq_id, ids in seqs.items():
        assert_close(actual[seq_id], hf_last_logits(hf_models[tie], ids), MIXED_TOL[device])


# Measured maximum absolute difference, tied / untied, on 1, 2 and 8 threads alike:
#   prefill: CPU 4.8e-7 / 2.4e-7; MPS 0 (bit-identical, so torch.equal);
#   decode:  CPU 1.4e-6 / 1.5e-6; MPS 9.5e-7 / 9.5e-7.
INDEPENDENCE_TOL = {
    ("cpu", "prefill"): 5e-6,
    ("cpu", "decode"): 2e-5,
    ("mps", "prefill"): 0,
    ("mps", "decode"): 1e-5,
}


def test_logits_do_not_depend_on_batch_composition(tie, device, checkpoints):
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(20, seed=20)
    others = {1: random_token_ids(9, seed=21), 2: random_token_ids(14, seed=22)}

    alone = PagedRunner(model, num_blocks=blocks_for(BLOCK, 21), block_size=BLOCK, seed=1)
    beside = PagedRunner(
        model, num_blocks=blocks_for(BLOCK, 21, 10, 15) + 2, block_size=BLOCK, seed=2
    )
    prefill_alone = alone.step({0: ids})[0]
    # Sequence 0 sits between the others, so its rows start at a non-zero offset in the batch.
    prefill_beside = beside.step({1: others[1], 0: ids, 2: others[2]})[0]
    decode_alone = alone.step({0: [5]})[0]
    decode_beside = beside.step({1: [8], 0: [5], 2: [9]})[0]
    assert_close(prefill_beside, prefill_alone, INDEPENDENCE_TOL[device, "prefill"])
    assert_close(decode_beside, decode_alone, INDEPENDENCE_TOL[device, "decode"])


# Measured maximum absolute difference, tied / untied: CPU 9.5e-7 / 7.2e-7;
# MPS 2.2e-6 / 2.2e-6.
SELECT_TOL = {"cpu": 1e-5, "mps": 3e-5}


def test_compute_logits_selects_rows(tie, device, checkpoints, hf_models):
    model = make_model(checkpoints[tie], device)
    ids = random_token_ids(12, seed=30)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 12), block_size=BLOCK, seed=4)
    hidden = runner.run({0: ids})
    assert hidden.shape == (12, HIDDEN)
    indices = [9, 2, 11, 0]  # not the last row, not sorted
    with torch.no_grad():
        logits = model.compute_logits(hidden, torch.tensor(indices, device=device))
        expected = hf_models[tie](input_ids=torch.tensor([ids])).logits[0, indices]
    assert logits.shape == (4, VOCAB)
    assert logits.dtype == model.dtype
    assert_close(logits.cpu(), expected, SELECT_TOL[device])


# Measured maximum absolute difference over the two lengths (9 and 36), tied / untied: CPU
# exactly 0 / 0 (torch.equal; Apple M6, torch 2.15.0, transformers 5.22.2, 2 threads; exact on
# Apple M6, the Linux CI runner is checked by the PR's test job; the earlier 9.5e-7 / 9.5e-7
# predates ``logits_to_keep=1`` in ``hf_last_logits``); MPS 1.5e-6 / 1.9e-6.
PUBLISHED_TOL = {"cpu": 0, "mps": 3e-5}


@pytest.mark.parametrize("length", [9, 36])
def test_published_format_checkpoint_matches_hf(length, tie, device, published_checkpoints):
    """Layer types come from ``sliding_window_pattern`` 2 and the thetas from the flat keys, so
    they are ``[sliding, full, sliding, full, sliding]``, not the ``rope_parameters`` style's."""
    path = published_checkpoints[tie]
    model = make_model(path, device)
    assert model.config.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    assert model.config.layer_types != LAYER_TYPES
    assert model.config.rope_local_theta == TINY_GEMMA_DIMS["rope_local_theta"]
    hf = load_hf_gemma_reference(path)
    ids = random_token_ids(length, seed=length + 100)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, length), block_size=BLOCK, seed=8)
    actual = runner.step({0: ids})[0]
    assert_close(actual, hf_last_logits(hf, ids), PUBLISHED_TOL[device])


# ---------------------------------------------------------------------------------------
# the control: the tests have the power to tell the layer types, thetas and scale apart


def hf_variant(path, **changes):
    """HF's model for ``path`` with config fields replaced, weights unchanged."""
    config = Gemma3TextConfig.from_pretrained(path)
    for name, value in changes.items():
        setattr(config, name, value)
    model = HFGemma3.from_pretrained(
        path, config=config, dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval()


def _rope_with_local_theta(theta):
    return {
        "full_attention": {"rope_type": "default", "rope_theta": TINY_GEMMA_DIMS["rope_theta"]},
        "sliding_attention": {"rope_type": "default", "rope_theta": theta},
    }


# Measured maximum absolute difference of our all-full-attention model against HF's with
# ``layer_types`` all full (36 tokens, tied checkpoint, CPU, 1, 2 and 8 threads alike): 0.
ALL_FULL_VS_HF_TOL = 0


def test_layer_types_change_the_logits(checkpoints, hf_models):
    """If HF's logits did not move when the layer types, the sliding theta or the attention
    scale changed, a model that ignored them would pass the parity tests above."""
    path = checkpoints[True]
    ids = random_token_ids(36, seed=36)
    reference = hf_last_logits(hf_models[True], ids)
    floor = 1e-2  # far above every tolerance in this file (CPU prefill differs by exactly 0)

    all_full = ["full_attention"] * LAYERS
    variants = {
        "all layers full attention": {"layer_types": all_full},
        "another theta on the sliding layers": {
            "rope_parameters": _rope_with_local_theta(TINY_GEMMA_DIMS["rope_theta"])
        },
        "another query_pre_attn_scalar": {"query_pre_attn_scalar": HEAD_DIM},
    }
    for label, changes in variants.items():
        moved = hf_last_logits(hf_variant(path, **changes), ids)
        diff = (moved - reference).abs().max().item()
        assert diff > floor, f"{label}: HF's logits moved by only {diff} (floor {floor})"

    # Our model, with the layer types read from the config, agrees with HF; with every layer
    # full attention it agrees with HF's all-full model and not with the real layer types.
    weights = load_weights(path, "cpu", torch.float32)
    config = load_config(path)
    assert config.layer_types == LAYER_TYPES
    runner = PagedRunner(
        Gemma3ForCausalLM(weights, config, "cpu", torch.float32),
        num_blocks=blocks_for(BLOCK, 36),
        block_size=BLOCK,
    )
    assert_close(runner.step({0: ids})[0], reference, PREFILL_TOL["cpu", 36])

    full_config = dataclasses.replace(config, layer_types=all_full)
    runner = PagedRunner(
        Gemma3ForCausalLM(weights, full_config, "cpu", torch.float32),
        num_blocks=blocks_for(BLOCK, 36),
        block_size=BLOCK,
    )
    all_full_logits = runner.step({0: ids})[0]
    assert_close(
        all_full_logits,
        hf_last_logits(hf_variant(path, layer_types=all_full), ids),
        ALL_FULL_VS_HF_TOL,
    )
    assert (all_full_logits - reference).abs().max().item() > floor


# ---------------------------------------------------------------------------------------
# the constructor refuses a config that is not a complete Gemma 3 one


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        pytest.param({"layer_types": LAYER_TYPES[:-1]}, "layer_types", id="too-few-layer-types"),
        pytest.param(
            {"layer_types": [*LAYER_TYPES, "full_attention"]}, "layer_types", id="too-many"
        ),
        pytest.param({"layer_types": []}, "layer_types", id="empty-layer-types"),
        pytest.param(
            {"layer_types": [*LAYER_TYPES[:-1], "linear_attention"]},
            "layer_types",
            id="unknown-layer-type",
        ),
        pytest.param({"sliding_window": None}, "sliding_window", id="window-none"),
        pytest.param({"sliding_window": 0}, "sliding_window", id="window-zero"),
        pytest.param({"sliding_window": True}, "sliding_window", id="window-bool"),
        pytest.param({"sliding_window": 7.0}, "sliding_window", id="window-float"),
        pytest.param({"rope_local_theta": None}, "rope_local_theta", id="no-local-theta"),
        pytest.param({"query_pre_attn_scalar": None}, "query_pre_attn_scalar", id="no-attn-scalar"),
        pytest.param({"query_pre_attn_scalar": 0}, "query_pre_attn_scalar", id="attn-scalar-zero"),
        pytest.param({"query_pre_attn_scalar": -24}, "query_pre_attn_scalar", id="attn-scalar-neg"),
        pytest.param(
            {"query_pre_attn_scalar": float("nan")}, "query_pre_attn_scalar", id="attn-scalar-nan"
        ),
        pytest.param(
            {"query_pre_attn_scalar": float("inf")}, "query_pre_attn_scalar", id="attn-scalar-inf"
        ),
        pytest.param(
            {"query_pre_attn_scalar": True}, "query_pre_attn_scalar", id="attn-scalar-bool"
        ),
        pytest.param({"rope_local_theta": 0}, "rope_local_theta", id="local-theta-zero"),
        pytest.param({"rope_local_theta": -1.0}, "rope_local_theta", id="local-theta-neg"),
        pytest.param({"rope_local_theta": float("nan")}, "rope_local_theta", id="local-theta-nan"),
        pytest.param({"rope_local_theta": True}, "rope_local_theta", id="local-theta-bool"),
    ],
)
def test_gemma3_rejects_inconsistent_config(changes, field, checkpoints):
    config = dataclasses.replace(load_config(checkpoints[True]), **changes)
    weights = load_weights(checkpoints[True], "cpu", torch.float32)
    with pytest.raises(ValueError, match=field):
        Gemma3ForCausalLM(weights, config, "cpu", torch.float32)


def test_model_types_and_layer_types_are_defined_once():
    """The registry and the loader's supported-type list cannot drift, and the Gemma model uses
    the loader's layer-type tuple rather than its own copy."""
    import nanoserve.model.gemma3 as gemma3_module
    import nanoserve.model.loader as loader_module

    assert set(model_package._REGISTRY) == set(loader_module.SUPPORTED_MODEL_TYPES)
    assert gemma3_module.LAYER_TYPES is loader_module.LAYER_TYPES
    assert set(loader_module.LAYER_TYPES) == {"full_attention", "sliding_attention"}


def test_gemma3_rejects_a_qwen3_style_config(tmp_path_factory):
    """``load_config`` fills every Qwen3 layer as full attention with no window, thetas or
    scalar, which a Gemma model must refuse rather than run."""
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qwen"))
    config = load_config(path)
    weights = load_weights(path, "cpu", torch.float32)
    with pytest.raises(ValueError, match="sliding_window"):
        Gemma3ForCausalLM(weights, config, "cpu", torch.float32)


# ---------------------------------------------------------------------------------------
# the language-model head and the weight dict


def test_untied_without_lm_head_raises(checkpoints):
    weights = load_weights(checkpoints[False], "cpu", torch.float32)
    del weights["lm_head.weight"]
    with pytest.raises(ValueError, match="lm_head.weight"):
        make_model(checkpoints[False], "cpu", weights=weights)


NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def _drop(key):
    return lambda w: w.pop(key)


def _reshape(key, shape):
    return lambda w: w.update({key: torch.ones(shape)})


WEIGHT_CASES = {
    "missing-embedding": (_drop("model.embed_tokens.weight"), "model.embed_tokens"),
    "missing-final-norm": (_drop("model.norm.weight"), "model.norm"),
    "missing-up-proj": (_drop("model.layers.3.mlp.up_proj.weight"), "layers.3.mlp.up_proj"),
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
    "q-norm-of-hidden-size": (
        _reshape("model.layers.1.self_attn.q_norm.weight", (HIDDEN,)),
        "layers.1.self_attn.q_norm",
    ),
    "k-norm-of-hidden-size": (
        _reshape("model.layers.1.self_attn.k_norm.weight", (HIDDEN,)),
        "layers.1.self_attn.k_norm",
    ),
    "missing-k-norm": (
        _drop("model.layers.4.self_attn.k_norm.weight"),
        "layers.4.self_attn.k_norm",
    ),
    "wrong-lm-head-shape": (
        lambda w: w.update({"lm_head.weight": w["lm_head.weight"].t().contiguous()}),
        "lm_head.weight",
    ),
}
for _norm in NORMS:
    WEIGHT_CASES[f"missing-{_norm}"] = (
        _drop(f"model.layers.2.{_norm}.weight"),
        f"layers.2.{_norm}",
    )
    WEIGHT_CASES[f"misshaped-{_norm}"] = (
        _reshape(f"model.layers.2.{_norm}.weight", (HIDDEN + 1,)),
        f"layers.2.{_norm}",
    )


@pytest.mark.parametrize("case", WEIGHT_CASES)
def test_missing_or_misshaped_weights_raise(case, checkpoints):
    mutate, key = WEIGHT_CASES[case]
    path = checkpoints[False]  # untied, so lm_head.weight is in the dict
    weights = load_weights(path, "cpu", torch.float32)
    mutate(weights)
    with pytest.raises(ValueError, match=re.escape(key)) as info:
        make_model(path, "cpu", weights=weights)
    assert "Gemma3" in str(info.value)


def test_a_qwen3_checkpoint_is_not_a_gemma3_one(tmp_path_factory):
    """Qwen3 has no pre- and post-feedforward norms, so its weights fail the Gemma check."""
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qwen-weights"))
    config = dataclasses.replace(
        load_config(path),
        layer_types=LAYER_TYPES,
        sliding_window=WINDOW,
        rope_local_theta=1234.0,
        query_pre_attn_scalar=24.0,
    )
    weights = load_weights(path, "cpu", torch.float32)
    with pytest.raises(ValueError, match="pre_feedforward_layernorm") as info:
        Gemma3ForCausalLM(weights, config, "cpu", torch.float32)
    assert "Gemma3" in str(info.value)


def test_model_exposes_dimensions(checkpoints):
    model = make_model(checkpoints[True], "cpu")
    assert (model.num_layers, model.num_kv_heads, model.num_query_heads, model.head_dim) == (
        5,
        2,
        6,
        16,
    )
    assert model.scale == TINY_GEMMA_DIMS["query_pre_attn_scalar"] ** -0.5
    assert model.scale == 24**-0.5
    assert model.scale != HEAD_DIM**-0.5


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


def test_forward_rejects_bad_inputs_before_writing(device, checkpoints):
    model = make_model(checkpoints[True], device)
    kv = KVCache(LAYERS, 4, BLOCK, HKV, HEAD_DIM, torch.float32, device)
    ids = torch.tensor(random_token_ids(5, seed=60), device=device)
    positions = torch.arange(5, device=device)
    slots = torch.arange(5, device=device)
    meta = AttentionMetadata(slot_mapping=slots, query_lens=[5], context_slots=[slots])
    with pytest.raises(ValueError, match="same length"):
        model.forward(ids, positions[:4], kv, meta)
    with pytest.raises(ValueError, match="input_ids must be an int32 or int64 tensor"):
        model.forward(ids.float(), positions, kv, meta)
    assert_untouched(kv)


# ---------------------------------------------------------------------------------------
# build_model and the registry

# Measured maximum absolute difference against HF: exactly 0 (torch.equal; Apple M6, torch
# 2.15.0, transformers 5.22.2, 2 threads; exact on Apple M6, the Linux CI runner is checked by
# the PR's test job; the earlier 4.8e-7 predates ``logits_to_keep=1`` in ``hf_last_logits``).
BUILD_MODEL_TOL = 0


def test_build_model_from_checkpoint_dir(checkpoints, hf_models):
    path = checkpoints[True]
    model, config, resolved = build_model(str(path), device="cpu", dtype=torch.float32)
    assert isinstance(model, Gemma3ForCausalLM)
    assert resolved == str(path)
    assert config.model_type == "gemma3_text" and model.config is config
    assert model.device == "cpu" and model.dtype == torch.float32
    ids = random_token_ids(9, seed=70)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, 9), block_size=BLOCK)
    assert_close(runner.step({0: ids})[0], hf_last_logits(hf_models[True], ids), BUILD_MODEL_TOL)


def test_build_model_rejects_unsupported_backend(checkpoints, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the checkpoint was located or loaded")

    monkeypatch.setattr(model_package, "resolve_model_path", forbidden)
    monkeypatch.setattr(model_package, "load_weights", forbidden)
    path = str(checkpoints[True])
    with pytest.raises(ValueError, match="cuda"):
        build_model(path, device="cpu", dtype=torch.float32, attention_backend="triton")
    with pytest.raises(ValueError, match="flash"):
        build_model(path, device="cpu", dtype=torch.float32, attention_backend="flash")
    with pytest.raises(ValueError, match="cuda"):
        make_model(path, "cpu", attention_backend="triton")  # the constructor refuses it too


def test_registry_still_serves_qwen3(tmp_path_factory):
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("qwen-registry"))
    model, config, _ = build_model(str(path), device="cpu", dtype=torch.float32)
    assert isinstance(model, Qwen3ForCausalLM)
    assert config.model_type == "qwen3"
    assert TINY_DIMS["rope_theta"] == config.rope_theta


# ---------------------------------------------------------------------------------------
# bfloat16 smoke test

# The bound is a cap, not a pre-set: measured against the float32 HF logits on MPS, the maximum
# absolute difference was 0.0432 on a logit range of 7.285 (a fraction of 0.0059) for this
# prompt, whose logits have a standard deviation of 1.4. The cap is the smallest
# one-significant-digit fraction at least ten times the measurement.
BF16_FRACTION = 0.06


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
