"""The Gemma 3 text forward pass over the paged KV cache.

``Gemma3ForCausalLM`` holds the checkpoint as a flat ``dict[str, Tensor]`` with the
checkpoint's own key names and calls the functions of ``nanoserve.model.layers`` on it. Like
``Qwen3ForCausalLM`` it is a plain class, not an ``nn.Module``.

What differs from Qwen3 (read from ``transformers`` ``modeling_gemma3.py``):

- the embedding output is multiplied by ``hidden_size ** 0.5``;
- every norm is Gemma's (``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` in float32), including
  the final norm and the per-head QK-Norm;
- a layer has four norms: input, post-attention, pre-feedforward and post-feedforward, and
  the two post norms are applied to the attention and MLP outputs *before* the residual add;
- the MLP is gated with GELU (tanh approximation);
- the attention scale is ``query_pre_attn_scalar ** -0.5``, not ``head_dim ** -0.5``;
- ``layer_types`` says per layer whether attention is full or restricted to the last
  ``sliding_window`` keys, and the two kinds use different RoPE thetas: ``config.rope_theta``
  for full attention and ``config.rope_local_theta`` for sliding attention.
"""

from __future__ import annotations

import torch

from nanoserve.attention import AttentionMetadata
from nanoserve.kv import KVCache
from nanoserve.model.base import PagedCausalLM
from nanoserve.model.layers import (
    apply_rope,
    build_rope_cache,
    geglu_mlp,
    linear,
    rms_norm_gemma,
    scaled_embedding,
)
from nanoserve.model.loader import LAYER_TYPES, ModelConfig, _positive_finite

_LAYER_KEYS = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def _check_gemma3_config(config: ModelConfig) -> None:
    """Raise ``ValueError`` naming the field if the config lacks what Gemma 3 needs.

    ``ModelConfig`` has defaults for the Gemma fields, so a hand-built config could leave them
    unset and the forward would run silently wrong.
    """
    types = config.layer_types
    if len(types) != config.num_hidden_layers:
        raise ValueError(
            f"Gemma3 needs one layer_types entry per layer: config.layer_types has "
            f"{len(types)} entries but num_hidden_layers is {config.num_hidden_layers}"
        )
    for layer_type in types:
        if layer_type not in LAYER_TYPES:
            raise ValueError(
                f"Gemma3 supports layer_types {LAYER_TYPES}, but config.layer_types holds "
                f"{layer_type!r}"
            )
    window = config.sliding_window
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(
            f"Gemma3 needs config.sliding_window to be an integer >= 1, got {window!r}"
        )
    # the loader's check: a positive finite number (None, bool, 0, a negative and NaN raise)
    _positive_finite(config.rope_local_theta, "Gemma3 config.rope_local_theta")
    _positive_finite(config.query_pre_attn_scalar, "Gemma3 config.query_pre_attn_scalar")


class Gemma3ForCausalLM(PagedCausalLM):
    """A from-scratch Gemma 3 (text) that reads and writes the paged KV cache.

    ``weights`` maps the checkpoint's key names to tensors already on ``device`` in
    ``dtype``: ``model.embed_tokens.weight``, ``model.norm.weight``, an optional
    ``lm_head.weight``, and per layer ``model.layers.{i}.`` followed by
    ``input_layernorm.weight``, ``self_attn.{q,k,v,o}_proj.weight``,
    ``self_attn.{q,k}_norm.weight``, ``post_attention_layernorm.weight``,
    ``pre_feedforward_layernorm.weight``, ``post_feedforward_layernorm.weight`` and
    ``mlp.{gate,up,down}_proj.weight``.

    The constructor first checks the config's Gemma fields (``ValueError`` naming the field),
    then the weights (see ``PagedCausalLM``; the error text says ``invalid Gemma3 weights``).
    The attention scale is ``query_pre_attn_scalar ** -0.5``.
    """

    name = "Gemma3"

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config: ModelConfig,
        device: str,
        dtype: torch.dtype,
        attention_backend: str = "reference",
    ) -> None:
        _check_gemma3_config(config)
        super().__init__(weights, config, device, dtype, attention_backend)
        assert config.query_pre_attn_scalar is not None  # checked above
        self.scale = config.query_pre_attn_scalar**-0.5

    def _expected_shapes(self) -> dict[str, tuple[int, ...]]:
        """Every weight the model needs (except the head of an untied model) and its shape."""
        config = self.config
        hidden, inter, d = config.hidden_size, config.intermediate_size, config.head_dim
        q_width = config.num_attention_heads * d
        kv_width = config.num_key_value_heads * d
        layer_shapes = {
            "input_layernorm.weight": (hidden,),
            "self_attn.q_proj.weight": (q_width, hidden),
            "self_attn.k_proj.weight": (kv_width, hidden),
            "self_attn.v_proj.weight": (kv_width, hidden),
            "self_attn.o_proj.weight": (hidden, q_width),
            "self_attn.q_norm.weight": (d,),
            "self_attn.k_norm.weight": (d,),
            "post_attention_layernorm.weight": (hidden,),
            "pre_feedforward_layernorm.weight": (hidden,),
            "post_feedforward_layernorm.weight": (hidden,),
            "mlp.gate_proj.weight": (inter, hidden),
            "mlp.up_proj.weight": (inter, hidden),
            "mlp.down_proj.weight": (hidden, inter),
        }
        shapes: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (config.vocab_size, hidden),
            "model.norm.weight": (hidden,),
        }
        for layer in range(config.num_hidden_layers):
            for key in _LAYER_KEYS:
                shapes[f"model.layers.{layer}.{key}"] = layer_shapes[key]
        return shapes

    def _final_norm(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_gemma(x, self.weights["model.norm.weight"], self.config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache,
        meta: AttentionMetadata,
        block_tables: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run every layer over a flat batch and return the last layer's hidden states.

        The contract is that of ``Qwen3ForCausalLM.forward``: ``input_ids`` and ``positions``
        are 1-D integer tensors of the same non-zero length ``T`` (the sum of
        ``meta.query_lens``), each token's key and value are written into ``kv_cache`` at
        ``meta.slot_mapping``, and attention reads each sequence's whole context through
        ``meta.context_slots``. A sliding layer then masks every key more than
        ``sliding_window - 1`` positions behind the query; the pool still holds them.
        Returns ``(T, hidden_size)`` in the model's dtype, not final-normed: pass it to
        ``compute_logits``. ``block_tables`` and ``seq_lens`` are read only by the Triton
        backend, in a pure decode step; the reference backend ignores them. Input and cache
        mismatches raise ``ValueError`` before anything is written.
        """
        self._check_forward_inputs(input_ids, positions, kv_cache)
        config = self.config
        eps = config.rms_norm_eps
        w = self.weights
        num_tokens = input_ids.shape[0]
        hq, hkv, d = self.num_query_heads, self.num_kv_heads, self.head_dim

        x = scaled_embedding(input_ids, w["model.embed_tokens.weight"], config.hidden_size**0.5)
        assert config.rope_local_theta is not None  # checked in the constructor
        rope = {
            "full_attention": build_rope_cache(positions, d, config.rope_theta, self.dtype),
            "sliding_attention": build_rope_cache(
                positions, d, config.rope_local_theta, self.dtype
            ),
        }

        for layer in range(self.num_layers):
            p = f"model.layers.{layer}."
            layer_type = config.layer_types[layer]
            cos, sin = rope[layer_type]
            window = config.sliding_window if layer_type == "sliding_attention" else None

            h = rms_norm_gemma(x, w[p + "input_layernorm.weight"], eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"]).view(num_tokens, hq, d)
            k = linear(h, w[p + "self_attn.k_proj.weight"]).view(num_tokens, hkv, d)
            v = linear(h, w[p + "self_attn.v_proj.weight"]).view(num_tokens, hkv, d)
            q = rms_norm_gemma(q, w[p + "self_attn.q_norm.weight"], eps)
            k = rms_norm_gemma(k, w[p + "self_attn.k_norm.weight"], eps)
            q, k = apply_rope(q, k, cos, sin)

            attn = self._attention(
                q,
                k,
                v,
                kv_cache,
                layer,
                meta,
                sliding_window=window,
                block_tables=block_tables,
                seq_lens=seq_lens,
            )
            attn = linear(attn.reshape(num_tokens, hq * d), w[p + "self_attn.o_proj.weight"])
            x = x + rms_norm_gemma(attn, w[p + "post_attention_layernorm.weight"], eps)

            h = rms_norm_gemma(x, w[p + "pre_feedforward_layernorm.weight"], eps)
            h = geglu_mlp(
                h,
                w[p + "mlp.gate_proj.weight"],
                w[p + "mlp.up_proj.weight"],
                w[p + "mlp.down_proj.weight"],
            )
            x = x + rms_norm_gemma(h, w[p + "post_feedforward_layernorm.weight"], eps)
        return x
