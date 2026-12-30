"""The Qwen3 forward pass over the paged KV cache.

``Qwen3ForCausalLM`` holds the checkpoint as a flat ``dict[str, Tensor]`` with the
checkpoint's own key names and calls the functions of ``nanoserve.model.layers`` on it. It
is a plain class and not an ``nn.Module``: there is nothing to train, and a forward that
reads top to bottom is the point.

A Qwen3 layer is: input RMSNorm; q, k, v projections; **QK-Norm** (an RMSNorm over
``head_dim``, applied per head to q and k, before RoPE); RoPE; paged attention; the output
projection and a residual; post-attention RMSNorm; a SwiGLU MLP and a residual. There is no
embedding scaling, and the attention scale is ``head_dim ** -0.5``. Every size comes from
the checkpoint's config, which is why ``head_dim`` is not ``hidden_size // num_heads``.

The language-model head follows ``tie_word_embeddings`` (the config decides, never the
presence of a key): tied models project with the embedding matrix, untied ones need their
own ``lm_head.weight``.
"""

from __future__ import annotations

import torch

from nanoserve.attention import AttentionMetadata
from nanoserve.kv import KVCache
from nanoserve.model.base import PagedCausalLM
from nanoserve.model.layers import apply_rope, build_rope_cache, linear, rms_norm, swiglu_mlp
from nanoserve.model.loader import ModelConfig

_LAYER_KEYS = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def _check_qwen3_config(config: ModelConfig) -> None:
    """Raise ``ValueError`` naming the field if the config asks for a sliding window.

    Every Qwen3 layer is full attention. ``ModelConfig`` has defaults for the Gemma fields, so
    a hand-built config could carry sliding layers that this model would silently ignore.
    An empty ``layer_types`` counts as all full attention.
    """
    bad = [t for t in config.layer_types if t != "full_attention"]
    if bad:
        raise ValueError(
            f"Qwen3 supports only full_attention layers, but config.layer_types holds {bad[0]!r}"
        )
    if config.sliding_window is not None:
        raise ValueError(
            f"Qwen3 has no sliding window, but config.sliding_window is {config.sliding_window!r}"
        )


class Qwen3ForCausalLM(PagedCausalLM):
    """A from-scratch Qwen3 that reads and writes the paged KV cache.

    ``weights`` maps the checkpoint's key names to tensors already on ``device`` in
    ``dtype``: ``model.embed_tokens.weight``, ``model.norm.weight``, an optional
    ``lm_head.weight``, and per layer ``model.layers.{i}.`` followed by
    ``input_layernorm.weight``, ``self_attn.{q,k,v,o}_proj.weight``,
    ``self_attn.{q,k}_norm.weight``, ``post_attention_layernorm.weight`` and
    ``mlp.{gate,up,down}_proj.weight``.

    The constructor checks the weights against the config before anything runs, and the
    head follows ``config.tie_word_embeddings``; both are described on ``PagedCausalLM``.
    The error text names the model: ``invalid Qwen3 weights``. The attention scale is
    ``head_dim ** -0.5``.
    """

    name = "Qwen3"

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config: ModelConfig,
        device: str,
        dtype: torch.dtype,
        attention_backend: str = "reference",
    ) -> None:
        _check_qwen3_config(config)
        super().__init__(weights, config, device, dtype, attention_backend)
        self.scale = config.head_dim**-0.5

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
        return rms_norm(x, self.weights["model.norm.weight"], self.config.rms_norm_eps)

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

        ``input_ids`` (int32 or int64) and ``positions`` (any integer dtype) are 1-D tensors of
        the same non-zero length ``T`` on the model's device type, ``T`` being the sum of
        ``meta.query_lens``. Each token's key and value are written into ``kv_cache`` at
        ``meta.slot_mapping`` and attention reads each sequence's whole context through
        ``meta.context_slots`` (see ``AttentionMetadata`` for how the two must agree). Returns
        ``(T, hidden_size)``, in the model's dtype and not final-normed: pass it to
        ``compute_logits``.

        ``block_tables`` (int32, ``(num_seqs, max_blocks)``) and ``seq_lens`` (int32,
        ``(num_seqs,)``) are what the Triton backend reads in a pure decode step; the reference
        backend ignores them. See ``paged_attention_triton`` for what it requires of them.

        Raises ``ValueError``, before anything is written, for ids or positions that are
        not 1-D integer tensors (ids: int32 or int64) of equal non-zero length on the model's
        device type, and for a pool whose layer count differs from the model's (too many fails
        as well as too few), or whose KV head count, ``head_dim``, dtype, or device type
        differs. Only tensor metadata and Python values are read, so no check synchronizes
        with the device. The values in ``positions`` and ``meta.slot_mapping`` are not checked:
        a position past what the weights were trained for gives a meaningless result, and
        a slot outside the pool can fail during the write and leave it partly written.
        """
        self._check_forward_inputs(input_ids, positions, kv_cache)
        config = self.config
        w = self.weights
        num_tokens = input_ids.shape[0]
        hq, hkv, d = self.num_query_heads, self.num_kv_heads, self.head_dim

        x = torch.nn.functional.embedding(input_ids, w["model.embed_tokens.weight"])
        cos, sin = build_rope_cache(positions, d, config.rope_theta, self.dtype)

        for layer in range(self.num_layers):
            p = f"model.layers.{layer}."
            h = rms_norm(x, w[p + "input_layernorm.weight"], config.rms_norm_eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"]).view(num_tokens, hq, d)
            k = linear(h, w[p + "self_attn.k_proj.weight"]).view(num_tokens, hkv, d)
            v = linear(h, w[p + "self_attn.v_proj.weight"]).view(num_tokens, hkv, d)
            q = rms_norm(q, w[p + "self_attn.q_norm.weight"], config.rms_norm_eps)
            k = rms_norm(k, w[p + "self_attn.k_norm.weight"], config.rms_norm_eps)
            q, k = apply_rope(q, k, cos, sin)

            attn = self._attention(
                q,
                k,
                v,
                kv_cache,
                layer,
                meta,
                sliding_window=None,
                block_tables=block_tables,
                seq_lens=seq_lens,
            )
            x = x + linear(attn.reshape(num_tokens, hq * d), w[p + "self_attn.o_proj.weight"])

            h = rms_norm(x, w[p + "post_attention_layernorm.weight"], config.rms_norm_eps)
            x = x + swiglu_mlp(
                h,
                w[p + "mlp.gate_proj.weight"],
                w[p + "mlp.up_proj.weight"],
                w[p + "mlp.down_proj.weight"],
            )
        return x
