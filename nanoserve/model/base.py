"""The parts of a paged causal language model that do not depend on the architecture.

``PagedCausalLM`` holds the checkpoint as a flat ``dict[str, Tensor]`` with the checkpoint's
own key names, checks it against the config once at construction, checks every forward's
inputs against the model and the KV cache, and projects hidden rows to logits. What differs
between models is small: the keys and shapes the checkpoint must hold
(``_expected_shapes``), the final norm (``_final_norm``), and the layer loop (``forward``).
A subclass sets the class attribute ``name`` (used in error messages) and ``self.scale``
(the attention scale) in its own constructor.
"""

from __future__ import annotations

import importlib.util

import torch

from nanoserve.attention import (
    AttentionMetadata,
    paged_attention_reference,
    paged_attention_triton,
)
from nanoserve.kv import KVCache
from nanoserve.model.layers import _ACCEPTED_INTEGER_DTYPES, _is_integer_dtype, linear
from nanoserve.model.loader import ModelConfig

_BACKENDS = ("reference", "triton")
_MAX_PROBLEMS_SHOWN = 5


def _check_attention_backend(attention_backend: str, device: str) -> None:
    """Raise unless ``attention_backend`` can run on ``device``.

    ``"reference"`` runs anywhere. ``"triton"`` needs a CUDA device (any string torch reads as
    one, such as ``"cuda:0"``: ``ValueError`` otherwise) and an installed Triton
    (``ImportError`` naming the ``triton`` extra; found with ``find_spec``, so Triton is not
    imported here). Any other name raises ``ValueError`` listing both. ``build_model`` calls it
    on the resolved device before the checkpoint is located, and the constructor calls it again.
    """
    if attention_backend == "reference":
        return
    if attention_backend == "triton":
        device_type = torch.device(device).type
        if device_type != "cuda":
            raise ValueError(
                f"attention_backend 'triton' needs a cuda device, but the device is {device!r}"
            )
        if importlib.util.find_spec("triton") is None:
            raise ImportError(
                "attention_backend 'triton' needs the triton package: install the 'triton' "
                "extra (uv sync --extra triton)"
            )
        return
    raise ValueError(
        f"unknown attention_backend {attention_backend!r}; expected 'reference' or 'triton'"
    )


class PagedCausalLM:
    """Shared base of the from-scratch models that read and write the paged KV cache.

    ``weights`` maps the checkpoint's key names to tensors already on ``device`` in
    ``dtype``. The constructor checks them against the config before anything runs. A
    missing key, a wrong shape, or a tensor on another device type or in another dtype
    raises ``ValueError`` listing the first few problems. The head follows
    ``config.tie_word_embeddings``:

    - untied: ``lm_head.weight`` is required;
    - tied: it is absent and the embedding matrix is the head, or it is present and equal
      to the embeddings (the published Qwen3-0.6B ships such a copy), in which case it is
      left out of ``self.weights``, or it differs, which raises, because the config and the
      checkpoint then disagree about the head.

    ``self.weights`` is a shallow copy: the caller's dict is never changed.

    ``attention_backend`` is ``"reference"``, the plain-PyTorch paged attention, or
    ``"triton"``, the paged-decode kernel on CUDA (``_check_attention_backend`` raises
    ``ValueError`` on another device or name and ``ImportError`` without Triton). With
    ``"triton"``, a forward whose batch holds any prefill row still runs the reference for
    the whole step; only a pure decode step launches the kernel, and it then needs the
    ``block_tables`` and ``seq_lens`` that ``forward`` is given.

    A subclass sets ``name``, implements ``_expected_shapes`` and ``forward``, overrides
    ``_final_norm``, and sets ``self.scale`` (the constructor here leaves it to the subclass).
    """

    name: str

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config: ModelConfig,
        device: str,
        dtype: torch.dtype,
        attention_backend: str = "reference",
    ) -> None:
        _check_attention_backend(attention_backend, device)
        self.config = config
        self.device = device
        self.dtype = dtype
        self.attention_backend = attention_backend
        self.weights = self._checked_weights(weights)

    def _expected_shapes(self) -> dict[str, tuple[int, ...]]:
        """Every weight the model needs (except the head of an untied model) and its shape."""
        raise NotImplementedError

    def _final_norm(self, x: torch.Tensor) -> torch.Tensor:
        """The norm applied to the hidden rows before the head."""
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache,
        meta: AttentionMetadata,
        block_tables: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run every layer over a flat batch and return the last layer's hidden states."""
        raise NotImplementedError

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: KVCache,
        layer: int,
        meta: AttentionMetadata,
        *,
        sliding_window: int | None,
        block_tables: torch.Tensor | None,
        seq_lens: torch.Tensor | None,
    ) -> torch.Tensor:
        """One layer's paged attention through the backend chosen at construction.

        The reference backend ignores ``block_tables`` and ``seq_lens``. The Triton backend
        passes them on; it falls back to the reference itself for a step with a prefill row.
        """
        if self.attention_backend == "triton":
            return paged_attention_triton(
                q,
                k,
                v,
                kv_cache,
                layer,
                meta,
                self.scale,
                sliding_window=sliding_window,
                block_tables=block_tables,
                seq_lens=seq_lens,
            )
        return paged_attention_reference(
            q, k, v, kv_cache, layer, meta, self.scale, sliding_window=sliding_window
        )

    def _checked_weights(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        config = self.config
        shapes = self._expected_shapes()
        if not config.tie_word_embeddings:
            shapes["lm_head.weight"] = (config.vocab_size, config.hidden_size)

        device_type = torch.device(self.device).type
        problems: list[str] = []
        for key, shape in shapes.items():
            tensor = weights.get(key)
            if tensor is None:
                reason = "is missing"
                if key == "lm_head.weight":
                    reason += " (tie_word_embeddings is false, so the head needs its own weight)"
                problems.append(f"{key} {reason}")
            elif tuple(tensor.shape) != shape:
                problems.append(f"{key} has shape {tuple(tensor.shape)}, expected {shape}")
            elif tensor.dtype != self.dtype:
                problems.append(
                    f"{key} has dtype {tensor.dtype}, but the model dtype is {self.dtype}"
                )
            elif tensor.device.type != device_type:
                problems.append(
                    f"{key} is on {tensor.device.type}, but the model is on {device_type}"
                )
        # Weight keys the model does not use (a bias under attention_bias false, layers past
        # num_hidden_layers, ...) are ignored on purpose, as transformers ignores them too;
        # they stay in self.weights and nothing reads them.
        if problems:
            total = len(problems)
            shown = "; ".join(problems[:_MAX_PROBLEMS_SHOWN])
            counted = f"{_MAX_PROBLEMS_SHOWN} of {total}" if total > _MAX_PROBLEMS_SHOWN else total
            raise ValueError(f"invalid {self.name} weights (first {counted} problems): {shown}")

        checked = dict(weights)
        if config.tie_word_embeddings and "lm_head.weight" in checked:
            head = checked.pop("lm_head.weight")
            embedding = checked["model.embed_tokens.weight"]
            # torch.equal raises RuntimeError on mismatched devices, so compare metadata first.
            if (
                head.device.type != embedding.device.type
                or head.dtype != embedding.dtype
                or head.shape != embedding.shape
            ):
                raise ValueError(
                    "tie_word_embeddings is true and lm_head.weight is present, but it is "
                    f"{tuple(head.shape)} {head.dtype} on {head.device.type} while the embedding "
                    f"matrix is {tuple(embedding.shape)} {embedding.dtype} on "
                    f"{embedding.device.type}: the config and the checkpoint disagree about "
                    "the head"
                )
            if not torch.equal(head, embedding):
                raise ValueError(
                    "tie_word_embeddings is true but lm_head.weight differs from the embedding "
                    "matrix: the config and the checkpoint disagree about the head"
                )
        return checked

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    @property
    def num_kv_heads(self) -> int:
        return self.config.num_key_value_heads

    @property
    def num_query_heads(self) -> int:
        return self.config.num_attention_heads

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    def _check_forward_inputs(
        self, input_ids: torch.Tensor, positions: torch.Tensor, kv_cache: KVCache
    ) -> None:
        """Raise ``ValueError`` before anything is written; reads tensor metadata only."""
        device_type = torch.device(self.device).type
        for name, tensor in (("input_ids", input_ids), ("positions", positions)):
            if tensor.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
            if name == "input_ids" and tensor.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    f"input_ids must be an int32 or int64 tensor (the embedding lookup takes "
                    f"no other), got dtype {tensor.dtype}"
                )
            if not _is_integer_dtype(tensor.dtype):
                raise ValueError(
                    f"{name} must be an integer tensor ({_ACCEPTED_INTEGER_DTYPES}), "
                    f"got dtype {tensor.dtype}"
                )
            if tensor.device.type != device_type:
                raise ValueError(
                    f"{name} are on {tensor.device.type} but model is on {device_type}"
                )
        if input_ids.shape[0] != positions.shape[0]:
            raise ValueError(
                "input_ids and positions must have the same length, got "
                f"{input_ids.shape[0]} and {positions.shape[0]}"
            )
        if input_ids.shape[0] == 0:
            raise ValueError("the batch must hold at least one token, got none")

        if kv_cache.num_layers != self.num_layers:
            raise ValueError(
                f"cache has {kv_cache.num_layers} layers but model has {self.num_layers} layers"
            )
        if kv_cache.num_kv_heads != self.num_kv_heads:
            raise ValueError(
                f"cache has {kv_cache.num_kv_heads} KV heads but model has "
                f"{self.num_kv_heads} KV heads"
            )
        if kv_cache.head_dim != self.head_dim:
            raise ValueError(
                f"cache has head_dim {kv_cache.head_dim} but model has head_dim {self.head_dim}"
            )
        if kv_cache.dtype != self.dtype:
            raise ValueError(f"cache dtype is {kv_cache.dtype} but model dtype is {self.dtype}")
        pool_device = kv_cache.k_cache[0].device.type
        if pool_device != device_type:
            raise ValueError(f"cache is on {pool_device} but model is on {device_type}")

    def compute_logits(self, hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Vocabulary logits for the rows ``indices`` of ``hidden``, in the order given.

        ``hidden`` is the output of ``forward``. The selected rows go through the final
        norm (``_final_norm``) and the head (the embedding matrix for a tied model). Returns
        ``(len(indices), vocab_size)`` in the model's dtype. Only the rows asked for are
        projected, so a prefill never builds logits for every prompt token. ``indices``
        is a 1-D int64 tensor on the model's device and is not range-checked.
        """
        rows = hidden.index_select(0, indices)
        rows = self._final_norm(rows)
        head = self.weights.get("lm_head.weight", self.weights["model.embed_tokens.weight"])
        return linear(rows, head)
