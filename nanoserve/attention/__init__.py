"""Attention over the paged KV cache.

The reference implementation is plain PyTorch and runs on every device. It is the
path the model forward is intended to call, and the one a faster kernel is to be
checked against. ``paged_attention_triton`` is that kernel for decode steps, on CUDA.
"""

from nanoserve.attention.paged_attention import AttentionMetadata, paged_attention_reference
from nanoserve.attention.triton_paged import paged_attention_triton

__all__ = ["AttentionMetadata", "paged_attention_reference", "paged_attention_triton"]
