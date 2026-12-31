"""The version pins of the container files and the Modal image, in one place.

Standard library only: importing this module must not import torch, vLLM or Modal.
``tests/test_container.py`` keeps ``Dockerfile`` and ``docker-compose.yml`` equal to these values.
"""

# The stock vLLM of the baseline, frozen from v0.1 through v0.2 (design section 7). 0.36.0 was
# released on PyPI on 2026-12-25; its requires_dist pins torch==2.14.0; the Docker tag below exists
# (both checked 2026-12-30). Never a floating tag.
VLLM_VERSION = "0.36.0"
VLLM_IMAGE = f"vllm/vllm-openai:v{VLLM_VERSION}"

# nanoserve's torch is the version in uv.lock; vLLM brings its own, so one Python environment
# cannot hold both engines.
NANOSERVE_TORCH = "2.15.0"
VLLM_TORCH = "2.14.0"

# The uv binary the Dockerfile copies in. The python base image is not pinned beyond 3.12-slim.
UV_IMAGE_TAG = "0.13.9"
UV_IMAGE = f"ghcr.io/astral-sh/uv:{UV_IMAGE_TAG}"

# The settings both engines are given, as the same numbers (design section 7). "Matched" means the
# same number, not the same KV capacity: nanoserve takes this fraction of the memory free after the
# weights, vLLM a fraction of the GPU's total memory. nanoserve has no environment variable for
# max_model_len; its default is the checkpoint's max_position_embeddings, 40960 for Qwen3-0.6B
# (models/Qwen__Qwen3-0.6B/config.json), so vLLM's --max-model-len gets the same number. 0.9 is
# nanoserve's own default (nanoserve/config.py).
GPU_MEMORY_UTILIZATION = 0.9
MAX_MODEL_LEN = 40960
