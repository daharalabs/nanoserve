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
