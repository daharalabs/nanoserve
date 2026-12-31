# nanoserve server image.
#
# Two flavours, chosen by the build arg TORCH_INDEX (the PyTorch wheel index torch is installed from):
#   - CPU: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu. CI and `make docker-build`
#     build and import-check this one, and it is the only flavour built or run anywhere.
#   - CUDA (the default, the cu132 index: torch 2.15.0 exists for cp312 only there): never built or
#     run by this repository; the CPU flavour differs only in that one wheel index.
# Nothing here is a secret: no token is baked into a layer. A gated model's HF_TOKEN is passed to
# `docker run -e HF_TOKEN` at run time, never as a build arg.
#
# The install follows scripts/kaggle_run.py `_install_commands`: every dependency at the lock's
# version except torch (the lock's torch is the +cpu wheel), then the project with --no-sources
# --no-deps, then torch from the chosen index.

FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

# python:3.12-slim floats: it follows the newest 3.12 patch release and Debian stable.
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
ARG TORCH_VERSION=2.15.0

# build-essential: Triton compiles its kernels with a C compiler at first launch.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv

# A failing `uv export` must fail the build, not hide behind the grep after the pipe.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv venv /opt/venv --python 3.12 \
    && uv export --frozen --extra triton --no-hashes --no-emit-project \
        | grep -v "^torch==" > /tmp/requirements.txt \
    && uv pip install --no-cache -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# torch last among the heavy layers, from the chosen index; the extra index wins over PyPI.
RUN uv pip install --no-cache --extra-index-url ${TORCH_INDEX} torch==${TORCH_VERSION}

# hatchling reads the readme and the version (nanoserve/__init__.py) when it builds the editable install.
COPY README.md ./
COPY nanoserve ./nanoserve
RUN uv pip install --no-cache --no-sources --no-deps -e .

# MODEL_DIR is where the loader keeps (and downloads into) the model: it must belong to the user
# that runs the server. Mount a writable volume at exactly this path to keep the weights.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /models /home/app/.cache/huggingface \
    && chown -R app:app /models /home/app

# The commit the image was built from (there is no .git in the image); empty means unset. Declared
# after the heavy layers so a new commit does not invalidate them.
ARG NANOSERVE_GIT_COMMIT=""

USER app
ENV HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    MODEL_DIR=/models \
    HOST=0.0.0.0 \
    PORT=8000 \
    NANOSERVE_ATTENTION_BACKEND=reference \
    NANOSERVE_GIT_COMMIT=${NANOSERVE_GIT_COMMIT}

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ['PORT'], timeout=4)"

CMD ["python", "-m", "nanoserve.server.api"]
