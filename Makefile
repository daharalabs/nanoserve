# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps test-parity test-golden test-server smoke smoke-tiny bench bench-tiny demo readme readme-check results results-check secrets check kaggle-cuda kaggle-cuda-parity kaggle-record-golden kaggle-smoke docker-build docker-config

lint:
	uv run ruff check . && uv run ruff format --check .

# The plot tests need matplotlib, which is in the bench extra.
test:
	uv run --extra bench pytest -m "not mps and not cuda and not parity"

test-mps:
	uv run pytest -m "mps and not parity"

# Needs the real weights of both models in ./models/: Qwen/Qwen3-0.6B and google/gemma-3-1b-it.
#   uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B
# Gemma is gated: accept its license on huggingface.co and put HF_TOKEN in .env, then
#   uv run --env-file .env python scripts/download_model.py --model google/gemma-3-1b-it
test-parity:
	uv run pytest -m "parity and not cuda" -rs tests/test_parity.py

# Golden greedy ids of both real models on CPU and MPS (tests/golden/*.json). Needs the same
# weights as test-parity. Regenerate only on purpose, one pair at a time:
#   uv run python scripts/record_golden.py --model Qwen/Qwen3-0.6B --device cpu
test-golden:
	uv run pytest -m "parity and not cuda" -rs tests/test_golden.py

# The server over the real Qwen3-0.6B on MPS (text equals the engine's, enable_thinking,
# concurrent streams). Needs the Qwen weights as test-parity does (not Gemma) and the golden file
# of Qwen3 on MPS:
#   uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B
test-server:
	uv run pytest -m "parity and not cuda" -rs tests/test_server_real.py

# End-to-end smoke: model, offline generation, a server, and curl checks of every endpoint.
# `uv run bash` puts the project's Python on PATH for the script. smoke uses MODEL_ID (default
# Qwen/Qwen3-0.6B; a local directory such as ./models/Qwen__Qwen3-0.6B skips the download);
# smoke-tiny writes a tiny random checkpoint and serves it on CPU, with no network or weights.
smoke:
	uv run bash scripts/smoke.sh

smoke-tiny:
	SMOKE_TINY=1 uv run bash scripts/smoke.sh

# The benchmark sweep against a server this target starts itself (bench/run_ours.py --serve), on
# the default device (MPS on the Mac). One results JSON goes to bench/results/, named from the
# server's own hardware stamp, labelled MODEL_LABEL (set it when MODEL_ID is another model). The
# server's log goes to artifacts/bench/server.log. Set BENCH_ARGS for the sample and rates;
# --num-requests and --rates are required, for example
#   make bench BENCH_ARGS="--num-requests 100 --rates 1,2,4,inf"
# The first run downloads the ShareGPT file (673 MB) into the Hugging Face cache.
MODEL_ID ?= ./models/Qwen__Qwen3-0.6B
MODEL_LABEL ?= Qwen/Qwen3-0.6B
bench:
	uv run python -m bench.run_ours --serve $(MODEL_ID) --model-label $(MODEL_LABEL) $(BENCH_ARGS)

# The same pipeline on a tiny random checkpoint and the test fixture, on CPU: no network, no
# weights, under a minute. Output goes to artifacts/bench/ (ignored by git), not bench/results/.
BENCH_TINY_DIR ?= artifacts/bench-tiny-model
bench-tiny:
	uv run python scripts/make_tiny_checkpoint.py $(BENCH_TINY_DIR)
	NANOSERVE_DEVICE=cpu uv run python -m bench.run_ours --serve $(BENCH_TINY_DIR) \
		--dataset-path tests/fixtures/sharegpt_fixture.json --dataset-sha256 none \
		--num-requests 6 --rates inf --warmup 1 --startup-timeout 120 \
		--out-dir artifacts/bench --overwrite --model-label tiny

# Records docs/media/stream.gif from docs/media/tapes/stream.tape: starts the server on port 8765
# with the real Qwen3-0.6B on MPS, streams one chat reply through examples/stream_client.py, and
# stops the server. Needs vhs, ffmpeg and ttyd (brew install vhs) and the local weights in
# ./models/Qwen__Qwen3-0.6B; it runs the real model on MPS.
demo:
	vhs docs/media/tapes/stream.tape

readme:
	uv run python scripts/readme_sync.py

readme-check:
	uv run python scripts/readme_sync.py --check

# docs/RESULTS.md and docs/figures/results.svg, written from bench/results/*.json by
# scripts/make_results.py (every file in the folder; a partial result stops it). Run again on the
# same JSON they keep the same bytes; results-check fails if either file is missing or stale.
# The plot needs matplotlib (the bench extra).
results:
	uv run --extra bench python scripts/make_results.py

results-check:
	uv run --extra bench python scripts/make_results.py --check

# Scan the full git history and the staged changes for secrets (needs the gitleaks binary).
secrets:
	gitleaks git --redact -v
	gitleaks git --staged --redact -v

# The CUDA tests (and the smoke) on a free Kaggle T4, through scripts/kaggle_run.py: it pushes a
# private kernel that clones BRANCH at the commit origin has, runs one marker, and downloads the
# log into artifacts/kaggle/<branch>-<marker>/. Push the branch first. ENV_FILE holds
# KAGGLE_API_TOKEN and KAGGLE_USERNAME (the account's user name, not a secret). The T4 session
# counts against the weekly Kaggle GPU quota; see the S10 plan for the budget.
# kaggle-cuda runs every test marked cuda that is not a parity test (kernel, sampler, imports, engine).
# kaggle-cuda-parity and kaggle-record-golden attach the private Kaggle dataset
# KAGGLE_USERNAME/nanoserve-gemma-3-1b-it (the eight files of google/gemma-3-1b-it) to the kernel;
# the kernel links it and checks the sha256 of each file. If it is not attached or not found under
# /kaggle/input, the run ends with exit code 16.
#   make kaggle-cuda BRANCH=feat/16-triton-decode
ENV_FILE ?= .env
BRANCH ?= $(shell git rev-parse --abbrev-ref HEAD)
kaggle-cuda:
	uv run --env-file $(ENV_FILE) python scripts/kaggle_run.py --branch $(BRANCH) --marker cuda

kaggle-cuda-parity:
	uv run --env-file $(ENV_FILE) python scripts/kaggle_run.py --branch $(BRANCH) --marker cuda-parity

kaggle-record-golden:
	uv run --env-file $(ENV_FILE) python scripts/kaggle_run.py --branch $(BRANCH) --marker record-golden

kaggle-smoke:
	uv run --env-file $(ENV_FILE) python scripts/kaggle_run.py --branch $(BRANCH) --marker smoke

# The container image, CPU flavour (the same build the `docker` CI job runs; the CUDA flavour,
# TORCH_INDEX=https://download.pytorch.org/whl/cu132, is never built or run by this repository).
# The build needs the network for the base images, PyPI and the PyTorch index. Then, for example,
#   docker run --rm nanoserve:cpu-local python -c "import nanoserve"
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
docker-build:
	docker build --build-arg TORCH_INDEX=$(TORCH_INDEX) \
		--build-arg NANOSERVE_GIT_COMMIT=$(shell git rev-parse HEAD) -t nanoserve:cpu-local .

# Parse and validate docker-compose.yml for each profile (no image is pulled or built).
docker-config:
	docker compose --profile nanoserve config -q
	docker compose --profile vllm config -q

# The local gate before opening a PR.
check: lint test readme-check results-check
