# nanoserve Roadmap — session plan

> **For agentic workers:** this is the master plan. Each session row below becomes its own
> detailed plan, written with superpowers:writing-plans **at the start of that session**
> and saved as `docs/superpowers/plans/<date>-sNN-<slug>.md`. Execute each session plan with
> superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `nanoserve`, a fast, production-grade LLM serving engine, as a public GitHub
project built through a real SDLC, in four milestones (v0.1 baseline, v0.2 fast,
v0.3 production, v1.0 companion), one major feature per session.

**Architecture:** The reference tree (`~/Workspace/capstone-mini-inference-engine-main`) is
read-only source material and the interface spec: class names, function signatures, and
the file layout in `SPEC.md` Part A are kept unless the design doc says otherwise. Each
session moves one or two units into the new repo (`~/Workspace/nanoserve`), fixed,
tested, reviewed, and merged through a PR.

**Tech Stack:** Python 3.12 (uv), PyTorch (CUDA / MPS / CPU), transformers, safetensors,
FastAPI + uvicorn, httpx, Triton, FlashAttention / FlashInfer (v0.2), vLLM (reference),
pytest, ruff, gitleaks, GitHub Actions, Kaggle API, Modal, Docker, VHS, Manim.

**Spec:** `docs/superpowers/specs/2026-12-04-nanoserve-design.md` (approved, plus §12
addendum). Every session reads it.

## Global Constraints

- Python **3.12** via uv; never the system Python 3.15.
- License Apache-2.0; `LICENSE` keeps `Copyright 2026 Vizuara AI Labs` and adds `Copyright 2026 Sourav Dhar`.
- README line: "Started from the Vizuara AI Labs inference capstone spec." README states the project was built with AI assistance.
- Commits end with `Co-Authored-By: Claude <noreply@anthropic.com>`; PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- Review comment title: `Automated review (Claude Opus)`.
- `FACTS.md` §0 honesty rule governs code, README, docs, website, media, and PR text.
- No file from the reference tree is copied without review; `.env.example` is never copied (placeholders only).
- Go-ahead from Sourav: once before creating the GitHub repo/labels/milestones/issues; every merge to `main`; any GPU run expected to cost more than **$5**.
- Compute: Mac MPS first, Kaggle T4 for CUDA, Modal (`MODAL_PROFILE=sanitdhar`; superseded on 2026-12-30 by `localforindia-10` (Sourav)) only to record A100 numbers. Modal workspace spend limit **$40** set before the first Modal run.
- Branches `feat|fix|perf|ci|docs/<issue#>-<slug>` cut from `main`; never stacked on unmerged branches; squash merge.
- Subagents: execution on Sonnet at high effort; review and planning on Opus at extra-high effort.
- Secrets: never print a secret value; check existence or length only.

## Review Focus

1. **A request larger than the KV pool or `max_model_len`** — must be rejected with HTTP 400 at admission, never hang the engine (Session 6 owns the test `test_oversize_request_rejected`).
2. **Client disconnects mid-stream** — the request must be aborted and its blocks freed within one step (Session 8 owns `test_disconnect_frees_blocks`).
3. **Chat reply on Gemma or Qwen** — must stop at the model's end-of-turn token from the `eos_token_id` list (Session 7 owns `test_stops_on_any_eos_id`).
4. **A stop string split across two streamed deltas** — no part of the stop string is ever emitted (Session 7 owns `test_stop_string_across_deltas`).
5. **Running on a Mac with no CUDA** — device auto-selects MPS and BF16/FP32 correctly; no CUDA-only import fails at module load (Session 2 owns `test_device_autoselect` and `test_import_without_triton`).

---

## Session protocol (every session)

**Start**
1. Read `docs/HANDOFF.md`, this roadmap's row for the session, and the design-doc sections it cites.
2. Write the session plan with superpowers:writing-plans (Opus, extra-high), save it, and commit it on the session's first branch.
3. Create the GitHub issue(s) for the session if they don't already exist.

**During**
4. TDD per unit; one branch and one PR per issue.
5. Local gates: `make check` (lint, tests, README check), or `uv run ruff check . && uv run ruff format --check . && uv run pytest -m "not mps and not cuda and not parity"`; then `make test-mps` on the Mac when the unit touches the model.
6. CUDA gate (when listed): `python scripts/kaggle_run.py --branch <branch> --marker cuda`; attach the log to the PR.
7. Independent review (fresh Opus reviewer, given the diff only), posted as the PR comment `Automated review (Claude Opus)`; fix or answer every finding.
8. Ask Sourav to merge.

**End**
9. Update `docs/progress.yml`, run `uv run python scripts/readme_sync.py`, and commit (inside the PR, before merge).
10. Rewrite `docs/HANDOFF.md`: what merged, open issues, decisions made, known risks, next session.
11. Save any non-obvious project facts to memory.

**Definition of done for a session:** every PR in its row merged, CI green on `main`, README in sync, HANDOFF updated.

---

## Milestone v0.1-baseline

| S | Session goal | PRs (design §7 #) | Key files | Must-pass gates | Compute |
|---|---|---|---|---|---|
| **S01** | Bootstrap repo, CI, SDLC, README framework | #0 | `pyproject.toml`, `uv.lock`, `LICENSE`, `.gitignore`, `.env.example`, `SPEC.md`, `FACTS.md`, `STYLE.md`, `docs/superpowers/**`, `.github/**`, `Makefile`, `README.md`, `docs/progress.yml`, `scripts/readme_sync.py`, `docs/assets/hero.svg`, `docs/HANDOFF.md` | CI green; gitleaks green; `readme_sync --check` passes; branch protection on | Mac |
| **S02** | Config, utils, env report, tokenizer, streaming | #1, #2 | `nanoserve/config.py`, `nanoserve/utils/*`, `scripts/env_report.py`, `nanoserve/tokenizer.py`, `tests/test_config.py`, `tests/test_streaming.py` | device auto-select cuda→mps→cpu; detokenizer `flush()` on finish; MPS smoke import | Mac |
| **S03** | Paged KV cache and reference attention | #3, #4 | `nanoserve/kv/*`, `nanoserve/attention/paged_attention.py`, `tests/test_block_allocator.py`, `tests/test_paged_attention.py` | **GQA fix** (`num_kv_heads = key.shape[1]`); mixed prefill+decode parity; GQA group 2 and 8 cases | Mac (CPU + MPS) |
| **S04** | Loader, layers, Qwen3 forward, HF parity | #5 | `nanoserve/model/{__init__,loader,layers,qwen3}.py`, `scripts/download_model.py`, `tests/test_parity.py`, `tests/tiny_model.py` | Qwen3 first-token logits match HF in FP32 on MPS and CPU; tiny random Qwen3 for CI | Mac MPS |
| **S05** | Gemma 3 1B with real sliding window | #6 | `nanoserve/model/gemma3.py`, `tests/test_parity.py` | parity both models; prompt > 512 tokens parity; `layer_types` read | Mac MPS |
| **S06** | Scheduler and sampler | #7, #8 | `nanoserve/scheduler/*`, `nanoserve/engine/sampler.py`, tests | `test_oversize_request_rejected`; no `swap` mode; per-request seed honored | Mac |
| **S07** | Engine step loop + golden regression | #9 | `nanoserve/engine/{model_runner,sequence,llm_engine}.py`, `nanoserve/__init__.py`, `tests/golden/*`, `tests/test_engine.py` | `test_stops_on_any_eos_id`; `test_stop_string_across_deltas`; golden greedy ids on CPU and MPS | Mac MPS |
| **S08** | OpenAI-compatible server, examples, smoke; first VHS demo | #10, #11 | `nanoserve/server/*`, `examples/*`, `scripts/smoke.sh`, `tests/test_server.py`, `docs/media/tapes/stream.tape` | engine loop off the event loop; `test_disconnect_frees_blocks`; `include_usage`; smoke on MPS and CPU-tiny in CI; demo GIF in README | Mac MPS |
| **S09** | Benchmark harness + Mac MPS benchmark row | #12 | `bench/*`, `bench/workloads/sharegpt.py`, `tests/test_metrics.py`, `tests/test_report.py` | real ShareGPT sample; usage-based token counts; server-side env stamp; headline = throughput at equal p95 TTFT; first measured table (Apple M6) in README | Mac MPS |
| **S10** | CUDA path: Triton decode kernel + Kaggle runner | #15 | `nanoserve/attention/triton_paged.py`, `scripts/kaggle_run.py`, `tests/test_triton_paged.py` | vectorized kernel; parity vs reference on Kaggle T4 FP16; CUDA suite green on T4 | Kaggle |
| **S11** | Container + Modal runner + A100 baseline | #13, #14, #17 | `Dockerfile`, `docker-compose.yml`, `bench/modal_app.py`, `docs/RESULTS.md` | pinned vLLM version; one Modal run (go-ahead, < $5 expected) for both engines; RESULTS + README tables regenerated | Modal |
| **S12** | Docs, figures, explainer media; tag v0.1.0 | #16 | `docs/ARCHITECTURE.md`, `gen_figures.py`, `docs/figures/*`, `docs/media/scenes/*.py` | every `[[fig:]]` embedded; Manim GIFs for paged KV and continuous batching; release `v0.1.0` with MP4s | Mac |

## Milestone v0.2-fast

Each PR carries a T4 before/after from Kaggle; A100 numbers come from S19.

| S | Session goal | Key work | Must-pass gates | Compute |
|---|---|---|---|---|
| **S13** | Profile, then tensorized batch prep | profiler script + findings issue; persistent GPU block tables / slot mappings | golden ids unchanged on MPS; CPU overhead per step reduced on T4 | Kaggle + Mac |
| **S14** | Fast attention backends | FlashAttention varlen prefill + paged decode (FlashInfer or FA paged) behind `attention_backend` | logit-tolerance gate vs reference on T4 (FlashInfer) | Kaggle |
| **S15** | CUDA graphs for decode | capture per batch-size bucket; fallback for unsupported shapes | logit-tolerance gate; graph replay used for ≥ 90% of decode steps | Kaggle |
| **S16** | Fused / compiled small ops | `torch.compile` or Triton for RMSNorm, RoPE, SwiGLU; QKV fusion | golden ids on MPS; logit-tolerance on T4 | Kaggle + Mac |
| **S17** | Engine core in its own process | API server ↔ engine core over ZMQ / queues | server tests green; TTFT under load not worse on T4 | Kaggle + Mac |
| **S18** | Prefix caching | hash full blocks, refcounted reuse, LRU eviction; shared-prefix workload | correctness with shared prefixes; hit-rate metric | Kaggle + Mac |
| **S19** | Consolidated A100 run; tag v0.2.0 | Modal run over every merged v0.2 commit + vLLM once; before/after chart in README | go-ahead (< $5 per run); chart + tables regenerated; release `v0.2.0` | Modal |

## Milestone v0.3-production

| S | Session goal | Key work | Must-pass gates | Compute |
|---|---|---|---|---|
| **S20** | Ops surface | Prometheus `/metrics`, readiness/liveness, bounded queue → 503, per-request timeout, graceful drain, JSON logs with request ids, CLI flags | server tests for each behavior | Mac |
| **S21** | Soak and release; tag v0.3.0 | soak/load test with zero leaked KV blocks; container `HEALTHCHECK`; final README/media pass | soak report committed; release `v0.3.0` | Mac + Kaggle |


## Milestone v1.0-companion (design §13)

| S | Session goal | Key work | Must-pass gates | Compute |
|---|---|---|---|---|
| **S22** | Companion website + GitHub Pages | `website/index.html` per SPEC Part B spine (design §7 #18 moves here); results rendered from JSON; Pages workflow publishing `/`, later `/slides/`, `/book/` | link check; mobile layout check; no unmeasured number | Mac |
| **S23** | Slide deck | Slidev deck in `slides/` per SPEC Part C §0–§9; figures and Manim media reused; PDF + PPTX export | deck builds in CI; deployed at `/slides/` | Mac |
| **S24** | Book Parts I–II (ch. 1–6) | book scaffold (mdBook or MkDocs Material) + theme; chapters 1–6 | book builds in CI; link check; deployed at `/book/` | Mac |
| **S25** | Book Parts III–IV (ch. 7–14) | paged KV cache and scheduler chapters, code excerpts pinned to tagged commits | build + link check | Mac |
| **S26** | Book Parts V–VI (ch. 15–22) | serving and head-to-head chapters, results from measured JSON | build + link check; every number traced to a JSON or FACTS citation | Mac |
| **S27** | Book Part VII (ch. 23–25) + final polish; tag v1.0.0 | v0.2 optimizations as chapters 23–25; cross-links README ↔ site ↔ deck ↔ book | release `v1.0.0` with deck PDF/PPTX and book PDF | Mac |

---

## Cross-session interfaces (frozen unless a session plan says otherwise)

These names are what later sessions import; they match the reference tree.

- `nanoserve.config`: `EngineConfig`, `SamplingParams`, `resolve_device(preferred: str | None) -> str` (new in S02), `default_dtype(device: str) -> torch.dtype` (new in S02).
- `nanoserve.kv`: `BlockAllocator(num_blocks)`, `OutOfBlocksError`, `BlockTable(allocator, block_size)`, `KVCache(num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype, device)`, `compute_num_kv_blocks(...)`.
- `nanoserve.attention`: `AttentionMetadata(slot_mapping, query_lens, context_slots)`, `paged_attention_reference(query, key, value, kv_cache, layer, meta, scale)`, `paged_attention_triton(..., block_tables=None, seq_lens=None)`.
- `nanoserve.model`: `build_model(model, model_dir, device, dtype, attention_backend) -> (model, ModelConfig, path)`; model objects expose `num_layers`, `num_kv_heads`, `num_query_heads`, `head_dim`, `forward(input_ids, positions, kv_cache, meta, block_tables=None, seq_lens=None)`, `compute_logits(hidden, indices)`. `ModelConfig.eos_token_ids: list[int]` (new in S04).
- `nanoserve.scheduler`: `Scheduler(policy, allocator, block_size)`, `SchedulerPolicy`, `Sequence`, `SequenceStatus`, `SchedulerOutput`, `RequestTooLargeError` (new in S06).
- `nanoserve.engine`: `LLMEngine(config)`, `LLM`, `AsyncEngine`, `sample(logits, meta, generators)`, `RequestOutput`.
- `nanoserve.server.api`: `app`, `main()`.
- `bench`: `run_sweep(...)`, `compute_metrics(...)`, results JSON schema `{engine, model, base_url, workload, num_requests, env, results: [BenchmarkResult]}`. (Superseded in S09 and S11: the frozen `bench` interfaces and the results JSON are in `docs/HANDOFF.md`, "Interfaces".)
- `scripts/readme_sync.py`: `python scripts/readme_sync.py [--check]`; sections `progress`, `results`, `stack`.
- `scripts/kaggle_run.py`: `--branch <name> --marker <cuda|bench> [--gpu t4]` → writes `artifacts/kaggle/<branch>.log` (from S10; before S10 CUDA checks are not required).
