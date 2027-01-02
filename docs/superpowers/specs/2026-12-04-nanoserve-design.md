# nanoserve — design

Date: 2026-12-04 · Owner: Sourav Dhar · Status: draft, awaiting approval

## 1. Intent

Sourav wants a public GitHub project that shows a reviewer (a hiring manager or an
open-source maintainer) one thing: **he can build a fast, production-grade LLM serving
engine.** The starting point is the Vizuara AI Labs inference capstone in
`~/Workspace/capstone-mini-inference-engine-main` (the "reference tree"): `SPEC.md`,
`FACTS.md`, `STYLE.md`, and a ~4k-line Python scaffold of `nanoserve`.

The reference tree reads as complete but has never been run (it contains a GQA bug its
own unit test would catch). It is also deliberately slow: the spec leaves out CUDA
graphs, fused kernels, and prefix caching. So the project is in two stages: first make
the spec real (correct, tested, benchmarked), then make it fast, measuring every
optimization. The story the repo tells is the measured path from "baseline X% of vLLM"
to "Y% of vLLM".

## 2. Goals, non-goals, anti-goals

**Goals**
- v0.1: everything in `SPEC.md` Part A, working and tested, with every flaw in §7 fixed.
  A measured baseline against vLLM on one A100.
- v0.2: performance work (§8), each change landed as its own PR with a before/after
  benchmark on the same GPU.
- v0.3: production hardening (§9): metrics, backpressure, cancellation, graceful
  shutdown, container health.
- A real SDLC: GitHub issues, one branch and PR per issue, CI on every PR, an
  independent review before every merge, milestones, tagged releases.
- Runs on three devices: CUDA (benchmarks), Apple MPS (daily development on the M6
  Mac), CPU (CI).

**Non-goals**
- Multi-GPU, tensor/pipeline parallelism, quantization, MoE models, LoRA, speculative
  decoding, vision. (Speculative decoding may be a later stretch issue; not planned.)
- Beating vLLM. The goal is a credible, measured fraction of it.

**Anti-goals (failure even if it technically works)**
- Any number in any surface that the harness did not measure (`FACTS.md` §0 stands).
- Presenting the project as written from scratch. Attribution per §4.
- Commits that do not correspond to tested, reviewed work. No bulk import of the
  reference tree; no history staged to look like something it is not.
- A "fast" claim that is not backed by a benchmark JSON with an environment stamp.

## 3. Constraints

- **License:** Apache-2.0. The reference `LICENSE` carries `Copyright 2026 Vizuara AI
  Labs`; Section 4 requires keeping that notice in derivative works.
- **Honesty rule:** `FACTS.md` §0 governs README, docs, website, and PR descriptions.
- **Hardware:**
  - Mac: Apple M6, 12-core GPU, 32 GB unified memory. PyTorch MPS. No CUDA, Triton,
    FlashAttention, CUDA graphs, or vLLM.
  - Kaggle: free T4 (sm75, no fast BF16, no FlashAttention 2), free weekly GPU quota.
    Used for all CUDA correctness tests and for iterating and profiling the v0.2 work.
    Tests run in FP16. Kaggle numbers are never the headline.
  - Modal: A100-40GB for every reported benchmark (both engines, same GPU type, run one
    after the other in the same container image). FACTS.md already pins A100 specs.
    Modal is used only to record numbers, not to develop. Approximate cost at the time
    of writing: A100-40GB ≈ $2.10/h (`modal billing rates` on 2026-12-30: $2.19/h), T4 ≈ $0.59/h; the Starter plan includes $30/month
    of credit. Budget estimate for the whole project: 12–15 A100-hours ≈ $25–35. A
    Modal workspace spend limit is set before the first run (amount: Sourav's call).
    Any single run expected to cost more than $5 needs Sourav's go-ahead.
  - v0.2 benchmarks are recorded in one consolidated Modal run that checks out each
    merged commit in turn, so every point on the before/after chart shares the same
    machine and day.
- **Python:** system Python is 3.15 (no torch wheels expected). The project uses a
  uv-managed Python 3.12 venv. Dependency pins in the reference tree
  (`torch<2.9`, `transformers<5`) are re-checked against current releases at bootstrap.
- **Models:** Qwen3-0.6B (default, ungated) and Gemma 3 1B (gated, needs `HF_TOKEN`).
  Gemma access is confirmed on the Hugging Face account `Bias-variance-tradeoff`; the Mac
  itself still needs `hf auth login`, and CI needs that token as a repository secret.
- **Secrets:** the reference `.env.example` contains real-looking credentials (HF,
  GitHub, Anthropic, Kaggle). It is never copied. The new repo gets a placeholders-only
  `.env.example` and a secret-scanning job (gitleaks) in CI from PR #0.

## 4. Attribution (decided)

- `LICENSE`: keep the Vizuara copyright line; add `Copyright 2026 Sourav Dhar`.
- `README.md`: one line near the top: "Started from the Vizuara AI Labs inference
  capstone spec." Remove Vizuara footers elsewhere.
- `pyproject.toml`: author Sourav Dhar; homepage the new repo.
- `website/index.html`: Vizuara branding, wordmark, and links replaced with Sourav's.
- `SPEC.md` / `FACTS.md` / `STYLE.md` are committed (they are the spec the project
  follows), with the Vizuara footers removed and the README credit line covering origin.

**AI assistance (decided).** Claude writes much of the code and reviews every PR, and the
repo says so:
- Commits carry a `Co-Authored-By: Claude …` trailer; PR descriptions end with the
  "Generated with Claude Code" line.
- The independent review is posted as a PR comment titled "Automated review (Claude
  Opus)", so it is never mistaken for a human reviewer.
- The README states that the project was built with AI assistance.

## 5. Approaches (decided: B)

| | Approach | Trade-off |
|---|---|---|
| A | Spec only: fix flaws, build exactly what the .md files describe | Correct teaching engine; benchmark is a small % of vLLM; weak "fast" claim. |
| **B** | **Spec as v0.1 baseline, then a measured performance milestone** | **Longest, but gives the before/after curve, the strongest resume artifact. Keeps the spec intact.** |
| C | Design for speed from day one | Faster to a good number; loses the baseline and the per-optimization story. |

Sourav picked **B**.

## 6. Repository and workflow (decided)

**Repo.** A new directory `~/Workspace/nanoserve`, a new GitHub repo
`sourav-dhar/nanoserve`. The reference tree is read-only source material; files move
into the new repo one PR at a time, rewritten and fixed as needed. Layout follows
`SPEC.md` Part A exactly, plus `.github/` and `docs/superpowers/`.

**Issues and milestones.** One GitHub issue per unit in §7/§8/§9. Labels: `bug`,
`feature`, `perf`, `infra`, `docs`, `test`. Milestones `v0.1-baseline`, `v0.2-fast`,
`v0.3-production`.

**Branch → PR → review → merge, per issue.**
1. Branch `feat/<issue#>-<slug>` (or `fix/`, `perf/`, `ci/`, `docs/`) from `main`.
2. Implement with tests first (TDD) for that unit only.
3. Run locally: `ruff`, unit tests, plus the integration tests the unit touches (MPS).
   CUDA-only units also run on Kaggle or Modal; the log goes in the PR.
4. Open the PR with the template: linked issue, what changed, how it was tested (with
   output), and benchmark delta for `perf` PRs.
5. CI must be green.
6. Independent review: a fresh reviewer agent (Opus, extra-high effort) reviews the
   diff without being told the author's conclusions. Findings are posted as a PR
   comment ("Automated review (Claude Opus)") and fixed or answered on the PR.
7. Sourav approves each merge (squash merge).

**What needs Sourav's go-ahead (decided).**
- Once, before creating the GitHub repo, labels, milestones, and the issue backlog.
- Every merge into `main`.
- Any GPU run expected to cost more than $5.
- Everything else (pushing branches, opening PRs, pushing review fixes, Kaggle runs)
  proceeds without asking.

**Parallel work (decided).** Units with no dependency between them may be built at the
same time on separate branches cut from `main`. No branch is stacked on an unmerged
branch; a dependent unit waits for its dependency to merge.

**Visibility (decided).** The repo is public from the first commit (on GitHub's free
plan, branch protection and unlimited Actions minutes need a public repo).

**`main` protection.** PR required, CI required, linear history.

**CI (GitHub Actions).**
- `ci.yml` on every PR and push to `main`: ruff (lint + format check), pytest on CPU
  (unit tests, plus integration tests that use a tiny randomly-initialized Qwen3-shaped
  model so no weights are downloaded), Python 3.12.
- `parity.yml`, nightly and manual: downloads Qwen3-0.6B (cached) and runs the HF
  logit-parity and golden-output regression tests on CPU.
- `gpu.yml`, manual (`workflow_dispatch`): runs the CUDA test suite on Modal via a
  Modal token stored as a GitHub secret. Optional; added in v0.1 if Sourav provides the
  secret, otherwise GPU logs are attached to PRs by hand.

**Releases.** Tag `v0.1.0`, `v0.2.0`, `v0.3.0` at each milestone, with a GitHub release
note that links the benchmark JSON and `docs/RESULTS.md`.

## 7. Milestone v0.1 — the spec, correct and tested

PRs land in this order (the build order from `SPEC.md`). Each row is one issue/PR.

| # | Unit | Files (from SPEC Part A) | Fixes / additions beyond the reference | Tests |
|---|---|---|---|---|
| 0 | Bootstrap | README (skeleton), LICENSE, pyproject, requirements, .gitignore, .env.example, SPEC/FACTS/STYLE, this design doc, `.github/` (CI, PR + issue templates), Makefile | Attribution per §4; refreshed pins; uv + Python 3.12 | CI runs on an empty test suite |
| 1 | Config + utils | `config.py`, `utils/logging.py`, `utils/timing.py`, `scripts/env_report.py` | Device auto-select `cuda` → `mps` → `cpu`; dtype per device (BF16 on CUDA/MPS where supported, else FP32); per-step log at debug level, not info | config validation tests |
| 2 | Tokenizer + streaming | `tokenizer.py` | Detokenizer `flush()` called on finish so held-back text is never lost | `test_streaming.py` |
| 3 | KV allocator + block table | `kv/block_allocator.py`, `kv/block_table.py` | — | `test_block_allocator.py` |
| 4 | KV pool + reference paged attention | `kv/cache.py`, `attention/paged_attention.py` | **GQA bug**: `num_kv_heads = key.shape[2]` must be `shape[1]` | `test_paged_attention.py` (prefill, decode, mixed batch, GQA group > 1) |
| 5 | Loader + layers + Qwen3 | `model/loader.py`, `model/layers.py`, `model/qwen3.py`, `model/__init__.py`, `scripts/download_model.py` | MPS-safe ops | `test_parity.py` (HF first-token logits, FP32) |
| 6 | Gemma 3 1B | `model/gemma3.py` | Real sliding-window mask for local layers (reference uses full attention, wrong past 512 tokens); read `layer_types` when present | parity test parametrized over both models; long-prompt (> 512) parity |
| 7 | Scheduler | `scheduler/*.py` | Reject at admission any request whose prompt + `max_tokens` exceeds `max_model_len` or the whole KV pool (today it can hang forever); drop the unimplemented `swap` mode or mark it `NotImplementedError` | `test_scheduler.py` + oversize-request and fairness cases |
| 8 | Sampler | `engine/sampler.py` | Per-request `seed` honored; engine seed 0 no longer ignored | `test_sampler.py` |
| 9 | Engine | `engine/model_runner.py`, `engine/sequence.py`, `engine/llm_engine.py`, `nanoserve/__init__.py` | Stop strings: hold back text that could be the start of a stop string; fix delta truncation when a match spans earlier deltas. **EOS set**: stop on every id in `generation_config.json` / `config.json` `eos_token_id` (a list for both models: Gemma `[1, 106]` includes `<end_of_turn>`), not only the tokenizer's single EOS — today chat replies never stop at end-of-turn | golden-output regression test (greedy, fixed prompts, token ids checked in) on CPU and MPS |
| 10 | Server | `server/api.py`, `server/protocol.py` | Engine loop off the asyncio event loop (background thread), so the HTTP layer stays responsive; client disconnect aborts the request and frees its blocks; aborted streams terminate; `lifespan` instead of `on_event`; list prompts handled (one choice per prompt); `stream_options.include_usage` returns exact token counts | `test_server.py` (httpx ASGI client: stream, non-stream, chat, disconnect, abort) |
| 11 | Examples + smoke | `examples/*.py`, `scripts/smoke.sh` | Smoke runs on MPS and CUDA | smoke script in CI on CPU with the tiny model |
| 12 | Benchmark harness | `bench/*` | Real ShareGPT sampling (download + seeded sample; the reference's 16 hand-written prompts are not ShareGPT); token counts from `usage`, not from SSE chunk count; env stamp taken on the **server** machine (via `/health`), not the client; the headline computed as the spec says ("throughput at equal p95 TTFT"), not just peak throughput; `/health` reports KV utilisation | metrics unit tests; report generator test with fixture JSON |
| 13 | Modal benchmark runner | `bench/modal_app.py` (new) | One script that starts nanoserve, runs the sweep, stops it, starts vLLM, runs the same sweep, returns both JSONs | dry run on a small sweep |
| 14 | Container | `Dockerfile`, `docker-compose.yml` | Pinned vLLM image tag, not `latest` | image builds in CI |
| 15 | Triton decode kernel | `attention/triton_paged.py` | Rewrite: vectorized over block tokens (not a per-token scalar loop); GQA bug fixed | parity vs reference on Kaggle T4 (FP16) |
| 16 | Docs | `docs/ARCHITECTURE.md`, `gen_figures.py`, `docs/figures/` | The reference `ARCHITECTURE.md` shows raw `[[fig: …]]` and `[[sn: …]]` text on GitHub: `gen_figures.py` only writes PNGs and never links them, and nothing handles `[[sn:]]`. Fix: keep each scene as an HTML comment with the rendered image embedded below it; turn sidenotes into blockquote notes. Figures rendered with Gemini if `GEMINI_API_KEY` is available, otherwise drawn as Excalidraw/SVG by hand under the same STYLE.md color grammar | figures render; every `[[fig:]]` has an embedded image; links check |
| 17 | Baseline results | `docs/RESULTS.md`, README results section | The reference `RESULTS.md` is a hand-written stub that `report.py` would not produce, and its headline ("at equal p95 TTFT") disagrees with what `report.py` computes (peak throughput). Replace with a generated file only. Run the Modal A100 benchmark; regenerate from JSON | report output is byte-identical when re-run on the same JSON |
| 18 | Website | `website/` | Rebrand per §4 | renders; links check |

Tag `v0.1.0` after #17.

**The vLLM baseline (Claude's call).** The headline compares against stock vLLM, with
only `max_model_len` and the GPU memory share matched to nanoserve; every other vLLM
setting is its default (CUDA graphs and prefix caching on). A second, clearly labelled
row may report vLLM with matched scheduler settings. One vLLM version is frozen from
v0.1 through v0.2 so the X% → Y% curve has a fixed denominator; vLLM is re-run once per
milestone, not in every perf PR.

**The headline metric (Claude's call).** "Throughput at equal p95 TTFT": for each engine,
the highest output throughput among sweep points whose p95 TTFT is at or below the TTFT
SLO; X = nanoserve's value / vLLM's value. Peak throughput is reported beside it.

## 8. Milestone v0.2 — fast

Each item is one issue and one PR. Development and profiling happen on Kaggle T4; the
PR carries the T4 before/after as evidence, and the recorded A100 numbers come from the
consolidated Modal run (§3). Order is a proposal; the builder may reorder once profiling
shows where time goes.

**Correctness gate for CUDA perf PRs (Claude's call).** On the GPU, the new path's
logits must match the reference attention path within a stated tolerance on a fixed
prompt set, in the same dtype. Exact golden token ids are enforced on CPU and MPS only,
because swapping kernels legitimately changes BF16 greedy tokens after some point.

1. **Profile first.** A profiling script (torch profiler + per-step timers) that shows
   CPU overhead versus GPU time per step. Committed with its findings as an issue.
2. **Tensorized batch preparation.** Block tables and slot mappings kept as persistent
   GPU tensors updated incrementally, replacing per-token Python lists rebuilt each step.
3. **Fast attention backends.** FlashAttention varlen for prefill and a paged decode
   kernel (FlashInfer, or FlashAttention's paged KV API) behind `attention_backend`.
   The reference and Triton paths stay as the parity oracle.
4. **CUDA graphs for decode**, captured for a set of batch sizes.
5. **Fused / compiled small ops** (RMSNorm, RoPE, SwiGLU, QKV projection fusion) via
   `torch.compile` or Triton.
6. **Engine in its own process** (the API server and the engine core talk over a queue
   or ZMQ), so tokenization and HTTP never compete with the step loop.
7. **Prefix caching**: hash full KV blocks and reuse them across requests with a shared
   prefix; benchmark on a shared-prefix workload as well as ShareGPT.

Tag `v0.2.0` with the before/after chart (one line per optimization).

## 9. Milestone v0.3 — production hardening

Prometheus `/metrics` (queue depth, running sequences, KV utilisation, TTFT and ITL
histograms, preemptions); readiness versus liveness endpoints; a bounded waiting queue
that returns 503 under overload; per-request timeout; graceful shutdown that drains
in-flight requests; structured JSON logs with request ids; config via CLI flags and
environment; container `HEALTHCHECK`; a load-test soak run with no leaked KV blocks.

## 10. Testing strategy

- **Unit** (CPU, CI, every PR): allocator, block table, paged attention, scheduler,
  sampler, detokenizer, metrics, report.
- **Integration** (CPU in CI with a tiny random-weight model; MPS locally with the real
  model): engine end to end, server over the ASGI client, smoke script.
- **Regression**: golden greedy outputs (token ids) for fixed prompts, checked into
  `tests/golden/`, regenerated only on purpose in a PR that explains why. Every `perf`
  PR must keep them passing (on the same device and dtype they were recorded with).
- **Parity**: first-token logits versus HF transformers, both models, FP32.
- **GPU**: the CUDA-only paths (Triton, CUDA graphs, FlashAttention/FlashInfer) on
  Kaggle T4 or Modal, with the log attached to the PR.
- **Benchmark**: Modal A100-40GB, ShareGPT sample plus fixed-length sweeps, both
  engines in the same image, environment stamp in every JSON.

## 11. Left to the builder

- Exact dependency versions, the vLLM version used as reference (recorded in every
  benchmark JSON).
- Tiny-model shape for CI, golden prompt set, tolerance values.
- Choice between FlashInfer and FlashAttention's paged API for v0.2 item 3, after
  profiling.
- Request-rate sweep values and SLO thresholds (defaults from the reference tree:
  TTFT 2000 ms, ITL 200 ms) unless profiling suggests better ones; stated in RESULTS.
- Internal refactors inside a unit, as long as the SPEC Part A file tree holds.

## 12. Addendum (2026-12-04, after approval): README, media, and compute policy

Requested by Sourav after the design was approved. It adds to, and does not change, §1–§11.

**Compute policy.** Use the free resources first and explicitly:
- **Apple M6 GPU (MPS)** for every model-level test and run that does not need CUDA:
  parity, golden regression, engine and server integration, the smoke test, and a
  nanoserve-only benchmark row labelled "Apple M6 (MPS)". Tests that need it are marked
  `@pytest.mark.mps` and select `device="mps"` explicitly; they never silently fall
  back to CPU.
- **Kaggle T4** for every CUDA-only check (Triton, CUDA graphs, fast attention backends,
  the CUDA test suite) and all v0.2 profiling and iteration. Driven through the Kaggle
  API (a notebook that clones the PR branch and runs `pytest -m cuda`), with the log
  attached to the PR.
- **Modal** only to record the reported A100 numbers (§3), using the Modal profile
  `sanitdhar` (`MODAL_PROFILE=sanitdhar`; superseded on 2026-12-30 by `localforindia-10`
  (Sourav)), under the spend rules in §6.

**README.** The README is the project's front page and is kept current:
- *Look.* A modern, dark/light-aware layout: an animated SVG hero banner (tokens
  flowing through the step loop), badges, a tech-stack row with real logos
  (shields.io / simple-icons: Python, PyTorch, CUDA, Triton, FastAPI, Hugging Face,
  vLLM, Docker, GitHub Actions, Modal, Kaggle, Apple Silicon), Mermaid diagrams for the
  step loop and the request lifecycle, collapsible `<details>` sections, and animated
  SVG/GIF infographics (paged KV cache, continuous batching). GitHub strips custom CSS
  and JavaScript, so every animation is an animated SVG, GIF, or WebP image.
- *Video.* Terminal demos are recorded reproducibly with VHS (`.tape` scripts committed
  under `docs/media/tapes/`) and rendered to GIF for inline playback. Concept explainers
  (paged KV cache, continuous batching, the step loop) are animated with Manim
  (`docs/media/scenes/`) and rendered to GIF inline plus MP4 attached to the GitHub
  release. MP4 does not play inline from a repo path on GitHub, so the README embeds the
  GIF and links the MP4.
- *Replication.* A detailed, copy-pasteable "Reproduce it yourself" section for each
  platform (Mac MPS, Linux CUDA, Kaggle, Modal), from clone to the regenerated results
  table.
- *Numbers.* Benchmark tables and charts are generated from measured JSON by
  `scripts/readme_sync.py`; the honesty rule (`FACTS.md` §0) applies to the README, the
  animations, and the videos. No animation shows a number the harness did not measure.
- *Kept current.* Sections between `<!-- BEGIN:x -->` / `<!-- END:x -->` markers
  (progress, results, tech stack) are generated from `docs/progress.yml` and
  `bench/results/*.json`. Every PR updates `docs/progress.yml`; CI fails when the README
  is out of sync with its sources (`python scripts/readme_sync.py --check`).

**Sessions.** The work is split into sessions, each completing one major feature, so
every session starts with a clean context. The roadmap
(`docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md`) lists them; each session
writes its own detailed plan at its start and leaves `docs/HANDOFF.md` current at its end.

## 13. Addendum (2026-12-04): companion website, slide deck, and book

Requested by Sourav after approval; it replaces the earlier non-goal that excluded
`SPEC.md` Parts C and D. A fourth milestone, `v1.0-companion`, builds all three companion
surfaces after v0.3, so they use final measured numbers:

- **Website** (`SPEC.md` Part B): the single-file companion page in `website/`, following
  the Part B content spine, rebranded per §4, with results rendered from the measured
  JSON. Deployed to GitHub Pages at the repo's Pages root (no extra account needed); the
  reference `vercel.json` stays as an alternative.
- **Slide deck** (Part C): a Slidev deck in `slides/` following the §0–§9 arc, reusing
  the figures from `docs/figures/` and the Manim media, deployed under `/slides/` on
  GitHub Pages, with PDF and PPTX exports attached to the release.
- **Book** (Part D): the 25 chapters in seven parts, written in the STYLE.md voice,
  built with mdBook (or MkDocs Material, the builder's call) in `book/` and deployed
  under `/book/`. Vizuara's "book-forge" two-surface reader is not available, so the
  look is approximated with a dark code shell and warm-white article pages.
- The honesty rule applies to all three surfaces. Website `website/` work moves out of
  v0.1 (design §7 #18) into this milestone.
