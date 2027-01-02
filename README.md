<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero-light.svg" alt="nanoserve: a token loops through the five steps of the engine loop (schedule, build batch, forward, sample, stream and free)" width="100%">
</picture>

<h1 align="center">nanoserve</h1>

<p align="center">A small LLM inference engine with a paged KV cache, continuous batching, and token streaming.</p>

<p align="center">
  <a href="https://github.com/sourav-dhar/nanoserve/actions/workflows/ci.yml"><img src="https://github.com/sourav-dhar/nanoserve/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
</p>

Started from the Vizuara AI Labs inference capstone spec.

This project is built with AI assistance. Claude writes much of the code and reviews every pull
request; the independent review is posted on each PR as a comment titled "Automated review
(Claude Opus)". A human approves every merge.

**Status.** Sessions S01 to S11 are done. The repository holds the engine (the block allocator,
the paged KV cache, the Qwen3 and Gemma 3 models, the scheduler, the sampler and the step loop),
an OpenAI-compatible streaming server, a benchmark harness, a Triton paged-decode kernel for CUDA,
a runner that executes the CUDA tests on a free Kaggle T4, a container image, and a Modal runner
that benchmarks nanoserve and vLLM 0.36.0 on one A100-40GB. The first A100 baseline is measured
(Qwen3-0.6B, bfloat16, nanoserve on its Triton backend). On the ShareGPT workload, the headline,
nanoserve reached 9.0% of vLLM's output throughput under the same p95 TTFT limit (both at or
below 2000 ms). On the fixed-length workload (213 prompt tokens, 219 output tokens) it reached
6.7%. Both percentages are upper bounds for this sweep: vLLM's p95 TTFT stayed under the limit at
every rate swept, so its figure is the highest rate swept (inf req/s, a burst of 100 requests that
took 3.26 s and 1.61 s), not its throughput at the limit. The settings, every sweep and the plot
are in [docs/RESULTS.md](docs/RESULTS.md). The sections below describe the goal
and the plan, and they fill in as the sessions land.

## Why this exists

Single-stream decoding is memory-bandwidth bound: every generated token reads all of the model
weights out of GPU memory once. For Qwen3-0.6B in BF16 the weights are about
`0.6e9 params x 2 bytes ≈ 1.2 GB`. On an A100 (1,555 GB/s) the weight-read floor is
`1.2 GB / 1,555 GB/s ≈ 0.77 ms` per token, which caps one stream at roughly 1.3k tokens per
second before counting KV reads, kernel launches, or sampling. On an H100 (3.35 TB/s) the same
floor is about 0.36 ms, a ceiling near 2.8k tokens per second.

These two figures are arithmetic from pinned datasheet specs, not a measurement (see
[FACTS.md](FACTS.md) section 4). They show why one stream leaves the GPU's compute mostly idle,
and why the way to use the hardware is to batch many sequences so that one read of the weights
serves many tokens. A paged KV cache and continuous batching are what make that batching
practical, and building them is the purpose of this project.

## Stack

<!-- BEGIN:stack -->
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white&style=for-the-badge)
![Triton](https://img.shields.io/badge/Triton-5C5C5C?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white&style=for-the-badge)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black&style=for-the-badge)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white&style=for-the-badge)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white&style=for-the-badge)
![Modal](https://img.shields.io/badge/Modal-7FEE64?logo=modal&logoColor=black&style=for-the-badge)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white&style=for-the-badge)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-555555?logo=apple&logoColor=white&style=for-the-badge)
<!-- END:stack -->

## The step loop

Each engine step takes the requests that are ready, runs one forward pass over all of them, and
streams what came out. Finished requests free their KV blocks, and the next step may admit new
ones.

```mermaid
flowchart LR
    A[schedule] --> B[build batch]
    B --> C[forward]
    C --> D[sample]
    D --> E[stream / free]
    E -. next step .-> A
```

## Progress

<!-- BEGIN:progress -->
**v0.1-baseline**

| Session | Goal | Status | PRs |
|---|---|---|---|
| S01 | Bootstrap repo, CI, SDLC, README framework | ✅ done | [#34](https://github.com/sourav-dhar/nanoserve/pull/34), [#35](https://github.com/sourav-dhar/nanoserve/pull/35) |
| S02 | Config, utils, env report, tokenizer, streaming | ✅ done | [#36](https://github.com/sourav-dhar/nanoserve/pull/36), [#37](https://github.com/sourav-dhar/nanoserve/pull/37), [#38](https://github.com/sourav-dhar/nanoserve/pull/38) |
| S03 | Paged KV cache and reference attention | ✅ done | [#39](https://github.com/sourav-dhar/nanoserve/pull/39), [#40](https://github.com/sourav-dhar/nanoserve/pull/40), [#41](https://github.com/sourav-dhar/nanoserve/pull/41) |
| S04 | Loader, layers, Qwen3 forward, HF parity | ✅ done | [#42](https://github.com/sourav-dhar/nanoserve/pull/42), [#43](https://github.com/sourav-dhar/nanoserve/pull/43) |
| S05 | Gemma 3 1B with real sliding window | ✅ done | [#44](https://github.com/sourav-dhar/nanoserve/pull/44), [#45](https://github.com/sourav-dhar/nanoserve/pull/45) |
| S06 | Scheduler and sampler | ✅ done | [#46](https://github.com/sourav-dhar/nanoserve/pull/46), [#47](https://github.com/sourav-dhar/nanoserve/pull/47), [#48](https://github.com/sourav-dhar/nanoserve/pull/48) |
| S07 | Engine step loop and golden regression | ✅ done | [#49](https://github.com/sourav-dhar/nanoserve/pull/49), [#50](https://github.com/sourav-dhar/nanoserve/pull/50) |
| S08 | OpenAI-compatible server, examples, smoke test, first demo | ✅ done | [#51](https://github.com/sourav-dhar/nanoserve/pull/51), [#52](https://github.com/sourav-dhar/nanoserve/pull/52), [#53](https://github.com/sourav-dhar/nanoserve/pull/53), [#55](https://github.com/sourav-dhar/nanoserve/pull/55) |
| S09 | Benchmark harness and Mac MPS benchmark row | ✅ done | [#56](https://github.com/sourav-dhar/nanoserve/pull/56), [#57](https://github.com/sourav-dhar/nanoserve/pull/57) |
| S10 | CUDA path, Triton decode kernel, Kaggle runner | ✅ done | [#59](https://github.com/sourav-dhar/nanoserve/pull/59), [#60](https://github.com/sourav-dhar/nanoserve/pull/60) |
| S11 | Container, Modal runner, A100 baseline | ✅ done | [#61](https://github.com/sourav-dhar/nanoserve/pull/61), [#62](https://github.com/sourav-dhar/nanoserve/pull/62), [#63](https://github.com/sourav-dhar/nanoserve/pull/63), [#65](https://github.com/sourav-dhar/nanoserve/pull/65), [#66](https://github.com/sourav-dhar/nanoserve/pull/66), [#67](https://github.com/sourav-dhar/nanoserve/pull/67) |
| S12 | Docs, figures, explainer media, tag v0.1.0 | ⏳ todo | — |

**v0.2-fast**

| Session | Goal | Status | PRs |
|---|---|---|---|
| S13 | Profile, then tensorized batch prep | ⏳ todo | — |
| S14 | Fast attention backends | ⏳ todo | — |
| S15 | CUDA graphs for decode | ⏳ todo | — |
| S16 | Fused and compiled small ops | ⏳ todo | — |
| S17 | Engine core in its own process | ⏳ todo | — |
| S18 | Prefix caching | ⏳ todo | — |
| S19 | Consolidated A100 run, tag v0.2.0 | ⏳ todo | — |

**v0.3-production**

| Session | Goal | Status | PRs |
|---|---|---|---|
| S20 | Ops surface (metrics, health, limits, drain, logs) | ⏳ todo | — |
| S21 | Soak test and release, tag v0.3.0 | ⏳ todo | — |

**v1.0-companion**

| Session | Goal | Status | PRs |
|---|---|---|---|
| S22 | Companion website and GitHub Pages | ⏳ todo | — |
| S23 | Slide deck | ⏳ todo | — |
| S24 | Book Parts I-II (ch. 1-6) | ⏳ todo | — |
| S25 | Book Parts III-IV (ch. 7-14) | ⏳ todo | — |
| S26 | Book Parts V-VI (ch. 15-22) | ⏳ todo | — |
| S27 | Book Part VII (ch. 23-25), final polish, tag v1.0.0 | ⏳ todo | — |
<!-- END:progress -->

## Results

Each row comes from a committed run of the harness on its stated hardware: the Apple M6 row of
session S09, and the four A100-40GB files of session S11 (nanoserve and vLLM 0.36.0, Qwen3-0.6B,
the ShareGPT workload and a fixed-length workload, 100 requests per point). The headline
comparison is throughput under the same p95 TTFT limit against vLLM on the same GPU and model. The Mac row is
on other hardware and is part of no comparison. The sentences and the table below are generated
from `bench/results/*.json`; [docs/RESULTS.md](docs/RESULTS.md) adds the settings of both engines,
every sweep and the failures.

![A terminal runs bench.report on the committed A100 result files and prints the Headline section of docs/RESULTS.md: on the ShareGPT workload nanoserve reached 9.0% of vLLM's output throughput under the same p95 TTFT limit, and on the fixed-length workload 6.7%, each with a note that the ratio is an upper bound for this sweep, and a table of the at-SLO and peak output throughput of each engine](docs/media/results.gif)

![Output throughput against p95 TTFT on logarithmic axes, one panel for the ShareGPT workload and one for the fixed-length workload. Each curve is one engine on one machine, with a marker for each swept request rate: nanoserve and vLLM 0.36.0 on the A100-40GB, and on the ShareGPT panel nanoserve on the Apple M6. A dashed vertical line marks the 2000 ms SLO and a cross marks a point with failed requests](docs/figures/results.svg)

The vLLM figures in the table are at the highest rate swept (inf req/s, all requests at once),
because its p95 TTFT stayed within the SLO at every rate. That point is a burst of 100 requests
that took 3.26 s on the ShareGPT workload and 1.61 s on the fixed-length one, with a p95 TTFT of
382.8 ms and 294.2 ms, so the sweep never reached the limit for vLLM. Its throughput at the limit
was not measured, and the percentages above are upper bounds for this sweep. The nanoserve figures
are at 16 req/s on both workloads, the highest rate whose p95 TTFT was within the SLO; at inf req/s
it was not.

<!-- BEGIN:results -->
On the ShareGPT workload (the headline), nanoserve reached 9.0% of vLLM's output throughput under the same p95 TTFT limit (both at or below 2000 ms) on NVIDIA A100-SXM4-40GB / Qwen/Qwen3-0.6B.

vLLM's best point within the 2000 ms limit is the highest rate swept, inf req/s (p95 TTFT 382.8 ms, 100 requests in 3.26 s), so the sweep never reached the limit. The throughput vLLM sustains at the limit was not measured, and the ratio is an upper bound for this sweep.

On the fixed-length workload (213 prompt tokens, 219 output tokens), nanoserve reached 6.7% of vLLM's output throughput under the same p95 TTFT limit (both at or below 2000 ms) on NVIDIA A100-SXM4-40GB / Qwen/Qwen3-0.6B.

vLLM's best point within the 2000 ms limit is the highest rate swept, inf req/s (p95 TTFT 294.2 ms, 100 requests in 1.61 s), so the sweep never reached the limit. The throughput vLLM sustains at the limit was not measured, and the ratio is an upper bound for this sweep.

| Engine | Hardware | Model | Workload | Throughput at p95 TTFT ≤ SLO (tok/s) | at rate (req/s) | p95 TTFT (ms) | Peak (tok/s) | KV blocks | Source |
|---|---|---|---|---|---|---|---|---|---|
| nanoserve | Apple M6 (MPS) | Qwen/Qwen3-0.6B | sharegpt, 100 requests per point | 35.2 | at 0.2 req/s; inf req/s had failed requests | 253.7 | 35.2 | 1053 | [nanoserve__apple-m6-mps__qwen-qwen3-0-6b__sharegpt.json](bench/results/nanoserve__apple-m6-mps__qwen-qwen3-0-6b__sharegpt.json) |
| nanoserve | NVIDIA A100-SXM4-40GB | Qwen/Qwen3-0.6B | fixed_len, 100 requests per point | 918.0 | at 16 req/s; inf req/s exceeded p95 TTFT ≤ 2000 ms | 1697.4 | 1244.3 | 19739 | [nanoserve__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__fixed-len.json](bench/results/nanoserve__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__fixed-len.json) |
| nanoserve | NVIDIA A100-SXM4-40GB | Qwen/Qwen3-0.6B | sharegpt, 100 requests per point | 539.0 | at 16 req/s; inf req/s exceeded p95 TTFT ≤ 2000 ms | 1659.3 | 634.6 | 19739 | [nanoserve__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__sharegpt.json](bench/results/nanoserve__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__sharegpt.json) |
| vLLM | NVIDIA A100-SXM4-40GB | Qwen/Qwen3-0.6B | fixed_len, 100 requests per point | 13605.0 | at inf req/s; highest rate swept | 294.2 | 13605.0 | — | [vllm__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__fixed-len.json](bench/results/vllm__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__fixed-len.json) |
| vLLM | NVIDIA A100-SXM4-40GB | Qwen/Qwen3-0.6B | sharegpt, 100 requests per point | 5982.1 | at inf req/s; highest rate swept | 382.8 | 5982.1 | — | [vllm__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__sharegpt.json](bench/results/vllm__nvidia-a100-sxm4-40gb__qwen-qwen3-0-6b__sharegpt.json) |

<details>
<summary>nanoserve, Apple M6 (MPS), Qwen/Qwen3-0.6B, ShareGPT: sweep</summary>

Run: seed 0, warmup 4, 100 requests per point, rates 0.05, 0.1, 0.2, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: device mps; chip Apple M6; torch 2.15.0; nanoserve commit 642c9c4ecafd; dtype torch.bfloat16; num_kv_blocks 1053; kv_budget_bytes 2147483648.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 100 / 100 | 8.8 | 194.7 | 1366.5 | 35.3 | 137.0 | 0.041 | 11.3 | 100.0 | 0 | 0 |
| 0.1 | 100 / 100 | 19.6 | 106.7 | 471.6 | 28.5 | 50.9 | 0.083 | 10.7 | 100.0 | 0 | 0 |
| 0.2 | 100 / 100 | 35.2 | 81.4 | 253.7 | 32.7 | 57.8 | 0.165 | 12.3 | 100.0 | 0 | 0 |
| inf | 43 / 100 | 3.0 | 9934.5 | 64857.1 | 5106.6 | 5596.6 | 0.000 | 100.0 | 98.8 | 4 | 883 |

Failures: inf req/s: timeout ×57

</details>

<details>
<summary>nanoserve, NVIDIA A100-SXM4-40GB, Qwen/Qwen3-0.6B, Fixed length: sweep</summary>

Run: seed 0, warmup 4, 100 requests per point, rates 1, 4, 16, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: device cuda; GPU NVIDIA A100-SXM4-40GB; torch 2.15.0+cu132; nanoserve commit fc963630c745; dtype torch.bfloat16; num_kv_blocks 19739; kv_budget_bytes 40246050816.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 / 100 | 175.3 | 104.9 | 164.7 | 29.2 | 32.6 | 0.800 | 1.2 | 100.0 | 0 | 0 |
| 4 | 100 / 100 | 490.5 | 800.5 | 1693.2 | 131.3 | 156.5 | 2.217 | 9.9 | 98.8 | 0 | 0 |
| 16 | 100 / 100 | 918.0 | 830.2 | 1697.4 | 87.6 | 101.8 | 4.192 | 13.1 | 99.0 | 0 | 0 |
| inf | 100 / 100 | 1244.3 | 1498.6 | 2539.2 | 73.5 | 77.3 | 4.261 | 13.7 | 99.7 | 0 | 0 |

</details>

<details>
<summary>nanoserve, NVIDIA A100-SXM4-40GB, Qwen/Qwen3-0.6B, ShareGPT: sweep</summary>

Run: seed 0, warmup 4, 100 requests per point, rates 1, 2, 4, 8, 16, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: device cuda; GPU NVIDIA A100-SXM4-40GB; torch 2.15.0+cu132; nanoserve commit fc963630c745; dtype torch.bfloat16; num_kv_blocks 19739; kv_budget_bytes 40246050816.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 / 100 | 158.7 | 108.7 | 144.5 | 30.4 | 34.7 | 0.760 | 1.3 | 100.0 | 0 | 0 |
| 2 | 100 / 100 | 306.8 | 239.5 | 372.3 | 46.1 | 64.6 | 1.304 | 3.8 | 100.0 | 0 | 0 |
| 4 | 100 / 100 | 382.9 | 437.7 | 1057.2 | 82.1 | 407.1 | 1.512 | 5.0 | 99.3 | 0 | 0 |
| 8 | 100 / 100 | 498.0 | 755.5 | 1549.7 | 82.7 | 616.0 | 1.692 | 4.9 | 99.6 | 0 | 0 |
| 16 | 100 / 100 | 539.0 | 810.1 | 1659.3 | 71.5 | 666.8 | 1.872 | 5.9 | 99.6 | 0 | 0 |
| inf | 100 / 100 | 634.6 | 1269.7 | 2313.2 | 51.1 | 255.5 | 1.855 | 5.6 | 99.7 | 0 | 0 |

</details>

<details>
<summary>vLLM, NVIDIA A100-SXM4-40GB, Qwen/Qwen3-0.6B, Fixed length: sweep</summary>

Run: seed 0, warmup 4, 100 requests per point, rates 1, 4, 16, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: GPU NVIDIA A100-SXM4-40GB; vLLM 0.36.0; torch 2.14.0+cu130; dtype torch.bfloat16; max_model_len 40960; gpu_memory_utilization 0.9; kv_cache_tokens 312832; kv_cache_gib 33.99.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 / 100 | 183.1 | 14.9 | 17.5 | 2.5 | 2.8 | 0.836 | — | — | — | — |
| 4 | 100 / 100 | 721.1 | 16.0 | 20.2 | 2.9 | 3.0 | 3.292 | — | — | — | — |
| 16 | 100 / 100 | 2707.8 | 19.6 | 25.3 | 3.2 | 3.4 | 12.364 | — | — | — | — |
| inf | 100 / 100 | 13605.0 | 229.5 | 294.2 | 6.1 | 6.2 | 62.123 | — | — | — | — |

</details>

<details>
<summary>vLLM, NVIDIA A100-SXM4-40GB, Qwen/Qwen3-0.6B, ShareGPT: sweep</summary>

Run: seed 0, warmup 4, 100 requests per point, rates 1, 2, 4, 8, 16, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: GPU NVIDIA A100-SXM4-40GB; vLLM 0.36.0; torch 2.14.0+cu130; dtype torch.bfloat16; max_model_len 40960; gpu_memory_utilization 0.9; kv_cache_tokens 312832; kv_cache_gib 33.99.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 / 100 | 175.3 | 15.3 | 32.9 | 2.5 | 2.8 | 0.840 | — | — | — | — |
| 2 | 100 / 100 | 388.6 | 15.1 | 23.0 | 2.8 | 2.9 | 1.651 | — | — | — | — |
| 4 | 100 / 100 | 692.1 | 15.8 | 23.9 | 2.8 | 3.0 | 3.253 | — | — | — | — |
| 8 | 100 / 100 | 1356.8 | 17.2 | 24.5 | 3.0 | 3.2 | 5.988 | — | — | — | — |
| 16 | 100 / 100 | 2367.5 | 19.5 | 26.8 | 3.2 | 3.5 | 11.422 | — | — | — | — |
| inf | 100 / 100 | 5982.1 | 315.0 | 382.8 | 4.8 | 15.5 | 30.676 | — | — | — | — |

</details>
<!-- END:results -->

## Benchmark it

The harness in `bench/` drives a running nanoserve server over the OpenAI streaming API, sweeps a
list of request rates, and writes one JSON file per run to `bench/results/`. The results table
above is rendered from those files, so it holds a number only where a committed run backs it.
This section defines what the harness measures. It states no throughput or latency figure.

**Workload.** The prompts come from real conversations: the ShareGPT file
`ShareGPT_V3_unfiltered_cleaned_split.json` of the Hugging Face dataset
`anon8231489123/ShareGPT_Vicuna_unfiltered`, pinned at revision
`192ab2185289094fc556ec8ce5ce1e8e587154ca`. The download is 673 MB (672,837,942 bytes in the Hub
metadata), it lands in the Hugging Face cache, and its sha256 is checked before use. We sample it
with the filters of vLLM v0.34.0's `ShareGPTDataset`: a seeded shuffle, the first turn as the
prompt and the second turn as the reference reply, and only pairs that pass `is_valid_sequence`
(prompt and reply of at least 4 tokens, prompt at most 1024, prompt plus reply at most 2048,
counted with the served model's tokenizer). No dataset text is committed. The results JSON
records the dataset, revision, file hash, seed, filters and a hash of the sampled list, so any
machine regenerates the same prompts. Each sweep point gets its own slice of the sample, so no
prompt is sent twice in a run.

**Requests.** Each request is a streaming `POST /v1/completions` with `temperature` 0,
`ignore_eos` true, `max_tokens` set to the token count of the reference reply, and
`stream_options.include_usage`. Greedy decoding and `ignore_eos` make every request generate
exactly `max_tokens` tokens, so the work is the same on every engine. Token counts come from the
`usage` chunk and never from counting chunks; a stream without `usage`, or with a different
count, is a failed request. Arrivals are a Poisson process at each swept rate, and `inf` sends
the whole point at once. A few warmup requests run one at a time before the first point and are
not measured.

**Metrics.** Per point, over the requests that succeeded: TTFT (first text chunk minus send
time), TPOT (end-to-end time after the first token, divided by the tokens after it), the
inter-chunk gap, end-to-end latency, output throughput in tokens per second, and goodput.
FACTS.md section 5 defines goodput as a throughput; here it is counted in requests per second,
not tokens per second. The inter-chunk gap is the ITL of [FACTS.md](FACTS.md) section 5,
measured between streamed chunks and labelled so, because one chunk can hold more than one
token. Goodput counts the requests whose TTFT and TPOT are both within their limits. The harness
also polls `/health` every 0.5 s (a default) for the KV pool used (the share of KV blocks
allocated) and the KV slot utilisation (the fraction of allocated blocks holding live tokens, as
FACTS.md defines it), and reports the point's preemptions and discarded tokens (KV entries thrown
away by a preemption and rebuilt on re-admission). A point with any failed request is listed with
its failures and is excluded from the headline.

**Headline.** The headline is throughput under the same p95 TTFT limit: the highest output throughput among
the points with no failed request and a p95 TTFT of at most 2000 ms, with the peak throughput
beside it. The 2000 ms is a default (`--slo-ttft-ms`), not a measured value. We apply the
200 ms default of `--slo-tpot-ms` to each request's TPOT instead of to each inter-chunk gap
(design section 11 names ITL), because chunking differs between engines and a gap that holds back
a stop-string prefix merges chunks; TPOT does not depend on how the output is chunked.

**Stamp.** The server reports its own environment through `/health`, so the stamp describes the
machine that ran the model and not the client: the Python, platform and library versions, the
device or GPU, the git commit and whether the tree was dirty, every engine setting, and the number
of KV blocks and the memory budget they came from. The harness copies it into the results JSON. A
server that does not report it (vLLM, for one) leaves those fields `null` and the hardware label
reads "unknown".

To check the pipeline without a model, run the tiny target. It builds a tiny random checkpoint,
serves it on CPU, and sends six requests from a small fixture file in the ShareGPT shape, with no
network and no download. Its numbers describe a random model and mean nothing; the target only
shows that the harness runs end to end. The output goes to `artifacts/bench/`, which git ignores:

```bash
make bench-tiny
```

To measure the real model, run the bench target. It starts the server itself on the default
device (MPS on a Mac), with `MODEL_ID` defaulting to `./models/Qwen__Qwen3-0.6B` (fetch it as
shown under "Serve it") and `MODEL_LABEL` to `Qwen/Qwen3-0.6B`. `BENCH_ARGS` passes the rest to
`bench.run_ours`; `--num-requests` (requests per point) and `--rates` are required. The first run
downloads the ShareGPT file:

```bash
make bench BENCH_ARGS="--num-requests 100 --rates 0.05,0.1,0.2,inf"
```

That is the command behind the Apple M6 row. Pick rates around your machine's capacity: on the M6,
1 req/s already saturated the engine in a pilot run.

The other options, such as `--seed`, `--warmup`, `--slo-ttft-ms`, `--slo-tpot-ms`,
`--request-timeout` (600 s by default) and `--overwrite`, are listed by
`uv run python -m bench.run_ours --help`. The server's log goes to `artifacts/bench/server.log`.
Each request holds one connection open, so the open-file limit must exceed the number of
requests per point by at least 72 (8 for the poller and a margin of 64). The check reads the
process's soft limit. On the Apple M6 Mac used here shells report 1048576, while launchd's default
soft limit (`launchctl limit maxfiles`) is 256, so a process started outside a shell can get 256;
run `ulimit -n` to see yours. The harness stops before the point and prints the value to use when
the limit is too low, for example:

```bash
ulimit -n 4096    # in the same shell, before make bench
```

The results file lands in `bench/results/`, named from the engine, the hardware, the model label
and the workload. Run `make readme` to render the committed files into the results table above,
and `make readme-check` to confirm the README matches them.

## Serve it

nanoserve speaks the OpenAI wire format on `/v1/completions` and `/v1/chat/completions`, so one
client drives nanoserve and vLLM alike. The commands below were run on an Apple-silicon Mac (MPS)
with the real Qwen3-0.6B, fetched once with
`uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B` into `./models/Qwen__Qwen3-0.6B`.
The responses shown are trimmed to their shape. This section states no throughput or latency
figure: none was measured here.

![nanoserve streaming a chat reply from Qwen3-0.6B on Apple MPS](docs/media/stream.gif)

The recording is real: Qwen3-0.6B on the Apple M6 chip's GPU (MPS), served by nanoserve and read
by `examples/stream_client.py`, produced by `make demo` (`docs/media/tapes/stream.tape`). It shows
no performance figure.

Start the server. `MODEL_ID` is read by `EngineConfig.from_env` (the other `NANOSERVE_*`
variables work as well), `HOST` defaults to `127.0.0.1` and `PORT` to `8000`:

```bash
MODEL_ID=./models/Qwen__Qwen3-0.6B uv run python -m nanoserve.server.api
curl -s localhost:8000/health        # {"status":"ok","model":"./models/Qwen__Qwen3-0.6B"}
curl -s localhost:8000/v1/models     # one entry, whose id is the MODEL_ID string
```

To listen on all interfaces instead of only this machine, set `HOST=0.0.0.0` (or pass
`--host 0.0.0.0` to `examples/serve.py`). The server has no authentication, so do not expose it
to an untrusted network.

The served model's name is the `MODEL_ID` string, so a request that sets `model` must send exactly
that string, or leave `model` out. Any other `model` is HTTP 404 with code `model_not_found`.

Completion (`temperature: 0` is greedy):

```bash
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
# {"id":"cmpl-...","object":"text_completion","model":"./models/Qwen__Qwen3-0.6B",
#  "choices":[{"index":0,"text":" Paris. The capital of France is also ...","finish_reason":"length"}],
#  "usage":{"prompt_tokens":5,"completion_tokens":16,"total_tokens":21}}
```

Chat. Qwen3 thinks by default (the reply can start with `<think>`), because the server passes
the chat template's own defaults. Send `chat_template_kwargs` (the vLLM field name) to turn that
off:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in five words."}],
       "max_tokens": 32, "temperature": 0,
       "chat_template_kwargs": {"enable_thinking": false}}'
# {"id":"chatcmpl-...","object":"chat.completion",
#  "choices":[{"index":0,"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}],
#  "usage":{"prompt_tokens":18,"completion_tokens":3,"total_tokens":21}}
```

Without `chat_template_kwargs` the same request returned a `content` that began with
`<think>\nOkay, the user wants me to say hello ...`.

Streaming sends server-sent events, one `data:` line per chunk and a final `data: [DONE]`. With
`stream_options.include_usage` every chunk carries `"usage": null` and one extra chunk, with
`"choices": []` and the counts, comes after the last choice chunk and before `[DONE]`:

```bash
curl -sN localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 6, "temperature": 0,
       "stream": true, "stream_options": {"include_usage": true}}'
# data: {"usage":null,"id":"cmpl-...","choices":[{"index":0,"text":" Paris","finish_reason":null}],...}
# ... (one chunk per piece of text; the last one has "finish_reason":"length")
# data: {"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11},"id":"cmpl-...","choices":[],...}
# data: [DONE]
```

A chat stream sends `{"role": "assistant"}` in the first chunk it emits for a choice index,
merged with that chunk's content if it has any; that first chunk can be a finish chunk without
content (an immediate end-of-sequence), and the role never comes later. A client that disconnects
aborts its request: the engine frees the sequence and its KV blocks. The engine loop runs on its
own thread, so the event loop only parses requests and writes responses while the model steps.

Every client error is HTTP 400 with the OpenAI error body (FastAPI's default 422 is replaced):

```bash
curl -s -w '\nHTTP %{http_code}\n' localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "hi", "max_tokens": 100000}'
# {"error":{"message":"request '...' is too large: prompt (1) + max_tokens (100000) = 100001
#   exceeds max_model_len (40960)","type":"invalid_request_error","param":null,"code":null}}
# HTTP 400
```

What the server does by default:

- `temperature` 1.0, `top_p` 1.0, `max_tokens` 128 (`max_completion_tokens` wins on chat). A
  field sent as `null` means the default. `top_k` 0 disables it; a negative value other than -1
  is a 400.
- `seed` `null` shares the engine's random stream (the engine seed is 0),
  so such a request is not reproducible on a busy server. A request with a `seed` has its own
  stream: two runs of one seeded request on an otherwise idle server returned the same text here.
  The wording to keep is "given the same logits row": the same seed gives the same sampled token
  only when the model produces the same logits, and batch composition or the device can change
  those.
- `usage.completion_tokens` counts every token the engine produced, including the token that ended
  the request (the end-of-sequence or a stop token id), so the 3 above are "Hello", "!" and the
  end token. `prompt_tokens` is the number of ids the engine received.
- `prompt` is a string or a list of strings (one choice per prompt, with its `index`); prompts
  given as token ids are rejected.

Fields that would change the output if they were honoured are rejected with a 400 instead of
being ignored, unless they carry their default value (SDKs send `n: 1`, `logprobs: false`,
`tools: []` and zero penalties, and those pass): `n`, `best_of`, `logprobs`, `top_logprobs`,
`prompt_logprobs`, `echo`, `suffix`, `tools`, `tool_choice`, `functions`, `function_call`,
`frequency_penalty`, `presence_penalty`, `logit_bias`, `response_format` other than `text`,
`min_tokens`, `min_p`, `repetition_penalty` other than 1, `include_stop_str_in_output`, and any
field starting with `guided_` or `structured_` (a `null` passes), plus `structured_outputs`,
`use_beam_search`, `allowed_token_ids`, `bad_words`, `skip_special_tokens` other than `true`,
`truncate_prompt_tokens`, `logits_processors`, `reasoning_effort`, `prediction` and `modalities`;
on chat also `chat_template`, `add_generation_prompt` other than `true`, `continue_final_message`
other than `false` and `documents`. `stream_options` without `stream` is rejected too, and so is
`stream_options.continuous_usage_stats` set to `true`. Other unknown fields are ignored.

Limits: the server does not yet bound the number of prompts in a list, the size of a prompt or the
request body, so a very large request can delay other streams. Bounded queues, 503 backpressure
and body limits come in a later session.

## Reproduce it yourself

The engine, the offline `LLM` front end, the server, the benchmark harness, the container image and
the Modal runner exist now. The steps below set up the development environment and run the test
suite on a Mac, run the CUDA tests on a Linux machine with an NVIDIA GPU or on a free Kaggle T4,
build the container image, run the A100 benchmark on Modal, and regenerate the results files.
Each section says which of its commands were run and which were not.

<details>
<summary>Mac (Apple Silicon, MPS)</summary>

```bash
git clone https://github.com/sourav-dhar/nanoserve.git
cd nanoserve
uv sync --extra dev --extra bench
make test        # CPU tests
make test-mps    # tests that need the Apple GPU (MPS)
```

[uv](https://docs.astral.sh/uv/) installs Python 3.12 and the locked dependencies. `make test`
runs with the `bench` extra (matplotlib), which the plot tests need; a plain `uv run pytest`
without it fails those tests. `make test-mps` selects tests marked `mps`, the tests that need the
Apple GPU.

</details>

<details>
<summary>Kaggle (free T4, CUDA)</summary>

The Triton decode kernel and the CUDA tests need an NVIDIA GPU. `scripts/kaggle_run.py` pushes a
private Kaggle kernel that clones one branch of this repository at the commit `origin` has for it,
builds a pinned environment, runs one group of tests on a T4 and brings the log back. It needs the
Kaggle CLI on your machine (`uv tool install kaggle`; it is a tool, not a dependency of the
project) and a Kaggle account that is verified for GPU use. The sessions count against Kaggle's
weekly free GPU quota.

Put your Kaggle credentials in `.env` (copy `.env.example`; git ignores the file). Set
`KAGGLE_API_TOKEN` to an API token from your Kaggle account settings, and `KAGGLE_USERNAME` to your
Kaggle user name, which is not a secret. The `make` targets read the file with `uv run --env-file`.
The script reads both values from the environment and prints neither.

Push the branch first, because the kernel runs the commit that `origin` holds, not your working
tree. Then pick a marker:

```bash
git push -u origin my-branch
make kaggle-cuda BRANCH=my-branch           # every test marked cuda that is not a parity test
make kaggle-cuda-parity BRANCH=my-branch    # the real Qwen3 and Gemma 3 checks on the GPU
make kaggle-smoke BRANCH=my-branch          # the server smoke test on CUDA, Triton backend
make kaggle-record-golden BRANCH=my-branch  # record the greedy ids of both real models
```

`BRANCH` defaults to the branch you have checked out. The first two targets run pytest with
`-m "cuda and not parity"` and `-m "cuda and parity"`. On the Kaggle kernel a test marked `cuda`
fails when the kernel has no CUDA device, instead of being skipped as it is on your Mac. The
first marker covers every such test that is not a parity test: the Triton kernel, the sampler,
the imports and the engine tests, not only those that use the tiny checkpoints.

The script waits for the kernel, which can queue for a long time on the free tier, and gives up
after the timeout plus a margin for the queue (`--timeout-min`, 60 by default). It measures that
time on the wall clock, so it counts the time the Mac sleeps: after a wake-up it looks at the
status once more and gives up if the time has run out. It downloads the output into `artifacts/kaggle/<slug>/`, where
`<slug>` is the branch name in lowercase, with every run of other characters turned into `-`,
followed by the marker. `run.log` in that directory is the full log, and `junit.xml` holds the
values that the tests record as `measure_*` properties. The script accepts the log only if it
starts with this push's random token and the pinned commit and ends with an exit line that carries
the same token. It then exits with the code of pytest (or of the smoke).

The `cuda-parity` and `record-golden` markers also need Gemma 3 1B on the T4. Gemma is gated and
the kernel has no Hugging Face token, so the weights travel as a private Kaggle dataset of your
own, created once:

```bash
mkdir gemma-dataset
cp models/google__gemma-3-1b-it/* gemma-dataset/    # the eight files
cat > gemma-dataset/dataset-metadata.json <<'JSON'
{"title": "nanoserve-gemma-3-1b-it", "id": "YOUR_KAGGLE_USER/nanoserve-gemma-3-1b-it",
 "licenses": [{"name": "other"}]}
JSON
kaggle datasets create -p gemma-dataset             # private unless you pass --public
```

The files come from `./models/google__gemma-3-1b-it`, which `scripts/download_model.py` fills
after you accept the license on huggingface.co. The Gemma license applies to the dataset as well,
so keep it private. The kernel attaches the dataset, finds it under `/kaggle/input` and compares
every file with the sha256 list in `scripts/kaggle_run.py`. A difference stops the run with exit
code 6, and a dataset that is missing or mounted somewhere unexpected stops it with 16. The `cuda`
and `smoke` markers do not use Gemma and need no dataset.

</details>

<details>
<summary>Linux with a CUDA GPU</summary>

The Triton decode kernel and the CUDA tests need an NVIDIA GPU with a CUDA driver. The lock file
pins the CPU build of torch for Linux, so the CUDA build goes into its own environment, the same
way `scripts/kaggle_run.py` sets up the Kaggle kernel: every dependency at the lock's version except
torch, then the project, then torch 2.15.0 from the `cu132` wheel index (torch 2.15.0 exists for
Python 3.12 only on that index).

```bash
git clone https://github.com/sourav-dhar/nanoserve.git
cd nanoserve
uv venv --python 3.12 venv
uv export --frozen --extra dev --extra triton --no-hashes --no-emit-project \
  | grep -v '^torch==' > /tmp/requirements.txt
uv pip install --python venv/bin/python -r /tmp/requirements.txt
uv pip install --python venv/bin/python --no-sources --no-deps -e .
uv pip install --python venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.15.0+cu132 True`. Call `venv/bin/python` directly from here on:
`uv run` uses the project's own `.venv`, which holds the CPU build of torch. Run the CUDA tests
with `NANOSERVE_REQUIRE_CUDA=1`, which makes a test marked `cuda` fail, instead of being skipped,
when there is no CUDA device:

```bash
NANOSERVE_REQUIRE_CUDA=1 TRITON_DEFAULT_FP_FUSION=1 venv/bin/python -m pytest -m "cuda and not parity" -rs
```

The parity tests (`-m "cuda and parity"`) also need the real Qwen3 and Gemma 3 weights; see the
Kaggle section for the Gemma license. To serve on the GPU with the Triton backend, the settings
are environment variables, the same ones that the Kaggle smoke test, `docker-compose.yml` and the
Modal runner set:

```bash
NANOSERVE_DEVICE=cuda NANOSERVE_ATTENTION_BACKEND=triton TRITON_DEFAULT_FP_FUSION=1 \
  MODEL_ID=Qwen/Qwen3-0.6B venv/bin/python -m nanoserve.server.api
```

`NANOSERVE_GPU_MEMORY_UTILIZATION` (0.9 in the benchmark) sets the share of free GPU memory that
the KV cache may use. The install and test steps are the recipe that `scripts/kaggle_run.py` ran on
a T4 (S10) and that the Modal image repeats for the A100, where the preflight ran the CUDA tests
(S11). Only the `uv export` line was run again for this section.

</details>

<details>
<summary>Docker</summary>

The `Dockerfile` installs the dependencies the way the Linux section does, and it has two flavours
chosen by the build argument `TORCH_INDEX`, the wheel index that torch comes from. The target
below builds the CPU flavour and tags it `nanoserve:cpu-local`; the `docker` job of CI builds the
same image and imports `nanoserve` in it. `docker-compose.yml` starts nanoserve or vLLM, one at a
time, on a host with an NVIDIA GPU and the NVIDIA Container Toolkit:

```bash
make docker-build
docker run --rm nanoserve:cpu-local python -c "import nanoserve"
docker compose --profile nanoserve config -q     # parse and validate the compose file
make docker-config                               # the same check for both profiles
```

The first `docker compose --profile nanoserve up --build` starts nanoserve on port 8000 and
downloads the model into the named volume `nanoserve-models` (the host's `./models` directory is
not mounted). `MAX_MODEL_LEN` in the compose file, 40960, is the context length of Qwen3-0.6B only.
`docker compose --profile vllm up` starts the pinned `vllm/vllm-openai:v0.36.0` on port 8001.

What was run in S11: `docker compose config -q` for both profiles, and the CPU build with its
import check, which is the `docker` job of CI. The CUDA flavour of the image (`TORCH_INDEX=https://download.pytorch.org/whl/cu132`)
and the vLLM image were not built, pulled or run. The `--model` flag form that the compose file
passes to vLLM 0.36.0 is not verified, because that image was never started. The A100 runs used
the Modal image of the next section, not this one. The base image `python:3.12-slim` follows the
newest 3.12 patch release, so a rebuild can differ.

</details>

<details>
<summary>Modal (the A100 baseline)</summary>

`bench/modal_app.py` runs nanoserve and then vLLM 0.36.0 on one Modal A100-40GB and writes the
result files to a Modal Volume. It needs a Modal account and the CLI (`uv tool install modal`,
then `modal setup`). Modal bills by the second, so the runner keeps a spending ledger and refuses
to start a paid step that would take the total past a cap of $5. The full runbook is the docstring
at the top of `bench/modal_app.py`.

Select the profile with `MODAL_PROFILE`. The runner refuses any profile except the one named in
`EXPECTED_PROFILE` of `bench/modal_app.py`, unless the active profile is named twice: in the
environment variable `NANOSERVE_MODAL_PROFILE_OK` (checked when the file is imported) and in the
`--profile-ok` flag of the entrypoint (checked before the run starts). The two checks read different
places, so a profile other than the default needs both. It also refuses to import when `MODAL_TOKEN_ID` or `MODAL_TOKEN_SECRET`
is set. Run every command from the repository root, and give it a commit that is pushed to
`origin`, because Modal clones that commit at run time:

```bash
export MODAL_PROFILE=<active-profile> NANOSERVE_MODAL_PROFILE_OK=<active-profile>
modal profile current            # read-only
COMMIT=$(git rev-parse HEAD)

# 1. The model snapshot and the pinned ShareGPT file, on CPU. The first run builds the image.
modal run bench/modal_app.py::fetch --commit $COMMIT --approved-usd <USD> --profile-ok <active-profile>
# 2. The preflight on the A100: GPU and driver, both torch builds, the CUDA tests.
modal run bench/modal_app.py::preflight --commit $COMMIT --approved-usd <USD> --profile-ok <active-profile>
# 3. A dry run, then the reported run: both engines on the same A100.
modal run bench/modal_app.py::main --commit $COMMIT --plan dry --approved-usd <USD> --profile-ok <active-profile>
modal run bench/modal_app.py::main --commit $COMMIT --plan reported --approved-usd <USD> --profile-ok <active-profile>
```

`--approved-usd` is required. Each entrypoint estimates its own cost from the rates in
`bench/modal_helpers.py` and refuses an approval below that estimate, or a run that would take the
total spent plus reserved past $5. The ledger is `~/.nanoserve/modal-ledger.json`, outside every
checkout. Do not use `modal run --detach`, which keeps the GPU function alive after Ctrl-C.

The entrypoint prints the run label and downloads the run to `artifacts/modal/results/<label>/`;
the four result files are in its `results/` subdirectory, and the runner never writes to
`bench/results/`. After a failed run, whatever the container committed is still on the Volume:

```bash
modal volume ls nanoserve-bench-results /
modal volume get nanoserve-bench-results /<label> artifacts/modal/results/<label>
```

After every run, whether it succeeded or not, confirm that nothing is left running. Both commands
must list nothing:

```bash
modal app list
modal container list
```

To publish a run, copy its result files into `bench/results/` and regenerate the results (next
section).

What S11 ran, once each, with the outcomes kept in the ledger: `fetch` failed at its first image
build on a Dockerfile line the runner generated, which cost nothing, and succeeded after the fix;
`preflight` and the dry run succeeded. The reported run used one A100-40GB (NVIDIA A100-SXM4-40GB,
driver 620.70.10, 8 CPUs, 32 GiB), nanoserve (Triton backend, bfloat16) and then vLLM 0.36.0 on
the same GPU, 100 requests per point, ShareGPT at 1, 2, 4, 8, 16 and inf req/s and a fixed-length
workload at 1, 4, 16 and inf req/s, from a clean checkout of `main` at commit `fc96363`. It took
1,346.9 s. Modal billed $0.00, because the account's credits covered it; the runner's conservative
ledger counted $1.1508 for that run and $2.0177 for all of S11. The commands above were not run
again for this section.

</details>

<details>
<summary>Regenerate the results</summary>

`docs/RESULTS.md`, `docs/figures/results.svg` and the marked results block of this README are
generated from `bench/results/*.json` and from nothing else. Run again on the same files they keep
the same bytes. The plot needs matplotlib, which is in the `bench` extra.

```bash
make results                          # write docs/RESULTS.md and docs/figures/results.svg
make results-check                    # fail if either file no longer matches the JSON
uv run python scripts/readme_sync.py  # rewrite the generated sections of this README
```

`make readme-check` (`uv run python scripts/readme_sync.py --check`) fails when the README is
stale, and `make check` runs both checks with the linter and the tests. `make results` stops on a
result file that is a checkpoint of an unfinished run. The recording at the top of the Results
section is `docs/media/tapes/results.tape`; `vhs docs/media/tapes/results.tape` writes it again
from the committed files.

</details>

## Contributing

Each unit of work follows the same path:

1. Open or pick a GitHub issue, then branch from `main` as `feat/<issue#>-<slug>` (or `fix/`,
   `perf/`, `ci/`, `docs/`).
2. Write the tests first, then the code, for that unit only.
3. Run `make check` (lint, tests, the README check and the results check) locally, plus the tests the change
   touches (`make test-mps`). Units that need CUDA also run on Kaggle (T4) or Modal, and the log
   goes in the PR.
4. Open a pull request using the template: the linked issue, what changed, how it was tested,
   and the benchmark delta for performance changes.
5. CI must pass. A fresh reviewer then reads the diff without the author's conclusions, and the
   findings are posted as the comment "Automated review (Claude Opus)" and answered on the PR.
6. The maintainer approves, and the PR is squash-merged into `main`.

Branch protection on `main` requires a pull request, the `lint`, `test`, `readme`, and `gitleaks`
checks passing on a branch that is up to date with `main`, and a linear history (squash merges).
The full workflow is in
[the design document](docs/superpowers/specs/2026-12-04-nanoserve-design.md), section 6. Every PR
that changes progress also updates `docs/progress.yml`, and `make readme` regenerates the marked
sections of this README (`make readme-check` is the CI check).

## Citations

The mechanisms this project reimplements, and the systems it takes as references:

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*, SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180);
  [vLLM launch post](https://vllm.ai/blog/2023-06-20-vllm).
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*,
  OSDI 2022. [Paper page](https://www.usenix.org/conference/osdi22/presentation/yu).
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention),
  NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104);
  [LMSYS post](https://www.lmsys.org/blog/2024-01-17-sglang/).
- The vLLM V1 engine. [Release post](https://vllm.ai/blog/2025-01-27-v1-alpha-release).
- Served models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and
  [Gemma 3 1B](https://huggingface.co/blog/gemma3).

Published figures from these sources, with the hardware each was measured on, are listed in
[FACTS.md](FACTS.md); none of them is a result of this project.

## License

Apache-2.0. See [LICENSE](LICENSE). The license keeps the original Vizuara AI Labs copyright
notice and adds the notice of this project's author.

Part of [Dahara AI Labs](https://daharalabs.com), an independent AI research lab. Read about [this project on the lab's site](https://daharalabs.com/work/nanoserve/).
