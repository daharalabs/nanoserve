On the ShareGPT workload (the headline), nanoserve reached 80.0% of vLLM's output throughput under the same p95 TTFT limit (both at or below 2000 ms) on Test GPU (fixture) / fixture/tiny-model.

| Engine | Hardware | Model | Workload | Throughput at p95 TTFT ≤ SLO (tok/s) | at rate (req/s) | p95 TTFT (ms) | Peak (tok/s) | KV blocks | Source |
|---|---|---|---|---|---|---|---|---|---|
| nanoserve | Test GPU (fixture) | fixture/tiny-model | sharegpt, 16 requests per point | 320.0 | at 4 req/s; inf req/s exceeded p95 TTFT ≤ 2000 ms | 1800.0 | 400.0 | 256 | [nanoserve_fixture.json](bench/results/nanoserve_fixture.json) |
| vLLM | Test GPU (fixture) | fixture/tiny-model | sharegpt, 16 requests per point | 400.0 | at 4 req/s; inf req/s exceeded p95 TTFT ≤ 2000 ms | 120.0 | 480.0 | — | [vllm_fixture.json](bench/results/vllm_fixture.json) |

<details>
<summary>nanoserve, Test GPU (fixture), fixture/tiny-model, ShareGPT: sweep</summary>

Run: seed 0, warmup 4, 16 requests per point, rates 1, 2, 4, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: device cuda; GPU Test GPU (fixture); torch 0.0.0+fixture; nanoserve commit 0123456789ab; dtype torch.bfloat16; num_kv_blocks 256; kv_budget_bytes 1073741824.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 / 16 | 100.0 | 40.0 | 60.0 | 10.0 | 12.0 | 0.800 | 12.5 | 50.0 | 0 | 0 |
| 2 | 16 / 16 | 190.0 | 45.0 | 90.0 | 10.5 | 13.0 | 1.500 | 25.0 | 62.5 | 0 | 0 |
| 4 | 16 / 16 | 320.0 | 800.0 | 1800.0 | 12.0 | 20.0 | 2.500 | 75.0 | 75.0 | 0 | 0 |
| inf | 16 / 16 | 400.0 | 4000.0 | 9000.0 | 14.0 | 30.0 | 1.000 | 100.0 | 87.5 | 3 | 120 |

</details>

<details>
<summary>vLLM, Test GPU (fixture), fixture/tiny-model, ShareGPT: sweep</summary>

Run: seed 0, warmup 4, 16 requests per point, rates 1, 2, 4, inf req/s.

SLO: p95 TTFT ≤ 2000 ms; goodput counts requests with TTFT ≤ 2000 ms and TPOT ≤ 200 ms.

Stamp: GPU Test GPU (fixture); vLLM 0.0.0+fixture; torch 0.0.0+fixture-vllm; dtype torch.bfloat16; max_model_len 4096; gpu_memory_utilization 0.9; kv_cache_tokens 8192; kv_cache_gib 0.5.

| Rate (req/s) | OK / total | Output (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Goodput (req/s) | KV pool used, max (%) | KV slot utilisation, max (%) | Preemptions | Discarded tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 / 16 | 118.0 | 30.0 | 50.0 | 8.0 | 9.0 | 0.900 | — | — | — | — |
| 2 | 16 / 16 | 236.0 | 32.0 | 55.0 | 8.5 | 9.5 | 1.800 | — | — | — | — |
| 4 | 16 / 16 | 400.0 | 60.0 | 120.0 | 9.0 | 11.0 | 3.100 | — | — | — | — |
| inf | 16 / 16 | 480.0 | 1500.0 | 2500.0 | 11.0 | 15.0 | 3.000 | — | — | — | — |

</details>
