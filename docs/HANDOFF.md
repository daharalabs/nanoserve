# Handoff

State as of 2027-01-02: S01 to S11 are done. S11 is five merged PRs (#61, #62, #63, #65 and #66:
the README at the project's stage, the container files, the two-engine harness and vLLM runner, the
Modal app, and the first A100 baseline) and its close-out PR (this one, expected #67; its merge waits
for Sourav). PR #60, S10's close-out, merged earlier. Next is S12.

Starting a session? Read `## Next session` first.

Contents. The line numbers are valid at the commit that last touched this list (the S11
close-out commit); they go stale on the next edit. The `##` sections and the main S08, S09, S10 and
S11 blocks (which are not headings of their own):

- line   57: State
- line   86: State: what merged in S08
- line   97: State: what merged in S09, open issues, CI, test counts
- line  554: State: what merged in S10 (the PR, the close-out, the repository address)
- line  596: State: what merged in S11 (the five PRs, the measured baseline, the close-out, open items)
- line  663: State: S08 evidence (mutants per task, probes, flaky CI test, CI times)
- line  856: State: S09 evidence (the Apple M6 row, pilot, orphan incident, vLLM sampler)
- line 1088: State: S10 evidence (T4 environment, Kaggle facts, measured tolerances, runs, test counts, reviews)
- line 1221: State: S11 evidence (Modal facts, spend, the visits, measured tolerances, test counts, reviews)
- line 1378: Design row to GitHub issue
- line 1407: Decisions
- line 2050: Decisions: S08 plan rulings D1 to D13
- line 2173: Decisions: S08 session (Sourav's instructions, rulings R1 to R11, reviews)
- line 2330: Decisions: S09 plan rulings D1 to D15
- line 2375: Decisions: S09 session (Sourav's instructions, rulings, reviews)
- line 2484: Decisions: S10 plan rulings D1 to D15
- line 2553: Decisions: S10 session (Sourav's instructions, rulings P1 to T4c, reviews)
- line 2644: Decisions: S11 plan rulings D1 to D16
- line 2698: Decisions: S11 session (Sourav's words, rulings P1 to T8a, reviews)
- line 2789: Interfaces now frozen for S12 to S13
- line 3362: Interfaces: S08 async engine (AsyncEngine, RequestGroup)
- line 3411: Interfaces: S08 HTTP contract (routes, streaming, errors)
- line 3518: Interfaces: S08 examples, smoke script, Makefile
- line 3568: Interfaces: S09 /health, engine stats, env stamp, bench package, results JSON
- line 3699: Interfaces: S10 Triton backend, backend check, Kaggle runner, T4 goldens
- line 3780: Interfaces: S11 two-engine bench CLI, results JSON, results document, Modal runner, container
- line 3890: Interfaces: test helpers
- line 4014: Interfaces: test-run commands
- line 4074: Known risks and to-dos
- line 4149: Risks 17 to 26 (new in S08; 17 is the flaky CI test)
- line 4231: Risks 27 to 35 (new in S09; 27 is the batch scaling)
- line 4310: Risks 36 to 46 (new in S10; 36 to 44 are the open minors)
- line 4361: Risks 47 to 66 (new in S11; the deferred minors and the unverified Modal parts)
- line 4893: New to-dos from S08, by session
- line 4976: Earlier to-dos that S08 resolved
- line 5000: New to-dos from S09, by session
- line 5064: Earlier to-dos that S09 resolved
- line 5086: New to-dos from S10, by session
- line 5116: Earlier to-dos that S10 resolved
- line 5146: New to-dos from S11, by session
- line 5207: Earlier to-dos that S11 resolved
- line 5244: Next session (S12)

## State

- S01 merged as PR #34 (squash commit `1f1541c`, closed issue #1) and its close-out PR #35
  (`Refs #1`).
- S02 merged as two PRs. PR #36 (squash commit `1ab3d5a`) closed issue #2: config, utils, env
  report. PR #37 (squash commit `38082a5`) closed issue #3: tokenizer and incremental
  detokenizer. Its close-out PR #38 (`Refs #2, #3`) rewrote this file and set S02 to done in
  `docs/progress.yml`.
- S03 merged as two PRs. PR #39 (squash commit `8ea9c9a`) closed issue #4: block allocator and
  block table. PR #40 (squash commit `2c087c9`) closed issue #5: KV pool and reference paged
  attention, with the GQA fix. Its close-out PR #41 (`Refs #4, #5`) rewrote this file and set S03
  to done in `docs/progress.yml`.
- S04 merged as PR #42 (squash commit `36c3e1a`) and closed issue #6: the Qwen3 loader, the layer
  functions, the forward over the paged KV cache, and Hugging Face parity on the real
  Qwen3-0.6B. Its close-out PR #43 (`Refs #6`) rewrote this file and set S04 to done.
- S05 merged as PR #44 (squash commit `1727947`) and closed issue #7: Gemma 3 1B with a real
  sliding window (the window in the reference paged attention, the Gemma config and layer
  functions, a shared `PagedCausalLM` base class, `Gemma3ForCausalLM`, the gated-download
  message), with Hugging Face parity on both real models. Its close-out PR #45 (`Refs #7`)
  rewrote this file and set S05 to done.
- S06 merged as two PRs. PR #46 (squash commit `90e1905`) closed issue #8: the scheduler (the
  policy, the sequence state machine, admission control, and `schedule()`). PR #47 (squash commit
  `49cd96e`) closed issue #9: the batched sampler with per-request seeds. Its close-out PR #48
  (`Refs #8, #9`) rewrote this file and set S06 to done in `docs/progress.yml`.
- S07 merged as PR #49 (squash commit `c05b735`, 2026-12-05) and closed issue #10: the engine
  step loop (`ModelRunner`, `OutputProcessor` with stop-string hold-back, `LLMEngine`, and the
  offline `LLM`), the widened `check_stop`, `AttentionMetadata.from_context_slots`, and golden
  greedy ids for both real models on CPU and MPS. Its close-out PR #50 (`Refs #10`) rewrote this
  file and set S07 to done in `docs/progress.yml`.
- S08 merged as two PRs. PR #51 (squash commit `93d074c`, "feat: OpenAI-compatible server (S08,
  #11)") closed issue #11: `AsyncEngine` (the engine on its own thread), the OpenAI wire models,
  the FastAPI app, `chat_template_kwargs`, and `EngineError.texts`. PR #52 (squash commit
  `b4170ab`, "feat: examples, smoke script and first demo (S08, #12)") closed issue #12: the three
  examples, the smoke script, the tiny-checkpoint writer script, and the first demo GIF. This
  close-out PR #53 (`Refs #11, #12`) rewrites this file and sets S08 to done in
  `docs/progress.yml`. The S08 plan is `docs/superpowers/plans/2026-12-05-s08-server.md`
  (committed in `4070a31` on PR #51's branch; a note amending D8 followed in `601257e`). Size of
  the two squash commits (`git diff --shortstat` against their parents, measured for this
  close-out): PR #51 25 files, 5786 insertions and 70 deletions; PR #52 14 files, 2418
  insertions and 3 deletions.
- S09 merged as PR #56 (squash commit `642c9c4`, "feat: benchmark harness, /health KV and env stamp
  (S09, #13) (#56)", merged 2026-12-05T18:31:38Z after Sourav's "yes approved"; the PR text said
  `Refs #13`, so #13 stayed open). `gh pr view 56` reports 38 files, 7271 additions and 70
  deletions. It added `bench/` (the client side, which never imports torch: `workloads/sharegpt.py`,
  `harness.py`, `metrics.py`, `sweep.py`, `run_ours.py`, `report.py`), the `/health` body with `kv`,
  `engine` and `env`, `EngineStats` with `LLMEngine.stats()`, `AsyncEngine.stats` and `engine_info`,
  `SchedulerOutput.num_discarded_tokens`, `git_commit` and `git_dirty` in the env stamp (with
  `git_state`), `create_app(env_provider=...)`, the README results section rendered by
  `bench.report` through `scripts/readme_sync.py`, `make bench` and `make bench-tiny`, the README
  "Benchmark it" section, and the plan `docs/superpowers/plans/2026-12-05-s09-bench.md` (plan
  commits `6cefda9`, `634b822`, and an alignment commit). The tests are
  `tests/test_{metrics,sharegpt,harness,sweep,report}.py`, `tests/bench_helpers.py`, the fixtures
  `tests/fixtures/sharegpt_fixture.json` and `tests/fixtures/bench/*`, and additions to
  `tests/test_{utils,scheduler_schedule,engine,async_engine,server,readme_sync}.py` and
  `tests/server_helpers.py`.
- This PR (the second S09 PR, branch `feat/13-mps-results`, cut from `main` at `642c9c4`) adds the
  measured row `bench/results/nanoserve__apple-m6-mps__qwen-qwen3-0-6b__sharegpt.json`, the README
  with that row, two fixes the run exposed (commit `9481a5c`, the double-signal orphan, risk 31;
  commit `6561bb4`, goodput printed with three decimals in the results table), and this close-out,
  which rewrites this file, adds the plan's "Outcome" note, and sets S09 to done in
  `docs/progress.yml`. The plan gives it `Closes #13`. Merging it is Sourav's call and has not been
  asked yet (an earlier approval never carries over).
- Open issues after S09: #13 to #33 (21 open, checked with `gh issue list --state open` for this
  close-out; #1 to #12 are closed). #13 "[S09] Benchmark harness" stays open until this PR merges.
  The next one is #16 "[S10] Triton decode kernel" (label `perf`, milestone v0.1-baseline; see "Next
  session").
- CI after the merges: on `main` at `b4170ab` the `ci` run (lint, test, readme) and the `secrets`
  run succeeded. The `test` job is flaky at the moment, through one test that is not S08's (see
  the S08 evidence and risk 17):
  `tests/test_model_runner.py::test_runner_matches_paged_runner_and_hf`
  failed on the ubuntu runner in three runs of this session and passed on a re-run of the same
  commit each time.
- CI for S09, from the run data (`gh run view <id> --json jobs`, started to completed, read for this
  close-out; the `lint` and `readme` jobs took 10 to 16 s each, and `secrets` (gitleaks) passed on
  every run listed). The `test` job: 4 min 25 s and red at `53aff56` (PR #56's first CI, run
  47543567794: the Linux signal bug of the whole-branch review, see the S09 evidence; the review
  said the 4 min 25 s included about 20 s of timeouts from that bug), 6 min 23 s and green at
  `ebf213c` (run 47546607047), 3 min 30 s and green at `457cab7` (the PR head that merged, run
  47548289594), and 3 min 41 s and green on `main` at `642c9c4` (run 47554240353). Before S09 the
  job took 3 min 25 s on `main` at `40d502b` (run 47533126159) and 3 min 22 s at `b4170ab` (the S08
  section). So the S09 change added 5 to 19 s to the job (derived: 3 min 30 s and 3 min 41 s against
  3 min 25 s and 3 min 22 s). The 6 min 23 s on `ebf213c` is one slow run; the ledger says "runner
  variance or the pre-fix timeouts" and neither was isolated. See risk 30.
- Test counts, measured on the Apple M6 (torch 2.15.0, transformers 5.22.2). The "before" column
  is the ledger's baseline on `main` at `59008a1` (S07's close-out, the commit S08 was cut from);
  its numbers equal the S07 table that stood here (1662 passed and 1 skipped is 1663 collected;
  280 and 1 skipped is 281; 12 golden plus 24 parity is 36). The "PR 2 gates" column comes from
  the PR 2 gates report (`.superpowers/sdd/2026-12-05-s08-server/pr2-gates-report.md`) and is the
  S08 result. The last column was measured again for this close-out on `main` at `b4170ab` with
  `uv run pytest -m "<selection>" --co -q -o addopts=""` (collection only), and differs from the
  PR 2 gates (2049) by 39 collected tests (derived: 2088 minus 2049), the ones the PR 2 fix wave
  (`757bd8e`, `8b20ddc`, `dc1aca9`) added after those gates were run (`mps` and `parity` did not
  change):

  | Selection (collected) | Before S08 (`59008a1`) | PR 1 gates (`feat/11-server`) | PR 2 gates (S08 result) | Now (`b4170ab`, collected) |
  |---|---|---|---|---|
  | `make test` (`not mps and not cuda and not parity`) | 1663 | 1926 | 2049 | 2088 |
  | `make test-mps` (`mps and not parity`) | 281 | 283 | 283 | 283 |
  | `parity and not cuda` (parity 24 and golden 12 before; plus 3 server tests from S08) | 36 | 39 | 39 | 39 |

  - Results of the runs, from the ledger and the two gates reports (each on the Mac):

    | Command | Before S08 | After PR 2 (gates) |
    |---|---|---|
    | `make test` selection | 1662 passed, 1 skipped, about 12 s (12.4 s, ledger) | 2048 passed, 1 skipped; `make check` took 74 s (the pytest part 72.9 s) |
    | `make test-mps` | 280 passed, 1 skipped (S07: 5.37 s) | 282 passed, 1 skipped, 7 s |
    | `make test-golden` | 12 passed in 32.34 s (S07) | 12 passed in about 46 s, `tests/golden` unchanged against `main` (PR 1 gates: 30.88 s) |
    | `make test-server` (new) | does not exist | 3 passed in about 8 s (PR 1 gates: 5.71 s) |
    | `make smoke-tiny` (new) | does not exist | SMOKE OK, 6 s |
    | `MODEL_ID=./models/Qwen__Qwen3-0.6B make smoke` (new) | does not exist | SMOKE OK, 8 s; the stream's usage was `prompt_tokens=11 completion_tokens=16 total_tokens=27` |

    The golden and `test-server` times were 31 to 46 s and 5 to 8 s across the gate runs of both
    PRs (30.88 s to 46 s, and 5.71 s to 8 s). `make test-parity` was not re-run in S08 (S07: 24
    passed in 37.03 s).
  - The PR 2 fix wave's last fast run (`pr2-fix-wave-report.md`, gates): all passed, 87.8 s wall on
  a busy
    machine; the `test_smoke.py` part (86 tests) took 70.95, 72.27 and 73.46 s in three runs. The
    fast gate is now slow on the Mac because `tests/test_smoke.py` runs real `bash` and `curl`
    subprocesses (see risk 24).
  - Measured again for this close-out: `uv run pytest -m "not mps and not cuda and not parity"
    -o addopts="" -q -p no:cacheprovider` on `b4170ab` (this branch adds docs only): 2087 passed,
    1 skipped, 322 deselected in 91.57 s (1 min 33 s wall), exit 0; the load on the Mac was not
    controlled. The 2087 plus 1 skipped is the 2088 collected above.
  - The CPU skip is still the sampler's wrong-device-generator case and the MPS skip the float64
    sampler case. On the Linux CI runner the same selection collected 2088 tests at the PR 2
    head and 6 skipped (2082 passed, 6 skipped, 322 deselected in 157.89 s at `dc1aca9`, from the
    CI log); the Linux runner skips 6 where the Mac skips 1 (the four gitleaks rule tests, which
    need the gitleaks binary, are among them, risk 7; the other two are not itemised here).
- S09 test counts and gates, from the ledger and the text of PR #56 (the gates ran on the Mac at
  `53aff56`, PR #56's cleanup commit; they were not re-run for this close-out, because another agent
  is changing tests on this branch, and no collection count was taken either):
  - `make check`: 2343 passed, 1 skipped, 322 deselected, 150 s (ledger). After the PR fix wave
    (`9079374`, `ebf213c`) the ledger records `make check` 2367 passed (it gives no skipped or
    deselected count). Derived, against the S08 figure of 2087 passed at `b4170ab` (above): 2343 is
    256 more, 2367 is 280 more.
  - `uv lock --check` ok (no dependency change); `make test-mps` 282 passed, 1 skipped (S08: 282
    passed, 1 skipped); `make test-golden` 12 passed, `tests/golden` unchanged; `make test-server` 3
    passed; `make smoke-tiny` and `MODEL_ID=./models/Qwen__Qwen3-0.6B make smoke` SMOKE OK; `make
    bench-tiny` 6 of 6 requests ok (a tiny random model on CPU: the numbers carry no meaning); no
    leftover process after the gates.
  - The task reports give these test-file counts: `tests/test_metrics.py` 41 after its fix round,
    `tests/test_sharegpt.py` 16 at Task 5, `tests/test_harness.py` 29 after its fix round (9.8 s, 3
    runs without a flake), `tests/test_sweep.py` 69 after Task 7's second fix round (36.7 s), and
    the report, readme_sync and sweep files together 177 after Task 8's fix round (the ledger's
    wording for that figure). `tests/test_sweep.py` alone takes 36.7 s, which is most of the CI cost
    (risk 30).
- S07 test counts, kept as the S07 record (S08's are above and supersede them as the baseline):
  on `main` at `c05b735`, run for the S07 close-out PR on the Apple M6 (torch 2.15.0, transformers
  5.22.2), next to the S06 baseline at `4bde3ff` (the S06 close-out commit), which was run in a
  scratch worktree with `uv run --extra dev` (pytest lives in the `dev` extra):

  | Command | S06 baseline (`4bde3ff`) | S07 (`c05b735`) |
  |---|---|---|
  | `make test` (`not mps and not cuda and not parity`) | 1174 passed, 1 skipped, 298 deselected in 7.57 s | 1662 passed, 1 skipped, 317 deselected in 13.01 s |
  | `make test-mps` (`mps and not parity`) | 273 passed, 1 skipped, 1199 deselected in 4.68 s | 280 passed, 1 skipped, 1699 deselected in 5.37 s |
  | `make test-golden` (`parity and not cuda`, `tests/test_golden.py`) | does not exist | 12 passed, 6 deselected in 32.34 s |
  | `make test-parity` (`tests/test_parity.py`) | 24 passed, about 39 s (S06 handoff) | 24 passed in 37.03 s |

  - `make check` passes at `c05b735` (lint, format, the 1662-test run in 11.12 s, and the README
    check). S07 adds 488 tests to the CPU gate and 7 to the MPS gate. The 317 deselected are the
    281 MPS tests (280 passed and 1 skipped), the 24 parity tests, and the 12 golden tests (S06:
    274 and 24). The CPU skip is the sampler's wrong-device-generator case, which needs a second
    device type; the MPS skip is the float64 sampler case (MPS has no float64).
  - The 24 parity tests are 2 models x (3 first-token cases + 1 greedy decode) x 2 devices, plus
    the Gemma window tests (3 prefill lengths + 1 long decode) x 2 devices.
- The S03 GQA regression was proven: with the fix reverted to `key.shape[2]`, 13 of the 16
  selected attention tests fail with a matmul shape error. The 3 that pass are the group size 1
  cases, where the wrong axis gives the same answer.
- The S05 measured differences against Hugging Face (FP32, max absolute difference over the full
  vocabulary; HF runs eager on the same device as our model), from the task 8 and PR fix-wave
  reports and the comments in `tests/test_parity.py`, on Apple M6, torch 2.15.0, transformers
  5.22.2. Every tolerance is the smallest one-digit number at least 10 times the measurement
  (plan rule R11), and a measured 0 is asserted with `torch.equal` (shown as 0). Both models were
  also run again for S06: all 24 cases pass inside these tolerances.

  | Case | CPU measured | MPS measured | Tolerance (CPU / MPS) |
  |---|---|---|---|
  | Qwen3 "The capital of France is" (5 tokens) | 0 | 1.14e-5 | 0 / 2e-4 |
  | Qwen3 "Hello" (1 token) | 0 | 0 | 0 / 0 |
  | Qwen3 75-token paragraph | 0 | 3.10e-5 | 0 / 4e-4 |
  | Qwen3 prefill and 5 greedy decode steps (max) | 4.48e-5 | 4.58e-5 | 5e-4 / 5e-4 |
  | Gemma "The capital of France is" (6 tokens, BOS first) | 0 | 9.5e-6 | 0 / 1e-4 |
  | Gemma `[BOS]` alone (1 token) | 0 | 0 | 0 / 0 |
  | Gemma 76-token paragraph | 0 | 2.86e-5 | 0 / 3e-4 |
  | Gemma prefill and 5 greedy decode steps (max) | 7.39e-5 | 4.39e-5 | 8e-4 / 5e-4 |
  | Gemma window, 512 tokens | 0 | 1.17e-4 | 0 / 2e-3 |
  | Gemma window, 513 tokens | 0 | 4.67e-5 | 0 / 5e-4 |
  | Gemma window, 640 tokens | 0 | 3.34e-5 | 0 / 4e-4 |
  | Gemma 640-token prefill and 3 decode steps (max) | 5.34e-5 | 1.030e-4 | 6e-4 / 2e-3 |

  - The Qwen CPU first-token tolerances were 3e-4 in S04 (measured 2.8e-5, 0, 2.4e-5) and are now
    exact 0. The cause: `hf_last_logits` now passes `logits_to_keep=1`, so HF projects one row
    exactly as our model does, where S04's HF projected every position. R11 (a measured 0 is
    asserted with `torch.equal`) outranked the plan's "S04 numbers verbatim"; nothing was
    loosened. The Qwen MPS tolerances are unchanged. The 1-token Qwen case in S04 was already 0.
  - The CPU exact 0 covers every prefill and window case. CPU decode is not exact (the cached KV
    against HF recomputing the whole sequence), which is why the decode rows carry a bound. The
    prefill cases were identical on 1, 2, and 8 threads; the long decode and greedy decode
    were measured at those thread counts too (cleanup report item 24).
  - The exact 0 is machine-specific: Apple M6, torch 2.15.0, transformers 5.22.2. The Linux CI
    runner passes the tiny-model exact-0 cases but does not run parity.
  - The MPS long-decode maximum is 1.030e-4 unrounded; a reviewer used the rounded 1.0e-4 and
    asked for 1e-3. The unrounded number gives 2e-3, so the tolerance stays.
  - The tiny-model tolerances (Gemma and Qwen3) are in the comment next to each constant in
    `tests/test_gemma3.py`, `tests/test_qwen3.py`, `tests/test_layers.py`, and
    `tests/test_paged_attention.py`. After the fix wave the CPU tiny-model prefill cases are
    exact 0 for both models. The attention window cases against the dense oracle are
    4.77e-7 on CPU and MPS (atol 5e-6), and 0 for window 1 (`torch.equal`).
- S05 mutants checked (each applied alone, seen failing, then reverted):
  - On the real Gemma model (CPU, the window tests; the failure size is the maximum difference
    at 512 / 513 / 640 tokens):
    - Window ignored: 512 passes (a window of 512 drops nothing at 512 tokens), 513 fails by
      0.235, 640 by 8.15.
    - Window 511: fails at all three, by 0.849 at 512 down to 0.0458 at 640.
    - Window 513: 512 passes, 513 fails by 0.235, 640 by 0.0393 (the weakest case, one extra
      non-BOS key, still about 65 times the long-decode tolerance).
    - One theta for all layers: 25.5 / 13.6 / 8.39.
    - `layer_types` all full: 25.5 / 14.4 / 7.78.
    - The attention-scale mutant cannot show on the real 1B, because `query_pre_attn_scalar` and
      `head_dim` are both 256; the tiny checkpoint (scalar 24, `head_dim` 16) owns that case.
  - On the tiny Gemma model (25 mutants, none survived): window ignored, window plus or minus
    one, local or global theta everywhere or swapped, `head_dim ** -0.5` scale, no embedding
    scale, post-attention or post-feedforward norm dropped or swapped or moved after the
    residual, layer types derived with pattern 6, 2, or 3, Qwen3-style final or input norm,
    QK-Norm dropped or moved after RoPE or only one of the two, a hard-coded `rms_norm_eps`, and
    rope chosen by layer index. Each failed at least the prefill, chunked, row-selection, and
    layer-types tests.
  - On attention (4): mask one key too few, one too many, the wrong key axis, window ignored.
  - On the layers (4): `1 + weight` dropped, Qwen3 op order in BF16, exact GELU instead of tanh,
    embedding scale kept in float32 (fails the BF16 case only).
  - On the loader: layer types always derived, a wrong pattern formula, the local theta read from
    the global location, a tied default of false for Gemma, Qwen3 accepting sliding layers, and
    the private `_sliding_window_pattern` read (the Task 4 report lists the rest). On the
    script: dropping the no-weights check, printing the token, catching every exception.
  - On the base class: the pool layer-count check disabled (fails the two cache tests).
  - In the cleanup and fix waves: a window of one key too few against a window equal to the
    context, `approximate="none"` GELU, a norm output scaled by `1 + 1e-6 * i` (the MPS prefill
    independence test now catches it), an attention output scaled by `1 + 2e-7` (the all-full
    versus HF test now catches it), and `number == math.inf or number <= 0` (a NaN
    `query_pre_attn_scalar`).
- S06 evidence, from the session ledger, the task and fix-wave reports, the two PR reviews, and
  the comments in `tests/test_sampler.py` (scheduler counts are from the PR #46 fix-wave report;
  sampler measurements are on Apple M6, torch 2.15.0).
  - Reviews, all Opus at high effort:
    - The plan review found 19 findings (1 blocker, 5 major, 13 minor) and none were rejected;
      all were folded into the plan before any code. The blocker: the A2 test data contradicted
      itself, and became two fixtures, one where the model length binds and one where the pool
      does. The majors added the hand-built resident-cap test, the chunking-off budget case and
      the liveness checks in `check_invariants`, the pre-queued request in the preempt-queue
      test, top-k then top-p on the renormalized survivors, and the per-group slice pipeline for
      seeded batch invariance with an MPS test at 151936 columns.
    - Tasks A1, A2, A3, B1, and B2 each had their own task review, all clean (0 Critical, 0
      Important). The ledger records no separate review of A4 (ruled: the PR review covers it)
      or of B3.
    - The PR #46 review: approve with fixes, 9 minor findings, no blocker. One fix wave
      (`b9389b3`) fixed findings 1, 3, 4, 6, 7, 8, and 9: the "invariant broken" `RuntimeError`
      no longer loses the oldest sequence (it goes back to the front of `running` before the
      raise); a test that the second-oldest sequence needing a block evicts the newest, not
      itself; `SchedulerPolicy` frozen; plan rule labels removed from comments; fixture numbers
      stated once; the random-workload test widened; the dead zeroing loop limited to
      `running`. Findings 2 and 5 were deferred by ruling (see the S06 decisions). The scoped
      re-review approved, with 2 cosmetic nits.
    - The PR #47 review: approve with fixes, 8 minor findings, no blocker. One fix wave
      (`94621f8`) fixed findings 1 (the float dtype whitelist), 2 (a test that temperature is
      applied before top-p), 3 (a false MPS comment, now a measurement), 4 (numbers in comments
      that nothing pinned), 5 (negative temperature rejected), 8 (the missing separation
      assertion), and the dead helpers of 7. Finding 6 and the rest of 7 were deferred by
      ruling. The scoped re-review approved, with 3 nits; the two stale comments and a
      sub-claim were fixed in a comment-only follow-up commit.
  - Mutants (each applied alone, seen failing, reverted):
    - A1: 7 mutants, all killed (`last_token_id` always the prompt's last token, `tokens_at`
      without the range check, the empty-prompt check removed, a `bool` accepted as an id,
      `reset_for_recompute` without the table check, `"swap"` accepted, `check_stop`
      overwriting a finished status).
    - A2: 16 mutants, all killed: `>=` for `>` in each of the three admission checks, each
      check removed alone, `P + M` for `P + M - 1`, the chunking-off rule skipped, the
      prompt-only quantity used with preemption on, state changed before the checks (two), the
      duplicate-id check removed, and four `abort` and `free_finished` mutants. "Status set
      before the checks" would have survived at first, because a fresh sequence is already
      WAITING; an assertion that a refused sequence keeps its status kills it.
    - A3: 14 mutants, all killed (victim is the oldest, `waiting.append` in `_preempt`, the
      head skipped, the chunking-off budget clamp, the resident cap counted on scheduled
      sequences, the worst-case reservation removed, the Phase A pre-check removed, Phase B
      after a preemption, the oldest allowed to preempt itself, and more). Two first attempts
      were not real mutants (one kept the `break`s, one was masked by the reservation) and
      were redone.
    - A4, against the property test alone: the reservation, the Phase A pre-check, the
      chunking-off clamp, and Phase B after a preemption are caught (the last only after a
      check that a step that preempted admits nobody was added). Two survive by design:
      "oldest allowed to preempt itself" (unreachable on a valid workload, so
      `test_oldest_cannot_preempt_itself_raises` owns it) and the resident cap (the
      reservation hides it, so `test_max_num_seqs_is_a_resident_cap` owns it). In the PR #46
      fix wave, adding `and is_oldest` to the eviction loop survived every test until
      `test_second_oldest_needing_a_block_evicts_the_newest_not_the_oldest` was written.
    - B1: 16 mutants. 2 survive because they cannot be observed: the greedy test `<= 0.0` for
      `== 0.0` (a validated temperature is never negative), and the upper clamp on the
      temperature inside `sample` (it changed no result even before the max subtraction, and
      it is unreachable now; it stays because the plan named it).
    - B2: 7 mutants. Running the sort, softmax, and cumulative sum on the whole stochastic
      batch and drawing per group changes no token (0 of 400 on MPS and 0 of 400 on CPU,
      `top_p` 0.9, although the MPS cumulative sums differ by up to 2.4e-7), so a white-box
      spy test on `_truncate_sorted` owns it (it asserts the row counts `[2, 2, 1]`, one slice
      per generator group). `manual_seed(abs(seed))` cannot be told apart at `-2**63`
      (`abs(-2**63) == 2**63`); the seeds -1 and -5 catch it.
    - B3 and the PR #47 fix wave: the max subtraction removed fails 2 tests on both devices (4
      failures); the meta finiteness check removed fails all 24 cases; top-k and top-p
      exchanged between two rows passes the old mixed-batch test and fails the new one; the
      dtype check back to `is_floating_point()` fails `[cpu-logits-float64]`; truncating before
      dividing by the temperature fails `test_temperature_is_applied_before_top_p` (the only
      test that does); `release` doing nothing, and `if not params.seed` in the wiring
      example, both fail the wiring test.
  - Scheduler fuzz: the A3 task reviewer ran 110,000 random configurations (preemption and
    chunking on and off, aborts, late arrivals) and the PR #46 reviewer ran 20,000 random
    workloads (block size 1 to 16, pool 1 to 20 blocks, token budget 1 to 512, `max_num_seqs`
    1 to 32, `max_model_len` 5 to 10,000, up to 3 aborts) through `FakeEngine` with
    `check_invariants` on every step: 0 failures in both (no hang, no leaked block, no empty
    schedule with work queued, no `OutOfBlocksError`). The A3 implementer's own run was 4000
    configurations with 307 runs that preempted, also 0 failures. The fix-wave re-review ran
    5,000 random hand-built states, 1,742 of which raised the "invariant broken" error, and
    every one left consistent queues, block counts, and abortable sequences.
  - The in-repo random-workload test (`test_random_workloads_always_complete_without_leaks` in
    `tests/test_scheduler_schedule.py`): block size 1 to 6, pool 3 to 16 blocks, token budget 1
    to 64, `max_model_len` 8 to 200, 400 seeds (100 per combination of preemption and
    chunking). One run: 63 cases skipped (every request was rejected; the test asserts fewer
    than a fifth), 1741 requests accepted, 1129 rejected, 175 preemptions, 129 aborts, about
    0.05 s. A 1000-seed trial (848 ran, 4474 accepted, 2796 rejected, 550 preemptions, 321
    aborts) found no failure. Before the PR #46 widening the test ran 57 of 60 cases.
  - Sampler statistical tolerances (`tests/test_sampler.py`, 40000 rows per case). A tolerance
    is the larger of 10 times the measured deviation and 5 sigma of the binomial at the most
    likely token, rounded up to one digit, and each test asserts that its wrong variant lies at
    least `SEPARATION = 4` tolerances from the right answer. The draws are deterministic on the
    Apple M6 with torch 2.15.0, and B3 re-measured every number below on CPU and MPS (all
    matched the comments). The top-k row covers k = 2 and four keep-everything cases, and the
    top-p row covers p = 0.6 and the full vector:

    | Test (seed) | Worst p, 5 sigma | Measured CPU / MPS | Tolerance CPU / MPS |
    |---|---|---|---|
    | Temperature (6151) | 0.506, 0.0125 | 0.00257 / 0.00135 | 0.03 / 0.02 |
    | Top-k (7283) | 0.668, 0.0118; 0.423, 0.0123 | 0.00176 / 0.00287 | 0.02 / 0.03 |
    | Top-p (3917) | 0.6875, 0.0116; 0.55, 0.0124 | 0.00248 / 0.00175 | 0.03 / 0.02 |
    | Temperature 1e300, top_k 3 (5501) | 1/3, 0.0118 | 0.00172 / 0.00457 | 0.02 / 0.05 |

    - Wrong variants, as distances from the right distribution (and in tolerances, CPU / MPS):
      temperature ignored 0.159 (5.3 / 7.9); top-k cut ignored 0.246 (12.3 / 8.2); no nucleus
      0.1375 (4.6 / 6.9), and a one-token nucleus 0.3125; dividing by the temperature 1.0
      instead of 1e300 gives a largest distance from a third of 0.265 (13.2 / 5.3).
    - The plan asked for a wrong variant at least 10 tolerances away. That is unreachable at
      40000 rows for the fixed logits (0.159 and 0.1375 are the largest separations those
      vectors allow), so the rule became 4 tolerances (see the S06 decisions). B3 corrected two
      comments: the top-k separation factors were swapped between the devices, and the thirds
      numbers were wrong (the right ones are 0.598, 0.269, 0.133, and 0.265).
    - The seeded-stream tests compare whole 12-step streams. The largest probability any
      single token has in the rows B2 used is 0.0935 (the test bound is `COLLISION_BOUND =
      0.1`), so two independent streams agree over 12 steps with probability at most 1e-12.
  - Probes (CPU and MPS, torch 2.15.0, from the plan and its review):
    - Negative seeds: `s` behaves as `s + 2**64`; seeds outside `-2**63` to `2**64-1` raise
      `ValueError` in torch; a `bool` or `float` seed raises `RuntimeError` in torch (our
      `make_generator` raises `ValueError` for all of these, and for `None` and `str`).
    - `torch.multinomial` rejects NaN, infinity, and all-zero rows: `RuntimeError` on CPU,
      `AcceleratorError` on MPS. A CPU generator with MPS probabilities raises
      `RuntimeError`. `argmax` and `max` propagate NaN on both devices.
    - A batched `multinomial` equals row-by-row calls on one generator on CPU, and the plan
      probe found it does not on MPS. For the order test's own scenario (64 columns, 4 rows,
      12 steps) the two are equal on MPS too; that is a measurement, not a torch guarantee.
    - The cumulative sum of one row inside an (8, 151936) batch differs from that row alone by
      up to about 4e-7 on MPS (3.6e-7 for the softmax of sorted scale-1 normal logits against
      batches of 2 to 16 rows; 2.4e-7 for the scale-0.5 rows of the seeded test), and is
      bitwise equal on CPU and at 64 columns. Softmax rows are batch-invariant on both.
    - An exclusive cumulative sum can round to 1.0 for the tail of a row, so `cumulative -
      probs >= 1.0` can drop tokens of probability below about 6e-8; that is why `top_p >=
      1.0` skips the cut.
    - `1e34 / 1e-5` overflows to infinity in float32, which is why scaling subtracts the row
      maximum first.
    - A finite float64 value outside the float32 range becomes infinity after `.float()`, then
      NaN in the softmax, and `multinomial` raises after an earlier group has drawn: this is
      the PR #47 review's repro, and why only float32, float16, and bfloat16 are accepted.
- S07 evidence, from the session ledger, the task, cleanup, and fix-wave reports, the two PR
  reviews, and the comments in the tests (Apple M6, torch 2.15.0, transformers 5.22.2; the
  Linux CI runner runs the tiny-checkpoint tests only).
  - What merged: plan `docs/superpowers/plans/2026-12-05-s07-engine-step-loop.md`; code in
    `nanoserve/engine/{model_runner,sequence,llm_engine}.py` (new), `nanoserve/engine/__init__.py`
    and `nanoserve/__init__.py` (exports); golden ids in `tests/golden/` (four JSON files); the
    tests `tests/test_{engine,engine_pressure,engine_setup,engine_helpers,llm,model_runner,
    output_processor,golden}.py`, `tests/engine_helpers.py`, and additions to
    `tests/test_{sequence,paged_attention,package}.py`. The PR changed 29 files, 8766 lines added
    and 28 removed. Files outside the roadmap row, and why: `nanoserve/scheduler/request.py`
    (`check_stop` takes the EOS list; `mark_stop_string`), `nanoserve/attention/
    paged_attention.py` (`from_context_slots`, S03 to-do 3), `scripts/record_golden.py` (the
    recording must be reproducible), `Makefile` (`test-golden`), `tests/engine_helpers.py` (tiny
    checkpoints with a matching 97-id tokenizer), and the one-line type-hint change in
    `tests/model_helpers.py` (`PagedRunner` keys are `Hashable`).
  - Gates, all run on the Mac: `test_stops_on_any_eos_id` and `test_stop_string_across_deltas`
    (`tests/test_engine.py`), and the golden ids (`tests/test_golden.py`, `make test-golden`).
    Issue #10's three acceptance criteria are those three.
  - Reviews, all Opus at high effort. Tasks 1, 2, 3, 4, 6, 8, and 9 were clean at their first
    review. Tasks 5, 7, and 7b each had one Important finding and one fix round, then a clean
    re-review: Task 5, an MPS tolerance of 1e-5 where the measurement was exactly 0 (it is now
    `torch.equal`); Task 7, the Hugging Face oracle and the chunked-prefill test ran on a tied
    tiny Gemma that repeats one token (R4); Task 7b, no test pinned that healthy rows are
    re-sampled with their own generators after a fault. The whole-branch review (given only the
    diff, issue #10's criteria, and the Review Focus) found 0 Critical, 0 Important, and 9
    Minor, verdict merge. The fix wave (`4b4c863`) fixed minors 1, 2, 3, 5, 6, and 9; the
    scoped re-review found all six addressed. Minors 4, 7, and 8 were deferred (see the S07
    to-dos and rulings). The review's own checks: an 80-workload differential fuzz of batched
    against solo runs (greedy and seeded stochastic requests, stop strings, `ignore_eos`, pools of
    6 to 14 blocks, budgets of 3 to 9, `max_num_seqs` 1 to 5; 0 mismatches), and 12 random
    stop strings of 2 to 5 characters on real Qwen3 text (none leaked).
  - Mutants (each applied alone, seen failing, reverted), by task:
    - Task 1: 5, all killed (first list element only, `== last token`, `ignore_eos` not applied
      to the list, `mark_stop_string` leaving `length`, and overwriting an abort).
    - Task 2: 4, all killed on CPU and MPS (the first `q` slots, reversed sequence order, a slice
      one too wide, and one too narrow).
    - Task 3: 7 on the fixtures, all killed; one variant (the oracle reading row 0) is
      equivalent, because `logits_to_keep=1` leaves one row.
    - Task 4: 11 killed (no hold-back, no flush on `length`, matching in the delta only, matching
      before the flush text is added, stop not beating `length`, first stop instead of leftmost,
      `fail` emitting held text, the stop token decoded, no flush after a match, the shortest
      hold, `record_finish` removed). One survives as an equivalent mutant: holding a suffix
      that equals a whole stop string (`<=` for `<`), because such a suffix is already a match
      and is cut before the hold length is computed.
    - Task 5: 8 killed, plus 3 in the fix round (row offset from sampling lengths only, the
      `num_tokens` check removed, every sequence sampled).
    - Task 6: 12 killed (tokenizer EOS, first EOS id only, `if seed:`, a generator rebuilt per
      call, processor registered before the scheduler, abort without releasing the generator or
      the processor state, `max_model_len` unchecked, no vocabulary check, encode without special
      tokens, the caller's config mutated, the budget constant read at import).
    - Task 7: 7 killed (advance skipped for non-sampling rows, `free_finished` missing, advance
      before execute, tokenizer EOS only, first EOS id only, stop token text emitted, `sample`
      with no rows). The fix round added two sliding-window mutants against the Gemma oracle and
      chunked tests (window `None` on every layer; the window mask using the chunk-local row
      index): both fail the Gemma tests.
    - Task 7b: 13 killed with no survivor (no `free_finished`; no generator release on finish,
      failure, and abort; no processor cleanup on abort; the advance loop not skipping aborted
      rows; healthy rows dropped; token appended before the fault check; `isfinite(x).all(-1)`;
      `if seed:` for the engine and for the request; a failed request left in `_seqs` or not
      aborted in the scheduler). The fix round added two (healthy rows re-sampled with the shared
      generator, or with a misaligned generator list), both killed by
      `test_healthy_rows_are_resampled_with_their_own_generators`.
    - Task 8: 4 killed (finish-order results, text from `decode(output_ids)`, no rollback on a
      failed add, raising before draining; the last survived a first draft of its test).
    - Task 9: 3 killed (one id changed in a golden file; Gemma recorded with a doubled BOS; the
      recorder stopping on the tokenizer EOS only). The third survived its first test, which
      checked only the fresh engine run, so the test now checks the stored case too.
    - Cleanup pass: 15 killed (a wrong printable range, `itemsize` hard-coded, a conditional
      `kv_budget_bytes` field, the abort wrapper removed, generators keyed by seed, four fuzz
      mutants, and six recorder and golden-test mutants).
    - Fix wave: 2 killed (the processor decoding an EOS token; `step` not releasing a finished
      request's generator). The whole-branch review ran its own in a scratch copy: processor
      given only the first EOS id, the tokenizer EOS added to the list, no hold-back, held text
      dropped at finish, and the shared-generator re-sample.
  - The CPU tiny-model fuzz in the repo: `test_step_protocol_no_hang_fuzz` runs 30 seeded cases
    (aborts, one NaN row, a step cap of 400, block accounting after every step); the stop-string
    fuzz `test_stop_string_fuzz_with_stop_ids_and_held_chunks` runs 150 cases. A Task 4
    reviewer's own probe ran 5000 cases against the processor with 0 mismatches.
  - Model runner measurements (max absolute difference over the full vocabulary; 3 identical
    runs):

    | Against | CPU Qwen3 / Gemma | MPS Qwen3 / Gemma | Bound (CPU / MPS) |
    |---|---|---|---|
    | `PagedRunner` (a different block scatter) | 0 / 0 | 0 / 0 | `torch.equal` |
    | Hugging Face (FP32, eager, same device) | 1.8e-6 / 2.4e-6 | 3.1e-6 / 3.2e-6 | 3e-5 / 4e-5 |

    - The MPS file was run 8 times in all (3 measuring runs and 5 more in the fix round): every
      run was bit-equal to `PagedRunner`. The mixed batch is not bit-equal to Hugging Face on
      CPU, unlike the prefill-only cases of S05, so the CPU Hugging Face bound is not 0.
    - In the fix round, a CPU difference of up to 7.2e-7 appeared against `PagedRunner.step`
      for a non-sampling sequence between sampling ones, because `step` projects the chunk's
      row too (a 3-row head against a 2-row head). With the same head rows the difference is
      exactly 0, so that oracle projects the sampling rows only.
  - The HF oracle for the engine (tiny models, CPU FP32, `test_engine_matches_hf_greedy`): the
    smallest gap between the top-1 and top-2 logits along the greedy path over the oracle
    prompts is 0.0283 for Qwen3 and 0.0480 for the untied Gemma, so no rounding can flip a
    token; the three oracle prompts give 8, 7, and 6 distinct tokens (Qwen3) and 9, 7, and 8
    (Gemma) of 12, and the test asserts at least 6. The first gate prompts, on a tied Gemma,
    measured gaps of 0.0192 and 0.0764 and a Gemma that repeats one token: no tied checkpoint
    probed (0 of 600 runs) gave four distinct leading tokens, and the final review saw 0 of 24.
  - Golden ids (Qwen3-0.6B and Gemma 3 1B, CPU FP32 and MPS BF16). Every CPU case matches
    Hugging Face `generate(do_sample=False)` over its whole output, so `hf_match_len` is 24
    for both models (the shortest case is the Gemma chat, 16 ids). Block use in the recording:
    at most 72 blocks for Gemma and 33 for Qwen3 against a pool of 128, so nothing is
    preempted. MPS against CPU: the Gemma ids are identical in all six cases. Qwen3 departs at
    id 5 of `short-1` and at id 9 of `long-chunked` (BF16 against FP32); the review measured the
    FP32 top-1 to top-2 gaps at those two positions as 0.024 and 0.144, near-ties, so the
    departures are rounding and not an engine bug recorded into the MPS files. The other three
    Qwen3 cases are identical on both devices. Recording times (two engine runs plus Hugging
    Face on CPU): Qwen3 2.9 s and 2.4 s, then 4.1 s; Gemma 6.1 s and 4.2 s, then 6.6 s; MPS
    1.7 s and 1.5 s (Qwen3) and 2.2 s and 2.0 s (Gemma). The cleanup pass re-recorded both CPU
    files into a scratch directory with the final recorder (12.3 s and 21.7 s wall) and they
    were key-for-key identical to the committed ones, so the files were not re-recorded.
  - Python cost of the runner (not a measurement of this session's code on a GPU): a Task 5
    reviewer measured 0.41 ms per 2048-token context for rebuilding each sequence's context
    slots in Python every step.
  - Import time: `import nanoserve` takes about 1.35 s since `nanoserve/__init__.py` imports
    the engine (about 0.44 s `transformers`, 0.63 s `torch`; a Task 8 reviewer's measurement).
  - CI on PR #49 (the final state seen): `lint`, `test`, `readme`, and `gitleaks` green, and the
    `ci` and `secrets` runs on `main` after the merge succeeded. Not run in S07: CUDA, and BF16
    or FP16 on the real models outside the golden recordings.
- S10 merged as PR #59 (squash commit `fb11c31`, "feat: Triton paged-decode kernel and Kaggle T4
  runner (S10, #16) (#59)", merged 2026-12-30 after Sourav's "ok"; the PR text said `Closes #16`, so
  issue #16 is closed). The branch `feat/16-triton-decode` had 24 commits (`gh pr view 59`); the
  squash is 43 files, 6769 insertions and 242 deletions (`git diff --shortstat` of `fb11c31~1` to
  `fb11c31`, measured for this close-out). It added:
  - The kernel, `nanoserve/attention/triton_paged.py`: `paged_attention_triton`, one Triton program
    per (sequence, KV head) that walks the sequence's block table and loads a whole KV block with
    one masked load, handles the grouped-query mapping and the sliding window, keeps an online
    softmax in float32, and computes slot offsets in int64. A step in which any sequence carries
    more than one token runs `paged_attention_reference` unchanged (the one designed fallback).
    Triton is imported on the first launch, never at import.
  - The wiring: `attention_backend="triton"` now builds on a CUDA host with Triton
    (`_check_attention_backend(attention_backend, device)`, `PagedCausalLM._attention`), and
    `ModelRunner` passes `block_tables` and `seq_lens` (`build_block_tables`) on that backend only.
  - The runner: `scripts/kaggle_run.py` (with `scripts/kaggle_probe.py` and
    `scripts/kaggle_link_gemma.py`, which run inside the kernel), the four `make kaggle-*` targets,
    the README "Kaggle (free T4, CUDA)" subsection, `KAGGLE_USERNAME` in `.env.example`, and one
    narrow `.gitleaks.toml` allowlist for the Gemma sha256 manifest lines.
  - The tests: `tests/test_triton_paged.py`, `test_cuda_engine.py`, `test_cuda_parity.py`,
    `test_attention_backend.py`, `test_tolerance_tables.py`, `test_kaggle_run.py`,
    `test_kaggle_probe.py` and `test_kaggle_link_gemma.py`; the helpers `tests/cuda_helpers.py` and
    `tests/t4_helpers.py`; `NANOSERVE_REQUIRE_CUDA` in `tests/conftest.py`; a `cuda` parameter on the
    sampler tests' `device` fixture; and additions to `tests/test_{golden,model_runner,imports,
    conftest_markers,config,smoke,qwen3,gemma3,paged_attention}.py`, `tests/golden_helpers.py` and
    `tests/paged_helpers.py`.
  - The T4 golden ids, `tests/golden/Qwen__Qwen3-0.6B.cuda.float16.json` and
    `tests/golden/google__gemma-3-1b-it.cuda.float16.json`, recorded with the reference backend by
    `scripts/record_golden.py --device cuda --dtype float16` (`--dtype` is new; the CPU and MPS
    files did not change). Each file has an `env` entry.
  - `scripts/smoke.sh` reads `NANOSERVE_DEVICE` and `NANOSERVE_ATTENTION_BACKEND`, so the tiny smoke
    runs on CUDA with the Triton backend.
  - The plan, `docs/superpowers/plans/2026-12-07-s10-triton-kaggle.md`.
- PR #60 (the S10 close-out, branch `docs/16-s10-close-out`, cut from `main` at `fb11c31`, `Refs
  #16`) rewrote this file, filled in the plan's Outcome note and set S10 to done in
  `docs/progress.yml`; it merged as `c8fffed`.
- PR #57 (S09's second PR) merged as `01f2a33`. PR #58, which moves the links to the new repository
  address, was still open when this file was written, so S10's own lines keep the links that `main`
  has: the repository is now `daharalabs/nanoserve` (the old address redirects), while the README
  links and `REPO_URL` in `scripts/kaggle_run.py` still say `sourav-dhar/nanoserve` (risk 38).
- Open issues after S10: not re-counted for this close-out (no `gh issue list` was run). Issue #16
  is closed by PR #59; #13 was to close with PR #57 (its plan gave it `Closes #13`). The next ones
  are #14, #15 and #18 (S11, derived from the row rule).
- S11 merged as five PRs, all squash-merged after Sourav's per-PR approval (the merge times are
  `gh pr view` `mergedAt`, UTC; file and line counts are `git diff --shortstat` of each squash against
  its parent, measured for this close-out). Issues #14, #15 and #18 are closed (checked with `gh
  issue list`; #17, S12's, and #19 and #20, S13's, are open). The plan is
  `docs/superpowers/plans/2026-12-30-s11-container-modal-baseline.md`.
  - PR #61 (`8839a62`, 2026-12-31T13:48:59Z, `Refs #18`), "docs: README at the project's stage, S11 plan,
    first results GIF (S11)": the README text brought up to S10, the plan, and a first results GIF
    recorded from the committed Apple M6 JSON (`docs/media/tapes/results-mac.tape`). 5 files, 213
    insertions and 13 deletions.
  - PR #62 (`17f8a44`, 2026-12-31T20:33:36Z, closed #15), "feat: container files with a pinned vLLM image
    (S11, #15)": `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `bench/pins.py`,
    `tests/test_container.py`, the `docker` CI job, `make docker-build` and `make docker-config`. 7
    files, 481 insertions and 1 deletion.
  - PR #63 (`e8cb063`, 2027-01-02T06:59:13Z, `Refs #14`), "feat: engine-agnostic benchmark harness, vLLM
    runner, Modal helpers (S11, #14)": `bench/sweep.py` and `bench/run_ours.py` take an engine, a hardware
    label, an injected stamp, a checkpoint and `--resume`; `bench/workloads/fixed_len.py`;
    `bench/run_vllm.py`; `bench/modal_helpers.py` (the rate card, the spend ledger, the cap, the
    sweep plans, `orchestrate`); `scripts/repo_url.py` (risk 38); `headline_ratio` compares
    `client_settings`; the bfloat16 CUDA cases in measurement mode. 28 files, 6639 insertions and 182
    deletions; 12 commits on the branch.
  - PR #65 (`fc96363`, 2027-01-02T10:39:16Z, closed #14), "feat: Modal benchmark runner with a spend cap,
    preflight and dry run (S11, #14)": `bench/modal_app.py`, `scripts/render_modal_image.py`, the pinned
    bfloat16 tolerances (`tests/test_triton_paged.py`, `tests/test_cuda_parity.py`,
    `tests/test_tolerance_tables.py`), and the reported plan of 100 requests per point. It carries the
    evidence of the preflight and the dry run (visits A and B). 10 files, 4333 insertions and 52
    deletions.
  - PR #66 (`46a6b53`, 2027-01-02T12:05:38Z, closed #18), "feat: first A100 baseline, generated RESULTS.md
    and plot (S11, #18)": the results generator (`render_results_md` in `bench/report.py`), the plot
    (`bench/plot.py`), `scripts/make_results.py`, `make results` and `make results-check` (the latter
    inside `make check`), the CI `results` job, the four A100 result files in `bench/results/`,
    `docs/RESULTS.md`, `docs/figures/results.svg`, the README status, results and Reproduce
    sections, and `docs/media/results.gif`. 21 files, 5815 insertions and 50 deletions. All CI
    checks were green on it (`lint`, `gitleaks`, `test`, `readme`, `results`, `docker`;
    CodeRabbit skipped), so the SVG built on the Mac is byte-identical to the one built on the
    Linux runner: the plan's fallback (D16, drop the SVG from the byte check) was not needed.
  - PR #64 (`f6ccc0e`, "docs: link the lab website") merged between #63 and #65 and is not part of
    S11.
  - Measured result, from `docs/RESULTS.md` (one Modal A100-SXM4-40GB, Qwen3-0.6B, both engines in
    one container, label `reported-fc963630c7-20270102T104003Z`, commit `fc96363` from a clean
    `main`). ShareGPT (the headline): nanoserve 539.0 output tok/s at 16 req/s (p95 TTFT 1659.3
    ms) against vLLM 0.36.0 at 5982.1 tok/s at inf req/s (p95 TTFT 382.8 ms): 9.0%. Fixed length
    (213 prompt and 219 output tokens): 918.0 tok/s at 16 req/s (p95 TTFT 1697.4 ms) against
    13605.0 at inf (p95 TTFT 294.2 ms): 6.7%. The SLO is p95 TTFT at or below 2000 ms. Both ratios
    are upper bounds for the sweep: vLLM's p95 TTFT was at most 382.8 ms at every rate, so its best
    point within the SLO is the highest rate swept, a 100-request burst that lasted 3.26 s
    (ShareGPT) and 1.61 s (fixed length); the throughput vLLM sustains at the 2000 ms limit was not
    measured. nanoserve's p95 TTFT at inf was 2313.2 ms and 2539.2 ms, over the limit, so 16 req/s
    is its best point. The peaks are 634.6 and 1244.3 tok/s for nanoserve and 5982.1 and 13605.0
    for vLLM. Every point of both engines has 100 of 100 requests ok. No cause for the gap is
    established: no profile was taken (S13 measures it).
  - The repository description was updated on 2027-01-02, after Sourav's "please proceed with your
    recommendations" (risk 8): "A small LLM inference engine with a paged KV cache and continuous
    batching, an OpenAI-compatible server and a benchmark harness. First A100 baseline: 9.0% of
    vLLM's throughput on ShareGPT (Qwen3-0.6B), an upper bound for that sweep." (`gh repo view`.)
    No `v0.1.0` tag was made (S12 owns the release). The repository is now
    `dahara-ai-labs/nanoserve`; `origin` in this checkout still reads `sourav-dhar/nanoserve`, and
    the old address redirects.
- This PR (the S11 close-out, branch `docs/11-s11-close-out`, cut from `main` at `46a6b53`, `Refs
  #18`, expected number #67) rewrites this file, fills in the plan's Outcome note, sets S11's `prs`
  to `[61, 62, 63, 65, 66, 67]` in `docs/progress.yml`, and adds the note that the Modal profile of
  the design (`sanitdhar`) is superseded in the design, the roadmap and `.env.example`. Merging it
  is Sourav's call and has not been asked yet (an earlier approval never carries over).
- PR #58 (links to the new repository address) is still open and is stale: it points at
  `daharalabs`, and the repository is now `dahara-ai-labs/nanoserve`. The README links, the
  generated README table and `scripts/readme_sync.REPO` still say `sourav-dhar/nanoserve` (risk 38).
- Open issues after S11 (`gh issue list`, 2027-01-02): #17 (S12 Docs), #19 and #20 (S13) and the
  later sessions' issues; #13 to #16 and #18 are closed.
- S08 evidence, from the session ledger, the task, fix-wave, and gates reports, the two PR
  reviews, and my own CI-log reads for this close-out (Apple M6, torch 2.15.0, transformers
  5.22.2; the Linux CI runner runs the tiny-checkpoint tests only). The ledger and reports live in
  `.superpowers/sdd/2026-12-05-s08-server/` and are not committed.
  - What merged, by PR. PR #51: `nanoserve/engine/async_engine.py` and `errors.py` (new);
    `nanoserve/server/{__init__,protocol,api}.py` (new); `nanoserve/engine/__init__.py` (exports);
    `nanoserve/tokenizer.py` (`chat_template_kwargs`, `RESERVED_TEMPLATE_KWARGS`);
    `nanoserve/engine/llm_engine.py` (`LLM.chat(..., chat_template_kwargs)`, `EngineError.texts`);
    `pyproject.toml` (`faulthandler_timeout = 120`, an ini option, `uv.lock` unchanged); `Makefile`
    (`test-server`); the README "Serve it" section; the tests `tests/test_{async_engine,
    server_protocol,server,server_disconnect,server_mps,server_real}.py`, additions to
    `tests/test_{tokenizer,llm,golden}.py` and `tests/tiny_tokenizer.py`, and the helper modules
    `tests/server_helpers.py` and `tests/golden_helpers.py`. PR #52: `examples/{__init__,
    offline_generate,serve,stream_client}.py`, `scripts/{smoke.sh,smoke_check.py,
    make_tiny_checkpoint.py}`, `docs/media/tapes/stream.tape`, `docs/media/stream.gif`,
    `Makefile` (`smoke`, `smoke-tiny`, `demo`), the README, and `tests/test_examples.py` and
    `tests/test_smoke.py`. Files outside the roadmap row's list, and why: `async_engine.py` and
    `errors.py` (the roadmap's cross-session list names `nanoserve.engine.AsyncEngine`), the
    `tokenizer.py` and `llm_engine.py` one-parameter changes (the server's chat path needs them),
    `scripts/make_tiny_checkpoint.py` (the smoke script needs a CPU-tiny checkpoint and the writer
    lives in `tests/`), `tests/golden_helpers.py` (shared by the golden and server tests),
    `pyproject.toml` (a hang prints every thread's traceback after 120 s).
  - Gates, as the issues state them (all run on the Mac): issue #11, the engine loop runs off the
    event loop (`test_event_loop_is_not_blocked_by_a_step`, `test_engine_runs_off_the_loop_thread`),
    `test_disconnect_frees_blocks` (`tests/test_server_disconnect.py`, with a real-socket variant),
    `test_include_usage_exact` (four cases against an engine oracle), and `tests/test_server.py`
    covers stream, non-stream, chat, disconnect, and abort; an oversize request is a 400 at
    admission even with `stream: true` (`test_oversize_is_400_even_when_streaming`). Issue #12:
    the smoke passes on MPS (the controller's and the author's hand runs, SMOKE OK), and with the
    tiny model in CI (`tests/test_smoke.py::test_smoke_tiny_passes`, in the required `test` job);
    the demo GIF is in the README.
  - Mutants (each applied alone, seen failing, reverted), by task, from the task reports (counts
    are the table rows of each report; a row can hold more than one change):
    - Task 1 (protocol): 21 killed (ledger; 19 table rows), among them the `n` check dropped
      (`test_unsupported_fields_are_rejected`), the `max_tokens` default 16, `temperature` 0.7, and
      `top_p` 0.9 (`test_n_two_is_rejected_and_n_one_accepted`), `top_k` 0 not mapped
      (`test_top_k_zero_means_disabled`), `stop` string not wrapped (`test_stop_str_or_list`), a
      bool counted as a number (`test_a_bool_is_not_a_numeric_default`), the `guided_` prefix
      dropped, `stream_options` without `stream` allowed, an empty prompt list allowed, usage key
      never written or never excluded (`test_chunk_serialises_choices_empty_with_usage`,
      `test_chunk_usage_null_or_absent_on_request`), `extra="forbid"`. Fix round 1: 7 rows (8
      changes) killed, among them "the message names only the first field"
      (`test_all_offending_fields_are_named`) and "any string accepted for `tool_choice`"
      (`test_unsupported_fields_are_rejected[function_call-completion]`).
    - Task 2 (`chat_template_kwargs`): 6 killed (kwargs not forwarded, reserved keys pass,
    `LLM.chat`
      drops them, no upfront validation, non-dict accepted, `add_generation_prompt` not
      reserved; killers `test_template_kwargs_reach_the_template`,
      `test_reserved_template_kwargs_raise`, `test_template_kwargs_must_be_a_dict`,
      `test_llm_chat_rejects_bad_template_kwargs_before_queuing`; M4 survived until the empty-batch
      case was added). Fix round 1: 4 killed (constant missing `padding`, post-check removed,
      str-key
      check removed, post-check accepting a bool). Fix round 2: 3 killed (`self` dropped from the
      constant, `TypeError` wrapping removed, wrapped without client kwargs).
    - Task 3 (`AsyncEngine`): 14 killed and 1 checked by inspection only (`_closed` set outside the
      lock, timing-dependent): abort applied on the loop thread and drain only when idle
      (`test_abort_is_applied_between_steps`), cancelled submit not aborted, two variants
      (`test_cancelled_submit_leaks_nothing`), encode or template rendering on the loop
      (`test_engine_runs_off_the_loop_thread`), partial submit not rolled back
      (`test_submit_is_atomic`), iterator `finally` without abort
      (`test_early_exit_of_the_iterator_aborts`), failure not delivered, two variants
      (`test_engine_failure_ends_every_stream`), abort not ending the stream
      (`test_abort_ends_the_stream`), dispatch to a closed loop
      (`test_closed_loop_aborts_requests`),
      stop not ending streams (`test_stop_ends_streams_and_rejects_submits`), `steps_started` bumped
      after the step. Fix round 1: 10 killed (no `_closed` check in submit or call
      `test_pending_submit_fails_on_clean_stop`, the rest of the batch or the current command not
      failed `test_base_exception_in_a_command_fails_the_rest_of_the_batch`, R5 reverted, lost
      abort `test_random_interleavings_leak_nothing[0]`, abort not reaching the engine, template
      error unmapped `test_template_error_is_an_invalid_request`, `chat_template_kwargs` with a
      prompt `test_request_spec_template_kwargs_need_messages`, and a hard-timeout case).
    - Task 4 (the app): 22 killed, 1 survivor that is an equivalent mutant (`reason =
      output.finish_reason` for non-final outputs, already None). Among them: `n` ignored
      (`test_validation_error_names_the_field`), the response created before `submit` returned
      (`test_oversize_is_400_even_when_streaming`), usage by re-encoding or from the first prompt
      only (`test_chat_non_stream`, `test_include_usage_exact[list]`), a role-only first chunk or
      the role on every chunk (`test_stream_event_shape`), empty-delta chunks
      (`test_stop_string_across_chunks`), `InvalidRequestError` or `RequestValidationError`
      unmapped, a bare `ValueError` mapped to 400 (`test_internal_bug_is_500_not_400`),
      `on_event` used (`test_no_on_event_handlers`), model check removed
      (`test_unknown_model_is_404`), `/health` ignoring `is_alive`
      (`test_health_503_when_engine_dead`),
      error finish ignored, `[DONE]` dropped, `completion_tokens` as `max` or off by one.
    - Task 5 (disconnect): 4 killed: the `finally` abort of `GroupStreamingResponse` removed
      (`test_abort_before_first_chunk[send-raises-2.4]` and four cases of
      `test_group_streaming_response_aborts_and_closes`), the non-stream disconnect race dropped
      (`test_nonstream_disconnect_aborts`), the abort applied only on the next client message (all
      the disconnect tests and 11 in `test_async_engine.py`), and fix (a) reverted
      (`test_nonstream_receive_error_is_a_500_and_aborts`; RED was a false 499).
    - Task 6 (MPS and real model): 4 killed (stream drops the finished chunk, the template kwargs
      dropped, `completion_tokens - 1`, `_abort_group` returning at once) and 1 survivor by design:
      removing only `self.group.abort()` in `GroupStreamingResponse.__call__` is not caught where
      the body iterator has started, because `RequestGroup.__aiter__`'s own `finally` aborts too.
    - Task 7a (cleanup pass): 8 killed (T1 message without the field name; T4's old wording, the
      stream that keeps going after an error, `_gather` skipping an error finish, `headers=None`
      on the 405, the unfinished-index check removed; T5's `GroupStreamingResponse` swallowing
      `ClientDisconnect`, T6's constant `new_id`). Two of them (T5 item 8 and T6 item 5) survived
      the OLD tests and are killed by the new ones.
    - Task 7b: 1 killed (the `EngineError.texts` list built in finish order instead of prompt order:
      `test_generate_error_carries_the_finished_texts`).
    - PR 1 fix wave (`d36aefa`): 8 killed (a dropped table entry, the dropped `structured_` prefix,
      the dropped `continuous_usage_stats` check, a null prefixed key rejected again,
      a dropped chat-only entry, `skip_special_tokens` accepting false, the empty-prompt pre-check,
      and an HTTP-only case), by `test_the_probe_tables_cover_the_whole_rejected_table`,
      `test_defaults_pass_the_rejected_table`,
      `test_empty_prompt_message_names_prompt_not_token_ids`
      and others.
    - Task 9 (stream client): 5 killed (ignoring `[DONE]`, printing the raw line, swallowing a
      non-200, `serve.py` forgetting `PORT`, not sending `stream_options`). Task 12a added 7 (the
      `InvalidURL` catch, the event-object check, the `choices` check, the usage `.get` guard,
      `return` at `[DONE]` turned into `continue`, a fallback model name, the client ignoring
      `TIMEOUT`).
    - Task 10 (smoke script): 4 killed (server never started, usage check removed in
      `check_stream`, the EXIT trap removed, the process-exit test removed from the health wait).
      Task 12a added 4 (the harness killing only bash on a timeout, a tick-counting health loop,
      `kill -9` replaced by `true`, the relative `MODEL_ID` resolution disabled).
    - Task 11 (demo): none; it is a tape and a GIF, with no code to break (the whole-branch review
      covered it).
    - PR 2 fix wave (`757bd8e`, `8b20ddc`, `dc1aca9`): 11 killed (the server log tail removed from
      `fail`, an `if false` in `fail`, the role check and the `object` check of the chat stream
      check, the chat stream checked without `--chat`, `check_chat` accepting empty content,
      `check_stream` accepting no text, three stream-client checks, and the EXIT trap replaced by
      an INT trap for the script-alone signal tests). It also found that
      `test_smoke_fails_when_the_server_dies` was vacuous (the echoed "server command" line
      satisfied it) and tightened it.
  - Probes and measurements, from the plan review, the task and final reviews, and the hand runs:
    - Plan probes (Task 0): `httpx.ASGITransport` buffers the whole response; uvicorn 0.55 passes
      ASGI `spec_version` 2.3 and takes the `listen_for_disconnect` path; a NaN in a JSON body
      parses; the Starlette paths are as the plan assumed. A real uvicorn socket test asserts the
      `spec_version` it sees is "2.3", so the premise is checked.
    - Disconnect probes under uvicorn (PR 1 review): `abort_request` returned True about one step
      after the close for a mid-stream, a before-first-chunk, a non-stream list, a non-stream chat,
      and a chat stream, and the pool was back to 40 of 40 blocks each time. A stress probe (6
      seeds by 60 clients, with cuts, cancellations, oversize prompts, and a mid-run `aclose`) and
      a real-socket fuzz of 80 concurrent requests (24 raw-socket disconnects) ended drained, with
      clean `[DONE]`s.
    - Prompt cost (PR 1 review, risk 18): the Qwen3 tokenizer took 1.57 s on a 10 MB prompt and
      0.14 s on 1 MB, and `_Submit` tokenizes every prompt of a list on the engine thread in one
      command.
    - Hand run of "Serve it" (Task 7b report; `MODEL_ID=./models/Qwen__Qwen3-0.6B`, MPS, bfloat16,
      `max_model_len` 40960, 1053 KV blocks in `engine_ready`): `GET /health` gave
      `{"status":"ok","model":"./models/Qwen__Qwen3-0.6B"}`; a completion of "The capital of
      France is" (16 tokens, temperature 0) gave `usage` 5/16/21; a chat with
      `chat_template_kwargs {"enable_thinking": false}` gave "Hello!" with `usage` 18/3/21 (3 is
      "Hello", "!" and the end token, so `completion_tokens` counts the ending token), and without
      it the reply began `<think>\nOkay, the user wants me to say hello ...` with a prompt length
      of 14; a stream with `include_usage` gave a usage chunk of 5/6/11 before `[DONE]`; the
      oversize request was a 400 with "request 'async-5' is too large: prompt (1) + max_tokens
      (100000) = 100001 exceeds max_model_len (40960)"; `model: "gpt-4o"` was a 404
      `model_not_found`; `n: 2` was a 400 with `param` `n`; a seeded request (seed 7,
      temperature 1.0) run twice on an idle server gave the same text. The README states no
      throughput or latency number.
    - The PR 2 gate stream check (`MODEL_ID=./models/Qwen__Qwen3-0.6B make smoke`): usage
      `prompt_tokens=11 completion_tokens=16 total_tokens=27`.
    - The demo GIF (Task 11 and the fix wave): 1200 by 600, Menlo 18, Catppuccin Mocha, 25 fps,
      port 8765, Qwen3-0.6B on MPS; after the fix wave 117931 bytes (115 KB), 315 frames, 12.6 s.
      The PR 2 fix-wave implementer extracted the frames of the final GIF with ffmpeg and read
      them (`pr2-fix-wave-report.md`): the typed command, the reply growing over several frames,
      the final reply and `usage: prompt_tokens=23 completion_tokens=28 total_tokens=51`; no
      username, home path, hostname, secret, or timing figure. Earlier looks: the controller
      read the last frame of the first recording (Task 11), and the PR 2 reviewer read frames of
      the pre-fix-wave GIF. The reply wraps mid-word at the
      right edge ("needed f" / "or retrieving") and is sampled at temperature 0.7, so a re-record
      changes the text. The tape now refuses to record over a stale server on port 8765
      (`PORT_BUSY`, proven by hand with a listener there) and cleans up on failure.
  - The flaky CI test (risk 17), from the CI logs (read for this close-out with `gh run view
    <id> --attempt 1 --log-failed`): `tests/test_model_runner.py::
    test_runner_matches_paged_runner_and_hf[qwen3]` failed with `AssertionError:
    7.152557373046875e-07` and `[gemma3]` with `9.5367431640625e-07` (line 182, `assert_close(
    out.logits[row], expected[seq_id], VS_PAGED[device])`, with `VS_PAGED = {"cpu": 0, "mps":
    0}`, so an exact `torch.equal` of the runner against `PagedRunner`) on three runs, each with
    the same two differences and nothing else failing: run 47502224793 at `4070a31` (PR #51's
    first CI, a commit that only added the plan file, so it changes no code; 2 failed, 1655
    passed, 6 skipped, 317 deselected in 26.56 s), run 47518751364 at `69cb5f4` (PR #52, attempt 1;
    2 failed, 2041 passed, 6 skipped), and run 47514496642 at `93d074c` (the push CI on `main`
    after PR #51 merged; attempt 1; 2 failed, 1952 passed, 6 skipped). The same commit passed on
    a re-run at `69cb5f4` and `93d074c` (the latter: 1954 passed, 6 skipped in 45.75 s), and the
    S07 merge (`c05b735`), `59008a1`, `601257e`, `844445f`, `dc1aca9`, and `main` at `b4170ab`
    passed first time (attempt 1). The
    PR 2 review called this a flaky S07 test on heterogeneous runner CPUs; that is a reading of
    the evidence, not a proof. What is proven here: the failure happens on a commit whose diff
    holds no code, and S08 changes no torch global state (the reviewer's grep was clean). No
    issue was opened (see the S08 to-dos).
  - CI on the S08 PRs (final states): PR #51 at `601257e`: `lint`, `test` (58 s), `readme`,
    `gitleaks` green; PR #52 at `dc1aca9`: all green; `main` at `93d074c` and `b4170ab`: green
    (`93d074c` after a re-run, see above). Job durations of the `test` job, from the run data
    (`gh run view <id> --json jobs`, started to completed): 41 s on `main` at `c05b735`, 49 s at
    `59008a1`, 58 s at `601257e` (PR 1's head), 1 min 42 s at `844445f`, 2 min 57 s at `dc1aca9`
    (PR 2's head; its pytest step alone was 157.89 s: 2082 passed, 6 skipped), and 3 min 22 s on
    `main` at `b4170ab` (pytest step 185.64 s, run 47524799914). The pytest step on `main` at
    `59008a1` was 31.38 s (1657 passed, 6
    skipped). Not run in S08: CUDA, Hub-id `make smoke` by hand, BF16 or FP16 on the real models
    outside the golden recordings, `make test-parity`.
- S09 evidence, from the session ledger (`.superpowers/sdd/2026-12-05-s09-bench/progress.md`, not
  committed; the authority for what happened), PR #56 and its review, the results file, and CI data
  read for this close-out. Machine: Apple M6, torch 2.15.0, transformers 5.22.2; the Linux CI runner
  runs the tiny-checkpoint tests only. Every number below is quoted from one of those sources;
  derived arithmetic is labelled.
  - Tasks, commits, tests, and mutants (from the ledger; each mutant was applied alone, seen
    failing, and reverted; the ledger's counts are quoted, not recounted). Task 1 (`git_state`, the
    stamp keys) `7059a6c`: 9 tests, 4 mutants killed; fix round `b9d465f`. Task 2 (preemption and
    discarded-token counters, `LLMEngine.stats`) `a51cca9`: 8 engine tests and 4 scheduler tests,
    golden 12 passed unchanged, MPS 282 passed, 6 mutants killed. Task 3 (`AsyncEngine.stats`,
    `engine_info`, `/health`) `a599c8c`: 7 tests including an extra command-batch test, the full CPU
    suite 2119 passed, `smoke-tiny` OK, `test-server` 3 passed, 5 mutants killed (one needed a 0.3 s
    slow-stats wrapper); fix round `c3f8fff`, with the barrier proven by a 50 ms sleep (the test
    passes with the barrier and fails without it). Task 4 (`bench/metrics.py`) `7681cb7`: 33 tests,
    the percentile against numpy measured at 4.5e-13 (bound 5e-12, S04 rule R11), 5 mutants; fix
    round `319b8cf`: 41 tests, RED shown. Task 5 (`bench/workloads/sharegpt.py`) `a32d2b5`: 16
    tests, fixture 16.7 KB, 5 mutants, the sha256 computed twice on a real run (noted); fix round
    `68b2e54`: 5 mutants killed, fixture 17.5 KB. Task 6 (`bench/harness.py`) `0755b4f`: 24 tests in
    about 8.3 s (6 runs, no flake), 5 mutants including the absolute schedule; fix round `30b08bd`:
    29 tests in 9.8 s (3 runs, no flake), the timeout and parser mutants die. Task 8
    (`bench/report.py`, the README section) `f1a0e5f`: 121 tests in report and readme_sync, the
    expected markdown written by hand and matched on the first run, the README diff the Source cell
    only, 5 mutants; fix round `50cbe4f`: 177 tests across report, readme_sync and sweep, RED shown
    for items 1, 3, 4, 6, 7, README unchanged. Task 7 (`bench/sweep.py`, `bench/run_ours.py`)
    `5431d16`: 36 tests in about 14 s, `make bench-tiny` about 5 s and rendered through the report,
    7 mutants; fix round 1 `a486471`: 200 tests, RED shown for items 1, 4, 10; fix round 2
    `b873ba6`: 69 tests in `test_sweep.py` (36.7 s), the signal tests stable over 3 runs. Task 9a
    `5f81725` (the README "Benchmark it" section, about 88 lines, and `docs/progress.yml` S09 in
    progress), Task 9b `53aff56` (the cleanup pass and the gates). PR fix wave `9079374` and
    `ebf213c`, then `457cab7`. The plan amendments went in as `8b25208` (Task 6 review) and
    `73b089b` (Task 8 review) on the PR branch; all of these are inside the squash commit `642c9c4`.
  - The whole-branch review's Critical (PR #56, comment "Automated review (Claude Opus)"): on Linux,
    a second signal during teardown could stop the run before it sent SIGKILL to the server, and CI
    failed on it (`test_a_second_signal_during_teardown_still_kills_the_server[term-term]` and
    `[hup-int]`, run 47543567794). The reviewer reproduced it in `python:3.12-slim`: importing
    `bench.run_ours` takes the process from 1 to 12 OS threads (torch), `pthread_sigmask` blocks
    only the calling thread, and Linux delivers the second signal to an unblocked thread. The fix
    (`9079374`) swaps the stop-signal handlers to `SIG_IGN` for the whole teardown instead of
    masking; the ledger records the Linux container failing before and passing after, and 36 of 36
    double-signal probes clean on Linux and Mac in the re-review. The earlier Task 7 rounds had
    found the same family twice on the Mac (SIGHUP left the server alive, measured; a second signal
    during teardown leaked it, reproduced).
  - Pilot (ledger; 20 requests per point, rates 1 and inf, output to `artifacts/pilot`, from clean
    `main` at `642c9c4`, stamp clean; 5 min 55 s wall). Rate 1: 20 of 20 ok, 28.02 tok/s, p95 TTFT
    1104 ms, TPOT p50 334 ms, 156.6 s. Rate inf: 20 of 20 ok, 25.01 tok/s, p95 TTFT 2473 ms, TPOT
    p50 682 ms, 160.5 s. `num_running_max` 13/20 (the ledger's notation, read as the rate-1 and the
    inf point), KV pool max 27.6% (the ledger gives one figure), 0 preemptions, about 200 to 220
    completion tokens per request. The ledger's reading: throughput does not rise with concurrency,
    and rate 1 already saturates. That is why the real run uses rates below 1 and inf.
  - The real run (ledger and the results file; started 2026-12-06T06:47:56Z; 81.7 min wall by the
    ledger; the four points' `duration_s` add to 4785.5 s, 79.76 min, derived, the rest being
    startup and warmup; from clean `main` at `642c9c4`, `git_dirty` false, under `caffeinate`; 100
    requests per point, rates `0.05,0.1,0.2,inf`, seed 0, warmup 4, SLO TTFT 2000 ms and TPOT 200
    ms, request timeout 600 s). Values are the JSON's, in the JSON's units (`kv_pool_used_max` is a
    fraction). The TTFT, TPOT and E2E percentiles are over ok requests (D8), so the inf row's are
    over its 43:

    | Rate (req/s) | ok / failed | Out tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | `num_running_max` | `kv_pool_used_max` | Preemptions | Discarded tokens | `duration_s` |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 0.05 | 100 / 0 | 8.766 | 194.734 | 1366.486 | 35.341 | 137.004 | 4.0 | 0.113 | 0 | 0 | 2381.334 |
    | 0.1 | 100 / 0 | 19.619 | 106.677 | 471.64 | 28.521 | 50.919 | 4.0 | 0.107 | 0 | 0 | 1199.446 |
    | 0.2 | 100 / 0 | 35.183 | 81.378 | 253.732 | 32.729 | 57.755 | 5.0 | 0.123 | 0 | 0 | 604.69 |
    | inf | 43 / 57 (all `timeout`) | 2.97 | 9934.453 | 64857.143 | 5106.649 | 5596.59 | 93.0 | 1.0 | 4 | 883 | 600.03 |

  - More of the same points (JSON values). `goodput` (req/s): 0.041, 0.083, 0.165, 0.0.
    `request_throughput` (req/s): 0.042, 0.083, 0.165, 0.072. Tokens (prompt / completion, ok
    requests): 25089 / 20875, 18488 / 23532, 20194 / 21275, 12269 / 1782. `kv_slot_utilization` max
    / mean: 1.0 / 0.966, 1.0 / 0.968, 1.0 / 0.966, 0.988 / 0.959. `kv_pool_used_mean`: 0.011, 0.015,
    0.022, 0.75. `inter_chunk_ms_p50` / p95: 33.289 / 161.466, 29.204 / 50.305, 30.496 / 56.343,
    4121.793 / 6597.186. `e2e_ms_p50`: 6266.514, 6178.581, 5524.643, 137847.673. `max_send_lag_ms`:
    11.669, 10.459, 6.096, 30.232 (a reading: the client sent on schedule even at inf).
    `health_samples`: 4807, 2421, 1223, 1193. Each point's `workload_sha256` is its own slice's (the
    four differ); the whole sample's is `b429ed3...` (full value in the JSON, 404 items, which is 4
    warmup plus 4 x 100, derived).
  - The headline in the JSON: `throughput_at_slo` is 35.183 output tok/s at 0.2 req/s with p95 TTFT
    253.732 ms, `next_rate` `"inf"`; `peak` is the same point. Conditions: Qwen3-0.6B
    (`./models/Qwen__Qwen3-0.6B`, labelled `Qwen/Qwen3-0.6B`) on the Apple M6 GPU (MPS), bfloat16,
    the reference attention backend, 1053 KV blocks, ShareGPT sampled with seed 0, greedy decoding
    with `ignore_eos`, p95 TTFT at most 2000 ms, no failed request. The inf point does not qualify
    for two reasons: 57 of its 100 requests timed out at 600 s, and its p95 TTFT is 64857.143 ms. So
    the headline is only as fine as the grid (D10): the best passing point is the last paced one,
    and nothing between 0.2 req/s and inf was run. The three paced points track their offered rate
    (output tok/s per offered req/s: 175.3, 196.2, 175.9, derived), as D10 says an open-loop point
    below saturation does.
  - The run's stamp (JSON `server` and `client_env`): `git_commit`
    `642c9c4ecafd101792b84786110fe3971eac95c6`, `git_dirty` false; `env`: chip Apple M6,
    `mps_available` true, `cuda_available` false, torch 2.15.0, transformers 5.22.2, Python 3.12.16,
    nanoserve 0.1.0.dev0, platform macOS-27.2.1-arm64-arm-64bit; `engine`: device mps, dtype
    `torch.bfloat16`, `attention_backend` reference, `block_size` 16, `max_num_seqs` 128,
    `max_num_batched_tokens` 8192, `max_model_len` 40960, `gpu_memory_utilization` 0.9,
    `num_kv_blocks` 1053, `kv_budget_bytes` 2147483648, `enable_preemption` true, `preemption_mode`
    recompute, `seed` 0. Derived check of the pool: 2 x 28 layers x 8 KV heads x 128 x 2 bytes is
    114688 bytes per token, 1835008 per block of 16, and 2147483648 x 0.9 / 1835008 is 1053.3, so
    1053 (28 layers and 8 KV heads from `FACTS.md` section 1, `head_dim` 128 from the local
    `models/Qwen__Qwen3-0.6B/config.json`, read for this close-out). `client_env`: Python 3.12.16,
    httpx 0.29.0, the same commit and `git_dirty` false; `client_settings`: `health_interval_s` 0.5,
    `request_timeout_s` 600.0; `server_env_overrides` `{}` (no `NANOSERVE_*` variable set).
    `workload`: dataset `anon8231489123/ShareGPT_Vicuna_unfiltered`, file
    `ShareGPT_V3_unfiltered_cleaned_split.json`, revision
    `192ab2185289094fc556ec8ce5ce1e8e587154ca`, `file_sha256`
    `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`, `verified` true, filters
    `min_len` 4, `max_prompt_len` 1024, `max_total_len` 2048, `num_items` 404. `request`: endpoint
    `/v1/completions`, `ignore_eos` true, `temperature` 0.0.
  - Preemption waste (S06 to-do 6, risk 12; the point deltas in the JSON): 4 preemptions and 883
    discarded tokens at inf, 0 and 0 at the three paced points; the pilot also had 0 preemptions
    (ledger). That is 220.75 discarded tokens per preemption at inf (derived). The scheduler was not
    changed, as D15 says: the waste is reported, not tuned away. These counters do not separate out
    the risk 12 mechanism (a preempted sequence re-admitted with a partial chunk and evicted again),
    so this run neither shows nor rules it out.
  - The ShareGPT download (after Sourav's "yes download"): 672,837,942 bytes in 52 s into the
    Hugging Face cache, sha256 verified against the pinned value (ledger). The README says 673 MB;
    the PR #56 review checked that against the Hub metadata (672,837,942 bytes).
  - Open-file limits, measured by the controller in Task 9a (ledger): `ulimit -n` is 1048576 in the
    current shell, in a login zsh, and in a clean bash on this Mac, while `launchctl limit maxfiles`
    gives a soft limit of 256. The PR #56 review re-measured 1048576 and 256. So a shell here does
    not default to 256, and a process started outside a shell (launchd) can get 256; the check
    (`bench.sweep.check_open_files`) reads the process's own soft limit and needs `len(items) + 8 +
    64`, which is 172 for a 100-request point (derived), so such a point passes under either limit.
  - The double-signal orphan (found while switching from 50 to 100 requests per point; the ledger is
    the record). Sourav had approved 50 per point and then said "100 also you can go". The 50 run
    was stopped with `pkill -TERM -f "bench.run_ours --serve"`, which matched two processes, `uv
    run` (pid 17472) and the python it started (pid 17473). `run_ours` exited without stopping its
    server: pid 17662 was re-parented to 1 and `server.log` had no shutdown line. Cause, the
    ledger's reading and not a proof: two near-simultaneous SIGTERMs (the direct one and the one
    `uv` forwards); the second arrives while the first's `SystemExit` unwinds, before the `SIG_IGN`
    teardown block is entered, so the teardown is skipped. Ctrl-C has the same shape (the terminal
    sends SIGINT to `make`, `uv` and python; `uv` forwards). Cleanup: the orphan was stopped by hand
    with SIGTERM to its process group, and it shut down cleanly (ledger). The measurement was not
    affected, since only the interrupted 50-per-point run was involved; the 100-per-point run then
    started from clean `main`. The planned fix: the signal handler sets all stop signals to
    `SIG_IGN` before it raises, tested by sending two signals back to back (0 ms) through `uv run`.
    Status: fixed in this PR by `9481a5c` ("fix: stop the server when stop signals arrive twice
    (S09, #13)"): `_on_signal` sets every stop signal to `SIG_IGN` before it raises `SystemExit`,
    and SIGINT now takes the same handler as SIGTERM and SIGHUP (exit code 128 plus the signal
    number, 130 for SIGINT). Its tests send two stop signals back to back and send one signal to `uv
    run` and its python child together (the second is skipped when `uv` is missing). The tests were
    not re-run for this close-out.
  - The rendering issue found after the run (ledger): the README prints goodput in req/s with one
    decimal, so the points show 0.0, 0.1 and 0.2 and hide 0.041. Fixed in this PR by `6561bb4`: the
    per-point table prints goodput with 3 decimals (`tests/fixtures/bench/expected_results.md` and
    `tests/test_report.py` changed with it).
  - vLLM v0.34.0's sampler against ours (S06 to-do 6; read by a reader subagent at the tag, the
    files not re-read for this close-out). vLLM applies temperature, then min-p, then top-k, then
    top-p (`worker/gpu/sample/sampler.py:259-265,344` and `ops/topk_topp_sampler.py:244-259`).
    nanoserve applies temperature, top-k, top-p (`nanoserve/engine/sampler.py:198-208`) and has no
    min-p (the server rejects it, S08 D8). Differences: vLLM keeps top-k ties (it masks values below
    the k-th value) where nanoserve keeps exactly k; the top-p boundary rounds differently; the
    temperature floor is 1e-2 in vLLM and 1e-5 here; vLLM draws with a hashed-RNG Gumbel-max, we use
    `multinomial`. Greedy is `argmax` in both, so the benchmark workload (temperature 0) is not
    affected, and text comparisons in S11 must stay greedy. The S06 note that "top-k is applied
    before top-p here, as in Hugging Face and vLLM" holds for those two steps; the other differences
    are new.
  - Not run in S09: CUDA, Kaggle, Modal, BF16 or FP16 outside the MPS run, `make test-parity`, a
    repeat of the real run (so run-to-run variation is unmeasured, risk 35), and any vLLM number.
- The repo is public: https://github.com/sourav-dhar/nanoserve. `main` holds the toolchain
  (`pyproject.toml`, `uv.lock`, `Makefile`), CI and gitleaks workflows, issue and PR templates,
  `LICENSE`, `NOTICE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the design and plans under
  `docs/superpowers/`, the README framework (`scripts/readme_sync.py`, `docs/progress.yml`,
  `docs/assets/hero-{dark,light}.svg`), `nanoserve/config.py`, `nanoserve/utils/`,
  `nanoserve/tokenizer.py`, `nanoserve/kv/`, `nanoserve/attention/`, `scripts/env_report.py`,
  `nanoserve/model/` (`__init__.py`, `loader.py`, `layers.py`, `base.py`, `qwen3.py`,
  `gemma3.py`), `scripts/download_model.py`, `nanoserve/scheduler/{__init__,policy,request,
  scheduler}.py`, `nanoserve/engine/{__init__,sampler,sequence,model_runner,llm_engine}.py`,
  `scripts/record_golden.py`, `tests/golden/` (four JSON files), `tests/tiny_model.py`,
  `tests/model_helpers.py`, `tests/scheduler_helpers.py`, `tests/engine_helpers.py`, and
  `tests/test_{tiny_model,loader,layers,qwen3,gemma3,parity}.py`,
  `tests/test_{scheduler_policy,sequence,scheduler,scheduler_schedule,sampler}.py`, and
  `tests/test_{engine,engine_pressure,engine_setup,engine_helpers,llm,model_runner,
  output_processor,golden}.py`. S08 added `nanoserve/engine/{async_engine,errors}.py`,
  `nanoserve/server/{__init__,protocol,api}.py`, `examples/{__init__,offline_generate,serve,
  stream_client}.py`, `scripts/{smoke.sh,smoke_check.py,make_tiny_checkpoint.py}`,
  `docs/media/{stream.gif,tapes/stream.tape}`, `tests/{server_helpers,golden_helpers}.py`,
  `tests/test_{async_engine,server_protocol,server,server_disconnect,server_mps,server_real,
  examples,smoke}.py`, a "Serve it" section in the README, and the plan
  `docs/superpowers/plans/2026-12-05-s08-server.md`. S09 added `bench/{__init__,harness,metrics,
  report,run_ours,sweep}.py`, `bench/workloads/{__init__,sharegpt}.py`, `bench/results/` (the
  first results file, in this PR), `tests/bench_helpers.py`, `tests/test_{metrics,sharegpt,
  harness,sweep,report}.py`, `tests/fixtures/{sharegpt_fixture.json,bench/}`, a "Benchmark it"
  section in the README, and the plan `docs/superpowers/plans/2026-12-05-s09-bench.md`. The real
  weights live in `./models/` (`Qwen__Qwen3-0.6B`, and `google__gemma-3-1b-it` at about 2.04
  GB), which is gitignored; `.env` is gitignored too.
- Branch protection on `main`: required checks `lint`, `test`, `readme`, `gitleaks`; a pull
  request is required; linear history; 0 required approvals; `strict: true` (a branch must be up
  to date with `main` before merging); admins are not enforced, so the owner can bypass protection
  (pull requests stay the norm). Squash-only merges and delete-on-merge are on.
- The repo description (changed by the owner): "A PyTorch LLM serving engine: paged KV cache,
  continuous batching, streaming. Benchmarks against vLLM are planned."
- 33 issues (#1 to #33) exist in four milestones: v0.1-baseline 18, v0.2-fast 8, v0.3-production 1,
  v1.0-companion 6. Issues #1 to #12 are closed (S01 to S08) and #13 to #33 are open (`gh issue
  list --state all`, checked for the S08 close-out). For S09, `gh issue list --state open` showed
  #13 to #33 (21 open) when this was written; #13 closes when this PR merges.
- S08 follow-ups (a change cut from `main` at `b949dae`, three items, one commit each; its PR
  number is to be added once it is opened; the full record is
  `.superpowers/sdd/2026-12-05-s08-server/followups-report.md`, not committed).
  - Flaky CI test (risk 17): a candidate fix (unconfirmed) is in the test, not a tolerance. The
    oracle step of `check_mixed_step` was `PagedRunner.step` over three entries, which projects
    all three rows through the head, while the runner under test projects the two sampling rows.
    The head's last bits depend on the row count and the row's position; on this Mac (Apple M6,
    CPU, 2 torch threads, tiny models, a throwaway script) a 1-row head against a 2-row head
    differs by 7.15e-7 (Qwen3) and 4.77e-7 (Gemma 3) for the order chunk-decode (the 7.2e-7
    precedent in `check_order`'s old comment was 1 row against 2, not 2 against 3), the 2
    sampling rows of decode-chunk-prefill against a 3-row head by 2.38e-7 (both models), and rows
    0 and 1 of the mixed-step order (decode-prefill-chunk) against a 3-row head by 0, at 1, 2, 4
    and 8 threads. So the Mac cannot reproduce the CI failure; that the CI CPUs behave this way
    for the mixed step is a hypothesis. The mixed step now takes the oracle's hidden states with
    `PagedRunner.run` and projects only the sampling rows (`oracle_sampling_logits`, shared with
    `check_order`); `VS_PAGED` stays exactly 0 and `VS_HF` is untouched.
    `test_oracle_projects_only_the_sampling_rows` spies on `compute_logits` and asserts that the
    oracle's head calls have the runner's row counts (`[1, 2]` each); with the old
    `oracle.step(...)` back the oracle's calls are `[1, 3]` and it fails.
  - Confirmation rule for that fix: 10 consecutive first-attempt green `test` jobs on CI. Derived
    arithmetic, not a measurement: the S08 record lists 3 failed first attempts out of 9 (`4070a31`,
    `69cb5f4`, `93d074c` failed; `c05b735`, `59008a1`, `601257e`, `844445f`, `dc1aca9`, `b4170ab`
    passed), so if the fix did nothing and the failure rate stayed near 1/3, 10 green first
    attempts in a row would have probability about (2/3)^10, about 1.7%. If it fails again, follow
    risk 17 (measure on the CI platform).
  - `GET /v1/models` is 503 `engine_unavailable` when the engine died or was closed, as `/health`
    is (risk 19, the HTTP contract "Errors" bullet, the S09 bench to-do, and the cleanup to-do are
    updated to say so). Only `list_models` changed: the submit routes already failed through
    `submit`. Test: `test_models_503_when_engine_dead_or_stopped`, RED first (200 where 503 was
    expected); mutant: remove the `is_alive` check, the test fails and nothing else does.
  - The Hub-id default of `make smoke` (`MODEL_ID` unset, so `Qwen/Qwen3-0.6B`) was run by hand on
    the Apple M6 (MPS, the real model): exit 0, `SMOKE OK`, 9 s wall. The download step ran
    alone first (`scripts/download_model.py --model Qwen/Qwen3-0.6B`, 2 s) and fetched nothing:
    `./models/Qwen__Qwen3-0.6B` already held the weights, `snapshot_download` checked the 7
    files against the Hub in under a second (the 1.5 GB `model.safetensors` kept its mtime and
    size), so it needed the network for metadata only; those download facts come from that
    beforehand run, and the `make smoke` run printed the same fetch line. Offline generation, the
    server (served id `Qwen/Qwen3-0.6B`) and `check models --served` all passed, and nothing was
    left listening on port 8000. A first run on a machine without the weights would download
    about 1.5 GB (not measured here). No code change.

- S10 evidence, from the session ledger (`.superpowers/sdd/2026-12-07-s10-triton-kaggle/progress.md`,
  not committed; the authority for what happened), the task, fix and final-review reports in the same
  folder, the T4 run logs left in `artifacts/kaggle/` (not committed), and the merged code. Every
  number below is quoted from one of those sources or measured for this close-out; derived
  arithmetic is labelled. T4 numbers are evidence, never a headline (design section 3).
  - The T4 environment (probe run 1 of 2026-12-07 and every later log). Two Tesla T4 (capability
    (7, 5); the tests use device 0), driver 580.178.04, Python 3.12.3 (`uv venv --python 3.12`),
    torch 2.15.0+cu132 (`torch.version.cuda` 13.2, arch list `sm_75` to `sm_120`), Triton 3.9.0,
    transformers 5.22.2 (from the golden files). The `cu126`, `cu128` and `cu130` PyTorch indexes
    host no torch 2.15.0 wheel for cp312; only `cu132` does (checked on 2026-12-07 at
    `https://download.pytorch.org/whl/<index>/torch/`). The kernel passes that index as the extra
    index (`uv` prefers an extra index to PyPI). PyPI's torch also reports `+cu132`, so the version
    assert alone does not prove the origin; run 2's `uv` output printed `+ torch==2.15.0+cu132` from
    `--extra-index-url https://download.pytorch.org/whl/cu132`, which does. The install
    resolved without the `nvidia-*` pin conflict that run 1's reading had feared (the ledger: all
    19 packages resolved). Triton 3.9
    warns "TRITON_DEFAULT_FP_FUSION is unset" (floating-point fusion is on by default in 3.9 and off
    by default in 3.10, per the warning), so the kernel passes `enable_fp_fusion=True` and the
    runner exports `TRITON_DEFAULT_FP_FUSION=1` (Ruling K2).
  - The Kaggle side, as the runs showed it. The CLI is 2.2.5 and has no cancel command: `kaggle
    kernels` lists `list`, `files`, `get`, `init`, `push`, `pull`, `output`, `status`, `logs`,
    `update`, `delete` and `topics`, and a queued kernel is removed with `kaggle kernels delete -y`.
    `status` prints `KernelWorkerStatus.QUEUED` (and RUNNING, COMPLETE), which the runner reads
    case-insensitively. A 36-character kernel title was accepted (the 50-character limit in the code
    is the documented one and was not tested). Run 1 (the probe, 4 tests) went from push to complete
    in 2 min 16 s on the Mac's clock, and Kaggle started run 7 in about 4 minutes (ledger). The
    queue can stall for hours: on 2026-12-07 runs 4, 5 and 6 sat `QUEUED` (run 4 about 2.6 hours at
    the last look; run 6 reached the runner's own deadline, exit 12, about 90 minutes after its
    push, derived from the two times in the ledger) while no GPU run had started since run 3, and
    the controller's note for this close-out reports a stall of hours again on 2026-12-30 (the
    ledger records the window mutant re-run as queued); the jobs started in the end. The runner's
    deadline used the monotonic clock, which stops while the Mac sleeps (39 polls in about 2.5
    hours, the 90-minute deadline did not fire); it now uses wall time (`clock()` in
    `scripts/kaggle_run.py`, commit `98433b1`). An attached dataset mounts at
    `/kaggle/input/datasets/<owner>/<slug>`; the old layout `/kaggle/input/<slug>` is also handled
    by `scripts/kaggle_link_gemma.py`. A kernel pushed through the API did not get the Kaggle Models
    mount (`/kaggle/input` was empty although the pushed metadata held `model_sources`; the files
    API answered 403 for the same instance although the web page showed the license consented), and
    `kaggle_secrets` raised `ConnectionError` in an API-pushed kernel (runs 9 and 10), so Gemma 3 1B
    travels as the private dataset (Decisions).
  - Kernel resources (run 2, `test_kernel_resources`): `n_regs` 96 for the Qwen3 shape (16 query
    heads, 8 KV heads, head_dim 128) in float16 and float32; for the Gemma 3 shape (4, 1, 256) 231
    in float16 and 167 in float32 (the Task 2 review put the per-thread limit at 255); `n_spills` 0
    in all four. The plan's fallback (one program per query head) was not needed. Only block size 16
    was measured for the real shapes (risk 40).
  - Measured tolerances, all on the T4 above, each set by S04 plan rule R11 (the smallest one-digit
    number at least 10 times the measured maximum; the measurement and platform are in a comment
    beside each table, which this list was checked against):

    | Table (file) | Measured maximum | Tolerance |
    |---|---|---|
    | `KERNEL_TOL` (`tests/test_triton_paged.py`), 98 cases per dtype | float16 4.8828125e-4 (75 of 98 cases exactly 0.0); float32 1.430511474609375e-6 | float16 5e-3; float32 2e-5 |
    | `MODEL_TOL` (same file), tiny Qwen3 and tiny Gemma 3, 9 steps each | float16 3.90625e-3; float32 4.291534423828125e-6 | float16 4e-2; float32 5e-5 |
    | sampler `TEMP_TOL["cuda"]` (`tests/test_sampler.py`) | 2.320885717703447e-3 | 3e-2 |
    | sampler `TOPK_TOL["cuda"]` | 3.3186553143081388e-3 | 4e-2 |
    | sampler `TOPP_TOL["cuda"]`, with `TOPP_CUDA_DRAWS` = 4 times `N_ROWS` | 2.462499999999923e-3 (3.074999999999939e-3 with `N_ROWS` draws, which broke the separation check) | 3e-2 |
    | sampler `THIRDS_TOL["cuda"]` | 3.8416666666666877e-3 | 4e-2 |
    | `HF_FP16_TOL` (`tests/test_cuda_parity.py`), first-token logits against Hugging Face in float16 | Qwen3 0.037109375; Gemma 3 0.03125 | 0.4 for both |
    | `TEACHER_TOL` (same file), 16 teacher-forced decode steps, Triton against reference | Qwen3 0.0546875; Gemma 3 0.078125 | Qwen3 0.6; Gemma 3 0.8 |

    The sampler tables keep the separation check (`SEPARATION = 4`): four tolerances stay below the
    distance of the wrong variant. TOPP is the case where R11 first gave 4e-2, whose four times
    (0.16) is above the 0.1375 of the no-nucleus variant; the plan's D9 rule (more samples, not a
    smaller separation) fixed it. The HF and teacher tolerances are below the smallest measured
    top-two gap of the reference (HF: 4.078125 for Qwen3 and 1.140625 for Gemma 3; teacher-forced:
    3.265625 and 6.15625), so the argmax assertions stay meaningful. There were 0 argmax flips in
    the teacher-forced runs, and the prefill difference was 0.0 on both models (the prefill runs the
    reference on both sides). The prompts were 611 tokens (Qwen3) and 595 tokens (Gemma 3), so the
    Gemma 3 run crosses its 512-token window. `tests/test_tolerance_tables.py` fails on any `inf`
    in a table (the measurement commits held `float("inf")`).
  - The T4 results (Kaggle logs left in `artifacts/kaggle/`; the ledger has the earlier runs).
    `cuda`: 286 passed, 2 skipped (BF16 is not run on the T4; one case cannot be built), 2937
    deselected, 77.56 s of pytest, at `2cec2e8`. `cuda-parity`: 10 passed, 72.47 s, at `28cb5d9`.
    `smoke` (tiny checkpoint, `NANOSERVE_DEVICE=cuda`, `NANOSERVE_ATTENTION_BACKEND=triton`): exit
    0, at `28cb5d9`. The commits after `2f879d4` changed `scripts/kaggle_run.py`, tests, the
    README, `.gitleaks.toml` and docs and nothing under `nanoserve/`, so the kernel and model facts
    stand for the merged code. The Triton backend's greedy ids against the T4 golden files, reported
    and not asserted (two correct kernels can differ at a near-tie in float16): 5 of 5 Qwen3 cases
    and 6 of 6 Gemma 3 cases match in full (ledger, confirm run). The engine tests ran 125 kernel
    launches and 1 mixed step on each tiny model.
  - The mutants (each applied on a throwaway branch, run on the T4, never merged). `mut/16-gqa` (the
    GQA mapping mutated), run 3 at `8008ce6`: 172 failed, 37 passed, so it is caught.
    `mut/16-window-2` (the window rule mutated, `c73567a`, cut from `2f879d4`), run on 2026-12-30:
    152 failed, 134 passed, 2 skipped, exit 1, so it is caught. The first window mutant's kernel was
    deleted from Kaggle while it sat queued (Sourav's "Delete stuck mutant kernel") and re-run as
    `mut/16-window-2`. The CPU mutant that inverts the any-prefill dispatch failed 16 tests.
  - Gemma 3 1B in float16 on the T4 (probe, `cuda-parity` run): the final hidden states and the
    last-row logits of one prefill of the past-window prompt are finite, and the largest absolute
    value among the finite final hidden entries is 2.726e4, against the float16 maximum of 65504
    (derived: about 2.4 times below). The probe logs the final hidden states and the logits, not
    each layer (the forward exposes no per-layer output, Ruling P1), so an intermediate overflow
    that recovered would not show. `T4_DTYPE` in `tests/golden_helpers.py` is float16 for both
    models, and the float32 route (`default_dtype("cuda")` is float32 on a T4) stays available.
  - Kaggle runs. The ledger numbers runs 1 to 12: 1 the probe; 2 `cuda` (kernel measurement); 3 the
    GQA mutant; 4 the first window mutant (deleted while queued); 5 `cuda` at `1cee99b` (measured
    `MODEL_TOL`); 6 a re-push of `cuda` at `e5bdf0a` (the output fetched for it was run 5's version;
    run 7 was a new push); 7 `cuda` at `1efb56f`; 8 the TOPP measurement with the larger draw count;
    9 and 10 the Gemma through a Hugging Face token in a Kaggle secret, which failed; 11
    `cuda-parity` and 12 `record-golden`, both passed. After run 12 the ledger records three confirm
    runs (`cuda`, `cuda-parity`, `smoke`) and the `mut/16-window-2` run, and the logs of the last
    confirm runs are at `2cec2e8` and `28cb5d9`. So there were at least 16 pushes (derived: 12
    numbered, 3 confirm, 1 mutant re-run); the ledger keeps no total, and the plan's estimate was
    about 20 with a question to Sourav before the 25th.
  - Test counts, measured for this close-out on `main` at `fb11c31` with `uv run pytest -m
    "<selection>" --co -q -o addopts=""` (collection only; 3226 tests collected in all):

    | Selection | Collected |
    |---|---|
    | `make test` (`not mps and not cuda and not parity`) | 2605 |
    | `make test-mps` (`mps and not parity`; the count with `not cuda` added is the same) | 283 |
    | `parity and not cuda` (`make test-parity`, `test-golden`, `test-server`) | 40 |
    | `cuda and not parity` (the `cuda` marker on Kaggle) | 288 (286 passed and 2 skipped on the T4) |
    | `cuda and parity` (the `cuda-parity` marker) | 10 |

    The S09 close-out's `make test` count was 2088 collected at `b4170ab` (the S08 section); the
    later S09 commits are not re-counted here, so no before-and-after difference is stated. The last
    CPU runs of the PR's own gates, from the reports, were 2603 passed and 1 skipped (Task 5) and
    2604 passed and 1 skipped (the final fix), each with 621 deselected.
  - The reviews (Sonnet at high effort after 2026-12-12, by Sourav's instruction below; the plan
    review and the reviews up to Task 4's first were Opus at high). Plan review: "Approve with
    changes", 2 Critical (a stale `complete` believed, and the golden ordering) and Important
    findings, all folded into the plan before commit. Task 1: 2 Important (the probe needed the
    Gemma mount that was unknown, and a stale `error` was believed at once), one fix round, clean;
    its probe follow-up (K1 to K3) and the K4 fix were re-reviewed clean. Task 2: approved, 0
    Critical, 0 Important. Task 3: approved, 0 Critical, 0 Important. Task 4: 1 Important (the
    unseeded generator test would fail on CUDA), fixed (Ruling T4a), re-review approved. The
    whole-branch review of PR #59 (`final-review.md`, by Sonnet 5.5 at high effort): ready to merge,
    0 Critical, 0 Important and 13 minors; M1, M2 and M3 were fixed in `98433b1`, and the rest are
    in risks 36 and later below. A gitleaks false positive on the manifest lines (5
    `generic-api-key` findings in `3e54e14`) was fixed in `28cb5d9` with an allowlist entry that
    needs the rule, the file and a whole manifest-shaped line to match; its proof is in
    `gitleaks-fix-report.md`.

- S11 evidence, from the session ledger (`.superpowers/sdd/2026-12-30-s11-container-modal-baseline/
  progress.md`, not committed; the authority for what happened), the task, review and final-review
  reports in the same folder, the Modal spend ledger (`~/.nanoserve/modal-ledger.json`, outside
  every checkout), `docs/RESULTS.md` and the JSON in `bench/results`. Every number below is quoted
  from one of those sources or measured for this close-out; derived arithmetic is labelled.
  - The Modal facts (for S13 and S19; the runbook is the docstring at the top of
    `bench/modal_app.py`):
    - Profile `localforindia-10`: Sourav's choice of 2026-12-30 ("the modal account is localforindia
      one"). The design's `sanitdhar` is superseded; `EXPECTED_PROFILE` in `bench/modal_app.py` is the
      constant, and the module refuses to import under any other active profile, or when
      `MODAL_TOKEN_ID` or `MODAL_TOKEN_SECRET` is set.
    - GPU `NVIDIA A100-SXM4-40GB`, 40960 MiB, driver 620.70.10, compute capability 8.0 (both venvs
      report `sm_80`), requested as `gpu="A100-40GB"`; the container had 8 CPUs and 32768 MiB (the
      function's request; the vLLM result files carry them in `server.env`). Platform string
      `Linux-4.19.0-gvisor-x86_64-with-glibc2.41`, Python 3.12.16.
    - Two venvs in one image (D2). nanoserve: `/opt/nanoserve-venv`, torch 2.15.0+cu132 (CUDA 13.2),
      Triton from the lock, transformers 5.22.2. vLLM: `/opt/vllm-venv`, `vllm==0.36.0`, torch
      2.14.0+cu130 (CUDA 13.0). The driver accepted both wheels (the preflight ran CUDA in both).
      Modal's Python 3.12 base was `python:3.12.10-slim-bookworm` on builder 2025.06 and
      `python:3.12-slim-trixie` on 2026.10 in the offline render; the build used the workspace's
      builder, which the ledger does not record.
    - Image build: 127.73 s (the second `fetch`, commit `69094d0`; the first attempt failed at the
      layer with the two venvs). The image holds the dependencies (the lock's export minus torch, then
      torch 2.15.0 from the cu132 index, and vLLM in its own venv); the repository is cloned at the
      given commit at run time and installed with `uv pip install --no-deps -e .`. The function
      checks that `sha256(uv.lock)` of the clone equals the image's, that `git rev-parse` equals the
      commit, and that `git status --untracked-files=no` is clean.
    - vLLM start: 116.19 s to the ready line at visit A (the ledger's one timing), and "about 116 s
      each" in the dry run's comment (two starts); KV capacity as logged 312,832 tokens (33.99 GiB).
      The dry run's fixed overhead was about 350 s for four server starts and their warmups
      (derived from the wall times below).
    - The rate card (`modal billing rates`, 2026-12-30): A100 (40 GB) $2.19/hour, CPU
      $0.0473/core/hour, memory $0.008/GiB/hour, Volumes $0.09/GiB/month. Derived: A100 + 8 CPU +
      32 GiB = $2.8244/hour (the design's "$2.10/h" is an older figure; design section 3 now says
      so).
    - Spend. The ledger's per-step settlements: fetch $0.0844, preflight $0.3236, dry run $0.4589,
      reported run $1.1508; total counted $2.0177 of the $5 approved (remaining $2.9823). (The ledger
      notes in `progress.md` give "0.408" for visit A; that is the running total after fetch and
      preflight, $0.0844 + $0.3236, not the preflight alone; the JSON ledger holds the per-step
      figures above.) Modal's own `modal billing` summary after each step: "Billed $0.00", every
      charge covered by credits; Ephemeral Apps $0.02 after the fetch, $0.30 after visit A, $0.78
      after visit B and $1.84 after visit C (cumulative), against $2.0177 counted by the ledger, so
      the ledger did not under-count in this run. The first summary also listed Metered $0.09, read
      in the ledger as the existing Volume storage. After every visit `modal app list` and `modal
      container list` showed nothing running and the GPU memory read 0 MiB after the vLLM stop.
    - The approval discipline. Each paid step was announced by name, with the resources, the
      estimate and the hard maximum, and waited for Sourav's word; the entrypoint refuses without
      `--approved-usd` at least its own estimate; the $5 cap is a ledger of reservations at
      `~/.nanoserve/modal-ledger.json` (directory mode 0700, file 0600; a reservation is written
      before the call and a killed run keeps it in full). Plan estimates and reservations: fetch
      $0.1373, preflight $1.2710, dry $1.0356, reported $2.2124 (derived from the rate card and the
      hard timeouts; the four sum to $4.6563, leaving $0.3437 of the $5 when each goes to its
      maximum).
    - Volumes kept: `nanoserve-bench-results` (per-run label directories with `started.json`,
      `progress.json`, `outcome.json`, `manifest.json`, `env.json`, the partial and final JSON, the
      logs) and `nanoserve-bench-assets` (the Qwen3-0.6B snapshot in `/assets/models`, the pinned
      ShareGPT file in `/assets/sharegpt`). Sourav kept both on 2027-01-02 ("please proceed with your
      recommendations"): the storage is covered by the free allowance and the assets are reused.
    - Lessons. (1) The first paid attempt failed at the image build with "could not parse
      Dockerfile: line 11 lone quote": two build checks were multi-line strings inside `python -c
      '...'`, and Modal writes each `run_commands` string as one `RUN` line. Bash accepts the
      newline, a Dockerfile does not, and no test looked at the rendered text. Render the Dockerfile
      offline first (`scripts/render_modal_image.py`, which imports the app with the client and prints
      each layer) and lint it before any unbuilt image is built. (2) `retries=0` does not stop Modal
      re-submitting an input after a preemption or a lost input (up to 8 attempts, each with a fresh
      container and timeout; about $22 worst case on the reported run, derived in the review), so
      every paid function starts by reloading the results Volume and refusing to run when
      `/<label>/started.json` already exists. (3) `preflight.json` keeps only the last value per
      measurement name: read the junit files for maxima (it showed a kernel bf16 maximum of 0.0
      where the junit files hold 2.44140625e-4 in 7 of 97 records; corrected to Sourav). (4) The
      image build runs before an entrypoint's body, so the approval and cap refusals in the body
      come after a build; the profile and token refusals run at import, before anything is built.
      (5) The reported run's expected length was derived from the dry run (about 31 minutes of work,
      derived); its hard timeout is 45 minutes or the time the remaining budget pays for, whichever
      is shorter.
  - The visits, in order (commit, approval, wall time, result):

    | Step | Commit | Sourav's word | Wall (s) | Ledger (USD) | Result |
    |---|---|---|---|---|---|
    | fetch, attempt 1 | `1598870` | "yes" | none | 0 | failed at the image build; nothing spent |
    | fetch, attempt 2 | `69094d0` | "go ahead with the fix" | 44.3 (build 127.7) | 0.0844 | assets on the Volume |
    | visit A, preflight | `69094d0` | "yes" | 292.5 | 0.3236 | see below |
    | visit B, dry run | `bf7fe39` | "yes" | 464.9 | 0.4589 | 16 of 16 ok in every point, both engines |
    | visit C, reported run | `fc96363` | "ye" | 1346.9 | 1.1508 | 400 of 400 ok per engine per workload |

  - Visit A (preflight, label `preflight-69094d051f-20270102T083952Z`). GPU and driver as above;
    `torch.cuda.is_available()` and `sm_80` in both venvs; the nanoserve `cuda and not parity`
    selection: 391 tests, 0 failures, 3 skipped (two T4-only cases and a float64 case); the Qwen3
    parity cases: 7 passed; the vLLM engine ready in 116.19 s with the dtype `torch.bfloat16` parsed
    from the real 0.36.0 log (the regex that had been written against an assumed format worked) and
    33.99 GiB of KV capacity (312,832 tokens); GPU memory after the vLLM stop 0 MiB; the CUDA engine tests' KV-sizing
    measurements were a pool of 205,023 blocks and a KV budget of 41,988,784,128 B (not the
    benchmark's server, which logged 19,739 blocks and 40,246,050,816 B). Measured maxima for Qwen3-0.6B: kernel bfloat16 0.0 in `preflight.json` (the
    junit files say 2.44140625e-4 in 7 of 97 records), model bfloat16 0.0, Hugging Face first-token
    logits bfloat16 0.25 (gap 4.125, argmax equal), teacher-forced bfloat16 0.25 (0 flips, minimum gap
    3.375); float16 on the A100: kernel 9.765625e-4 (22 of 98 records nonzero), model 3.90625e-3,
    Hugging Face 0.04296875, teacher-forced 0.046875, all inside the T4-pinned tables.
  - The pinned bfloat16 tolerances (commit `bf7fe39`, Ruling T7a, rule R11: the smallest one-digit
    number at least 10 times the measured maximum, and an exact 0 is `torch.equal`):
    `KERNEL_TOL_BF16` 3e-3, `MODEL_TOL_BF16` 0 (`torch.equal`), `HF_BF16_TOL` 3 and `TEACHER_BF16_TOL`
    3 for Qwen3 (R11 gives 2.5, rounded up to 3; the measured gaps of 4.125 and 3.375 exceed it, so an
    argmax cannot flip inside the tolerance). They rest on one A100 visit. `PENDING_MEASUREMENT` in
    `tests/test_tolerance_tables.py` is empty, and a test fails if it is not while an A100 or vLLM
    result is committed under `bench/results` (Ruling T5b).
  - Visit B (dry run, label `dry-bf7fe39795-20270102T093325Z`): nanoserve stage 164.7 s, vLLM stage
    289.7 s, overhead about 350 s (derived); four result files returned, 16 of 16 ok in every point;
    nanoserve `git_commit` `bf7fe39`, `git_dirty` false, backend `triton`, dtype `torch.bfloat16`;
    vLLM dtype `torch.bfloat16`; the fixed-length token totals were exact on both engines (3408 = 16
    x 213 and 3504 = 16 x 219); `workload_sha256` was equal between the engines for both workloads;
    GPU memory after: 0. The ratios computed from these 16-request points (0.100 ShareGPT, 0.109 fixed
    length) were preliminary and are not a result.
  - Visit C (reported run, label `reported-fc963630c7-20270102T104003Z`): wall 1346.9 s (nanoserve
    stage 700.2 s, vLLM stage 635.5 s); 100 of 100 requests ok at every point of both engines and
    both workloads; nanoserve `git_dirty` false, backend `triton`, bfloat16; the four JSON files were
    committed unchanged (byte-identical to the Modal files, `cmp`). From the JSON: nanoserve had 0
    preemptions at every point; its highest `num_running_max` was 100 (fixed length, 4 req/s and
    above) and 93 (ShareGPT, inf), under `max_num_seqs` 128, so that limit did not bind; the
    ShareGPT inf point lasted 30.729 s on nanoserve and 3.26 s on vLLM, and the fixed-length inf point
    17.601 s and 1.61 s. The full sweeps are in `docs/RESULTS.md`.
  - What was not run. The CUDA flavour of the Dockerfile (`TORCH_INDEX` at its cu132 default), the
    `vllm/vllm-openai:v0.36.0` image and the compose `vllm` service were not built, pulled or run
    (the CI `docker` job builds the CPU flavour and checks `import nanoserve`); the Linux CUDA
    commands of the README (no NVIDIA machine here; they follow `scripts/kaggle_run.py`, which ran on
    the T4 in S10, and the Modal image, whose preflight ran the CUDA tests) and the README's Modal
    commands after the last edit were not run again; no second A100 visit re-confirmed the bfloat16
    pins.
  - Test counts at `46a6b53` plus this PR (`pytest --collect-only` with `--extra bench`, measured for
    this close-out, 4072 tests in all): `make test` selection (`not mps and not cuda and not parity`)
    3346; `mps and not parity` 283; `parity and not cuda` 40; `cuda and not parity` 391 (the same 391 were
    selected on the A100 at visit A); `cuda and parity` 12 (10 in S10 plus the two Qwen3 bfloat16 cases).
    `make check` result: 3344 passed, 2 skipped, 726 deselected with lint, `readme_sync.py --check` and `make_results.py --check` passing (`make check`, run at the end of this close-out).
  - Mutants and reviews (Sonnet at high effort throughout, by Sourav's 2026-12-12 rule). Each
    mutant was applied alone, seen failing and reverted. Task 2: 3, then 4 in its fix round; Task 3: 6; Task 4: 6, then 2 in
    its fix round; Task 5: 11, then 13 killed on the fix round and one equivalent survivor;
    Task 6: 7, then 23 in fix round 1 and 6 in fix round 2 (every one failed). Plan review: 3
    Critical and 15 Important, all answered in the plan. Task 2: spec pass, 0 Critical, 2 Important
    (I1 the model directory was not writable for uid 10001, I2 the compose engines collided on GPU
    memory), one fix round, clean. Task 3: 0 Critical, 2 forward-looking Important (I1 the dtype
    string must match, I2 the all-failed trap), one fix round, clean. Task 4: 1 Important (I1 the
    vLLM pin was compared after vLLM started, which would have billed up to 900 s of A100 before
    failing), fixed, clean. Task 5: spec fail on I1, I2 and I4, 4 Important (I1 the cap was not a
    reservation, I2 `orchestrate` skipped stop and persist on `BaseException`, I3 nothing forced the
    bfloat16 pins, I4 `RepoUrlError` echoed the raw remote and could leak a token), one fix round,
    clean. Task 6: 1 Critical (C1, re-submitted inputs) and 8 Important (I1 the image built before
    the refusals, I2 a direct function call bypassed approval and ledger, I3 no `/health`
    `attention_backend == "triton"` check, I4 a wrong release, I5 the ledger under-counted startup
    and bursts, I6 the ledger lived in the checkout, I7 a short preflight timeout without progress
    commits, I8 parsers read the last line of combined output), fix round 1 clean; fix round 2 (the
    image build failure) was verified by the controller, not re-reviewed (see the rulings). Task 7's
    pin commit was checked by the controller against the junit files, and Task 8 had no separate
    review (Ruling T8a); the whole-branch review of
    PR #66 (Sonnet, `final-review-pr5.md`): 0 Critical, 2 Important and 8 Minor. Its data check
    compared the four result files byte for byte with the Modal download and recomputed both ratios
    from the JSON (538.951 / 5982.134 = 9.009%, 918.010 / 13604.968 = 6.748%). I1 (the README's
    profile override needs both `NANOSERVE_MODAL_PROFILE_OK` and `--profile-ok`) and I2 (the
    headline wording "at equal p95 TTFT" and the one-sided vLLM limit) were fixed before the merge;
    M1 to M5 and M8 too. M6 and M7 were left (risks below). The Task 1 GIF and Task 9 GIF were read
    by eye by the controller.

## Design row to GitHub issue

Use ISSUE numbers, not design row numbers, in branch names (`feat/<issue#>-<slug>`) and in
`Closes #<issue>`. The two are off by one.

| Design section 7 row | GitHub issue |
|---|---|
| #N for N = 0 to 17 (bootstrap is #0, baseline results is #17) | #N+1 (#1 to #18) |
| #18 (website) | moved to v1.0-companion as `[S22]`, issue #28 |

Sessions done so far, with their design rows and issues: S06 is rows #7 and #8, so issues #8
(PR #46) and #9 (PR #47); S07 is row #9, so issue #10, merged by PR #49 (squash commit `c05b735`,
issue closed), with its close-out PR #50 (`Refs #10`); S08 is rows #10 and #11, so issues #11
(PR #51, squash commit `93d074c`) and #12 (PR #52, squash commit `b4170ab`), both closed, with its
close-out PR #53 (`Refs #11, #12`). S09 is row #12, so issue #13 "[S09] Benchmark harness" (checked
with `gh issue view 13`: its body cites design section 7 row #12), merged as PR #56 (squash commit
`642c9c4`, `Refs #13`) and finished by this PR (the measured row and this close-out, `Closes
#13`). S10 is row #15, so issue #16 "[S10] Triton decode kernel" (checked with `gh issue view 16`:
its body cites design section 7 row #15 and roadmap session S10), merged as PR #59 (squash commit
`fb11c31`, `Closes #16`) and followed by this close-out PR (`Refs #16`). S11 is rows #13, #14 and
#17, so issues #14, #15 and #18 (derived from the rule above).

Later milestones have no design row number:

- v0.2-fast: S13 is split into #19 (profile first) and #20 (tensorized batch prep); S14 #21;
  S15 #22; S16 #23; S17 #24; S18 #25; S19 #26.
- v0.3-production: #27 covers S20 and S21 (`[S20-S21]`); PRs for either session say "Part of #27".
- v1.0-companion: S22 #28, S23 #29, S24 #30, S25 #31, S26 #32, S27 #33.

## Decisions

Carried over from S01:

- The commit trailer is `Co-Authored-By: Claude <noreply@anthropic.com>`.
- Four milestones (design section 13 confirmed v1.0-companion).
- gitleaks runs as a pinned CLI over the full history with `.gitleaks.toml` (default rules plus
  Kaggle and Modal tokens); `GITLEAKS_VERSION` and `GITLEAKS_SHA256` are bumped together by hand.
  `make secrets` runs the same scan locally. `make check` is the local gate (lint, test, README
  check).
- `requirements.txt` (listed in design section 7 #0 and SPEC Part A) is replaced by
  `pyproject.toml` plus `uv.lock`.
- The package version lives only in `nanoserve/__init__.py` (hatch dynamic version);
  `[tool.uv] cache-keys` makes `uv sync` rebuild the editable install when it changes.
- Hero files are `hero-dark.svg` and `hero-light.svg`. Triton and vLLM badges carry no logo because
  simple-icons has no slug for them.
- The README results section shows only "measure with the harness" rows until S09 extends
  `render_results` in `scripts/readme_sync.py`. `bench/results/*.json` is committed (not ignored).

Rulings from the S02 plan (R1 to R10):

- R1 dtype: on CUDA the default is BF16 only when the GPU supports it natively
  (`torch.cuda.is_bf16_supported(including_emulation=False)`), else FP32. FP16 is never chosen
  silently; the caller opts in. MPS uses BF16 when a probe matmul succeeds, else FP32; CPU is FP32.
- R2: an explicitly requested device that is not available raises `ValueError`; unknown strings
  (including `"cuda:0"`) raise too.
- R3: `preemption_mode="swap"` is rejected at construction.
- R4: `attention_backend="triton"` needs the resolved device to be `cuda`.
- R5: `log_step` logs at DEBUG, and `log_json` skips serialization when its level is off.
- R6: `add_token(token_id, finished=False)` flushes in the same call when `finished=True`; the last
  5 prompt tokens seed the detokenizer window.
- R7: `env_report` prints credentials as `set` or `not set` only, never a value or length; the
  bandwidth table keeps the `FACTS.md` §3 rows only.
- R8: `tokenizers` is in the `dev` extra.
- R9: Part B is cut from `main` after the Part A PR merges, because both PRs edit the S02 entry in
  `docs/progress.yml` and the README, and branch protection is strict. In practice PR #37's branch
  was cut from `main` early, while #36 was open (not stacked on it); `main` was merged into it
  after #36 merged; and `progress.yml` and the README were edited only after that merge. That
  ordering is why there was no conflict. Two branches cut together that both edit the same
  `progress.yml` entry would conflict.
- R10: `EngineConfig.from_env` also reads `NANOSERVE_DEVICE`.

Decisions made during the S02 session:

- `match_bandwidth` matches only a whole pinned device name. The `PINNED_BANDWIDTH_GBPS` keys
  (`A100-SXM4-40GB`, `H100 80GB HBM3`, `RTX 4090`) are the spellings `torch.cuda.get_device_name()`
  reports (minus a leading `NVIDIA ` and `GeForce `), not `FACTS.md` §3's wording; the values are
  the §3 figures. The match is case-insensitive and collapses whitespace. A name containing `mig`
  or `laptop` returns None, and so do the RTX 4090 D, other sibling SKUs, and an A100 80GB name;
  those need `--bandwidth-gbps`. `FACTS.md` §0 outranked the plan's substring key, and the plan
  file was updated to match.
- The roofline output carries `bandwidth_source` (`FACTS.md section 3` or `--bandwidth-gbps`).
- `RequestTiming.arrival` reads the clock through the module at call time (`lambda: now()`), so a
  patched `timing.now` takes effect. This deliberately differs from the reference.
- Integer config fields accept `numbers.Integral` but never `bool`.
- The `SamplingParams.seed` and `EngineConfig.seed` range is -2**63 to 2**64-1, what
  `torch.Generator.manual_seed` accepts. Torch takes the seed modulo 2**64, so every negative seed
  `s` gives the same generator state as `s + 2**64` (checked with a probe on `-1`, `-5`, `-12345`,
  and `-2**63`). `top_k` is
  bounded by int64 max; `stop_token_ids` entries by 0 to 2**63-1.
- `EngineConfig` is mutable on purpose: `num_kv_blocks` and `max_model_len` are filled at load
  time. Validation runs only at construction, so whoever fills those fields later must check
  `>= 1` themselves (for `num_kv_blocks`, S03 now covers the clamp inside
  `compute_num_kv_blocks`; see R5 below and the S07 to-do). `dtype` stays typed
  `torch.dtype | None`; after construction it is never None (the docstring says so). No type
  checker is configured.
- An empty or unset `NANOSERVE_LOG_LEVEL` means INFO (the stale `.env.example` comment that said
  otherwise was fixed in S02). `.env.example` documents that `.env` is not
  auto-loaded; use `uv run --env-file .env`.
- PR #37 was brought up to date by merging `main` into the branch (the session's permission check
  declined a force push; branch protection blocks force pushes only on `main`); the squash
  flattened it.

Rulings from the S03 plan (R1 to R9), as they landed in the code:

- R1 ids, positions, counts, and layers are validated. A block id, token position, token count,
  or layer outside its range raises `ValueError`, never `IndexError` and never a wrap-around
  from a negative index. "Integer" follows S02: `numbers.Integral`, so numpy integers pass and
  are returned as plain `int`; bool and other types are rejected. `_check_count` (a non-negative
  integer) lives in `nanoserve/kv/block_allocator.py` and is imported by `block_table.py` and
  `cache.py`. `BlockAllocator.can_allocate` validates its argument with it (the PR #39 review
  asked for this).
- R2 no `assert` for caller errors: `incref` on a free block and a double free raise
  `RuntimeError`.
- R3 `BlockTable.allocate_for` is atomic. It compares the blocks it needs with
  `allocator.num_free_blocks` (it does not go through `can_allocate`) and raises
  `OutOfBlocksError` before it changes the table or the allocator.
- R4 `fork` has no copy-on-write yet. `fork(allocator=None)` shares blocks through
  `self.allocator`; any other allocator raises `ValueError`. Appending into a shared, partly
  filled last block raises `RuntimeError` for both tables, and appending after a full shared
  block is fine because the new block is private. "Shared" means reference count above 1, so the
  append works again once the sibling has freed.
- R5 `compute_num_kv_blocks` raises instead of clamping. It validates its inputs and raises
  `ValueError` when fewer than one block fits, so a returned value is always at least 1.
- R6 GQA fix: `paged_attention_reference` reads `num_kv_heads = key.shape[1]`, where the reference
  read `key.shape[2]` (`head_dim`). The query head count must be a multiple of the KV head count.
- R7 validation runs before the pool write, and it reads tensor metadata and Python values only,
  so no check forces a device sync. `KVCache.write` compares full devices (`tensor.device`);
  `_validate` in attention compares device type. A rejected call leaves the pool unchanged only
  for the failures those checks cover (see the slot-values risk below).
- R8 slot values are not bounds-checked in `KVCache.write`, `KVCache.gather`, or attention,
  because a check would force a device sync on every layer of every step. Callers build slots
  from a `BlockTable`, which keeps them in range. The docstrings say so.
- R9 every attention test case uses `head_dim != num_kv_heads`, and the multi-query case uses
  `head_dim = 4`, so the old `shape[2]` bug cannot pass by coincidence. `HEAD_CASES` has an
  import-time `assert` that group sizes 2 and 8 stay present, which replaced a plan test over a
  constant.

Decisions made during the S03 session:

- Sourav's 2026-12-04 instruction: S03's reviewers ran on Opus at high effort, not extra-high.
  This overrides the roadmap's extra-high default for S03 only. Later sessions use the roadmap
  default unless Sourav says otherwise.
- The ordering from S02 was used again: Part A (#39) merged before Part B (#40) was cut, and both
  edited the S03 entry in `docs/progress.yml` sequentially, so there was no conflict.
- Each PR carries an independent review comment headed "Automated review (Claude Opus)" (one on
  #39, one on #40). Neither found a blocking issue. Findings were fixed in later commits inside
  each PR.
- PR #39 findings fixed: a test that fills the pool exactly (an off-by-one in the exhaustion check
  had passed every test); `can_allocate` validates its argument; docstrings no longer claim
  copy-on-write or a scheduler that does not exist yet; three small test gaps (`slots_for_range(6,
  6)`, `allocate_for(0)` on a shared tail, appending after the sibling frees); and a docstring
  note that `blocks_needed_to_add` does not count a shared partial tail.
- PR #40 findings fixed: `_validate` now checks `query` and `context_slots` device type,
  `context_slots` dtype, integer `query_lens`, and a floating-point `query`, before the write; a
  multi-layer test (an attention that ignored its `layer` argument had passed); a float16 test with
  large scores (a softmax run in half precision had passed); zero-head inputs raise `ValueError`;
  `KVCache.write` compares full devices; docstrings no longer claim callers that do not exist yet;
  `compute_num_kv_blocks` converts the utilization with `float()` before multiplying.
- Parked, not fixed (see the to-dos below): the shared `_is_int` helper, an
  `AttentionMetadata.from_context_slots` constructor, a copy-on-write predicate, and the device
  type versus full device comparison in attention.

Rulings from the S04 plan (R1 to R14), as they landed in the code:

- R1 config form (`nanoserve/model/loader.py`, `load_config`). The required keys are
  `model_type`, `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
  `num_key_value_heads`, `head_dim`, `intermediate_size`, `max_position_embeddings`, and a
  `rope_theta`; the first eight sizes must be positive integers (`bool` rejected), because HF
  would silently default several of them. `rms_norm_eps` defaults to 1e-6 and
  `tie_word_embeddings` to false.
  - `rope_theta` is read from three places: the top level (where Qwen3-0.6B publishes it),
    `rope_parameters` (where transformers 5 writes it), and `rope_scaling`. HF 5.22.2 treats
    `rope_scaling` as the legacy alias of `rope_parameters`: a non-empty `rope_scaling` replaces
    `rope_parameters` wholesale, and its theta wins over the top-level one. This was the PR
    review's Important finding, fixed with a test. Every place that holds a theta must agree
    (else `ValueError` naming the places), none at all raises naming all three, and a theta that
    is not a positive finite int or float (bool, `inf`, a huge int) raises. An int such as the
    published `1000000` loads as a float.
  - `rope_scaling` and `rope_parameters` both non-empty raises, because HF would discard one.
    Any `rope_type` or `type` other than `default` raises, and so does any dict-valued entry
    inside either object (nested per-layer rope parameters, which Gemma 3 uses; these rules are
    now Qwen3-only, see the S05 rulings). The scaling check runs before the theta read, so yarn without a theta reports the
    scaling.
  - `attention_bias: true`, a `hidden_act` other than `silu`, `use_sliding_window: true`, a
    `layer_types` entry other than `full_attention`, and a `layer_types` length different from
    `num_hidden_layers` each raise a `ValueError` naming the field.
- R2 `rms_norm` follows HF's op order: normalize in float32, cast back to the input dtype, then
  multiply by the weight in the input dtype. The two orders agree in FP32 and differ in BF16,
  and the later tolerance gates compare against HF.
- R3 the LM head follows `tie_word_embeddings`, never the presence of a key. A tied checkpoint
  with no `lm_head.weight` uses the embedding matrix. A tied checkpoint with an `lm_head.weight`
  `torch.equal` to the embeddings is accepted and the copy is dropped from the model's dict (the
  real Qwen3-0.6B ships such a copy, 311 tensors in all); a different one raises `ValueError`
  (HF 5.22.2 would silently untie it, which S04 does not support). A tied copy of the wrong
  shape, dtype, or device type raises `ValueError` before the comparison. An untied checkpoint
  with no `lm_head.weight` raises (the reference fell back to the embeddings). The caller's dict
  is never changed: the model keeps a shallow copy.
- R4 `eos_token_ids` is `generation_config.json`'s ids first, then `config.json`'s, each an int
  or a list of ints (`null` counts as absent), without repeats, in order; empty when neither file
  names one. Entries must be non-negative integers (bool rejected).
- R5 `build_model` rejects an unsupported attention backend first, before any path is resolved
  (`_check_attention_backend`). It then resolves `device` and `dtype` through `resolve_device`
  and `default_dtype` (S02; the reference defaulted to CUDA and BF16), where an explicit dtype
  must be float32, float16, or bfloat16. It then locates the checkpoint, reads the config, and
  rejects an unknown `model_type` before reading any weight. For a Hub id the files may already
  be downloaded by then (see the parked minors).
- R6 `attention_backend="triton"` raises `NotImplementedError` naming S10; any other string but
  `"reference"` raises `ValueError`. `forward` keeps `block_tables` and `seq_lens` and ignores
  them on the reference backend.
- R7 `forward` validates before it writes anything, from tensor metadata and Python values only
  (no device sync). The pool's layer count must equal the model's exactly (too few and too many
  both raise), and so must its KV head count, `head_dim`, dtype, and device type. Position
  values and `slot_mapping` values are not checked, as in S03 R8, and `compute_logits` does not
  range-check `indices`.
- R8 the constructor checks the weight dict against the config: a missing key, a wrong shape, a
  wrong dtype, or a wrong device type raises `ValueError` listing up to the first 5 problems.
  Unexpected keys are ignored on purpose, as HF ignores them.
- R9 the parity tests fail with a setup error, not a skip, when the real weights are missing; the
  message prints the path looked at and the download command.
- R10 the tiny checkpoint is written by HF (`save_pretrained`) from a seeded init, then every
  matrix is re-drawn from N(0, 0.2^2) and every norm weight from 1 + 0.25 N(0, 1), because HF's
  default init makes the logits nearly flat. Its sizes all differ from each other, `head_dim`
  differs from `hidden_size // num_attention_heads`, its theta is 54321.0, and (after the PR
  review) its `rms_norm_eps` is 1e-5, so a hard-coded default fails.
- R11 every tolerance is measured: the observed maximum is in the comment next to it and the
  tolerance is the smallest one-digit number at least 10 times larger. A measured 0 is asserted
  with `torch.equal`. CPU and MPS have separate tolerances.
- R12 `huggingface-hub>=1.31.0` is a direct dependency (the loader and the script import it;
  `transformers==5.22.2` requires that floor), and the `transformers` floor rose from `>=4.56` to
  `>=5.22`, because the loader and tests depend on 5.x behavior. No locked version moved.
- R13 the parity fixture reads `MODEL_DIR` when set and non-empty, else `<repo root>/models`,
  and looks for `<that>/Qwen__Qwen3-0.6B`. `scripts/download_model.py` and
  `EngineConfig.from_env` use the same variable.
- R14 oracle device: in the tiny-model tests HF runs on the CPU in FP32, so an MPS result is
  checked against an oracle that did not run on MPS. In `tests/test_parity.py` HF runs on the
  same device as our model. The integer rule (`numbers.Integral`, bool rejected) is imported from
  `nanoserve.config._is_int` by the loader.

Decisions made during the S04 session:

- Sourav's instruction mid-session (2026-12-04): "going forward use opus high not extra high for
  reviews". It overrides the roadmap's and `~/.claude/CLAUDE.md`'s extra-high default for all
  later sessions, not only S04 (S03's note above covered S03 only). The S04 plan review had
  already started at extra-high; every later review ran on Opus at high effort.
- Sourav approved the 1.5 GB download of Qwen3-0.6B (ungated). It is saved under `./models/`,
  which is gitignored.
- The plan review (Opus) found 14 issues, all folded into the plan before any code. The most
  important: HF 5.22.2 does not ignore a tied checkpoint's differing `lm_head.weight` (the plan had
  it backwards, and the real checkpoint ships an equal copy); theta needed required-key,
  precedence, and distinctive-value rules; the BF16 RMSNorm test needed a non-unit weight to see
  the op order; and `TINY_DIMS` had a look-alike (group size 2 equal to the KV head count 2).
- Each of Tasks 1 to 5 had its own Opus task review. The SDD whole-branch review and the PR
  review were one review (a ruling: two passes would cost the same twice), posted on PR #42 as
  the comment "Automated review (Claude Opus)": 0 Critical, 1 Important, 8 Minor; all six of
  issue #6's acceptance criteria met.
  - Important, fixed with a test: a theta inside `rope_scaling` was ignored (R1).
  - Minor, fixed: nested per-layer rope dicts now raise (finding 2); the tiny `rms_norm_eps` is
    1e-5 (5); `assert_close` and `blocks_for` moved to `tests/model_helpers.py` (7, in part); long
    lines reflowed (8).
  - Minor, documented only: the docstrings now say weights are not read before the config check
    but a Hub id's files may already be downloaded (3); the `build_model` docstring notes the
    622 MB transient peak from a tied duplicate head (4); unexpected weight keys are ignored
    knowingly, with a comment (9).
  - Minor, skipped: consolidating the two `_is_int` helpers and the private cross-module imports
    (6). The two helpers differ in what they accept, so swapping is not a drive-by; see to-do 10.
  - The `device` fixture stays duplicated per test file, because importing it trips ruff F401 and
    F811 (the rest of finding 7).
- One cleanup wave over the deferred task-review minors ran before the PR was opened (glob
  escaping, a huge-int theta, `inf` theta, the backend check order, `input_ids` dtype, a tied head
  of the wrong device, and more), each with a test seen failing first. Then one PR-review fix wave
  and its scoped re-review (approved), with a follow-up commit `cf8816e` that re-measured the BF16
  comment and reworded `MODEL_DIR`.
- The Task 5 real-model mutants (theta 10000, no QK-Norm) failed by orders of magnitude. The
  single-token prompt cannot detect RoPE or QK-Norm errors (attention over one token ignores q
  and k), so the 5- and 75-token prompts carry the gate.
- Facts about the checkpoint and library: the real Qwen3-0.6B ships a `lm_head.weight` equal to
  the embeddings (311 tensors; checked by the reviewer). Its `config.json` has
  `eos_token_id` 151645 while `generation_config.json` has `[151645, 151643]`, so reading only
  `config.json` would miss 151643. transformers 5 writes `rope_parameters` where the published
  config has a top-level `rope_theta`.

Rulings from the S05 plan (R1 to R13), as they landed in the code:

- R1 the window rule. A query at absolute position `p` attends keys `c` with `p - window < c <=
  p`: the last `window` keys, its own included. This is HF's `sliding_window_overlay` (`kv_idx >
  q_idx - sliding_window`, probed in transformers 5.22.2). Window 1 means itself only; a window at
  least as long as the context equals full causal attention.
- R2 how the window reaches attention. `paged_attention_reference(..., scale, *, sliding_window:
  int | None = None)`: keyword-only and last, so every S03 and S04 caller is unchanged. `None` is
  full causal attention, bit for bit as before. Anything else must be an integer at least 1 (bool,
  float, and str rejected), checked with the other metadata checks before the pool is written.
  The mask forbids `col_pos <= row_pos - window` on top of the causal mask. The reference still
  gathers the whole context and masks. `paged_attention_triton` is not touched (S10).
- R3 which layers slide. `layer_types[i] == "sliding_attention"` uses `config.sliding_window`,
  `"full_attention"` uses `None`. `layer_types` is read when present. When absent,
  `sliding_window_pattern` derives it with HF's rule (layer `i` slides iff `(i + 1) % pattern !=
  0`; checked against HF for several patterns; the real 1B, pattern 6, has full attention at
  layers 5, 11, 17, 23 of 26). Both absent raises (HF would silently assume 6). When both are
  present `layer_types` wins. HF's private `_sliding_window_pattern` key is ignored.
- R4 config fields. `ModelConfig` gained four defaulted fields: `layer_types`, `sliding_window`,
  `rope_local_theta`, `query_pre_attn_scalar`. `load_config` always fills `layer_types` (every
  Qwen3 layer is `full_attention`). For Gemma, `rope_theta` is the global theta. `model_type` for
  the 1B is `gemma3_text`, which is also the registry key.
- R5 per-model config rules. `load_config` dispatches on `model_type`. Qwen3 keeps every S04 rule.
  `gemma3_text` requires `sliding_window`, `query_pre_attn_scalar`, `hidden_activation ==
  "gelu_pytorch_tanh"`, both thetas, and a layer-type source; it rejects `attention_bias`,
  non-null `attn_logit_softcapping` and `final_logit_softcapping`, a truthy
  `use_bidirectional_attention`, non-default rope types, and nested objects in `rope_scaling`
  (added in the fix wave). `tie_word_embeddings` defaults to true for `gemma3_text` (the
  published config omits the key and the checkpoint has 340 tensors and no `lm_head.weight`) and
  to false for Qwen3. A `gemma3` config or any `text_config` raises, naming the supported types
  and a text-only checkpoint such as `google/gemma-3-1b-it`; the message contains "qwen3", so the
  S04 registry test stayed green unedited. `attention_bias` is checked once in `load_config`, so
  a Qwen3 config with both a bad rope and `attention_bias` true now reports `attention_bias`
  first.
- R6 rope locations for Gemma. The global theta may sit at the top level (`rope_theta`, as
  published), in `rope_parameters["full_attention"]["rope_theta"]` (transformers 5), or in
  `rope_scaling["rope_theta"]`; the local theta at the top level (`rope_local_base_freq`) or in
  `rope_parameters["sliding_attention"]["rope_theta"]`. Every location that holds one must agree,
  a missing one raises, and `rope_scaling` with `rope_parameters` both non-empty raises.
- R7 the Gemma layer (checked against `modeling_gemma3.py`). The embedding times `hidden_size **
  0.5`, built as a float32 scalar tensor cast to the weight dtype (HF's order); per layer: input
  norm, q/k/v, QK-Norm, RoPE with the layer type's theta, paged attention with scale
  `query_pre_attn_scalar ** -0.5` and the layer's window, output projection, post-attention norm
  before the residual add, pre-feedforward norm, GELU(tanh) gated MLP, post-feedforward norm
  before the residual add; then the final norm and the tied head. Every Gemma norm is `x_float32
  * rsqrt(mean(x^2) + eps) * (1 + weight_float32)`, cast back last.
- R8 the checkpoint: `google/gemma-3-1b-it` (gated), `model.safetensors` 1,999,811,208 bytes,
  about 2.04 GB for the whole download. `eos_token_id` is `[1, 106]` in `config.json` and
  `generation_config.json`.
- R9 shared base class. The weight-dict check, the tied-head rule, the input and cache checks,
  the properties, and `compute_logits` moved to `nanoserve/model/base.py` as `PagedCausalLM`
  with two hooks (`_expected_shapes()`, `_final_norm(x)`) and a class attribute `name` that
  appears in the error text. `_check_attention_backend` lives in `base.py` now. Each constructor
  validates its own config (the S04 per-model check): Gemma needs `layer_types` of the right
  length with known entries, an integer `sliding_window >= 1` (bool rejected), and
  `rope_local_theta` and `query_pre_attn_scalar` that are positive finite numbers (the last two
  checks came from the PR review); Qwen3 needs every `layer_types` entry `full_attention` (empty
  counts) and `sliding_window` None. `LAYER_TYPES` and `SUPPORTED_MODEL_TYPES` are defined once
  in `loader.py`, and a test pins the registry keys equal to the latter.
- R10 tests. The tiny Gemma checkpoint is written by HF from a seeded init, matrices re-drawn
  from N(0, 0.2^2) and norm weights from `0.25 * N(0, 1)` (Gemma norms are `1 + w`, so they are
  centered on 0; measured norm mean 0.0042, std 0.2515). Dimensions are the S04 `TINY_DIMS` plus
  `sliding_window` 7 (not a multiple of the pool block size 4), `query_pre_attn_scalar` 24, global
  theta 54321.0, local theta 1234.0, and `layer_types` `[sliding, sliding, full, sliding, full]`
  (differs from what pattern 6, 3, or 2 derives). A second, "published" writer format (flat
  thetas, `sliding_window_pattern: 2`, no `layer_types`) exercises R3 and R6.
- R11 tolerances are measured, as in S04 (see the State table).
- R12 oracle device. In `tests/test_gemma3.py` HF runs on the CPU in FP32; in
  `tests/test_parity.py` HF runs on the same device as our model.
- R13 parity layout. `tests/test_parity.py` runs both models through one `MODELS` table. Gemma
  prompts carry BOS (`add_special_tokens=True`), so Gemma's exact one-token case is `[BOS]` alone.
  The window tests are Gemma-only. `hf_last_logits` passes `logits_to_keep=1`, because a 640-token
  call would otherwise build 640 x 262144 FP32 logits.

Decisions made during the S05 session:

- Sourav's instruction (repeated at the start of S05): "use opus effort level high not extra high
  in case of review and recheck". The plan review, every task review, the PR review, and the
  re-reviews ran on Opus at high effort; implementers ran on Sonnet at high effort.
- The checkpoint is `google/gemma-3-1b-it` (gated; the HF account has access). Sourav approved
  the download at the start of S05.
- The S04 to-do "`text_config` nesting" is answered by rejecting the multimodal config: the 1B is
  flat `gemma3_text`, and the larger sizes are multimodal (FACTS.md section 1), so a nested loader
  would be unused code.
- The shared base class (R9) goes beyond the roadmap's file list. It is justified by the S04
  to-do (a per-model check rather than loosening Qwen3's) and by not duplicating the shared code.
  It is its own task and its first commit changes no behavior (every S04 test stayed green).
- Unknown required Gemma keys are required, not defaulted, because HF would silently default the
  thetas, the pattern, `sliding_window` 4096, the scalar 256, and the activation. A default is
  kept only where it equals HF's class default.
- Task 8 also modified `tests/model_helpers.py` (`logits_to_keep=1`), which its Files list
  omitted; ruled fine, because R13 asks for it.
- Qwen CPU first-token tolerances went from 3e-4 to exact 0 (see State). Nothing was loosened.
- The exact-0 CPU assertions are scoped in comments to Apple M6, torch 2.15.0, transformers
  5.22.2. On another machine or version, re-measure per R11; never loosen by guess.
- `LONG_DECODE_TOL` on MPS stays 2e-3 (unrounded measurement 1.030e-4).
- Implementer and review outcomes:
  - Each of Tasks 1 to 8 had its own Opus review. Tasks 1 to 7 were clean. Task 8 had two
    Important findings, fixed in one round and re-reviewed: the window tests called
    `checkpoint()` in the body, so a missing checkpoint was a failed test rather than a setup
    error (now a `gemma_path` fixture), and the exact-0 comments lacked the platform and version
    scope.
  - Task 7's implementer edited two S04 success tests of the download script (their fakes now
    return a directory with a `model.safetensors`), because the new weights check correctly
    rejects a path with none. The reviewer agreed.
  - One cleanup wave over 24 deferred minors (6 commits, `e801766..a12d66c`): the window equal
    to the context now has a prefill case; a GELU-tanh test that calls `geglu_mlp`; tiny-model
    distinctness and norm-centering records; loader dedupe and error labels; independence
    tolerances split by phase; the refusal message softened to cover offline; and
    the thread-count claim checked (true for prefill and first-token cases, false for decode, so
    the comment says so).
  - The whole-branch review and the PR review were one Opus-high review (two passes would cost
    the same twice; as in S04), posted on PR #44 as "Automated review (Claude Opus)": 0 Critical,
    1 Important, 5 Minor, all three acceptance criteria and all five Review Focus items checked.
    All six findings were fixed in one wave (5 commits, `9a1bff0..7839ef6`), re-reviewed by a
    scoped Opus review (all addressed), and summarized in a PR comment. CI was green on `7839ef6`.
    - Important, fixed: the CPU tolerance comments were stale after `logits_to_keep=1` (the CPU
      prefill, published-format, `build_model`, and Qwen3 tiny cases measure exactly 0, now
      `torch.equal`).
    - Minor, no change: `LONG_DECODE_TOL` on MPS (a rounding artifact, see above).
    - Minor, fixed: nested per-layer rope objects in `rope_scaling` loaded silently on the Gemma
      path; a first download while offline (`LocalEntryNotFoundError`) gave a traceback; the
      Gemma constructor accepted a zero, negative, NaN, or inf scalar or local theta; the layer
      types and supported model types were kept in more than one place.
- Why the download script checks for weights: huggingface_hub 2.5.0 `snapshot_download` swallows
  an `HfHubHTTPError` and returns a non-empty `local_dir`, so a refused gated download can look
  like success.
- Parked or skipped on purpose:
  - The base hooks are not `abc.abstractmethod`.
  - The Qwen3 constructor does not check the `layer_types` length (the loader enforces it).
  - The download script does not check `index.json` completeness (a directory with one of two
    shards passes).
  - `WINDOW_TOL` and `LONG_DECODE_TOL` live outside the `MODELS` table.
  - On direct construction the Qwen3 config check runs before the backend check.
  - `load_config` does not use `SUPPORTED_MODEL_TYPES` for acceptance; an unknown `model_type`
    is refused only by the registry in `build_model`.
  - No `inf` row for `rope_local_theta` in the loader tests.
  - Risk 10 (`_is_int` duplication) is still open.
  - The per-task minor lists are in the session ledger (`.superpowers/sdd/`, not committed).

Rulings from the S06 plan (R1 to R14), as they landed in the code. Where the code differs from
the plan, the code wins and the entry says so:

- R1 the admission rule (`Scheduler.check_admissible`, called by `add_sequence` before any state
  changes). With `P` the prompt length and `M = max_tokens`: (a) reject when `P + M` is above
  `policy.max_model_len`; (b) reject when `ceil((P + M - 1) / block_size)` is above the pool's
  block count; (c) with chunked prefill off, reject when the largest single prefill step is above
  `max_num_batched_tokens`, which is `P + M - 1` with preemption on (a recompute prefills
  everything again) and `P` with it off. The checks run in that order, and each message names
  its check ("exceeds max_model_len", "exceeds the KV pool", "exceeds max_num_batched_tokens").
  `RequestTooLargeError` subclasses `ValueError`. **R1 (b) deviates from the wording of issue
  #8, for Sourav to confirm:** the issue says a request is rejected when it "exceeds the whole
  KV pool", and (b) accepts a request that is one token over the pool in `P + M` terms, because
  the last sampled token's KV is never written, so a request that exactly fills the pool runs
  (`test_pool_exact_request_runs_to_completion_alone`). Anything that writes the final token's
  KV (speculative decoding, S18's copy-on-write extra block) must revisit it.
- R2 `SchedulerPolicy` has a required `max_model_len` as its fourth field. This changes the
  constructor's positional order against the reference tree, where `enable_preemption` was
  fourth, so a positional call written against the reference now fails (see the interface
  below). `from_engine_config` raises `ValueError` when `max_model_len` is None. `swap` is
  dropped: `preemption_mode` accepts only `"recompute"`, and `"swap"` raises with "swap
  preemption is not implemented". The plan did not say the policy is frozen; the PR #46 review
  asked for it (a policy changed after construction skips validation and could make `schedule()`
  return nothing while work is queued), so it is `@dataclass(frozen=True)` and the normalized
  sizes are stored with `object.__setattr__`.
- R3 `add_sequence` checks, in order: the sequence is fresh, its `request_id` is not live (in
  `waiting` or `running` whatever its status), and the request is admissible. A rejected call
  changes nothing.
- R4 `Sequence` validates at construction as planned, and a rejected one does not use up a
  `seq_id`. `check_stop(eos_token_id: int | None)` keeps its single-id signature; S07 widens it.
- R5 the scheduler pre-checks `blocks_needed_to_add` against `num_free_blocks` before every
  `allocate_for` and catches nothing.
- R6 queue discipline, as planned: first come first served with the head never skipped, Phase A
  oldest first, the victim is the newest running sequence, a preempted sequence goes to the front
  of `waiting` with its output, `len(running) <= max_num_seqs`, a block table only at admission,
  and no Phase B in a step that preempted. Two details: a running sequence that gets no budget
  stays resident and nobody is evicted for it; and where the plan said the oldest sequence
  preempting itself raises `RuntimeError`, the code puts the oldest back at the front of
  `running` first (PR #46 finding 1), so the engine can still `abort` it.
- R7 preemption off: admission admits the head only when the worst-case block counts of every
  running sequence plus the head fit in the pool, so every admitted sequence can finish. With
  preemption on there is no reservation. In Phase A the branch "preemption off and not enough
  blocks" is unreachable under that reservation; the sequence just waits there.
- R8 chunked prefill off: the whole `num_tokens_to_process` is scheduled or none of it, and the
  head waits (Phase B stops) when it does not fit the budget or the free blocks.
- R9 `abort(request_id) -> bool` works on waiting, running, and preempted sequences and sets
  `FINISHED_ABORTED` with `finish_reason == "abort"`. `free_finished` requires a finished
  sequence, is idempotent, and also removes the sequence from `waiting`. Aborts that land while
  a step is in flight are for S07 and S08 to queue and apply between steps.
- R10 sampler API, as planned. `sample` groups rows by generator object (by `id`), in order of
  first appearance, and each group runs the whole stochastic pipeline on its own slice. A
  stochastic row needs a `torch.Generator` on the logits device type; a greedy row's entry is
  ignored whatever it is.
- R11 validation before any draw. The plan said finiteness costs one extra device sync. The
  code checks more, all before the first generator is used: the logits dtype (float32, float16,
  or bfloat16 only, added in the PR #47 fix wave), shapes, devices, lengths, generator type and
  device, finite `temperatures` and `top_p`, no negative temperature, and a finite maximum on
  every logits row. Reading these back costs `meta.is_greedy.tolist()` plus four `bool(...)`
  reductions per call (the PR #47 text says "up to two device-to-host syncs"; the code does
  more, see the S06 to-dos).
- R12 temperature. A temperature of exactly 0 is greedy (`is_greedy` alone decides). A
  stochastic row divides by the temperature clamped into `[1e-5, float32 max]`, and
  `build_sampling_metadata` clamps a request temperature to the float32 maximum (`torch.tensor`
  would make it infinity). The plan's clamp on the scaled logits was replaced during the session
  by subtracting each row's maximum before dividing (see the S06 decisions), so the code has no
  clamp of the scaled logits.
- R12a top-k then top-p on the renormalized top-k survivors, in the private helper
  `_truncate_sorted(sorted_logits, top_k, top_p) -> Tensor`; `top_p >= 1.0` skips the cut and the
  first entry is never cut.
- R13 `nanoserve/engine/__init__.py` exports `SamplingMetadata`, `build_sampling_metadata`,
  `make_generator`, and `sample`, and nothing else yet.
- R14 ordering: Part A (PR #46) merged before Part B (PR #47) was cut from `main`; each part
  edited `docs/progress.yml` and the README one after the other, so there was no conflict.

Decisions made during the S06 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers
  on Sonnet at high effort. Sourav approved each merge (PR #46, then PR #47).
- Every `Ruling:` line in the session ledger, with what it costs if it is wrong:
  - The end-to-end half of the oversize gate moved from A2 to A3, because A2's own text had a
    gate that needed `schedule()`, which is A3. It is
    `test_oversize_request_rejected_does_not_hang_the_engine`, and the helpers file
    `tests/scheduler_helpers.py` was created in A3. No cost if wrong.
  - `abort()` returns False for a sequence that is finished but not yet freed, and leaves its
    status and reason alone (a reading of R9, consistent with `check_stop` not overwriting a
    finished status). `test_abort_does_not_overwrite_a_finished_sequence` covers it.
  - The preempt and re-admit waste under memory pressure is not fixed in S06 (A3's observation
    and PR #46 finding 2). With chunked prefill on, Phase B admits a preempted sequence with a
    partial chunk limited by the free blocks, and the next step it can fail to get the rest
    while an older sequence holds the pool and, not being the oldest, evict itself again. It
    terminates, because the oldest always progresses, and the waste is bounded by the oldest's
    remaining tokens. The reviewer's repro: a pool of 4 blocks of 5, a running decode `(5, 12)`
    and a 14-token prompt gave chunks `[10, 10, 10, 5, 5, 14]`, 5 preemptions, and 40 prefill
    tokens computed and discarded. A Phase A clamp would change the liveness-critical algorithm
    with one scoped re-review left, so it was not done. If wrong: S09 TTFT and throughput
    numbers look worse than necessary. See the S09 and S13 to-do.
  - `num_prefill` and `num_decode` keep their names (PR #46 finding 5). They come from the
    reference and from the roadmap's frozen `SchedulerOutput`, and their docstrings state the
    rule: they classify by chunk length, not by phase. If wrong: S07 metrics are mislabeled
    (see the S07 to-do).
  - The statistical tests assert `SEPARATION = 4` tolerances between the right distribution and
    each wrong variant, not the plan's 10, because 10 is unreachable at 40000 rows with the
    fixed logits (see the evidence). What protects the tests is that each tolerance is at least
    5 sigma (sigma is about 0.0025, so about 0.0125) against a true gap of 0.159 for the
    temperature case. If wrong: a subtle 10 percent temperature error could slip past.
  - Overflow handling: the plan's clamp of the scaled logits was replaced by subtracting the row
    maximum before dividing by the temperature. It is the standard form and gives the right
    limit distribution for a huge logit at a tiny temperature, instead of NaN or a wrong tie.
    It was done in B3 with the test changed. No cost if wrong.
  - `_MIN_TEMPERATURE` stays at 1e-5 (PR #47 finding 6): it is the reference's deliberate floor,
    R12 names it, and the comment now says so. A request temperature in (0, 1e-5) is sampled a
    little less greedily than ideal. A smaller floor such as `torch.finfo(torch.float32).tiny`
    is the option.
  - The engine-wiring example test (`EngineGenerators` and `test_engine_wiring_example` in
    `tests/test_sampler.py`) stays (PR #47 finding 7, partly): it documents S07's generator-cache
    contract, including `release` on finish and on abort, which the S07 to-do repeats. Only the
    dead helpers were removed; overlapping tests were not merged. If wrong: about 100 lines of
    duplicate test code.
- Other decisions, not ledger rulings:
  - The top-k then top-p order differs from the reference, which computed top-p on the full
    distribution. Hugging Face and vLLM renormalize over the top-k survivors, so S09 compares
    like with like. For probabilities `[0.4, 0.3, 0.3]` with `top_k=2, top_p=0.5` the code keeps
    one token and the reference kept two.
  - The `SchedulerPolicy` positional-order change (R2) is an interface change for anything
    written against the reference tree; the roadmap's cross-session list names the class, not
    its field order.
  - The sampler rejects a negative temperature and a non-finite temperature or `top_p` in a
    hand-built `SamplingMetadata` (greedy rows too); `build_sampling_metadata` never produces
    one.
  - `tests/test_scheduler.py` (428 lines: admission, queues, abort) and
    `tests/test_scheduler_schedule.py` (853 lines: `schedule()` and the random-workload test)
    were split in A4. Nothing in S06 carries the `parity` marker, and `tests/conftest.py` was
    not touched.

Rulings from the S07 plan (D1 to D12), as they landed in the code:

- D1 `Sequence` stays in `nanoserve/scheduler/request.py`; no fork and no re-export.
  `nanoserve/engine/sequence.py` holds `RequestOutput` and `OutputProcessor`, the same split as
  the reference tree. Reason: one class, one home (S06 to-do 1).
- D2 `AsyncEngine` is S08. The roadmap's cross-session list names it under `nanoserve.engine`,
  but its engine thread is design row #10's "engine loop off the event loop". S07 ships
  `LLMEngine`, `LLM`, and `RequestOutput`; `nanoserve/__init__.py` exports those plus
  `EngineConfig` and `SamplingParams`; `__version__` is untouched. It was flagged for Sourav in
  the plan and in the PR text, and the PR merged under that text.
- D3 `check_stop` takes `int | Collection[int] | None`. An `int` is a one-element set, so the S06
  tests and `FakeEngine` keep working; `str`, `bytes`, `bytearray`, `bool` entries, and
  non-ints raise `ValueError` before any state change. New `mark_stop_string()` finishes as
  `stop` unless the sequence was aborted, so a stop string completing on the last token wins
  over `length`. Reason: the EOS list is the model's, and the engine, not the scheduler, knows
  about stop strings.
- D4 `max_model_len` defaults to the checkpoint's `max_position_embeddings` (40960 for
  Qwen3-0.6B, 32768 for Gemma 3 1B; `FACTS.md` quotes 32,768 for Qwen3, the model card's native
  context). An explicit larger value raises. The engine works on a `dataclasses.replace` copy,
  and `RequestTooLargeError` replaces the reference's `prompt >= max_model_len` check. If wrong:
  Qwen3 accepts prompts past the 32,768 its card promises.
- D5 Pool sizing: an explicit `num_kv_blocks` is kept; otherwise `compute_num_kv_blocks` over
  the free bytes, which are `torch.cuda.mem_get_info()[0]` on CUDA (after the weights are
  loaded) and the named constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB) on MPS and CPU, where no
  reliable free-memory query exists. The constant is read at call time and logged in
  `engine_ready`; a test pins the sizing's bytes per token to `KVCache.bytes_per_token()`.
  Consequence: on CPU and MPS `gpu_memory_utilization` scales the constant, not the device, so
  a long request can fail with a pool-size `RequestTooLargeError` below `max_model_len`.
- D6 Stop ids are exactly `model_config.eos_token_ids`; the tokenizer's single `eos_token_id` is
  never consulted, and an empty list raises `ValueError` at construction (no silent default).
  `stop_token_ids` and prompt ids at or above `vocab_size` raise in `add_request`. The loader
  merges `generation_config.json` ids first and `config.json`'s after, so a test that wants an
  exact list rewrites both files.
- D7 Stop strings: the order in the `OutputProcessor` interface above. The text of a token that
  ends a request by EOS or `stop_token_ids` is never decoded into the output (this follows
  OpenAI and was reported to match vLLM; not verified here, and S11's text diffs must watch it).
  The search runs only after the detokenizer is flushed, because the detokenizer itself holds
  text back (probe: `add_token(260)` then EOS gives `''`, and `flush()` then gives
  `'caf�'`), so searching earlier would leak the start of a stop string. Deferred to S08
  with a risk entry: the S02 cap on a held window of lone continuation bytes or a literal U+FFFD,
  and a token-id prompt that ends mid-glyph.
- D8 Failure: `_seqs` maps a request id to its live sequence, because `scheduler.abort` returns
  a bool and processor state is keyed by `seq_id`. A non-finite logits row fails only that
  request: on a `ValueError` from `sample`, `bad = ~isfinite(logits.max(-1).values)` (a row with
  some `-inf` entries and a finite maximum is legal, probed on CPU and MPS, where
  `isfinite(x).all(-1)` would wrongly flag it); with no bad row the error propagates as an
  engine bug. Each bad row is aborted, marked `"error"`, has its generator released and its
  `_seqs` entry dropped, and gets a `fail` output; the healthy rows are re-sampled with their own
  generators (a rejected `sample` leaves every generator untouched). Sequences that did not
  sample advance normally, since their KV was written.
- D9 Logging: one `engine_ready` (INFO) and one DEBUG `log_step` per step, Python ints only,
  behind `isEnabledFor`; no phase counts from `num_prefill` and `num_decode`.
- D10 `enable_chunked_prefill` is not exposed (`EngineConfig` has no field); tests exercise
  chunking with a small `max_num_batched_tokens`.
- D11 Real-model golden ids live in `tests/golden/<model>.<device>.<dtype>.json`, recorded by the
  new `scripts/record_golden.py`; they carry the `parity` mark and run with the new
  `make test-golden`. CPU FP32 ids are also checked against Hugging Face greedy as an
  independent oracle, and CI gets the same oracle on the tiny checkpoints instead of checked-in
  numbers.
- D12 Defaults are documented, not changed: `SamplingParams()` is temperature 1.0 and
  `max_tokens` 128, the engine seed is 0, and `LLM` auto-picks MPS and BF16 on the Mac. The
  `LLM` docstring says so. `LLM.generate(text)` encodes with special tokens, so a chat rendered
  to text and passed as `prompt` would double a Gemma BOS; `LLM.chat` uses ids.

Decisions made during the S07 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers
  on Sonnet at high effort. Sourav approved the merge of PR #49.
- Every `Ruling:` line in the session ledger, with what it costs if it is wrong:
  - R1 The near-miss test in Task 7 uses the stop string `X[-2:] + c`, where `c` is a printable
    character that makes it absent from `X`, run with `ignore_eos` and `max_tokens` equal to
    `len(X)`; it expects the full `X` and reason `length`. The plan's wording was ambiguous. If
    wrong: a test rewrite.
  - R2 Task 6 adds `_free_kv_bytes(device) -> int` (CUDA: `torch.cuda.mem_get_info()[0]`;
    else `NON_CUDA_KV_BUDGET_BYTES` at call time). It makes D5's branch testable; the task text
    mentioned the helper without listing it. No cost if wrong.
  - R3 Task numbering: the plan has a "Task 7b"; where the task-brief script could not extract
    it, the brief was extracted by hand. Tooling only.
  - R4 The gate tests use an untied tiny Gemma. A tied one degenerates to one repeated greedy
    token (0 of 600 probed runs had four distinct tokens), so the gate preconditions cannot
    hold for it. `write_tiny_engine_checkpoint` gained an optional `tie_word_embeddings` (the
    default is unchanged) and `write_gate_checkpoint` passes `False` for Gemma. If wrong: the
    gates exercise the untied Gemma only; the tied one is covered by the other tests.
  - Final review minor 7 was not fixed: `OutputProcessor.fail` emits no held text, by design (a
    failed request returns an error, not text), and the plan's Review Focus 1 wording ("emitted
    when the request ends") applies to stop, EOS, and length only. If wrong: a caller who kept
    the earlier deltas sees a truncated prefix on an error finish.
  - Final review minor 4 was deferred to S08: attaching the finished texts to `EngineError`
    (`EngineError.texts`) changes an exception's shape, an API choice for the server session.
    If wrong: the compute of the healthy requests is wasted when a batch has one error.
- Other decisions, not ledger rulings:
  - `check_stop`'s parameter was renamed from `eos_token_id` to `eos_token_ids` (per D3), so
    the 11 keyword calls in `tests/test_sequence.py` became positional; an out-of-tree keyword
    caller would break, and none exists in the repo.
  - `from_context_slots` also rejects mixed device types (not in the plan): without that check
    `torch.cat` would raise a `RuntimeError` instead of a `ValueError`. It compares device types
    only, to avoid a sync.
  - The EOS ids of the tiny checkpoints are special tokens of the tokenizer, so an EOS token has
    no visible text and "the stop token's text is not emitted" could not fail. The fix wave
    added `eos_special=False` (EOS ids stay ordinary table characters) and the EOS gate uses it.
  - `LLM.generate` and `chat` are atomic on the way in and abort their own requests when
    anything raises on the way out; an error finish drains the others first and then raises
    `EngineError`.
  - The Task 7b implementer died when the machine slept, with uncommitted partial work; the same
    agent was resumed and told to re-verify the partial state before continuing.
  - The golden chat case: Qwen3 gets `/no_think` (the template honors it with an empty think
    block), and the first chat prompt (12 and 8 ids) was lengthened to clear the 12-id bar.
- Honest corrections to what was said during the session:
  - The commit body of `6777b5e` says "each recording 10 to 15 s". The Task 9 recorder timings
    total about 9.4 s for Qwen3 on CPU (two runs and Hugging Face) and about 17 s for Gemma on
    CPU (6.1 s, 4.2 s, and 6.6 s), and the cleanup pass's re-recordings took 12.3 s and 21.7 s
    wall. Gemma's CPU recording is over 15 s.
  - The Task 9 report says "Gemma short-1 matches across devices on the first 70 chars". That
    understates it: every one of the six Gemma cases has identical ids on CPU and MPS (checked
    again for this close-out by comparing the files, and by the final gate run). Only Qwen3's
    `short-1` and `long-chunked` differ across devices.

Rulings from the S08 plan (D1 to D13), as they landed in the code. The plan is
`docs/superpowers/plans/2026-12-05-s08-server.md`; where a review changed a decision, the entry
says so (the code and the README are the source of truth):

- D1 `AsyncEngine` lives in `nanoserve/engine/async_engine.py` and is exported from
  `nanoserve.engine`, because the roadmap's cross-session list and the reference both name
  `nanoserve.engine.AsyncEngine`; it is not in the roadmap row's `nanoserve/server/*`. S07 D2
  reserved the name. `nanoserve/__init__.py` does not export it (the server imports torch anyway).
- D2 The engine thread is the only thread that touches the engine, the tokenizer included: chat
  templates and prompt encoding run on the engine thread, because HF fast tokenizers can raise
  `Already borrowed` when two threads encode at once (`test_engine_runs_off_the_loop_thread`
  records the thread id of every tokenizer call). The event loop reads nothing from the engine, so
  `/health` says `ok` and the model name only; KV utilisation and the environment stamp are S09's.
- D3 `await async_engine.submit(specs)` is atomic: it validates first and returns a
  `RequestGroup` or raises. A list of prompts is one command applied in one engine-thread
  iteration, so if spec k fails, specs 0 to k-1 are aborted before anything steps. A streaming
  response is created only after `submit` returned, so an oversize or invalid request is a plain
  HTTP 400 with no SSE byte sent. A submit whose awaiter was cancelled (the client left) aborts
  its group, including when the future already holds the group at the moment `CancelledError` is
  raised. As landed, `submit` raises `InvalidRequestError` with the original message and the
  original exception (`RequestTooLargeError`, another `ValueError`, or a jinja `TemplateError`)
  as `__cause__`; the Task 3 brief had said it raises `RequestTooLargeError` itself.
- D4 `group.abort()` is thread-safe, non-blocking, and idempotent; the engine thread applies it at
  the top of its next iteration, calls `LLMEngine.abort_request`, and ends that request's stream.
  `GroupStreamingResponse.__call__` ends in `finally: group.abort()` plus a shielded `aclose()` of
  the body generator, and a non-stream handler also races the collection against
  `http.disconnect` (a client that left gets 499, which nobody reads). **Honest wording
  (ledger, Task 5):** under uvicorn 0.55 (ASGI spec 2.3) the response-level `finally` is defence
  in depth, because `RequestGroup.__aiter__`'s own `finally` aborts too; the response-level abort
  is the only protection when the body iterator never started (spec 2.4: the first send fails, or
  a cancel before the first iteration). The plan's sentence "removing the finally kills three
  tests" overstated it: removing only the abort fails five cases (the 2.4 first-send test and four
  cases of `test_group_streaming_response_aborts_and_closes`), and the other disconnect tests
  still pass.
- D5 An exception out of `step()` is fatal: the thread marks the engine dead, delivers
  `EngineDeadError` to every live group and every pending submit, drains the queue, and exits;
  later submits raise `EngineDeadError` (HTTP 503 `engine_unavailable`; `/health` is 503 too). An
  error finish (`finish_reason == "error"`) is an ordinary output that fails that request only:
  non-stream HTTP 500 `server_error` with code `request_failed`; stream: an `error` event, then
  `[DONE]`. An exception other than `ValueError` on the add path fails only that submit (rolled
  back, HTTP 500). This answers the S07 question "tell the two apart": `step()` never raises for an
  error finish, so no `EngineError` split is needed.
  - Review amendments: a clean `aclose()` also delivers `EngineDeadError("the engine is stopped")`
    to live groups and pending submits (Task 3 ruling R5), so a stream never ends as a silent
    truncated success; a `BaseException` out of a command handler fails that command, the rest of
    its drained batch, and everything queued (Task 3 review, Important 2). A list-prompt request
    in which one prompt hits an error finish fails as a whole and its siblings are aborted; the
    message says "this request failed inside the engine (non-finite logits)" (Task 7a).
- D6 Server defaults, on purpose: `temperature` 1.0 (the OpenAI and vLLM default), `max_tokens`
  128 (the engine's `SamplingParams` default; the legacy OpenAI default of 16 would cut chat
  replies), `top_k` 0 means disabled as in vLLM (mapped to -1; a negative value other than -1 is a
  400), `top_p` 1.0, `seed` null (the request shares the engine's random stream; the engine seed
  is 0). A server-level "same seed, same text" claim says "given the same logits row" (risk 13).
  Review amendment: the plan said "engine seed 0 unless `NANOSERVE_*` changes it", but
  `EngineConfig.from_env` reads no seed variable (the PR 1 review's finding 3), so the README says
  "the engine seed is 0".
- D7 `Tokenizer.apply_chat_template` and `LLM.chat` take `chat_template_kwargs`, a dict forwarded
  to the template. The server default passes none, so Qwen3 keeps its template default (thinking
  on: the reply can start with `<think>`); a client sends `"chat_template_kwargs":
  {"enable_thinking": false}`. Chat prompts are the template's ids passed as `prompt_token_ids`
  (no doubled Gemma BOS). A jinja `TemplateError` or a missing template is HTTP 400.
  - Review amendments (Task 2, ruling R4): the plan reserved four keys; the reserved set is now
    `RESERVED_TEMPLATE_KWARGS`, `messages` plus every named parameter of HF's
    `PreTrainedTokenizerBase.apply_chat_template` including `self` (a JSON body carrying `self`
    made the HF call raise `TypeError: multiple values for argument 'self'`); a test compares the
    constant with the installed signature, so a transformers upgrade that adds a parameter fails
    it. Keys must be `str`. The HF result is post-checked to be a `list` of `int` (a Tensor, a
    padded or truncated result, a replaced template cannot leak through). A `TypeError` from the
    template call becomes `ValueError` only when client kwargs were passed (message "the chat
    template call did not accept chat_template_kwargs: ...", the original as `__cause__`); with
    none it propagates, as a bug.
- D8 What is a 400: client errors are `InvalidRequestError(ValueError)` at the known sites
  (`sampling_params()`, the `submit` add path, template rendering), and only that type plus
  `RequestValidationError` map to 400, so a bug in `api.py` stays a 500. Every such error is HTTP
  400 with the OpenAI error body `{"error": {"message", "type", "param", "code"}}` (FastAPI's 422
  is replaced). A request for another model is 404 `model_not_found`; `model` is optional
  (null means the served model). Fields that would change the output if honoured are rejected
  when they differ from their default, never silently ignored; SDKs send the defaults, so
  `n: 1`, `best_of: 1`, `logprobs: false`, `echo: false`, `tools: []`, zero penalties, and `{}`
  pass. Other unknown fields are ignored. Prompts are `str` or `list[str]`; token-id prompts are
  rejected, which keeps the S02 "prompt ends mid-glyph" item closed by non-exposure. An empty chat
  `content` is allowed.
  - Review amendments (PR 1 review finding 1, the Important one; fix wave `d36aefa`): the rejected
    set grew by `structured_outputs`, `use_beam_search`, `allowed_token_ids`, `bad_words`,
    `skip_special_tokens: false`, `truncate_prompt_tokens`, `logits_processors`,
    `reasoning_effort`, `prediction`, `modalities` other than text, the `structured_` prefix next to
    `guided_`, and `stream_options.continuous_usage_stats: true` (named by its dotted path). The
    chat-only fields `chat_template`, `add_generation_prompt: false`,
    `continue_final_message: true`, and top-level `documents` are rejected on chat requests only
    (`CHAT_ONLY_UNSUPPORTED_FIELDS`; a completions request ignores them). A prefixed key
    (`guided_*`, `structured_*`) passes only as null. Defaults still pass (`modalities: ["text"]`,
    `documents: []`, `stream_options: {"include_usage": true}`), and the re-review probed that no
    common `openai` or LangChain default request gets a 400. As landed: `logprobs: 0` is rejected
    (in `/v1/completions` it means "return logprobs"); `true` is not accepted for an integer field
    (Strict types), while an int is accepted for a float field; `stream` and `ignore_eos` accept
    null as false; `tool_choice` and `function_call` accept null or `"none"`; an empty prompt (a
    string or inside a list) is a 400 naming `prompt`, not `prompt_token_ids`.
- D9 Usage: `prompt_tokens` is the length of the ids the engine received
  (`RequestGroup.prompt_tokens`, never a re-encode); `completion_tokens` is the last output's
  `num_output_tokens`, which counts the token that ended the request (EOS or a stop token id);
  `total_tokens` is their sum; with a list of prompts all three are sums. The streaming usage
  chunk (`choices: []`) is sent only when `stream_options.include_usage` is true (then every other
  chunk carries `"usage": null`, as OpenAI does), after every choice's final chunk and before
  `[DONE]`.
- D10 Stream shape: a chunk is sent for an output only when its `delta_text` is non-empty or it
  is the last one of its request, and an index's last chunk carries `finish_reason`. Chat sends
  `{"role": "assistant"}` in the first chunk that is sent for an index (merged with its first
  content; it can be a content-less finish chunk), never earlier, so the first chunk's arrival
  time is a real time to first token for S09. Chunks of a list prompt interleave in arrival
  order and carry `index`. One `id` and one `created` per stream.
- D11 Deferred S07 minors: landed, `EngineError.texts` (the per-prompt texts, `None` for a failed
  prompt). Not landing, with the reason: the cap on a held U+FFFD window (a tokenizer behaviour
  change; a request is bounded by `max_tokens`; S18's hardening), a lazy `nanoserve.__getattr__`
  (the server imports torch anyway), and the `LLM.generate`-steps-everything caveat (the server
  never shares an engine with `LLM.generate`).
- D12 The demo needs VHS. The plan said to ask Sourav before `brew install vhs` and, if he
  declined, to ship the tape and the `make demo` target without a README image and with "Refs
  #12". He approved (see below), so the GIF landed and PR #52 closed #12.
- D13 Carried items: the CUDA smoke (design row #11 says "MPS and CUDA") moves to S10 (Kaggle);
  the smoke script is device-agnostic. R1 (b) of the S06 plan is still flagged for Sourav (see
  the S06 decisions): it merged under the PR text that flagged it, PR #51's description repeated
  the flag, and this file keeps it.

Decisions made during the S08 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers
  and readers on Sonnet at high effort.
- Sourav's own instructions and approvals, as recorded in the ledger (these are not rulings made
  on his behalf):
  - He approved installing VHS ("yes, install all"): `brew install vhs` was run on this Mac and
    brought vhs 0.12.1, ffmpeg 9.1, and ttyd 1.7.7_15.
  - He approved the merge of PR #51 ("yes") and of PR #52 ("yes, merge it"). The first merge
    attempt of PR #52 failed because the PR was still a draft (nothing changed on `main`); the PR
    was marked ready and the merge was retried. The standing rule stays for later sessions (an
    earlier approval does not carry over to a later PR). For this close-out PR the position is
    different, see the next bullet and R11.
  - He said "yes, merge it" a second time while this close-out PR (#53) was still being written
    (the ledger's last entry before the PR 3 review). That is his own advance approval, given
    before the diff was finished; the controller read it as conditional (R11 below), so it is not a
    plain approval of whatever the PR ended up containing.
  - His instruction after the PR 2 fix wave: skip the scoped re-review of the PR 2 fix wave, and
    keep the full HANDOFF rewrite (not a condensed note). So the PR 2 fix wave
    (`757bd8e`, `8b20ddc`, `dc1aca9`) was never re-reviewed by Opus; it was checked by its own
    gates and mutants only.
- Every `Ruling:` line in the session ledger (made by the controller, the main session, on
  Sourav's behalf unless a line above says otherwise), with what it costs if it is wrong. The
  ledger numbers its rulings R1 to R11 (R1 to R6 and R8 to R11 exist; there is no R7, the
  numbering skips from R6 to R8):
  - R1 Task 1 also edits `nanoserve/engine/__init__.py` to export `InvalidRequestError`: the
    task's file list omitted it though its text says it is re-exported. Cost if wrong: trivial.
  - R2 Task 3 edits `pyproject.toml` (the ini option `faulthandler_timeout = 120` only; `uv lock
    --check` still passes), because the plan wanted a hang to print every thread's traceback and
    no task owned the edit. Cost if wrong: trivial.
  - R3 Task 1's minors 1 to 3 went into its fix round, because they sit in the same file and are
    cheap. Cost if wrong: a slightly larger fix diff.
  - R4 Task 2: the reserved set is every named HF `apply_chat_template` parameter, checked by a
    test against the signature, not the plan's four keys; the result is post-checked to be a
    `list[int]` and keys must be `str`; the plan's minors folded in. Cost if wrong: a legitimate
    template variable named like an HF parameter (for example `tools`) is rejected. That is the
    intended trade.
  - Task 3 concerns, ruled when the task came back (the ledger records no cost for them): (1)
  `submit` raising `InvalidRequestError`
    and not `RequestTooLargeError` is fine per D8; (2) a clean `aclose` that ended streams
    silently was to be treated by Task 4 as a truncated response, which R5 below replaced; (3) a
    `RequestSpec` with a prompt and `chat_template_kwargs` was left to the reviewer (it now
    raises `ValueError`); (4) `jinja2` is imported directly and is a hard dependency of
    transformers, so no `pyproject.toml` change; (5) consumers use `try/finally group.abort()`
    (D4).
  - R5 A clean `aclose` delivers `EngineDeadError("the engine is stopped")` to live groups and
    pending submits (the review's Important 1: a submit queued before `aclose` had succeeded
    with an empty group that ended silently; the first report's claim that it was failed was
    wrong). Cost if wrong (my reading): clients see an error event at a graceful shutdown where
    they would have seen a short stream.
  - R6 The small Task 3 minors (4, 5, 6, 7, 10, 11) went into the same fix round. Cost if wrong
    (my reading): none beyond a larger diff. Minors 8, 9, and 12 were noted; 12 (the closed-loop
    test's
    `run_until_complete` in `to_thread` has no timeout of its own) stayed open.
  - R8 Task 7a (the cleanup pass over the Task 1 to 6 minors) and Task 7b are reviewed once,
    together, to save a round trip. The ledger records no separate Task 7 review verdict: the next
    entries are the PR 1 gates and the whole-branch review. Cost if wrong (my reading): a defect in
    7a would surface at the whole-branch review instead.
  - R9 PR 1 review finding 2 (no cap on list-prompt length or prompt size; a large list can stall
    other streams) is NOT fixed: bounded queues, 503 backpressure, and body limits are S18; the
    README states the limit and this file keeps it as risk 18. Finding 7 (`anyio` and `jinja2` are
    imported directly but reach the project only through starlette and torch; `uv.lock`
    unchanged) is not fixed either. Cost if wrong (my reading): a large request delays other
    streams; a future starlette or torch without those packages would break two imports.
  - R10 PR 2 review finding 1 (the red `test` check on `test_runner_matches_paged_runner_and_hf`)
    is not an S08 regression: a flaky S07 exact-equality test on heterogeneous CI CPUs. The failed
    jobs were re-run, a separate issue with a measured tolerance for the CI platform was proposed,
    and Sourav was to be asked. No issue was opened. Cost if wrong (my reading): a real S08
    regression would be
    waved through as flaky; the evidence against that is in the S08 evidence (the same failure,
    to the digit, on a commit that changed no code, and two passing re-runs).
  - R11 Sourav's second "yes, merge it" (above), said while PR #53 was still being written, is
    treated as an advance approval to merge PR #53 only after the Opus review of its diff is
    clean and CI is green; if the review finds anything substantive, the controller stops and
    tells him. This is a ruling on his behalf, not his instruction. Cost if wrong: a docs PR
    merged earlier than he intended. The condition (a clean Opus review of the diff) FAILED at the
    first review of PR #53 ("Request changes": 2 Important findings and 9 minors and nits; the
    Important ones were fixed in `3ac98c5`), so the advance approval lapsed and the controller
    asks Sourav again before PR #53 merges. This file records that the controller will ask; it
    records no answer.
  - D12 resolved: the demo GIF goes ahead after Sourav's approval of VHS, and PR #52 says "Closes
    #12".
  - Not ruling lines, but decisions that cost something if wrong: the Task 4 minor 7 skip (the
    oversize message shows the engine's internal request id, `async-N`; cosmetic, risk 22); Task
    11 had no task review (a tape and a GIF; the whole-branch review covered it); the Task 12a
    cleanup pass had no task review either.
- Other decisions, not ledger rulings:
  - `model` is `str | None` in the request (the Task 1 brief had a required `model`); the
    sampling fields carry no defaults on the wire and `sampling_params()` holds them, so a client
    sending `null` gets the same as one omitting the field.
  - `RequestSpec` raises `ValueError` for `chat_template_kwargs` with `prompt`.
  - The disconnect tests use a 5-token prompt, not 17: `tiny_config` has
    `max_num_batched_tokens=7`, so a 17-token prompt prefills over three steps and only one chunk
    would exist when step 4 is held.
  - `tests/test_server_real.py` runs the server and then the oracle on the SAME engine in two
    phases (the app is closed and the engine drained between them), not on a second engine: no
    second 1.2 GB load (arithmetic: 0.6e9 parameters times 2 bytes, `FACTS.md` section 4), and a
    drained engine keeps no state of the last request. The real tests take the engine fields
    from the golden file, so re-recording the golden file changes them in step.
  - The helpers `Run`, `oracle_run`, `comp`, `P11`, `COMPLETIONS`, `CHAT_PATH` moved to
    `tests/server_helpers.py`, and `QWEN`, `GEMMA`, `DTYPE_OF`, `REPO_ROOT`, `RECORD`,
    `checkpoint`, `read_golden`, `engine_config` to the new `tests/golden_helpers.py`: no test
    module imports another test module (`grep -rn "from tests.test_" tests/` is empty).
    `tests/test_server_disconnect.py` kept its own `P11`, `P5`, `COMPLETIONS`, and `comp` (its
    `comp` has different defaults). A parity test id changed on the way
    (`test_server_text_equals_llm_generate`
    became `test_server_text_equals_engine_run`; the count did not).
  - The smoke script has 8 steps (environment stamp, model, offline generation, start the server
    and wait for `/health`, models and completion and chat, streaming completion, streaming chat,
    oversize); the streaming chat step was added in the PR 2 fix wave, with
    `chat_template_kwargs {"enable_thinking": false}` (harmless on the tiny model and Qwen3).
    `scripts/smoke_check.py` does all response checking so the shell parses no JSON.
  - `examples/stream_client.py` defaults to temperature 0.7 and `max_tokens` 64, always sends
    `stream_options.include_usage`, prints the usage line on stderr, and prints no timing.
  - `make_tiny_checkpoint.py` puts the repository root on `sys.path` and imports the writer from
    `tests/engine_helpers.py`, rather than duplicating it into the package.
- Review outcomes (all Opus at high effort; implementers on Sonnet at high effort):
  - The ledger records the plan reviewer's Task 0 probes (in the S08 evidence) and no list of
    plan-review findings.
  - PR #51, per task: Task 1 (protocol), 1 Important (the "error names the field" asserts were
    vacuous) and 5 minors; one fix round, re-review clean; one minor deferred and fixed in 7a.
    Task 2 (`chat_template_kwargs`): approved but with 1 Important (untrusted keys could return a
    Tensor, pad, truncate, replace the template, or raise a `TypeError` as a 500) and 3 minors; two
    fix rounds (round 1 widened the reserved set; round 2 reserved `self` and wrapped the
    `TypeError`); clean. Task 3 (`AsyncEngine`): needs fixes, 3 Important (a pending submit
    succeeded with an empty group on a clean `aclose`; commands drained before a `BaseException`
    in a handler were lost; the random test's `gather` had no hard timeout) and minors; one fix
    round; clean; 3 minors deferred. Task 4 (the app): approved, 0 Critical and 0 Important, 8
    minors (2 and 4 went to Task 5, 6 to the cleanup, 1 skipped by ruling). Task 5 (disconnect):
    approved, 0 Critical and 0 Important, 9 minors to the cleanup; it also fixed Task 4's minor
    that a raising `request.receive()` was answered as a false 499 (now a 500). Task 6 (MPS and
    real model): approved, 0 Critical and 0 Important, 7 minors to the cleanup. Task 7: see R8.
  - PR #51 whole-branch review (given the diff, issue #11's criteria, and the Review Focus):
    "Approve with minors", posted on PR #51. Finding 1 Important (output-changing fields were
    ignored with a 200) and findings 3 to 6 fixed in one wave (`d36aefa`, plus a plan note in
    `601257e`); findings 2 and 7 recorded, not fixed (R9). The scoped re-review found all
    addressed and left 3 nits (risk 26). The reviewer's checks that found nothing wrong are in
    the S08 evidence.
  - PR #52, per task: Task 9 (examples) approved, 0 Critical and 0 Important, 8 minors to the
    cleanup; Task 10 (smoke script) approved, 0 Critical and 0 Important, 7 minors to the
    cleanup; Task 11 and Task 12a: no task review (see above).
  - PR #53 (this close-out) review, Opus high: "Request changes", 2 Important (the missing R11
    and an approval sentence it contradicted; a wrong claim that `/v1/models` is 503 when the
    engine is dead) and 9 minors and nits, fixed in one wave (`3ac98c5`) and re-reviewed; the
    re-review found one
    wording error in R11, fixed in the next commit.
  - PR #52 whole-branch review: "Approve with minors", posted on PR #52. Acceptance: criterion 1
    (smoke on MPS) the reviewer did not run (told not to) and relied on the author's and the
    controller's runs; criterion 2 (CI) met; criterion 3 (GIF) met. Finding 1 Important (process,
    not caused by the diff): the red `test` check (R10). Findings 2 to 9 were fixed in one wave
    (`757bd8e`, `8b20ddc`, `dc1aca9`); finding 8 (the CI-cost sentence) had nothing to fix in the
    repo, because the claim lived only in the review text. The re-review was skipped on Sourav's
    instruction (above). The review's finding 8 corrected a note that the new shell tests add about
    40 s to CI: the reviewer put the pytest step at about 112 s at `69cb5f4` against 32 s on
    `main` (the logs say 112.55 s and 31.38 s), and the later measurements are in the S08
    evidence (risk 24).

Rulings from the S09 plan (D1 to D15), as they landed in the code. The plan is
`docs/superpowers/plans/2026-12-05-s09-bench.md`; where a review changed a decision, the entry
says so (the code and the README are the source of truth):

- D1 `/health` gets KV state through a frozen `EngineStats` that the engine thread builds after each
  command batch and after every `step()`, before `_dispatch` posts that step's outputs; the event
  loop reads one reference (S08 D2 holds). Plan D1.
- D2 `/health` 200 is `{"status", "model", "kv", "engine", "env"}`; `engine` is every `EngineConfig`
  field plus `kv_budget_bytes`, `env` is the stamp taken once in the lifespan in a worker thread;
  the 503 body is unchanged. Plan D2.
- D3 `EngineStats` has nine fields; `kv_slot_utilization` follows `FACTS.md` section 5 and
  `kv_pool_used` is the allocated share of the pool. Plan D3.
- D4 `Scheduler._preempt` returns the victim's `num_computed_tokens`, summed into
  `SchedulerOutput.num_discarded_tokens`; no scheduling decision changed and the golden ids did not
  move (12 passed). Plan D4.
- D5 `git_commit` and `git_dirty` are appended to the stamp (`NANOSERVE_GIT_COMMIT` overrides;
  untracked files do not make a tree dirty; `None` when unknowable); the client stamp makes no torch
  call. Amended in the Task 1 review: importing any `nanoserve` module still loads torch, accepted.
  Plan D5.
- D6 The ShareGPT sample: pinned dataset revision and file sha256 (checked before use), vLLM
  v0.34.0's filters and shuffle, a disjoint slice per point so no prompt is sent twice, no dataset
  text committed, a `workload_sha256` per point. Plan D6.
- D7 The request body is exactly `/v1/completions` with `temperature` 0, `ignore_eos` true, `stream`
  with `include_usage`, and `max_tokens` the reference completion's token count. Plan D7.
- D8 Metric definitions: TTFT is the first text chunk; token counts come from `usage` only; a
  request is ok only with usage, `[DONE]`, no error and `completion_tokens == max_tokens`;
  percentiles are over ok requests; duration runs to the last time the client stopped waiting.
  Amended by the Task 4 ruling below (`done`, `end_time`, the TTFT and TPOT fallbacks). Plan D8.
- D9 The 200 ms SLO is applied to each request's TPOT, not to each inter-chunk gap (a deviation from
  design section 11's "ITL"); goodput is in req/s (`FACTS.md` section 5 defines it as throughput;
  the PR review named that deviation too). Plan D9.
- D10 The headline is the highest output throughput among points with no failed request and p95 TTFT
  within the SLO, with the next rate that did not qualify; the peak sits beside it; `headline_ratio`
  returns `None` and a reason unless the two runs are comparable. The check order became hardware
  first (Task 8 ruling). Plan D10.
- D11 The fixed-length workload, `run_vllm.py`, the plot and `docs/RESULTS.md` stay in S11.
- D12 Each request has a 600 s hard timeout (a chosen bound), the arrival schedule is absolute and
  `max_send_lag_ms` is recorded, side reads (`/v1/models`, `/health`) have their own 5 s timeout,
  and the `/health` poll runs every 0.5 s (a chosen value). Plan D12.
- D13 Warmup is 4 items sent one at a time and never reused. Plan D13.
- D14 The hardware label comes from the server's stamp ("Apple M6 (MPS)" here); the file name is
  `{engine}__{hardware}__{model_label}__{workload}.json`, slugged. Plan D14.
- D15 The measured run: a 20-request pilot at rates 1 and inf sizes the real run, Sourav approves
  its duration first, and preemptions are reported, not tuned away. Plan D15.

Decisions made during the S09 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers and
  readers on Sonnet at high effort.
- Sourav's own instructions and approvals, as recorded in the ledger (not rulings made on his
  behalf):
  - Plan: he approved the plan ("yes start", 2026-12-05) and asked whether it aligns with
    `FACTS.md`, `SPEC.md`, `STYLE.md`, `ARCHITECTURE.md` and the reference `RESULTS.md`. The answer
    was an alignment constraint added to the plan's Global Constraints (metric names from `FACTS.md`
    section 5, the stamp on the server, the `STYLE.md` voice, the `SPEC.md` tree names; `plot.py`,
    `fixed_len.py`, `docs/RESULTS.md` and `docs/ARCHITECTURE.md` stay S11 and S12).
  - He approved the merge of PR #56 ("yes approved"); it merged as `642c9c4`.
  - He approved the ShareGPT download ("yes download") and the pilot-then-approve plan for the real
    run (2026-12-06). After the pilot the controller proposed 50 requests per point, rates 0.05,
    0.1, 0.2 and inf, about 40 to 45 minutes (the ledger labels the duration derived), and he said
    "yes" (2026-12-06). Then he said "100 also you can go", so the run was switched to 100 requests
    per point: the 50-per-point run was stopped (the orphan incident, S09 evidence) and the
    100-per-point run started from clean `main`.
  - The merge of this PR has not been asked yet; the standing rule stays (an earlier approval never
    carries over to a later PR).
- Every `Ruling:` line in the session ledger (made by the controller, the main session, on Sourav's
  behalf unless a line above says otherwise), with what it costs if wrong as the ledger writes it
  (where the ledger gives no cost, none is given here). The S09 ledger does not number them, so each
  is named by the entry it sits in:
  - Task 1 review: the torch import on the client is accepted (no device context is opened). Cost if
    wrong: about 1 to 2 s of client startup, no effect on measurements.
  - Task 2 review: minor 1 (the `to_dict` annotation including `None`) folds into Task 3, its
    consumer; minor 2 (assert `num_discarded_tokens` in the step log) and minor 3 (sum over
    `scheduler.running`; S18 prefix sharing makes total minus free differ from the sum of tables) go
    on the cleanup list. Cost if wrong: none beyond a later pass.
  - Task 4 start: Task 3's fix round waits for Task 4's commit, so two writers never share the
    index. Cost if wrong: none (ordering only).
  - Task 4 review (important 2 and minor 3): `RequestRecord` gains `done` (`[DONE]` seen);
    `end_time` is when the client stopped waiting (`[DONE]`, error event, HTTP error, timeout,
    dropped connection) and the harness sets it on every record; ok requires `done`; duration is the
    maximum `end_time` minus the minimum send time; TTFT with no text ever is the `end_time` of an
    ok request, labelled an approximation. The Task 6 contract in the plan was amended. Cost if
    wrong: TTFT of text-less requests overstated by one read; rare (`ignore_eos` with `max_tokens`
    at least 4).
  - Task 4 fix round: TPOT is `None` when no text chunk arrived (an approximated TTFT would make it
    0). Cost if wrong: such rare requests are missing from the TPOT percentiles.
  - Task 6 review: fix important 1 to 3 and minors 4, 5, 7, 9, 10 in one round; minor 6:
    `read_health` returns `{}` for a 200 with an empty or non-JSON body and `None` for a non-200 or
    a failure, so Task 7's "/health is 200" check is `is not None`; minor 8: the open-file limit is
    checked by the CLI against `len(items) + 8` plus a margin and fails early with a message, and
    the run notes it. Cost if wrong: an inf-rate point with many requests fails with `ConnectError`
    instead of a clear message.
  - Task 8 review: important 1 fixed (the bracket says "M req/s had failed requests" when
    `num_failed > 0`, else "M req/s exceeded p95 TTFT <= N ms"; the plan's example amended); minor
    2: keep the implemented order, hardware first, and amend D10; minor 3 number formatting without
    `:g` exponents; minor 4 type checks exit 2; minor 5 fixture dtype `torch.bfloat16`; minor 6 the
    engine stamp parts are independent of the env; minor 7 `html.escape` in `<summary>`, and the
    vLLM placeholder Source "S11 (A100)"; minor 8 keep the design's metric name, the sentence says
    "at equal p95 TTFT (both <= N ms)". Cost if wrong: wording only.
  - Task 7 review: fix all five important findings and the minors; KV columns render "—" when
    `health_samples` is below 3 (a change in `report.py`, folded into this round, the raw JSON keeps
    the values); the server log defaults to `artifacts/bench/server.log` and `.gitignore` gains
    `bench/results/*.log`. Cost if wrong: none material.
- Other decisions the ledger records without a `Ruling:` line: Task 7's accepted deviations
  (`SIG_IGN` before unmasking, and the spawn window using recorder handlers instead of a mask,
  because a blocked mask is inherited across `exec` and the server then ignored SIGTERM); the
  controller accepting Task 8's fix round on its RED and GREEN evidence, the whole-branch review
  re-covering `report.py`; whole-branch finding 9 (CI cost) accepted as it was; nit 3 of the
  re-review (dataset and file names on an unverified run) left, since `verified: false` makes it
  clear; Task 9 split in two (9a the README and `progress.yml`, run in parallel with the scoped Task
  7 re-review; 9b the cleanup and the gates after it); the 600 s request timeout and the 0.5 s poll
  (D12, chosen); the rates and the 100 requests per point, from the pilot and Sourav's instruction.
- Review outcomes (all Opus at high effort; implementers on Sonnet at high effort):
  - Plan review: "Approve with changes", 2 Critical, 9 Important, 8 Minor, all folded into
    `634b822`.
  - Task 1: approve; 1 Important (a docstring claimed no torch import, which is false because
    `nanoserve/__init__` imports torch) and 3 minors; fix round 1 (`b9d465f`), rechecked by the
    controller, clean.
  - Task 2: approve, 0 Critical, 0 Important, 3 minors; clean.
  - Task 3: needs fixes; 1 Important (`test_stats_reads_no_engine_state_from_loop` raced: it
    published after `_handle_call` posts, fixed with a second `run_on_engine_thread` barrier) and 3
    minors; fix round 1 (`c3f8fff`), clean.
  - Task 4: needs fixes; 2 Important (a goodput mutant that counts failed requests survived; a
    failed request without `[DONE]` or chunks ended its duration at send time and inflated
    throughput) and minors (the TTFT fallback, a NaN or -inf rate, the goodput unit); fix round 1
    (`319b8cf`), clean.
  - Task 5: needs fixes (tests only); 1 Important (no entry with more than 2 turns, so two mutants
    survived) and minors; fix round 1 (`68b2e54`), clean.
  - Task 6: needs fixes; 3 Important (the total timeout untested, `kv_pool_used_max` depending on
    poll timing, the SSE variants untested) and minors 4 to 10; the reviewer found the code
    vLLM-compatible by reading v0.34.0; fix round 1 (`30b08bd`), clean.
  - Task 8: approve with 1 Important (the bracket said "exceeded the SLO" when the next rate had
    failed) and minors 2 to 8; fix round 1 (`50cbe4f`), clean.
  - Task 7: needs fixes, nothing Critical; 5 Important (SIGHUP left the server alive, measured; the
    end-to-end test's cleanup could not reach the server group; `server.log` landed in
    `bench/results`; the early checks ran after the model load; non-finite SLO arguments lost the
    run at write) and 5 minors; fix round 1 (`a486471`). The scoped re-review said needs fixes (a
    second signal during teardown leaked the server, reproduced; `killpg` EPERM on a zombie group
    hid the real error; minors: validate `--startup-timeout`, a failed dump kept the first error);
    fix round 2 (`b873ba6`), clean.
  - The fix rounds used, out of the ledger's 5 per task: 1 for Tasks 1, 3, 4, 5, 6 and 8, 2 for Task
    7, none for Task 2.
  - The whole-branch review of PR #56 (posted as "Automated review (Claude Opus)"): "Request
    changes", 1 Critical (the Linux signal bug above) and 8 minors (2 to 9: the unverified run still
    recording the pinned revision; `headline_ratio` accepting two "unknown" hardware labels;
    `failure_reasons` not rendered; the stamp line naming the chip as the device on a CPU run; two
    deviations from the reference documents not named; the vLLM placeholder pointing at `make
    bench`; the report trusting the stored headline; CI cost, accepted as it was). The fix wave
    (`9079374` for the Critical, `ebf213c` for minors 2 to 8) was re-reviewed and found clean (36 of
    36 double-signal probes clean on Linux and the Mac); the re-review's one new minor (an SLO with
    more than 3 decimals made the report recompute a different headline) and 2 nits were fixed by
    the controller in `457cab7`, RED shown; nit 3 was left.
  - The review of this PR is still to come; this file records no verdict for it.

Rulings from the S10 plan (D1 to D15), as they landed in the code. The plan is
`docs/superpowers/plans/2026-12-07-s10-triton-kaggle.md`; where a later ruling or a finding changed a
decision, the entry says so (the code and the README are the source of truth):

- D1 Kernel shape: the grid is `(num_seqs, num_kv_heads)`, and a program owns the `group = Hq //
  Hkv` query heads of one KV head (the `repeat_interleave` pairing). Tiles are padded to powers of
  two (`G_PAD`, `D_PAD`, `BS_PAD`) with masks on the loads, so a group of 3, a head dim and a block
  size that are not powers of two work. `num_warps` is 4 (`_NUM_WARPS`); there is no `tl.dot` and no
  autotuning. The fallback (one program per query head) was not needed (run 2: no spills).
- D2 Window: for a decode token at `p = seq_len - 1` the live keys are `c` with `p - w < c <= p`,
  so the loop starts at block `max(0, seq_len - w) // block_size`; `None` means full causal. The
  rule equals the reference's.
- D3 `paged_attention_triton(query, key, value, kv_cache, layer, meta, scale, *,
  sliding_window=None, block_tables=None, seq_lens=None)`. It runs the reference's `_validate`
  first, sends any step with a query length above 1 to `paged_attention_reference`, and otherwise
  needs int32 contiguous `block_tables` and `seq_lens` on the pool's CUDA device (`ValueError`
  naming the argument). The values inside the tables are not checked (a sync per layer).
- D4 `_check_attention_backend(attention_backend, device)` in `nanoserve/model/base.py`:
  `"reference"` passes; `"triton"` needs a CUDA device string (`ValueError`) and an importable
  Triton found with `find_spec` (`ImportError` naming the `triton` extra); anything else is a
  `ValueError` that lists both names. `build_model` calls it on the resolved device before the
  checkpoint is located, and the constructor calls it again. The S04 `NotImplementedError` naming
  S10 is gone.
- D5 `build_block_tables(block_ids, seq_lens, device)` in `nanoserve/engine/model_runner.py` (int32,
  rows right-padded with 0, one host-to-device copy each). `ModelRunner.execute` builds the tables
  only when `model.attention_backend == "triton"`; the reference path still calls `forward` with
  four positional arguments, so the CPU and MPS golden ids did not move.
- D6 The Kaggle host environment is pinned, never Kaggle's own torch: `pip install uv`, `uv venv
  --python 3.12 /tmp/venv`, the lock's other packages from `uv export --frozen --extra dev --extra
  triton --no-hashes --no-emit-project` with the torch line removed, the project with
  `--no-sources --no-deps -e .`, then `torch==2.15.0` from the cu132 index (the probe's finding K1;
  the plan's first guess was cu126). Before pytest the kernel asserts a CUDA build, `sm_75` in the
  arch list and `torch.__version__ == "2.15.0+cu132"`. Nothing calls `uv run` in the kernel.
- D7 `NANOSERVE_REQUIRE_CUDA=1` turns a cuda skip into a collection error (`pytest.UsageError`),
  only when a collected item carries `cuda`; the hook is `trylast`, so `-m` has already deselected.
  The Kaggle runner always sets it. This resolves risk 1's skip half.
- D8 `scripts/kaggle_run.py` changed from the roadmap's line (D15 below). The kernel files are
  generated per run with a fresh nonce; the local side accepts a log only with this push's nonce and
  the pinned commit on the first line and the same nonce on the last non-empty line.
- D9 Tolerances: a measurement commit holds `float("inf")` and records `measure_*` properties into
  `junit.xml`; the next commit sets the value by R11. The guard `tests/test_tolerance_tables.py`
  (Ruling T4b) fails on any `inf`. The measured values are in the S10 evidence table.
- D10 Budget: free T4 quota, about 20 runs planned, ask before the 25th; the ledger has no total
  (S10 evidence, "Kaggle runs").
- D11 `default_dtype("cuda")` is float32 on the T4 (no native BF16; `torch.cuda.is_bf16_supported()`
  says True there only with emulation counted); the CUDA tests pass `dtype=torch.float16`
  explicitly and also cover float32. BF16 through the kernel is not tested; an A100 run in S11 is
  its first.
- D12 T4 golden ids were recorded for both models with the reference backend in float16
  (`tests/golden/<model>.cuda.float16.json`, with `env`). `HF` is not run on cuda
  (`hf_match_len` is `None`, as for MPS). The Triton backend's ids are reported against them, not
  asserted (`test_triton_ids_against_golden_report`). Determinism across Kaggle hosts is unmeasured;
  the `env` comparison in the golden test names a differing image or driver.
- D13 Real-model checks on the T4 (`cuda` and `parity`): (a) first-token logits against Hugging Face
  in float16 (`HF_FP16_TOL`); (b) 16 teacher-forced decode steps, Triton against reference
  (`TEACHER_TOL`), with the greedy argmax checked wherever the reference's top-two gap exceeds the
  bound. CHANGED during the session: Gemma 3 1B does not come from Kaggle Models. The Models mount
  never appeared for a kernel pushed with the API token and a Kaggle secret holding a Hugging Face
  token raised `ConnectionError` from `kaggle_secrets` in API-pushed kernels (runs 9 and 10), so
  Sourav chose a private Kaggle dataset, `<user>/nanoserve-gemma-3-1b-it`, of the eight files of
  `./models/google__gemma-3-1b-it` (sha256 manifest `GEMMA_MANIFEST` in `scripts/kaggle_run.py`,
  checked file by file in the kernel). The Gemma license applies to that dataset, so it stays
  private. No Hugging Face token goes to Kaggle, and `tests/test_kaggle_run.py` pins that no script
  names the secret route.
- D14 The flaky `test_runner_matches_paged_runner_and_hf` (risk 17): the ledger records no CI flake
  during S10, and `VS_PAGED` is still exactly 0; risk 17 stays open and was not re-measured.
- D15 The interface changes are listed under "Interfaces: S10" below; the roadmap's cross-session
  `scripts/kaggle_run.py` line is superseded by them.

Decisions made during the S10 session:

- Sourav's own instructions and approvals, quoted from the ledger and from the close-out brief (not
  rulings made on his behalf):
  - 2026-12-07: "start S10".
  - 2026-12-07, asked why the plan had no Gemma 3 1B and no T4 goldens: "okay..but why are we not
    using gemma 3 1b and no golden files for the t4". He then picked "Include via Kaggle Models
    (Recommended)" for Gemma and "Record T4 goldens (Recommended)" for the goldens.
  - 2026-12-07, after the revised plan listed four asks (approve the plan with subagent-driven
    execution, a Kaggle budget of about 20 free T4 runs with a question before run 25, accept the
    Gemma license on kaggle.com, confirm the Kaggle user name): "approved". The license acceptance
    is an action on his side, so the controller checked it (the Kaggle model page showed "You've
    consented to the license for Gemma 3" in his logged-in Chrome) and did not assume it.
  - 2026-12-07, on the stuck queue: "Re-push one at a time (Recommended)", then "Delete stuck mutant
    kernel", then "Pause; retry tomorrow (Recommended)".
  - 2026-12-12: "go ahead..donot use opus anywhere wihtout asking me going forward". Every
    subagent and review since then is Sonnet at high effort unless he approves Opus (the standing
    rule, memory "no-opus-without-asking"; it overrides `~/.claude/CLAUDE.md`).
  - When Gemma did not mount (finding G2), among three options he chose "fix the access"; the
    controller proposed a cheap diagnostic run first.
  - "hf token", for the route that puts a Hugging Face token in a Kaggle secret (it failed in runs
    9 and 10; the ledger does not date this answer).
  - For the private Kaggle dataset of the Gemma files he chose "option 1" (the ledger has it as
    "1").
  - 2026-12-30: "open PR 1 now and edit the issue", and for the merge of PR #59: "ok".
  - The merge of this close-out PR has not been asked yet; an earlier approval never carries over.
- The commit trailer is now `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` (the model
  that wrote the commits; it replaces the S01 text `Claude <noreply@anthropic.com>` for new commits).
  The first 12 commits of `feat/16-triton-decode` (up to `e5bdf0a`) carry the older trailer; the
  squash message carries the new one. PR bodies still end with "Generated with Claude Code".
- Every `Ruling:` line in the session ledger (made by the controller, the main session, on
  Sourav's behalf unless a line above says otherwise), with what it costs if wrong, as the ledger
  writes it:
  - P1 (pre-flight): Task 1 adds `scripts/kaggle_probe.py`, run by `run.py` with the venv's Python
    after the install on every marker (environment, the `/kaggle/input` tree, the Gemma manifest,
    and a Gemma float16 prefill of a 600-token past-window prompt that logs `isfinite` of the final
    hidden states and logits), because `run.py` is standard library only and the plan named no home
    for that code. Its result is diagnostic and never changes the exit code. Cost if wrong: an
    intermediate-layer overflow that recovers to finite goes unseen; the D13 tests would still fail
    on bad numbers.
  - P2: `test_kernel_resources` asserts that the compiled kernel exposes integer `n_regs` and
    `n_spills` (so it checks something) and records them. Cost if wrong: none.
  - P3: Task 4's "golden cases fail" clause is void, because the cuda golden pairs exist only from
    the second D12 commit. Cost if wrong: none.
  - T1a: the Gemma constants start empty and no model source is attached while the version is
    `None`. Cost if wrong: one extra commit.
  - T1b: `TORCH_CUDA_INDEX_URL` starts at cu126 pending the probe. Cost if wrong: one probe rerun
    (it was wrong: K1).
  - T1c: in-kernel exit codes 6 (a setup step failed) and 7 (a step used up its time budget) are
    kept; they collide with neither the local 10 to 15 nor pytest's 0 to 5. Cost if wrong: one
    rename. Recorded as an interface below.
  - T1d: until the stale-output cleanup existed, the controller deleted `artifacts/kaggle/<slug>/`
    before every run and read numbers only from a log whose nonce matched. Cost if wrong: none.
  - T1e: the probe ran without the Gemma source (Kaggle still answered 403 on the files), and the
    Gemma manifest and float16 checks moved to the first run with the source attached. Cost if
    wrong: none in runs; the Gemma facts arrived later.
  - K1: `TORCH_CUDA_INDEX_URL` is `https://download.pytorch.org/whl/cu132`, passed as the extra
    (preferred) index with PyPI as the default, and the probe asserts `torch.__version__ ==
    "2.15.0+cu132"`. Cost if wrong: one rerun.
  - K2: launches pass `enable_fp_fusion=True` (today's default, pinned against 3.10's change) and
    the runner exports `TRITON_DEFAULT_FP_FUSION=1`. Cost if wrong: none.
  - C1 (concurrency): the Task 1 probe follow-up and Task 2 ran at the same time on one worktree,
    each staging only its own files by path (disjoint file sets); this knowingly broke the skill's
    no-parallel-implementers rule to save a serial wait on the kernel, and was extended to three
    writers later. Cost if wrong: a mixed commit, which the per-task review packages would have
    caught.
  - K4: the runner's pytest commands add `-o junit_family=xunit1` (200 `PytestWarning`s said
    `record_property` is incompatible with `xunit2`). Cost if wrong: none.
  - G1: `GEMMA_MODEL_VERSION = 1` (the instance's version number from `kaggle models get
    google/gemma-3`; 2,039,043,400 bytes) and the next run proves the mount. Cost if wrong: that
    run's probe reports no mount. It was wrong in effect: the mount never appeared (G2), and the
    constant is gone with the Models route.
  - T3a: the `MODEL_TOL` commit also asserts the reference logits finite and accumulates with a NaN
    check (Python's `max()` drops a NaN). Cost if wrong: a bound set from a run that hid a NaN; the
    next run would have failed loudly.
  - T4a: the unseeded-rows generator test gets its own cuda expectation measured on the T4 (the
    same seed reproduces batched draws over 12 steps; a batched call advances the shared
    generator; batched row 0 equals serial row 0 on step 1 only), because batched and serial draws
    differ on CUDA (run 7: batched `[33, 2, 19, 34]` against serial `[33, 2, 21, 45]`). Cost if
    wrong: one more run.
  - T4b: the tolerance commit adds the no-infinity guard test and the two KV-sizing measurements
    (`measure_cuda_free_kv_bytes`, `measure_cuda_pool_blocks`). Cost if wrong: none.
  - T4c: TOPP on cuda follows D9: more draws (`TOPP_CUDA_DRAWS`), not a smaller `SEPARATION`.
    Cost if wrong: one more run.
- Other decisions the ledger records without a `Ruling:` line: findings K1 to K4 and G2 (above and
  in the evidence); the Task 2 no-window deviation (a window as long as a block-table row, so
  `start` is 0), which the Task 2 reviewer ruled exactly equivalent; the controller proposing the
  diagnostic run before a new Kaggle token; the Task 5 cleanup leaving some minors open on purpose
  (risks 36 to 44); the pre-merge fixes M1 to M3.
- Review outcomes are in the S10 evidence ("The reviews").

Rulings from the S11 plan (D1 to D16), as they landed in the code. The plan is
`docs/superpowers/plans/2026-12-30-s11-container-modal-baseline.md`; its plan review
(`.superpowers/sdd/s11-plan-review.md`, Sonnet) found 3 Critical and 15 Important and every one is
answered in the plan. The plan states a cost if wrong for D2 and D3 only; the other lines give what
the ruling does and where it lives.

- D1 (PR split and order): five feature PRs, then the close-out, never stacked: PR 1 README and plan
  (`Refs #18`), PR 2 container (`Closes #15`), PR 3 harness, vLLM runner and Modal helpers (`Refs
  #14`), PR 4 the Modal app with the preflight and dry-run evidence (`Closes #14`), PR 5 the results
  generator, the reported run and the README (`Closes #18`). Executed as planned (PRs #61, #62, #63,
  #65, #66).
- D2 (two environments, one container): vLLM 0.36.0 needs torch 2.14.0 and nanoserve uses 2.15.0, so
  one Modal image holds two venvs and one GPU container runs the engines one after the other. Cost if
  wrong (the plan's): a reader wanting one environment finds two; both stamps are in the JSON.
- D3 (what nanoserve means on the A100): `NANOSERVE_DEVICE=cuda`, `NANOSERVE_ATTENTION_BACKEND=
  triton`, `TRITON_DEFAULT_FP_FUSION=1`, bfloat16, `NANOSERVE_REQUIRE_CUDA=1` for CUDA test runs;
  `server.engine.attention_backend == "triton"` is checked from `/health` before the sweep. Cost if
  wrong (the plan's): if the Triton backend is slower than the reference on this GPU, the baseline is
  still the shipped CUDA path, and the stamp says which backend ran. (The reference backend was not
  run on the A100, so whether the kernel is faster than it there is unmeasured.)
- D4 (harness): `run_sweep` takes `hardware`, `server_stamp`, `checkpoint_path`, `on_point` and
  `resume`; a partial result is `<name>.partial.json` with `"complete": false`; `load_results`
  rejects it; `headline_ratio` also compares `client_settings` and treats a field missing on both
  sides as not comparable.
- D5 (fixed-length workload): disjoint consecutive windows of exactly 213 token ids from the pinned
  ShareGPT sample, re-encoded and checked, 219 output tokens with `ignore_eos`; the sizes are the
  means of the committed Mac row (derived: 63771 / 300 = 212.6 and 65682 / 300 = 218.9); the run
  checks that each point's token totals equal `num_ok` times the sizes (Ruling T3a).
- D6 (Modal steps): read-only checks, then `fetch`, visit A, visit B, visit C, each announced by name
  and waiting for a go-ahead; after each, `modal app list` and `modal container list` show nothing.
- D7 (bfloat16 on CUDA, R11): bfloat16 cases in measure mode with no tolerance, gated on
  `torch.cuda.is_bf16_supported(including_emulation=False)`; pinned from the A100 maxima by R11.
- D8 (spend cap in code): `RATES`, `estimate_cost`, the ledger, `assert_within_cap`,
  `timeout_seconds`; `retries=0`, a single container, explicit `cpu=8` and `memory=32768`.
- D9 (checkpoints survive the container): the results Volume is committed after every point and
  each engine; a failed engine returns what exists.
- D10 (image layers and lock): dependency layers from the copied `pyproject.toml` and `uv.lock`; the
  repository is cloned at run time; `sha256(uv.lock)` of the clone must equal the image's;
  `NANOSERVE_GIT_COMMIT` is not set on Modal (it would make `git_dirty` null).
- D11 (container): `python:3.12-slim`, `build-essential`, uv pinned by tag, `TORCH_INDEX` build arg
  (CI passes the CPU index), `HOST=0.0.0.0`, a non-root user; compose with the `vllm/vllm-openai:
  v0.36.0` image. The CUDA flavour is not built or run anywhere in S11.
- D12 (not in S11): the `v0.1.0` tag and release media (S12); Gemma is not benchmarked.
- D13 (vLLM stamp): dtype, `max_model_len`, `gpu_memory_utilization`, argv, the vLLM venv's torch and
  CUDA, the logged KV capacity and `vllm_version` in `server.engine`; Modal `cpu`, `memory`, the GPU
  name and the driver in `server.env`.
- D14 (repo URL, risk 38): `scripts/repo_url.py: clone_url`; `scripts/kaggle_run.py` and
  `bench/modal_app.py` derive the clone URL from `git remote get-url origin`.
- D15 (README and GIF): PR 1 fixes the stale text with a GIF from the Mac row; PR 5 replaces it with
  the A100 results and adds the Linux CUDA, Docker and Modal sections.
- D16 (CI and byte-identical outputs): `--extra bench` in the `test` job, a `results` job, and
  `make results-check` inside `make check`; the SVG has a fixed hash salt and no date. The CI `results`
  job passed on Linux, so the SVG is checked byte for byte.

Decisions made during the S11 session:

- Sourav's own words, quoted from the ledger, the close-out brief and the plan (not rulings made on
  his behalf):
  - 2026-12-30: "yes proceed with s11 and 5 dollar modal spend is approved..also update the readme to
    the latest stage..add a nice video gif as well...the modal account is localforindia one". The
    Modal profile is `localforindia-10`; the $5 is the total for S11.
  - 2026-12-30, on the commit trailer: "Yes, strike out the Sonnet 5.5. Co-authored with Claude is
    fine." The trailer is now plain `Co-Authored-By: Claude <noreply@anthropic.com>`.
  - On the Gemma dataset (S10, recorded in the S10 ledger and the S10 decisions above): "hf token",
    then "1". S11 does not benchmark Gemma.
  - 2026-12-31, on the plan: "yes ..please start the run now..around 5 dollar is there as free
    credits" (the ledger reads it as approving the plan and the start; Modal runs only at Task 7, the
    $5 cap and the per-run announcement stand).
  - Each Modal step, asked by name with its resources and hard maximum: "yes" for the fetch
    (about $0.14, first attempt); "go ahead with the fix" for the second fetch attempt; "yes" for
    visit A (the preflight, about $1.27 at most); "yes" for visit B (the dry run, about $1.04 at
    most); "ye" for visit C (the reported run, projected $1.55, hard maximum $2.21).
  - Merges, each asked: PR #61 "yes go ahead"; PR #62 "ok"; PR #63 "yes go ahead"; PR #65 "yes";
    PR #66 "yes" (after a /context). The merge of this close-out PR has not been asked yet.
  - 2027-01-02, on the three close-out questions: "please proceed with your recommendations". Done:
    the repository description states the measured result (risk 8); no `v0.1.0` tag (S12 owns it);
    both Modal Volumes are kept; Sourav adds the `docker` and `results` jobs to the required checks.
  - The standing rule of 2026-12-12 holds: no Opus subagent or review without asking Sourav first
    ("donot use opus anywhere wihtout asking me going forward"; memory "no-opus-without-asking";
    it overrides `~/.claude/CLAUDE.md`). Every implementer and reviewer in S11 was Sonnet at high
    effort.
- Every `Ruling` line in the session ledger and in the task context (made by the controller, the
  main session, on Sourav's behalf unless a line above says otherwise), with what it costs if wrong
  (the ledger's words where it has them; "(reading)" marks a cost the ledger does not state, which is
  my reading of the ruling):
  - P1 (pre-flight): the Mac GIF's tape uses `uv run python -c` on the committed JSON and no new
    CLI, so PR 1 stays docs-only. Cost if wrong: a longer command on screen.
  - P2: visits A and B run from the PR 4 branch commit pushed to `origin` (Modal clones it); the
    reported run uses merged `main`. Cost if wrong: the preflight evidence is of a commit that
    differs from `main` by the PR 4 diff only.
  - T2a: the compose services are alternative profiles (one engine at a time), with matched
    explicit values in one place (`bench/pins.py`). Cost if wrong: a reader must pick a profile.
  - T3a: `check_fixed_len_totals` applies to the successful requests only (`num_ok` times the
    sizes), because a saturated point legitimately times out; an all-failed point raises. Cost if
    wrong: a point with failures is not checked for exactness (it is excluded from the headline
    anyway, `num_failed` must be 0).
  - T5a: `orchestrate` does not start vLLM when nanoserve failed (an unpaired result wastes GPU
    time). Cost if wrong: Sourav must rerun vLLM separately.
  - T5b: the bfloat16 tolerances are enforced by a test that fails when `PENDING_MEASUREMENT` is
    non-empty and an A100 or vLLM result is committed under `bench/results` (PR 3 cannot require
    pinned tolerances, since the A100 visit comes after it). Cost if wrong (reading): a pin could be
    skipped until the first A100 result is committed, when the test fails.
  - T6a (release path): `Ledger.release(label, reason)` offsets a reservation only when the run
    provably failed before a GPU container billed time (no `started.json` on a readable Volume and a
    client-side error class); entries are never deleted. Cost if wrong (reading): a released
    reservation that did bill would understate the spend.
  - T6b (approval in code): `--approved-usd X` is required and must be at least the computed
    estimate; the entrypoint prints the estimate and the profile and refuses any profile but
    `localforindia-10` unless `--profile-ok` names the active one. Cost if wrong (reading): a refused
    command, not money.
  - T6c: both sweeps run as subprocesses of the GPU function (`bench.run_ours`, `bench.run_vllm`), so
    signals reach process groups; `--max-model-len` and `--gpu-memory-utilization` are passed
    explicitly from `bench.pins`. Cost if wrong (reading): a settings drift between engines, which
    `headline_ratio` now checks when both carry the values.
  - T6d (environment): the nanoserve environment of D3, `/health` must say `triton`,
    `NANOSERVE_GIT_COMMIT` unset on Modal. Cost if wrong (reading): a run on the wrong backend is stopped
    before the sweep (review I3) instead of producing a baseline.
  - T6e (image): two venvs, dependency layers from the lock, the clone at run time, two Volumes
    (assets, results), no `HF_TOKEN` anywhere. Cost if wrong (reading): one rebuilt image.
  - T6f (resources): `A100-40GB`, `retries=0`, one container, `cpu=8`, `memory=32768` MiB, the
    timeout derived from the remaining budget; `fetch` on CPU with 16 GiB. Cost if wrong (reading):
    a CPU-bound load generator would understate throughput; CPU use was not measured in S11.
  - T6g: the preflight runs ten ordered checks (GPU, `nvidia-smi`, checkout, both torch builds,
    `vllm --version`, the CUDA tests, the Qwen3 parity cases, the vLLM ready line, the GPU freed),
    stopping at the first failure. Cost if wrong (reading): a later check's failure would show up
    in a paid run instead.
  - Controller ruling of round 2 (the image build failure): the fix was verified by the controller
    (an offline render, six mutants and the tests) instead of a full subagent re-review, because it
    was narrow and mechanically checked. Cost if wrong: another failed build (about $0).
  - T7a: no second A100 visit re-confirms the bfloat16 pins, which rest on visit A and R11. Cost if
    wrong: a later A100 run may need a retune.
  - The reported plan (controller decision after visit B): 100 requests per point for both
    workloads (it matches the Mac row and tightens the p95); the 45-minute hard timeout and the
    $2.2124 reservation are unchanged; the projection was about 31 minutes (derived). Cost if wrong
    (reading): the run could have reached the 45-minute hard timeout; it took 1346.9 s (about 22.4
    minutes, derived), under the projection.
  - T8a: no separate task review for Task 8; the PR 5 whole-branch review covers it. Cost if wrong:
    a generator defect found later than a task review would have found it (none was found).
  - Also recorded in the ledger without a number: the Task 5 known flaky test (`tests/test_sweep.py`
    signal test, S09's risk 31 class, passed on rerun); Task 6's `max_containers=1` because the SDK
    has no `concurrency_limit`; one function per plan (`run_both_dry`, `run_both_reported`) because a
    function's timeout is fixed at declaration; the ledger kept under `~/.nanoserve` so a fresh clone
    does not forget the spend.
- Review outcomes are in the S11 evidence ("Mutants and reviews").

## Interfaces now frozen for S12 to S13

The sections below carry every earlier session's interfaces unchanged unless a line says an S08,
S09 or S10 change; the S08 interfaces (the async engine, the HTTP contract, the examples, and the
scripts) are in the block that starts "Async engine, server, examples, and scripts", the S09
interfaces (the `/health` body, the engine stats, the env stamp keys, and the `bench` package) are
in the block that starts "Benchmark harness, `/health` body, engine stats, and the env stamp", and
the S10 interfaces (the Triton backend, the backend check, the runner's block tables, the Kaggle
runner and its exit codes, the T4 goldens) are in the block that starts "CUDA path, the Triton
backend, and the Kaggle runner".

Config (`nanoserve/config.py`), frozen in S02:

- `DEVICES: tuple[str, ...] = ("cuda", "mps", "cpu")`, in auto-select order.
- `resolve_device(preferred: str | None) -> str`.
- `default_dtype(device: str) -> torch.dtype`.
- `EngineConfig` dataclass: `model`, `model_dir`, `dtype`, `device`, `seed`, `block_size`,
  `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, `gpu_memory_utilization`,
  `num_kv_blocks`, `enable_preemption`, `preemption_mode`, `attention_backend`;
  `EngineConfig.from_env(**overrides)`.
- `SamplingParams` dataclass: `max_tokens`, `temperature`, `top_k`, `top_p`, `stop`,
  `stop_token_ids`, `ignore_eos`, `seed`; property `is_greedy`.

Utils (`nanoserve/utils`, all exported in `__all__` together with `now`):

- `get_logger(name: str = "nanoserve") -> logging.Logger`.
- `log_json(logger, event: str, *, level: int = logging.INFO, **fields) -> None`.
- `log_step(logger, **fields) -> None` (DEBUG).
- `ENV_STAMP_KEYS: tuple[str, ...]` and `env_stamp() -> dict[str, Any]` (exactly those keys; S09
  appended `"git_commit"` and `"git_dirty"` at the end, and added `git_state()`; see the S09
  interfaces).
- `StepTimer` (context manager with `.elapsed`) and `RequestTiming` (`arrival`, `first_token`,
  `token_times`, `finish`; `record_token`, `record_finish`; `ttft`, `itls`, `num_output_tokens`,
  `latency`).

Tokenizer (`nanoserve/tokenizer.py`):

- `Tokenizer(model_id_or_path, trust_remote_code=False)` with `hf`, `eos_token_id`,
  `pad_token_id`, `encode`, `apply_chat_template` (returns `list[int]`; S08 added a
  `chat_template_kwargs` parameter, see the S08 interfaces), `decode`.
- `Tokenizer.new_detokenizer(prompt_token_ids) -> IncrementalDetokenizer`.
- `IncrementalDetokenizer(hf_tokenizer, prompt_token_ids)` with `add_token(token_id,
  finished=False) -> str`, `flush() -> str`, and property `finished`. `add_token` after finishing
  raises `RuntimeError`.
- `PROMPT_CONTEXT_TOKENS = 5`.

KV cache (`nanoserve.kv`, exports `BlockAllocator`, `BlockTable`, `KVCache`, `OutOfBlocksError`,
`compute_num_kv_blocks`), frozen in S03:

- `class OutOfBlocksError(RuntimeError)`: the pool is exhausted. It is a normal condition under
  load.
- `BlockAllocator(num_blocks: int)`; `num_blocks` must be a positive integer, else `ValueError`.
  - Properties `num_blocks`, `num_free_blocks`, `num_used_blocks`.
  - `allocate() -> int`: FIFO free list, so a fresh allocator yields 0, 1, 2, and a freed block
    goes to the back of the line; the reference count becomes 1; raises `OutOfBlocksError`.
  - `incref(block_id: int) -> None` (`RuntimeError` on a free block), `free(block_id: int) ->
    None` (drops one reference, frees at zero, `RuntimeError` on a double free),
    `ref_count(block_id: int) -> int`, `can_allocate(num_blocks: int) -> bool` (`ValueError` for a
    negative or non-integer count).
  - `incref`, `free`, and `ref_count` raise `ValueError` for an id that is not an integer in
    `[0, num_blocks)`.
- `BlockTable(allocator: BlockAllocator, block_size: int)`; `block_size` must be a positive
  integer. Attributes `allocator`, `block_size`, `blocks: list[int]`, `num_tokens: int`; property
  `num_blocks`.
  - `blocks_needed_to_add(num_new_tokens: int) -> int`: new blocks only. It does not count a
    shared partial tail (see the S18 to-do).
  - `allocate_for(num_new_tokens: int) -> None`: atomic; `OutOfBlocksError` when the pool cannot
    supply every block; `RuntimeError` when the new tokens would be written into a shared,
    partly filled last block (copy-on-write is not implemented, S18).
  - `slot_for_position(position: int) -> int` and `slots_for_range(start: int, end: int) ->
    list[int]`: flat slots, `block_id * block_size + offset`; `ValueError` outside
    `[0, num_tokens)` (the range form needs `0 <= start <= end <= num_tokens`).
  - `fork(allocator: BlockAllocator | None = None) -> BlockTable`: the child shares every block
    and each gains one reference; a different allocator raises `ValueError`.
  - `free() -> None`: releases every block; a second call does nothing.
- `KVCache(num_layers: int, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int,
  dtype: torch.dtype, device: str)`. The sizes must be positive integers and `dtype` a
  floating-point dtype, else `ValueError`. Attributes `k_cache` and `v_cache` (lists of one
  `(num_blocks * block_size, num_kv_heads, head_dim)` tensor per layer, zero-filled) and the
  constructor arguments; property `num_slots` (`num_blocks * block_size`).
  - `bytes_per_token() -> int`: `2 * num_layers * num_kv_heads * head_dim * element_size`, with
    the element size read from the pool.
  - `write(layer: int, slot_mapping: torch.Tensor, key: torch.Tensor, value: torch.Tensor) ->
    None`: `slot_mapping` is 1-D int64; `key` and `value` are `(len(slot_mapping), num_kv_heads,
    head_dim)` in the pool's dtype and on the pool's device. Layer, shapes, dtypes, and devices
    are checked before the first copy (`ValueError`); slot values are not (R8).
  - `gather(layer: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`: keys
    and values, each `(len(slot_indices), num_kv_heads, head_dim)`; `slot_indices` must be 1-D;
    slot values are not checked.
- `compute_num_kv_blocks(free_bytes: int, gpu_memory_utilization: float, bytes_per_token: int,
  block_size: int) -> int`: `int(free_bytes * gpu_memory_utilization) // (bytes_per_token *
  block_size)`. `ValueError` for `free_bytes < 0`, a utilization outside `(0, 1]` (NaN and bool
  included), a non-positive `bytes_per_token` or `block_size`, and when fewer than one block fits.

Attention (`nanoserve.attention`, exports `AttentionMetadata` and `paged_attention_reference`),
frozen in S03:

- `AttentionMetadata(slot_mapping: torch.Tensor, query_lens: list[int], context_slots:
  list[torch.Tensor])`, a dataclass with property `num_seqs`. `slot_mapping` is `(num_tokens,)`
  int64; `context_slots[i]` is a 1-D int64 tensor of the physical slots of sequence `i`'s whole
  live context, including the tokens written this step. The invariant: sequence `i`'s new tokens
  are the last `query_lens[i]` entries of `context_slots[i]`, and `slot_mapping` is the
  concatenation of those entries in sequence order. It is not checked, because comparing slot
  values would force a device sync on every layer.
- `paged_attention_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
  kv_cache: KVCache, layer: int, meta: AttentionMetadata, scale: float, *, sliding_window: int |
  None = None) -> torch.Tensor`. `query` is `(num_tokens, num_query_heads, head_dim)`; `key` and
  `value` are `(num_tokens, num_kv_heads, head_dim)` in the cache's dtype. It writes this step's
  K/V into the pool, gathers each sequence's context, expands KV heads by `repeat_interleave`,
  and runs a causal softmax in float32. Query row `j` of a sequence sits at absolute position
  `s_len - q_len + j`. The output is `(num_tokens, num_query_heads, head_dim)` in the dtype of
  `query`. (`sliding_window` was added in S05; the first seven arguments are the S03 signature.)
  - Sliding window (S05): `sliding_window` is keyword-only and last. A query at absolute position
    `p` attends keys `c` with `p - window < c <= p` (the last `window` keys, its own included; HF's
    `sliding_window_overlay`). `None` is full causal attention, bit for bit as in S03. Otherwise
    an integer `>= 1` (`ValueError` for 0, negatives, bool, float, str), checked before the pool
    write. The reference still gathers the whole context and masks it. The row position
    `s_len - q_len + j` assumes `context_slots` starts at absolute position 0 (see the S18
    to-do).
  - Validation (`ValueError`, before any write): 3-D tensors; matching `key` and `value` shapes
    and token counts; `head_dim` and `num_kv_heads` equal to the cache's; query heads a multiple of
    KV heads and at least 1; floating-point `query`; K/V dtype equal to the cache dtype; `query`
    and `context_slots` on the pool's device type; `context_slots` int64 and 1-D; integer
    `query_lens` with each at least 1 and at most its context length; a non-empty batch;
    `sum(query_lens)` equal to the token count; `slot_mapping` of shape `(num_tokens,)`; a layer in
    range; `sliding_window` as above.

Model (`nanoserve.model`, exports `Gemma3ForCausalLM`, `ModelConfig`, `Qwen3ForCausalLM`, and
`build_model`; the other names below are imported from their submodules), frozen in S04 and
extended in S05. `nanoserve/model/loader.py`:

- `ModelConfig`, a dataclass: `model_type: str`, `vocab_size: int`, `hidden_size: int`,
  `num_hidden_layers: int`, `num_attention_heads: int`, `num_key_value_heads: int`,
  `head_dim: int`, `intermediate_size: int`, `rms_norm_eps: float`, `rope_theta: float`,
  `max_position_embeddings: int`, `tie_word_embeddings: bool`, then the defaulted fields
  `layer_types: list[str]` (S05; one `full_attention` or `sliding_attention` per layer;
  `load_config` always fills it, all `full_attention` for Qwen3), `sliding_window: int | None`,
  `rope_local_theta: float | None`, `query_pre_attn_scalar: float | None` (all S05; `None` for
  Qwen3), `eos_token_ids: list[int]` (default empty), and `extra: dict[str, Any]` (default empty;
  the whole `config.json`). For Gemma, `rope_theta` is the GLOBAL theta (full attention layers)
  and `rope_local_theta` the sliding-attention one. Property `num_query_groups`
  (`num_attention_heads // num_key_value_heads`). `max_position_embeddings` is the checkpoint's
  own field (40960 in Qwen3-0.6B, 32768 in Gemma 3 1B), not the context length.
- `LAYER_TYPES = ("full_attention", "sliding_attention")` and `SUPPORTED_MODEL_TYPES =
  ("gemma3_text", "qwen3")`: the shared constants (S05). The registry keys are tested equal to
  the second.
- `load_config(path) -> ModelConfig`: reads `<path>/config.json` and `generation_config.json` if
  present, and dispatches on `model_type`. The Qwen3 rules are S04 R1 and R4, unchanged. The
  `gemma3_text` rules are S05 R3, R5, and R6 above: `layer_types` read when present, else derived
  from `sliding_window_pattern`, else it raises; required `sliding_window`,
  `query_pre_attn_scalar`, `hidden_activation == "gelu_pytorch_tanh"`, and both thetas; rejects
  `attention_bias`, non-null softcaps, bidirectional attention, non-default rope types, nested
  objects in `rope_scaling`, and the multimodal `gemma3` / `text_config` shape;
  `tie_word_embeddings` defaults to true. `eos_token_ids` is `[1, 106]` for the 1B.
- `load_weights(path, device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]`: every
  `*.safetensors` shard in sorted order, one tensor at a time, each moved and cast as it is
  read, keyed by the checkpoint's own names. No shard raises `FileNotFoundError`; a key in two
  shards raises `ValueError`.
- `download_model(model: str, model_dir: str, token: str | None = None) -> str`:
  `snapshot_download` into `<model_dir>/<model with "/" as "__">`, fetching `*.safetensors`,
  `*.json`, `*.model`, `*.txt`, and `tokenizer*` only. Returns the local path.
- `resolve_model_path(model: str, model_dir: str, token: str | None = None) -> str`: `model`
  itself when it is a directory, else the cached directory when it holds a `*.safetensors` file,
  else `download_model`.
- `hf_token_from_env() -> str | None`: `HF_TOKEN`, or `None` when unset or empty.

`nanoserve/model/layers.py` (plain functions over tensors; weights are `(out_features,
in_features)`; no `nn.Module`):

- `rms_norm(x, weight, eps: float) -> Tensor`: Qwen3's op order (S04 R2). Used on the hidden state
  and per head as QK-Norm.
- `rms_norm_gemma(x, weight, eps: float) -> Tensor` (S05): everything in float32,
  `x * rsqrt(mean(x^2) + eps) * (1 + weight)`, cast to `x.dtype` last.
- `build_rope_cache(positions: Tensor, head_dim: int, theta: float, dtype: torch.dtype) ->
  tuple[Tensor, Tensor]`: `cos, sin`, each `(len(positions), head_dim)`, neox layout, computed in
  float32 on the positions' device and then cast. `positions` is a 1-D integer tensor (any
  integer dtype, bool rejected); `head_dim` a positive even integer; `theta` a positive finite
  number; else `ValueError`.
- `apply_rope(q, k, cos, sin) -> tuple[Tensor, Tensor]`: `q` is `(T, num_query_heads, head_dim)`,
  `k` is `(T, num_kv_heads, head_dim)`, `cos` and `sin` are `(T, head_dim)`.
- `swiglu_mlp(x, gate_weight, up_weight, down_weight) -> Tensor`: `down(silu(gate(x)) * up(x))`.
- `geglu_mlp(x, gate_weight, up_weight, down_weight) -> Tensor` (S05): `down(gelu_tanh(gate(x)) *
  up(x))`, the tanh approximation.
- `scaled_embedding(input_ids, weight, scale: float) -> Tensor` (S05): the embedding rows times a
  float32 scalar tensor cast to the weight dtype, HF's order (in BF16 the scale `sqrt(hidden)` is
  rounded first).
- `linear(x, weight) -> Tensor`: `x @ weight.T`, no bias.

`nanoserve/model/base.py` (S05; moved out of `qwen3.py`):

- `_check_attention_backend(attention_backend: str, device: str) -> None` (S10 added `device` and
  relaxed the S05 form, in which `"triton"` raised `NotImplementedError` naming S10): see the S10
  interfaces; `build_model` and the base constructor both call it.
- `PagedCausalLM(weights, config, device, dtype, attention_backend="reference")`: the shared base.
  The constructor checks the backend, then the weight dict against the config: a missing key, a
  wrong shape, a wrong dtype, or a wrong device type raises `ValueError` listing up to the first
  5 problems, prefixed `invalid <name> weights`; unexpected keys are ignored. The LM head
  follows `tie_word_embeddings` (S04 R3). Attributes `config`, `device`, `dtype`,
  `attention_backend`, `weights` (a shallow copy, minus a dropped tied `lm_head.weight`), and
  `scale` (set by the subclass); properties `num_layers`, `num_kv_heads`, `num_query_heads`,
  `head_dim`. A subclass sets the class attribute `name`, implements `_expected_shapes()` and
  `forward`, and overrides `_final_norm(x)`. `compute_logits(hidden, indices)` is here: the
  rows `indices` (1-D int64 on the model's device, not range-checked), then the final norm,
  then the head (the embedding matrix for a tied model); returns `(len(indices), vocab_size)` in
  the model dtype. The forward-input checks (S04 R7) are here too: they run before anything is
  written, from tensor metadata and Python values only (no device sync); the pool's layer count
  must equal the model's, and so must its KV head count, `head_dim`, dtype, and device type.

`nanoserve/model/qwen3.py`:

- `Qwen3ForCausalLM(weights, config, device, dtype, attention_backend="reference")`, a
  `PagedCausalLM` (`name = "Qwen3"`), `scale = head_dim ** -0.5`. The constructor first checks its
  config: every `layer_types` entry `full_attention` (an empty list counts) and `sliding_window`
  None, else `ValueError` naming the field (S05; this runs before the backend check).
- `forward(input_ids, positions, kv_cache: KVCache, meta: AttentionMetadata, block_tables:
  Tensor | None = None, seq_lens: Tensor | None = None) -> Tensor`: runs every layer over a flat
  batch, writes each token's K and V into the pool at `meta.slot_mapping`, and returns the
  hidden states `(T, hidden_size)` in the model dtype, not final-normed. `input_ids` is 1-D int32
  or int64; `positions` is 1-D of any integer dtype; both have the same non-zero length on the
  model's device type. `block_tables` and `seq_lens` are ignored on the reference backend. `T` is
  `sum(meta.query_lens)`.

`nanoserve/model/gemma3.py` (S05):

- `Gemma3ForCausalLM(weights, config, device, dtype, attention_backend="reference")`, a
  `PagedCausalLM` (`name = "Gemma3"`), registry key `"gemma3_text"`, `scale =
  query_pre_attn_scalar ** -0.5`. The constructor first checks its config fields (S05 R9), then
  the weights. Its `forward` has the same signature as Qwen3's and follows R7: two rope caches
  (global and local theta) built once per forward, and each layer passes `sliding_window=
  config.sliding_window` to attention when its `layer_types` entry is `sliding_attention`, else
  `None`. Its final norm is `rms_norm_gemma`.

`nanoserve/model/__init__.py`:

- `build_model(model: str, model_dir: str = "./models", device: str | None = None, dtype:
  torch.dtype | None = None, attention_backend: str = "reference") -> tuple[PagedCausalLM,
  ModelConfig, str]`: returns the model, its config, and the local checkpoint path. It rejects
  an unsupported attention backend first, before any path is resolved. It then resolves `device`
  and `dtype` through `resolve_device` and `default_dtype`, locates the checkpoint, reads the
  config, and rejects an unknown `model_type` before reading any weight (for a Hub id the files
  may already be downloaded). `_REGISTRY = {"qwen3": Qwen3ForCausalLM, "gemma3_text":
  Gemma3ForCausalLM}`; a new model is one entry there and a new `model/<name>.py`. It reads the
  weights on every call.

`scripts/download_model.py`: `python scripts/download_model.py --model Qwen/Qwen3-0.6B` (also
`--model-dir`). `--model` defaults to `MODEL_ID` and `--model-dir` to `MODEL_DIR` when those are
non-empty, else to the `EngineConfig` defaults. `main(argv) -> int` prints `Downloaded <model> to
<path>`. The token comes from `HF_TOKEN` only and is never printed or written. S05: a refused
download (`GatedRepoError`, `RepositoryNotFoundError`, an `HfHubHTTPError` with status 401 or 403,
`IncompleteSnapshotError`, `LocalEntryNotFoundError`), or a returned directory that holds no
`*.safetensors`, prints instructions to stderr (the Hub refused or could not serve the request;
accept the license; put `HF_TOKEN` in `.env` and run `uv run --env-file .env python
scripts/download_model.py --model <model>`; "HF_TOKEN is set" or "HF_TOKEN is not set", never a
value or length) and exits 1 with nothing on stdout. Other errors (`OSError`, an HTTP 500)
propagate.

Scheduler (`nanoserve.scheduler`, exports `RequestTooLargeError`, `ScheduledSequence`,
`Scheduler`, `SchedulerOutput`, `SchedulerPolicy`, `Sequence`, `SequenceStatus`), frozen in S06.
`nanoserve/scheduler/policy.py`:

- `SchedulerPolicy(max_num_seqs: int, max_num_batched_tokens: int, block_size: int,
  max_model_len: int, enable_preemption: bool = True, preemption_mode: str = "recompute",
  enable_chunked_prefill: bool = True)`, a frozen dataclass. **Interface change:** `max_model_len`
  is a new required fourth field, so a positional call written against the reference tree (where
  `enable_preemption` was fourth) fails. The four sizes must be positive integers (any integer
  type, numpy included, is stored as `int`; `bool`, float, and str raise `ValueError`), the two
  switches must be bools, and `preemption_mode` accepts only `"recompute"` (`"swap"` raises
  `ValueError` with "swap preemption is not implemented", anything else raises too). Every field
  is validated at construction and nothing can change afterwards.
- `SchedulerPolicy.from_engine_config(cfg: EngineConfig) -> SchedulerPolicy`: copies the four
  sizes and `enable_preemption` and `preemption_mode`, and leaves `enable_chunked_prefill` at its
  default (True). `cfg.max_model_len` None raises `ValueError` naming it: the engine resolves it
  from the loaded model first.

`nanoserve/scheduler/request.py`:

- `SequenceStatus`: `WAITING`, `RUNNING`, `PREEMPTED`, `FINISHED_STOPPED`, `FINISHED_LENGTH`,
  `FINISHED_ABORTED`; property `is_finished` (the last three).
- `Sequence(prompt_token_ids: list[int], sampling_params: SamplingParams, request_id: str | None
  = None)`. The prompt must be a non-empty `list` or `tuple` of non-negative integers (`bool`,
  float, str, numpy arrays, and tensors are rejected) and is copied into a list of `int`; ids are
  not checked against a vocabulary size (the engine does that). `sampling_params` must be a
  `SamplingParams`. `request_id` is None (then `req-<seq_id>`) or a non-empty string. Every
  failure is a `ValueError` raised before the sequence takes its `seq_id` from the process-wide
  counter. Attributes: `seq_id`, `request_id`, `prompt_token_ids`, `output_token_ids`,
  `sampling_params`, `status`, `num_computed_tokens`, `block_table`, `timing`, `finish_reason`,
  `num_scheduled_tokens`. Properties: `prompt_len`, `num_output_tokens`, `total_tokens`,
  `num_tokens_to_process` (`total_tokens - num_computed_tokens`), `is_prefill` (more than one
  token to process), `last_token_id`.
  - The invariant: the KV cache holds the positions `[0, num_computed_tokens)`. A step computes
    `[num_computed_tokens, num_computed_tokens + num_scheduled_tokens)`, and when that reaches
    `total_tokens` it samples one token. The same rule covers a fresh prefill, a chunked
    prefill, a decode, and a recompute after preemption.
  - Methods: `all_token_ids()`; `tokens_at(start, end)` (needs `0 <= start <= end <=
    total_tokens`, else `ValueError`, never a wrapped slice); `will_sample_this_step()`;
    `advance_computed()`; `append_output_token(token_id)` (no validation: pass plain ints);
    `check_stop(eos_token_ids: int | Collection[int] | None) -> bool` (S07 widened it from
    `eos_token_id: int | None`; see the S07 interfaces below: a stop token id first, then any EOS
    id unless `ignore_eos`, then `max_tokens`; sets `FINISHED_STOPPED` with reason "stop" or
    `FINISHED_LENGTH` with "length"; on an already finished sequence it changes nothing and
    returns False, so an abort is never overwritten); `mark_stop_string()` (S07: finishes as
    "stop", never over an abort); `reset_for_recompute()` (drops
    `num_computed_tokens` and the table, sets `PREEMPTED`, keeps the output; raises
    `RuntimeError` without changing anything while the table still holds blocks; it does not
    refuse a finished sequence).

`nanoserve/scheduler/scheduler.py`:

- `class RequestTooLargeError(ValueError)`: a request no schedule could ever run.
- `ScheduledSequence(seq: Sequence, num_tokens: int)`, a dataclass: one sequence chosen for this
  step and its query length.
- `SchedulerOutput(scheduled: list[ScheduledSequence] = [], num_preempted: int = 0)`, a
  dataclass, with properties `is_empty`, `num_batched_tokens`, `num_prefill`, and `num_decode`.
  **The last two classify by chunk length, not by phase:** `num_prefill` counts scheduled
  entries with more than one token, `num_decode` those with exactly one, so a one-token prompt's
  prefill, and the last one-token chunk of a chunked prompt, count as decode.
- `Scheduler(policy: SchedulerPolicy, allocator: BlockAllocator, block_size: int)`;
  `block_size` must equal the policy's, else `ValueError`. Attributes `policy`, `allocator`,
  `block_size`, `waiting: deque[Sequence]` (queued and preempted, in priority order), and
  `running: list[Sequence]` (resident, oldest first).
  - `worst_case_blocks(seq: Sequence) -> int`: `ceil((P + M - 1) / block_size)`.
  - `check_admissible(seq: Sequence) -> None`: raises `RequestTooLargeError` when `P + M` is
    above `max_model_len`, when `worst_case_blocks` is above the pool, or, with chunked prefill
    off, when the largest prefill step (`P + M - 1` with preemption on, `P` with it off) is above
    `max_num_batched_tokens`; the message names the request, the quantity, the limit, and the
    check. It changes nothing.
  - `add_sequence(seq: Sequence) -> None`: raises `ValueError` when the sequence is not fresh
    (status WAITING, no output tokens, nothing computed, no block table) or its `request_id` is
    live (in `waiting` or `running`, whatever its status, a finished-but-unfreed sequence
    included), and `RequestTooLargeError` when `check_admissible` fails. Atomic: every check runs
    before the queues, the allocator, or the sequence change. An id is reusable once the
    sequence has been through `free_finished` or `abort`.
  - `abort(request_id: str) -> bool`: a waiting, running, or preempted sequence becomes
    `FINISHED_ABORTED` with `finish_reason == "abort"`, leaves its queue, and returns its blocks;
    returns True. An unknown id returns False, and **so does a sequence that is finished but not
    yet freed** (its status and reason are left alone, and it still needs `free_finished`). Apply
    aborts between steps, never while a step is in flight.
  - `free_finished(seq: Sequence) -> None`: releases the blocks and removes the sequence from both
    queues; `ValueError` for an unfinished one (left alone); idempotent.
  - `has_unfinished() -> bool`, and properties `num_running` and `num_waiting`.
  - `schedule() -> SchedulerOutput`: decides one step. The scheduled sequences come running
    first (oldest first), then newly admitted ones (arrival order); every one gets at least one
    token, the total is at most `max_num_batched_tokens`, and `len(running)` never exceeds
    `max_num_seqs` (a resident sequence that is not scheduled this step keeps its place and its
    blocks). Phase A gives each running sequence its next chunk and, when the free blocks run
    out and preemption is on, evicts the newest running sequence (recompute: its blocks are
    freed, its output is kept, and it goes to the front of `waiting`); evictions are counted in
    `num_preempted`. Phase B admits from the head of `waiting` in order, never skipping the
    head, and is skipped in any step that preempted. It never raises `OutOfBlocksError` (every
    allocation is pre-checked) and nothing in it catches an allocator error. With the engine
    following the step protocol below, a valid pool, and no blocks taken by hand, it returns a
    non-empty output whenever `has_unfinished()` is true, with preemption on or off, chunked
    prefill on or off. It raises `RuntimeError` in two cases: a finished sequence is still in
    `running` (before anything changes; the message names `free_finished`), and the oldest
    running sequence cannot get its blocks even with every other sequence evicted (the pool is
    smaller than admission assumed; the oldest is put back at the front of `running` and the
    newer sequences stay in `waiting`, so `abort` still works). After the call, every running
    sequence's block table already holds `num_computed_tokens + num_scheduled_tokens` tokens, so
    the engine builds the slots of this step from `seq.block_table` without allocating.
  - The step protocol, as `FakeEngine.step` in `tests/scheduler_helpers.py` does it: call
    `schedule()`; for each scheduled entry read `seq.will_sample_this_step()` BEFORE advancing;
    run the forward pass; call `seq.advance_computed()`; when it samples, `append_output_token`
    with a plain `int`, then `check_stop`, and when that returns True call
    `scheduler.free_finished(seq)` right away.

Sampler (`nanoserve.engine`, exports `SamplingMetadata`, `build_sampling_metadata`,
`make_generator`, `sample`), frozen in S06. `nanoserve/engine/sampler.py`:

- `SamplingMetadata(temperatures, top_k, top_p, is_greedy)`, a frozen dataclass of four
  one-dimensional tensors with one entry per logits row, on the logits device:
  `temperatures` float32, `top_k` int64 (zero or below disables the cut), `top_p` float32 (any
  value of at least 1.0 disables the cut), `is_greedy` bool.
- `build_sampling_metadata(params: Sequence[SamplingParams], device: str) -> SamplingMetadata`:
  packs one `SamplingParams` per row, in row order. A temperature too large for float32 is
  clamped to the float32 maximum; `is_greedy` is `SamplingParams.is_greedy`, so only a
  temperature of exactly 0 is greedy, and a temperature too small for float32 (such as 1e-50) is
  stored as 0.0 but stays stochastic.
- `make_generator(seed: int, device: str) -> torch.Generator`: the seed is checked as
  `SamplingParams` checks it (an `int` in `-2**63` to `2**64-1`; `None`, `bool`, float, str, and
  out-of-range values raise `ValueError`), and a negative seed `s` behaves as `s + 2**64`. Seed 0
  is a seed: there is no truthiness test.
- `sample(logits: torch.Tensor, meta: SamplingMetadata, generators: Sequence[torch.Generator |
  None]) -> torch.Tensor`: one token id per logits row, int64, on the logits device (zero rows
  give an empty tensor). `logits` is `(rows, vocab)` float32, float16, or bfloat16; any other
  dtype, float64 included, raises. Everything is validated before any generator is used, so a
  rejected call leaves every generator where it was. Every failure is a `ValueError`, checked in
  this order: logits not 2-D; logits dtype; zero columns; each meta tensor's shape, dtype, and
  full device (in the order temperatures, top_k, top_p, is_greedy); the length of `generators`
  (one entry per row); per non-greedy row, a missing generator, a non-`torch.Generator`, and a
  generator on another device type than the logits; non-finite `temperatures` and `top_p` (any
  row, greedy included); a negative temperature; and any row of the logits whose maximum is not
  finite (a NaN, a +inf, or an all `-inf` row; a row with some `-inf` entries and a finite
  maximum is accepted).
  - Greedy rows take one batched `argmax`, and their generator entries are ignored whatever
    they are (None is fine, and the generator is not advanced).
  - Every other row draws from its generator. Rows that share a generator object are one group,
    groups in order of first appearance, and each group runs the whole pipeline (sort, scale,
    truncate, softmax, one `multinomial` call) on its own slice of rows. A request with its own
    seeded generator is a group of one, so its token depends only on that generator and its own
    logits row, whatever else is in the batch. This is bitwise on CPU and MPS (checked at 151936
    columns too). It starts at the logits the sampler receives; the model's logits are not
    batch-invariant.
  - Scaling: sort descending, subtract each row's maximum, then divide by the temperature
    clamped into `[1e-5, float32 max]` (a temperature below 1e-5 acts as 1e-5). Truncation:
    top-k by rank first (ties never change the count), then top-p on the distribution
    renormalized over the top-k survivors (an entry is removed when the mass before it already
    reaches `top_p`; the first entry is never removed; `top_p >= 1.0` skips the cut).
  - Cost: reading the checks back takes `meta.is_greedy.tolist()` and four `bool(...)`
    reductions per call, so up to five device-to-host reads on a GPU.

Engine (`nanoserve.engine`, frozen in S07; also exports `EngineError`, `EngineGenerators`,
`LLM`, `LLMEngine`, `ModelRunner`, `ModelRunnerOutput`, `OutputProcessor`, and `RequestOutput`
next to the sampler names above). `nanoserve` itself exports `LLM`, `LLMEngine`, `EngineConfig`,
`SamplingParams`, `RequestOutput`, and `__version__` (`AsyncEngine` is S08: exported from
`nanoserve.engine` only, see its interfaces below). The code is in
`nanoserve/engine/{llm_engine,model_runner,sequence}.py`.

`nanoserve/engine/llm_engine.py`:

- `LLMEngine(config: EngineConfig)`. The constructor loads the model with `build_model` (once),
  builds `Tokenizer(model_path)`, and then checks, in this order: the checkpoint names at least
  one EOS id (else `ValueError` naming the path); `max_model_len` (None means the checkpoint's
  `max_position_embeddings`, 40960 for Qwen3-0.6B and 32768 for Gemma 3 1B; a larger explicit
  value raises `ValueError`, after the weights are resident). It sizes the pool: an explicit
  `num_kv_blocks` is kept, otherwise `compute_num_kv_blocks(_free_kv_bytes(device),
  gpu_memory_utilization, bytes_per_token, block_size)`. It wires the allocator, the `KVCache`,
  the scheduler (`SchedulerPolicy.from_engine_config` on the resolved copy), the runner, the
  output processor and the generators, and logs `engine_ready` (INFO) with `model`,
  `num_kv_blocks`, `block_size`, `max_model_len`, `device`, `dtype`, and `kv_budget_bytes` (None
  when `num_kv_blocks` was explicit). The caller's config is never changed.
  - Attributes: `config` (the resolved copy, with `max_model_len` and `num_kv_blocks` filled),
    `logger`, `model`, `model_config`, `model_path`, `tokenizer`, `eos_token_ids` (a tuple,
    exactly `model_config.eos_token_ids`; the tokenizer's own EOS id is never consulted),
    `max_model_len`, `allocator`, `kv_cache`, `scheduler`, `runner`, `output_processor`,
    `generators`. The private `_seqs: dict[str, Sequence]` maps a request id to its live
    scheduler sequence; an entry always means a live sequence, and it is dropped, with the
    generator and the processor state, in the step that finishes the request.
- `add_request(prompt: str | None = None, sampling_params: SamplingParams | None = None,
  request_id: str | None = None, prompt_token_ids: list[int] | None = None) -> Sequence`: exactly
  one of `prompt` and `prompt_token_ids`. `prompt` is encoded with the tokenizer's special
  tokens (a Gemma prompt gets its one BOS). `sampling_params=None` means `SamplingParams()`.
  Atomic: it raises `ValueError` (both or neither prompt, an empty prompt, an id at or above
  `model_config.vocab_size` in the prompt or in `stop_token_ids`, a request id that is still
  queued or running) or `RequestTooLargeError` without changing the scheduler, the allocator,
  the processor, the generators, or `_seqs`. Between steps only.
- `abort_request(request_id: str) -> bool`: True when a live request was found and dropped
  (scheduler blocks, generator, processor state, and the `_seqs` entry); an unknown id returns
  False and changes nothing. Between steps only.
- `has_unfinished() -> bool`.
- `step() -> list[RequestOutput]` (under `torch.inference_mode()`): schedule, run the model,
  sample one token for each sequence that reaches its frontier this step, advance every scheduled
  sequence, then `OutputProcessor.process` per sampled row, in row order. A finished request
  gets `free_finished`, its generator released, and its processor state dropped in the same
  step. An idle engine returns `[]`; a step in which every scheduled sequence is still inside its
  prompt runs the model and returns `[]`. An empty schedule while requests are unfinished raises
  `EngineError`. A logits row with no finite maximum fails only that request (D8): it is aborted,
  `finish_reason` is `"error"`, its output has `token_id=None`, and the healthy rows are sampled
  again with their own generators. Any other exception propagates and the engine is then not
  reusable. With the logger at DEBUG it calls `log_step` with `num_scheduled`,
  `num_batched_tokens`, `num_sampled`, `num_finished`, `num_preempted`, `num_waiting`,
  `num_running`, and `num_free_blocks` (Python ints only, behind `isEnabledFor`).
- `class EngineError(RuntimeError)`: the engine cannot continue from this state (an empty
  schedule with work queued); `LLM` also raises it after an error finish (S08: it carries `texts`,
  see the S08 interfaces).
- `EngineGenerators(engine_seed: int, device: str)`: `shared` (the engine generator, seeded with
  `engine_seed`; 0 is a seed), property `num_cached`, `for_rows(rows: Sequence[tuple[str,
  SamplingParams]]) -> list[torch.Generator]` (the shared generator for a row whose `seed` is
  None, else one generator per request id, created once and cached), and `release(request_id)`
  (an id with none is fine).
- `NON_CUDA_KV_BUDGET_BYTES = 2 * 1024**3`, read at call time, and `_free_kv_bytes(device: str)
  -> int` (CUDA: `torch.cuda.mem_get_info()[0]`; else the constant).
- `LLM(model: str = "Qwen/Qwen3-0.6B", **engine_kwargs)`: builds `LLMEngine(EngineConfig.from_env(
  model=model, **engine_kwargs))`, kept as `LLM.engine`. `generate(prompts: list[str],
  sampling_params: SamplingParams | list[SamplingParams] | None = None) -> list[str]` returns one
  text per prompt in prompt order; a bare `str` for `prompts` raises `TypeError`, a list of the
  wrong length raises `ValueError` before anything is queued. `chat(messages_list:
  list[list[dict[str, str]]], sampling_params=None) -> list[str]` (S08 adds
  `chat_template_kwargs=None`) renders each chat with
  `Tokenizer.apply_chat_template` straight to ids (no second BOS). Both are atomic on the way in
  (a prompt that fails to queue aborts the ones already queued and re-raises), run the engine
  until it is idle (so also requests added through `llm.engine`, whose outputs are dropped), and
  return the concatenated `delta_text`, so a text never holds a stop string or the stop token. If a
  request ends with `"error"`, the others run to completion and then `EngineError` names the
  failed ids (the engine stays usable). Any other exception aborts this call's requests (a
  failing abort is logged, never raised over the original) and propagates; the engine is then
  not guaranteed to be reusable.

`nanoserve/engine/sequence.py`:

- `RequestOutput(request_id: str, seq_id: int, token_id: int | None, delta_text: str, finished:
  bool, finish_reason: str | None, num_output_tokens: int)`, a dataclass. `token_id` is None
  only on an error finish. `delta_text` can be empty (held back) and can carry text of earlier
  tokens. `finish_reason` is `"stop"` (EOS id, `stop_token_ids`, or a stop string), `"length"`,
  `"error"`, or None while running.
- `OutputProcessor(tokenizer: Tokenizer, eos_token_ids: Collection[int])`: `eos_token_ids` must
  be a non-empty `list`, `tuple`, `set`, or `frozenset` of ints (`bool` is not an int), else
  `ValueError`. State per registered sequence, keyed by `seq_id`: its incremental detokenizer and
  the text held back. `num_registered`; `register(seq)` (`ValueError` for a registered
  `seq_id`); `process(seq, token_id) -> RequestOutput` (`KeyError` for an unregistered sequence,
  nothing changed); `fail(seq) -> RequestOutput` (an error output with no token and no text,
  state dropped; the engine sets `finish_reason = "error"` before calling it); `cleanup(seq)`
  (idempotent). **The caller calls `cleanup(seq)` after an output with `finished=True`**, or the
  state stays registered for good.
  - `process` order (D7): append the token and record its timing; `done = seq.check_stop(eos)`;
    a token-level stop (EOS or a stop token id) is not decoded (only the detokenizer is
    flushed), any other token goes through `add_token`, plus `flush()` when `done`; only then
    `pending = held + delta`; the leftmost match over all stop strings emits `pending[:start]`,
    calls `seq.mark_stop_string()` and discards the rest; with no match and not done it holds
    the longest suffix of `pending` that is a proper prefix of a stop string; done without a
    match emits everything. Nothing of a stop string is ever emitted.

`nanoserve/engine/model_runner.py`:

- `ModelRunner(model: PagedCausalLM, kv_cache: KVCache)`, attributes `model`, `kv_cache`,
  `device`; `execute(scheduled: Sequence[ScheduledSequence]) -> ModelRunnerOutput`. It must run
  right after `Scheduler.schedule()` and before anything advances; it never advances a sequence.
  It builds `input_ids`, `positions`, and one context-slot tensor per sequence
  (`block_table.slots_for_range(0, end)`), calls `AttentionMetadata.from_context_slots`, runs
  `model.forward(input_ids, positions, kv_cache, meta)` (no `block_tables` or `seq_lens`) and
  `compute_logits` on the last row of each sequence that samples, under `torch.no_grad()`. It
  raises `ValueError` for an empty batch and for an entry whose `num_tokens` differs from its
  sequence's `num_scheduled_tokens`.
- `ModelRunnerOutput(logits, sampling_seqs, sampling_metadata)`, a dataclass: `logits` is
  `(len(sampling_seqs), vocab)` in the model dtype (zero rows allowed), and `sampling_metadata`
  has one entry per row, in schedule order.

Other S07 changes to frozen interfaces:

- `Sequence.check_stop(eos_token_ids: int | Collection[int] | None) -> bool` (the S06 parameter
  was `eos_token_id: int | None`, so a keyword call `eos_token_id=` breaks; an `int` still
  works). `None`, one int, or a `list`, `tuple`, `set`, or `frozenset` of ints; `str`, `bytes`,
  `bytearray`, `bool` entries, a dict, or anything else raise `ValueError` before the sequence
  is touched. The order is unchanged: a stop token id, then any EOS id unless `ignore_eos`,
  then `max_tokens`. `ignore_eos` turns off the whole list; `stop_token_ids` always apply.
- `Sequence.mark_stop_string() -> None`: finishes as `FINISHED_STOPPED` with `"stop"` (a stop
  string completing on the last allowed token beats `length`); an aborted sequence is left alone.
- `AttentionMetadata.from_context_slots(context_slots: list[torch.Tensor], query_lens: list[int])
  -> AttentionMetadata` (a classmethod in `nanoserve/attention/paged_attention.py`):
  `slot_mapping` is the concatenation of the last `query_lens[i]` entries of `context_slots[i]`,
  int64, on the slots' device. `ValueError` for an empty batch, a length mismatch, a
  `query_lens` entry that is not an int of at least 1 or that exceeds its context, and a context
  that is not a 1-D int64 tensor or sits on another device type. It inspects shapes, dtypes,
  devices, and Python values only (no device sync), so slot values are not checked (risk 9).

Golden ids (`tests/golden/<model with "/" as "__">.<device>.<dtype>.json`: four files,
`Qwen__Qwen3-0.6B` and `google__gemma-3-1b-it`, each on `cpu.float32` and `mps.bfloat16`):

- Keys: `model`, `device`, `dtype`, `torch`, `transformers`, `machine_note`, `max_tokens`,
  `engine` (`block_size` 16, `max_num_batched_tokens` 256, `num_kv_blocks` 128, `seed` 1234),
  `batch` ("all cases submitted together"), `hf_match_len` (an int on CPU, None on MPS), and
  `cases`. A case has `name`, `prompt_text` or `messages` (the chat case), `max_tokens`,
  `prompt_token_ids`, `output_token_ids`, and `finish_reason`. The cases are `short-1`,
  `short-2`, `short-3`, `long-chunked` (278 Qwen3 and 271 Gemma prompt tokens, past the 256
  budget, so chunked), `chat` (ends on an EOS id with `"stop"`: Qwen3 24 ids ending on 151645,
  Gemma 16 ids ending on 106), and, for Gemma only, `past-window` (595 prompt tokens, past the
  512 window). Every other case ends with `"length"` at 24 ids.
- The ids are exact only on the machine and versions recorded in the file (Apple M6, torch
  2.15.0, transformers 5.22.2). `hf_match_len` is the minimum, over the cases that diverge from
  Hugging Face greedy `generate`, of the leading ids they share; a case that matches in full
  does not diverge; with none diverging it is the longest engine output. The test compares that
  many leading ids of every case.
- `scripts/record_golden.py --model <id> --device cpu|mps [--out-dir DIR]`: records one pair.
  It submits all cases to one engine at once, runs it twice with a fresh engine each time, and
  writes nothing unless both runs agree; on CPU it also runs HF `generate` per case and refuses
  to write when a case shares fewer than `MIN_HF_MATCH` (12) ids with HF while either side has
  more. Weights come from `$MODEL_DIR` (default `./models`). Regenerate only on purpose, one
  pair at a time. It exports `case_specs`, `golden_path`, `run_engine`, `hf_greedy_ids`,
  `check_hf_matches`, `checkpoint_path`, and the constants the tests pin.
- `make test-golden` is `uv run pytest -m "parity and not cuda" -rs tests/test_golden.py`
  (needs both real checkpoints). Its CI-safe tests (no weights, no `parity` mark) read the JSON
  only: every case present, stored prompts equal the recorder's specs, the `engine` block equals
  the recorder's constants, and each Gemma prompt starts with exactly one BOS id.

Async engine, server, examples, and scripts, frozen in S08. `nanoserve/engine/errors.py` and
`nanoserve/engine/async_engine.py`; `nanoserve.engine` also exports `AsyncEngine`,
`EngineDeadError`, `InvalidRequestError`, `RequestGroup`, and `RequestSpec` (`nanoserve` itself
still exports only `LLM`, `LLMEngine`, `EngineConfig`, `SamplingParams`, `RequestOutput`, and
`__version__`):

- `class InvalidRequestError(ValueError)`: a request the client got wrong (HTTP 400), as opposed to
  a bug in the server (500). The server maps only this type and a Pydantic validation error to 400.
- `class EngineDeadError(RuntimeError)`: the engine thread stopped; `__cause__` is the failure when
  there was one (message "the engine failed and stopped"), else the message is "the engine is
  stopped".
- `RequestSpec(sampling_params: SamplingParams, prompt: str | None = None, messages:
  list[dict[str, str]] | None = None, chat_template_kwargs: dict[str, object] | None = None)`, a
  frozen dataclass: exactly one of `prompt` and `messages` (else `ValueError`), and
  `chat_template_kwargs` only with `messages`.
- `AsyncEngine(engine: LLMEngine)`: attributes `engine` and `model_name` (`engine.config.model`).
  - `start() -> None` spawns the daemon thread `nanoserve-engine` (a second call, or a call after
    `aclose`, raises `RuntimeError`); property `is_alive` (the thread runs and the engine is not
    closed); property `steps_started` (how many `step()` calls the thread has started).
  - `await submit(specs: Sequence[RequestSpec]) -> RequestGroup`: adds the specs as one group, all
    or none. Raises `InvalidRequestError` for a client error on the add path (a `ValueError` such
    as `RequestTooLargeError`, a bad stop id, a missing chat template, a jinja `TemplateError`;
    the original is `__cause__`), `EngineDeadError` when the thread stopped, `RuntimeError` before
    `start()`, `ValueError` for an empty list and `TypeError` for a non-`RequestSpec`; any other
    exception from the add path is raised as is. In every case nothing was added and the engine
    stays alive. Prompts are encoded and chats rendered on the engine thread (never on the loop).
  - `await run_on_engine_thread(fn: Callable[[LLMEngine], object]) -> object`: runs `fn(engine)`
    between steps; for tests, the server does not use it.
  - `await aclose(timeout: float = 30.0) -> None`: aborts everything live, fails every live
    stream and pending command with `EngineDeadError("the engine is stopped")`, and joins the
    thread in a worker thread (the loop is never blocked). Idempotent. Raises `RuntimeError` if
    the thread does not exit within `timeout` or left requests behind after a clean stop.
  - Threading rules: the engine thread is the only thread that touches the engine; commands
    (submit, abort, call, stop) are applied at the top of its loop, never inside a step; one lock
    makes "closed" and "enqueued" one decision. An exception out of `step()`, or any
    `BaseException` out of a command, is fatal: every live group and pending command gets
    `EngineDeadError`, later submits raise it, and the thread exits.
- `RequestGroup` (returned by `submit`; not constructed by callers): `request_ids` (the engine's
  ids, `async-<n>`, one per spec) and `prompt_tokens` (the prompt length of each request as the
  engine got it), both tuples; `abort_at_step` (the value of `steps_started` when `abort` was first
  called, or None); `abort() -> None` (thread-safe, non-blocking, idempotent; the engine thread
  applies it between steps and ends the stream); and `async for index, output in group` yields
  `(index of the spec, RequestOutput)` in the order the engine produced them, ends when every
  request delivered a finished output or was ended by an abort, and raises `EngineDeadError` when
  the engine dies or is stopped with requests live. Use one consumer. Leaving the loop early
  aborts what is unfinished; a consumer that may stop early iterates under
  `contextlib.aclosing(group.__aiter__())`, and one that never starts iterating calls `abort()`
  itself.

HTTP server (`nanoserve/server/api.py` and `nanoserve/server/protocol.py`), frozen in S08:

- `create_app(config: EngineConfig | None = None, *, engine: LLMEngine | None = None) -> FastAPI`:
  nothing is loaded until the lifespan runs. The lifespan builds the `LLMEngine` from `config`
  (default `EngineConfig.from_env()`) in a worker thread unless `engine` is given, starts an
  `AsyncEngine`, stores it on `app.state.async_engine` (the served name on `app.state.model_name`),
  and closes it on shutdown (`lifespan`, never `on_event`; a test pins that). `app = create_app()`
  at import (importing loads no model), and `main()` runs it with uvicorn on `HOST` (default
  `127.0.0.1`) and `PORT` (default 8000); `uv run python -m nanoserve.server.api`. The model and
  the rest come from the environment through `EngineConfig.from_env` (`MODEL_ID`, `MODEL_DIR`,
  `NANOSERVE_*`; there is no seed variable). `ApiError(status_code, message, *, type, param,
  code)`, `GroupStreamingResponse`, and the encoders are internal.
- Routes (the contract S09 drives):
  - `GET /health`: 200 `{"status": "ok", "model": <served name>, "kv": ..., "engine": ...,
    "env": ...}` while the engine thread is alive (S09 added the last three, from a snapshot the
    engine thread publishes: see the S09 interfaces); 503 `{"status": "unavailable"}` otherwise.
  - `GET /v1/models`: `{"object": "list", "data": [{"id": <served name>, "object": "model",
    "created", "owned_by": "nanoserve"}]}`. **The served name is the literal `MODEL_ID` string**
    (a path such as `./models/Qwen__Qwen3-0.6B` in local runs, not the Hub id), so a client must
    read it from here; a `model` that differs is 404 `model_not_found` (null or missing means the
    served model).
  - `POST /v1/completions` (`prompt`: a string or a non-empty list of strings, one choice per
    prompt with `index` the prompt's index; token-id prompts are rejected) and
    `POST /v1/chat/completions` (`messages`: non-empty, `role` one of system, user, assistant,
    tool, `content` a string; `max_completion_tokens` wins over `max_tokens`;
    `chat_template_kwargs`: a dict forwarded to the template, for example `{"enable_thinking":
    false}` on Qwen3). Shared fields: `model`, `max_tokens`, `temperature`, `top_p`, `top_k`,
    `stop` (string or list), `stop_token_ids`, `seed`, `ignore_eos`, `stream`, `stream_options`
    (`include_usage`).
  - Defaults, applied for a missing or null field: `temperature` 1.0, `top_p` 1.0, `max_tokens`
    128, `top_k` 0 (disabled, mapped to -1), `seed` null (the engine's shared stream, seed 0).
    Fields that would change the output are rejected with a 400 naming them, unless they hold
    their default (see D8 above for the list; `UNSUPPORTED_FIELDS`,
    `CHAT_ONLY_UNSUPPORTED_FIELDS`, `UNSUPPORTED_PREFIXES = ("guided_", "structured_")`,
    `CONTINUOUS_USAGE_STATS`, and `unsupported_fields_in(data, *, chat=False) -> list[str]` in
    `protocol.py`); other unknown fields are ignored.
- Non-stream answers: `{"id": "cmpl-..."|"chatcmpl-...", "object": "text_completion"|
  "chat.completion", "created", "model", "choices": [{"index", "text"|"message": {"role":
  "assistant", "content"}, "finish_reason"}], "usage": {"prompt_tokens", "completion_tokens",
  "total_tokens"}}`. The text is the concatenation of the engine's `delta_text` values, so the
  stream and non-stream paths agree.
- Usage semantics: `prompt_tokens` is the length of the ids the engine received (for chat, the
  rendered template's ids, so a template that adds an empty think block changes it);
  `completion_tokens` is the last output's `num_output_tokens`, which includes the token that ended
  the request (an EOS or a stop token id: 3 for "Hello", "!", and the end token); with a list of
  prompts the counts are sums. `finish_reason` is `stop` or `length`.
- Streaming (`"stream": true`): `text/event-stream`, headers `Cache-Control: no-cache` and
  `X-Accel-Buffering: no`, one `data: <json>` line plus a blank line per event, a last `data:
  [DONE]`. A chunk is sent for an output only when its text is non-empty or it is the request's
  last (so **count tokens from `usage`, never from the number of chunks**); the last chunk of an
  index carries `finish_reason`, all earlier ones `null`. One `id` and `created` per stream. Chat
  chunks (`object` `chat.completion.chunk`, `choices[].delta`): the first chunk sent for an index
  has `delta.role == "assistant"` (merged with its content; it can be content-less if the request
  ends at once), later ones carry `content` only, and the finish chunk's delta is `{}` unless the
  request's last
  output carries text (a `length` finish, or held text flushed on a `stop`). With
  `stream_options.include_usage` every chunk carries `"usage": null` and one extra chunk with
  `"choices": []` and the counts follows the last choice chunk, before `[DONE]`; without it no
  `usage` key is written. The first chunk's arrival is a real time to first token.
- Errors: every client error is HTTP 400 with `{"error": {"message", "type":
  "invalid_request_error", "param", "code"}}` (`param` is the rejected field when known), and it
  is a plain JSON body even with `stream: true` (nothing is sent as SSE before `submit` answers):
  validation failures (FastAPI's 422 is replaced), a malformed body, `SamplingParams` refusals, an
  out-of-vocabulary id, `RequestTooLargeError` (message "request 'async-N' is too large: prompt (P)
  + max_tokens (M) = ... exceeds max_model_len (...)", naming the engine's internal id), a missing
  chat template or a template error, an empty prompt. Other statuses: 404 `model_not_found`; 405
  keeps its `Allow` header; 499 for a non-stream client that left (nobody reads it); 500
  `server_error` with code `request_failed` ("this request failed inside the engine (non-finite
  logits)", the other prompts of a list are aborted with it) or `internal_error`; 503
  `server_error` with code `engine_unavailable` when the engine is dead or stopped, on the routes
  that submit and, as `{"status": "unavailable"}`, on `GET /health`
  (`test_health_503_when_engine_dead`).
  **`GET /v1/models` was 503 only before the lifespan had run** (`app.state.async_engine` is None;
  `test_no_engine_is_503`): `list_models` went through `_running_engine`, which does not check
  `is_alive`, so after the engine died or stopped it still answered 200. Fixed in the "S08
  follow-ups" change: `list_models` now also raises `EngineDeadError`
  when `async_engine.is_alive` is false, so it is the same 503 `engine_unavailable` body as the
  submit routes (`test_models_503_when_engine_dead_or_stopped`, after a death and after
  `aclose()`). Read the model id from `/v1/models`; `/health` stays the liveness probe. A
  failure after a stream started is sent as `data: {"error": {...}}` then `data:
  [DONE]`, and a group that ends with an index unfinished is an error event too, never a
  truncated success. A client that disconnects aborts its request and the engine frees its blocks
  within one step.
- `nanoserve/server/protocol.py` models: `CompletionRequest`, `ChatCompletionRequest`,
  `ChatMessage`, `StreamOptions`, `UsageInfo`, the response and chunk models, `ModelCard`,
  `ModelList`, `ErrorBody`, `error_body(message, *, type="invalid_request_error", param=None,
  code=None) -> dict`, `new_id(prefix)`, and `DEFAULT_MAX_TOKENS = 128`, `DEFAULT_TEMPERATURE =
  1.0`. `sampling_params()` on a request builds the `SamplingParams` and raises
  `InvalidRequestError` for a value it refuses. A chunk's `to_json(include_usage=None|True|False)`
  decides whether the `usage` key is written (`True` always, `False` never, `None` only when the
  chunk carries usage).

Changed frozen interfaces (S08):

- `Tokenizer.apply_chat_template(messages: list[dict[str, str]], add_generation_prompt: bool =
  True, chat_template_kwargs: dict[str, object] | None = None) -> list[int]`: the kwargs are
  forwarded to the template (see D7 for the reserved keys, the type checks, and the `TypeError`
  rule); the result is always a `list[int]`. `RESERVED_TEMPLATE_KWARGS` is a module constant and
  `Tokenizer.check_template_kwargs(chat_template_kwargs) -> dict` a static method.
- `LLM.chat(messages_list, sampling_params=None, chat_template_kwargs: dict[str, object] | None =
  None) -> list[str]`: the same kwargs for every chat, validated up front (even for an empty
  batch). `LLM` itself still has no `enable_thinking` default.
- `EngineError(message: str, texts: list[str | None] | None = None)`: `texts` is set by
  `LLM.generate` and `LLM.chat` when some requests ended with `"error"`: one entry per prompt in
  prompt order, the text of every request that ran to its end and `None` for each failed one. It
  is `None` for the empty-schedule error of `step()`. The message is unchanged.

Examples and scripts (S08):

- `examples/offline_generate.py` (`main(argv=None) -> int`; `--model` default `Qwen/Qwen3-0.6B`,
  `--max-tokens` 64, `--temperature` 0.0): `LLM.generate` on three prompts and one `LLM.chat` with
  `enable_thinking` false.
- `examples/serve.py` (`main(argv=None) -> int`): `--model`, `--host`, `--port` default to
  `MODEL_ID`, `HOST`, `PORT`, then `Qwen/Qwen3-0.6B`, `127.0.0.1`, `8000`; it writes them back to
  the environment and calls `nanoserve.server.api.main()`. No other flags.
- `examples/stream_client.py`: `stream_completion(base_url, model, prompt, *, max_tokens=64,
  temperature=0.7, chat=False, chat_template_kwargs=None, include_usage=True, client=None) ->
  Iterator[str]` yields the text pieces; `class StreamError(RuntimeError)` (`message`, `status`)
  for a non-200, an `error` event, a malformed event (a payload that is not an object, wrong-typed
  fields, a missing usage object), a body that ends before `[DONE]`, or a stream with no choice
  chunk at all; `served_model(base_url) -> str` reads the first id of `/v1/models`;
  `main(argv=None) -> int` (`--base-url` default `http://127.0.0.1:8000`, `--model` default the
  served model, `--prompt`, `--chat`, `--no-thinking` (needs `--chat`), `--max-tokens`,
  `--temperature`): prints each piece as it arrives, the usage line on stderr (`usage:
  prompt_tokens=.. completion_tokens=.. total_tokens=..`, or "unavailable" for an incomplete
  usage chunk, which still exits 0), exit 1 with `error: ...` on stderr for any failure. It prints
  no timing and the read timeout is 120 s (`TIMEOUT`).
- `scripts/smoke.sh` (run through `uv run bash scripts/smoke.sh`; shellcheck clean): environment
  variables `PYTHON` (default `python`), `MODEL_ID` (default `Qwen/Qwen3-0.6B`; an existing
  directory is resolved to an absolute path before the script changes directory and skips the
  download), `HOST` (default `127.0.0.1`), `PORT` (default 8000), `SMOKE_TINY` (1 writes a tiny
  random checkpoint into a temp dir and serves it on CPU: no network, no weights),
  `SMOKE_SERVER_CMD` (the command that starts the server; the tests replace it),
  `SMOKE_HEALTH_TIMEOUT` (seconds, default 120, a `$SECONDS` deadline) and `SMOKE_KILL_GRACE`
  (seconds, default 10: after SIGTERM the cleanup waits that long, then SIGKILLs the server and
  its children, listed before the first signal). Eight steps; prints `SMOKE OK` only when all
  pass; on a failure after the server started it prints the tail of the server log; an EXIT trap
  stops the server on every path (a SIGTERM or SIGHUP sent to the script alone is tested).
  The Hub-id default path (download, then `LLM(hub id)`) was not run by hand in S08 (run later
  in the "S08 follow-ups" change, where it passes; see "S08 follow-ups").
- `scripts/smoke_check.py`: `check_models(body, served)`, `check_completion(body)`,
  `check_chat(body)`, `check_stream(sse_text, *, chat=False)`, `check_oversize(status, body)`,
  `SmokeCheckError(AssertionError)`, and `main(argv=None) -> int` with the subcommands `models FILE
  --served ID`, `completion FILE`, `chat FILE`, `stream FILE [--chat]`, `oversize STATUS FILE`
  (prints `FAILED: <check>: <message>` on stderr and exits 1). Strict on purpose: non-blank text,
  one usage chunk whose counts add up, one id on every chunk, a finish reason, a last `[DONE]`;
  `--chat` needs the role on the first chunk and `chat.completion.chunk` everywhere.
- `scripts/make_tiny_checkpoint.py DIR [--arch qwen3|gemma3]`: writes the tests' tiny checkpoint
  with its tokenizer (`tests/engine_helpers.write_tiny_engine_checkpoint`) and prints the path; it
  puts the repository root on `sys.path` first.
- Makefile: `smoke` (`uv run bash scripts/smoke.sh`), `smoke-tiny` (`SMOKE_TINY=1`), `demo`
  (`vhs docs/media/tapes/stream.tape`: needs vhs, ffmpeg, and ttyd, which `brew install vhs`
  brings, and `./models/Qwen__Qwen3-0.6B`; it runs the real model on MPS and records
  `docs/media/stream.gif` on port 8765), `test-server`
  (`uv run pytest -m "parity and not cuda" -rs tests/test_server_real.py`: needs the Qwen3 weights,
  not Gemma, and the golden file for Qwen3 on MPS).

Benchmark harness, `/health` body, engine stats, and the env stamp, frozen in S09. The plan
(`docs/superpowers/plans/2026-12-05-s09-bench.md`) and the code are the source; the roadmap's
cross-session `bench` line (`run_sweep(...)`, `compute_metrics(...)`, a schema with `base_url` and
`results`) is superseded by what follows (`compute_point`, schema 1):

- `GET /health` 200 body, exactly five keys: `status` ("ok"), `model` (the served name, as in S08),
  `kv` (`EngineStats.to_dict()`), `engine` (`AsyncEngine.engine_info`), `env` (the env stamp). The
  503 body stays `{"status": "unavailable"}`. The loop reads only the snapshot the engine thread
  published; `env` is taken once in the lifespan (`await asyncio.to_thread(env_provider)`, after the
  `LLMEngine` exists and before `AsyncEngine.start()`) and kept on `app.state.env`.
  `create_app(config=None, *, engine=None, env_provider=env_stamp)`; tests pass a stub provider
  (`tests/server_helpers.tiny_app` does by default).
- `EngineStats` (frozen dataclass in `nanoserve/engine/llm_engine.py`, exported from
  `nanoserve.engine`): `kv_blocks_total`, `kv_blocks_free`, `kv_pool_used` (`(total - free) /
  total`), `kv_slot_utilization` (`FACTS.md` section 5's fraction of allocated KV slots that hold
  live tokens: the sum of `num_computed_tokens` over `scheduler.running` divided by allocated blocks
  times `block_size`; `None` when no block is allocated), `num_running`, `num_waiting`, `num_steps`
  (`step()` calls that ran the model), `num_preemptions_total` and `num_discarded_tokens_total`
  (both totals since engine start); `to_dict()`. `LLMEngine.stats()` is for the engine thread only;
  `LLMEngine.kv_budget_bytes: int | None` (None when `num_kv_blocks` was given). The utilisation
  formula assumes no block is shared between tables, so S18's prefix sharing must make it
  reference-count aware (a comment in `stats()` says so).
- `AsyncEngine.stats -> EngineStats`: the snapshot the engine thread publishes after each command
  batch and after every `step()` returns, before `_dispatch` posts that step's outputs (so a client
  that saw its stream end never reads older stats); none in `_shutdown`; before `start()` it is the
  idle snapshot from `__init__`. `AsyncEngine.engine_info -> dict[str, object]`: every
  `EngineConfig` field (`dtype` as a string such as `torch.bfloat16`, paths as strings) plus
  `kv_budget_bytes`, JSON-safe, returned as a deep copy. A field added to `EngineConfig` later is
  stamped without a change here.
- `SchedulerOutput.num_discarded_tokens: int = 0`: the sum of `num_computed_tokens` over the
  sequences evicted in that step (read before `reset_for_recompute`); `Scheduler._preempt` returns
  the figure. `log_step` carries it next to `num_preempted`.
- `ENV_STAMP_KEYS` now ends with `"git_commit", "git_dirty"` (S09 appended them; the S02 line
  "exactly those keys" stands with these two added, and `env_stamp()` returns exactly the tuple's
  keys). `git_commit` is `NANOSERVE_GIT_COMMIT` when set and non-empty (then `git_dirty` is `None`),
  else `git rev-parse HEAD` in the package directory, else `None`. `git_dirty` comes from `git
  status --porcelain --untracked-files=no`: `False` for exit 0 and empty output, `True` for exit 0
  with output, `None` otherwise. `NANOSERVE_GIT_COMMIT` is the only environment variable whose value
  the stamp records. `git_state(directory: Path | None = None) -> tuple[str | None, bool | None]` in
  `nanoserve/utils/logging.py` makes no torch call (importing the module still loads torch).
- `bench.metrics`: `RequestRecord(max_tokens, send_time, scheduled_time, first_text_time,
  text_times, end_time, done, prompt_tokens, completion_tokens, error)` with properties `ok`,
  `ttft`, `e2e`, `tpot`, and methods `failure_reason()` (the reasons: the error text, `"no usage"`,
  `"no [DONE]"`, `"length mismatch"`; the harness also uses `"timeout"`) and `last_time()`;
  `percentile(values, q)` (linear interpolation, `None` for an empty list); `compute_point(records,
  *, request_rate, slo_ttft_ms, slo_tpot_ms, workload_sha256=None) -> dict` (floats rounded to
  `DECIMALS = 3`); `throughput_at_slo(points, slo_ttft_ms)`; `peak_throughput(points)`;
  `round_floats`. No numpy import.
- `bench.harness`: `arrival_offsets(n, rate, seed)` (seeded Poisson, all 0.0 for inf),
  `served_model(client, base_url)` (`GET /v1/models`, `data[0].id`), `read_health(client, base_url)`
  (`None` on a non-200 or any failure, `{}` for a 200 with an empty or non-JSON body),
  `one_request(client, base_url, model, item, *, scheduled_time, temperature, request_timeout) ->
  RequestRecord`, `run_point(base_url, model, items, *, rate, seed, temperature, request_timeout,
  health_interval) -> (records, health summary)`; constants `SIDE_TIMEOUT = 5.0`, `POOL_HEADROOM =
  8`. The health summary holds `kv_pool_used_{max,mean}`, `kv_slot_utilization_{max,mean}`,
  `num_running_max`, `health_samples`, and the `kv` dicts before and after the point.
- `bench.workloads.sharegpt`: `SHAREGPT_REPO`, `SHAREGPT_FILE`, `SHAREGPT_REVISION`,
  `SHAREGPT_SHA256` (the pinned values in the S09 evidence), `MIN_LEN = 4`, `MAX_PROMPT_LEN = 1024`,
  `MAX_TOTAL_LEN = 2048`, `WorkItem(prompt, prompt_len, max_tokens)`, `download_sharegpt()`
  (`hf_hub_download` plus a sha256 check), `tokenizer_encoder(model)`, `is_valid_sequence`,
  `sample_sharegpt(path, *, num_requests, seed, encode, expected_sha256=SHAREGPT_SHA256)` (raises
  `ValueError` rather than repeat a prompt), `workload_sha256(items)`, `workload_meta(items, *,
  seed, path_sha256)`, `file_sha256`, `verify_sha256`. `json.load` reads the whole file (risk 32).
- `bench.sweep`: `SCHEMA_VERSION = 1`, `parse_rates("1,2,inf")` (rejects empty, NaN, 0 and below),
  `client_env()`, `hardware_label(engine_info, env)`, `slug`, `result_file_name(engine, hardware,
  model_label, workload)`, `check_open_files(num_items)` and `OpenFileLimitError`,
  `run_sweep(base_url, *, engine, items, workload, rates, seed, temperature, slo_ttft_ms,
  slo_tpot_ms, warmup, request_timeout, health_interval, model_label, server_env_overrides=None,
  check_output=None, progress=None) -> dict`, `results_path`, and `write_results(result, out_dir, *,
  overwrite=False) -> Path` (strict JSON: `allow_nan=False`, `indent=2`, `sort_keys=True`, a
  trailing newline; an existing file raises `FileExistsError`). `items` is `warmup + n x len(rates)`
  long and each point gets its own slice.
- `python -m bench.run_ours` (`main(argv=None) -> int`): `--serve MODEL_ID` (starts `python -m
  nanoserve.server.api` on `127.0.0.1`, `--port 0` asks the OS, in its own process group, output to
  `--server-log`, stops it with SIGTERM then SIGKILL after `KILL_GRACE_S = 30.0`) or `--base-url`
  (default `http://127.0.0.1:8000`; stops before the warmup unless `/health` is 200);
  `--startup-timeout` 300, `--dataset-path`, `--dataset-sha256` (`none` skips the check, for
  fixtures), `--tokenizer`, `--num-requests` (per point, required), `--rates` (required), `--seed`
  0, `--warmup` 4, `--slo-ttft-ms` 2000, `--slo-tpot-ms` 200, `--temperature` 0, `--request-timeout`
  600, `--health-interval` 0.5, `--model-label`, `--out-dir` `bench/results`, `--server-log`
  `artifacts/bench/server.log`, `--overwrite`. Exit 0 on success, 1 on a handled error (message on
  stderr), 128 plus the signal number after a signal (SIGTERM, SIGHUP and SIGINT take one handler,
  which ignores every stop signal before it unwinds; commit `9481a5c`). It prints one line per point
  and the path written. It sets `HOST` and `PORT` for the server it starts and passes the
  `NANOSERVE_*` variables through, printing them.
- `bench.report` (standard library only; a test checks it imports no torch): `ResultsError`,
  `load_results(results_dir)` (sorted by file name, validates schema 1, recomputes the headline from
  the points and raises on a mismatch, adds a `_file` key in memory only),
  `render_results(results)`, `headline_ratio(ours, theirs) -> (float | None, reason)`,
  `MIN_HEALTH_SAMPLES = 3` (KV columns render "—" below it). `headline_ratio` compares, in this
  order, hardware (two "unknown" never match), `workload.workload_sha256`, `slo`, `request`, the
  rate list, `seed`, `warmup`, `model_label`, and `server.engine.dtype` when both report one. It
  does not compare `client_settings` (risk 29).
- Results JSON, schema 1, as written in the real file (top-level keys, sorted): `client_env`,
  `client_settings` (`health_interval_s`, `request_timeout_s`), `engine`, `hardware`, `headline`
  (`throughput_at_slo` with `next_rate`, and `peak`, each `{output_throughput, request_rate,
  ttft_ms_p95}` or `null`), `model`, `model_label`, `points`, `request` (`endpoint`, `ignore_eos`,
  `temperature`), `schema_version`, `seed`, `server` (`engine` and `env`, each `null` when the
  server does not report them), `server_env_overrides` (`null` in `--base-url` mode), `slo`
  (`ttft_ms`, `tpot_ms`), `started_at`, `warmup`, `workload` (`dataset`, `file`, `file_name`,
  `file_sha256`, `filters`, `name`, `num_items`, `num_requests`, `revision`, `seed`, `verified`,
  `workload_sha256`). `client_settings` and `server_env_overrides` are two keys beyond the plan's
  Task 7 list. Each point has these 32 keys: `discarded_tokens`, `duration_s`, `e2e_ms_p50`,
  `e2e_ms_p95`, `failure_reasons`, `goodput`, `health_samples`, `inter_chunk_ms_p50`,
  `inter_chunk_ms_p95`, `kv_pool_used_max`, `kv_pool_used_mean`, `kv_slot_utilization_max`,
  `kv_slot_utilization_mean`, `max_send_lag_ms`, `num_failed`, `num_ok`, `num_requests`,
  `num_running_max`, `output_throughput`, `preemptions`, `request_rate` (a number or the string
  `"inf"`), `request_throughput`, `total_completion_tokens`, `total_prompt_tokens`, `tpot_ms_mean`,
  `tpot_ms_p50`, `tpot_ms_p95`, `ttft_ms_mean`, `ttft_ms_p50`, `ttft_ms_p95`, `ttft_ms_p99`,
  `workload_sha256`. The `kv_*`, `preemptions` and `discarded_tokens` values are `null` when the
  server reports no `kv` (vLLM). The file is
  `bench/results/{engine}__{hardware}__{model_label}__{workload}.json` slugged. One file is written
  at the end of a run (risk 28).
- Makefile: `bench` is `uv run python -m bench.run_ours --serve $(MODEL_ID) --model-label
  $(MODEL_LABEL) $(BENCH_ARGS)` (`MODEL_ID` defaults to `./models/Qwen__Qwen3-0.6B`, `MODEL_LABEL`
  to `Qwen/Qwen3-0.6B`; `--num-requests` and `--rates` are required, for example `make bench
  BENCH_ARGS="--num-requests 100 --rates 0.05,0.1,0.2,inf"`). `bench-tiny` writes a tiny random
  checkpoint to `artifacts/bench-tiny-model` and runs the sweep on CPU with the test fixture, 6
  requests, rate inf, output in `artifacts/bench` (ignored by git); it needs no network and no
  weights.
- `scripts/readme_sync.py`: `render_results(results_dir)` is now `bench.report.render_results(
  bench.report.load_results(results_dir))`, a `ResultsError` is a `SourceError` (exit 2), and the
  script puts the repository root on `sys.path`.
- `tests/bench_helpers.py` (S09; its own module, no test module imports another): `FakeBench(
  scripts=None, *, health=None, hang_side_reads=False)`, a Starlette fake of the completions stream,
  `/v1/models` and `/health`, with `.app`, `.bodies` and `.health_calls`; what a request gets is
  chosen by its prompt (`normal`, `slow`, `empty_first`, `no_usage`, `no_done`, `length`, `error`,
  `garbage`, `sse_variants`, `trickle`, `http500`, `hang`); serve it with
  `tests/server_helpers.UvicornServer`. The fixtures are `tests/fixtures/sharegpt_fixture.json` and
  `tests/fixtures/bench/{nanoserve_fixture,vllm_fixture}.json` with `expected_results.md`.

CUDA path, the Triton backend, and the Kaggle runner, frozen in S10. The plan
(`docs/superpowers/plans/2026-12-07-s10-triton-kaggle.md`) and the code are the source. The
roadmap's cross-session `scripts/kaggle_run.py` line (`--marker <cuda|bench>`, the log at
`artifacts/kaggle/<branch>.log`) is superseded by what follows (D15):

- `nanoserve.attention.paged_attention_triton(query, key, value, kv_cache, layer, meta, scale, *,
  sliding_window=None, block_tables=None, seq_lens=None) -> torch.Tensor`, exported from
  `nanoserve.attention` next to `paged_attention_reference` (the same shapes, dtype rules and
  `ValueError`s). Any `meta.query_lens` entry above 1 returns the reference's result (the tables
  are not read). Otherwise `block_tables` is a 2-D contiguous int32 tensor with one row per
  sequence and at least one column, `seq_lens` a 1-D contiguous int32 tensor of the context lengths
  including the token written this step, both on the pool's CUDA device; a missing or malformed one
  is a `ValueError` naming the argument. The values inside are not checked. The pool is written
  before the kernel is imported (risk 36). The module imports no Triton until the first launch
  (`_load_kernel`, `_launch`, which the tests wrap to count launches); `num_warps` is 4 and
  `enable_fp_fusion=True`.
- `nanoserve.model.base._check_attention_backend(attention_backend: str, device: str) -> None`: it
  replaces the S05 one-argument form (the `NotImplementedError` naming S10 is gone). `"reference"`
  passes; `"triton"` needs `torch.device(device).type == "cuda"` (`ValueError`; `"cuda:0"` is fine)
  and Triton found by `importlib.util.find_spec` (`ImportError` naming the `triton` extra); any
  other name is a `ValueError` that lists both. `build_model` calls it after `resolve_device` and
  before the checkpoint is located; `PagedCausalLM.__init__` calls it with its `device`.
  `PagedCausalLM._attention(q, k, v, kv_cache, layer, meta, *, sliding_window, block_tables,
  seq_lens)` is the one dispatch; `Qwen3ForCausalLM.forward` and `Gemma3ForCausalLM.forward` call it
  and keep their signatures (`block_tables` and `seq_lens` are optional keywords of `forward`).
- `nanoserve.engine.model_runner.build_block_tables(block_ids: list[list[int]], seq_lens: list[int],
  device: str) -> tuple[Tensor, Tensor]` (int32, `(num_seqs, max_blocks)` right-padded with 0 and
  `(num_seqs,)`; `ValueError` for an empty batch or unequal lengths). `ModelRunner.execute` passes
  `block_tables=` and `seq_lens=` to `forward` only when `model.attention_backend == "triton"`; the
  reference path is called with four positional arguments and no keywords
  (`tests/test_model_runner.py` asserts that).
- `NANOSERVE_ATTENTION_BACKEND` and `NANOSERVE_DEVICE` reach `scripts/smoke.sh` unchanged (with
  `SMOKE_TINY=1` the device is `NANOSERVE_DEVICE` when set, else `cpu`).
- `NANOSERVE_REQUIRE_CUDA=1` (read by `tests/conftest.py`): when CUDA is unavailable and a collected
  item carries `cuda`, collection raises `pytest.UsageError("NANOSERVE_REQUIRE_CUDA=1 but CUDA is
  not available")` instead of skipping. `tests/conftest.py` stays self-contained.
- `python scripts/kaggle_run.py --branch <name> --marker <cuda|cuda-parity|record-golden|smoke>
  [--gpu t4] [--user <kaggle user>] [--timeout-min 60] [--dry-run]` (`main(argv=None) -> int`).
  `bench` is accepted by the parser and refused with a message: the Kaggle bench marker arrives in
  S13. `--branch` must match `^[A-Za-z0-9._/-]+$` and exist on `origin`; the commit pinned is the
  one `origin` holds (push first). `--user` defaults to `KAGGLE_USERNAME`; credentials come from
  `KAGGLE_API_TOKEN`; the binary is `KAGGLE_CLI` or `kaggle` on the path. The log and files land in
  `artifacts/kaggle/<slug>/` where `<slug>` is the lowercase branch with runs of other characters
  turned into `-`, plus `-<marker>`: `run.log`, `junit.xml`, `exit_code`, and `golden/` for
  `record-golden`. The kernel id is `<user>/nanoserve-<slug>`. The markers run `pytest -m "cuda and
  not parity"`, `-m "cuda and parity"` (after downloading Qwen3-0.6B and linking Gemma), the
  recorder for both models with `--device cuda --dtype float16`, and the tiny smoke with
  `NANOSERVE_DEVICE=cuda NANOSERVE_ATTENTION_BACKEND=triton`.
- The runner's exit codes: 0 to 5 are pytest's or the smoke's, passed through; 6 a setup step in the
  kernel failed (clone, install, the CUDA-build assertion, a download, or a Gemma file that differs
  from `GEMMA_MANIFEST`); 7 a kernel step used up its time budget; 10 bad arguments, or the CLI or
  the user is missing; 11 the push failed; 12 the local deadline passed (the kernel may still be
  running on Kaggle); 13 Kaggle reported `error` or `cancel*` (the output is still fetched); 14 the
  log is stale or foreign (nonce or commit mismatch); 15 no exit line; 16 the Gemma dataset is not
  under `/kaggle/input`. Any other code in the kernel's exit line is reported as 1 (risk 42). The
  kernel always exits 0 itself, so a Kaggle `error` means infrastructure.
- The generated kernel: a private script kernel, `enable_gpu` and `enable_internet` true,
  `dataset_sources` holding `<user>/nanoserve-gemma-3-1b-it` for `cuda-parity` and `record-golden`
  only. `run.py` is standard library only, clones into `/tmp/nanoserve`, writes only `run.log`,
  `junit.xml`, `exit_code` and `golden/` into `/kaggle/working`, starts its log with
  `NANOSERVE_KAGGLE_RUN=<nonce> COMMIT=<sha>` and ends it with `NANOSERVE_KAGGLE_EXIT=<n>
  NONCE=<nonce>`. The poll is every 30 s; the local deadline is the push timeout plus 30 minutes,
  on the wall clock. `scripts/kaggle_probe.py` and `scripts/kaggle_link_gemma.py` run in the kernel
  (the link script exits 16 when the dataset is missing and 1 on a manifest difference).
- Makefile: `kaggle-cuda`, `kaggle-cuda-parity`, `kaggle-record-golden` and `kaggle-smoke` run `uv
  run --env-file $(ENV_FILE) python scripts/kaggle_run.py --branch $(BRANCH) --marker <marker>`
  (`ENV_FILE` defaults to `.env`, `BRANCH` to the current branch). `.env.example` has
  `KAGGLE_API_TOKEN` and `KAGGLE_USERNAME`; `.env` is ignored.
- `scripts/record_golden.py`: `DEVICES` has `"cuda"`; `--dtype` defaults to `default_dtype(device)`
  (so the CPU and MPS files are unchanged); a CUDA file also holds `env` (`torch`, `cuda`, `triton`,
  `gpu`, `driver`) and has `hf_match_len` `None`. The file name is `tests/golden/<model with "/" as
  "__">.cuda.float16.json`. `tests/golden_helpers.py` has `T4_DTYPE = {qwen: float16, gemma:
  float16}`, and `test_record_golden_dtype_is_the_t4_dtype_of_each_model` keeps the runner's
  `--dtype` equal to it.
- Test helpers: `tests/cuda_helpers.py` (a tiny Triton kernel; import only on a CUDA host),
  `tests/t4_helpers.py` (`count_launches`, `spy_runner`, `StepRecord`, `free_cuda`, `top_two_gap`,
  `all_finite`, `finite_max`, `teacher_forced_run`), `tests/paged_helpers.py` (the dense oracle,
  moved out of `test_paged_attention.py` so the kernel tests share it). Every CUDA test carries
  `@pytest.mark.cuda`, the real-model ones also `parity`, and pass `device="cuda"`. Tolerance tables
  never hold `inf` (`tests/test_tolerance_tables.py`).

The two-engine benchmark, the results document, the Modal runner and the container files, frozen in
S11. The plan (`docs/superpowers/plans/2026-12-30-s11-container-modal-baseline.md`) and the code are
the source. The roadmap's cross-session `bench` line (`compute_metrics`, the old schema) and its
`scripts/kaggle_run.py` line are superseded by S09's and S10's blocks above and by what follows:

- `bench.run_ours` flags added in S11 (they apply to both engines' CLIs through
  `add_sweep_arguments`): `--engine {nanoserve,vllm}` (default `nanoserve`), `--hardware TEXT`,
  `--stamp-json PATH` (an object with only `engine` and `env`, each an object or null),
  `--workload {sharegpt,fixed_len}` with `--prompt-tokens INT` and `--output-tokens INT` (both
  required for `fixed_len`, refused for `sharegpt`), `--resume`, `--overwrite`, and
  `--checkpoint-dir PATH` (default `<out-dir>/.checkpoints`, which is git-ignored). Refusals, each
  with exit 1 before anything starts: `--engine vllm` with `--serve`; `--engine vllm` with
  `--stamp-json` but no `--hardware`, or with neither; `--stamp-json` with `--serve`; a bad stamp
  file; a `fixed_len` size below 1. Without `--resume`, a checkpoint that holds points or is
  unreadable is refused (the message names the file), and `--overwrite` discards it. With `--resume`
  the run compares, in order and naming the first difference, engine, model, model label, hardware,
  request, SLO, warmup, seed, workload (name, request count, hash), client settings, the client
  commit, `server_env_overrides`, the server's dtype, backend, device, `max_model_len`,
  `gpu_memory_utilization` and vLLM version, and the server env (commit, dirty flag, versions, GPU
  name); a partial with a different run is refused. A `fixed_len` point is checked on arrival:
  `total_prompt_tokens == num_ok * prompt_tokens` and `total_completion_tokens == num_ok *
  output_tokens`, and a point whose requests all failed stops the run (Ruling T3a); the error names
  the partial and `--resume`.
- `bench.run_vllm`: `python -m bench.run_vllm --serve MODEL --venv-python PATH --hardware TEXT
  [--max-model-len N] [--gpu-memory-utilization F] [--port P] [--startup-timeout S] [--server-log
  PATH] [--env-json PATH]` plus every shared sweep flag; `--stamp-json`, `--base-url` and `--engine`
  are not accepted. The defaults are `bench.pins.MAX_MODEL_LEN` (40960) and
  `bench.pins.GPU_MEMORY_UTILIZATION` (0.9); the startup timeout is 900 s (`VLLM_STARTUP_TIMEOUT_S`,
  whose comment still says "UNMEASURED": 116.19 s was measured at visit A, risk 60). The venv's vLLM
  version must equal `bench.pins.VLLM_VERSION` or the run stops before vLLM starts; an existing
  result file is refused without `--overwrite`; a port outside 1 to 65535 is refused. The stamp
  (`server.engine`): `dtype` (the string `torch.bfloat16`, nanoserve's form; any other spelling gives
  no ratio), `max_model_len`, `gpu_memory_utilization`, `argv`, `vllm_version`, `torch`, `torch_cuda`,
  `kv_cache_tokens`, `kv_cache_gib`; `server.env`: `vllm`, `torch`, `torch_cuda` and the keys of
  `--env-json` (it cannot replace those three). There is no `attention_backend` key, on purpose.
  `serve_process` is the shared readiness and stop path (SIGTERM to the group, then SIGKILL).
- Result JSON additions (`schema_version` stays 1): `client_settings` (`request_timeout_s`,
  `health_interval_s`), `server_env_overrides` (an object for nanoserve, null for vLLM), `hardware`
  from the caller for either engine, `engine` `vllm`, the `fixed_len` workload block (`name`,
  `prompt_tokens`, `output_tokens`, `seed`, `source_sha256`, `num_items`, `workload_sha256`, plus the
  dataset fields), and for a partial file `"complete": false` (a partial is named
  `<result stem>.partial.json`, never matched as a result; `load_results` raises `ResultsError` for
  it, so a partial in `bench/results` stops `make results`). File names:
  `<engine>__<hardware slug>__<model label slug>__<workload>.json`, with `fixed-len` for the
  fixed-length workload.
- `bench.report.headline_ratio(ours, theirs) -> (ratio | None, reason)` compares, in order and
  returning the first difference as the reason: `hardware` (unknown is refused), `workload.
  workload_sha256`, `slo`, `request`, the list of rates, `seed`, `warmup`, `model_label` and
  `client_settings` (a field missing on both sides is not comparable), then `server.engine.dtype`
  (must be resolved on both sides and equal), and `server.engine.attention_backend`, `max_model_len`
  and `gpu_memory_utilization`, each equal when both sides carry one. The ratio is the at-SLO
  throughput of ours over theirs, not the peak. The reason strings are pinned in
  `tests/test_report.py`.
- `bench.report.render_results_md(results) -> str` writes `docs/RESULTS.md` (Headline with one
  sentence per workload, the ShareGPT one first and named, the table with both at-SLO values, the
  ratio and both peaks, and the bound note; SLO; Engines and settings; Sweeps; Failures; Plot; How
  this was produced; Not compared). It refuses a partial (`refuse_partial`). `bench.plot.
  render_plot(results, out_path)` writes `docs/figures/results.svg` (matplotlib, the `bench` extra,
  imported inside functions; Okabe-Ito colours; fixed `svg.hashsalt`; no date). `scripts/make_results.py
  [--check]`: exit 0 up to date or written, 1 stale or missing (`--check`), 2 unusable input (a
  partial, or no results). `make results` writes both files; `make results-check` is part of `make
  check` and of the CI `results` job. Run on the same JSON the bytes are the same, on the Mac and on
  the Linux runner. The `<summary>` of each README sweep now ends with the workload title.
- `bench/pins.py` (standard library only): `VLLM_VERSION` 0.36.0, `VLLM_IMAGE`, `NANOSERVE_TORCH`
  2.15.0, `VLLM_TORCH` 2.14.0, `UV_IMAGE_TAG` 0.13.9, `GPU_MEMORY_UTILIZATION` 0.9,
  `MAX_MODEL_LEN` 40960. `tests/test_container.py` keeps the Dockerfile and compose file equal to
  them, and `python:3.12-slim` floats.
- `bench/modal_helpers.py` (standard library only; no `modal`, no torch): `RATES`, `estimate_cost`,
  `hourly_usd`, `Ledger(path)` with `reserve`, `settle`, `release`, `append`, `spent`, `remaining`
  (entries are never deleted; kinds `spent`, `reserved`, `measured`, `released`; a damaged file raises
  `LedgerError`), `assert_within_cap`, `CapError`, `timeout_seconds`, `plan_timeout_seconds`,
  `parse_gpu_report`, `require_a100_40gb`, `WrongGpuError`, `sweep_plan("dry" | "reported")`,
  `engine_argv`, `Runners`, `orchestrate`, `reserved_run`, `Stage`, `RunOutcome`. The plans: dry is
  16 requests per point at 1 and inf req/s with warmup 2 for both workloads (20 minutes maximum);
  reported is 100 requests per point, ShareGPT at 1, 2, 4, 8, 16 and inf and fixed length at 1, 4,
  16 and inf, warmup 4, seed 0, request timeout 600 s, SLO TTFT 2000 ms and TPOT 200 ms, 45 minutes
  maximum, fixed-length sizes 213 and 219, `cpu=8`, `memory=32768` MiB. `DEFAULT_CAP_USD` is 5.0:
  the cap applies to cumulative spend in the ledger file, so a new approval for S13 or later means a
  decision about that file and constant.
- `bench/modal_app.py` entrypoints (run from the repository root, with the expected profile active
  and no `MODAL_TOKEN_ID` or `MODAL_TOKEN_SECRET` set; the docstring at the top is the runbook):
  `modal run bench/modal_app.py::fetch --commit <40-hex> --approved-usd X`, `::preflight`, and `::main
  --plan dry|reported`, each with `--profile-ok NAME`; `preflight` and `main` also take `--out-dir`. Refusals, each
  tested and each before any spend: no `--approved-usd`; NaN, infinite or negative; below the
  entrypoint's own estimate; past the cap (spent plus reserved); active profile not
  `localforindia-10` (the override needs both the environment variable `NANOSERVE_MODAL_PROFILE_OK`,
  checked at import, and `--profile-ok`, checked at launch, each naming the active profile); a token
  in the environment; a commit that is not 40 lowercase hex characters; a plan that is not dry or
  reported; an output directory inside `bench/results`; a `reported` run when the local tree is not
  at the commit or has tracked changes. Inside the container: a missing or wrong `launch_token`,
  an approval below the function's own estimate, a second attempt of the same label (a
  `started.json` is already on the Volume), a GPU that is not exactly `NVIDIA A100-SXM4-40GB`
  (checked before the clone), and a backend other than `triton` in `/health`. Results come back to
  `artifacts/modal/results/<label>`, never to `bench/results/`, and each file is checked against the
  run's `manifest.json`.
- The two Volumes, both kept: `nanoserve-bench-results` (`/results/<label>/...`) and
  `nanoserve-bench-assets`. The ledger is `~/.nanoserve/modal-ledger.json`.
- Container files: `Dockerfile` (CPU flavour built in CI with `--build-arg TORCH_INDEX=<cpu index>`;
  `HOST=0.0.0.0`, `MODEL_DIR=/models`, uid 10001), `docker-compose.yml` (profiles `nanoserve` and
  `vllm`, one engine at a time, `GPU_MEMORY_UTILIZATION` and `MAX_MODEL_LEN` from `bench/pins.py`),
  `.dockerignore` (lists `.env`, `.env.*`, `.git`, `models/`, `artifacts/`), `make docker-build` and
  `make docker-config`.
- `scripts/repo_url.py`: `clone_url(remote_url)`, `origin_clone_url(repo_root)`, `CLONE_URL_RE`
  (use `fullmatch`), `RepoUrlError`; no message echoes the remote. `scripts/kaggle_run.py` no longer
  has a `REPO_URL` constant. `scripts/render_modal_image.py` prints the Dockerfile the Modal client
  would send (run it with the client's Python before any image build).
- The bfloat16 CUDA cases (`tests/test_triton_paged.py`, `tests/test_cuda_parity.py`) skip on a GPU
  without native bfloat16, gated on `torch.cuda.is_bf16_supported(including_emulation=False)`;
  the pinned tables are in the S11 evidence.

Test helpers (later sessions may reuse them):

- `tests/tiny_model.py`: `TINY_DIMS` (vocab 97, hidden 48, intermediate 80, 5 layers, 6 query
  heads, 2 KV heads, `head_dim` 16, max positions 256, `rms_norm_eps` 1e-5, `rope_theta` 54321.0;
  an import-time `assert` keeps every dimension distinct); `MATRIX_STD = 0.2`,
  `NORM_JITTER = 0.25`; `CONFIG_EOS_TOKEN_ID = 11`, `GENERATION_EOS_TOKEN_IDS = [11, 13]`;
  `write_tiny_checkpoint(path, *, seed=0, tie_word_embeddings=True, rope_style="theta") ->
  Path`, which writes `config.json`, `generation_config.json`, and `model.safetensors`
  (`rope_style="theta"` is the published format with a top-level theta and `rope_scaling: null`;
  `"parameters"` is what transformers 5 writes); `load_hf_reference(path, device="cpu")`, the HF
  FP32 eager eval-mode oracle; `random_token_ids(n, seed=0)`.
  - S05: `TINY_GEMMA_DIMS` (the `TINY_DIMS` values plus `sliding_window` 7, `query_pre_attn_scalar`
    24, `rope_local_theta` 1234.0, and `layer_types` `[sliding, sliding, full, sliding, full]`,
    with its own import-time distinctness assert); `write_tiny_gemma_checkpoint(path, *, seed=0,
    tie_word_embeddings=True, config_style="parameters" | "published") -> Path` (`"parameters"`
    is what transformers 5 writes; `"published"` is the flat format without `layer_types`, with
    `sliding_window_pattern: 2`; the tensors are identical but HF derives different layer types,
    so do not compare logits across styles); `load_hf_gemma_reference(path, device="cpu")`;
    `GEMMA_CONFIG_EOS_TOKEN_IDS = [1, 9]` and `GEMMA_GENERATION_EOS_TOKEN_IDS = [1, 9, 12]`.
- `tests/model_helpers.py`: `PagedRunner(model, *, num_blocks, block_size=4, seed=0)`, which owns a
  pool, a scrambled allocator, and one block table per sequence id (attributes `model`, `kv`,
  `allocator`, `tables`); `run(work: dict[int, list[int]]) -> Tensor` (hidden states of one flat
  step) and `step(work) -> dict[int, Tensor]` (float32 CPU logits of each sequence's last new
  token); the `slot_mapping` it builds is the last `query_lens[i]` entries of each
  `context_slots[i]`. Also `hf_last_logits(hf, ids) -> Tensor` (HF's float32 CPU logits for the
  last position; since S05 it passes `logits_to_keep=1`, so HF projects one row), `assert_close(
  actual, expected, tol)` (`torch.equal` when `tol == 0`), and `blocks_for(block_size, *totals) ->
  int` (the blocks for those sequence lengths plus 4 spare). The `device` fixture is not shared;
  each test file defines its own.
- `tests/test_gemma3.py`, `tests/test_parity.py`: `test_parity.py` has one `MODELS` table over
  both models (id, tokenizer `add_special_tokens`, prompts, expected lengths, tolerances by device
  and case); the Gemma window tests are 512, 513, and 640 tokens plus a 640-token prefill with 3
  decode steps; Gemma prompts carry BOS. A missing checkpoint is a setup error (`pytest.fail` with
  the path and the command), not a skip.

- `tests/scheduler_helpers.py` (S06; its own module because `conftest.py` stays self-contained):
  `BLOCK_SIZE = 5`; `FIXTURES = {"length": (12, 40), "pool": (7, 200)}` (`(num_blocks,
  max_model_len)`: the length one never binds on the pool, the pool one never binds on the model
  length); `make_scheduler(num_blocks, max_model_len, *, max_num_batched_tokens=64,
  max_num_seqs=3, block_size=BLOCK_SIZE, **policy) -> Scheduler`; `fixture_scheduler(name)`;
  `make_seq(prompt_len=7, max_tokens=4, request_id=None, **sampling) -> Sequence`;
  `place_running(scheduler, seq, num_tokens)` (does by hand what `schedule()` does);
  `snapshot(scheduler)`; `default_sample_token(seq, step)`; `check_invariants(scheduler,
  output=None, *, oldest=None)`, which states what must hold after every `schedule()` call:
  the pool is accounted for, the resident cap holds, a waiting sequence holds no table, and a
  running table holds `num_computed_tokens + num_scheduled_tokens` tokens; with `output` also
  the liveness checks (not empty while work is queued, the oldest is scheduled, each chunk is at
  least one token, the total is within the budget, and with chunked prefill off every scheduled
  sequence samples); `StepRecord`, `Trace`, `FakeEngine(scheduler, *, sample_token=None,
  eos=None, check=True)` with `step()` and `run(max_steps=500)`, and `run_to_completion(
  scheduler, *, sample_token=None, eos=None, max_steps=500, check=True) -> Trace`. `FakeEngine`
  is the step protocol in code (no model, no tensors).
- `tests/test_sampler.py` carries its own `EngineGenerators` copy (`for_rows`, `release`) and
  `test_engine_wiring_example`, the contract S07 built into `nanoserve.engine.EngineGenerators`
  (the engine tests exercise the real one).
- `tests/engine_helpers.py` (S07; its own module because `conftest.py` stays self-contained):
  - Constants: `VOCAB_SIZE` 97, `DEFAULT_SPECIAL_IDS = (9, 11, 12, 13)`, `PRINTABLE_ASCII` (the
    95 printable characters), `TABLE_CHARS` (space to `z`), `PAD_TOKEN`, `EOS_TOKEN`,
    `CHECKPOINT_SEED = 0`, and `POOL_BLOCKS = 40`.
  - `build_engine_tokenizer(path, special_ids=DEFAULT_SPECIAL_IDS) -> Path`: a 97-id tokenizer
    that matches the tiny models and carries `CHAT_TEMPLATE` of `tests/tiny_tokenizer.py`. Ids 0
    (`<|pad|>`, also the unk) and 1 (`<|eos|>`, the tokenizer's own EOS) are always special,
    and so is every id in `special_ids` (named `<|special_N|>`, skipped on decode). Each other id
    is one printable character, taken in order. **With the default specials the table has 91
    characters, ids to `chr(32)` through `chr(122)`: only space to `z`. The last four,
    `{|}~`, get no id and encode to unk id 0 (decoding to `''`), and a newline run encodes to one
    unk id** (so does the template's newline). Use only space to `z` in tests; more special ids
    shrink the table further.
  - `write_tiny_engine_checkpoint(path, *, arch="qwen3" | "gemma3", seed=0, eos_ids=None,
    tie_word_embeddings=None, eos_special=True) -> Path`: the tiny model and its tokenizer.
    `eos_ids` rewrites `eos_token_id` in both `generation_config.json` and `config.json` (the
    loader merges the two, so rewriting one would leave the other's ids in the list) and makes
    those ids special tokens, unless `eos_special=False` (they stay ordinary characters whose
    text is visible; ids that are in `DEFAULT_SPECIAL_IDS` anyway stay special). Default EOS ids:
    Qwen [11, 13], Gemma [1, 9, 12]. **A tied tiny Gemma repeats one token under greedy
    decoding**, so anything that needs varied output passes `tie_word_embeddings=False`.
  - `write_gate_checkpoint(path, arch, **kwargs)`: `CHECKPOINT_SEED` and an untied Gemma (R4).
  - `tiny_config(path, **overrides) -> EngineConfig`: CPU, FP32, `block_size` 3, `max_num_seqs`
    4, `max_num_batched_tokens` 7, seed 1234, `num_kv_blocks` 40. Every tiny-engine request must
    pass an explicit `SamplingParams(max_tokens=M, ...)` with `ceil((P + M - 1) / block_size)`
    at most 40: the default `max_tokens` of 128 is rejected by that pool.
  - `hf_greedy_ids(hf_model, prompt_ids, n)`: `n` greedy ids by full-recompute argmax in FP32 on
    CPU with `logits_to_keep=1` (pair it with `load_hf_reference` or `load_hf_gemma_reference`);
    `greedy(max_tokens, **kwargs)`, `run_all(engine, *, max_steps=200)` (steps until idle and
    fails on the bound), `run_request(engine, prompt_ids, params, request_id="r")`,
    `greedy_run(engine, prompt_ids, n)`, and `assert_drained(engine, pool=POOL_BLOCKS)` (no
    request, no blocks, no processor or generator state left).
  - `tests/model_helpers.py`'s `PagedRunner` keys are `Hashable` now (the engine tests use string
    request ids).
- `tests/server_helpers.py` (S08; its own module because `conftest.py` stays self-contained):
  - Waiting: `within(seconds, awaitable)` (a timeout fails the test with a clear message; use it on
    every await of hang-prone code), `wait_for_event(event, seconds=10.0)`, `poll(condition,
    seconds=10.0, what=...)`, and `wait_until_idle(async_engine, seconds=20.0)`. `within` cannot
    fire when the loop itself is blocked, so every `threading.Event.wait` in a spy carries a
    timeout, and `faulthandler_timeout = 120` prints every thread's traceback on a hang.
  - Engines and apps: `tiny_async_engine(path, **config_overrides) -> AsyncEngine` (started; the
  test
    closes it), `tiny_app(path, *, prepare=None, **config_overrides) -> (FastAPI, LLMEngine)`,
    `app_client(path, *, raise_app_exceptions=True, prepare=None, **config_overrides)` (an async
    context manager yielding an `AppHandle` with `app`, `client` (an `httpx.AsyncClient` over
    `ASGITransport`), `engine`, `async_engine`, `post(path, body, seconds=30.0)`,
    `assert_drained()`, and `call(path, body, **options)`).
  - Spies: `StepGate(engine, at, fail=None)` (blocks the engine thread inside its `at`-th step until
    `release` is set; `reached`, `calls`, `outputs`), `AbortSpy(async_engine)` (records every
    `abort_request` as `(request_id, result, thread, steps_started)`),
    `record_groups(async_engine)`,
    and `inject_nan_row(engine, call, row=0)` (NaN in one logits row of the `call`-th sampling).
  - Clients: `AsgiCall(app, path, body, *, spec_version, disconnect_after_body_messages=None,
    fail_send_at=None, fail_receive_with=None, ...)`, a raw ASGI client with scripted disconnects
    (`httpx.ASGITransport` buffers the whole response and cannot disconnect, risk 21), and
    `UvicornServer(app, ...)` (a context manager: real uvicorn on `127.0.0.1` and a free port in a
    daemon thread, `server.url`).
  - Shared bodies and oracles: `DONE`, `P11`, `COMPLETIONS`, `CHAT_PATH`, `Run`,
    `oracle_run(engine, prompt, params) -> Run` (what the engine itself produces, to compare a
    server answer with), `comp(prompt=P11, max_tokens=8, **extra) -> dict` (a greedy completions
    body
    with `ignore_eos`), and `parse_sse(body)` (asserts the wire format and returns the events).
- `tests/golden_helpers.py` (S08): `REPO_ROOT`, `QWEN`, `GEMMA`, `DTYPE_OF`, `RECORD`,
  `checkpoint(model)`, `read_golden(model, device)`, and `engine_config(model, device, golden)`,
  shared by the golden and the real-model server tests.
- `tests/tiny_tokenizer.py` (S08 additions): `KWARG_CHAT_TEMPLATE` and
  `use_kwarg_chat_template(path)`, a template that appends one extra id when `enable_thinking` is
  defined and false, so tests can see `chat_template_kwargs` reach the template.

Test-run commands (a command-line `-m` replaces the default `-m 'not parity'`, so each spells out
`not parity` unless it runs parity on purpose):

- Fast gate (CPU, CI): `uv run pytest -m "not mps and not cuda and not parity"` (`make test`);
  at S08, 2048 passed, 1 skipped, 322 deselected at the PR 2 gates (`make check` 74 s), and 2087
  passed, 1 skipped, 322 deselected in 91.57 s at `b4170ab` (it was 1662 passed, 1 skipped, 317
  deselected in 13.01 s at S07: `tests/test_smoke.py` and `tests/test_examples.py` now start real
  servers and shell scripts, risk 24); at the S09 gates 2343 passed, 1 skipped, 322 deselected
  (`make check` 150 s, ledger), 2367 passed after the PR fix wave (risk 30), and 2376 passed, 1
  skipped, 322 deselected in 145 s at the PR #57 gate (`make check`, controller run; the reviewer
  reproduced the counts at `53b3571` in 138 s).
- MPS gate: `uv run pytest -m "mps and not parity"` (`make test-mps`); add `-rs` to see skips
  (the one skip since S06 is the float64 sampler case); at S07, 280 passed, 1 skipped, 1699
  deselected in 5.37 s; at the S08 PR 2 gates, 282 passed, 1 skipped, 2088 deselected (7 s).
- Parity gate: needs BOTH checkpoints in `./models/`. First `uv run python
  scripts/download_model.py --model Qwen/Qwen3-0.6B` (ungated, 1.5 GB), then `uv run --env-file
  .env python scripts/download_model.py --model google/gemma-3-1b-it` (gated, about 2.04 GB;
  needs `HF_TOKEN` in `.env` and the license accepted on huggingface.co). Then
  `uv run pytest -m "parity and not cuda" -rs tests/test_parity.py`, which is
  `make test-parity` (about 36 s at S05, 39 to 41 s at S06, and 37.03 s at S07 on the Apple M6
  and two models, one FP32 copy at a time). `-rs` must show no skips on the Mac.
- Golden gate (S07): needs the same two checkpoints. `uv run pytest -m "parity and not cuda" -rs
  tests/test_golden.py`, which is `make test-golden`: 12 passed, 6 deselected in 32.34 s at S07
  (30 to 35 s in the earlier runs). Run it whenever the engine, the runner, the sampler, the
  scheduler, or a model changes. The golden ids must not change except on purpose, with
  `scripts/record_golden.py`, one model and device pair at a time.
- Server gate (S08): `make test-server` is `uv run pytest -m "parity and not cuda" -rs
  tests/test_server_real.py` (3 tests: the server's text equals the engine's own run, chat with
  `enable_thinking` off, and four concurrent streams, all on the real Qwen3-0.6B on MPS). It needs
  only the Qwen3 weights in `./models/` and the Qwen3 MPS golden file; 3 passed in about 5 to 8 s.
  Run it whenever the server, `AsyncEngine`, or the engine changes.
- Smoke (S08): `make smoke-tiny` (a tiny random checkpoint on CPU, no network or weights, SMOKE OK
  in 6 s at the PR 2 gates; this is what CI runs through `tests/test_smoke.py`) and
  `MODEL_ID=./models/Qwen__Qwen3-0.6B make smoke` (the real model on this machine's device, 8 s at
  the PR 2 gates).
- Bench smoke (S09): `make bench-tiny` (a tiny random checkpoint on CPU with the test fixture, 6
  requests, no network or weights; 6 of 6 ok at the S09 gates, about 5 s in the ledger). The
  real sweep is `make bench BENCH_ARGS="--num-requests N --rates ..."` and is a measured run, asked
  first (S09: 81.7 min for 100 requests at four rates).
- One test by node id: add the marker the test carries, for example
  `uv run pytest -m "not parity" tests/test_gemma3.py::test_name`, or `-m parity` for a parity
  test.

Scripts and test helpers from S02 and S03:

- `scripts/env_report.py`: `PINNED_BANDWIDTH_GBPS`, `match_bandwidth(gpu_name) -> int | None`,
  `roofline(weight_gb, bandwidth_gbps, bandwidth_source) -> dict`, `credential_status`,
  `main(argv)`.
- `tests/tiny_tokenizer.py`: `CHAT_TEMPLATE`, `build_tiny_tokenizer(path)`,
  `build_metaspace_tokenizer()`, `build_cleanup_tokenizer(path)`,
  `build_bytefallback_tokenizer()`; S07 and S08 may reuse them for CPU tests in CI.
- `tests/paged_helpers.py` (S07 may reuse it): `HEAD_CASES` (`(num_query_heads,
  num_kv_heads, head_dim)` tuples with group sizes 1, 2, and 8) and `HEAD_CASE_IDS`; the `Batch`
  dataclass; `build_batch(specs, *, hq, hkv, d, dtype, device, block_size=4, interleave=True,
  seed=0, num_layers=1, layer=0, magnitude=1.0) -> Batch`, where `specs` is a list of `(ctx_len,
  q_len)` pairs and the blocks come from real block tables over a scrambled free list; and
  `dense_oracle(batch, sliding_window=None) -> torch.Tensor`, dense attention that never touches
  the pool (S05: with a window it slices the last `window` keys of each row, independent of the
  mask the reference uses).

## Known risks and to-dos

1. Linux CI installs CPU torch (`uv.lock` resolves `+cpu` there). GPU hosts (Kaggle T4, Modal)
   would also receive CPU-only torch from the lock, and tests marked `cuda` would skip silently.
   S10 and S11 must add a GPU extra or conflicts group, or install the host's CUDA torch, and
   should consider an environment flag that turns a cuda skip into a failure. A GPU host also
   needs the `dev` extra to run the tests, because `pytest` and `pytest-asyncio` live there (CI uses
   `uv sync --locked --extra dev`); `tokenizers` comes with `transformers` regardless, and the
   `dev` extra lists it too. S10 resolved this for Kaggle (the kernel installs the lock's other
   packages, then the CUDA torch, checks the build, and sets `NANOSERVE_REQUIRE_CUDA=1`; see "Earlier
   to-dos that S10 resolved"); S11's Modal and container images still need the same steps.
   S11 resolved it for Modal (see "Earlier to-dos that S11 resolved"); the CUDA flavour of the
   Dockerfile was never built (risk 64).
2. `vllm` is not in the lock. Linux and macOS resolve the same torch (2.15.0, `+cpu` on Linux),
   numpy, transformers, and fastapi. S11 must install the pinned vLLM inside its own Modal image,
   or as an extra behind `[tool.uv] conflicts` with its own CUDA torch index. S11 resolved it:
   vLLM 0.36.0 lives in its own venv in the Modal image and in the compose image, pinned in
   `bench/pins.py`; the lock is unchanged.
3. A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every command must
   spell out `not parity` itself (the Makefile targets and CI do).
4. Issue-body polish is deferred to each session's plan: #20 lacks the GPU logit-tolerance gate;
   #25 lacks "golden ids unchanged"; the S10 `scripts/kaggle_run.py` has no issue line; #17 and
   #18 both mention the v0.1.0 tag; #26 should cite design section 12 (not section 3) for the
   compute policy. (Issue #6 was polished in S04 and now names `ModelConfig.eos_token_ids`.) S10
   narrowed the `scripts/kaggle_run.py` item (see "Earlier to-dos that S10 resolved").
5. Author identity: every commit carries the owner's personal (non-noreply) git email, and
   already-pushed commits stay reachable. The owner chose to leave it as is, and the local git
   author identity stays the same.
6. A PR's own `.gitleaks.toml` is used to scan that PR, so a PR could weaken its own scan. Review
   any `.gitleaks.toml` change by eye.
7. The four gitleaks rule tests are skipped in CI (the `test` job has no gitleaks binary). They run
   locally through `make test` and `make check` when gitleaks is installed.
8. S11 to-do: once measured A100 results exist, update the repo description from "Benchmarks
   against vLLM are planned" to wording that states the measured result. Done on 2027-01-02 (S11):
   the description states the
   9.0% ShareGPT result and its bound.
9. Slot values are not bounds-checked in `KVCache.write`, `KVCache.gather`, or attention (R8). An
   out-of-range slot can fail during the copy and leave the pool partly written. Callers must
   build slots from a `BlockTable`.
10. `_is_int` is duplicated in `nanoserve/config.py` and `nanoserve/kv/block_allocator.py`, and
    the kv, attention, and model packages import helpers across modules as private names. The two
    helpers accept different things (`block_allocator`'s takes any `numbers.Integral`, `config`'s
    takes `int` and numpy integers, bool rejected). Today: `layers.py` imports the one in
    `kv/block_allocator.py`; `loader.py` imports the one in `config.py`; `gemma3.py` imports the
    loader's private `_positive_finite` (new in S05); `base.py` imports `_is_integer_dtype` and
    `_ACCEPTED_INTEGER_DTYPES` from `layers.py`; `model/__init__.py` imports `_ALLOWED_DTYPES`
    from `config.py` and `_check_attention_backend` from `base.py`. Consolidate them (for example
    one public helper in `nanoserve/utils`) when next touching config, and decide then which rule
    wins, since swapping one for the other changes what is accepted.
11. Multi-GPU: attention's `_validate` compares device type, not the full device, so on a
    multi-GPU host a wrong-index device fails after the write. Multi-GPU is a design non-goal;
    this is noted only.
12. The scheduler wastes recompute under memory pressure (S06 ruling, see the decisions): with
    chunked prefill on, a preempted sequence that is not the oldest can be re-admitted with a
    partial chunk and evicted again. It is bounded by the oldest sequence's remaining tokens and
    never hangs. S09 counted it on one workload (4 preemptions and 883 discarded tokens at the
    overloaded point, 0 elsewhere; the S09 evidence), which does not separate this mechanism out;
    S13 decides whether to fix it (see its to-dos).
13. The sampler's reproducibility claim stops at its input: a seeded request gets the same token
    from the same logits row whatever else is in the batch, but the model's logits are not
    batch-invariant, so an engine-level seeded run can differ with the batch around it. S07's
    tests and any README claim must say "given the same logits row".
14. The sampler and the S06 scheduler ran on CPU and MPS only. The sampler's tolerance tables
    are keyed `cpu` and `mps` and its `device` fixture has no `cuda` parameter, so S10 has
    nothing to run on the T4 until it adds one (see the S10 to-do). S10 added both (narrowed; see
    "Earlier to-dos that S10 resolved").
15. The golden ids and the real-model gates are machine-specific and are not run in CI: the files
    record Apple M6, torch 2.15.0, transformers 5.22.2, and the Linux runner runs only the
    tiny-checkpoint tests (plus the golden tests that read the JSON alone). On another machine
    or a new torch or transformers version, a golden mismatch means look first (a near-tie
    flipped by rounding, as Qwen3's MPS `short-1` and `long-chunked` do against CPU) and
    re-record only on purpose, one pair at a time, with `scripts/record_golden.py`.
16. On CPU and MPS the KV pool comes from the constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB), a
    chosen number and not a measurement of free memory (S07 decision D5); S09 recorded
    `num_kv_blocks` in its results file and saw the pool full at 93 running sequences (risk 33).
17. FLAKY CI TEST (a candidate fix, unconfirmed, is in the test: see "S08 follow-ups" for the
    10-green-first-attempts rule; no issue opened): `tests/test_model_runner.py::
    test_runner_matches_paged_runner_and_hf[qwen3]` and `[gemma3]` assert an exact `torch.equal`
    of the engine's `ModelRunner` logits against `PagedRunner` on CPU (`VS_PAGED = {"cpu": 0,
    "mps": 0}`, S07). On the ubuntu CI runner they failed by 7.15e-7 and 9.54e-7 in three runs
    (PR #51's first CI at `4070a31`, a plan-only commit; PR #52 at `69cb5f4`; the push CI on
    `main` at `93d074c`), with identical numbers each time. The last two passed on a re-run of the
    same commit, and PR #51 passed on its later commits; the other runs checked (see the S08
    evidence) passed first time. It is not an S08 regression: the first failure is on a
    commit with no code change, and S08 changes no torch global state. A plausible cause is a
    different CPU or BLAS kernel path on some runner machines (a reading, not a measurement). It
    can turn any PR's required `test` check red; the remedy is a re-run. The candidate fix (the
    oracle projects only the sampling rows) is in the test; if it fails again after that, then, in
    the next session that touches `tests/test_model_runner.py` (or earlier): measure the
    runner-versus-`PagedRunner` difference on the CI platform (S04 plan rule R11, not the ledger's
    R11: record the measurement, set a measured
    tolerance (the smallest one-digit number at least 10 times larger), keep `torch.equal` on the
    Mac where it measures 0), and say in the comment that the CPU value is platform-specific. No
    issue was opened (Sourav was to decide).
18. The server has no bound on the number of prompts in a list, the prompt size, or the body
    size, and one `_Submit` tokenizes every prompt of a list on the engine thread in one command,
    so a large list stalls every other stream while it is tokenized (the PR 1 reviewer measured
    the Qwen3 tokenizer at 1.57 s on a 10 MB prompt and 0.14 s on 1 MB). The README says so.
    Bounded queues, 503 backpressure, and body limits are S18 (R9). S09's benchmark must not send
    such a request.
19. The served model name is the literal `MODEL_ID` string (a path such as
    `./models/Qwen__Qwen3-0.6B` in local runs), so a client that sends the Hub id
    (`Qwen/Qwen3-0.6B`) gets a 404 `model_not_found` unless it leaves `model` out or reads it from
    `/v1/models`. The bench client must read `/v1/models` to learn the id (only the id; liveness
    is `/health`. The route answered 200 after the engine died until the "S08 follow-ups"
    change, which made it 503 like `/health`).
20. A `BaseException` out of `engine.abort_request` inside the engine thread (`_apply_abort`,
    `_dispatch`) could strand a group: no command future is involved, so `_shutdown` has nothing
    to fail it through. Pathological (`abort_request` raises only on a bug), found by the Task 3
    review, and left on purpose (the Task 7 cleanup list skipped it). Fix if it ever shows: fail
    the group of an abort that raised.
21. Test-transport limits (what the server tests can and cannot see): `httpx.ASGITransport`
    buffers the whole response and cannot test a disconnect, so the disconnect tests use the raw
    `AsgiCall` client and the real-socket `UvicornServer` of `tests/server_helpers.py`. Under
    uvicorn 0.55 (ASGI `spec_version` 2.3) only Starlette's `listen_for_disconnect` path is taken:
    the `OSError` path of `StreamingResponse` is reachable only from the raw client with spec 2.4,
    where a first-send failure never starts the body iterator. So `GroupStreamingResponse`'s
    `finally: group.abort()` is defence in depth under uvicorn (`RequestGroup.__aiter__`'s own
    `finally` also aborts); it is the only protection for the 2.4 first-send case and for a cancel
    before the first iteration. The plan's wording ("kills three tests") overstated it (D4). A
    server other than uvicorn, or a new uvicorn or starlette, could take another path: re-run
    `tests/test_server_disconnect.py` after any such upgrade.
22. The oversize 400's message shows the engine's internal request id (`request 'async-5' is too
    large: ...`). Harmless and cosmetic; skipped on purpose (Task 4 minor 7).
23. The demo GIF is not a deterministic artifact: the reply wraps mid-word at the right edge (the
    terminal wraps by column), and it is sampled at the client's default temperature 0.7, so
    re-recording changes the text (the GIF has 28 reply tokens and shows no timing). `make demo`
    needs vhs, ffmpeg, and ttyd (installed on this Mac with Sourav's approval through `brew
    install vhs`) and the local Qwen3 weights, and runs the real model on MPS; it is not run in
    CI, and a machine without them cannot re-record it.
24. The required `test` job got slower: `tests/test_smoke.py` and `tests/test_examples.py` start
    real servers and run real `bash` and `curl` subprocesses. Measured from the CI data (see the
    S08 evidence): the pytest step was 31.38 s on `main` at `59008a1` and 157.89 s at PR 2's head
    `dc1aca9` (job 49 s against 2 min 57 s), and the job took 3 min 22 s on `main` at `b4170ab`.
    On the Mac the `test_smoke.py` part alone was 71 to 73 s in three runs. If the cost matters,
    the options are to mark the slowest shell tests so a pull request runs a subset, or to share
    one tiny checkpoint between them (each needs about 4 s of setup, a Task 12a report estimate).
25. `tests/test_smoke.py` runs real `bash` and `curl` in the required job, so a CI image without
    `curl` or with a different `pgrep` would fail it. `pgrep -P` portability was verified on macOS
    bash 3.2 (the reviewer probed every signal path) and on the Linux CI runner (green); no other
    platform. The script needs `curl`, `pgrep`, and bash (it checks `curl` itself).
26. Unresolved nits left after the PR 1 re-review and the PR 2 fix wave (no issue opened):
    `structured_outputs` is named twice in its 400 message (the table and the prefix both match);
    the `chat=` argument of the 400 handler has no HTTP test that asserts `param` for a chat-only
    field; one no-op line at `tests/test_server.py:638`; the plan's default `make smoke` path
    (download the Hub id into `./models`, then `LLM(hub id)`) was not run by hand in S08 (it passes
    in the "S08 follow-ups" change), while the
    `MODEL_ID=<directory>` form was; the closed-loop test (`run_until_complete` in `to_thread`) has
    no timeout of its own (Task 3 minor 12); when a client sends non-empty `chat_template_kwargs`,
    any `TypeError` from the template call, including a template bug unrelated to the kwargs,
    becomes a 400 whose message says the call "did not accept chat_template_kwargs" (an empty `{}`
    adds nothing, so there the `TypeError` stays a 500). The original `TypeError` is the
    `__cause__` of the `ValueError`, which is the `__cause__` of the 400's `InvalidRequestError`
    (`nanoserve/tokenizer.py`, deferred from Task 2).
    Note that "the smoke passes on MPS" was shown by hand
    runs; nothing in CI runs it on a GPU (the CI smoke is the tiny model on CPU).

Risks 27 to 35 are new in S09 (27 is the batch scaling seen in the first measured row):

27. Step time grows steeply with the batch on MPS, and the overloaded point collapses. TPOT p50 is
    28.521 to 35.341 ms at 4 or 5 running sequences (the three paced points of the real run). In the
    pilot it was 334 ms at rate 1 and 682 ms at inf (`num_running_max` 13 and 20, the ledger's
    notation); in the real inf point it was 5106.649 ms at `num_running_max` 93, about 156 times the
    0.2 req/s point's 32.729 ms (derived). At inf 57 of 100 requests timed out at 600 s and the ok
    requests gave 2.97 output tok/s against 35.183 at 0.2 req/s (the inf figure depends on the
    cutoff, risk 29; the pilot's 20-request points gave 28.02 tok/s at rate 1 and 25.01 at inf, so
    throughput was flat or falling while the running count rose from 13 to 20). The per-token time
    the client sees grows with the number running, the opposite of what batching is for. The cause
    is not known: this is a reading of TPOT figures, not a measurement of step time (no profile was
    taken). Candidates already in this file, none tested: the reference attention gathers and masks
    every context at every step (S05 to-do 5); the runner rebuilds every sequence's context slot
    list in Python each step (S07 to-do 4: 0.41 ms per 2048-token context in a reviewer's
    measurement; its extrapolation to about 26 ms per step at 64 contexts is far below 5106 ms, so
    by itself it cannot be the whole cause, a derived comparison); the sampler's per-call checks and
    per-generator pipelines (S06 to-do 7). S13 profiles this first, before it changes anything.
28. Results are written only at the end of a run. `write_results` runs once after the last point, so
    a run that is interrupted (a signal, a closed lid, a crash) leaves no file and loses every point
    that had finished; the real run took 81.7 min with no checkpoint. To-do: write each point as it
    finishes and add a resume flag that skips the points a partial file already holds (the workload
    slices are disjoint and seeded, so a resumed point sees the same prompts). S11 needs it for
    Modal, where an interrupted run costs money. Resolved in S11: a partial file per point,
    `--resume`, and a Volume commit after every point.
29. The per-request timeout decides how an overloaded point fails. The 600 s default is a chosen
    bound (D12). At inf the point lasted 600.03 s because the 57 failed requests hit that bound, so
    its duration, `num_ok`, throughput and p95 TTFT are a property of the cutoff as much as of the
    engine; a longer timeout would let more requests finish and change all four (reasoning from how
    the point is defined, not a measurement). The value is recorded in
    `client_settings.request_timeout_s`, but `headline_ratio` does not compare `client_settings`
    (found reading `bench/report.py` for this close-out), so S11 must either run both engines with
    the same timeout and say so, or add the field to the comparison. Resolved in S11:
    `headline_ratio` compares `client_settings`, and both engines ran with the 600 s timeout.
30. CI time. The `test` job took 3 min 25 s on `main` before S09 and 3 min 30 s to 3 min 41 s after
    (S09 close-out State section), with one run at 6 min 23 s (`ebf213c`). `tests/test_sweep.py`
    takes 36.7 s on the Mac (ledger) and `tests/test_harness.py` 9.8 s, because they start real
    subprocesses and a real server; the PR review measured about 38 s for the new files together
    (`test_sweep` 28.5 s, `test_harness` 9.2 s) locally. This adds to risk 24 (the smoke tests). The
    options are the same as there (mark the slowest tests so a pull request runs a subset, or share
    setup).
31. The double-signal orphan. A second stop signal that arrives while the first one's `SystemExit`
    is still unwinding, before the teardown block that ignores signals is entered, skips the
    teardown and leaves the server running. Seen once (pid 17662, re-parented to 1) when `pkill
    -TERM -f "bench.run_ours --serve"` matched both `uv run` and its python child; Ctrl-C has the
    same shape through `make` and `uv` (the ledger's reading). The PR #57 reviewer reproduced the
    orphan with the uv-run test on the old `run_ours.py` in about 1 of 11 runs, so the uv-run test
    is not only a guard (it fails intermittently on the old code). Status: fixed in PR #57 by
    `9481a5c` (the S09 evidence has the change and its tests); the reviewer's three Ctrl-C and three
    `pkill` runs through `make bench` on the tiny model all stopped the server. To-dos (S11, which
    touches `run_ours.py` again): make the uv-run test deterministic (signal `uv`, wait 50 ms,
    signal the child), add a `hup-hup` case, restore the "interrupted" line that `--serve` mode no
    longer prints, and consider a second-signal escape hatch (SIGKILL the server group and exit)
    for an unwind that hangs while stop signals are ignored. After any interrupted bench run, check `pgrep
    -fl nanoserve.server`.
32. `sample_sharegpt` reads the whole 672,837,942-byte file with `json.load`. The peak memory is
    roughly 2 to 4 GB: an estimate scaled from the Task 5 reviewer's measurement (a peak of about
    2.6 times the file size on a synthetic 125 MB file in the ShareGPT shape; derived, not measured
    on the real file). The
    sample is taken once, before the server starts (`prepare` runs before the model loads), so the
    peak does not overlap the model load. A host with little memory (a small Kaggle or Modal
    container) should be checked before the first run there. S11: the Modal function had 32768
    MiB and the ShareGPT sample loaded and ran; the peak was not measured.
33. The KV pool sizing (risk 16) now has a measurement. On this Mac the pool of 1053 blocks
    (`kv_budget_bytes` 2147483648, `gpu_memory_utilization` 0.9) was full at the inf point:
    `kv_pool_used_max` 1.0 with `num_running_max` 93, below `max_num_seqs` 128, and
    `kv_slot_utilization` 0.988 at its maximum and 0.959 on average. So at that point the pool, not
    `max_num_seqs`, bounded the batch (a reading), and it is where the 4 preemptions and 883
    discarded tokens came from. Nothing was tuned: the budget is still the chosen 2 GiB constant. A
    pool from measured free memory would move the point where preemption starts.
34. The rate grid is coarse. The headline is the highest passing point of the grid, so 35.183 tok/s
    at 0.2 req/s means only that 0.2 passed and the next rate, inf, did not (the JSON's
    `next_rate`). Nothing between was run. The pilot's rate-1 point (20 requests, 28.02 tok/s, p95
    TTFT 1104 ms) suggests the interesting rates lie between 0.2 and 1 (a reading; a different
    request count and slice). A finer grid in S11 would move the headline.
35. One run, one seed, 100 requests per point, no repeat: run-to-run variation is unmeasured, so the
    headline carries no error bar. The greedy workload removes sampling noise, but timing on MPS
    varies with load and the Mac was not controlled beyond running under `caffeinate`.

Risks 36 to 46 are new in S10 (the open minors that the whole-branch review and the cleanup pass
left on purpose, plus what the T4 runs showed). None blocks S11:

36. The pool is written before Triton is imported on a direct call. On a CUDA host without Triton,
    `paged_attention_triton` writes K and V and then `_load_kernel` raises `ImportError`, against the
    docstring's "all checks run before the pool is written". The model route is safe, because the
    constructor checks for Triton with `find_spec`. Fix: call `_load_kernel()` before
    `kv_cache.write`, or narrow the docstring (final review M7).
37. `_load_kernel` does `globals()["tl"] = tl` so the kernel body can see the lazy import (final
    review M8; the "(D1)" and "(D2)" plan labels in the kernel docstring cannot be resolved without
    the plan). Style only; a module-level placeholder would remove it.
38. `REPO_URL` in `scripts/kaggle_run.py` is a constant
    (`https://github.com/sourav-dhar/nanoserve.git`), while the pinned commit comes from the local
    `origin`. The repository is now `daharalabs/nanoserve` and the old address redirects (the
    controller's note); no test here clones through the redirect. A fork or a renamed remote would
    give a commit the clone may not hold, and the kernel would fail at `git checkout` with exit 6
    after the queue wait. Derive the URL from `git remote get-url origin` when PR #58's link move
    lands or in S11 (final review M4). Resolved in S11 for `scripts/kaggle_run.py` and
    `bench/modal_app.py` (`scripts/repo_url.py`); the link text awaits a new link PR (to-do 6).
39. `--timeout-min` has a lower bound (10) and no upper bound: Kaggle's session maximum was not
    measured or cited, and `FACTS.md` section 0 forbids a guess. `_wait` keeps polling to its
    deadline if the status command fails every time (a bad token is caught earlier, by the push).
40. Register use was measured only at block size 16 (the real shapes, run 2), and nothing caps
    `NANOSERVE_BLOCK_SIZE`. The 3-D register tile is `G_PAD * BS_PAD * D_PAD` floats, so a larger
    block size with Gemma 3's shape may spill (slow) or fail with Triton's out-of-resources error
    (loud). It is not wrong, only unmeasured. Record it in the kernel docstring or cap the block
    size when S14 or S15 touches the kernel (final review M5).
41. No test exercises the int64 offsets: no test has a pool large enough that a slot times a stride
    passes 2**31 elements, so removing the `.to(tl.int64)` casts would pass every test (final
    review M6). The T4's memory would hold such a pool (a sparse one is about 4 GB per pool in
    float16, derived); a large pool on an A100 could reach it.
42. Two outcomes share exit code 1 in `scripts/kaggle_run.py`: pytest's "tests failed" and "the
    kernel returned a code outside the table"; the message on stderr says which (final review M9). A
    dedicated code such as 17 would be unambiguous.
43. `uv` is installed unpinned in the kernel (`python -m pip install --quiet uv`), while every other
    package is pinned from the lock. A new `uv` could change the output of `uv export` (final review
    M10). Pin it if the golden environment must stay reproducible for longer.
44. `teacher_forced_run` and the CUDA tests have no `try/finally`, so a failing run keeps its model
    and pool alive in the traceback until the test ends. This was not changed blind, because the
    change cannot be exercised without a T4 run. Triton also specializes `stride_bt` and `window`
    (`== 1` and `% 16`), which only adds compile variants; `do_not_specialize` would remove them.
    Three arch-independent tests in `tests/test_attention_backend.py` run once per arch parameter.
45. The T4 goldens were recorded on one Kaggle image (driver 580.178.04, torch 2.15.0+cu132, Triton
    3.9.0, transformers 5.22.2, Tesla T4). Determinism across Kaggle hosts is unmeasured, so a driver
    or image change can flip a near-tie in float16; the golden test names any `env` field that
    differs from the running host, so it reads as an environment change first.
46. Gemma 3 1B in float16 is close to the format's limit in one place: the largest finite final
    hidden entry is 2.726e4 against 65504 (about 2.4 times below, derived), and the probe does not
    look at the layers in between (Ruling P1). The float32 route exists (`T4_DTYPE`,
    `default_dtype("cuda")`); a later float16 run on other hardware should check the same figure.

Risks 47 to 66 are new in S11 (the deferred minors of the task reviews and the final review, the
unverified parts of the Modal runner, and what the A100 visits showed). None blocks S12. Every
`minor (deferred)` line of the ledger is in one of them:

47. The `started.json` guard is check-then-write. Modal shows a commit to another container only
    after its `reload()` and has no exclusive create, so two containers that both reload before
    either commits both see no marker and both run. `max_containers=1` bounds it, and it did not
    happen in S11. A first attempt preempted before its first commit (seconds) leaves no marker, so
    its re-run would run in full. A write-then-check with a unique file (`started-<uuid>`, commit,
    reload, refuse on any other) would close it (re-review of Task 6).
48. `launch_token` is a sha256 prefix of public inputs (kind, commit, label, approved amount): an
    accident guard, not authentication. Anyone who reads `bench/modal_app.py` can compute it and call
    `run_both_reported` directly with a fresh label and any `spent_usd`, bypassing the ledger and the
    cap check. Each such call is bounded by its own timeout (at most about $2.21) and one marker per
    label, but not in number; the hard limit is the workspace's own billing (the spend limit Sourav
    sets in the Modal dashboard).
49. There is no reconcile tool for a stale reservation: a run killed mid-call keeps its reservation
    in full, and the fix today is to edit `~/.nanoserve/modal-ledger.json` by hand (entries are
    otherwise never rewritten). The cap is `DEFAULT_CAP_USD` 5.0 over the whole file, so S13 onward
    need a decision about whether the $2.0177 already counted is carried or a new file starts. The
    ledger follows `HOME` (do not run under another `HOME`, or with `NANOSERVE_MODAL_TESTING=1`
    set, which lets `NANOSERVE_MODAL_LEDGER` move it), and the lock file
    `modal-ledger.json.lock` is created with the default umask (the ledger itself is 0600).
50. The ledger can under-count. The startup and teardown allowance is a chosen 120 s against a
    `startup_timeout` of 300 s; `cpu` and `memory` have no limits, so bursts above the request are
    billed and only the allowance and the margin cover them (a CPU limit would throttle the load
    generator, a memory limit could kill vLLM); the build allowance of 20 minutes is re-added on
    every `fetch` settle. In S11 the ledger
    was above Modal's own figure ($2.0177 against $1.84 of Ephemeral Apps), and the estimates left
    no room to repeat any GPU visit inside the $5 (margin $0.3437 with each visit at its maximum).
51. Release and refusal paths. `_after_failure` decides a release by the exception's class name
    (`RELEASE_SAFE_ERRORS`) and allows it when the Volume state is "unknown" (unreadable); it should
    require "absent". `check_call` refuses inside the container after the container started (a small
    billed start), and the client then releases the whole reservation (`RefusedError` is
    whitelisted): reachable only when the entrypoint and the container disagree, a few cents.
    `check_backend` does not drain `proc.stdout` while it waits up to 360 s for `/health`: the
    server's output goes to its own log, so the pipe should not fill, but a chatty runner would block
    before the sweep.
52. The profile check reads `modal.config._profile`, a private name (the one `modal profile
    current` uses; Modal 1.6.4 has no public accessor). Importing `bench/modal_app.py` needs the
    right profile, so `modal run ... --help` under another profile is refused too. The refusal text
    at import advises `--profile-ok`, which cannot be passed at import (the README says both are
    needed). Two mutants survive the tests: `active_profile()` falling back to the expected profile
    when `_profile` is missing, and removing `directory.chmod(0o700)`.
53. The image is reproducible only as far as its inputs are pinned. `pyproject.toml` is copied into
    the image but only `uv.lock` is hash-checked against the clone; the vLLM venv's transitive
    dependencies are not recorded (no `uv pip freeze` of either venv is in a result); an unpushed
    local commit is not detected locally (Modal clones `origin`); `uv pip install -e .` downloads
    `hatchling` from PyPI inside the GPU container, billed at GPU rates for seconds; Modal's base
    image depends on the workspace's builder version (bookworm on 2025.06, trixie on 2026.10 in the
    offline render); `uv==0.13.9` is installed with `pip`, not from the pinned uv image.
54. Preemption is bounded, not prevented: the guard makes a re-run cost one container start, but the
    first attempt's lost time is billed and the ledger estimates it from `progress.json` and the
    local clock. The entrypoints do not expose `--resume` (`engine_argv` has it): after a failed run
    the partials are read with `modal volume get` and a resumed run would need a new label and a
    flag. The entrypoints' download from the Volume worked at all three GPU visits.
55. The nanoserve result JSON has no Modal `cpu` and `memory`: `bench.run_ours --serve` has no
    `--env-json` and refuses `--stamp-json` with `--serve`. The vLLM files carry them in `server.env`
    (8 CPUs, 32768 MiB) and `env.json` on the results Volume carries them for both.
56. Chosen, not measured: `PREFLIGHT_MAX_MINUTES` 25, `FETCH_MAX_MINUTES` 15, `IMAGE_BUILD_MINUTES`
    20 (the build took 127.7 s), `OVERHEAD_MINUTES` 2, `startup_timeout` 300 s, the `/health` wait
    of 360 s, the preflight's per-command bounds (1485 s in all), `RUNNER_KILL_GRACE_S` 60 (it must exceed `bench.run_ours.
    KILL_GRACE_S` 30), the GPU-free bound 1024 MiB with a 60 s wait (the reading was 0 MiB after each
    visit), and the request timeout 600 s.
57. Checkpoint and resume minors (`bench/sweep.py`, `bench/run_ours.py`): a hand-edited partial
    whose `points` is not a list raises an uncaught `TypeError` in `refuse_to_clobber` (use
    `isinstance(points, list)`); the refusal text says "remove the file" or `--resume` and does not
    mention `--overwrite`, which also works; a finished run leaves its last partial, so once the
    final file is removed (for example by a Volume download that clears finals) a same-name rerun is
    refused until `--resume`, `--overwrite` or deleting the partial; `--overwrite` without `--resume`
    discards a partial's points with no notice (`make bench-tiny` passes `--overwrite` by habit);
    the checkpoint write has no `fsync` (a zero-length partial is refused on resume); `*.partial.json`
    placed in `bench/results` crashes `load_results` by design, so copy finals only.
58. `bench.sweep` and `bench.run_ours` import torch through `nanoserve` (predates S11, despite the
    client side's rule). `headline_ratio` treats a value that only one side carries, or neither, as
    comparable for `attention_backend`, `max_model_len` and `gpu_memory_utilization` (recorded in a
    comment and a test); today both values are present in all four files.
59. `bench/run_vllm.py` minors: `_DTYPE` scans the whole log, unanchored (it read the real 0.36.0 log
    correctly at visit A); the child inherits `VLLM_*`, `PYTHONPATH` and `VIRTUAL_ENV` from the
    parent; stop signals only the process group (the GPU read 0 MiB after each stop, which is the
    evidence); the KV capacity is best effort and is null when its lines differ; if a
    `--served-model-name` style flag is added, the early result-file name could drift from
    `run_sweep`'s; vLLM binds `0.0.0.0`; `serve_process` waits synchronously, so
    nothing else runs on the event loop during the start.
60. The comment at `VLLM_STARTUP_TIMEOUT_S` in `bench/run_vllm.py` still says the measured start time
    is UNMEASURED; it was 116.19 s at visit A. The constant (900 s) is a chosen bound.
61. `bench/modal_helpers.py` minors: a failing `stop_nanoserve` is dropped when a `BaseException`
    leaves the run (the outcome is not returned); `on_stage` raising inside a `finally` can mask the
    original error (in the container it cannot reach the local ledger); `BF16_TABLES` in
    `tests/test_tolerance_tables.py` is a hand-written list (a name-pattern scan would close it);
    `fcntl` is imported at the top (POSIX only); the literal-bound scan of the CUDA tests is
    float-only; the vLLM pre-start cap check equals the first check unless the clock disagrees with
    the stages (three equivalent mutants; kept as defence in depth).
62. A known flaky test: `tests/test_sweep.py::test_a_signal_to_uv_run_and_its_python_child_at_once_
    stops_the_server[term]` failed once in Task 5's first `make check` ("Signal 15 ignored due to
    race condition", the class of risk 31) and passed three times when rerun alone and in the next full run.
63. Container test nits. `test_model_volume_is_the_model_dir_and_writable` finds the chown with
    `model_dir in r and "chown" in r` in one `RUN`, so a mutant that drops `/models` from the
    `chown` list but keeps `mkdir -p /models` passes; `.env.example` lists
    `NANOSERVE_GPU_MEMORY_UTILIZATION`, which compose does not read, and does not list
    `GPU_MEMORY_UTILIZATION` and `MAX_MODEL_LEN`, which it does;
    `python:3.12-slim` floats.
64. Not built, not run: the CUDA flavour of the Dockerfile (cu132 default), the `vllm/vllm-openai:
    v0.36.0` image and the compose `vllm` service, whose `--model X` flag form for 0.36.0 is
    unverified; the container's `HEALTHCHECK` and server entrypoint with a model; a driver note for
    CUDA 13.2, which Task 2's review asked for in the README (this close-out did not check that it
    exists). The CI `docker` job builds and imports the CPU flavour only.
65. README and document minors: the hand-written paragraph after the results GIF ("highest rate
    swept", "16 req/s", "inf req/s") is checked by neither `readme_sync --check` nor `make_results
    --check` and goes stale silently if a result file is replaced (final review M6);
    `docs/media/results-mac.gif` (201,978 B) and its tape are unreferenced (M7; decide in S12);
    `SPEC.md` (lines 11 and 147) and `FACTS.md` (line 32) keep the design template "at equal p95
    TTFT", which the generated sentence replaced with "under the same p95 TTFT limit", and this
    file's S09 decisions quote the old template; the Linux CUDA commands of the README and the
    Docker build were not run for the PR (see the evidence).
66. Only `max_model_len` and `gpu_memory_utilization` are matched between the engines. Every other
    setting is the engine's own default: vLLM's scheduler limits, CUDA graphs and prefix caching
    (on), and nanoserve's `max_num_seqs` 128 and `max_num_batched_tokens` 8192. nanoserve's highest
    running count was 100, so its limit did not bind (from the JSON). The KV capacities each engine
    logged differ in kind: 19,739 blocks of 16 tokens (315,824 tokens, derived) against 312,832
    tokens.

New to-dos from S02, by session:

1. Every text comparison (the S04 and S05 parity gates compare logits; text comparisons first
   appear in S07 golden tests and S08 server tests): do not assume streamed text equals
   `decode(output_ids)`.
   - For a Metaspace-style tokenizer the stream equals
     `decode(prompt_tail + output) - decode(prompt_tail)`, and the first output token keeps its
     leading space only if the prompt tail decodes to non-empty text (a tail of only special tokens
     is skipped, so the space is still dropped).
   - That equality holds for byte-level BPE (Qwen3). It does not hold for a ByteFallback decoder
     (Gemma 3): the stream and the one-shot decode can differ on invalid byte runs.
2. S06 (sampler, scheduler): torch takes a seed modulo 2**64, so every negative seed `s` is the
   same seed as `s + 2**64` (for example -1 and 2**64-1); do not special-case only -1.
   `stop_token_ids` entries are bounded 0 to 2**63-1 and are not checked against the vocab size.
   Done in S06 for the seeds: `make_generator` has no truthiness test and no special case
   (`test_seed_zero_is_honored`, `test_negative_seeds_equal_wrapped_seeds`). The
   `stop_token_ids` part was done in S07: `add_request` checks them against the vocabulary size.
3. S07 (engine), done in S07 (see "Earlier to-dos that S07 resolved"):
   - Call `log_step` for the per-step log. If its arguments force a device sync (for example
     `.item()`), guard the call with `logger.isEnabledFor(logging.DEBUG)`.
   - Pass `finished=True`, or call `flush()`, on every finish path: EOS, stop token id, and
     `max_tokens`.
   - Where a stop-string match needs emitted text and held text told apart, use the two-call form:
     `add_token(t)`, then `flush()`.
   - Build the non-streaming response text from the concatenated deltas, so both API paths agree.
     With a ByteFallback decoder such as Gemma 3, a one-shot decode can differ from the stream:
     the stream can repeat already-emitted bytes as U+FFFD, and can keep valid text that the
     one-shot decode turns into U+FFFD.
   - The detokenizer window advances only when text becomes stable, so garbage or out-of-vocabulary
     streams cost quadratic time. Advancing only `read` would not bound it, and advancing `prefix`
     onto a skipped special token re-breaks Metaspace leading-space handling. Lone continuation
     bytes or a literal U+FFFD need a cap on the held window instead.
   - A token-id prompt that ends mid-glyph merges with the first output bytes. This is reachable
     from the engine API (the reference `add_request(..., prompt_token_ids=...)` takes token ids)
     as well as from a server path such as `/v1/completions` if it accepts token ids.
   - `log_json` and `log_step` reserve the keyword names `level`, `event`, and `logger`; do not
     use them as field names.
4. S08 (server), done in S08: a tokenizer without a chat template makes `apply_chat_template` raise
   transformers' `ValueError`; it is mapped to HTTP 400 (a jinja `TemplateError` too; see "Earlier
   to-dos that S08 resolved").
5. S09 (bench): add a `git_commit` key to the env stamp (from `git rev-parse HEAD`) before the
   results-JSON schema is fixed, because the S19 chart has one point per merged commit. This
   changes `ENV_STAMP_KEYS` on purpose, so the "exactly those keys" line above is amended there.
   `git rev-parse HEAD` returns None outside a checkout, and Modal or Kaggle images built from
   copied sources usually have no `.git`, so the runner should pass the commit in (for example
   through an environment variable set from the host's checkout).
6. S10 (CUDA, Kaggle): pass `dtype=torch.float16` explicitly on the T4. Add a `@pytest.mark.cuda`
   twin of `test_import_without_triton` that asserts `torch.cuda.is_initialized()` stays False
   after importing `nanoserve`; the Kaggle run (`-m cuda`) deselects the unmarked test, so
   nothing checks it on a GPU host otherwise.
7. S11: compare the string `torch.cuda.get_device_name` reports on Modal with the
   `PINNED_BANDWIDTH_GBPS` keys (a whole-name match, not `FACTS.md` §3's wording). If Modal
   provides the A100 80GB part, its name returns None by design and the run needs
   `--bandwidth-gbps`.
8. S17: building an `EngineConfig` or calling `env_stamp` initializes CUDA in the calling process
   (see the `nanoserve/config.py` module docstring), which matters when the engine core moves
   into its own process: build them in the process that owns the device.

New to-dos from S03, by session:

1. S06 (scheduler): pre-check with `BlockTable.blocks_needed_to_add` against
   `allocator.num_free_blocks`, or catch `OutOfBlocksError`. `OutOfBlocksError` subclasses
   `RuntimeError`, as do the copy-on-write error and the double-free error, so catch it by its own
   type; a bare `except RuntimeError` would also swallow those two bugs. Done in S06: every
   `allocate_for` in `schedule()` is pre-checked and nothing catches an allocator error.
2. S07 (engine), sizing (done in S07, `LLMEngine.__init__`): take `EngineConfig.num_kv_blocks`
   from `compute_num_kv_blocks`, which never returns below 1 (it raises `ValueError` when not
   even one block fits), or check `>= 1` yourself, because `EngineConfig` validates only at
   construction. This replaces the S02 handoff to-do on this point: the function now handles the
   clamp, and S07 still has to assign its result rather than a hand-computed number.
3. S07 (engine), metadata (done in S07, `from_context_slots` and `ModelRunner`): build
   `AttentionMetadata` so that `slot_mapping` equals the concatenation of the last
   `query_lens[i]` entries of each `context_slots[i]`, with int64 tensors on the model device.
   Nothing checks this, and a mismatch makes attention run over stale or zero K/V without an
   error. Consider a constructor that derives `slot_mapping` from
   `context_slots` and `query_lens` (the PR #40 review suggested
   `AttentionMetadata.from_context_slots`; it is parked as S07 work). `tests/paged_helpers.py`
   already derives it that way.
4. S18 (copy-on-write): `BlockTable.fork` shares blocks without copy-on-write, and
   `blocks_needed_to_add` does not count a shared partial tail. S18 must add the copy block to
   that count and likely a predicate such as `needs_copy_on_write(num_new_tokens)`, and must
   replace the `RuntimeError` in `allocate_for`.

New to-dos from S04, by session:

1. S05 (Gemma 3 1B): done in S05. `ModelConfig` has the Gemma fields; `text_config` nesting is
   answered by rejecting the multimodal config (see the S05 decisions); `rms_norm_gemma`,
   `geglu_mlp`, and `scaled_embedding` exist (`swiglu_mlp` and `linear` were left as they were:
   no `approximate_gelu` argument and no `bias` were needed); `load_config` relaxes the
   per-layer rope, `layer_types`, and sliding-window rules for `gemma3_text` and keeps them for
   `qwen3`; the model-level checks moved to `PagedCausalLM` with each constructor validating its
   own config fields; the gated download and the `eos_token_id` list work (the script and
   `build_model` read `HF_TOKEN` through `hf_token_from_env` and never print it).
2. S07 (engine, model runner), done in S07 (`ModelRunner`, `LLMEngine`):
   - Build `AttentionMetadata` for real (see the S03 to-do 3). `PagedRunner` in
     `tests/model_helpers.py` shows the invariant and is test code only.
   - `ModelConfig.max_position_embeddings` is the checkpoint's field (40960 for Qwen3-0.6B,
     32768 for Gemma 3 1B), not necessarily the context length `FACTS.md` section 1 quotes
     (32,768). Decide `max_model_len` on purpose.
   - Take the stop ids from `model.config.eos_token_ids`, not from the tokenizer's single
     `eos_token_id`; for Qwen3-0.6B that is `[151645, 151643]`, for Gemma 3 1B `[1, 106]`.
   - The default MPS dtype is BF16, and the BF16 smoke test (`test_bf16_forward_runs_on_mps` in
     `tests/test_qwen3.py`) measured a maximum difference of 0.0878 on a logit range of 7.346, a
     fraction of 0.0120 (the bound is 0.2), so S07's golden ids are per device and dtype. Gemma
     in BF16 on MPS was only smoke-tested on the tiny model (0.0432 on a range of 7.285, a
     fraction of 0.0059; the bound is 0.06 of the range, `BF16_FRACTION` in `tests/test_gemma3.py`).
   - `build_model` reads the weights on every call; load once and reuse the model.
   - `forward` ignores `block_tables` and `seq_lens` on the reference backend.
3. S10 (Triton): `attention_backend="triton"` raises `NotImplementedError` naming S10 today, from
   `_check_attention_backend` in `nanoserve/model/base.py`; `build_model` and the constructor
   both call that helper, so S10 relaxes it in one place. `forward` already takes `block_tables`
   and `seq_lens` for the kernel.
4. Parked minors from the S04 reviews, not fixed:
   - `load_config` raises `OverflowError`, not `ValueError`, for a huge integer `rms_norm_eps`
     (for example `10**400`), because `float(eps)` overflows after the check.
   - For a Hub id, `build_model` downloads the files (`resolve_model_path`) before it can read
     `model_type`, so an unsupported model still downloads first. Fetching `config.json` before
     the snapshot would fix it.
   - A tied checkpoint's duplicate `lm_head.weight` is moved to the device by `load_weights`
     before the constructor drops it. The PR reviewer measured 622 MB in FP32 for Qwen3-0.6B,
     which raises the load peak from about 2.4 GB to about 3.0 GB. (The Gemma checkpoint has no
     such copy.)
   - Unexpected weight keys are ignored, as HF ignores them.
   - The `device` fixture is duplicated in each test file, because importing it from a helper
     module trips ruff F401 and F811.
   - Two `_is_int` helpers with different acceptance rules (see risk 10).
5. Parity is on demand only. The parity tests are deselected by default, need both downloads
   (Qwen3-0.6B 1.5 GB, and the gated Gemma 3 1B about 2.04 GB; see the test-run commands), and are
   not run in CI. No `.github/workflows/parity.yml` nightly exists yet, although design section 6
   describes one. The Makefile target `test-parity` runs the gate locally. A missing checkpoint is
   a setup error with a non-zero exit, not a skip.
6. CI platform: the tiny-model CPU `torch.equal` cases passed on the Linux CI runner as well as
   on the Mac: the layer functions, the BF16 RMSNorm, and the 1-token prefill (S04), plus the
   cases listed under S05 to-do 7. If a later torch or BLAS change breaks one, re-measure it
   (S04 plan rule R11) and record the new number in the comment; do not loosen a tolerance without a
   measurement.
7. Tolerances come from one run per device on one machine (S04's fix wave saw two identical MPS
   runs on this Mac; MPS values can vary in the last digit, and the 10 times margin is there for
   that). A different Mac or torch version needs a re-measurement before a failure is read as a
   bug.
8. Not run in S04 or S05: CUDA, and BF16 or FP16 parity on the real models. S10 measures the T4
   (FP16).

New to-dos from S05, by session:

1. S06 (scheduler, sampler): nothing new is required. The window does not change block
   accounting: a sequence still holds every KV block, including those outside the window. S06
   confirmed it: the scheduler's block counts are the plain ones.
2. S07 (engine), done in S07 (the golden tests check one BOS per Gemma prompt):
   - Gemma's tokenizer adds BOS (the chat template and `add_special_tokens=True` both do). Do not
     double BOS when building prompts: the parity tests use BOS because Gemma's attention sink is
     BOS (the 1-token case is `[BOS]` alone).
   - Gemma is the ByteFallback tokenizer case (S02 to-do 1 and S02 to-do 3): the stream and the
     one-shot decode can differ.
   - Gemma 3 1B's `max_position_embeddings` is 32768 (see S04 to-do 2).
   - `build_model` returns `tuple[PagedCausalLM, ModelConfig, str]`; the model objects expose the
     same `forward` and `compute_logits`, so the runner needs no per-model branch except stop ids
     and the tokenizer.
3. S10 (Triton): `paged_attention_triton` must accept `sliding_window` with the same rule (`p -
   window < c <= p`, keyword-only, `None` for full causal) and Gemma's `query_pre_attn_scalar`
   scale arrives as `scale`; the Triton path and CUDA were not run in S05 (no CUDA). The tiny
   Gemma checkpoint, the dense oracle with `sliding_window`, and the window boundary tests in
   `tests/test_paged_attention.py` are the harness to reuse.
4. S18 (prefix caching or any block-freeing): the window mask uses the row position `s_len -
   q_len + j`, which assumes `context_slots` starts at absolute position 0. Freeing blocks
   outside the window, or trimming a prefix, needs a position offset in the attention metadata.
5. A later optimisation, not done: slice K/V to the last `window + q_len - 1` keys, and free the
   blocks outside the window on local layers. The reference gathers and masks everything.
6. Library facts to keep in mind: HF 5.22.2 ignores `attn_logit_softcapping` in its attention
   call (the engine rejects both softcaps, and the error says "not implemented", not that HF
   applies it); transformers 5 writes `layer_types`, nested `rope_parameters`, and a private
   `_sliding_window_pattern`, while the published `google/gemma-3-1b-it` config is flat with
   `sliding_window_pattern: 6`, `rope_theta` 1000000, `rope_local_base_freq` 10000,
   `sliding_window` 512, `query_pre_attn_scalar` 256 (equal to `head_dim`), no
   `tie_word_embeddings` key, vocab 262144, 340 tensors, BF16 weights.
7. The exact-0 CPU parity assertions are machine-specific (Apple M6, torch 2.15.0, transformers
   5.22.2). The Linux CI `test` job also passes the tiny-model exact-0 cases:
   `PREFILL_TOL[("cpu", n)]`, `PUBLISHED_TOL["cpu"]`, `BUILD_MODEL_TOL`, and
   `ALL_FULL_VS_HF_TOL` in `tests/test_gemma3.py`, and `PREFILL_TOL[("cpu", 1 | 5 | 17)]`,
   `EQUAL_HEAD_TOL`, and `BUILD_MODEL_TOL` in `tests/test_qwen3.py`. The real-model parity cases
   do not run in CI. On another machine or a new torch or transformers version, a CPU failure
   means re-measure and record a labelled bound (S04 plan rule R11), never loosen by guess.
8. The parity gate loads two models (2 to 4 GB in FP32 each, one at a time), so it needs the RAM
   and about 39 to 41 s on the Apple M6 (36 s at S05).
9. Parked minors from S05 (see the S05 decisions for the list): abstract base hooks, the Qwen3
   `layer_types` length check, an `index.json` check in the download script, `WINDOW_TOL` and
   `LONG_DECODE_TOL` outside the `MODELS` table, the `load_config` use of
   `SUPPORTED_MODEL_TYPES`, and an `inf` row for `rope_local_theta`.

New to-dos from S06, by session:

1. S07 (engine), the sizes and the lengths (done in S07, D4 and D5; the policy still always
   has chunked prefill on, D10):
   - Resolve `max_model_len` before `SchedulerPolicy.from_engine_config(cfg)`: it raises
     `ValueError` when `cfg.max_model_len` is None. Decide it on purpose (see S04 to-do 2:
     `ModelConfig.max_position_embeddings` is the checkpoint's field, not necessarily the
     context length). `enable_chunked_prefill` is not an `EngineConfig` field, so the policy
     built from a config always has it on; decide whether to expose it.
   - Drop the reference engine's own `prompt >= max_model_len` check. `add_sequence` raises
     `RequestTooLargeError` (a `ValueError`) for a request that can never run, and that
     replaces it.
   - `Sequence` lives in `nanoserve/scheduler/request.py` and the roadmap's cross-session list
     names it under `nanoserve.scheduler`, while the S07 row lists `engine/sequence.py`. Decide in
     the S07 plan (a re-export is the cheap option); do not fork the class.
2. S07 (engine), stopping (done in S07, D3, D6, and D7):
   - Widen `Sequence.check_stop` to the EOS list. Today it takes `eos_token_id: int | None`; the
     engine has `model.config.eos_token_ids` (`[151645, 151643]` for Qwen3-0.6B, `[1, 106]` for
     Gemma 3 1B). `test_stops_on_any_eos_id` is the gate. The sampler and the scheduler do not
     look at the EOS list at all.
   - Call `scheduler.free_finished(seq)` for every finished sequence right after `check_stop`
     returns True. A finished sequence left in `running` makes the next `schedule()` raise
     `RuntimeError`.
   - Read `seq.will_sample_this_step()` before `advance_computed()` (it is computed from the
     scheduled range); `FakeEngine.step` in `tests/scheduler_helpers.py` is the step protocol
     in code.
   - `Sequence.append_output_token` does not validate. Pass plain ints (`.item()` or
     `.tolist()` on the sampler's tensor), not tensors or numpy integers.
   - `Sequence.reset_for_recompute` does not refuse a finished sequence; only the scheduler's
     preemption calls it, so the engine should not.
   - Do not read `SchedulerOutput.num_prefill` and `num_decode` as phase counts: they classify
     by chunk length (a one-token prompt's prefill, and the last one-token chunk of a chunked
     prompt, count as decode). Count phases from the sequences if a metric needs them.
3. S07 (engine), aborts (done in S07, `LLMEngine.abort_request`): `Scheduler.abort(request_id)`
   returns a bool and must be applied between steps, never while a step is in flight (queue
   aborts from the server and apply them at the top of the loop). It returns False for a
   sequence that is finished but not yet freed; such a sequence needs `free_finished`. Release
   the request's generator on abort too (below).
4. S07 (engine), the sampler wiring (done in S07, `EngineGenerators` and D8; the contract was
   `EngineGenerators` and `test_engine_wiring_example` in `tests/test_sampler.py`):
   - Build the engine generator with `make_generator(config.seed, device)`, with no truthiness
     test on the seed (0 is a seed), and share it among the unseeded rows.
   - A request with `params.seed is not None` gets its own generator, created once with
     `make_generator(params.seed, device)` and cached for the request's life, never rebuilt per
     step (that would repeat the first draw). Release it when the request finishes AND when it
     is aborted: request ids are reusable once `free_finished` or `abort` has run, so a stale
     cache entry would hand a new request with the same id the old one's stream.
   - Every sampling row carries a generator unless it is greedy (`sample` raises `ValueError`
     for a non-greedy row with `None`); a greedy row may carry `None`.
   - Pass `compute_logits` output straight in (float32, float16, or bfloat16 are accepted; any
     other dtype raises), with one logits row per scheduled sequence that samples, in the same
     order as the `SamplingParams` given to `build_sampling_metadata`.
   - `sample` raises `ValueError` on a non-finite logits row (no random numbers are consumed).
     Convert it into an engine error: it means the model step produced NaN or infinity, and the
     engine should fail that step or its requests, not return a token.
   - Any seeded-reproducibility test at engine level must say "given the same logits row" (risk
     13), and golden ids stay per device and dtype (S04 to-do 2).
5. S08 (server), done in S08: map `RequestTooLargeError` (a `ValueError`) to HTTP 400 with the other
   validation errors; its message names the request, the quantity, the limit, and which of the
   three checks fired (the server wraps it as `InvalidRequestError`, keeping the message).
6. S09 and S13 (bench, profile): measure the preempt and re-admit waste (risk 12) before
   changing it. Count preemptions (`SchedulerOutput.num_preempted`) and the prefill tokens
   computed and then discarded on the bench workloads; the reviewer's repro wasted 40 prefill
   tokens over 5 preemptions on a pool of 4 blocks. The options are a Phase A clamp that
   shrinks a non-oldest sequence's chunk to the free blocks, or a small free-block watermark in
   Phase B; either changes the liveness-critical algorithm, so re-run the fuzz and the
   random-workload test. S09 also compares sampling against vLLM: top-k is applied before top-p
   here, as in Hugging Face and vLLM.
7. S13 (profile): the sampler reads the checks back with `meta.is_greedy.tolist()` and four
   `bool(...)` reductions per call (up to five device-to-host reads on a GPU), builds one index
   tensor per generator group, and runs one pipeline and one `multinomial` per group, so its
   cost grows with the number of distinct generators in a step. Fold the finiteness checks into
   one reduction if the profile shows it.
8. S10 (CUDA): the sampler tests run on CPU and MPS only. Add a `cuda` parameter to the `device`
   fixture of `tests/test_sampler.py` (the tolerance tables `TEMP_TOL`, `TOPK_TOL`, `TOPP_TOL`,
   and `THIRDS_TOL` are keyed `cpu` and `mps`, so a `cuda` key is needed, measured per S04 plan rule
   R11), and
   check that the FP16 logits path and a CUDA generator behave as on MPS.
9. S18 (prefix caching, speculative decoding, copy-on-write):
   - Admission rule (b) uses `P + M - 1` tokens because the last sampled token's KV is never
     written (`Scheduler.worst_case_blocks`, `check_admissible`). Anything that writes that
     token's KV (speculative decoding, S18's copy-on-write extra block) must revisit it.
   - Phase B's inline arithmetic `_ceil_div(chunk, block_size) > num_free_blocks`, and the
     fresh `BlockTable` it creates, assume a sequence with no resident blocks. Prefix or shared
     blocks change it (there is a comment in `schedule()`); `blocks_needed_to_add` also still
     does not count a shared partial tail (S03 to-do 4).
10. Cleanup, any session that touches these files:
    - The random-workload test's tokens come from `default_sample_token`, which uses
      `seq.seq_id`, and `seq_id` comes from a process-wide counter. Stop hits and preemption
      counts (about 170 to 180 over 400 seeds) therefore vary with test order, and a failing
      seed may not reproduce when run alone. Use a per-case index instead. The aggregate
      assertions are not at risk.
    - `tests/test_scheduler_schedule.py` is 853 lines and `tests/test_sampler.py` is 1067 lines
      for 246 lines of sampler code (PR #47 finding 7). Split the first (the random-workload
      test could have its own file) and merge the overlapping sampler tests when next touched.
    - The upper bound of the temperature clamp in `sample` (`_FP32_MAX`) is unreachable now and
      can go; `_MIN_TEMPERATURE` could become `torch.finfo(torch.float32).tiny` (PR #47
      finding 6, deferred by ruling).
    - `SchedulerPolicy` accepts a `max_num_batched_tokens` below `block_size`, which
      `EngineConfig` rejects; the policy docstring does not say so.
    - Two cosmetic nits from the PR #46 re-review: a 112-character test comment, and one
      assertion repeated per parametrized field in `test_policy_is_immutable`.
    - The per-task minor lists are in the session ledger (`.superpowers/sdd/`, not committed).

Earlier to-dos that S06 resolved: S02 to-do 2 (the seed part), S03 to-do 1 (`OutOfBlocksError`
handling), the S06 items of the earlier Next-session list (oversize requests are rejected at
admission by `RequestTooLargeError`, `test_oversize_request_rejected`; there is no swap
preemption mode, and `preemption_mode="swap"` raises in both `EngineConfig` and
`SchedulerPolicy`), and S05 to-do 1 (nothing was needed).

New to-dos from S07, by session:

1. S08 (server and `AsyncEngine`), done in S08 except where "Earlier to-dos that S08 resolved"
   says otherwise (the bullets are kept as they were written at the end of S07):
   - Build `AsyncEngine` (S07 decision D2): the engine thread, the queue of adds and aborts that
     is applied between steps (never during one), and `test_disconnect_frees_blocks`. An abort
     must also drop the request's generator and processor state, which `abort_request` does.
   - Map the `ValueError`s of `add_request` and `RequestTooLargeError` to HTTP 400 (S06 to-do 5;
     the interface list above names every case), and the chat-template `ValueError` too.
   - `chat_template_kwargs` and `enable_thinking`: `LLM.chat` applies the template without
     `enable_thinking`, so on Qwen3 the answer can start with visible `<think>` text and run out
     of `max_tokens` before any answer (the final review's finding 5; only the docstring says so
     now). The golden chat case avoids it with `/no_think`.
   - `EngineError.texts` (final review minor 4, deferred by ruling): `LLM.generate` raises
     `EngineError` after the other requests finish, and the finished texts are lost, so in a
     batch of 100 prompts one non-finite row costs 99 texts. Attach the per-prompt texts (None
     for a failed prompt) when S08 settles the exception's shape. The server streams per request
     and does not lose them.
   - `EngineError` is also what `step()` raises for an empty schedule with work queued (a
     scheduler bug, after which the engine is not reusable), while an error finish leaves the
     engine usable. The server should tell the two apart; a split into two types is the option.
   - A token that ends a request (EOS or a stop token id) is not decoded into the text (D7). This
     was reported to match OpenAI and vLLM and is not verified here: S11's text diffs must watch
     it.
   - Stop strings are searched over a whole released detokenizer chunk and the leftmost start
     wins, so around incomplete UTF-8 a stop string that starts early beats one that starts later
     but ends first (the `OutputProcessor` docstring says so). `fail()` emits no held text (see
     the S07 rulings), so a request that ends with `"error"` shows none of its held near-miss.
   - Both S02 detokenizer items were left alone on purpose: the cap on a held window of lone
     continuation bytes or a literal U+FFFD (a stream of such tokens stalls and costs quadratic
     time, and a stop string inside a held run cannot match before the flush), and a token-id
     prompt that ends mid-glyph (reachable from `add_request(prompt_token_ids=...)` and from a
     `/v1/completions` that accepts ids).
   - `import nanoserve` now takes about 1.35 s (about 0.44 s of it `transformers` and about 0.63
     s `torch`, a Task 8 reviewer's measurement), because `nanoserve/__init__.py` imports the
     engine. A lazy module `__getattr__` is the option if the server or the CLI start-up cares.
   - `LLM.generate` steps the engine until it is idle, so it also runs requests added through
     `llm.engine` and drops their outputs (the docstring says so). The server should not share
     one engine with an `LLM.generate` caller.
   - `enable_chunked_prefill` is not exposed (D10), and the engine seed defaults to 0, so
     `SamplingParams()` samples at temperature 1.0 and repeats per process (D12).
2. S09 (bench):
   - `log_step` (DEBUG) carries `num_scheduled`, `num_batched_tokens`, `num_sampled`,
     `num_finished`, `num_preempted`, `num_waiting`, `num_running`, and `num_free_blocks`, all
     Python ints; it has no phase counts (S06 to-do 2). Count preemptions from `num_preempted`
     and measure the S06 re-admit waste (risk 12) before changing it.
   - On CPU and MPS the KV pool is sized from the constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB),
     scaled by `gpu_memory_utilization`: a chosen number, not a measurement of free memory. A
     benchmark row must record `num_kv_blocks` (the `engine_ready` log has it, with
     `kv_budget_bytes`), and a long request can fail with a pool-size `RequestTooLargeError`
     below `max_model_len`.
   - The runner rebuilds each running sequence's whole context slot list in Python every step
     (see S13).
3. S10 (CUDA, Triton):
   - The CUDA branch of `_free_kv_bytes` (`torch.cuda.mem_get_info()[0]`) is tested only with a
     monkeypatch (`tests/test_engine_setup.py`); nothing ran on a GPU. Check it on the T4, along
     with the engine and sampler paths on CUDA (the sampler tests have no `cuda` parameter, S06
     to-do 8).
   - `ModelRunner` passes no `block_tables` and no `seq_lens` to `model.forward`, because the
     reference backend ignores them; the Triton kernel needs them, so S10 adds them to the
     runner (S04 to-do 3).
   - `hf_greedy_ids` (in `scripts/record_golden.py` and in `tests/engine_helpers.py`) and every
     gate run on CPU FP32 only. The golden files cover CPU FP32 and MPS BF16; the T4 would be
     FP16 (S02 to-do 6) and needs its own recording or its own rule. Nothing decides it yet.
   - `nanoserve.engine` and the tests were run on the Mac only: CUDA was not run in S07.
4. S13 (profile):
   - Python cost of the runner: it rebuilds each sequence's whole context slot list every step
     (`block_table.slots_for_range(0, end)`), 0.41 ms per 2048-token context in a Task 5
     reviewer's measurement (about 26 ms per step at 64 such contexts, an extrapolation, not a
     measurement). Cache the slots per sequence or build them with tensor ops.
   - `sample` already reads back its checks per call (S06 to-do 7) and `step` adds a
     `.tolist()` of the sampled ids; the final review counted the syncs in `sampler._validate`.
5. S18 (prefix caching):
   - The runner builds `context_slots` from position 0 (`slots_for_range(0, end)`), the same
     assumption as S05 to-do 4. A sequence that shares or skips a prefix, or a block freed
     outside the window, needs a position offset in the metadata and a change in the runner.
6. Deferred minors from the S07 reviews (the per-task lists are in the session ledger under
   `.superpowers/sdd/`, not committed). Final review minors 7 and 8:
   - Minor 7, by ruling not fixed: a held near-miss (for example `"ST"` of the stop `"STOP"`) is
     not emitted when a request ends with an error, because `fail()` returns an error and no
     text. The plan's Review Focus 1 wording ("emitted when the request ends") holds for stop,
     EOS, and length only. A caller sees a truncated prefix if it kept the earlier deltas.
   - Minor 8: the `REJECTED` table in `tests/test_engine_setup.py` has no case where prompt plus
     `max_tokens` exceeds `max_model_len` with a pool large enough (the scheduler tests cover
     that path); `test_gemma_prompts_have_one_bos` and the CI-safe
     `test_gemma_golden_prompts_start_with_one_bos_id` overlap;
     `test_step_logs_python_ints_at_debug` and `test_log_step_does_not_sync` both check that the
     DEBUG payload is plain ints.
   - From the re-review (optional): `test_tight_pool_preempts_and_finishes_without_leaks` reads
     the private `engine.generators._per_request` (recording `num_cached` inside the spy would
     avoid it); the `write_tiny_engine_checkpoint` docstring omits that ids 0 and 1 are always
     special; the `LLM` docstring's dtype sentence could say "CPU is always FP32".
   - From the task reviews, never fixed: `Sequence.check_stop` rebuilds its EOS set on every call
     and accepts negative EOS ids (Task 1); `from_context_slots` does not compare the full device
     (a CUDA index mismatch), raises `AttributeError` for a non-tensor entry, and has docstring
     wording left (Task 2); the MPS order test's exact-0 rests on a mixed-step measurement by
     analogy (Task 5); the Qwen3 HF-oracle prompt `r2` sits at exactly 6 distinct tokens, the
     asserted minimum (Task 7); `_is_int` is imported from `nanoserve/config.py` by
     `engine/sequence.py` (risk 10).

Earlier to-dos that S07 resolved: S02 to-do 2 (the `stop_token_ids` part: ids at or above the
vocabulary size raise in `add_request`, D6), S02 to-do 3 (`log_step` guarded by `isEnabledFor`,
`finished=True` or `flush()` on every finish path, text built from the deltas; the held-window cap
and the mid-glyph prompt stay open, above), S03 to-do 2 (`compute_num_kv_blocks` in the
constructor, D5), S03 to-do 3 (`AttentionMetadata.from_context_slots`, used by `ModelRunner`),
S04 to-do 2 (`ModelRunner`; the stop ids come from `model_config.eos_token_ids`; `max_model_len`
is decided, D4; the model is loaded once), S05 to-do 2 (Gemma's BOS is not doubled and golden
tests check it; the Gemma stream is built from deltas), and S06 to-dos 1 to 4 (the sizes and
lengths, stopping, aborts, and the sampler wiring: `LLMEngine` and `EngineGenerators`). S06 to-do
5 and the S02 to-do 4 move to S08 (above).

New to-dos from S08, by session:

1. Candidate fix applied; confirm in CI (see "S08 follow-ups": 10 consecutive first-attempt green
   `test` jobs). The oracle now projects only the sampling rows and the tolerance stays 0. If the
   flake still shows in CI after that change, do what follows. Next session that
   touches `tests/test_model_runner.py` (S10 adds `block_tables` and `seq_lens`
   to the runner, so probably S10; earlier if the flake bites again): replace the exact
   `torch.equal`
   of `test_runner_matches_paged_runner_and_hf` on CPU by a bound measured on the CI platform (risk
   17). Measure first, on the ubuntu runner (for example by printing the difference in a CI run;
   7.15e-7 and 9.54e-7 are what the three failed runs saw), set the tolerance to the smallest
   one-digit
   number at least 10 times larger (S04 plan rule R11), and record the measurement in the
   comment. Do not loosen
   by guess, and keep `torch.equal` where the Mac measures 0 if the test can tell the platforms
   apart. Open an issue first if Sourav wants one (none exists).
2. S09 (bench): the client and the server.
   - The bench client reads the model name from `GET /v1/models` (risk 19), never from a flag
     default, and checks liveness with `GET /health`, not `/v1/models` (which stayed 200 after the
     engine died until the "S08 follow-ups" change made it 503; `/health` is still the probe). It
     must not send fields the server rejects (`n`, `logprobs`, penalties, and so
     on;
     see D8). It should set `temperature`, `max_tokens`, and (for fixed-length outputs)
     `ignore_eos` explicitly, because the server defaults are temperature 1.0 and `max_tokens`
     128.
   - Token counts come from `usage` (`stream_options.include_usage`), never from the number of SSE
     chunks: a chunk is sent only when its text is non-empty or it is the request's last, so a
     held stop-string prefix or an incomplete UTF-8 byte sequence produces no chunk for that token.
     `completion_tokens` includes the token that ended the request.
   - Time to first token is the arrival of the first chunk of a stream. For completions a chunk is
     sent only when there is text (or the request ends), so an output whose first token is held
     back arrives later; for chat the role rides on the first chunk sent, so a role-only chunk
     never fires early (D10).
   - `/health` returns `status` and `model` only. S09 adds KV utilisation and the environment
     stamp (design row #12, issue #13). D2 forbids reading engine state from the event loop, so
     S09 needs a way for the engine thread to publish it (a new command, or a snapshot the thread
     updates after each step); that is the plan's decision. `ENV_STAMP_KEYS` and `env_stamp()`
     exist (S02) and S02 to-do 5 (`git_commit`) is S09's too.
   - The request `seed` and the wording "given the same logits row" (risk 13): requests with
     `seed` null share the engine's stream (engine seed 0), so a benchmark's sampled text is not
     reproducible across concurrency levels; use `temperature: 0` where text must be compared.
   - The server binds 127.0.0.1 by default and has no authentication; the benchmark client and
     server on one Mac need nothing else. Docker, Kaggle, and Modal runs (S10, S11) need
     `HOST=0.0.0.0` (or `--host 0.0.0.0` to `examples/serve.py`).
   - Risk 18: do not send a huge prompt or a long prompt list; one submit tokenizes a whole list on
     the engine thread and stalls the other streams.
   - The `engine_ready` INFO log carries `num_kv_blocks` and `kv_budget_bytes`; a benchmark row
     must record them (S07 to-do 2). The hand run of the README (Qwen3-0.6B, MPS, bfloat16,
     defaults) logged 1053 KV blocks and `max_model_len` 40960.
3. S10 (CUDA, Kaggle): the CUDA smoke (design row #11 says MPS and CUDA) was deferred here (D13).
   `scripts/smoke.sh` is device-agnostic; on a host without `uv` run it as `PYTHON=python bash
   scripts/smoke.sh` (the `make` targets go through `uv run bash`). Remember `HOST=0.0.0.0` if the
   client is on another machine, and S02 to-do 6 (pass `dtype=torch.float16` on the T4). The
   server and `AsyncEngine` were run on the Mac only: CUDA was not run in S08.
4. S11 (container, Modal, vLLM): the server needs `HOST=0.0.0.0` in a container; S07 D7's note
   stands (a token that ends a request is not decoded into the text; reported to match OpenAI and
   vLLM, not verified here, so S11's text diffs must watch it); vLLM's request fields that
   nanoserve rejects (D8) must stay out of the shared sweep.
5. S13 (profile): the engine thread posts one `call_soon_threadsafe` per group per step and
   tokenizes on the engine thread; neither was measured in S08 (the only prompt-cost number is the
   reviewer's tokenizer measurement in risk 18). Profile them with the rest.
6. S18 and S20 (hardening): bounds on the list length, prompt size, and body size, a bounded queue
   with 503 backpressure, request timeouts, graceful drain, JSON request logs, and Prometheus
   metrics were kept out of S08 on purpose (plan constraint and R9). The held-U+FFFD window cap
   (S02 to-do 3 and S07 to-do 1) is S18's too, and a token-id prompt endpoint would reopen the
   "prompt ends mid-glyph" item, so do not add one without it.
7. Cleanup, any session that touches these files:
   - The nits of risk 26 and Task 3 minor 12.
   - `anyio` and `jinja2` are imported directly by `nanoserve/server/api.py` and
     `nanoserve/engine/async_engine.py` but are not in `pyproject.toml` (they come with starlette,
     torch, and transformers; R9). Declare them if the lock ever changes for another reason.
   - `examples/serve.py` and `api.main` read `PORT` with `int(...)`, so a non-numeric `PORT`
     raises while building the parser or starting; left alone on purpose (Task 12a).
   - DONE in the "S08 follow-ups" change: `GET /v1/models` answered 200 after the engine died or
     stopped, while `/health` and the submit routes answer 503; `list_models` now checks
     `async_engine.is_alive`, with `test_models_503_when_engine_dead_or_stopped` next to
     `test_health_503_when_engine_dead` (found in the PR #53 review, not done in S08).
   - `tests/test_server_disconnect.py` keeps its own `P11`, `P5`, `COMPLETIONS`, and `comp`.
   - The optional offline Hub-id smoke test was skipped (Task 12a); the Hub-id default of `make
     smoke` was not run by hand in S08 (risk 26; run in the "S08 follow-ups" change, it passes).
8. The S07 to-dos for S09 and S10 that S08 did not touch stay as they are (see "New to-dos from
   S07"); S06 to-do 6 (measure the preempt and re-admit waste, risk 12) is S09's.

Earlier to-dos that S08 resolved:

- S02 to-do 4 (a tokenizer without a chat template, or a template that raises, is HTTP 400): the
  jinja `TemplateError` and the transformers `ValueError` are wrapped as `InvalidRequestError` on
  the engine thread (D3, D7, D8).
- S06 to-do 5 (`RequestTooLargeError` is HTTP 400): `test_oversize_is_400_even_when_streaming`,
  and the 400 comes back as a JSON body before any SSE byte.
- S07 to-do 1 (the S08 list), by bullet: `AsyncEngine` is built (the engine thread, the queue of
  adds and aborts applied between steps, `test_disconnect_frees_blocks`; an abort drops the
  request's generator and processor state through `abort_request`); the `ValueError`s of
  `add_request` and `RequestTooLargeError` and the chat-template errors map to 400;
  `chat_template_kwargs` and `enable_thinking` exist (`LLM.chat` and the server; the server's
  default still passes none, so Qwen3 thinks unless the client turns it off, which the README says);
  `EngineError.texts` exists; the `EngineError` split is answered (none
  is needed: `step()` never raises for an error finish, D5); the token-id prompt item is closed by
  non-exposure (token-id prompts are rejected, D8). Left on purpose, still open: the held-window
  cap for U+FFFD (D11), the lazy `import nanoserve` (about 1.35 s; D11), the `LLM.generate` steps
  everything caveat (the server never shares an engine with `LLM.generate`), the leftmost stop
  string rule, `fail()` emitting no held text, and the unverified "the ending token's text is not
  decoded" claim (S11). `enable_chunked_prefill` is still not exposed and the engine seed is 0;
  the server's defaults are chosen on purpose (D6).
- The two S02 detokenizer items that S07 deferred stay deferred (see D11).
- Still flagged for Sourav (not resolved): R1 (b) of the S06 plan (see the S06 decisions).

New to-dos from S09, by session:

1. This PR (status as of this close-out):
   - The double-signal orphan (risk 31): fixed in this PR by `9481a5c` (the S09 evidence has the
     change and its tests).
   - The README per-point table printed goodput with one decimal (0.0, 0.1, 0.2 for the real run),
     which hid 0.041. Fixed in this PR by `6561bb4`: the per-point table prints goodput with 3
     decimals (`tests/fixtures/bench/expected_results.md` and `tests/test_report.py` changed with
     it).
   - The unresolved nit from the PR #56 re-review: a run on an unverified dataset still names the
     dataset and file in `workload`; `workload.verified` is false and says so.
2. S10 (CUDA, Kaggle): nothing new is required from S09. Notes that help:
   - `python -m bench.run_ours --serve` starts the server and the client on one host, so a Kaggle
     sweep needs no `HOST=0.0.0.0`; that is needed only when the client is on another machine (a
     container, a Modal function calling out), as in S08's to-do 3.
   - A Kaggle notebook copy of the repository has no `.git`, so `env.git_commit` would be `null`:
     set `NANOSERVE_GIT_COMMIT` from the host's checkout (the mechanism of S02 to-do 5, now built;
     `git_dirty` is then `null`).
   - The env stamp is taken on the server, once at startup, so the CUDA context opens there and not
     in the client (D5). `engine_info` stamps `attention_backend`, so a Triton run says so in its
     JSON with no change to `/health`. Kaggle numbers are never the headline (design section 3).
   - The open-file check reads the process's soft limit; a Linux host can differ from the Mac
     (`ulimit -n`).
3. S11 (container, Modal, vLLM, baseline results):
   - Write `bench/run_vllm.py` so it drives the same `bench.harness` client and `bench.sweep`
     writer, with `engine` set to `vllm`. vLLM's `/health` answers 200 with an empty body, which
     `read_health` reads as `{}`; `kv`, `engine` and `env` are then `null` and the report labels the
     hardware "unknown", and `headline_ratio` refuses two unknown hardware labels. `run_sweep` reads
     the stamp only from `/health` (a reading of the code), so S11 needs a way to supply the stamp
     and the hardware label for vLLM, for example from the Modal runner. The request fields (D7) are
     accepted by vLLM.
   - Add the fixed-length workload (`bench/workloads/fixed_len.py`, D11), the throughput against p95
     TTFT plot (`plot.py`), and `docs/RESULTS.md` with its published rows cited (`FACTS.md` rule: a
     published figure carries its source URL, hardware and model); update the repo description (risk
     8) when a measured A100 result exists.
   - Point checkpointing and a resume flag (risk 28) before the Modal run; the timeout (risk 29);
     `NANOSERVE_GIT_COMMIT` in the image; `HOST=0.0.0.0` in the container.
   - vLLM runs with prefix caching on: the harness gives every point its own disjoint slice of the
     sample (D6), so no prompt is sent twice in a run and vLLM gets no cache hits from repeats; keep
     that in the vLLM runner.
   - The ratio's comparability rules are `headline_ratio`'s (hardware, `workload_sha256`, SLO,
     request, rates, seed, warmup, model label, dtype); the Mac row can never be compared with an
     A100 row (different hardware), so the ratio needs both engines on the same A100 with the same
     sample. Add `client_settings` to the check or use the same timeout (risk 29). The workload hash
     covers the prompts and `max_tokens`, so both engines must tokenize with the same tokenizer (the
     served model's).
   - Text comparisons must stay greedy: the sampler differences against vLLM v0.34.0 (S09 evidence)
     are in top-k ties, top-p rounding, the temperature floor and the RNG. S07 D7's note also stands
     (the ending token is not decoded into the text).
   - Replace the roadmap's cross-session `bench` line (`compute_metrics`, the old schema) with the
     frozen interfaces above, and the "S11 (A100)" placeholder rows with measured ones.
4. S13 (profile): profile the batch scaling first (risk 27: TPOT 28.5 to 35.3 ms at 4 to 5 running,
   5106.649 ms at 93), with the sampler and runner items already listed (S06 to-do 7, S07 to-do 4),
   then use the S09 preemption counts (4 preemptions, 883 discarded tokens at the overloaded point,
   0 elsewhere) as the baseline for the risk 12 decision. `EngineStats` and the bench JSON carry the
   counters; `log_step` carries `num_discarded_tokens`.
5. S18 and S20: S18's prefix sharing makes `EngineStats.kv_slot_utilization` wrong unless it becomes
   reference-count aware (risk in the `stats()` comment; S06 to-do 9 lists the other admission
   assumptions). S20's `/metrics` can read `AsyncEngine.stats` (no new engine access); `/health` now
   carries the stamp and the stats, and the readiness split and backpressure stay S18 and S20.
6. Cleanup, any session that touches these files: the nit above. The ledger's cleanup list was taken
   by the cleanup pass `53aff56`; the ledger does not record what that pass left, so check the
   ledger before relying on this.

Earlier to-dos that S09 resolved:

- S02 to-do 5 (`git_commit` in the env stamp, with a way to pass it in): `ENV_STAMP_KEYS` ends with
  `git_commit` and `git_dirty`, `NANOSERVE_GIT_COMMIT` passes it in, and the "exactly those keys"
  line is amended (Interfaces, S09).
- S06 to-do 6 (measure the preempt and re-admit waste, and compare sampling with vLLM): counted
  (`SchedulerOutput.num_discarded_tokens`, `EngineStats`, the point deltas): 4 preemptions and 883
  discarded tokens at the inf point, 0 at the three paced points; the sampler order was compared
  with vLLM v0.34.0 (S09 evidence). Whether to change the scheduler (a Phase A clamp or a watermark)
  stays open for S13; nothing was changed.
- S07 to-do 2 (bench items): `log_step` carries Python ints only (and now `num_discarded_tokens`);
  `num_kv_blocks` and `kv_budget_bytes` are recorded in every results file (`server.engine`). The
  runner's Python slot rebuild stays S13's.
- S08 to-do 2 (the bench client and server): the client reads the model name from `/v1/models`,
  probes liveness with `/health`, sends only the D7 fields, takes token counts from `usage`, sets
  `temperature`, `max_tokens` and `ignore_eos` explicitly, uses greedy decoding for reproducible
  text, and never sends a large prompt (the sample filters prompts above 1024 tokens); `/health`
  returns the KV state and the stamp.
- Still open from S08: the flaky `test_runner_matches_paged_runner_and_hf` confirmation (S08 to-do
  1; S09 did not track the 10-first-attempt rule, and its one red `test` run failed in `test_sweep`,
  not in that test), S08 to-dos 3 to 6 and 8, and R1 (b) of the S06 plan, still flagged for Sourav.

New to-dos from S10, by session:

1. S11 (container, Modal, vLLM, baseline results):
   - The Triton backend is untested outside the T4. The kernel runs bfloat16 through the same code
     but only float16 and float32 were run (D11): the first A100 run is the first BF16 CUDA run, so
     run `make kaggle-cuda`'s selection on Modal (or in the container) in bfloat16 before the
     benchmark trusts it, and pass `NANOSERVE_ATTENTION_BACKEND=triton` where the benchmark means
     the kernel (the stamp's `engine.attention_backend` says which backend ran).
   - A Modal or Docker image needs the same torch story as Kaggle (risk 1): `uv.lock` resolves a
     `+cpu` torch on Linux, so the image installs the CUDA build explicitly, and the `triton`
     extra, and sets `TRITON_DEFAULT_FP_FUSION=1` (Ruling K2) and `NANOSERVE_REQUIRE_CUDA=1` for
     its CUDA test run. `scripts/kaggle_run.py`'s `run.py` shows the sequence that worked
     (`uv export --frozen --extra dev --extra triton --no-hashes --no-emit-project`, the torch line
     removed, `--no-sources --no-deps -e .`, then the pinned torch).
   - Set `NANOSERVE_GIT_COMMIT` in the image, as in S09's to-do.
   - Do not run the benchmark on Kaggle: the bench marker is S13's and T4 numbers are never the
     headline.
2. S13 (profile, tensorized batch prep): the Kaggle marker for the benchmark (`bench`, refused
   today) arrives with each v0.2 PR's T4 before and after. The kernel's per-step costs are not
   timed anywhere (S10 measured correctness, not speed); the register figures and the lack of
   spills at block size 16 are in the S10 evidence. Risk 40 is a kernel question for S14.
3. S14 (fast attention backends): `paged_attention_triton` falls back to the reference for any step
   with a prefill row, so a prefill kernel is S14's; the dispatch method `PagedCausalLM._attention`
   and `_check_attention_backend` are the places a third backend name is added (the config's
   `_ATTENTION_BACKENDS` tuple holds `("reference", "triton")`).
4. S15 (CUDA graphs): the runner builds `block_tables` and `seq_lens` as fresh int32 tensors every
   step (one host-to-device copy each); a captured graph needs persistent buffers.
5. Cleanup, any session that touches these files: risks 36 to 44 above; the plan's Outcome note
   lists what changed from the plan.

Earlier to-dos that S10 resolved:

- Risk 1 (GPU hosts got a CPU torch and cuda tests skipped silently): resolved for Kaggle. The
  kernel installs the lock's packages and then `torch==2.15.0` from the cu132 index, checks the
  build, and runs with `NANOSERVE_REQUIRE_CUDA=1`. It stays open for S11's Modal and container
  images (to-do 1 above), which must do the same.
- Risk 4 (issue-body polish): narrowed. The plan covers `scripts/kaggle_run.py` (Task 1), and
  Sourav asked for issue #16 to be edited when PR #59 opened ("open PR 1 now and edit the issue");
  this close-out did not re-read the issue body. The other items (#20, #25, #17 and #18, #26) are
  unchanged and not re-checked.
- Risk 14 (the sampler and scheduler ran on CPU and MPS only): narrowed. The sampler tests' `device`
  fixture has a `cuda` parameter and the tolerance tables have measured `cuda` keys (S10 evidence);
  the engine and scheduler ran on the T4 through the engine tests (125 launches and one mixed step
  per tiny model). Multi-GPU use stays out of scope (risk 11).
- S02 to-do 6 (pass `dtype=torch.float16`, add the `cuda` twin of `test_import_without_triton`):
  done (`tests/test_imports.py`; the twin checks `torch.cuda.is_initialized()` and that `triton` is
  not in `sys.modules`).
- S04 to-do 3 and S05 to-do 3 (`attention_backend="triton"` and `paged_attention_triton`'s window
  rule): done (Interfaces, S10).
- S04 to-do 8 ("S10 measures the T4 (FP16)"): done, `HF_FP16_TOL` (S10 evidence).
- S06 to-do 8 (a `cuda` sampler parameter and measured tolerances): done.
- S07 to-do 3 (the T4 goldens, `ModelRunner` passing `block_tables` and `seq_lens`, the CUDA branch
  of `_free_kv_bytes`): the goldens and the runner change are done; the `cuda` engine tests record
  `measure_cuda_free_kv_bytes` and `measure_cuda_pool_blocks` on the T4 (the values are in the
  `cuda` run's `junit.xml`, not copied here).
- S08 to-do 3 (the CUDA smoke): done, `make kaggle-smoke` ran the tiny smoke on CUDA with the Triton
  backend (exit 0). The smoke on a real model on CUDA stays for S11.
- Still open: S08 to-do 1 (risk 17, the flaky `test_runner_matches_paged_runner_and_hf`; S10 changed
  `tests/test_model_runner.py` and did not need to touch the bound).

New to-dos from S11, by session:

1. S12 (docs, figures, explainer media, release v0.1.0):
   - The `v0.1.0` tag and release (with MP4s) are S12's; S11 made no tag (Sourav: "please proceed
     with your recommendations", 2027-01-02). Issue #18's text says "Tag `v0.1.0` follows this
     issue"; issue #17's acceptance criteria say the release is published with MP4s. Ask Sourav
     before tagging.
   - Every number in `docs/ARCHITECTURE.md`, the figures and the release notes comes from
     `docs/RESULTS.md`, the JSON or this file, and the headline carries its bound: 9.0% and 6.7% are
     upper bounds for the sweep, because vLLM's best point is the highest rate swept. Do not state a
     cause for the gap: none is established.
   - `make results` owns `docs/figures/results.svg` (and `docs/RESULTS.md`); `gen_figures.py` writes
     `docs/figures/<stem>-<n>.png`, so they do not collide, but do not delete or hand-edit the SVG.
   - Decide about `docs/media/results-mac.gif` and its tape (risk 65), the "at equal p95 TTFT"
     template in `SPEC.md` and `FACTS.md`, and the README's hand-written paragraph after the
     results GIF (risk 65).
   - The link move (PR #58) is stale: see to-do 6.
2. S13 (profile first, tensorized batch preparation):
   - No cause for the throughput gap is established (no profile was taken). The A100 facts to start
     from, all from `docs/RESULTS.md` or the JSON: on ShareGPT, nanoserve's TPOT p50 is 30.4 ms at
     1 req/s (9 running at most), 82.1 ms at 4 req/s (64 running), 71.5 ms at 16 req/s and 51.1 ms at
     inf, against vLLM's 2.5 ms, 2.8 ms, 3.2 ms and 4.8 ms at the same rates; nanoserve's KV pool was
     used at most 5.9% and it had 0 preemptions at every point, so memory pressure is not what limits
     it on this workload. Risk 27 (the batch scaling seen on MPS) is the same question on a different
     machine; S13 profiles first, before changing anything.
   - The Kaggle `bench` marker stays refused; S13's own runs on Modal need Sourav's approval each time.
   - Pooled run-to-run variance is not measured: each point is one run of 100 requests with one seed
     (risk 35 stands), so the baseline has no error bar. Repeat runs cost money (a reported run was
     $1.1508 counted); ask first.
   - vLLM's throughput at the 2000 ms limit is not measured: its p95 TTFT was at most 382.8 ms at
     every rate, and its highest rate swept was `inf`, a burst of 100 requests that lasted 3.26 s
     (ShareGPT). To measure it, add finite rates above 16 req/s to the reported plan
     (`_PLAN_SETTINGS["reported"]` in `bench/modal_helpers.py`) and rerun.
   - The bfloat16 tolerances rest on one A100 visit (Ruling T7a). The first later A100 run of the
     `cuda` selection re-confirms them; retune by R11 if a maximum moved.
   - The preflight's `measures` field keeps only the last value per measurement name, so it can show
     0.0 where the junit files hold a nonzero maximum. Make it keep the maximum and the count per
     name (`parse_junit_measures` and `self.measures.update(...)` in `bench/modal_app.py`), and read
     the junit files until then.
3. S19 (consolidated A100 run; tag v0.2.0) and any later Modal use:
   - Read the Modal facts in the S11 evidence first. Every paid step is announced by name with its
     resources, estimate and hard maximum, and waits for Sourav; `--approved-usd` at least the
     entrypoint's estimate; run from a clean checkout of the commit on `origin`, with the profile
     `localforindia-10` (or the override in the README) and no token in the environment.
   - The $5 of S11 is counted in `~/.nanoserve/modal-ledger.json` ($2.0177 of it; remaining $2.9823).
     A new approval needs a decision about that file and about `DEFAULT_CAP_USD` (risk 49).
   - Render the Dockerfile offline (`scripts/render_modal_image.py`) before any image that changes
     (a changed `uv.lock` or `image_commands()` rebuilds it; the last build took 127.7 s).
   - In S11 the ledger's total ($2.0177) stayed above Modal's figure ($1.84 of Ephemeral Apps); read
     `modal billing` after each visit anyway (risk 50).
4. Container (a session with a CUDA Linux machine, or a Modal visit): the CUDA flavour of the
   Dockerfile and the `vllm/vllm-openai:v0.36.0` image have never been built or run (risk 64). Build
   and run both before the README says more than it does now.
5. Required checks (Sourav's action): add the `docker` job (PR #62) and the `results` job (PR #66) to
   the branch protection's required checks. Both ran green on PR #66 (all six checks).
6. Repository address: PR #58 ("docs: point links at the daharalabs organization") is open and stale.
   The repository is `dahara-ai-labs/nanoserve`; `origin` in this checkout, `scripts/readme_sync.REPO`
   and the README links still say `sourav-dhar/nanoserve`, which redirects. Redo the link move (close
   #58 and open a new PR) when Sourav wants it. Risk 38 is otherwise resolved.
7. Cleanup, any session that touches these files: risks 47 to 66.

Earlier to-dos that S11 resolved:

- Risk 1 (GPU hosts got a CPU torch): resolved for Modal. The image installs `uv export --frozen
  --extra dev --extra triton --no-hashes --no-emit-project` minus the torch lines, then torch 2.15.0
  from the cu132 index, and a build check asserts a CUDA build, `sm_80` and the version string;
  the preflight ran the CUDA tests with `NANOSERVE_REQUIRE_CUDA=1`. It stays open for the CUDA flavour
  of the Dockerfile, which was never built (risk 64).
- Risk 2 (vLLM is not in the lock): resolved. vLLM lives in its own venv in the Modal image
  (`vllm==0.36.0`, torch 2.14.0+cu130) and in the compose image `vllm/vllm-openai:v0.36.0`; the pins
  are in `bench/pins.py`, and the lock is unchanged.
- Risk 8 (the repository description): resolved on 2027-01-02 (Sourav's "please proceed with your
  recommendations"): the description states the measured result and its bound.
- Risk 28 (results written only at the end): resolved. Each point is written to a partial file as it
  finishes, `--resume` keeps the finished points of a comparable run, and the Modal function commits
  the Volume after every point.
- Risk 29 (the per-request timeout): resolved. `headline_ratio` compares `client_settings`; both
  engines ran with the same 600 s timeout; every point of the A100 run has 0 failed requests, so the
  timeout did not decide any point.
- Risk 32 (`sample_sharegpt` memory): narrowed. The Modal function had 32768 MiB and ran the
  ShareGPT sample without failing; the peak was not measured.
- Risk 38 (`REPO_URL` a constant): resolved for `scripts/kaggle_run.py` and `bench/modal_app.py`,
  which derive the clone URL from `origin` (`scripts/repo_url.py`). The link text in the README and
  `readme_sync.REPO` still awaits a new link PR (to-do 6).
- S02 to-do 7 (compare the Modal device name with `PINNED_BANDWIDTH_GBPS`): done. A test asserts that
  `EXPECTED_GPU_NAME` without its "NVIDIA " prefix is a key of `PINNED_BANDWIDTH_GBPS`, and the
  preflight read exactly `NVIDIA A100-SXM4-40GB`.
- S09 to-do 3 (the vLLM runner, the fixed-length workload, the plot, `docs/RESULTS.md`,
  checkpointing, the timeout, `HOST=0.0.0.0` in the container): done. `NANOSERVE_GIT_COMMIT` is a
  build arg of the Dockerfile and is deliberately not set on Modal (the clone's `.git` gives the
  commit and the clean flag). The roadmap's stale `bench` line got a note in this PR.
- S10 to-do 1 (bfloat16 on the A100, the CUDA torch in the image, the fusion flag, the backend
  variable): done; the tolerances are pinned (S11 evidence).
- Design section 3's "$2.10/h" and the design, roadmap and `.env.example` text that names the Modal
  profile `sanitdhar`: annotated in this PR (superseded on 2026-12-30 by `localforindia-10`).
- Still open: risk 4 (issue-body polish; this close-out did not re-read the issue bodies), risk 17
  (the flaky `test_runner_matches_paged_runner_and_hf`), and the to-dos of S12 onward above.

## Next session

S12: docs, figures and explainer media, then the `v0.1.0` release (roadmap row S12: `docs/ARCHITECTURE.md`,
`gen_figures.py`, `docs/figures/*`, `docs/media/scenes/*.py`; gates: every `[[fig:]]` embedded, Manim
GIFs for paged KV and continuous batching, release `v0.1.0` with MP4s; compute: the Mac). By the
row rule in "Design row to GitHub issue" it is issue #17, "[S12] Docs" (checked with `gh issue
view 17` on 2027-01-02: open; its acceptance criteria are figures render, every `[[fig:]]` has an
embedded image, links check, the Manim GIFs exist, and release `v0.1.0` is published with MP4s).
Design section 7 row 16 says each scene is kept as an HTML comment with the rendered image embedded
below it, sidenotes become blockquote notes, and figures render with Gemini when `GEMINI_API_KEY`
is available and otherwise are drawn by hand under the STYLE.md color grammar; design section 12
says the Manim scenes render to GIF inline in the README and MP4 on the GitHub release (the README
embeds the GIF and links the MP4). Expect one or two PRs; the S12 plan decides the split, as every
session since S02 has done.

First read this file, the S12 row of the roadmap, design section 7 row 16, section 12 (README and
media) and `STYLE.md` (the figure grammar and the writing voice), `FACTS.md` section 0, the to-dos
for S12 above (S11 to-do 1), the S11 evidence (the measured baseline and the Modal facts), risks 47
to 66, and `docs/RESULTS.md`. Then write the S12 plan with `superpowers:writing-plans`.

What S12 needs from S11 (verified in the merged code and in `docs/RESULTS.md` on 2027-01-02):

- The baseline exists and is generated. `docs/RESULTS.md` and `docs/figures/results.svg` come from
  `make results` (byte-identical on a re-run, checked in CI on Linux); the README results block comes
  from `scripts/readme_sync.py`. The four A100 JSON files in `bench/results/` are the source of every
  number. The headline: on ShareGPT nanoserve reached 9.0% of vLLM 0.36.0's output throughput under
  the same p95 TTFT limit of 2000 ms (539.0 tok/s at 16 req/s against 5982.1 tok/s at inf req/s);
  on the fixed-length workload 6.7% (918.0 against 13605.0). Both are upper bounds for the sweep
  (vLLM's best point is the highest rate swept), and no cause for the gap is established. Write
  exactly that, with the bound; do not explain the gap.
- The media that exist: `docs/media/results.gif` (the A100 headline, recorded by VHS from
  `docs/media/tapes/results.tape`), `docs/media/stream.gif` (S08), and the unreferenced
  `docs/media/results-mac.gif` with its tape (risk 65: keep or delete). `docs/figures/` holds only
  `results.svg`.
- No release exists and no tag. Sourav decided on 2027-01-02 that S12 owns `v0.1.0`; the release
  notes link the benchmark JSON and `docs/RESULTS.md` (design section 6, "Releases"). Ask Sourav
  before tagging or publishing, and before anything that costs money (Gemini figures with a key) or
  installs a toolchain (Manim, ffmpeg).
- `docs/HANDOFF.md` is long; S12 does not need to rewrite the S08 to S11 blocks.
- The repository is `dahara-ai-labs/nanoserve`; the README links still say `sourav-dhar/nanoserve`
  until a link PR lands (to-do 6). A "links check" gate in S12 will see the redirect.

Starting facts, verified and still true from S10 and S11:

- `attention_backend="triton"` works on a CUDA host with Triton (`NANOSERVE_ATTENTION_BACKEND=triton`,
  `NANOSERVE_DEVICE=cuda`); bfloat16 runs through it on the A100 (the tolerances are pinned from one
  visit); the T4 runs float16 and float32 and skips bfloat16 by capability.
- `make check` (lint, `make test`, `readme-check`, `results-check`) is the CPU gate: 3344 passed and 2
  skipped at this close-out. The Modal runner and the container files are covered by CPU tests that
  import the runner with a fake `modal`; no test calls Modal.
- Modal: profile `localforindia-10`, ledger `~/.nanoserve/modal-ledger.json` ($2.0177 counted of the
  $5 approved, remaining $2.9823), both Volumes kept. S12 needs no Modal run.

Standing rules for the session:

- No Opus subagent or review without asking Sourav first (his instruction of 2026-12-12: "donot use
  opus anywhere wihtout asking me going forward"; it overrides the roadmap and `~/.claude/CLAUDE.md`).
  Implementers, reviews and readers run on Sonnet at high effort (S11 ran every review that way).
- Commits end with `Co-Authored-By: Claude <noreply@anthropic.com>` (Sourav, 2026-12-30: "Yes,
  strike out the Sonnet 5.5. Co-authored with Claude is fine."); PR bodies end with the "Generated
  with Claude Code" line.
- Ask Sourav before every merge; an earlier approval never carries over (S11: each of the five PRs
  was asked, and this close-out's merge was still to be asked when this file was written). Every paid
  step is announced by name, with its resources, estimate and hard maximum, and waits for his go-ahead;
  ask before installing anything or running anything that costs money or runs long.
- Every pytest command spells out its markers (a command-line `-m` replaces the default `-m 'not
  parity'`): `not mps and not cuda and not parity` for the CPU gate; the Makefile targets and CI do
  the same. The real-model gates run by name (`make test-parity`, `make test-golden`, `make
  test-server`) after the checkpoints are downloaded.
- Each PR updates `docs/progress.yml` first, then runs `uv run python scripts/readme_sync.py`, then
  commits (a stale README fails the `readme` check); `make check` also runs `make results-check`, so
  a change to `bench/results/*.json` or to the generator needs `make results` first.
- `tests/conftest.py` stays self-contained (`tests/test_conftest_markers.py` copies it into a
  `pytester` run); shared test helpers go in their own module (`tests/engine_helpers.py`,
  `server_helpers.py`, `golden_helpers.py`, `bench_helpers.py`, `cuda_helpers.py`, `t4_helpers.py`),
  and no test module imports another.
- `FACTS.md` section 0: no number in code, docs, README, GIF or PR text that was not measured or taken
  from a cited source; derived arithmetic is labelled; every test tolerance is measured and an exact 0
  is `torch.equal`. `STYLE.md` governs the prose: plain measured sentences, no self-description as
  honest.
- A measured run is made from a clean checkout of merged `main` (the JSON records `git_commit` and
  `git_dirty`), after Sourav approved its cost. Nothing from a dirty tree is committed as a result.
- Do not pull later work forward; branches are `feat|docs|fix/<issue#>-<slug>` from `main`, never
  stacked, squash-merged, with `Closes #<issue>` (close-outs say `Refs`).
- The subagent-driven protocol, as S09 to S11 ran it (the ledger is
  `.superpowers/sdd/<date>-<slug>/progress.md`, with a brief and a report per task, not committed; S11's
  is `.superpowers/sdd/2026-12-30-s11-container-modal-baseline/`): a plan reviewed before any code;
  per task, RED first and mutants (each applied alone, seen failing, reverted); a task review, then
  fix rounds (the ledger counts them out of 5) with a clean re-review; deferred minors written as
  `minor (deferred)` lines and collected into risks at the close-out; every ruling written in the
  ledger as a `Ruling` line with what it costs if wrong; PR gates run as a measurement-only report;
  one whole-branch review and one fix wave. Hang-prone code gets a hard timeout on every wait. After
  mutant runs, and after any interrupted run, check for leftover processes (`pgrep -fl pytest`,
  `pgrep -fl nanoserve.server`).
- S11's own lessons for any paid or unbuilt thing: render and lint the artifact offline before the
  first paid build (the image failed on a lone quote that no test could see); put a hard limit in
  code before an approval, not only in prose (the `--approved-usd` check, the reservation ledger, the
  `started.json` guard); read the junit files, not a summary field, for maxima; and state a headline
  with its bound.
- The model objects call `paged_attention_reference(query, key, value, kv_cache, layer, meta, scale,
  sliding_window=...)` with `key` and `value` shaped `(tokens, num_kv_heads, head_dim)`. Gemma
  passes `config.sliding_window` on its sliding layers and `None` on the full ones; Qwen3 never
  passes it.
- Kaggle runs (S10) and Modal runs (S11) are of a commit that `origin` holds: push first. A CUDA run
  that skips is a failed run: `NANOSERVE_REQUIRE_CUDA=1` belongs on every CUDA test run. After a
  mutant run, delete its throwaway branch on `origin` (`mut/16-gqa`, `mut/16-window` and
  `mut/16-window-2` were still to delete as of the S10 close-out; this close-out did not check).
