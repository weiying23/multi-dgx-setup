# Precision closure report (27B natural teacher-forcing + 3B real-rollout)

Date: 2026-12-17/18 (America/Los_Angeles local run timestamps)
Experiment root: `/home/shanhaizhibian/yw/learning/pp3-single-opt` (container `/workspace/learning/pp3-single-opt`)

## 1. Scope and rules

- No historical results were overwritten; all new runs are under `results/precision_closure/` with run names prefixed `clos-`.
- Failed run directories are preserved (`aborted/` or original failed directory) and were not reused.
- Success rule applied to all acceptance runs: `render.exit-code=0` **and** `exit-code=0`, standard Unix 0 only, and no `Worker proc ... died unexpectedly` line in the run log.
- The pilot remains feasibility-only and failed under the revised rule (exit 8 / worker death); pilot scores are never mixed into acceptance.
- 27B results use prompt-equal-weight macro mean/p95 and prompt-cluster bootstrap (seed 20261217, 10,000 resamples). Pooled numbers are informational only.

## 2. 27B natural fixture

Tooling and artifacts:

- Candidate source: `fixtures/natural_candidates_27b_220_c12.json`
- Token generation run: `runs/clos-27b-natural-fixture-gen-r3` (N2 generation, `max_tokens=768`, `temperature=1.0`, `MAX_NUM_SEQS=12`)
  - 90 candidates started; 66 accepted; 18 rejected (all `no_eos`); 6 unused extra candidates discarded.
  - Response lengths: min 163, median 509, max 758; all accepted responses end with exactly one EOS (`248046`) and no repeated EOS.
- **Shutdown history disclosure:** `clos-27b-natural-fixture-gen-r3` finished writing outputs, but its log contained a follower `Worker proc VllmWorker-1 died unexpectedly` line at teardown under the first shutdown fix. It is not treated as a precision-acceptance run. After adding the two-phase headless-monitor shutdown preparation (`prepare_shutdown_engine` on all nodes before leader engine teardown), two clean preflights were run: `clos-27b-preflight-natural-n3-r1` (exit 0, no worker death/ERROR) and `clos-27b-preflight-natural-n2-r2` (exit 0, no worker death/ERROR; r1 failed before run because its input file was not yet synced and was archived).
- Native reference logprobs in the canonical fixture were recomputed from the saved token sequences by the clean N2 preflight `clos-27b-preflight-natural-n2-r2` (replacing the pre-fix generation reference).
- Canonical fixture: `fixtures/teacher_forcing_27b_natural_58.json`
  - 66 prompts; main set (`native ref logprob > -1.0`) = **33,160 tokens** (target ≥1088); all response tokens = 34,454; low-probability tokens excluded from main = 1,294.
  - Final canonical fixture SHA256: `172b5ac78c7639729ad3b1528b0f381dfe9763b8ffd9ef66ede19ca32097abe7`.
  - Synced to node2/node3 before the 12-run matrix.

## 3. Phase A — 27B natural teacher-forcing acceptance

12 runs in the pre-registered randomized/alternating order (`a_run_order.json`), launcher `run_a_matrix_tf2.sh`, fixture canonical above, `MAX_NUM_SEQS=3`.

Run audit (all 12):

- `render.exit-code=0` and `exit-code=0` for every run.
- Worker death count = 0, ERROR count = 0 for every run.
- Every run has 67 lines in `fixture_scores.jsonl` (one summary line + 66 prompt records) and passed `check_run_scores.py` (finite scores, token hashes match fixture, 66 prompts).

Same-arm 3-repeat macro noise (max over 3 pairs):

| Arm | noise macro mean | noise macro p95 |
|---|---:|---:|
| N1 | 0.0015095496 | 0.0061672493 |
| N2 | 0.0014915859 | 0.0060716876 |
| N3 | 0.0014703045 | 0.0058462585 |
| S  | 0.0015239263 | 0.0065712749 |

Cross-arm comparisons (repetition-index matched pairs r1-r1, r2-r2, r3-r3; worst macro over the 3 pairs; signed macro mean averaged over matched pairs; prompt-cluster bootstrap CI):

| Comparison | avg macro mean | avg macro p95 | worst macro mean | worst macro p95 | signed mean 95% CI | sign-test p |
|---|---:|---:|---:|---:|---|---:|
| N1−N2 (diagnostic) | 0.00153055 | 0.00609536 | 0.00157303 | 0.00646775 | [-3.41e-5, 6.66e-5] contains 0 | 0.1622 |
| N2−N3 (diagnostic) | 0.00181696 | 0.00867420 | 0.00182905 | 0.00907953 | [-1.12e-4, 2.88e-5] contains 0 | 0.0253 |
| **N3−S (acceptance)** | **0.00147444** | **0.00592945** | **0.00150444** | **0.00653961** | **[-4.16e-5, 7.00e-5] contains 0** | **0.9871** |
| N1−S (diagnostic) | 0.00178839 | 0.00863741 | 0.00183374 | 0.00895106 | [-7.77e-5, 5.16e-5] contains 0 | 0.0026 |

**Phase A decision: PASS.**

- N3−S worst macro mean `0.00150444` ≤ same-arm noise bound `0.00152393`.
- N3−S worst macro p95 `0.00653961` ≤ same-arm noise bound `0.00657127`.
- Signed macro mean 95% prompt-cluster bootstrap CI `[-4.16e-5, 7.00e-5]` contains 0.
- Main token count `33,160 ≥ 1088`; all 12 runs clean.
- Diagnostic N1/N2−N3 / N1−S numbers are reported for information only and do not override the acceptance decision.

Machine-readable analysis: `ANALYSIS_27B_TF2.json`.

## 4. Phase B — 3B real-rollout → backward, aligned native vs shared

Configuration: 3B, natural prompt parquet `fixtures/train-natural-3b-{2,8}prompts.parquet`, `QKV_STORAGE_LAYOUT=projection_contiguous`, `FULL_DETERMINISM=true`, `CALCULATE_LOG_PROBS=true`, `INIT_ROLLOUT_BEFORE_ACTOR=false`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, `VLLM_CUDAGRAPH_MODE=PIECEWISE`, `MAX_NUM_SEQS=24`, `KV_CACHE_BYTES=536870912`, `SHUFFLE=false`, both arms with `ROLLOUT_DATA_DIR`, `VERL_TRAIN_PARITY_DUMP_DIR`, and `VERL_PRECISION_CLOSURE_DUMP_DIR`.

### 4.1 Smoke (2 prompts, 1 step, n=3)

Earlier v2/v3 smoke attempts completed with exit 0 but produced identical outputs for all n=3 samples because `FULL_DETERMINISM=true` used the same request seed for every sample; rewards were constant within each prompt group, advantages/gradients were zero. Those runs are diagnostic-only and were not reused. A test-only env switch `VERL_PRECISION_CLOSURE_DISTINCT_SEEDS=1` now derives a stable per-request seed from `det-{priority}-{prompt_hash}-s{session_id}`; deterministic reproducibility is retained while n>1 samples are distinct.

Final smoke (v4), 4 clean runs (`native-r1v4`, `native-r2v4`, `shared-r1v4`, `shared-r2v4`):

- All: `render.exit-code=0`, `exit-code=0`, 0 worker-death lines, 0 ERROR lines.
- Each run: 6 samples (2 prompts × 3), 6 unique token hashes.
- Reward variance is present (one prompt `[1,0,0]`, the other `[0,0,0]` in both arms); nonzero advantage entries = 450 token positions per run; gradients non-zero.
- Native vs shared (content-aligned by prompt hash + response hash): **all training fields exact and all parity hashes exact** (`COMPARE_B_SMOKE_V4_NATIVE_VS_SHARED.json`: 6 rows, 3 rank parity records, `all_exact=true`).
- Same-arm reproducibility: native r1 vs r2 **all exact**; shared r1 vs r2 **all exact** (`COMPARE_B_SMOKE_V4_NATIVE_REPRO.json`, `COMPARE_B_SMOKE_V4_SHARED_REPRO.json`).
- Initial failed smoke `clos-3b-b-smoke-native-r1` (exit 1 due `uid` not tensor) is retained in `aborted/` with a note and was not reused.

### 4.2 Main run (8 prompts × 3 steps, n=3)

Runs `clos-3b-b-main-native-r1` and `clos-3b-b-main-shared-r1`:

- Both: `render.exit-code=0`, `exit-code=0`, 0 worker-death lines, 0 ERROR lines.
- Each: 3 steps × 8 prompts × 3 samples = 72 training dump rows; step token-unique count = 24; 9 rank parity records (3 ranks × 3 steps).
- Non-zero gradients / adapter updates / optimizer updates were observed (sample rank0 step1: grad l2 `0.08354465`, adapter delta l2 `0.01595953`, optimizer state delta l2 `0.00835447`); nonzero advantage token counts per step = 1558 / 1300 / 1476 (native).
- Comparison native vs shared (content-aligned by step + prompt hash + response identity): **all 72 training rows have exact tokens, prompt/response masks, rollout_log_probs, old_log_probs, training_log_probs, rewards, advantages, returns; all 9 parity records have exact grad/adapter/optimizer hashes and L2/deltas**.
- `COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json`: `training_steps_common=72`, `parity_records_common=9`, `all_training_fields_exact=true`, `all_parity_hashes_exact=true`, `all_exact=true`.

**Phase B decision: PASS — aligned native and shared are bitwise identical on all compared rollout/training/parity fields, with nonzero real-rollout gradient and reproducible smoke/main behavior.**

## 5. Phase C — 3B default reruns (native vs shared × 3)

Runs: native `clos-3b-c-native-r1/r2/r3` (all clean) and shared `clos-3b-c-shared-r1/r2/r4` (clean). `clos-3b-c-shared-r3` completed with exit 0 but its log has a teardown `Worker proc VllmWorker-1 died unexpectedly` line; under the strict no-worker-death rule it is excluded, preserved, and replaced by new clean run `shared-r4`.

Audit: all 6 valid runs have `render.exit-code=0`, `exit-code=0`, 0 worker-death lines, 0 ERROR lines; each run has 2 steps × 3 sequences.

### 5.1 Pre-registered sample-level criterion (from `ACCEPTANCE.md` section 7)

Fail at both steps:

| Step | Metric | Native values | Shared values | Cross-arm diff | Same-arm fluct | Pass |
|---|---|---|---:|---:|---:|---|
| 1 | mean rollout logprob | -0.371934, -0.347272, -0.228455 | -0.607601, -0.636955, -0.635949 | 0.310948 | 0.143479 | **fail** |
| 1 | mean old logprob | -0.373392, -0.349210, -0.229347 | -0.609403, -0.637745, -0.638937 | 0.311379 | 0.144045 | **fail** |
| 2 | mean rollout logprob | -0.304407, -0.303862, -0.318821 | -0.346779, -0.354782, -0.359332 | 0.044601 | 0.014959 | **fail** |
| 2 | mean old logprob | -0.304155, -0.305484, -0.318232 | -0.347488, -0.355942, -0.360746 | 0.045435 | 0.014077 | **fail** |

These sample-level mean-logprob metrics are content-sensitive because default runs are non-deterministic and sampled tokens/lengths differ. Additionally, default `SHUFFLE=true` caused prompt selection/order to vary across runs: `native-r3` step1 got a different prompt (`568a8fc0...`) than the other runs (`824ca505...`), and `shared-r4` step2 repeated prompt `824ca505...` instead of `bd787750...`. Therefore the raw step-index comparison is partly confounded.

### 5.2 Prompt-aligned check on common prompt `824ca505...` step1

This prompt is the dominant common case (native r1/r2; shared r1/r2/r4). Cross-arm difference exceeds same-arm fluctuation on the logged precision/behavior metrics:

| Logged metric | Cross-arm diff | Same-arm fluct | Pass |
|---|---:|---:|---|
| `training/rollout_logprobs_diff_mean` | 0.0086975 | 0.0041033 | **fail** |
| `training/rollout_probs_diff_mean` | 0.0011709 | 0.0009047 | **fail** |
| `training/rollout_actor_probs_pearson_corr` | 0.0003890 | 0.0001347 | **fail** |
| `rollout_corr/training_log_ppl` | 0.2673938 | 0.0295348 | **fail** |
| `rollout_corr/rollout_log_ppl` | 0.2672319 | 0.0293540 | **fail** |
| `actor/entropy` | 0.2545194 | 0.0796975 | **fail** |
| `critic/rewards/mean` | 0.3333333 | 0.0000000 | **fail** |
| `response_length/mean` | 129.444449 | 51.000000 | **fail** |
| `rollout_corr/log_ppl_abs_diff` | 0.0011509 | 0.0016717 | pass |

Shared prompt-824 runs systematically contain a long response (e.g. 527/563/412 tokens) with reward mean `0.333`, while native runs are `0.667` with shorter responses; this is a consistent cross-arm default-path difference, not same-arm fluctuation. At step 2, some discrepancy metrics pass (`training/rollout_logprobs_diff_mean` diff `0.002540 ≤ fluct 0.002896`; `log_ppl_abs_diff` pass), but sample-level `mean rollout/old logprob` and actor entropy still fail; and step2 shared-r4 prompt mismatch further limits interpretation.

**Phase C decision: NOT PASSED.** The default native vs shared difference is **not** within same-arm fluctuation at step1 (and remains outside for sample-level metrics at step2). This is consistent with the known default-path difference (native default `gqa_interleaved`/fused GDN vs shared `projection_contiguous` + `add_fp32` norm transform), not with a Phase-B aligned-binding failure (Phase B aligned runs were bitwise exact). Therefore the historical limitation wording is **not removed**; the default 3B group cannot be claimed as “proven not introduced by shared base” without path-aligned comparison.

Details: `ANALYSIS_3B_C.json` (`phase_c_passed=false`).

## 6. Artifacts

- Acceptance rules: `ACCEPTANCE.md`
- A matrix order/launcher: `a_run_order.json`, `run_a_matrix_tf2.sh`
- A analysis: `ANALYSIS_27B_TF2.json`
- B smoke/main comparisons: `COMPARE_B_SMOKE_V4_NATIVE_VS_SHARED.json`, `COMPARE_B_SMOKE_V4_NATIVE_REPRO.json`, `COMPARE_B_SMOKE_V4_SHARED_REPRO.json`, `COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json`
- B/C runners: `run_b3b.sh`, `run_c3b.sh`, `run_job_3b.sh`, `compare_training_dumps.py`, `analyze_c3b.py`
- Per-run raw artifacts (command, render, logs, exit codes, outputs/dumps) under `runs/`; failed runs under `aborted/`.
