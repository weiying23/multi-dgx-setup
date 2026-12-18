# Precision closure acceptance criteria (revised, natural-response teacher-forcing)

Pre-registered before any 2nd-round GPU acceptance run. This replaces the pilot criteria. Do not change thresholds, token-set definitions, aggregation, or decision rules after seeing results. Pilot artifacts are archived under `pilot/` and are feasibility evidence only; they are not valid acceptance results, and the pilot is treated as failed link validation under the actual exit-8 / worker-death finding. `aborted/` runs are not reused.

## 0. Scope, invariants, and success convention

- New fixture is built from 58 prompts initially, extended only if needed, and capped at 108 prompts, selected from `/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet`.
- Responses are generated with native 27B (`/opt/models/Qwen3.8-27B-BF16-DEQUANT`) using the N2 configuration and stop at the first EOS. The response includes that first EOS; no padding, no repeated EOS, and no artificial token filling. Prompts with no EOS, too-short responses (fixed threshold: `< 8` response tokens including EOS), or zero main-set tokens are skipped and recorded with counts; all exclusion reasons are saved in the fixture JSON.
- The same fixture token sequences are used for all four arms and all runs.
- Four arms (all `ENFORCE_EAGER=true`, `QKV_STORAGE_LAYOUT=projection_contiguous`, same KV/NCCL/seed/prompt set):
  - **N1**: native, `load_format=auto`, GDN fused (`VLLM_GDN_DECODE_KERNEL=cuda`), no test norm transform — diagnostic only.
  - **N2**: native, `load_format=auto`, GDN triton (`VLLM_GDN_DECODE_KERNEL=triton`), `QKV=projection_contiguous`, no test norm transform — **native reference**.
  - **N3**: N2 + test-only native norm `add_fp32` deferred transform (`VERL_TEST_NATIVE_NORM_ADD_FP32=1`).
  - **S**: shared IPC (`SHARE_MEGATRON_BASE=true`, `load_format=megatron_ipc`), GDN triton, norm transform automatic in shared loader.
- No deterministic GDN implementation. Launcher hardening from the previous revision remains in force: default BF16 model, no `NVTE_DEBUG=1/2`, `ENFORCE_EAGER=true` does not default to `VLLM_CUDAGRAPH_MODE=PIECEWISE`, shared arm fail-closed (rejects `PARAM_OFFLOAD=true` / `expandable_segments:True`), 3B shared resume disabled, 27B `resume8` retained.
- **Unique success standard**: a run succeeds only if `render.exit-code == 0` AND `exit-code == 0`. Any non-zero exit code (including 6 and 8) is failure even if scoring output is complete. Any `Worker proc ... died unexpectedly` log line is failure even if it occurs after scoring output completes. Failed run directories are preserved and never reused.
- No 12-run acceptance begins until a same-task teacher-forcing preflight verifies `render.exit-code=0`, `exit-code=0`, and no worker-death log line after the executor-shutdown fix. If that fix cannot pass, stop and report.
- Before the 12 runs, confirm the new fixture, teacher-forcing entry, and N3 path are usable with clean exit codes and finite outputs.
- No git commit. No changes to old 5-run archives or historical results. New results only under `results/precision_closure/`.

## 1. Fixture generation and reference

- Generation/reference configuration: native 27B **N2** (`SHARE=false`, `load_format=auto`, `QKV=projection_contiguous`, `VLLM_GDN_DECODE_KERNEL=triton`, no norm transform), `ENFORCE_EAGER=true`, same KV/NCCL/seed as acceptance arms, seed 42, `TEMPERATURE=1.0`, `TOP_P=1.0`, `TOP_K=-1`, `LOGP_PROBS_MODE=raw_logprobs`, `max_tokens=768`. Temperature `1.8` is not used for the main fixture; it may only be used for a separate stress set if ever requested.
- Stop at first EOS; response includes exactly that first EOS; no padding/repeated EOS. No-EOS responses (length-capped) are rejected and recorded.
- Fixed exclusion rules: reject if no EOS; reject if response length including EOS `< 8` tokens (`too_short`); reject if main-set token count is 0 (`insufficient_main_tokens`). Record rejected prompt IDs, source rows, reasons, lengths, and the total excluded count.
- Start with 58 accepted prompts; continue adding prompts only if main-set tokens are below 1088; hard cap 108 accepted prompts. If 108 prompts are reached or candidates are exhausted and main-set tokens are still `< 1088` (or accepted prompts `< 58`), stop/fail and report; never fabricate tokens.
- For each kept prompt, save `prompt_ids`, `response_ids` (ending in one EOS), and `native_reference_logprobs` obtained by a native N2 teacher-forcing scoring request (`prompt_logprobs=0`, `max_tokens=1`) over `prompt_ids + response_ids`; verify returned token IDs match position-by-position and all logprobs are finite.
- Target main-set token count across the fixture is at least **1088**.

## 2. Token sets and metrics

For every comparison pair of runs (same fixture positions), compute per-response-token signed difference `Δ = logprob_A − logprob_B` and absolute difference `|Δ|`.

- **Main set**: response tokens whose N2 native reference logprob is strictly `> -1.0`.
- **Secondary sets** (stratified report only, not acceptance): `all_natural` (all natural response tokens including EOS) and `low_probability` (N2 reference logprob `≤ -1.0`).

For every pair of runs on the main set:

- For each prompt `p`, compute `mean_p = mean_t |Δ_{p,t}|` and `p95_p = nearest-rank 95th percentile` of `|Δ_{p,t}|` over that prompt's main-set tokens (rank `ceil(0.95 * n_p)`).
- **Primary pair-level metrics (the only acceptance metrics)**:
  - `macro_mean = (1/P) * sum_p mean_p` (equal prompt weight);
  - `macro_p95 = (1/P) * sum_p p95_p` (equal prompt weight; aggregation definition fixed).
- Pooled token-level mean/p95 over all main-set tokens are reported for information only and are not used for acceptance.

## 3. Same-arm noise

For each arm (`N1`, `N2`, `N3`, `S`) consider all 3 unordered repeat pairs `(r1,r2)`, `(r1,r3)`, `(r2,r3)`:

- `noise_mean_arm = max_pair macro_mean(pair)`;
- `noise_p95_arm = max_pair macro_p95(pair)`.

For the N3−S acceptance test:

- `bound_mean = max(noise_mean_N3, noise_mean_S)`;
- `bound_p95 = max(noise_p95_N3, noise_p95_S)`.

Same-arm noise is computed on the same main token set and with the same prompt-equal-weight macro metrics as acceptance.

## 4. Acceptance decision (N3−S)

For N3−S, use the 3 repetition-index-matched pairs `(N3 r1, S r1)`, `(N3 r2, S r2)`, `(N3 r3, S r3)`. `macro_mean(N3−S)` and `macro_p95(N3−S)` in conditions 1–2 are the worst case (maximum) over these 3 matched pairs; all matched-pair values are reported. The signed macro-mean uses the per-prompt signed mean averaged across the 3 matched pairs.

The N3−S comparison passes only if **all** of the following hold on the main set:

1. `macro_mean(N3−S) ≤ bound_mean` (worst of the 3 matched pairs);
2. `macro_p95(N3−S) ≤ bound_p95` (worst of the 3 matched pairs);
3. the 95% confidence interval of the prompt-equal-weight signed mean difference averaged over the 3 matched pairs `(1/P) * sum_p mean_r mean_t(Δ_{N3−S,p,r})` contains zero. CI is prompt-cluster bootstrap: resample the fixture prompts with replacement 10,000 times (fixed seed 20261217), compute the equal-prompt signed mean for each bootstrap sample, take 2.5th/97.5th percentiles;
4. all 12 required runs have `render.exit-code=0` and `exit-code=0`, no worker-death log lines, token sequences identical to the fixture, and all native/reference/four-arm logprobs finite;
5. main-set token count is at least 1088.

If N3−S fails any condition, stop the remaining acceptance work and report exactly which segment failed; do not relax thresholds or implement deterministic GDN.

## 5. Diagnostic comparisons

Report `N1−N2` (GDN fused vs triton), `N2−N3` (norm transform), and `N1−S` with the same main-set macro summaries, per-prompt summaries, pooled summaries, same-arm noise context, signed macro-mean CI, and sign test as informational diagnostics. These are diagnostic only and do not determine final acceptance.

## 6. Reporting and non-acceptance rules

- Save every run's command/env/seed/commit-or-worktree-state, PRINT_ONLY render, full log, exit codes, raw fixture scores, and machine-readable summary JSON under `results/precision_closure/`.
- `results/precision_closure/REPORT.md` must list every run, render/exit codes, worker-death audit, fixture stats (prompts, exclusions, main-set token count), same-arm noise, N3−S decision, diagnostics, and secondary-set stratified stats.
- No final precision conclusion is written until the N3−S decision is computed from the 12 valid runs. Pilot data is never mixed into final acceptance.

## 7. 3B phase-C default rerun criterion (pre-registered)

For the 3B default-configuration phase C (native and shared, 3 runs each, diagnostic precision dump enabled without changing algorithmic settings):

- Primary per-step metrics: mean `rollout_log_probs` over the response mask and mean `old_log_probs` over the response mask, averaged across sequences within each step (and also reported per step).
- For each primary metric and each step: `same_arm_fluctuation = max(range across the 3 native runs, range across the 3 shared runs)`; `cross_arm_difference = abs(mean of 3 native runs − mean of 3 shared runs)`.
- Phase C passes only if `cross_arm_difference <= same_arm_fluctuation` for both primary metrics at every step.
- Reward, advantage, return, response-length metrics, and non-gating gradient/parity diagnostics are reported alongside; they do not override the primary criterion.
- The documentation limitation wording "尚无同臂复跑" may be removed only after phase C passes and the evidence is recorded in the report.
