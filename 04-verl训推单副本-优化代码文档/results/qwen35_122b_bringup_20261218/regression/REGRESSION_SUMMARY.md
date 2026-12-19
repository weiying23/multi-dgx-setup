# Post-122B-isolation regression checks (3B/27B, 2026-12-18/19)

Scope: prove the isolated 122B MoE/shared-base/loader changes did not break the previously validated 3B/27B optimized paths. Existing verified launchers and precision-closure runners were not modified; all new runs use fresh names and directories.

Result: **PASS**

- **27B Phase A (natural teacher-forcing, 4 arms × 3 runs)**: 12/12 runs clean with `render.exit-code=0`, `exit-code=0`, 0 Traceback, 0 `ERROR`, 0 `Worker proc` / worker death; `analyze_teacher_forcing.py` acceptance `passed=true`.
- **3B Phase B (real rollout→backward aligned native/shared main pair)**: both runs clean (`render.exit-code=0`, `exit-code=0`, 0 Traceback/ERROR/worker death); `compare_training_dumps.py` `all_exact=true`, 72 common training steps, 9 common parity records, 0 missing, `all_training_fields_exact=true`, `all_parity_hashes_exact=true`.
- **CPU unit tests**: 30 passed across the 4 relevant CPU suites (`cpu_tests.log`; 12.88 s).

## 27B Phase A details

Fixture: `results/precision_closure/fixtures/teacher_forcing_27b_natural_58.json` (66 prompts; main token count 33,160; all response tokens 34,454; threshold from fixture).

Runner: `/home/shanhaizhibian/yw/learning/pp3-single-opt/scripts/run_122b_regression_checks.sh` invoked `results/precision_closure/run_job.sh` with the exact Phase A common/extra args from `run_a_matrix_tf2.sh`, using new prefix `reg122b-tf2-`. Run order came from `a_run_order.json` (seed 20261217, 3 balanced randomized permutations).

Runs (all 12 clean):

| run | arm | rep | wall | render.exit-code | exit-code | ERROR / Traceback / `Worker proc` |
|---|---|---:|---:|---:|---:|---:|
| reg122b-tf2-s-r1 | s (shared) | 1 | 3.62 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n2-r1 | n2 | 1 | 3.62 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n3-r1 | n3 | 1 | 3.63 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n1-r1 | n1 | 1 | 3.58 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n3-r2 | n3 | 2 | 3.63 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n2-r2 | n2 | 2 | 3.55 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n1-r2 | n1 | 2 | 3.55 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-s-r2 | s (shared) | 2 | 3.63 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n2-r3 | n2 | 3 | 3.63 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n3-r3 | n3 | 3 | 3.68 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-n1-r3 | n1 | 3 | 3.58 min | 0 | 0 | 0 / 0 / 0 |
| reg122b-tf2-s-r3 | s (shared) | 3 | 3.67 min | 0 | 0 | 0 / 0 / 0 |

Total Phase A wall 43.4 min. Raw runs: `results/precision_closure/runs/reg122b-tf2-*` (not copied into archive).

Analysis (`ANALYSIS_27B_TF2.json`, analyzer run in container venv):

- Same-arm noise (`noise_mean`, `noise_p95`): n1 `0.00155394 / 0.00655150`; n2 `0.00149601 / 0.00650981`; n3 `0.00150140 / 0.00609469`; s `0.00156133 / 0.00618767`.
- Bounds: mean `0.001561334879947425`, p95 `0.0061876652973958035`.
- N3−S: worst macro mean `0.0015060016517115795` ≤ bound; worst macro p95 `0.006058151043499961` ≤ bound; avg macro mean `0.0014898010603155744`; avg macro p95 `0.005962630561870438`.
- Signed mean 95% prompt-cluster bootstrap CI `[-6.504128407177774e-05, 2.857993288304371e-05]` contains 0; main tokens 33,160 ≥ 1088; all runs clean → `acceptance.passed=true` (all 5 conditions true).
- All Phase A run logs had 0 `ERROR`/Traceback/`Worker proc` occurrences; score validation via `check_run_scores.py` returned `ok=true` after each run.

## Phase split / attempt-1 wrapper note (transparent history)

- The first wrapper attempt (`regression_status.txt`, kept unchanged) completed and validated all 12 Phase A runs cleanly, then failed at the analyzer step because the script invoked host `python3` which lacks `numpy` (`ModuleNotFoundError: No module named 'numpy'`); no model/run failed, and the output JSON had not been written. The wrapper stopped before launching Phase B.
- Fix: analyzer/compare calls were switched to container `.venv/bin/python` in `scripts/run_122b_regression_checks.sh`; analyzer was rerun unchanged in container (`analyze_27b.log`, rc=0). Phase B was launched detached via a separate script `scripts/run_122b_regression_phaseB.sh` with fresh run names (`phaseB_status.txt`, `PHASE_B_DONE rc=0`). No run directory from Phase A or B was reused.

## 3B Phase B details

Runner: `scripts/run_122b_regression_phaseB.sh` calling existing `run_job_3b.sh` and `run_q25_3b_pp3_single.sh` with the exact `main` arguments from the original `run_b3b.sh` (8 prompts, 8 batch, 3 steps/epochs, `FULL_DETERMINISM=true`, `projection_contiguous`, `MAX_RESPONSE_LENGTH=256`, `MAX_NUM_SEQS=24`, distinct-seed parity dumps, etc.). New run names: `reg122b-3b-b-main-native-r1` and `reg122b-3b-b-main-shared-r1`.

- `reg122b-3b-b-main-native-r1`: 22:28:38→22:31:40 (3.03 min), `render.exit-code=0`, `exit-code=0`, 0 ERROR/Traceback/`Worker proc`.
- `reg122b-3b-b-main-shared-r1`: 22:31:40→22:34:44 (3.07 min), `render.exit-code=0`, `exit-code=0`, 0 ERROR/Traceback/`Worker proc`.
- Compare (`COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json`): `training_steps_common=72`, `training_missing_a=0`, `training_missing_b=0`, `parity_records_common=9`, `all_training_fields_exact=true`, `all_parity_hashes_exact=true`, `all_exact=true`.

Raw runs/outputs: `results/precision_closure/runs/reg122b-3b-b-main-*` and `results/precision_closure/output/reg122b-3b-b-main-*` (not copied into archive).

## CPU regression suites (rerun after all changes)

Command (container `q38-mg`):

```bash
.venv/bin/python -m pytest -q \
  verl/tests/workers/engine/megatron/test_moe_storage_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_common_on_cpu.py \
  verl/tests/workers/rollout/test_megatron_ipc_loader_on_cpu.py \
  verl/tests/workers/engine/megatron/test_base_share_on_cpu.py
```

Result: `30 passed, 59 warnings in 12.88s`; full log in `cpu_tests.log`.

## Explicit non-goals obeyed

- No 27B long training (only 1-step teacher-forcing precision runs).
- No 3B shared resume/rebind; no 122B resume/rebind or save.
- Verified 3B/27B launchers and precision-closure scripts were not edited in this round; only new 122B/regression scripts were added.
- Failed/aborted run directories from earlier smoke attempts were not reused; new run names were used throughout.
