#!/usr/bin/env bash
# Phase B (3B real rollout->backward aligned native/shared main pair) after Phase A completed.
# Uses container python (.venv) for numpy-dependent compare; new non-reused run names.
set -uo pipefail
HOST_ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
PC="$HOST_ROOT/results/precision_closure"
REG="$HOST_ROOT/results/qwen35_122b_bringup_20261218/regression"
STATUS="$REG/phaseB_status.txt"
PREFIX="reg122b-3b-b-main-"
echo "phaseB start $(date -Is)" > "$STATUS"
fail() { echo "FAIL: $* $(date -Is)" | tee -a "$STATUS"; exit 90; }
run_b_one() {
  local arm="$1" run="${PREFIX}$2"
  local extra=()
  if [[ $arm == native ]]; then
    extra=(SHARE_MEGATRON_BASE=false VERL_BASE_CONTENT_AUDIT=0)
  else
    extra=(SHARE_MEGATRON_BASE=true VERL_BASE_CONTENT_AUDIT=1)
  fi
  local out="/workspace/learning/pp3-single-opt/results/precision_closure/output/$run"
  local rdir="$PC/runs/$run"
  [[ ! -e "$rdir" ]] || fail "refusing existing run dir $run"
  [[ ! -e "$PC/output/$run" ]] || fail "refusing existing output dir $run"
  echo "B start $run arm=$arm $(date -Is)" | tee -a "$STATUS"
  "$PC/run_job_3b.sh" "$run" run_q25_3b_pp3_single.sh \
    "RUN_NAME=$run" "OUTPUT=$out" \
    "DATA=/workspace/learning/pp3-single-opt/results/precision_closure/fixtures/train-natural-3b-8prompts.parquet" \
    "TOTAL_STEPS=3" "TOTAL_EPOCHS=3" \
    "TRAIN_BATCH_SIZE=8" "GEN_BATCH_SIZE=8" "PPO_MINI_BATCH_SIZE=8" \
    "SAVE_FREQ=-1" "MAX_RESPONSE_LENGTH=256" "TEMPERATURE=1.0" "TOP_K=-1" \
    "SHUFFLE=false" "IGNORE_EOS=false" "FILTER_GROUPS=false" \
    "KV_CACHE_BYTES=536870912" "MAX_NUM_SEQS=24" \
    "NCCL_MIN_NCHANNELS=1" "NCCL_MAX_NCHANNELS=1" "VLLM_PP_NCCL_CUMEM_ENABLE=0" "AGENT_WORKERS=1" \
    "FULL_DETERMINISM=true" "CALCULATE_LOG_PROBS=true" "LOGP_PROBS_MODE=processed_logprobs" \
    "ENFORCE_EAGER=false" "VLLM_CUDAGRAPH_MODE=PIECEWISE" "INIT_ROLLOUT_BEFORE_ACTOR=false" \
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False" "QKV_STORAGE_LAYOUT=projection_contiguous" \
    "ROLLOUT_LOAD_FORMAT=auto" \
    "ROLLOUT_DATA_DIR=$out/rollout" \
    "VERL_TRAIN_PARITY_DUMP_DIR=$out/parity_dump" \
    "VERL_PRECISION_CLOSURE_DUMP_DIR=$out/precision_dump" \
    "VERL_PRECISION_CLOSURE_DISTINCT_SEEDS=1" \
    "VERL_MEMORY_TRACE=0" "VERL_MEMORY_PHASE_MARKERS=0" \
    "${extra[@]}"
  rc=$?
  echo "B run_job_rc=$rc $run $(date -Is)" | tee -a "$STATUS"
  [[ $rc -eq 0 ]] || fail "run_job_3b nonzero $rc for $run"
  [[ "$(cat "$rdir/render.exit-code" 2>/dev/null)" == "0" ]] || fail "render.exit-code != 0 for $run"
  [[ "$(cat "$rdir/exit-code" 2>/dev/null)" == "0" ]] || fail "exit-code != 0 for $run"
  if grep -aqE "Worker proc .*died unexpectedly" "$rdir/run.log" 2>/dev/null; then
    fail "worker death detected in $run"
  fi
  if grep -aqE "Worker proc" "$rdir/run.log" 2>/dev/null; then
    fail "literal 'Worker proc' present in run.log for $run (precision analyzer strict check)"
  fi
}
run_b_one native "native-r1"
run_b_one shared "shared-r1"
echo "B compare start $(date -Is)" | tee -a "$STATUS"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && .venv/bin/python /workspace/learning/pp3-single-opt/results/precision_closure/compare_training_dumps.py --run-a /workspace/learning/pp3-single-opt/results/precision_closure/runs/${PREFIX}native-r1 --run-b /workspace/learning/pp3-single-opt/results/precision_closure/runs/${PREFIX}shared-r1 --out /workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/regression/COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json" | tee -a "$STATUS"
crc=${PIPESTATUS[0]}
echo "B compare rc=$crc $(date -Is)" | tee -a "$STATUS"
[[ $crc -eq 0 ]] || fail "compare_training_dumps failed $crc"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && .venv/bin/python -c 'import json; d=json.load(open(\"/workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/regression/COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json\")); print(\"B_ALL_EXACT\", d.get(\"all_exact\"), \"training\", d.get(\"all_training_fields_exact\"), \"parity\", d.get(\"all_parity_hashes_exact\")); raise SystemExit(0 if d.get(\"all_exact\") else 2)'" | tee -a "$STATUS"
xrc=${PIPESTATUS[0]}
[[ $xrc -eq 0 ]] || fail "Phase B compare not all_exact rc=$xrc"
echo "PHASE_B_DONE rc=0 $(date -Is)" | tee -a "$STATUS"
