#!/usr/bin/env bash
# Post-122B-isolation regression check:
#   Phase A: 27B natural teacher-forcing 4 arms x 3 runs (new non-reused run names)
#   Phase B: 3B real-rollout aligned native/shared main pair (new run names)
# Existing verified launchers and precision_closure runners are invoked unchanged.
set -uo pipefail
HOST_ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
PC="$HOST_ROOT/results/precision_closure"
REG="$HOST_ROOT/results/qwen35_122b_bringup_20261218/regression"
mkdir -p "$REG"
STATUS="$REG/regression_status.txt"
PREFIX="reg122b-tf2-"
B_PREFIX="reg122b-3b-b-main-"
echo "start $(date -Is)" > "$STATUS"

fail() {
  echo "FAIL: $* $(date -Is)" | tee -a "$STATUS"
  exit 90
}

# Ensure no stale run directories will be reused.
while read -r arm rep _oldname; do
  run="${PREFIX}${arm}-r${rep}"
  [[ ! -e "$PC/runs/$run" ]] || fail "refusing existing run dir $run"
  [[ ! -e "$PC/output/$run" ]] || fail "refusing existing output dir $run"
done < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); [print(x["arm"], x["rep"], x["run_name"]) for x in d["order"]]' "$PC/a_run_order.json")

# ---------- Phase A: 27B natural teacher-forcing matrix ----------
FIXTURE="${FIXTURE:-/workspace/learning/pp3-single-opt/results/precision_closure/fixtures/teacher_forcing_27b_natural_58.json}"
FIXTURE_HOST="${FIXTURE_HOST:-$PC/fixtures/teacher_forcing_27b_natural_58.json}"
while read -r arm rep _oldname; do
  run_name="${PREFIX}${arm}-r${rep}"
  run_dir="$PC/runs/$run_name"
  common=(
    "RUN_NAME=$run_name"
    "OUTPUT=/workspace/learning/pp3-single-opt/results/precision_closure/output/$run_name"
    "INIT_ROLLOUT_BEFORE_ACTOR=false"
    "QKV_STORAGE_LAYOUT=projection_contiguous"
    "ENFORCE_EAGER=true"
    "PARAM_OFFLOAD=false"
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False"
    "KV_CACHE_BYTES=536870912"
    "NCCL_MIN_NCHANNELS=1" "NCCL_MAX_NCHANNELS=1" "VLLM_PP_NCCL_CUMEM_ENABLE=0"
    "AGENT_WORKERS=1" "MAX_NUM_SEQS=3"
    "FULL_DETERMINISM=false" "LOGP_PROBS_MODE=raw_logprobs" "CALCULATE_LOG_PROBS=false"
    "FILTER_GROUPS=false" "IGNORE_EOS=true" "TEMPERATURE=1.0" "TOP_K=-1"
    "TOTAL_STEPS=1" "SAVE_FREQ=-1" "SHUFFLE=false"
    "VERL_PRECISION_CLOSURE_FIXTURE=$FIXTURE"
    "VERL_PRECISION_CLOSURE_OUTPUT=/workspace/learning/pp3-single-opt/results/precision_closure/runs/$run_name/fixture_scores.jsonl"
    "VERL_MEMORY_TRACE=0" "VERL_MEMORY_PHASE_MARKERS=0"
  )
  case "$arm" in
    n1) extra=("SHARE_MEGATRON_BASE=false" "ROLLOUT_LOAD_FORMAT=auto" "VLLM_GDN_DECODE_KERNEL=cuda" "VERL_TEST_NATIVE_NORM_ADD_FP32=0") ;;
    n2) extra=("SHARE_MEGATRON_BASE=false" "ROLLOUT_LOAD_FORMAT=auto" "VLLM_GDN_DECODE_KERNEL=triton" "VERL_TEST_NATIVE_NORM_ADD_FP32=0") ;;
    n3) extra=("SHARE_MEGATRON_BASE=false" "ROLLOUT_LOAD_FORMAT=auto" "VLLM_GDN_DECODE_KERNEL=triton" "VERL_TEST_NATIVE_NORM_ADD_FP32=1") ;;
    s)  extra=("SHARE_MEGATRON_BASE=true" "ROLLOUT_LOAD_FORMAT=auto" "VLLM_GDN_DECODE_KERNEL=triton" "VERL_TEST_NATIVE_NORM_ADD_FP32=0") ;;
    *) fail "unknown arm $arm" ;;
  esac
  echo "A start $run_name arm=$arm rep=$rep $(date -Is)" | tee -a "$STATUS"
  "$PC/run_job.sh" "$run_name" run_q38_27b_bf16_ipc.sh "${common[@]}" "${extra[@]}"
  rc=$?
  echo "A run_job_rc=$rc $run_name $(date -Is)" | tee -a "$STATUS"
  [[ $rc -eq 0 ]] || fail "run_job nonzero $rc for $run_name"
  [[ "$(cat "$run_dir/render.exit-code" 2>/dev/null)" == "0" ]] || fail "render.exit-code != 0 for $run_name"
  [[ "$(cat "$run_dir/exit-code" 2>/dev/null)" == "0" ]] || fail "exit-code != 0 for $run_name"
  if grep -aqE "Worker proc .*died unexpectedly" "$run_dir/run.log" 2>/dev/null; then
    fail "worker death detected in $run_name"
  fi
  python3 "$PC/check_run_scores.py" --fixture "$FIXTURE_HOST" --run-dir "$run_dir" | tee -a "$STATUS"
  crc=${PIPESTATUS[0]}
  [[ $crc -eq 0 ]] || fail "score validation failed $crc for $run_name"
done < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); [print(x["arm"], x["rep"], x["run_name"]) for x in d["order"]]' "$PC/a_run_order.json")

echo "A analyze start $(date -Is)" | tee -a "$STATUS"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && .venv/bin/python /workspace/learning/pp3-single-opt/results/precision_closure/analyze_teacher_forcing.py --fixture $FIXTURE --runs-dir /workspace/learning/pp3-single-opt/results/precision_closure/runs --prefix $PREFIX --out /workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/regression/ANALYSIS_27B_TF2.json" | tee -a "$STATUS"
arc=${PIPESTATUS[0]}
echo "A analyze rc=$arc $(date -Is)" | tee -a "$STATUS"
[[ $arc -eq 0 ]] || fail "analyze_teacher_forcing failed $arc"

# ---------- Phase B: 3B real rollout -> backward aligned native/shared main pair ----------
run_b_one() {
  local arm="$1" run="${B_PREFIX}$2"
  local extra=()
  if [[ $arm == native ]]; then
    extra=(SHARE_MEGATRON_BASE=false VERL_BASE_CONTENT_AUDIT=0)
  else
    extra=(SHARE_MEGATRON_BASE=true VERL_BASE_CONTENT_AUDIT=1)
  fi
  local out="/workspace/learning/pp3-single-opt/results/precision_closure/output/$run"
  [[ ! -e "$PC/runs/$run" ]] || fail "refusing existing run dir $run"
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
  local rdir="$PC/runs/$run"
  [[ "$(cat "$rdir/render.exit-code" 2>/dev/null)" == "0" ]] || fail "render.exit-code != 0 for $run"
  [[ "$(cat "$rdir/exit-code" 2>/dev/null)" == "0" ]] || fail "exit-code != 0 for $run"
  if grep -aqE "Worker proc .*died unexpectedly" "$rdir/run.log" 2>/dev/null; then
    fail "worker death detected in $run"
  fi
}
run_b_one native "native-r1"
run_b_one shared "shared-r1"

echo "B compare start $(date -Is)" | tee -a "$STATUS"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && .venv/bin/python /workspace/learning/pp3-single-opt/results/precision_closure/compare_training_dumps.py --run-a /workspace/learning/pp3-single-opt/results/precision_closure/runs/${B_PREFIX}native-r1 --run-b /workspace/learning/pp3-single-opt/results/precision_closure/runs/${B_PREFIX}shared-r1 --out /workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/regression/COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json" | tee -a "$STATUS"
crc=${PIPESTATUS[0]}
echo "B compare rc=$crc $(date -Is)" | tee -a "$STATUS"
[[ $crc -eq 0 ]] || fail "compare_training_dumps failed $crc"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && .venv/bin/python -c 'import json; d=json.load(open(\"/workspace/learning/pp3-single-opt/results/qwen35_122b_bringup_20261218/regression/COMPARE_B_MAIN_NATIVE_VS_SHARED_R1.json\")); print(\"B_ALL_EXACT\", d.get(\"all_exact\"), \"training\", d.get(\"all_training_fields_exact\"), \"parity\", d.get(\"all_parity_hashes_exact\")); raise SystemExit(0 if d.get(\"all_exact\") else 2)'" | tee -a "$STATUS"
xrc=${PIPESTATUS[0]}
[[ $xrc -eq 0 ]] || fail "Phase B compare not all_exact rc=$xrc"

echo "ALL_DONE rc=0 $(date -Is)" | tee -a "$STATUS"
