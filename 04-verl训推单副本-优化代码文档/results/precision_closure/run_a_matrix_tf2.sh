#!/usr/bin/env bash
# 27B teacher-forcing acceptance matrix: 4 arms x 3 runs in pre-registered order.
set -uo pipefail
ROOT_HOST=/home/shanhaizhibian/yw/learning/pp3-single-opt
PC="$ROOT_HOST/results/precision_closure"
FIXTURE="${FIXTURE:-/workspace/learning/pp3-single-opt/results/precision_closure/fixtures/teacher_forcing_27b_natural_58.json}"
FIXTURE_HOST="${FIXTURE_HOST:-$PC/fixtures/teacher_forcing_27b_natural_58.json}"
ORDER="$PC/a_run_order.json"
STATUS="$PC/matrix-a-tf2-status.txt"
echo "start $(date -Is) fixture=$FIXTURE" > "$STATUS"

while read -r arm rep run_name; do
  run_dir="$PC/runs/$run_name"
  if [[ -e "$run_dir" ]]; then
    echo "refusing existing run dir $run_dir" | tee -a "$STATUS"
    exit 90
  fi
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
    *) echo "unknown arm $arm" | tee -a "$STATUS"; exit 2 ;;
  esac
  echo "start $run_name arm=$arm rep=$rep $(date -Is)" | tee -a "$STATUS"
  "$PC/run_job.sh" "$run_name" run_q38_27b_bf16_ipc.sh "${common[@]}" "${extra[@]}"
  rc=$?
  echo "run_job_rc=$rc $run_name $(date -Is)" | tee -a "$STATUS"
  if [[ $rc -ne 0 ]]; then
    echo "STOP: run_job nonzero for $run_name" | tee -a "$STATUS"
    exit "$rc"
  fi
  python3 "$PC/check_run_scores.py" --fixture "$FIXTURE_HOST" --run-dir "$run_dir" | tee -a "$STATUS"
  crc=${PIPESTATUS[0]}
  if [[ $crc -ne 0 ]]; then
    echo "STOP: post-run validation failed for $run_name" | tee -a "$STATUS"
    exit "$crc"
  fi
done < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); [print(x["arm"], x["rep"], x["run_name"]) for x in d["order"]]' "$ORDER")
rc=$?
echo "matrix_done rc=$rc $(date -Is)" | tee -a "$STATUS"
exit "$rc"
