#!/usr/bin/env bash
# Runs after the revision perfmem batch: 27B delta parity reruns + multi-prompt
# nonzero-advantage fixed-response actor precision A/B.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
cd "$ROOT"
STATUS="$ROOT/logs/post-batch-status.txt"
mkdir -p logs results/train_parity
clean_run() {
  local run="$1"
  for target in node2 node3; do
    ssh -n -o BatchMode=yes "$target" "docker exec q38-mg rm -rf /workspace/learning/pp3-single-opt/output/$run /workspace/learning/pp3-single-opt/output/${run}-rollout" 2>/dev/null || true
  done
  docker exec q38-mg rm -rf "/workspace/learning/pp3-single-opt/output/$run" "/workspace/learning/pp3-single-opt/output/${run}-rollout" 2>/dev/null || true
}
copy_dump() {
  local run="$1"
  rm -rf "results/train_parity/$run"
  mkdir -p "results/train_parity/$run"
  docker exec q38-mg bash -lc "cp -a /workspace/learning/pp3-single-opt/output/$run/parity_dump/. /workspace/learning/pp3-single-opt/results/train_parity/$run/ 2>/dev/null || true"
}
run_3b() {
  local arm="$1" run="$2" data="$3" fixture="$4" steps="$5" shuffle="$6"
  local envv="DATA=$data TOTAL_STEPS=$steps SAVE_FREQ=-1 MAX_RESPONSE_LENGTH=64 TEMPERATURE=1.0 TOP_K=-1 LOGP_PROBS_MODE=raw_logprobs CALCULATE_LOG_PROBS=false SHUFFLE=$shuffle IGNORE_EOS=true FILTER_GROUPS=false KV_CACHE_BYTES=67108864 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 VERL_MEMORY_TRACE=0 VERL_MEMORY_PHASE_MARKERS=0 ROLLOUT_DATA_DIR=/workspace/learning/pp3-single-opt/output/${run}-rollout VERL_TRAIN_PARITY_DUMP_DIR=/workspace/learning/pp3-single-opt/output/$run/parity_dump VERL_TRAIN_PARITY_FIXED_RESPONSES=$fixture FULL_DETERMINISM=true ENFORCE_EAGER=false VLLM_CUDAGRAPH_MODE=PIECEWISE INIT_ROLLOUT_BEFORE_ACTOR=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False RUN_NAME=$run OUTPUT=/workspace/learning/pp3-single-opt/output/$run"
  case "$arm" in
    3b_native_contig) envv="$envv SHARE_MEGATRON_BASE=false QKV_STORAGE_LAYOUT=projection_contiguous VERL_BASE_CONTENT_AUDIT=0" ;;
    3b_shared) envv="$envv SHARE_MEGATRON_BASE=true VERL_BASE_CONTENT_AUDIT=1" ;;
    *) return 2 ;;
  esac
  clean_run "$run"
  bash scripts/run_memory_monitored.sh "$run" 2 -- docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && $envv bash scripts/run_q25_3b_pp3_single.sh" > "logs/$run.log" 2>&1
  local rc=$?
  copy_dump "$run"
  echo "$(date -Is) $arm $run rc=$rc" >> "$STATUS"
  return $rc
}
run_27b() {
  local arm="$1" run="$2" data="$3" fixture="$4" steps="$5" shuffle="$6"
  local envv="MODEL=/opt/models/Qwen3.8-27B-BF16-DEQUANT DATA=$data TOTAL_STEPS=$steps SAVE_FREQ=-1 MAX_RESPONSE_LENGTH=64 TEMPERATURE=1.0 TOP_K=-1 LOGP_PROBS_MODE=raw_logprobs CALCULATE_LOG_PROBS=false SHUFFLE=$shuffle IGNORE_EOS=true FILTER_GROUPS=false KV_CACHE_BYTES=536870912 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 VERL_MEMORY_TRACE=0 VERL_MEMORY_PHASE_MARKERS=0 ROLLOUT_DATA_DIR=/workspace/learning/pp3-single-opt/output/${run}-rollout VERL_TRAIN_PARITY_DUMP_DIR=/workspace/learning/pp3-single-opt/output/$run/parity_dump VERL_TRAIN_PARITY_FIXED_RESPONSES=$fixture FULL_DETERMINISM=false ENFORCE_EAGER=true VLLM_CUDAGRAPH_MODE=PIECEWISE INIT_ROLLOUT_BEFORE_ACTOR=false RUN_NAME=$run OUTPUT=/workspace/learning/pp3-single-opt/output/$run"
  case "$arm" in
    27b_native_contig) envv="$envv SHARE_MEGATRON_BASE=false QKV_STORAGE_LAYOUT=projection_contiguous VERL_BASE_CONTENT_AUDIT=0" ;;
    27b_shared) envv="$envv SHARE_MEGATRON_BASE=true VERL_BASE_CONTENT_AUDIT=1" ;;
    *) return 2 ;;
  esac
  clean_run "$run"
  bash scripts/run_memory_monitored.sh "$run" 2 -- docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && $envv bash scripts/run_q38_27b_bf16_ipc.sh" > "logs/$run.log" 2>&1
  local rc=$?
  copy_dump "$run"
  echo "$(date -Is) $arm $run rc=$rc" >> "$STATUS"
  return $rc
}

# 1) 27B training parity reruns with larger delta snapshot limit (numeric adapter/optimizer deltas).
run_27b 27b_shared parity-27b-shared-delta-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-one-prompt-x3.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-27b.json 3 true
run_27b 27b_native_contig parity-27b-native-contig-delta-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-one-prompt-x3.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-27b.json 3 true

# 2) Multi-prompt, correct+wrong fixed-response, nonzero-advantage actor precision A/B.
run_3b 3b_native_contig prec-3b-multiprompt-native-contig-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-4prompts.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-multi-3b.json 4 false
run_3b 3b_shared prec-3b-multiprompt-shared-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-4prompts.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-multi-3b.json 4 false
run_27b 27b_native_contig prec-27b-multiprompt-native-contig-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-4prompts.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-multi-27b.json 4 false
run_27b 27b_shared prec-27b-multiprompt-shared-20261217-a /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/train-parity-4prompts.parquet /workspace/learning/pp3-single-opt/diagnostics/parity_fixtures/fixed-responses-multi-27b.json 4 false
echo "$(date -Is) POST_BATCH_COMPLETE" >> "$STATUS"
