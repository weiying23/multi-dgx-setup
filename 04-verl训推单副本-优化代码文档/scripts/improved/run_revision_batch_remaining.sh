#!/usr/bin/env bash
# Sequential, memory-monitored A/B + control runs for the 3B/27B revision.
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
cd "$ROOT"
BATCH_LOG="$ROOT/logs/revision-batch-remaining.log"
STATUS="$ROOT/logs/revision-batch-remaining-status.txt"
mkdir -p logs results
clean_run() {
  local run="$1"
  for target in node2 node3; do
    ssh -n -o BatchMode=yes "$target" "docker exec q38-mg rm -rf /workspace/learning/pp3-single-opt/output/$run /workspace/learning/pp3-single-opt/output/${run}-rollout" 2>/dev/null || true
  done
  docker exec q38-mg rm -rf "/workspace/learning/pp3-single-opt/output/$run" "/workspace/learning/pp3-single-opt/output/${run}-rollout" 2>/dev/null || true
}
run_3b() {
  local arm="$1" run="$2"
  local envv="TOTAL_STEPS=4 SAVE_FREQ=-1 MAX_RESPONSE_LENGTH=768 TEMPERATURE=1.0 TOP_K=-1 LOGP_PROBS_MODE=processed_logprobs IGNORE_EOS=true FILTER_GROUPS=false KV_CACHE_BYTES=67108864 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 VERL_MEMORY_TRACE=0 VERL_MEMORY_PHASE_MARKERS=1 ROLLOUT_DATA_DIR=/workspace/learning/pp3-single-opt/output/${run}-rollout RUN_NAME=$run OUTPUT=/workspace/learning/pp3-single-opt/output/$run"
  case "$arm" in
    3b_native_full)
      envv="$envv SHARE_MEGATRON_BASE=false ENFORCE_EAGER=false" ;;
    3b_native_piecewise)
      envv="$envv SHARE_MEGATRON_BASE=false ENFORCE_EAGER=false VLLM_CUDAGRAPH_MODE=PIECEWISE" ;;
    3b_shared)
      envv="$envv SHARE_MEGATRON_BASE=true ENFORCE_EAGER=false" ;;
    3b_native_aligned)
      envv="$envv SHARE_MEGATRON_BASE=false ENFORCE_EAGER=false VLLM_CUDAGRAPH_MODE=PIECEWISE QKV_STORAGE_LAYOUT=projection_contiguous INIT_ROLLOUT_BEFORE_ACTOR=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False" ;;
    *) echo "unknown 3b arm $arm" >&2; return 2 ;;
  esac
  clean_run "$run"
  bash scripts/run_memory_monitored.sh "$run" 2 -- docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && $envv bash scripts/run_q25_3b_pp3_single.sh" > "logs/$run.log" 2>&1
  local rc=$?
  python3 diagnostics/summarize_perfmem.py "$run" --output "results/$run.summary.json" >> "$BATCH_LOG" 2>&1 || true
  echo "$(date -Is) $arm $run rc=$rc" >> "$STATUS"
  return $rc
}
run_27b() {
  local arm="$1" run="$2"
  local envv="MODEL=/opt/models/Qwen3.8-27B-BF16-DEQUANT TOTAL_STEPS=4 SAVE_FREQ=-1 MAX_RESPONSE_LENGTH=64 TEMPERATURE=0 TOP_K=-1 LOGP_PROBS_MODE=processed_logprobs IGNORE_EOS=true FILTER_GROUPS=false KV_CACHE_BYTES=536870912 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 VERL_MEMORY_TRACE=0 VERL_MEMORY_PHASE_MARKERS=1 ROLLOUT_DATA_DIR=/workspace/learning/pp3-single-opt/output/${run}-rollout ENFORCE_EAGER=true VLLM_CUDAGRAPH_MODE=PIECEWISE RUN_NAME=$run OUTPUT=/workspace/learning/pp3-single-opt/output/$run"
  case "$arm" in
    27b_native)
      envv="$envv SHARE_MEGATRON_BASE=false" ;;
    27b_shared)
      envv="$envv SHARE_MEGATRON_BASE=true" ;;
    27b_native_gdn_triton)
      envv="$envv SHARE_MEGATRON_BASE=false QKV_STORAGE_LAYOUT=projection_contiguous VLLM_GDN_DECODE_KERNEL=triton" ;;
    *) echo "unknown 27b arm $arm" >&2; return 2 ;;
  esac
  clean_run "$run"
  bash scripts/run_memory_monitored.sh "$run" 2 -- docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && $envv bash scripts/run_q38_27b_bf16_ipc.sh" > "logs/$run.log" 2>&1
  local rc=$?
  python3 diagnostics/summarize_perfmem.py "$run" --output "results/$run.summary.json" >> "$BATCH_LOG" 2>&1 || true
  echo "$(date -Is) $arm $run rc=$rc" >> "$STATUS"
  return $rc
}
mapfile -t RUN_LINES < <(python3 -c 'import json; [print(x["arm"], x["run"]) for x in json.load(open("results/revision_batch_manifest_remaining.json"))]')
for line in "${RUN_LINES[@]}"; do
  read -r arm run <<< "$line"
  echo "$(date -Is) START $arm $run" >> "$STATUS"
  case "$arm" in
    3b_*) run_3b "$arm" "$run" < /dev/null ;;
    27b_*) run_27b "$arm" "$run" < /dev/null ;;
  esac
  echo "$(date -Is) DONE $arm $run" >> "$BATCH_LOG"
done
echo "$(date -Is) REMAINING_BATCH_COMPLETE" >> "$STATUS"
