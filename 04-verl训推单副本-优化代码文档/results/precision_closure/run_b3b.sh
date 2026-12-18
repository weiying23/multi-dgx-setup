#!/usr/bin/env bash
# 3B phase-B runs: real rollout -> backward, native(aligned) vs shared.
set -uo pipefail
PC=/home/shanhaizhibian/yw/learning/pp3-single-opt/results/precision_closure
MODE=${1:?mode smoke|main}
case "$MODE" in
  smoke) NP=2; BATCH=2; STEPS=1; EPOCHS=1;;
  main)  NP=8; BATCH=8; STEPS=3; EPOCHS=3;;
  *) echo "unknown mode $MODE" >&2; exit 2;;
esac
run_one() {
  local arm="$1" run="$2"
  local extra=()
  if [[ $arm == native ]]; then
    extra=(SHARE_MEGATRON_BASE=false VERL_BASE_CONTENT_AUDIT=0)
  else
    extra=(SHARE_MEGATRON_BASE=true VERL_BASE_CONTENT_AUDIT=1)
  fi
  local out="/workspace/learning/pp3-single-opt/results/precision_closure/output/$run"
  "$PC/run_job_3b.sh" "$run" run_q25_3b_pp3_single.sh \
    "RUN_NAME=$run" "OUTPUT=$out" \
    "DATA=/workspace/learning/pp3-single-opt/results/precision_closure/fixtures/train-natural-3b-${NP}prompts.parquet" \
    "TOTAL_STEPS=$STEPS" "TOTAL_EPOCHS=$EPOCHS" \
    "TRAIN_BATCH_SIZE=$BATCH" "GEN_BATCH_SIZE=$BATCH" "PPO_MINI_BATCH_SIZE=$BATCH" \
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
}
TAG=${B_TAG:-}
if [[ $MODE == smoke ]]; then
  for r in r1 r2; do
    run_one native "clos-3b-b-smoke-native-${r}${TAG}" || exit $?
    run_one shared "clos-3b-b-smoke-shared-${r}${TAG}" || exit $?
  done
else
  run_one native "clos-3b-b-main-native-r1" || exit $?
  run_one shared "clos-3b-b-main-shared-r1" || exit $?
fi
