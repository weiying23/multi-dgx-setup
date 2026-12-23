#!/usr/bin/env bash
# Launch one detached Qwen3.5-122B-A10B MoE acceptance run on the 3-node Ray
# cluster. Captures render/exit metadata, host/container env, memory trace and
# raw Ray logs. Refuses to reuse any result/output run directory.
# Usage: run_q35_122b_acceptance_case.sh <unique-run-name>
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
cd "$ROOT"
RUN=${1:?usage: run_q35_122b_acceptance_case.sh RUN_NAME}
RESULT_DIR=${RESULT_DIR:-$ROOT/results/qwen35_122b_bringup_20261218/acceptance/runs/$RUN}
if [[ -e $RESULT_DIR ]]; then
  echo "Refusing to reuse acceptance result dir: $RESULT_DIR" >&2
  exit 3
fi
if [[ -e output/$RUN || -e "output/${RUN}-rollout" ]]; then
  echo "Refusing to reuse local output dir for run: $RUN" >&2
  exit 3
fi
for n in node2 node3; do
  if ssh -o BatchMode=yes "$n" "test -e /workspace/learning/pp3-single-opt/output/$RUN"; then
    echo "Refusing to reuse remote output dir on $n: $RUN" >&2
    exit 3
  fi
done
mkdir -p "$RESULT_DIR"
PRECHECK_LOG="$RESULT_DIR/precheck.log"
: > "$PRECHECK_LOG"
precheck_fixture() {
  local label="$1" path="$2" h1 h2 h3
  h1=$(docker exec q38-mg sha256sum -- "$path" 2>/dev/null | awk '{print $1}')
  h2=$(ssh -o BatchMode=yes node2 "docker exec q38-mg sha256sum -- '$path' 2>/dev/null" | awk '{print $1}')
  h3=$(ssh -o BatchMode=yes node3 "docker exec q38-mg sha256sum -- '$path' 2>/dev/null" | awk '{print $1}')
  if [[ -z $h1 || -z $h2 || -z $h3 ]]; then
    echo "PRECHECK_FAIL label=$label path=$path missing node1=${h1:-MISSING} node2=${h2:-MISSING} node3=${h3:-MISSING}" | tee -a "$PRECHECK_LOG" >&2
    return 1
  fi
  if [[ $h1 != "$h2" || $h1 != "$h3" ]]; then
    echo "PRECHECK_FAIL label=$label path=$path sha_mismatch node1=$h1 node2=$h2 node3=$h3" | tee -a "$PRECHECK_LOG" >&2
    return 1
  fi
  echo "PRECHECK_OK label=$label path=$path sha256=$h1 node1=node2=node3" | tee -a "$PRECHECK_LOG"
  return 0
}
precheck_rc=0
[[ -z ${DATA:-} ]] || precheck_fixture DATA "$DATA" || precheck_rc=4
[[ -z ${VERL_TRAIN_PARITY_FIXED_RESPONSES:-} ]] || precheck_fixture FIXED_RESPONSES "$VERL_TRAIN_PARITY_FIXED_RESPONSES" || precheck_rc=4
[[ -z ${VERL_PRECISION_CLOSURE_FIXTURE:-} ]] || precheck_fixture PRECISION_CLOSURE_FIXTURE "$VERL_PRECISION_CLOSURE_FIXTURE" || precheck_rc=4
if [[ $precheck_rc -ne 0 ]]; then
  echo "$precheck_rc" > "$RESULT_DIR/exit-code"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) PRECHECK_FAILED rc=$precheck_rc" > "$RESULT_DIR/status.txt"
  exit "$precheck_rc"
fi
cat > "$RESULT_DIR/command.txt" <<EOF
run=$RUN
cmd=scripts/run_q35_122b_a10b_bf16_ipc.sh
render=PRINT_ONLY=1
seed=${SEED:-42}
total_steps=${TOTAL_STEPS:-1}
save_freq=${SAVE_FREQ:--1}
max_response_length=${MAX_RESPONSE_LENGTH:-128}
temperature=${TEMPERATURE:-1.0}
ignore_eos=${IGNORE_EOS:-false}
max_prompt_length=${MAX_PROMPT_LENGTH:-256}
max_model_len=${MAX_MODEL_LEN:-1024}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-1024}
prompts_per_step=${PROMPTS_PER_STEP:-1}
calculate_log_probs=${CALCULATE_LOG_PROBS:-true}
data=${DATA:-}
fixed_responses=${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}
parity_dump_dir=${VERL_TRAIN_PARITY_DUMP_DIR:-}
rollout_data_dir=${ROLLOUT_DATA_DIR:-}
resume_mode=${RESUME_MODE:-disable}
resume_from_path=${RESUME_FROM_PATH:-}
base_content_audit=${VERL_BASE_CONTENT_AUDIT:-0}
model=/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT
layout=Et*16|t*16|t*16L
moe_backend=${MOE_BACKEND:-triton}
contiguous_moe_experts=${VERL_CONTIGUOUS_MOE_EXPERTS:-1}
native_norm_add_fp32=${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}
EOF
env | sort > "$RESULT_DIR/env.host.node1.txt"
docker exec q38-mg bash -lc 'env | sort' > "$RESULT_DIR/env.container.node1.txt"
ssh -o BatchMode=yes node2 'docker exec q38-mg bash -lc "env | sort"' > "$RESULT_DIR/env.container.node2.txt"
ssh -o BatchMode=yes node3 'docker exec q38-mg bash -lc "env | sort"' > "$RESULT_DIR/env.container.node3.txt"
for target in node1 node2 node3; do
  if [[ $target == node1 ]]; then
    docker exec q38-mg mkdir -p "/workspace/learning/pp3-single-opt/output/$RUN" "/workspace/learning/pp3-single-opt/output/$RUN/rollout" "/workspace/learning/pp3-single-opt/output/$RUN/parity_dump"
  else
    ssh -o BatchMode=yes "$target" "docker exec q38-mg mkdir -p /workspace/learning/pp3-single-opt/output/$RUN /workspace/learning/pp3-single-opt/output/$RUN/rollout /workspace/learning/pp3-single-opt/output/$RUN/parity_dump"
  fi
done

DOCKER_ENV=(
  -e RUN_NAME="$RUN"
  -e SEED="${SEED:-42}"
  -e TOTAL_STEPS="${TOTAL_STEPS:-1}"
  -e SAVE_FREQ="${SAVE_FREQ:--1}"
  -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-128}"
  -e MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-256}"
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-1024}"
  -e MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
  -e PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-1}"
  -e MICRO_BATCH="${MICRO_BATCH:-1}"
  -e USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-false}"
  -e ENTROPY_CHUNKING="${ENTROPY_CHUNKING:-false}"
  -e EMPTY_CACHE_PER_MICRO_BATCH="${EMPTY_CACHE_PER_MICRO_BATCH:-0}"
  -e LOGPROB_ENTROPY="${LOGPROB_ENTROPY:-1}"
  -e CHUNKED_LOGPROBS="${CHUNKED_LOGPROBS:-0}"
  -e TEMPERATURE="${TEMPERATURE:-1.0}"
  -e TOP_K="${TOP_K:--1}"
  -e LOGP_PROBS_MODE="${LOGP_PROBS_MODE:-processed_logprobs}"
  -e CALCULATE_LOG_PROBS="${CALCULATE_LOG_PROBS:-true}"
  -e SHUFFLE="${SHUFFLE:-true}"
  -e FILTER_GROUPS="${FILTER_GROUPS:-false}"
  -e IGNORE_EOS="${IGNORE_EOS:-false}"
  -e MAX_NUM_SEQS="${MAX_NUM_SEQS:-3}"
  -e AGENT_WORKERS="${AGENT_WORKERS:-1}"
  -e ENFORCE_EAGER="${ENFORCE_EAGER:-true}"
  -e VLLM_CUDAGRAPH_MODE="${VLLM_CUDAGRAPH_MODE:-}"
  -e VLLM_GDN_DECODE_KERNEL="${VLLM_GDN_DECODE_KERNEL:-}"
  -e FULL_DETERMINISM="${FULL_DETERMINISM:-false}"
  -e VERL_TEST_NATIVE_NORM_ADD_FP32="${VERL_TEST_NATIVE_NORM_ADD_FP32:-0}"
  -e KV_CACHE_BYTES="${KV_CACHE_BYTES:-536870912}"
  -e GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.20}"
  -e NCCL_MIN_NCHANNELS=1
  -e NCCL_MAX_NCHANNELS=1
  -e SHARE_MEGATRON_BASE="${SHARE_MEGATRON_BASE:-true}"
  -e MOE_BACKEND="${MOE_BACKEND:-triton}"
  -e VERL_CONTIGUOUS_MOE_EXPERTS="${VERL_CONTIGUOUS_MOE_EXPERTS:-1}"
  -e VERL_MEMORY_TRACE="${VERL_MEMORY_TRACE:-0}"
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-}"
  -e VERL_MEM_SNAPSHOT_DIR="${VERL_MEM_SNAPSHOT_DIR:-}"
  -e VERL_MEMORY_PHASE_MARKERS="${VERL_MEMORY_PHASE_MARKERS:-1}"
  -e VERL_BASE_CONTENT_AUDIT="${VERL_BASE_CONTENT_AUDIT:-0}"
  -e EXTRA_TRAINER_ARGS="${EXTRA_TRAINER_ARGS:-}"
  -e DATA="${DATA:-}"
  -e VERL_MOE_FP8_INPLACE="${VERL_MOE_FP8_INPLACE:-0}"
  -e VERL_MOE_FP8_SCALES_PATH="${VERL_MOE_FP8_SCALES_PATH:-}"
  -e VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-}"
  -e VERL_TRAIN_PARITY_FIXED_RESPONSES="${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}"
  -e VERL_TRAIN_PARITY_DUMP_DIR="${VERL_TRAIN_PARITY_DUMP_DIR:-}"
  -e ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-}"
  -e RESUME_MODE="${RESUME_MODE:-disable}"
  -e RESUME_FROM_PATH="${RESUME_FROM_PATH:-}"
  -e ADAPTER="${ADAPTER:-}"
)
printf '%q ' docker exec "${DOCKER_ENV[@]}" -e PRINT_ONLY=1 q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && PRINT_ONLY=1 bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/render.command.txt"
echo >> "$RESULT_DIR/render.command.txt"
printf '%q ' docker exec "${DOCKER_ENV[@]}" q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/acceptance.command.txt"
echo >> "$RESULT_DIR/acceptance.command.txt"

START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "$START_UTC" > "$RESULT_DIR/start_utc.txt"
docker exec "${DOCKER_ENV[@]}" -e PRINT_ONLY=1 q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && PRINT_ONLY=1 bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/render.log" 2>&1
rr=$?
echo "$rr" > "$RESULT_DIR/render.exit-code"
if [[ $rr -ne 0 ]]; then
  echo "$rr" > "$RESULT_DIR/exit-code"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) RENDER_FAILED rc=$rr" > "$RESULT_DIR/status.txt"
  exit "$rr"
fi

bash scripts/run_memory_monitored.sh "$RUN" 2 -- \
  docker exec "${DOCKER_ENV[@]}" q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/run.log" 2>&1
rc=$?
echo "$rc" > "$RESULT_DIR/exit-code"
cp "results/$RUN.exit-code" "$RESULT_DIR/results.exit-code" 2>/dev/null || true
cp "logs/$RUN.memory-monitor.log" "$RESULT_DIR/memory-monitor.log" 2>/dev/null || true
if [[ -f logs/$RUN.memory-detail.jsonl ]]; then
  cp "logs/$RUN.memory-detail.jsonl" "$RESULT_DIR/memory-detail.jsonl" 2>/dev/null || true
fi
END_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "$END_UTC" > "$RESULT_DIR/end_utc.txt"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DONE rc=$rc" > "$RESULT_DIR/status.txt"
# Preserve logs/results in the acceptance tree and clean large duplicate memory detail in logs/.
if [[ -f $RESULT_DIR/memory-detail.jsonl ]]; then
  rm -f "logs/$RUN.memory-detail.jsonl"
fi
exit "$rc"
