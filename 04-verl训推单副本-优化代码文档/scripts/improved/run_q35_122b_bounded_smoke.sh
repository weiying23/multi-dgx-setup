#!/usr/bin/env bash
# Launch one detached bounded Qwen3.5-122B-A10B MoE shared-base smoke run on the
# 3-node Ray cluster. Records render/exit metadata and keeps raw logs/env.
# Usage: run_q35_122b_bounded_smoke.sh <unique-run-name>
set -uo pipefail
ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
cd "$ROOT"
RUN=${1:?usage: run_q35_122b_bounded_smoke.sh RUN_NAME}
RESULT_DIR=${RESULT_DIR:-$ROOT/results/qwen35_122b_bringup_20261218/smoke/$RUN}
if [[ -e $RESULT_DIR ]]; then
  echo "Refusing to reuse smoke result dir: $RESULT_DIR" >&2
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
cat > "$RESULT_DIR/command.txt" <<EOF
run=$RUN
cmd=scripts/run_q35_122b_a10b_bf16_ipc.sh
render=PRINT_ONLY=1
seed=42
total_steps=1
save_freq=-1
max_response_length=${MAX_RESPONSE_LENGTH:-128}
model=/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT
layout=Et*16|t*16|t*16L
moe_backend=triton
contiguous_moe_experts=1
EOF
env | sort > "$RESULT_DIR/env.host.node1.txt"
docker exec q38-mg bash -lc 'env | sort' > "$RESULT_DIR/env.container.node1.txt"
ssh -o BatchMode=yes node2 'docker exec q38-mg bash -lc "env | sort"' > "$RESULT_DIR/env.container.node2.txt"
ssh -o BatchMode=yes node3 'docker exec q38-mg bash -lc "env | sort"' > "$RESULT_DIR/env.container.node3.txt"
for target in node1 node2 node3; do
  if [[ $target == node1 ]]; then
    docker exec q38-mg mkdir -p "/workspace/learning/pp3-single-opt/output/$RUN"
  else
    ssh -o BatchMode=yes "$target" "docker exec q38-mg mkdir -p /workspace/learning/pp3-single-opt/output/$RUN"
  fi
done

DOCKER_ENV=(
  -e RUN_NAME="$RUN"
  -e TOTAL_STEPS="${TOTAL_STEPS:-1}"
  -e SAVE_FREQ="${SAVE_FREQ:--1}"
  -e MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-128}"
  -e TEMPERATURE="${TEMPERATURE:-1.0}"
  -e TOP_K="${TOP_K:--1}"
  -e LOGP_PROBS_MODE="${LOGP_PROBS_MODE:-processed_logprobs}"
  -e CALCULATE_LOG_PROBS="${CALCULATE_LOG_PROBS:-true}"
  -e SHUFFLE="${SHUFFLE:-true}"
  -e FILTER_GROUPS="${FILTER_GROUPS:-false}"
  -e IGNORE_EOS="${IGNORE_EOS:-false}"
  -e ENFORCE_EAGER="${ENFORCE_EAGER:-true}"
  -e KV_CACHE_BYTES="${KV_CACHE_BYTES:-536870912}"
  -e NCCL_MIN_NCHANNELS=1
  -e NCCL_MAX_NCHANNELS=1
  -e SHARE_MEGATRON_BASE=true
  -e MOE_BACKEND="${MOE_BACKEND:-triton}"
  -e VERL_CONTIGUOUS_MOE_EXPERTS="${VERL_CONTIGUOUS_MOE_EXPERTS:-1}"
  -e VERL_MEMORY_TRACE="${VERL_MEMORY_TRACE:-0}"
  -e VERL_MEMORY_PHASE_MARKERS="${VERL_MEMORY_PHASE_MARKERS:-1}"
  -e VERL_BASE_CONTENT_AUDIT="${VERL_BASE_CONTENT_AUDIT:-0}"
)
printf '%q ' docker exec "${DOCKER_ENV[@]}" -e PRINT_ONLY=1 q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && PRINT_ONLY=1 bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/render.command.txt"
echo >> "$RESULT_DIR/render.command.txt"
printf '%q ' docker exec "${DOCKER_ENV[@]}" q38-mg bash -lc \
  "cd /workspace/learning/pp3-single-opt && bash scripts/run_q35_122b_a10b_bf16_ipc.sh" \
  > "$RESULT_DIR/smoke.command.txt"
echo >> "$RESULT_DIR/smoke.command.txt"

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
  > "$RESULT_DIR/smoke.log" 2>&1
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
exit "$rc"
