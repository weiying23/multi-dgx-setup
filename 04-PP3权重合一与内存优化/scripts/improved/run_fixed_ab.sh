#!/usr/bin/env bash
# Three fresh, isolated four-step runs with identical response lengths and KV capacity.
set -uo pipefail
HOST_BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CBASE=/workspace/learning/pp3-single-opt
MONITOR_PID=
cleanup() {
  if [[ -n $MONITOR_PID ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

run_case() {
  local name=$1 pp=$2 agents=$3 param_offload=$4 optimizer_offload=$5
  local run_name="q25-3b-fixed-${name}-v1"
  local log="$HOST_BASE/logs/${run_name}.log"
  local monitor="$HOST_BASE/logs/${run_name}.system.jsonl"
  [[ ! -e $log && ! -e $monitor && ! -e $HOST_BASE/output/$run_name ]] || {
    echo "Refusing to reuse experiment path for $run_name" >&2
    return 2
  }
  bash "$HOST_BASE/scripts/monitor_nodes.sh" "$monitor" 10 &
  MONITOR_PID=$!
  docker exec \
    -e RAY_AUTH_MODE=disabled -e RAY_memory_usage_threshold=0.99 \
    -e RUN_NAME="$run_name" -e TOTAL_STEPS=4 -e SAVE_FREQ=-1 \
    -e ROLLOUT_PP="$pp" -e AGENT_WORKERS="$agents" \
    -e PARAM_OFFLOAD="$param_offload" -e OPTIMIZER_OFFLOAD="$optimizer_offload" \
    -e FILTER_GROUPS=false -e IGNORE_EOS=true -e KV_CACHE_BYTES=8589934592 \
    q38-mg bash "$CBASE/scripts/run_q25_3b_pp3_single.sh" > "$log" 2>&1
  local status=$?
  cleanup
  MONITOR_PID=
  printf '%s\n' "$status" > "$HOST_BASE/results/${run_name}.exit"
  return "$status"
}

run_case three-tp1-offload-on 1 3 true true || exit $?
run_case three-tp1-offload-off 1 3 false false || exit $?
run_case single-pp3-offload-off 3 1 false false || exit $?

python3 "$HOST_BASE/scripts/summarize_run.py" \
  "$HOST_BASE/logs/q25-3b-fixed-three-tp1-offload-on-v1.log" \
  "$HOST_BASE/logs/q25-3b-fixed-three-tp1-offload-off-v1.log" \
  "$HOST_BASE/logs/q25-3b-fixed-single-pp3-offload-off-v1.log" \
  --output "$HOST_BASE/results/fixed-ab-summary.json" >/dev/null
python3 "$HOST_BASE/scripts/summarize_system.py" \
  "$HOST_BASE/logs/q25-3b-fixed-three-tp1-offload-on-v1.system.jsonl" \
  "$HOST_BASE/logs/q25-3b-fixed-three-tp1-offload-off-v1.system.jsonl" \
  "$HOST_BASE/logs/q25-3b-fixed-single-pp3-offload-off-v1.system.jsonl" \
  --output "$HOST_BASE/results/fixed-ab-system-summary.json" >/dev/null
python3 "$HOST_BASE/scripts/validate_fixed_ab.py"
