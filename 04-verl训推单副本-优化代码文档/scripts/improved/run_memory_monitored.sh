#!/usr/bin/env bash
# Run one experiment command while sampling whole-node memory on node1/node2/node3.
# Usage: run_memory_monitored.sh RUN_NAME INTERVAL_SECONDS -- command args...
set -uo pipefail
run=${1:?usage: run_memory_monitored.sh RUN_NAME INTERVAL_SECONDS -- command ...}
interval=${2:?missing interval}
shift 2
[[ ${1:-} == -- ]] && shift
ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
cd "$ROOT"
mkdir -p logs results
bash scripts/monitor_memory_detail.sh "logs/$run.memory-detail.jsonl" "$interval" \
  > "logs/$run.memory-monitor.log" 2>&1 &
monitor_pid=$!
sleep 5
"$@"
rc=$?
sleep 4
kill "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" 2>/dev/null || true
printf '%s\n' "$rc" > "results/$run.exit-code"
exit "$rc"
