#!/usr/bin/env bash
# Launch/stop standalone PP3 eval server on node1/node2/node3 containers.
set -euo pipefail
ACTION=${1:-start}
TAG=${2:-eval122b-pp3}
ROOT=/workspace/learning/pp3-single-opt
run_local() { docker exec -d q38-mg bash -lc "cd $ROOT && exec bash scripts/eval_122b_vllm_server.sh 0 $TAG"; }
run_remote() { local node=$1 rank=$2; ssh "$node" "docker exec -d q38-mg bash -lc 'cd $ROOT && exec bash scripts/eval_122b_vllm_server.sh $rank $TAG'"; }
run_cmd() {
  local node=$1 cmd=$2
  if [[ "$node" == local ]]; then docker exec q38-mg bash -lc "$cmd"; else ssh "$node" "docker exec q38-mg bash -lc '$cmd'"; fi
}
if [[ "$ACTION" == start ]]; then
  run_remote node2 1
  run_remote node3 2
  sleep 2
  run_local
  echo "launched $TAG"
elif [[ "$ACTION" == stop ]]; then
  for spec in 'local' 'node2' 'node3'; do
    run_cmd "$spec" "pkill -TERM -f 'vllm.entrypoints.cli.main serve .*--data-parallel-rpc-port 46560' || true" || true
  done
  echo "stopped $TAG"
elif [[ "$ACTION" == status ]]; then
  for spec in 'local 0' 'node2 1' 'node3 2'; do
    set -- $spec
    echo "=== node $1 rank $2"
    if [[ "$1" == local ]]; then NODE=local; else NODE=$1; fi
    run_cmd "$NODE" "ps -eo pid,etime,args | grep -E 'vllm.entrypoints.cli.main serve' | grep -v grep | head -4; echo '--- log'; tail -n 6 $ROOT/logs/eval_public/$TAG-rank$2.log 2>/dev/null" || true
  done
else
  echo "usage: $0 start|stop|status [TAG]" >&2
  exit 2
fi
