#!/usr/bin/env bash
# Host-side launcher for one 3B GPU job, including dump/rollout collection from all nodes.
set -uo pipefail
HOST_ROOT=/home/shanhaizhibian/yw/learning/pp3-single-opt
RUN="$1"; shift
SCRIPT="$1"; shift
RUN_DIR="$HOST_ROOT/results/precision_closure/runs/$RUN"
OUT_DIR="$HOST_ROOT/results/precision_closure/output/$RUN"
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 90
fi
mkdir -p "$RUN_DIR"
{
  echo "run_name=$RUN"
  echo "script=$SCRIPT"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  printf '%s\n' "$@"
} > "$RUN_DIR/command.txt"
for target in node2 node3; do
  if [[ $target == node2 ]]; then base=/home/user; else base=/home/j00937444; fi
  ssh -n -o BatchMode=yes "$target" "mkdir -p $base/yw/learning/pp3-single-opt/results/precision_closure/runs/$RUN $base/yw/learning/pp3-single-opt/results/precision_closure/output/$RUN" || {
    echo "failed to create run dir on $target" >&2; exit 91; }
done
docker exec q38-mg bash -lc "mkdir -p /workspace/learning/pp3-single-opt/results/precision_closure/runs/$RUN /workspace/learning/pp3-single-opt/results/precision_closure/output/$RUN"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && exec env \"\$@\" PRINT_ONLY=1 bash scripts/$SCRIPT" _ "$@" > "$RUN_DIR/render.log" 2>&1
render_rc=$?
echo "$render_rc" > "$RUN_DIR/render.exit-code"
if [[ $render_rc -ne 0 ]]; then
  echo "render_failed=$render_rc" >> "$RUN_DIR/command.txt"
  echo "done_at=$(date -Is)" >> "$RUN_DIR/command.txt"
  exit "$render_rc"
fi
echo "render_exit=0" >> "$RUN_DIR/command.txt"
docker exec q38-mg bash -lc "cd /workspace/learning/pp3-single-opt && exec env \"\$@\" bash scripts/$SCRIPT" _ "$@" > "$RUN_DIR/run.log" 2>&1
rc=$?
echo "$rc" > "$RUN_DIR/exit-code"
echo "exit_code=$rc" >> "$RUN_DIR/command.txt"
echo "done_at=$(date -Is)" >> "$RUN_DIR/command.txt"
# Snapshot node1's output tree into the run directory as well.
mkdir -p "$RUN_DIR/output_from_node1"
cp -a "$OUT_DIR/." "$RUN_DIR/output_from_node1/" 2>/dev/null || true
# Collect files written on node2/node3 from both runs and output trees.
for target in node2 node3; do
  if [[ $target == node2 ]]; then base=/home/user; else base=/home/j00937444; fi
  mkdir -p "$RUN_DIR/from_$target"
  ssh -n -o BatchMode=yes "$target" "docker exec q38-mg tar -C /workspace/learning/pp3-single-opt/results/precision_closure/runs/$RUN -cf - . 2>/dev/null" | tar -C "$RUN_DIR/from_$target" -xf - 2>/dev/null || true
  mkdir -p "$RUN_DIR/output_from_$target"
  ssh -n -o BatchMode=yes "$target" "docker exec q38-mg tar -C /workspace/learning/pp3-single-opt/results/precision_closure/output/$RUN -cf - . 2>/dev/null" | tar -C "$RUN_DIR/output_from_$target" -xf - 2>/dev/null || true
done
exit "$rc"
