#!/usr/bin/env bash
# Stage 14: compressed-path fused_moe tile sweep on node1 (microbenchmark, no model run).
set -uo pipefail
D=/tmp/opencode/wd_20261223_perf
WD=/tmp/opencode/comp_sweep_20261223
OUT=/workspace/learning/pp3-single-opt/output
HOSTOUT=/home/shanhaizhibian/yw/learning/pp3-single-opt/output
SRC=/tmp/opencode/moe_compress_20261223
FM_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py
FM_SHA=21860340e4b409b01666e2ba0f0edae66b0f97b859756b174b573bab895cfaf7
FM_ORIG=$SRC/fused_moe.orig.py
FM_NEW=$SRC/fused_moe.patched.py
mkdir -p "$WD"
echo "comp_sweep" > "$D/active_run"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$WD/meta.log"; }
sha_of(){ docker exec q38-mg sha256sum "$FM_T" | awk '{print $1}'; }
write_node(){ docker exec -i q38-mg bash -lc "cat > $FM_T" < "$1"; }
restore(){
  local rc=$?
  docker exec -i q38-mg bash -lc "cat > $FM_T" < "$FM_ORIG"
  local s; s=$(sha_of)
  echo "node1 fm=$s" >> "$WD/restore_sha.txt"
  [[ $s == "$FM_SHA" ]] || log "RESTORE_SHA_MISMATCH $s"
  log "RESTORED rc=$rc"
  exit $rc
}
trap restore EXIT
: > "$WD/meta.log"; : > "$WD/restore_sha.txt"
got=$(sha_of)
if [[ $got != "$FM_SHA" ]]; then log "ABORT_SHA got=$got"; exit 2; fi
cp /tmp/opencode/kernel_sweep_20261223/bench_comp_sweep.py "$HOSTOUT/comp_bench_sweep.py"
cp /tmp/opencode/kernel_sweep_20261223/selected_routes.jsonl "$HOSTOUT/comp_bench_routes.jsonl"
log "PATCHING node1"
write_node "$FM_NEW"
log "START"
docker exec q38-mg bash -lc "/workspace/learning/pp3-single-opt/.venv/bin/python $OUT/comp_bench_sweep.py $OUT/comp_bench_routes.jsonl $OUT/comp_bench_results.json" > "$WD/run.log" 2>&1
rc=$?
echo "$rc" > "$WD/exit-code"
log "RUN_DONE rc=$rc"
exit $rc
