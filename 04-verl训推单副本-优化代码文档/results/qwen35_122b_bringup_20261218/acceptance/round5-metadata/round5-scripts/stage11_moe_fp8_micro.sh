#!/usr/bin/env bash
# Stage 11: microbench exactness of compressed-BF16 Triton MoE path on real layer0 expert0 weights.
set -uo pipefail
WD=/tmp/opencode/moe_fp8_micro_20261223
SRC=/tmp/opencode/moe_compress_20261223
FM_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py
TM_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/triton_moe.py
mkdir -p "$WD"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$WD/meta.log"; }
restore(){
  local rc=$?
  docker exec -i q38-mg bash -lc "cat > $FM_T" < "$SRC/fused_moe.orig.py"
  docker exec -i q38-mg bash -lc "cat > $TM_T" < "$SRC/triton_moe.orig.py"
  local s1 s2; s1=$(docker exec q38-mg sha256sum "$FM_T" | awk '{print $1}'); s2=$(docker exec q38-mg sha256sum "$TM_T" | awk '{print $1}')
  echo "fm=$s1 tm=$s2" >> "$WD/restore_sha.txt"
  log "RESTORED rc=$rc fm=$s1 tm=$s2"
  exit $rc
}
trap restore EXIT
: > "$WD/meta.log"; : > "$WD/restore_sha.txt"
docker exec -i q38-mg bash -lc "cat > $FM_T" < "$SRC/fused_moe.patched.py"
docker exec -i q38-mg bash -lc "cat > $TM_T" < "$SRC/triton_moe.patched.py"
log START
docker exec q38-mg bash -lc 'cd /workspace/learning/pp3-single-opt && .venv/bin/python output/test_moe_compress_kernel.py' > "$WD/micro.log" 2>&1
rc=$?
log "DONE rc=$rc"
cat "$WD/micro.log"
exit $rc
