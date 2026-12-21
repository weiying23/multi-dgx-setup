#!/usr/bin/env bash
# Reusable KV 1.75 GiB + 24-request phase-quota experiment runner.
# Usage: phase_quota_run.sh "12,12,0" [tag]
# Applies a generic /tmp/pp_phase_quota-aware AsyncScheduler patch, writes the
# quota file into all three container filesystems, runs the standard acceptance
# wrapper, captures scheduler logs/peak memory, and always restores vLLM.
set -uo pipefail
if [[ $# -lt 1 ]]; then
  echo "usage: $0 \"p0,p1,p2\" [tag]" >&2
  exit 2
fi
RAW_QUOTA=$1
NORM_QUOTA=$(echo "$RAW_QUOTA" | tr ',+' '  ' | xargs)
read -r -a QARR <<< "$NORM_QUOTA"
if [[ ${#QARR[@]} != 3 ]]; then
  echo "quota must have 3 integers matching PP=3, e.g. 12,12,0 (got: $RAW_QUOTA)" >&2
  exit 2
fi
for q in "${QARR[@]}"; do
  [[ $q =~ ^[0-9]+$ ]] || { echo "non-negative integer required: $q" >&2; exit 2; }
done
(( QARR[0] + QARR[1] + QARR[2] > 0 )) || { echo "quota sum must be > 0" >&2; exit 2; }
TAG=${2:-pp${QARR[0]}_${QARR[1]}_${QARR[2]}}
W=/home/shanhaizhibian/yw/learning/pp3-single-opt
OUT=/workspace/learning/pp3-single-opt/output
D=/tmp/opencode/auto
ST=$D/status
PP=/tmp/opencode/pp-balance
TS=$(date +%Y%m%d-%H%M%S)
NAME=acc122b-kv175-${TAG}-pool8x1-$TS
ART=$PP/$NAME
TARGET=/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/async_scheduler.py
ORIG_SHA=b342ef3ea839b56557127e5b89ad245a1018f57eb813cd5f64ed066db2c0da7e
PATCH="$PP/async_scheduler.phase_quota.py"
mkdir -p "$ART"
cp "$PP/async_scheduler.orig.py" "$ART/async_scheduler.orig.py"
cp "$PATCH" "$ART/async_scheduler.phase_quota.py"
printf '%s\n' "$NORM_QUOTA" > "$ART/phase_quota.txt"
note(){ echo "$(date -u +%FT%TZ) $*" >> "$ST"; }
patched=0
write_container(){
  local node=$1 file=$2 dest=$3
  if [[ $node == node1 ]]; then docker exec -i q38-mg bash -lc "cat > $dest" < "$file"
  else ssh -o BatchMode=yes "$node" "docker exec -i q38-mg bash -lc 'cat > $dest'" < "$file"; fi
}
get_sha(){
  local node=$1
  if [[ $node == node1 ]]; then docker exec q38-mg sha256sum "$TARGET" | awk '{print $1}'
  else ssh -o BatchMode=yes "$node" "docker exec q38-mg sha256sum $TARGET" | awk '{print $1}'; fi
}
restore_patch(){
  local h sha
  if [[ $patched == 1 ]]; then
    for h in node1 node2 node3; do
      write_container "$h" "$ART/async_scheduler.orig.py" "$TARGET" || true
      if [[ $h == node1 ]]; then
        docker exec q38-mg bash -lc 'rm -f /tmp/pp_phase_quota'
      else
        ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'rm -f /tmp/pp_phase_quota'" || true
      fi
      sha=$(get_sha "$h")
      echo "$h $sha" >> "$ART/restore_sha.txt"
      [[ $sha == "$ORIG_SHA" ]] || note "RESTORE_SHA_MISMATCH $NAME $h $sha"
    done
    note "PATCH_RESTORED $NAME quota=$NORM_QUOTA"
  fi
}
trap restore_patch EXIT

cd "$W" || exit 1
source "$D/qfuncs.sh"
for i in $(seq 1 180); do idle && break; sleep 10; done
if ! idle; then note "PHASE_QUOTA_ABORT $NAME cluster not idle"; echo 3 > "$ART/exit-code"; exit 3; fi
for h in node1 node2 node3; do
  sha=$(get_sha "$h")
  if [[ $sha != "$ORIG_SHA" ]]; then
    note "PHASE_QUOTA_ABORT $NAME node=$h unexpected scheduler sha=$sha"
    echo 3 > "$ART/exit-code"
    exit 3
  fi
done
patched=1
for h in node1 node2 node3; do
  write_container "$h" "$ART/async_scheduler.phase_quota.py" "$TARGET"
  write_container "$h" "$ART/phase_quota.txt" /tmp/pp_phase_quota
  if [[ $h == node1 ]]; then
    docker exec q38-mg bash -lc "python3 -c 'import ast; ast.parse(open(\"$TARGET\").read())' && : > /tmp/pp_sched.log"
  else
    ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'python3 -m py_compile $TARGET && : > /tmp/pp_sched.log'"
  fi
  sha=$(get_sha "$h")
  echo "$h $sha" >> "$ART/patched_sha.txt"
done
note "PHASE_QUOTA_PATCH_APPLIED $NAME quota=$NORM_QUOTA"
note "PHASE_QUOTA_START $NAME (24 requests; max_num_seqs=24; KV_CACHE_BYTES=1879048192; quota=$NORM_QUOTA; 256-token answers; eager; no profiler; original scheduler + step logging + quota assignment)"

COMMON=(SEED=42 TEMPERATURE=1.0 IGNORE_EOS=true CALCULATE_LOG_PROBS=true SAVE_FREQ=-1 ENFORCE_EAGER=true)
COMMON+=("ENTROPY_CHUNKING=true" "EMPTY_CACHE_PER_MICRO_BATCH=1" "LOGPROB_ENTROPY=0" "CHUNKED_LOGPROBS=1")
COMMON+=("PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6")

run_one "$NAME" 112.0 PROMPTS_PER_STEP=8 MAX_NUM_SEQS=24 MICRO_BATCH=1 KV_CACHE_BYTES=1879048192 \
  DATA=/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet TOTAL_STEPS=1 SHUFFLE=true \
  MAX_RESPONSE_LENGTH=256 MAX_MODEL_LEN=512 MAX_NUM_BATCHED_TOKENS=512 MAX_PROMPT_LENGTH=256
rc=$?
echo "$rc" > "$ART/exit-code"
for h in node1 node2 node3; do
  if [[ $h == node1 ]]; then docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi' > "$ART/pp_sched.$h.log"
  else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi'" > "$ART/pp_sched.$h.log"; fi
  wc -l "$ART/pp_sched.$h.log" >> "$ART/pp_sched_lines.txt"
done
info=$(python3 "$D/peak.py" "$NAME" 2>/dev/null || true)
echo "$info" > "$ART/peak.json"
note "PHASE_QUOTA_DONE $NAME rc=$rc $info"
echo "done rc=$rc quota=$NORM_QUOTA" > "$ART/done"
