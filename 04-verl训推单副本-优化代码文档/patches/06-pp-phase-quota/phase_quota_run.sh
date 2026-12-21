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
MODE=quota
if [[ "$RAW_QUOTA" == "orig" || "$RAW_QUOTA" == "none" ]]; then
  MODE=orig
  NORM_QUOTA=orig
  QARR=()
else
  NORM_QUOTA=$(echo "$RAW_QUOTA" | tr ',+' '  ' | xargs)
  read -r -a QARR <<< "$NORM_QUOTA"
  if [[ ${#QARR[@]} != 3 ]]; then
    echo "quota must have 3 integers matching PP=3, e.g. 12,12,0 (got: $RAW_QUOTA); or use orig" >&2
    exit 2
  fi
  for q in "${QARR[@]}"; do
    [[ $q =~ ^[0-9]+$ ]] || { echo "non-negative integer required: $q" >&2; exit 2; }
  done
  (( QARR[0] + QARR[1] + QARR[2] > 0 )) || { echo "quota sum must be > 0" >&2; exit 2; }
fi
TAG=${2:-pp${QARR[0]:-orig}_${QARR[1]:-0}_${QARR[2]:-0}}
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
# Optional overrides for precision/parity runs; defaults preserve the 24-request perf config.
SEED=${SEED:-42}
TEMPERATURE=${TEMPERATURE:-1.0}
IGNORE_EOS=${IGNORE_EOS:-true}
CALCULATE_LOG_PROBS=${CALCULATE_LOG_PROBS:-true}
PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-8}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-24}
DATA=${DATA:-/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet}
TOTAL_STEPS=${TOTAL_STEPS:-1}
SHUFFLE=${SHUFFLE:-true}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-512}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-512}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
VERL_TRAIN_PARITY_FIXED_RESPONSES=${VERL_TRAIN_PARITY_FIXED_RESPONSES:-}
VERL_TRAIN_PARITY_DUMP_DIR=${VERL_TRAIN_PARITY_DUMP_DIR:-}
VERL_BASE_CONTENT_AUDIT=${VERL_BASE_CONTENT_AUDIT:-0}
EXTRA_TRAINER_ARGS=${EXTRA_TRAINER_ARGS:-}
if [[ "$VERL_TRAIN_PARITY_DUMP_DIR" == "auto" ]]; then
  VERL_TRAIN_PARITY_DUMP_DIR="$OUT/$NAME/parity_dump"
fi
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
if [[ $MODE == quota ]]; then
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
else
  note "ORIG_SCHEDULER_START $NAME"
fi
note "PHASE_QUOTA_START $NAME (prompts=$PROMPTS_PER_STEP max_num_seqs=$MAX_NUM_SEQS KV_CACHE_BYTES=1879048192 quota=$NORM_QUOTA temperature=$TEMPERATURE ignore_eos=$IGNORE_EOS shuffle=$SHUFFLE max_response_length=$MAX_RESPONSE_LENGTH; original scheduler + step logging + quota assignment)"

COMMON=(SEED=$SEED TEMPERATURE=$TEMPERATURE IGNORE_EOS=$IGNORE_EOS CALCULATE_LOG_PROBS=$CALCULATE_LOG_PROBS SAVE_FREQ=-1 ENFORCE_EAGER=true)
COMMON+=("ENTROPY_CHUNKING=true" "EMPTY_CACHE_PER_MICRO_BATCH=1" "LOGPROB_ENTROPY=0" "CHUNKED_LOGPROBS=1")
COMMON+=("PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6")
COMMON+=("VERL_TRAIN_PARITY_FIXED_RESPONSES=$VERL_TRAIN_PARITY_FIXED_RESPONSES" "VERL_TRAIN_PARITY_DUMP_DIR=$VERL_TRAIN_PARITY_DUMP_DIR" "VERL_BASE_CONTENT_AUDIT=$VERL_BASE_CONTENT_AUDIT" "EXTRA_TRAINER_ARGS=$EXTRA_TRAINER_ARGS")

run_one "$NAME" 112.0 PROMPTS_PER_STEP=$PROMPTS_PER_STEP MAX_NUM_SEQS=$MAX_NUM_SEQS MICRO_BATCH=1 KV_CACHE_BYTES=1879048192 \
  DATA=$DATA TOTAL_STEPS=$TOTAL_STEPS SHUFFLE=$SHUFFLE \
  MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH MAX_MODEL_LEN=$MAX_MODEL_LEN MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH
rc=$?
echo "$rc" > "$ART/exit-code"
for h in node1 node2 node3; do
  if [[ $h == node1 ]]; then docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi' > "$ART/pp_sched.$h.log"
  else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi'" > "$ART/pp_sched.$h.log"; fi
  wc -l "$ART/pp_sched.$h.log" >> "$ART/pp_sched_lines.txt"
done
# Preserve rollout dump even when the TaskRunner runs on node2/node3 (not node1).
for h in node1 node2 node3; do
  if [[ $h == node1 ]]; then
    docker exec q38-mg bash -lc "if [ -f '$OUT/$NAME/rollout/1.jsonl' ]; then cat '$OUT/$NAME/rollout/1.jsonl'; fi" > "$ART/rollout.$h.jsonl" 2>/dev/null || true
  else
    ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"if [ -f '$OUT/$NAME/rollout/1.jsonl' ]; then cat '$OUT/$NAME/rollout/1.jsonl'; fi\"" > "$ART/rollout.$h.jsonl" 2>/dev/null || true
  fi
  [[ -s "$ART/rollout.$h.jsonl" ]] || rm -f "$ART/rollout.$h.jsonl"
done
# Collect optional parity dump rank files from all nodes.
for h in node1 node2 node3; do
  for rank in rank0 rank1 rank2; do
    if [[ $h == node1 ]]; then
      docker exec q38-mg bash -lc "if [ -f '$OUT/$NAME/parity_dump/$rank.jsonl' ]; then cat '$OUT/$NAME/parity_dump/$rank.jsonl'; fi" > "$ART/parity_dump.$h.$rank.jsonl" 2>/dev/null || true
    else
      ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"if [ -f '$OUT/$NAME/parity_dump/$rank.jsonl' ]; then cat '$OUT/$NAME/parity_dump/$rank.jsonl'; fi\"" > "$ART/parity_dump.$h.$rank.jsonl" 2>/dev/null || true
    fi
    [[ -s "$ART/parity_dump.$h.$rank.jsonl" ]] || rm -f "$ART/parity_dump.$h.$rank.jsonl"
  done
done
info=$(python3 "$D/peak.py" "$NAME" 2>/dev/null || true)
echo "$info" > "$ART/peak.json"
note "PHASE_QUOTA_DONE $NAME rc=$rc $info"
echo "done rc=$rc quota=$NORM_QUOTA" > "$ART/done"
