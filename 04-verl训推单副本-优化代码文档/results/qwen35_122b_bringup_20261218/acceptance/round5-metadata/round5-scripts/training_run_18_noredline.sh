#!/usr/bin/env bash
# Training-side profiled/AB run: current 24-request 12/12/0 config, optional torch training profiler,
# host+GPU telemetry, memory watchdog 112 GiB, temporary scheduler patch with restore.
# Env inputs: QUOTA (default "12 12 0"), MICRO_BATCH, EMPTY_CACHE_PER_MICRO_BATCH, TAG, PREFIX,
#             TRAIN_PROFILE=0/1, TOTAL_STEPS, PROMPTS_PER_STEP, MAX_RESPONSE_LENGTH, etc.
set -uo pipefail
W=/home/shanhaizhibian/yw/learning/pp3-single-opt
OUT=/workspace/learning/pp3-single-opt/output
D=/tmp/opencode/auto
ST=$D/status
PP=/tmp/opencode/pp-balance
WD=/tmp/opencode/wd_20261221
TS=$(date -u +%Y%m%d-%H%M%S)
QUOTA_RAW=${QUOTA:-"12 12 0"}
QUOTA_NORM=$(echo "$QUOTA_RAW" | tr ',+' '  ' | xargs)
if [[ "$QUOTA_NORM" == "orig" || "$QUOTA_NORM" == "none" ]]; then MODE=orig; QUOTA_NORM=orig; else MODE=quota; fi
TAG=${TAG:-pp1212}
PREFIX=${PREFIX:-acc122b-kv175}
NAME=${NAME:-${PREFIX}-${TAG}-pool8x1-$TS}
ART=${ART:-/tmp/opencode/train_prof/$NAME}
mkdir -p "$ART"
TARGET=/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/async_scheduler.py
ORIG_SHA=b342ef3ea839b56557127e5b89ad245a1018f57eb813cd5f64ed066db2c0da7e
PATCH="$PP/async_scheduler.phase_quota.py"
note(){ echo "$(date -u +%FT%TZ) $*" >> "$ST"; }
echo "name=$NAME" > "$ART/meta.txt"
echo "quota=$QUOTA_NORM micro_batch=${MICRO_BATCH:-1} empty_cache=${EMPTY_CACHE_PER_MICRO_BATCH:-1} train_profile=${TRAIN_PROFILE:-0}" >> "$ART/meta.txt"
echo "tag=$TAG prefix=$PREFIX" >> "$ART/meta.txt"

SEED=${SEED:-42}
TEMPERATURE=${TEMPERATURE:-1.0}
IGNORE_EOS=${IGNORE_EOS:-true}
CALCULATE_LOG_PROBS=${CALCULATE_LOG_PROBS:-true}
PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-8}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-24}
MICRO_BATCH=${MICRO_BATCH:-1}
EMPTY_CACHE_PER_MICRO_BATCH=${EMPTY_CACHE_PER_MICRO_BATCH:-1}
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
TRAIN_PROFILE=${TRAIN_PROFILE:-0}
if [[ "$VERL_TRAIN_PARITY_DUMP_DIR" == "auto" ]]; then VERL_TRAIN_PARITY_DUMP_DIR="$OUT/$NAME/parity_dump"; fi
if [[ "$TRAIN_PROFILE" == "1" ]]; then
  EXTRA_TRAINER_ARGS="+global_profiler.enable=true global_profiler.tool=torch global_profiler.steps=[1] global_profiler.save_path=$OUT/$NAME/profile ++actor_rollout_ref.actor.profiler.enable=true ++actor_rollout_ref.actor.profiler.tool=torch ++actor_rollout_ref.actor.profiler.save_path=$OUT/$NAME/profile/train ++actor_rollout_ref.actor.profiler.all_ranks=true $EXTRA_TRAINER_ARGS"
fi
printf '%s\n' "$EXTRA_TRAINER_ARGS" > "$ART/extra_trainer_args.txt"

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
      if [[ $h == node1 ]]; then docker exec q38-mg bash -lc 'rm -f /tmp/pp_phase_quota' || true
      else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'rm -f /tmp/pp_phase_quota'" || true; fi
      sha=$(get_sha "$h")
      echo "$h $sha" >> "$ART/restore_sha.txt"
      [[ $sha == "$ORIG_SHA" ]] || note "RESTORE_SHA_MISMATCH $NAME $h $sha"
    done
    note "PATCH_RESTORED $NAME quota=$QUOTA_NORM"
  fi
}
stop_telemetry(){
  local h
  for h in node1 node2 node3; do
    if [[ $h == node1 ]]; then
      docker exec q38-mg bash -lc "touch /tmp/$NAME.tel.stop; sleep 1; cat /tmp/$NAME.tel.jsonl 2>/dev/null; cat /tmp/$NAME.tel.err 2>/dev/null | sed 's/^/[err] /'" > "$ART/telemetry.$h.jsonl" 2>/dev/null || true
    else
      ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'touch /tmp/$NAME.tel.stop; sleep 1; cat /tmp/$NAME.tel.jsonl 2>/dev/null; cat /tmp/$NAME.tel.err 2>/dev/null | sed \"s/^/[err] /\"'" > "$ART/telemetry.$h.jsonl" 2>/dev/null || true
    fi
    : > "$ART/telemetry.$h.err.txt"
  done
  # save clean stderr from each container
  for h in node1 node2 node3; do
    if [[ $h == node1 ]]; then docker exec q38-mg bash -lc "cat /tmp/$NAME.tel.err 2>/dev/null" > "$ART/telerr.$h.txt" 2>/dev/null || true
    else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'cat /tmp/$NAME.tel.err 2>/dev/null'" > "$ART/telerr.$h.txt" 2>/dev/null || true; fi
  done
}
collect_traces(){
  local h f
  for h in node1 node2 node3; do
    mkdir -p "$ART/traces/$h"
    if [[ $h == node1 ]]; then
      docker exec q38-mg bash -lc "find '$OUT/$NAME/profile' -type f -name '*.json.gz' -printf '%s %p\n' 2>/dev/null" > "$ART/traces.$h.manifest" 2>/dev/null || true
      while read -r sz p; do [[ -n "${p:-}" ]] || continue; f=$(basename "$p"); docker exec q38-mg bash -lc "cat '$p'" > "$ART/traces/$h/$f" || true; done < "$ART/traces.$h.manifest"
    else
      ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"find '$OUT/$NAME/profile' -type f -name '*.json.gz' -printf '%s %p\n' 2>/dev/null\"" > "$ART/traces.$h.manifest" 2>/dev/null || true
      while read -r sz p; do [[ -n "${p:-}" ]] || continue; f=$(basename "$p"); ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"cat '$p'\"" > "$ART/traces/$h/$f" || true; done < "$ART/traces.$h.manifest"
    fi
  done
}
start_telemetry(){
  local h
  write_container node1 "$WD/tel_sample.py" /tmp/tel_sample.py
  write_container node1 "$WD/tel_sample.py" /tmp/tel_sample.py
  for h in node1 node2 node3; do
    if [[ $h != node1 ]]; then ssh -o BatchMode=yes "$h" "docker exec -i q38-mg bash -lc 'cat > /tmp/tel_sample.py'" < "$WD/tel_sample.py"; fi
    if [[ $h == node1 ]]; then docker exec q38-mg bash -lc "rm -f /tmp/$NAME.tel.stop /tmp/$NAME.tel.jsonl /tmp/$NAME.tel.err; nohup /workspace/learning/pp3-single-opt/.venv/bin/python /tmp/tel_sample.py /tmp/$NAME.tel.stop /tmp/$NAME.tel.jsonl 0.2 >/tmp/$NAME.tel.err 2>&1 < /dev/null & echo \$! > /tmp/$NAME.tel.pid"
    else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"rm -f /tmp/$NAME.tel.stop /tmp/$NAME.tel.jsonl /tmp/$NAME.tel.err; nohup /workspace/learning/pp3-single-opt/.venv/bin/python /tmp/tel_sample.py /tmp/$NAME.tel.stop /tmp/$NAME.tel.jsonl 0.2 >/tmp/$NAME.tel.err 2>&1 < /dev/null & echo \\\$! > /tmp/$NAME.tel.pid\""; fi
  done
}

cd "$W" || exit 1
source "$D/qfuncs.sh"
for i in $(seq 1 180); do idle && break; sleep 10; done
if ! idle; then note "TRAIN_RUN_ABORT $NAME cluster not idle"; echo 3 > "$ART/exit-code"; exit 3; fi
for h in node1 node2 node3; do
  sha=$(get_sha "$h")
  if [[ $sha != "$ORIG_SHA" ]]; then note "TRAIN_RUN_ABORT $NAME node=$h unexpected scheduler sha=$sha"; echo 3 > "$ART/exit-code"; exit 3; fi
done
patched=0
trap restore_patch EXIT
if [[ $MODE == quota ]]; then
  cp "$PP/async_scheduler.orig.py" "$ART/async_scheduler.orig.py"
  cp "$PATCH" "$ART/async_scheduler.phase_quota.py"
  printf '%s\n' "$QUOTA_NORM" > "$ART/phase_quota.txt"
  patched=1
  for h in node1 node2 node3; do
    write_container "$h" "$ART/async_scheduler.phase_quota.py" "$TARGET"
    write_container "$h" "$ART/phase_quota.txt" /tmp/pp_phase_quota
    if [[ $h == node1 ]]; then docker exec q38-mg bash -lc "python3 -c 'import ast; ast.parse(open(\"$TARGET\").read())' && : > /tmp/pp_sched.log"
    else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'python3 -m py_compile $TARGET && : > /tmp/pp_sched.log'"; fi
    sha=$(get_sha "$h"); echo "$h $sha" >> "$ART/patched_sha.txt"
  done
  note "PHASE_QUOTA_PATCH_APPLIED $NAME quota=$QUOTA_NORM"
else
  note "ORIG_SCHEDULER_START $NAME"
fi

note "TRAIN_RUN_START $NAME quota=$QUOTA_NORM micro_batch=$MICRO_BATCH empty_cache=$EMPTY_CACHE_PER_MICRO_BATCH profile=$TRAIN_PROFILE"
start_telemetry
COMMON=(SEED=$SEED TEMPERATURE=$TEMPERATURE IGNORE_EOS=$IGNORE_EOS CALCULATE_LOG_PROBS=$CALCULATE_LOG_PROBS SAVE_FREQ=-1 ENFORCE_EAGER=true)
COMMON+=("ENTROPY_CHUNKING=true" "EMPTY_CACHE_PER_MICRO_BATCH=$EMPTY_CACHE_PER_MICRO_BATCH" "LOGPROB_ENTROPY=0" "CHUNKED_LOGPROBS=1")
COMMON+=("PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6")
COMMON+=("VERL_TRAIN_PARITY_FIXED_RESPONSES=$VERL_TRAIN_PARITY_FIXED_RESPONSES" "VERL_TRAIN_PARITY_DUMP_DIR=$VERL_TRAIN_PARITY_DUMP_DIR" "VERL_BASE_CONTENT_AUDIT=$VERL_BASE_CONTENT_AUDIT" "EXTRA_TRAINER_ARGS=$EXTRA_TRAINER_ARGS")
run_one "$NAME" 0 PROMPTS_PER_STEP=$PROMPTS_PER_STEP MAX_NUM_SEQS=$MAX_NUM_SEQS MICRO_BATCH=$MICRO_BATCH KV_CACHE_BYTES=${KV_CACHE_BYTES:-1879048192} \
  DATA=$DATA TOTAL_STEPS=$TOTAL_STEPS SHUFFLE=$SHUFFLE \
  MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH MAX_MODEL_LEN=$MAX_MODEL_LEN MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH
rc=$?
echo "$rc" > "$ART/exit-code"
stop_telemetry
collect_traces
for h in node1 node2 node3; do
  if [[ $h == node1 ]]; then docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi' > "$ART/pp_sched.$h.log"
  else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc 'if [ -f /tmp/pp_sched.log ]; then cat /tmp/pp_sched.log; fi'" > "$ART/pp_sched.$h.log"; fi
done
for h in node1 node2 node3; do
  if [[ $h == node1 ]]; then docker exec q38-mg bash -lc "if [ -f '$OUT/$NAME/rollout/1.jsonl' ]; then cat '$OUT/$NAME/rollout/1.jsonl'; fi" > "$ART/rollout.$h.jsonl" 2>/dev/null || true
  else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"if [ -f '$OUT/$NAME/rollout/1.jsonl' ]; then cat '$OUT/$NAME/rollout/1.jsonl'; fi\"" > "$ART/rollout.$h.jsonl" 2>/dev/null || true; fi
  [[ -s "$ART/rollout.$h.jsonl" ]] || rm -f "$ART/rollout.$h.jsonl"
done
for h in node1 node2 node3; do
  for rank in rank0 rank1 rank2; do
    if [[ $h == node1 ]]; then docker exec q38-mg bash -lc "if [ -f '$OUT/$NAME/parity_dump/$rank.jsonl' ]; then cat '$OUT/$NAME/parity_dump/$rank.jsonl'; fi" > "$ART/parity_dump.$h.$rank.jsonl" 2>/dev/null || true
    else ssh -o BatchMode=yes "$h" "docker exec q38-mg bash -lc \"if [ -f '$OUT/$NAME/parity_dump/$rank.jsonl' ]; then cat '$OUT/$NAME/parity_dump/$rank.jsonl'; fi\"" > "$ART/parity_dump.$h.$rank.jsonl" 2>/dev/null || true; fi
    [[ -s "$ART/parity_dump.$h.$rank.jsonl" ]] || rm -f "$ART/parity_dump.$h.$rank.jsonl"
  done
done
cp "$W/results/qwen35_122b_bringup_20261218/acceptance/runs/$NAME/memory-detail.jsonl" "$ART/memory-detail.jsonl" 2>/dev/null || true
info=$(python3 "$D/peak.py" "$NAME" 2>/dev/null || true)
echo "$info" > "$ART/peak.json"
note "TRAIN_RUN_DONE $NAME rc=$rc $info"
echo "done rc=$rc quota=$QUOTA_NORM" > "$ART/done"
exit "$rc"
