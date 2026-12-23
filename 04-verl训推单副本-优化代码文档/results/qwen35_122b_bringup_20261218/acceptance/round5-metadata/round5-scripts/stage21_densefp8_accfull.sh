#!/usr/bin/env bash
# Stage 10: in-place lossless FP8 MoE weight compression for vLLM rollout (exact BF16 dequant).
set -uo pipefail
D=/tmp/opencode/wd_20261223_perf
WD=/tmp/opencode/densefp8_accfull_20261223
OUT=/workspace/learning/pp3-single-opt/output
SRC=/tmp/opencode/dense_fp8_20261223
SCALES=/home/shanhaizhibian/yw/learning/pp3-single-opt/output/fp8_all_scales.pt
HELPER=$SRC/moe_fp8_inplace.patched.py
HELPER_ORIG=$SRC/moe_fp8_inplace.orig.py
HELPER_SHA=9a9567954597fcc1581f0fb9b8980b4cb27743cb0e24412db69e0cbdc2633fb1
LIN_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/linear.py
LIN_SHA=939f8474264fe4dd07db45e7cf3ae557dfd2c4c4a663eb8becdb56b6fea1f436
LIN_NEW=$SRC/linear.patched.py
LIN_ORIG=$SRC/linear.orig.py
PP_T=/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/pp_utils.py
PP_SHA=c3e1054575c3427e232c9d3253763fb1d0a28edef88f8b32d2f168a83d4b5705
PP_ORIG=/tmp/opencode/wd_20261221/pp_utils.orig.py
PP_NEW=/tmp/opencode/wd_20261221/pp_utils.optimized.py
FM_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py
FM_SHA=21860340e4b409b01666e2ba0f0edae66b0f97b859756b174b573bab895cfaf7
FM_NEW=$SRC/fused_moe.patched.py
TM_T=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/experts/triton_moe.py
TM_SHA=ee6b83b108a0460e6308e35447434165d0778a053aa39f0c6c8ed7f36a3ddbab
TM_NEW=$SRC/triton_moe.patched.py
VU_T=/workspace/learning/pp3-single-opt/verl/verl/workers/rollout/vllm/utils/vllm_utils.py
VU_SHA=b22c3376277cd9adedb2f3e43588c463fd1fbfdbccd36925daf81305f32d4341
VU_NEW=$SRC/vllm_utils.patched.py
VU_ORIG=$SRC/vllm_utils.orig.py
EW_T=/workspace/learning/pp3-single-opt/verl/verl/workers/engine_workers.py
EW_SHA=7a3c76f303d16f3665b741c179fe9cea08caf39611a7cd9924c2e174e348cab0
EW_NEW=$SRC/engine_workers.patched.py
EW_ORIG=$SRC/engine_workers.orig.py
ACC_T=/home/shanhaizhibian/yw/learning/pp3-single-opt/scripts/run_q35_122b_acceptance_case.sh
ACC_SHA=c90b3fc21360c1c68e1e58c7d4169095319fcda1e9acc6ce3229e7deb83e46fc
ACC_NEW=$SRC/acceptance_case.patched.sh
ACC_ORIG=$SRC/acceptance_case.orig.sh
REN_T=/home/shanhaizhibian/yw/learning/pp3-single-opt/scripts/run_q35_122b_a10b_bf16_ipc.sh
REN_SHA=5bfdca12d43fc0fbb6088f6d4b4a37d62753bf0ba83d449db63d18489238ac72
REN_NEW=$SRC/render.patched.sh
REN_ORIG=$SRC/render.orig.sh
HELPER_T=/workspace/learning/pp3-single-opt/verl/verl/workers/engine/megatron/utils/moe_fp8_inplace.py
NAME=acc122b-accfull-densefp8-greedy-ext1536-$(date -u +%Y%m%d-%H%M%S)
ART=/tmp/opencode/train_prof/$NAME
mkdir -p "$WD" "$ART"
echo "$NAME" > "$D/active_run"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$WD/meta.log"; }
sha_of(){ local h=$1 t=$2; if [[ $h == node1 ]]; then docker exec q38-mg sha256sum "$t" | awk '{print $1}'; else ssh -o BatchMode=yes "$h" "docker exec q38-mg sha256sum $t" | awk '{print $1}'; fi; }
write_node(){ local h=$1 t=$2 file=$3; if [[ $h == node1 ]]; then docker exec -i q38-mg bash -lc "cat > $t" < "$file"; else ssh -o BatchMode=yes "$h" "docker exec -i q38-mg bash -lc 'cat > $t'" < "$file"; fi; }
restore(){
  local rc=$?
  for h in node1 node2 node3; do
    write_node "$h" "$PP_T" "$PP_ORIG"
    write_node "$h" "$FM_T" "$SRC/fused_moe.orig.py"
    write_node "$h" "$TM_T" "$SRC/triton_moe.orig.py"
    write_node "$h" "$VU_T" "$VU_ORIG"
    write_node "$h" "$EW_T" "$EW_ORIG"
    write_node "$h" "$LIN_T" "$LIN_ORIG"
    write_node "$h" "$HELPER_T" "$HELPER_ORIG"
    local s1 s2 s3 s4 s5 s8 s9
    s1=$(sha_of "$h" "$PP_T"); s2=$(sha_of "$h" "$FM_T"); s3=$(sha_of "$h" "$TM_T"); s4=$(sha_of "$h" "$VU_T"); s5=$(sha_of "$h" "$EW_T"); s8=$(sha_of "$h" "$LIN_T"); s9=$(sha_of "$h" "$HELPER_T")
    echo "$h pp=$s1 fm=$s2 tm=$s3 vu=$s4 ew=$s5 lin=$s8 helper=$s9" >> "$WD/restore_sha.txt"
    [[ $s1 == "$PP_SHA" && $s2 == "$FM_SHA" && $s3 == "$TM_SHA" && $s4 == "$VU_SHA" && $s5 == "$EW_SHA" && $s8 == "$LIN_SHA" && $s9 == "$HELPER_SHA" ]] || log "RESTORE_SHA_MISMATCH $h $s1 $s2 $s3 $s4 $s5 $s8 $s9"
  done
  cp "$ACC_ORIG" "$ACC_T"; cp "$REN_ORIG" "$REN_T"
  local s6 s7; s6=$(sha256sum "$ACC_T" | awk '{print $1}'); s7=$(sha256sum "$REN_T" | awk '{print $1}')
  echo "host acc=$s6 ren=$s7" >> "$WD/restore_sha.txt"
  [[ $s6 == "$ACC_SHA" && $s7 == "$REN_SHA" ]] || log "RESTORE_HOST_SHA_MISMATCH $s6 $s7"
  log "RESTORED rc=$rc name=$NAME"
  exit $rc
}
trap restore EXIT
: > "$WD/meta.log"; : > "$WD/restore_sha.txt"
for h in node1 node2 node3; do
  for pair in "$PP_T:$PP_SHA" "$FM_T:$FM_SHA" "$TM_T:$TM_SHA" "$VU_T:$VU_SHA" "$EW_T:$EW_SHA" "$LIN_T:$LIN_SHA" "$HELPER_T:$HELPER_SHA"; do
    t=${pair%%:*}; want=${pair##*:}; got=$(sha_of "$h" "$t")
    if [[ $got != "$want" ]]; then log "ABORT_SHA $h $t got=$got want=$want"; exit 2; fi
  done
done
for pair in "$ACC_T:$ACC_SHA" "$REN_T:$REN_SHA"; do
  t=${pair%%:*}; want=${pair##*:}; got=$(sha256sum "$t" | awk '{print $1}')
  if [[ $got != "$want" ]]; then log "ABORT_HOST_SHA $t got=$got want=$want"; exit 2; fi
done
cp "$ACC_NEW" "$ACC_T"; cp "$REN_NEW" "$REN_T"
log "HOST_SCRIPTS_PATCHED"
for h in node1 node2 node3; do
  write_node "$h" "$PP_T" "$PP_NEW"
  write_node "$h" "$FM_T" "$FM_NEW"
  write_node "$h" "$TM_T" "$TM_NEW"
  write_node "$h" "$VU_T" "$VU_NEW"
  write_node "$h" "$EW_T" "$EW_NEW"
  write_node "$h" "$LIN_T" "$LIN_NEW"
  write_node "$h" "$HELPER_T" "$HELPER"
  write_node "$h" "/tmp/fp8_moe_scales.pt" "$SCALES"
  log "PATCHED $h helper=$(sha_of "$h" "$HELPER_T")"
done
cd /home/shanhaizhibian/yw/learning/pp3-single-opt || exit 1
log "START $NAME"
export NAME PREFIX=acc122b-accfull TAG=accfull-densefp8 ART
export QUOTA="12 12 0" TOTAL_STEPS=1 PROMPTS_PER_STEP=24 MAX_NUM_SEQS=6
export IGNORE_EOS=false MAX_RESPONSE_LENGTH=1536 MAX_MODEL_LEN=1792 MAX_NUM_BATCHED_TOKENS=512 MAX_PROMPT_LENGTH=256
export SHUFFLE=false TEMPERATURE=0.0 CALCULATE_LOG_PROBS=true DATA=/workspace/learning/rsi-q38/verl/datasets/train-pool-v2.parquet
export EXTRA_TRAINER_ARGS="actor_rollout_ref.rollout.n=1 algorithm.grpo_adv_epsilon=1.0 actor_rollout_ref.model.mtp.enable=false actor_rollout_ref.model.mtp.enable_rollout=false"
export MICRO_BATCH=1 TRAIN_PROFILE=0 EMPTY_CACHE_PER_MICRO_BATCH=0 KV_CACHE_BYTES=2818572288
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6
export VERL_BASE_CONTENT_AUDIT=0
export VERL_MOE_FP8_INPLACE=1 VERL_MOE_FP8_SCALES_PATH=/tmp/fp8_moe_scales.pt
bash /tmp/opencode/wd_20261222/training_run_mtpkv.sh > "$WD/run.log" 2>&1
rc=$?
echo "$rc" > "$WD/exit-code"
log "RUN_DONE rc=$rc name=$NAME art=$ART"
python3 - "$ART" <<'PY'
import json,sys,os,collections
art=sys.argv[1]
rows=[]
for h in ('node1','node2','node3'):
    f=os.path.join(art,f'rollout.{h}.jsonl')
    if os.path.exists(f):
        rows=[json.loads(l) for l in open(f) if l.strip()]
        if rows: break
scores=[float(r.get('score',0.0)) for r in rows]
out={'rows':len(rows),'correct':sum(1 for x in scores if x>=1.0),'accuracy':(sum(1 for x in scores if x>=1.0)/len(scores) if scores else 0.0),'by_score':dict(collections.Counter(scores)),'mean_output_chars':(sum(len(r.get('output','')) for r in rows)/len(rows) if rows else 0),'min_output_chars':min([len(r.get('output','')) for r in rows],default=0),'max_output_chars':max([len(r.get('output','')) for r in rows],default=0),'outputs_with_boxed':sum(1 for r in rows if '\\boxed' in r.get('output','')),'per_row':[{'uid':r.get('uid'),'score':r.get('score'),'chars':len(r.get('output','')),'tail':r.get('output','')[-80:]} for r in rows]}
open(os.path.join(art,'accuracy.json'),'w').write(json.dumps(out,ensure_ascii=False,indent=2))
print('ACCURACY_SUMMARY',json.dumps({k:v for k,v in out.items() if k!='per_row'},ensure_ascii=False))
PY
exit $rc
