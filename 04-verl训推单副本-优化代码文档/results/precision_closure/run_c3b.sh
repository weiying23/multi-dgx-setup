#!/usr/bin/env bash
# 3B phase-C default-config reruns: native / shared x 3 repeats.
set -uo pipefail
PC=/home/shanhaizhibian/yw/learning/pp3-single-opt/results/precision_closure
run_one() {
  local arm="$1" run="$2"
  local extra=()
  if [[ $arm == native ]]; then
    extra=(SHARE_MEGATRON_BASE=false)
  else
    extra=(SHARE_MEGATRON_BASE=true)
  fi
  local out="/workspace/learning/pp3-single-opt/results/precision_closure/output/$run"
  "$PC/run_job_3b.sh" "$run" run_q25_3b_pp3_single.sh \
    "RUN_NAME=$run" "OUTPUT=$out" \
    "TOTAL_STEPS=2" "SAVE_FREQ=-1" "SHUFFLE=true" \
    "ROLLOUT_DATA_DIR=$out/rollout" \
    "VERL_PRECISION_CLOSURE_DUMP_DIR=$out/precision_dump" \
    "VERL_MEMORY_TRACE=0" "VERL_MEMORY_PHASE_MARKERS=0" \
    "${extra[@]}"
}
if [[ $# -ge 2 ]]; then
  run_one "$1" "$2"
  exit $?
fi
for r in r1 r2 r3; do
  run_one native "clos-3b-c-native-$r" || exit $?
  run_one shared "clos-3b-c-shared-$r" || exit $?
done
