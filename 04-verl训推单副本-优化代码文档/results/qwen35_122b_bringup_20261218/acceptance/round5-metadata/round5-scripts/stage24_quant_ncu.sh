#!/usr/bin/env bash
# Stage 24: isolated ncu microbenchmarks for quantized dense FP8 Triton and compressed MoE FP8 kernels.
set -uo pipefail
D=/tmp/opencode/wd_20261223_perf
WD=/tmp/opencode/quant_bottle_20261224
OUT=$WD/out
mkdir -p "$OUT"
echo "quant_ncu" > "$D/active_run"
: > "$OUT/meta.log"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/meta.log"; }
log "START host=$(hostname) gpu_before=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)"
NCU=/opt/nvidia/nsight-compute/2025.3.1/ncu
# 1) dense compressed FP8 Triton W8A16: 5 shapes, 5 warmups skipped, 5 targets captured
timeout 360 docker run --rm --privileged --gpus all --entrypoint /bin/bash \
  -v /opt/nvidia/nsight-compute/2025.3.1:/opt/nvidia/nsight-compute/2025.3.1:ro \
  -v /home/shanhaizhibian/yw/learning:/workspace/learning \
  -v "$WD":/work \
  q38-megatron:26.10 -c "$NCU --target-processes all --set basic --kernel-name regex:_compressed_dense_mm_kernel --launch-skip 5 --launch-count 5 --csv /workspace/learning/pp3-single-opt/.venv/bin/python /work/ncu_dense_fp8_micro.py" \
  > "$OUT/dense_fp8_ncu.csv" 2> "$OUT/dense_fp8_ncu.err"
rc1=$?
log "DENSE_DONE rc=$rc1 csv=$(wc -c < "$OUT/dense_fp8_ncu.csv")B"
# 2) compressed MoE FP8 fused_moe_kernel: route0/1, warmup 4 launches skipped, 4 target launches
timeout 360 docker run --rm --privileged --gpus all --entrypoint /bin/bash \
  -v /opt/nvidia/nsight-compute/2025.3.1:/opt/nvidia/nsight-compute/2025.3.1:ro \
  -v /home/shanhaizhibian/yw/learning:/workspace/learning \
  -v /tmp/opencode/moe_compress_20261223:/src:ro \
  -v "$WD":/work \
  q38-megatron:26.10 -c "cp /src/fused_moe.patched.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py && $NCU --target-processes all --set basic --kernel-name regex:fused_moe_kernel --launch-skip 4 --launch-count 4 --csv /workspace/learning/pp3-single-opt/.venv/bin/python /work/ncu_moe_comp_micro.py /workspace/learning/pp3-single-opt/output/comp_bench_routes.jsonl" \
  > "$OUT/moe_comp_ncu.csv" 2> "$OUT/moe_comp_ncu.err"
rc2=$?
log "MOE_DONE rc=$rc2 csv=$(wc -c < "$OUT/moe_comp_ncu.csv")B"
log "FINISHED host=$(hostname) gpu_after=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)"
echo "quant_ncu" > "$D/active_run"
[[ $rc1 == 0 && $rc2 == 0 ]]
