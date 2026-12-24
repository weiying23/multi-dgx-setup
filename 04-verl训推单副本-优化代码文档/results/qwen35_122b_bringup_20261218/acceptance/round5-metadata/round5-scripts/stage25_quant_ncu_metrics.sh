#!/usr/bin/env bash
# Stage 25: ncu raw metrics for quantized dense FP8 and compressed MoE FP8 kernels.
set -uo pipefail
D=/tmp/opencode/wd_20261223_perf
WD=/tmp/opencode/quant_bottle_20261224
OUT=$WD/out
mkdir -p "$OUT"
MET=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum
: > "$OUT/meta_raw.log"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/meta_raw.log"; }
log "START host=$(hostname) gpu_before=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)"
NCU=/opt/nvidia/nsight-compute/2025.3.1/ncu
timeout 300 docker run --rm --privileged --gpus all --entrypoint /bin/bash \
  -v /opt/nvidia/nsight-compute/2025.3.1:/opt/nvidia/nsight-compute/2025.3.1:ro \
  -v /home/shanhaizhibian/yw/learning:/workspace/learning \
  -v "$WD":/work \
  q38-megatron:26.10 -c "$NCU --target-processes all --metrics $MET --kernel-name regex:_compressed_dense_mm_kernel --launch-skip 5 --launch-count 5 --csv /workspace/learning/pp3-single-opt/.venv/bin/python /work/ncu_dense_fp8_micro.py" \
  > "$OUT/dense_fp8_metrics.csv" 2> "$OUT/dense_fp8_metrics.err"
rc1=$?
log "DENSE_DONE rc=$rc1 csv=$(wc -c < "$OUT/dense_fp8_metrics.csv")B"
timeout 300 docker run --rm --privileged --gpus all --entrypoint /bin/bash \
  -v /opt/nvidia/nsight-compute/2025.3.1:/opt/nvidia/nsight-compute/2025.3.1:ro \
  -v /home/shanhaizhibian/yw/learning:/workspace/learning \
  -v /tmp/opencode/moe_compress_20261223:/src:ro \
  -v "$WD":/work \
  q38-megatron:26.10 -c "cp /src/fused_moe.patched.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py && $NCU --target-processes all --metrics $MET --kernel-name regex:fused_moe_kernel --launch-skip 4 --launch-count 4 --csv /workspace/learning/pp3-single-opt/.venv/bin/python /work/ncu_moe_comp_micro.py /workspace/learning/pp3-single-opt/output/comp_bench_routes.jsonl" \
  > "$OUT/moe_comp_metrics.csv" 2> "$OUT/moe_comp_metrics.err"
rc2=$?
log "MOE_DONE rc=$rc2 csv=$(wc -c < "$OUT/moe_comp_metrics.csv")B"
log "FINISHED gpu_after=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)"
[[ $rc1 == 0 && $rc2 == 0 ]]
