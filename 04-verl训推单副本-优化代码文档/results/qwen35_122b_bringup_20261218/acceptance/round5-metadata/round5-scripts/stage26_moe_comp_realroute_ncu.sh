#!/usr/bin/env bash
set -uo pipefail
WD=/tmp/opencode/quant_bottle_20261224
OUT=$WD/out
MET=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum
NCU=/opt/nvidia/nsight-compute/2025.3.1/ncu
echo "$(date -u +%FT%TZ) START gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)" >> "$OUT/meta_realroute.log"
timeout 300 docker run --rm --privileged --gpus all --entrypoint /bin/bash \
  -v /opt/nvidia/nsight-compute/2025.3.1:/opt/nvidia/nsight-compute/2025.3.1:ro \
  -v /home/shanhaizhibian/yw/learning:/workspace/learning \
  -v /tmp/opencode/moe_compress_20261223:/src:ro \
  -v /tmp/opencode/realroute_ncu_20261223:/routes:ro \
  -v "$WD":/work \
  q38-megatron:26.10 -c "cp /src/fused_moe.patched.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/fused_moe.py && $NCU --target-processes all --metrics $MET --kernel-name regex:fused_moe_kernel --launch-skip 4 --launch-count 4 --csv /workspace/learning/pp3-single-opt/.venv/bin/python /work/ncu_moe_comp_micro.py /routes/selected_routes.jsonl" \
  > "$OUT/moe_comp_realroute_metrics.csv" 2> "$OUT/moe_comp_realroute_metrics.err"
rc=$?
echo "$(date -u +%FT%TZ) DONE rc=$rc csv=$(wc -c < "$OUT/moe_comp_realroute_metrics.csv")B gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | head -1)" >> "$OUT/meta_realroute.log"
exit $rc
