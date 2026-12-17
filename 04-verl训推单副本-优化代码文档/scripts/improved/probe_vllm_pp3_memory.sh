#!/usr/bin/env bash
# Minimal native-vLLM PP3 memory probe; does not start Megatron or training.
set -euo pipefail
RANK=${1:?node rank 0, 1, or 2}
TAG=${2:-pp3-native-baseline}
TRIM=${3:-0}
ROOT=/workspace/learning/pp3-single-opt
MODEL=/workspace/learning/models/Qwen2.5-3B-Instruct
MASTER=192.168.0.1
PORT=38081
case $RANK in
  0) IFACE=enp1s0f0np0 ;;
  1) IFACE=enp1s0f1np1 ;;
  2) IFACE=enp1s0f0np0 ;;
  *) echo "invalid rank: $RANK" >&2; exit 2 ;;
esac
mkdir -p "$ROOT/logs" "$ROOT/state"
: > "$ROOT/logs/$TAG-rank$RANK.jsonl"
ARGS=(
  serve "$MODEL"
  --dtype bfloat16 --load-format auto --distributed-executor-backend mp
  --worker-extension-cls verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension
  --max-model-len 1024 --max-num-seqs 3 --enable-chunked-prefill
  --max-num-batched-tokens 1024 --enable-prefix-caching
  --logprobs-mode processed_logprobs --gpu-memory-utilization 0.3
  --disable-log-stats --tensor-parallel-size 1 --pipeline-parallel-size 3 --seed 42
  --override-generation-config '{"temperature":1.0,"top_k":-1,"top_p":1.0,"repetition_penalty":1.0,"max_new_tokens":768}'
  --hf-overrides '{}' --scheduling-policy fcfs
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
  --kv-cache-memory 1073741824 --master-addr "$MASTER" --master-port 38639
  --node-rank "$RANK" --nnodes 3 --data-parallel-address "$MASTER"
  --data-parallel-rpc-port 46553 --enable-lora --max-loras 1 --max-lora-rank 8
)
if [[ $RANK == 0 ]]; then
  ARGS+=(--host 0.0.0.0 --port "$PORT")
else
  ARGS+=(--headless)
fi
export PYTHONPATH="$ROOT/diagnostics:$ROOT/verl:/workspace/learning/RSI-agent"
export PP3_MEMORY_PROBE="$ROOT/logs/$TAG-rank$RANK.jsonl"
export PP3_MEMORY_PROBE_TRIM=$TRIM
export VLLM_TRIM_HOST_HEAP_AFTER_LOAD=0
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_LOGGING_LEVEL=INFO VERL_LOGGING_LEVEL=INFO RAY_DEDUP_LOGS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=$IFACE
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 NCCL_DEBUG=WARN
export NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=2
printf '%s\n' "$$" > "$ROOT/state/$TAG-rank$RANK.pid"
exec "$ROOT/.venv/bin/python" -m vllm.entrypoints.cli.main "${ARGS[@]}" > "$ROOT/logs/$TAG-rank$RANK.log" 2>&1
