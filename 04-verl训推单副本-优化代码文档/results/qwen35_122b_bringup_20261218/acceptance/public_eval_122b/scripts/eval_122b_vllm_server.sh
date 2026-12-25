#!/usr/bin/env bash
# Standalone native-vLLM PP3 OpenAI server for Qwen3.5-122B-A10B BF16-DEQUANT base + runtime LoRA eval.
# Run inside q38-mg on each node: bash eval_122b_vllm_server.sh RANK [TAG]
set -euo pipefail
RANK=${1:?node rank 0, 1, or 2}
TAG=${2:-eval122b-pp3}
ROOT=/workspace/learning/pp3-single-opt
MODEL=${MODEL:-/opt/models/Qwen3.5-122B-A10B-BF16-DEQUANT}
MASTER=${MASTER:-192.168.0.1}
EVAL_PORT=${EVAL_PORT:-38180}
EVAL_MASTER_PORT=${EVAL_MASTER_PORT:-38660}
EVAL_DP_RPC_PORT=${EVAL_DP_RPC_PORT:-46560}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2560}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-48}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
KV_CACHE_MEMORY_BYTES=${KV_CACHE_MEMORY_BYTES:-17179869184}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.20}
case $RANK in
  0) IFACE=enp1s0f0np0 ;;
  1) IFACE=enp1s0f1np1 ;;
  2) IFACE=enp1s0f0np0 ;;
  *) echo "invalid rank: $RANK" >&2; exit 2 ;;
esac
mkdir -p "$ROOT/logs/eval_public" "$ROOT/state/eval_public"
LOG="$ROOT/logs/eval_public/$TAG-rank$RANK.log"
: > "$LOG"
printf '%s\n' "$$" > "$ROOT/state/eval_public/$TAG-rank$RANK.pid"
ARGS=(
  serve "$MODEL"
  --served-model-name base
  --dtype bfloat16 --load-format auto --distributed-executor-backend mp
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --enable-chunked-prefill --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --no-enable-prefix-caching
  --disable-log-stats
  --tensor-parallel-size 1 --pipeline-parallel-size 3 --seed 42
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES"
  --moe-backend triton
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
  --enable-lora --max-loras 1 --max-lora-rank 8
  --override-generation-config '{"temperature":1.0,"top_k":-1,"top_p":1.0,"repetition_penalty":1.0}'
  --hf-overrides '{}' --scheduling-policy fcfs
  --master-addr "$MASTER" --master-port "$EVAL_MASTER_PORT"
  --node-rank "$RANK" --nnodes 3
  --data-parallel-address "$MASTER" --data-parallel-rpc-port "$EVAL_DP_RPC_PORT"
)
if [[ $RANK == 0 ]]; then
  ARGS+=(--host 0.0.0.0 --port "$EVAL_PORT")
else
  ARGS+=(--headless)
fi
export PYTHONPATH="$ROOT/verl:/workspace/learning/RSI-agent"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_LOGGING_LEVEL=INFO
export CUDA_DEVICE_MAX_CONNECTIONS=1 TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=$IFACE
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-0}
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 NCCL_DEBUG=WARN
export HF_HUB_OFFLINE=1
exec "$ROOT/.venv/bin/python" -m vllm.entrypoints.cli.main "${ARGS[@]}" > "$LOG" 2>&1
