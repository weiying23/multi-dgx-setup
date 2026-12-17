#!/usr/bin/env python3
"""Estimate Qwen3-235B-A22B FP8 PP3 LoRA memory from config and measured 3B runtime.

This is a capacity model, not a runtime validation. All memory outputs are GiB.
"""

import json
from pathlib import Path

GIB = 1024**3
GB = 10**9

# Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 config.json.
LAYERS = 94
HIDDEN = 4096
VOCAB = 151936
HEAD_DIM = 128
Q_HEADS = 64
KV_HEADS = 4
EXPERTS = 128
ACTIVE_EXPERTS = 8
MOE_INTERMEDIATE = 1536
LORA_RANK = 8

# Per-layer parameter counts.
attention = HIDDEN * (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM + HIDDEN * Q_HEADS * HEAD_DIM
experts = 3 * HIDDEN * MOE_INTERMEDIATE * EXPERTS
router = HIDDEN * EXPERTS
# input/post RMSNorm plus Q/K RMSNorm.
norms = 2 * HIDDEN + 2 * HEAD_DIM
embedding = HIDDEN * VOCAB

# FP8 checkpoint storage: FP8 weights, FP32 128x128 block scales, BF16 non-quantized tensors.
fp8_params_per_layer = attention + experts
bf16_params_per_layer = router + norms
fp8_scales_per_layer = fp8_params_per_layer / (128 * 128)
layer_checkpoint_bytes = fp8_params_per_layer + 4 * fp8_scales_per_layer + 2 * bf16_params_per_layer
embedding_bytes = 2 * embedding
final_norm_bytes = 2 * HIDDEN

# A conservative uneven PP3 layout; vLLM/Megatron indices must be audited before use.
stage_layers = [32, 32, 30]
stage_weight_bytes = [layers * layer_checkpoint_bytes for layers in stage_layers]
stage_weight_bytes[0] += embedding_bytes
stage_weight_bytes[-1] += embedding_bytes + final_norm_bytes
checkpoint_bytes = sum(stage_weight_bytes)

# Attention-only LoRA: linear_qkv and linear_proj, no expert FC1/FC2 adapters.
qkv_lora_per_layer = LORA_RANK * (HIDDEN + (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM)
proj_lora_per_layer = LORA_RANK * (Q_HEADS * HEAD_DIM + HIDDEN)
attention_lora_params = (qkv_lora_per_layer + proj_lora_per_layer) * LAYERS
# BF16 adapter + BF16 gradient + FP32 master + FP32 Adam m/v = 18 bytes/parameter.
attention_lora_training_bytes = 18 * attention_lora_params

# If every routed expert FC1/FC2 also receives LoRA: A+B for gate/up/down.
expert_lora_params_per_expert_layer = 3 * LORA_RANK * (HIDDEN + MOE_INTERMEDIATE)
all_expert_lora_params = expert_lora_params_per_expert_layer * EXPERTS * LAYERS
all_expert_lora_training_bytes = 18 * all_expert_lora_params

# BF16 KV, three sequences with prompt+response <=1024 tokens. PP-local KV is partitioned by layers.
tokens = 3 * 1024
kv_bytes_per_token_global = 2 * KV_HEADS * HEAD_DIM * 2 * LAYERS
kv_global_bytes = tokens * kv_bytes_per_token_global
# 256 MiB/rank provides 4096 tokens on a 32-layer stage, above the required 3072.
kv_budget_per_rank_bytes = 256 * 1024**2
kv_budget_tokens_32_layers = kv_budget_per_rank_bytes // (2 * KV_HEADS * HEAD_DIM * 2 * 32)

# Measured Qwen2.5-3B whole-node envelopes. Non-weight runtime includes actor, vLLM,
# Ray, CPU PSS, CUDA contexts, graphs, NCCL and the old 64 MiB/rank KV allocation.
host_after_cleanup = [9.809, 6.154, 5.613]
v43_initial = [18.288, 6.154, 5.613]
v43_peak = [33.722, 17.767, 20.499]
v43_base = [2472177664 / GIB, 1849847808 / GIB, 2472181760 / GIB]
nonweight_runtime = [v43_peak[i] - v43_initial[i] - v43_base[i] for i in range(3)]
new_kv_delta = (kv_budget_per_rank_bytes - 64 * 1024**2) / GIB
optimistic_nodes = [
    host_after_cleanup[i] + nonweight_runtime[i] + stage_weight_bytes[i] / GIB + new_kv_delta for i in range(3)
]

result = {
    "model": "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
    "source": "https://modelscope.cn/models/Qwen/Qwen3-235B-A22B-Instruct-2507-FP8/resolve/master/config.json",
    "units": "GiB unless explicitly stated",
    "parameters": {
        "total_from_formula_billion": (LAYERS * (attention + experts + router + norms) + 2 * embedding) / 1e9,
        "active_approx_billion": (LAYERS * (attention + 3 * HIDDEN * MOE_INTERMEDIATE * ACTIVE_EXPERTS + router + norms) + embedding) / 1e9,
        "attention_lora_million": attention_lora_params / 1e6,
        "all_expert_additional_lora_billion": all_expert_lora_params / 1e9,
    },
    "checkpoint": {
        "decimal_gb": checkpoint_bytes / GB,
        "total_gib": checkpoint_bytes / GIB,
        "stage_layers": stage_layers,
        "stage_weights_gib": [value / GIB for value in stage_weight_bytes],
        "bf16_full_base_gib_no_scales": ((LAYERS * (attention + experts + router + norms) + 2 * embedding) * 2) / GIB,
        "strict_200b_fp8_gib": 200e9 / GIB,
    },
    "lora_training_state": {
        "attention_only_total_gib": attention_lora_training_bytes / GIB,
        "all_expert_additional_total_gib": all_expert_lora_training_bytes / GIB,
        "all_expert_total_gib": (attention_lora_training_bytes + all_expert_lora_training_bytes) / GIB,
    },
    "kv": {
        "workload_tokens": tokens,
        "bf16_required_global_gib": kv_global_bytes / GIB,
        "budget_per_rank_gib": kv_budget_per_rank_bytes / GIB,
        "budget_global_gib": 3 * kv_budget_per_rank_bytes / GIB,
        "capacity_tokens_on_32_layer_stage": int(kv_budget_tokens_32_layers),
    },
    "runtime_projection": {
        "warning": "Lower-bound extrapolation from 3B, excluding unknown Qwen3 MoE/FP8 workspaces and startup transients.",
        "host_after_cleanup_gib": host_after_cleanup,
        "measured_3b_nonweight_runtime_gib": nonweight_runtime,
        "new_kv_delta_per_node_gib": new_kv_delta,
        "optimistic_node_totals_gib": optimistic_nodes,
        "optimistic_cluster_total_gib": sum(optimistic_nodes),
        "hot_node_with_extra_workspace_gib": {
            str(extra): max(optimistic_nodes) + extra for extra in (5, 10, 15, 20)
        },
        "cluster_with_extra_workspace_per_node_gib": {
            str(extra): sum(optimistic_nodes) + 3 * extra for extra in (5, 10, 15, 20)
        },
        "node_memtotal_gib": 127598832 / 1024**2,
    },
}

output = Path(__file__).resolve().parents[1] / "results" / "qwen3-235b-a22b-capacity-estimate.json"
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
