# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Export Qwen2 PP-local frozen base parameters without layout conversion."""

import torch


def _base_module(module):
    # Megatron-Bridge LoRALinear.weight is an effective merged-weight property,
    # not the frozen parameter. Never access it on the wrapper: doing so creates
    # a full base-sized temporary and makes vLLM apply the adapter twice.
    return getattr(module, "base_layer", getattr(module, "to_wrap", module))


def _parameter(module, name: str, *, required: bool = True):
    module = _base_module(module)
    value = getattr(module, name, None)
    if value is None:
        if required:
            raise ValueError(f"Missing {name} on {type(module).__name__}")
        return None
    if not isinstance(value, torch.nn.Parameter):
        raise TypeError(
            f"Expected raw Parameter {name}, got {type(value).__name__}; computed/merged tensors are forbidden"
        )
    return value.detach()


def _check_frozen(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_cuda or tensor.dtype != torch.bfloat16 or tensor.requires_grad:
        raise ValueError(f"Shared base must be frozen CUDA BF16: {name}")
    if not tensor.is_contiguous():
        raise ValueError(f"Shared base must be contiguous: {name}, stride={tensor.stride()}")
    return tensor


def collect_qwen2_pp_base(model, *, first_stage: bool, last_stage: bool) -> list[tuple[str, torch.Tensor]]:
    """Return vLLM-named views of the frozen fused Megatron tensors on one PP stage."""
    weights: list[tuple[str, torch.Tensor]] = []

    def add(name: str, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            weights.append((name, _check_frozen(name, tensor)))

    if first_stage:
        add("model.embed_tokens.weight", _parameter(model.embedding.word_embeddings, "weight"))
    if last_stage:
        # vLLM's last PP stage owns the tied embedding through lm_head.
        add("model.embed_tokens.weight", _parameter(model.output_layer, "weight"))
        add("model.norm.weight", _parameter(model.decoder.final_layernorm, "weight"))

    for layer in model.decoder.layers:
        layer_index = int(layer.layer_number) - 1
        prefix = f"model.layers.{layer_index}"
        attention = layer.self_attention
        qkv = _base_module(attention.linear_qkv)
        fc1 = _base_module(layer.mlp.linear_fc1)

        # Read the actual qualified parameter names as a fallback for wrappers
        # that register fused-norm parameters without exposing matching attrs.
        layer_parameters = {
            name.replace(".base_layer", "").replace(".to_wrap", ""): parameter.detach()
            for name, parameter in layer.named_parameters()
        }
        input_norm_weight = layer_parameters.get("input_layernorm.weight")
        if input_norm_weight is None:
            input_norm_weight = layer_parameters.get("self_attention.linear_qkv.layer_norm_weight")
        if input_norm_weight is None:
            raise ValueError(f"Missing input norm on Megatron layer {layer_index}; parameters={list(layer_parameters)}")
        add(f"{prefix}.input_layernorm.weight", input_norm_weight)

        add(f"{prefix}.self_attn.qkv_proj.weight", _parameter(qkv, "weight"))
        add(f"{prefix}.self_attn.qkv_proj.bias", _parameter(qkv, "bias"))
        add(f"{prefix}.self_attn.o_proj.weight", _parameter(attention.linear_proj, "weight"))
        add(f"{prefix}.self_attn.q_norm.weight", _parameter(attention.q_layernorm, "weight", required=False))
        add(f"{prefix}.self_attn.k_norm.weight", _parameter(attention.k_layernorm, "weight", required=False))

        post_norm_weight = layer_parameters.get("pre_mlp_layernorm.weight")
        if post_norm_weight is None:
            post_norm_weight = layer_parameters.get("mlp.linear_fc1.layer_norm_weight")
        if post_norm_weight is None:
            raise ValueError(f"Missing post-attention norm on Megatron layer {layer_index}")
        add(f"{prefix}.post_attention_layernorm.weight", post_norm_weight)
        add(f"{prefix}.mlp.gate_up_proj.weight", _parameter(fc1, "weight"))
        add(f"{prefix}.mlp.down_proj.weight", _parameter(layer.mlp.linear_fc2, "weight"))

    names = [name for name, _ in weights]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate Qwen2 base export names")
    return weights
