# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Experimental projection-contiguous QKV storage for TP1 workers."""

import os

import torch

_LAYOUT_ENV = "VERL_QKV_STORAGE_LAYOUT"
_INTERLEAVED = "gqa_interleaved"
_CONTIGUOUS = "projection_contiguous"
_applied = False


def current_qkv_storage_layout() -> str:
    layout = os.getenv(_LAYOUT_ENV, _INTERLEAVED)
    if layout not in (_INTERLEAVED, _CONTIGUOUS):
        raise ValueError(f"Unknown {_LAYOUT_ENV}={layout!r}")
    return layout


def contiguous_qkv_enabled() -> bool:
    return current_qkv_storage_layout() == _CONTIGUOUS


def split_contiguous_qkv(config, tensor: torch.Tensor, feature_dim: int | None = None):
    """Split [Q_all; K_all; V_all], preserving arbitrary trailing dimensions."""
    del feature_dim
    heads = config.num_attention_heads
    groups = config.num_query_groups
    width = config.kv_channels
    q_rows = heads * width * (2 if getattr(config, "attention_output_gate", False) else 1)
    kv_rows = groups * width
    if tensor.shape[0] != q_rows + 2 * kv_rows:
        raise ValueError(f"QKV row mismatch: expected={q_rows + 2 * kv_rows}, actual={tensor.shape[0]}")
    return torch.split(tensor, [q_rows, kv_rows, kv_rows], dim=0)


def merge_contiguous_qkv(config, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, feature_dim=None):
    del config, feature_dim
    return torch.cat((q, k, v), dim=0)


def interleaved_to_contiguous(tensor: torch.Tensor, *, heads: int, groups: int, width: int) -> torch.Tensor:
    """Convert only LoRA/checkpoint metadata or test fixtures, never a rollout base."""
    if heads % groups:
        raise ValueError("heads must be divisible by groups")
    per_group = heads // groups
    trailing = tensor.shape[1:]
    grouped = tensor.reshape(groups, per_group + 2, width, *trailing)
    q = grouped[:, :per_group].reshape(heads * width, *trailing)
    k = grouped[:, per_group].reshape(groups * width, *trailing)
    v = grouped[:, per_group + 1].reshape(groups * width, *trailing)
    return torch.cat((q, k, v), dim=0)


def apply_contiguous_qkv_patch() -> None:
    global _applied
    if _applied or not contiguous_qkv_enabled():
        return

    from megatron.bridge.models.conversion import param_mapping, peft_bridge
    from megatron.core.transformer import attention as attention_module
    from megatron.core.transformer.attention import SelfAttention

    original_merge_weights = param_mapping.merge_qkv_weights
    original_split_weights = param_mapping.split_qkv_weights
    original_merge_biases = param_mapping.merge_qkv_biases
    original_split_biases = param_mapping.split_qkv_biases

    def merge_weights(config, q, k, v, feature_dim=None):
        if contiguous_qkv_enabled():
            return merge_contiguous_qkv(config, q, k, v, feature_dim=feature_dim)
        return original_merge_weights(config, q, k, v, feature_dim=feature_dim)

    def split_weights(config, tensor, feature_dim=None):
        if contiguous_qkv_enabled():
            return split_contiguous_qkv(config, tensor, feature_dim=feature_dim)
        return original_split_weights(config, tensor, feature_dim=feature_dim)

    def merge_biases(config, q, k, v):
        if contiguous_qkv_enabled():
            return merge_contiguous_qkv(config, q, k, v)
        return original_merge_biases(config, q, k, v)

    def split_biases(config, tensor):
        if contiguous_qkv_enabled():
            return split_contiguous_qkv(config, tensor)
        return original_split_biases(config, tensor)

    param_mapping.merge_qkv_weights = merge_weights
    param_mapping.split_qkv_weights = split_weights
    param_mapping.merge_qkv_biases = merge_biases
    param_mapping.split_qkv_biases = split_biases
    # peft_bridge imported its own function references at module import time.
    peft_bridge.merge_qkv_weights = merge_weights
    peft_bridge.split_qkv_weights = split_weights

    def get_contiguous_qkv(
        self, hidden_states, key_value_states=None, output_gate: bool = False, split_qkv: bool = True
    ):
        del key_value_states
        if not split_qkv:
            raise NotImplementedError("Contiguous QKV requires split_qkv=True")
        if self.config.num_query_groups < self.world_size:
            raise NotImplementedError("Contiguous QKV currently requires TP <= query groups")
        if getattr(self.config, "fused_single_qkv_rope", False):
            raise NotImplementedError("Contiguous QKV is incompatible with fused packed-QKV RoPE")

        mixed_qkv, _ = attention_module.apply_module(self.linear_qkv)(hidden_states)
        head_size = self.hidden_size_per_attention_head
        q_width = self.num_attention_heads_per_partition * head_size * (2 if output_gate else 1)
        kv_width = self.num_query_groups_per_partition * head_size
        query, key, value = torch.split(mixed_qkv, [q_width, kv_width, kv_width], dim=-1)
        query = query.reshape(*query.shape[:-1], self.num_attention_heads_per_partition, -1)
        gate = None
        if output_gate:
            query, gate = torch.split(query, [head_size, head_size], dim=-1)
        key = key.reshape(*key.shape[:-1], self.num_query_groups_per_partition, head_size)
        value = value.reshape(*value.shape[:-1], self.num_query_groups_per_partition, head_size)
        if self.q_layernorm is not None:
            query = attention_module.apply_module(self.q_layernorm)(query)
        if self.k_layernorm is not None:
            key = attention_module.apply_module(self.k_layernorm)(key)
        if self.config.test_mode:
            self.run_realtime_tests()
        if output_gate:
            return query, key, value, gate
        return query, key, value

    SelfAttention.get_query_key_value_tensors = get_contiguous_qkv
    _applied = True
