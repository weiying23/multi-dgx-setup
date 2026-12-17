# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from verl.workers.engine.megatron.utils import qkv_contiguous


def _config(**kwargs):
    values = dict(num_attention_heads=4, num_query_groups=2, kv_channels=3, attention_output_gate=False)
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_gated_contiguous_qkv_uses_doubled_query_rows():
    config = _config(attention_output_gate=True)
    contiguous = torch.randn(36, 5)
    q, k, v = qkv_contiguous.split_contiguous_qkv(config, contiguous)
    assert q.shape == (24, 5)
    assert k.shape == v.shape == (6, 5)
    assert q.data_ptr() == contiguous.data_ptr()
    assert k.storage_offset() == 24 * 5
    assert v.storage_offset() == 36 * 5 - 6 * 5
    torch.testing.assert_close(qkv_contiguous.merge_contiguous_qkv(config, q, k, v), contiguous)


def test_contiguous_conversion_roundtrip():
    torch.manual_seed(7)
    interleaved = torch.randn(24, 5)
    contiguous = qkv_contiguous.interleaved_to_contiguous(interleaved, heads=4, groups=2, width=3)
    q, k, v = qkv_contiguous.split_contiguous_qkv(_config(), contiguous)
    rebuilt = qkv_contiguous.merge_contiguous_qkv(_config(), q, k, v)
    torch.testing.assert_close(rebuilt, contiguous, rtol=0, atol=0)
    grouped = interleaved.reshape(2, 4, 3, 5)
    expected = torch.cat(
        (
            grouped[:, :2].reshape(12, 5),
            grouped[:, 2].reshape(6, 5),
            grouped[:, 3].reshape(6, 5),
        ),
        dim=0,
    )
    torch.testing.assert_close(contiguous, expected, rtol=0, atol=0)


def test_attention_forward_and_backward_match_unfused_projections(monkeypatch):
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", "projection_contiguous")
    qkv_contiguous.apply_contiguous_qkv_patch()
    from megatron.core.transformer.attention import SelfAttention

    torch.manual_seed(11)
    heads, groups, width, hidden = 4, 2, 3, 4
    q_weight = torch.randn(heads * width, hidden, requires_grad=True)
    k_weight = torch.randn(groups * width, hidden, requires_grad=True)
    v_weight = torch.randn(groups * width, hidden, requires_grad=True)
    q_bias = torch.randn(heads * width, requires_grad=True)
    k_bias = torch.randn(groups * width, requires_grad=True)
    v_bias = torch.randn(groups * width, requires_grad=True)

    class FusedQKV(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.cat((q_weight, k_weight, v_weight)).detach())
            self.bias = torch.nn.Parameter(torch.cat((q_bias, k_bias, v_bias)).detach())

        def forward(self, hidden):
            return F.linear(hidden, self.weight, self.bias), None

    attention = SimpleNamespace(
        linear_qkv=FusedQKV(),
        hidden_size_per_attention_head=width,
        num_attention_heads_per_partition=heads,
        num_query_groups_per_partition=groups,
        world_size=1,
        config=SimpleNamespace(num_query_groups=groups, test_mode=False, fused_single_qkv_rope=False),
        q_layernorm=None,
        k_layernorm=None,
    )
    actual_input = torch.randn(5, 1, hidden, requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    actual = SelfAttention.get_query_key_value_tensors(attention, actual_input)
    expected = (
        F.linear(expected_input, q_weight, q_bias).reshape(5, 1, heads, width),
        F.linear(expected_input, k_weight, k_bias).reshape(5, 1, groups, width),
        F.linear(expected_input, v_weight, v_bias).reshape(5, 1, groups, width),
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    actual_loss = sum(tensor.square().sum() for tensor in actual)
    expected_loss = sum(tensor.square().sum() for tensor in expected)
    actual_loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(
        attention.linear_qkv.weight.grad,
        torch.cat((q_weight.grad, k_weight.grad, v_weight.grad)),
    )
    torch.testing.assert_close(attention.linear_qkv.bias.grad, torch.cat((q_bias.grad, k_bias.grad, v_bias.grad)))


def test_gated_attention_splits_interleaved_query_and_output_gate(monkeypatch):
    monkeypatch.setenv("VERL_QKV_STORAGE_LAYOUT", "projection_contiguous")
    qkv_contiguous.apply_contiguous_qkv_patch()
    from megatron.core.transformer.attention import SelfAttention

    heads, groups, width, hidden = 4, 2, 3, 4
    q_weight = torch.randn(heads * 2, width, hidden)
    k_weight = torch.randn(groups * width, hidden)
    v_weight = torch.randn(groups * width, hidden)

    class FusedQKV(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.cat((q_weight.reshape(heads * 2 * width, hidden), k_weight, v_weight)).detach()
            )

        def forward(self, hidden_states):
            return F.linear(hidden_states, self.weight), None

    attention = SimpleNamespace(
        linear_qkv=FusedQKV(),
        hidden_size_per_attention_head=width,
        num_attention_heads_per_partition=heads,
        num_query_groups_per_partition=groups,
        world_size=1,
        config=SimpleNamespace(num_query_groups=groups, test_mode=False, fused_single_qkv_rope=False),
        q_layernorm=None,
        k_layernorm=None,
    )
    hidden_states = torch.randn(5, 1, hidden)
    query, key, value, gate = SelfAttention.get_query_key_value_tensors(
        attention, hidden_states, output_gate=True
    )
    expected = (
        F.linear(hidden_states, q_weight[0::2].reshape(heads * width, hidden)).reshape(5, 1, heads, width),
        F.linear(hidden_states, k_weight).reshape(5, 1, groups, width),
        F.linear(hidden_states, v_weight).reshape(5, 1, groups, width),
        F.linear(hidden_states, q_weight[1::2].reshape(heads * width, hidden)).reshape(5, 1, heads, width),
    )
    for actual, wanted in zip((query, key, value, gate), expected, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
