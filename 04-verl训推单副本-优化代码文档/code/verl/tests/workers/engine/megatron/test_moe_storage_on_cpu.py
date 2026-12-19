# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest
import torch

from verl.workers.engine.megatron.utils.moe_storage import consolidate_moe_expert_storage


def _grouped_linear(num_experts, shape):
    module = torch.nn.Module()
    originals = []
    for expert in range(num_experts):
        weight = torch.arange(expert * 100, expert * 100 + torch.tensor(shape).prod().item(), dtype=torch.bfloat16)
        weight = weight.reshape(shape)
        parameter = torch.nn.Parameter(weight, requires_grad=False)
        module.register_parameter(f"weight{expert}", parameter)
        originals.append(parameter)
    return module, originals


def _moe_chunk():
    chunk = torch.nn.Module()
    mlp = torch.nn.Module()
    experts = torch.nn.Module()
    fc1, fc1_params = _grouped_linear(4, (6, 3))
    fc2, fc2_params = _grouped_linear(4, (3, 3))
    experts.linear_fc1 = fc1
    experts.linear_fc2 = fc2
    mlp.experts = experts
    chunk.language_model = torch.nn.Module()
    chunk.language_model.mlp = mlp
    return chunk, fc1, fc1_params, fc2, fc2_params


def test_consolidation_preserves_parameter_identity_values_and_views():
    chunk, fc1, fc1_params, fc2, fc2_params = _moe_chunk()
    fc1_orig = [p.detach().clone() for p in fc1_params]
    fc2_orig = [p.detach().clone() for p in fc2_params]

    records = consolidate_moe_expert_storage([chunk])
    records = [record for record in records if not record.get("skipped")]
    assert len(records) == 2
    assert sum(record["experts"] for record in records) == 8

    for module, params, originals, shape in (
        (fc1, fc1_params, fc1_orig, (4, 6, 3)),
        (fc2, fc2_params, fc2_orig, (4, 3, 3)),
    ):
        backing = module._ipc_contiguous_weight_backing
        assert tuple(backing.shape) == shape
        base_ptr = backing.untyped_storage().data_ptr()
        per_expert_numel = originals[0].numel()
        for i, (parameter, original) in enumerate(zip(params, originals, strict=True)):
            assert module.get_parameter(f"weight{i}") is parameter
            assert parameter.untyped_storage().data_ptr() == base_ptr
            assert parameter.storage_offset() == i * per_expert_numel
            assert tuple(parameter.shape) == tuple(original.shape)
            assert tuple(parameter.stride()) == tuple(original.stride())
            torch.testing.assert_close(parameter.detach(), original)


def test_consolidation_is_opt_in_and_fails_when_enabled_without_experts(monkeypatch):
    monkeypatch.delenv("VERL_CONTIGUOUS_MOE_EXPERTS", raising=False)
    consolidate_moe_expert_storage([torch.nn.Module()])
    monkeypatch.setenv("VERL_CONTIGUOUS_MOE_EXPERTS", "1")
    with pytest.raises(RuntimeError, match="no grouped routed-expert linear modules"):
        consolidate_moe_expert_storage([torch.nn.Module()])


def test_consolidation_rejects_noncontiguous_expert_indices():
    chunk = torch.nn.Module()
    mlp = torch.nn.Module()
    experts = torch.nn.Module()
    linear = torch.nn.Module()
    linear.register_parameter("weight0", torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False))
    linear.register_parameter("weight2", torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False))
    experts.linear_fc1 = linear
    mlp.experts = experts
    chunk.language_model = torch.nn.Module()
    chunk.language_model.mlp = mlp
    with pytest.raises(ValueError, match="Non-contiguous grouped-expert"):
        consolidate_moe_expert_storage([chunk])


def test_consolidation_preload_mode_discards_values_without_copying():
    chunk, fc1, fc1_params, fc2, fc2_params = _moe_chunk()
    param_ids = [id(p) for p in fc1_params + fc2_params]
    records = consolidate_moe_expert_storage([chunk], preserve_values=False)
    records = [record for record in records if not record.get("skipped")]
    assert len(records) == 2
    for module, params, shape in ((fc1, fc1_params, (4, 6, 3)), (fc2, fc2_params, (4, 3, 3))):
        backing = module._ipc_contiguous_weight_backing
        assert tuple(backing.shape) == shape
        base_ptr = backing.untyped_storage().data_ptr()
        per_expert_numel = params[0].numel()
        for i, parameter in enumerate(params):
            assert parameter.untyped_storage().data_ptr() == base_ptr
            assert parameter.storage_offset() == i * per_expert_numel
            assert tuple(parameter.shape) == tuple(backing.shape[1:])
            assert tuple(parameter.stride()) == tuple(backing[i].stride())
    assert [id(p) for p in fc1_params + fc2_params] == param_ids
