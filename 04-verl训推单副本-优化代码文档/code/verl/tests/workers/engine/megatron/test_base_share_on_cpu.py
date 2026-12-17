# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from types import SimpleNamespace

import pytest
import torch

from verl.workers.engine.megatron.utils.base_share import _parameter, collect_pp_base


class EffectiveWeightWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_wrap = torch.nn.Linear(3, 2, bias=False)
        self.effective_weight_reads = 0

    @property
    def weight(self):
        self.effective_weight_reads += 1
        return self.to_wrap.weight + 1.0


def test_lora_wrapper_exports_raw_parameter_without_merged_temporary():
    wrapper = EffectiveWeightWrapper()
    exported = _parameter(wrapper, "weight")
    assert exported.data_ptr() == wrapper.to_wrap.weight.data_ptr()
    assert exported.untyped_storage().data_ptr() == wrapper.to_wrap.weight.untyped_storage().data_ptr()
    assert wrapper.effective_weight_reads == 0


def test_computed_weight_without_raw_wrapper_is_rejected():
    class ComputedOnly(torch.nn.Module):
        @property
        def weight(self):
            return torch.ones(2, 3)

    with pytest.raises(TypeError, match="computed/merged tensors are forbidden"):
        _parameter(ComputedOnly(), "weight")


def test_physical_mapping_hook_exports_views_and_transform_without_model_branch(monkeypatch):
    source = torch.nn.Parameter(torch.arange(8, dtype=torch.bfloat16), requires_grad=False)
    transform = {"op": "add_fp32", "value": 1.0, "execution": "consumer_per_use"}

    class Mapping:
        def _local_conversion_params(self, weight, *, global_param_name, megatron_module):
            assert weight.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
            assert global_param_name == "layer.norm.weight"
            return (SimpleNamespace(name="layer.norm.weight", weight=weight, transform=transform),)

    task = SimpleNamespace(
        param_weight=source,
        global_param_name="layer.norm.weight",
        mapping=Mapping(),
        megatron_module=torch.nn.Module(),
    )
    bridge = SimpleNamespace(get_conversion_tasks=lambda model: [task])
    monkeypatch.setattr(
        "verl.workers.engine.megatron.utils.base_share._check_frozen", lambda name, parameter: parameter.detach()
    )

    weights = collect_pp_base(bridge, torch.nn.Module())
    assert len(weights) == 1
    name, weight, exported_transform = weights[0]
    assert name == "layer.norm.weight"
    assert weight.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    assert exported_transform == transform and exported_transform is not transform


def test_tied_last_stage_output_exports_canonical_embedding_view(monkeypatch):
    local_model = torch.nn.Module()
    local_model.post_process = True
    local_model.config = SimpleNamespace(share_embeddings_and_output_weights=True)
    local_model.output_layer = torch.nn.Linear(3, 2, bias=False)
    local_model.output_layer.weight.requires_grad_(False)

    class Spec:
        name = "model.embed_tokens.weight"
        split_count = 1

        @staticmethod
        def select(weight):
            return weight

    task = SimpleNamespace(
        param_weight=None,
        global_param_name="embedding.word_embeddings.weight",
        mapping=SimpleNamespace(tp_size=1),
        local_hf_param_specs=lambda: (Spec(),),
    )
    bridge = SimpleNamespace(get_conversion_tasks=lambda model: [task])
    monkeypatch.setattr(
        "verl.workers.engine.megatron.utils.base_share._check_frozen", lambda name, parameter: parameter.detach()
    )

    weights = collect_pp_base(bridge, local_model)

    assert len(weights) == 1
    name, weight = weights[0]
    assert name == "model.embed_tokens.weight"
    assert weight.untyped_storage().data_ptr() == local_model.output_layer.weight.untyped_storage().data_ptr()


def test_physical_mapping_hook_rejects_allocated_view(monkeypatch):
    source = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)

    class Mapping:
        def _local_conversion_params(self, weight, **kwargs):
            return (SimpleNamespace(name="copied.weight", weight=weight.clone(), transform=None),)

    task = SimpleNamespace(
        param_weight=source,
        global_param_name="copied.weight",
        mapping=Mapping(),
        megatron_module=torch.nn.Module(),
    )
    bridge = SimpleNamespace(get_conversion_tasks=lambda model: [task])
    monkeypatch.setattr(
        "verl.workers.engine.megatron.utils.base_share._check_frozen", lambda name, parameter: parameter.detach()
    )
    with pytest.raises(ValueError, match="allocated new storage"):
        collect_pp_base(bridge, torch.nn.Module())
