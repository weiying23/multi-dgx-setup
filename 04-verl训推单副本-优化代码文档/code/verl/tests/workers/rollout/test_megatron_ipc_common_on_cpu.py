# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import pytest
import torch

from verl.workers.rollout.vllm.utils.megatron_ipc_common import (
    bind_meta_base,
    build_ipc_payload,
    restore_ipc_payload,
)


class _WeightsMapper:
    def __init__(self, *, prefixes=None, stacked=None):
        self.prefixes = prefixes or {}
        self.stacked = stacked or {}
        self.weights_transforms = []

    def _map_name_with_shard(self, name):
        for source, target in sorted(self.prefixes.items(), key=lambda item: len(item[0]), reverse=True):
            if name.startswith(source):
                name = target + name[len(source) :]
                break
        for source, (target, shard_id) in self.stacked.items():
            # Match vLLM WeightsMapper: stacked keys include a leading dot but
            # no trailing dot, so '.in_proj_qkv' also matches '.in_proj_qkvz'.
            marker = f".{source}"
            if marker in name:
                return name.replace(marker, f".{target}", 1), shard_id
        return name, None


def _add_meta_parameter(model, name, shape, *, dtype=torch.bfloat16, stride=None):
    parts = name.split(".")
    module = model
    for part in parts[:-1]:
        child = getattr(module, part, None)
        if child is None:
            child = torch.nn.Module()
            module.add_module(part, child)
        module = child
    if stride is None:
        tensor = torch.empty(shape, dtype=dtype, device="meta")
    else:
        tensor = torch.empty_strided(shape, stride, dtype=dtype, device="meta")
    parameter = torch.nn.Parameter(tensor)
    module.register_parameter(parts[-1], parameter)
    return parameter


def _roundtrip(weights):
    payload = build_ipc_payload(weights, lambda tensor: tensor)
    rebuild_calls = []

    def rebuild(handle, device_index):
        assert device_index == 0
        rebuild_calls.append(handle)
        return handle

    restored, retained = restore_ipc_payload(payload, rebuild, 0)
    assert len(rebuild_calls) == len(payload["handles"])
    return payload, restored, retained


def _qwen35_like_model():
    from vllm.model_executor.models.utils import WeightsMapper

    model = torch.nn.Module()
    _add_meta_parameter(model, "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight", (10, 2))
    _add_meta_parameter(model, "language_model.model.layers.0.linear_attn.in_proj_ba.weight", (4, 2))
    _add_meta_parameter(model, "language_model.lm_head.weight", (4, 2))
    _add_meta_parameter(model, "visual.blocks.0.attn.qkv.weight", (6, 2))
    model.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
        }
    )
    model.packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv": ["qkv"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    language = model.language_model.model
    language.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
            ".in_proj_z": (".in_proj_qkvz", 3),
            ".in_proj_b": (".in_proj_ba", 0),
            ".in_proj_a": (".in_proj_ba", 1),
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )
    language.packed_modules_mapping = {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    return model


def _qwen35_flat_weights():
    gdn_storage = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    return [
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", gdn_storage[2:9]),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight", gdn_storage[9:12]),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", gdn_storage[12:14]),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", gdn_storage[14:16]),
        ("lm_head.weight", torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)),
        ("model.visual.blocks.0.attn.qkv.weight", torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)),
    ], gdn_storage


def test_qwen35_names_pack_flat_shared_storage_without_model_branch():
    model = _qwen35_like_model()
    weights, gdn_storage = _qwen35_flat_weights()
    payload, restored, _ = _roundtrip(weights)
    assert len(payload["handles"]) == 3
    gdn_descriptors = [item for item in payload["tensors"] if "in_proj" in item["name"]]
    assert {item["storage_id"] for item in gdn_descriptors} == {0}
    assert [item["storage_offset"] for item in gdn_descriptors] == [4, 18, 24, 28]

    stats = bind_meta_base(model, restored)
    target = model.get_submodule("language_model.model.layers.0.linear_attn.in_proj_qkvz").weight
    assert stats["copied_base_bytes"] == 0
    assert target.untyped_storage().data_ptr() == gdn_storage.untyped_storage().data_ptr()
    assert target.storage_offset() == 4
    torch.testing.assert_close(target, gdn_storage[2:12])
    ba = model.get_submodule("language_model.model.layers.0.linear_attn.in_proj_ba").weight
    assert ba.untyped_storage().data_ptr() == gdn_storage.untyped_storage().data_ptr()
    assert ba.storage_offset() == 24
    torch.testing.assert_close(ba, gdn_storage[12:16])
    lm_head = model.language_model.lm_head.weight
    assert lm_head.untyped_storage().data_ptr() == weights[4][1].untyped_storage().data_ptr()
    visual_qkv = model.get_submodule("visual.blocks.0.attn.qkv").weight
    assert visual_qkv.untyped_storage().data_ptr() == weights[5][1].untyped_storage().data_ptr()


def test_qwen2_qkv_and_tied_embedding_keep_storage_identity():
    model = torch.nn.Module()
    _add_meta_parameter(model, "model.layers.0.self_attn.qkv_proj.weight", (12, 2))
    embedded = _add_meta_parameter(model, "model.embed_tokens.weight", (3, 2))
    _add_meta_parameter(model, "lm_head.weight", (3, 2))
    model.lm_head.register_parameter("weight", embedded)
    model.hf_to_vllm_mapper = _WeightsMapper(
        stacked={
            "q_proj": ("qkv_proj", "q"),
            "k_proj": ("qkv_proj", "k"),
            "v_proj": ("qkv_proj", "v"),
        }
    )
    model.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    qkv_storage = torch.arange(28, dtype=torch.bfloat16).reshape(14, 2)
    embedding = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
    weights = [
        ("model.layers.0.self_attn.q_proj.weight", qkv_storage[1:5]),
        ("model.layers.0.self_attn.k_proj.weight", qkv_storage[5:9]),
        ("model.layers.0.self_attn.v_proj.weight", qkv_storage[9:13]),
        ("model.embed_tokens.weight", embedding),
    ]
    _, restored, _ = _roundtrip(weights)

    bind_meta_base(model, restored)
    qkv = model.get_submodule("model.layers.0.self_attn.qkv_proj").weight
    assert qkv.untyped_storage().data_ptr() == qkv_storage.untyped_storage().data_ptr()
    assert qkv.storage_offset() == 2
    torch.testing.assert_close(qkv, qkv_storage[1:13])
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.lm_head.weight.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr()


def test_invalid_mapper_still_fails_closed_without_parent_packing():
    model = torch.nn.Module()
    _add_meta_parameter(model, "root.weight", (2,))
    model.hf_to_vllm_mapper = _WeightsMapper(prefixes={"root.": "missing."})
    with pytest.raises(ValueError, match="No live vLLM parameter"):
        bind_meta_base(model, [("root.weight", torch.zeros(2, dtype=torch.bfloat16))])
    assert model.root.weight.is_meta


def test_packed_binding_rejects_reordered_or_disjoint_storage_before_mutation():
    model = _qwen35_like_model()
    weights, _ = _qwen35_flat_weights()
    disjoint = torch.randn(3, 2, dtype=torch.bfloat16)
    weights[1] = (weights[1][0], disjoint)
    with pytest.raises(ValueError, match="do not share one storage"):
        bind_meta_base(model, weights)
    assert model.get_submodule("language_model.model.layers.0.linear_attn.in_proj_qkvz").weight.is_meta
    assert model.language_model.lm_head.weight.is_meta


def test_direct_contiguous_shape_adaptation_is_a_view():
    model = torch.nn.Module()
    _add_meta_parameter(model, "root.conv1d.weight", (4, 1, 2))
    storage = torch.arange(12, dtype=torch.bfloat16).reshape(6, 2)
    source = storage[1:5]
    _, restored, _ = _roundtrip([("root.conv1d.weight", source)])

    bind_meta_base(model, restored)
    target = model.root.conv1d.weight
    assert target.shape == (4, 1, 2)
    assert target.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert target.storage_offset() == source.storage_offset()
    torch.testing.assert_close(target.reshape(4, 2), source)


def test_direct_view_preserves_nonzero_offset_and_noncontiguous_stride():
    model = torch.nn.Module()
    _add_meta_parameter(model, "root.weight", (2, 3), dtype=torch.float32, stride=(1, 4))
    source_storage = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    source = source_storage[1:4, 1:3].t()
    assert source.storage_offset() != 0 and not source.is_contiguous()
    payload, restored, _ = _roundtrip([("root.weight", source)])
    descriptor = payload["tensors"][0]
    assert descriptor["stride"] == source.stride()
    assert descriptor["storage_offset"] == source.storage_offset()

    bind_meta_base(model, restored)
    target = model.root.weight
    assert target.untyped_storage().data_ptr() == source_storage.untyped_storage().data_ptr()
    assert target.storage_offset() == source.storage_offset()
    assert target.stride() == source.stride()
    torch.testing.assert_close(target, source)


def _add_fp32_transform():
    return {"op": "add_fp32", "value": 1.0, "execution": "consumer_per_use"}


class _TransformConsumer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(4, dtype=torch.bfloat16, device="meta"))
        self.prepared = []

    def prepare_ipc_weight_transform(self, transform):
        assert transform == _add_fp32_transform()
        self.prepared.append(transform)

        def commit():
            self.ipc_weight_transform = transform

        return commit


def test_v2_transform_roundtrip_and_consumer_capability_preserve_raw_storage():
    model = torch.nn.Module()
    model.norm = _TransformConsumer()
    source = torch.tensor([2**-8, -0.25, 0.0, 0.5], dtype=torch.bfloat16)
    source_before = source.clone()
    payload, restored, _ = _roundtrip([("norm.weight", source, _add_fp32_transform())])

    assert payload["version"] == 2
    assert payload["required_capabilities"] == ["value_transform.add_fp32.v1"]
    assert len(restored) == 1 and len(restored[0]) == 3
    stats = bind_meta_base(model, restored)
    assert stats["transformed_names"] == ["norm.weight"]
    assert model.norm.ipc_weight_transform == _add_fp32_transform()
    assert model.norm.weight.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    assert torch.equal(model.norm.weight, source_before)
    assert torch.equal(source, source_before)


def test_transform_capability_is_rejected_before_any_parameter_mutation():
    model = torch.nn.Module()
    _add_meta_parameter(model, "plain.weight", (4,))
    _add_meta_parameter(model, "unsupported.weight", (4,))
    weights = [
        ("plain.weight", torch.zeros(4, dtype=torch.bfloat16)),
        ("unsupported.weight", torch.zeros(4, dtype=torch.bfloat16), _add_fp32_transform()),
    ]
    with pytest.raises(NotImplementedError, match="cannot consume"):
        bind_meta_base(model, weights)
    assert model.plain.weight.is_meta
    assert model.unsupported.weight.is_meta


def test_packed_or_unknown_transforms_fail_closed():
    model = _qwen35_like_model()
    weights, _ = _qwen35_flat_weights()
    name, source = weights[0]
    weights[0] = (name, source, _add_fp32_transform())
    with pytest.raises(NotImplementedError, match="cannot bind packed"):
        bind_meta_base(model, weights)
    assert model.language_model.lm_head.weight.is_meta

    reduce_calls = []
    with pytest.raises(NotImplementedError, match="Unsupported IPC weight transform"):
        build_ipc_payload(
            [("weight", source, {"op": "unknown", "value": 1.0, "execution": "consumer_per_use"})],
            reduce_calls.append,
        )
    assert reduce_calls == []


def test_v2_transform_requires_matching_capability_before_reopening_handles():
    source = torch.zeros(4, dtype=torch.bfloat16)
    payload = build_ipc_payload([("weight", source, _add_fp32_transform())], lambda tensor: tensor)
    payload["required_capabilities"] = []
    rebuild_calls = []
    with pytest.raises(ValueError, match="lacks required capability"):
        restore_ipc_payload(payload, lambda handle, index: rebuild_calls.append(handle), 0)
    assert rebuild_calls == []


def _qwen35_moe_model():
    model = torch.nn.Module()
    _add_meta_parameter(model, "model.language_model.layers.0.mlp.experts.routed_experts.w13_weight", (2, 4, 3))
    _add_meta_parameter(model, "model.language_model.layers.0.mlp.experts.routed_experts.w2_weight", (2, 3, 2))
    return model


def _qwen35_moe_weights(experts=2, intermediate=2, hidden=3):
    w13 = torch.arange(experts * 2 * intermediate * hidden, dtype=torch.bfloat16).reshape(
        experts, 2, intermediate, hidden
    )
    w2 = torch.arange(experts * hidden * intermediate, dtype=torch.bfloat16).reshape(
        experts, hidden, intermediate
    ) + 1000
    weights = []
    for expert in range(experts):
        prefix = f"model.language_model.layers.0.mlp.experts.{expert}"
        weights.extend(
            [
                (f"{prefix}.gate_proj.weight", w13[expert, 0]),
                (f"{prefix}.up_proj.weight", w13[expert, 1]),
                (f"{prefix}.down_proj.weight", w2[expert]),
            ]
        )
    return weights, w13, w2


def test_qwen35_moe_per_expert_views_pack_into_fused_3d_zero_copy():
    model = _qwen35_moe_model()
    weights, w13, w2 = _qwen35_moe_weights()
    _, restored, _ = _roundtrip(weights)

    stats = bind_meta_base(model, restored)
    target13 = model.get_submodule(
        "model.language_model.layers.0.mlp.experts.routed_experts"
    ).w13_weight
    target2 = model.get_submodule(
        "model.language_model.layers.0.mlp.experts.routed_experts"
    ).w2_weight
    assert stats["copied_base_bytes"] == 0
    assert target13.untyped_storage().data_ptr() == w13.untyped_storage().data_ptr()
    assert target2.untyped_storage().data_ptr() == w2.untyped_storage().data_ptr()
    assert target13.storage_offset() == 0 and target2.storage_offset() == 0
    torch.testing.assert_close(target13, w13.reshape(2, 4, 3))
    torch.testing.assert_close(target2, w2.reshape(2, 3, 2))


def test_qwen35_moe_packing_rejects_reordered_offsets_before_mutation():
    model = _qwen35_moe_model()
    weights, _, _ = _qwen35_moe_weights()
    # Swap the actual gate/up views for expert 0 while keeping names; the
    # order metadata now demands offsets 1*I*H then 0, not 0 then 1*I*H.
    gate_name, gate_view = weights[0]
    up_name, up_view = weights[1]
    weights[0] = (gate_name, up_view)
    weights[1] = (up_name, gate_view)
    _, restored, _ = _roundtrip(weights)
    with pytest.raises(ValueError, match="gap, overlap, or reordering"):
        bind_meta_base(model, restored)
    routed = model.get_submodule("model.language_model.layers.0.mlp.experts.routed_experts")
    assert routed.w13_weight.is_meta and routed.w2_weight.is_meta


def test_qwen35_moe_packing_rejects_copied_or_disjoint_storage_before_mutation():
    model = _qwen35_moe_model()
    weights, _, _ = _qwen35_moe_weights()
    copied = weights[0][1].clone()
    weights[0] = (weights[0][0], copied)
    _, restored, _ = _roundtrip(weights)
    with pytest.raises(ValueError, match="do not share one storage"):
        bind_meta_base(model, restored)
    routed = model.get_submodule("model.language_model.layers.0.mlp.experts.routed_experts")
    assert routed.w13_weight.is_meta and routed.w2_weight.is_meta


def test_qwen35_moe_packing_rejects_stride_mismatch_before_mutation():
    model = _qwen35_moe_model()
    weights, _, _ = _qwen35_moe_weights()
    # A same-storage view with noncontiguous strides must fail stride validation.
    strided = torch.as_strided(weights[0][1], size=(2, 3), stride=(1, 2), storage_offset=0)
    assert strided.untyped_storage().data_ptr() == weights[0][1].untyped_storage().data_ptr()
    weights[0] = (weights[0][0], strided)
    _, restored, _ = _roundtrip(weights)
    with pytest.raises(ValueError, match="strides? mismatch|shape mismatch|column mismatch"):
        bind_meta_base(model, restored)
    routed = model.get_submodule("model.language_model.layers.0.mlp.experts.routed_experts")
    assert routed.w13_weight.is_meta and routed.w2_weight.is_meta
