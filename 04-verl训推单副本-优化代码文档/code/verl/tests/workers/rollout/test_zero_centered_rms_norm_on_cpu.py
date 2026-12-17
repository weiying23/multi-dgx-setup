# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

import pytest
import torch
from vllm.config import VllmConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNormGated

from verl.workers.rollout.vllm.utils.megatron_ipc_common import bind_meta_base

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PATCH_PATH = _REPO_ROOT / "verl/workers/rollout/vllm/utils/zero_centered_norm.py"
_SPEC = importlib.util.spec_from_file_location("zero_centered_norm", _PATCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_ZERO_CENTERED_NORM = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ZERO_CENTERED_NORM)
patch_zero_centered_rms_norm_gated = _ZERO_CENTERED_NORM.patch_zero_centered_rms_norm_gated

_ORIGINAL_FORWARD_NATIVE = RMSNormGated.forward_native
_ORIGINAL_FORWARD_STATIC = RMSNormGated.forward_static
patch_zero_centered_rms_norm_gated()

_TRANSFORM = {"op": "add_fp32", "value": 1.0, "execution": "consumer_per_use"}
_RAW_VALUES = [2**-8, 0.0, -(2**-8), 2**-7]


@pytest.fixture(autouse=True)
def _vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


def _make_norm() -> RMSNormGated:
    norm = RMSNormGated(len(_RAW_VALUES), eps=1e-6, dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        norm.weight.copy_(torch.tensor(_RAW_VALUES, dtype=torch.float32).to(torch.bfloat16))
    return norm


def _make_input() -> torch.Tensor:
    return torch.tensor(
        [[0.25, -1.5, 2.0, 0.75], [-0.5, 0.125, 1.25, -2.0]],
        dtype=torch.float32,
    )


def _reference(norm: RMSNormGated, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    return (normalized * weight).to(x.dtype)


def _assert_raw_weight_unchanged(norm: RMSNormGated, original_weight, original_bits) -> None:
    assert norm.weight is original_weight
    assert torch.equal(norm.weight.detach().view(torch.int16), original_bits)


@pytest.mark.parametrize("method_name", ["forward_native", "forward_cuda", "forward_xpu", "forward"])
def test_fp32_offset_and_raw_weight_preservation(method_name: str) -> None:
    norm = _make_norm()
    x = _make_input()
    original_weight = norm.weight
    original_bits = original_weight.detach().view(torch.int16).clone()

    commit = norm.prepare_ipc_weight_transform(dict(_TRANSFORM))
    assert not hasattr(norm, "ipc_weight_transform")
    _assert_raw_weight_unchanged(norm, original_weight, original_bits)

    commit()
    commit()
    actual = getattr(norm, method_name)(x)
    expected = _reference(norm, x, norm.weight.detach().float() + 1.0)
    bf16_pre_add = _reference(norm, x, norm.weight.detach() + 1.0)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, bf16_pre_add)
    _assert_raw_weight_unchanged(norm, original_weight, original_bits)


def test_no_transform_uses_original_native_implementation() -> None:
    norm = _make_norm()
    x = _make_input()
    original_weight = norm.weight
    original_bits = original_weight.detach().view(torch.int16).clone()

    expected = _ORIGINAL_FORWARD_NATIVE(norm, x)
    actual = norm.forward_native(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, _reference(norm, x, norm.weight.detach().float()), rtol=0, atol=0)
    _assert_raw_weight_unchanged(norm, original_weight, original_bits)


def test_patch_and_commit_are_idempotent() -> None:
    patched_methods = (
        RMSNormGated.__init__,
        RMSNormGated.forward_native,
        RMSNormGated.forward_cuda,
        RMSNormGated.forward_xpu,
        RMSNormGated.prepare_ipc_weight_transform,
    )
    patch_zero_centered_rms_norm_gated()
    assert patched_methods == (
        RMSNormGated.__init__,
        RMSNormGated.forward_native,
        RMSNormGated.forward_cuda,
        RMSNormGated.forward_xpu,
        RMSNormGated.prepare_ipc_weight_transform,
    )
    assert RMSNormGated.forward_static is _ORIGINAL_FORWARD_STATIC

    norm = _make_norm()
    first_commit = norm.prepare_ipc_weight_transform(dict(_TRANSFORM))
    second_commit = norm.prepare_ipc_weight_transform(dict(_TRANSFORM))
    first_commit()
    first_state = norm.ipc_weight_transform
    first_commit()
    second_commit()
    second_commit()
    assert norm.ipc_weight_transform == first_state
    assert norm.ipc_weight_transform["value"] == 1.0


@pytest.mark.parametrize(
    "transform",
    [
        None,
        {},
        {"op": "add_fp32", "value": 1.0},
        {**_TRANSFORM, "extra": None},
        {**_TRANSFORM, "op": "add"},
        {**_TRANSFORM, "value": 0.0},
        {**_TRANSFORM, "value": True},
        {**_TRANSFORM, "execution": "producer"},
    ],
)
def test_unknown_transform_fails_closed(transform) -> None:
    norm = _make_norm()
    with pytest.raises((TypeError, ValueError)):
        norm.prepare_ipc_weight_transform(transform)
    assert not hasattr(norm, "ipc_weight_transform")


def test_weight_must_be_a_parameter() -> None:
    norm = _make_norm()
    norm.register_parameter("weight", None)
    with pytest.raises(TypeError, match="weight Parameter"):
        norm.prepare_ipc_weight_transform(dict(_TRANSFORM))


@pytest.mark.parametrize("transformed", [False, True])
def test_gdn_fused_decode_is_disabled_only_for_raw_zero_centered_norm(monkeypatch, transformed) -> None:
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    originals = getattr(QwenGatedDeltaNetAttention, "_verl_zero_centered_gdn_originals")
    monkeypatch.setitem(originals, "forward_cuda", lambda self, x: x)
    layer = object.__new__(QwenGatedDeltaNetAttention)
    layer.norm = SimpleNamespace(ipc_weight_transform=_TRANSFORM) if transformed else SimpleNamespace()
    layer.enable_fused_gdn_decode = True
    layer.gdn_decode_kernel = "cuda"

    assert QwenGatedDeltaNetAttention.forward_cuda(layer, "input") == "input"
    assert layer.enable_fused_gdn_decode is not transformed
    assert layer.gdn_decode_kernel == ("triton" if transformed else "cuda")


def test_explicit_device_cannot_escape_meta_model_initialization() -> None:
    with torch.device("meta"):
        norm = RMSNormGated(len(_RAW_VALUES), eps=1e-6, dtype=torch.bfloat16, device="cpu")
    assert norm.weight.is_meta
    assert norm.weight.device.type == "meta"


def test_real_norm_ipc_binding_and_forward_share_raw_storage() -> None:
    model = torch.nn.Module()
    model.norm = RMSNormGated(len(_RAW_VALUES), eps=1e-6, dtype=torch.bfloat16, device="meta")
    source = torch.tensor(_RAW_VALUES, dtype=torch.float32).to(torch.bfloat16)
    source_bits = source.view(torch.int16).clone()
    stats = bind_meta_base(model, [("norm.weight", source, dict(_TRANSFORM))])
    x = _make_input()

    actual = model.norm(x)
    expected = _reference(model.norm, x, source.float() + 1.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["copied_base_bytes"] == 0
    assert stats["transformed_names"] == ["norm.weight"]
    assert model.norm.weight.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    assert torch.equal(source.view(torch.int16), source_bits)
