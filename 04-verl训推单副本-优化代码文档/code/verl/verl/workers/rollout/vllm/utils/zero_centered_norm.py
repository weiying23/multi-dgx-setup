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

"""Consumer-side raw zero-centered weight support for vLLM RMSNormGated."""

from collections.abc import Callable

_TRANSFORM_ATTR = "ipc_weight_transform"
_ORIGINALS_ATTR = "_verl_zero_centered_rms_norm_originals"
_GDN_ORIGINALS_ATTR = "_verl_zero_centered_gdn_originals"
_TRANSFORM_KEYS = {"op", "value", "execution"}


def _validate_transform(transform: dict) -> None:
    if not isinstance(transform, dict):
        raise TypeError("IPC weight transform must be a dict")
    if set(transform) != _TRANSFORM_KEYS:
        raise ValueError(f"Unsupported IPC weight transform: {transform!r}")
    if transform["op"] != "add_fp32" or transform["execution"] != "consumer_per_use":
        raise ValueError(f"Unsupported IPC weight transform: {transform!r}")
    value = transform["value"]
    if type(value) not in (int, float) or value != 1.0:
        raise ValueError(f"Unsupported IPC weight transform: {transform!r}")


def _prepare_ipc_weight_transform(self, transform: dict) -> Callable[[], None]:
    """Validate a transform and return an idempotent, weight-preserving commit."""
    _validate_transform(transform)

    from torch.nn import Parameter

    if not isinstance(getattr(self, "weight", None), Parameter):
        raise TypeError("RMSNormGated IPC weight transforms require a weight Parameter")

    def commit() -> None:
        setattr(self, _TRANSFORM_ATTR, transform)

    return commit


def _has_transform(module) -> bool:
    return getattr(module, _TRANSFORM_ATTR, None) is not None


def _init_meta_safe(self, *args, **kwargs):
    # vLLM's GDN constructor passes device=cuda explicitly, which otherwise
    # escapes the loader's meta-device context and allocates a second weight.
    import torch

    if torch.get_default_device().type == "meta" and kwargs.get("device") is not None:
        kwargs["device"] = torch.device("meta")
    originals = getattr(type(self), _ORIGINALS_ATTR)
    originals["__init__"](self, *args, **kwargs)


def _forward_native(self, x, z=None):
    originals = getattr(type(self), _ORIGINALS_ATTR)
    if not _has_transform(self):
        return originals["forward_native"](self, x, z)

    # The addition must happen after conversion: adding in BF16 can round a
    # small raw value (for example 2**-8) away before the multiplication.
    weight = self.weight.float() + 1.0
    return originals["forward_static"](
        x,
        z,
        weight,
        self.eps,
        x.dtype,
        group_size=self.group_size,
        norm_before_gate=self.norm_before_gate,
        activation=self.activation,
    )


def _forward_cuda(self, x, z=None):
    if _has_transform(self):
        return _forward_native(self, x, z)
    originals = getattr(type(self), _ORIGINALS_ATTR)
    return originals["forward_cuda"](self, x, z)


def _forward_xpu(self, x, z=None):
    if _has_transform(self):
        return _forward_native(self, x, z)
    originals = getattr(type(self), _ORIGINALS_ATTR)
    return originals["forward_xpu"](self, x, z)


def _forward_gdn_cuda(self, *args, **kwargs):
    # The fused CUDA decode path reads norm.weight directly and cannot apply
    # the deferred FP32 offset. Permanently select the regular core + norm path
    # before the first forward/capture; unrelated models keep the original path.
    if _has_transform(getattr(self, "norm", None)):
        self.enable_fused_gdn_decode = False
        if getattr(self, "gdn_decode_kernel", None) == "cuda":
            self.gdn_decode_kernel = "triton"
    originals = getattr(type(self), _GDN_ORIGINALS_ATTR)
    return originals["forward_cuda"](self, *args, **kwargs)


def _patch_qwen_gdn_fused_norm() -> None:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    if hasattr(QwenGatedDeltaNetAttention, _GDN_ORIGINALS_ATTR):
        return
    originals = {"forward_cuda": QwenGatedDeltaNetAttention.forward_cuda}
    QwenGatedDeltaNetAttention.forward_cuda = _forward_gdn_cuda
    setattr(QwenGatedDeltaNetAttention, _GDN_ORIGINALS_ATTR, originals)


def patch_zero_centered_rms_norm_gated() -> None:
    """Patch raw norm consumers and unsafe fused paths before model creation."""
    from vllm.model_executor.layers.layernorm import RMSNormGated

    _patch_qwen_gdn_fused_norm()
    if hasattr(RMSNormGated, _ORIGINALS_ATTR):
        return

    originals = {
        "__init__": RMSNormGated.__init__,
        "forward_native": RMSNormGated.forward_native,
        "forward_cuda": RMSNormGated.forward_cuda,
        "forward_xpu": RMSNormGated.forward_xpu,
        "forward_static": RMSNormGated.forward_static,
    }
    RMSNormGated.__init__ = _init_meta_safe
    RMSNormGated.forward_native = _forward_native
    RMSNormGated.forward_cuda = _forward_cuda
    RMSNormGated.forward_xpu = _forward_xpu
    RMSNormGated.prepare_ipc_weight_transform = _prepare_ipc_weight_transform
    setattr(RMSNormGated, _ORIGINALS_ATTR, originals)
