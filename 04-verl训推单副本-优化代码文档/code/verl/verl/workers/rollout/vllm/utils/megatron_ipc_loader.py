# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""vLLM meta loader that binds Megatron-owned base storage before profiling."""

import logging
import os

import torch
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.utils.torch_utils import set_default_torch_dtype

from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import rebuild_ipc
from verl.workers.rollout.vllm.utils.direct_base_ipc import base_ipc_endpoint, request_base_ipc
from verl.workers.rollout.vllm.utils.megatron_ipc_common import (
    bind_meta_base,
    copied_base_bytes,
    restore_ipc_payload,
    sampled_base_audit,
)
from verl.workers.rollout.vllm.utils.zero_centered_norm import patch_zero_centered_rms_norm_gated

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _skip_nonfirst_pp_towers(model: torch.nn.Module, *, is_first_rank: bool) -> list[str]:
    """Use vLLM's tower metadata to avoid unattached PP-remote base weights."""
    if is_first_rank:
        return []
    from vllm.model_executor.models.utils import StageMissingLayer

    skipped = []
    for name in getattr(model, "_tower_model_names", ()):
        tower = model.get_submodule(name)
        if not isinstance(tower, StageMissingLayer):
            model.set_submodule(name, StageMissingLayer("non_first_pp_tower", tower))
        skipped.append(name)
    return skipped


def _skip_nonfirst_pp_input_embeddings(model: torch.nn.Module, *, is_first_rank: bool) -> list[str]:
    """Drop unused input tables; output heads remain live on the last PP rank."""
    if is_first_rank:
        return []
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.utils import PPMissingLayer

    skipped = []
    output_head_parameters = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, ParallelLMHead) and isinstance(module.weight, torch.nn.Parameter)
    }
    for name, module in list(model.named_modules()):
        if (
            name
            and isinstance(module, VocabParallelEmbedding)
            and not isinstance(module, ParallelLMHead)
            and id(module.weight) not in output_head_parameters
        ):
            model.set_submodule(name, PPMissingLayer())
            skipped.append(name)
    return skipped


def _materialize_runtime_buffers(model: torch.nn.Module, device: torch.device, model_config) -> None:
    from vllm.model_executor.layers.fusion import mm_input_norm

    for name, module in list(model.named_modules()):
        if not isinstance(module, mm_input_norm.FusedMMInputNorm):
            continue
        buffers = [module.weight, module.bias]
        if not any(buffer.is_meta for buffer in buffers):
            continue
        if not all(buffer.is_meta for buffer in buffers):
            raise RuntimeError(f"Partially materialized input norm at {name}")
        with torch.device(device):
            replacement = mm_input_norm.build_mm_input_norm(model_config)
        if not isinstance(replacement, mm_input_norm.FusedMMInputNorm):
            raise RuntimeError(f"Input norm reconstruction changed type at {name}")
        model.set_submodule(name, replacement)

    for module in model.modules():
        cache = getattr(module, "cos_sin_cache", None)
        if isinstance(cache, torch.Tensor) and cache.is_meta:
            with torch.device(device):
                materialized = module._compute_cos_sin_cache()
            # RotaryEmbedding computes in FP32, then casts to its configured
            # cache dtype unless the FlashInfer path explicitly keeps FP32.
            module.cos_sin_cache = materialized.to(dtype=cache.dtype)
    scale_names = ("_k_scale", "_v_scale", "_q_scale", "_prob_scale")
    for module in model.modules():
        scales = [getattr(module, name, None) for name in scale_names]
        if all(isinstance(scale, torch.Tensor) and scale.is_meta for scale in scales):
            for name in scale_names:
                setattr(module, name, torch.ones((), dtype=torch.float32, device=device))
            set_default_quant_scales(module)
    remaining = [(name, tuple(buffer.shape)) for name, buffer in model.named_buffers() if buffer.is_meta]
    if remaining:
        raise NotImplementedError(f"Unhandled meta runtime buffers: {remaining}")


class MegatronIPCModelLoader(BaseModelLoader):
    def download_model(self, model_config) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config) -> None:
        raise RuntimeError("Megatron IPC base tensors are bound only during meta model construction")

    def load_model(self, vllm_config, model_config, prefix: str = "") -> torch.nn.Module:
        if model_config.quantization is not None or model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Megatron IPC requires an unquantized BF16 vLLM model")
        # CustomOp caches its dispatch bound method in __init__, so patch before
        # creating any norm or GDN module on the meta device.
        patch_zero_centered_rms_norm_gated()
        target_device = torch.device(vllm_config.device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with torch.device("meta"):
                model = self.create_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        pp_rank = get_pp_group().rank
        skipped_towers = _skip_nonfirst_pp_towers(model, is_first_rank=pp_rank == 0)
        skipped_embeddings = _skip_nonfirst_pp_input_embeddings(model, is_first_rank=pp_rank == 0)
        named_parameters = list(model.named_parameters(remove_duplicate=False))
        meta_parameters = len(named_parameters)
        escaped = [
            (name, str(parameter.device), tuple(parameter.shape))
            for name, parameter in named_parameters
            if not parameter.is_meta
        ]
        if escaped:
            raise RuntimeError(f"vLLM parameters escaped meta initialization: count={len(escaped)}, first={escaped[:20]}")

        job_id = os.environ["VERL_RAY_JOB_ID"]
        endpoint = base_ipc_endpoint(job_id, pp_rank)
        payload = request_base_ipc(endpoint, pp_rank)
        weights, ipc_refs = restore_ipc_payload(payload, rebuild_ipc, torch.cuda.current_device())
        stats = bind_meta_base(model, weights)
        # Keep both reopened storage owners and all packed component views alive.
        model._megatron_base_ipc_refs = ipc_refs + stats.pop("retained")
        stats["pp_rank"] = pp_rank
        stats["meta_parameters_before_bind"] = meta_parameters
        stats["skipped_nonfirst_pp_towers"] = skipped_towers
        stats["skipped_nonfirst_pp_input_embeddings"] = skipped_embeddings
        _materialize_runtime_buffers(model, target_device, model_config)

        before = {
            name: (
                parameter.data_ptr(),
                parameter.untyped_storage().data_ptr(),
                tuple(parameter.shape),
                parameter.stride(),
                parameter.storage_offset(),
                parameter._version,
            )
            for name, parameter in model.named_parameters(remove_duplicate=False)
        }
        process_weights_after_loading(model, model_config, target_device)
        for name, parameter in model.named_parameters(remove_duplicate=False):
            after = (
                parameter.data_ptr(),
                parameter.untyped_storage().data_ptr(),
                tuple(parameter.shape),
                parameter.stride(),
                parameter.storage_offset(),
                parameter._version,
            )
            if after != before[name]:
                raise RuntimeError(f"Post-load processing replaced shared base storage: {name}")
        if any(parameter.is_meta for _, parameter in model.named_parameters(remove_duplicate=False)):
            raise RuntimeError("Meta parameters remain after Megatron IPC binding")
        nonfinite = [
            name
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if not torch.isfinite(parameter).all().item()
        ]
        if nonfinite:
            raise RuntimeError(f"Non-finite shared base parameters after IPC binding: {nonfinite}")
        model._megatron_base_ipc_audit = {
            name: (
                parameter.data_ptr(),
                parameter.untyped_storage().data_ptr(),
                tuple(parameter.shape),
                parameter.stride(),
                parameter.storage_offset(),
                parameter._version,
            )
            for name, parameter in model.named_parameters(remove_duplicate=False)
        }
        copied = copied_base_bytes(model, model._megatron_base_ipc_refs)
        stats["copied_base_bytes"] = copied
        if copied != 0:
            raise RuntimeError(f"Shared base binding copied {copied} bytes instead of retaining IPC storage")
        audit_names = {name.replace(".base_layer", "") for name in model._megatron_base_ipc_audit}
        if os.getenv("VERL_BASE_CONTENT_AUDIT") == "1":
            content_audit = sampled_base_audit(model, audit_names)
            model._megatron_base_ipc_content_audit = content_audit
            logger.info(
                "MEGATRON_BASE_CONTENT_AUDIT stage=after_bind params=%d sampled_elements=%d content_sha256=%s version_sha256=%s",
                content_audit["params"],
                content_audit["sampled_elements"],
                content_audit["content_sha256"],
                content_audit["version_sha256"],
            )
        logger.info("MEGATRON_META_BASE_BOUND %s", stats)
        return model.eval()


@register_model_loader("megatron_ipc")
class _RegisteredMegatronIPCModelLoader(MegatronIPCModelLoader):
    pass
