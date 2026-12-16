# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""vLLM meta loader that binds Megatron-owned Qwen2 base storage before profiling."""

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

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _target_name(name: str, parameters: dict[str, torch.nn.Parameter]) -> str:
    if name in parameters:
        return name
    stem, separator, leaf = name.rpartition(".")
    wrapped = f"{stem}.base_layer.{leaf}"
    if separator and wrapped in parameters:
        return wrapped
    raise ValueError(f"No live vLLM parameter for Megatron base tensor {name}")


def bind_meta_qwen2_base(model: torch.nn.Module, payload) -> dict:
    parameters = dict(model.named_parameters(remove_duplicate=False))
    covered: set[int] = set()
    retained = []
    bound_names = []
    bound_bytes = 0
    for item in payload:
        name = item["name"]
        target_name = _target_name(name, parameters)
        target = parameters[target_name]
        source = rebuild_ipc(item["handle"], torch.cuda.current_device())
        if not target.is_meta:
            raise ValueError(f"vLLM target was materialized before IPC binding: {target_name}")
        if target.shape != source.shape or target.dtype != source.dtype or target.stride() != source.stride():
            raise ValueError(
                f"Base layout mismatch for {target_name}: target={target.shape}/{target.dtype}/{target.stride()}, "
                f"source={source.shape}/{source.dtype}/{source.stride()}"
            )
        # Recent PyTorch rejects Parameter.set_data across meta/CUDA tensor
        # types. Replace the module attribute instead; Parameter(source) aliases
        # the imported storage and does not allocate or copy base data.
        replacement = torch.nn.Parameter(source, requires_grad=target.requires_grad)
        replacement.__dict__.update(target.__dict__)
        aliases = [name for name, parameter in parameters.items() if parameter is target]
        for alias in aliases:
            module_name, separator, attribute = alias.rpartition(".")
            if not separator:
                raise ValueError(f"Unexpected top-level vLLM parameter: {alias}")
            model.get_submodule(module_name).register_parameter(attribute, replacement)
            parameters[alias] = replacement
        if (
            replacement.data_ptr() != source.data_ptr()
            or replacement.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
        ):
            raise RuntimeError(f"IPC pointer verification failed for {target_name}")
        parameter_id = id(replacement)
        if parameter_id not in covered:
            covered.add(parameter_id)
            bound_bytes += source.numel() * source.element_size()
        retained.append(source)
        bound_names.append(target_name)

    missing = [name for name, parameter in parameters.items() if id(parameter) not in covered]
    if missing:
        raise ValueError(f"Incomplete PP-local base binding; missing={missing}")
    # The imported tensors must remain reachable for the lifetime of the model.
    model._megatron_base_ipc_refs = retained
    return {
        "bound_tensors": len(bound_names),
        "bound_unique_parameters": len(covered),
        "bound_bytes": bound_bytes,
        "copied_base_bytes": 0,
        "names": bound_names,
    }


def _materialize_qwen2_runtime_buffers(model: torch.nn.Module, device: torch.device) -> None:
    for module in model.modules():
        cache = getattr(module, "cos_sin_cache", None)
        if isinstance(cache, torch.Tensor) and cache.is_meta:
            with torch.device(device):
                module.cos_sin_cache = module._compute_cos_sin_cache()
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
        if model_config.quantization is not None:
            raise NotImplementedError("The initial Megatron IPC loader supports BF16 only")
        target_device = torch.device(vllm_config.device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with torch.device("meta"):
                model = self.create_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
        if type(model).__name__ != "Qwen2ForCausalLM":
            raise NotImplementedError(f"Megatron IPC loader requires Qwen2ForCausalLM, got {type(model).__name__}")
        meta_parameters = sum(1 for _ in model.named_parameters(remove_duplicate=False))
        if any(not parameter.is_meta for _, parameter in model.named_parameters(remove_duplicate=False)):
            raise RuntimeError("A vLLM parameter escaped meta initialization")

        pp_rank = get_pp_group().rank
        job_id = os.environ["VERL_RAY_JOB_ID"]
        endpoint = base_ipc_endpoint(job_id, pp_rank)
        payload = request_base_ipc(endpoint, pp_rank)
        stats = bind_meta_qwen2_base(model, payload)
        stats["pp_rank"] = pp_rank
        stats["meta_parameters_before_bind"] = meta_parameters
        _materialize_qwen2_runtime_buffers(model, target_device)

        before = {
            name: (parameter.data_ptr(), parameter.stride(), parameter.untyped_storage().data_ptr())
            for name, parameter in model.named_parameters(remove_duplicate=False)
        }
        process_weights_after_loading(model, model_config, target_device)
        for name, parameter in model.named_parameters(remove_duplicate=False):
            after = (parameter.data_ptr(), parameter.stride(), parameter.untyped_storage().data_ptr())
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
            )
            for name, parameter in model.named_parameters(remove_duplicate=False)
        }
        logger.info("MEGATRON_META_BASE_BOUND %s", stats)
        return model.eval()


@register_model_loader("megatron_ipc")
class _RegisteredMegatronIPCModelLoader(MegatronIPCModelLoader):
    pass
