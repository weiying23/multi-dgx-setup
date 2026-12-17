# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Export PP-local frozen Megatron parameters as canonical HF storage views."""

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


def _check_frozen(name: str, parameter: torch.nn.Parameter) -> torch.Tensor:
    if not isinstance(parameter, torch.nn.Parameter) or parameter.requires_grad:
        raise ValueError(f"Shared base must be a frozen raw Parameter: {name}")
    tensor = parameter.detach()
    if type(tensor) is not torch.Tensor or not tensor.is_cuda:
        raise ValueError(f"Shared base must use plain dense CUDA storage: {name}")
    if tensor.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Shared base only supports unquantized BF16/FP32 parameters: {name}, dtype={tensor.dtype}")
    return tensor


def _check_view(name: str, source: torch.Tensor, view: torch.Tensor) -> tuple[str, torch.Tensor]:
    if view.untyped_storage().data_ptr() != source.untyped_storage().data_ptr():
        raise ValueError(f"Bridge local HF export allocated new storage for {name}")
    return name, view


def _local_fallback_views(task, source: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    from megatron.bridge.models.conversion.param_mapping import ChunkedMapping, ConcatenatedQKVMapping, QKVMapping

    from verl.workers.engine.megatron.utils.qkv_contiguous import (
        contiguous_qkv_enabled,
        split_contiguous_qkv,
    )

    if isinstance(task.mapping, ChunkedMapping) and isinstance(task.mapping.hf_param, str):
        if task.mapping.tp_size != 1:
            raise NotImplementedError(f"{task.global_param_name} requires a TP gather and cannot use local IPC views")
        config = task.mapping._get_config(task.megatron_module)
        shards = task.mapping.get_shard_idx(config, local_tp=True, device=source.device)
        cursor = 0
        for shard in shards:
            if shard.ndim != 1:
                raise NotImplementedError(f"{task.global_param_name} uses non-vector chunk indices")
            expected = torch.arange(cursor, cursor + len(shard), device=shard.device)
            if not torch.equal(shard, expected):
                raise NotImplementedError(f"{task.global_param_name} uses non-contiguous or reordered chunk indices")
            cursor += len(shard)
        if cursor != source.shape[0]:
            raise NotImplementedError(f"{task.global_param_name} chunks do not cover the complete local parameter")
        return [_check_view(task.mapping.hf_param, source, source)]

    if not isinstance(task.mapping, (QKVMapping, ConcatenatedQKVMapping)):
        raise NotImplementedError(
            f"{task.global_param_name} has no zero-copy local HF views; "
            "layout conversion, GDN regrouping, and zero-centered norm arithmetic cannot be hidden in IPC"
        )
    if not contiguous_qkv_enabled():
        raise NotImplementedError(f"{task.global_param_name} requires projection-contiguous QKV for zero-copy IPC")
    if isinstance(task.mapping, ConcatenatedQKVMapping):
        return [_check_view(task.mapping.hf_param, source, source)]
    config = task.mapping._get_config(task.megatron_module)
    views = split_contiguous_qkv(config, source)
    return [
        _check_view(task.mapping.hf_param[key], source, view)
        for key, view in zip(("q", "k", "v"), views, strict=True)
    ]


def _tied_last_stage_embedding_view(tasks, model) -> tuple[str, torch.Tensor] | None:
    """Export the last-stage tied output storage under Bridge's canonical HF name."""
    from megatron.bridge.models.conversion.utils import unwrap_model

    unwrapped = unwrap_model(model)
    models = unwrapped if isinstance(unwrapped, list) else [unwrapped]
    local_model = models[-1]
    local_model = getattr(local_model, "language_model", local_model)
    if any(task.global_param_name.endswith("output_layer.weight") for task in tasks):
        return None
    output_layer = getattr(local_model, "output_layer", None)
    source = _parameter(output_layer, "weight", required=False) if output_layer is not None else None
    if source is None:
        return None
    embedding_tasks = [
        task
        for task in tasks
        if task.param_weight is None and task.global_param_name.endswith("embedding.word_embeddings.weight")
    ]
    if len(embedding_tasks) != 1:
        raise ValueError("Tied last-stage output requires exactly one canonical embedding mapping")
    task = embedding_tasks[0]
    specs = task.local_hf_param_specs()
    if len(specs) != 1 or specs[0].split_count != 1 or task.mapping.tp_size != 1:
        raise NotImplementedError("Tied last-stage output requires a direct canonical HF view at TP1")
    return _check_view(specs[0].name, source, specs[0].select(source))


def collect_pp_base(bridge, model) -> list[tuple]:
    """Use Bridge PP ownership and mapping-declared physical views without copying."""
    tasks = bridge.get_conversion_tasks(model)
    weights: list[tuple] = []
    tied_embedding = _tied_last_stage_embedding_view(tasks, model)
    if tied_embedding is not None:
        weights.append(tied_embedding)
    for task in tasks:
        if task.param_weight is None:
            continue
        name = task.global_param_name
        source = _check_frozen(name, task.param_weight)
        physical_hook = getattr(task.mapping, "_local_conversion_params", None)
        physical_params = (
            physical_hook(
                source,
                global_param_name=name,
                megatron_module=task.megatron_module,
            )
            if callable(physical_hook)
            else None
        )
        if physical_params is not None:
            for param in physical_params:
                entry = _check_view(param.name, source, param.weight)
                weights.append(entry + (dict(param.transform),) if param.transform is not None else entry)
            continue
        specs = task.local_hf_param_specs()
        if not specs:
            weights.extend(_local_fallback_views(task, source))
            continue
        if source.dtype == torch.bfloat16:
            # Reuse Bridge's public validation for DTensor/FSDP/GTP, quantized
            # tensors, TP shards, and non-view GLU layouts.
            local_params = bridge.iter_local_hf_params([task])
            weights.extend(_check_view(item.name, source, item.weight) for item in local_params)
            continue
        # Bridge's BF16-only public iterator intentionally rejects FP32. Some
        # architectures keep scalar/state parameters such as A_log in FP32;
        # preserve their dtype only for an unsplit direct view.
        if len(specs) != 1 or specs[0].split_count != 1 or task.mapping.tp_size != 1:
            raise NotImplementedError(f"FP32 shared base parameter requires a direct local HF view at TP1: {name}")
        weights.append(_check_view(specs[0].name, source, specs[0].select(source)))

    names = [entry[0] for entry in weights]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate canonical HF base export names")
    if not weights:
        raise ValueError("Cannot export an empty PP-local Megatron base stage")
    return weights
