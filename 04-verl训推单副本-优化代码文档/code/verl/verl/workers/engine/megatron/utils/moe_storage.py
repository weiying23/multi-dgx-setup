# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Contiguous backing storage for Megatron grouped-expert parameters.

vLLM's BF16 fused MoE parameters are contiguous 3-D tensors (``w13_weight`` and
``w2_weight``). Megatron-Core's grouped GEMM stores one Parameter per local
expert (``linear_fc1.weight0..N`` / ``linear_fc2.weight0..N``). The IPC binder
packs exported per-expert HF views into the fused 3-D vLLM target without
copying, so all per-expert Parameters of one grouped linear must point into one
contiguous backing allocation in expert order.

This module is deliberately opt-in (``VERL_CONTIGUOUS_MOE_EXPERTS=1``) and is
invoked as a pre-wrap hook, before DDP wrapping and before HF weight loading.
Replacing ``Parameter.data`` with a view preserves Parameter identity and any
references already held by the model or Bridge conversion tasks. Because the
pre-load hook runs before HF weights are loaded, it drops the initial scattered
allocations and returns their cached CUDA blocks before allocating contiguous
backings, avoiding a temporary old+new memory double on 128 GB nodes.
"""

from __future__ import annotations

import logging
import os
import re

import torch

logger = logging.getLogger(__name__)

_PARAM_RE = re.compile(r"^(?P<kind>weight|bias)(?P<index>\d+)$")
_EXPERT_MODULE_SUFFIXES = (
    ".mlp.experts.linear_fc1",
    ".mlp.experts.linear_fc2",
)


def contiguous_moe_experts_enabled() -> bool:
    return os.getenv("VERL_CONTIGUOUS_MOE_EXPERTS", "0") == "1"


def _unwrap_base(module: torch.nn.Module) -> torch.nn.Module:
    seen = set()
    while id(module) not in seen:
        seen.add(id(module))
        base = getattr(module, "base_layer", None)
        if base is None:
            base = getattr(module, "to_wrap", None)
        if base is None:
            return module
        module = base
    return module


def _is_routed_expert_linear(name: str) -> bool:
    # ``shared_experts`` does not match because its name ends in
    # ``shared_experts.linear_fc*`` rather than ``.mlp.experts.linear_fc*``.
    return any(name.endswith(suffix) for suffix in _EXPERT_MODULE_SUFFIXES)


def _collect_module(module: torch.nn.Module, module_name: str) -> dict:
    """Validate one grouped-expert linear without mutating it."""
    base = _unwrap_base(module)
    params = dict(base.named_parameters(recurse=False))
    grouped: dict[str, dict[int, torch.nn.Parameter]] = {}
    for name, parameter in params.items():
        match = _PARAM_RE.match(name)
        if match is None:
            continue
        grouped.setdefault(match.group("kind"), {})[int(match.group("index"))] = parameter

    if "weight" not in grouped:
        return {"module": module_name, "base": base, "experts": 0, "skipped": True}

    weight_indices = sorted(grouped["weight"])
    if len(weight_indices) < 2:
        # A non-grouped module (or a single-expert grouped module) has no
        # per-expert packing benefit and does not need a backing allocation.
        return {
            "module": module_name,
            "base": base,
            "experts": len(weight_indices),
            "skipped": True,
        }

    if weight_indices != list(range(len(weight_indices))):
        raise ValueError(
            f"Non-contiguous grouped-expert weight indices at {module_name}: {weight_indices[:8]}..."
        )

    num_experts = len(weight_indices)
    kinds = []
    for kind, indexed in sorted(grouped.items()):
        indices = sorted(indexed)
        if indices != list(range(num_experts)):
            raise ValueError(
                f"{module_name}.{kind} expert indices {indices[:8]} do not match weight experts 0..{num_experts - 1}"
            )
        first = indexed[0]
        if first.is_meta:
            raise RuntimeError(f"Cannot consolidate meta grouped-expert parameter {module_name}.{kind}0")
        if any(indexed[i].shape != first.shape for i in range(num_experts)):
            raise ValueError(f"Grouped-expert {kind} shape mismatch at {module_name}")
        if any(indexed[i].dtype != first.dtype for i in range(num_experts)):
            raise ValueError(f"Grouped-expert {kind} dtype mismatch at {module_name}")
        if any(indexed[i].device != first.device for i in range(num_experts)):
            raise ValueError(f"Grouped-expert {kind} device mismatch at {module_name}")
        kinds.append(
            {
                "kind": kind,
                "shape": tuple(first.shape),
                "dtype": first.dtype,
                "device": first.device,
                "per_expert_numel": first.numel(),
                "parameters": [indexed[i] for i in range(num_experts)],
            }
        )
    return {
        "module": module_name,
        "base": base,
        "experts": num_experts,
        "skipped": False,
        "kinds": kinds,
    }


def _install_backing(task: dict, kind_info: dict, backing: torch.Tensor, preserve_values: bool) -> int:
    """Install contiguous backing views; optionally copy old values first."""
    kind = kind_info["kind"]
    parameters = kind_info["parameters"]
    num_experts = len(parameters)
    per_expert_numel = kind_info["per_expert_numel"]
    if preserve_values:
        # The pre-load hook opts out of this path. Copying on a 122B stage
        # touches old scattered per-expert allocations while allocating new
        # large contiguous backings, which does not fit in 128 GB unified memory.
        with torch.no_grad():
            for i, parameter in enumerate(parameters):
                backing[i].copy_(parameter.detach())
    for i, parameter in enumerate(parameters):
        view = backing[i]
        parameter.data = view
        if (
            parameter.data_ptr() != view.data_ptr()
            or parameter.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr()
            or parameter.storage_offset() != i * per_expert_numel
            or tuple(parameter.shape) != kind_info["shape"]
            or tuple(parameter.stride()) != tuple(view.stride())
        ):
            raise RuntimeError(f"Failed to install contiguous backing view for {task['module']}.{kind}{i}")
    setattr(task["base"], f"_ipc_contiguous_{kind}_backing", backing)
    return backing.numel() * backing.element_size()


@torch.no_grad()
def consolidate_moe_expert_storage(models, *, preserve_values: bool = True) -> list[dict]:
    """Place every grouped routed-expert linear of ``models`` into contiguous backing storage.

    Args:
        models: A list of Megatron model chunks (as passed to Bridge pre-wrap
            hooks) or a single module.
        preserve_values: Copy existing parameter values into the new backing
            before replacing parameters. The verl pre-wrap hook passes
            ``False`` because it runs before HF weights are loaded; discarding
            the empty/scattered initial allocations avoids doubling a 122B
            stage's ~83 GB parameter footprint on 128 GB unified-memory nodes.

    Returns:
        Per-module consolidation records for logging/validation.
    """
    chunks = models if isinstance(models, (list, tuple)) else [models]
    tasks: list[dict] = []
    seen: set[int] = set()
    for chunk in chunks:
        for module_name, module in chunk.named_modules():
            if not _is_routed_expert_linear(module_name):
                continue
            base = _unwrap_base(module)
            if id(base) in seen:
                continue
            seen.add(id(base))
            tasks.append(_collect_module(module, module_name))

    active = [task for task in tasks if not task["skipped"]]
    if not preserve_values and active:
        # Release all old scattered per-expert storages first, return cached
        # CUDA blocks to the driver, then allocate contiguous backings. This
        # keeps peak parameter memory near one copy of the stage (~83 GB)
        # instead of old + new (~166 GB).
        for task in active:
            for kind_info in task["kinds"]:
                for parameter in kind_info["parameters"]:
                    parameter.data = torch.empty(
                        0, dtype=kind_info["dtype"], device=kind_info["device"]
                    )
        import gc

        gc.collect()
        if any(kind_info["device"].type == "cuda" for task in active for kind_info in task["kinds"]):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    active_records = []
    for task in active:
        consolidated_bytes = 0
        for kind_info in task["kinds"]:
            num_experts = len(kind_info["parameters"])
            backing = torch.empty(
                (num_experts, *kind_info["shape"]),
                dtype=kind_info["dtype"],
                device=kind_info["device"],
            )
            consolidated_bytes += _install_backing(task, kind_info, backing, preserve_values)
        active_records.append(
            {
                "module": task["module"],
                "experts": task["experts"],
                "bytes": consolidated_bytes,
                "skipped": False,
            }
        )
    # Preserve the matched-module order, with skipped modules included.
    active_iter = iter(active_records)
    ordered_records = []
    for task in tasks:
        if task["skipped"]:
            ordered_records.append(
                {"module": task["module"], "experts": task["experts"], "bytes": 0, "skipped": True}
            )
        else:
            ordered_records.append(next(active_iter))

    consolidated = [record for record in ordered_records if not record.get("skipped")]
    total_bytes = sum(record["bytes"] for record in consolidated)
    total_modules = len(consolidated)
    total_experts = sum(record["experts"] for record in consolidated)
    message = (
        f"MOE_CONTIGUOUS_EXPERT_STORAGE modules={total_modules} "
        f"experts={total_experts} bytes={total_bytes}"
    )
    print(message, flush=True)
    logger.info(message)
    if contiguous_moe_experts_enabled() and total_modules == 0:
        raise RuntimeError(
            "VERL_CONTIGUOUS_MOE_EXPERTS=1 but no grouped routed-expert linear modules were found"
        )
    return ordered_records


def consolidate_moe_experts_hook(models):
    """Bridge pre-wrap hook wrapper that preserves the list return contract.

    Runs before HF weight loading in verl, so initial scattered allocations
    are dropped instead of copied into contiguous storage.
    """
    consolidate_moe_expert_storage(models, preserve_values=False)
    return models
