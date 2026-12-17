# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Opt-in per-step gradient/adapter/optimizer parity dump for A/B training checks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

_MAX_FULL_HASH_ELEMENTS = 8_000_000
_MAX_FULL_DELTA_ELEMENTS = 64_000_000


def parity_enabled() -> bool:
    return bool(os.getenv("VERL_TRAIN_PARITY_DUMP_DIR"))


def _iter_trainable_params(module: Any):
    modules = module if isinstance(module, (list, tuple)) else [module]
    for chunk_idx, chunk in enumerate(modules):
        for name, parameter in chunk.named_parameters():
            if parameter.requires_grad:
                yield f"chunk{chunk_idx}.{name}", parameter


def _sample_tensor(tensor: torch.Tensor, max_elements: int = 4096) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    if flat.numel() <= max_elements:
        return flat.to("cpu", torch.float32)
    idx = (
        torch.linspace(0, flat.numel() - 1, max_elements, dtype=torch.float64)
        .long()
        .clamp_(0, flat.numel() - 1)
        .to(flat.device)
    )
    return flat.index_select(0, idx).to("cpu", torch.float32)


def _tensor_hash_and_stats(named_tensors: list[tuple[str, torch.Tensor]]) -> dict[str, Any]:
    content = hashlib.sha256()
    total_numel = 0
    total_elements = 0
    sum_sq = 0.0
    sum_val = 0.0
    max_abs = 0.0
    full_hash = True
    for name, tensor in named_tensors:
        total_numel += tensor.numel()
        if tensor.numel() <= _MAX_FULL_HASH_ELEMENTS:
            sample = tensor.detach().reshape(-1).to("cpu", torch.float32)
        else:
            full_hash = False
            sample = _sample_tensor(tensor)
        if sample.numel() > 0:
            f = sample.to(torch.float32)
            total_elements += f.numel()
            sum_sq += float((f * f).sum().item())
            sum_val += float(f.sum().item())
            max_abs = max(max_abs, float(f.abs().max().item()))
            content.update(name.encode())
            content.update(str(tuple(tensor.shape)).encode())
            content.update(str(tensor.dtype).encode())
            content.update(sample.contiguous().numpy().tobytes())
    return {
        "sha256": content.hexdigest(),
        "numel": total_numel,
        "elements_hashed": total_elements,
        "full_hash": full_hash,
        "l2": sum_sq**0.5,
        "sum": sum_val,
        "max_abs": max_abs,
    }


def _snapshot_named_tensors(named_tensors: list[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    total = sum(t.numel() for _, t in named_tensors)
    if total > _MAX_FULL_DELTA_ELEMENTS:
        return {}
    return {name: t.detach().to("cpu", torch.float32).clone() for name, t in named_tensors}


def _delta_stats(
    before: dict[str, torch.Tensor], after_named: list[tuple[str, torch.Tensor]]
) -> dict[str, Any]:
    if not before:
        return {"available": False}
    sum_sq = 0.0
    max_abs = 0.0
    numel = 0
    for name, tensor in after_named:
        if name not in before:
            continue
        after = tensor.detach().to("cpu", torch.float32)
        diff = after - before[name]
        numel += diff.numel()
        sum_sq += float((diff * diff).sum().item())
        max_abs = max(max_abs, float(diff.abs().max().item()))
    return {"available": True, "l2": sum_sq**0.5, "max_abs": max_abs, "numel": numel}


def _collect_optimizer_state(optimizer: Any) -> dict[str, torch.Tensor]:
    """Collect torch optimizer state tensors with stable names (no object addresses)."""
    result: dict[str, torch.Tensor] = {}
    seen_tensors: set[int] = set()
    seen_opts: set[int] = set()

    def visit(obj: Any, prefix: str, depth: int = 0) -> None:
        if obj is None or depth > 5 or id(obj) in seen_opts:
            return
        seen_opts.add(id(obj))
        param_groups = getattr(obj, "param_groups", None)
        state = getattr(obj, "state", None)
        if isinstance(param_groups, (list, tuple)) and isinstance(state, dict):
            for gi, group in enumerate(param_groups):
                params = group.get("params", []) if isinstance(group, dict) else []
                for pi, param in enumerate(params):
                    entry = state.get(param)
                    if not isinstance(entry, dict):
                        continue
                    for key in sorted(entry):
                        value = entry[key]
                        if isinstance(value, torch.Tensor) and id(value) not in seen_tensors:
                            seen_tensors.add(id(value))
                            result[f"{prefix}g{gi}.p{pi}.{key}"] = value
        for attr in ("optimizer", "sub_optimizers"):
            try:
                child = getattr(obj, attr)
            except Exception:
                continue
            if child is obj:
                continue
            if isinstance(child, (list, tuple)):
                for idx, item in enumerate(child):
                    visit(item, f"{prefix}{attr}{idx}.", depth + 1)
            else:
                visit(child, f"{prefix}{attr}.", depth + 1)

    visit(optimizer, "")
    return result


def _ordered_state_items(state: dict[str, torch.Tensor]) -> list[tuple[str, torch.Tensor]]:
    return [(key, state[key]) for key in sorted(state)]


def begin_parity_step(optimizer: Any, module: Any) -> dict[str, Any]:
    trainable = list(_iter_trainable_params(module))
    grads: list[tuple[str, torch.Tensor]] = []
    for name, parameter in trainable:
        grad = getattr(parameter, "main_grad", None)
        if grad is None:
            grad = parameter.grad
        if isinstance(grad, torch.Tensor):
            grads.append((name, grad))
    adapter_tensors = [(name, parameter) for name, parameter in trainable]
    opt_state = _collect_optimizer_state(optimizer)
    return {
        "grads": _tensor_hash_and_stats(grads),
        "grad_tensors": len(grads),
        "adapter_before": _snapshot_named_tensors(adapter_tensors),
        "adapter_before_stats": _tensor_hash_and_stats(adapter_tensors),
        "optimizer_state_before": _snapshot_named_tensors(_ordered_state_items(opt_state)),
        "optimizer_state_before_stats": _tensor_hash_and_stats(_ordered_state_items(opt_state)),
        "optimizer_state_tensors": len(opt_state),
    }


def finish_parity_step(
    before: dict[str, Any],
    optimizer: Any,
    module: Any,
    *,
    step: int,
    update_successful: Any,
    grad_norm_returned: Any,
) -> None:
    trainable = [(name, parameter) for name, parameter in _iter_trainable_params(module)]
    opt_state = _collect_optimizer_state(optimizer)
    adapter_after = _tensor_hash_and_stats(trainable)
    opt_after = _tensor_hash_and_stats(_ordered_state_items(opt_state))
    if not before["optimizer_state_before"] and before["optimizer_state_tensors"] == 0:
        # First step: optimizer state is lazily initialized by optimizer.step().
        # Record the delta from an empty state explicitly instead of marking it unavailable.
        optimizer_delta = {
            "available": True,
            "initial_state": True,
            "l2": opt_after["l2"],
            "max_abs": opt_after["max_abs"],
            "numel": opt_after["numel"],
        }
    else:
        optimizer_delta = _delta_stats(before["optimizer_state_before"], _ordered_state_items(opt_state))
    record = {
        "step": step,
        "rank": torch.distributed.get_rank() if torch.distributed.is_initialized() else int(os.getenv("RANK", "0")),
        "update_successful": bool(update_successful) if update_successful is not None else None,
        "grad_norm_returned": float(grad_norm_returned) if grad_norm_returned is not None else None,
        "grad_tensors": before["grad_tensors"],
        "grad": before["grads"],
        "adapter_before": before["adapter_before_stats"],
        "adapter_after": adapter_after,
        "adapter_delta": _delta_stats(before["adapter_before"], trainable),
        "optimizer_state_tensors": before["optimizer_state_tensors"],
        "optimizer_state_after_tensors": len(opt_state),
        "optimizer_state_before": before["optimizer_state_before_stats"],
        "optimizer_state_after": opt_after,
        "optimizer_state_delta": optimizer_delta,
    }
    out_dir = Path(os.environ["VERL_TRAIN_PARITY_DUMP_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rank{record['rank']}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
