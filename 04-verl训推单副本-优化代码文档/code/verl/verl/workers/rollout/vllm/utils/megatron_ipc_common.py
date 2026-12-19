# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Model-independent tensor descriptors and zero-copy meta-parameter binding."""

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import torch

_IPC_PAYLOAD_VERSION = 1
_IPC_TRANSFORM_PAYLOAD_VERSION = 2
_ADD_FP32_CAPABILITY = "value_transform.add_fp32.v1"
_MOE_EXPERT_NAME_RE = re.compile(
    r"^.+\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
_MOE_RESOLVED_EXPERT_RE = re.compile(
    r"^(?P<prefix>.+\.mlp\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)


def _unpack_weight(entry: tuple) -> tuple[str, torch.Tensor, dict[str, Any] | None]:
    if len(entry) == 2:
        name, tensor = entry
        transform = None
    elif len(entry) == 3:
        name, tensor, transform = entry
    else:
        raise TypeError(f"IPC weight entries must have two or three fields, got {len(entry)}")
    if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Invalid IPC weight entry: {name!r}, {type(tensor).__name__}")
    _validate_transform(transform)
    return name, tensor, transform


def _validate_transform(transform: dict[str, Any] | None) -> None:
    if transform is None:
        return
    if not isinstance(transform, dict) or set(transform) != {"op", "value", "execution"}:
        raise ValueError(f"Invalid IPC weight transform: {transform!r}")
    if transform["op"] != "add_fp32" or transform["execution"] != "consumer_per_use":
        raise NotImplementedError(f"Unsupported IPC weight transform: {transform!r}")
    value = transform["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid add_fp32 value: {value!r}")


def _transform_capability(transform: dict[str, Any] | None) -> str | None:
    return _ADD_FP32_CAPABILITY if transform is not None else None


def build_ipc_payload(weights: list[tuple], reduce_handle: Callable[[torch.Tensor], Any]) -> dict[str, Any]:
    """Describe local storage views and explicitly version deferred value semantics."""
    descriptors = []
    storage_indices: dict[tuple[str, int | None, int], int] = {}
    representatives = []
    required_capabilities = set()
    for entry in weights:
        name, tensor, transform = _unpack_weight(entry)
        if tensor.requires_grad:
            raise ValueError(f"IPC source must be frozen: {name}")
        storage = tensor.untyped_storage()
        key = (tensor.device.type, tensor.device.index, storage.data_ptr())
        if key not in storage_indices:
            storage_indices[key] = len(representatives)
            representatives.append(tensor)
        storage_index = storage_indices[key]
        descriptor = {
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": tuple(tensor.shape),
            "stride": tuple(tensor.stride()),
            "storage_offset": tensor.storage_offset(),
            "storage_nbytes": storage.nbytes(),
            "storage_id": storage_index,
            "handle_index": storage_index,
        }
        if transform is not None:
            descriptor["transform"] = dict(transform)
            required_capabilities.add(_transform_capability(transform))
        descriptors.append(descriptor)
    version = _IPC_TRANSFORM_PAYLOAD_VERSION if required_capabilities else _IPC_PAYLOAD_VERSION
    payload = {
        "version": version,
        "handles": [reduce_handle(tensor) for tensor in representatives],
        "tensors": descriptors,
    }
    if required_capabilities:
        payload["required_capabilities"] = sorted(required_capabilities)
    return payload


def _restore_view(base: torch.Tensor, descriptor: dict[str, Any]) -> torch.Tensor:
    name = descriptor["name"]
    shape = tuple(descriptor["shape"])
    stride = tuple(descriptor["stride"])
    offset = descriptor["storage_offset"]
    if len(shape) != len(stride) or any(size < 0 for size in shape) or any(step < 0 for step in stride):
        raise ValueError(f"Invalid IPC tensor geometry for {name}: shape={shape}, stride={stride}")
    if not isinstance(offset, int) or offset < 0:
        raise ValueError(f"Invalid IPC storage offset for {name}: {offset}")
    if str(base.dtype) != descriptor["dtype"]:
        raise ValueError(f"IPC dtype mismatch for {name}: {base.dtype} != {descriptor['dtype']}")
    if base.untyped_storage().nbytes() != descriptor["storage_nbytes"]:
        raise ValueError(f"IPC storage size changed for {name}")

    if math.prod(shape) == 0:
        required_nbytes = offset * base.element_size()
    else:
        last_element = offset + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))
        required_nbytes = (last_element + 1) * base.element_size()
    if required_nbytes > base.untyped_storage().nbytes():
        raise ValueError(f"IPC view exceeds its storage for {name}")

    source = base.as_strided(shape, stride, storage_offset=offset)
    if (
        source.shape != torch.Size(shape)
        or source.stride() != stride
        or source.storage_offset() != offset
        or source.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    ):
        raise RuntimeError(f"Failed to restore the exact IPC view for {name}")
    return source


def restore_ipc_payload(
    payload: dict[str, Any] | list[dict[str, Any]],
    rebuild_handle: Callable[[Any, int], torch.Tensor],
    device_index: int,
) -> tuple[list[tuple[str, torch.Tensor]], list[torch.Tensor]]:
    """Reopen each storage once and restore all described views without copying."""
    if isinstance(payload, list):
        # Compatibility with the original direct-fused Qwen2 payload. New
        # producers always emit descriptors, including stride and offsets.
        weights = [(item["name"], rebuild_handle(item["handle"], device_index)) for item in payload]
        return weights, [tensor for _, tensor in weights]
    version = payload.get("version")
    if version not in {_IPC_PAYLOAD_VERSION, _IPC_TRANSFORM_PAYLOAD_VERSION}:
        raise ValueError(f"Unsupported Megatron IPC payload version: {version}")
    required_capabilities = set(payload.get("required_capabilities", ()))
    if required_capabilities - {_ADD_FP32_CAPABILITY}:
        raise NotImplementedError(f"Unsupported IPC capabilities: {sorted(required_capabilities)}")
    if version == _IPC_PAYLOAD_VERSION and required_capabilities:
        raise ValueError("IPC v1 payload cannot require transform capabilities")

    imported: dict[int, torch.Tensor] = {}
    retained = []
    weights = []
    storage_dtypes: dict[int, str] = {}
    for descriptor in payload["tensors"]:
        handle_index = descriptor["handle_index"]
        storage_id = descriptor["storage_id"]
        if handle_index != storage_id:
            raise ValueError("IPC storage_id and handle_index must identify the same deduplicated storage")
        transform = descriptor.get("transform")
        _validate_transform(transform)
        capability = _transform_capability(transform)
        if version == _IPC_PAYLOAD_VERSION and transform is not None:
            raise ValueError("IPC v1 payload cannot contain deferred value transforms")
        if capability is not None and capability not in required_capabilities:
            raise ValueError(f"IPC transform for {descriptor['name']} lacks required capability {capability}")
        if handle_index not in imported:
            imported[handle_index] = rebuild_handle(payload["handles"][handle_index], device_index)
            retained.append(imported[handle_index])
        base = imported[handle_index]
        previous_dtype = storage_dtypes.setdefault(storage_id, descriptor["dtype"])
        if previous_dtype != descriptor["dtype"]:
            raise ValueError(f"IPC storage {storage_id} has mixed dtypes")
        source = _restore_view(base, descriptor)
        weights.append((descriptor["name"], source, transform) if transform is not None else (descriptor["name"], source))
        retained.append(source)
    return weights, retained


def _map_packed(module: torch.nn.Module, name: str) -> tuple[str, int | None, int | None]:
    """Apply a module's declared packed order without invoking weight_loader."""
    matches = []
    for packed, components in getattr(module, "packed_modules_mapping", {}).items():
        for index, component in enumerate(components):
            if name.startswith(f"{component}."):
                start = 0
            else:
                start = name.find(f".{component}.")
                if start < 0:
                    continue
                start += 1
            mapped = f"{name[:start]}{packed}{name[start + len(component):]}"
            matches.append((len(component), mapped, index, len(components)))
    if not matches:
        return name, None, None
    longest = max(match[0] for match in matches)
    matches = [match for match in matches if match[0] == longest]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous packed weight mapping for {name}: {matches}")
    _, mapped, index, count = matches[0]
    if count == 1 and mapped == name:
        return name, None, None
    return mapped, index, index


def _check_mapper_passthrough(mapper, name: str, source: torch.Tensor) -> None:
    """Reject value transforms, while allowing unrelated transforms to pass through."""
    if not getattr(mapper, "weights_transforms", None):
        return
    probe = torch.empty_like(source, device="meta")
    try:
        transformed = list(mapper.apply([(name, probe)]))
    except Exception as exc:
        raise NotImplementedError(f"Cannot verify zero-copy weight mapping for {name}") from exc
    if len(transformed) != 1 or transformed[0][0] != name or transformed[0][1] is not probe:
        raise NotImplementedError(f"vLLM weight mapping for {name} transforms values and cannot bind IPC storage")


def _parameter_path_exists(module: torch.nn.Module, name: str) -> bool:
    parts = name.split(".")
    for part in parts[:-1]:
        module = dict(module.named_children()).get(part)
        if module is None:
            return False
    return parts[-1] in dict(module.named_parameters(recurse=False))


def _resolve_target(
    model: torch.nn.Module, name: str, source: torch.Tensor
) -> tuple[str | None, Any, int | None]:
    """Compose vLLM's nested mapper and packing declarations along the live tree."""
    module = model
    current = name
    prefix = ""
    shard_id = None
    order = None
    # vLLM loads routed-expert weights through RoutedExperts.weight_loader, not
    # through the model-wide gate_up_proj packed mapping. Applying an ancestor's
    # packed mapping to ``mlp.experts.<e>.gate_proj`` would incorrectly rewrite
    # it to ``...gate_up_proj``; keep the canonical expert path until the live
    # ``w13_weight`` / ``w2_weight`` target is resolved from the parameter table.
    is_moe_expert = _MOE_EXPERT_NAME_RE.match(name) is not None
    while True:
        mapper = getattr(module, "hf_to_vllm_mapper", None)
        mapped = current
        if mapper is not None:
            _check_mapper_passthrough(mapper, current, source)
            map_with_shard = getattr(mapper, "_map_name_with_shard", None)
            if map_with_shard is None:
                raise NotImplementedError("vLLM WeightsMapper does not expose shard metadata required for IPC binding")
            mapped, mapped_shard = map_with_shard(current)
            if mapped is None:
                return None, None, None
            if (
                order is not None
                and mapped != current
                and not _parameter_path_exists(module, mapped)
                and _parameter_path_exists(module, current)
            ):
                # A parent packing declaration may already have produced the
                # live name. vLLM's stacked mapper uses substring replacement,
                # so applying it again would turn e.g. qkvz into qkvzz. Match
                # native loading by retaining the structurally valid path.
                mapped = current
                mapped_shard = shard_id
            if mapped_shard is not None:
                shard_id = mapped_shard

        if not is_moe_expert:
            packed_name, packed_shard, packed_order = _map_packed(module, mapped)
            if packed_order is None:
                original_packed, original_shard, original_order = _map_packed(module, current)
                if original_packed == mapped:
                    packed_shard, packed_order = original_shard, original_order
            else:
                mapped = packed_name
            if shard_id is None:
                shard_id = packed_shard
            if packed_order is not None:
                order = packed_order
        current = mapped

        child_name, separator, remainder = current.partition(".")
        child = dict(module.named_children()).get(child_name) if separator else None
        if child is None:
            return f"{prefix}{current}", shard_id, order
        prefix = f"{prefix}{child_name}."
        module = child
        current = remainder


def _target_name(name: str, parameters: dict[str, torch.nn.Parameter]) -> str:
    if name in parameters:
        return name
    stem, separator, leaf = name.rpartition(".")
    wrapped = f"{stem}.base_layer.{leaf}"
    if separator and wrapped in parameters:
        return wrapped
    raise ValueError(f"No live vLLM parameter for Megatron base tensor {name}")


def _moe_expert_binding(
    resolved_name: str, parameters: dict[str, torch.nn.Parameter]
) -> tuple[str, int | None, int] | None:
    """Map a per-expert HF view onto vLLM's fused 3-D MoE parameter.

    The HF per-expert gate/up/down tensors are ordered into vLLM's
    ``w13_weight`` (gate rows then up rows per expert) and ``w2_weight``
    (down rows per expert) via the packed-view path.
    """
    match = _MOE_RESOLVED_EXPERT_RE.match(resolved_name)
    if match is None:
        return None
    prefix = match.group("prefix")
    expert = int(match.group("expert"))
    proj = match.group("proj")
    if proj == "down_proj":
        leaf = "w2_weight"
        order = expert
    else:
        leaf = "w13_weight"
        order = 2 * expert + (0 if proj == "gate_proj" else 1)

    candidates = []
    # Plain vLLM tree (MoERunner.experts.routed_experts.*), with optional
    # LoRA base-layer wrappers encountered by callers that bind after wrapping,
    # and the direct-RoutedExperts layout used by some older vLLM releases.
    for experts_prefix in (prefix, f"{prefix}.base_layer"):
        candidates.extend(
            [
                f"{experts_prefix}.routed_experts.{leaf}",
                f"{experts_prefix}.routed_experts.base_layer.{leaf}",
            ]
        )
        if not experts_prefix.endswith(".base_layer"):
            candidates.append(f"{experts_prefix}.{leaf}")
    matches = sorted({candidate for candidate in candidates if candidate in parameters})
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Ambiguous live vLLM MoE parameter for {resolved_name}: {matches}")
    return matches[0], None, order


def _storage_id(tensor: torch.Tensor) -> tuple[str, int | None, int]:
    return tensor.device.type, tensor.device.index, tensor.untyped_storage().data_ptr()


def _packed_view(
    target: torch.nn.Parameter, contributions: list[tuple[str, torch.Tensor, Any, int | None, dict[str, Any] | None]]
) -> torch.Tensor:
    names = [name for name, _, _, _, _ in contributions]
    if target.ndim == 0:
        raise ValueError(f"Scalar parameters cannot be packed: {names}")
    if any(transform is not None for _, _, _, _, transform in contributions):
        raise NotImplementedError(f"Deferred value transforms cannot bind packed parameters: {names}")
    if any(order is None for _, _, _, order, _ in contributions):
        raise ValueError(f"Missing vLLM packing order for {names}")
    ordered = sorted(contributions, key=lambda item: item[3])
    if [item[3] for item in ordered] != list(range(len(ordered))):
        raise ValueError(f"Non-contiguous or duplicate vLLM packing order for {names}")

    sources = [source for _, source, _, _, _ in ordered]
    storage_ids = {_storage_id(source) for source in sources}
    if len(storage_ids) != 1:
        raise ValueError(f"Packed IPC views do not share one storage: {names}")
    if any(source.dtype != target.dtype for source in sources):
        raise ValueError(f"Packed IPC dtype mismatch for {names}")
    if target.ndim == 3 and all(source.ndim == 2 for source in sources):
        # vLLM's fused BF16 MoE weights are contiguous 3-D tensors
        # [experts, 2*intermediate, hidden] (w13) and
        # [experts, hidden, intermediate] (w2). Megatron exports per-expert
        # 2-D HF views (gate/up/down) carved from the same contiguous backing
        # storage. Pack those flat row blocks in expert/shard order without
        # copying: every 2-D source must be a dense slice whose row stride
        # matches the trailing target strides and whose element offsets tile
        # the target exactly.
        if not target.is_contiguous():
            raise ValueError(f"Packed IPC 3-D MoE target is not contiguous: {target.shape}/{target.stride()}")
        source_shape = tuple(sources[0].shape)
        expected_stride = target.stride()[1:]
        if any(tuple(source.shape) != source_shape for source in sources):
            raise ValueError(f"Packed IPC MoE shard shape mismatch for {names}: target={target.shape}")
        if source_shape[-1] != target.shape[-1]:
            raise ValueError(f"Packed IPC MoE column mismatch for {names}: target={target.shape}")
        if any(tuple(source.stride()) != expected_stride for source in sources):
            raise ValueError(
                f"Packed IPC MoE stride mismatch for {names}: target_trailing_stride={expected_stride}"
            )
        if sum(source.numel() for source in sources) != target.numel():
            raise ValueError(f"Packed IPC MoE elements do not cover target {target.shape}: {names}")
        expected_offset = sources[0].storage_offset()
        for name, source, _, _, _ in ordered:
            if source.storage_offset() != expected_offset:
                raise ValueError(
                    f"Packed IPC MoE views have a gap, overlap, or reordering at {name}: "
                    f"offset={source.storage_offset()}, expected={expected_offset}"
                )
            expected_offset += source.numel()
        source = sources[0].as_strided(
            target.shape, target.stride(), storage_offset=sources[0].storage_offset()
        )
        if _storage_id(source) != _storage_id(sources[0]) or source.data_ptr() != sources[0].data_ptr():
            raise RuntimeError(f"Packed IPC MoE binding did not preserve storage identity for {names}")
        return source
    if any(source.ndim != target.ndim or source.shape[1:] != target.shape[1:] for source in sources):
        raise ValueError(f"Packed IPC shape mismatch for {names}: target={target.shape}")
    if any(source.stride() != target.stride() for source in sources):
        raise ValueError(f"Packed IPC stride mismatch for {names}: target={target.stride()}")
    if sum(source.shape[0] for source in sources) != target.shape[0]:
        raise ValueError(f"Packed IPC rows do not cover target {target.shape}: {names}")

    expected_offset = sources[0].storage_offset()
    for name, source, _, _, _ in ordered:
        if source.storage_offset() != expected_offset:
            raise ValueError(
                f"Packed IPC views have a gap, overlap, or reordering at {name}: "
                f"offset={source.storage_offset()}, expected={expected_offset}"
            )
        expected_offset += source.shape[0] * source.stride(0)
    source = sources[0].as_strided(target.shape, target.stride(), storage_offset=sources[0].storage_offset())
    if _storage_id(source) != _storage_id(sources[0]) or source.data_ptr() != sources[0].data_ptr():
        raise RuntimeError(f"Packed IPC binding did not preserve storage identity for {names}")
    return source


def _direct_view(target: torch.nn.Parameter, source: torch.Tensor, target_name: str) -> torch.Tensor:
    if target.dtype == source.dtype and target.shape == source.shape and target.stride() == source.stride():
        return source
    if (
        target.dtype == source.dtype
        and target.numel() == source.numel()
        and target.is_contiguous()
        and source.is_contiguous()
    ):
        # vLLM loaders use contiguous views for parameters such as conv1d's
        # singleton channel dimension. Preserve the source storage and offset.
        return source.as_strided(target.shape, target.stride(), storage_offset=source.storage_offset())
    raise ValueError(
        f"Base layout mismatch for {target_name}: "
        f"target={target.shape}/{target.dtype}/{target.stride()}, "
        f"source={source.shape}/{source.dtype}/{source.stride()}"
    )


def _prepare_transform(
    model: torch.nn.Module, target_name: str, transform: dict[str, Any]
) -> Callable[[], None]:
    module_name, separator, _ = target_name.rpartition(".")
    if not separator:
        raise ValueError(f"Unexpected top-level transformed parameter: {target_name}")
    target_module = model.get_submodule(module_name)
    prepare = getattr(target_module, "prepare_ipc_weight_transform", None)
    if not callable(prepare):
        raise NotImplementedError(f"vLLM module for {target_name} cannot consume {transform}")
    commit = prepare(dict(transform))
    if not callable(commit):
        raise TypeError(f"Transform preflight for {target_name} did not return a commit callback")
    return commit


def bind_meta_base(model: torch.nn.Module, weights: Iterable[tuple]) -> dict[str, Any]:
    """Resolve model-declared names and bind storage only after full preflight succeeds."""
    weights = list(weights)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    original_parameters = dict(parameters)
    groups: dict[str, list[tuple[str, torch.Tensor, Any, int | None, dict[str, Any] | None]]] = defaultdict(list)
    ignored_names = []
    for entry in weights:
        name, source, transform = _unpack_weight(entry)
        resolved_name, shard_id, order = _resolve_target(model, name, source)
        if resolved_name is None:
            if transform is not None:
                raise NotImplementedError(f"Ignored vLLM target cannot consume a value transform: {name}")
            ignored_names.append(name)
            continue
        moe_binding = _moe_expert_binding(resolved_name, parameters)
        if moe_binding is not None:
            if shard_id is not None or order is not None:
                raise ValueError(f"Conflicting packed metadata for MoE expert base tensor {name}")
            target_name, shard_id, order = moe_binding
        else:
            target_name = _target_name(resolved_name, parameters)
        groups[target_name].append((name, source, shard_id, order, transform))

    aliases: dict[int, list[str]] = defaultdict(list)
    for name, parameter in original_parameters.items():
        aliases[id(parameter)].append(name)
    plans = []
    planned_targets: set[int] = set()
    for target_name, contributions in groups.items():
        target = parameters[target_name]
        if id(target) in planned_targets:
            raise ValueError(f"Multiple incompatible bindings for tied vLLM parameter {target_name}")
        planned_targets.add(id(target))
        if not target.is_meta:
            raise ValueError(f"vLLM target was materialized before IPC binding: {target_name}")
        commit = None
        if len(contributions) == 1 and contributions[0][3] is None:
            original_name, source, _, _, transform = contributions[0]
            source = _direct_view(target, source, target_name)
            if transform is not None:
                commit = _prepare_transform(model, target_name, transform)
        else:
            original_name = target_name
            source = _packed_view(target, contributions)
        plans.append((target_name, target, source, original_name, commit))

    missing = [name for name, parameter in original_parameters.items() if id(parameter) not in planned_targets]
    if missing:
        vocabulary_sources = [
            entry[0] for entry in weights if "embed" in entry[0].lower() or "lm_head" in entry[0].lower()
        ]
        raise ValueError(
            f"Incomplete PP-local base binding; missing={missing}, "
            f"vocabulary_sources={vocabulary_sources}, ignored={ignored_names}"
        )

    retained = []
    bound_names = []
    transformed_names = []
    bound_bytes = 0
    for target_name, target, source, _, commit in plans:
        replacement = torch.nn.Parameter(source, requires_grad=target.requires_grad)
        replacement.__dict__.update(target.__dict__)
        for alias in aliases[id(target)]:
            module_name, separator, attribute = alias.rpartition(".")
            if not separator:
                raise ValueError(f"Unexpected top-level vLLM parameter: {alias}")
            model.get_submodule(module_name).register_parameter(attribute, replacement)
        if (
            replacement.data_ptr() != source.data_ptr()
            or replacement.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
            or replacement.storage_offset() != source.storage_offset()
            or replacement.stride() != source.stride()
        ):
            raise RuntimeError(f"IPC pointer verification failed for {target_name}")
        if commit is not None:
            source_version = source._version
            commit()
            if source._version != source_version or replacement.data_ptr() != source.data_ptr():
                raise RuntimeError(f"Transform commit modified shared storage for {target_name}")
            transformed_names.append(target_name)
        retained.append(source)
        bound_names.append(target_name)
        bound_bytes += source.numel() * source.element_size()

    return {
        "bound_tensors": len(bound_names),
        "bound_unique_parameters": len(plans),
        "bound_bytes": bound_bytes,
        "copied_base_bytes": copied_base_bytes(model, retained),
        "names": bound_names,
        "transformed_names": transformed_names,
        "ignored_names": ignored_names,
        "retained": retained,
    }


def copied_base_bytes(model: torch.nn.Module, retained: Iterable[torch.Tensor]) -> int:
    """Measure base parameter bytes whose storage is not one of the retained IPC storages.

    This is computed from live parameters and storage identities, not asserted as a
    constant. Any copy or replacement of a shared parameter makes it non-zero.
    """
    retained_ptrs = {tensor.untyped_storage().data_ptr() for tensor in retained}
    seen: set[int] = set()
    copied = 0
    for _, parameter in model.named_parameters(remove_duplicate=False):
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if parameter.untyped_storage().data_ptr() not in retained_ptrs:
            copied += parameter.numel() * parameter.element_size()
    return copied


def sampled_base_audit(model: torch.nn.Module, expected_names: Iterable[str], *, max_elements: int = 1024) -> dict[str, Any]:
    """Hash a deterministic stratified sample of base values and all base _version values."""
    expected = set(expected_names)
    content = hashlib.sha256()
    versions = hashlib.sha256()
    sampled_elements = 0
    params = 0
    seen_names: set[str] = set()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        audit_name = name.replace(".base_layer", "")
        if audit_name not in expected or audit_name in seen_names:
            continue
        seen_names.add(audit_name)
        params += 1
        flat = parameter.detach().reshape(-1)
        numel = flat.numel()
        if numel == 0:
            sample = flat.to("cpu", torch.float32)
        elif numel <= max_elements:
            sample = flat.to("cpu", torch.float32)
        else:
            # Generate indices in float64 on CPU and clamp: float32 linspace can round
            # the endpoint past numel - 1 for very large tensors and trigger a CUDA assert.
            idx = (
                torch.linspace(0, numel - 1, max_elements, dtype=torch.float64)
                .long()
                .clamp_(0, numel - 1)
                .to(flat.device)
            )
            sample = flat.index_select(0, idx).to("cpu", torch.float32)
        sampled_elements += sample.numel()
        content.update(audit_name.encode())
        content.update(str(tuple(parameter.shape)).encode())
        content.update(str(parameter.dtype).encode())
        content.update(sample.contiguous().numpy().tobytes())
        versions.update(f"{audit_name}:{int(parameter._version)}".encode())
    missing = expected - seen_names
    if missing:
        raise RuntimeError(f"Shared base content audit missing parameters: {sorted(missing)[:20]}")
    return {
        "params": params,
        "sampled_elements": sampled_elements,
        "content_sha256": content.hexdigest(),
        "version_sha256": versions.hexdigest(),
    }
