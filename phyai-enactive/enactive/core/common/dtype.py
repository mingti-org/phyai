from __future__ import annotations

from typing import Any

import torch

from enactive.core.common import precision_names as _precision


def resolve_torch_dtype(name: str | torch.dtype) -> torch.dtype:
    """Resolve a torch dtype name strictly, raising ValueError on unknown names."""
    if isinstance(name, torch.dtype):
        return name
    normalized = str(name).removeprefix("torch.").strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name!r}")
    return mapping[normalized]


def coerce_torch_dtype(value, *, default: torch.dtype) -> torch.dtype:
    """Resolve a serialized dtype name while preserving an explicit fallback."""

    if isinstance(value, torch.dtype):
        return value
    if value is None or str(value).strip().lower() == "auto":
        return default
    normalized = str(value).removeprefix("torch.").strip().lower()
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(normalized, default)


_PARAMETER_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

_FSDP_WRAPPED_MODULE_COMPONENT = "_fsdp_wrapped_module"


def resolve_parameter_dtype(value: Any, *, field: str = "runtime.parameter_precision") -> torch.dtype:
    precision = _precision.normalize_parameter_dtype(value, field=field)
    if precision is None:
        raise ValueError(f"{field} must be set")
    return _PARAMETER_DTYPES[precision]


def canonical_parameter_name(name: str) -> str:
    """Match wrapped parameter names to canonical checkpoint FQNs."""

    components = str(name).split(".")
    if components and components[0] == "module":
        components = components[1:]
    return ".".join(component for component in components if component != _FSDP_WRAPPED_MODULE_COMPONENT)


def parameter_dtype_for_name(
    name: str,
    *,
    parameter_precision: str,
    parameter_precision_overrides: dict[str, str] | None,
) -> torch.dtype:
    precision = _precision_override_for_name(name, parameter_precision_overrides)
    if precision is None:
        precision = parameter_precision
    target_dtype = _PARAMETER_DTYPES.get(str(precision).strip().lower())
    if target_dtype is None:
        raise ValueError(f"Unsupported parameter precision: {precision!r}")
    return target_dtype


def _precision_override_for_name(name: str, overrides: dict[str, str] | None) -> str | None:
    """Resolve exact tensor, then enclosing module paths, on component boundaries."""
    path = canonical_parameter_name(name)
    while path:
        if path in (overrides or {}):
            return overrides[path]
        path = path.rpartition(".")[0]
    return None


def validate_parameter_precision_overrides(model: Any, value: Any) -> dict[str, str]:
    """Reject unknown paths and exact non-floating tensors before changing storage."""
    overrides = _precision.normalize_parameter_precision_overrides(value)
    if not overrides:
        # Uniform exports only need named_parameters; retain that interface
        # for distributed wrappers that do not expose the full module tree.
        return overrides
    modules = {canonical_parameter_name(name) for name, _ in model.named_modules(remove_duplicate=False)}
    tensors = {
        canonical_parameter_name(name): tensor
        for name, tensor in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        )
    }
    for path in overrides:
        if path in tensors:
            if not tensors[path].is_floating_point():
                raise ValueError(f"parameter_precision_overrides names non-floating tensor {path!r}")
        elif path not in modules:
            raise ValueError(f"parameter_precision_overrides names missing model module or tensor {path!r}")
    return overrides


def _cast_model_storage(model: Any, overrides: dict[str, str], base_precision: str | None) -> None:
    # Plan every alias before mutation. Each tensor goes directly to its final
    # dtype, so a parent BF16 override cannot round a nested FP32 exception.
    tensor_dtypes: dict[int, torch.dtype] = {}
    for name, tensor in (
        *model.named_parameters(remove_duplicate=False),
        *model.named_buffers(remove_duplicate=False),
    ):
        if not tensor.is_floating_point():
            continue
        precision = _precision_override_for_name(name, overrides) or base_precision
        dtype = _PARAMETER_DTYPES[precision] if precision is not None else tensor.dtype
        previous = tensor_dtypes.setdefault(id(tensor), dtype)
        if previous != dtype:
            raise ValueError(f"Tied tensor {name!r} has conflicting parameter precision overrides")
        if isinstance(tensor, torch.nn.Parameter) and tensor.grad is not None:
            tensor_dtypes[id(tensor.grad)] = dtype

    converted: dict[int, torch.Tensor] = {}

    def cast(tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_floating_point():
            return tensor
        if id(tensor) not in converted:
            converted[id(tensor)] = tensor.to(dtype=tensor_dtypes[id(tensor)])
            result = converted[id(tensor)]
            converted[id(result)] = result
        return converted[id(tensor)]

    model._apply(cast)


def apply_parameter_precision_overrides(model: Any, value: Any) -> dict[str, str]:
    overrides = validate_parameter_precision_overrides(model, value)
    _cast_model_storage(model, overrides, base_precision=None)
    return overrides


def configure_parameter_storage_dtypes(
    config: Any,
    parameter_dtype: torch.dtype,
    parameter_precision_overrides: Any = None,
) -> None:
    """Keep the shared model/stream construction dtype contract authoritative.

    Transformers restores tensors in the dtype of each constructed parameter,
    so nested stream dtypes must agree with a requested load dtype as well.
    Compute precision is deliberately independent of these storage fields.
    """
    if config is None:
        return
    overrides = _precision.normalize_parameter_precision_overrides(parameter_precision_overrides)
    config.dtype = parameter_dtype
    vlm_config = getattr(config, "vlm_config", None)
    if isinstance(vlm_config, dict) and vlm_config:
        dtype = _PARAMETER_DTYPES.get(overrides.get("understander"), parameter_dtype)
        vlm_config["dtype"] = str(dtype).removeprefix("torch.")
    dit_config = getattr(config, "dit_config", None)
    if isinstance(dit_config, dict) and isinstance(dit_config.get("generator_cfg"), dict):
        dtype = _PARAMETER_DTYPES.get(overrides.get("generator"), parameter_dtype)
        dit_config["generator_cfg"]["model_dtype"] = str(dtype).removeprefix("torch.")


def materialize_model_parameter_precision(
    model: Any,
    parameter_precision: str,
    parameter_precision_overrides: Any = None,
) -> dict[str, str]:
    """Apply the canonical model/export dtype after restoring a checkpoint."""

    base_precision = _precision.normalize_parameter_dtype(
        parameter_precision,
        field="runtime.parameter_precision",
    )
    assert base_precision is not None
    overrides = validate_parameter_precision_overrides(model, parameter_precision_overrides)
    _cast_model_storage(model, overrides, base_precision)
    parameter_dtype = resolve_parameter_dtype(base_precision)
    configure_parameter_storage_dtypes(getattr(model, "config", None), parameter_dtype, overrides)
    # The live generator config is serialized by the shared checkpoint writer.
    generator_config = getattr(getattr(model, "generator", None), "config", None)
    generator_flow_config = getattr(generator_config, "generator_cfg", None)
    if generator_flow_config is not None:
        dtype = _PARAMETER_DTYPES.get(overrides.get("generator"), parameter_dtype)
        generator_flow_config.model_dtype = str(dtype).removeprefix("torch.")
    return overrides


__all__ = [
    "coerce_torch_dtype",
    "apply_parameter_precision_overrides",
    "canonical_parameter_name",
    "configure_parameter_storage_dtypes",
    "materialize_model_parameter_precision",
    "parameter_dtype_for_name",
    "resolve_parameter_dtype",
    "validate_parameter_precision_overrides",
]
