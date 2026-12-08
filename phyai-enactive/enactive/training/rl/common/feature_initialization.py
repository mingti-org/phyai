"""One-time value initialization of a freshly loaded, frozen feature model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from enactive.core.common.dtype import (
    canonical_parameter_name,
    parameter_dtype_for_name,
    validate_parameter_precision_overrides,
)
from enactive.core.config.precision import normalize_parameter_precision_overrides


_INITIALIZATION_ATTRIBUTE = "_frozen_feature_value_initialization"


def normalize_feature_initialization(value: Any) -> dict[str, Any] | None:
    """Keep parameter values independent of storage and operator selections."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"version", "parameter_value_precision_overrides"}:
        raise ValueError("model.initialization requires version and parameter_value_precision_overrides")
    if type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("Unsupported model.initialization version")
    overrides = normalize_parameter_precision_overrides(value["parameter_value_precision_overrides"])
    if not overrides:
        raise ValueError("model.initialization requires nonempty parameter value paths")
    if any(canonical_parameter_name(path) != path for path in overrides):
        raise ValueError("Parameter value initialization paths must be canonical checkpoint FQNs")
    return {"version": 1, "parameter_value_precision_overrides": overrides}


def _storage_identity(tensor: torch.Tensor) -> tuple[torch.device, int]:
    return tensor.device, tensor.untyped_storage().data_ptr()


def initialize_frozen_feature_values(
    model: torch.nn.Module, value: Any, *, fresh: bool
) -> dict[str, Any] | None:
    """Round selected candidate values once without replacing model tensors.

    This is initialization after a fresh checkpoint load, before inference.
    It is never a forward hook, checkpoint rewrite, or training-resume step.
    All aliases and conversions are planned before the first in-place copy.
    """
    contract = normalize_feature_initialization(value)
    if contract is None:
        return None
    if fresh is not True:
        raise ValueError("Feature value initialization is restricted to fresh loading, never training resume")
    if _INITIALIZATION_ATTRIBUTE in vars(model):
        raise RuntimeError("Feature parameter value initialization was already attempted on this model")
    if any(module.training for module in model.modules()):
        raise ValueError("Feature value initialization requires an evaluation-only frozen model")
    parameters = list(model.named_parameters(remove_duplicate=False))
    if any(parameter.requires_grad or parameter.grad is not None for _, parameter in parameters):
        raise ValueError("Feature value initialization requires frozen parameters without gradients")
    overrides = validate_parameter_precision_overrides(model, contract["parameter_value_precision_overrides"])
    buffers = list(model.named_buffers(remove_duplicate=False))
    buffer_names = {canonical_parameter_name(name) for name, _ in buffers}
    if buffer_names.intersection(overrides):
        raise ValueError("Parameter value initialization cannot select buffers")
    buffer_storages = {_storage_identity(tensor) for _, tensor in buffers if tensor.numel()}
    groups: dict[int, dict[str, Any]] = {}
    storages: dict[tuple[torch.device, int], tuple[torch.dtype, torch.dtype]] = {}
    canonical: dict[str, int] = {}
    matched_paths: set[str] = set()
    for name, parameter in parameters:
        name = canonical_parameter_name(name)
        if canonical.setdefault(name, id(parameter)) != id(parameter):
            raise ValueError(f"Ambiguous canonical parameter path: {name}")
        matches = {path for path in overrides if name == path or name.startswith(path + ".")}
        matched_paths.update(matches)
        if matches and not parameter.is_floating_point():
            raise ValueError(f"Parameter value initialization selects non-floating parameter {name!r}")
        target = (
            parameter_dtype_for_name(name, parameter_precision="fp32", parameter_precision_overrides=overrides)
            if matches else parameter.dtype
        )
        group = groups.setdefault(id(parameter), {
            "parameter": parameter, "names": [], "target": target, "selected": bool(matches)
        })
        if group["target"] != target:
            raise ValueError(f"Tied parameter {name!r} has conflicting value precision overrides")
        group["names"].append(name)
        group["selected"] |= bool(matches)
        if parameter.numel():
            storage = _storage_identity(parameter)
            precision = (parameter.dtype, target)
            if storage in storages and storages[storage] != precision:
                raise ValueError(f"Shared-storage parameter {name!r} has conflicting value precision overrides")
            storages[storage] = precision
            if matches and storage in buffer_storages:
                raise ValueError(f"Selected parameter {name!r} shares storage with an immutable buffer")
    if matched_paths != set(overrides):
        raise ValueError(f"Parameter value paths select no parameters: {sorted(set(overrides) - matched_paths)}")
    selected = [group for group in groups.values() if group["selected"]]
    converted: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    entries = []
    with torch.no_grad():
        for group in selected:
            parameter, target = group["parameter"], group["target"]
            rounded = parameter.to(dtype=target).to(dtype=parameter.dtype)
            if not bool(torch.isfinite(rounded).all()):
                raise ValueError(f"Non-finite initialized parameter values: {group['names'][0]}")
            converted.append((parameter, rounded))
            entries.append({
                "names": sorted(group["names"]), "shape": list(parameter.shape),
                "storage_dtype": str(parameter.dtype), "value_precision": str(target),
            })
        # Retain an attempt marker even if a device copy fails partway through.
        # The failed model must not continue or be initialized a second time.
        receipt = {"version": 1, "status": "applying", "contract": contract, "parameters": entries}
        setattr(model, _INITIALIZATION_ATTRIBUTE, receipt)
        try:
            for parameter, rounded in converted:
                parameter.copy_(rounded)
        except Exception:
            receipt["status"] = "failed"
            raise
        receipt.update(status="applied", application_count=1, parameter_count=len(selected))
    return receipt


__all__ = ["initialize_frozen_feature_values", "normalize_feature_initialization"]
