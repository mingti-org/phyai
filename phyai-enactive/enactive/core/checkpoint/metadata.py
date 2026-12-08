"""Checkpoint-local metadata discovery and training manifest construction."""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any

from enactive.core.common.joint_action import JointPositionActionContract, joint_position_action_contract_from_metadata
from enactive.core.common.dtype import canonical_parameter_name, parameter_dtype_for_name

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    POLICY_TOKENIZER_FILENAME,
    VLA_METADATA_FILENAME,
)
from enactive.core.config.precision import (
    normalize_parameter_dtype,
    normalize_parameter_precision_overrides,
    resolve_precision_contract,
)
from enactive.core.checkpoint.policy_contract import (
    ONLINE_POLICY_CONTRACT_NAVIGATION,
    normalize_online_policy_contract,
)


def find_checkpoint_metadata_paths(
    model_path: str | os.PathLike[str],
) -> tuple[str | None, str | None]:
    """Return checkpoint-local metadata and neutral manifest paths."""

    model_dir = Path(model_path)
    if model_dir.is_file():
        model_dir = model_dir.parent
    metadata = model_dir / VLA_METADATA_FILENAME
    manifest = model_dir / CHECKPOINT_MANIFEST_FILENAME
    return (
        str(metadata) if metadata.is_file() else None,
        str(manifest) if manifest.is_file() else None,
    )


def build_training_precision_metadata(runtime_args) -> dict[str, Any]:
    """Describe exported tensors separately from the exact training contract."""

    overrides = normalize_parameter_precision_overrides(getattr(runtime_args, "parameter_precision_overrides", None))
    compute, parameter, optimizer, reduction, export = resolve_precision_contract(
        getattr(runtime_args, "compute_precision", None),
        getattr(runtime_args, "parameter_precision", None),
        getattr(runtime_args, "optimizer_precision", None),
        parameter_precision_overrides=overrides,
        requested_reduction=getattr(runtime_args, "reduction_precision", None),
        requested_export=getattr(runtime_args, "export_precision", None),
    )
    return {
        "parameter_precision": export or parameter,
        "parameter_precision_overrides": overrides if export is None else {},
        "training_compute_precision": compute,
        "training_parameter_precision": parameter,
        "training_parameter_precision_overrides": overrides,
        "optimizer_precision": optimizer,
        "reduction_precision": reduction,
    }


def build_parameter_storage_metadata(named_parameters, *, named_buffers=()) -> dict[str, Any]:
    """Describe saved storage, including exact persistent-buffer exceptions.

    Callers supply only buffers present in the exported state. Dedicated FP64
    buffers retain their native storage and are not parameter-precision choices.
    """
    components: dict[str, dict[str, str]] = {}
    for name, parameter in named_parameters:
        if not parameter.is_floating_point():
            continue
        name = canonical_parameter_name(name)
        component = name.split(".", 1)[0] if "." in name else ""
        precision = normalize_parameter_dtype(
            str(parameter.dtype).removeprefix("torch."),
            field=f"parameter {name}",
        )
        assert precision is not None
        previous = components.setdefault(component, {}).setdefault(name, precision)
        if previous != precision:
            raise ValueError(f"Parameter {name!r} has conflicting storage dtypes")
    if not components:
        raise ValueError("Parameter storage metadata requires at least one floating tensor")
    base = next(iter((components.get("") or next(iter(components.values()))).values()))
    overrides = {}
    for component, tensors in components.items():
        precisions = set(tensors.values())
        if component and len(precisions) == 1:
            precision = next(iter(precisions))
            if precision != base:
                overrides[component] = precision
        else:
            overrides.update({name: dtype for name, dtype in tensors.items() if dtype != base})
    for name, buffer in named_buffers:
        if not buffer.is_floating_point() or str(buffer.dtype) == "torch.float64":
            continue
        name = canonical_parameter_name(name)
        precision = normalize_parameter_dtype(
            str(buffer.dtype).removeprefix("torch."),
            field=f"buffer {name}",
        )
        effective_dtype = parameter_dtype_for_name(
            name,
            parameter_precision=base,
            parameter_precision_overrides=overrides,
        )
        if str(buffer.dtype) != str(effective_dtype):
            overrides[name] = precision
    return {"parameter_precision": base, "parameter_precision_overrides": dict(sorted(overrides.items()))}


def build_vla_checkpoint_metadata(
    *,
    metadata_payload: dict[str, Any],
    reduce_action_horizon_stats: bool,
    canonical_history_target_path_length_m: float | None,
    canonical_sampling_rule: dict | None = None,
    navigation_training_tasks: tuple[str, ...] = (),
    data_args,
    model_args=None,
    runtime_args=None,
    model_family: str | None = None,
    trajectory_representation: str = "step_delta",
    policy_tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the checkpoint ABI from data-owned payload and resolved runtime facts."""

    online_policy_contract = normalize_online_policy_contract(
        getattr(runtime_args, "online_policy_contract", None),
        model_family=model_family,
    )
    runtime = {
        "artifact_stage": "training",
        **(build_training_precision_metadata(runtime_args) if runtime_args is not None else {}),
        "online_policy_contract": online_policy_contract,
        "trajectory_representation": trajectory_representation,
        "valid_action_dim": getattr(data_args, "valid_action_dim", None),
        "memory_size": getattr(data_args, "memory_size", None),
        "understander_memory_size": getattr(data_args, "understander_memory_size", None),
        "memory_step": getattr(data_args, "memory_step", None),
        "goal_step": getattr(data_args, "goal_step", None),
        "action_horizon": getattr(data_args, "action_horizon", None),
        "key_action_horizon": getattr(data_args, "key_action_horizon", None),
        "reduce_action_horizon_stats": bool(reduce_action_horizon_stats),
        "understander_image_resolution": getattr(data_args, "understander_image_resolution", None),
        "policy_tokenizer_file": (POLICY_TOKENIZER_FILENAME if policy_tokenizer_path is not None else None),
    }
    # Persist the resolved model history; Data and prompt recipes cannot infer it.
    visual_memory = getattr(data_args, "visual_memory_config", None)
    if isinstance(visual_memory, dict):
        runtime["visual_memory"] = dict(visual_memory)
    if online_policy_contract == ONLINE_POLICY_CONTRACT_NAVIGATION:
        runtime["canonical_history_target_path_length_m"] = canonical_history_target_path_length_m
        if canonical_history_target_path_length_m is not None:
            from enactive.core.common.spatial_sampling import resolve_sampling_rule

            if canonical_sampling_rule is None:
                raise ValueError("Canonical navigation checkpoint requires an explicit sampling rule")
            runtime["canonical_sampling_rule"] = resolve_sampling_rule(canonical_sampling_rule)
        elif canonical_sampling_rule is not None:
            raise ValueError("Canonical sampling rule requires a canonical history target")
    if navigation_training_tasks:
        from enactive.core.common.navigation_normalization import navigation_task

        runtime["navigation_training_tasks"] = sorted({navigation_task(task) for task in navigation_training_tasks})
    runtime = {
        key: value
        for key, value in runtime.items()
        if value is not None or key == "canonical_history_target_path_length_m"
    }
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": (
            model_family
            if model_family is not None
            else (getattr(model_args, "model_type", None) if model_args is not None else None)
        ),
        "metadata_file": VLA_METADATA_FILENAME,
        "runtime": runtime,
    }
    return {"metadata": dict(metadata_payload), "manifest": manifest}


__all__ = ["build_vla_checkpoint_metadata", "find_checkpoint_metadata_paths"]


def load_checkpoint_vla_metadata(
    checkpoint: str | Path,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    metadata_file = manifest.get("metadata_file")
    if not isinstance(metadata_file, str) or not metadata_file.strip():
        return None
    metadata_path = Path(checkpoint).expanduser().resolve() / metadata_file
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load policy VLA metadata: {metadata_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Policy VLA metadata must be an object: {metadata_path}")
    return payload


def load_joint_position_action_contract(
    checkpoint: str | Path,
    manifest: dict[str, Any],
) -> JointPositionActionContract | None:
    payload = load_checkpoint_vla_metadata(checkpoint, manifest)
    if payload is None:
        return None
    contract = joint_position_action_contract_from_metadata(payload)
    runtime = manifest.get("runtime") or {}
    valid_dim = runtime.get("valid_action_dim")
    if contract is not None and valid_dim is not None and valid_dim != contract.action_dim:
        raise ValueError(
            f"Checkpoint runtime.valid_action_dim={valid_dim!r} conflicts with "
            f"joint_position action metadata width {contract.action_dim}"
        )
    return contract
