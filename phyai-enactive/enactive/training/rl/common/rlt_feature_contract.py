"""Frozen RLT feature and actor coordinates, independent of environment execution."""

from __future__ import annotations

import json
import math
from pathlib import Path

from enactive.core.config.precision import normalize_parameter_dtype, normalize_precision
from enactive.training.rl.common.source_config import source_mapping


def feature_precision(compute, parameter) -> dict:
    compute = normalize_precision(compute)
    parameter = normalize_parameter_dtype(parameter, field="RLT feature parameter_precision")
    if compute not in {"bf16", "fp32"} or parameter not in {"bf16", "fp32"}:
        raise ValueError("RLT feature compute_precision and parameter_precision must each be bf16 or fp32")
    if compute == "fp32" and parameter != "fp32":
        raise ValueError("RLT compute_precision=fp32 requires parameter_precision=fp32")
    return {"compute_precision": compute, "parameter_precision": parameter}


def frozen_feature_contract(root: Path, model: dict, rollout: dict) -> tuple[dict, dict]:
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

    precision = feature_precision(model.get("compute_precision", "bf16"), model.get("parameter_precision", "bf16"))
    if not root.is_dir():
        raise ValueError(f"RLT requires a converted feature checkpoint: {root}")
    manifest = validate_loadable_policy_checkpoint(root)
    checkpoint = json.loads((root / "config.json").read_text())
    z_dim = (checkpoint.get("rlt") or {}).get("embed_dim")
    if type(z_dim) is not int or z_dim < 1:
        raise ValueError("Feature checkpoint has no trained RLT module")
    runtime = manifest["runtime"]
    horizon, width = runtime["action_horizon"], runtime["valid_action_dim"]
    generator = checkpoint.get("dit_config", {}).get("generator_cfg", {})
    steps = rollout.get("num_inference_steps", generator.get("num_inference_timesteps", runtime.get("num_inference_steps", 4)))
    chunk = rollout.get("chunk_size", 25)
    if type(steps) is not int or steps < 1:
        raise ValueError("RLT rollout.num_inference_steps must be positive")
    if type(chunk) is not int or not 0 < chunk <= horizon:
        raise ValueError("RLT chunk size must fit the feature reference horizon")
    return manifest, {**precision, "action_dim": width, "num_action_chunks": horizon, "chunk_size": chunk,
                      "z_dim": z_dim, "num_inference_steps": steps}


def positive_action_std(value, field: str, *, width: int | None = None, allow_scalar: bool = False):
    scalar = allow_scalar and type(value) in (int, float)
    values = [value] if scalar else value
    if (not isinstance(values, list) or not values or (not scalar and width is not None and len(values) != width)
            or any(type(item) not in (int, float) or not math.isfinite(item) or item <= 0 for item in values)):
        raise ValueError(f"{field} requires a positive finite normalized deviation for each action axis")
    return [value] * width if scalar and width is not None else value


def episode_action_encoding(config: dict, backend: str) -> dict:
    """Read only physical coordinates; the Model binds the Actor output activation."""
    binding = source_mapping(config["env"].get(backend, {}), f"env.{backend}")
    settings = dict(source_mapping(binding.get("action_encoding", {}), f"env.{backend}.action_encoding"))
    if "output_activation" in settings:
        raise ValueError("The Actor output activation belongs to Model rlt_head.actor.output_activation")
    return settings


def episode_feature_backend(config: dict):
    """Only older jobs bind their actor coordinates through a registered backend."""
    from enactive.training.rl.algorithms.rlt_config import _source_execution, _validate_episode_source
    from enactive.training.rl.backends import get_backend_from_config
    from enactive.training.rl.backends.base import RLTFeatureBackend

    if source_mapping(config.get("algorithm"), "algorithm").get("name") != "rlt_ac":
        raise ValueError("Frozen RLT features require an rlt_ac recipe")
    backend = get_backend_from_config(config)
    if _source_execution(config) != "episode" or not isinstance(backend, RLTFeatureBackend):
        raise ValueError("This recipe does not declare a portable episode feature action contract")
    _validate_episode_source(config, backend.name)
    return backend


def episode_feature_contract(config: dict) -> dict:
    from enactive.training.rl.common.rlt_model_config import bind_episode_model, resolve_episode_model

    backend = episode_feature_backend(config)
    model = config.get("model", {})
    path = model.get("model_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("RLT feature extraction requires an explicit model.model_path")
    root = Path(path).expanduser()
    manifest, common = frozen_feature_contract(root, model, config.get("rollout", {}))
    width = common["action_dim"]
    selected = resolve_episode_model(model)
    inputs = {**common, **backend.rlt_feature_contract(config, root=root, manifest=manifest, action_dim=width)}
    head = bind_episode_model(selected, inputs)
    return {**inputs, "model_config": selected, "head_component": head,
            "action_std": head["actor_config"]["action_std"], "action_encoding": head["actor_config"]["action_encoding"]}


def _checkpoint_coordinates(joint: dict, contract) -> dict:
    if contract.reference_frame != "robot":
        raise ValueError("Master-frame demonstration targets require joint_action_coordinates with an explicit calibration")
    stats = joint.get("statistics", {}).get("action", {}).get("joint_position", {})
    low, high = stats.get("q01"), stats.get("q99")
    width = contract.action_dim
    if (not isinstance(low, list) or not isinstance(high, list) or len(low) != len(high) or len(low) < width
            or stats.get("valid_dim", width) != width):
        raise ValueError("Provide joint_action_coordinates in Data: checkpoint action q01/q99 are unavailable")
    lower, upper = [], []
    for left, right, relative in zip(low[:width], high[:width], contract.delta_mask, strict=True):
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (left, right)) or right <= left):
            raise ValueError("Provide joint_action_coordinates in Data: checkpoint action q01/q99 are degenerate")
        bound = max(abs(left), abs(right))
        lower.append(-bound if relative else left)
        upper.append(bound if relative else right)
    return {"delta_mask": list(contract.delta_mask), "lower": lower, "upper": upper}


def action_encoding_from_coordinates(coordinates: dict, output_activation: str = "tanh") -> dict:
    lower, upper = coordinates["lower"], coordinates["upper"]
    mask = coordinates["delta_mask"]
    encoding = {key: coordinates[key] for key in ("source_to_robot_scale", "source_to_robot_offset", "gripper_unit")
                if key in coordinates}
    encoding.update(version="chunk_anchor_v1" if any(mask) else "direct_affine_v1",
                    scale=[hi / 2 - lo / 2 for lo, hi in zip(lower, upper, strict=True)],
                    center=[hi / 2 + lo / 2 for lo, hi in zip(lower, upper, strict=True)])
    if any(mask):
        encoding["delta_mask"] = mask
    if output_activation != "tanh":
        encoding["output_activation"] = output_activation
    return encoding


def check_joint_execution_coordinates(joint: dict, contract, encoding: dict, units: list[str]) -> None:
    from enactive.core.common.joint_action import resolve_joint_action_coordinates

    if "action_coordinates" not in joint:
        return
    coordinates = resolve_joint_action_coordinates(joint["action_coordinates"], contract)
    expected = action_encoding_from_coordinates(coordinates)
    for key in ("version", "delta_mask", "scale", "center", "source_to_robot_scale", "source_to_robot_offset"):
        if expected.get(key) != encoding.get(key):
            raise ValueError(f"Backend action encoding {key} differs from Stage 1 joint_action_coordinates")
    if coordinates.get("axis_units", units) != units:
        raise ValueError("Backend axis units differ from Stage 1 joint_action_coordinates")
    if "gripper_unit" in coordinates and any(unit != coordinates["gripper_unit"]
            for unit, relative in zip(units, encoding["delta_mask"], strict=True) if not relative):
        raise ValueError("Backend gripper units differ from Stage 1 joint_action_coordinates")


def joint_feature_contract(root: Path, feature: dict, *, coordinates: dict | None) -> dict:
    from enactive.core.checkpoint.metadata import load_checkpoint_vla_metadata
    from enactive.core.common.joint_action import joint_position_action_contract_from_metadata, resolve_joint_action_coordinates

    manifest, common = frozen_feature_contract(root, feature, feature)
    metadata = load_checkpoint_vla_metadata(root, manifest) or {}
    contract = joint_position_action_contract_from_metadata(metadata)
    if contract is None:
        raise ValueError("Reviewed demonstrations need a checkpoint with a joint-position action contract")
    width = common["action_dim"]
    if contract.action_dim != width or contract.representation != manifest["runtime"].get("trajectory_representation"):
        raise ValueError("Checkpoint runtime and joint-position action contracts differ")
    joint = metadata["joint_position"]
    state = joint["modalities"].get("state", {}).get("joint_position", {})
    if state.get("shape", [width]) != [width]:
        raise ValueError("Joint-position Data requires matching physical state and action widths")
    declared = joint.get("action_coordinates")
    if declared is not None:
        declared = resolve_joint_action_coordinates(declared, contract)
    if coordinates is not None:
        coordinates = resolve_joint_action_coordinates(coordinates, contract)
        if declared is not None and coordinates != declared:
            raise ValueError("Data joint_action_coordinates differs from the Stage 1 checkpoint")
    elif declared is not None:
        coordinates = declared
    else:
        coordinates = resolve_joint_action_coordinates(_checkpoint_coordinates(joint, contract), contract)
    encoding = action_encoding_from_coordinates(coordinates, feature["output_activation"])
    std = positive_action_std(feature["action_std"], "feature action_std", width=width, allow_scalar=True)
    return {**common, "proprio_dim": width, "action_encoding": encoding, "action_std": std,
            **({"action_units": coordinates["axis_units"]} if "axis_units" in coordinates else {}),
            "joint_action_coordinates": coordinates}
