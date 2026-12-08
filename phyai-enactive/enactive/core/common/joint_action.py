"""Joint-position action representation shared by data, checkpoints, and policy runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enactive.core.common.action_representation import (
    ABSOLUTE_TARGET,
    CHUNK_ANCHOR,
    JOINT_POSITION_ACTION_REPRESENTATIONS,
    normalize_joint_position_action_representation,
)

JOINT_ACTION_REPRESENTATIONS = JOINT_POSITION_ACTION_REPRESENTATIONS


def normalize_joint_action_representation(value: Any) -> str:
    return normalize_joint_position_action_representation(value)


def validate_joint_delta_mask(mask: Sequence[Any], *, action_dim: int) -> tuple[bool, ...]:
    if isinstance(mask, (str, bytes)) or not isinstance(mask, Sequence):
        raise ValueError("Joint action delta_mask must be a sequence of booleans")
    values = tuple(mask)
    if len(values) != int(action_dim) or not all(isinstance(value, bool) for value in values):
        raise ValueError(f"Joint action delta_mask must contain exactly {int(action_dim)} booleans, got {values!r}")
    return tuple(bool(value) for value in values)


def openpi_bimanual_joint_delta_mask(action_dim: int) -> tuple[bool, ...]:
    """Return OpenPI's 14-D bimanual convention: arm deltas, absolute grippers."""

    if int(action_dim) != 14:
        raise ValueError(
            "The default bimanual chunk-anchor joint contract requires 14 actions "
            "([6 arm, 1 gripper] x 2); set datasets[].delta_action_mask explicitly "
            f"for action_dim={int(action_dim)}"
        )
    return (*([True] * 6), False, *([True] * 6), False)


def _joint_actions(actions: Any, *, action_dim: int) -> np.ndarray:
    chunk = np.asarray(actions, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != int(action_dim):
        raise ValueError(
            f"Joint actions must have shape [horizon, action_dim], got {chunk.shape} for action_dim={int(action_dim)}"
        )
    if not np.all(np.isfinite(chunk)):
        raise ValueError("Joint state/actions must contain only finite values")
    return chunk


def _joint_arrays(
    actions: Any,
    current_state: Any,
    *,
    action_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    chunk = _joint_actions(actions, action_dim=action_dim)
    state = np.asarray(current_state, dtype=np.float32).reshape(-1)
    if state.shape[0] != int(action_dim):
        raise ValueError(
            "Relative joint actions require state/action dimensions to match, "
            f"got state={state.shape[0]} action={int(action_dim)}"
        )
    if not np.all(np.isfinite(chunk)) or not np.all(np.isfinite(state)):
        raise ValueError("Joint state/actions must contain only finite values")
    return chunk, state


@dataclass(frozen=True)
class JointPositionActionContract:
    """Chunk-anchor conversion contract for physical joint-position targets."""

    action_dim: int
    representation: str
    delta_mask: tuple[bool, ...]
    dimension_names: tuple[str, ...] = ()
    reference_frame: str = "robot"

    def __post_init__(self) -> None:
        action_dim = int(self.action_dim)
        if action_dim <= 0:
            raise ValueError(f"Joint action_dim must be positive, got {action_dim}")
        representation = normalize_joint_action_representation(self.representation)
        mask = validate_joint_delta_mask(self.delta_mask, action_dim=action_dim)
        if representation == CHUNK_ANCHOR and not any(mask):
            raise ValueError("Chunk-anchor joint actions require at least one delta dimension")
        if representation == ABSOLUTE_TARGET and any(mask):
            raise ValueError("Absolute-target joint actions cannot declare delta dimensions")
        frame = str(self.reference_frame).strip().lower()
        if frame not in {"robot", "master"}:
            raise ValueError("Joint reference_frame must be robot or master")
        if frame == "master" and representation != ABSOLUTE_TARGET:
            raise ValueError("Master joint targets must use an explicit absolute-target contract")
        object.__setattr__(self, "reference_frame", frame)
        names = tuple(str(value).strip() for value in self.dimension_names)
        if names and (len(names) != action_dim or not all(names)):
            raise ValueError("Joint action dimension_names must match action_dim")
        object.__setattr__(self, "action_dim", action_dim)
        object.__setattr__(self, "representation", representation)
        object.__setattr__(self, "delta_mask", mask)
        object.__setattr__(self, "dimension_names", names)

    @property
    def is_absolute_target(self) -> bool:
        return self.representation == ABSOLUTE_TARGET

    def to_model_space(self, absolute_actions: Any, current_state: Any) -> np.ndarray:
        if self.is_absolute_target:
            return np.ascontiguousarray(_joint_actions(absolute_actions, action_dim=self.action_dim))
        chunk, state = _joint_arrays(
            absolute_actions,
            current_state,
            action_dim=self.action_dim,
        )
        converted = chunk.copy()
        mask = np.asarray(self.delta_mask, dtype=np.bool_)
        converted[:, mask] -= state[None, mask]
        return np.ascontiguousarray(converted, dtype=np.float32)

    def to_absolute(self, model_actions: Any, current_state: Any) -> np.ndarray:
        if self.is_absolute_target:
            return np.ascontiguousarray(_joint_actions(model_actions, action_dim=self.action_dim))
        chunk, state = _joint_arrays(
            model_actions,
            current_state,
            action_dim=self.action_dim,
        )
        converted = chunk.copy()
        mask = np.asarray(self.delta_mask, dtype=np.bool_)
        converted[:, mask] += state[None, mask]
        return np.ascontiguousarray(converted, dtype=np.float32)

    def action_metadata(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "absolute": self.is_absolute_target,
            "representation": self.representation,
            "shape": [self.action_dim],
            "continuous": True,
        }
        if self.reference_frame != "robot":
            payload["reference_frame"] = self.reference_frame
        if self.dimension_names:
            payload["dimension_names"] = list(self.dimension_names)
        if not self.is_absolute_target:
            payload.update(
                {
                    "delta_mask": list(self.delta_mask),
                    "anchor": "observation.state",
                }
            )
        return payload


def joint_axis_unit(name: str) -> str | None:
    for suffix, unit in (("_rad", "rad"), ("_m", "m"), ("_normalized", "normalized")):
        if name.endswith(suffix):
            return unit
    return None


@dataclass(frozen=True)
class JointVectorIdentity:
    names: tuple[str | None, ...]
    units: tuple[str | None, ...]
    gripper_unit: str | None
    gripper_convention: str | None


def _declared_value(field: str, *values: str | None) -> str | None:
    declared = set()
    for value in values:
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Joint {field} must be a nonempty string")
            declared.add(value.strip())
    if len(declared) > 1:
        raise ValueError(f"Conflicting joint {field}: {sorted(declared)}")
    return next(iter(declared), None)


def joint_vector_identity(
    declaration: Mapping[str, Any], width: int, *, coordinates: Mapping[str, Any] | None = None,
) -> JointVectorIdentity:
    """Resolve axis identity from a structured state/action modality, independently of statistics."""
    raw_names = declaration.get("dimension_names")
    if raw_names is None:
        names = (None,) * width
    else:
        if not isinstance(raw_names, (list, tuple)) or len(raw_names) != width or not all(
            isinstance(name, str) and name.strip() for name in raw_names
        ):
            raise ValueError(f"Joint dimension_names must describe all {width} axes")
        labels = tuple(name.strip() for name in raw_names)
        if len(set(labels)) != width:
            raise ValueError("Joint dimension_names must contain unique axes")
        names = tuple(None if name.startswith("d") and name[1:].isdigit() else name for name in labels)

    raw_units = declaration.get("units")
    if isinstance(raw_units, str):
        raw_units = [raw_units] * width
    if "units" in declaration and (
        not isinstance(raw_units, (list, tuple)) or len(raw_units) != width
        or not all(isinstance(unit, str) and unit.strip() for unit in raw_units)
    ):
        raise ValueError(f"Joint units must describe all {width} axes")
    coordinates = coordinates or {}
    coordinate_units = coordinates.get("axis_units", (None,) * width)
    gripper_unit = _declared_value("gripper_unit", declaration.get("gripper_unit"), coordinates.get("gripper_unit"))
    units = tuple(
        _declared_value(
            f"axis {index} units", joint_axis_unit(name or ""),
            raw_units[index] if raw_units else None, coordinate_units[index],
            gripper_unit if name and "gripper" in name.lower() else None,
        ) for index, name in enumerate(names)
    )
    convention = _declared_value("gripper_convention", declaration.get("gripper_convention"))
    return JointVectorIdentity(names, units, gripper_unit, convention)


def validate_joint_anchor_axes(
    state: JointVectorIdentity, action: JointVectorIdentity, mask: Sequence[bool], *, normalized_grippers: Sequence[int] = (),
) -> None:
    """Only corresponding physical axes can be subtracted from current proprioception."""
    for index, anchored in enumerate(mask):
        if not anchored:
            continue
        name = action.names[index]
        if name is None or name != state.names[index]:
            raise ValueError(
                f"chunk_anchor axis {index} requires matching named state/action axes, got {state.names[index]!r} and {name!r}"
            )
        if index in normalized_grippers:
            _declared_value(f"axis {index} units", "normalized", state.gripper_unit, action.gripper_unit,
                            state.units[index], action.units[index])
        else:
            _declared_value(f"axis {index} units", state.units[index], action.units[index])
        if index in normalized_grippers or "gripper" in name.lower():
            _declared_value("gripper_convention", state.gripper_convention, action.gripper_convention)


def validate_joint_coordinate_axes(
    value: Any, *, action_dim: int, reference_frame: str | None, delta_mask: Sequence[bool] | None,
) -> dict[str, Any]:
    """Validate physical coordinate ranges, not motion limits or an execution backend."""
    fields = {"delta_mask", "lower", "upper", "source_to_robot_scale", "source_to_robot_offset", "gripper_unit", "axis_units"}
    if not isinstance(value, Mapping) or set(value) - fields:
        raise ValueError(f"joint_action_coordinates must be a mapping with fields from {sorted(fields)}")
    width = action_dim
    mask = validate_joint_delta_mask(value.get("delta_mask"), action_dim=width)
    if delta_mask is not None and mask != tuple(delta_mask):
        raise ValueError("joint_action_coordinates.delta_mask differs from the chunk-anchor action contract")

    def vector(field: str, default=None) -> np.ndarray:
        raw = value.get(field, default)
        if not isinstance(raw, list) or len(raw) != width or any(type(item) not in (int, float) for item in raw):
            raise ValueError(f"joint_action_coordinates.{field} must contain {width} finite numbers")
        values = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
            raise ValueError(f"joint_action_coordinates.{field} must fit float32")
        return values

    lower, upper = vector("lower"), vector("upper")
    if (upper <= lower).any() or ((upper / 2 - lower / 2).astype(np.float32) == 0).any():
        raise ValueError("joint_action_coordinates requires increasing bounds on every axis")
    if (lower[list(mask)] != -upper[list(mask)]).any():
        raise ValueError("joint_action_coordinates delta bounds must be centered at zero")
    transform = {"source_to_robot_scale", "source_to_robot_offset"}
    if (reference_frame == "master" or transform & value.keys()) and not transform <= value.keys():
        raise ValueError("joint_action_coordinates requires explicit source_to_robot_scale and source_to_robot_offset")
    scale = vector("source_to_robot_scale", [1.0] * width)
    offset = vector("source_to_robot_offset", [0.0] * width)
    if (np.abs(scale.astype(np.float32)) < 1e-8).any():
        raise ValueError("joint_action_coordinates requires an invertible source-to-robot calibration")
    if reference_frame == "robot" and ((scale != 1).any() or (offset != 0).any()):
        raise ValueError("Robot-frame joint actions must not apply another source-to-robot calibration")
    result = {"delta_mask": list(mask), "lower": lower.tolist(), "upper": upper.tolist(),
              "source_to_robot_scale": scale.tolist(), "source_to_robot_offset": offset.tolist()}
    if "axis_units" in value:
        units = value["axis_units"]
        if not isinstance(units, list) or len(units) != width or any(unit not in ("rad", "m", "normalized") for unit in units):
            raise ValueError("joint_action_coordinates.axis_units must specify rad, m or normalized for every axis")
        result["axis_units"] = list(units)
    if "gripper_unit" in value:
        unit = value["gripper_unit"]
        if unit not in ("rad", "m", "normalized"):
            raise ValueError("joint_action_coordinates.gripper_unit must be rad, m or normalized")
        result["gripper_unit"] = unit
    return result


def resolve_joint_action_coordinates(value: Any, contract: JointPositionActionContract) -> dict[str, Any]:
    coordinates = validate_joint_coordinate_axes(
        value, action_dim=contract.action_dim, reference_frame=contract.reference_frame,
        delta_mask=None if contract.is_absolute_target else contract.delta_mask,
    )
    if "axis_units" in coordinates:
        for index, name in enumerate(contract.dimension_names):
            unit = joint_axis_unit(name)
            if unit is not None and coordinates["axis_units"][index] != unit:
                raise ValueError(f"joint_action_coordinates.axis_units conflicts with action axis {name!r}")
    return coordinates


def joint_position_action_contract_from_metadata(
    payload: Mapping[str, Any],
) -> JointPositionActionContract | None:
    root = payload.get("joint_position")
    modalities = root.get("modalities") if isinstance(root, Mapping) else None
    actions = modalities.get("action") if isinstance(modalities, Mapping) else None
    declaration = actions.get("joint_position") if isinstance(actions, Mapping) else None
    if not isinstance(declaration, Mapping):
        return None

    shape = declaration.get("shape")
    if not isinstance(shape, list) or len(shape) != 1:
        raise ValueError("joint_position action metadata requires shape: [positive_dimension]")
    try:
        action_dim = int(shape[0])
    except (TypeError, ValueError) as exc:
        raise ValueError("joint_position action metadata requires shape: [positive_dimension]") from exc
    if action_dim <= 0:
        raise ValueError("joint_position action metadata requires shape: [positive_dimension]")

    raw_absolute = declaration.get("absolute", True)
    if not isinstance(raw_absolute, bool):
        raise ValueError("joint_position action metadata absolute must be a boolean")
    raw_representation = declaration.get("representation", ABSOLUTE_TARGET if raw_absolute else CHUNK_ANCHOR)
    representation = normalize_joint_action_representation(raw_representation)
    if raw_absolute != (representation == ABSOLUTE_TARGET):
        raise ValueError("joint_position action metadata has conflicting absolute and representation values")
    raw_mask = declaration.get("delta_mask")
    if representation == CHUNK_ANCHOR:
        if declaration.get("anchor", "observation.state") != "observation.state":
            raise ValueError("Chunk-anchor joint_position action metadata requires anchor=observation.state")
        if raw_mask is None:
            raise ValueError("Chunk-anchor joint_position action metadata requires delta_mask")
        delta_mask = validate_joint_delta_mask(raw_mask, action_dim=action_dim)
    else:
        delta_mask = (False,) * action_dim
        if raw_mask is not None and any(validate_joint_delta_mask(raw_mask, action_dim=action_dim)):
            raise ValueError("Absolute-target joint_position action metadata cannot enable delta_mask")

    raw_names = declaration.get("dimension_names")
    dimension_names = (
        tuple(str(value).strip() for value in raw_names)
        if isinstance(raw_names, list)
        and len(raw_names) == action_dim
        and all(str(value).strip() for value in raw_names)
        else tuple(f"d{index}" for index in range(action_dim))
    )
    return JointPositionActionContract(
        action_dim=action_dim,
        representation=representation,
        delta_mask=delta_mask,
        dimension_names=dimension_names,
        reference_frame=declaration.get("reference_frame", "robot"),
    )


__all__ = [
    "JointPositionActionContract",
    "JointVectorIdentity",
    "joint_position_action_contract_from_metadata",
    "joint_vector_identity",
    "normalize_joint_action_representation",
    "openpi_bimanual_joint_delta_mask",
    "resolve_joint_action_coordinates",
    "validate_joint_anchor_axes",
    "validate_joint_coordinate_axes",
    "validate_joint_delta_mask",
]
