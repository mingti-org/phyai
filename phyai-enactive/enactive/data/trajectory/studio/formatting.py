"""Map heterogeneous robot episodes into the trajectory studio contract."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import RawField, SignalChannel, SupportFrame, TrajectoryChannel
from .kinematics import (
    DerivedArticulation,
    DerivedKinematicScene,
    derive_kinematic_scene,
    registered_joint_labels,
)
from enactive.data.common.lerobot_metadata import feature_axis_labels


_CAMERA_TOKENS = ("image", "camera", "rgb", "video")
_POSITION_ROLES = {
    "left_hand": ("left", "hand"),
    "right_hand": ("right", "hand"),
    "left_wrist": ("left", "wrist"),
    "right_wrist": ("right", "wrist"),
    "left_eef": ("left", "eef"),
    "right_eef": ("right", "eef"),
    "base": ("base",),
    "root": ("root",),
    "pelvis": ("pelvis",),
    "center": ("center",),
    "head": ("head",),
    "eef": ("eef",),
    "object": ("object",),
}
_X_NAMES = ("x", "tx", "pos_x", "position_x")
_Y_NAMES = ("y", "ty", "pos_y", "position_y")
_Z_NAMES = ("z", "tz", "pos_z", "position_z")
_FIELD_KINDS = frozenset({"auto", "trajectory", "signal", "ignore"})
_SOURCE_TYPES = frozenset({"", "state", "action"})
_TRAJECTORY_CATEGORIES = frozenset(
    {
        "",
        "eef",
        "left_eef",
        "right_eef",
        "left_foot",
        "right_foot",
        "gripper",
        "center",
        "planned",
        "object",
        "other",
    }
)
_ORIENTATION_FORMATS = frozenset(
    {"auto", "none", "quat_xyzw", "quat_wxyz", "rotvec", "yaw", "yaw_deg"}
)
_OSC_POSITION_SCALE_M = 0.05
_OSC_ROTATION_SCALE_RAD = 0.5
_PANDA_FINGER_RANGE_M = 0.04


@dataclass(frozen=True)
class SourceCoordinateSpec:
    """Source axes expressed as unit vectors in source coordinates."""

    forward: tuple[float, float, float] = (1.0, 0.0, 0.0)
    left: tuple[float, float, float] = (0.0, 1.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    meters_per_unit: float = 1.0
    explicit: bool = False

    @property
    def source_from_flu(self) -> np.ndarray:
        return np.column_stack([self.forward, self.left, self.up])


def canonicalize_support_frame(
    trajectories: list[TrajectoryChannel],
    *,
    coordinate_spec: SourceCoordinateSpec | None = None,
) -> tuple[list[TrajectoryChannel], SupportFrame]:
    """Transform every spatial channel into one first-frame robot support frame."""
    spec = coordinate_spec or SourceCoordinateSpec()
    frame = infer_support_frame(trajectories, coordinate_spec=spec)
    origin = np.asarray(frame.source_origin, dtype=np.float64)
    source_from_robot = np.asarray(frame.source_from_robot, dtype=np.float64)
    transformed = []
    for track in trajectories:
        positions = (
            (np.asarray(track.positions, dtype=np.float64) - origin)
            * frame.meters_per_source_unit
        ) @ source_from_robot
        directions = (
            np.asarray(track.directions, dtype=np.float64) @ source_from_robot
            if track.directions
            else np.empty((0, 3), dtype=np.float64)
        )
        gripper_axes = (
            np.asarray(track.gripper_axes, dtype=np.float64) @ source_from_robot
            if track.gripper_axes
            else np.empty((0, 3), dtype=np.float64)
        )
        articulation_points = (
            (
                np.asarray(track.articulation_points, dtype=np.float64) - origin
            )
            * frame.meters_per_source_unit
        ) @ source_from_robot if track.articulation_points else np.empty((0, 0, 3), dtype=np.float64)
        transformed.append(
            replace(
                track,
                positions=positions.round(6).tolist(),
                directions=directions.round(6).tolist(),
                gripper_axes=gripper_axes.round(6).tolist(),
                articulation_points=articulation_points.round(6).tolist(),
            )
        )
    if not np.allclose(source_from_robot.T @ source_from_robot, np.eye(3), atol=1e-6):
        raise ValueError("Support-frame basis must be orthonormal")
    return transformed, frame


def infer_support_frame(
    trajectories: list[TrajectoryChannel],
    *,
    coordinate_spec: SourceCoordinateSpec | None = None,
) -> SupportFrame:
    """Infer a source-to-FLU support frame from first-frame spatial semantics."""
    spec = coordinate_spec or SourceCoordinateSpec()
    state_tracks = [
        track
        for track in trajectories
        if track.source_type == "state" and track.positions
    ]

    left_foot = _first_track(state_tracks, roles=("left_foot",), categories=("left_foot",))
    right_foot = _first_track(state_tracks, roles=("right_foot",), categories=("right_foot",))
    body = _first_track(
        state_tracks,
        roles=("base", "root", "pelvis", "center"),
        categories=("center",),
    )
    left_eef = _first_track(
        state_tracks,
        roles=("left_eef", "left_hand", "left_wrist"),
        categories=("left_eef",),
    )
    right_eef = _first_track(
        state_tracks,
        roles=("right_eef", "right_hand", "right_wrist"),
        categories=("right_eef",),
    )
    bilateral = (
        (left_foot, right_foot)
        if left_foot is not None and right_foot is not None
        else (left_eef, right_eef)
        if left_eef is not None and right_eef is not None
        else None
    )
    source_from_robot, heading_kind = _support_basis(
        body=body,
        bilateral=bilateral,
        coordinate_spec=spec,
    )

    feet = tuple(track for track in (left_foot, right_foot) if track is not None)
    if feet:
        up = np.asarray(spec.up, dtype=np.float64)
        support_height = float(np.mean([np.dot(_first_position(track), up) for track in feet]))
        if body is not None:
            body_position = _first_position(body)
            origin = body_position + (support_height - np.dot(body_position, up)) * up
            contact_odometry = body.orientation_format == "support_contact_odometry"
            model_feet = any(
                foot.orientation_format in {"forward_kinematics", "measured_root_pose"}
                for foot in feet
            )
            return _support_frame(
                origin,
                source_from_robot=source_from_robot,
                meters_per_source_unit=spec.meters_per_unit,
                kind="estimated_robot_support" if contact_odometry else "robot_support",
                label=(
                    "首帧支撑面 · 根轨迹由足端接触估计"
                    if contact_odometry
                    else "首帧实测根位姿与模型足端支撑面"
                    if model_feet
                    else "首帧根部与足端支撑面"
                ),
                origin_quality=(
                    "kinematic_estimate"
                    if contact_odometry
                    else "hybrid_measured"
                    if model_feet
                    else "measured"
                ),
                heading_kind=heading_kind,
                coordinate_explicit=spec.explicit,
                tracks=(body, *feet),
            )
        support_center = np.mean([_first_position(track) for track in feet], axis=0)
        support_center += (support_height - np.dot(support_center, up)) * up
        return _support_frame(
            support_center,
            source_from_robot=source_from_robot,
            meters_per_source_unit=spec.meters_per_unit,
            kind="foot_support_estimate",
            label="首帧足端支撑中心（缺少根部）",
            origin_quality="local_estimate",
            heading_kind=heading_kind,
            coordinate_explicit=spec.explicit,
            tracks=feet,
        )

    if body is not None:
        up = np.asarray(spec.up, dtype=np.float64)
        body_position = _first_position(body)
        body_position = body_position - np.dot(body_position, up) * up
        return _support_frame(
            body_position,
            source_from_robot=source_from_robot,
            meters_per_source_unit=spec.meters_per_unit,
            kind="base_support",
            label="首帧根部在源坐标 Z=0 支撑面上的投影",
            origin_quality="support_assumed",
            heading_kind=heading_kind,
            coordinate_explicit=spec.explicit,
            tracks=(body,),
        )

    if bilateral is not None:
        midpoint = (_first_position(bilateral[0]) + _first_position(bilateral[1])) / 2.0
        up = np.asarray(spec.up, dtype=np.float64)
        midpoint = midpoint - np.dot(midpoint, up) * up
        return _support_frame(
            midpoint,
            source_from_robot=source_from_robot,
            meters_per_source_unit=spec.meters_per_unit,
            kind="bilateral_local_support",
            label="首帧双末端中心的局部支撑估计",
            origin_quality="local_estimate",
            heading_kind=heading_kind,
            coordinate_explicit=spec.explicit,
            tracks=bilateral,
        )

    fallback = state_tracks[0] if state_tracks else next(
        (track for track in trajectories if track.positions),
        None,
    )
    if fallback is not None:
        up = np.asarray(spec.up, dtype=np.float64)
        position = _first_position(fallback)
        position = position - np.dot(position, up) * up
        return _support_frame(
            position,
            source_from_robot=source_from_robot,
            meters_per_source_unit=spec.meters_per_unit,
            kind="single_track_local_support",
            label="首帧空间锚点的局部支撑估计",
            origin_quality="local_estimate",
            heading_kind=heading_kind,
            coordinate_explicit=spec.explicit,
            tracks=(fallback,),
        )
    return SupportFrame(
        source_origin=(0.0, 0.0, 0.0),
        source_from_robot=_basis_tuple(spec.source_from_flu),
        meters_per_source_unit=spec.meters_per_unit,
        kind="native_assumption",
        label="源坐标原点（无空间锚点）",
        origin_quality="unavailable",
        motion_quality="unavailable",
        heading_quality="declared" if spec.explicit else "axis_assumed",
        scale_quality="declared" if spec.explicit else "assumed",
    )


def _first_track(
    tracks: list[TrajectoryChannel],
    *,
    roles: tuple[str, ...],
    categories: tuple[str, ...],
) -> TrajectoryChannel | None:
    for role in roles:
        match = next((track for track in tracks if track.role == role), None)
        if match is not None:
            return match
    for category in categories:
        match = next((track for track in tracks if track.category == category), None)
        if match is not None:
            return match
    return None


def _first_position(track: TrajectoryChannel) -> np.ndarray:
    return np.asarray(track.positions[0], dtype=np.float64)


def _support_basis(
    *,
    body: TrajectoryChannel | None,
    bilateral: tuple[TrajectoryChannel, TrajectoryChannel] | None,
    coordinate_spec: SourceCoordinateSpec,
) -> tuple[np.ndarray, str]:
    up = np.asarray(coordinate_spec.up, dtype=np.float64)
    if body is not None:
        if body.directions and body.orientation_format != "none":
            forward = _horizontal_unit(np.asarray(body.directions[0], dtype=np.float64), up)
            if forward is not None:
                if body.orientation_format == "support_contact_odometry":
                    heading_kind = "kinematic_estimate"
                elif body.orientation_format == "fixed_base_forward_kinematics":
                    heading_kind = "model_geometry"
                else:
                    heading_kind = "body_direction"
                return _basis_from_forward(forward, up), heading_kind
        positions = np.asarray(body.positions, dtype=np.float64)
        if len(positions) > 1:
            displacements = positions[1:] - positions[0]
            for displacement in displacements:
                forward = _horizontal_unit(displacement, up)
                if forward is not None:
                    return _basis_from_forward(forward, up), "body_motion"
    if bilateral is not None:
        left = _first_position(bilateral[0])
        right = _first_position(bilateral[1])
        left_axis = _horizontal_unit(left - right, up)
        if left_axis is not None:
            forward = np.cross(left_axis, up)
            return _basis_from_forward(forward, up), "bilateral_geometry"
    return (
        coordinate_spec.source_from_flu,
        "source_convention" if coordinate_spec.explicit else "source_axis",
    )


def _horizontal_unit(value: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    horizontal = np.asarray(value, dtype=np.float64) - np.dot(value, up) * up
    norm = float(np.linalg.norm(horizontal))
    return horizontal / norm if norm > 1e-6 else None


def _basis_from_forward(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = np.asarray(forward, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    return np.column_stack([forward, left, up])


def _basis_tuple(value: np.ndarray) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    rounded = np.asarray(value, dtype=np.float64).round(6)
    return tuple(tuple(float(item) for item in row) for row in rounded)


def _support_frame(
    source_origin: np.ndarray,
    *,
    source_from_robot: np.ndarray,
    meters_per_source_unit: float,
    kind: str,
    label: str,
    origin_quality: str,
    heading_kind: str,
    coordinate_explicit: bool,
    tracks: tuple[TrajectoryChannel, ...],
) -> SupportFrame:
    rounded_origin = np.asarray(source_origin, dtype=np.float64).round(6)
    rounded_basis = np.asarray(source_from_robot, dtype=np.float64).round(6)
    return SupportFrame(
        source_origin=tuple(float(value) for value in rounded_origin),
        source_from_robot=_basis_tuple(rounded_basis),
        meters_per_source_unit=float(meters_per_source_unit),
        kind=kind,
        label=label,
        origin_quality=origin_quality,
        motion_quality=_motion_quality(tracks),
        heading_quality={
            "body_direction": "measured",
            "kinematic_estimate": "kinematic_estimate",
            "model_geometry": "model_derived",
            "body_motion": "motion_estimate",
            "bilateral_geometry": "geometry_estimate",
            "source_convention": "declared",
            "source_axis": "axis_assumed",
        }[heading_kind],
        scale_quality=(
            "declared"
            if coordinate_explicit
            else "model_derived"
            if any(
                track.orientation_format
                in {
                    "forward_kinematics",
                    "fixed_base_forward_kinematics",
                    "support_contact_odometry",
                    "measured_root_pose",
                }
                for track in tracks
            )
            else "assumed"
        ),
        source_track_ids=tuple(track.id for track in tracks),
    )


def _motion_quality(tracks: tuple[TrajectoryChannel, ...]) -> str:
    formats = {track.orientation_format for track in tracks}
    if "support_contact_odometry" in formats:
        return "kinematic_estimate"
    if "measured_root_pose" in formats or formats & {
        "quat_xyzw",
        "quat_wxyz",
        "rotvec",
        "yaw",
        "yaw_deg",
        "euler_xyz",
    }:
        return "measured"
    if any(
        len(track.positions) > 1
        and not np.allclose(track.positions[0], track.positions[-1], atol=1e-8)
        for track in tracks
    ):
        return "observed"
    return "unavailable"


@dataclass(frozen=True)
class FieldMapping:
    key: str
    kind: str = "auto"
    label: str = ""
    role: str = ""
    source_type: str = ""
    category: str = ""
    comparison_group: str = ""
    position_indices: tuple[int, int, int] | None = None
    orientation_format: str = "auto"
    orientation_indices: tuple[int, ...] | None = None
    dimension_labels: tuple[str, ...] = ()
    absolute: bool | None = None


def normalize_format_spec(value: dict[str, Any] | None) -> dict[str, FieldMapping]:
    if not value:
        return {}
    if "fields" in value or "coordinate_frame" in value or "cameras" in value:
        unknown = sorted(set(value) - {"fields", "coordinate_frame", "cameras"})
        if unknown:
            raise ValueError(f"Unknown Trajectory Studio format spec fields: {unknown}")
        raw_fields = value.get("fields") or {}
    else:
        raw_fields = value
    if not isinstance(raw_fields, dict):
        raise ValueError("Trajectory Studio format spec must contain a mapping named 'fields'")
    result: dict[str, FieldMapping] = {}
    for key, raw in raw_fields.items():
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Trajectory Studio field mapping for {key!r} must be a mapping")
        position_indices = raw.get("position_indices")
        orientation_indices = raw.get("orientation_indices")
        dimension_labels = raw.get("dimension_labels")
        kind = _strict_string(raw, "kind", "auto", field=str(key)).lower()
        orientation_format = _strict_string(
            raw, "orientation_format", "auto", field=str(key)
        ).lower()
        if kind not in _FIELD_KINDS:
            raise ValueError(f"{key}.kind must be one of {sorted(_FIELD_KINDS)}")
        if orientation_format not in _ORIENTATION_FORMATS:
            raise ValueError(
                f"{key}.orientation_format must be one of {sorted(_ORIENTATION_FORMATS)}"
            )
        source_type = _strict_string(raw, "source_type", "", field=str(key)).lower()
        category = _strict_string(raw, "category", "", field=str(key)).lower()
        if source_type not in _SOURCE_TYPES:
            raise ValueError(f"{key}.source_type must be one of {sorted(_SOURCE_TYPES - {''})}")
        if category not in _TRAJECTORY_CATEGORIES:
            raise ValueError(
                f"{key}.category must be one of {sorted(_TRAJECTORY_CATEGORIES - {''})}"
            )
        absolute = raw.get("absolute")
        if absolute is not None and not isinstance(absolute, bool):
            raise ValueError(f"{key}.absolute must be a boolean")
        result[str(key)] = FieldMapping(
            key=str(key),
            kind=kind,
            label=_strict_string(raw, "label", "", field=str(key)),
            role=_strict_string(raw, "role", "", field=str(key)).lower(),
            source_type=source_type,
            category=category,
            comparison_group=_strict_string(
                raw, "comparison_group", "", field=str(key)
            ),
            position_indices=(
                _strict_indices(position_indices, field=f"{key}.position_indices")
                if position_indices is not None
                else None
            ),
            orientation_format=orientation_format,
            orientation_indices=(
                _strict_indices(orientation_indices, field=f"{key}.orientation_indices")
                if orientation_indices is not None
                else None
            ),
            dimension_labels=(
                _strict_labels(dimension_labels, field=f"{key}.dimension_labels")
                if dimension_labels is not None
                else ()
            ),
            absolute=absolute,
        )
        if result[str(key)].position_indices is not None and len(result[str(key)].position_indices) != 3:
            raise ValueError(f"{key}.position_indices must contain exactly three indices")
    return result


def normalize_coordinate_spec(value: dict[str, Any] | None) -> SourceCoordinateSpec:
    if not value or "coordinate_frame" not in value:
        return SourceCoordinateSpec()
    unknown_top_level = sorted(set(value) - {"fields", "coordinate_frame", "cameras"})
    if unknown_top_level:
        raise ValueError(f"Unknown Trajectory Studio format spec fields: {unknown_top_level}")
    raw = value["coordinate_frame"]
    if not isinstance(raw, dict):
        raise ValueError("Trajectory Studio coordinate_frame must be a mapping")
    allowed = {"forward", "left", "up", "meters_per_unit"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown coordinate_frame fields: {unknown}")
    basis_vectors = {
        name: _strict_vector3(raw.get(name), field=f"coordinate_frame.{name}")
        for name in ("forward", "left", "up")
    }
    scale = raw.get("meters_per_unit", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale):
        raise ValueError("coordinate_frame.meters_per_unit must be a finite number")
    if float(scale) <= 0:
        raise ValueError("coordinate_frame.meters_per_unit must be positive")
    basis = np.column_stack([basis_vectors["forward"], basis_vectors["left"], basis_vectors["up"]])
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6) or np.linalg.det(basis) < 0.999999:
        raise ValueError("coordinate_frame forward/left/up must form a right-handed orthonormal basis")
    return SourceCoordinateSpec(
        forward=tuple(float(item) for item in basis_vectors["forward"]),
        left=tuple(float(item) for item in basis_vectors["left"]),
        up=tuple(float(item) for item in basis_vectors["up"]),
        meters_per_unit=float(scale),
        explicit=True,
    )


def _strict_string(raw: dict[str, Any], key: str, default: str, *, field: str) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"{field}.{key} must be a string")
    return value.strip()


def _strict_indices(value: Any, *, field: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value
    ):
        raise ValueError(f"{field} must contain non-negative integers")
    return tuple(value)


def _strict_vector3(value: Any, *, field: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in value
    ):
        raise ValueError(f"{field} must contain exactly three numbers")
    vector = np.asarray(value, dtype=np.float64)
    if not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-6):
        raise ValueError(f"{field} must be a finite unit vector")
    return vector


def _strict_labels(value: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{field} must contain non-empty strings")
    return tuple(item.strip() for item in value)


def camera_features(info: dict[str, Any]) -> list[tuple[str, str]]:
    features = info.get("features") or {}
    result: list[tuple[str, str]] = []
    for key, feature in features.items():
        if not isinstance(feature, dict):
            continue
        kind = str(feature.get("dtype", "")).lower()
        if kind in {"image", "video"}:
            result.append((str(key), kind))
    return result


def infer_task_type(*, robot_type: str, keys: list[str], profile: str = "") -> str:
    text = " ".join([robot_type, profile, *keys]).casefold()
    if any(token in text for token in ("hand", "finger", "whole_body", "humanoid", "g1")):
        return "whole_body"
    if any(
        token in text
        for token in (
            "panda",
            "libero",
            "droid",
            "wam",
            "manip",
            "eef",
            "gripper",
            "arm_joint",
            "arm.joint",
        )
    ):
        return "manipulation"
    return "navigation"


def format_numeric_channels(
    columns: dict[str, np.ndarray],
    *,
    info: dict[str, Any],
    profile: str,
    format_spec: dict[str, FieldMapping] | None = None,
    max_points: int = 2000,
    kinematic_scene: DerivedKinematicScene | None = None,
) -> tuple[list[TrajectoryChannel], list[SignalChannel], list[RawField], str]:
    mappings = format_spec or {}
    robot_type = str(info.get("robot_type") or "unknown")
    features = info.get("features") or {}
    semantic_keys = list(columns)
    for feature in features.values():
        if isinstance(feature, dict):
            semantic_keys.extend(_axis_labels(feature))
    task_type = infer_task_type(robot_type=robot_type, keys=semantic_keys, profile=profile)
    trajectories: list[TrajectoryChannel] = []
    signals: list[SignalChannel] = []
    raw_fields: list[RawField] = []

    for key, raw_array in columns.items():
        arr = _finite_array(raw_array)
        if arr is None or arr.ndim < 1 or arr.shape[0] < 1:
            continue
        feature = features.get(key) if isinstance(features.get(key), dict) else {}
        axis_labels = _axis_labels(feature)
        mapping = mappings.get(key, FieldMapping(key=key))
        if mapping.dimension_labels and arr.ndim == 2 and len(mapping.dimension_labels) != arr.shape[1]:
            raise ValueError(
                f"{key}.dimension_labels has {len(mapping.dimension_labels)} labels for width {arr.shape[1]}"
            )
        display_axis_labels = mapping.dimension_labels or axis_labels
        detected_as = "numeric"

        if arr.ndim == 3 and arr.shape[-1] >= 3 and _is_spatial_key(key, mapping):
            names = _point_names(feature, arr.shape[1])
            trajectory_count = len(trajectories)
            for point_index in range(min(arr.shape[1], 32)):
                label = names[point_index] if point_index < len(names) else f"点 {point_index + 1}"
                role = _infer_role(f"{key}.{label}", robot_type, task_type, mapping)
                if _is_hand_endpoint(role, f"{key}.{label}"):
                    continue
                trajectories.append(
                    _make_trajectory(
                        key=key,
                        channel_id=f"{_channel_id(key)}-{point_index}",
                        label=label,
                        role=role,
                        source_type=_source_type(key, mapping),
                        category=_trajectory_category(role, mapping.category),
                        comparison_group=(
                            f"{mapping.comparison_group}-{point_index}"
                            if mapping.comparison_group
                            else f"{role}-{point_index}"
                        ),
                        positions=arr[:, point_index, :3],
                        directions=None,
                        frame_indices=np.arange(arr.shape[0]),
                        source_shape=arr.shape,
                        position_indices=(0, 1, 2),
                        orientation_format="none",
                        max_points=max_points,
                    )
                )
            if len(trajectories) > trajectory_count:
                detected_as = "trajectory_set"
        elif arr.ndim == 2:
            matrix_trajectories = _trajectories_from_matrix(
                key,
                arr,
                feature=feature,
                mapping=mapping,
                robot_type=robot_type,
                task_type=task_type,
                max_points=max_points,
            )
            if matrix_trajectories:
                trajectories.extend(matrix_trajectories)
                detected_as = "trajectory"

            if mapping.kind != "ignore" and arr.shape[1] > 0 and _is_signal_key(key, mapping):
                signal = _make_signal(
                    key,
                    arr,
                    mapping=mapping,
                    axis_labels=axis_labels,
                    task_type=task_type,
                    robot_type=robot_type,
                    max_points=max_points,
                )
                if signal is not None:
                    signals.append(signal)
                    if detected_as == "numeric":
                        detected_as = "signal"

        raw_fields.append(
            RawField(
                key=key,
                dtype=str(arr.dtype),
                shape=tuple(int(item) for item in arr.shape),
                detected_as=detected_as,
                axis_labels=display_axis_labels,
            )
        )

    _add_pose_control_channels(
        trajectories,
        signals,
        columns=columns,
        max_points=max_points,
    )
    articulations = _add_registered_kinematic_channels(
        trajectories,
        columns=columns,
        features=features,
        robot_type=robot_type,
        max_points=max_points,
        scene=kinematic_scene,
    )
    coherent = _select_coherent_trajectories(trajectories)
    _attach_registered_articulations(
        coherent,
        articulations=articulations,
    )
    _attach_semantic_grippers(
        coherent,
        signals,
        columns=columns,
        features=features,
    )
    return coherent, signals, raw_fields, task_type


def _is_signal_key(key: str, mapping: FieldMapping) -> bool:
    if mapping.kind == "signal":
        return True
    text = key.casefold()
    return not any(token in text for token in ("annotation", "task_description", "task_index"))


def _select_coherent_trajectories(channels: list[TrajectoryChannel]) -> list[TrajectoryChannel]:
    """Keep one coherent coordinate source for each semantic state/action point."""

    preferred: dict[tuple[str, str, str], TrajectoryChannel] = {}
    order: list[tuple[str, str, str]] = []
    for channel in channels:
        group = (channel.source_type, channel.role, channel.comparison_group)
        existing = preferred.get(group)
        if existing is None:
            preferred[group] = channel
            order.append(group)
        elif _spatial_source_rank(channel.key) > _spatial_source_rank(existing.key):
            preferred[group] = channel

    unique: list[TrajectoryChannel] = []
    for group in order:
        channel = preferred[group]
        positions = np.asarray(channel.positions, dtype=np.float64)
        duplicate = any(
            channel.source_type == existing.source_type
            and channel.category == existing.category
            and positions.shape == np.asarray(existing.positions).shape
            and np.allclose(positions, np.asarray(existing.positions), atol=1e-6, rtol=1e-6)
            for existing in unique
        )
        if not duplicate:
            unique.append(channel)
    return unique


def _spatial_source_rank(key: str) -> int:
    text = key.casefold()
    if any(token in text for token in ("world_pose", "sim_pose", "global_pose")):
        return 3
    if any(token in text for token in ("pose", "position", "kinematic", ".fk")):
        return 2
    return 1


def _finite_array(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if not np.issubdtype(arr.dtype, np.number):
        return None
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _axis_labels(feature: dict[str, Any]) -> tuple[str, ...]:
    return feature_axis_labels(feature)


def _point_names(feature: dict[str, Any], count: int) -> list[str]:
    labels = _axis_labels(feature)
    if len(labels) == count:
        return list(labels)
    return []


def _channel_id(key: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", key.casefold()).strip("-")
    return value or "channel"


def _label_for_key(key: str) -> str:
    replacements = {
        "observation.": "",
        "state": "状态",
        "actions": "动作",
        "action": "动作",
        "left": "左",
        "right": "右",
        "wrist": "腕部",
        "hand": "手部",
        "finger": "指尖",
        "eef": "末端",
        "base": "机体中心",
        "root": "根节点",
        "pelvis": "骨盆",
        "head": "头部",
    }
    label = key.casefold()
    for source, target in replacements.items():
        label = label.replace(source, target)
    label = label.replace("_", " ").replace(".", " ").strip()
    return label or key


def _is_spatial_key(key: str, mapping: FieldMapping) -> bool:
    if mapping.kind == "trajectory":
        return True
    if mapping.kind in {"ignore", "signal", "camera"}:
        return False
    text = key.casefold()
    return any(token in text for token in ("pose", "position", "keypoint", "landmark", "hand", "finger"))


def _infer_role(key: str, robot_type: str, task_type: str, mapping: FieldMapping) -> str:
    if mapping.role:
        return mapping.role
    text = key.casefold()
    for role, tokens in _POSITION_ROLES.items():
        if all(token in text for token in tokens):
            return role
    if task_type == "manipulation" and any(token in text for token in ("state", "pose")):
        return "eef"
    if task_type == "navigation" and any(token in text for token in ("state", "pose", "position")):
        return "base"
    if "action" in text and task_type == "navigation":
        return "planned"
    return "other"


def _source_type(key: str, mapping: FieldMapping) -> str:
    if mapping.source_type:
        return mapping.source_type
    text = f"{key} {mapping.role}".casefold()
    return "action" if any(token in text for token in ("action", "command", "target", "planned")) else "state"


def _trajectory_category(role: str, override: str = "") -> str:
    if override:
        return override
    if "gripper" in role:
        return "gripper"
    if role == "left_foot":
        return "left_foot"
    if role == "right_foot":
        return "right_foot"
    if role.startswith("left_"):
        return "left_eef"
    if role.startswith("right_"):
        return "right_eef"
    if role in {"eef", "hand", "wrist"}:
        return "eef"
    if role in {"base", "root", "pelvis", "center"}:
        return "center"
    if role == "planned":
        return "planned"
    if role == "object":
        return "object"
    return "other"


def _trajectory_label(key: str, mapping: FieldMapping, role: str) -> str:
    if mapping.label:
        return mapping.label
    label = _label_for_key(key)
    if role == "eef" and label == "状态":
        return "末端状态"
    return label


def _add_pose_control_channels(
    trajectories: list[TrajectoryChannel],
    signals: list[SignalChannel],
    *,
    columns: dict[str, np.ndarray],
    max_points: int,
) -> None:
    state_signal = next(
        (
            signal
            for signal in signals
            if signal.dimension_labels[:6]
            == ["eef_x", "eef_y", "eef_z", "axis_angle_x", "axis_angle_y", "axis_angle_z"]
        ),
        None,
    )
    action_signal = next(
        (
            signal
            for signal in signals
            if signal.dimension_labels[:6]
            == [
                "delta_x",
                "delta_y",
                "delta_z",
                "delta_axis_angle_x",
                "delta_axis_angle_y",
                "delta_axis_angle_z",
            ]
        ),
        None,
    )
    if state_signal is None or action_signal is None:
        return
    state = np.asarray(columns[state_signal.key], dtype=np.float64)
    action = np.asarray(columns[action_signal.key], dtype=np.float64)
    if state.ndim != 2 or action.ndim != 2 or state.shape[1] < 8 or action.shape[1] < 7:
        return
    count = min(len(state), len(action))
    state = state[:count]
    action = action[:count]
    frame_indices = np.arange(count, dtype=np.int64)
    eef_position = state[:, :3]
    eef_rotation = Rotation.from_rotvec(state[:, 3:6])
    gripper_axis = eef_rotation.apply(np.array([0.0, 1.0, 0.0]))
    left_qpos = state[:, 6]
    right_qpos = state[:, 7]
    gripper_opening = np.abs(left_qpos) + np.abs(right_qpos)
    opening_fraction = np.clip((1.0 - action[:, 6]) / 2.0, 0.0, 1.0)
    target_opening = 2.0 * _PANDA_FINGER_RANGE_M * opening_fraction

    state_trajectory_index = next(
        (
            index
            for index, trajectory in enumerate(trajectories)
            if trajectory.key == state_signal.key
            and trajectory.source_type == "state"
            and trajectory.category == "eef"
        ),
        None,
    )
    if state_trajectory_index is not None:
        state_frames = np.asarray(
            trajectories[state_trajectory_index].frame_indices, dtype=np.int64
        )
        trajectories[state_trajectory_index] = replace(
            trajectories[state_trajectory_index],
            label="末端 / 夹爪中心状态",
            gripper_openings=gripper_opening[state_frames].round(6).tolist(),
            gripper_axes=gripper_axis[state_frames].round(6).tolist(),
            gripper_opening_unit="m",
            gripper_opening_quality="control_contract",
        )

    action_position = eef_position + action[:, :3] * _OSC_POSITION_SCALE_M
    action_rotation = Rotation.from_rotvec(
        action[:, 3:6] * _OSC_ROTATION_SCALE_RAD
    ) * eef_rotation
    action_directions = action_rotation.apply(np.array([1.0, 0.0, 0.0]))
    action_gripper_axis = action_rotation.apply(np.array([0.0, 1.0, 0.0]))
    trajectories.append(
        _make_trajectory(
            key=f"{action_signal.key}.eef_target",
            channel_id="action-eef-target",
            label="末端 / 夹爪中心动作目标",
            role="eef",
            source_type="action",
            category="eef",
            comparison_group="eef",
            positions=action_position,
            directions=action_directions,
            frame_indices=frame_indices,
            source_shape=action.shape,
            position_indices=(0, 1, 2),
            orientation_format="osc_delta_rotvec",
            max_points=max_points,
            gripper_openings=target_opening,
            gripper_axes=action_gripper_axis,
            gripper_opening_unit="m",
            gripper_opening_quality="control_contract",
            line_style="dashed",
        )
    )

    observed_response = np.zeros((count, 7), dtype=np.float64)
    if count > 1:
        observed_response[:-1, :3] = np.diff(eef_position, axis=0) / _OSC_POSITION_SCALE_M
        world_rotation_delta = (eef_rotation[1:] * eef_rotation[:-1].inv()).as_rotvec()
        observed_response[:-1, 3:6] = world_rotation_delta / _OSC_ROTATION_SCALE_RAD
        observed_response[-1, :6] = observed_response[-2, :6]
    opening = np.abs(left_qpos) + np.abs(right_qpos)
    max_opening = _PANDA_FINGER_RANGE_M * 2.0
    observed_response[:, 6] = 1.0 - 2.0 * np.clip(opening / max_opening, 0.0, 1.0)
    signals.append(
        SignalChannel(
            id="signal-observed-response",
            key="studio.observed_response",
            label="状态响应",
            values=observed_response.round(6).tolist(),
            frame_indices=frame_indices.tolist(),
            dimension_labels=[
                "response_delta_x",
                "response_delta_y",
                "response_delta_z",
                "response_delta_axis_angle_x",
                "response_delta_axis_angle_y",
                "response_delta_axis_angle_z",
                "response_gripper_command",
            ],
            source_shape=observed_response.shape,
        )
    )


def _add_registered_kinematic_channels(
    trajectories: list[TrajectoryChannel],
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
    robot_type: str,
    max_points: int,
    scene: DerivedKinematicScene | None = None,
) -> tuple[DerivedArticulation, ...]:
    existing = {
        (track.source_type, track.role, track.comparison_group)
        for track in trajectories
    }
    scene = scene or derive_kinematic_scene(
        columns, features=features, robot_type=robot_type
    )
    for derived in scene.trajectories:
        identity = (derived.source_type, derived.role, derived.comparison_group)
        if identity in existing:
            continue
        frame_indices = np.arange(len(derived.positions), dtype=np.int64)
        trajectories.append(
            _make_trajectory(
                key=derived.key,
                channel_id=derived.id,
                label=derived.label,
                role=derived.role,
                source_type=derived.source_type,
                category=derived.category,
                comparison_group=derived.comparison_group,
                positions=derived.positions,
                directions=derived.directions,
                frame_indices=frame_indices,
                source_shape=derived.source_shape,
                position_indices=(0, 1, 2),
                orientation_format=derived.orientation_format,
                max_points=max_points,
                gripper_axes=derived.gripper_axes,
                line_style=derived.line_style,
            )
        )
        existing.add(identity)
    return scene.articulations


def _attach_registered_articulations(
    trajectories: list[TrajectoryChannel],
    *,
    articulations: tuple[DerivedArticulation, ...],
) -> None:
    for articulation in articulations:
        track_index = next(
            (
                index
                for index, track in enumerate(trajectories)
                if track.source_type == articulation.source_type
                and track.role in articulation.anchor_roles
            ),
            None,
        )
        if track_index is None:
            continue
        track = trajectories[track_index]
        source_frames = np.asarray(track.frame_indices, dtype=np.int64)
        usable = source_frames[source_frames < len(articulation.points)]
        if len(usable) != len(source_frames):
            continue
        new_points = np.asarray(articulation.points[usable], dtype=np.float64)
        combined_points, combined_edges, combined_labels = _merge_articulation(
            existing_points=np.asarray(
                track.articulation_points,
                dtype=np.float64,
            ),
            existing_edges=track.articulation_edges,
            existing_labels=track.articulation_labels,
            new_points=new_points,
            new_edges=articulation.edges,
            new_labels=articulation.labels,
        )
        trajectories[track_index] = replace(
            track,
            articulation_points=combined_points.round(6).tolist(),
            articulation_edges=combined_edges,
            articulation_labels=combined_labels,
            articulation_attachment_roles=sorted(
                set(track.articulation_attachment_roles).union(articulation.anchor_roles)
            ),
        )


def _merge_articulation(
    *,
    existing_points: np.ndarray,
    existing_edges: list[list[int]],
    existing_labels: list[str],
    new_points: np.ndarray,
    new_edges: tuple[tuple[int, int], ...],
    new_labels: tuple[str, ...],
) -> tuple[np.ndarray, list[list[int]], list[str]]:
    if existing_points.size == 0:
        return new_points, [list(edge) for edge in new_edges], list(new_labels)
    point_series = [existing_points[:, index] for index in range(existing_points.shape[1])]
    labels = list(existing_labels)
    index_map: dict[int, int] = {}
    for new_index in range(new_points.shape[1]):
        match = next(
            (
                index
                for index, values in enumerate(point_series)
                if np.allclose(values, new_points[:, new_index], atol=1e-6)
            ),
            None,
        )
        if match is None:
            match = len(point_series)
            point_series.append(new_points[:, new_index])
            labels.append(new_labels[new_index])
        index_map[new_index] = match
    edges = [list(edge) for edge in existing_edges]
    known_edges = {tuple(edge) for edge in edges}
    for start, end in new_edges:
        remapped = (index_map[start], index_map[end])
        if remapped[0] != remapped[1] and remapped not in known_edges:
            edges.append(list(remapped))
            known_edges.add(remapped)
    return np.stack(point_series, axis=1), edges, labels


@dataclass(frozen=True)
class _GripperSeries:
    side: str
    source_type: str
    values: np.ndarray
    unit: str
    quality: str
    priority: int
    signal_key: str
    dimension: int


def _attach_semantic_grippers(
    trajectories: list[TrajectoryChannel],
    signals: list[SignalChannel],
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> None:
    """Attach source-neutral gripper scalars to same-side EEF tracks."""

    candidates = _explicit_gripper_series(signals, columns=columns)
    inferred, replacements = _structural_gripper_series(
        signals,
        columns=columns,
        features=features,
    )
    candidates.extend(inferred)
    for signal_index, dimensions in replacements.items():
        signals[signal_index] = replace(signals[signal_index], dimension_labels=dimensions)

    selected: dict[tuple[str, str], _GripperSeries] = {}
    for candidate in candidates:
        identity = (candidate.source_type, candidate.side)
        if identity not in selected or candidate.priority > selected[identity].priority:
            selected[identity] = candidate

    for track_index, track in enumerate(trajectories):
        if track.gripper_openings:
            continue
        side = _role_side(track.role)
        candidate = selected.get((track.source_type, side))
        if candidate is None and side == "center":
            candidate = selected.get((track.source_type, "center"))
        if candidate is None:
            continue
        frames = np.asarray(track.frame_indices, dtype=np.int64)
        if len(frames) == 0 or int(frames.max()) >= len(candidate.values):
            continue
        axis = _gripper_axis_for_track(
            track,
            columns=columns,
            features=features,
        )
        if axis is None or len(axis) != len(frames):
            continue
        trajectories[track_index] = replace(
            track,
            label=_gripper_track_label(track),
            gripper_openings=candidate.values[frames].round(6).tolist(),
            gripper_axes=axis.round(6).tolist(),
            gripper_opening_unit=candidate.unit,
            gripper_opening_quality=candidate.quality,
        )


def _explicit_gripper_series(
    signals: list[SignalChannel],
    *,
    columns: dict[str, np.ndarray],
) -> list[_GripperSeries]:
    result: list[_GripperSeries] = []
    for signal in signals:
        values = np.asarray(columns.get(signal.key, ()), dtype=np.float64)
        if values.ndim != 2:
            continue
        for dimension, raw_label in enumerate(signal.dimension_labels):
            label = raw_label.casefold()
            if not _is_opening_label(label) or dimension >= values.shape[1]:
                continue
            unit, quality, priority, opening = _normalize_gripper_values(
                values[:, dimension],
                label=label,
            )
            result.append(
                _GripperSeries(
                    side=_semantic_side(label),
                    source_type=_source_type(signal.key, FieldMapping(key=signal.key)),
                    values=opening,
                    unit=unit,
                    quality=quality,
                    priority=priority,
                    signal_key=signal.key,
                    dimension=dimension,
                )
            )
    return result


def _structural_gripper_series(
    signals: list[SignalChannel],
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> tuple[list[_GripperSeries], dict[int, list[str]]]:
    result: list[_GripperSeries] = []
    replacements: dict[int, list[str]] = {}
    for signal_index, signal in enumerate(signals):
        labels = feature_axis_labels(features.get(signal.key))
        values = np.asarray(columns.get(signal.key, ()), dtype=np.float64)
        if values.ndim != 2 or len(labels) != values.shape[1]:
            continue
        dimensions = list(signal.dimension_labels)
        for side in ("left", "right"):
            indexed = []
            for dimension, label in enumerate(labels):
                lowered = label.casefold()
                match = re.search(r"(?:^|[._])joint[_-]?(\d+)$", lowered)
                if (
                    match is not None
                    and side in lowered
                    and "arm" in lowered
                ):
                    indexed.append((int(match.group(1)), dimension))
            indexed.sort()
            if len(indexed) != 7 or [item[0] for item in indexed] not in [
                list(range(7)),
                list(range(1, 8)),
            ]:
                continue
            dimension = indexed[-1][1]
            gripper = values[:, dimension]
            arm = values[:, [item[1] for item in indexed[:-1]]]
            if (
                float(np.nanmin(gripper)) < -0.01
                or float(np.nanmax(np.abs(gripper))) > 0.2
                or float(np.nanmax(np.abs(arm))) < 0.2
            ):
                continue
            opening = _range_normalize(gripper)
            dimensions[dimension] = f"{side}_gripper_opening_inferred"
            result.append(
                _GripperSeries(
                    side=side,
                    source_type=_source_type(signal.key, FieldMapping(key=signal.key)),
                    values=opening,
                    unit="normalized",
                    quality="structure_inferred",
                    priority=10,
                    signal_key=signal.key,
                    dimension=dimension,
                )
            )
        if dimensions != signal.dimension_labels:
            replacements[signal_index] = dimensions
    return result, replacements


def _is_opening_label(label: str) -> bool:
    if any(token in label for token in ("mode", "activity", "effort", "torque", "velocity")):
        return False
    has_gripper = any(token in label for token in ("gripper", "grip", "jaw"))
    has_opening = any(token in label for token in ("open", "width", "aperture", "qpos"))
    return has_gripper and has_opening


def _normalize_gripper_values(
    values: np.ndarray,
    *,
    label: str,
) -> tuple[str, str, int, np.ndarray]:
    clean = np.nan_to_num(np.asarray(values, dtype=np.float64))
    if re.search(r"(?:^|[_./])(?:m|meter|meters)$", label) or "width_m" in label:
        return "m", "metadata_semantic", 40, np.clip(np.abs(clean), 0.0, None)
    if any(token in label for token in ("scale", "normalized", "fraction", "percent")):
        normalized = clean / 100.0 if "percent" in label and np.nanmax(clean) > 1.0 else clean
        return "normalized", "metadata_semantic", 30, np.clip(normalized, 0.0, 1.0)
    if "open" in label or "aperture" in label or "width" in label:
        if float(np.nanmin(clean)) >= 0.0 and float(np.nanmax(clean)) <= 1.0:
            return "normalized", "metadata_semantic", 25, np.clip(clean, 0.0, 1.0)
        return "normalized", "range_normalized", 20, _range_normalize(clean)
    return "normalized", "range_normalized", 15, _range_normalize(np.abs(clean))


def _range_normalize(values: np.ndarray) -> np.ndarray:
    low = float(np.nanmin(values))
    high = float(np.nanmax(values))
    if high - low < 1e-8:
        return np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.clip((np.asarray(values, dtype=np.float64) - low) / (high - low), 0.0, 1.0)


def _semantic_side(label: str) -> str:
    if "left" in label:
        return "left"
    if "right" in label:
        return "right"
    return "center"


def _role_side(role: str) -> str:
    if role.startswith("left_"):
        return "left"
    if role.startswith("right_"):
        return "right"
    return "center"


def _gripper_track_label(track: TrajectoryChannel) -> str:
    suffix = "状态" if track.source_type == "state" else "动作目标"
    side = "左" if track.role.startswith("left_") else "右" if track.role.startswith("right_") else ""
    return f"{side}末端 / 夹爪中心{suffix}"


def _gripper_axis_for_track(
    track: TrajectoryChannel,
    *,
    columns: dict[str, np.ndarray],
    features: dict[str, Any],
) -> np.ndarray | None:
    frames = np.asarray(track.frame_indices, dtype=np.int64)
    if track.gripper_axes:
        axes = np.asarray(track.gripper_axes, dtype=np.float64)
        if len(axes) == len(frames):
            return axes
    values = np.asarray(columns.get(track.key, ()), dtype=np.float64)
    if values.ndim == 2:
        rotation, _ = _rotation_for_named_group(
            values,
            axis_labels=feature_axis_labels(features.get(track.key)),
            prefix=track.role,
        )
        if rotation is not None and int(frames.max()) < len(values):
            return rotation.apply(np.array([0.0, 1.0, 0.0]))[frames]
    if track.directions:
        forward = np.asarray(track.directions, dtype=np.float64)
        reference = np.repeat(np.asarray([[0.0, 0.0, 1.0]]), len(forward), axis=0)
        parallel = np.abs(np.sum(forward * reference, axis=1)) > 0.95
        reference[parallel] = [0.0, 1.0, 0.0]
        lateral = np.cross(reference, forward)
        norms = np.linalg.norm(lateral, axis=1, keepdims=True)
        if np.all(norms > 1e-8):
            return lateral / norms
    return None


def _position_indices(axis_labels: tuple[str, ...], mapping: FieldMapping, width: int) -> tuple[int, int, int] | None:
    if mapping.position_indices is not None:
        if max(mapping.position_indices) >= width:
            raise ValueError(f"{mapping.key}.position_indices exceed field width {width}")
        return mapping.position_indices
    lowered = tuple(item.casefold() for item in axis_labels)

    def find(candidates: tuple[str, ...]) -> int | None:
        return next((idx for idx, name in enumerate(lowered) if name in candidates), None)

    found = (find(_X_NAMES), find(_Y_NAMES), find(_Z_NAMES))
    if all(index is not None for index in found):
        return tuple(int(index) for index in found)  # type: ignore[arg-type]
    if len(axis_labels) == width:
        return None
    return (0, 1, 2) if width >= 3 else None


def _named_position_groups(axis_labels: tuple[str, ...]) -> list[tuple[str, tuple[int, int, int]]]:
    components: dict[str, dict[str, int]] = {}
    for index, raw_label in enumerate(axis_labels):
        label = raw_label.casefold()
        match = re.match(r"^(.*?)(?:_pos|_position)_([xyz])(?:_[a-z]+)?$", label)
        if match is None:
            continue
        prefix = match.group(1).strip("_")
        components.setdefault(prefix, {})[match.group(2)] = index
    return [
        (prefix, (axes["x"], axes["y"], axes["z"]))
        for prefix, axes in components.items()
        if all(axis in axes for axis in "xyz")
    ]


def _is_absolute_position(key: str, mapping: FieldMapping, task_type: str) -> bool:
    if mapping.absolute is not None:
        return mapping.absolute
    text = key.casefold()
    if any(token in text for token in ("delta", "velocity", "vel", "effort", "torque")):
        return False
    if "action" in text and task_type != "navigation":
        return False
    return any(
        token in text
        for token in ("state", "pose", "position", "location", "keypoint", "landmark", "action")
    )


def _trajectories_from_matrix(
    key: str,
    arr: np.ndarray,
    *,
    feature: dict[str, Any],
    mapping: FieldMapping,
    robot_type: str,
    task_type: str,
    max_points: int,
) -> list[TrajectoryChannel]:
    if mapping.kind in {"ignore", "signal", "camera"}:
        return []
    axis_labels = _axis_labels(feature)
    named_groups = _named_position_groups(axis_labels) if mapping.position_indices is None else []
    if named_groups and not any(
        token in f"{key} {' '.join(axis_labels)}".casefold()
        for token in ("delta", "velocity", "vel", "effort", "torque")
    ):
        source_type = _source_type(key, mapping)
        trajectories = []
        for prefix, position_indices in named_groups:
            role = _infer_role(f"{key}.{prefix}", robot_type, task_type, mapping)
            if _is_hand_endpoint(role, f"{key}.{prefix}"):
                continue
            directions, orientation_format = _directions_for_named_group(
                arr, axis_labels=axis_labels, prefix=prefix
            )
            trajectories.append(
                _make_trajectory(
                    key=key,
                    channel_id=f"{_channel_id(key)}-{_channel_id(prefix)}",
                    label=mapping.label or _label_for_key(prefix),
                    role=role,
                    source_type=source_type,
                    category=_trajectory_category(role, mapping.category),
                    comparison_group=mapping.comparison_group or role,
                    positions=arr[:, list(position_indices)],
                    directions=directions,
                    frame_indices=np.arange(arr.shape[0]),
                    source_shape=arr.shape,
                    position_indices=position_indices,
                    orientation_format=orientation_format,
                    max_points=max_points,
                    line_style="dashed" if source_type == "action" else "solid",
                )
            )
        return trajectories
    if not _is_absolute_position(key, mapping, task_type):
        return []
    position_indices = _position_indices(axis_labels, mapping, arr.shape[1])
    if position_indices is None:
        return []
    role = _infer_role(key, robot_type, task_type, mapping)
    if _is_hand_endpoint(role, key):
        return []
    if mapping.kind == "auto" and role == "other" and not _is_spatial_key(key, mapping):
        return []
    directions, orientation_format = _directions_from_matrix(
        arr,
        axis_labels=axis_labels,
        mapping=mapping,
        task_type=task_type,
        key=key,
    )
    return [_make_trajectory(
        key=key,
        channel_id=_channel_id(key),
        label=_trajectory_label(key, mapping, role),
        role=role,
        source_type=_source_type(key, mapping),
        category=_trajectory_category(role, mapping.category),
        comparison_group=mapping.comparison_group or role,
        positions=arr[:, list(position_indices)],
        directions=directions,
        frame_indices=np.arange(arr.shape[0]),
        source_shape=arr.shape,
        position_indices=position_indices,
        orientation_format=orientation_format,
        max_points=max_points,
    )]


def _is_hand_endpoint(role: str, semantic: str) -> bool:
    text = f"{role} {semantic}".casefold()
    return "fingertip" in text or "finger_tip" in text or "finger endpoint" in text


def _directions_for_named_group(
    arr: np.ndarray,
    *,
    axis_labels: tuple[str, ...],
    prefix: str,
) -> tuple[np.ndarray | None, str]:
    rotation, orientation_format = _rotation_for_named_group(
        arr,
        axis_labels=axis_labels,
        prefix=prefix,
    )
    if rotation is not None:
        return rotation.apply(np.array([1.0, 0.0, 0.0])), orientation_format
    return None, "none"


def _rotation_for_named_group(
    arr: np.ndarray,
    *,
    axis_labels: tuple[str, ...],
    prefix: str,
) -> tuple[Rotation | None, str]:
    lowered = tuple(item.casefold() for item in axis_labels)
    euler_names = tuple(f"{prefix}_rot_euler_{axis}_rad" for axis in "xyz")
    if all(name in lowered for name in euler_names):
        indices = tuple(lowered.index(name) for name in euler_names)
        return Rotation.from_euler("xyz", arr[:, list(indices)]), "euler_xyz"
    robocoin_euler_names = tuple(f"{prefix}_rot_{axis}" for axis in "xyz")
    if all(name in lowered for name in robocoin_euler_names):
        indices = tuple(lowered.index(name) for name in robocoin_euler_names)
        return Rotation.from_euler("xyz", arr[:, list(indices)]), "euler_xyz"
    for order in ("xyzw", "wxyz"):
        names = tuple(f"{prefix}_quat_{axis}" for axis in order)
        if not all(name in lowered for name in names):
            continue
        values = arr[:, [lowered.index(name) for name in names]]
        if order == "wxyz":
            values = values[:, [1, 2, 3, 0]]
        return Rotation.from_quat(values), f"quat_{order}"
    return None, "none"


def _directions_from_matrix(
    arr: np.ndarray,
    *,
    axis_labels: tuple[str, ...],
    mapping: FieldMapping,
    task_type: str,
    key: str,
) -> tuple[np.ndarray | None, str]:
    lowered = tuple(item.casefold() for item in axis_labels)
    fmt = mapping.orientation_format
    indices = mapping.orientation_indices
    if fmt == "auto":
        if all(name in lowered for name in ("qx", "qy", "qz", "qw")):
            fmt = "quat_xyzw"
            indices = tuple(lowered.index(name) for name in ("qx", "qy", "qz", "qw"))
        elif all(name in lowered for name in ("qw", "qx", "qy", "qz")):
            fmt = "quat_wxyz"
            indices = tuple(lowered.index(name) for name in ("qw", "qx", "qy", "qz"))
        elif "yaw" in lowered:
            fmt = "yaw"
            indices = (lowered.index("yaw"),)
        elif arr.shape[1] >= 6 and task_type == "manipulation" and "state" in key.casefold():
            fmt = "rotvec"
            indices = (3, 4, 5)
        else:
            return None, "none"
    if fmt in {"none", ""}:
        return None, "none"
    if indices is None:
        defaults = {"quat_xyzw": (3, 4, 5, 6), "quat_wxyz": (3, 4, 5, 6), "rotvec": (3, 4, 5), "yaw": (3,)}
        indices = defaults.get(fmt)
    if indices is None or max(indices) >= arr.shape[1]:
        return None, "none"
    values = arr[:, list(indices)]
    try:
        if fmt == "quat_xyzw":
            rotation = Rotation.from_quat(values)
        elif fmt == "quat_wxyz":
            rotation = Rotation.from_quat(values[:, [1, 2, 3, 0]])
        elif fmt == "rotvec":
            rotation = Rotation.from_rotvec(values)
        elif fmt == "yaw":
            rotation = Rotation.from_euler("z", values[:, 0])
        elif fmt == "yaw_deg":
            rotation = Rotation.from_euler("z", values[:, 0], degrees=True)
        else:
            return None, "none"
        return rotation.apply(np.array([1.0, 0.0, 0.0])), fmt
    except ValueError:
        return None, "none"


def _sample_indices(length: int, max_points: int) -> np.ndarray:
    if length <= max_points:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, max_points, dtype=np.int64))


def _make_trajectory(
    *,
    key: str,
    channel_id: str,
    label: str,
    role: str,
    source_type: str,
    category: str,
    comparison_group: str,
    positions: np.ndarray,
    directions: np.ndarray | None,
    frame_indices: np.ndarray,
    source_shape: tuple[int, ...],
    position_indices: tuple[int, int, int],
    orientation_format: str,
    max_points: int,
    gripper_openings: np.ndarray | None = None,
    gripper_axes: np.ndarray | None = None,
    gripper_opening_unit: str = "m",
    gripper_opening_quality: str = "unavailable",
    articulation_points: np.ndarray | None = None,
    articulation_edges: tuple[tuple[int, int], ...] = (),
    articulation_labels: tuple[str, ...] = (),
    line_style: str = "solid",
) -> TrajectoryChannel:
    selected = _sample_indices(len(positions), max_points)
    sampled_positions = np.asarray(positions[selected], dtype=np.float64)
    rounded_positions = sampled_positions.round(6)
    sampled_directions = (
        np.asarray(directions[selected], dtype=np.float64).round(6).tolist()
        if directions is not None
        else []
    )
    return TrajectoryChannel(
        id=channel_id,
        key=key,
        label=label,
        role=role,
        source_type=source_type,
        category=category,
        comparison_group=comparison_group or channel_id,
        positions=rounded_positions.tolist(),
        directions=sampled_directions,
        frame_indices=np.asarray(frame_indices[selected], dtype=np.int64).tolist(),
        source_shape=tuple(int(item) for item in source_shape),
        position_indices=position_indices,
        orientation_format=orientation_format,
        gripper_openings=(
            np.asarray(gripper_openings[selected], dtype=np.float64).round(6).tolist()
            if gripper_openings is not None
            else []
        ),
        gripper_axes=(
            np.asarray(gripper_axes[selected], dtype=np.float64).round(6).tolist()
            if gripper_axes is not None
            else []
        ),
        gripper_opening_unit=gripper_opening_unit,
        gripper_opening_quality=gripper_opening_quality,
        articulation_points=(
            np.asarray(articulation_points[selected], dtype=np.float64).round(6).tolist()
            if articulation_points is not None
            else []
        ),
        articulation_edges=[list(edge) for edge in articulation_edges],
        articulation_labels=list(articulation_labels),
        line_style=line_style,
    )


def _make_signal(
    key: str,
    arr: np.ndarray,
    *,
    mapping: FieldMapping,
    axis_labels: tuple[str, ...],
    task_type: str,
    robot_type: str,
    max_points: int,
) -> SignalChannel | None:
    if mapping.kind == "ignore" or arr.shape[1] > 256:
        return None
    width = arr.shape[1]
    selected = _sample_indices(len(arr), max_points)
    if mapping.dimension_labels:
        labels = list(mapping.dimension_labels[:width])
    elif len(axis_labels) == arr.shape[1]:
        labels = list(
            registered_joint_labels(
                robot_type=robot_type,
                axis_labels=axis_labels,
            )[:width]
        )
    else:
        labels = _fallback_dimension_labels(
            key,
            width=width,
            task_type=task_type,
            robot_type=robot_type,
        )
    labels.extend(f"d{index}" for index in range(len(labels), width))
    return SignalChannel(
        id=f"signal-{_channel_id(key)}",
        key=key,
        label=mapping.label or _label_for_key(key),
        values=np.asarray(arr[selected, :width], dtype=np.float64).round(6).tolist(),
        frame_indices=selected.tolist(),
        dimension_labels=labels,
        source_shape=tuple(int(item) for item in arr.shape),
    )


def _fallback_dimension_labels(
    key: str,
    *,
    width: int,
    task_type: str,
    robot_type: str,
) -> list[str]:
    text = key.casefold()
    robot = robot_type.casefold()
    if task_type == "manipulation" and "panda" in robot:
        if "state" in text and width == 8:
            return [
                "eef_x",
                "eef_y",
                "eef_z",
                "axis_angle_x",
                "axis_angle_y",
                "axis_angle_z",
                "left_gripper_qpos",
                "right_gripper_qpos",
            ]
        if "action" in text and width == 7:
            return [
                "delta_x",
                "delta_y",
                "delta_z",
                "delta_axis_angle_x",
                "delta_axis_angle_y",
                "delta_axis_angle_z",
                "gripper_command",
            ]
    return []


__all__ = [
    "FieldMapping",
    "SourceCoordinateSpec",
    "camera_features",
    "canonicalize_support_frame",
    "format_numeric_channels",
    "infer_support_frame",
    "infer_task_type",
    "normalize_coordinate_spec",
    "normalize_format_spec",
]
