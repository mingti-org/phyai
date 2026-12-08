"""Source-neutral camera calibration parsing for Trajectory Studio."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any

import numpy as np

from .contract import CameraCalibration, SupportFrame, TrajectoryChannel
from .kinematics import DerivedCamera
from enactive.data.common.lerobot_metadata import feature_image_size


@dataclass(frozen=True)
class CameraCalibrationSpec:
    key: str
    source_from_camera: tuple[tuple[float, ...], ...] | None = None
    source_from_camera_field: str = ""
    intrinsics: tuple[tuple[float, ...], ...] | None = None
    image_size: tuple[int, int] | None = None
    horizontal_fov_deg: float | None = None
    vertical_fov_deg: float | None = None
    attachment_role: str = ""
    position_quality: str = "unavailable"
    orientation_quality: str = "unavailable"
    fov_quality: str = "unavailable"


def normalize_camera_specs(
    value: dict[str, Any] | None,
    *,
    info: dict[str, Any],
) -> dict[str, CameraCalibrationSpec]:
    """Merge dataset calibration metadata with explicit format-spec overrides."""
    features = info.get("features") or {}
    metadata = info.get("camera_calibrations") or {}
    if metadata and not isinstance(metadata, dict):
        raise ValueError("camera_calibrations metadata must be a mapping")
    raw_specs: dict[str, tuple[dict[str, Any], str]] = {}
    for key, feature in features.items():
        if not isinstance(feature, dict):
            continue
        embedded = feature.get("calibration")
        if isinstance(embedded, dict):
            raw_specs[str(key)] = (embedded, "metadata")
            continue
        direct = {
            name: feature[name]
            for name in (
                "source_from_camera",
                "source_from_camera_field",
                "intrinsics",
                "horizontal_fov_deg",
                "vertical_fov_deg",
                "attachment_role",
            )
            if name in feature
        }
        if direct:
            raw_specs[str(key)] = (direct, "metadata")
    for key, raw in metadata.items():
        if not isinstance(raw, dict):
            raise ValueError(f"camera_calibrations.{key} must be a mapping")
        raw_specs[str(key)] = (raw, "metadata")
    if value and "cameras" in value:
        raw_cameras = value.get("cameras") or {}
        if not isinstance(raw_cameras, dict):
            raise ValueError("Trajectory Studio cameras must be a mapping")
        for key, raw in raw_cameras.items():
            if not isinstance(raw, dict):
                raise ValueError(f"cameras.{key} must be a mapping")
            raw_specs[str(key)] = (raw, "explicit")

    for key, feature in features.items():
        if isinstance(feature, dict) and str(feature.get("dtype", "")).casefold() in {"image", "video"}:
            raw_specs.setdefault(str(key), ({}, "unavailable"))

    result: dict[str, CameraCalibrationSpec] = {}
    for key, (raw, quality) in raw_specs.items():
        if key not in features:
            raise ValueError(f"Camera calibration references unknown image field {key!r}")
        result[key] = _normalize_camera_spec(
            key,
            raw,
            quality=quality,
            feature=features.get(key) or {},
        )
    return result


def build_camera_calibration(
    spec: CameraCalibrationSpec,
    *,
    columns: dict[str, np.ndarray],
    support_frame: SupportFrame,
    frame_count: int,
) -> CameraCalibration:
    """Resolve independently available pose and FOV components."""
    if spec.source_from_camera_field:
        if spec.source_from_camera_field not in columns:
            raise ValueError(
                f"Camera {spec.key!r} requires missing pose field {spec.source_from_camera_field!r}"
            )
        matrices = _matrix_series(
            columns[spec.source_from_camera_field],
            field=spec.source_from_camera_field,
        )
        if len(matrices) != frame_count:
            raise ValueError(
                f"Camera pose field {spec.source_from_camera_field!r} has {len(matrices)} frames; "
                f"expected {frame_count}"
            )
        frame_indices = np.arange(frame_count, dtype=np.int64)
    elif spec.source_from_camera is not None:
        matrices = np.asarray([spec.source_from_camera], dtype=np.float64)
        frame_indices = np.asarray([0], dtype=np.int64)
    else:
        return CameraCalibration(
            positions=[],
            forward_vectors=[],
            up_vectors=[],
            frame_indices=[],
            horizontal_fov_deg=spec.horizontal_fov_deg,
            vertical_fov_deg=spec.vertical_fov_deg,
            position_quality="unavailable",
            orientation_quality="unavailable",
            fov_quality=spec.fov_quality,
        )

    positions_source = matrices[:, :3, 3]
    forward_source = matrices[:, :3, 2]
    up_source = -matrices[:, :3, 1]
    return canonicalize_camera_calibration(
        positions_source,
        forward_source,
        up_source,
        frame_indices=frame_indices,
        support_frame=support_frame,
        horizontal_fov_deg=spec.horizontal_fov_deg,
        vertical_fov_deg=spec.vertical_fov_deg,
        position_quality=spec.position_quality,
        orientation_quality=spec.orientation_quality,
        fov_quality=spec.fov_quality,
    )


def canonicalize_camera_calibration(
    positions_source: np.ndarray,
    forward_source: np.ndarray,
    up_source: np.ndarray,
    *,
    frame_indices: np.ndarray,
    support_frame: SupportFrame,
    horizontal_fov_deg: float | None,
    vertical_fov_deg: float | None,
    position_quality: str,
    orientation_quality: str,
    fov_quality: str,
) -> CameraCalibration:
    """Transform camera centers and optical basis vectors through the episode support frame."""
    basis = np.asarray(support_frame.source_from_robot, dtype=np.float64)
    origin = np.asarray(support_frame.source_origin, dtype=np.float64)
    meters = float(support_frame.meters_per_source_unit)
    positions = (positions_source - origin) * meters @ basis
    forward = _normalized_rows(forward_source @ basis, field="camera.forward")
    up = _normalized_rows(up_source @ basis, field="camera.up")
    if np.any(np.abs(np.sum(forward * up, axis=1)) > 1e-6):
        raise ValueError("camera forward and up vectors must be perpendicular")
    return CameraCalibration(
        positions=positions.round(6).tolist(),
        forward_vectors=forward.round(6).tolist(),
        up_vectors=up.round(6).tolist(),
        frame_indices=frame_indices.tolist(),
        horizontal_fov_deg=horizontal_fov_deg,
        vertical_fov_deg=vertical_fov_deg,
        position_quality=position_quality,
        orientation_quality=orientation_quality,
        fov_quality=fov_quality,
    )


def attach_camera_to_trajectory(
    spec: CameraCalibrationSpec,
    calibration: CameraCalibration,
    trajectories: list[TrajectoryChannel],
) -> CameraCalibration:
    """Use a semantically matched body anchor when the camera center is unobserved.

    This estimates only the camera center at its named attachment. It never
    invents an optical orientation, mount offset, or FOV.
    """

    if calibration.positions:
        return calibration
    role = spec.attachment_role
    if not role:
        return calibration
    candidates = [
        track
        for track in trajectories
        if track.source_type == "state" and track.role == role and track.positions
    ]
    if not candidates:
        return calibration
    anchor = max(candidates, key=lambda track: _attachment_source_rank(track.key))
    return replace(
        calibration,
        positions=anchor.positions,
        frame_indices=anchor.frame_indices,
        position_quality="attachment_anchor_estimate",
    )


def match_registered_camera(
    key: str,
    cameras: tuple[DerivedCamera, ...],
) -> DerivedCamera | None:
    """Match a dataset field only to aliases owned by the registered robot model."""

    token = _camera_key_token(key)
    for camera in cameras:
        aliases = {_camera_key_token(alias) for alias in camera.aliases}
        if token in aliases:
            return camera
    return None


def attach_registered_camera(
    key: str,
    calibration: CameraCalibration,
    cameras: tuple[DerivedCamera, ...],
    *,
    support_frame: SupportFrame,
) -> tuple[CameraCalibration, str]:
    """Fill a missing camera pose from an exact registered robot mount."""

    camera = match_registered_camera(key, cameras)
    if camera is None or calibration.positions:
        return calibration, camera.label if camera is not None else ""
    return (
        canonicalize_camera_calibration(
            camera.positions,
            camera.forward_vectors,
            camera.up_vectors,
            frame_indices=camera.frame_indices,
            support_frame=support_frame,
            horizontal_fov_deg=calibration.horizontal_fov_deg,
            vertical_fov_deg=calibration.vertical_fov_deg,
            position_quality="registered_model",
            orientation_quality="registered_model",
            fov_quality=calibration.fov_quality,
        ),
        camera.label,
    )


def _camera_key_token(value: str) -> str:
    parts = re.sub(r"[^a-z0-9]+", " ", value.casefold()).split()
    return "".join(parts[-2:]) if len(parts) >= 2 and parts[-1] == "camera" else parts[-1] if parts else ""


def _normalize_camera_spec(
    key: str,
    raw: dict[str, Any],
    *,
    quality: str,
    feature: dict[str, Any],
) -> CameraCalibrationSpec:
    allowed = {
        "source_from_camera",
        "source_from_camera_field",
        "intrinsics",
        "image_size",
        "horizontal_fov_deg",
        "vertical_fov_deg",
        "attachment_role",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown cameras.{key} fields: {unknown}")
    static_pose = raw.get("source_from_camera")
    pose_field = raw.get("source_from_camera_field", "")
    if static_pose is not None and pose_field:
        raise ValueError(
            f"cameras.{key} accepts at most one of source_from_camera or source_from_camera_field"
        )
    if pose_field and not isinstance(pose_field, str):
        raise ValueError(f"cameras.{key}.source_from_camera_field must be a string")
    matrix = _rigid_matrix(static_pose, field=f"cameras.{key}.source_from_camera") if static_pose is not None else None

    image_size = _image_size(raw.get("image_size"), feature=feature, field=f"cameras.{key}.image_size")
    intrinsics = raw.get("intrinsics")
    intrinsic_matrix = _intrinsic_matrix(intrinsics, field=f"cameras.{key}.intrinsics") if intrinsics is not None else None
    horizontal = _optional_fov(raw.get("horizontal_fov_deg"), field=f"cameras.{key}.horizontal_fov_deg")
    vertical = _optional_fov(raw.get("vertical_fov_deg"), field=f"cameras.{key}.vertical_fov_deg")
    attachment_role = raw.get("attachment_role", "")
    if not isinstance(attachment_role, str):
        raise ValueError(f"cameras.{key}.attachment_role must be a string")
    if intrinsic_matrix is not None:
        if image_size is None:
            raise ValueError(f"cameras.{key}.intrinsics requires image_size or an image feature shape")
        width, height = image_size
        horizontal = math.degrees(
            math.atan(intrinsic_matrix[0, 2] / intrinsic_matrix[0, 0])
            + math.atan((width - intrinsic_matrix[0, 2]) / intrinsic_matrix[0, 0])
        )
        vertical = math.degrees(
            math.atan(intrinsic_matrix[1, 2] / intrinsic_matrix[1, 1])
            + math.atan((height - intrinsic_matrix[1, 2]) / intrinsic_matrix[1, 1])
        )
    elif horizontal is not None or vertical is not None:
        if image_size is None:
            raise ValueError(f"cameras.{key} partial FOV requires image_size")
        aspect = image_size[0] / image_size[1]
        if horizontal is None:
            horizontal = math.degrees(2.0 * math.atan(math.tan(math.radians(vertical) / 2.0) * aspect))
        else:
            vertical = math.degrees(2.0 * math.atan(math.tan(math.radians(horizontal) / 2.0) / aspect))
    return CameraCalibrationSpec(
        key=key,
        source_from_camera=(tuple(tuple(float(item) for item in row) for row in matrix) if matrix is not None else None),
        source_from_camera_field=pose_field.strip() if pose_field else "",
        intrinsics=(
            tuple(tuple(float(item) for item in row) for row in intrinsic_matrix)
            if intrinsic_matrix is not None
            else None
        ),
        image_size=image_size,
        horizontal_fov_deg=float(horizontal) if horizontal is not None else None,
        vertical_fov_deg=float(vertical) if vertical is not None else None,
        attachment_role=attachment_role.strip(),
        position_quality=quality if matrix is not None or pose_field else "unavailable",
        orientation_quality=quality if matrix is not None or pose_field else "unavailable",
        fov_quality=quality if horizontal is not None and vertical is not None else "unavailable",
    )


def _attachment_source_rank(key: str) -> int:
    text = key.casefold()
    if any(token in text for token in ("world_pose", "sim_pose", "global_pose")):
        return 3
    if any(token in text for token in ("pose", "position", ".fk")):
        return 2
    return 1


def _matrix_series(value: np.ndarray, *, field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] in {12, 16}:
        rows = 3 if array.shape[1] == 12 else 4
        array = array.reshape(len(array), rows, 4)
    if array.ndim != 3 or array.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"{field} must have shape [T, 12], [T, 16], [T, 3, 4], or [T, 4, 4]")
    result = np.repeat(np.eye(4, dtype=np.float64)[None], len(array), axis=0)
    result[:, : array.shape[1], :] = array
    for index, matrix in enumerate(result):
        _validate_rigid_matrix(matrix, field=f"{field}[{index}]")
    return result


def _rigid_matrix(value: Any, *, field: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a numeric 3x4 or 4x4 matrix") from error
    if array.shape == (3, 4):
        array = np.vstack([array, [0.0, 0.0, 0.0, 1.0]])
    if array.shape != (4, 4):
        raise ValueError(f"{field} must be a numeric 3x4 or 4x4 matrix")
    _validate_rigid_matrix(array, field=field)
    return array


def _validate_rigid_matrix(matrix: np.ndarray, *, field: str) -> None:
    rotation = matrix[:3, :3]
    if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{field} must be a finite homogeneous transform")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-6
    ):
        raise ValueError(f"{field} rotation must be right-handed and orthonormal")


def _intrinsic_matrix(value: Any, *, field: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a numeric 3x3 matrix") from error
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"{field} must be a finite 3x3 matrix with positive fx/fy")
    return matrix


def _image_size(value: Any, *, feature: dict[str, Any], field: str) -> tuple[int, int] | None:
    if value is None:
        value = feature_image_size(feature)
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(
        isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value
    ):
        raise ValueError(f"{field} must be [width, height] positive integers")
    return int(value[0]), int(value[1])


def _optional_fov(value: Any, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if not 0.1 <= float(value) < 179.0:
        raise ValueError(f"{field} must be in [0.1, 179) degrees")
    return float(value)


def _normalized_rows(value: np.ndarray, *, field: str) -> np.ndarray:
    norms = np.linalg.norm(value, axis=1, keepdims=True)
    if not np.isfinite(value).all() or np.any(norms < 1e-8):
        raise ValueError(f"{field} contains an invalid direction")
    return value / norms


__all__ = [
    "CameraCalibrationSpec",
    "attach_registered_camera",
    "attach_camera_to_trajectory",
    "build_camera_calibration",
    "canonicalize_camera_calibration",
    "match_registered_camera",
    "normalize_camera_specs",
]
