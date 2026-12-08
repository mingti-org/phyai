"""Pure data-schema adapter for official BEHAVIOR R1Pro observations and actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


BEHAVIOR_SOURCE_COMMIT = "26f2c7ef7b9cf96bd0414f81e1e751e493762779"

R1PRO_RAW_PROPRIO_DIM = 61
R1PRO_STATE_DIM = 23
R1PRO_ACTION_DIM = 23

R1PRO_PROPRIO_SLICES = {
    "base_qvel": slice(0, 3),
    "arm_left_qpos": slice(3, 10),
    "arm_left_qvel": slice(10, 17),
    "eef_left_pos": slice(17, 20),
    "eef_left_quat": slice(20, 24),
    "gripper_left_qpos": slice(24, 26),
    "gripper_left_qvel": slice(26, 28),
    "arm_right_qpos": slice(28, 35),
    "arm_right_qvel": slice(35, 42),
    "eef_right_pos": slice(42, 45),
    "eef_right_quat": slice(45, 49),
    "gripper_right_qpos": slice(49, 51),
    "gripper_right_qvel": slice(51, 53),
    "trunk_qpos": slice(53, 57),
    "trunk_qvel": slice(57, 61),
}

R1PRO_ACTION_SLICES = {
    "base": slice(0, 3),
    "torso": slice(3, 7),
    "left_arm": slice(7, 14),
    "left_gripper": slice(14, 15),
    "right_arm": slice(15, 22),
    "right_gripper": slice(22, 23),
}

R1PRO_CAMERA_ORDER = ("left_wrist", "right_wrist", "head")
R1PRO_CAMERA_SENSOR_NAMES = {
    "head": "robot_r1:zed_link:Camera:0",
    "left_wrist": "robot_r1:left_realsense_link:Camera:0",
    "right_wrist": "robot_r1:right_realsense_link:Camera:0",
}
R1PRO_CAMERA_RGB_SHAPES = {
    "head": (720, 720, 4),
    "left_wrist": (480, 480, 4),
    "right_wrist": (480, 480, 4),
}
R1PRO_CAMERA_DEPTH_SHAPES = {
    "head": (720, 720),
    "left_wrist": (480, 480),
    "right_wrist": (480, 480),
}
R1PRO_CAMERA_INTRINSICS = {
    "head": np.array([[306.0, 0.0, 360.0], [0.0, 306.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    "left_wrist": np.array(
        [[388.6639, 0.0, 240.0], [0.0, 388.6639, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32
    ),
    "right_wrist": np.array(
        [[388.6639, 0.0, 240.0], [0.0, 388.6639, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32
    ),
}


class R1ProSchemaError(ValueError):
    """Raised when an official R1Pro observation or action violates its schema."""


@dataclass(frozen=True)
class R1ProProprio:
    raw: np.ndarray
    base_qvel: np.ndarray
    arm_left_qpos: np.ndarray
    arm_left_qvel: np.ndarray
    eef_left_pos: np.ndarray
    eef_left_quat: np.ndarray
    gripper_left_qpos: np.ndarray
    gripper_left_qvel: np.ndarray
    arm_right_qpos: np.ndarray
    arm_right_qvel: np.ndarray
    eef_right_pos: np.ndarray
    eef_right_quat: np.ndarray
    gripper_right_qpos: np.ndarray
    gripper_right_qvel: np.ndarray
    trunk_qpos: np.ndarray
    trunk_qvel: np.ndarray


@dataclass(frozen=True)
class R1ProCameraPose:
    """Camera pose relative to the robot base, encoded as xyz plus xyzw."""

    position_xyz: np.ndarray
    quaternion_xyzw: np.ndarray


@dataclass(frozen=True)
class R1ProCameraCalibration:
    intrinsics: np.ndarray
    pose_in_robot_base: R1ProCameraPose


@dataclass(frozen=True)
class R1ProObservation:
    head_rgb: np.ndarray
    head_depth: np.ndarray
    left_wrist_rgb: np.ndarray
    left_wrist_depth: np.ndarray
    right_wrist_rgb: np.ndarray
    right_wrist_depth: np.ndarray
    cam_rel_poses: np.ndarray
    camera_calibrations: Mapping[str, R1ProCameraCalibration]
    raw_proprio: np.ndarray
    proprio: R1ProProprio
    state: np.ndarray


@dataclass(frozen=True)
class R1ProAction:
    base: np.ndarray
    torso: np.ndarray
    left_arm: np.ndarray
    left_gripper: np.ndarray
    right_arm: np.ndarray
    right_gripper: np.ndarray


def _as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy-compatible values, including evaluator tensors, without importing their runtime."""

    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        value = numpy()
    return np.asarray(value)


def _require_shape(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = _as_numpy(value)
    if array.shape != shape:
        raise R1ProSchemaError(f"{label} must have shape {shape}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise R1ProSchemaError(f"{label} must contain finite numeric values")
    return array


def canonicalize_r1pro_rgba(value: Any, camera: str) -> np.ndarray:
    """Drop the alpha channel while preserving native pixels, dtype, and resolution."""

    try:
        shape = R1PRO_CAMERA_RGB_SHAPES[camera]
    except KeyError as exc:
        raise R1ProSchemaError(f"unknown R1Pro camera role: {camera!r}") from exc
    rgba = _require_shape(value, shape, f"{camera} RGBA")
    if rgba.dtype != np.uint8:
        raise R1ProSchemaError("R1Pro RGBA pixels must have dtype uint8")
    return np.ascontiguousarray(rgba[..., :3])


def split_r1pro_proprio(value: Any) -> R1ProProprio:
    raw = _require_shape(value, (R1PRO_RAW_PROPRIO_DIM,), "R1Pro raw proprio")
    fields = {name: raw[index] for name, index in R1PRO_PROPRIO_SLICES.items()}
    return R1ProProprio(raw=raw, **fields)


def extract_r1pro_state(value: Any) -> np.ndarray:
    """Use native controller order, including summed observed finger widths."""

    proprio = split_r1pro_proprio(value)
    state = np.concatenate(
        (
            proprio.base_qvel,
            proprio.trunk_qpos,
            proprio.arm_left_qpos,
            proprio.gripper_left_qpos.sum(axis=-1, keepdims=True),
            proprio.arm_right_qpos,
            proprio.gripper_right_qpos.sum(axis=-1, keepdims=True),
        ),
        axis=-1,
    )
    if state.shape != (R1PRO_STATE_DIM,):
        raise R1ProSchemaError(f"R1Pro state must have shape ({R1PRO_STATE_DIM},), got {state.shape}")
    return state


def split_r1pro_camera_poses(value: Any) -> dict[str, R1ProCameraPose]:
    raw = _require_shape(value, (21,), "R1Pro camera relative poses")
    poses = {}
    for index, camera in enumerate(R1PRO_CAMERA_ORDER):
        pose = raw[index * 7 : (index + 1) * 7]
        poses[camera] = R1ProCameraPose(position_xyz=pose[:3], quaternion_xyzw=pose[3:])
    return poses


def split_r1pro_action(value: Any) -> R1ProAction:
    raw = _require_shape(value, (R1PRO_ACTION_DIM,), "R1Pro action")
    fields = {name: raw[index] for name, index in R1PRO_ACTION_SLICES.items()}
    return R1ProAction(**fields)


def join_r1pro_action(action: R1ProAction) -> np.ndarray:
    parts = []
    for name, index in R1PRO_ACTION_SLICES.items():
        expected_shape = (index.stop - index.start,)
        parts.append(_require_shape(getattr(action, name), expected_shape, f"R1Pro action {name}"))
    joined = np.concatenate(parts, axis=-1)
    if joined.shape != (R1PRO_ACTION_DIM,):
        raise R1ProSchemaError(f"R1Pro action must have shape ({R1PRO_ACTION_DIM},), got {joined.shape}")
    return joined


def adapt_r1pro_observation(observation: Mapping[str, Any], *, robot_name: str = "robot_r1") -> R1ProObservation:
    """Parse one unbatched observation emitted by the official R1Pro evaluator."""

    images = {}
    depths = {}
    for camera, sensor_name in R1PRO_CAMERA_SENSOR_NAMES.items():
        prefix = f"{robot_name}::{sensor_name}"
        rgb_key = f"{prefix}::rgb"
        depth_key = f"{prefix}::depth_linear"
        try:
            images[camera] = canonicalize_r1pro_rgba(observation[rgb_key], camera)
            depths[camera] = _require_shape(
                observation[depth_key], R1PRO_CAMERA_DEPTH_SHAPES[camera], f"{camera} depth"
            )
        except KeyError as exc:
            raise R1ProSchemaError(f"R1Pro observation is missing {exc.args[0]!r}") from exc

    proprio_key = f"{robot_name}::proprio"
    poses_key = f"{robot_name}::cam_rel_poses"
    try:
        raw_proprio = _require_shape(observation[proprio_key], (R1PRO_RAW_PROPRIO_DIM,), "R1Pro raw proprio")
        raw_poses = _require_shape(observation[poses_key], (21,), "R1Pro camera relative poses")
    except KeyError as exc:
        raise R1ProSchemaError(f"R1Pro observation is missing {exc.args[0]!r}") from exc

    proprio = split_r1pro_proprio(raw_proprio)
    poses = split_r1pro_camera_poses(raw_poses)
    calibrations = {
        camera: R1ProCameraCalibration(
            intrinsics=R1PRO_CAMERA_INTRINSICS[camera].copy(),
            pose_in_robot_base=poses[camera],
        )
        for camera in R1PRO_CAMERA_ORDER
    }
    return R1ProObservation(
        head_rgb=images["head"],
        head_depth=depths["head"],
        left_wrist_rgb=images["left_wrist"],
        left_wrist_depth=depths["left_wrist"],
        right_wrist_rgb=images["right_wrist"],
        right_wrist_depth=depths["right_wrist"],
        cam_rel_poses=raw_poses,
        camera_calibrations=calibrations,
        raw_proprio=raw_proprio,
        proprio=proprio,
        state=extract_r1pro_state(raw_proprio),
    )


R1PRO_GRIPPER_LOWER_QPOS = 0.0
R1PRO_GRIPPER_UPPER_QPOS = 0.05

def r1pro_gripper_hold_command(finger_qpos: np.ndarray) -> np.float32:
    """Reverse the official smooth position-controller scaling for a no-op target."""

    qpos = np.asarray(finger_qpos, dtype=np.float64)
    if qpos.shape != (2,) or not np.all(np.isfinite(qpos)):
        raise ValueError(f"R1Pro gripper qpos must be finite shape (2,), got {qpos.shape}")
    tolerance = 1e-5
    if np.any(qpos < R1PRO_GRIPPER_LOWER_QPOS - tolerance) or np.any(
        qpos > R1PRO_GRIPPER_UPPER_QPOS + tolerance
    ):
        raise ValueError(f"R1Pro gripper qpos lies outside [0, {R1PRO_GRIPPER_UPPER_QPOS}]")
    target = float(np.mean(np.clip(qpos, R1PRO_GRIPPER_LOWER_QPOS, R1PRO_GRIPPER_UPPER_QPOS)))
    command = 2.0 * (target - R1PRO_GRIPPER_LOWER_QPOS) / (
        R1PRO_GRIPPER_UPPER_QPOS - R1PRO_GRIPPER_LOWER_QPOS
    ) - 1.0
    return np.float32(command)


def build_r1pro_hold_action(raw_proprio: np.ndarray) -> np.ndarray:
    """Build a controller-valid hold command from allowed current proprioception."""

    proprio = split_r1pro_proprio(raw_proprio)
    action = R1ProAction(
        base=np.zeros(3, dtype=np.float32),
        torso=np.asarray(proprio.trunk_qpos, dtype=np.float32).copy(),
        left_arm=np.asarray(proprio.arm_left_qpos, dtype=np.float32).copy(),
        left_gripper=np.array([r1pro_gripper_hold_command(proprio.gripper_left_qpos)], dtype=np.float32),
        right_arm=np.asarray(proprio.arm_right_qpos, dtype=np.float32).copy(),
        right_gripper=np.array([r1pro_gripper_hold_command(proprio.gripper_right_qpos)], dtype=np.float32),
    )
    joined = np.asarray(join_r1pro_action(action), dtype=np.float32)
    if joined.shape != (R1PRO_ACTION_DIM,) or not np.all(np.isfinite(joined)):
        raise ValueError(f"R1Pro hold action must be finite shape ({R1PRO_ACTION_DIM},), got {joined.shape}")
    split_r1pro_action(joined)
    return joined
