"""BEHAVIOR-local analytic primitives that can be executed as normal R1Pro actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import (
    R1PRO_GRIPPER_LOWER_QPOS,
    R1PRO_GRIPPER_UPPER_QPOS,
    r1pro_gripper_hold_command,
)
from .schema import R1PRO_ACTION_DIM, R1PRO_ACTION_SLICES, split_r1pro_action, split_r1pro_proprio


BEHAVIOR_KINEMATIC_PRIMITIVES = ("move_to", "move_pose", "rotate_wrist", "rotate_pitch")
BEHAVIOR_GRIPPER_PRIMITIVES = ("set_gripper", "release")
BEHAVIOR_ANALYTIC_PRIMITIVES = BEHAVIOR_KINEMATIC_PRIMITIVES + BEHAVIOR_GRIPPER_PRIMITIVES
BEHAVIOR_PRIMITIVE_PARAMETERS = {
    "move_to": ("arm", "xyz", "tol", "max_steps"),
    "move_pose": ("arm", "xyz", "target_yaw", "target_pitch", "tol", "ori_tol", "max_steps"),
    "rotate_wrist": ("arm", "target_yaw", "delta_yaw", "tol", "max_steps"),
    "rotate_pitch": ("arm", "target_pitch", "delta_pitch", "tol", "max_steps"),
    "set_gripper": ("arm", "gripper", "steps"),
    "release": ("arm", "max_steps"),
}

BEHAVIOR_GRIPPER_COMMAND_CLOSED = -1.0
BEHAVIOR_GRIPPER_COMMAND_OPEN = 1.0
DEFAULT_SET_GRIPPER_STEPS = 5
DEFAULT_RELEASE_STEPS = 20
MAX_GRIPPER_STEPS = 80
GRIPPER_COMMAND_TOLERANCE = 0.05
DEFAULT_MOVE_TO_STEPS = 80
DEFAULT_MOVE_POSE_STEPS = 150
DEFAULT_ROTATE_STEPS = 40
MAX_KINEMATIC_STEPS = 200
DEFAULT_POSITION_TOLERANCE_M = 0.012
DEFAULT_ORIENTATION_TOLERANCE_RAD = 0.05
DEFAULT_ROTATION_TOLERANCE_RAD = 0.02
ROTATION_POSITION_TOLERANCE_M = 0.025
IK_BACKEND_NAME = "shared_bounded_urdf_ik"
IK_RUNS_IN = "enactive_process"
IK_USES_SCENE_OBJECT_GT = False

ANALYTIC_PRIMITIVE_RESULT_KEYS = {
    "action",
    "primitive",
    "arm",
    "requested_command",
    "requested_target_xyz",
    "requested_target_quaternion_xyzw",
    "requested_target_yaw",
    "requested_target_pitch",
    "target_gripper_qpos_mean",
    "start_eef_pos",
    "start_eef_quat_xyzw",
    "start_gripper_qpos",
    "start_gripper_command_scalar",
    "final_eef_pos",
    "final_eef_quat_xyzw",
    "final_gripper_qpos",
    "final_gripper_command_scalar",
    "position_error_m",
    "orientation_error_rad",
    "yaw_error_rad",
    "pitch_error_rad",
    "position_reached",
    "orientation_reached",
    "command_error",
    "qpos_error_m",
    "ik_backend",
    "ik_runs_in",
    "ik_used_scene_object_gt",
    "ik_iterations",
    "converged",
    "steps_used",
    "max_steps",
    "stop_reason",
    "failure_reason",
    "fresh_observation_id",
}

_COMMON_RESULT_KEYS = {
    "action",
    "primitive",
    "arm",
    "converged",
    "steps_used",
    "max_steps",
    "stop_reason",
    "failure_reason",
    "fresh_observation_id",
}
_GRIPPER_RESULT_KEYS = _COMMON_RESULT_KEYS | {
    "requested_command",
    "target_gripper_qpos_mean",
    "start_gripper_qpos",
    "start_gripper_command_scalar",
    "final_gripper_qpos",
    "final_gripper_command_scalar",
    "command_error",
    "qpos_error_m",
}
_KINEMATIC_RESULT_KEYS = _COMMON_RESULT_KEYS | {
    "requested_target_xyz",
    "requested_target_quaternion_xyzw",
    "requested_target_yaw",
    "requested_target_pitch",
    "start_eef_pos",
    "start_eef_quat_xyzw",
    "final_eef_pos",
    "final_eef_quat_xyzw",
    "position_error_m",
    "orientation_error_rad",
    "yaw_error_rad",
    "pitch_error_rad",
    "position_reached",
    "orientation_reached",
    "ik_backend",
    "ik_runs_in",
    "ik_used_scene_object_gt",
    "ik_iterations",
}


def normalize_behavior_arm(value: Any) -> str:
    arm = str(value or "").strip().lower()
    if arm not in {"left", "right"}:
        raise ValueError("BEHAVIOR gripper primitives require arm='left' or arm='right'")
    return arm


def normalize_gripper_command(value: Any) -> float:
    try:
        command = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("gripper command must be a finite number in [-1, 1]") from exc
    if not np.isfinite(command) or command < -1.0 or command > 1.0:
        raise ValueError("gripper command must be a finite number in [-1, 1]")
    return command


def normalize_step_count(value: Any, *, default: int, label: str) -> int:
    if value is None:
        return int(default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    try:
        steps = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer in [1, {MAX_GRIPPER_STEPS}]") from exc
    if steps < 1 or steps > MAX_GRIPPER_STEPS:
        raise ValueError(f"{label} must be an integer in [1, {MAX_GRIPPER_STEPS}]")
    return steps


def normalize_kinematic_step_count(value: Any, *, default: int, label: str) -> int:
    if value is None:
        return int(default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    try:
        steps = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer in [1, {MAX_KINEMATIC_STEPS}]") from exc
    if steps < 1 or steps > MAX_KINEMATIC_STEPS:
        raise ValueError(f"{label} must be an integer in [1, {MAX_KINEMATIC_STEPS}]")
    return steps


def normalize_xyz(value: Any, *, label: str = "xyz") -> np.ndarray:
    xyz = np.asarray(value, dtype=np.float64)
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
        raise ValueError(f"{label} must be finite robot_base [x, y, z]")
    return xyz


def normalize_optional_float(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def normalize_tolerance(value: Any, *, default: float, label: str, maximum: float) -> float:
    if value is None:
        return float(default)
    try:
        tolerance = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite in [0, {maximum}]") from exc
    if not np.isfinite(tolerance) or tolerance < 0.0 or tolerance > maximum:
        raise ValueError(f"{label} must be finite in [0, {maximum}]")
    return tolerance


def normalized_quat_xyzw(value: Any) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float64)
    if quat.shape != (4,) or not np.all(np.isfinite(quat)):
        raise ValueError("quaternion must be finite xyzw shape (4,)")
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        raise ValueError("quaternion norm must be positive")
    return quat / norm


def wrap_angle(value: float) -> float:
    return float((float(value) + np.pi) % (2 * np.pi) - np.pi)


def quat_angle_distance(first: np.ndarray, second: np.ndarray) -> float:
    first_q = normalized_quat_xyzw(first)
    second_q = normalized_quat_xyzw(second)
    dot = float(np.clip(abs(float(np.dot(first_q, second_q))), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def eef_yaw(quat: np.ndarray) -> float:
    rotation = Rotation.from_quat(normalized_quat_xyzw(quat)).as_matrix()
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def eef_pitch(quat: np.ndarray) -> float:
    rotation = Rotation.from_quat(normalized_quat_xyzw(quat)).as_matrix()
    return float(np.arctan2(rotation[1, 2], -rotation[2, 2]))


def _axis_angle_rotation(axis: str, angle: float) -> Rotation:
    if axis == "x":
        vector = np.array([float(angle), 0.0, 0.0], dtype=np.float64)
    elif axis == "z":
        vector = np.array([0.0, 0.0, float(angle)], dtype=np.float64)
    else:
        raise ValueError(f"unsupported Cartesian rotation axis: {axis!r}")
    return Rotation.from_rotvec(vector)


def _solve_arm_ik(*, arm, raw_proprio, target_pos_robot_base, target_quat_robot_base, model, limits):
    from enactive.core.geometry.robot_kinematics import end_effector_pose, solve_end_effector_ik

    proprio = split_r1pro_proprio(raw_proprio)
    by_name = {f"torso_joint{i + 1}": value for i, value in enumerate(proprio.trunk_qpos)}
    for side in ("left", "right"):
        by_name.update({f"{side}_arm_joint{i + 1}": value
                        for i, value in enumerate(getattr(proprio, f"arm_{side}_qpos"))})
    state = np.array([by_name[name] for name in model.joints], dtype=np.float64)
    active = tuple(f"{arm}_arm_joint{i + 1}" for i in range(7))
    observed_pos = np.asarray(getattr(proprio, f"eef_{arm}_pos"), dtype=np.float64)
    observed_rotation = Rotation.from_quat(getattr(proprio, f"eef_{arm}_quat"))
    initial = end_effector_pose(model, state, role=f"{arm}_eef")
    # Register the whole root frame, including its rotation, to public feedback.
    # Position and orientation use the same rigid frame registration.
    frame_rotation = observed_rotation * initial.rotation.inv()
    target_position = initial.position_xyz + frame_rotation.inv().apply(target_pos_robot_base - observed_pos)
    target_rotation = frame_rotation.inv() * Rotation.from_quat(target_quat_robot_base)
    result = solve_end_effector_ik(
        model, state, target_position, target_rotation, role=f"{arm}_eef", active_joints=active,
        joint_min=np.array([limits[name][0] for name in active]),
        joint_max=np.array([limits[name][1] for name in active]),
        position_tolerance_m=.006, orientation_tolerance_rad=.035, max_evaluations=200,
    )
    return {
        "success": result.success,
        "arm_qpos_target": None if not result.success else np.array([result.joint_positions[model.joints.index(name)] for name in active]),
        "iterations": result.evaluations, "failure_reason": result.failure_reason or "",
        "model_position_error_m": result.position_error_m,
        "model_orientation_error_rad": result.orientation_error_rad,
    }


def gripper_command_to_qpos_mean(command: float) -> float:
    command = normalize_gripper_command(command)
    fraction = (command + 1.0) / 2.0
    return float(R1PRO_GRIPPER_LOWER_QPOS + fraction * (R1PRO_GRIPPER_UPPER_QPOS - R1PRO_GRIPPER_LOWER_QPOS))


def behavior_gripper_state(raw_proprio: np.ndarray, arm: str) -> dict[str, Any]:
    proprio = split_r1pro_proprio(raw_proprio)
    qpos = np.asarray(getattr(proprio, f"gripper_{arm}_qpos"), dtype=np.float64)
    qvel = np.asarray(getattr(proprio, f"gripper_{arm}_qvel"), dtype=np.float64)
    scalar = float(r1pro_gripper_hold_command(qpos))
    return {
        "qpos": qpos.round(6).tolist(),
        "qvel": qvel.round(6).tolist(),
        "qpos_mean": float(np.mean(qpos)),
        "command_scalar": scalar,
    }


def behavior_eef_state(raw_proprio: np.ndarray, arm: str) -> dict[str, Any]:
    proprio = split_r1pro_proprio(raw_proprio)
    return {
        "position_xyz": np.asarray(getattr(proprio, f"eef_{arm}_pos"), dtype=np.float64).round(6).tolist(),
        "quaternion_xyzw": np.asarray(getattr(proprio, f"eef_{arm}_quat"), dtype=np.float64).round(6).tolist(),
    }


@dataclass
class BehaviorKinematicPrimitive:
    name: str
    arm: str
    target_xyz: np.ndarray
    target_quat: np.ndarray
    max_steps: int
    position_tolerance_m: float
    orientation_tolerance_rad: float
    arm_qpos_target: np.ndarray
    ik_iterations: int
    ik_failure_reason: str
    start_eef_pos: list[float]
    start_eef_quat_xyzw: list[float]
    requested_target_yaw: float | None = None
    requested_target_pitch: float | None = None
    preserve_position_for_rotation: bool = False
    steps_used: int = 0

    @classmethod
    def from_decision(
        cls,
        name: str,
        arguments: dict[str, Any],
        raw_proprio: np.ndarray,
        *, model, limits,
    ) -> "BehaviorKinematicPrimitive":
        if name not in BEHAVIOR_KINEMATIC_PRIMITIVES:
            raise ValueError(f"unsupported BEHAVIOR kinematic primitive: {name!r}")
        arm = normalize_behavior_arm(arguments.get("arm"))
        start = behavior_eef_state(raw_proprio, arm)
        start_pos = normalize_xyz(start["position_xyz"], label="current EEF position")
        start_quat = normalized_quat_xyzw(start["quaternion_xyzw"])
        target_yaw: float | None = None
        target_pitch: float | None = None
        preserve_position = False
        if name == "move_to":
            if set(arguments) - {"arm", "xyz", "tol", "max_steps"}:
                raise ValueError("move_to accepts only arm, xyz, tol, and max_steps")
            target_xyz = normalize_xyz(arguments.get("xyz"))
            target_quat = start_quat
            max_steps = normalize_kinematic_step_count(
                arguments.get("max_steps"),
                default=DEFAULT_MOVE_TO_STEPS,
                label="max_steps",
            )
            position_tolerance = normalize_tolerance(
                arguments.get("tol"),
                default=DEFAULT_POSITION_TOLERANCE_M,
                label="tol",
                maximum=0.10,
            )
            orientation_tolerance = DEFAULT_ORIENTATION_TOLERANCE_RAD
        elif name == "move_pose":
            if set(arguments) - {"arm", "xyz", "target_yaw", "target_pitch", "tol", "ori_tol", "max_steps"}:
                raise ValueError(
                    "move_pose accepts only arm, xyz, target_yaw, target_pitch, tol, ori_tol, and max_steps"
                )
            target_xyz = normalize_xyz(arguments.get("xyz"))
            target_yaw = normalize_optional_float(arguments.get("target_yaw"), label="target_yaw")
            target_pitch = normalize_optional_float(arguments.get("target_pitch"), label="target_pitch")
            target_quat = _target_quat_from_pitch_yaw(start_quat, target_pitch=target_pitch, target_yaw=target_yaw)
            max_steps = normalize_kinematic_step_count(
                arguments.get("max_steps"),
                default=DEFAULT_MOVE_POSE_STEPS,
                label="max_steps",
            )
            position_tolerance = normalize_tolerance(
                arguments.get("tol"),
                default=DEFAULT_POSITION_TOLERANCE_M,
                label="tol",
                maximum=0.10,
            )
            orientation_tolerance = normalize_tolerance(
                arguments.get("ori_tol"),
                default=DEFAULT_ORIENTATION_TOLERANCE_RAD,
                label="ori_tol",
                maximum=0.50,
            )
        elif name == "rotate_wrist":
            if set(arguments) - {"arm", "target_yaw", "delta_yaw", "tol", "max_steps"}:
                raise ValueError("rotate_wrist accepts only arm, target_yaw, delta_yaw, tol, and max_steps")
            target_yaw = _target_or_delta_angle(
                current=eef_yaw(start_quat),
                target=arguments.get("target_yaw"),
                delta=arguments.get("delta_yaw"),
                target_label="target_yaw",
                delta_label="delta_yaw",
            )
            target_pitch = eef_pitch(start_quat)
            target_xyz = start_pos
            target_quat = _axis_angle_rotation("z", wrap_angle(target_yaw - eef_yaw(start_quat))) * Rotation.from_quat(
                start_quat
            )
            target_quat = target_quat.as_quat()
            max_steps = normalize_kinematic_step_count(
                arguments.get("max_steps"),
                default=DEFAULT_ROTATE_STEPS,
                label="max_steps",
            )
            position_tolerance = ROTATION_POSITION_TOLERANCE_M
            orientation_tolerance = normalize_tolerance(
                arguments.get("tol"),
                default=DEFAULT_ROTATION_TOLERANCE_RAD,
                label="tol",
                maximum=0.50,
            )
            preserve_position = True
        else:
            if set(arguments) - {"arm", "target_pitch", "delta_pitch", "tol", "max_steps"}:
                raise ValueError("rotate_pitch accepts only arm, target_pitch, delta_pitch, tol, and max_steps")
            target_pitch = _target_or_delta_angle(
                current=eef_pitch(start_quat),
                target=arguments.get("target_pitch"),
                delta=arguments.get("delta_pitch"),
                target_label="target_pitch",
                delta_label="delta_pitch",
            )
            target_yaw = eef_yaw(start_quat)
            target_xyz = start_pos
            target_quat = _axis_angle_rotation(
                "x",
                wrap_angle(target_pitch - eef_pitch(start_quat)),
            ) * Rotation.from_quat(start_quat)
            target_quat = target_quat.as_quat()
            max_steps = normalize_kinematic_step_count(
                arguments.get("max_steps"),
                default=DEFAULT_ROTATE_STEPS,
                label="max_steps",
            )
            position_tolerance = ROTATION_POSITION_TOLERANCE_M
            orientation_tolerance = normalize_tolerance(
                arguments.get("tol"),
                default=DEFAULT_ROTATION_TOLERANCE_RAD,
                label="tol",
                maximum=0.50,
            )
            preserve_position = True
        target_quat = normalized_quat_xyzw(target_quat)
        ik = _solve_arm_ik(
            arm=arm,
            raw_proprio=raw_proprio,
            target_pos_robot_base=target_xyz,
            target_quat_robot_base=target_quat,
            model=model, limits=limits,
        )
        if not ik["success"]:
            return BehaviorFailedKinematicPrimitive(
                name=name,
                arm=arm,
                target_xyz=target_xyz,
                target_quat=target_quat,
                max_steps=1,
                ik_iterations=int(ik["iterations"]),
                ik_failure_reason=str(ik["failure_reason"]),
                start_eef_pos=np.asarray(start_pos, dtype=np.float64).round(6).tolist(),
                start_eef_quat_xyzw=np.asarray(start_quat, dtype=np.float64).round(6).tolist(),
                requested_target_yaw=target_yaw,
                requested_target_pitch=target_pitch,
            )
        return cls(
            name=name,
            arm=arm,
            target_xyz=target_xyz,
            target_quat=target_quat,
            max_steps=max_steps,
            position_tolerance_m=position_tolerance,
            orientation_tolerance_rad=orientation_tolerance,
            arm_qpos_target=np.asarray(ik["arm_qpos_target"], dtype=np.float32),
            ik_iterations=int(ik["iterations"]),
            ik_failure_reason=str(ik["failure_reason"]),
            start_eef_pos=np.asarray(start_pos, dtype=np.float64).round(6).tolist(),
            start_eef_quat_xyzw=np.asarray(start_quat, dtype=np.float64).round(6).tolist(),
            requested_target_yaw=target_yaw,
            requested_target_pitch=target_pitch,
            preserve_position_for_rotation=preserve_position,
        )

    def should_complete(self, raw_proprio: np.ndarray) -> bool:
        if self.steps_used < 1:
            return False
        if self._convergence(raw_proprio)["converged"]:
            return True
        return self.steps_used >= self.max_steps

    def next_action(self, hold_action: np.ndarray) -> np.ndarray:
        if self.steps_used >= self.max_steps:
            raise RuntimeError(f"{self.name} already consumed its bounded step budget")
        action = np.asarray(hold_action, dtype=np.float32).copy()
        if action.shape != (R1PRO_ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"BEHAVIOR analytic hold action must be finite shape ({R1PRO_ACTION_DIM},)")
        target_slice = R1PRO_ACTION_SLICES[f"{self.arm}_arm"]
        action[target_slice] = self.arm_qpos_target
        split_r1pro_action(action)
        self.steps_used += 1
        return action

    def result(self, raw_proprio: np.ndarray, *, fresh_observation_id: str) -> dict[str, Any]:
        final = behavior_eef_state(raw_proprio, self.arm)
        convergence = self._convergence(raw_proprio)
        result = {
            "action": self.name,
            "primitive": self.name,
            "arm": self.arm,
            "requested_target_xyz": self.target_xyz.round(6).tolist(),
            "requested_target_quaternion_xyzw": self.target_quat.round(6).tolist(),
            "requested_target_yaw": self.requested_target_yaw,
            "requested_target_pitch": self.requested_target_pitch,
            "start_eef_pos": self.start_eef_pos,
            "start_eef_quat_xyzw": self.start_eef_quat_xyzw,
            "final_eef_pos": final["position_xyz"],
            "final_eef_quat_xyzw": final["quaternion_xyzw"],
            "position_error_m": convergence["position_error_m"],
            "orientation_error_rad": convergence["orientation_error_rad"],
            "yaw_error_rad": convergence["yaw_error_rad"],
            "pitch_error_rad": convergence["pitch_error_rad"],
            "position_reached": convergence["position_reached"],
            "orientation_reached": convergence["orientation_reached"],
            "ik_backend": IK_BACKEND_NAME,
            "ik_runs_in": IK_RUNS_IN,
            "ik_used_scene_object_gt": IK_USES_SCENE_OBJECT_GT,
            "ik_iterations": self.ik_iterations,
            "converged": convergence["converged"],
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "stop_reason": "converged" if convergence["converged"] else "timeout",
            "failure_reason": "" if convergence["converged"] else "CONTROLLER_NOT_CONVERGED",
            "fresh_observation_id": str(fresh_observation_id),
        }
        if set(result) != _KINEMATIC_RESULT_KEYS or set(result) - ANALYTIC_PRIMITIVE_RESULT_KEYS:
            raise AssertionError("BEHAVIOR kinematic primitive result allowlist changed")
        return result

    def _convergence(self, raw_proprio: np.ndarray) -> dict[str, Any]:
        final = behavior_eef_state(raw_proprio, self.arm)
        final_pos = normalize_xyz(final["position_xyz"], label="final EEF position")
        final_quat = normalized_quat_xyzw(final["quaternion_xyzw"])
        position_error = float(np.linalg.norm(self.target_xyz - final_pos))
        orientation_error = quat_angle_distance(self.target_quat, final_quat)
        yaw_error = None
        pitch_error = None
        if self.requested_target_yaw is not None:
            yaw_error = wrap_angle(float(self.requested_target_yaw) - eef_yaw(final_quat))
        if self.requested_target_pitch is not None:
            pitch_error = wrap_angle(float(self.requested_target_pitch) - eef_pitch(final_quat))
        orientation_reached = orientation_error <= self.orientation_tolerance_rad
        if yaw_error is not None:
            orientation_reached &= abs(float(yaw_error)) <= self.orientation_tolerance_rad
        if pitch_error is not None:
            orientation_reached &= abs(float(pitch_error)) <= self.orientation_tolerance_rad
        position_reached = position_error <= self.position_tolerance_m
        return {
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "yaw_error_rad": yaw_error,
            "pitch_error_rad": pitch_error,
            "position_reached": bool(position_reached),
            "orientation_reached": bool(orientation_reached),
            "converged": bool(position_reached and orientation_reached),
        }


@dataclass
class BehaviorFailedKinematicPrimitive:
    name: str
    arm: str
    target_xyz: np.ndarray
    target_quat: np.ndarray
    max_steps: int
    ik_iterations: int
    ik_failure_reason: str
    start_eef_pos: list[float]
    start_eef_quat_xyzw: list[float]
    requested_target_yaw: float | None
    requested_target_pitch: float | None
    steps_used: int = 0
    executes_motion: bool = False

    def should_complete(self, raw_proprio: np.ndarray) -> bool:
        return self.steps_used >= 1

    def next_action(self, hold_action: np.ndarray) -> np.ndarray:
        action = np.asarray(hold_action, dtype=np.float32).copy()
        if action.shape != (R1PRO_ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"BEHAVIOR analytic hold action must be finite shape ({R1PRO_ACTION_DIM},)")
        split_r1pro_action(action)
        self.steps_used += 1
        return action

    def result(self, raw_proprio: np.ndarray, *, fresh_observation_id: str) -> dict[str, Any]:
        final = behavior_eef_state(raw_proprio, self.arm)
        final_pos = normalize_xyz(final["position_xyz"], label="final EEF position")
        final_quat = normalized_quat_xyzw(final["quaternion_xyzw"])
        position_error = float(np.linalg.norm(self.target_xyz - final_pos))
        orientation_error = quat_angle_distance(self.target_quat, final_quat)
        yaw_error = None
        pitch_error = None
        if self.requested_target_yaw is not None:
            yaw_error = wrap_angle(float(self.requested_target_yaw) - eef_yaw(final_quat))
        if self.requested_target_pitch is not None:
            pitch_error = wrap_angle(float(self.requested_target_pitch) - eef_pitch(final_quat))
        result = {
            "action": self.name,
            "primitive": self.name,
            "arm": self.arm,
            "requested_target_xyz": self.target_xyz.round(6).tolist(),
            "requested_target_quaternion_xyzw": self.target_quat.round(6).tolist(),
            "requested_target_yaw": self.requested_target_yaw,
            "requested_target_pitch": self.requested_target_pitch,
            "start_eef_pos": self.start_eef_pos,
            "start_eef_quat_xyzw": self.start_eef_quat_xyzw,
            "final_eef_pos": final["position_xyz"],
            "final_eef_quat_xyzw": final["quaternion_xyzw"],
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "yaw_error_rad": yaw_error,
            "pitch_error_rad": pitch_error,
            "position_reached": False,
            "orientation_reached": False,
            "ik_backend": IK_BACKEND_NAME,
            "ik_runs_in": IK_RUNS_IN,
            "ik_used_scene_object_gt": IK_USES_SCENE_OBJECT_GT,
            "ik_iterations": self.ik_iterations,
            "converged": False,
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "stop_reason": "ik_failed",
            "failure_reason": self.ik_failure_reason,
            "fresh_observation_id": str(fresh_observation_id),
        }
        if set(result) != _KINEMATIC_RESULT_KEYS or set(result) - ANALYTIC_PRIMITIVE_RESULT_KEYS:
            raise AssertionError("BEHAVIOR failed kinematic primitive result allowlist changed")
        return result


def _target_or_delta_angle(
    *,
    current: float,
    target: Any,
    delta: Any,
    target_label: str,
    delta_label: str,
) -> float:
    target_value = normalize_optional_float(target, label=target_label)
    delta_value = normalize_optional_float(delta, label=delta_label)
    if target_value is None and delta_value is None:
        raise ValueError(f"provide {target_label} or {delta_label}")
    if target_value is not None and delta_value is not None:
        raise ValueError(f"provide only one of {target_label} or {delta_label}")
    return float(target_value if target_value is not None else current + float(delta_value))


def _target_quat_from_pitch_yaw(
    start_quat: np.ndarray,
    *,
    target_pitch: float | None,
    target_yaw: float | None,
) -> np.ndarray:
    rotation = Rotation.from_quat(start_quat)
    if target_yaw is not None:
        rotation = _axis_angle_rotation("z", wrap_angle(float(target_yaw) - eef_yaw(rotation.as_quat()))) * rotation
    if target_pitch is not None:
        rotation = _axis_angle_rotation("x", wrap_angle(float(target_pitch) - eef_pitch(rotation.as_quat()))) * rotation
    return normalized_quat_xyzw(rotation.as_quat())


@dataclass
class BehaviorGripperPrimitive:
    name: str
    arm: str
    command: float
    max_steps: int
    start_gripper_qpos: list[float]
    start_gripper_command_scalar: float
    steps_used: int = 0

    @classmethod
    def from_decision(cls, name: str, arguments: dict[str, Any], raw_proprio: np.ndarray) -> "BehaviorGripperPrimitive":
        if name == "set_gripper":
            if set(arguments) - {"arm", "gripper", "steps"}:
                raise ValueError("set_gripper accepts only arm, gripper, and steps")
            arm = normalize_behavior_arm(arguments.get("arm"))
            if "gripper" not in arguments:
                raise ValueError("set_gripper requires gripper")
            command = normalize_gripper_command(arguments["gripper"])
            max_steps = normalize_step_count(arguments.get("steps"), default=DEFAULT_SET_GRIPPER_STEPS, label="steps")
        elif name == "release":
            if set(arguments) - {"arm", "max_steps"}:
                raise ValueError("release accepts only arm and max_steps")
            arm = normalize_behavior_arm(arguments.get("arm"))
            command = BEHAVIOR_GRIPPER_COMMAND_OPEN
            max_steps = normalize_step_count(
                arguments.get("max_steps"),
                default=DEFAULT_RELEASE_STEPS,
                label="max_steps",
            )
        else:
            raise ValueError(f"unsupported BEHAVIOR analytic primitive: {name!r}")
        start = behavior_gripper_state(raw_proprio, arm)
        return cls(
            name=name,
            arm=arm,
            command=command,
            max_steps=max_steps,
            start_gripper_qpos=list(start["qpos"]),
            start_gripper_command_scalar=float(start["command_scalar"]),
        )

    def should_complete(self, raw_proprio: np.ndarray) -> bool:
        if self.steps_used < 1:
            return False
        if self._convergence(raw_proprio)["converged"]:
            return True
        return self.steps_used >= self.max_steps

    def next_action(self, hold_action: np.ndarray) -> np.ndarray:
        if self.steps_used >= self.max_steps:
            raise RuntimeError(f"{self.name} already consumed its bounded step budget")
        action = np.asarray(hold_action, dtype=np.float32).copy()
        if action.shape != (R1PRO_ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"BEHAVIOR analytic hold action must be finite shape ({R1PRO_ACTION_DIM},)")
        target_slice = R1PRO_ACTION_SLICES[f"{self.arm}_gripper"]
        action[target_slice] = np.array([self.command], dtype=np.float32)
        split_r1pro_action(action)
        self.steps_used += 1
        return action

    def result(self, raw_proprio: np.ndarray, *, fresh_observation_id: str) -> dict[str, Any]:
        convergence = self._convergence(raw_proprio)
        final = behavior_gripper_state(raw_proprio, self.arm)
        result = {
            "action": self.name,
            "primitive": self.name,
            "arm": self.arm,
            "requested_command": self.command,
            "target_gripper_qpos_mean": gripper_command_to_qpos_mean(self.command),
            "start_gripper_qpos": self.start_gripper_qpos,
            "start_gripper_command_scalar": self.start_gripper_command_scalar,
            "final_gripper_qpos": final["qpos"],
            "final_gripper_command_scalar": final["command_scalar"],
            "command_error": convergence["command_error"],
            "qpos_error_m": convergence["qpos_error_m"],
            "converged": convergence["converged"],
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "stop_reason": "converged" if convergence["converged"] else "timeout",
            "failure_reason": "" if convergence["converged"] else "timeout",
            "fresh_observation_id": str(fresh_observation_id),
        }
        if set(result) != _GRIPPER_RESULT_KEYS or set(result) - ANALYTIC_PRIMITIVE_RESULT_KEYS:
            raise AssertionError("BEHAVIOR analytic primitive result allowlist changed")
        return result

    def _convergence(self, raw_proprio: np.ndarray) -> dict[str, Any]:
        current = behavior_gripper_state(raw_proprio, self.arm)
        command_error = abs(float(current["command_scalar"]) - self.command)
        qpos_error = abs(float(current["qpos_mean"]) - gripper_command_to_qpos_mean(self.command))
        return {
            "command_error": float(command_error),
            "qpos_error_m": float(qpos_error),
            "converged": bool(command_error <= GRIPPER_COMMAND_TOLERANCE),
        }


__all__ = [
    "ANALYTIC_PRIMITIVE_RESULT_KEYS",
    "BEHAVIOR_ANALYTIC_PRIMITIVES",
    "BEHAVIOR_GRIPPER_COMMAND_CLOSED",
    "BEHAVIOR_GRIPPER_COMMAND_OPEN",
    "BEHAVIOR_GRIPPER_PRIMITIVES",
    "BEHAVIOR_KINEMATIC_PRIMITIVES",
    "BehaviorGripperPrimitive",
    "BehaviorFailedKinematicPrimitive",
    "BehaviorKinematicPrimitive",
    "IK_BACKEND_NAME",
    "IK_RUNS_IN",
    "IK_USES_SCENE_OBJECT_GT",
    "behavior_eef_state",
    "behavior_gripper_state",
    "eef_pitch",
    "eef_yaw",
    "gripper_command_to_qpos_mean",
    "normalize_behavior_arm",
    "normalize_gripper_command",
    "normalize_kinematic_step_count",
    "normalize_step_count",
    "normalize_xyz",
    "quat_angle_distance",
    "wrap_angle",
]
