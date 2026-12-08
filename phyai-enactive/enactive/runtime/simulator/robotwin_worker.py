#!/usr/bin/env python3
"""Isolated RoboTwin VectorEnv worker for the Enactive simulator client."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


_CONNECTION = None
sys.stdout = sys.stderr
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
try:
    from mujoco import _worker_common
except ImportError:
    from enactive.runtime.simulator.mujoco import _worker_common
sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) != _SCRIPT_DIR]

_CAMERA_ALIASES = {
    "head": "head_camera",
    "left_wrist": "left_camera",
    "right_wrist": "right_camera",
}
_ACTION_SCHEMA = (
    "left_joint_0_rad",
    "left_joint_1_rad",
    "left_joint_2_rad",
    "left_joint_3_rad",
    "left_joint_4_rad",
    "left_joint_5_rad",
    "left_gripper_normalized_0_closed_1_open",
    "right_joint_0_rad",
    "right_joint_1_rad",
    "right_joint_2_rad",
    "right_joint_3_rad",
    "right_joint_4_rad",
    "right_joint_5_rad",
    "right_gripper_normalized_0_closed_1_open",
)
_OPENGL_FROM_OPENCV = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
_PLANNER_VISIBLE_KEYS = {
    "backend",
    "wire_protocol",
    "episode_id",
    "simulator_episode_id",
    "scene_id",
    "task_type",
    "split",
    "step_id",
    "observation_sequence",
    "instruction",
    "task_success",
    "reward",
    "terminated",
    "truncated",
    "max_steps",
    "take_action_cnt",
    "rgb",
    "rgb_views",
    "depth",
    "depth_views",
    "depth_unit",
    "source_depth_unit",
    "depth_scale_to_m",
    "camera_intrinsics_views",
    "camera_to_world",
    "camera_to_world_views",
    "camera_calibration_convention",
    "camera_native_names",
    "proprio_state",
    "proprio_schema",
    "eef_poses",
    "geometry_frame",
    "manipulation_capabilities",
    "last_primitive_result",
    "state_xyzyaw",
    "manipulation_primitives",
}


def _receive():
    return _CONNECTION.recv()


def _send(value):
    _CONNECTION.send(value)


def _episode_id(task_name, config_name, seed, trial):
    return "robotwin:%s:%s:seed-%04d:trial-%02d" % (
        task_name,
        config_name,
        int(seed),
        int(trial),
    )


def _episode_catalog(
    task_name,
    config_name,
    seed,
    num_episodes,
    trials_per_task,
    max_steps,
    execute_horizon,
):
    count = int(trials_per_task) if int(num_episodes) == -1 else min(int(num_episodes), int(trials_per_task))
    episodes = []
    for trial in range(count):
        episode_seed = int(seed) + trial
        episodes.append(
            {
                "episode_id": _episode_id(task_name, config_name, episode_seed, trial),
                "instruction": "",
                "scene_id": task_name,
                "extra": {
                    "backend": "robotwin",
                    "task_type": "manipulation",
                    "split": config_name,
                    "task_name": task_name,
                    "config_name": config_name,
                    "seed": episode_seed,
                    "trial": trial,
                    "max_steps": int(max_steps),
                    "max_act_calls": int(
                        (int(max_steps) + int(execute_horizon) - 1) // int(execute_horizon)
                    ),
                },
            }
        )
    return episodes


def _scalar(value, np, *, kind=float):
    array = np.asarray(value).reshape(-1)
    if array.size == 0:
        return kind(0)
    return kind(array[0])


def _task_success_from_info(info):
    return bool(info.get("success", False)) if isinstance(info, dict) else False


def _validate_native_actions(value, np):
    actions = np.asarray(value, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 14:
        raise ValueError("RoboTwin native actions must have shape [horizon, 14], got %r" % (actions.shape,))
    if not np.all(np.isfinite(actions)):
        raise ValueError("RoboTwin native actions must contain only finite values")
    return np.ascontiguousarray(actions)


def _native_execution_trace(actions, np):
    submitted = np.asarray(actions, dtype=np.float64)
    bounded = submitted.copy()
    bounded[:, (6, 13)] = np.clip(bounded[:, (6, 13)], 0.0, 1.0)
    clipping = []
    for index in range(submitted.shape[0]):
        for dimension, arm in ((6, "left"), (13, "right")):
            raw = float(submitted[index, dimension])
            target = float(bounded[index, dimension])
            if raw != target:
                clipping.append(
                    {
                        "action_index": index,
                        "arm": arm,
                        "predicted_raw": raw,
                        "controller_bounded_target": target,
                    }
                )
    return {
        "predicted_action_raw": submitted.tolist(),
        "submitted_native_action": submitted.tolist(),
        "controller_bounded_action_target": bounded.tolist(),
        "controller_bounded_target_is_derived": True,
        "controller_clip_authority": "RoboTwin Robot.set_gripper np.clip(0,1)",
        "gripper_clipping": clipping,
    }


def _step_native_chunk(env, actions, np):
    """Respect native termination between requested action-prefix entries."""
    response = None
    executed = 0
    for action in actions:
        response = env.step(action[np.newaxis, np.newaxis, :])
        executed += 1
        if bool(_scalar(response[2][0], np, kind=int)) or bool(_scalar(response[3][0], np, kind=int)):
            break
    return (*response, executed)


def _joint_action_result(*, actions, step_before, step_after, observation_sequence, info):
    return {
        "primitive": "joint_action_v1",
        "execution_status": "completed",
        "executed_horizon": int(actions.shape[0]),
        "simulator_step_before": int(step_before),
        "simulator_step_after": int(step_after),
        "post_observation_sequence": int(observation_sequence),
        "fresh_observation_available": True,
        "task_success": _task_success_from_info(info),
    }


def _camera_to_world_opencv(cam2world_gl, np):
    transform = np.asarray(cam2world_gl, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("RoboTwin cam2world_gl must be a finite 4x4 matrix")
    return np.ascontiguousarray(transform @ np.asarray(_OPENGL_FROM_OPENCV, dtype=np.float64))


def _failed_native_plan_diagnostics(task, arm, plan, np):
    if plan is not None:
        return None
    paths = getattr(task, arm + "_joint_path", None)
    raw_plan = paths[-1] if isinstance(paths, list) and paths else None
    planner = getattr(getattr(task, "robot", None), arm + "_planner", None)
    path_limit = int(getattr(planner, "plan_step_lim", 2500))
    position = raw_plan.get("position") if isinstance(raw_plan, dict) else None
    velocity = raw_plan.get("velocity") if isinstance(raw_plan, dict) else None
    position_shape = list(np.asarray(position).shape) if position is not None else None
    velocity_shape = list(np.asarray(velocity).shape) if velocity is not None else None
    path_length = position_shape[0] if position_shape else None
    return {
        "native_planner_result_available": isinstance(raw_plan, dict),
        "raw_planner_status": str(raw_plan.get("status")) if isinstance(raw_plan, dict) else None,
        "raw_planner_path_shape": position_shape,
        "raw_planner_velocity_shape": velocity_shape,
        "raw_planner_path_length": path_length,
        "robotwin_path_length_limit": path_limit,
        "robotwin_path_length_gate_triggered": bool(
            path_length is not None and path_length > path_limit
        ),
        "ik_status": None,
        "collision_status": None,
        "joint_limit_status": None,
        "native_error": None,
    }


def _pixel_depth_to_world(cam2world_gl, intrinsic_cv, np):
    camera_pose = _camera_to_world_opencv(cam2world_gl, np)
    intrinsic = np.asarray(intrinsic_cv, dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
        raise ValueError("RoboTwin intrinsic_cv must be a finite 3x3 matrix")
    intrinsic_4 = np.eye(4, dtype=np.float64)
    intrinsic_4[:3, :3] = intrinsic
    return np.ascontiguousarray(camera_pose @ np.linalg.inv(intrinsic_4))


def _canonical_observation(
    runtime_obs,
    *,
    instruction,
    episode_id,
    task_name,
    config_name,
    step,
    observation_sequence,
    max_steps,
    reward,
    terminated,
    truncated,
    info,
    last_primitive_result,
    np,
):
    cameras = runtime_obs.get("observation")
    joint_action = runtime_obs.get("joint_action")
    endpose = runtime_obs.get("endpose")
    if not isinstance(cameras, dict) or not isinstance(joint_action, dict) or not isinstance(endpose, dict):
        raise ValueError("RoboTwin runtime observation is missing camera, joint_action, or endpose mappings")

    rgb_views = {}
    depth_views = {}
    intrinsics = {}
    camera_to_world = {}
    for alias, native_name in _CAMERA_ALIASES.items():
        camera = cameras.get(native_name)
        if not isinstance(camera, dict):
            raise ValueError("RoboTwin runtime observation is missing camera %r" % native_name)
        rgb = np.asarray(camera.get("rgb"))
        depth_mm = np.asarray(camera.get("depth"), dtype=np.float64)
        intrinsic = np.asarray(camera.get("intrinsic_cv"), dtype=np.float64)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("RoboTwin %s RGB must be uint8 HWC" % native_name)
        if depth_mm.shape != rgb.shape[:2] or not np.all(np.isfinite(depth_mm)):
            raise ValueError("RoboTwin %s depth must match RGB and be finite" % native_name)
        if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
            raise ValueError("RoboTwin %s intrinsic_cv must be a finite 3x3 matrix" % native_name)
        rgb_views[alias] = np.ascontiguousarray(rgb)
        depth_views[alias] = np.ascontiguousarray(depth_mm * 0.001, dtype=np.float32)
        intrinsics[alias] = np.ascontiguousarray(intrinsic)
        camera_to_world[alias] = _pixel_depth_to_world(
            camera.get("cam2world_gl"),
            intrinsic,
            np,
        )

    state = np.asarray(joint_action.get("vector"), dtype=np.float64).reshape(-1)
    if state.shape != (14,) or not np.all(np.isfinite(state)):
        raise ValueError("RoboTwin joint_action.vector must be a finite 14D state")
    if np.any(state[[6, 13]] < 0.0) or np.any(state[[6, 13]] > 1.0):
        raise ValueError("RoboTwin observed gripper state must be in [0, 1]")
    left_eef = np.asarray(endpose.get("left_endpose"), dtype=np.float64).reshape(-1)
    right_eef = np.asarray(endpose.get("right_endpose"), dtype=np.float64).reshape(-1)
    if left_eef.shape != (7,) or right_eef.shape != (7,):
        raise ValueError("RoboTwin left/right EEF world poses must each be 7D")
    if not np.all(np.isfinite(left_eef)) or not np.all(np.isfinite(right_eef)):
        raise ValueError("RoboTwin EEF world poses must be finite")

    success = _task_success_from_info(info)
    observation = {
        "backend": "robotwin",
        "wire_protocol": "enactive_canonical_observation_v1",
        "episode_id": episode_id,
        "simulator_episode_id": episode_id,
        "scene_id": task_name,
        "task_type": "manipulation",
        "split": config_name,
        "step_id": int(observation_sequence),
        "observation_sequence": int(observation_sequence),
        "instruction": str(instruction or ""),
        "task_success": success,
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "max_steps": int(max_steps),
        "take_action_cnt": int(step),
        "rgb": rgb_views["head"],
        "rgb_views": rgb_views,
        "depth": depth_views["head"],
        "depth_views": depth_views,
        "depth_unit": "m",
        "source_depth_unit": "mm",
        "depth_scale_to_m": 0.001,
        "camera_intrinsics_views": intrinsics,
        "camera_to_world": camera_to_world["head"],
        "camera_to_world_views": camera_to_world,
        "camera_calibration_convention": (
            "intrinsic_cv uses +x right,+y down,+z forward; camera_to_world maps "
            "[pixel_col*depth_m,pixel_row*depth_m,depth_m,1] to SAPIEN world"
        ),
        "camera_native_names": dict(_CAMERA_ALIASES),
        "proprio_state": np.ascontiguousarray(state, dtype=np.float32),
        "proprio_schema": list(_ACTION_SCHEMA),
        "geometry_frame": "sapien_world",
        "eef_poses": {
            arm: {"position_xyz": pose[:3].tolist(), "quaternion_xyzw": pose[[4, 5, 6, 3]].tolist(),
                  "frame": "sapien_world", "gripper_normalized": float(state[index])}
            for arm, pose, index in (("left", left_eef, 6), ("right", right_eef, 13))
        },
        "manipulation_capabilities": {
            "dual_arm": True,
            "mobile_base": False,
            "grasp_macros": False,
            "primitive_parameters": {"move_to": ["arm", "xyz"], "rotate_wrist": ["arm", "target_yaw"]},
            "arms": ["left", "right"],
            "camera_views": list(_CAMERA_ALIASES),
        },
        "last_primitive_result": dict(last_primitive_result or {}),
        "state_xyzyaw": np.zeros(4, dtype=np.float32),
        "manipulation_primitives": ["move_to", "rotate_wrist"],
    }
    unexpected = set(observation) - _PLANNER_VISIBLE_KEYS
    if unexpected:
        raise AssertionError("unexpected RoboTwin canonical fields: %r" % sorted(unexpected))
    return observation


def _load_task_config(root, task_name, config_name, planner_backend, max_steps, yaml):
    config_path = root / "task_config" / (config_name + ".yml")
    limits_path = root / "task_config" / "_eval_step_limit.yml"
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    with limits_path.open("r", encoding="utf-8") as stream:
        limits = yaml.safe_load(stream) or {}
    if task_name not in limits and max_steps is None:
        raise ValueError("RoboTwin has no official step limit for task %r" % task_name)
    config["task_name"] = task_name
    config["task_config"] = config_name
    config["planner_backend"] = planner_backend
    config["step_lim"] = int(max_steps if max_steps is not None else limits[task_name])
    config["render_freq"] = 0
    config["collect_data"] = False
    config["eval_video_log"] = False
    data_type = dict(config.get("data_type") or {})
    data_type.update(
        {
            "rgb": True,
            "depth": True,
            "endpose": True,
            "qpos": True,
            "pointcloud": False,
            "mesh_segmentation": False,
            "actor_segmentation": False,
        }
    )
    config["data_type"] = data_type
    return config


def _full_runtime_observation(env):
    sub_env = env.envs[0]
    with sub_env.lock:
        observation = sub_env.task.get_obs()
        instruction = sub_env.task.get_instruction() or sub_env.instruction
        step = int(sub_env.task.take_action_cnt)
    return observation, instruction, step


def _camera_objects(env):
    task = env.envs[0].task
    cameras = task.cameras
    result = {
        "left_wrist": cameras.left_camera,
        "right_wrist": cameras.right_camera,
    }
    for camera, name in zip(cameras.static_camera_list, cameras.static_camera_name):
        if name == "head_camera":
            result["head"] = camera
    return result


def _backprojection_errors(env, np):
    results = {}
    for alias, camera in _camera_objects(env).items():
        intrinsic = np.asarray(camera.get_intrinsic_matrix(), dtype=np.float64)
        cam2world_gl = np.asarray(camera.get_model_matrix(), dtype=np.float64)
        camera_to_world = _pixel_depth_to_world(cam2world_gl, intrinsic, np)
        position_gl = np.asarray(camera.get_picture("Position"), dtype=np.float64)
        depth_m = -position_gl[..., 2]
        valid = np.argwhere(
            np.isfinite(depth_m)
            & (depth_m > 1e-6)
            & np.isfinite(position_gl[..., :3]).all(axis=2)
        )
        if valid.size == 0:
            raise ValueError("RoboTwin %s camera has no valid depth pixels" % alias)
        sample_ids = np.linspace(0, len(valid) - 1, min(32, len(valid)), dtype=int)
        errors = []
        for row, col in valid[sample_ids]:
            depth = float(depth_m[row, col])
            world_from_cv = camera_to_world @ np.asarray(
                [float(col) * depth, float(row) * depth, depth, 1.0]
            )
            world_from_position = cam2world_gl @ np.r_[position_gl[row, col, :3], 1.0]
            errors.append(float(np.linalg.norm(world_from_cv[:3] - world_from_position[:3])))
        results[alias] = {
            "samples": len(errors),
            "max_error_m": max(errors),
            "mean_error_m": float(np.mean(errors)),
        }
    return results


def _execute_move_to(task, arguments, np):
    if not isinstance(arguments, dict):
        raise TypeError("RoboTwin move_to arguments must be a mapping")
    unexpected = set(arguments) - {"arm", "xyz", "grounding_id", "grounding_stage"}
    if unexpected:
        raise ValueError("RoboTwin move_to does not support %r" % sorted(unexpected))
    arm = str(arguments.get("arm") or "").strip().lower()
    if arm not in {"left", "right"}:
        raise ValueError("RoboTwin move_to requires arm='left' or arm='right'")
    target_xyz = np.asarray(arguments.get("xyz"), dtype=np.float64).reshape(-1)
    if target_xyz.shape != (3,) or not np.all(np.isfinite(target_xyz)):
        raise ValueError("RoboTwin move_to requires finite xyz=[x,y,z]")

    start_pose = np.asarray(task.get_arm_pose(arm), dtype=np.float64).reshape(-1)
    other_arm = "right" if arm == "left" else "left"
    other_start = np.asarray(task.get_arm_pose(other_arm), dtype=np.float64).reshape(-1)
    if start_pose.shape != (7,) or other_start.shape != (7,):
        raise ValueError("RoboTwin move_to requires two valid 7D EEF poses")
    target_pose = np.concatenate((target_xyz, start_pose[3:]))
    plan = task.left_move_to_pose(target_pose) if arm == "left" else task.right_move_to_pose(target_pose)
    execution_diagnostics = _failed_native_plan_diagnostics(task, arm, plan, np)
    planner_status = str(plan.get("status") or "Success") if isinstance(plan, dict) else "Failure"
    failed = plan is None or planner_status != "Success"
    if not failed:
        control = {
            "left_arm": plan if arm == "left" else None,
            "left_gripper": None,
            "right_arm": plan if arm == "right" else None,
            "right_gripper": None,
        }
        task.take_dense_action(control)

    final_pose = np.asarray(task.get_arm_pose(arm), dtype=np.float64).reshape(-1)
    other_final = np.asarray(task.get_arm_pose(other_arm), dtype=np.float64).reshape(-1)
    position_error = target_xyz - final_pose[:3]
    position_error_m = float(np.linalg.norm(position_error))
    converged = bool(not failed and position_error_m <= 0.02)
    return {
        "action": "move_to",
        "primitive": "move_to",
        "arm": arm,
        "target_xyz": target_xyz.round(6).tolist(),
        "start_eef_pose": start_pose.round(6).tolist(),
        "final_eef_pose": final_pose.round(6).tolist(),
        "position_error": position_error.round(6).tolist(),
        "position_error_m": round(position_error_m, 6),
        "converged": converged,
        "stalled": bool(not failed and not converged),
        "failed": bool(failed),
        "planner_status": planner_status,
        "other_arm": other_arm,
        "other_arm_start_eef_pose": other_start.round(6).tolist(),
        "other_arm_final_eef_pose": other_final.round(6).tolist(),
        "other_arm_position_drift_m": round(float(np.linalg.norm(other_final[:3] - other_start[:3])), 9),
        "_execution_diagnostics": execution_diagnostics,
    }


def _wrap_angle(value, np):
    return float(np.arctan2(np.sin(float(value)), np.cos(float(value))))


def _rotation_from_wxyz(quaternion, np):
    from scipy.spatial.transform import Rotation

    value = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if value.shape != (4,) or not np.all(np.isfinite(value)):
        raise ValueError("RoboTwin EEF quaternion must be finite wxyz")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("RoboTwin EEF quaternion norm must be positive")
    wxyz = value / norm
    return Rotation.from_quat(wxyz[[1, 2, 3, 0]])


def _wxyz_from_rotation(rotation, np):
    xyzw = np.asarray(rotation.as_quat(), dtype=np.float64)
    return xyzw[[3, 0, 1, 2]]


def _world_yaw(rotation, np):
    matrix = rotation.as_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _execute_rotate_wrist(task, arguments, np):
    from scipy.spatial.transform import Rotation

    if not isinstance(arguments, dict):
        raise TypeError("RoboTwin rotate_wrist arguments must be a mapping")
    unexpected = set(arguments) - {"arm", "target_yaw", "grounding_id", "grounding_stage"}
    if unexpected:
        raise ValueError("RoboTwin rotate_wrist does not support %r" % sorted(unexpected))
    arm = str(arguments.get("arm") or "").strip().lower()
    if arm not in {"left", "right"}:
        raise ValueError("RoboTwin rotate_wrist requires arm='left' or arm='right'")
    try:
        target_yaw = float(arguments["target_yaw"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("RoboTwin rotate_wrist requires finite target_yaw") from exc
    if not np.isfinite(target_yaw):
        raise ValueError("RoboTwin rotate_wrist requires finite target_yaw")

    start_pose = np.asarray(task.get_arm_pose(arm), dtype=np.float64).reshape(-1)
    other_arm = "right" if arm == "left" else "left"
    other_start = np.asarray(task.get_arm_pose(other_arm), dtype=np.float64).reshape(-1)
    if (
        start_pose.shape != (7,)
        or other_start.shape != (7,)
        or not np.all(np.isfinite(start_pose))
        or not np.all(np.isfinite(other_start))
    ):
        raise ValueError("RoboTwin rotate_wrist requires two finite 7D EEF poses")

    start_rotation = _rotation_from_wxyz(start_pose[3:], np)
    start_yaw = _world_yaw(start_rotation, np)
    wrapped_correction = _wrap_angle(target_yaw - start_yaw, np)
    world_z_correction = Rotation.from_rotvec([0.0, 0.0, wrapped_correction])
    target_rotation = world_z_correction * start_rotation
    target_pose = np.concatenate((start_pose[:3], _wxyz_from_rotation(target_rotation, np)))

    plan = task.left_move_to_pose(target_pose) if arm == "left" else task.right_move_to_pose(target_pose)
    execution_diagnostics = _failed_native_plan_diagnostics(task, arm, plan, np)
    planner_status = str(plan.get("status") or "Success") if isinstance(plan, dict) else "Failure"
    failed = plan is None or planner_status != "Success"
    if not failed:
        control = {
            "left_arm": plan if arm == "left" else None,
            "left_gripper": None,
            "right_arm": plan if arm == "right" else None,
            "right_gripper": None,
        }
        failed = task.take_dense_action(control) is False
        if failed:
            planner_status = "ExecutionFailure"

    final_pose = np.asarray(task.get_arm_pose(arm), dtype=np.float64).reshape(-1)
    other_final = np.asarray(task.get_arm_pose(other_arm), dtype=np.float64).reshape(-1)
    if (
        final_pose.shape != (7,)
        or other_final.shape != (7,)
        or not np.all(np.isfinite(final_pose))
        or not np.all(np.isfinite(other_final))
    ):
        raise ValueError("RoboTwin rotate_wrist produced a non-finite EEF pose")
    final_rotation = _rotation_from_wxyz(final_pose[3:], np)
    final_yaw = _world_yaw(final_rotation, np)
    yaw_error = _wrap_angle(final_yaw - target_yaw, np)
    position_drift = float(np.linalg.norm(final_pose[:3] - start_pose[:3]))
    orientation_change = float((final_rotation * start_rotation.inv()).magnitude())
    converged = bool(not failed and abs(yaw_error) <= 0.02 and position_drift <= 0.02)
    other_drift = float(np.linalg.norm(other_final[:3] - other_start[:3]))
    return {
        "action": "rotate_wrist",
        "primitive": "rotate_wrist",
        "arm": arm,
        "target_yaw_rad": target_yaw,
        "start_yaw_rad": start_yaw,
        "final_yaw_rad": final_yaw,
        "yaw_error_rad": yaw_error,
        "wrapped_yaw_correction_rad": wrapped_correction,
        "start_eef_pose": start_pose.round(6).tolist(),
        "target_eef_pose": target_pose.round(6).tolist(),
        "final_eef_pose": final_pose.round(6).tolist(),
        "position_drift_m": round(position_drift, 9),
        "orientation_change_rad": orientation_change,
        "planner_status": planner_status,
        "converged": converged,
        "stalled": bool(not failed and not converged),
        "failed": bool(failed),
        "other_arm": other_arm,
        "other_arm_start_eef_pose": other_start.round(6).tolist(),
        "other_arm_final_eef_pose": other_final.round(6).tolist(),
        "other_arm_position_drift_m": round(other_drift, 9),
        "_execution_diagnostics": execution_diagnostics,
    }


def _serve(args):
    import numpy as np
    import yaml

    root = Path(args.robotwin_root).expanduser().resolve()
    if os.environ.get("ROBOTWIN_PATH") != str(root) or os.environ.get("ASSETS_PATH") != str(root):
        raise RuntimeError("RoboTwin worker requires explicit ROBOTWIN_PATH and ASSETS_PATH")
    from robotwin.envs.vector_env import VectorEnv

    config = _load_task_config(
        root,
        args.task_name,
        args.config_name,
        args.planner_backend,
        args.max_steps,
        yaml,
    )
    max_steps = int(config["step_lim"])
    episodes = _episode_catalog(
        args.task_name,
        args.config_name,
        args.seed,
        args.num_episodes,
        args.trials_per_task,
        max_steps,
        args.execute_horizon,
    )
    _send(
        {
            "ok": True,
            "runtime": "robotwin_vector_env",
            "episodes": episodes,
            "action_dim": 14,
            "planner_backend": args.planner_backend,
        }
    )
    env = None
    active_episode_id = ""
    last_info = {"success": False}
    observation_sequence = 0
    last_primitive_result = {}
    try:
        while True:
            command = _receive()
            kind = command.get("command")
            if kind == "close":
                if env is not None:
                    env.close()
                    env = None
                _send({"ok": True})
                return
            if kind == "reset":
                if env is not None:
                    env.close()
                seed = int(command["seed"])
                trial = int(command["trial"])
                expected = _episode_id(args.task_name, args.config_name, seed, trial)
                if str(command.get("episode_id") or "") != expected:
                    raise ValueError("RoboTwin reset episode_id does not match task/config/seed/trial")
                env = VectorEnv(dict(config), 1, env_seeds=[seed])
                env.reset(env_seeds=[seed])
                active_episode_id = expected
                last_info = {"success": False}
                observation_sequence = 0
                last_primitive_result = {}
                runtime_obs, instruction, step = _full_runtime_observation(env)
                observation = _canonical_observation(
                    runtime_obs,
                    instruction=instruction,
                    episode_id=active_episode_id,
                    task_name=args.task_name,
                    config_name=args.config_name,
                    step=step,
                    observation_sequence=observation_sequence,
                    max_steps=max_steps,
                    reward=0.0,
                    terminated=False,
                    truncated=False,
                    info=last_info,
                    last_primitive_result=last_primitive_result,
                    np=np,
                )
                _send({"ok": True, "observation": observation})
                continue
            if env is None:
                raise RuntimeError("RoboTwin worker command requires reset first")
            if kind == "step":
                actions = _validate_native_actions(command.get("actions"), np)
                execution_trace = _native_execution_trace(actions, np)
                before = int(env.envs[0].task.take_action_cnt)
                sequence_before = observation_sequence
                _, rewards, terminated, truncated, infos, executed_count = _step_native_chunk(env, actions, np)
                requested_count = len(actions)
                actions = actions[:executed_count]
                last_info = infos[0] if infos else {"success": False}
                observation_sequence += 1
                runtime_obs, instruction, step = _full_runtime_observation(env)
                last_primitive_result = _joint_action_result(
                    actions=actions,
                    step_before=before,
                    step_after=step,
                    observation_sequence=observation_sequence,
                    info=last_info,
                )
                observation = _canonical_observation(
                    runtime_obs,
                    instruction=instruction,
                    episode_id=active_episode_id,
                    task_name=args.task_name,
                    config_name=args.config_name,
                    step=step,
                    observation_sequence=observation_sequence,
                    max_steps=max_steps,
                    reward=_scalar(rewards[0], np),
                    terminated=bool(_scalar(terminated[0], np, kind=int)),
                    truncated=bool(_scalar(truncated[0], np, kind=int)),
                    info=last_info,
                    last_primitive_result=last_primitive_result,
                    np=np,
                )
                _send(
                    {
                        "ok": True,
                        "observation": observation,
                        "execution": {
                            "take_action_cnt_before": before,
                            "take_action_cnt_after": step,
                            "actions_executed": executed_count,
                            "requested_execution_horizon": requested_count,
                            "actual_executed_steps": executed_count,
                            "observation_sequence_before": sequence_before,
                            "observation_sequence_after": observation_sequence,
                            **execution_trace,
                        },
                    }
                )
                continue
            if kind == "primitive":
                name = str(command.get("name") or "")
                if name not in {"move_to", "rotate_wrist"}:
                    raise ValueError("Unknown RoboTwin manipulation primitive: %r" % name)
                before = observation_sequence
                task = env.envs[0].task
                with env.envs[0].lock:
                    execute = _execute_move_to if name == "move_to" else _execute_rotate_wrist
                    result = execute(task, command.get("arguments") or {}, np)
                    execution_diagnostics = result.pop("_execution_diagnostics", None)
                    success = bool(task.check_success())
                    if success:
                        task.eval_success = True
                if name == "move_to" or not result["failed"]:
                    observation_sequence += 1
                result["observation_sequence_before"] = before
                result["observation_sequence_after"] = observation_sequence
                last_primitive_result = result
                last_info = {"success": success}
                runtime_obs, instruction, step = _full_runtime_observation(env)
                truncated = bool(step >= max_steps and not success)
                observation = _canonical_observation(
                    runtime_obs,
                    instruction=instruction,
                    episode_id=active_episode_id,
                    task_name=args.task_name,
                    config_name=args.config_name,
                    step=step,
                    observation_sequence=observation_sequence,
                    max_steps=max_steps,
                    reward=float(success),
                    terminated=success,
                    truncated=truncated,
                    info=last_info,
                    last_primitive_result=last_primitive_result,
                    np=np,
                )
                response = {"ok": True, "observation": observation, "primitive_result": result}
                if execution_diagnostics is not None:
                    response["execution_diagnostics"] = execution_diagnostics
                _send(response)
                continue
            if kind == "backprojection_check":
                _send({"ok": True, "backprojection": _backprojection_errors(env, np)})
                continue
            raise ValueError("Unknown RoboTwin worker command: %r" % kind)
    finally:
        if env is not None:
            env.close()


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--task-name", default="click_bell")
    parser.add_argument("--config-name", default="demo_clean")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--trials-per-task", type=int, default=1)
    parser.add_argument("--execute-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--planner-backend", choices=("mplib",), default="mplib")
    parser.add_argument("--max-steps", type=int)
    return parser.parse_args()


def _set_connection(conn):
    global _CONNECTION
    _CONNECTION = conn


def main():
    return _worker_common.run_rpc_worker_main(_parse_args, _serve, _set_connection, _receive, _send)


if __name__ == "__main__":
    raise SystemExit(main())
