#!/usr/bin/env python3
"""Isolated RoboCasa worker used by the MuJoCo simulator client."""

from __future__ import annotations

import argparse
import math
import os
import sys


_CAMERA_ALIASES = {
    "base": "robot0_agentview_left",
    "agentview_right": "robot0_agentview_right",
    "left_wrist": "robot0_eye_in_hand",
}
_MANIPULATION_PRIMITIVES = (
    "move_to",
    "move_pose",
    "rotate_wrist",
    "rotate_pitch",
    "set_gripper",
    "release",
    "move_base",
    "navigate_to",
)
_ROTATION_POSITION_TOL_M = 0.03
_ROTATION_POSITION_ABORT_M = 0.08
_ROTATION_POSITION_STEP_CLIP_M = 0.01
_NATIVE_ACTION_DIMS = {
    "end_effector_position": 3,
    "end_effector_rotation": 3,
    "gripper_close": 1,
    "base_motion": 4,
    "control_mode": 1,
}
_EXECUTED_STEP_STATE_DIMS = {
    "end_effector_position_relative": 3,
    "end_effector_rotation_relative": 4,
    "gripper_qpos": 2,
    "base_position": 3,
    "base_rotation": 4,
}


_CONNECTION = None
sys.stdout = sys.stderr
_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
_LOCAL_IMPORT_DIRS = {_SCRIPT_DIR, os.path.dirname(_SCRIPT_DIR)}
try:
    import _worker_common
except ImportError:
    from enactive.runtime.simulator.mujoco import _worker_common
sys.path[:] = [entry for entry in sys.path if os.path.realpath(entry or os.curdir) not in _LOCAL_IMPORT_DIRS]


def _receive():
    return _CONNECTION.recv()


def _send(value):
    _CONNECTION.send(value)


def _quat2axisangle(quat, np):
    quat = np.asarray(quat, dtype=np.float64).reshape(-1)
    if quat.size == 3:
        return quat.astype(np.float64, copy=False)
    if quat.size != 4:
        return np.zeros(3, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros(3, dtype=np.float64)
    quat = quat / norm
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3, dtype=np.float64)
    return (quat[:3] * 2.0 * math.acos(float(quat[3]))) / den


def _quat_yaw_xyzw(quat, np):
    quat = np.asarray(quat, dtype=np.float64).reshape(-1)
    if quat.size == 1:
        return float(quat[0])
    if quat.size == 3:
        return float(quat[2])
    if quat.size != 4:
        return 0.0
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12 or not np.isfinite(norm):
        return 0.0
    x, y, z, w = (quat / norm).tolist()
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _rgb(obs, key, np):
    image = np.asarray(obs[key])
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("%s must be an HWC RGB image, got %r" % (key, image.shape))
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    return np.ascontiguousarray(image)


def _camera_key(camera_name):
    if camera_name == "robot0_agentview_left":
        return "video.robot0_agentview_left"
    if camera_name == "robot0_agentview_right":
        return "video.robot0_agentview_right"
    if camera_name == "robot0_eye_in_hand":
        return "video.robot0_eye_in_hand"
    return "video.%s" % camera_name


def _array(obs, key, np, *, default=None):
    if key not in obs:
        if default is None:
            raise KeyError(key)
        return np.asarray(default, dtype=np.float32)
    return np.asarray(obs[key], dtype=np.float32).reshape(-1)


def _unwrap_env(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        current = current.env
    return current


def _sim_from_env(env):
    return _unwrap_env(env).sim


def _task_instruction(env, obs, fallback):
    raw = obs.get("annotation.human.task_description")
    if raw is not None:
        text = str(raw).strip()
        if text:
            return text
    try:
        text = str(_unwrap_env(env).get_ep_meta().get("lang", "")).strip()
    except Exception:  # noqa: BLE001
        text = ""
    return text or fallback


def _check_success(env):
    try:
        return bool(_unwrap_env(env)._check_success())
    except Exception:  # noqa: BLE001
        return False


def _update_episode_terminal_state(state, env, task_success, max_steps, *, native_done=False):
    if task_success:
        state["success"] = True
    if task_success or native_done or state["action_steps"] >= max_steps:
        state["done"] = True
    return state["done"]


def _camera_pixel_to_world(sim, camera_name, height, width, np):
    from robosuite.utils.camera_utils import (
        get_camera_extrinsic_matrix,
        get_camera_intrinsic_matrix,
    )

    camera_pose = np.asarray(get_camera_extrinsic_matrix(sim, camera_name), dtype=np.float64)
    intrinsic = np.asarray(get_camera_intrinsic_matrix(sim, camera_name, int(height), int(width)), dtype=np.float64)
    intrinsic_4 = np.eye(4, dtype=np.float64)
    intrinsic_4[:3, :3] = intrinsic
    world_to_pixel = intrinsic_4 @ np.linalg.inv(camera_pose)
    return np.linalg.inv(world_to_pixel).astype(np.float64)


def _metric_depth(sim, normalized_depth, np):
    from robosuite.utils.camera_utils import get_real_depth_map

    depth = np.asarray(normalized_depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return np.ascontiguousarray(get_real_depth_map(sim, depth)).astype(np.float32)


def _depth(obs, sim, camera_name, np):
    depth_key = "%s_depth" % _camera_key(camera_name)
    if depth_key not in obs:
        raise KeyError(depth_key)
    return _metric_depth(sim, obs[depth_key], np)


def _render_calibrated_view(env, camera_name, resolution, np):
    sim = _sim_from_env(env)
    rgb, depth = sim.render(
        camera_name=camera_name,
        width=int(resolution),
        height=int(resolution),
        depth=True,
    )
    rgb = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1])
    metric_depth = _metric_depth(sim, np.asarray(depth)[::-1], np)
    transform = _camera_pixel_to_world(sim, camera_name, rgb.shape[0], rgb.shape[1], np)
    return rgb, metric_depth, transform


def _camera_view(obs, env, view_name, np):
    camera_name = _CAMERA_ALIASES[view_name]
    rgb = _rgb(obs, _camera_key(camera_name), np)
    sim = _sim_from_env(env)
    depth = _depth(obs, sim, camera_name, np)
    if depth.shape != rgb.shape[:2]:
        raise ValueError("%s depth shape %r does not match RGB shape %r" % (camera_name, depth.shape, rgb.shape[:2]))
    transform = _camera_pixel_to_world(sim, camera_name, rgb.shape[0], rgb.shape[1], np)
    return rgb, depth, transform


def _world_eef_pose(env, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    eef_pos = np.asarray(robot.sim.data.site_xpos[robot.eef_site_id[arm]], dtype=np.float32).reshape(3)
    eef_quat = np.asarray(
        robot.sim.data.get_body_xquat(robot.robot_model.eef_name[arm]),
        dtype=np.float64,
    ).reshape(4)
    eef_quat_xyzw = eef_quat[[1, 2, 3, 0]]
    return eef_pos, eef_quat_xyzw.astype(np.float32)


_normalized_quat_xyzw = _worker_common.normalized_quat_xyzw


_quat_matrix_xyzw = _worker_common.quat_matrix_xyzw


def _matrix_to_axis_angle(rotation, np):
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cos_angle = float(np.clip((float(np.trace(rotation)) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(math.acos(cos_angle))
    if angle <= 1e-9:
        return np.zeros(3, dtype=np.float64)
    if abs(math.pi - angle) <= 1e-5:
        axis = np.empty(3, dtype=np.float64)
        axis[0] = math.sqrt(max(0.0, (rotation[0, 0] + 1.0) * 0.5))
        axis[1] = math.sqrt(max(0.0, (rotation[1, 1] + 1.0) * 0.5))
        axis[2] = math.sqrt(max(0.0, (rotation[2, 2] + 1.0) * 0.5))
        axis[1] = math.copysign(axis[1], rotation[0, 1] + rotation[1, 0])
        axis[2] = math.copysign(axis[2], rotation[0, 2] + rotation[2, 0])
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-9:
            return np.zeros(3, dtype=np.float64)
        return axis / norm * angle
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


def _axis_angle_to_matrix(vec, np):
    vec = np.asarray(vec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = (vec / angle).tolist()
    c = math.cos(angle)
    s = math.sin(angle)
    c1 = 1.0 - c
    return np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=np.float64,
    )


_quat_angle_distance = _worker_common.quat_angle_distance


def _eef_yaw(quat, np):
    rotation = _quat_matrix_xyzw(quat, np)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def _eef_pitch(quat, np):
    rotation = _quat_matrix_xyzw(quat, np)
    return float(np.arctan2(rotation[1, 2], -rotation[2, 2]))


def _world_axis_rotation(axis, angle, np):
    if axis == "x":
        vec = np.asarray([float(angle), 0.0, 0.0], dtype=np.float64)
    elif axis == "z":
        vec = np.asarray([0.0, 0.0, float(angle)], dtype=np.float64)
    else:
        raise ValueError("unsupported world rotation axis: %r" % (axis,))
    return _axis_angle_to_matrix(vec, np)


def _gripper_qpos(obs, np):
    return _array(obs, "state.gripper_qpos", np, default=[0.0, 0.0]).astype(np.float64)


def _gripper_opening(obs, np):
    return float(np.abs(_gripper_qpos(obs, np)).sum())


def _flatten_geom_names(value):
    if isinstance(value, str):
        return [value]
    names = []
    if isinstance(value, (list, tuple, set)):
        for item in value:
            names.extend(_flatten_geom_names(item))
    return names


def _body_subtree_geom_names(model, root_body_id):
    """Return every named geom attached to a body or one of its descendants."""

    root = int(root_body_id)
    names = set()
    parent_ids = getattr(model, "body_parentid", ())
    geom_body_ids = getattr(model, "geom_bodyid", ())
    for geom_id in range(int(getattr(model, "ngeom", len(geom_body_ids)))):
        body_id = int(geom_body_ids[geom_id])
        current = body_id
        belongs = current == root
        visited = set()
        while not belongs and current > 0 and current not in visited:
            visited.add(current)
            current = int(parent_ids[current])
            belongs = current == root
        if not belongs:
            continue
        name = model.geom_id2name(geom_id)
        if name:
            names.add(str(name))
    return names


def _classify_finger_target_contacts(model, contacts, target_geoms, left_geoms, right_geoms):
    pairs = []
    left_contact = False
    right_contact = False
    for contact in contacts:
        first = model.geom_id2name(contact.geom1)
        second = model.geom_id2name(contact.geom2)
        if first is None or second is None:
            continue
        target_name = first if first in target_geoms else second if second in target_geoms else None
        finger_name = second if first in target_geoms else first if second in target_geoms else None
        if target_name is None or finger_name is None:
            continue
        is_left = finger_name in left_geoms
        is_right = finger_name in right_geoms
        if not is_left and not is_right:
            continue
        left_contact = left_contact or is_left
        right_contact = right_contact or is_right
        pairs.append([finger_name, target_name])
    classification = (
        "both"
        if left_contact and right_contact
        else "left"
        if left_contact
        else "right"
        if right_contact
        else "none"
    )
    return {
        "classification": classification,
        "left": left_contact,
        "right": right_contact,
        "pairs": pairs,
        "two_finger_grasp": bool(left_contact and right_contact),
    }


def _debug_target_state(env, obs, np):
    """Collect privileged target/contact state for client-side debug artifacts only."""

    try:
        kitchen = _unwrap_env(env)
        objects = getattr(kitchen, "objects", {})
        target = objects.get("obj") if isinstance(objects, dict) else None
        if target is None:
            return {"available": False, "reason": "task target object 'obj' is unavailable"}
        body_ids = getattr(kitchen, "obj_body_id", {})
        body_id = None
        for key in (getattr(target, "name", None), "obj"):
            if key in body_ids:
                body_id = int(body_ids[key])
                break
        if body_id is None:
            return {"available": False, "reason": "task target body id is unavailable"}

        sim = kitchen.sim
        declared_target_geoms = set(_flatten_geom_names(getattr(target, "contact_geoms", [])))
        subtree_target_geoms = _body_subtree_geom_names(sim.model, body_id)
        target_geoms = declared_target_geoms | subtree_target_geoms
        robot = kitchen.robots[0]
        arm = robot.arms[0]
        gripper = robot.gripper[arm]
        important = getattr(gripper, "important_geoms", {})
        left_geoms = set(_flatten_geom_names(important.get("left_fingerpad", [])))
        right_geoms = set(_flatten_geom_names(important.get("right_fingerpad", [])))
        finger_contacts = _classify_finger_target_contacts(
            sim.model,
            sim.data.contact[: sim.data.ncon],
            target_geoms,
            left_geoms,
            right_geoms,
        )
        eef_pos, eef_quat = _world_eef_pose(env, np)
        try:
            language = str(kitchen.get_obj_lang()).strip()
        except Exception:  # noqa: BLE001
            language = ""
        return {
            "available": True,
            "target_key": "obj",
            "target_name": str(getattr(target, "name", "obj")),
            "target_language": language,
            "object_pose": {
                "position_xyz": np.asarray(sim.data.body_xpos[body_id], dtype=np.float64).round(8).tolist(),
                "quaternion_wxyz": np.asarray(sim.data.body_xquat[body_id], dtype=np.float64).round(8).tolist(),
            },
            "eef_pose": {
                "position_xyz": np.asarray(eef_pos, dtype=np.float64).round(8).tolist(),
                "quaternion_xyzw": np.asarray(eef_quat, dtype=np.float64).round(8).tolist(),
            },
            "gripper_qpos": _gripper_qpos(obs, np).round(8).tolist(),
            "gripper_opening_m": _gripper_opening(obs, np),
            "finger_contacts": {
                **finger_contacts,
                "target_geom_count": len(target_geoms),
                "declared_target_geom_count": len(declared_target_geoms),
                "subtree_target_geom_count": len(subtree_target_geoms),
            },
        }
    except Exception as exc:  # noqa: BLE001 - debug collection must never affect control
        return {"available": False, "reason": f"debug target state failed: {exc}"}


def _base_transform(env, np):
    robot = _unwrap_env(env).robots[0]
    site_name = robot.robot_model.base.correct_naming("center")
    site_id = robot.sim.model.site_name2id(site_name)
    position = np.asarray(robot.sim.data.site_xpos[site_id], dtype=np.float64).reshape(3).copy()
    rotation = np.asarray(robot.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
    yaw = float(math.atan2(float(rotation[1, 0]), float(rotation[0, 0])))
    return position, rotation, yaw


def _base_pose(env, np):
    position, _rotation, yaw = _base_transform(env, np)
    return {"xyz": position.round(6).tolist(), "yaw": yaw}


def _position_in_frame(origin, rotation, position, np):
    return np.asarray(rotation, dtype=np.float64).reshape(3, 3).T @ (
        np.asarray(position, dtype=np.float64).reshape(3) - np.asarray(origin, dtype=np.float64).reshape(3)
    )


def _camera_positions(env, np):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix

    sim = _sim_from_env(env)
    positions = {}
    for alias, camera_name in (("base", "robot0_agentview_left"), ("left_wrist", "robot0_eye_in_hand")):
        transform = np.asarray(get_camera_extrinsic_matrix(sim, camera_name), dtype=np.float64).reshape(4, 4)
        positions[alias] = transform[:3, 3].round(6).tolist()
    return positions


def _arm_origin(env, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    position, rotation = robot.composite_controller.get_controller_base_pose(controller_name=arm)
    return np.asarray(position, dtype=np.float64).reshape(3), np.asarray(rotation, dtype=np.float64).reshape(3, 3)


def _arm_position_scale(env, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    controller = robot.composite_controller.get_controller(arm)
    input_min = np.asarray(controller.input_min[:3], dtype=np.float64)
    input_max = np.asarray(controller.input_max[:3], dtype=np.float64)
    output_min = np.asarray(controller.output_min[:3], dtype=np.float64)
    output_max = np.asarray(controller.output_max[:3], dtype=np.float64)
    scale = (output_max - output_min) / np.maximum(input_max - input_min, 1e-9)
    return np.maximum(np.abs(scale), 1e-9)


def _arm_rotation_scale(env, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    controller = robot.composite_controller.get_controller(arm)
    input_min = np.asarray(controller.input_min[3:6], dtype=np.float64)
    input_max = np.asarray(controller.input_max[3:6], dtype=np.float64)
    output_min = np.asarray(controller.output_min[3:6], dtype=np.float64)
    output_max = np.asarray(controller.output_max[3:6], dtype=np.float64)
    scale = (output_max - output_min) / np.maximum(input_max - input_min, 1e-9)
    return np.maximum(np.abs(scale), 1e-9)


def _raw_hold_action(env, np):
    robot = _unwrap_env(env).robots[0]
    low, _high = robot.composite_controller.action_limits
    action = np.zeros_like(np.asarray(low, dtype=np.float32))
    if action.size:
        action[-1] = -1.0
    return action


def _raw_arm_action(env, error_world, rotation_error_world, position_step_clip, rotation_step_clip, gripper, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    robot.composite_controller.update_state()
    action = _raw_hold_action(env, np)
    if gripper is not None:
        gripper_name = robot.get_gripper_name(arm)
        gripper_start, gripper_end = robot.composite_controller._action_split_indexes[gripper_name]
        action[gripper_start:gripper_end] = np.full(
            gripper_end - gripper_start,
            float(np.clip(gripper, -1.0, 1.0)),
            dtype=np.float32,
        )
    _origin_pos, origin_rotation = _arm_origin(env, np)
    error_arm = origin_rotation.T @ np.asarray(error_world, dtype=np.float64).reshape(3)
    delta_arm = np.clip(error_arm, -float(position_step_clip), float(position_step_clip))
    position_scale = _arm_position_scale(env, np)
    rotation_arm = origin_rotation.T @ np.asarray(rotation_error_world, dtype=np.float64).reshape(3)
    rotation_delta_arm = np.clip(rotation_arm, -float(rotation_step_clip), float(rotation_step_clip))
    rotation_scale = _arm_rotation_scale(env, np)
    arm_command = np.zeros(6, dtype=np.float32)
    arm_command[:3] = np.clip(delta_arm / position_scale, -1.0, 1.0).astype(np.float32)
    arm_command[3:6] = np.clip(rotation_delta_arm / rotation_scale, -1.0, 1.0).astype(np.float32)
    start, end = robot.composite_controller._action_split_indexes[arm]
    action[start:end] = arm_command[: end - start]
    return action


def _raw_move_to_action(env, error_world, step_clip, np):
    return _raw_arm_action(env, error_world, [0.0, 0.0, 0.0], step_clip, 0.0, None, np)


def _raw_gripper_action(env, gripper, np):
    robot = _unwrap_env(env).robots[0]
    arm = robot.arms[0]
    action = _raw_hold_action(env, np)
    gripper_name = robot.get_gripper_name(arm)
    start, end = robot.composite_controller._action_split_indexes[gripper_name]
    action[start:end] = np.full(end - start, float(np.clip(gripper, -1.0, 1.0)), dtype=np.float32)
    return action


def _raw_base_action(env, base_local_velocity, yaw_velocity, np):
    robot = _unwrap_env(env).robots[0]
    action = _raw_hold_action(env, np)
    base_name = getattr(robot, "base", "base")
    start, end = robot.composite_controller._action_split_indexes[base_name]
    command = np.zeros(end - start, dtype=np.float32)
    command[:2] = np.asarray(base_local_velocity, dtype=np.float64).reshape(2)[:2].astype(np.float32)
    if command.size >= 3:
        command[2] = float(yaw_velocity)
    action[start:end] = np.clip(command, -1.0, 1.0)
    action[-1] = 1.0
    return action


def _robocasa_gym_wrapper(env):
    current = env
    seen = set()
    while hasattr(current, "env") and id(current) not in seen:
        seen.add(id(current))
        if current.__class__.__module__ == "robocasa.wrappers.gym_wrapper":
            return current
        current = current.env
    if current.__class__.__module__ == "robocasa.wrappers.gym_wrapper":
        return current
    raise RuntimeError("Could not locate RoboCasaGymEnv wrapper")


def _step_raw_action(env, action, np):
    wrapper = _robocasa_gym_wrapper(env)
    raw_env = _unwrap_env(env)
    raw_obs, reward, done, info = raw_env.step(np.asarray(action, dtype=np.float32))
    obs = wrapper.get_observation(raw_obs)
    success = bool(raw_env._check_success())
    info["success"] = success
    return obs, 1.0 if success else float(reward), bool(done), False, info


def _validated_native_action_chunk(command, np):
    actions = np.asarray(command.get("actions"), dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 12 or not actions.shape[0] or not np.isfinite(actions).all():
        raise ValueError("RoboCasa native actions must be a finite nonempty [H,12] array")
    arrays = {}
    offset = 0
    for name, dim in _NATIVE_ACTION_DIMS.items():
        arrays[name] = actions[:, offset:offset + dim]
        offset += dim
    return arrays, len(actions)


def _native_gym_action(arrays, index, env, np):
    gym_action = {"action." + name: np.ascontiguousarray(value[index]) for name, value in arrays.items()}
    if not env.action_space.contains(gym_action):
        summary = {key: value.tolist() for key, value in gym_action.items()}
        raise ValueError("RoboCasa native action %d is outside Gym action_space: %r" % (index, summary))
    return gym_action


def _executed_step_observation(state, terminated, truncated, motion_delta, np):
    obs = state["obs"]
    model_state = {
        "end_effector_position_relative": _array(obs, "state.end_effector_position_relative", np),
        "end_effector_rotation_relative": _array(obs, "state.end_effector_rotation_relative", np),
        "gripper_qpos": _array(obs, "state.gripper_qpos", np),
        "base_position": _array(obs, "state.base_position", np),
        "base_rotation": _array(obs, "state.base_rotation", np),
    }
    for key, dim in _EXECUTED_STEP_STATE_DIMS.items():
        value = np.asarray(model_state[key], dtype=np.float32).reshape(-1)
        if value.shape != (dim,) or not np.all(np.isfinite(value)):
            raise ValueError("executed step state %s must be finite [%d], got %r" % (key, dim, value.shape))
        model_state[key] = np.ascontiguousarray(value)
    return {
        "rgb_views": {
            "base": _rgb(obs, "video.robot0_agentview_left", np).copy(),
            "agentview_right": _rgb(obs, "video.robot0_agentview_right", np).copy(),
            "left_wrist": _rgb(obs, "video.robot0_eye_in_hand", np).copy(),
        },
        "model_state": model_state,
        "episode_id": state["episode_id"],
        "step_id": int(state["action_steps"]),
        "task_success": bool(state["success"]),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "motion_delta": dict(motion_delta),
    }


def _recorded_env_step(state, env, step_fn, frames, executed_observations, max_steps, np):
    before_eef_pos, before_eef_quat = _world_eef_pose(env, np)
    before_base = _base_pose(env, np)
    frames.append(_rgb(state["obs"], "video.robot0_agentview_left", np))
    obs, reward, terminated, truncated, info = step_fn()
    state["obs"] = obs
    state["action_steps"] += 1
    task_success = bool(info.get("success", False))
    _update_episode_terminal_state(
        state,
        env,
        task_success,
        max_steps,
        native_done=bool(terminated or truncated),
    )
    after_eef_pos, after_eef_quat = _world_eef_pose(env, np)
    after_base = _base_pose(env, np)
    motion_delta = {
        "eef_translation_m": float(np.linalg.norm(after_eef_pos - before_eef_pos)),
        "eef_rotation_rad": _quat_angle_distance(before_eef_quat, after_eef_quat, np),
        "base_translation_m": float(
            np.linalg.norm(
                np.asarray(after_base["xyz"], dtype=np.float64)
                - np.asarray(before_base["xyz"], dtype=np.float64)
            )
        ),
        "base_rotation_rad": abs(_wrap_angle(after_base["yaw"] - before_base["yaw"], np)),
    }
    executed_observations.append(
        _executed_step_observation(state, terminated, truncated, motion_delta, np)
    )
    return reward, bool(terminated), bool(truncated), info, motion_delta


def _wire_observation(state, env, np):
    obs = state["obs"]
    base, base_depth, base_transform = _camera_view(obs, env, "base", np)
    right = _rgb(obs, "video.robot0_agentview_right", np)
    wrist, wrist_depth, wrist_transform = _camera_view(obs, env, "left_wrist", np)

    eef_pos, eef_quat = _world_eef_pose(env, np)
    gripper = _array(obs, "state.gripper_qpos", np, default=[0.0, 0.0])
    proprio = np.concatenate((eef_pos, _quat2axisangle(eef_quat, np).astype(np.float32), gripper)).astype(np.float32)

    base_pos = _array(obs, "state.base_position", np, default=[0.0, 0.0, 0.0])[:3]
    base_quat = _array(obs, "state.base_rotation", np, default=[0.0, 0.0, 0.0, 1.0])
    native_state = {
        "end_effector_position_relative": _array(obs, "state.end_effector_position_relative", np),
        "end_effector_rotation_relative": _array(obs, "state.end_effector_rotation_relative", np),
        "gripper_qpos": gripper,
        "base_position": base_pos,
        "base_rotation": base_quat,
    }
    expected_state_dims = {
        "end_effector_position_relative": 3,
        "end_effector_rotation_relative": 4,
        "gripper_qpos": 2,
        "base_position": 3,
        "base_rotation": 4,
    }
    for key, dim in expected_state_dims.items():
        value = np.asarray(native_state[key], dtype=np.float32).reshape(-1)
        if value.shape != (dim,) or not np.all(np.isfinite(value)):
            raise ValueError("RoboCasa native state %s must be finite [%d], got %r" % (key, dim, value.shape))
        native_state[key] = np.ascontiguousarray(value)
    state_xyzyaw = np.asarray(
        [float(base_pos[0]), float(base_pos[1]), float(base_pos[2]), _quat_yaw_xyzw(base_quat, np)],
        dtype=np.float32,
    )

    instruction = _task_instruction(env, obs, state["task_name"])
    success = _check_success(env)
    state["success"] = bool(success)
    rgb_views = {
        "base": base,
        "agentview_right": right,
        "left_wrist": wrist,
        "agentview_high": base,
        "wrist_high": wrist,
    }
    depth_views = {
        "base": base_depth,
        "left_wrist": wrist_depth,
        "agentview_high": base_depth,
        "wrist_high": wrist_depth,
    }
    camera_to_world_views = {
        "base": base_transform,
        "left_wrist": wrist_transform,
        "agentview_high": base_transform,
        "wrist_high": wrist_transform,
    }
    perception_resolution = int(state.get("perception_resolution") or 0)
    high_view_note = "aliases_to_observation_resolution"
    if perception_resolution > 0 and perception_resolution != int(base.shape[0]):
        agent_high, agent_depth_high, agent_transform_high = _render_calibrated_view(
            env,
            "robot0_agentview_left",
            perception_resolution,
            np,
        )
        wrist_high, wrist_depth_high, wrist_transform_high = _render_calibrated_view(
            env,
            "robot0_eye_in_hand",
            perception_resolution,
            np,
        )
        rgb_views["agentview_high"] = agent_high
        rgb_views["wrist_high"] = wrist_high
        depth_views["agentview_high"] = agent_depth_high
        depth_views["wrist_high"] = wrist_depth_high
        camera_to_world_views["agentview_high"] = agent_transform_high
        camera_to_world_views["wrist_high"] = wrist_transform_high
        high_view_note = "direct_render_perception_resolution"

    return {
        "rgb": base,
        "rgb_views": rgb_views,
        "depth": base_depth,
        "depth_views": depth_views,
        "camera_to_world": base_transform,
        "camera_to_world_views": camera_to_world_views,
        "geometry_frame": "mujoco_world",
        "eef_poses": {"left": {"position_xyz": eef_pos.tolist(), "quaternion_xyzw": eef_quat.tolist(),
                                 "frame": "mujoco_world", "gripper_opening_m": float(np.abs(gripper).sum())}},
        "proprio_state": proprio,
        "proprio_schema": ["eef_world_x_m", "eef_world_y_m", "eef_world_z_m",
                           "eef_rotvec_x_rad", "eef_rotvec_y_rad", "eef_rotvec_z_rad",
                           "left_finger_qpos", "right_finger_qpos"],
        "manipulation_capabilities": {"dual_arm": False, "arms": ["left"], "mobile_base": True,
                                      "grasp_macros": False, "gripper_command": {"open": -1.0, "close": 1.0}},
        "native_state": native_state,
        "state_xyzyaw": state_xyzyaw,
        "instruction": instruction,
        "episode_id": state["episode_id"],
        "scene_id": state["task_name"],
        "step_id": state["action_steps"],
        "backend": "mujoco",
        "task_type": "robocasa",
        "split": state["split"],
        "task_success": bool(success),
        "last_primitive_result": dict(state.get("last_primitive_result") or {}),
        "manipulation_primitives": list(_MANIPULATION_PRIMITIVES),
        "task_memory_key": "robocasa365:%s:%s" % (state["split"], state["task_name"]),
        "benchmark_suite": "robocasa365",
        "benchmark_task_id": int(state.get("task_id", 0)),
        "benchmark_seed": int(state["seed"]),
        "benchmark_variant": state["split"],
        "benchmark_task_name": state["task_name"],
        "pixel_frame_id": "rgb_views.base",
        "pixel_frame_ids": {
            "base": "rgb_views.base",
            "agentview_right": "rgb_views.agentview_right",
            "left_wrist": "rgb_views.left_wrist",
            "agentview_high": "rgb_views.agentview_high",
            "wrist_high": "rgb_views.wrist_high",
        },
        "pixel_frame_convention": "robocasa_gym_wrapper_v1",
        "robocasa_depth_units": "meter",
        "robocasa_depth_source": "MuJoCo normalized depth converted with robosuite znear/zfar",
        "robocasa_camera_to_world_convention": "pixel_depth_to_world_opencv_axes",
        "robocasa_high_view_source": high_view_note,
        "proprio_frame": "mujoco_world",
        "robocasa_observation_keys": sorted(str(key) for key in obs.keys()),
    }


def _episode_count(num_episodes, trials_per_task):
    if int(num_episodes) < 0:
        return max(1, int(trials_per_task))
    return max(1, int(num_episodes))


def _build_episode_catalog(args, instruction):
    count = _episode_count(args.num_episodes, args.trials_per_task)
    max_steps = int(args.max_steps or 1000)
    max_act_calls = int(math.ceil(float(max_steps) / float(args.execute_horizon)))
    episodes = []
    for trial_index in range(count):
        seed = int(args.seed) + trial_index
        episode_id = "robocasa365:%s:%s:seed-%04d" % (args.split, args.task_name, seed)
        episodes.append(
            {
                "episode_id": episode_id,
                "instruction": instruction,
                "scene_id": args.task_name,
                "task_name": args.task_name,
                "task_id": 0,
                "trial_index": trial_index,
                "seed": seed,
                "split": args.split,
                "max_steps": max_steps,
                "max_act_calls": max_act_calls,
            }
        )
    return episodes


_float_argument = _worker_common.float_argument


_int_argument = _worker_common.int_argument


def _target_xyz_argument(arguments, np):
    xyz = arguments.get("target_xyz", arguments.get("xyz"))
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        raise ValueError("primitive requires target_xyz=[x,y,z] or xyz=[x,y,z]")
    target = np.asarray(xyz, dtype=np.float64).reshape(3)
    if not np.isfinite(target).all():
        raise ValueError("primitive target must contain finite values")
    return target


def _target_base_pose_argument(arguments, env, np, *, allow_delta):
    start_position, _start_rotation, start_yaw = _base_transform(env, np)
    target_xyz = arguments.get("target_xyz", arguments.get("xyz"))
    delta_xyz = arguments.get("delta_xyz")
    delta_xy = arguments.get("delta_xy")
    if target_xyz is not None:
        if not isinstance(target_xyz, (list, tuple)) or len(target_xyz) != 3:
            raise ValueError("base primitive xyz/target_xyz must be [x, y, z]")
        target_position = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    elif allow_delta and delta_xyz is not None:
        if not isinstance(delta_xyz, (list, tuple)) or len(delta_xyz) != 3:
            raise ValueError("base primitive delta_xyz must be [dx, dy, dz]")
        target_position = start_position + np.asarray(delta_xyz, dtype=np.float64).reshape(3)
    elif allow_delta and delta_xy is not None:
        if not isinstance(delta_xy, (list, tuple)) or len(delta_xy) != 2:
            raise ValueError("base primitive delta_xy must be [dx, dy]")
        target_position = start_position.copy()
        target_position[:2] += np.asarray(delta_xy, dtype=np.float64).reshape(2)
    else:
        raise ValueError("base primitive requires xyz/target_xyz or delta_xyz/delta_xy")
    if not np.isfinite(target_position).all():
        raise ValueError("base primitive target position must contain finite values")
    target_position[2] = start_position[2]

    target_yaw_raw = arguments.get("target_yaw")
    delta_yaw_raw = arguments.get("delta_yaw")
    if target_yaw_raw is not None:
        target_yaw = _float_argument(arguments, "target_yaw", start_yaw)
    elif delta_yaw_raw is not None:
        target_yaw = start_yaw + _float_argument(arguments, "delta_yaw", 0.0)
    else:
        target_yaw = start_yaw
    return start_position, start_yaw, target_position, target_yaw


def _target_orientation_for_pose(arguments, current_quat, np):
    current = _quat_matrix_xyzw(current_quat, np)
    target_pitch = arguments.get("target_pitch")
    target_yaw = arguments.get("target_yaw")
    target_pitch = None if target_pitch is None else _float_argument(arguments, "target_pitch", 0.0)
    target_yaw = None if target_yaw is None else _float_argument(arguments, "target_yaw", 0.0)
    if target_pitch is None and target_yaw is None:
        return current, target_pitch, target_yaw
    start_pitch = _eef_pitch(current_quat, np)
    start_yaw = _eef_yaw(current_quat, np)
    pitch_delta = 0.0 if target_pitch is None else _wrap_angle(target_pitch - start_pitch, np)
    yaw_delta = 0.0 if target_yaw is None else _wrap_angle(target_yaw - start_yaw, np)
    target = _world_axis_rotation("z", yaw_delta, np) @ _world_axis_rotation("x", pitch_delta, np) @ current
    return target, target_pitch, target_yaw


def _orientation_error_world(target_rotation, current_quat, np):
    current = _quat_matrix_xyzw(current_quat, np)
    error_rotation = np.asarray(target_rotation, dtype=np.float64).reshape(3, 3) @ current.T
    return _matrix_to_axis_angle(error_rotation, np)


def _pose_context(start_eef, final_eef, start_quat, final_quat, base_before, base_after, gripper_before, gripper_after, np):
    base_before_xyz = np.asarray(base_before["xyz"], dtype=np.float64)
    base_after_xyz = np.asarray(base_after["xyz"], dtype=np.float64)
    return {
        "start_eef_pos": np.asarray(start_eef, dtype=np.float64).round(6).tolist(),
        "final_eef_pos": np.asarray(final_eef, dtype=np.float64).round(6).tolist(),
        "start_eef_quat_xyzw": np.asarray(start_quat, dtype=np.float64).round(7).tolist(),
        "final_eef_quat_xyzw": np.asarray(final_quat, dtype=np.float64).round(7).tolist(),
        "base_pose_before": base_before,
        "base_pose_after": base_after,
        "base_translation_drift_m": float(np.linalg.norm(base_after_xyz - base_before_xyz)),
        "base_yaw_drift_rad": _wrap_angle(float(base_after["yaw"]) - float(base_before["yaw"]), np),
        "gripper_qpos_before": np.asarray(gripper_before, dtype=np.float64).round(6).tolist(),
        "gripper_qpos_after": np.asarray(gripper_after, dtype=np.float64).round(6).tolist(),
        "gripper_qpos_drift": float(
            np.linalg.norm(np.asarray(gripper_after, dtype=np.float64) - np.asarray(gripper_before, dtype=np.float64))
        ),
    }


def _wrap_angle(value, np):
    return float((float(value) + np.pi) % (2 * np.pi) - np.pi)


_finalize_execution_result = _worker_common.finalize_execution_result


def _execute_move_to(arguments, state, env, step_action, max_steps, np):
    target = _target_xyz_argument(arguments, np)
    primitive_max_steps = _int_argument(arguments, "max_steps", 120, minimum=1)
    primitive_max_steps = min(primitive_max_steps, max(1, int(max_steps) - int(state["action_steps"])))
    tolerance = _float_argument(
        arguments,
        "tolerance_m",
        arguments.get("tol", 0.010),
        minimum=0.0,
        maximum=0.10,
    )
    step_clip = _float_argument(arguments, "step_clip", 0.025, minimum=0.001, maximum=0.05)
    stall_window = _int_argument(arguments, "stall_window", 20, minimum=1)
    stall_epsilon = _float_argument(arguments, "stall_epsilon", 0.0002, minimum=0.0, maximum=0.01)

    start_eef, start_quat = _world_eef_pose(env, np)
    start_eef = np.asarray(start_eef, dtype=np.float64)
    base_before = _base_pose(env, np)
    start_gripper = _array(state["obs"], "state.gripper_qpos", np, default=[0.0, 0.0])
    distances = []
    best_distance = None
    best_step = 0
    instability_reason = None
    stopped_reason = "max_steps"
    steps_used = 0

    for _ in range(primitive_max_steps):
        current_eef, _current_quat = _world_eef_pose(env, np)
        current_eef = np.asarray(current_eef, dtype=np.float64)
        if not np.isfinite(current_eef).all():
            instability_reason = "non-finite end-effector position"
            stopped_reason = "non_finite_eef"
            break
        error_world = target - current_eef
        distance = float(np.linalg.norm(error_world))
        distances.append(distance)
        if distance <= tolerance:
            stopped_reason = "position_reached"
            break
        if best_distance is None or distance < best_distance - stall_epsilon:
            best_distance = distance
            best_step = steps_used
        elif steps_used - best_step >= stall_window:
            stopped_reason = "stalled"
            break
        action = _raw_move_to_action(env, error_world, step_clip, np)
        if not step_action(action):
            stopped_reason = "episode_done"
            break
        steps_used += 1

    final_eef, final_quat = _world_eef_pose(env, np)
    final_eef = np.asarray(final_eef, dtype=np.float64)
    final_dist = float(np.linalg.norm(target - final_eef))
    final_gripper = _array(state["obs"], "state.gripper_qpos", np, default=[0.0, 0.0])
    base_after = _base_pose(env, np)
    base_before_xyz = np.asarray(base_before["xyz"], dtype=np.float64)
    base_after_xyz = np.asarray(base_after["xyz"], dtype=np.float64)
    base_yaw_drift = _wrap_angle(float(base_after["yaw"]) - float(base_before["yaw"]), np)
    position_reached = bool(final_dist <= tolerance)
    if position_reached and stopped_reason in {"max_steps", "stalled"}:
        stopped_reason = "position_reached"

    return {
        "target_xyz": target.round(6).tolist(),
        "start_eef_pos": start_eef.round(6).tolist(),
        "start_eef_quat_xyzw": np.asarray(start_quat, dtype=np.float64).round(7).tolist(),
        "final_eef_pos": final_eef.round(6).tolist(),
        "final_eef_quat_xyzw": np.asarray(final_quat, dtype=np.float64).round(7).tolist(),
        "final_dist_m": final_dist,
        "position_tolerance_m": tolerance,
        "position_reached": position_reached,
        "converged": position_reached,
        "pose_stable": instability_reason is None,
        "instability_reason": instability_reason,
        "stopped_reason": stopped_reason,
        "steps_used": steps_used,
        "max_steps": primitive_max_steps,
        "step_clip_m": step_clip,
        "base_pose_before": base_before,
        "base_pose_after": base_after,
        "base_translation_drift_m": float(np.linalg.norm(base_after_xyz - base_before_xyz)),
        "base_yaw_drift_rad": base_yaw_drift,
        "gripper_qpos_before": np.asarray(start_gripper, dtype=np.float64).round(6).tolist(),
        "gripper_qpos_after": np.asarray(final_gripper, dtype=np.float64).round(6).tolist(),
        "gripper_qpos_drift": float(
            np.linalg.norm(np.asarray(final_gripper, dtype=np.float64) - np.asarray(start_gripper, dtype=np.float64))
        ),
        "distance_trace_head": [float(value) for value in distances[:5]],
        "distance_trace_tail": [float(value) for value in distances[-5:]],
    }


def _execute_move_pose(arguments, state, env, step_action, max_steps, np):
    target = _target_xyz_argument(arguments, np)
    primitive_max_steps = _int_argument(arguments, "max_steps", 150, minimum=1)
    primitive_max_steps = min(primitive_max_steps, max(1, int(max_steps) - int(state["action_steps"])))
    gripper = _float_argument(arguments, "gripper", -1.0, minimum=-1.0, maximum=1.0)
    position_tolerance = _float_argument(arguments, "tol", 0.012, minimum=0.0, maximum=0.10)
    orientation_tolerance = _float_argument(arguments, "ori_tol", 0.05, minimum=0.0, maximum=0.50)
    step_clip = _float_argument(arguments, "step_clip", 0.020, minimum=0.001, maximum=0.05)
    pitch_step = _float_argument(arguments, "pitch_step", 0.08, minimum=0.001, maximum=0.50)
    yaw_step = _float_argument(arguments, "yaw_step", 0.08, minimum=0.001, maximum=0.50)
    rotation_step_clip = max(pitch_step, yaw_step)
    stall_window = _int_argument(arguments, "stall_window", 25, minimum=1)
    stall_epsilon = _float_argument(arguments, "stall_epsilon", 0.0002, minimum=0.0, maximum=0.01)

    start_eef, start_quat = _world_eef_pose(env, np)
    start_eef = np.asarray(start_eef, dtype=np.float64)
    start_quat = _normalized_quat_xyzw(start_quat, np)
    target_rotation, target_pitch, target_yaw = _target_orientation_for_pose(arguments, start_quat, np)
    base_before = _base_pose(env, np)
    gripper_before = _gripper_qpos(state["obs"], np)
    best_error = None
    best_step = 0
    steps_used = 0
    stopped_reason = "max_steps"
    instability_reason = None
    position_trace = []
    rotation_trace = []

    for _ in range(primitive_max_steps):
        current_eef, current_quat = _world_eef_pose(env, np)
        current_eef = np.asarray(current_eef, dtype=np.float64)
        current_quat = _normalized_quat_xyzw(current_quat, np)
        if not np.isfinite(current_eef).all() or not np.isfinite(current_quat).all():
            instability_reason = "non-finite end-effector pose"
            stopped_reason = "non_finite_eef"
            break
        position_error = target - current_eef
        rotation_error = _orientation_error_world(target_rotation, current_quat, np)
        position_dist = float(np.linalg.norm(position_error))
        rotation_dist = float(np.linalg.norm(rotation_error))
        position_trace.append(position_dist)
        rotation_trace.append(rotation_dist)
        if position_dist <= position_tolerance and rotation_dist <= orientation_tolerance:
            stopped_reason = "pose_reached"
            break
        combined = position_dist + 0.05 * rotation_dist
        if best_error is None or combined < best_error - stall_epsilon:
            best_error = combined
            best_step = steps_used
        elif steps_used - best_step >= stall_window:
            stopped_reason = "stalled"
            break
        action = _raw_arm_action(env, position_error, rotation_error, step_clip, rotation_step_clip, gripper, np)
        if not step_action(action):
            stopped_reason = "episode_done"
            break
        steps_used += 1

    final_eef, final_quat = _world_eef_pose(env, np)
    final_eef = np.asarray(final_eef, dtype=np.float64)
    final_quat = _normalized_quat_xyzw(final_quat, np)
    final_position_error = float(np.linalg.norm(target - final_eef))
    final_rotation_error = float(np.linalg.norm(_orientation_error_world(target_rotation, final_quat, np)))
    position_reached = bool(final_position_error <= position_tolerance)
    orientation_reached = bool(final_rotation_error <= orientation_tolerance)
    if position_reached and orientation_reached and stopped_reason in {"max_steps", "stalled"}:
        stopped_reason = "pose_reached"

    return {
        "target_xyz": target.round(6).tolist(),
        "target_pitch": target_pitch,
        "target_yaw": target_yaw,
        "target_rotation_matrix": np.asarray(target_rotation, dtype=np.float64).round(7).tolist(),
        "final_position_error_m": final_position_error,
        "final_rotation_error_rad": final_rotation_error,
        "position_tolerance_m": position_tolerance,
        "orientation_tolerance_rad": orientation_tolerance,
        "position_reached": position_reached,
        "orientation_reached": orientation_reached,
        "converged": position_reached and orientation_reached,
        "pose_stable": instability_reason is None,
        "instability_reason": instability_reason,
        "stopped_reason": stopped_reason,
        "steps_used": steps_used,
        "max_steps": primitive_max_steps,
        "step_clip_m": step_clip,
        "rotation_step_clip_rad": rotation_step_clip,
        "position_error_trace_head": [float(value) for value in position_trace[:5]],
        "position_error_trace_tail": [float(value) for value in position_trace[-5:]],
        "rotation_error_trace_head": [float(value) for value in rotation_trace[:5]],
        "rotation_error_trace_tail": [float(value) for value in rotation_trace[-5:]],
        **_pose_context(
            start_eef,
            final_eef,
            start_quat,
            final_quat,
            base_before,
            _base_pose(env, np),
            gripper_before,
            _gripper_qpos(state["obs"], np),
            np,
        ),
    }


def _execute_rotate(name, arguments, state, env, step_action, max_steps, np):
    is_yaw = name == "rotate_wrist"
    target_key = "target_yaw" if is_yaw else "target_pitch"
    delta_key = "delta_yaw" if is_yaw else "delta_pitch"
    measure = _eef_yaw if is_yaw else _eef_pitch
    world_axis = "z" if is_yaw else "x"
    start_eef, start_quat = _world_eef_pose(env, np)
    start_eef = np.asarray(start_eef, dtype=np.float64)
    start_quat = _normalized_quat_xyzw(start_quat, np)
    start_angle = measure(start_quat, np)
    target_raw = arguments.get(target_key)
    delta_raw = arguments.get(delta_key)
    if target_raw is None and delta_raw is None:
        return {"error": "need %s or %s" % (target_key, delta_key), "start": start_angle, "steps_used": 0}
    target_angle = (
        _float_argument(arguments, target_key, 0.0)
        if target_raw is not None
        else start_angle + _float_argument(arguments, delta_key, 0.0)
    )
    requested_delta = _wrap_angle(target_angle - start_angle, np)
    if abs(requested_delta) > math.pi:
        raise ValueError("%s requested rotation must be within [-pi, pi]" % name)
    target_rotation = _world_axis_rotation(world_axis, requested_delta, np) @ _quat_matrix_xyzw(start_quat, np)
    primitive_max_steps = _int_argument(arguments, "max_steps", 40, minimum=1)
    primitive_max_steps = min(primitive_max_steps, max(1, int(max_steps) - int(state["action_steps"])))
    gripper = _float_argument(arguments, "gripper", 1.0, minimum=-1.0, maximum=1.0)
    orientation_tolerance = _float_argument(arguments, "tol", 0.02, minimum=0.0, maximum=0.50)
    step_clip = _float_argument(arguments, "step_clip", 0.10, minimum=0.001, maximum=0.50)
    base_before = _base_pose(env, np)
    gripper_before = _gripper_qpos(state["obs"], np)
    steps_used = 0
    stopped_reason = "max_steps"
    instability_reason = None
    rotation_trace = []
    position_trace = []
    best_rotation = None
    best_step = 0

    for _ in range(primitive_max_steps):
        current_eef, current_quat = _world_eef_pose(env, np)
        current_eef = np.asarray(current_eef, dtype=np.float64)
        current_quat = _normalized_quat_xyzw(current_quat, np)
        if not np.isfinite(current_eef).all() or not np.isfinite(current_quat).all():
            instability_reason = "non-finite end-effector pose"
            stopped_reason = "non_finite_eef"
            break
        position_error = start_eef - current_eef
        position_dist = float(np.linalg.norm(position_error))
        if position_dist > _ROTATION_POSITION_ABORT_M:
            instability_reason = "end-effector position drift exceeded %.3f m during rotation" % _ROTATION_POSITION_ABORT_M
            stopped_reason = "position_drift_abort"
            break
        rotation_error = _orientation_error_world(target_rotation, current_quat, np)
        rotation_dist = float(np.linalg.norm(rotation_error))
        rotation_trace.append(rotation_dist)
        position_trace.append(position_dist)
        if rotation_dist <= orientation_tolerance and position_dist <= _ROTATION_POSITION_TOL_M:
            stopped_reason = "rotation_reached"
            break
        if best_rotation is None or rotation_dist < best_rotation - 0.0005:
            best_rotation = rotation_dist
            best_step = steps_used
        elif steps_used - best_step >= 20:
            stopped_reason = "stalled"
            break
        action = _raw_arm_action(
            env,
            position_error,
            rotation_error,
            _ROTATION_POSITION_STEP_CLIP_M,
            step_clip,
            gripper,
            np,
        )
        if not step_action(action):
            stopped_reason = "episode_done"
            break
        steps_used += 1

    final_eef, final_quat = _world_eef_pose(env, np)
    final_eef = np.asarray(final_eef, dtype=np.float64)
    final_quat = _normalized_quat_xyzw(final_quat, np)
    final_angle = measure(final_quat, np)
    final_angle_error = _wrap_angle(target_angle - final_angle, np)
    final_rotation_error = float(np.linalg.norm(_orientation_error_world(target_rotation, final_quat, np)))
    final_position_error = float(np.linalg.norm(start_eef - final_eef))
    position_reached = bool(final_position_error <= _ROTATION_POSITION_TOL_M)
    orientation_reached = bool(final_rotation_error <= orientation_tolerance)
    if position_reached and orientation_reached and stopped_reason in {"max_steps", "stalled"}:
        stopped_reason = "rotation_reached"

    result = {
        "start": start_angle,
        "target": target_angle,
        "requested_delta": requested_delta,
        "final": final_angle,
        "final_error": final_angle_error,
        "final_rotation_error_rad": final_rotation_error,
        "position_error_m": final_position_error,
        "position_tolerance_m": _ROTATION_POSITION_TOL_M,
        "orientation_tolerance_rad": orientation_tolerance,
        "position_reached": position_reached,
        "orientation_reached": orientation_reached,
        "converged": position_reached and orientation_reached,
        "pose_stable": instability_reason is None,
        "instability_reason": instability_reason,
        "stopped_reason": stopped_reason,
        "steps_used": steps_used,
        "max_steps": primitive_max_steps,
        "step_clip_rad": step_clip,
        "rotation_error_trace_head": [float(value) for value in rotation_trace[:5]],
        "rotation_error_trace_tail": [float(value) for value in rotation_trace[-5:]],
        "position_error_trace_head": [float(value) for value in position_trace[:5]],
        "position_error_trace_tail": [float(value) for value in position_trace[-5:]],
        **_pose_context(
            start_eef,
            final_eef,
            start_quat,
            final_quat,
            base_before,
            _base_pose(env, np),
            gripper_before,
            _gripper_qpos(state["obs"], np),
            np,
        ),
    }
    result.update(
        {
            "start_yaw" if is_yaw else "start_pitch": start_angle,
            "target_yaw" if is_yaw else "target_pitch": target_angle,
            "final_yaw" if is_yaw else "final_pitch": final_angle,
        }
    )
    return result


def _execute_gripper(name, arguments, state, env, step_action, max_steps, np):
    if name == "release":
        gripper = -1.0
        step_key = "max_steps"
        requested_state = "open"
        requested_steps = _int_argument(arguments, step_key, 20, minimum=1)
    else:
        gripper = _float_argument(arguments, "gripper", -1.0, minimum=-1.0, maximum=1.0)
        step_key = "steps"
        requested_state = "close" if gripper > 0.0 else "open" if gripper < 0.0 else "hold"
        requested_steps = _int_argument(arguments, step_key, 5, minimum=1)
    requested_steps = min(requested_steps, max(1, int(max_steps) - int(state["action_steps"])))
    stable_window = _int_argument(arguments, "stable_window", 4, minimum=1)
    stable_epsilon = _float_argument(arguments, "stable_epsilon", 0.0001, minimum=0.0, maximum=0.01)

    start_eef, start_quat = _world_eef_pose(env, np)
    start_eef = np.asarray(start_eef, dtype=np.float64)
    start_quat = _normalized_quat_xyzw(start_quat, np)
    base_before = _base_pose(env, np)
    qpos_before = _gripper_qpos(state["obs"], np)
    opening_before = _gripper_opening(state["obs"], np)
    qpos_trace = [qpos_before.copy()]
    opening_trace = [opening_before]
    steps_used = 0
    converged = False
    stopped_reason = "max_steps"

    for _ in range(requested_steps):
        if not step_action(_raw_gripper_action(env, gripper, np)):
            stopped_reason = "episode_done"
            break
        steps_used += 1
        qpos = _gripper_qpos(state["obs"], np)
        qpos_trace.append(qpos.copy())
        opening_trace.append(_gripper_opening(state["obs"], np))
        if len(qpos_trace) > stable_window:
            recent = qpos_trace[-(stable_window + 1) :]
            max_delta = max(float(np.linalg.norm(recent[i] - recent[i - 1])) for i in range(1, len(recent)))
            if max_delta <= stable_epsilon:
                converged = True
                stopped_reason = "qpos_stable"
                break

    qpos_after = _gripper_qpos(state["obs"], np)
    opening_after = _gripper_opening(state["obs"], np)
    final_eef, final_quat = _world_eef_pose(env, np)
    final_eef = np.asarray(final_eef, dtype=np.float64)
    final_quat = _normalized_quat_xyzw(final_quat, np)
    base_after = _base_pose(env, np)
    base_before_xyz = np.asarray(base_before["xyz"], dtype=np.float64)
    base_after_xyz = np.asarray(base_after["xyz"], dtype=np.float64)

    return {
        "gripper": gripper,
        "requested_state": requested_state,
        "gripper_qpos_before": qpos_before.round(6).tolist(),
        "gripper_qpos_after": qpos_after.round(6).tolist(),
        "gripper_opening_before": opening_before,
        "gripper_opening_after": opening_after,
        "gripper_opening_delta": float(opening_after - opening_before),
        "gripper_opening_trace_head": [float(value) for value in opening_trace[:5]],
        "gripper_opening_trace_tail": [float(value) for value in opening_trace[-5:]],
        "converged": converged,
        "stopped_reason": stopped_reason,
        "steps_used": steps_used,
        step_key: requested_steps,
        "start_eef_pos": start_eef.round(6).tolist(),
        "final_eef_pos": final_eef.round(6).tolist(),
        "eef_translation_drift_m": float(np.linalg.norm(final_eef - start_eef)),
        "eef_rotation_drift_rad": _quat_angle_distance(start_quat, final_quat, np),
        "base_pose_before": base_before,
        "base_pose_after": base_after,
        "base_translation_drift_m": float(np.linalg.norm(base_after_xyz - base_before_xyz)),
        "base_yaw_drift_rad": _wrap_angle(float(base_after["yaw"]) - float(base_before["yaw"]), np),
        "pose_stable": bool(np.isfinite(final_eef).all()),
    }


def _base_motion_context(
    env,
    start_eef,
    final_eef,
    base_before,
    base_after,
    base_origin_before,
    base_rotation_before,
    base_origin_after,
    base_rotation_after,
    cameras_before,
    cameras_after,
    np,
):
    start_eef_base = _position_in_frame(base_origin_before, base_rotation_before, start_eef, np)
    final_eef_base = _position_in_frame(base_origin_after, base_rotation_after, final_eef, np)
    camera_drifts = {}
    for key, before in cameras_before.items():
        after = cameras_after.get(key)
        if after is None:
            continue
        camera_drifts[key] = float(
            np.linalg.norm(np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64))
        )
    base_before_xyz = np.asarray(base_before["xyz"], dtype=np.float64)
    base_after_xyz = np.asarray(base_after["xyz"], dtype=np.float64)
    return {
        "start_eef_pos": np.asarray(start_eef, dtype=np.float64).round(6).tolist(),
        "final_eef_pos": np.asarray(final_eef, dtype=np.float64).round(6).tolist(),
        "eef_world_drift_m": float(np.linalg.norm(np.asarray(final_eef, dtype=np.float64) - np.asarray(start_eef))),
        "eef_base_frame_drift_m": float(np.linalg.norm(final_eef_base - start_eef_base)),
        "base_pose_before": base_before,
        "base_pose_after": base_after,
        "base_translation_drift_m": float(np.linalg.norm(base_after_xyz[:2] - base_before_xyz[:2])),
        "base_yaw_drift_rad": _wrap_angle(float(base_after["yaw"]) - float(base_before["yaw"]), np),
        "camera_positions_before": cameras_before,
        "camera_positions_after": cameras_after,
        "camera_world_drifts_m": camera_drifts,
    }


def _execute_base_motion(name, arguments, state, env, step_action, max_steps, np):
    allow_delta = name == "move_base"
    start_position, start_yaw, target_position, target_yaw = _target_base_pose_argument(
        arguments,
        env,
        np,
        allow_delta=allow_delta,
    )
    primitive_max_steps = _int_argument(arguments, "max_steps", 120 if name == "move_base" else 180, minimum=1)
    primitive_max_steps = min(primitive_max_steps, max(1, int(max_steps) - int(state["action_steps"])))
    position_tolerance = _float_argument(
        arguments,
        "position_tolerance_m",
        arguments.get("tol", 0.035),
        minimum=0.0,
        maximum=0.20,
    )
    yaw_tolerance = _float_argument(
        arguments,
        "yaw_tolerance_rad",
        arguments.get("yaw_tol", 0.05),
        minimum=0.0,
        maximum=0.50,
    )
    linear_gain = _float_argument(arguments, "linear_gain", 4.0, minimum=0.0, maximum=20.0)
    yaw_gain = _float_argument(arguments, "yaw_gain", 2.5, minimum=0.0, maximum=20.0)
    max_linear_action = _float_argument(arguments, "max_linear_action", 0.45, minimum=0.001, maximum=1.0)
    max_yaw_action = _float_argument(arguments, "max_yaw_action", 0.35, minimum=0.001, maximum=1.0)
    stall_window = _int_argument(arguments, "stall_window", 30, minimum=1)
    stall_epsilon = _float_argument(arguments, "stall_epsilon", 0.0005, minimum=0.0, maximum=0.02)

    base_origin_before, base_rotation_before, _ = _base_transform(env, np)
    base_before = _base_pose(env, np)
    start_eef, _start_quat = _world_eef_pose(env, np)
    start_eef = np.asarray(start_eef, dtype=np.float64)
    cameras_before = _camera_positions(env, np)
    position_trace = []
    yaw_trace = []
    best_error = None
    best_step = 0
    stopped_reason = "max_steps"
    instability_reason = None
    steps_used = 0

    for _ in range(primitive_max_steps):
        current_position, current_rotation, current_yaw = _base_transform(env, np)
        if not np.isfinite(current_position).all() or not math.isfinite(current_yaw):
            instability_reason = "non-finite base pose"
            stopped_reason = "non_finite_base"
            break
        error_world_xy = target_position[:2] - current_position[:2]
        translation_error = float(np.linalg.norm(error_world_xy))
        yaw_error = _wrap_angle(target_yaw - current_yaw, np)
        position_trace.append(translation_error)
        yaw_trace.append(abs(yaw_error))
        if translation_error <= position_tolerance and abs(yaw_error) <= yaw_tolerance:
            stopped_reason = "base_pose_reached"
            break
        combined = translation_error + 0.05 * abs(yaw_error)
        if best_error is None or combined < best_error - stall_epsilon:
            best_error = combined
            best_step = steps_used
        elif steps_used - best_step >= stall_window:
            stopped_reason = "stalled"
            break

        local_error_xy = current_rotation[:2, :2].T @ error_world_xy
        linear_command = np.clip(local_error_xy * linear_gain, -max_linear_action, max_linear_action)
        yaw_command = float(np.clip(yaw_error * yaw_gain, -max_yaw_action, max_yaw_action))
        action = _raw_base_action(env, linear_command, yaw_command, np)
        if not step_action(action):
            stopped_reason = "episode_done"
            break
        steps_used += 1

    final_position, final_rotation, final_yaw = _base_transform(env, np)
    final_translation_error = float(np.linalg.norm(target_position[:2] - final_position[:2]))
    final_yaw_error = _wrap_angle(target_yaw - final_yaw, np)
    position_reached = bool(final_translation_error <= position_tolerance)
    yaw_reached = bool(abs(final_yaw_error) <= yaw_tolerance)
    if position_reached and yaw_reached and stopped_reason in {"max_steps", "stalled"}:
        stopped_reason = "base_pose_reached"
    final_eef, _final_quat = _world_eef_pose(env, np)
    final_eef = np.asarray(final_eef, dtype=np.float64)
    base_after = _base_pose(env, np)
    cameras_after = _camera_positions(env, np)

    return {
        "target_base_xyz": target_position.round(6).tolist(),
        "target_base_yaw": float(target_yaw),
        "start_base_xyz": np.asarray(start_position, dtype=np.float64).round(6).tolist(),
        "start_base_yaw": float(start_yaw),
        "final_base_xyz": np.asarray(final_position, dtype=np.float64).round(6).tolist(),
        "final_base_yaw": float(final_yaw),
        "translation_error_m": final_translation_error,
        "yaw_error_rad": final_yaw_error,
        "position_tolerance_m": position_tolerance,
        "yaw_tolerance_rad": yaw_tolerance,
        "position_reached": position_reached,
        "yaw_reached": yaw_reached,
        "converged": position_reached and yaw_reached,
        "pose_stable": instability_reason is None,
        "instability_reason": instability_reason,
        "stopped_reason": stopped_reason,
        "steps_used": steps_used,
        "max_steps": primitive_max_steps,
        "linear_gain": linear_gain,
        "yaw_gain": yaw_gain,
        "max_linear_action": max_linear_action,
        "max_yaw_action": max_yaw_action,
        "translation_error_trace_head": [float(value) for value in position_trace[:5]],
        "translation_error_trace_tail": [float(value) for value in position_trace[-5:]],
        "yaw_error_trace_head": [float(value) for value in yaw_trace[:5]],
        "yaw_error_trace_tail": [float(value) for value in yaw_trace[-5:]],
        **_base_motion_context(
            env,
            start_eef,
            final_eef,
            base_before,
            base_after,
            base_origin_before,
            base_rotation_before,
            final_position,
            final_rotation,
            cameras_before,
            cameras_after,
            np,
        ),
        "navigation_backend": "straight_line_velocity_controller" if name == "navigate_to" else "base_velocity_controller",
    }


def _make_env(args, seed):
    import gymnasium as gym
    import robocasa  # noqa: F401 - import registers gym environments

    split = None if args.split == "none" else args.split
    return gym.make(
        "robocasa/%s" % args.task_name,
        split=split,
        seed=int(seed),
        camera_depths=True,
        camera_widths=args.resolution,
        camera_heights=args.resolution,
    )


def _serve(args):
    import numpy as np

    env = _make_env(args, args.seed)
    obs, _info = env.reset(seed=args.seed)
    instruction = _task_instruction(env, obs, args.task_name)
    episodes = _build_episode_catalog(args, instruction)
    _send(
        {
            "ok": True,
            "episodes": episodes,
            "suite": "robocasa365",
            "task_name": args.task_name,
            "split": args.split,
        }
    )

    state = {
        "obs": obs,
        "task_name": args.task_name,
        "episode_id": "",
        "split": args.split,
        "task_id": 0,
        "seed": int(args.seed),
        "perception_resolution": args.perception_resolution,
        "action_steps": 0,
        "result_sequence": 0,
        "success": False,
        "done": False,
        "last_primitive_result": {},
    }
    try:
        while True:
            command = _receive()
            kind = command.get("command")
            if kind == "close":
                _send({"ok": True})
                break
            if kind == "reset":
                seed = int(command.get("seed", args.seed))
                obs, _info = env.reset(seed=seed)
                state.update(
                    {
                        "obs": obs,
                        "episode_id": str(command["episode_id"]),
                        "task_id": int(command.get("task_id", 0)),
                        "seed": seed,
                        "perception_resolution": args.perception_resolution,
                        "action_steps": 0,
                        "result_sequence": 0,
                        "success": False,
                        "done": False,
                        "last_primitive_result": {},
                    }
                )
                _send({"ok": True, "observation": _wire_observation(state, env, np)})
                continue
            if kind == "step":
                if state["obs"] is None:
                    raise RuntimeError("RoboCasa step requested before reset")
                max_steps = int(args.max_steps or 1000)
                if _update_episode_terminal_state(state, env, False, max_steps):
                    raise RuntimeError("RoboCasa step requested after episode termination")
                arrays, requested_horizon = _validated_native_action_chunk(command, np)
                frames = []
                executed_observations = []
                debug_execution_trace = {
                    "planner_visible": False,
                    "source": "robocasa_worker_privileged_debug",
                    "before": _debug_target_state(env, state["obs"], np),
                    "steps": [],
                }
                interruption_reason = ""
                for action_index in range(requested_horizon):
                    if _update_episode_terminal_state(state, env, False, max_steps):
                        interruption_reason = "episode_already_terminated"
                        break
                    try:
                        gym_action = _native_gym_action(arrays, action_index, env, np)
                    except ValueError:
                        if not executed_observations:
                            raise
                        interruption_reason = "action_validation_failed"
                        break
                    _reward, terminated, truncated, info, motion_delta = _recorded_env_step(
                        state,
                        env,
                        lambda action=gym_action: env.step(action),
                        frames,
                        executed_observations,
                        max_steps,
                        np,
                    )
                    task_success = bool(info.get("success", False))
                    debug_step = _debug_target_state(env, state["obs"], np)
                    debug_step["step_id"] = int(state["action_steps"])
                    debug_execution_trace["steps"].append(debug_step)
                    finite_motion = all(np.isfinite(value) for value in motion_delta.values())
                    unsafe_motion = (
                        not finite_motion
                        or motion_delta["eef_translation_m"] > 0.03
                        or motion_delta["eef_rotation_rad"] > 0.30
                        or motion_delta["base_translation_m"] > 0.05
                        or motion_delta["base_rotation_rad"] > 0.50
                    )
                    if unsafe_motion:
                        interruption_reason = "safety_abort"
                        break
                    if state["done"]:
                        if task_success:
                            interruption_reason = "task_success"
                        elif truncated:
                            interruption_reason = "truncated"
                        elif terminated:
                            interruption_reason = "terminated"
                        else:
                            interruption_reason = "max_steps"
                        break
                actual_executed_steps = len(executed_observations)
                chunk_interrupted = actual_executed_steps < requested_horizon
                state["last_primitive_result"] = _finalize_execution_result(
                    state,
                    "vla_act",
                    {
                        "steps_used": actual_executed_steps,
                        "requested_execution_horizon": requested_horizon,
                        "actual_executed_steps": actual_executed_steps,
                        "chunk_interrupted": chunk_interrupted,
                        "interruption_reason": interruption_reason,
                        "trajectory_representation": "robocasa_gym_action_v1",
                    },
                )
                _send(
                    {
                        "ok": True,
                        "observation": _wire_observation(state, env, np),
                        "frames": frames,
                        "done": state["done"],
                        "success": state["success"],
                        "action_steps": state["action_steps"],
                        "requested_execution_horizon": requested_horizon,
                        "actual_executed_steps": actual_executed_steps,
                        "chunk_interrupted": chunk_interrupted,
                        "interruption_reason": interruption_reason,
                        "executed_step_observations": executed_observations,
                        "debug_execution_trace": debug_execution_trace,
                    }
                )
                continue
            if kind == "primitive":
                name = str(command.get("name") or "")
                arguments = command.get("arguments") or {}
                if name not in _MANIPULATION_PRIMITIVES:
                    raise ValueError("Unknown RoboCasa manipulation primitive: %r" % name)
                if not isinstance(arguments, dict):
                    raise TypeError("primitive arguments must be a mapping")
                frames = []
                executed_observations = []
                max_steps = int(args.max_steps or 1000)

                def step_action(action, max_steps=max_steps, frames=frames, executed_observations=executed_observations):
                    if _update_episode_terminal_state(state, env, False, max_steps):
                        return False
                    _recorded_env_step(
                        state,
                        env,
                        lambda: _step_raw_action(env, action, np),
                        frames,
                        executed_observations,
                        max_steps,
                        np,
                    )
                    return True

                if name == "move_to":
                    result = _execute_move_to(arguments, state, env, step_action, max_steps, np)
                elif name == "move_pose":
                    result = _execute_move_pose(arguments, state, env, step_action, max_steps, np)
                elif name in ("rotate_wrist", "rotate_pitch"):
                    result = _execute_rotate(name, arguments, state, env, step_action, max_steps, np)
                elif name in ("move_base", "navigate_to"):
                    result = _execute_base_motion(name, arguments, state, env, step_action, max_steps, np)
                else:
                    result = _execute_gripper(name, arguments, state, env, step_action, max_steps, np)
                result = _finalize_execution_result(state, name, result)
                state["last_primitive_result"] = result
                _send(
                    {
                        "ok": True,
                        "observation": _wire_observation(state, env, np),
                        "frames": frames,
                        "done": state["done"],
                        "success": state["success"],
                        "action_steps": state["action_steps"],
                        "primitive_result": result,
                        "executed_step_observations": executed_observations,
                    }
                )
                continue
            raise ValueError("Unknown RoboCasa worker command: %r" % kind)
    finally:
        env.close()


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    parser.add_argument("--task-name", default="PickPlaceCounterToCabinet")
    parser.add_argument("--split", choices=("pretrain", "target", "all", "none"), default="target")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--trials-per-task", type=int, default=1)
    parser.add_argument("--execute-horizon", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--perception-resolution", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    return parser.parse_args()


def _set_connection(conn):
    global _CONNECTION
    _CONNECTION = conn


def main():
    return _worker_common.run_rpc_worker_main(_parse_args, _serve, _set_connection, _receive, _send)


if __name__ == "__main__":
    raise SystemExit(main())
