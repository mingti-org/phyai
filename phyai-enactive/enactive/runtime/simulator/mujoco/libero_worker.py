#!/usr/bin/env python3
"""Isolated LIBERO SDK worker used by the MuJoCo simulator client.

This file intentionally remains Python 3.8 compatible because the published
LIBERO dependency set is older than Enactive's runtime. It owns only native
environment reset/render/step operations; policy-server transport and artifact
persistence stay in Enactive's shared client process.
"""

import argparse
import math
import os
import pickle
import re
import sys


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
    quat = np.asarray(quat).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(float(quat[3]))) / den


def _rotated_image(obs, key, np):
    return np.ascontiguousarray(obs[key][::-1, ::-1]).astype(np.uint8, copy=False)


def _calibration_to_policy_frame(calibration_rgb, calibration_depth, calibration_to_world, np):
    """Mirror calibrated RGB-D into the Pi0 policy frame without changing world points."""

    rgb = np.asarray(calibration_rgb)
    depth = np.asarray(calibration_depth)
    transform = np.asarray(calibration_to_world, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("calibration RGB must have shape [H, W, 3], got %r" % (rgb.shape,))
    if depth.shape != rgb.shape[:2]:
        raise ValueError("calibration depth shape %r does not match RGB shape %r" % (depth.shape, rgb.shape[:2]))
    if transform.shape != (4, 4):
        raise ValueError("calibration pixel-to-world transform must be 4x4")

    width = int(rgb.shape[1])
    policy_to_calibration_pixel = np.eye(4, dtype=np.float64)
    policy_to_calibration_pixel[0, 0] = -1.0
    policy_to_calibration_pixel[0, 2] = float(width - 1)
    return (
        np.ascontiguousarray(rgb[:, ::-1]).astype(np.uint8, copy=False),
        np.ascontiguousarray(depth[:, ::-1]),
        np.ascontiguousarray(transform @ policy_to_calibration_pixel),
    )


def _render_calibrated_policy_view(env, camera_name, resolution, np):
    """Render one high-resolution RGB-D view and keep calibration paired."""

    raw_rgb, raw_depth = env.sim.render(
        width=int(resolution),
        height=int(resolution),
        camera_name=camera_name,
        depth=True,
    )
    calibration_rgb = np.ascontiguousarray(raw_rgb[::-1]).astype(np.uint8, copy=False)
    calibration_depth, calibration_to_world = _camera_geometry(
        env,
        raw_depth,
        height=int(resolution),
        width=int(resolution),
        np=np,
        camera_name=camera_name,
    )
    return _calibration_to_policy_frame(
        calibration_rgb,
        calibration_depth,
        calibration_to_world,
        np,
    )


_MANIPULATION_PRIMITIVES = (
    "move_to",
    "move_pose",
    "rotate_wrist",
    "rotate_pitch",
    "set_gripper",
    "release",
)
_ROTATION_POSITION_TOL_M = 0.03
_ROTATION_POSITION_ABORT_M = 0.08
_ROTATION_POSITION_STEP_CLIP_M = 0.01


def _native_episode_horizon(max_steps, wait_steps):
    """Keep robosuite's terminal horizon outside the client action budget."""

    action_budget = int(max_steps)
    stabilization_steps = int(wait_steps)
    if action_budget <= 0:
        raise ValueError("LIBERO action budget must be positive")
    if stabilization_steps < 0:
        raise ValueError("LIBERO wait steps must be non-negative")
    return action_budget + stabilization_steps


def _native_episode_terminated(env):
    """Read terminal state hidden by LIBERO's task-success ``done`` wrapper."""

    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for field in ("_terminated", "done"):
            value = getattr(current, field, False)
            try:
                if bool(value):
                    return True
            except ValueError:
                if bool(value.any()):
                    return True
        current = getattr(current, "env", None)
    return False


def _update_episode_terminal_state(state, env, task_success, max_steps):
    """Latch success and terminal state after every native environment step."""

    if task_success:
        state["success"] = True
    if task_success or state["action_steps"] >= max_steps or _native_episode_terminated(env):
        state["done"] = True
    return state["done"]


_quat_matrix_xyzw = _worker_common.quat_matrix_xyzw


def _eef_yaw(quat, np):
    rotation = _quat_matrix_xyzw(quat, np)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def _eef_pitch(quat, np):
    rotation = _quat_matrix_xyzw(quat, np)
    return float(np.arctan2(rotation[1, 2], -rotation[2, 2]))


_normalized_quat_xyzw = _worker_common.normalized_quat_xyzw


def _robot_articulation_scene(env, obs, np):
    """Publish the simulator-owned robot body tree for generic live visualization."""

    points = []
    labels = []
    edges = []
    body_ids = []
    seen_names = set()
    robots = list(getattr(env, "robots", ()) or ())
    if robots:
        robot = robots[0]
        robot_model = getattr(robot, "robot_model", None)
        models = [robot_model, *list(getattr(robot_model, "models", ()) or ())]
        for model in models:
            for raw_name in list(getattr(model, "bodies", ()) or ()):
                name = str(raw_name)
                if not name or name in seen_names:
                    continue
                seen_names.add(name)
                try:
                    body_id = int(env.sim.model.body_name2id(name))
                    position = np.asarray(env.sim.data.body_xpos[body_id], dtype=np.float64).reshape(-1)
                except Exception:
                    continue
                if position.size != 3 or not np.isfinite(position).all():
                    continue
                body_ids.append(body_id)
                points.append([float(value) for value in position])
                labels.append(name)

        point_by_body_id = {body_id: index for index, body_id in enumerate(body_ids)}
        parents = np.asarray(getattr(env.sim.model, "body_parentid", ())).reshape(-1)
        for body_id, child_index in point_by_body_id.items():
            if body_id >= parents.size:
                continue
            parent_index = point_by_body_id.get(int(parents[body_id]))
            if parent_index is not None:
                edges.append([parent_index, child_index])

    eef_position = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(-1)
    if eef_position.size != 3 or not np.isfinite(eef_position).all():
        raise ValueError("LIBERO EEF position must contain three finite values")
    return {
        "schema_version": "enactive_live_articulation_v1",
        "support_frame": {
            "label": "LIBERO world",
            "convention": "x_forward_y_left_z_up",
            "unit": "m",
        },
        "articulation_points": points,
        "articulation_edges": edges,
        "articulation_labels": labels,
        "end_effectors": [
            {
                "id": "robot0_eef",
                "label": "末端",
                "position": [float(value) for value in eef_position],
            }
        ],
    }


_quat_angle_distance = _worker_common.quat_angle_distance


_float_argument = _worker_common.float_argument


_int_argument = _worker_common.int_argument


def _wire_observation(state, env, np):
    obs = state["obs"]
    depth = obs.get("agentview_depth")
    wrist_depth = obs.get("robot0_eye_in_hand_depth")
    metric_depth = None
    camera_to_world = None
    if depth is None:
        base = _rotated_image(obs, "agentview_image", np)
    else:
        calibration_rgb = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(
            np.uint8,
            copy=False,
        )
        calibration_depth, calibration_to_world = _camera_geometry(
            env,
            depth,
            height=calibration_rgb.shape[0],
            width=calibration_rgb.shape[1],
            np=np,
        )
        base, metric_depth, camera_to_world = _calibration_to_policy_frame(
            calibration_rgb,
            calibration_depth,
            calibration_to_world,
            np,
        )
    wrist_metric_depth = None
    wrist_camera_to_world = None
    if wrist_depth is None:
        wrist = _rotated_image(obs, "robot0_eye_in_hand_image", np)
    else:
        wrist_calibration_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1]).astype(np.uint8, copy=False)
        wrist_calibration_depth, wrist_calibration_to_world = _camera_geometry(
            env,
            wrist_depth,
            height=wrist_calibration_rgb.shape[0],
            width=wrist_calibration_rgb.shape[1],
            np=np,
            camera_name="robot0_eye_in_hand",
        )
        wrist, wrist_metric_depth, wrist_camera_to_world = _calibration_to_policy_frame(
            wrist_calibration_rgb,
            wrist_calibration_depth,
            wrist_calibration_to_world,
            np,
        )
    proprio = np.concatenate(
        (
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"], np),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    wire = {
        "rgb": base,
        "rgb_views": {"base": base, "left_wrist": wrist},
        "geometry_frame": "mujoco_world",
        "eef_poses": {
            "left": {
                "position_xyz": np.asarray(obs["robot0_eef_pos"]).tolist(),
                "quaternion_xyzw": np.asarray(obs["robot0_eef_quat"]).tolist(),
                "frame": "mujoco_world",
                "gripper_opening_m": float(np.abs(obs["robot0_gripper_qpos"]).sum()),
            }
        },
        "proprio_schema": [
            "eef_world_x_m",
            "eef_world_y_m",
            "eef_world_z_m",
            "eef_rotvec_x_rad",
            "eef_rotvec_y_rad",
            "eef_rotvec_z_rad",
            "left_finger_qpos",
            "right_finger_qpos",
        ],
        "manipulation_capabilities": {
            "dual_arm": False,
            "arms": ["left"],
            "mobile_base": False,
            "grasp_macros": True,
            "gripper_command": {"open": -1.0, "close": 1.0},
        },
        "proprio_state": proprio,
        "state_xyzyaw": np.zeros(4, dtype=np.float32),
        "instruction": state["instruction"],
        "episode_id": state["episode_id"],
        "scene_id": state["scene_id"],
        "step_id": state["action_steps"],
        "backend": "mujoco",
        "task_type": "libero_pro" if state.get("variant") == "pro" else "libero",
        "split": state["split"],
        "task_success": bool(state["success"]),
        "last_primitive_result": dict(state.get("last_primitive_result") or {}),
        "manipulation_primitives": list(_MANIPULATION_PRIMITIVES),
        "task_memory_key": state.get("task_memory_key", state["scene_id"]),
        "benchmark_suite": state.get("suite", state["scene_id"]),
        "benchmark_task_id": int(state.get("task_id", 0)),
        "benchmark_seed": int(state.get("seed", 0)),
        "benchmark_variant": state.get("variant", "standard"),
        "pixel_frame_id": "rgb_views.base",
        "pixel_frame_ids": {
            "base": "rgb_views.base",
            "left_wrist": "rgb_views.left_wrist",
        },
        "pixel_frame_convention": "libero_pi0_policy_180_v1",
        "manipulation_scene": _robot_articulation_scene(env, obs, np),
    }
    depth_views = {}
    camera_to_world_views = {}
    if metric_depth is not None and camera_to_world is not None:
        depth_views["base"] = metric_depth
        camera_to_world_views["base"] = camera_to_world
        wire.update(
            {
                "depth": metric_depth,
                "camera_to_world": camera_to_world,
            }
        )
    if wrist_metric_depth is not None and wrist_camera_to_world is not None:
        depth_views["left_wrist"] = wrist_metric_depth
        camera_to_world_views["left_wrist"] = wrist_camera_to_world
    perception_resolution = int(state.get("perception_resolution") or 0)
    if perception_resolution > 0:
        for camera_name, view_name in (
            ("agentview", "agentview_high"),
            ("robot0_eye_in_hand", "wrist_high"),
        ):
            rgb_high, depth_high, transform_high = _render_calibrated_policy_view(
                env,
                camera_name,
                perception_resolution,
                np,
            )
            wire["rgb_views"][view_name] = rgb_high
            depth_views[view_name] = depth_high
            camera_to_world_views[view_name] = transform_high
            wire["pixel_frame_ids"][view_name] = "rgb_views.%s" % view_name
        wire["perception_resolution"] = perception_resolution
    if depth_views:
        wire["depth_views"] = depth_views
        wire["camera_to_world_views"] = camera_to_world_views
    return wire


def _camera_geometry(env, depth, height, width, np, camera_name="agentview"):
    """Return RGB-D calibration-frame depth and pixel-to-world transform."""
    sim = env.sim
    normalized = np.asarray(depth, dtype=np.float64)
    if normalized.ndim == 3:
        normalized = normalized[..., 0]
    extent = float(sim.model.stat.extent)
    near = float(sim.model.vis.map.znear) * extent
    far = float(sim.model.vis.map.zfar) * extent
    metric_depth = near / (1.0 - normalized * (1.0 - near / far))
    metric_depth = np.ascontiguousarray(metric_depth[::-1]).astype(np.float32)

    camera_id = sim.model.camera_name2id(camera_name)
    fovy = float(sim.model.cam_fovy[camera_id])
    focal = 0.5 * float(height) / np.tan(fovy * np.pi / 360.0)
    intrinsic = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    camera_pose = np.eye(4, dtype=np.float64)
    camera_pose[:3, :3] = np.asarray(sim.data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    camera_pose[:3, 3] = np.asarray(sim.data.cam_xpos[camera_id], dtype=np.float64)
    camera_axis_correction = np.diag([1.0, -1.0, -1.0, 1.0])
    camera_pose = camera_pose @ camera_axis_correction
    intrinsic_4 = np.eye(4, dtype=np.float64)
    intrinsic_4[:3, :3] = intrinsic
    world_to_camera = intrinsic_4 @ np.linalg.inv(camera_pose)
    return metric_depth, np.linalg.inv(world_to_camera).astype(np.float64)


def _max_steps(suite_name, override=None, variant="standard"):
    if override is not None:
        value = int(override)
        if value <= 0:
            raise ValueError("LIBERO max_steps override must be positive")
        return value
    if variant == "pro":
        return 10000
    values = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }
    if suite_name not in values:
        raise ValueError("Unknown LIBERO suite: %s" % suite_name)
    return values[suite_name]


def _suite_split(suite_name):
    return suite_name[len("libero_") :] if suite_name.startswith("libero_") else suite_name


def _pro_task_suite(benchmark, get_libero_path, suite_name):
    match = re.fullmatch(r"(libero_(?:spatial|object|goal|10))_(?:task|swap|lan|object)", suite_name)
    if match is None:
        return benchmark.get_benchmark(suite_name)()
    base_suite = benchmark.get_benchmark(match.group(1))()
    bddl_root = get_libero_path("bddl_files")
    tasks = []
    for base_task in base_suite.tasks:
        bddl_path = os.path.join(bddl_root, suite_name, base_task.bddl_file)
        with open(bddl_path, "r") as handle:
            source = handle.read()
        language_match = re.search(r"\(:language\s+([^\n\r)]+)", source)
        if language_match is None:
            raise ValueError("LIBERO-PRO BDDL is missing :language: %s" % bddl_path)
        tasks.append(
            benchmark.Task(
                name=base_task.name,
                language=language_match.group(1).strip(),
                problem=base_task.problem,
                problem_folder=suite_name,
                bddl_file=base_task.bddl_file,
                init_states_file=base_task.init_states_file,
            )
        )
    base_suite.name = suite_name
    base_suite.tasks = tasks
    base_suite.n_tasks = len(tasks)
    return base_suite


def _task_init_states(task_suite, task_id, get_libero_path, variant):
    try:
        return task_suite.get_task_init_states(task_id)
    except pickle.UnpicklingError as exc:
        if "Weights only load failed" not in str(exc):
            raise
        restricted_load = True
    except TypeError as exc:
        if variant != "pro" or "weights_only" not in str(exc):
            raise
        restricted_load = False

    import torch

    task = task_suite.get_task(task_id)
    root = os.path.realpath(get_libero_path("init_states"))
    path = os.path.realpath(os.path.join(root, task.problem_folder, task.init_states_file))
    if os.path.commonpath([root, path]) != root:
        raise ValueError("LIBERO init-state path must remain inside the benchmark asset directory")
    if not restricted_load:
        return torch.load(path, map_location="cpu")

    import numpy as np

    reconstruct = (getattr(np, "_core", None) or np.core).multiarray._reconstruct
    numpy_globals = [
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        (reconstruct, "numpy._core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(numpy_globals):
        return torch.load(path, map_location="cpu", weights_only=True)


def _build_episode_catalog(task_suite, get_libero_path, args, max_steps):
    episodes = []
    initial_states_by_task = {}
    unavailable_tasks = []
    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        try:
            task_initial_states = _task_init_states(
                task_suite,
                task_id,
                get_libero_path,
                args.variant,
            )
            initial_state_count = len(task_initial_states)
        except Exception as exc:  # noqa: BLE001 - one broken benchmark task must not hide valid tasks
            unavailable_tasks.append(
                {
                    "task_id": task_id,
                    "instruction": str(task.language),
                    "reason": str(exc)[:500],
                }
            )
            continue
        if initial_state_count <= 0:
            unavailable_tasks.append(
                {
                    "task_id": task_id,
                    "instruction": str(task.language),
                    "reason": "no initial states",
                }
            )
            continue
        initial_states_by_task[task_id] = task_initial_states
        for trial_index in range(min(args.trials_per_task, initial_state_count)):
            episodes.append(
                {
                    "episode_id": "%s:task-%02d:trial-%02d" % (args.suite, task_id, trial_index),
                    "instruction": str(task.language),
                    "scene_id": str(task.problem_folder),
                    "task_memory_key": "%s:task-%02d" % (args.suite, task_id),
                    "task_id": task_id,
                    "trial_index": trial_index,
                    "split": _suite_split(args.suite),
                    "max_steps": max_steps,
                    "max_act_calls": int(math.ceil(float(max_steps) / args.execute_horizon)),
                }
            )
    if args.num_episodes > 0:
        episodes = episodes[: args.num_episodes]
    return episodes, initial_states_by_task, unavailable_tasks


def _serve(args):
    import numpy as np

    if args.variant == "pro":
        from liberopro.liberopro import get_libero_path
        from liberopro.liberopro import benchmark
        from liberopro.liberopro.envs import OffScreenRenderEnv
    else:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(args.seed)
    try:
        task_suite = (
            _pro_task_suite(benchmark, get_libero_path, args.suite)
            if args.variant == "pro"
            else benchmark.get_benchmark(args.suite)()
        )
    except Exception as exc:
        raise ValueError("Unknown LIBERO %s suite %r: %s" % (args.variant, args.suite, exc))
    max_steps = _max_steps(args.suite, args.max_steps, args.variant)
    episodes, initial_states_by_task, unavailable_tasks = _build_episode_catalog(
        task_suite,
        get_libero_path,
        args,
        max_steps,
    )
    _send(
        {
            "ok": True,
            "episodes": episodes,
            "suite": args.suite,
            "unavailable_tasks": unavailable_tasks,
        }
    )

    env = None
    current_task_id = None
    initial_states = None
    state = {
        "obs": None,
        "instruction": "",
        "episode_id": "",
        "scene_id": "",
        "task_memory_key": "",
        "split": _suite_split(args.suite),
        "suite": args.suite,
        "variant": args.variant,
        "seed": args.seed,
        "perception_resolution": args.perception_resolution,
        "action_steps": 0,
        "result_sequence": 0,
        "success": False,
        "done": False,
    }
    try:
        while True:
            command = _receive()
            kind = command.get("command")
            if kind == "close":
                _send({"ok": True})
                break
            if kind == "reset":
                task_id = int(command["task_id"])
                trial_index = int(command["trial_index"])
                task = task_suite.get_task(task_id)
                if task_id != current_task_id:
                    if env is not None:
                        env.close()
                    task_bddl_file = get_libero_path("bddl_files") + "/" + task.problem_folder + "/" + task.bddl_file
                    env = OffScreenRenderEnv(
                        bddl_file_name=task_bddl_file,
                        camera_heights=args.resolution,
                        camera_widths=args.resolution,
                        camera_depths=True,
                        horizon=_native_episode_horizon(max_steps, args.wait_steps),
                    )
                    env.seed(args.seed)
                    initial_states = initial_states_by_task.get(task_id, ())
                    current_task_id = task_id
                if trial_index >= len(initial_states):
                    raise IndexError(
                        "LIBERO trial %d exceeds %d initial states for task %d"
                        % (trial_index, len(initial_states), task_id)
                    )
                env.reset()
                obs = env.set_init_state(initial_states[trial_index])
                for _ in range(args.wait_steps):
                    obs, _reward, _done, _info = env.step([0.0] * 6 + [-1.0])
                    if _native_episode_terminated(env):
                        raise RuntimeError("LIBERO episode terminated during reset stabilization")
                state.update(
                    {
                        "obs": obs,
                        "instruction": str(task.language),
                        "episode_id": str(command["episode_id"]),
                        "scene_id": str(task.problem_folder),
                        "task_memory_key": "%s:task-%02d" % (args.suite, task_id),
                        "task_id": task_id,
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
                if env is None or state["obs"] is None:
                    raise RuntimeError("LIBERO step requested before reset")
                actions = np.asarray(command["actions"], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] != 7:
                    raise ValueError("LIBERO actions must have shape [N, 7], got %r" % (actions.shape,))
                frames = []
                executed_actions = []
                action_steps_before = state["action_steps"]
                eef_z_trace = [float(state["obs"]["robot0_eef_pos"][2])]
                gripper_opening_trace = [float(np.abs(state["obs"]["robot0_gripper_qpos"]).sum())]
                for action in actions:
                    if _update_episode_terminal_state(state, env, False, max_steps):
                        break
                    frames.append(_rotated_image(state["obs"], "agentview_image", np))
                    obs, _reward, done, _info = env.step(action.tolist())
                    executed_actions.append(action.tolist())
                    state["obs"] = obs
                    state["action_steps"] += 1
                    eef_z_trace.append(float(obs["robot0_eef_pos"][2]))
                    gripper_opening_trace.append(float(np.abs(obs["robot0_gripper_qpos"]).sum()))
                    if _update_episode_terminal_state(state, env, done, max_steps):
                        break
                state["last_primitive_result"] = _finalize_execution_result(
                    state,
                    "vla_act",
                    {
                        "steps_used": len(frames),
                        "final_eef_pos": [float(value) for value in state["obs"]["robot0_eef_pos"]],
                        "eef_z_trace": eef_z_trace,
                        "gripper_opening_trace": gripper_opening_trace,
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
                        "execution": {
                            "kind": "native_action_input_v1",
                            "episode_id": state["episode_id"],
                            "action_semantics": "native_action_input",
                            "actions": executed_actions,
                            "action_steps_before": action_steps_before,
                            "action_steps_after": state["action_steps"],
                            "done": state["done"],
                            "success": state["success"],
                        },
                    }
                )
                continue
            if kind == "primitive":
                if env is None or state["obs"] is None:
                    raise RuntimeError("LIBERO primitive requested before reset")
                name = str(command.get("name") or "")
                arguments = command.get("arguments") or {}
                if name not in _MANIPULATION_PRIMITIVES:
                    raise ValueError("Unknown LIBERO manipulation primitive: %r" % name)
                if not isinstance(arguments, dict):
                    raise TypeError("primitive arguments must be a mapping")
                frames = []

                def step_action(action, _env=env, _frames=frames):
                    if _update_episode_terminal_state(state, _env, False, max_steps):
                        return False
                    _frames.append(_rotated_image(state["obs"], "agentview_image", np))
                    obs, _reward, done, _info = _env.step(np.asarray(action, dtype=np.float32).tolist())
                    state["obs"] = obs
                    state["action_steps"] += 1
                    _update_episode_terminal_state(state, _env, done, max_steps)
                    return True

                result = _execute_primitive(name, arguments, state, step_action, np)
                result = _attach_primitive_context(result, arguments)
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
                    }
                )
                continue
            raise ValueError("Unknown LIBERO worker command: %r" % kind)
    finally:
        if env is not None:
            env.close()


_finalize_execution_result = _worker_common.finalize_execution_result


def _attach_primitive_context(result, arguments):
    contextual = dict(result)
    for key in ("grounding_id", "grounding_stage"):
        if arguments.get(key) is not None:
            contextual[key] = arguments[key]
    return contextual


def _execute_primitive(name, arguments, state, step_action, np):
    if name in ("move_to", "move_pose"):
        xyz = arguments.get("xyz")
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            raise ValueError("%s requires xyz=[x,y,z]" % name)
        target = np.asarray(xyz, dtype=np.float32)
        if not np.isfinite(target).all():
            raise ValueError("%s xyz must contain finite values" % name)
        is_pose = name == "move_pose"
        max_steps = _int_argument(
            arguments,
            "max_steps",
            150 if is_pose else 80,
            minimum=1,
        )
        gripper = _float_argument(arguments, "gripper", -1.0, minimum=-1.0, maximum=1.0)
        tolerance = _float_argument(arguments, "tol", 0.012, minimum=0.0, maximum=0.10)
        step_clip = _float_argument(
            arguments,
            "step_clip",
            0.020 if is_pose else 0.025,
            minimum=0.001,
            maximum=0.05,
        )
        action_scale = _float_argument(arguments, "action_scale", 0.05, minimum=0.001, maximum=0.20)
        orientation_tolerance = (
            _float_argument(arguments, "ori_tol", 0.05, minimum=0.0, maximum=0.50) if is_pose else 0.05
        )
        pitch_step = _float_argument(arguments, "pitch_step", 0.08, minimum=0.001, maximum=0.50) if is_pose else 0.08
        yaw_step = _float_argument(
            arguments,
            "yaw_step" if is_pose else "yaw_step_clip",
            0.08 if is_pose else 0.10,
            minimum=0.001,
            maximum=0.50,
        )
        target_yaw = arguments.get("target_yaw")
        target_pitch = arguments.get("target_pitch") if is_pose else None
        target_yaw = None if target_yaw is None else _float_argument(arguments, "target_yaw", 0.0)
        target_pitch = None if target_pitch is None else _float_argument(arguments, "target_pitch", 0.0)
        start_position = np.asarray(state["obs"]["robot0_eef_pos"], dtype=np.float64).copy()
        start_quat = _normalized_quat_xyzw(state["obs"]["robot0_eef_quat"], np)
        start_pitch = _eef_pitch(start_quat, np)
        start_yaw = _eef_yaw(start_quat, np)
        instability_reason = None
        steps_used = 0
        for _ in range(max_steps):
            obs = state["obs"]
            current = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            diff = target - current
            distance = float(np.linalg.norm(diff))
            if not np.isfinite(current).all():
                instability_reason = "non-finite end-effector position"
                break
            quat = obs["robot0_eef_quat"]
            yaw_error = 0.0 if target_yaw is None else _wrap_angle(float(target_yaw) - _eef_yaw(quat, np), np)
            pitch_error = 0.0 if target_pitch is None else _wrap_angle(float(target_pitch) - _eef_pitch(quat, np), np)
            if (
                distance < tolerance
                and abs(yaw_error) < orientation_tolerance
                and abs(pitch_error) < orientation_tolerance
            ):
                break
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(np.clip(diff, -step_clip, step_clip) / action_scale, -1.0, 1.0)
            action[3] = float(np.clip(np.clip(pitch_error, -pitch_step, pitch_step) / 0.10, -1.0, 1.0))
            action[5] = float(np.clip(np.clip(yaw_error, -yaw_step, yaw_step) / 0.10, -1.0, 1.0))
            action[6] = gripper
            if not step_action(action):
                break
            steps_used += 1
        final = np.asarray(state["obs"]["robot0_eef_pos"], dtype=np.float64)
        final_quat = _normalized_quat_xyzw(state["obs"]["robot0_eef_quat"], np)
        final_pitch = _eef_pitch(final_quat, np)
        final_yaw = _eef_yaw(final_quat, np)
        final_dist = float(np.linalg.norm(target.astype(np.float64) - final))
        pitch_error = None if target_pitch is None else _wrap_angle(target_pitch - final_pitch, np)
        yaw_error = None if target_yaw is None else _wrap_angle(target_yaw - final_yaw, np)
        orientation_reached = all(
            error is None or abs(float(error)) < orientation_tolerance for error in (pitch_error, yaw_error)
        )
        result = {
            "target_xyz": target.astype(float).tolist(),
            "target_pitch": target_pitch,
            "target_yaw": target_yaw,
            "start_eef_pos": start_position.round(5).tolist(),
            "start_eef_quat_xyzw": start_quat.round(7).tolist(),
            "start_pitch": start_pitch,
            "start_yaw": start_yaw,
            "final_eef_pos": final.round(5).tolist(),
            "final_eef_quat_xyzw": final_quat.round(7).tolist(),
            "final_dist_m": final_dist,
            "final_pitch": final_pitch,
            "final_yaw": final_yaw,
            "final_pitch_error": pitch_error,
            "final_yaw_error": yaw_error,
            "orientation_drift_rad": _quat_angle_distance(start_quat, final_quat, np),
            "position_tolerance_m": tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
            "position_reached": final_dist < tolerance,
            "orientation_reached": orientation_reached,
            "converged": final_dist < tolerance and orientation_reached,
            "pose_stable": instability_reason is None,
            "instability_reason": instability_reason,
            "steps_used": steps_used,
            "max_steps": max_steps,
        }
        if instability_reason is not None:
            result["error"] = "pose instability: %s" % instability_reason
        return result

    if name in ("rotate_wrist", "rotate_pitch"):
        is_yaw = name == "rotate_wrist"
        target_key = "target_yaw" if is_yaw else "target_pitch"
        delta_key = "delta_yaw" if is_yaw else "delta_pitch"
        measure = _eef_yaw if is_yaw else _eef_pitch
        start = measure(state["obs"]["robot0_eef_quat"], np)
        target = arguments.get(target_key)
        delta = arguments.get(delta_key)
        if target is None and delta is None:
            return {
                "error": "need %s or %s" % (target_key, delta_key),
                "start": start,
                "steps_used": 0,
            }
        target = (
            _float_argument(arguments, target_key, 0.0)
            if target is not None
            else start
            + _float_argument(
                arguments,
                delta_key,
                0.0,
            )
        )
        max_steps = _int_argument(arguments, "max_steps", 40, minimum=1)
        gripper = _float_argument(arguments, "gripper", 1.0, minimum=-1.0, maximum=1.0)
        tolerance = _float_argument(arguments, "tol", 0.02, minimum=0.0, maximum=0.50)
        step_clip = _float_argument(arguments, "step_clip", 0.10, minimum=0.001, maximum=0.50)
        start_position = np.asarray(state["obs"]["robot0_eef_pos"], dtype=np.float64).copy()
        start_quat = _normalized_quat_xyzw(state["obs"]["robot0_eef_quat"], np)
        instability_reason = None
        steps_used = 0
        for _ in range(max_steps):
            current = measure(state["obs"]["robot0_eef_quat"], np)
            error = _wrap_angle(target - current, np)
            if abs(error) < tolerance:
                break
            current_position = np.asarray(state["obs"]["robot0_eef_pos"], dtype=np.float64)
            position_error = start_position - current_position
            if float(np.linalg.norm(position_error)) > _ROTATION_POSITION_ABORT_M:
                instability_reason = (
                    "end-effector position drift exceeded %.3f m during rotation" % _ROTATION_POSITION_ABORT_M
                )
                break
            action = np.zeros(7, dtype=np.float32)
            action[:3] = np.clip(
                np.clip(
                    position_error,
                    -_ROTATION_POSITION_STEP_CLIP_M,
                    _ROTATION_POSITION_STEP_CLIP_M,
                )
                / 0.05,
                -1.0,
                1.0,
            )
            action[5 if is_yaw else 3] = float(np.clip(np.clip(error, -step_clip, step_clip) / 0.10, -1.0, 1.0))
            action[6] = gripper
            if not step_action(action):
                break
            steps_used += 1
        final = measure(state["obs"]["robot0_eef_quat"], np)
        final_error = _wrap_angle(target - final, np)
        final_position = np.asarray(state["obs"]["robot0_eef_pos"], dtype=np.float64)
        final_position_error = float(np.linalg.norm(start_position - final_position))
        final_quat = _normalized_quat_xyzw(state["obs"]["robot0_eef_quat"], np)
        position_reached = final_position_error < _ROTATION_POSITION_TOL_M
        orientation_reached = abs(final_error) < tolerance
        result = {
            "start": start,
            "target": target,
            "final": final,
            "final_error": final_error,
            "start_eef_pos": start_position.round(5).tolist(),
            "final_eef_pos": final_position.round(5).tolist(),
            "start_eef_quat_xyzw": start_quat.round(7).tolist(),
            "final_eef_quat_xyzw": final_quat.round(7).tolist(),
            "position_error_m": final_position_error,
            "position_tolerance_m": _ROTATION_POSITION_TOL_M,
            "position_reached": position_reached,
            "orientation_tolerance_rad": tolerance,
            "orientation_reached": orientation_reached,
            "converged": orientation_reached and position_reached,
            "pose_stable": instability_reason is None,
            "instability_reason": instability_reason,
            "steps_used": steps_used,
            "max_steps": max_steps,
        }
        if instability_reason is not None:
            result["error"] = "rotation instability: %s" % instability_reason
        result.update(
            {
                "start_yaw" if is_yaw else "start_pitch": start,
                "target_yaw" if is_yaw else "target_pitch": target,
                "final_yaw" if is_yaw else "final_pitch": final,
            }
        )
        return result

    step_key = "max_steps" if name == "release" else "steps"
    steps = _int_argument(
        arguments,
        step_key,
        20 if name == "release" else 5,
        minimum=1,
    )
    raw_gripper = arguments.get("gripper")
    gripper = -1.0 if name == "release" or raw_gripper is None else float(raw_gripper)
    used = 0
    for _ in range(steps):
        action = np.zeros(7, dtype=np.float32)
        action[6] = float(np.clip(gripper, -1.0, 1.0))
        if not step_action(action):
            break
        used += 1
    return {"gripper": gripper, "steps_used": used, step_key: steps}


def _wrap_angle(value, np):
    return float((float(value) + np.pi) % (2 * np.pi) - np.pi)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--variant", choices=("standard", "pro"), default="standard")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--trials-per-task", type=int, default=50)
    parser.add_argument("--execute-horizon", type=int, default=5)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--perception-resolution", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int)
    return parser.parse_args()


def _set_connection(conn):
    global _CONNECTION
    _CONNECTION = conn


def main():
    return _worker_common.run_rpc_worker_main(_parse_args, _serve, _set_connection, _receive, _send)


if __name__ == "__main__":
    raise SystemExit(main())
