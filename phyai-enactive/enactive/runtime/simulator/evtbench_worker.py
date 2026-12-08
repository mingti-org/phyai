#!/usr/bin/env python3
"""Run official TrackVLA EVTBench reset and step in a worker process."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle  # noqa: E402


_PROTOCOL_OUT = None

_DAGGER_TRACKING_MIN_DISTANCE_M = 1.0
_DAGGER_TRACKING_TARGET_DISTANCE_M = 2.0
_DAGGER_TRACKING_MAX_DISTANCE_M = 3.0
_CAMERA_VIEWS = ("front", "left", "right", "rear")
_CAMERA_SENSOR_KEYS = {
    "front": "jaw_rgb_sensor",
    "left": "left_rgb_sensor",
    "right": "right_rgb_sensor",
    "rear": "back_rgb_sensor",
}
_CAMERA_PARAM_KEYS = {
    "front": "agent_1_articulated_agent_jaw_rgb",
    "left": "agent_1_articulated_agent_left_rgb",
    "right": "agent_1_articulated_agent_right_rgb",
    "rear": "agent_1_articulated_agent_back_rgb",
}
_CAMERA_PANOPTIC_PARAM_KEY = "agent_1_articulated_agent_jaw_panoptic"
# Running this file by path puts ``enactive/runtime/simulator`` first on sys.path,
# which would shadow the external ``habitat`` package with our ``habitat.py``.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) != _SCRIPT_DIR]


def _safe_recovery_candidate_valid(distance_to_leader):
    return _DAGGER_TRACKING_MIN_DISTANCE_M <= distance_to_leader <= _DAGGER_TRACKING_MAX_DISTANCE_M


def _require_backward_recovery_support(session_type):
    if not (
        hasattr(session_type, "backward_recovery_pending")
        and callable(getattr(session_type, "probe_backward_recovery", None))
        and callable(getattr(session_type, "evaluate_backward_recovery", None))
    ):
        raise RuntimeError(
            "EVTBench backward label recovery requires native commit 993b2cea or compatible source. "
            "Select it with --evtbench-root or set ENACTIVE_DAGGER_EVTBENCH_BACKWARD_RECOVERY=false."
        )


def _radial_recovery_target(robot_position, predicted_leader):
    offset_x = float(robot_position[0]) - float(predicted_leader[0])
    offset_z = float(robot_position[2]) - float(predicted_leader[2])
    distance = math.hypot(offset_x, offset_z)
    if distance <= 1e-6:
        return None
    scale = _DAGGER_TRACKING_TARGET_DISTANCE_M / distance
    return (
        float(predicted_leader[0]) + offset_x * scale,
        float(predicted_leader[1]),
        float(predicted_leader[2]) + offset_z * scale,
    )


def _initialize_protocol():
    global _PROTOCOL_OUT
    _PROTOCOL_OUT = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr


def _camera_local_height_from_ground_height(mount_height_m, base_offset_y):
    return float(mount_height_m) + float(base_offset_y)


def _collect_rgb_views(observations):
    """Publish the Spot native sensors under canonical navigation view names."""
    import numpy as np

    return {
        view: np.ascontiguousarray(observations[sensor_key][:, :, :3]).astype(np.uint8, copy=False)
        for view, sensor_key in _CAMERA_PARAM_KEYS.items()
    }


def _reset_episode_position(command, episodes, positions_by_index):
    position = positions_by_index[int(command["dataset_index"])]
    expected = episodes[position]
    if any(command[key] != expected[key] for key in (
        "scene_id", "official_episode_id", "instruction", "avatar_names", "main_human_semantic_id",
    )):
        raise ValueError("EVTBench native episode identity mismatch")
    return position


def _episode_asset_identity(episode):
    info = episode.info
    return (
        str(episode.scene_id),
        (str(info["main_humanoid_name"]), *(str(name) for name in info["extra_humanoid_names"])),
        int(info["main_human_semantic_id"]),
    )


def _validate_loaded_episode_assets(env, identity, *, detector):
    """Check native objects, not just metadata, before exposing the reset frame."""
    if _episode_asset_identity(env.current_episode) != identity:
        raise RuntimeError("EVTBench loaded episode asset identity mismatch")
    _, names, semantic_id = identity
    for index, name in enumerate(names):
        agent_index = 0 if index == 0 else index + 1
        agent = env.sim.agents_mgr[agent_index].articulated_agent
        expected = os.path.join("data/humanoids/humanoid_data", name, name + ".urdf")
        if os.path.realpath(agent.urdf_path) != os.path.realpath(expected):
            raise RuntimeError("EVTBench loaded avatar mismatch: agent_%s expected %s, got %s"
                               % (agent_index, expected, agent.urdf_path))
        if index == 0:
            # Skinned humanoids have no visual_scene_nodes; their semantic ID
            # belongs to the native articulated root node.
            actual_id = int(agent.sim_obj.root_scene_node.semantic_id)
            if actual_id != semantic_id:
                raise RuntimeError("EVTBench loaded target semantic ID mismatch: expected %s, got %s"
                                   % (semantic_id, actual_id))
    if detector:
        sensor = env.task.sensor_suite.sensors["agent_1_main_humanoid_detector_sensor"]
        if int(sensor._human_id) != semantic_id:
            raise RuntimeError("EVTBench detector target mismatch: expected %s, got %s"
                               % (semantic_id, sensor._human_id))


def _capture_random_state():
    import numpy as np

    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    # The bridge and native runtime can use different NumPy versions. Only send
    # Python primitives; repickling an ndarray can reference unavailable modules.
    numpy_state = (algorithm, keys.tolist(), int(position), int(has_gauss), float(cached_gauss))
    return random.getstate(), numpy_state


def _restore_random_state(state):
    import numpy as np

    python_state, numpy_state = state
    algorithm, keys, position, has_gauss, cached_gauss = numpy_state
    random.setstate(python_state)
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))


def check_sdk():
    from importlib.metadata import version

    import habitat_sim
    import magnum
    import numpy as np
    from evt_bench.default import get_config
    from simple_pid import PID

    expected = {"habitat-sim": "0.3.1", "habitat-lab": "0.3.1", "simple-pid": "2.0.1"}
    versions = {name: version(name) for name in expected}
    if versions != expected:
        raise RuntimeError(f"EVTBench requires {expected}, found {versions}")
    if not habitat_sim.built_with_bullet:
        raise RuntimeError("EVTBench requires Habitat-Sim with Bullet physics")
    sensor = habitat_sim.CameraSensorSpec()
    sensor.orientation = magnum.Vector3(0.1, 0.2, 0.3)
    np.testing.assert_allclose(sensor.orientation, [0.1, 0.2, 0.3])
    return {**versions, "bullet": True, "config_loader": get_config.__name__, "pid": PID.__name__}


def _serve(args):
    import habitat
    import habitat_sim
    import numpy as np
    from evt_bench.default import get_config
    from habitat.config import read_write
    from habitat.datasets import make_dataset
    from habitat.tasks.rearrange.utils import get_angle_to_pos
    from habitat_sim.gfx import LightInfo, LightPositionModel

    config = get_config(args.config)
    benchmark_seed = int(config.habitat.simulator.seed)
    random.seed(benchmark_seed)
    np.random.seed(benchmark_seed)
    with read_write(config):
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.environment.iterator_options.group_by_scene = False
        config.habitat.environment.iterator_options.cycle = False
        if args.camera_hfov is not None:
            sensors = config.habitat.simulator.agents.agent_1.sim_sensors
            for sensor_name in tuple(_CAMERA_SENSOR_KEYS.values()) + ("jaw_panoptic_sensor",):
                sensors[sensor_name].hfov = int(args.camera_hfov)
    dataset = make_dataset(id_dataset=config.habitat.dataset.type, config=config.habitat.dataset)
    indexed_episodes = list(enumerate(dataset.episodes))
    if args.episode_indices_file:
        with open(args.episode_indices_file, "r") as handle:
            selected_indices = [int(value) for value in json.load(handle)]
        indexed_episodes = [indexed_episodes[index] for index in selected_indices]
    elif args.num_episodes > 0:
        indexed_episodes = indexed_episodes[: args.num_episodes]
    dataset.episodes = [episode for _, episode in indexed_episodes]
    episodes = [
        {
            "dataset_index": int(dataset_index),
            "official_episode_id": str(episode.episode_id),
            "instruction": str(episode.info["instruction"]),
            "scene_id": str(episode.scene_id),
            "avatar_names": list(_episode_asset_identity(episode)[1]),
            "main_human_semantic_id": int(episode.info["main_human_semantic_id"]),
            "max_steps": int(config.habitat.environment.max_episode_steps),
        }
        for dataset_index, episode in indexed_episodes
    ]
    positions_by_index = {item["dataset_index"]: position for position, item in enumerate(episodes)}
    action_config = config.habitat.task.actions.agent_1_base_velocity
    teacher_action_config = config.habitat.task.actions.get("agent_1_oracle_follow_action")
    episode_objects = list(dataset.episodes)
    # HELLO only enumerates CPU metadata. A worker owns one scene/avatar group.
    env = None
    bound_asset_identity = None
    replay_session = None
    replay_teacher_error = None
    if args.replay_teacher_config or args.replay_teacher_config_sha256:
        if not args.replay_teacher_config or not args.replay_teacher_config_sha256:
            raise ValueError(
                "--replay-teacher-config and --replay-teacher-config-sha256 must be set together"
            )
        from evt_bench.replay_teacher import (
            PAYLOAD_SCHEMA,
            SIMPLE_PID_VERSION,
            PoseReplayTeacherSession,
            ReplayTeacherError,
            load_config,
        )

        replay_teacher_error = ReplayTeacherError
        recovery_options = {}
        if args.backward_recovery:
            _require_backward_recovery_support(PoseReplayTeacherSession)
            recovery_options["backward_recovery"] = True
        replay_config, replay_config_sha256 = load_config(
            args.replay_teacher_config,
            args.replay_teacher_config_sha256,
        )
        replay_session = PoseReplayTeacherSession(
            main_config=config,
            config=replay_config,
            config_sha256=replay_config_sha256,
            **recovery_options,
        )

    hello = {
        "ok": True,
        "episodes": episodes,
        "ctrl_freq": float(config.habitat.simulator.ctrl_freq),
        "longitudinal_speed": float(action_config.longitudinal_lin_speed),
        "lateral_speed": float(action_config.lateral_lin_speed),
        "angular_speed": float(action_config.ang_speed),
    }
    if replay_session is not None:
        hello.update(
            {
                "replay_teacher_enabled": True,
                "replay_teacher_schema": PAYLOAD_SCHEMA,
                "replay_teacher_config_sha256": replay_config_sha256,
                "replay_teacher_simple_pid_version": SIMPLE_PID_VERSION,
            }
        )
    write_framed_pickle(_PROTOCOL_OUT, hello)
    state = {
        "step": 0,
        "followed_step": 0,
        "too_far_count": 0,
        "status": "Normal",
        "done": False,
        "metrics": {},
        "observation": None,
        "leader_position": None,
    }

    def pose_world():
        robot = env.sim.agents_mgr[1].articulated_agent
        transform = robot.base_transformation
        heading = get_angle_to_pos(transform.transform_vector(np.array([1.0, 0.0, 0.0])))
        return np.array([*robot.base_pos, heading], dtype=np.float32)

    def rgb_views():
        return _collect_rgb_views(env.sim.get_sensor_observations())

    def configure_camera_mount():
        if args.camera_mount_height is None:
            return
        import magnum as mn

        robot = env.sim.agents_mgr[1].articulated_agent
        local_height = _camera_local_height_from_ground_height(
            args.camera_mount_height,
            robot.params.base_offset[1],
        )
        camera_keys = tuple(_CAMERA_PARAM_KEYS[view] for view in _CAMERA_VIEWS)
        camera_keys += (_CAMERA_PANOPTIC_PARAM_KEY,)
        for camera_key in camera_keys:
            camera = robot.params.cameras[camera_key]
            if camera.attached_link_id != -1:
                raise RuntimeError("EVTBench camera override requires base-mounted sensors")
            offset = camera.cam_offset_pos
            camera.cam_offset_pos = mn.Vector3(offset[0], local_height, offset[2])
        robot.update()

    def result_metrics():
        info = env.get_metrics()
        detector = state["observation"]["agent_1_main_humanoid_detector_sensor"]
        steps = int(state["step"])
        if steps < 300:
            success = bool(info["human_following_success"] and info["human_following"])
        else:
            success = bool(info["human_following"])
        reason = {
            "Collision": "collision",
            "Lost": "lost",
        }.get(state["status"], "episode_over" if env.episode_over else "running")
        return {
            "reason": reason,
            "finish": bool(env.episode_over),
            "status": state["status"],
            "success": success,
            "following_rate": float(state["followed_step"] / steps) if steps else 0.0,
            "following_step": int(state["followed_step"]),
            "total_step": steps,
            "collision": float(info["human_collision"]),
            "distance_to_leader": float(info["distance_to_leader"]),
            "human_following": float(info["human_following"]),
            "facing": float(np.asarray(detector["facing"]).reshape(-1)[0]),
        }

    def shortest_path_points(start_position, end_position):
        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(start_position, dtype=np.float32)
        path.requested_end = np.asarray(end_position, dtype=np.float32)
        found = bool(env.sim.pathfinder.find_path(path))
        points = (
            np.asarray(path.points, dtype=np.float32).reshape(-1, 3) if found else np.empty((0, 3), dtype=np.float32)
        )
        return found, points

    def leader_route_direction(leader_position):
        action = env.task.actions["agent_0_humanoid_navigate_action"]
        pending_goals = []
        if action.coord_nav is not None:
            pending_goals.append(np.asarray(action.coord_nav, dtype=np.float32))
        pending_goals.extend(np.asarray(goal, dtype=np.float32) for goal in action.goals[action.current_goal_idx :])

        cursor = np.asarray(leader_position, dtype=np.float32)
        for goal in pending_goals:
            found, segment = shortest_path_points(cursor, goal)
            if not found:
                continue
            for point in segment[1:]:
                direction = np.asarray(point - leader_position, dtype=np.float32)
                direction[1] = 0.0
                norm = float(np.linalg.norm(direction))
                if norm > 1e-6:
                    return direction / norm
            cursor = goal
        return np.zeros((3,), dtype=np.float32)

    def leader_planned_step_distance():
        action = env.task.actions["agent_0_humanoid_navigate_action"]
        controller = action.humanoid_controller
        frames_per_step = float(controller.walk_motion.fps) / float(controller.motion_fps)
        distance = frames_per_step * float(controller.dist_per_step_size)
        return distance if math.isfinite(distance) and distance > 0.0 else 0.0

    def path_arc_lengths(points):
        if len(points) == 0:
            return np.empty((0,), dtype=np.float32)
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return np.concatenate([np.zeros((1,), dtype=np.float32), np.cumsum(segment_lengths)])

    def recovery_path_candidates(robot_position, predicted_leader):
        candidates = []
        target_positions = []
        radial_target = _radial_recovery_target(robot_position, predicted_leader)
        if radial_target is not None:
            target_positions.append(np.asarray(radial_target, dtype=np.float32))
        for angle in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            offset = np.asarray(
                [
                    _DAGGER_TRACKING_TARGET_DISTANCE_M * math.cos(float(angle)),
                    0.0,
                    _DAGGER_TRACKING_TARGET_DISTANCE_M * math.sin(float(angle)),
                ],
                dtype=np.float32,
            )
            target_positions.append(predicted_leader + offset)

        for target_position in target_positions:
            snapped = np.asarray(
                env.sim.pathfinder.snap_point(target_position),
                dtype=np.float32,
            )
            if not np.all(np.isfinite(snapped)):
                continue
            relative = snapped - predicted_leader
            relative[1] = 0.0
            distance = float(np.linalg.norm(relative))
            if not _safe_recovery_candidate_valid(distance):
                continue
            found, points = shortest_path_points(robot_position, snapped)
            if not found:
                continue
            arc = path_arc_lengths(points)
            length = float(arc[-1])
            candidates.append((length, points))
        candidates.sort(key=lambda item: item[0])
        return [points for _, points in candidates]

    def oracle_plan():
        if teacher_action_config is None:
            return None
        leader_position = np.asarray(
            env.sim.get_agent_data(0).articulated_agent.base_pos,
            dtype=np.float32,
        )
        robot_position = np.asarray(
            env.sim.get_agent_data(1).articulated_agent.base_pos,
            dtype=np.float32,
        )
        leader_step_distance = leader_planned_step_distance()
        previous_leader_position = state["leader_position"]
        leader_displacement = (
            leader_position - previous_leader_position
            if previous_leader_position is not None
            else np.zeros((3,), dtype=np.float32)
        )
        leader_displacement[1] = 0.0
        displacement_norm = float(np.linalg.norm(leader_displacement))
        if displacement_norm > 1e-4:
            leader_direction = leader_displacement / displacement_norm
            motion_source = "actual_displacement"
        else:
            leader_direction = leader_route_direction(leader_position)
            motion_source = "route_initialization"
        predicted_leader_position = leader_position + leader_direction * leader_step_distance
        candidates = recovery_path_candidates(robot_position, predicted_leader_position)
        state["leader_position"] = leader_position.copy()
        return {
            "recovery_path_candidates": candidates,
            "leader_position": leader_position,
            "predicted_leader_position": predicted_leader_position,
            "leader_motion_source": motion_source,
            "leader_planned_step_distance_m": leader_step_distance,
        }

    def replay_teacher_fields(*, terminal):
        if replay_session is None:
            return {}
        if terminal:
            return {
                "dagger_teacher_rollout": None,
                "dagger_teacher_failure": None,
            }
        try:
            payload = replay_session.rollout(env, source_step=int(state["step"]))
        except replay_teacher_error as exc:
            return {
                "dagger_teacher_rollout": None,
                "dagger_teacher_failure": "%s: %s"
                % (type(exc).__name__, str(exc)),
            }
        fields = {
            "dagger_teacher_rollout": payload,
            "dagger_teacher_failure": None,
        }
        if args.backward_recovery:
            fields["backward_recovery_pending"] = replay_session.backward_recovery_pending
        return fields

    try:
        while True:
            command = read_framed_pickle(sys.stdin.buffer)
            kind = command.get("command")
            if kind == "close":
                write_framed_pickle(_PROTOCOL_OUT, {"ok": True})
                break
            if kind == "random_state":
                write_framed_pickle(_PROTOCOL_OUT, {"ok": True, "random_state": _capture_random_state()})
                continue
            if kind in ("backward_recovery_probe", "backward_recovery_evaluate"):
                if not args.backward_recovery or env is None or state["done"] or command["source_step"] != state["step"]:
                    raise ValueError("Stale or unavailable EVTBench backward recovery request")
                identity = (command["episode_id"], command["source_step"])
                if kind == "backward_recovery_probe":
                    candidates = replay_session.probe_backward_recovery(env, *identity, command["velocity"])
                    write_framed_pickle(_PROTOCOL_OUT, {"ok": True, "candidates": candidates})
                else:
                    payload = replay_session.evaluate_backward_recovery(env, *identity, command["velocities"])
                    write_framed_pickle(_PROTOCOL_OUT, {"ok": True, "payload": payload})
                continue
            if kind == "reset":
                scheduled = "seed" in command
                episode_position = _reset_episode_position(command, episodes, positions_by_index)
                expected = episodes[episode_position]
                asset_identity = _episode_asset_identity(episode_objects[episode_position])
                if env is not None and bound_asset_identity != asset_identity:
                    raise ValueError("EVTBench scene/avatar change requires a new native worker")
                if "random_state" in command and (scheduled or env is not None):
                    raise ValueError("EVTBench RNG continuation requires a fresh unscheduled worker")
                if env is None:
                    if scheduled:
                        random.seed(int(command["seed"]))
                        np.random.seed(int(command["seed"]))
                        with read_write(config):
                            config.habitat.simulator.seed = int(command["seed"])
                    dataset.episodes = [episode_objects[episode_position]]
                    env = habitat.TrackEnv(config=config, dataset=dataset)
                    bound_asset_identity = asset_identity
                    if "random_state" in command:
                        # Discard draws from rebuilding objects; continue the collection stream.
                        _restore_random_state(command["random_state"])
                env.current_episode = episode_objects[episode_position]
                if scheduled:
                    random.seed(int(command["seed"]))
                    np.random.seed(int(command["seed"]))
                    env.seed(int(command["seed"]))
                observation = env.reset()
                configure_camera_mount()
                state["observation"] = observation
                if str(env.current_episode.episode_id) != expected["official_episode_id"]:
                    raise RuntimeError(
                        "EVTBench episode order mismatch: expected %s, got %s"
                        % (expected["official_episode_id"], env.current_episode.episode_id)
                    )
                env.sim.set_light_setup(
                    [
                        LightInfo(
                            vector=[10.0, -2.0, 0.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global
                        ),
                        LightInfo(
                            vector=[-10.0, -2.0, 0.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global
                        ),
                        LightInfo(
                            vector=[0.0, -2.0, 10.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global
                        ),
                        LightInfo(
                            vector=[0.0, -2.0, -10.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global
                        ),
                    ]
                )
                state.update(
                    {
                        "step": 0,
                        "followed_step": 0,
                        "too_far_count": 0,
                        "status": "Normal",
                        "done": False,
                        "leader_position": None,
                    }
                )
                state["metrics"] = result_metrics()
                current_rgb_views = rgb_views()
                if replay_session is not None:
                    replay_session.reset_episode(env)
                    _validate_loaded_episode_assets(replay_session.shadow_env, asset_identity, detector=False)
                _validate_loaded_episode_assets(env, asset_identity, detector=True)
                replay_fields = replay_teacher_fields(terminal=False)
                write_framed_pickle(
                    _PROTOCOL_OUT,
                    {
                        "ok": True,
                        "rgb_views": current_rgb_views,
                        "pose_world": pose_world(),
                        "step": 0,
                        "metrics": state["metrics"],
                        "oracle_plan": oracle_plan(),
                        **replay_fields,
                    }
                )
                continue
            if kind == "step":
                velocity = np.asarray(command["velocity"], dtype=np.float32)
                if velocity.shape != (3,):
                    raise ValueError("EVTBench velocity must have shape [3], got %r" % (velocity.shape,))
                action = {
                    "action": (
                        "agent_0_humanoid_navigate_action",
                        "agent_1_base_velocity",
                        "agent_2_oracle_nav_randcoord_action_obstacle",
                        "agent_3_oracle_nav_randcoord_action_obstacle",
                        "agent_4_oracle_nav_randcoord_action_obstacle",
                        "agent_5_oracle_nav_randcoord_action_obstacle",
                    ),
                    "action_args": {"agent_1_base_vel": velocity},
                }
                observation = env.step(action)
                state["observation"] = observation
                state["step"] += 1
                info = env.get_metrics()
                if info["human_following"] == 1.0:
                    state["followed_step"] += 1
                    state["too_far_count"] = 0
                robot = env.sim.agents_mgr[1].articulated_agent
                human = env.sim.agents_mgr[0].articulated_agent
                if np.linalg.norm(robot.base_pos - human.base_pos) > 4.0:
                    state["too_far_count"] += 1
                    if state["too_far_count"] > 20:
                        state["status"] = "Lost"
                        state["done"] = True
                if info["human_collision"] == 1.0:
                    state["status"] = "Collision"
                    state["done"] = True
                if env.episode_over:
                    state["done"] = True
                state["metrics"] = result_metrics()
                current_rgb_views = rgb_views()
                replay_fields = replay_teacher_fields(terminal=bool(state["done"]))
                write_framed_pickle(
                    _PROTOCOL_OUT,
                    {
                        "ok": True,
                        "rgb_views": current_rgb_views,
                        "pose_world": pose_world(),
                        "step": int(state["step"]),
                        "done": bool(state["done"]),
                        "metrics": state["metrics"],
                        "oracle_plan": oracle_plan(),
                        **replay_fields,
                    }
                )
                continue
            raise ValueError("Unknown EVTBench worker command: %r" % kind)
    finally:
        try:
            if replay_session is not None:
                replay_session.close()
        finally:
            if env is not None:
                env.close()


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--episode-indices-file")
    parser.add_argument("--camera-views", default=",".join(_CAMERA_VIEWS))
    parser.add_argument("--camera-mount-height", type=float)
    parser.add_argument("--camera-hfov", type=int)
    parser.add_argument("--replay-teacher-config")
    parser.add_argument("--replay-teacher-config-sha256")
    parser.add_argument("--backward-recovery", action="store_true")
    args = parser.parse_args()
    if args.backward_recovery and not args.replay_teacher_config:
        parser.error("--backward-recovery requires --replay-teacher-config")
    views = tuple(item.strip().lower() for item in args.camera_views.split(",") if item.strip())
    if views != _CAMERA_VIEWS:
        parser.error("--camera-views must be front,left,right,rear")
    if args.camera_mount_height is not None and (
        not math.isfinite(args.camera_mount_height) or args.camera_mount_height <= 0.0
    ):
        parser.error("--camera-mount-height must be finite and positive")
    if args.camera_hfov is not None and not 1 <= args.camera_hfov < 180:
        parser.error("--camera-hfov must be in [1, 180)")
    return args


def main():
    _initialize_protocol()
    try:
        _serve(_parse_args())
    except EOFError:
        return 0
    except Exception as exc:
        try:
            write_framed_pickle(_PROTOCOL_OUT, {"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
        except Exception:
            traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
