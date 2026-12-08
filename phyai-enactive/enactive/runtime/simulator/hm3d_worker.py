#!/usr/bin/env python3
"""Native Habitat 2023 worker. No Enactive/model imports and no asset writes."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import traceback

import numpy as np


def validate_native_velocity_api(action_type):
    """Reject generic Habitat before constructing a challenge-only environment."""
    if not callable(getattr(action_type, "_preprocess_action", None)):
        raise RuntimeError(
            "HM3D-v2 requires the Habitat Challenge 2023 native environment; "
            "generic Habitat 0.2.4 lacks its velocity/pitch/STOP interface. "
            "Set --hm3d-python (or --env-python) to the dedicated native interpreter."
        )


def load_collection_shards(subset_root: Path, selection_identity: str) -> dict[str, dict]:
    """Validate manifest identity and return lazy-verification shard metadata."""
    subset_root = Path(subset_root).resolve()
    manifest = json.loads((subset_root / "manifest.json").read_text())
    if (
        manifest.get("schema") != "hm3d_v2_train_subset_v1"
        or str(manifest.get("selection_identity", "")) != str(selection_identity)
    ):
        raise ValueError("HM3D collection manifest identity mismatch")
    result = {}
    for shard in manifest.get("shards", []):
        scene = str(shard.get("scene", "")) if isinstance(shard, dict) else ""
        relative = str(shard.get("file", "")) if isinstance(shard, dict) else ""
        expected = str(shard.get("sha256", "")) if isinstance(shard, dict) else ""
        path = (subset_root / relative).resolve()
        try:
            path.relative_to(subset_root)
        except ValueError as exc:
            raise ValueError("HM3D collection shard escapes its subset root") from exc
        if not scene or scene in result or not relative or len(expected) != 64:
            raise ValueError("HM3D collection manifest contains invalid shard metadata")
        result[scene] = {"path": path, "sha256": expected}
    if not result:
        raise ValueError("HM3D collection manifest has no shards")
    return result


def verify_collection_shard(shards: dict[str, dict], scene: str) -> Path:
    from enactive.core.common.artifacts import file_sha256

    metadata = shards.get(str(scene))
    if metadata is None:
        raise ValueError(f"HM3D collection manifest has no shard for scene {scene!r}")
    path = Path(metadata["path"])
    if not path.is_file() or file_sha256(path) != metadata["sha256"]:
        raise ValueError(f"HM3D collection shard SHA256 mismatch for scene {scene!r}")
    return path


def habitat_pose_to_se2(position, rotation_xyzw):
    """Habitat (-Z forward, -X left) to right-handed planar SE(2)."""
    x, y, _z, w = rotation_xyzw
    fx = -2.0 * (x * _z + w * y)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return np.asarray([-position[2], -position[0], math.atan2(-fx, -fz)], dtype=np.float64)


def encode_velocity(value, limits):
    low, high = (float(v) for v in limits)
    return np.asarray([2.0 * (np.clip(value, low, high) - low) / (high - low) - 1.0], dtype=np.float32)


def wrap_angle(radians):
    """Wrap a planar yaw into (-pi, pi]."""

    return (float(radians) + math.pi) % (2.0 * math.pi) - math.pi


def se2_compose(base, local):
    """Compose planar SE(2) poses: base * local."""

    cosine, sine = math.cos(float(base[2])), math.sin(float(base[2]))
    return np.asarray(
        [
            float(base[0]) + cosine * float(local[0]) - sine * float(local[1]),
            float(base[1]) + sine * float(local[0]) + cosine * float(local[1]),
            wrap_angle(float(base[2]) + float(local[2])),
        ],
        dtype=np.float64,
    )


def se2_inverse(pose):
    """Invert a planar SE(2) pose."""

    cosine, sine = math.cos(float(pose[2])), math.sin(float(pose[2]))
    return np.asarray(
        [
            -cosine * float(pose[0]) - sine * float(pose[1]),
            sine * float(pose[0]) - cosine * float(pose[1]),
            wrap_angle(-float(pose[2])),
        ],
        dtype=np.float64,
    )


def path_arc_lengths(path):
    """Arc length from the current pose through each cumulative path row."""

    rows = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    lengths = np.zeros(rows.shape[0], dtype=np.float64)
    total = 0.0
    previous = np.zeros(2, dtype=np.float64)
    for index, row in enumerate(rows):
        total += float(np.linalg.norm(row[:2] - previous))
        lengths[index] = total
        previous = row[:2]
    return lengths


# Match the server-side near-origin turn gate and the existing Habitat client:
# smaller residuals are STOP, larger H8 turns remain executable.
TERMINAL_YAW_TOLERANCE = math.radians(7.5)

# The Habitat conversion decides whether to preserve terminal yaw from the
# prefix's start-to-end XY displacement, not from its travelled arc length.
TERMINAL_YAW_ALIGNMENT_MAX_XY_M = 0.25


def path_tick_budget(path, *, v_max, w_max, time_step, maximum=300):
    """Native ticks one spatial prefix may need, derived from its own geometry."""

    rows = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    if rows.shape[0] == 0:
        return 1
    arc = float(path_arc_lengths(rows)[-1])
    turn = abs(math.atan2(float(rows[0][1]), float(rows[0][0]))) if np.hypot(rows[0][0], rows[0][1]) else 0.0
    previous = 0.0
    for row in rows:
        turn += abs(wrap_angle(float(row[2]) - previous))
        previous = float(row[2])
    budget = math.ceil(arc / (float(v_max) * float(time_step)))
    budget += math.ceil(turn / (float(w_max) * float(time_step))) + 4
    return int(min(max(budget, 10), int(maximum)))


def path_projection_arc(path, pose):
    """Arc length of the point on `path` closest to `pose`, both SE(2) in one frame."""

    rows = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(pose, dtype=np.float64).reshape(3)[:2]
    total = 0.0
    best_distance = math.inf
    best_arc = 0.0
    previous = np.zeros(2, dtype=np.float64)
    for row in rows:
        segment = row[:2] - previous
        length = float(np.linalg.norm(segment))
        if length > 1e-9:
            offset = target - previous
            fraction = float(np.clip((offset @ segment) / (length * length), 0.0, 1.0))
            closest = previous + fraction * segment
        else:
            fraction = 0.0
            closest = previous
        distance = float(np.linalg.norm(target - closest))
        if distance < best_distance:
            best_distance = distance
            best_arc = total + fraction * length
        total += length
        previous = row[:2]
    return best_arc


def path_point_at_arc(path, arc_m):
    """Interpolate `(x, y, yaw, arc_m)` at one arc length along the path."""

    rows = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    target = max(float(arc_m), 0.0)
    previous = np.zeros(3, dtype=np.float64)
    travelled = 0.0
    last = None
    for row in rows:
        segment = float(np.linalg.norm(row[:2] - previous[:2]))
        angle = wrap_angle(float(row[2]) - float(previous[2]))
        if target <= travelled + segment:
            fraction = 0.0 if segment <= 1e-12 else (target - travelled) / segment
            fraction = float(np.clip(fraction, 0.0, 1.0))
            return (
                float(previous[0] + fraction * (row[0] - previous[0])),
                float(previous[1] + fraction * (row[1] - previous[1])),
                float(previous[2] + fraction * angle),
                travelled + fraction * segment,
            )
        travelled += segment
        previous = row
        last = row
    if last is None:
        return None
    return float(last[0]), float(last[1]), float(last[2]), travelled


def plan_path_tick(path, pose, *, v_max, w_max, time_step, lookahead=None,
                   drive_alignment=math.radians(15.0)):
    """Select one reachable velocity tick that follows a spatial path.

    ``path`` rows and ``pose`` are both in the frame of the decision-start pose:
    rows are the cumulative poses of one policy prefix, and the pose is where
    the robot is now. The rows carry no time step, so this retimes them onto
    the native tick the official normalized velocity action can realize: a
    forward speed within ``v_max`` and a yaw rate within ``w_max`` held for
    ``time_step``. The tick aims at a carrot one lookahead farther along the
    path and aligns with the path tangent there, rotating in place while the
    heading error exceeds ``drive_alignment``. Returned ``(v, w, target_arc_m)`` is
    always realizable, so a differential drive never has to slide sideways.
    """

    rows = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    if rows.shape[0] == 0:
        raise ValueError("HM3D tick planning requires a non-empty spatial path")
    step_forward = float(v_max) * float(time_step)
    total = float(path_arc_lengths(rows)[-1])
    current = np.asarray(pose, dtype=np.float64).reshape(3)
    if total <= 1e-9:
        # A pure rotation has no arc to interpolate. Use its terminal yaw on
        # the first tick, rather than spending a one-action window on v=w=0.
        error = wrap_angle(float(rows[-1][2]) - float(current[2]))
        return 0.0, float(np.clip(error / time_step, -w_max, w_max)), 0.0
    progress = path_projection_arc(rows, current)
    reach = step_forward if lookahead is None else float(lookahead)
    reach = max(reach, total / rows.shape[0])
    target = path_point_at_arc(rows, min(progress + reach, total))
    if target is None:
        return 0.0, 0.0, progress
    target_x, target_y, target_yaw, target_arc = target
    cosine, sine = math.cos(float(current[2])), math.sin(float(current[2]))
    offset_x, offset_y = target_x - float(current[0]), target_y - float(current[1])
    x = cosine * offset_x + sine * offset_y
    y = -sine * offset_x + cosine * offset_y
    heading_error = wrap_angle(target_yaw - float(current[2]))
    yaw_rate = float(np.clip(heading_error / float(time_step), -float(w_max), float(w_max)))
    distance = math.hypot(x, y)
    if distance <= 1e-9 and abs(heading_error) <= 1e-9:
        return 0.0, 0.0, target_arc
    if abs(heading_error) <= float(drive_alignment) and x > 0.0:
        return min(float(v_max), distance / float(time_step)), yaw_rate, target_arc
    if abs(yaw_rate) <= 1e-12:
        # Facing the tangent but not able to advance: turn toward the carrot.
        bearing = math.atan2(y, x)
        if abs(bearing) > 1e-12:
            yaw_rate = float(w_max) if bearing > 0.0 else -float(w_max)
    return 0.0, yaw_rate, target_arc


class FixedCameraPitch:
    """Mixin for VelocityAction: preserve fixed per-sensor local rotations."""

    def _apply_camera_pitch_velocity_action(self, camera_pitch_angular_velocity, time_step=None):
        if np.any(np.abs(camera_pitch_angular_velocity) > 1e-7):
            raise ValueError("HM3D fixed-camera action requires physical zero camera pitch velocity")
        return self._sim.get_agent_state()


def velocity_translation_filter(sim):
    """Translation filter for one velocity tick, honouring ``allow_sliding``.

    habitat-lab's nav ``VelocityAction`` hard-codes
    ``pathfinder.try_step_no_sliding``, so a velocity command that grazes an
    obstacle loses its whole translation while its rotation still applies.
    ``habitat_sim_v0.allow_sliding`` selects the sliding filter instead; the
    discrete actions the challenge baseline and public ObjectNav agents use go
    through that same filter.
    """

    if bool(sim.config.sim_cfg.allow_sliding):
        return sim.step_filter
    return sim.pathfinder.try_step_no_sliding


class SlidingVelocityAction:
    """Mixin: a nav ``VelocityAction`` that honours ``habitat_sim_v0.allow_sliding``.

    With the flag disabled this defers to the upstream implementation, so the
    default path stays byte-identical. With it enabled the tick is integrated
    here and translated through the sliding filter, mirroring
    ``habitat_sim.Simulator.step_filter``.
    """

    def _apply_velocity_action(self, linear_velocity, angular_velocity, time_step=None):
        if not bool(self._sim.config.sim_cfg.allow_sliding):
            return super()._apply_velocity_action(linear_velocity, angular_velocity, time_step=time_step)
        import magnum as mn
        from habitat_sim import RigidState

        if time_step is None:
            time_step = self._time_step
        self.vel_control.linear_velocity = mn.Vector3([0.0, 0.0, -linear_velocity])
        self.vel_control.angular_velocity = mn.Vector3([0.0, angular_velocity, 0.0])
        agent_state = self._sim.get_agent_state()
        quaternion = agent_state.rotation
        current_rigid_state = RigidState(
            mn.Quaternion(quaternion.imag, quaternion.real), agent_state.position
        )
        goal_rigid_state = self.vel_control.integrate_transform(time_step, current_rigid_state)
        final_position = velocity_translation_filter(self._sim)(
            agent_state.position, goal_rigid_state.translation
        )
        final_rotation = [
            *goal_rigid_state.rotation.vector,
            goal_rigid_state.rotation.scalar,
        ]
        moved_before_filter = (goal_rigid_state.translation - agent_state.position).dot()
        moved_after_filter = (final_position - agent_state.position).dot()
        self._sim._prev_sim_obs["collided"] = (moved_after_filter + 1e-5) < moved_before_filter
        self._sim.set_agent_state(final_position, final_rotation, reset_sensors=False)
        # The upstream action hands the goal rigid state back to the caller: the
        # observation step reads ``rotation.vector``/``.scalar``, which only the
        # magnum quaternion provides.
        final_agent_state = self._sim.get_agent_state()
        final_agent_state.position = final_position
        final_agent_state.rotation = goal_rigid_state.rotation
        return final_agent_state


def scene_path(path, root):
    """Map only official HM3D prefixes; never search for alternative assets."""
    value = Path(path).as_posix()
    for prefix in (str(root) + "/", "habitat-challenge-data/data/scene_datasets/", "data/scene_datasets/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    if value.startswith("hm3d_v0.2/"):
        value = "hm3d/" + value[len("hm3d_v0.2/"):]
    if value.startswith("hm3d/minival/"):
        value = "hm3d/val/" + value[len("hm3d/minival/"):]
    if not value.startswith("hm3d/"):
        raise ValueError(f"Unsupported HM3D scene prefix: {path}")
    return str(root / value)


class NativeRuntime:
    def __init__(self, options):
        import attr
        import habitat
        from habitat.config import read_write
        from habitat.config.default_structured_configs import (
            HabitatSimDepthSensorConfig, HabitatSimRGBSensorConfig,
        )
        from habitat.core.registry import registry
        from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimRGBSensor
        from habitat.tasks.nav.nav import VelocityAction
        from omegaconf import OmegaConf

        from enactive.runtime.simulator.objectnav_camera import load_objectnav_camera_profile

        validate_native_velocity_api(VelocityAction)

        class HM3DFixedCameraVelocityAction(FixedCameraPitch, SlidingVelocityAction, VelocityAction):
            pass

        registry.register_task_action(HM3DFixedCameraVelocityAction)

        class HM3DNamedRGBSensor(HabitatSimRGBSensor):
            _config_ignore_keys = HabitatSimRGBSensor._config_ignore_keys | {"uuid"}

        @attr.s(auto_attribs=True, slots=True)
        class HM3DNamedRGBSensorConfig(HabitatSimRGBSensorConfig):
            type: str = "HM3DNamedRGBSensor"
            uuid: str = "front_rgb"

        registry.register_sensor(HM3DNamedRGBSensor)
        self.options = options
        self.root = Path(options["root"])
        self.collection = bool(options.get("collection", False))
        self.teacher_length_m = float(options.get("teacher_target_path_length_m", 1.5))
        self.shadow_teacher = None
        self.shadow_prefix = None
        self.teacher_best_distance = None
        self.teacher_no_progress_s = 0.0
        self.subset_root = Path(options["subset_root"]).resolve() if self.collection else None
        self.selection_identity = str(options.get("selection_identity", ""))
        root = self.root
        config_path = Path(options["config"])
        # The upstream challenge plugin hard-codes /configs for Docker. Hydra's
        # existing searchpath override supplies the local checkout instead.
        config_root = config_path.parents[3]
        cfg = habitat.get_config(str(config_path), overrides=[f"hydra.searchpath=[file://{config_root}]"])
        self.rgb_view_names = tuple(options["rgb_view_names"])
        profile = load_objectnav_camera_profile(options["profile"], requested_views=self.rgb_view_names)
        self.camera_height = profile.camera_height
        with read_write(cfg):
            cfg.habitat.seed = options["seed"]
            cfg.habitat.dataset.split = options["split"]
            cfg.habitat.dataset.data_path = str(root / "{split}/{split}.json.gz")
            cfg.habitat.dataset.scenes_dir = str(root)
            cfg.habitat.environment.iterator_options.shuffle = False
            cfg.habitat.environment.iterator_options.cycle = False
            cfg.habitat.environment.max_episode_seconds = 0
            cfg.habitat.environment.max_episode_steps = options["max_episode_steps"] if options["max_episode_steps"] is not None else 500
            if cfg.habitat.environment.max_episode_steps <= 0:
                raise ValueError("HM3D requires a positive native environment step budget")
            agent = cfg.habitat.simulator.agents.main_agent
            sensors = {}
            for name in self.rgb_view_names:
                sensors[f"{name}_rgb"] = HM3DNamedRGBSensorConfig(
                    uuid=f"{name}_rgb", width=profile.width, height=profile.height, hfov=profile.hfov,
                    position=[0, profile.camera_height, 0], orientation=list(profile.views[name]),
                )
            sensors["front_depth"] = HabitatSimDepthSensorConfig(
                width=profile.width, height=profile.height, hfov=profile.hfov,
                position=[0, profile.camera_height, 0], orientation=list(profile.views["front"]),
                min_depth=profile.min_depth, max_depth=profile.max_depth, normalize_depth=False,
            )
            agent.sim_sensors = sensors
            cfg.habitat.task.actions.velocity_control.type = "HM3DFixedCameraVelocityAction"
            cfg.habitat.task.actions.velocity_control.lin_vel_range = [0.0, 0.25]
            cfg.habitat.task.actions.velocity_control.ang_vel_range = [-math.pi / 6, math.pi / 6]
            cfg.habitat.task.actions.velocity_control.time_step = 1.0
        self.habitat = habitat
        self.cfg = cfg
        self.velocity = cfg.habitat.task.actions.velocity_control
        if not self.velocity.enable_scale_convert:
            raise ValueError("HM3D worker expects the official normalized velocity action interface")
        if (float(self.velocity.lin_vel_range[1]) <= 0.0 or float(self.velocity.time_step) <= 0.0
                or not any(abs(float(value)) > 0.0 for value in self.velocity.ang_vel_range)):
            raise ValueError("HM3D velocity action requires positive speed, yaw-rate and time-step limits")
        self.dataset = None
        self.env = None
        self.catalog = []
        self.by_index = {}
        self.loaded_scene = None
        self.teacher_state = None
        self.native_step = 0
        self.observations = None
        self.reason = ""
        self.effective_config = OmegaConf.to_container(cfg, resolve=True)
        if self.collection:
            if not self.subset_root or not (self.subset_root / "train.json.gz").is_file():
                raise ValueError("HM3D collection requires a subset root containing train.json.gz")
            self.collection_shards = load_collection_shards(
                self.subset_root, self.selection_identity
            )
            return

        self.dataset = habitat.make_dataset(cfg.habitat.dataset.type, config=cfg.habitat.dataset)
        indices = options["indices"]
        if indices is None:
            indices = list(range(min(options["num_episodes"], len(self.dataset.episodes))))
        else:
            if not isinstance(indices, list) or any(type(i) is not int for i in indices):
                raise ValueError("HM3D episode indices must be a JSON list of integers")
            if len(indices) != len(set(indices)) or any(i < 0 or i >= len(self.dataset.episodes) for i in indices):
                raise ValueError("HM3D episode indices must be distinct and inside the native dataset")
            indices = indices[:options["num_episodes"]]
        if not indices:
            raise ValueError("HM3D selection contains no episodes")
        selected = [self.dataset.episodes[i] for i in indices]
        for index, episode in zip(indices, selected):
            self.catalog.append({"dataset_index": index, "scene_id": episode.scene_id,
                                 "episode_id": str(episode.episode_id), "object_category": episode.object_category})
            episode.scene_id = scene_path(episode.scene_id, root)
            dataset_config = episode.scene_dataset_config
            if dataset_config == "default":
                dataset_config = "hm3d/hm3d_val_basis.scene_dataset_config.json"
            episode.scene_dataset_config = scene_path(dataset_config, root)
        self.by_index = dict(zip(indices, selected))
        self.dataset.episodes = selected
        self.env = habitat.Env(config=cfg, dataset=self.dataset)
        self.env.seed(options["seed"])

    def hello(self):
        from omegaconf import OmegaConf
        return {
            "episodes": self.catalog, "velocity": OmegaConf.to_container(self.velocity, resolve=True),
            "config": self.effective_config, "max_episode_steps": self.cfg.habitat.environment.max_episode_steps,
            "collection": self.collection,
            "selection_identity": self.selection_identity if self.collection else None,
            "loaded_scene": self.loaded_scene,
            "versions": {name: importlib.metadata.version(name) for name in ("habitat-lab", "home-robot", "numpy")},
        }

    def load_scene(self, scene):
        if not self.collection:
            raise ValueError("load_scene is only valid for HM3D collection")
        scene = str(scene)
        if self.loaded_scene == scene and self.env is not None:
            return {"loaded_scene": scene, "episode_count": len(self.by_index),
                    "selection_identity": self.selection_identity, "reused": True}
        if self.shadow_teacher is not None:
            self.shadow_teacher.close()
            self.shadow_teacher = None
        if self.env is not None:
            self.env.close()
        self.env = None
        self.dataset = None
        self.by_index = {}
        self.teacher_state = None
        verify_collection_shard(self.collection_shards, scene)
        cfg = copy.deepcopy(self.cfg)
        from habitat.config import read_write
        with read_write(cfg):
            cfg.habitat.dataset.split = "train"
            cfg.habitat.dataset.data_path = str(self.subset_root / "train.json.gz")
            cfg.habitat.dataset.content_scenes = [scene]
            cfg.habitat.dataset.scenes_dir = str(self.root)
        dataset = self.habitat.make_dataset(cfg.habitat.dataset.type, config=cfg.habitat.dataset)
        by_index = {}
        for episode in dataset.episodes:
            subset = (episode.info or {}).get("enactive_subset", {})
            index = subset.get("output_dataset_index")
            if type(index) is not int or index in by_index:
                raise ValueError("HM3D subset episode lacks a unique output_dataset_index")
            if subset.get("source_scene") != scene:
                raise ValueError("HM3D subset scene identity mismatch")
            if subset.get("selection_identity") != self.selection_identity:
                raise ValueError("HM3D subset selection identity mismatch")
            episode.scene_id = scene_path(episode.scene_id, self.root)
            episode.scene_dataset_config = str(
                (self.subset_root / "hm3d_train_basis.scene_dataset_config.json").resolve()
            )
            by_index[index] = episode
        if not by_index:
            raise ValueError(f"HM3D subset scene {scene!r} contains no episodes")
        self.dataset = dataset
        self.by_index = by_index
        self.env = self.habitat.Env(config=cfg, dataset=dataset)
        self.env.seed(self.options["seed"])
        self.loaded_scene = scene
        return {"loaded_scene": scene, "episode_count": len(by_index),
                "selection_identity": self.selection_identity, "reused": False}

    def pose(self):
        if self.env is None:
            raise RuntimeError("HM3D scene is not loaded")
        state = self.env.sim.get_agent_state()
        rotation = state.rotation
        return habitat_pose_to_se2(state.position, [rotation.x, rotation.y, rotation.z, rotation.w])

    @staticmethod
    def _world_xy(position):
        values = np.asarray(position, dtype=np.float64).reshape(3)
        return [-float(values[2]), -float(values[0])]

    def _initialize_teacher(self):
        if not getattr(self, "collection", False):
            self.teacher_state = None
            return
        import habitat_sim

        episode = self.env.current_episode
        candidates = []
        for goal_index, goal in enumerate(episode.goals):
            for view_index, view in enumerate(goal.view_points):
                position = np.asarray(view.agent_state.position, dtype=np.float32)
                identity = (
                    str(getattr(goal, "object_id", "")),
                    int(goal_index),
                    int(view_index),
                    *(round(float(value), 6) for value in position),
                )
                candidates.append((identity, position, goal, view))
        candidates.sort(key=lambda row: row[0])
        if not candidates:
            self.teacher_state = {"status": "unavailable", "reason": "no_official_view_points"}
            return
        state = self.env.sim.get_agent_state()
        query = habitat_sim.MultiGoalShortestPath()
        query.requested_start = np.asarray(state.position, dtype=np.float32)
        query.requested_ends = np.stack([row[1] for row in candidates], axis=0)
        if not self.env.sim.pathfinder.find_path(query) or not query.points:
            self.teacher_state = {"status": "unavailable", "reason": "reset_multigoal_unreachable"}
            return
        closest = int(query.closest_end_point_index)
        if closest < 0 or closest >= len(candidates):
            self.teacher_state = {"status": "unavailable", "reason": "invalid_closest_view_point"}
            return
        identity, target, goal, _view = candidates[closest]
        reference = [np.asarray(point, dtype=np.float64) for point in query.points]
        self.teacher_state = {
            "status": "ready",
            "target_identity": list(identity),
            "target_position": target.astype(float).tolist(),
            "goal_object_id": getattr(goal, "object_id", None),
            "reference": reference,
            "progress": 0,
        }

    def _fixed_target_distance(self):
        import habitat_sim
        query = habitat_sim.ShortestPath()
        query.requested_start = self.env.sim.get_agent_state().position
        query.requested_end = np.asarray(self.teacher_state["target_position"], dtype=np.float32)
        if not self.env.sim.pathfinder.find_path(query) or not np.isfinite(query.geodesic_distance):
            raise ValueError("fixed_target_unreachable")
        return float(query.geodesic_distance)

    def _teacher_plan(self):
        if not getattr(self, "collection", False):
            return None
        self.shadow_prefix = None
        base = {
            "schema": "hm3d_teacher_plan_v2",
            "selection_identity": self.selection_identity,
            "source_step": self.native_step,
            "episode_id": str(self.env.current_episode.info["enactive_subset"]["source_episode_id"]),
            "dataset_index": int(self.env.current_episode.info["enactive_subset"]["output_dataset_index"]),
            "scene": str(self.loaded_scene),
        }
        teacher = self.teacher_state or {"status": "unavailable", "reason": "teacher_not_initialized"}
        if teacher.get("status") != "ready":
            return {**base, **teacher}
        base.update(target_identity=teacher["target_identity"],
                    target_position=teacher["target_position"], goal_object_id=teacher["goal_object_id"],
                    current_pose=self.pose().tolist(),
                    reference_path_xy=[self._world_xy(p) for p in teacher["reference"]])
        try:
            distance = self._fixed_target_distance()
        except ValueError as exc:
            return {**base, "status": "unavailable", "reason": str(exc)}
        official_distance = float(self.env.get_metrics()["distance_to_goal"])
        if not math.isfinite(official_distance) or official_distance < 0:
            return {**base, "status": "unavailable", "reason": "invalid_official_goal_distance"}
        base["distance_to_goal_m"] = official_distance
        vmax = float(self.velocity.lin_vel_range[1])
        wmax = max(abs(float(v)) for v in self.velocity.ang_vel_range)
        # Allow one full turn plus the configured teacher path's travel time.
        window = 2 * math.pi / wmax + self.teacher_length_m / vmax
        base.update(fixed_target_distance_m=distance,
                    native_max_linear_velocity=vmax,
                    native_max_angular_velocity=wmax,
                    native_step_duration_s=float(self.velocity.time_step),
                    no_progress_budget_s=window)
        if official_distance < .1:
            return {**base, "status": "ready"}
        if self.teacher_no_progress_s >= window:
            return {**base, "status": "precision_limited", "reason": "teacher_no_fixed_target_progress",
                    "teacher_no_progress_s": self.teacher_no_progress_s,
                    "teacher_best_distance_m": self.teacher_best_distance}
        if self.shadow_teacher is None:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "enactive_hm3d_shadow", Path(__file__).with_name("hm3d_shadow.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.shadow_module = module
            action_type = type(self.env.task.actions["velocity_control"])
            self.shadow_teacher = module.HM3DShadowTeacher(
                self.env.sim, action_type, self.velocity, habitat_pose_to_se2, encode_velocity)
        before = self.shadow_module.measured_pose(self.env.sim.get_agent_state(), habitat_pose_to_se2)
        try:
            rollout = self.shadow_teacher.rollout(
                self.env.sim.get_agent_state(), teacher["target_position"], self.teacher_length_m)
        except self.shadow_module.ShadowUnavailable as exc:
            return {**base, "status": "unavailable", "reason": str(exc)}
        after = self.shadow_module.measured_pose(self.env.sim.get_agent_state(), habitat_pose_to_se2)
        self.shadow_module.assert_pose_matches(before, after)
        rollout["main_pose_unchanged"] = True
        count = min(1, len(rollout["controls"]))
        self.shadow_prefix = (rollout["controls"][:count], rollout["poses_global"][:count + 1])
        return {**base, "status": "ready", "shadow_rollout": rollout}

    def observation(self, execution=None):
        result = {
            "rgb_views": {name: np.ascontiguousarray(self.observations[f"{name}_rgb"][..., :3])
                          for name in self.rgb_view_names},
            "depth": np.ascontiguousarray(self.observations["depth"].squeeze(-1)),
            "pose": self.pose(), "camera_height": self.camera_height,
            "native_step": self.native_step, "done": self.env.episode_over,
            "metrics": _json_value(self.env.get_metrics()), "termination_reason": self.reason,
            "execution": execution or {},
        }
        teacher_plan = self._teacher_plan()
        if teacher_plan is not None:
            result["hm3d_teacher_plan"] = teacher_plan
        return result

    def reset(self, index, seed=None):
        if self.env is None:
            raise RuntimeError("HM3D reset requires a loaded scene")
        if seed is not None:
            self.env.seed(int(seed))
        if index not in self.by_index:
            raise ValueError(f"HM3D loaded scene does not contain dataset index {index}")
        self.env.current_episode = self.by_index[index]
        self.observations = self.env.reset()
        self.native_step = 0
        self.reason = ""
        self._initialize_teacher()
        self.teacher_best_distance = None
        self.teacher_no_progress_s = 0.0
        return self.observation()

    def _tick(self, v, w, stop=False):
        if stop:
            action = {"action": "velocity_stop", "action_args": {"velocity_stop": np.asarray([1.0], dtype=np.float32)}}
        else:
            action = {"action": "velocity_control", "action_args": {
                "linear_velocity": encode_velocity(v, self.velocity.lin_vel_range),
                "angular_velocity": encode_velocity(w, self.velocity.ang_vel_range),
                "camera_pitch_angular_velocity": encode_velocity(0, self.velocity.ang_vel_range_camera_pitch),
            }}
        if self.collection:
            # Keep the official goal-set query fresh: native MultiGoal caching
            # can retain a stale nearest endpoint (reproduced in OVON).
            self.env.current_episode._shortest_path_cache = None
        self.observations = self.env.step(action)
        self.native_step += 1
        if self.env.episode_over:
            budget = self.cfg.habitat.environment
            if stop:
                self.reason = "model_stop"
            elif budget.max_episode_steps and self.native_step >= budget.max_episode_steps:
                self.reason = "native_step_limit"
            else:
                self.reason = "native_task_end"

    def step(self, command):
        if self.env.episode_over:
            raise RuntimeError("HM3D cannot step a finished episode")
        before = self.pose()
        controls = []
        arc = 0.0
        consumed = 0.0
        budget = 0
        teacher_owned = self.collection and command.get("execution_owner") == "teacher"
        if self.collection and not teacher_owned:
            self.teacher_best_distance = None
            self.teacher_no_progress_s = 0.0
        if command["stop"]:
            self._tick(0.0, 0.0, stop=True)
            controls.append([0.0, 0.0, 0.0])
        elif teacher_owned:
            if self.shadow_prefix is None:
                raise RuntimeError("HM3D teacher execution without a shadow prefix")
            prefix, expected = self.shadow_prefix
            if len(prefix) != 1:
                raise RuntimeError("HM3D collection requires one shadow action per decision")
            if command["chunk_execute_horizon"] != len(prefix):
                raise RuntimeError("HM3D teacher horizon differs from shadow prefix")
            for index in range(len(prefix)):
                delta = np.asarray(expected[index + 1]) - expected[index]
                yaw = math.radians(expected[index][3])
                expected_delta = [math.cos(yaw) * delta[0] + math.sin(yaw) * delta[1],
                                  -math.sin(yaw) * delta[0] + math.cos(yaw) * delta[1],
                                  delta[2], math.degrees(wrap_angle(math.radians(delta[3])))]
                if not np.allclose(command["planned_chunk"][index], expected_delta, atol=1e-5, rtol=0):
                    raise RuntimeError("HM3D teacher command differs from shadow prefix")
            if self.teacher_best_distance is None:
                self.teacher_best_distance = self._fixed_target_distance()
                self.teacher_no_progress_s = 0.0
            for index, control in enumerate(prefix):
                self.shadow_module.assert_pose_matches(
                    expected[index], self.shadow_module.measured_pose(
                        self.env.sim.get_agent_state(), habitat_pose_to_se2))
                v, w, dt = control
                self._tick(v, w)
                controls.append(control)
                self.shadow_module.assert_pose_matches(
                    expected[index + 1], self.shadow_module.measured_pose(
                        self.env.sim.get_agent_state(), habitat_pose_to_se2))
                distance = self._fixed_target_distance()
                if self.teacher_best_distance - distance >= .01:
                    self.teacher_best_distance = distance
                    self.teacher_no_progress_s = 0.0
                else:
                    self.teacher_no_progress_s += dt
                if self.env.episode_over:
                    break
            budget = len(prefix)
            arc = consumed = float(np.linalg.norm(self.pose()[:2] - before[:2]))
        else:
            # The policy prefix is a spatial path, not a tick schedule: retime it
            # onto the native velocity action for as many ticks as its own
            # geometry needs instead of truncating it into one fixed window.
            path = np.asarray(command["path"], dtype=np.float64).reshape(-1, 3)
            if path.shape[0] == 0:
                raise ValueError("HM3D motion command requires a non-empty spatial path")
            v_max = float(self.velocity.lin_vel_range[1])
            w_max = max(abs(float(value)) for value in self.velocity.ang_vel_range)
            time_step = float(self.velocity.time_step)
            arc = float(path_arc_lengths(path)[-1])
            final_yaw = float(path[-1][2])
            endpoint_xy = float(np.linalg.norm(path[-1][:2]))
            to_start = se2_inverse(before)
            budget = path_tick_budget(path, v_max=v_max, w_max=w_max, time_step=time_step)
            if self.collection:
                budget = min(budget, 1)
            for index in range(budget):
                pose = se2_compose(to_start, self.pose())
                v, w, _target = plan_path_tick(path, pose, v_max=v_max, w_max=w_max, time_step=time_step)
                if index and v <= 0.0 and abs(w) <= 1e-9:
                    break
                self._tick(v, w)
                controls.append([v, w, time_step])
                consumed = max(consumed, path_projection_arc(path, se2_compose(to_start, self.pose())))
                if self.env.episode_over or consumed >= arc - 1e-3:
                    break
            # The XY completion check drops a zero-arc rotation after one tick.
            # Preserve terminal yaw only for the same near-origin H8 prefixes
            # that survive the server STOP gate; moving prefixes retain the
            # previously evaluated spatial retiming behavior.
            align_terminal_yaw = endpoint_xy <= TERMINAL_YAW_ALIGNMENT_MAX_XY_M
            while align_terminal_yaw and not self.env.episode_over and len(controls) < budget:
                pose = se2_compose(to_start, self.pose())
                remaining = wrap_angle(final_yaw - float(pose[2]))
                if abs(remaining) <= TERMINAL_YAW_TOLERANCE:
                    break
                w = float(np.clip(remaining / time_step, -w_max, w_max))
                self._tick(0.0, w)
                controls.append([0.0, w, time_step])
        execution = {key: copy.deepcopy(command[key]) for key in
                     ("stop", "path", "chunk_execute_horizon", "planned_chunk")}
        execution["execution_owner"] = str(command.get("execution_owner", "student"))
        execution.update(velocity_ticks=controls, native_ticks=len(controls),
                         pose_before=before.tolist(), pose_after=self.pose().tolist(),
                         path_arc_m=arc, consumed_arc_m=consumed, tick_budget=budget)
        return self.observation(execution)

    def close(self):
        if getattr(self, "shadow_teacher", None) is not None:
            self.shadow_teacher.close()
            self.shadow_teacher = None
        if self.env is not None:
            self.env.close()
            self.env = None


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    args = parser.parse_args()
    # Direct script execution must not shadow the external habitat SDK with habitat.py.
    script_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [entry for entry in sys.path if str(Path(entry or ".").resolve()) != script_dir]
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    connection = Connection(args.rpc_fd)
    runtime = None
    try:
        while True:
            try:
                command = connection.recv()
            except EOFError:
                break
            try:
                if command["command"] == "initialize":
                    runtime = NativeRuntime(command)
                    result = runtime.hello()
                elif command["command"] == "load_scene":
                    result = runtime.load_scene(command["scene"])
                elif command["command"] == "reset":
                    result = runtime.reset(command["dataset_index"], seed=command["seed"])
                elif command["command"] == "step":
                    result = runtime.step(command)
                else:
                    raise ValueError(f"Unsupported HM3D worker command: {command['command']}")
                connection.send(result)
            except Exception:
                connection.send({"error": traceback.format_exc()})
                break
    finally:
        if runtime is not None:
            runtime.close()
        connection.close()


if __name__ == "__main__":
    main()
