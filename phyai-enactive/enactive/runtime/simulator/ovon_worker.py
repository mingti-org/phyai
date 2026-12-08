#!/usr/bin/env python3
"""Native OVON worker. Loads only Habitat/OVON task code, never Enactive models."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import importlib.util
import json
import math
from multiprocessing.connection import Connection
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import traceback
import types

import numpy as np


NATIVE_ACTIONS = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
OVON_SUCCESS_DISTANCE_M = 0.25


def _named_rgb_sensor_config(base):
    """Extend the native config with its own structured-class mechanism."""
    import attr
    from dataclasses import dataclass

    class OVONNamedRGBSensorConfig(base):
        type: str = "OVONNamedRGBSensor"
        uuid: str = "front_rgb"

    if attr.has(base):
        return attr.s(auto_attribs=True, slots=True)(OVONNamedRGBSensorConfig)
    return dataclass(OVONNamedRGBSensorConfig)


def _collection_scene_config(config_path: Path, scenes_dir: Path) -> dict:
    """Bind the frozen subset's relative asset paths to this worker's scene root."""
    config = json.loads(config_path.read_text())
    scenes_dir = scenes_dir.resolve()
    for section in ("stages", "scene_instances"):
        paths = config[section]["paths"]
        for extension, patterns in paths.items():
            resolved = []
            for pattern in patterns:
                relative = Path(pattern)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        "OVON collection scene config requires paths relative to "
                        f"--ovon-scenes-dir, got {pattern!r}"
                    )
                resolved.append(str(scenes_dir / relative))
            paths[extension] = resolved
    return config


def _assert_shadow_pose_unchanged(before, after):
    from scipy.spatial.transform import Rotation

    rotations = []
    for state in (before, after):
        q = state.rotation
        rotations.append(Rotation.from_quat([q.x, q.y, q.z, q.w]))
    # Match Habitat's normalized relative-rotation comparison, including q/-q.
    angle_deg = math.degrees((rotations[0].inv() * rotations[1]).magnitude())
    if (not np.allclose(after.position, before.position, atol=1e-7, rtol=0)
            or not math.isfinite(angle_deg) or angle_deg > 1e-5):
        raise RuntimeError(
            f"OVON shadow rollout changed the main agent state (rotation_error_deg={angle_deg})"
        )



def load_collection_manifest(
    subset_root: Path, selection_identity: str
) -> tuple[dict[str, dict], dict[str, dict[tuple[str, str], int]]]:
    """Validate frozen OVON metadata without loading the 20k-episode dataset."""
    subset_root = Path(subset_root).resolve()
    manifest = json.loads((subset_root / "manifest.json").read_text())
    if (
        manifest.get("schema") != "ovon_train_subset_v1"
        or str(manifest.get("selection_identity", "")) != str(selection_identity)
    ):
        raise ValueError("OVON collection manifest identity mismatch")
    shards: dict[str, dict] = {}
    for row in manifest.get("shards", []):
        scene = str(row.get("scene", "")) if isinstance(row, dict) else ""
        relative = str(row.get("file", "")) if isinstance(row, dict) else ""
        expected = str(row.get("sha256", "")) if isinstance(row, dict) else ""
        path = (subset_root / relative).resolve()
        try:
            path.relative_to(subset_root)
        except ValueError as exc:
            raise ValueError("OVON collection shard escapes its subset root") from exc
        if not scene or scene in shards or not relative or len(expected) != 64:
            raise ValueError("OVON collection manifest contains invalid shard metadata")
        shards[scene] = {"path": path, "sha256": expected}
    indices: dict[str, dict[tuple[str, str], int]] = {scene: {} for scene in shards}
    output_indices: set[int] = set()
    for row in manifest.get("episodes", []):
        if not isinstance(row, dict):
            raise ValueError("OVON collection manifest contains an invalid episode row")
        scene = str(row.get("source_scene", ""))
        key = (scene, str(row.get("source_episode_id", "")))
        index = row.get("output_dataset_index")
        if (
            scene not in indices
            or not key[1]
            or type(index) is not int
            or key in indices[scene]
            or index in output_indices
        ):
            raise ValueError("OVON collection manifest episode identity is invalid")
        indices[scene][key] = index
        output_indices.add(index)
    target = int(manifest.get("target", -1))
    if (
        not shards
        or sum(map(len, indices.values())) != target
        or output_indices != set(range(target))
    ):
        raise ValueError("OVON collection manifest is incomplete")
    return shards, indices


def verify_collection_shard(shards: dict[str, dict], scene: str) -> Path:
    from enactive.core.common.artifacts import file_sha256

    metadata = shards.get(str(scene))
    if metadata is None:
        raise ValueError(f"OVON collection manifest has no shard for scene {scene!r}")
    path = Path(metadata["path"])
    if not path.is_file() or file_sha256(path) != metadata["sha256"]:
        raise ValueError(f"OVON collection shard SHA256 mismatch for scene {scene!r}")
    return path


def habitat_pose_to_se2(position, rotation_xyzw):
    """Habitat (-Z forward, -X left) to Enactive forward/left/yaw SE(2)."""
    x, y, z, w = rotation_xyzw
    fx = -2.0 * (x * z + w * y)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return np.asarray([-position[2], -position[0], math.atan2(-fx, -fz)], dtype=np.float64)


def _package(name: str, path: Path) -> None:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load OVON module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def register_official_ovon(ovon_root: Path) -> None:
    """Register only the official dataset and navigation measurements.

    Importing upstream ``ovon`` executes training/model imports that are not part
    of evaluation. Loading these two source modules directly keeps the native
    environment minimal while executing the pinned official implementations.
    """

    source = ovon_root / "ovon"
    _package("ovon", source)
    _package("ovon.dataset", source / "dataset")
    _load_module("ovon.dataset.ovon_dataset", source / "dataset" / "ovon_dataset.py")

    # nav.py imports helpers used only by optional failure-analysis measures.
    # Supply their official public names without importing training dependencies;
    # OVONDistanceToGoal itself depends only on Habitat and numpy.
    semantic = types.ModuleType("ovon.dataset.semantic_utils")
    semantic.ObjectCategoryMapping = type("ObjectCategoryMapping", (), {})
    sys.modules[semantic.__name__] = semantic
    _package("ovon.utils", source / "utils")
    helpers = types.ModuleType("ovon.utils.utils")
    helpers.load_json = lambda path: json.loads(Path(path).read_text())
    helpers.load_pickle = lambda path: pickle.loads(Path(path).read_bytes())
    sys.modules[helpers.__name__] = helpers
    _package("ovon.measurements", source / "measurements")
    _load_module("ovon.measurements.nav", source / "measurements" / "nav.py")


def _logical_scene_id(scene_id: str, scenes_dir: Path) -> str:
    path = Path(scene_id)
    try:
        return path.resolve().relative_to(scenes_dir.resolve()).as_posix()
    except ValueError:
        value = path.as_posix()
        marker = "hm3d/"
        index = value.find(marker)
        if index < 0:
            raise ValueError(f"Unsupported OVON scene path: {scene_id}")
        return value[index:]


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def register_ovon_simulator():
    """Bind OVON's official navigation mesh settings without changing Sim-v0."""
    import habitat_sim
    from habitat.core.registry import registry
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim

    @registry.register_simulator(name="EnactiveOVONSim-v0")
    class OVONNavmeshSim(HabitatSim):
        def __init__(self, config):
            self._ovon_navmesh_key = None
            super().__init__(config)
            self._ensure_ovon_navmesh()

        def _ensure_ovon_navmesh(self):
            agent = self.habitat_config.agents.main_agent
            key = (
                self.habitat_config.scene_dataset,
                self.habitat_config.scene,
                float(agent.height),
                float(agent.radius),
            )
            if key == self._ovon_navmesh_key:
                return
            settings = habitat_sim.NavMeshSettings()
            settings.set_defaults()
            settings.agent_height = agent.height
            settings.agent_radius = agent.radius
            settings.agent_max_climb = 0.10
            settings.cell_height = 0.05
            if not self.recompute_navmesh(
                self.pathfinder, settings, include_static_objects=False
            ):
                raise RuntimeError(f"OVON navmesh rebuild failed for {key[1]}")
            self._ovon_navmesh_key = key

        def reconfigure(self, habitat_config, ep_info=None, should_close_on_new_scene=True):
            super().reconfigure(habitat_config, ep_info, should_close_on_new_scene)
            # Env.reset computes the first metrics after reconfigure returns.
            self._ensure_ovon_navmesh()

    return OVONNavmeshSim


class NativeRuntime:
    def __init__(self, options):
        import habitat
        from habitat.config import read_write
        from habitat.config.default_structured_configs import (
            HabitatSimDepthSensorConfig,
            HabitatSimRGBSensorConfig,
        )
        from habitat.core.registry import registry
        from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimRGBSensor
        from omegaconf import OmegaConf

        from enactive.runtime.simulator.objectnav_camera import load_objectnav_camera_profile

        self.options = options
        self.collection = bool(options.get("collection", False))
        self.subset_root = (
            Path(options["subset_root"]).resolve() if self.collection else None
        )
        self.selection_identity = (
            str(options.get("selection_identity", "")) if self.collection else ""
        )
        ovon_root = Path(options["ovon_root"]).resolve()
        revision = subprocess.run(
            ["git", "-C", str(ovon_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if revision != options["ovon_commit"]:
            raise ValueError(
                f"OVON source revision mismatch: expected {options['ovon_commit']}, got {revision}"
            )
        register_official_ovon(ovon_root)
        register_ovon_simulator()

        class OVONNamedRGBSensor(HabitatSimRGBSensor):
            _config_ignore_keys = HabitatSimRGBSensor._config_ignore_keys | {"uuid"}

        OVONNamedRGBSensorConfig = _named_rgb_sensor_config(HabitatSimRGBSensorConfig)

        registry.register_sensor(OVONNamedRGBSensor)

        config_path = Path(options["config"]).resolve()
        config_root = config_path.parents[1]
        cfg = habitat.get_config(
            str(config_path), overrides=[f"hydra.searchpath=[file://{config_root}]"],
        )
        self.rgb_view_names = tuple(options["rgb_view_names"])
        profile = load_objectnav_camera_profile(options["profile"], requested_views=self.rgb_view_names)
        self.camera_height = profile.camera_height
        dataset_path = Path(options["dataset_path"]).resolve()
        scenes_dir = Path(options["scenes_dir"]).resolve()
        basis_config = Path(options["scene_dataset_config"]).resolve()
        if not dataset_path.is_file() or not basis_config.is_file():
            raise FileNotFoundError(f"Missing OVON dataset/config: {dataset_path}, {basis_config}")
        self._scene_config_dir = None
        if self.collection:
            # Habitat resolves paths relative to the config file itself. Materialize
            # a worker-local config without rewriting the shared frozen subset.
            scene_config = _collection_scene_config(basis_config, scenes_dir)
            self._scene_config_dir = tempfile.TemporaryDirectory(prefix="enactive-ovon-scenes-")
            basis_config = Path(self._scene_config_dir.name) / basis_config.name
            basis_config.write_text(json.dumps(scene_config))
        content_scenes = [] if self.collection else sorted(
            path.name[: -len(".json.gz")]
            for path in (dataset_path.parent / "content").glob("*.json.gz")
            if not path.name.startswith("._")
        )
        if not self.collection and not content_scenes:
            raise ValueError(f"OVON split has no content scenes: {dataset_path.parent}")

        with read_write(cfg):
            cfg.habitat.seed = int(options["seed"])
            cfg.habitat.dataset.type = "OVON-v1"
            cfg.habitat.dataset.split = options["split"]
            cfg.habitat.dataset.data_path = str(dataset_path)
            cfg.habitat.dataset.scenes_dir = str(scenes_dir)
            cfg.habitat.dataset.content_scenes = content_scenes
            cfg.habitat.environment.iterator_options.shuffle = False
            cfg.habitat.environment.iterator_options.cycle = False
            cfg.habitat.environment.max_episode_seconds = 0
            cfg.habitat.environment.max_episode_steps = int(options["max_episode_steps"])
            cfg.habitat.simulator.type = "EnactiveOVONSim-v0"
            cfg.habitat.simulator.forward_step_size = 0.25
            cfg.habitat.simulator.turn_angle = 30
            # Honour the native task config (official default: no sliding).
            # Experiment-local configs may explicitly enable the sliding ablation.
            agent = cfg.habitat.simulator.agents.main_agent
            sensors = {}
            for name in self.rgb_view_names:
                sensors[f"{name}_rgb"] = OVONNamedRGBSensorConfig(
                    uuid=f"{name}_rgb",
                    width=profile.width,
                    height=profile.height,
                    hfov=profile.hfov,
                    position=[0, self.camera_height, 0],
                    orientation=list(profile.views[name]),
                )
            sensors["front_depth"] = HabitatSimDepthSensorConfig(
                width=profile.width,
                height=profile.height,
                hfov=profile.hfov,
                position=[0, self.camera_height, 0],
                orientation=list(profile.views["front"]),
                min_depth=profile.min_depth,
                max_depth=profile.max_depth,
                normalize_depth=False,
            )
            agent.sim_sensors = sensors
            # The category is carried by Enactive's language instruction.  The
            # stock numeric ObjectGoalSensor expects a closed category mapping,
            # which OVON deliberately does not define for its open vocabulary.
            cfg.habitat.task.lab_sensors.pop("objectgoal_sensor", None)
            cfg.habitat.task.measurements.distance_to_goal.type = "OVONDistanceToGoal"
            cfg.habitat.task.measurements.distance_to_goal.distance_to = "VIEW_POINTS"
            cfg.habitat.task.measurements.success.success_distance = OVON_SUCCESS_DISTANCE_M

        self.cfg = cfg
        self.habitat = habitat
        self.scenes_dir = scenes_dir
        self.basis_config = basis_config
        self.dataset = None
        self.env = None
        self.catalog = []
        self.by_index = {}
        self.loaded_scene = None
        self.teacher_state = None
        self.shadow_teacher = None
        self.shadow_first_step = None
        self.teacher_best_distance = None
        self.teacher_stagnation = 0
        self.teacher_actions = []
        self.native_step = 0
        self.observations = None
        self.reason = ""
        self.benchmark_error = None
        self.effective_config = OmegaConf.to_container(cfg, resolve=True)
        if self.collection:
            if not self.selection_identity or self.subset_root is None:
                raise ValueError("OVON collection requires subset_root and selection_identity")
            self.collection_shards, self.collection_indices = load_collection_manifest(
                self.subset_root, self.selection_identity
            )
            return

        self.dataset = habitat.make_dataset("OVON-v1", config=cfg.habitat.dataset)
        indices = options.get("indices")
        if indices is None:
            indices = list(range(min(int(options["num_episodes"]), len(self.dataset.episodes))))
        if (
            not isinstance(indices, list)
            or any(type(index) is not int for index in indices)
            or len(indices) != len(set(indices))
            or any(index < 0 or index >= len(self.dataset.episodes) for index in indices)
        ):
            raise ValueError("OVON episode indices must be distinct valid integers")
        indices = indices[: int(options["num_episodes"])]
        if not indices:
            raise ValueError("OVON selection contains no episodes")

        selected = [self.dataset.episodes[index] for index in indices]
        for index, episode in zip(indices, selected):
            scene_id = _logical_scene_id(episode.scene_id, scenes_dir)
            self.catalog.append(
                {
                    "dataset_index": index,
                    "scene_id": scene_id,
                    "episode_id": str(episode.episode_id),
                    "object_category": str(episode.object_category),
                }
            )
            episode.scene_dataset_config = str(basis_config)
            episode.additional_obj_config_paths = []
        self.by_index = dict(zip(indices, selected))
        self.dataset.episodes = selected
        self.env = habitat.Env(config=cfg, dataset=self.dataset)
        self.env.seed(int(options["seed"]))

    def hello(self):
        return {
            "episodes": self.catalog,
            "config": self.effective_config,
            "actions": dict(NATIVE_ACTIONS),
            "max_episode_steps": int(self.cfg.habitat.environment.max_episode_steps),
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("habitat-sim", "habitat-lab", "numpy")
            },
            "ovon_commit": self.options["ovon_commit"],
            "scene_dataset_config": str(Path(self.options["scene_dataset_config"]).resolve()),
            "collection": self.collection,
            "selection_identity": self.selection_identity if self.collection else None,
            "loaded_scene": self.loaded_scene,
        }

    def load_scene(self, scene):
        if not self.collection:
            raise ValueError("load_scene is only valid for OVON collection")
        scene = str(scene)
        if self.loaded_scene == scene and self.env is not None:
            return {
                "loaded_scene": scene,
                "episode_count": len(self.by_index),
                "selection_identity": self.selection_identity,
                "reused": True,
            }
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
            cfg.habitat.dataset.scenes_dir = str(self.scenes_dir)
        dataset = self.habitat.make_dataset("OVON-v1", config=cfg.habitat.dataset)
        expected = self.collection_indices[scene]
        by_index = {}
        for episode in dataset.episodes:
            key = (scene, str(episode.episode_id))
            index = expected.get(key)
            if index is None or index in by_index:
                raise ValueError("OVON subset episode is absent from the frozen manifest")
            episode.scene_dataset_config = str(self.basis_config)
            episode.additional_obj_config_paths = []
            by_index[index] = episode
        if len(by_index) != len(expected):
            raise ValueError(f"OVON subset scene {scene!r} does not match its manifest")
        self.dataset = dataset
        self.by_index = by_index
        self.env = self.habitat.Env(config=cfg, dataset=dataset)
        self.env.seed(int(self.options["seed"]))
        self.loaded_scene = scene
        return {
            "loaded_scene": scene,
            "episode_count": len(by_index),
            "selection_identity": self.selection_identity,
            "reused": False,
        }

    def pose(self):
        if self.env is None:
            raise RuntimeError("OVON scene is not loaded")
        state = self.env.sim.get_agent_state()
        rotation = state.rotation
        return habitat_pose_to_se2(
            state.position, [rotation.x, rotation.y, rotation.z, rotation.w]
        )

    @staticmethod
    def _world_xy(position):
        values = np.asarray(position, dtype=np.float64).reshape(3)
        return [-float(values[2]), -float(values[0])]

    def _initialize_teacher(self):
        if not self.collection:
            self.teacher_state = None
            return
        import habitat_sim

        episode = self.env.current_episode
        goal_keys = [str(episode.goals_key)]
        scene_name = episode.scene_id.split("/")[-1]
        for category in episode.children_object_categories or []:
            key = f"{scene_name}_{category}"
            if key in self.dataset.goals_by_category:
                goal_keys.append(key)
        candidates = []
        for goal_key in goal_keys:
            for goal in self.dataset.goals_by_category.get(goal_key, []):
                for view_index, view in enumerate(goal.view_points):
                    position = np.asarray(view.agent_state.position, dtype=np.float32)
                    identity = (
                        str(goal_key),
                        str(getattr(goal, "object_id", "")),
                        int(view_index),
                        *(round(float(value), 6) for value in position),
                    )
                    candidates.append((identity, position, goal, goal_key))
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
        identity, target, goal, goal_key = candidates[closest]
        reference = [np.asarray(point, dtype=np.float64) for point in query.points]
        self.teacher_state = {
            "status": "ready",
            "target_identity": list(identity),
            "target_position": target.astype(float).tolist(),
            "goal_object_id": getattr(goal, "object_id", None),
            "goal_key": goal_key,
            "reference": reference,
            "progress": 0,
        }
        self.teacher_best_distance = None
        self.teacher_stagnation = 0
        self.teacher_actions = []

    def _teacher_target_distance(self):
        import habitat_sim

        query = habitat_sim.ShortestPath()
        query.requested_start = np.asarray(self.env.sim.get_agent_state().position, dtype=np.float32)
        query.requested_end = np.asarray(self.teacher_state["target_position"], dtype=np.float32)
        if not self.env.sim.pathfinder.find_path(query) or not np.isfinite(query.geodesic_distance):
            raise RuntimeError("OVON teacher fixed target is unreachable")
        return float(query.geodesic_distance)

    def _teacher_diagnostics(self):
        return {
            "best_distance_to_fixed_target_m": self.teacher_best_distance,
            "teacher_stagnation": self.teacher_stagnation,
            "teacher_actions": [int(action) for action in self.teacher_actions],
            "remaining_native_steps": max(
                0,
                int(self.cfg.habitat.environment.max_episode_steps) - int(self.native_step),
            ),
            "teacher_owned_primitives": len(self.teacher_actions),
        }

    def _teacher_plan(self):
        if not self.collection:
            return None
        self.shadow_first_step = None
        episode = self.env.current_episode
        source_episode_id = str(episode.episode_id)
        dataset_index = self.collection_indices[self.loaded_scene][
            (self.loaded_scene, source_episode_id)
        ]
        base = {
            "schema": "ovon_teacher_plan_v2",
            "selection_identity": self.selection_identity,
            "source_step": self.native_step,
            "episode_id": source_episode_id,
            "dataset_index": dataset_index,
            "scene": str(self.loaded_scene),
        }
        teacher = self.teacher_state or {
            "status": "unavailable",
            "reason": "teacher_not_initialized",
        }
        if teacher.get("status") != "ready":
            return {**base, **teacher}
        metrics = _json_value(self.env.get_metrics())
        distance = metrics.get("distance_to_goal")
        if distance is None or not np.isfinite(float(distance)):
            return {**base, "status": "unavailable", "reason": "invalid_distance_to_goal"}
        distance = float(distance)
        try:
            base["fixed_target_distance_m"] = self._teacher_target_distance()
        except RuntimeError as exc:
            return {**base, "status": "unavailable", "reason": str(exc)}
        if self.teacher_stagnation >= 18 and distance >= OVON_SUCCESS_DISTANCE_M:
            return {
                **base,
                "status": "precision_limited",
                "reason": "teacher_no_progress_18_primitives",
                "distance_to_goal_m": distance,
                "target_identity": teacher["target_identity"],
                **self._teacher_diagnostics(),
            }
        reference = teacher["reference"]
        state = self.env.sim.get_agent_state()
        current = np.asarray(state.position, dtype=np.float64)
        distances = [float(np.linalg.norm(current - point)) for point in reference]
        nearest = max(int(teacher["progress"]), int(np.argmin(distances)))
        teacher["progress"] = nearest
        if distance < OVON_SUCCESS_DISTANCE_M:
            return {
                **base,
                "status": "ready",
                "target_identity": teacher["target_identity"],
                "target_position": teacher["target_position"],
                "goal_object_id": teacher["goal_object_id"],
                "goal_key": teacher["goal_key"],
                "current_pose": self.pose().astype(float).tolist(),
                "reference_path_xy": [self._world_xy(point) for point in reference],
                "reference_progress_index": nearest,
                "distance_to_reference_m": distances[nearest],
                "distance_to_goal_m": distance,
                "next_action": 0,
            }
        module = sys.modules.get("enactive_ovon_shadow")
        if module is None:
            module = _load_module("enactive_ovon_shadow", Path(__file__).with_name("ovon_shadow.py"))
        if self.shadow_teacher is None:
            self.shadow_teacher = module.OVONShadowTeacher(self.env.sim, habitat_pose_to_se2)
        try:
            rollout = self.shadow_teacher.rollout(
                state, teacher["target_position"], self.options["teacher_target_path_length_m"],
            )
        except module.ShadowUnavailable as exc:
            return {
                **base,
                "status": "unavailable",
                "reason": str(exc),
                "distance_to_goal_m": distance,
                "target_identity": teacher["target_identity"],
                **self._teacher_diagnostics(),
            }
        after = self.env.sim.get_agent_state()
        _assert_shadow_pose_unchanged(state, after)
        rollout["main_pose_unchanged"] = True
        self.shadow_first_step = (rollout["actions"][0], rollout["poses_global"][1])
        return {
            **base,
            "status": "ready",
            "target_identity": teacher["target_identity"],
            "target_position": teacher["target_position"],
            "goal_object_id": teacher["goal_object_id"],
            "goal_key": teacher["goal_key"],
            "current_pose": self.pose().astype(float).tolist(),
            "shadow_rollout": rollout,
            "reference_path_xy": [self._world_xy(point) for point in reference],
            "reference_progress_index": nearest,
            "distance_to_reference_m": distances[nearest],
            "distance_to_goal_m": distance,
            "next_action": rollout["actions"][0],
        }

    def observation(self, execution=None):
        metrics = _json_value(self.env.get_metrics())
        result = {
            "rgb_views": {
                name: np.ascontiguousarray(self.observations[f"{name}_rgb"][..., :3])
                for name in self.rgb_view_names
            },
            "depth": np.ascontiguousarray(self.observations["depth"].squeeze(-1)),
            "pose": self.pose(),
            "camera_height": self.camera_height,
            "native_step": self.native_step,
            "done": self.env.episode_over or self.benchmark_error is not None,
            "metrics": metrics,
            "termination_reason": self.reason,
            "execution": execution or {},
        }
        if self.benchmark_error is not None:
            result["benchmark_error"] = self.benchmark_error
        teacher_plan = self._teacher_plan()
        if teacher_plan is not None:
            result["ovon_teacher_plan"] = teacher_plan
        return result

    def reset(self, index, seed=None):
        if self.env is None:
            raise RuntimeError("OVON reset requires a loaded scene")
        if seed is not None:
            self.env.seed(int(seed))
        if index not in self.by_index:
            raise ValueError(f"OVON loaded scene does not contain dataset index {index}")
        self.env.current_episode = self.by_index[index]
        self.observations = self.env.reset()
        self.native_step = 0
        self.reason = ""
        self.benchmark_error = None
        if not self.collection:
            raw_metrics = self.env.get_metrics()
            nonfinite = sorted(
                name
                for name in ("distance_to_goal", "success", "spl", "soft_spl")
                if raw_metrics.get(name) is not None
                and not math.isfinite(float(raw_metrics[name]))
            )
            if nonfinite:
                episode_info = getattr(self.env.current_episode, "info", {}) or {}
                self.reason = "invalid_benchmark_episode"
                self.benchmark_error = {
                    "kind": "non_finite_native_metrics",
                    "metrics": nonfinite,
                    "episode_geodesic_distance": _json_value(
                        episode_info.get("geodesic_distance")
                    ),
                }
        self._initialize_teacher()
        return self.observation()

    def step(self, action, execution_owner="student"):
        action = int(action)
        if action not in NATIVE_ACTIONS:
            raise ValueError(f"Unsupported OVON native action: {action}")
        if self.env.episode_over:
            raise RuntimeError("OVON cannot step a finished episode")
        before = self.pose()
        expected = self.shadow_first_step if self.collection and execution_owner == "teacher" and action != 0 else None
        if expected is not None and action != expected[0]:
            raise RuntimeError("OVON teacher action differs from shadow first action")
        if self.collection and execution_owner == "teacher" and self.teacher_best_distance is None:
            # A new continuous takeover starts at the current, pre-action pose.
            # Teacher phase changes do not reset this baseline.
            self.teacher_best_distance = self._teacher_target_distance()
            self.teacher_stagnation = 0
        if self.collection:
            # Reusing Habitat's MultiGoalShortestPath cache can select a stale
            # nearest endpoint, even without shadow queries;
            # let the official measure query the unchanged goal set afresh.
            self.env.current_episode._shortest_path_cache = None
        self.observations = self.env.step(action)
        if expected is not None:
            actual = self.pose()
            target = expected[1]
            yaw_error = abs((math.degrees(actual[2]) - target[3] + 180) % 360 - 180)
            if (np.linalg.norm(actual[:2] - target[:2]) > 1e-4
                    or abs(float(self.env.sim.get_agent_state().position[1]) - target[2]) > 1e-4
                    or yaw_error > 0.05):
                raise RuntimeError("OVON live teacher step differs from shadow transition")
        self.native_step += 1
        if self.collection and execution_owner == "teacher":
            self.teacher_actions.append(action)
            distance = self._teacher_target_distance()
            if self.teacher_best_distance - distance >= 0.01:
                self.teacher_best_distance = distance
                self.teacher_stagnation = 0
            else:
                self.teacher_stagnation += 1
        elif self.collection:
            self.teacher_best_distance = None
            self.teacher_stagnation = 0
        if self.env.episode_over:
            if action == 0:
                self.reason = "model_stop"
            elif self.native_step >= int(self.cfg.habitat.environment.max_episode_steps):
                self.reason = "native_step_limit"
            else:
                self.reason = "native_task_end"
        return self.observation(
            {
                "native_action": action,
                "native_action_name": NATIVE_ACTIONS[action],
                "pose_before": before.tolist(),
                "pose_after": self.pose().tolist(),
                "execution_owner": str(execution_owner),
            }
        )

    def close(self):
        if self.shadow_teacher is not None:
            self.shadow_teacher.close()
            self.shadow_teacher = None
        if self.env is not None:
            self.env.close()
            self.env = None
        if self._scene_config_dir is not None:
            self._scene_config_dir.cleanup()
            self._scene_config_dir = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    args = parser.parse_args()
    script_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [
        entry for entry in sys.path if str(Path(entry or ".").resolve()) != script_dir
    ]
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
                    result = runtime.reset(command["dataset_index"], seed=command.get("seed"))
                elif command["command"] == "step":
                    result = runtime.step(
                        command["action"], execution_owner=command.get("execution_owner", "student")
                    )
                else:
                    raise ValueError(f"Unsupported OVON worker command: {command['command']}")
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
