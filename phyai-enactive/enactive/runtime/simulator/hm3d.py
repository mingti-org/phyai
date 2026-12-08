"""Single-environment HM3D ObjectNav v2 client for the canonical policy server."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from .base import EpisodeSpec, SimulatorClientCapabilities
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .continuous import canonical_response_to_trajectory, validate_chunk_execute_horizon
from .native_worker import NativeWorkerProcess  # noqa: F401
from .objectnav_instruction import objectnav_instruction
from .objectnav_native import NativeObjectNavSimulatorClient
from . import episode_geometry


_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = _ROOT / "benchmarks/HM3D-ObjectNav/configs/benchmark/nav/objectnav/objectnav_v2_hm3d_stretch_challenge.yaml"
DEFAULT_PROFILE = _ROOT / "scripts/configs/simulators/hm3d__habitat_aligned.yaml"


def execution_path(trajectory: np.ndarray) -> list[list[float]]:
    """Body-frame spatial path the native worker must traverse for one decision.

    Each row is the cumulative pose after that action row in the frame of the
    decision-start pose: ``[forward_m, left_m, yaw_rad]``. The worker retimes
    these spatial rows onto the official velocity action; the rows themselves
    carry no time step and are never collapsed into one bounded waypoint.
    """

    rows = np.asarray(trajectory, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.shape[0] == 0 or not np.isfinite(rows).all():
        raise ValueError(f"HM3D requires a finite [N, 4] spatial action prefix, got {rows.shape}")
    return [
        [float(row[0]), float(row[1]), math.radians((float(row[3]) + 180.0) % 360.0 - 180.0)]
        for row in rows
    ]


class HM3DSimulatorClient(NativeObjectNavSimulatorClient):
    name = "hm3d"
    _worker_script_name = "hm3d_worker.py"
    _display_name = "HM3D"
    deliver_stop_response = True
    terminates_on_policy_stop = True
    capabilities = SimulatorClientCapabilities(
        post_action_observation=True, default_camera_pitch_deg=0.0,
        native_step_student=True,
        scheduled_episode_evaluation=True,
    )

    def __init__(self, *, env_root: str, env_python: str, output: str,
                 env_config: str = "", env_profile: str = "", eval_split: str = "val_mini",
                 num_episodes: int = 3, episode_indices_file: str | None = None,
                 action_execute_horizon: int | None = None, env_seed: int = 7,
                 env_max_steps: int | None = None, current_view_names: tuple[str, ...] = (),
                 collection: bool = False, subset_root: str = "", selection_identity: str = ""):
        if not env_python:
            raise ValueError("HM3D requires --env-python for the isolated Habitat 2023 environment")
        if num_episodes <= 0:
            raise ValueError("HM3D finite pass requires a positive --num-episodes")
        if env_max_steps is not None and env_max_steps <= 0:
            raise ValueError("--env-max-steps must be positive")
        if collection:
            if eval_split != "train":
                raise ValueError("HM3D collection requires eval_split=train")
            if not subset_root or not selection_identity:
                raise ValueError("HM3D collection requires subset_root and selection_identity")
        elif eval_split not in {"val_mini", "val"}:
            raise ValueError("HM3D evaluation split must be val_mini or val")
        self.env_python = Path(env_python).expanduser().absolute()
        self.output = Path(output).resolve()
        self.collection = bool(collection)
        self.subset_root = Path(subset_root).resolve() if self.collection else None
        self.selection_identity = str(selection_identity) if self.collection else ""
        # The prompt owns current-view ordering; front also feeds history and depth.
        self.rgb_view_names = tuple(dict.fromkeys((*current_view_names, "front")))
        self.options = {
            "root": str(Path(env_root).expanduser().resolve()),
            "config": str(Path(env_config or DEFAULT_CONFIG).resolve()),
            "profile": str(Path(env_profile or DEFAULT_PROFILE).resolve()),
            "split": eval_split, "num_episodes": num_episodes, "seed": int(env_seed),
            "indices": json.loads(Path(episode_indices_file).read_text()) if episode_indices_file else None,
            "current_view_names": list(current_view_names), "rgb_view_names": list(self.rgb_view_names),
            "max_episode_steps": env_max_steps,
            "collection": self.collection,
            "subset_root": str(self.subset_root) if self.subset_root else "",
            "selection_identity": self.selection_identity,
            "teacher_target_path_length_m": float(
                os.environ.get("ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M", "1.5")),
        }
        self.chunk_execute_horizon = validate_chunk_execute_horizon(action_execute_horizon, consumer="HM3D")
        self._env_id = f"hm3d-{uuid.uuid4().hex}"
        self._worker = None
        self._specs: list[EpisodeSpec] = []
        self._observation = None
        self._done = False
        self._pose = np.zeros(3, dtype=np.float32)
        self._response: dict[str, Any] = {}
        self._loaded_scene: str | None = None
        self._accepted_teacher_unavailable = False

    def episodes(self) -> list[EpisodeSpec]:
        if self.collection:
            raise RuntimeError("HM3D collection episodes are owned by the subset manifest")
        if self._worker is None:
            hello = self._ensure_worker()
            # Every executed decision advances at least one native step. The shared
            # loop's finite bound must never truncate the native episode budget.
            budget = int(hello["max_episode_steps"])
            self._specs = [EpisodeSpec(
                str(item["episode_id"]), objectnav_instruction(item["object_category"], benchmark="hm3d"),
                str(item["scene_id"]),
                {**item, "artifact_id": f"{self.options['split']}_{item['dataset_index']:06d}",
                 "backend": self.name, "task_type": "objectnav", "split": self.options["split"],
                 "max_act_calls": budget},
            ) for item in hello["episodes"]]
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "effective_benchmark_config.json").write_text(json.dumps({
                "schema": "hm3d_benchmark_config_v1", **self.options,
                "env_python": str(self.env_python), "execute_horizon": self.chunk_execute_horizon,
                "max_episode_steps": budget, "max_episode_seconds": 0,
                "max_act_calls": budget, "native": hello["config"], "velocity": hello["velocity"],
                "episodes": hello["episodes"], "versions": hello["versions"],
            }, indent=2))
        return list(self._specs)

    def reset(self, spec: EpisodeSpec) -> None:
        if self.collection:
            hello = self._ensure_worker()
            spec.extra.setdefault("max_act_calls", int(hello["max_episode_steps"]))
            scene = str(spec.extra.get("source_scene", ""))
            if not scene:
                raise ValueError("HM3D collection task lacks source_scene")
            if scene != self._loaded_scene:
                loaded = self._worker.request({"command": "load_scene", "scene": scene})
                if (
                    loaded.get("loaded_scene") != scene
                    or loaded.get("selection_identity") != self.selection_identity
                ):
                    raise RuntimeError("HM3D native scene load identity mismatch")
                self._loaded_scene = scene
        else:
            self.episodes()
        self._spec = spec
        self._assignment_id = uuid.uuid4().hex
        self._step_id = 0
        self._trajectory = [[0.0, 0.0, 0.0]]
        self._accepted_teacher_unavailable = False
        response = self._worker.request({"command": "reset", "dataset_index": spec.extra["dataset_index"],
                                         "seed": spec.extra.get("scheduler_seed")})
        self._origin = np.asarray(response["pose"], dtype=np.float64)
        self._update(response, reset=True)

    def _update(self, response: dict[str, Any], *, reset: bool = False) -> None:
        self._response = response
        self._pose = episode_geometry.relative_pose(response["pose"], self._origin)
        if not reset:
            self._trajectory.append(self._pose.tolist())
        self._done = bool(response["done"])
        views = {name: np.ascontiguousarray(response["rgb_views"][name], dtype=np.uint8)
                 for name in self.rgb_view_names}
        self._observation = {
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL, "rgb": views["front"], "rgb_views": views,
            "depth": np.ascontiguousarray(response["depth"], dtype=np.float32),
            "state_xyzyaw": np.array([*self._pose[:2], response["camera_height"], self._pose[2]], dtype=np.float32),
            "instruction": self._spec.instruction, "navigation_task": "objectnav", "task_type": "objectnav",
            "backend": self.name, "env_id": self._env_id, "assignment_id": self._assignment_id,
            "stop_endpoint_threshold_m": 0.1,
            "motion_yaw_tolerance_deg": 7.5,
            "episode_id": self._spec.episode_id, "scene_id": self._spec.scene_id,
            "dataset_index": self._spec.extra["dataset_index"], "artifact_id": self._spec.extra["artifact_id"],
            "split": self.options["split"], "step_id": self._step_id, "native_step": response["native_step"],
            "reset": reset, "previous_execution_control": response.get("execution", {}),
            "client_trajectory_xyyaw_m": list(self._trajectory),
        }
        if self.collection:
            self._attach_collection_teacher_plan(response, reset=reset, plan_key="hm3d_teacher_plan")

    def apply_actions(self, result: dict[str, Any]) -> None:
        if result.get("replan_required"):
            raise ValueError("Pure-control replan ACK must be handled by EnactiveServerClient")
        if result.get("oracle_goal_xy") is not None or result.get("oracle_goal_pose") is not None:
            raise ValueError("HM3D does not support DAgger oracle control")
        if result.get("dagger_abort_episode"):
            if not self.collection:
                raise ValueError("HM3D teacher abort is only valid during collection")
            self._accepted_teacher_unavailable = True
            self._done = True
            self._response = {
                **self._response,
                "done": True,
                "termination_reason": "accepted_teacher_unavailable",
            }
            return
        execution_owner = "teacher" if result.get("dagger_execute_teacher") else "student"
        if result["stop"]:
            # Canonical STOP has no executable chunk. Send it directly to Habitat;
            # neutral motion metadata records that no path was selected.
            command = {"command": "step", "stop": True, "path": [],
                       "execution_owner": execution_owner,
                       "chunk_execute_horizon": 0, "planned_chunk": []}
        else:
            trajectory = canonical_response_to_trajectory(result, consumer="HM3D")
            command = {
                "command": "step", "stop": False, "path": execution_path(trajectory),
                "execution_owner": execution_owner,
                "chunk_execute_horizon": int(result["chunk_execute_horizon"]),
                "planned_chunk": np.asarray(result["continuous_action"], dtype=np.float64).tolist(),
            }
        response = self._worker.request(command)
        self._step_id += 1
        self._update(response)
        with (self.output / "hm3d_execution.jsonl").open("a") as stream:
            stream.write(json.dumps({"assignment_id": self._assignment_id,
                                     "dataset_index": self._spec.extra["dataset_index"],
                                     "policy_step": self._step_id, "native_step": response["native_step"],
                                     **response.get("execution", {})}) + "\n")

    def termination_info(self) -> dict[str, Any]:
        if self._accepted_teacher_unavailable:
            return {
                "schema": "hm3d_collection_episode_result_v1",
                "native_complete": False,
                "reason": "accepted_teacher_unavailable",
                "backend": self.name,
                "navigation_task": "objectnav",
                "split": "train",
                "selection_identity": self.selection_identity,
                "scene_id": self._spec.scene_id,
                "source_scene": self._spec.extra["source_scene"],
                "episode_id": self._spec.episode_id,
                "dataset_index": self._spec.extra["dataset_index"],
                "native_step": self._response["native_step"],
                "policy_calls": self._step_id,
            }
        return {
            "schema": (
                "hm3d_collection_episode_result_v1" if self.collection else "hm3d_episode_result_v1"
            ), "native_complete": self._done,
            "reason": self._response.get("termination_reason", ""),
            "success": bool(self._response["metrics"]["success"]), "metrics": self._response["metrics"],
            "backend": self.name, "navigation_task": "objectnav", "split": self.options["split"],
            "scene_id": self._spec.scene_id, "episode_id": self._spec.episode_id,
            "dataset_index": self._spec.extra["dataset_index"], "native_step": self._response["native_step"],
            "policy_calls": self._step_id,
            "execution_log": "hm3d_execution.jsonl",
            **({"selection_identity": self.selection_identity,
                "source_scene": self._spec.extra["source_scene"]} if self.collection else {}),
        }

def build_simulator_client(**options: Any) -> HM3DSimulatorClient:
    if options.get("navigation_task") not in {None, "", "objectnav"}:
        raise ValueError("HM3D requires navigation_task=objectnav")
    collection = bool(options.get("hm3d_collection", False))
    teacher_mode = str(options.get("replay_teacher_mode", ""))
    if (collection and teacher_mode != "hm3d_navmesh_objectnav_v1") or (not collection and teacher_mode):
        raise ValueError("HM3D supports only its navmesh ObjectNav teacher during collection")
    if options.get("max_act_calls") is not None:
        raise ValueError("HM3D uses native environment steps; use --env-max-steps instead of --max-act-calls")
    fields = ("env_root", "env_python", "output", "env_config", "env_profile", "num_episodes",
              "episode_indices_file", "action_execute_horizon", "env_seed", "env_max_steps")
    return HM3DSimulatorClient(**{key: options[key] for key in fields if key in options},
                              current_view_names=tuple(options.get("server_current_view_names", ())),
                              eval_split=options.get("eval_split") or "val_mini",
                              collection=collection,
                              subset_root=options.get("hm3d_subset_root", ""),
                              selection_identity=options.get("hm3d_selection_identity", ""))
