"""Single-environment HM3D-OVON client for the canonical policy server."""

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
from .habitat_utils import trajectory_to_discrete_actions_close_to_goal
from .native_worker import NativeWorkerProcess  # noqa: F401
from .objectnav_instruction import objectnav_instruction
from .objectnav_native import NativeObjectNavSimulatorClient
from . import episode_geometry


_ROOT = Path(__file__).resolve().parents[3]
OVON_COMMIT = "8300fcc9fcd820637ac202cb43db080229f53410"
DEFAULT_OVON_ROOT = _ROOT / "benchmarks/HM3D-OVON"
DEFAULT_CONFIG = _ROOT / "scripts/configs/simulators/ovon__stretch.yaml"
DEFAULT_PROFILE = _ROOT / "scripts/configs/simulators/hm3d__habitat_aligned.yaml"
SPLIT_MANIFEST = {
    "val_seen": "hm3d/val_seen/val_seen.json.gz",
    "val_unseen_easy": "hm3d/val_seen_synonyms/val_unseen_easy.json.gz",
    "val_unseen_hard": "hm3d/val_unseen/val_unseen_hard.json.gz",
}


def discrete_actions_from_response(
    response: dict[str, Any],
    *,
    step_size: float,
    turn_angle_deg: float,
) -> tuple[list[int], dict[str, Any]]:
    if response.get("stop"):
        return [0], {"native_actions": [0], "forward_fallback": False}
    trajectory = canonical_response_to_trajectory(response, consumer="OVON")
    trajectory = np.concatenate(
        [np.zeros((1, 4), dtype=np.float32), trajectory], axis=0
    )
    max_actions = int(response["chunk_execute_horizon"])
    native = trajectory_to_discrete_actions_close_to_goal(
        trajectory,
        step_size=step_size,
        turn_angle_deg=turn_angle_deg,
        yaw_unit="degree",
        positive_yaw_action=2,
        final_yaw_alignment_distance_m=step_size,
        max_actions=max_actions,
    )[:max_actions]
    fallback = not native
    return (native or [1]), {
        "native_actions": list(native),
        "forward_fallback": fallback,
    }


class OVONSimulatorClient(NativeObjectNavSimulatorClient):
    name = "ovon"
    _worker_script_name = "ovon_worker.py"
    _display_name = "OVON"
    deliver_stop_response = True
    terminates_on_policy_stop = True
    capabilities = SimulatorClientCapabilities(
        post_action_observation=True, default_camera_pitch_deg=0.0,
        native_step_student=True,
        scheduled_episode_evaluation=True,
    )

    def __init__(
        self,
        *,
        env_root: str,
        env_python: str,
        output: str,
        env_config: str = "",
        env_profile: str = "",
        eval_split: str = "val_seen",
        num_episodes: int = 1,
        episode_indices_file: str | None = None,
        action_execute_horizon: int | None = None,
        env_seed: int = 7,
        env_max_steps: int | None = None,
        current_view_names: tuple[str, ...] = (),
        scenes_dir: str = "",
        scene_dataset_config: str = "",
        collection: bool = False,
        subset_root: str = "",
        selection_identity: str = "",
    ):
        if not env_python:
            raise ValueError("OVON requires --env-python for isolated Habitat 0.2.3")
        if not env_root:
            raise ValueError("OVON requires the dataset --env-root")
        if num_episodes <= 0:
            raise ValueError("OVON finite pass requires positive --num-episodes")
        if collection:
            if eval_split != "train":
                raise ValueError("OVON collection requires eval_split=train")
            if not subset_root or not selection_identity:
                raise ValueError("OVON collection requires subset_root and selection_identity")
            if episode_indices_file:
                raise ValueError("OVON collection episode selection is owned by the scheduler manifest")
        elif eval_split not in SPLIT_MANIFEST:
            raise ValueError(f"Unsupported OVON split: {eval_split}")
        if env_max_steps not in {None, 500}:
            raise ValueError("OVON preserves the official 500 native-step budget")
        scenes_dir = scenes_dir or os.environ.get("OVON_SCENES_DIR", "")
        if not scenes_dir:
            raise ValueError("OVON requires OVON_SCENES_DIR")
        scene_dataset_config = scene_dataset_config or os.environ.get(
            "OVON_SCENE_DATASET_CONFIG", ""
        )
        if not scene_dataset_config:
            scene_dataset_config = str(
                Path(scenes_dir) / "hm3d/hm3d_val_basis.scene_dataset_config.json"
            )

        self.env_python = Path(env_python).expanduser().absolute()
        self.stop_endpoint_threshold_m = float(
            os.environ.get("ENACTIVE_SIM_OVON_STOP_ENDPOINT_THRESHOLD_M", "0.1")
        )
        if not math.isfinite(self.stop_endpoint_threshold_m) or self.stop_endpoint_threshold_m <= 0:
            raise ValueError("OVON STOP endpoint threshold must be finite and positive")
        self.output = Path(output).resolve()
        self.collection = bool(collection)
        self.subset_root = Path(subset_root).resolve() if self.collection else None
        self.selection_identity = str(selection_identity) if self.collection else ""
        self.rgb_view_names = tuple(dict.fromkeys((*current_view_names, "front")))
        root = Path(env_root).expanduser().resolve()
        indices = (
            json.loads(Path(episode_indices_file).read_text())
            if episode_indices_file
            else None
        )
        dataset_path = (
            self.subset_root / "train.json.gz"
            if self.collection
            else root / SPLIT_MANIFEST[eval_split]
        )
        if self.collection:
            scene_dataset_config = str(
                self.subset_root / "hm3d_train_basis.scene_dataset_config.json"
            )
        self.options = {
            "ovon_root": str(DEFAULT_OVON_ROOT.resolve()),
            "ovon_commit": OVON_COMMIT,
            "root": str(root),
            "dataset_path": str(dataset_path),
            "scenes_dir": str(Path(scenes_dir).expanduser().resolve()),
            "scene_dataset_config": str(
                Path(scene_dataset_config).expanduser().resolve()
            ),
            "config": str(Path(env_config or DEFAULT_CONFIG).resolve()),
            "profile": str(Path(env_profile or DEFAULT_PROFILE).resolve()),
            "split": eval_split,
            "num_episodes": num_episodes,
            "seed": int(env_seed),
            "indices": indices,
            "current_view_names": list(current_view_names),
            "rgb_view_names": list(self.rgb_view_names),
            "max_episode_steps": 500,
            "collection": self.collection,
            "subset_root": str(self.subset_root) if self.subset_root else "",
            "selection_identity": self.selection_identity,
            "teacher_target_path_length_m": float(
                os.environ.get("ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M", "1.5")
            ),
        }
        self.chunk_execute_horizon = validate_chunk_execute_horizon(
            action_execute_horizon, consumer="OVON"
        )
        if self.collection and self.chunk_execute_horizon != 8:
            raise ValueError("OVON collection requires student action_execute_horizon=8")
        self._env_id = f"ovon-{uuid.uuid4().hex}"
        self._worker = None
        self._specs: list[EpisodeSpec] = []
        self._observation = None
        self._done = False
        self._pose = np.zeros(3, dtype=np.float32)
        self._response: dict[str, Any] = {}
        self._loaded_scene: str | None = None
        self._accepted_teacher_abort_reason: str | None = None

    def episodes(self) -> list[EpisodeSpec]:
        if self.collection:
            raise RuntimeError("OVON collection episodes are owned by the subset manifest")
        if self._worker is None:
            hello = self._ensure_worker()
            action_config = hello["config"]["habitat"]["simulator"]
            if hello["ovon_commit"] != OVON_COMMIT:
                raise ValueError("OVON worker source commit mismatch")
            if hello["actions"] != {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}:
                raise ValueError("OVON native action mapping mismatch")
            self._step_size = float(action_config["forward_step_size"])
            self._turn_angle_deg = float(action_config["turn_angle"])
            if self._step_size != 0.25 or self._turn_angle_deg != 30.0:
                raise ValueError("OVON native action geometry mismatch")
            self._specs = [
                EpisodeSpec(
                    str(item["episode_id"]),
                    objectnav_instruction(item["object_category"], benchmark="ovon"),
                    str(item["scene_id"]),
                    {
                        **item,
                        "artifact_id": f"{self.options['split']}_{item['dataset_index']:06d}",
                        "backend": self.name,
                        "task_type": "objectnav",
                        "split": self.options["split"],
                        "max_act_calls": int(hello["max_episode_steps"]),
                    },
                )
                for item in hello["episodes"]
            ]
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "effective_benchmark_config.json").write_text(
                json.dumps(
                    {
                        "schema": "ovon_benchmark_config_v1",
                        **self.options,
                        "env_python": str(self.env_python),
                        "execute_horizon": self.chunk_execute_horizon,
                        "native": hello["config"],
                        "actions": hello["actions"],
                        "episodes": hello["episodes"],
                        "versions": hello["versions"],
                    },
                    indent=2,
                )
            )
        return list(self._specs)

    def reset(self, spec: EpisodeSpec) -> None:
        if self.collection:
            hello = self._ensure_worker()
            spec.extra.setdefault("max_act_calls", int(hello["max_episode_steps"]))
            scene = str(spec.extra.get("source_scene", ""))
            if not scene:
                raise ValueError("OVON collection task lacks source_scene")
            if scene != self._loaded_scene:
                loaded = self._worker.request({"command": "load_scene", "scene": scene})
                if (
                    loaded.get("loaded_scene") != scene
                    or loaded.get("selection_identity") != self.selection_identity
                ):
                    raise RuntimeError("OVON native scene load identity mismatch")
                self._loaded_scene = scene
            action_config = hello["config"]["habitat"]["simulator"]
            self._step_size = float(action_config["forward_step_size"])
            self._turn_angle_deg = float(action_config["turn_angle"])
        else:
            self.episodes()
        self._spec = spec
        self._assignment_id = uuid.uuid4().hex
        self._step_id = 0
        self._trajectory = [[0.0, 0.0, 0.0]]
        self._accepted_teacher_abort_reason = None
        response = self._worker.request(
            {
                "command": "reset",
                "dataset_index": spec.extra["dataset_index"],
                "seed": spec.extra.get("scheduler_seed"),
            }
        )
        self._origin = np.asarray(response["pose"], dtype=np.float64)
        self._update(response, reset=True)

    def _update(self, response: dict[str, Any], *, reset: bool = False) -> None:
        self._response = response
        self._pose = episode_geometry.relative_pose(response["pose"], self._origin)
        if not reset:
            self._trajectory.append(self._pose.tolist())
        self._done = bool(response["done"])
        views = {
            name: np.ascontiguousarray(response["rgb_views"][name], dtype=np.uint8)
            for name in self.rgb_view_names
        }
        self._observation = {
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "rgb": views["front"],
            "rgb_views": views,
            "depth": np.ascontiguousarray(response["depth"], dtype=np.float32),
            "state_xyzyaw": np.array(
                [*self._pose[:2], response["camera_height"], self._pose[2]],
                dtype=np.float32,
            ),
            "instruction": self._spec.instruction,
            "navigation_task": "objectnav",
            "task_type": "objectnav",
            "backend": self.name,
            "env_id": self._env_id,
            "stop_endpoint_threshold_m": self.stop_endpoint_threshold_m,
            "motion_yaw_tolerance_deg": self._turn_angle_deg / 2.0,
            "assignment_id": self._assignment_id,
            "episode_id": self._spec.episode_id,
            "scene_id": self._spec.scene_id,
            "dataset_index": self._spec.extra["dataset_index"],
            "artifact_id": self._spec.extra["artifact_id"],
            "split": self.options["split"],
            "step_id": self._step_id,
            "native_step": response["native_step"],
            "reset": reset,
            "previous_execution_control": response.get("execution", {}),
            "client_trajectory_xyyaw_m": list(self._trajectory),
        }
        if self.collection:
            self._attach_collection_teacher_plan(response, reset=reset, plan_key="ovon_teacher_plan")

    def apply_actions(self, result: dict[str, Any]) -> None:
        if result.get("replan_required"):
            raise ValueError("Pure-control replan ACK must be handled by EnactiveServerClient")
        if result.get("oracle_goal_xy") is not None or result.get("oracle_goal_pose") is not None:
            raise ValueError("OVON does not support DAgger oracle control")
        if result.get("dagger_abort_episode"):
            if not self.collection:
                raise ValueError("OVON teacher abort is only valid during collection")
            failure_type = str(result.get("dagger_failure_type", ""))
            if failure_type.startswith("ovon_teacher_precision_limited_"):
                reason = "accepted_teacher_precision_limited"
            elif failure_type.startswith("ovon_teacher_unavailable_"):
                reason = "accepted_teacher_unavailable"
            else:
                raise ValueError(f"OVON received an unsupported teacher abort: {failure_type!r}")
            self._accepted_teacher_abort_reason = reason
            self._done = True
            self._response = {
                **self._response,
                "done": True,
                "termination_reason": reason,
            }
            return
        execution_owner = "teacher" if result.get("dagger_execute_teacher") else "student"
        actions, diagnostics = discrete_actions_from_response(
            result, step_size=self._step_size, turn_angle_deg=self._turn_angle_deg
        )
        if (self.collection and execution_owner == "student"
                and result.get("dagger_student_native_action_limit") == 1):
            actions = actions[:1]
        executed = []
        response = None
        for action in actions:
            response = self._worker.request(
                {
                    "command": "step",
                    "action": int(action),
                    "execution_owner": execution_owner,
                }
            )
            executed.append(int(action))
            if response["done"]:
                break
        if response is None:
            raise RuntimeError("OVON action conversion produced no executable action")
        response["execution"] = {
            **response.get("execution", {}),
            **diagnostics,
            "executed_actions": executed,
            "planned_chunk": result.get("continuous_action", []),
            "chunk_execute_horizon": result.get("chunk_execute_horizon", 0),
            "execution_owner": execution_owner,
        }
        self._step_id += 1
        self._update(response)
        with (self.output / "ovon_execution.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "assignment_id": self._assignment_id,
                        "dataset_index": self._spec.extra["dataset_index"],
                        "policy_step": self._step_id,
                        "native_step": response["native_step"],
                        **response["execution"],
                    }
                )
                + "\n"
            )

    def termination_info(self) -> dict[str, Any]:
        if self._accepted_teacher_abort_reason is not None:
            plan = self._response.get("ovon_teacher_plan")
            diagnostic_keys = (
                "best_distance_to_goal_m",
                "teacher_actions",
                "remaining_native_steps",
                "teacher_owned_primitives",
            )
            diagnostics = (
                {key: plan[key] for key in diagnostic_keys if key in plan}
                if isinstance(plan, dict)
                else {}
            )
            return {
                "schema": "ovon_collection_episode_result_v1",
                "native_complete": False,
                "reason": self._accepted_teacher_abort_reason,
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
                "teacher_diagnostics": diagnostics,
            }
        benchmark_error = self._response.get("benchmark_error")
        return {
            "schema": (
                "ovon_collection_episode_result_v1"
                if self.collection
                else "ovon_episode_result_v1"
            ),
            "native_complete": self._done,
            "reason": self._response.get("termination_reason", ""),
            "benchmark_valid": benchmark_error is None,
            "success": bool(self._response["metrics"]["success"]),
            "metrics": self._response["metrics"],
            **({"benchmark_error": benchmark_error} if benchmark_error is not None else {}),
            "backend": self.name,
            "navigation_task": "objectnav",
            "split": self.options["split"],
            "scene_id": self._spec.scene_id,
            "episode_id": self._spec.episode_id,
            "dataset_index": self._spec.extra["dataset_index"],
            "native_step": self._response["native_step"],
            "policy_calls": self._step_id,
            "execution_log": "ovon_execution.jsonl",
            **(
                {
                    "selection_identity": self.selection_identity,
                    "source_scene": self._spec.extra["source_scene"],
                }
                if self.collection
                else {}
            ),
        }

def build_simulator_client(**options: Any) -> OVONSimulatorClient:
    if options.get("navigation_task") not in {None, "", "objectnav"}:
        raise ValueError("OVON requires navigation_task=objectnav")
    collection = bool(options.get("ovon_collection", False))
    teacher_mode = str(options.get("replay_teacher_mode", ""))
    has_collection_identity = bool(
        options.get("ovon_subset_root") or options.get("ovon_selection_identity")
    )
    if (collection and teacher_mode != "ovon_navmesh_objectnav_v1") or (
        not collection and teacher_mode
    ):
        raise ValueError("OVON supports only its navmesh ObjectNav teacher during collection")
    if not collection and has_collection_identity:
        raise ValueError("OVON collection identity parameters require ovon_collection=true")
    if options.get("max_act_calls") is not None:
        raise ValueError("OVON uses native steps; use the fixed 500-step budget")
    fields = (
        "env_root",
        "env_python",
        "output",
        "env_config",
        "env_profile",
        "num_episodes",
        "episode_indices_file",
        "action_execute_horizon",
        "env_seed",
        "env_max_steps",
    )
    return OVONSimulatorClient(
        **{key: options[key] for key in fields if key in options},
        current_view_names=tuple(options.get("server_current_view_names", ())),
        eval_split=options.get("eval_split") or "val_seen",
        scenes_dir=options.get("ovon_scenes_dir", ""),
        scene_dataset_config=options.get("ovon_scene_dataset_config", ""),
        collection=collection,
        subset_root=options.get("ovon_subset_root", ""),
        selection_identity=options.get("ovon_selection_identity", ""),
    )
