from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from enactive.core.common.artifacts import (
    artifact_context_from_mapping,
    episode_artifact_relative_path,
)
from enactive.core.common.json_utils import to_jsonable
from enactive.core.common.wire_io import decode_image, parse_numpy_field

from .base import (
    FORWARD,
    STOP,
    EpisodeSpec,
    SimulatorActionPlan,
    SimulatorClient,
    SimulatorClientCapabilities,
    SimulatorObservation,
    NAVIGATION_RGB_VIEWS,
    normalize_client_trajectory_xyyaw,
)
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .habitat_utils import trajectory_to_discrete_actions_close_to_goal
from .continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    canonical_continuous_response_fields,
    canonical_response_to_trajectory,
)
from enactive.core.common.artifacts import safe_path_part as _safe_path_part

logger = logging.getLogger("enactive_simulator.habitat")
DEFAULT_HABITAT_CONFIG = "scripts/eval/configs/vln_r2r_no_oracle.yaml"
HABITAT_LOOK_UP = 4
HABITAT_LOOK_DOWN = 5


def quat_rotate_xyzw(points: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Rotate one or more XYZ vectors by a normalized Habitat XYZW quaternion."""

    q = np.asarray(quat_xyzw, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    vectors = np.asarray(points, dtype=np.float64)
    qvec = q[:3]
    uv = np.cross(qvec, vectors)
    uuv = np.cross(qvec, uv)
    return vectors + 2.0 * (q[3] * uv + uuv)


def quat_inverse_rotate_xyzw(
    points: np.ndarray,
    quat_xyzw: np.ndarray,
    origin: np.ndarray,
) -> np.ndarray:
    """Express world XYZ points in a Habitat episode's local frame."""

    q = np.asarray(quat_xyzw, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    inverse = np.asarray([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)
    return quat_rotate_xyzw(
        np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64),
        inverse,
    )


def habitat_local_xyz_to_model_xy(local_xyz: np.ndarray) -> np.ndarray:
    """Convert Habitat local XYZ to Enactive [forward, physical-left]."""

    local = np.asarray(local_xyz)
    return np.stack([-local[:, 2], -local[:, 0]], axis=1).astype(np.float32)


class HabitatAdapter:
    """Habitat/VLN-CE HTTP payload adapter.

    The rest of the online server should consume ``SimulatorObservation`` and
    not know about Habitat-specific payload keys such as ``gps`` or
    ``camera_height``.
    """

    name = "habitat"
    # Capability-aware clients negotiate the canonical chunk protocol. Keep the
    # discrete default temporarily so archived clients without capabilities can
    # still consume server-side planned actions during the migration window.
    action_transport = "discrete"
    supported_action_transports = ("chunk", "discrete")
    discretizes = True
    supports_oracle_goal = True
    # Enactive training convention is +y/+yaw = physical left. Habitat native
    # action ids are 2=TURN_LEFT and 3=TURN_RIGHT, so action 2 increases the
    # model-frame yaw coordinate after the GPS/compass conversion below.
    positive_yaw_action = 2

    def __init__(self, *, debug_dir_fallback: Path):
        self.debug_dir_fallback = Path(debug_dir_fallback)

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        obs = req_data.get("observation", {}) if isinstance(req_data, dict) else {}
        if not isinstance(obs, dict):
            obs = {}

        instruction = str(obs.get("instruction", "Move forward."))
        rgb_views = self._parse_rgb_views(obs)
        rgb = rgb_views["front"]
        gps_arr = parse_numpy_field(obs.get("gps"), default=np.zeros(2, dtype=np.float32))
        cam_h_arr = parse_numpy_field(obs.get("camera_height"), default=np.zeros(1, dtype=np.float32))
        yaw_arr = parse_numpy_field(obs.get("yaw"), default=np.zeros(1, dtype=np.float32))
        depth = parse_numpy_field(obs.get("depth"), default=None)

        # Habitat GPS is [forward, physical-right] in the episode frame, while
        # Enactive pose/action training uses [forward, physical-left]. Habitat
        # compass increases for TURN_LEFT, matching Enactive positive yaw after
        # flipping the lateral GPS axis.
        yaw_rad = float(yaw_arr.reshape(-1)[0]) if yaw_arr is not None and yaw_arr.size >= 1 else 0.0
        yaw_deg = np.degrees(yaw_rad)
        model_x = float(gps_arr[0]) if gps_arr is not None and gps_arr.size >= 1 else 0.0
        habitat_right_y = float(gps_arr[1]) if gps_arr is not None and gps_arr.size >= 2 else 0.0
        model_y = -habitat_right_y
        state_xyzyaw = np.array(
            [
                model_x,
                model_y,
                float(cam_h_arr.reshape(-1)[0]) if cam_h_arr is not None and cam_h_arr.size >= 1 else 0.0,
                yaw_deg,
            ],
            dtype=np.float32,
        )
        raw = self._normalize_raw_obs(obs, state_xyzyaw=state_xyzyaw, habitat_gps=gps_arr, habitat_compass_rad=yaw_rad)

        step_id = self._parse_optional_int(obs.get("step_id"))
        debug_path = str(req_data.get("debug_output_path", "")).strip() if isinstance(req_data, dict) else ""
        task_type, split, _ = artifact_context_from_mapping(
            obs, default_backend=self.name
        )
        client_trajectory = normalize_client_trajectory_xyyaw(
            obs.get("client_trajectory_xyyaw_m")
        )

        return SimulatorObservation(
            rgb=rgb,
            depth=depth,
            state_xyzyaw=state_xyzyaw,
            instruction=instruction,
            step_id=step_id,
            episode_id=str(obs.get("episode_id", "") or ""),
            scene_id=str(obs.get("scene_id", "") or ""),
            task_type=task_type,
            split=split,
            client_trajectory_xyyaw=client_trajectory,
            debug_output_path=Path(debug_path) if debug_path else self.debug_dir_fallback,
            raw=raw,
            rgb_views=rgb_views,
        )

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        actions = trajectory_to_discrete_actions_close_to_goal(
            trajectory,
            turn_angle_deg=15,
            yaw_unit="degree",
            positive_yaw_action=self.positive_yaw_action,
            final_yaw_alignment_distance_m=0.25,
        )
        return actions[:max_actions] if len(actions) > max_actions else actions

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        extra = dict(plan.extra)
        transport = str(plan.action_transport or self.action_transport).strip().lower()
        if transport not in self.supported_action_transports:
            raise ValueError(f"unsupported Habitat action transport: {transport!r}")

        # The structured plan is the sole authority for execution fields. Debug
        # metadata must never override either the legacy discrete response or the
        # canonical chunk response.
        for key in (
            "stop",
            "actions",
            "replan_required",
            "schema_version",
            "control_mode",
            "trajectory",
            "continuous_action",
            "action_horizon",
            "valid_action_dim",
            "execution_semantics",
            "action_format",
            "action_unit",
            "chunk_execute_horizon",
        ):
            extra.pop(key, None)
        if plan.replan_required:
            if plan.wants_stop:
                raise ValueError("Habitat replan control cannot also request STOP")
            for key in (
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            response = {
                "stop": False,
                "replan_required": True,
                **extra,
            }
            if transport == "chunk":
                return {
                    "schema_version": CONTINUOUS_SCHEMA_VERSION,
                    "control_mode": "continuous",
                    **response,
                }
            return {"actions": [], **response}

        if plan.wants_stop:
            for key in (
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            if transport == "chunk":
                return {
                    "schema_version": CONTINUOUS_SCHEMA_VERSION,
                    "control_mode": "continuous",
                    "stop": True,
                    **extra,
                }
            return {"actions": [STOP], "stop": True, **extra}

        # Server-side DAgger/oracle code works in model coordinates
        # [forward, left]. Habitat client expects native GPS [forward, right].
        if extra.get("oracle_goal_gps") is not None:
            goal = np.asarray(extra["oracle_goal_gps"], dtype=np.float64).reshape(-1)
            if goal.size >= 2:
                extra["oracle_goal_gps"] = [float(goal[0]), float(-goal[1])]

        if transport == "chunk":
            if plan.discrete_actions:
                raise ValueError(
                    "Habitat chunk transport does not accept discrete motion actions"
                )
            base_response: dict[str, Any] = {
                "schema_version": CONTINUOUS_SCHEMA_VERSION,
                "control_mode": "continuous",
                "stop": False,
            }
            if plan.action_chunk is not None:
                continuous_fields = canonical_continuous_response_fields(
                    plan.action_chunk,
                    trajectory_representation=plan.trajectory_representation,
                    execute_horizon=plan.execute_horizon,
                    consumer="Habitat",
                )
                return {**base_response, **continuous_fields, **extra}
            if extra.get("oracle_goal_gps") is not None:
                return {**base_response, **extra}
            raise ValueError(
                "non-stop Habitat chunk response requires a continuous_action chunk or oracle goal"
            )

        if plan.action_chunk is not None:
            raise ValueError("legacy Habitat discrete transport cannot carry a continuous action chunk")
        actions = [int(action) for action in plan.discrete_actions]
        if STOP in actions:
            raise ValueError(
                "Habitat STOP action 0 requires SimulatorActionPlan.wants_stop=True"
            )
        if not actions and extra.get("oracle_goal_gps") is None:
            raise ValueError(
                "non-stop Habitat response requires discrete actions or an oracle goal"
            )
        return {"actions": actions, "stop": False, **extra}

    @staticmethod
    def _habitat_xy_to_model_xy(value: Any) -> Any:
        if value is None:
            return value
        if isinstance(value, dict) and "__numpy__" in value:
            arr = parse_numpy_field(value, default=None)
        else:
            arr = np.asarray(value)
        if arr is None:
            return value
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size < 2:
                return value
            out = arr.copy()
            out[1] = -out[1]
            return out.tolist()
        if arr.ndim >= 2 and arr.shape[-1] >= 2:
            out = arr.copy()
            out[..., 1] = -out[..., 1]
            return out.tolist()
        return value

    def _normalize_raw_obs(
        self,
        obs: dict[str, Any],
        *,
        state_xyzyaw: np.ndarray,
        habitat_gps: np.ndarray | None,
        habitat_compass_rad: float,
    ) -> dict[str, Any]:
        raw = dict(obs)
        raw["motion_yaw_tolerance_deg"] = 7.5
        if habitat_gps is not None:
            raw["habitat_gps"] = np.asarray(habitat_gps, dtype=np.float64).reshape(-1).tolist()
        raw["habitat_compass_rad"] = float(habitat_compass_rad)
        raw["model_state_xyzyaw"] = state_xyzyaw.astype(float).tolist()

        if raw.get("reference_path_xy_model") is not None:
            raw["reference_path_xy_model"] = self._xy_to_list(raw["reference_path_xy_model"])
            raw["reference_path_gps"] = raw["reference_path_xy_model"]
        elif raw.get("reference_path_gps") is not None:
            raw["reference_path_gps"] = self._habitat_xy_to_model_xy(raw["reference_path_gps"])
        if raw.get("goal_gps") is not None:
            raw["goal_gps"] = self._habitat_xy_to_model_xy(raw["goal_gps"])

        metrics = raw.get("metrics")
        if isinstance(metrics, dict):
            metrics = dict(metrics)
            if metrics.get("reference_path_xy_model") is not None:
                metrics["reference_path_xy_model"] = self._xy_to_list(metrics["reference_path_xy_model"])
                metrics["reference_path_gps"] = metrics["reference_path_xy_model"]
            elif metrics.get("reference_path_gps") is not None:
                metrics["reference_path_gps"] = self._habitat_xy_to_model_xy(metrics["reference_path_gps"])
            if metrics.get("goal_gps") is not None:
                metrics["goal_gps"] = self._habitat_xy_to_model_xy(metrics["goal_gps"])
            raw["metrics"] = metrics
        return raw

    @staticmethod
    def _xy_to_list(value: Any) -> Any:
        if isinstance(value, dict) and "__numpy__" in value:
            arr = parse_numpy_field(value, default=None)
        else:
            arr = np.asarray(value)
        if arr is None:
            return value
        return np.asarray(arr, dtype=np.float64).tolist()

    def _parse_rgb(self, obs: dict[str, Any]) -> np.ndarray:
        if "rgb" not in obs:
            raise ValueError("rgb_missing")
        rgb_field = obs["rgb"]
        if isinstance(rgb_field, str):
            rgb = decode_image(rgb_field)
        elif isinstance(rgb_field, dict):
            if "data" in rgb_field:
                rgb = np.array(rgb_field["data"], dtype=np.uint8).reshape(rgb_field["shape"])
            elif "__numpy__" in rgb_field:
                import base64

                np_blob = base64.b64decode(rgb_field["__numpy__"])
                rgb = np.frombuffer(np_blob, dtype=rgb_field.get("dtype", "uint8")).reshape(rgb_field["shape"])
            else:
                rgb = np.array(rgb_field, dtype=np.uint8)
        else:
            rgb = np.asarray(rgb_field)
        return self._normalize_rgb_array(rgb, source="observation.rgb")

    def _parse_rgb_views(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        raw_views = obs["rgb_views"]
        return {
            view_name: self._parse_rgb({"rgb": raw_views[view_name]})
            for view_name in NAVIGATION_RGB_VIEWS
        }

    @staticmethod
    def _parse_optional_int(value: Any) -> int | None:
        try:
            return int(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None

    @staticmethod
    def _normalize_rgb_array(rgb, *, source: str = "rgb") -> np.ndarray:
        if rgb is None:
            raise ValueError(f"{source} decoded to None")

        arr = np.asarray(rgb)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.ndim != 3:
            raise ValueError(f"{source} must be HxWxC, got shape={arr.shape}")

        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] != 3:
            raise ValueError(f"{source} must have 1/3/4 channels, got shape={arr.shape}")

        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(arr)


class HabitatSimulatorClient(SimulatorClient):
    """Client-side Habitat driver for the live Enactive dashboard/deploy entrypoint."""

    name = "habitat"
    deliver_stop_response = True
    capabilities = SimulatorClientCapabilities(camera_pitch_control=True)

    def __init__(
        self,
        config_path: str,
        num_episodes: int = 10,
        camera_height: float = 0.88,
        max_act_calls: int = 200,
        habitat_root: str = "benchmarks/Habitat-Navigation-Benchmark",
        eval_split: str | None = None,
        success_distance: float | None = None,
        sim_gpu: int | None = None,
        save_video: bool = False,
        video_base_dir: str = "",
        video_fps: int = 6,
        task_type: str = "vln",
        action_execute_horizon: int | None = None,
    ):
        self.config_path = config_path
        self.num_eps = num_episodes
        self.camera_height = float(camera_height)
        self.max_act_calls = max_act_calls
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("Habitat action_execute_horizon must be positive")
        self.repo_root = Path.cwd()
        self.habitat_root = Path(habitat_root) if habitat_root else None
        self.init_look_down_steps = max(0, int(os.environ.get("ENACTIVE_HABITAT_INIT_LOOK_DOWN_STEPS", "2")))
        if eval_split is None:
            eval_split = os.environ.get("HABITAT_EVAL_SPLIT", "")
        self.eval_split = str(eval_split or "").strip()
        self.task_type = str(task_type or "vln").strip().lower()
        self.success_distance = (
            float(success_distance)
            if success_distance is not None
            else _optional_float_env("HABITAT_SUCCESS_DISTANCE")
        )
        self.sim_gpu = int(sim_gpu) if sim_gpu is not None else _optional_int_env("HABITAT_SIM_GPU")
        self.look_down_step_deg = float(os.environ.get("ENACTIVE_HABITAT_LOOK_DOWN_STEP_DEG", "15.0"))
        self.save_video = bool(save_video)
        raw_video_base_dir = Path(video_base_dir).expanduser() if str(video_base_dir).strip() else None
        if raw_video_base_dir is not None and not raw_video_base_dir.is_absolute():
            raw_video_base_dir = (self.repo_root / raw_video_base_dir).resolve()
        self.video_base_dir = raw_video_base_dir
        self.video_fps = int(video_fps)
        self._camera_pitch_deg = 0.0
        self._env = None
        self._obs = None
        self._instr = ""
        self._base_eid = ""
        self._eid = ""
        self._scene = ""
        self._reset_rev = 0
        self._instr_provider = None
        self._instr_rev = -1
        self._calls = 0
        self._done = False
        self._specs: list[EpisodeSpec] = []
        self._reference_path_gps: list[list[float]] | None = None
        self._vis_frames: list[np.ndarray] = []
        self._video_flushed = True
        self._last_video_path: str | None = None
        self._last_action_trace: list[dict[str, Any]] = []
        self._client_trajectory_xyyaw: list[list[float]] = []

    def _ensure_env(self) -> None:
        if self._env is not None:
            return
        root = self.repo_root / self.habitat_root.expanduser() if self.habitat_root is not None else None
        raw_cfg = Path(self.config_path or DEFAULT_HABITAT_CONFIG).expanduser()
        cfg_path = self.repo_root / raw_cfg
        if root is not None and (not self.config_path or not cfg_path.is_file()):
            cfg_path = root / raw_cfg
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Habitat config does not exist: {cfg_path}")
        cfg_path = cfg_path.resolve()
        try:
            habitat, get_config = self._import_habitat()
        except ImportError as exc:
            raise RuntimeError(
                "Could not import Habitat. Follow the Habitat benchmark README "
                "to install Habitat-Lab and Habitat-Sim into the Enactive .venv."
            ) from exc
        if root is not None:
            os.chdir(root)
        cfg = get_config(str(cfg_path))
        self._configure_habitat_config(habitat, cfg)
        if "ENACTIVE_HABITAT_LOOK_DOWN_STEP_DEG" not in os.environ:
            self.look_down_step_deg = self._extract_tilt_angle(cfg, default=self.look_down_step_deg)
        self._env = habitat.Env(config=cfg)
        eps = list(getattr(self._env, "episodes", []))[: self.num_eps]
        for episode in eps:
            instruction = (
                getattr(getattr(episode, "instruction", None), "instruction_text", "")
                or "Move forward."
            )
            self._specs.append(
                EpisodeSpec(
                    episode_id=str(getattr(episode, "episode_id", "")),
                    instruction=str(instruction),
                    scene_id=str(getattr(episode, "scene_id", "")),
                    extra={
                        "reference_path_gps": _episode_reference_path_gps(episode),
                        "task_type": self.task_type,
                        "split": self.eval_split,
                        "backend": self.name,
                        "motion_yaw_tolerance_deg": 7.5,
                    },
                )
            )

    def episodes(self) -> list[EpisodeSpec]:
        self._ensure_env()
        return self._specs or [
            EpisodeSpec(
                "hab_0",
                "Move forward.",
                extra={
                    "task_type": self.task_type,
                    "split": self.eval_split,
                    "backend": self.name,
                },
            )
        ]

    def reset(self, spec: EpisodeSpec) -> None:
        self._ensure_env()
        self._select_episode(spec)
        self._flush_episode_video()
        self._obs = self._env.reset()
        self._set_episode_state(spec)
        self._reference_path_gps = _episode_reference_path_gps(
            getattr(self._env, "current_episode", None)
        )
        self._apply_initial_view()
        self._start_episode_video()

    def _select_episode(self, spec: EpisodeSpec) -> None:
        if self._env is None:
            return
        wanted_episode_id = str(spec.episode_id or "").strip()
        wanted_scene_id = str(spec.scene_id or "").strip()
        if not wanted_episode_id and not wanted_scene_id:
            return
        if wanted_episode_id == "hab_0" and not wanted_scene_id and not self._specs:
            return
        episodes = list(getattr(self._env, "episodes", []) or [])
        for episode in episodes:
            episode_id = str(getattr(episode, "episode_id", "") or "")
            scene_id = str(getattr(episode, "scene_id", "") or "")
            if wanted_episode_id and episode_id != wanted_episode_id:
                continue
            if wanted_scene_id and scene_id != wanted_scene_id:
                continue
            self._env.current_episode = episode
            return
        raise ValueError(
            f"Habitat episode not found for episode_id={wanted_episode_id!r}, scene_id={wanted_scene_id!r}"
        )

    def metrics(self) -> dict[str, Any]:
        if self._env is None:
            return {}
        getter = getattr(self._env, "get_metrics", None)
        if getter is None:
            return {}
        metrics = getter()
        out = dict(metrics) if isinstance(metrics, dict) else {}
        if self._reference_path_gps is not None:
            out.setdefault("reference_path_gps", self._reference_path_gps)
            out.setdefault("reference_path_xy_model", self._reference_path_gps)
        if self._last_action_trace:
            out["last_action_trace"] = list(self._last_action_trace)
        return out

    def termination_info(self) -> dict[str, Any]:
        metrics = self.metrics()
        success = _optional_float(metrics.pop("success", None))
        if success in (0.0, 1.0):
            metrics["success"] = bool(success)
        return to_jsonable(metrics, finite_floats=True)

    def _set_episode_state(self, spec: EpisodeSpec) -> None:
        episode = getattr(self._env, "current_episode", None)
        instruction = (
            getattr(getattr(episode, "instruction", None), "instruction_text", "")
            if episode is not None
            else ""
        ) or spec.instruction
        episode_id = str(getattr(episode, "episode_id", "") if episode is not None else "") or spec.episode_id
        scene_id = str(getattr(episode, "scene_id", "") if episode is not None else "") or spec.scene_id
        self._base_eid = episode_id
        self._instr = instruction
        self._eid = f"{episode_id}_scene_reset{self._reset_rev}" if self._reset_rev > 0 else episode_id
        self._scene = scene_id
        self._calls = 0
        self._done = False
        self._camera_pitch_deg = 0.0
        self._last_action_trace = []
        self._client_trajectory_xyyaw = []
        self._append_client_trajectory_pose()

    def scene_reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        self._ensure_env()
        self._flush_episode_video()
        previous_scene = self._scene
        episodes = list(getattr(self._env, "episodes", []) or [])
        current_id = self._base_eid or self._eid
        target_episode = None
        if previous_scene:
            scene_first_episode: dict[str, Any] = {}
            scene_order: list[str] = []
            for episode in episodes:
                scene_id = str(getattr(episode, "scene_id", "") or "")
                if not scene_id or scene_id in scene_first_episode:
                    continue
                scene_first_episode[scene_id] = episode
                scene_order.append(scene_id)
            if len(scene_order) > 1:
                try:
                    idx = scene_order.index(previous_scene)
                    target_scene = scene_order[(idx + 1) % len(scene_order)]
                except ValueError:
                    target_scene = next((s for s in scene_order if s != previous_scene), scene_order[0])
                target_episode = scene_first_episode.get(target_scene)
            if target_episode is None:
                for episode in episodes:
                    scene_id = str(getattr(episode, "scene_id", "") or "")
                    episode_id = str(getattr(episode, "episode_id", "") or "")
                    if scene_id and scene_id != previous_scene and episode_id != current_id:
                        target_episode = episode
                        break
        if target_episode is not None:
            self._env.current_episode = target_episode
        self._obs = self._env.reset()
        self._reset_rev += 1
        self._set_episode_state(spec)
        self._reference_path_gps = _episode_reference_path_gps(
            getattr(self._env, "current_episode", None)
        )
        self._apply_initial_view()
        self._start_episode_video()
        changed_scene = bool(previous_scene and self._scene and self._scene != previous_scene)
        return {
            "ok": True,
            "message": "scene switched and episode reset" if changed_scene else "episode reset; no different scene found",
            "scene_id": self._scene,
            "episode_id": self._eid,
            "changed_scene": changed_scene,
        }

    def _apply_initial_view(self) -> None:
        """Apply Habitat-only camera initialization before the first policy frame."""

        if self.init_look_down_steps <= 0:
            return
        if self._env is None:
            return
        for _ in range(self.init_look_down_steps):
            if getattr(self._env, "episode_over", False):
                self._done = True
                break
            try:
                self._obs = self._env.step(HABITAT_LOOK_DOWN)
                self._camera_pitch_deg += self.look_down_step_deg
            except Exception as exc:  # noqa: BLE001
                logger.warning("Habitat initial look_down failed; using reset frame: %s", exc)
                break

    def set_camera_pitch(self, pitch_deg: float) -> dict[str, Any]:
        self._ensure_env()
        allowed = (0.0, self.look_down_step_deg, self.look_down_step_deg * 2.0)
        target = min(allowed, key=lambda item: abs(item - float(pitch_deg)))
        step = self.look_down_step_deg if self.look_down_step_deg > 0 else 15.0
        current_steps = int(round(self._camera_pitch_deg / step))
        target_steps = int(round(target / step))
        delta_steps = target_steps - current_steps
        action = HABITAT_LOOK_DOWN if delta_steps > 0 else HABITAT_LOOK_UP
        for _ in range(abs(delta_steps)):
            if getattr(self._env, "episode_over", False):
                self._done = True
                break
            self._obs = self._env.step(action)
            self._camera_pitch_deg += step if action == HABITAT_LOOK_DOWN else -step
        self._camera_pitch_deg = float(max(0.0, min(self.look_down_step_deg * 2.0, self._camera_pitch_deg)))
        return {
            "ok": True,
            "message": f"camera pitch set to {self._camera_pitch_deg:.1f} deg",
            "camera_pitch_deg": self._camera_pitch_deg,
        }

    @staticmethod
    def _extract_tilt_angle(cfg: Any, *, default: float) -> float:
        def read_path(root: Any, path: tuple[str, ...]) -> Any:
            cur = root
            for key in path:
                if cur is None:
                    return None
                if isinstance(cur, dict):
                    cur = cur.get(key)
                elif hasattr(cur, "get"):
                    try:
                        cur = cur.get(key)
                    except Exception:
                        cur = getattr(cur, key, None)
                else:
                    cur = getattr(cur, key, None)
            return cur

        for path in (
            ("habitat", "simulator", "tilt_angle"),
            ("habitat", "simulator", "TILT_ANGLE"),
            ("SIMULATOR", "TILT_ANGLE"),
            ("simulator", "tilt_angle"),
        ):
            value = read_path(cfg, path)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        return float(default)

    def set_instruction_provider(self, getter) -> None:
        self._instr_provider = getter

    def _poll_instruction(self) -> None:
        if self._instr_provider is None:
            return
        text, rev = self._instr_provider()
        if rev != self._instr_rev:
            self._instr_rev = rev
            if rev > 0 and text:
                self._instr = str(text)
                base_eid = self._base_eid or self._eid or "habitat"
                self._eid = f"{base_eid}_cmd{rev}"
                self._calls = 0
                self._done = False

    def get_observation(self) -> dict[str, Any]:
        self._poll_instruction()
        obs = self._obs or {}
        sensor_keys = {
            "front": "rgb",
            "left": "rgb_left",
            "right": "rgb_right",
            "rear": "rgb_rear",
        }
        rgb_views = {}
        for view_name, sensor_key in sensor_keys.items():
            view = np.asarray(obs[sensor_key])
            if view.ndim == 3 and view.shape[-1] == 4:
                view = view[..., :3]
            rgb_views[view_name] = np.ascontiguousarray(view.astype(np.uint8))
        rgb = rgb_views["front"]
        gps = np.asarray(obs.get("gps", np.zeros(2, np.float32)), dtype=np.float32)
        compass = np.asarray(obs.get("compass", np.zeros(1, np.float32)), dtype=np.float32).reshape(-1)
        yaw_rad = float(compass[0]) if compass.size else 0.0
        model_x = float(gps[0]) if gps.size else 0.0
        model_y = -float(gps[1] if gps.size > 1 else 0.0)
        state_xyzyaw = [
            model_x,
            model_y,
            float(self.camera_height),
            float(np.degrees(yaw_rad)),
        ]
        out: dict[str, Any] = {
            "rgb": np.ascontiguousarray(rgb.astype(np.uint8)),
            "rgb_views": rgb_views,
            "gps": np.array([float(gps[0]), float(gps[1] if gps.size > 1 else 0.0)], dtype=np.float32),
            "yaw": np.float32(yaw_rad),
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "state_xyzyaw": state_xyzyaw,
            "camera_height": np.float32(self.camera_height),
            "camera_pitch_deg": np.float32(self._camera_pitch_deg),
            "instruction": self._instr,
            "episode_id": self._eid,
            "step_id": self._calls,
            "scene_id": self._scene,
            "task_type": self.task_type,
            "split": self.eval_split,
            "backend": self.name,
            "client_trajectory_xyyaw_m": list(self._client_trajectory_xyyaw),
        }
        if self._reference_path_gps is not None:
            out["reference_path_gps"] = self._reference_path_gps
            out["reference_path_xy_model"] = self._reference_path_gps
        if "depth" in obs:
            out["depth"] = np.ascontiguousarray(np.asarray(obs["depth"], np.float32))
        executed_actions = [
            int(item["action"])
            for item in self._last_action_trace
            if isinstance(item, dict) and item.get("action") is not None
        ]
        if executed_actions:
            out["executed_actions"] = executed_actions
        return out

    def _oracle_action_for_response(self, result: dict[str, Any]) -> int | None:
        episode = getattr(self._env, "current_episode", None)
        goal_world = _habitat_goal_world_from_gps(
            episode,
            result.get("oracle_goal_gps"),
        )
        if goal_world is None:
            raise ValueError("Habitat oracle response has an invalid oracle_goal_gps")
        try:
            from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Habitat oracle execution requires ShortestPathFollower"
            ) from exc
        radius = float(result.get("oracle_goal_radius", 0.35))
        follower = ShortestPathFollower(self._env.sim, radius, False)
        try:
            follower.mode = "geodesic_path"
        except Exception:  # noqa: BLE001
            pass
        action = follower.get_next_action(goal_world)
        if action is None or int(action) == STOP:
            return None
        return int(action)

    def apply_actions(self, result: dict[str, Any]) -> None:
        forward_fallback = False
        native_actions = None
        oracle_requested = (
            not bool(result.get("stop", False))
            and result.get("oracle_goal_gps") is not None
        )
        if oracle_requested:
            oracle_action = self._oracle_action_for_response(result)
            actions = [] if oracle_action is None else [oracle_action]
        elif bool(result.get("stop", False)):
            actions = [STOP]
        elif result.get("continuous_action") is not None:
            trajectory = canonical_response_to_trajectory(result, consumer="Habitat")
            trajectory_with_origin = np.concatenate(
                [np.zeros((1, 4), dtype=np.float32), trajectory],
                axis=0,
            )
            max_actions = int(result.get("chunk_execute_horizon", len(trajectory)))
            actions = trajectory_to_discrete_actions_close_to_goal(
                trajectory_with_origin,
                turn_angle_deg=15,
                yaw_unit="degree",
                positive_yaw_action=HabitatAdapter.positive_yaw_action,
                final_yaw_alignment_distance_m=0.25,
                max_actions=max_actions,
            )[:max_actions]
            native_actions = list(actions)
            if not actions:
                forward_fallback = True
                actions = [FORWARD]
        else:
            actions = list(result.get("actions", []))
        try:
            logger.info("HabitatActionConversion: %s", json.dumps({
                "decision_index": self._calls,
                "stop": bool(result.get("stop", False)),
                "native_actions": actions if native_actions is None else native_actions,
                "actions": actions,
                "forward_fallback": forward_fallback,
            }, separators=(",", ":")))
        except Exception:
            logger.warning("Unable to record Habitat action diagnostics", exc_info=True)
        self._last_action_trace = []
        if oracle_requested and not actions:
            self._last_action_trace.append(
                {
                    "oracle_goal_reached": True,
                    "oracle_goal_gps": list(result.get("oracle_goal_gps") or []),
                }
            )
        for action in actions:
            if getattr(self._env, "episode_over", False):
                self._done = True
                break
            action_id = int(action)
            self._obs = self._env.step(action_id)
            self._append_client_trajectory_pose()
            self._append_video_frame()
            metrics = self.metrics()
            self._last_action_trace.append(
                {
                    "action": action_id,
                    "oracle": bool(oracle_requested),
                    "distance_to_goal": _optional_float(metrics.get("distance_to_goal")),
                    "success": float(metrics.get("success", 0.0) or 0.0),
                    "spl": float(metrics.get("spl", 0.0) or 0.0),
                }
            )
            if action_id == HABITAT_LOOK_DOWN:
                self._camera_pitch_deg += self.look_down_step_deg
            elif action_id == HABITAT_LOOK_UP:
                self._camera_pitch_deg -= self.look_down_step_deg
            if action_id == STOP:
                self._done = True
                break
            if getattr(self._env, "episode_over", False):
                self._done = True
                break
        self._calls += 1
        if self._calls >= self.max_act_calls:
            self._done = True
        if self._done:
            self._flush_episode_video()

    def is_done(self) -> bool:
        return self._done

    def pose_xyyaw(self) -> tuple[float, float, float]:
        obs = self._obs or {}
        gps = np.asarray(obs.get("gps", np.zeros(2, np.float32)), dtype=np.float32).reshape(-1)
        compass = np.asarray(obs.get("compass", np.zeros(1, np.float32)), dtype=np.float32).reshape(-1)
        x = float(gps[0]) if gps.size else 0.0
        y_left = -float(gps[1]) if gps.size > 1 else 0.0
        yaw_deg = math.degrees(float(compass[0])) if compass.size else 0.0
        return (x, y_left, yaw_deg)

    def _append_client_trajectory_pose(self) -> None:
        pose = [float(value) for value in self.pose_xyyaw()]
        if self._client_trajectory_xyyaw:
            previous = np.asarray(self._client_trajectory_xyyaw[-1], dtype=np.float64)
            current = np.asarray(pose, dtype=np.float64)
            if np.allclose(previous, current, rtol=0.0, atol=1e-6):
                return
        self._client_trajectory_xyyaw.append(pose)

    def close(self) -> None:
        self._flush_episode_video()
        if self._env is not None:
            self._env.close()
            self._env = None

    def _configure_habitat_config(self, habitat_module: Any, cfg: Any) -> None:
        with habitat_module.config.read_write(cfg):
            if self.eval_split:
                cfg.habitat.dataset.split = self.eval_split
            create_renderer = os.getenv("HABITAT_CREATE_RENDERER", "").strip().lower()
            if create_renderer in {"1", "true", "yes", "on"}:
                cfg.habitat.simulator.create_renderer = True
            elif create_renderer in {"0", "false", "no", "off"}:
                cfg.habitat.simulator.create_renderer = False
            scene_light_setup = os.getenv("HABITAT_SCENE_LIGHT_SETUP", "").strip()
            if scene_light_setup:
                cfg.habitat.simulator.habitat_sim_v0.override_scene_light_defaults = True
                cfg.habitat.simulator.habitat_sim_v0.scene_light_setup = scene_light_setup
            if self.sim_gpu is not None:
                cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = int(self.sim_gpu)
            if self.success_distance is not None:
                cfg.habitat.task.measurements.success.success_distance = float(self.success_distance)
            agent_config = cfg.habitat.simulator.agents.main_agent
            front_sensor = agent_config.sim_sensors["rgb_sensor"]
            front_orientation = list(front_sensor.orientation)
            # Habitat looks along -Z; positive yaw about +Y turns left.
            for view_name, yaw_offset in (
                ("left", math.pi / 2.0),
                ("right", -math.pi / 2.0),
                ("rear", math.pi),
            ):
                sensor = deepcopy(front_sensor)
                OmegaConf.set_struct(sensor, False)
                sensor.uuid = f"rgb_{view_name}"
                sensor.orientation = [
                    float(front_orientation[0]),
                    float(front_orientation[1]) + yaw_offset,
                    float(front_orientation[2]),
                ]
                agent_config.sim_sensors[f"rgb_{view_name}_sensor"] = sensor
            if self.save_video:
                from habitat.config.default_structured_configs import (
                    CollisionsMeasurementConfig,
                    FogOfWarConfig,
                    TopDownMapMeasurementConfig,
                )

                cfg.habitat.task.measurements.update(
                    {
                        "top_down_map": TopDownMapMeasurementConfig(
                            map_padding=3,
                            map_resolution=1024,
                            draw_source=True,
                            draw_border=True,
                            draw_shortest_path=True,
                            draw_view_points=True,
                            draw_goal_positions=True,
                            draw_goal_aabbs=True,
                            fog_of_war=FogOfWarConfig(
                                draw=True,
                                visibility_dist=5.0,
                                fov=90,
                            ),
                        ),
                        "collisions": CollisionsMeasurementConfig(),
                    }
                )

    def _start_episode_video(self) -> None:
        self._vis_frames = []
        self._video_flushed = not self.save_video
        self._last_video_path = None

    def _append_video_frame(self) -> None:
        if not self.save_video or self._env is None or self._obs is None:
            return
        try:
            from habitat.utils.visualizations.utils import observations_to_image

            frame = observations_to_image(
                {"rgb": np.asarray(self._obs.get("rgb"))},
                self.metrics(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to render Habitat RL video frame: %s", exc)
            return
        self._vis_frames.append(np.ascontiguousarray(frame))

    def _flush_episode_video(self) -> None:
        if self._video_flushed or not self.save_video:
            return
        self._video_flushed = True
        if not self._vis_frames:
            return
        base_dir = self.video_base_dir or Path("outputs/rl/habitat")
        relative = episode_artifact_relative_path(
            task_type=self.task_type,
            split=self.eval_split,
            episode_id=self._eid or self._base_eid,
            instruction=self._instr,
            backend=self.name,
        )
        save_dir = Path(base_dir) / "vis" / (relative or Path("unscoped/episode"))
        save_dir.mkdir(parents=True, exist_ok=True)
        video_stem = _unique_video_stem(save_dir, "habitat_vis")
        try:
            self._write_video_frames(save_dir, video_stem)
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to write Habitat RL video: %s", exc)
            return
        self._last_video_path = str(save_dir / f"{video_stem}.mp4")
        self._vis_frames = []

    def _write_video_frames(self, save_dir: Path, video_stem: str) -> None:
        from habitat.utils.visualizations.utils import images_to_video

        images_to_video(
            self._vis_frames,
            str(save_dir),
            video_stem,
            fps=max(1, self.video_fps),
            quality=9,
        )

    def _import_habitat(self):
        """Import habitat-sim without letting repo-root ``habitat.py`` shadow it."""

        original_path = list(sys.path)
        repo_root = self.repo_root.resolve()

        def keep_path(entry: str) -> bool:
            if not entry:
                return False
            try:
                return Path(entry).resolve() != repo_root
            except OSError:
                return True

        try:
            sys.path = [entry for entry in sys.path if keep_path(entry)]
            import habitat
            from habitat.config.default import get_config
            return habitat, get_config
        finally:
            sys.path = original_path


def _episode_reference_path_gps(episode: Any) -> list[list[float]] | None:
    if episode is None:
        return None
    path = getattr(episode, "reference_path", None)
    start_position = getattr(episode, "start_position", None)
    start_rotation = getattr(episode, "start_rotation", None)
    if path is None or start_position is None or start_rotation is None:
        return None
    try:
        local_xyz = quat_inverse_rotate_xyzw(
            np.asarray(path, dtype=np.float64),
            np.asarray(start_rotation, dtype=np.float64),
            np.asarray(start_position, dtype=np.float64),
        )
    except (TypeError, ValueError):
        return None
    if local_xyz.ndim != 2 or local_xyz.shape[0] < 2 or local_xyz.shape[1] < 3:
        return None
    return habitat_local_xyz_to_model_xy(local_xyz).astype(float).tolist()


def _habitat_goal_world_from_gps(
    episode: Any,
    goal_gps: Any,
) -> np.ndarray | None:
    """Convert Habitat-native episode GPS [forward, right] to a world goal."""

    if episode is None or goal_gps is None:
        return None
    try:
        start_position = np.asarray(
            getattr(episode, "start_position", None), dtype=np.float64
        ).reshape(-1)
        start_rotation = np.asarray(
            getattr(episode, "start_rotation", None), dtype=np.float64
        ).reshape(-1)
        gps = np.asarray(goal_gps, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if start_position.size != 3 or start_rotation.size != 4 or gps.size < 2:
        return None
    if not (
        np.isfinite(start_position).all()
        and np.isfinite(start_rotation).all()
        and np.isfinite(gps[:2]).all()
    ):
        return None

    local_xyz = np.asarray([gps[1], 0.0, -gps[0]], dtype=np.float64)
    goal_world = start_position + quat_rotate_xyzw(local_xyz, start_rotation)

    # GPS is 2D. Recover the correct floor height from the nearest episode
    # reference/goal point so stair episodes do not target a vertical projection.
    candidates = list(getattr(episode, "reference_path", []) or [])
    for goal in getattr(episode, "goals", []) or []:
        position = goal.get("position") if isinstance(goal, dict) else getattr(goal, "position", None)
        if position is not None:
            candidates.append(position)
    valid_candidates = []
    for candidate in candidates:
        try:
            point = np.asarray(candidate, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if point.size == 3 and np.isfinite(point).all():
            valid_candidates.append(point)
    if valid_candidates:
        candidate_world = np.stack(valid_candidates, axis=0)
        local_candidates = quat_inverse_rotate_xyzw(
            candidate_world,
            start_rotation,
            start_position,
        )
        candidate_gps = np.stack(
            [-local_candidates[:, 2], local_candidates[:, 0]],
            axis=1,
        )
        nearest = int(np.argmin(np.linalg.norm(candidate_gps - gps[None, :2], axis=1)))
        if float(np.linalg.norm(candidate_gps[nearest] - gps[:2])) < 3.0:
            goal_world[1] = candidate_world[nearest, 1]
    return goal_world.astype(np.float32)


def _optional_float_env(name: str) -> float | None:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return None
    return float(value)


def _optional_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_int_env(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return None
    return int(value)



def _unique_video_stem(save_dir: Path, episode: str) -> str:
    stem = _safe_path_part(episode)
    if not (save_dir / f"{stem}.mp4").exists():
        return stem
    index = 1
    while (save_dir / f"{stem}_{index}.mp4").exists():
        index += 1
    return f"{stem}_{index}"


def build_simulator_client(**options: Any) -> HabitatSimulatorClient:
    """Build the Habitat client from shared deploy options owned by this backend."""

    return HabitatSimulatorClient(
        config_path=str(options.get("habitat_config", "")),
        num_episodes=int(options.get("num_episodes", 10)),
        camera_height=float(options.get("camera_height", 0.88)),
        max_act_calls=int(options.get("max_act_calls", 200)),
        habitat_root=str(options.get("habitat_root", "benchmarks/Habitat-Navigation-Benchmark")),
        eval_split=options.get("eval_split"),
        save_video=bool(options.get("save_video", False)),
        video_base_dir=str(options.get("video_base_dir", "")),
        task_type=str(options.get("task_type", "vln")),
        action_execute_horizon=(
            int(options["action_execute_horizon"])
            if options.get("action_execute_horizon") is not None
            else None
        ),
    )
