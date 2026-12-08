"""Direct UE online-debugging HTTP adapter.

The direct UE C++ adapter POSTs ``/act`` with::

    {
      "observation": {
        "image": "<base64 PNG, RGB uint8>",
        "depth": "<base64 PNG, uint16, value = depth_mm>",   # optional
        "pos_xyz_cm": [x, y, z],          # UE world position, centimeters
        "yaw_deg": float,                 # UE world yaw, degrees
        "goal_xyz_cm": [x, y, z],         # pointnav goal, UE world cm (optional)
        "instruction": str,               # REQUIRED: episode-stable task text
        "episode_id": str,
        "scene_id": str,
        "step_id": int,
        "metrics": { ... }                # optional JSON-safe rollout metrics
      },
      "debug_output_path": str            # optional
    }

Instruction ownership mirrors Habitat: the CLIENT generates the instruction
text (for NavBench pointnav the C++ adapter ports
``navbench/tasks/pointnav.py:compute_geometry`` + the enactive prompt template and
renders ONCE per episode); this adapter only passes the text through. The
text MUST stay constant within an episode — the policy server treats an instruction
change as an episode boundary.

Coordinate conversion keeps parity with the previously deployed NavBench
bridge (``serve/enactive_server.py:ue_pose_cm_to_model_state`` on the NavBench
side): UE world is centimeters with +Y right / +yaw toward the right
(left-handed, Z-up), while the model state convention is meters with +y left /
+yaw toward the left, episode-relative::

    state_xyzyaw = [(x - ox) / 100, -(y - oy) / 100, (z - oz) / 100, -yaw_deg]

where ``(ox, oy, oz)`` is the agent position on the first request of the
episode. Direct UE execution is continuous: the server returns the complete h16
relative action chunk and a separate ``chunk_execute_horizon`` (normally 8,
or 1 in DAgger single-step mode). UE reconstructs that chunk with the same
canonical relative composition used by training: accumulated yaw rotates later
``dx/dy`` rows. This direct adapter intentionally does not execute DAgger oracle
responses; formal UE DAgger runs through the NavBench runner and its canonical
adapter. ``positive_yaw_action=2`` is retained only for derived labels and
diagnostics; it is not a UE execution primitive.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

import cv2
import numpy as np

from enactive.core.common.artifacts import artifact_context_from_mapping
import requests

from enactive.core.common.wire_io import decode_image, parse_numpy_field

from .base import (
    EpisodeSpec,
    NAVIGATION_RGB_VIEWS,
    ResetDecision,
    SimulatorActionPlan,
    SimulatorClient,
    SimulatorClientCapabilities,
    SimulatorObservation,
    merge_standard_metrics,
    normalize_client_trajectory_xyyaw,
)
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    canonical_continuous_response_fields,
)
logger = logging.getLogger("enactive_simulator.ue")


# Fallback only — the client is expected to send the instruction itself.
DEFAULT_INSTRUCTION = "Navigate forward and avoid obstacles."

_DIRECT_UE_ORACLE_FIELDS = (
    "oracle_goal_gps",
    "oracle_goal_ue_cm",
    "oracle_goal_progress_index",
    "oracle_goal_radius",
    "oracle_max_steps",
    "post_error_student_steps",
)
_DIRECT_UE_ORACLE_ERROR = (
    "direct UE online debugging does not support oracle rejoin; "
    "use `enactive dagger collect --simulator ue`"
)


def _reject_direct_ue_oracle(payload: dict[str, Any]) -> None:
    if any(payload.get(key) is not None for key in _DIRECT_UE_ORACLE_FIELDS):
        raise ValueError(_DIRECT_UE_ORACLE_ERROR)


def _decode_ue_depth_field(depth_field: Any) -> np.ndarray | None:
    """Normalize NavBench depth to float32 meters for the canonical wire format."""

    if depth_field is None:
        return None
    if isinstance(depth_field, str) and depth_field:
        try:
            blob = base64.b64decode(depth_field.split(",")[-1])
            raw = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception as exc:
            logger.warning("observation.depth failed to decode: %s", exc)
            return None
        if raw is None:
            logger.warning("observation.depth decoded to None")
            return None
        return np.ascontiguousarray(raw.astype(np.float32) / 1000.0)
    depth = parse_numpy_field(depth_field, default=None)
    return (
        None
        if depth is None
        else np.ascontiguousarray(np.asarray(depth, dtype=np.float32))
    )


def _load_standard_follower_yaw_tolerance_deg() -> float:
    """Read the yaw tolerance owned by the native NavBench standard follower."""
    follower_path = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/UE-Navigation-Benchmark/configs/benchmark/profiles/navbench-standard.json"
    )
    return float(json.loads(follower_path.read_text())["yaw_tolerance_deg"])


class UEAdapter:
    """Direct UE online-debugging adapter (see module docstring)."""

    name = "ue"
    action_transport = "chunk"
    supported_action_transports = ("chunk",)
    discretizes = False
    supports_oracle_goal = False
    # Derived label convention only; NavBench does not execute these ids.
    positive_yaw_action = 2

    def __init__(self, *, debug_dir_fallback: Path):
        self.debug_dir_fallback = Path(debug_dir_fallback)
        self._motion_yaw_tolerance_deg = _load_standard_follower_yaw_tolerance_deg()
        # Episode-scoped state: world origin of the current episode, plus
        # caches for episode-constant conversions (reference path, goal).
        self._episode_key: str | None = None
        self._last_step_id: int | None = None
        self._origin_pos_cm: np.ndarray | None = None
        self._reference_gps_cache: list | None = None
        self._goal_gps_cache: list | None = None

    # ------------------------------------------------------------------
    # SimulatorAdapter protocol
    # ------------------------------------------------------------------

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        obs = req_data.get("observation", {}) if isinstance(req_data, dict) else {}
        if not isinstance(obs, dict):
            obs = {}

        episode_id = str(obs.get("episode_id", "") or obs.get("task_id", "") or "")
        step_id = self._parse_optional_int(obs.get("step_id"))

        pos_cm = parse_numpy_field(obs.get("pos_xyz_cm"), default=np.zeros(3, dtype=np.float64))
        pos_cm = np.asarray(pos_cm, dtype=np.float64).reshape(-1)
        if pos_cm.size < 3:
            pos_cm = np.concatenate([pos_cm, np.zeros(3 - pos_cm.size)])
        yaw_field = parse_numpy_field(obs.get("yaw_deg"), default=np.zeros(1, dtype=np.float64))
        yaw_deg = float(np.asarray(yaw_field, dtype=np.float64).reshape(-1)[0])

        if self._is_new_episode(episode_id, step_id):
            self._origin_pos_cm = pos_cm.copy()
            self._reference_gps_cache = None
            self._goal_gps_cache = None
        self._episode_key = episode_id
        self._last_step_id = step_id
        if self._origin_pos_cm is None:
            self._origin_pos_cm = pos_cm.copy()

        rgb = self._parse_rgb(obs)
        depth = self._parse_depth(obs)
        state_xyzyaw = self._ue_pose_to_model_state(pos_cm, yaw_deg)

        instruction = str(obs.get("instruction", "") or "").strip()
        if not instruction:
            logger.warning(
                "UE request without instruction (episode_id=%s); the client owns "
                "instruction text — falling back to the default prompt.",
                episode_id,
            )
            instruction = DEFAULT_INSTRUCTION

        debug_path = str(req_data.get("debug_output_path", "")).strip() if isinstance(req_data, dict) else ""

        raw = {k: v for k, v in obs.items() if k not in ("image", "depth", "rgb")}
        raw["pos_xyz_cm"] = pos_cm.tolist()
        raw["yaw_deg"] = yaw_deg
        raw["backend"] = self.name
        raw["motion_yaw_tolerance_deg"] = self._motion_yaw_tolerance_deg
        raw["origin_pos_cm"] = self._origin_pos_cm.tolist()
        raw["metrics"] = self._normalize_metrics(obs, pos_cm, episode_id)
        task_type, split, _ = artifact_context_from_mapping(
            obs, default_backend=self.name
        )
        client_trajectory = self._normalize_client_trajectory(obs)

        return SimulatorObservation(
            rgb=rgb,
            depth=depth,
            state_xyzyaw=state_xyzyaw,
            instruction=instruction,
            step_id=step_id,
            episode_id=episode_id,
            scene_id=str(obs.get("scene_id", "") or ""),
            task_type=task_type,
            split=split,
            client_trajectory_xyyaw=client_trajectory,
            debug_output_path=Path(debug_path) if debug_path else self.debug_dir_fallback,
            raw=raw,
        )

    def detect_reset(
        self,
        *,
        prev_episode_id: str | None,
        prev_instruction: str | None,
        prev_step_id: int | None,
        obs: SimulatorObservation,
    ) -> ResetDecision:
        # NOTE: unlike Habitat, instruction change is deliberately NOT a reset
        # signal here — episode_id is the authoritative boundary, and a client
        # bug that varies the text mid-episode must not silently reset state.
        episode_changed = (
            bool(obs.episode_id) and prev_episode_id is not None and obs.episode_id != prev_episode_id
        )
        step_restarted = obs.step_id == 0 and prev_step_id is not None and prev_step_id > 0
        if episode_changed:
            return ResetDecision(True, "episode_id_changed")
        if step_restarted:
            return ResetDecision(True, "step_id_restarted")
        return ResetDecision(False, "")

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        del trajectory, max_actions
        raise NotImplementedError("UE/NavBench executes continuous action chunks; do not discretize them.")

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        extra = dict(plan.extra)
        _reject_direct_ue_oracle(extra)
        continuous_action = plan.action_chunk
        trajectory_representation = str(plan.trajectory_representation or "step_delta").strip().lower()
        chunk_execute_horizon = plan.execute_horizon

        # The adapter owns these wire fields; upstream code cannot weaken the
        # fixed NavBench action contract accidentally.
        for key in (
            "stop",
            "actions",
            "replan_required",
            "schema_version",
            "control_mode",
            "action_horizon",
            "valid_action_dim",
            "execution_semantics",
            "action_format",
            "action_unit",
            "continuous_action",
            "chunk_execute_horizon",
            "trajectory",
        ):
            extra.pop(key, None)

        stop = bool(plan.wants_stop)
        base_response: dict[str, Any] = {
            "schema_version": CONTINUOUS_SCHEMA_VERSION,
            "control_mode": "continuous",
            "stop": stop,
        }
        if plan.replan_required:
            if stop:
                raise ValueError("UE/NavBench replan control cannot also request STOP")
            return {
                **base_response,
                "replan_required": True,
                **extra,
            }
        if plan.discrete_actions and not stop:
            raise ValueError(
                "UE/NavBench does not accept discrete motion actions; provide an h16 action chunk"
            )
        if stop:
            # Confirmed STOP carries no executable path or discrete action alias.
            extra.pop("trajectory", None)
            return {**base_response, **extra}

        if continuous_action is not None:
            continuous_fields = canonical_continuous_response_fields(
                continuous_action,
                trajectory_representation=trajectory_representation,
                execute_horizon=chunk_execute_horizon,
                consumer="UE/NavBench",
            )
            return {
                **base_response,
                **continuous_fields,
                **extra,
            }

        raise ValueError(
            "non-stop UE/NavBench response requires a continuous_action chunk"
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_new_episode(self, episode_id: str, step_id: int | None) -> bool:
        if self._episode_key is None:
            return True
        if episode_id and episode_id != self._episode_key:
            return True
        if step_id == 0 and self._last_step_id is not None and self._last_step_id > 0:
            return True
        return False

    def _ue_pose_to_model_state(self, pos_cm: np.ndarray, yaw_deg: float) -> np.ndarray:
        origin = self._origin_pos_cm if self._origin_pos_cm is not None else pos_cm
        return np.array(
            [
                (pos_cm[0] - origin[0]) / 100.0,
                -(pos_cm[1] - origin[1]) / 100.0,
                (pos_cm[2] - origin[2]) / 100.0,
                -yaw_deg,
            ],
            dtype=np.float32,
        )

    def _normalize_client_trajectory(
        self, obs: dict[str, Any]
    ) -> np.ndarray | None:
        common = normalize_client_trajectory_xyyaw(
            obs.get("client_trajectory_xyyaw_m")
        )
        if common is not None:
            return common

        metrics = obs.get("metrics")
        if not isinstance(metrics, dict):
            return None
        return self._normalize_native_client_trajectory(
            metrics.get("actual_pose_trajectory_xyzyaw_cm_deg")
        )

    def parse_episode_end_trajectory(
        self, payload: dict[str, Any]
    ) -> np.ndarray | None:
        common = normalize_client_trajectory_xyyaw(
            payload.get("client_trajectory_xyyaw_m")
        )
        if common is not None:
            return common
        return self._normalize_native_client_trajectory(
            payload.get("actual_pose_trajectory_xyzyaw_cm_deg")
        )

    def _normalize_native_client_trajectory(
        self, native: Any
    ) -> np.ndarray | None:
        if native is None:
            return None
        try:
            rows = np.asarray(native, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if (
            rows.ndim != 2
            or rows.shape[0] == 0
            or rows.shape[1] < 4
            or not np.all(np.isfinite(rows[:, :4]))
        ):
            return None
        converted = [
            self._ue_pose_to_model_state(row[:3], float(row[3]))
            for row in rows
        ]
        return np.ascontiguousarray(
            [[float(row[0]), float(row[1]), float(row[3])] for row in converted],
            dtype=np.float32,
        )

    def _normalize_metrics(
        self, obs: dict[str, Any], pos_cm: np.ndarray, episode_id: str
    ) -> dict[str, Any]:
        """Translate UE-native facts into the standard DAgger metrics keys.

        - collision: UE reports physical events as ``execution_event`` (the
          outcome of executing the PREVIOUS action batch, sent with the next
          observation); ``type == "collision_blocked"`` is a collision.
        - distance_to_goal: derived from ``goal_xyz_cm`` vs current position,
          so the near-goal stop trigger works without the client reporting
          anything extra.
        - reference_path_gps: if a client supplies ``metrics.reference_path_xy_cm``
          (UE world cm), convert it into the model frame. The direct C++ adapter
          does not generate an A* reference path.
        """
        event = obs.get("execution_event")
        collision = None
        if isinstance(event, dict) and event.get("type"):
            collision = str(event.get("type")) == "collision_blocked"

        distance_to_goal = None
        goal_gps = None
        goal = parse_numpy_field(obs.get("goal_xyz_cm"), default=None)
        if goal is not None:
            goal = np.asarray(goal, dtype=np.float64).reshape(-1)
            if goal.size >= 2 and np.any(np.abs(goal[:2]) > 1e-9):
                distance_to_goal = (
                    float(np.hypot(goal[0] - pos_cm[0], goal[1] - pos_cm[1])) / 100.0
                )
                if self._origin_pos_cm is not None:
                    # Official goal in the model frame (same transform as
                    # state_xyzyaw) — stop-at-final targets it when the
                    # reference path is exhausted. Episode-constant -> cached.
                    if self._goal_gps_cache is None:
                        self._goal_gps_cache = [
                            (float(goal[0]) - self._origin_pos_cm[0]) / 100.0,
                            -(float(goal[1]) - self._origin_pos_cm[1]) / 100.0,
                        ]
                    goal_gps = self._goal_gps_cache

        metrics = obs.get("metrics") if isinstance(obs.get("metrics"), dict) else {}
        ref_cm = metrics.get("reference_path_xy_cm")
        if (
            ref_cm is not None
            and self._origin_pos_cm is not None
            and self._reference_gps_cache is None
        ):
            # Episode-constant: convert the (potentially hundreds-of-waypoint)
            # path once per episode, not on every request.
            ref = np.asarray(ref_cm, dtype=np.float64).reshape(-1, 2)
            if ref.shape[0] >= 2:
                self._reference_gps_cache = np.stack(
                    [
                        (ref[:, 0] - self._origin_pos_cm[0]) / 100.0,
                        -(ref[:, 1] - self._origin_pos_cm[1]) / 100.0,
                    ],
                    axis=1,
                ).tolist()
        reference_path_gps = self._reference_gps_cache

        return merge_standard_metrics(
            metrics,
            collision=collision,
            distance_to_goal=distance_to_goal,
            reference_path_gps=reference_path_gps,
            goal_gps=goal_gps,
        )

    def _parse_rgb(self, obs: dict[str, Any]) -> np.ndarray:
        image_field = obs.get("image")
        if isinstance(image_field, str) and image_field:
            rgb = decode_image(image_field)
            if rgb is None:
                raise ValueError("observation.image failed to decode")
            return np.ascontiguousarray(rgb)
        rgb_field = obs.get("rgb")
        if rgb_field is None:
            raise ValueError("rgb_missing")
        rgb = parse_numpy_field(rgb_field, default=None)
        if rgb is None:
            raise ValueError("observation.rgb failed to parse")
        arr = np.asarray(rgb)
        if arr.ndim == 1:
            raise ValueError(f"observation.rgb must be HxWx3, got shape={arr.shape}")
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return np.ascontiguousarray(arr.astype(np.uint8))

    @staticmethod
    def _parse_depth(obs: dict[str, Any]) -> np.ndarray | None:
        return _decode_ue_depth_field(obs.get("depth"))

    @staticmethod
    def _parse_optional_int(value: Any) -> int | None:
        try:
            return int(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None


class UESimulatorClient(SimulatorClient):
    """Client-side UE bridge driver for live Enactive deployment."""

    name = "ue"
    deliver_stop_response = True
    capabilities = SimulatorClientCapabilities(
        post_action_observation=True,
        episode_reset=True,
    )

    def __init__(
        self,
        instruction: str,
        ue_bridge_url: str,
        num_episodes: int = 1,
        max_act_calls: int = 300,
        timeout: float = 60.0,
        action_execute_horizon: int | None = None,
    ):
        self.instr = instruction
        self.bridge = ue_bridge_url.rstrip("/")
        self.num_eps = num_episodes
        self.max_act_calls = max_act_calls
        self.timeout = timeout
        self._motion_yaw_tolerance_deg = _load_standard_follower_yaw_tolerance_deg()
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("UE action_execute_horizon must be positive")
        self._origin = None
        self._canonical_origin_state: np.ndarray | None = None
        self._canonical_trajectory_start_index = 0
        self._last = None
        self._spec: EpisodeSpec | None = None
        self._calls = 0
        self._done = False
        self._instr_provider = None
        self._instr_rev = -1
        self._live_episode_id = ""
        self._bridge_sequence = 0
        self._last_bridge_control_ack: dict[str, Any] = {}
        self._termination: dict[str, Any] = {}
        self._dashboard_overhead_reset_pending = False
        self._preview_callback = None
        self._preview_sequence = 0
        self._preview_stop = Event()
        self._preview_thread: Thread | None = None
        self._preview_lock = Lock()
        self._reference_gps_cache: list | None = None
        self._goal_gps_cache: list | None = None
        self._client_env_id = f"ue-live-{uuid.uuid4().hex[:12]}"

    def episodes(self) -> list[EpisodeSpec]:
        return [
            EpisodeSpec(
                episode_id=f"ue_{i}",
                instruction=self.instr,
                scene_id="ue",
                extra={
                    "task_type": "realworld",
                    "split": "live",
                    "backend": self.name,
                },
            )
            for i in range(self.num_eps)
        ]

    def dashboard_initial_instruction(self) -> str:
        return self.instr

    def _fetch(self, *, wait_for_new: bool = False) -> dict[str, Any]:
        params = None
        if wait_for_new and self._bridge_sequence > 0:
            params = {"after": self._bridge_sequence}
        resp = requests.get(f"{self.bridge}/obs", params=params, timeout=self.timeout)
        resp.raise_for_status()
        obs = resp.json()
        sequence = obs.pop("_bridge_sequence", None)
        if sequence is not None:
            self._bridge_sequence = int(sequence)
        control_ack = obs.pop("_bridge_control_ack", None)
        if isinstance(control_ack, dict):
            self._last_bridge_control_ack = dict(control_ack)
        return obs

    def set_instruction_provider(self, getter) -> None:
        self._instr_provider = getter

    def set_live_preview_callback(self, callback) -> None:
        """Receive UE execution previews without advancing the inference stream."""

        with self._preview_lock:
            self._preview_callback = callback
            if callback is None:
                self._preview_stop.set()
                return
            if self._preview_thread is not None and self._preview_thread.is_alive():
                return
            self._preview_stop.clear()
            self._preview_thread = Thread(
                target=self._preview_loop,
                name="enactive-ue-live-preview",
                daemon=True,
            )
            self._preview_thread.start()

    def _preview_loop(self) -> None:
        while not self._preview_stop.is_set():
            try:
                response = requests.get(
                    f"{self.bridge}/preview",
                    params={"after": self._preview_sequence, "timeout": 2},
                    timeout=5,
                )
                if response.status_code == 204:
                    continue
                response.raise_for_status()
                preview = response.json()
                sequence = preview.pop("_bridge_preview_sequence", None)
                if sequence is not None:
                    self._preview_sequence = max(self._preview_sequence, int(sequence))
                preview_scene = str(preview.get("scene_id", "")).strip()
                current_scene = str((self._last or {}).get("scene_id", "")).strip()
                if preview_scene and current_scene and preview_scene != current_scene:
                    continue
                preview.setdefault("instruction", self.instr)
                preview.setdefault(
                    "episode_id",
                    self._live_episode_id
                    or str((self._last or {}).get("episode_id", "")),
                )
                preview.setdefault("scene_id", current_scene)
                preview["_dashboard_pose"] = list(self.preview_pose_xyyaw(preview))
                with self._preview_lock:
                    callback = self._preview_callback
                if callback is not None:
                    callback(preview)
            except Exception as exc:  # noqa: BLE001
                if self._preview_stop.wait(0.25):
                    break
                logger.debug("UE live preview poll failed: %s", exc)

    def preview_pose_xyyaw(self, preview: dict[str, Any]) -> tuple[float, float, float]:
        pos = preview.get("pos_xyz_cm")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            return (0.0, 0.0, 0.0)
        origin = getattr(self, "_origin", None)
        if origin is None:
            z = float(pos[2]) if len(pos) >= 3 else 0.0
            origin = (
                float(pos[0]),
                float(pos[1]),
                z,
                float(preview.get("yaw_deg", 0.0)),
            )
            self._origin = origin
        ox, oy, _, oyaw = origin
        return (
            (float(pos[0]) - ox) / 100.0,
            -(float(pos[1]) - oy) / 100.0,
            -(float(preview.get("yaw_deg", 0.0)) - oyaw),
        )

    def _poll_instruction(self) -> None:
        if self._instr_provider is None:
            return
        text, rev = self._instr_provider()
        if rev == self._instr_rev:
            return
        self._instr_rev = int(rev)
        if self._instr_rev <= 0 or not str(text).strip():
            return
        self.instr = str(text).strip()
        self._live_episode_id = f"ue_live_{self._instr_rev}"
        self._origin = None
        self._canonical_origin_state = None
        self._canonical_trajectory_start_index = 0
        self._last = None
        self._reset_model_caches()
        self._calls = 0
        self._done = False
        self._termination = {}
        self._dashboard_overhead_reset_pending = True

    def reset(self, spec: EpisodeSpec) -> None:
        response = requests.post(f"{self.bridge}/reset", timeout=self.timeout)
        response.raise_for_status()
        acknowledgement = response.json()
        if not isinstance(acknowledgement, dict) or acknowledgement.get("ok") is not True:
            raise RuntimeError("UE bridge did not acknowledge reset")
        self._bridge_sequence = 0
        self._last_bridge_control_ack = {}
        obs = self._fetch()
        self._origin = None
        self._canonical_origin_state = None
        self._canonical_trajectory_start_index = 0
        self._ensure_pose_origins(obs)
        self._reset_model_caches()
        self._last = obs
        self._spec = spec
        self._calls = 0
        self._done = False
        self._termination = {}
        self._dashboard_overhead_reset_pending = False

    def scene_reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        return self._run_scene_control(spec, endpoint="scene_reset", operation="scene_reset")

    def available_scenes(self) -> list[dict[str, str]]:
        try:
            resp = requests.get(f"{self.bridge}/scenes", timeout=self.timeout)
            resp.raise_for_status()
            scenes = resp.json().get("scenes", [])
        except Exception:
            return []
        return [
            {
                "task_id": str(scene.get("task_id", "")),
                "scene_id": str(scene.get("scene_id", "")),
                "scene_ref": str(scene.get("scene_ref", "")),
            }
            for scene in scenes
            if isinstance(scene, dict) and str(scene.get("task_id", "")).strip()
        ]

    def switch_scene(self, spec: EpisodeSpec, target_task_id: str) -> dict[str, Any]:
        return self._run_scene_control(
            spec,
            endpoint="switch_scene",
            operation="switch_scene",
            target_task_id=target_task_id,
        )

    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:
        return self._run_scene_control(spec, endpoint="episode_reset", operation="episode_reset")

    def _run_scene_control(
        self,
        spec: EpisodeSpec,
        *,
        endpoint: str,
        operation: str,
        target_task_id: str = "",
    ) -> dict[str, Any]:
        previous_scene_id = str((self._last or {}).get("scene_id", ""))
        try:
            payload = {"episode_id": spec.episode_id}
            if target_task_id:
                payload["target_task_id"] = str(target_task_id)
            resp = requests.post(
                f"{self.bridge}/{endpoint}",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            control = resp.json()
            request_id = str(control.get("request_id", "")).strip()
            if not request_id:
                raise ValueError(f"bridge {operation} response is missing request_id")
            baseline_sequence = int(control.get("observation_sequence", self._bridge_sequence))
            self._bridge_sequence = max(self._bridge_sequence, baseline_sequence)
            self._last_bridge_control_ack = {}
            deadline = time.monotonic() + self.timeout
            while True:
                obs = self._fetch(wait_for_new=True)
                ack_request_id = str(self._last_bridge_control_ack.get("request_id", ""))
                if ack_request_id == request_id:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for UE {operation} acknowledgement {request_id}"
                    )
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "message": f"UE {operation} failed: {exc}",
                "scene_id": previous_scene_id or spec.scene_id,
                "episode_id": spec.episode_id,
            }
        self._origin = None
        self._canonical_origin_state = None
        self._canonical_trajectory_start_index = 0
        self._ensure_pose_origins(obs)
        self._reset_model_caches()
        self._last = obs
        scene_id = str(obs.get("scene_id", "") or spec.scene_id or "ue")
        episode_id = str(obs.get("episode_id", "") or obs.get("task_id", "") or spec.episode_id)
        initial_point_xyz_cm = (
            [round(float(value), 3) for value in obs.get("pos_xyz_cm", [])[:3]]
            if isinstance(obs.get("pos_xyz_cm"), (list, tuple))
            else []
        )
        actual_task_id = str(obs.get("task_id", "") or obs.get("episode_id", ""))
        recovered = bool(
            operation == "switch_scene"
            and target_task_id
            and actual_task_id != target_task_id
        )
        self._spec = EpisodeSpec(episode_id=episode_id, instruction=spec.instruction, scene_id=scene_id, extra=spec.extra)
        self.instr = ""
        self._live_episode_id = ""
        if self._instr_provider is not None:
            _, revision = self._instr_provider()
            self._instr_rev = int(revision)
        self._calls = 0
        self._done = False
        self._termination = {}
        self._dashboard_overhead_reset_pending = False
        message = (
            f"UE reset episode: {scene_id}"
            if operation == "episode_reset"
            else f"UE switched scene: {previous_scene_id} -> {scene_id}"
            if previous_scene_id and scene_id != previous_scene_id
            else f"UE reloaded scene: {scene_id}"
        )
        if recovered:
            message = (
                f"UE switch_scene failed: requested {target_task_id}; "
                f"recovered to {actual_task_id or scene_id}"
            )
        return {
            "ok": not recovered,
            "recovered": recovered,
            "message": message,
            "scene_id": scene_id,
            "episode_id": episode_id,
            "initial_point_xyz_cm": initial_point_xyz_cm,
        }

    def _reset_model_caches(self) -> None:
        self._reference_gps_cache = None
        self._goal_gps_cache = None

    @staticmethod
    def _canonical_state(obs: dict[str, Any]) -> np.ndarray | None:
        state = parse_numpy_field(obs.get("state_xyzyaw"), default=None)
        if state is None:
            return None
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.size < 4 or not np.all(np.isfinite(state[:4])):
            return None
        return np.ascontiguousarray(state[:4], dtype=np.float64)

    def _ensure_pose_origins(self, obs: dict[str, Any]) -> None:
        """Initialize either unified or legacy UE coordinates from one observation."""

        canonical = self._canonical_state(obs)
        if canonical is not None and getattr(self, "_canonical_origin_state", None) is None:
            self._canonical_origin_state = canonical.copy()
            trajectory = normalize_client_trajectory_xyyaw(
                obs.get("client_trajectory_xyyaw_m")
            )
            self._canonical_trajectory_start_index = (
                max(0, int(trajectory.shape[0]) - 1)
                if trajectory is not None
                else 0
            )

        pos = parse_numpy_field(obs.get("pos_xyz_cm"), default=None)
        if pos is not None and getattr(self, "_origin", None) is None:
            pos = np.asarray(pos, dtype=np.float64).reshape(-1)
            if pos.size >= 3 and np.all(np.isfinite(pos[:3])):
                yaw = parse_numpy_field(
                    obs.get("yaw_deg"), default=np.zeros(1, dtype=np.float64)
                )
                yaw_deg = float(np.asarray(yaw, dtype=np.float64).reshape(-1)[0])
                self._origin = (
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    yaw_deg,
                )

        if (
            getattr(self, "_canonical_origin_state", None) is None
            and getattr(self, "_origin", None) is None
        ):
            raise ValueError(
                "UE observation requires canonical state_xyzyaw or legacy pos_xyz_cm"
            )

    def _ue_pose_to_model_state(self, obs: dict[str, Any]) -> np.ndarray:
        canonical = self._canonical_state(obs)
        if canonical is not None:
            # Unified UE already emits the canonical global model frame. The
            # server history owns instruction-relative translation/rotation.
            return np.ascontiguousarray(canonical, dtype=np.float32)

        pos_cm = parse_numpy_field(obs.get("pos_xyz_cm"), default=np.zeros(3, dtype=np.float64))
        pos_cm = np.asarray(pos_cm, dtype=np.float64).reshape(-1)
        if pos_cm.size < 3:
            pos_cm = np.concatenate([pos_cm, np.zeros(3 - pos_cm.size)])
        origin = self._origin
        if origin is None:
            origin = (float(pos_cm[0]), float(pos_cm[1]), float(pos_cm[2]), 0.0)
        yaw_field = parse_numpy_field(obs.get("yaw_deg"), default=np.zeros(1, dtype=np.float64))
        yaw_deg = float(np.asarray(yaw_field, dtype=np.float64).reshape(-1)[0])
        return np.array(
            [
                (float(pos_cm[0]) - float(origin[0])) / 100.0,
                -(float(pos_cm[1]) - float(origin[1])) / 100.0,
                (float(pos_cm[2]) - float(origin[2])) / 100.0,
                -yaw_deg,
            ],
            dtype=np.float32,
        )

    def _normalize_client_trajectory(self, obs: dict[str, Any]) -> np.ndarray | None:
        common = normalize_client_trajectory_xyyaw(
            obs.get("client_trajectory_xyyaw_m")
        )
        if common is not None:
            canonical = self._canonical_state(obs)
            origin = getattr(self, "_canonical_origin_state", None)
            if canonical is not None and origin is not None:
                start = max(
                    0,
                    int(getattr(self, "_canonical_trajectory_start_index", 0)),
                )
                if start >= common.shape[0]:
                    start = 0
                common = np.asarray(common[start:], dtype=np.float32).copy()
            return common
        metrics = obs.get("metrics")
        if not isinstance(metrics, dict):
            return None
        return self._normalize_native_client_trajectory(
            metrics.get("actual_pose_trajectory_xyzyaw_cm_deg")
        )

    def _normalize_native_client_trajectory(self, native: Any) -> np.ndarray | None:
        if native is None:
            return None
        try:
            rows = np.asarray(native, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if (
            rows.ndim != 2
            or rows.shape[0] == 0
            or rows.shape[1] < 4
            or not np.all(np.isfinite(rows[:, :4]))
        ):
            return None
        converted = []
        for row in rows:
            state = self._ue_pose_to_model_state(
                {
                    "pos_xyz_cm": row[:3],
                    "yaw_deg": float(row[3]),
                }
            )
            converted.append([float(state[0]), float(state[1]), float(state[3])])
        return np.ascontiguousarray(converted, dtype=np.float32)

    def _attach_model_frame_metrics(self, obs: dict[str, Any]) -> None:
        pos_cm = parse_numpy_field(obs.get("pos_xyz_cm"), default=None)
        if pos_cm is None:
            return
        pos_cm = np.asarray(pos_cm, dtype=np.float64).reshape(-1)
        if pos_cm.size < 2:
            return
        event = obs.get("execution_event")
        collision = None
        if isinstance(event, dict) and event.get("type"):
            collision = str(event.get("type")) == "collision_blocked"

        distance_to_goal = None
        goal_gps = None
        goal = parse_numpy_field(obs.get("goal_xyz_cm"), default=None)
        if goal is not None:
            goal = np.asarray(goal, dtype=np.float64).reshape(-1)
            if goal.size >= 2 and np.any(np.abs(goal[:2]) > 1e-9):
                distance_to_goal = (
                    float(np.hypot(goal[0] - pos_cm[0], goal[1] - pos_cm[1])) / 100.0
                )
                if self._origin is not None:
                    if self._goal_gps_cache is None:
                        self._goal_gps_cache = [
                            (float(goal[0]) - float(self._origin[0])) / 100.0,
                            -(float(goal[1]) - float(self._origin[1])) / 100.0,
                        ]
                    goal_gps = self._goal_gps_cache

        metrics = obs.get("metrics") if isinstance(obs.get("metrics"), dict) else {}
        reference_path_gps = None
        ref_cm = metrics.get("reference_path_xy_cm") if isinstance(metrics, dict) else None
        if (
            ref_cm is not None
            and self._origin is not None
            and self._reference_gps_cache is None
        ):
            ref = np.asarray(ref_cm, dtype=np.float64).reshape(-1, 2)
            if ref.shape[0] >= 2:
                self._reference_gps_cache = np.stack(
                    [
                        (ref[:, 0] - float(self._origin[0])) / 100.0,
                        -(ref[:, 1] - float(self._origin[1])) / 100.0,
                    ],
                    axis=1,
                ).tolist()
        reference_path_gps = self._reference_gps_cache

        normalized_metrics = merge_standard_metrics(
            metrics,
            collision=collision,
            distance_to_goal=distance_to_goal,
            reference_path_gps=reference_path_gps,
            goal_gps=goal_gps,
        )
        obs["metrics"] = normalized_metrics
        if reference_path_gps is not None:
            obs["reference_path_gps"] = reference_path_gps
        if goal_gps is not None:
            obs["goal_gps"] = goal_gps

    def get_observation(self) -> dict[str, Any]:
        self._poll_instruction()
        obs = self._last or self._fetch()
        canonical = self._canonical_state(obs)
        if (
            canonical is not None
            and getattr(self, "_canonical_origin_state", None) is None
        ) or (
            canonical is None
            and getattr(self, "_origin", None) is None
        ):
            self._ensure_pose_origins(obs)
            self._reset_model_caches()
        spec = self._spec or self.episodes()[0]
        extra = spec.extra if isinstance(spec.extra, dict) else {}
        out = dict(obs)
        if "rgb_views" not in out:
            native_views = {
                view: out[f"rgb_{view}"]
                for view in NAVIGATION_RGB_VIEWS
                if f"rgb_{view}" in out
            }
            if native_views:
                out["rgb_views"] = native_views
        if self._live_episode_id:
            out["episode_id"] = self._live_episode_id
        elif "episode_id" not in out or not out.get("episode_id"):
            out["episode_id"] = spec.episode_id
        episode_id = str(out.get("episode_id") or spec.episode_id)
        env_id = str(out.get("env_id") or "").strip()
        if not env_id:
            env_id = str(
                getattr(self, "_client_env_id", "")
                or f"ue-live-{uuid.uuid4().hex[:12]}"
            )
            self._client_env_id = env_id
            out["env_id"] = env_id
        assignment_id = str(out.get("assignment_id") or "").strip()
        if not assignment_id:
            out["assignment_id"] = f"{env_id}:{episode_id}"
        if "scene_id" not in out or not out.get("scene_id"):
            out["scene_id"] = spec.scene_id or "ue"
        if self._instr_provider is not None:
            out["step_id"] = self._calls
        elif "step_id" not in out:
            out["step_id"] = self._calls
        if self._instr_provider is not None:
            out["instruction"] = self.instr if self._instr_rev > 0 else ""
        elif "instruction" not in out or not out.get("instruction"):
            out["instruction"] = self.instr
        out.setdefault("task_type", str(extra.get("task_type") or "realworld"))
        out.setdefault("split", str(extra.get("split") or "live"))
        out.setdefault("backend", str(extra.get("backend") or self.name))
        out["motion_yaw_tolerance_deg"] = self._motion_yaw_tolerance_deg
        out["wire_protocol"] = CANONICAL_OBSERVATION_PROTOCOL
        out["reset"] = self._calls == 0
        out["state_xyzyaw"] = self._ue_pose_to_model_state(out).astype(float).tolist()
        trajectory = self._normalize_client_trajectory(out)
        if trajectory is not None:
            out["client_trajectory_xyyaw_m"] = trajectory.astype(float).tolist()
        self._attach_model_frame_metrics(out)
        return out

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        prepared = super().prepare_observation_for_act(obs)
        if "depth" in prepared:
            depth = _decode_ue_depth_field(prepared.get("depth"))
            if depth is None:
                prepared.pop("depth", None)
            else:
                prepared["depth"] = depth
        for key in tuple(prepared):
            if str(key).startswith("dashboard_"):
                prepared.pop(key, None)
        return prepared

    def apply_actions(self, result: dict[str, Any]) -> None:
        _reject_direct_ue_oracle(result)
        payload: dict[str, Any] = {
            "stop": bool(result.get("stop", False)),
        }
        if getattr(self, "_dashboard_overhead_reset_pending", False):
            payload["dashboard_overhead_reset"] = True
        for key in (
            "schema_version",
            "control_mode",
            "action_horizon",
            "valid_action_dim",
            "execution_semantics",
            "action_format",
            "action_unit",
            "continuous_action",
            "chunk_execute_horizon",
        ):
            if key in result:
                payload[key] = result[key]
        response = requests.post(f"{self.bridge}/act", json=payload, timeout=self.timeout)
        response.raise_for_status()
        if payload.get("dashboard_overhead_reset"):
            self._dashboard_overhead_reset_pending = False
        self._calls += 1
        if bool(result.get("stop", False)):
            self._done = True
            self._termination = {"reason": "model_stop"}
            return
        self._last = self._fetch(wait_for_new=True)
        if self._calls >= self.max_act_calls:
            self._done = True

    def handle_policy_error(self) -> None:
        hold = {
            "schema_version": 2,
            "control_mode": "continuous",
            "stop": False,
            "action_horizon": 16,
            "valid_action_dim": 4,
            "execution_semantics": "canonical_relative_v1",
            "continuous_action": [[0.0, 0.0, 0.0, 0.0] for _ in range(16)],
            "chunk_execute_horizon": 1,
            "idle_hold": True,
        }
        if getattr(self, "_dashboard_overhead_reset_pending", False):
            hold["dashboard_overhead_reset"] = True
        response = requests.post(f"{self.bridge}/act", json=hold, timeout=self.timeout)
        response.raise_for_status()
        if hold.get("dashboard_overhead_reset"):
            self._dashboard_overhead_reset_pending = False
        self._last = self._fetch(wait_for_new=True)

    def reset_episode_history(self) -> None:
        self._calls = 0
        self._done = False
        self._termination = {}

    def is_done(self) -> bool:
        return self._done

    def termination_info(self) -> dict[str, Any]:
        return dict(self._termination)

    def pose_xyyaw(self) -> tuple[float, float, float]:
        if not self._last:
            return (0.0, 0.0, 0.0)
        canonical = self._canonical_state(self._last)
        if canonical is not None:
            origin = getattr(self, "_canonical_origin_state", None)
            if origin is None:
                origin = canonical
            return (
                float(canonical[0] - origin[0]),
                float(canonical[1] - origin[1]),
                float(canonical[3] - origin[3]),
            )
        if not getattr(self, "_origin", None):
            return (0.0, 0.0, 0.0)
        pos = self._last["pos_xyz_cm"]
        ox, oy, _, oyaw = self._origin
        return (
            (float(pos[0]) - ox) / 100.0,
            -(float(pos[1]) - oy) / 100.0,
            -(float(self._last.get("yaw_deg", 0.0)) - oyaw),
        )

    def close(self) -> None:
        self._preview_stop.set()
        with self._preview_lock:
            self._preview_callback = None
            thread = self._preview_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


def build_simulator_client(**options: Any) -> UESimulatorClient:
    """Build the UE client from shared deploy options owned by this backend."""

    return UESimulatorClient(
        instruction=str(options.get("instruction") or "Move forward."),
        ue_bridge_url=str(options.get("ue_bridge_url", "http://127.0.0.1:8900")),
        num_episodes=int(options.get("num_episodes", 1)),
        max_act_calls=int(options.get("max_act_calls", 300)),
        timeout=float(options.get("timeout", 60.0)),
        action_execute_horizon=(
            int(options["action_execute_horizon"])
            if options.get("action_execute_horizon") is not None
            else None
        ),
    )
