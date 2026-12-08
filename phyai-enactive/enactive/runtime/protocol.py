"""Shared runtime wire protocol between policy inference, clients, and simulators.

Owns backend-neutral observation/action-plan dataclasses, continuous/joint action
chunk wire contracts, and the canonical HTTP adapter so ``runtime/inference``
never depends on ``runtime/simulator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from enactive.core.common.artifacts import artifact_context_from_mapping
from enactive.core.common.json_utils import require_positive_int
from enactive.core.common.wire_io import decode_image, parse_numpy_field
from enactive.core.geometry.action import relative_action_to_trajectory


@dataclass
class SimulatorObservation:
    """Simulator-neutral observation consumed by the online Enactive server."""

    rgb: np.ndarray
    state_xyzyaw: np.ndarray
    instruction: str
    assignment_id: str = ""
    env_id: str = ""
    request_id: str = ""
    reset: bool = False
    step_id: int | None = None
    episode_id: str = ""
    scene_id: str = ""
    task_type: str = ""
    split: str = ""
    depth: np.ndarray | None = None
    client_trajectory_xyyaw: np.ndarray | None = None
    debug_output_path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    history_samples: list[dict[str, Any]] = field(default_factory=list)
    rgb_views: dict[str, np.ndarray] = field(default_factory=dict)
    proprio_state: np.ndarray | None = None


@dataclass
class ResetDecision:
    should_reset: bool
    reason: str = ""


@dataclass
class SimulatorActionPlan:
    """Backend-neutral action decision serialized by a simulator adapter."""

    wants_stop: bool
    discrete_actions: list[int] = field(default_factory=list)
    action_chunk: np.ndarray | None = None
    trajectory_representation: str = "step_delta"
    execute_horizon: int | None = None
    replan_required: bool = False
    action_transport: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def normalize_client_trajectory_xyyaw(value: Any) -> np.ndarray | None:
    """Validate the simulator-neutral client trajectory wire field."""

    if value is None:
        return None
    try:
        trajectory = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if (
        trajectory.ndim != 2
        or trajectory.shape[0] == 0
        or trajectory.shape[1] < 3
        or not np.all(np.isfinite(trajectory[:, :3]))
    ):
        return None
    return np.ascontiguousarray(trajectory[:, :3])



CONTINUOUS_SCHEMA_VERSION = 2
CONTINUOUS_ACTION_HORIZON = 16
CONTINUOUS_VALID_ACTION_DIM = 4
CONTINUOUS_DEFAULT_EXECUTE_HORIZON = 8
CONTINUOUS_EXECUTION_SEMANTICS = "canonical_relative_v1"
CONTINUOUS_ACTION_FORMAT = "relative_delta_xyzyaw"
CONTINUOUS_ACTION_UNIT = {"xyz": "m", "yaw": "deg"}
JOINT_EXECUTION_SEMANTICS = "joint_action_v1"
JOINT_ACTION_FORMAT = "joint"
REPLAN_ACK_CONTROL_PROTOCOL = "high_policy_replan_ack_v1"
CONTINUOUS_CLIENT_CAPABILITIES = {
    "action_transports": ["chunk"],
    "execution_semantics": [CONTINUOUS_EXECUTION_SEMANTICS],
    "control_protocols": [REPLAN_ACK_CONTROL_PROTOCOL],
}


def canonical_continuous_client_capabilities(
    *,
    execution_semantics: tuple[str, ...] | list[str] | None = None,
    chunk_execute_horizon: int | None = None,
) -> dict[str, Any]:
    """Describe the action transports and semantics a simulator client can execute."""

    capabilities = {
        **CONTINUOUS_CLIENT_CAPABILITIES,
        "action_transports": list(CONTINUOUS_CLIENT_CAPABILITIES["action_transports"]),
        "execution_semantics": list(
            execution_semantics
            if execution_semantics is not None
            else CONTINUOUS_CLIENT_CAPABILITIES["execution_semantics"]
        ),
        "control_protocols": list(CONTINUOUS_CLIENT_CAPABILITIES["control_protocols"]),
    }
    if chunk_execute_horizon is not None:
        capabilities["chunk_execute_horizon"] = require_positive_int(
            chunk_execute_horizon, field="client_capabilities.chunk_execute_horizon"
        )
    return capabilities


def default_chunk_execute_horizon(action_horizon: int) -> int:
    """Execute half of a model chunk before replanning, with a one-step floor."""

    horizon = int(action_horizon)
    if horizon <= 0:
        raise ValueError("action_horizon must be positive")
    return max(1, horizon // 2)


def resolve_client_chunk_execute_horizon(
    observation: dict[str, Any],
    *,
    action_horizon: int,
    default_execute_horizon: int | None = None,
) -> int:
    """Resolve a client override or the default half-chunk execution prefix.

    The policy still returns the complete model chunk. This only selects how
    much of that chunk the environment executes before the next observation.
    A client override takes precedence over the model-declared default. Without
    either declaration, execution uses half of the actual model chunk.
    """

    horizon = int(action_horizon)
    if horizon <= 0:
        raise ValueError("action_horizon must be positive")
    default = default_chunk_execute_horizon(horizon) if default_execute_horizon is None else int(default_execute_horizon)
    if not 1 <= default <= horizon:
        raise ValueError(f"default_execute_horizon must be between 1 and {horizon}")
    raw = observation if isinstance(observation, dict) else {}
    capabilities = raw.get("client_capabilities")
    if not isinstance(capabilities, dict):
        return default

    value = capabilities.get(
        "chunk_execute_horizon",
        default,
    )
    execute_horizon = require_positive_int(value, field="client_capabilities.chunk_execute_horizon")
    if execute_horizon > horizon:
        raise ValueError(
            f"client_capabilities.chunk_execute_horizon must be between 1 and {horizon}, got {execute_horizon}"
        )
    return execute_horizon


def client_supports_control_protocol(
    observation: dict[str, Any],
    protocol: str,
) -> bool:
    """Whether a capability-aware client declares one control handshake."""

    raw = observation if isinstance(observation, dict) else {}
    capabilities = raw.get("client_capabilities")
    if not isinstance(capabilities, dict):
        return False
    value = capabilities.get("control_protocols")
    if isinstance(value, str):
        protocols = {value.strip().lower()}
    elif isinstance(value, (list, tuple, set)):
        protocols = {str(item).strip().lower() for item in value}
    else:
        return False
    return str(protocol).strip().lower() in protocols


def validate_segment_replan_capability(
    observation: dict[str, Any],
    *,
    scheduler: str,
) -> None:
    """Fail fast when segment scheduling is paired with a non-ACK client."""

    if str(scheduler).strip().lower() != "segment":
        return
    if not client_supports_control_protocol(
        observation,
        REPLAN_ACK_CONTROL_PROTOCOL,
    ):
        raise ValueError(
            "segment high-policy scheduling requires client capability "
            f"control_protocols to include {REPLAN_ACK_CONTROL_PROTOCOL!r}"
        )


def resolve_client_action_transport(
    observation: dict[str, Any],
    *,
    default_transport: str,
    supported_transports: tuple[str, ...] | list[str] | set[str],
    required_transport: str | None = None,
) -> str:
    """Negotiate an explicitly advertised transport and its execution semantics."""

    supported = tuple(str(item).strip().lower() for item in supported_transports)
    default = str(default_transport).strip().lower()
    if default not in supported:
        raise ValueError(
            f"default action transport {default!r} is not in supported transports {supported!r}"
        )

    required = str(required_transport or "").strip().lower() or None
    if required is not None and required not in supported:
        raise ValueError(
            f"required action transport {required!r} is not supported; available={supported!r}"
        )

    raw = observation if isinstance(observation, dict) else {}
    capabilities = raw.get("client_capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError("observation.client_capabilities must be an object declaring action transport and execution semantics")

    advertised_value = capabilities.get("action_transports")
    if isinstance(advertised_value, str):
        advertised = [advertised_value.strip().lower()]
    elif isinstance(advertised_value, (list, tuple)):
        advertised = [str(item).strip().lower() for item in advertised_value]
    else:
        raise ValueError("client_capabilities.action_transports must be a string or list")
    advertised = [item for item in advertised if item]
    if not advertised:
        raise ValueError("client_capabilities.action_transports must not be empty")

    if required is not None:
        if required not in advertised:
            raise ValueError(
                f"client does not advertise required action transport {required!r}; "
                f"advertised={advertised!r}"
            )
        selected = required
    else:
        selected = next((item for item in advertised if item in supported), "")
        if not selected:
            raise ValueError(
                f"client and server have no common action transport; "
                f"client={advertised!r} server={supported!r}"
            )

    if selected == "chunk":
        semantics = capabilities.get("execution_semantics")
        if isinstance(semantics, str):
            normalized_semantics = {semantics}
        elif isinstance(semantics, (list, tuple, set)):
            normalized_semantics = {str(item) for item in semantics}
        else:
            normalized_semantics = set()
        if CONTINUOUS_EXECUTION_SEMANTICS not in normalized_semantics:
            raise ValueError(
                "chunk transport requires client capability execution_semantics to include "
                f"{CONTINUOUS_EXECUTION_SEMANTICS!r}"
            )
    return selected


def normalize_canonical_relative_chunk(
    value: Any,
    *,
    trajectory_representation: str,
    consumer: str,
) -> list[list[float]]:
    """Normalize a checkpoint-native h16 chunk to the canonical relative wire form."""

    try:
        chunk = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{consumer} continuous_action must be a numeric h16x4 array") from exc
    expected_shape = (CONTINUOUS_ACTION_HORIZON, CONTINUOUS_VALID_ACTION_DIM)
    if chunk.shape != expected_shape:
        raise ValueError(
            f"{consumer} continuous_action must have shape {expected_shape}, got {chunk.shape}"
        )
    if not np.isfinite(chunk).all():
        raise ValueError(f"{consumer} continuous_action must contain only finite values")

    representation = str(trajectory_representation).strip().lower()
    if representation == "chunk_anchor":
        previous = np.concatenate(
            [np.zeros((1, CONTINUOUS_VALID_ACTION_DIM), dtype=chunk.dtype), chunk[:-1]],
            axis=0,
        )
        global_delta = chunk[:, :3] - previous[:, :3]
        previous_yaw = np.deg2rad(previous[:, 3])
        cos_yaw = np.cos(previous_yaw)
        sin_yaw = np.sin(previous_yaw)
        local_x = global_delta[:, 0] * cos_yaw + global_delta[:, 1] * sin_yaw
        local_y = -global_delta[:, 0] * sin_yaw + global_delta[:, 1] * cos_yaw
        delta_yaw = (chunk[:, 3] - previous[:, 3] + 180.0) % 360.0 - 180.0
        chunk = np.column_stack([local_x, local_y, global_delta[:, 2], delta_yaw])
    elif representation != "step_delta":
        raise ValueError(
            f"{consumer} trajectory_representation must be 'step_delta' or 'chunk_anchor', "
            f"got {trajectory_representation!r}"
        )
    return [[float(item) for item in row] for row in chunk]


def validate_chunk_execute_horizon(value: Any, *, consumer: str) -> int:
    """Validate the prefix length without changing the full model chunk."""

    if value is None:
        return CONTINUOUS_DEFAULT_EXECUTE_HORIZON
    execute_horizon = require_positive_int(value, field=f"{consumer} chunk_execute_horizon")
    if execute_horizon > CONTINUOUS_ACTION_HORIZON:
        raise ValueError(
            f"{consumer} chunk_execute_horizon must be between 1 and "
            f"{CONTINUOUS_ACTION_HORIZON}, got {execute_horizon}"
        )
    return execute_horizon


def canonical_continuous_response_fields(
    value: Any,
    *,
    trajectory_representation: str,
    execute_horizon: Any,
    consumer: str,
) -> dict[str, Any]:
    """Build the backend-independent continuous action portion of a response."""

    chunk = normalize_canonical_relative_chunk(
        value,
        trajectory_representation=trajectory_representation,
        consumer=consumer,
    )
    return {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "action_horizon": CONTINUOUS_ACTION_HORIZON,
        "valid_action_dim": CONTINUOUS_VALID_ACTION_DIM,
        "execution_semantics": CONTINUOUS_EXECUTION_SEMANTICS,
        "action_format": CONTINUOUS_ACTION_FORMAT,
        "action_unit": dict(CONTINUOUS_ACTION_UNIT),
        "continuous_action": chunk,
        "chunk_execute_horizon": validate_chunk_execute_horizon(
            execute_horizon,
            consumer=consumer,
        ),
    }


def joint_action_response_fields(
    value: Any,
    *,
    execute_horizon: Any,
    consumer: str,
    reference_frame: str = "robot",
) -> dict[str, Any]:
    """Build a dimension-agnostic joint-action chunk response."""

    if reference_frame not in {"robot", "master"}:
        raise ValueError(f"{consumer} action_reference_frame must be robot or master")
    try:
        chunk = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{consumer} joint action must be a numeric 2D array") from exc
    if chunk.ndim != 2 or not chunk.shape[0] or not chunk.shape[1]:
        raise ValueError(f"{consumer} joint action must be non-empty [horizon, action_dim], got {chunk.shape}")
    if not np.all(np.isfinite(chunk)):
        raise ValueError(f"{consumer} joint action must contain only finite values")
    horizon = int(chunk.shape[0])
    resolved_execute = (
        horizon
        if execute_horizon is None
        else require_positive_int(execute_horizon, field=f"{consumer} chunk_execute_horizon")
    )
    if resolved_execute > horizon:
        raise ValueError(
            f"{consumer} chunk_execute_horizon must be between 1 and {horizon}, got {resolved_execute}"
        )
    return {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "action_horizon": horizon,
        "valid_action_dim": int(chunk.shape[1]),
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_reference_frame": reference_frame,
        "action_unit": {},
        "continuous_action": chunk.tolist(),
        "chunk_execute_horizon": resolved_execute,
    }


def canonical_response_to_trajectory(response: dict[str, Any], *, consumer: str) -> np.ndarray:
    """Reconstruct the selected canonical chunk prefix as local cumulative poses."""

    required_fields = {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "action_horizon": CONTINUOUS_ACTION_HORIZON,
        "valid_action_dim": CONTINUOUS_VALID_ACTION_DIM,
        "execution_semantics": CONTINUOUS_EXECUTION_SEMANTICS,
        "action_format": CONTINUOUS_ACTION_FORMAT,
        "action_unit": CONTINUOUS_ACTION_UNIT,
    }
    for key, expected in required_fields.items():
        if response.get(key) != expected:
            raise ValueError(
                f"{consumer} requires {key}={expected!r}, got {response.get(key)!r}"
            )
    chunk = normalize_canonical_relative_chunk(
        response.get("continuous_action"),
        trajectory_representation="step_delta",
        consumer=consumer,
    )
    execute_horizon = validate_chunk_execute_horizon(
        response.get("chunk_execute_horizon"),
        consumer=consumer,
    )
    return relative_action_to_trajectory(
        np.zeros(CONTINUOUS_VALID_ACTION_DIM, dtype=np.float32),
        np.asarray(chunk[:execute_horizon], dtype=np.float32),
        degree=True,
    )


CANONICAL_OBSERVATION_PROTOCOL = "enactive_canonical_observation_v1"


class CanonicalAdapter:
    """Simulator-independent HTTP payload adapter for the online policy server."""

    name = "canonical"
    action_transport = "chunk"
    supported_action_transports = ("chunk",)
    discretizes = False
    # The canonical server passes oracle_goal_gps through in model coordinates;
    # clients that can execute oracle goals translate it into their native API.
    supports_oracle_goal = True
    positive_yaw_action = 2

    def __init__(self, *, debug_dir_fallback: Path):
        self.debug_dir_fallback = Path(debug_dir_fallback)

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        obs = req_data.get("observation", {}) if isinstance(req_data, dict) else {}
        if not isinstance(obs, dict):
            obs = {}

        state_xyzyaw = self._parse_state_xyzyaw(obs)
        rgb_views = self._parse_rgb_views(obs)
        rgb = rgb_views.get("front", rgb_views.get("base", next(iter(rgb_views.values()))))
        proprio_state = self._parse_proprio_state(obs)
        depth = self._parse_depth(obs)
        debug_path = str(req_data.get("debug_output_path", "")).strip() if isinstance(req_data, dict) else ""
        backend = str(obs.get("backend", "") or "")
        task_type, split, _ = artifact_context_from_mapping(
            obs,
            default_backend=backend or self.name,
        )
        raw = dict(obs)
        raw["state_xyzyaw"] = state_xyzyaw.astype(float).tolist()
        raw.setdefault("wire_protocol", CANONICAL_OBSERVATION_PROTOCOL)

        return SimulatorObservation(
            rgb=rgb,
            depth=depth,
            state_xyzyaw=state_xyzyaw,
            instruction=str(obs.get("instruction", "Move forward.") or "Move forward."),
            assignment_id=str(obs.get("assignment_id") or ""),
            env_id=str(obs.get("env_id") or ""),
            request_id=str(obs.get("request_id") or ""),
            reset=self._truthy(obs.get("reset", False)),
            step_id=self._opt_int(obs.get("step_id")),
            episode_id=str(obs.get("episode_id") or ""),
            scene_id=str(obs.get("scene_id", "") or ""),
            task_type=task_type,
            split=split,
            client_trajectory_xyyaw=normalize_client_trajectory_xyyaw(
                obs.get("client_trajectory_xyyaw_m")
            ),
            debug_output_path=Path(debug_path) if debug_path else self.debug_dir_fallback,
            raw=raw,
            history_samples=self._parse_history_samples(obs),
            rgb_views=rgb_views,
            proprio_state=proprio_state,
        )

    def parse_episode_end_trajectory(
        self,
        payload: dict[str, Any],
    ) -> np.ndarray | None:
        return normalize_client_trajectory_xyyaw(
            payload.get("client_trajectory_xyyaw_m")
        )

    def detect_reset(
        self,
        *,
        prev_episode_id: str | None,
        prev_instruction: str | None,
        prev_step_id: int | None,
        obs: SimulatorObservation,
    ) -> ResetDecision:
        if obs.reset:
            return ResetDecision(True, "client_reset_requested")

        episode_changed = (
            bool(obs.episode_id)
            and prev_episode_id is not None
            and obs.episode_id != prev_episode_id
        )
        step_restarted = obs.step_id == 0 and prev_step_id is not None and prev_step_id > 0
        if episode_changed:
            return ResetDecision(True, "episode_id_changed")
        if step_restarted:
            return ResetDecision(True, "step_id_restarted")
        return ResetDecision(False, "")

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        del trajectory, max_actions
        raise NotImplementedError(
            "Canonical online server returns continuous action chunks; client owns native execution."
        )

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        extra = dict(plan.extra)
        for key in (
            "stop",
            "actions",
            "replan_required",
            "trajectory",
            "continuous_action",
            "schema_version",
            "control_mode",
            "action_horizon",
            "valid_action_dim",
            "execution_semantics",
            "action_format",
            "action_unit",
            "chunk_execute_horizon",
            "oracle_goal_ue_cm",
        ):
            extra.pop(key, None)

        base_response = {
            "schema_version": CONTINUOUS_SCHEMA_VERSION,
            "control_mode": "continuous",
        }
        if plan.replan_required:
            if plan.wants_stop:
                raise ValueError("canonical replan control cannot also request STOP")
            for key in (
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            return {
                **base_response,
                "stop": False,
                "replan_required": True,
                **extra,
            }
        if plan.discrete_actions and not plan.wants_stop:
            raise ValueError(
                "canonical online server does not return discrete motion actions; "
                "provide a continuous action chunk"
            )
        if plan.wants_stop:
            for key in (
                "trajectory",
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                extra.pop(key, None)
            return {**base_response, "stop": True, **extra}

        control_event = extra.get("control_event")
        if isinstance(control_event, dict) and control_event.get("type") == "manipulation_primitive":
            return {
                **base_response,
                "control_mode": "manipulation_primitive",
                "stop": False,
                "actions": [],
                **extra,
            }

        if plan.action_chunk is not None:
            if str(plan.trajectory_representation).strip().lower() == "joint":
                joint_fields = joint_action_response_fields(
                    plan.action_chunk,
                    execute_horizon=plan.execute_horizon,
                    consumer="canonical",
                    reference_frame=extra.pop("action_reference_frame", "robot"),
                )
                return {**joint_fields, "stop": False, **extra}
            continuous_fields = canonical_continuous_response_fields(
                plan.action_chunk,
                trajectory_representation=str(plan.trajectory_representation or "step_delta"),
                execute_horizon=plan.execute_horizon,
                consumer="canonical",
            )
            return {**continuous_fields, "stop": False, **extra}

        if extra.get("oracle_goal_gps") is not None:
            return {**base_response, "stop": False, "actions": [], **extra}

        raise ValueError(
            "non-stop canonical response requires a continuous action chunk or oracle_goal_gps"
        )

    @classmethod
    def _parse_rgb(cls, obs: dict[str, Any]) -> np.ndarray:
        rgb_field = obs.get("rgb")
        if rgb_field is None:
            rgb_field = obs.get("image")
        if rgb_field is None:
            rgb_field = obs.get("rgb_front")
        if rgb_field is None:
            raise ValueError("observation must contain canonical rgb/image/rgb_front")
        if isinstance(rgb_field, str):
            rgb = decode_image(rgb_field)
        elif isinstance(rgb_field, dict) and "__numpy__" in rgb_field:
            rgb = parse_numpy_field(rgb_field, default=None)
        else:
            rgb = np.asarray(rgb_field)
        return cls._normalize_rgb_array(rgb, source="observation.rgb")

    @classmethod
    def _parse_rgb_views(cls, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        raw_views = obs.get("rgb_views")
        if not isinstance(raw_views, dict) or not raw_views:
            return {"base": cls._parse_rgb(obs)}
        views: dict[str, np.ndarray] = {}
        for name, value in raw_views.items():
            if isinstance(value, str):
                rgb = decode_image(value)
            elif isinstance(value, dict) and "__numpy__" in value:
                rgb = parse_numpy_field(value, default=None)
            else:
                rgb = np.asarray(value)
            views[str(name)] = cls._normalize_rgb_array(
                rgb,
                source=f"observation.rgb_views.{name}",
            )
        return views

    @staticmethod
    def _parse_proprio_state(obs: dict[str, Any]) -> np.ndarray | None:
        value = obs.get("proprio_state")
        if value is None:
            return None
        parsed = parse_numpy_field(value, default=None)
        if parsed is None:
            parsed = np.asarray(value)
        state = np.asarray(parsed, dtype=np.float32).reshape(-1)
        if not state.size or not np.all(np.isfinite(state)):
            raise ValueError("observation.proprio_state must contain finite values")
        return np.ascontiguousarray(state)

    @staticmethod
    def _parse_depth(obs: dict[str, Any]) -> np.ndarray | None:
        depth_field = obs.get("depth")
        if depth_field is None:
            return None
        if isinstance(depth_field, str):
            raise ValueError(
                "observation.depth must be a client-normalized numeric array in meters; "
                "encoded image strings are simulator-specific"
            )
        depth = (
            parse_numpy_field(depth_field, default=None)
            if isinstance(depth_field, dict)
            else np.asarray(depth_field)
        )
        if depth is None:
            raise ValueError("observation.depth could not be parsed as a numeric array")
        try:
            normalized = np.asarray(depth, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("observation.depth must contain finite numeric values") from exc
        if not np.all(np.isfinite(normalized)):
            raise ValueError("observation.depth must contain finite numeric values")
        return np.ascontiguousarray(normalized)

    @classmethod
    def _parse_history_samples(
        cls,
        obs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        raw_samples = obs.get("history_samples")
        if not isinstance(raw_samples, list):
            return []
        parsed: list[dict[str, Any]] = []
        for item in raw_samples:
            if not isinstance(item, dict):
                continue
            try:
                sample = {
                    "seq": cls._opt_int(item.get("seq")),
                    "timestamp_s": cls._opt_float(item.get("timestamp_s")),
                    "rgb": cls._parse_rgb(item),
                    "state_xyzyaw": cls._parse_state_xyzyaw(item),
                }
            except Exception:
                continue
            parsed.append(sample)
        parsed.sort(
            key=lambda sample: (
                float("inf") if sample.get("timestamp_s") is None else float(sample["timestamp_s"]),
                -1 if sample.get("seq") is None else int(sample["seq"]),
            )
        )
        return parsed

    @staticmethod
    def _parse_state_xyzyaw(obs: dict[str, Any]) -> np.ndarray:
        state_field = obs.get("state_xyzyaw")
        error = "observation.state_xyzyaw must be a finite [x, y, z, yaw_deg] vector"
        if state_field is None:
            raise ValueError(error)
        parsed = parse_numpy_field(state_field) if isinstance(state_field, dict) else state_field
        try:
            state = np.asarray(parsed, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(error) from exc
        if state.shape != (4,) or not np.all(np.isfinite(state)):
            raise ValueError(error)
        return np.ascontiguousarray(state)

    @staticmethod
    def _opt_int(value: Any) -> int | None:
        try:
            return int(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None

    @staticmethod
    def _opt_float(value: Any) -> float | None:
        try:
            return float(np.asarray(value).reshape(-1)[0]) if value is not None else None
        except Exception:
            return None

    @staticmethod
    def _truthy(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _normalize_rgb_array(rgb: Any, *, source: str) -> np.ndarray:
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
            if arr.size and float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
