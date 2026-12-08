from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from enactive.core.common.action_representation import normalize_navigation_action_representation
from enactive.runtime.simulator.base import SimulatorObservation

from .evtbench_replay_teacher import EVTBENCH_REPLAY_TEACHER_LABEL_MODE
from .recovery_policy import ObjectNavRecoveryPolicy, TrackingRecoveryPolicy


DAGGER_CONFIG_SCHEMA = "enactive_dagger_config"
DAGGER_CONFIG_VERSION = 4
DAGGER_EVTBENCH_BACKWARD_RECOVERY_ENV = "ENACTIVE_DAGGER_EVTBENCH_BACKWARD_RECOVERY"
DAGGER_MODES = ("hard_failure", "classic", "hg", "gt_dense")
_TEACHER_LABEL_MODES = frozenset(
    {
        "reference_path",
        "habitat_replay",
        EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
        "hm3d_navmesh_objectnav_v1",
        "ovon_navmesh_objectnav_v1",
    }
)
_DATASET_FORMATS = frozenset({"jsonl", "auto", "both", "map", "sharded"})
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def is_gt_dense_mode(mode: str) -> bool:
    """Single authority for gt_dense-mode detection (teacher, collector, export)."""
    return str(mode or "").strip().lower() == "gt_dense"


def evtbench_backward_recovery_from_env(environ: Mapping[str, str]) -> bool:
    return environ.get(DAGGER_EVTBENCH_BACKWARD_RECOVERY_ENV, "1").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DaggerConfig:
    enabled: bool = False
    output_dir: Path = Path("_dagger")
    every_n: int = 1
    near_goal_m: float = 1.0
    collision_stagnation_steps: int = 1
    # Which derived discrete label increases the model-frame yaw coordinate.
    # Habitat executes these labels; continuous backends retain them only for
    # DAgger diagnostics/auxiliary supervision. Adapters first convert
    # observations into Enactive training coordinates (+y/+yaw = physical left).
    positive_yaw_action: int = 2
    # Phase budgets in METERS so one config means the same thing on every sim
    # (Habitat hold 6 steps x 0.25 m ~= 1.5 m; rejoin 80 steps x 0.25 m ~= 20 m).
    orchestration_hold_distance_m: float = 1.5
    orchestration_rejoin_max_distance_m: float = 20.0
    # Server-mode stop-at-final: when the oracle has driven the agent inside
    # this radius of the episode goal, emit STOP with an oracle_stop_label=1
    # teacher sample. Only active during oracle-driven collection
    # (execute_corrections + rejoin/hold/gt_dense), never plain eval.
    stop_at_final: bool = True
    stop_at_final_radius_m: float = 1.0
    # Terminal rescue for corrections-enabled collection: after
    # max_correction_cycles rejoin cycles (or a wrongful student STOP far from
    # the goal) the oracle escorts the episode to completion so collection
    # episodes end in success instead of burning budget in a tug-of-war.
    finish_escort: bool = True
    max_correction_cycles: int = 3
    # Escort also rescues a STUCK student (consecutive near-zero-movement
    # requests far from the goal). Catches the deterministic-policy failure
    # mode where the agent grinds against geometry: gt_path_error stays
    # CONSTANT, so the divergence trigger (which requires error GROWTH)
    # never fires.
    stuck_escort_steps: int = 6
    wall_stagnation_trigger_steps: int = 3
    execute_corrections: bool = False
    single_step_student: bool = False
    nominal_execute_horizon: int = 8
    gt_divergence_delta_m: float = 0.08
    gt_divergence_abs_m: float = 0.35
    inverse_tail_actions: int = 3
    inverse_rejoin_steps: int = 24
    inverse_rejoin_lookahead_points: int = 3
    oracle_goal_radius_m: float = 0.35
    oracle_max_steps: int = 80
    oracle_rejoin_min_forward_m: float = 0.75
    target_path_length_m: float = 1.5
    # Train-target construction. habitat_replay requires a strictly validated
    # sensor-free shadow Habitat rollout on every non-STOP request.
    teacher_label_mode: str = "reference_path"
    replay_teacher_decel_zone_m: float = 1.5
    evtbench_backward_recovery: bool = True
    replay_teacher_config_path: Path | None = None
    replay_teacher_config_sha256: str = ""
    # Student keeps driving this many METERS of labeled drift after a failure
    # trigger before the oracle takes over — the drift states are the
    # highest-value DAgger samples, and a metric budget means the same drift
    # depth on every simulator (Habitat 0.25 m/step vs UE ~0.65 m/step). Deep
    # drift is safe now that finish-escort guarantees episode completion;
    # 2.0 m is the empirical sweet spot (deeper budgets make students freeze
    # rather than drift deeper — pe8 vs pe16 comparison, 2026-06-12).
    post_error_distance_m: float = 2.0
    dataset_format: str = "jsonl"
    demonstration_dataset: Path | None = None
    model_path: str = ""
    prompt_path: str = ""
    trajectory_representation: str = ""
    action_norm_mode: str = ""
    dagger_mode: str = "hard_failure"
    beta: float | None = None
    action_horizon: int = 16
    valid_action_dim: int = 4
    tracking_recovery: TrackingRecoveryPolicy = field(default_factory=TrackingRecoveryPolicy)
    objectnav_recovery: ObjectNavRecoveryPolicy = field(default_factory=ObjectNavRecoveryPolicy)

    ovon_recovery: ObjectNavRecoveryPolicy = field(default_factory=lambda: ObjectNavRecoveryPolicy(
        max_corrections=5, wrong_stop_as_correction=True,
    ))

    @property
    def evtbench_backward_recovery_active(self) -> bool:
        return (
            self.enabled
            and self.teacher_label_mode == EVTBENCH_REPLAY_TEACHER_LABEL_MODE
            and self.evtbench_backward_recovery
        )

    def validate(self) -> "DaggerConfig":
        """Validate one complete backend-neutral DAgger authority."""

        for name, policy_type in (
            ("tracking_recovery", TrackingRecoveryPolicy),
            ("objectnav_recovery", ObjectNavRecoveryPolicy),
            ("ovon_recovery", ObjectNavRecoveryPolicy),
        ):
            policy = getattr(self, name)
            if not isinstance(policy, policy_type):
                raise ValueError(f"{name} must be a {policy_type.__name__}")
            policy.validate()

        bool_fields = {
            "enabled",
            "stop_at_final",
            "finish_escort",
            "execute_corrections",
            "single_step_student",
            "evtbench_backward_recovery",
        }
        positive_ints = {
            "every_n",
            "collision_stagnation_steps",
            "max_correction_cycles",
            "stuck_escort_steps",
            "wall_stagnation_trigger_steps",
            "inverse_tail_actions",
            "inverse_rejoin_lookahead_points",
            "oracle_max_steps",
            "action_horizon",
            "valid_action_dim",
            "nominal_execute_horizon",
        }
        nonnegative_ints = {
            "inverse_rejoin_steps",
        }
        positive_numbers = {
            "near_goal_m",
            "orchestration_rejoin_max_distance_m",
            "stop_at_final_radius_m",
            "gt_divergence_delta_m",
            "gt_divergence_abs_m",
            "oracle_goal_radius_m",
            "oracle_rejoin_min_forward_m",
            "target_path_length_m",
            "replay_teacher_decel_zone_m",
        }
        nonnegative_numbers = {
            "orchestration_hold_distance_m",
            "post_error_distance_m",
        }
        for name in bool_fields:
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in positive_ints | nonnegative_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            minimum = 0 if name in nonnegative_ints else 1
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
        for name in positive_numbers | nonnegative_numbers:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{name} must be a finite number")
            minimum_ok = number >= 0.0 if name in nonnegative_numbers else number > 0.0
            if not minimum_ok:
                qualifier = "non-negative" if name in nonnegative_numbers else "positive"
                raise ValueError(f"{name} must be {qualifier}")
        if self.positive_yaw_action not in {2, 3}:
            raise ValueError("positive_yaw_action must be 2 or 3")
        if self.beta is not None:
            if isinstance(self.beta, bool) or not isinstance(self.beta, (int, float)):
                raise ValueError("beta must be null or a finite number")
            if not math.isfinite(float(self.beta)) or not 0.0 <= float(self.beta) <= 1.0:
                raise ValueError("beta must be in [0, 1]")
        if self.dagger_mode not in DAGGER_MODES:
            raise ValueError(f"dagger_mode must be one of {list(DAGGER_MODES)}")
        if self.teacher_label_mode not in _TEACHER_LABEL_MODES:
            raise ValueError(
                f"teacher_label_mode must be one of {sorted(_TEACHER_LABEL_MODES)}"
            )
        replay_configured = self.replay_teacher_config_path is not None or bool(
            self.replay_teacher_config_sha256
        )
        if self.teacher_label_mode == EVTBENCH_REPLAY_TEACHER_LABEL_MODE:
            for name, expected in {
                "action_horizon": 16,
                "valid_action_dim": 4,
                "trajectory_representation": "step_delta",
                "target_path_length_m": 1.5,
            }.items():
                if getattr(self, name) != expected:
                    raise ValueError(f"evtbench_pose_replay requires {name}={expected!r}")
            if self.replay_teacher_config_path is None:
                raise ValueError(
                    "evtbench_pose_replay requires replay_teacher_config_path"
                )
            if _SHA256_PATTERN.fullmatch(self.replay_teacher_config_sha256) is None:
                raise ValueError(
                    "evtbench_pose_replay requires a lowercase replay teacher SHA-256 digest"
                )
        elif replay_configured:
            raise ValueError(
                "replay teacher config path/hash are only valid for evtbench_pose_replay"
            )
        if self.dataset_format not in _DATASET_FORMATS:
            raise ValueError(
                f"dataset_format must be one of {sorted(_DATASET_FORMATS)}"
            )
        if self.trajectory_representation not in {"step_delta", "chunk_anchor"}:
            raise ValueError(
                "trajectory_representation must be step_delta or chunk_anchor"
            )
        if self.nominal_execute_horizon > self.action_horizon:
            raise ValueError("nominal_execute_horizon must not exceed action_horizon")
        if not isinstance(self.output_dir, Path) or not str(self.output_dir).strip():
            raise ValueError("output_dir must be a non-empty path")
        if self.demonstration_dataset is not None and (
            not isinstance(self.demonstration_dataset, Path) or not str(self.demonstration_dataset).strip()
        ):
            raise ValueError("demonstration_dataset must be null or a non-empty path")
        for name in ("model_path", "prompt_path", "action_norm_mode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        values: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (TrackingRecoveryPolicy, ObjectNavRecoveryPolicy)):
                value = asdict(value)
            values[item.name] = str(value) if isinstance(value, Path) else value
        return {
            "schema": DAGGER_CONFIG_SCHEMA,
            "schema_version": DAGGER_CONFIG_VERSION,
            "config": values,
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "DaggerConfig":
        """Decode one strict, canonical DAgger configuration artifact.

        JSON's default decoder silently accepts duplicate object keys and
        non-finite constants.  Neither is suitable for a digest-pinned startup
        contract because two readers could assign different meaning to the
        same bytes.
        """

        if not isinstance(payload, bytes):
            raise ValueError("enactive_dagger_config artifact must be bytes")

        def object_from_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"enactive_dagger_config contains duplicate key {key!r}")
                result[key] = value
            return result

        def reject_constant(value: str) -> None:
            raise ValueError(f"enactive_dagger_config contains non-finite value {value}")

        try:
            text = payload.decode("utf-8")
            value = json.loads(
                text,
                object_pairs_hook=object_from_pairs,
                parse_constant=reject_constant,
            )
        except UnicodeDecodeError as exc:
            raise ValueError("enactive_dagger_config artifact must be UTF-8 JSON") from exc
        except json.JSONDecodeError as exc:
            raise ValueError("enactive_dagger_config artifact must contain valid JSON") from exc
        return cls.from_dict(value)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DaggerConfig":
        if not isinstance(value, dict):
            raise ValueError("enactive_dagger_config must be an object")
        expected_top = {"schema", "schema_version", "config"}
        if set(value) != expected_top:
            raise ValueError(
                "enactive_dagger_config fields differ: "
                f"missing={sorted(expected_top - set(value))} "
                f"unknown={sorted(set(value) - expected_top)}"
            )
        version = value.get("schema_version")
        if value.get("schema") != DAGGER_CONFIG_SCHEMA or version not in (3, DAGGER_CONFIG_VERSION):
            raise ValueError("unsupported enactive_dagger_config schema")
        raw = value.get("config")
        if not isinstance(raw, dict):
            raise ValueError("enactive_dagger_config.config must be an object")
        expected = {item.name for item in fields(cls)}
        if version == 3:
            expected.remove("evtbench_backward_recovery")
        if set(raw) != expected:
            raise ValueError(
                "DaggerConfig fields differ: "
                f"missing={sorted(expected - set(raw))} "
                f"unknown={sorted(set(raw) - expected)}"
            )
        typed = dict(raw)
        if version == 3:
            typed["evtbench_backward_recovery"] = False
        typed["tracking_recovery"] = TrackingRecoveryPolicy.from_dict(typed["tracking_recovery"])
        for name in ("objectnav_recovery", "ovon_recovery"):
            typed[name] = ObjectNavRecoveryPolicy.from_dict(typed[name])
        typed["trajectory_representation"] = normalize_navigation_action_representation(
            typed["trajectory_representation"],
        )
        for name in (
            "output_dir",
            "demonstration_dataset",
            "replay_teacher_config_path",
        ):
            item = typed[name]
            if item is not None:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{name} must be null or a non-empty path string")
                typed[name] = Path(item)
        return cls(**typed).validate()


def resolve_dagger_config_from_env(
    *,
    default_output_dir: Path,
    model_path: str,
    prompt_path: str,
    trajectory_representation: str,
    action_norm_mode: str,
    action_horizon: int,
    valid_action_dim: int,
    positive_yaw_action: int = 2,
    nominal_execute_horizon: int = 8,
    environ: Mapping[str, str] | None = None,
) -> DaggerConfig:
    """Resolve the one complete DAgger runtime contract.

    The policy server and launch-time artifact generator both use this
    function, so environment defaults cannot drift between them.
    """

    values = os.environ if environ is None else environ

    def env(name: str, default: str = "") -> str:
        return str(values.get(name, default))

    config_path = env("ENACTIVE_DAGGER_CONFIG_PATH").strip()
    config_sha256 = env("ENACTIVE_DAGGER_CONFIG_SHA256").strip()
    if config_path or config_sha256:
        if not config_path or not config_sha256:
            raise ValueError(
                "ENACTIVE_DAGGER_CONFIG_PATH and ENACTIVE_DAGGER_CONFIG_SHA256 must be set together"
            )
        return load_dagger_config_artifact(
            config_path,
            config_sha256,
            model_path=model_path,
            prompt_path=prompt_path,
            trajectory_representation=trajectory_representation,
            action_norm_mode=action_norm_mode,
            action_horizon=action_horizon,
            valid_action_dim=valid_action_dim,
            positive_yaw_action=positive_yaw_action,
            nominal_execute_horizon=nominal_execute_horizon,
        )

    enabled = env("ENACTIVE_DAGGER_COLLECT", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    raw_dir = env("ENACTIVE_DAGGER_DIR").strip()
    demo = env("ENACTIVE_DAGGER_DEMO_DATASET").strip()
    return DaggerConfig(
        enabled=enabled,
        output_dir=Path(raw_dir) if raw_dir else default_output_dir,
        every_n=max(1, int(env("ENACTIVE_DAGGER_EVERY_N", "1"))),
        near_goal_m=float(env("ENACTIVE_DAGGER_NEAR_GOAL_M", "1.0")),
        positive_yaw_action=int(positive_yaw_action),
        orchestration_hold_distance_m=float(env("ENACTIVE_DAGGER_HOLD_DISTANCE_M", "1.5")),
        orchestration_rejoin_max_distance_m=float(
            env("ENACTIVE_DAGGER_REJOIN_MAX_DISTANCE_M", "20.0")
        ),
        stop_at_final=env("ENACTIVE_DAGGER_ORACLE_STOP_AT_FINAL", "1").strip().lower()
        not in {"0", "false", "no", "off"},
        finish_escort=env("ENACTIVE_DAGGER_FINISH_ESCORT", "1").strip().lower()
        not in {"0", "false", "no", "off"},
        max_correction_cycles=int(env("ENACTIVE_DAGGER_MAX_CORRECTION_CYCLES", "3")),
        stuck_escort_steps=int(env("ENACTIVE_DAGGER_STUCK_ESCORT_STEPS", "6")),
        stop_at_final_radius_m=float(env("ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M", "1.0")),
        collision_stagnation_steps=int(env("ENACTIVE_DAGGER_COLLISION_STAGNATION_STEPS", "1")),
        wall_stagnation_trigger_steps=int(
            env("ENACTIVE_DAGGER_WALL_STAGNATION_TRIGGER_STEPS", "3")
        ),
        execute_corrections=env("ENACTIVE_DAGGER_EXECUTE_CORRECTIONS", "0").strip().lower()
        in {"1", "true", "yes", "on"},
        single_step_student=env("ENACTIVE_DAGGER_SINGLE_STEP_STUDENT", "0").strip().lower()
        in {"1", "true", "yes", "on"},
        nominal_execute_horizon=max(1, int(nominal_execute_horizon)),
        gt_divergence_delta_m=float(env("ENACTIVE_DAGGER_GT_DIVERGENCE_DELTA_M", "0.08")),
        gt_divergence_abs_m=float(env("ENACTIVE_DAGGER_GT_DIVERGENCE_ABS_M", "0.35")),
        inverse_tail_actions=max(
            1,
            int(
                env(
                    "ENACTIVE_DAGGER_INVERSE_TAIL_ACTIONS",
                    env("ENACTIVE_DAGGER_INVERSE_SUFFIX_ACTIONS", "3"),
                )
            ),
        ),
        inverse_rejoin_steps=max(0, int(env("ENACTIVE_DAGGER_INVERSE_REJOIN_STEPS", "24"))),
        inverse_rejoin_lookahead_points=max(
            1, int(env("ENACTIVE_DAGGER_INVERSE_REJOIN_LOOKAHEAD_POINTS", "3"))
        ),
        oracle_goal_radius_m=float(env("ENACTIVE_DAGGER_ORACLE_GOAL_RADIUS", "0.35")),
        oracle_max_steps=max(1, int(env("ENACTIVE_DAGGER_ORACLE_MAX_STEPS", "80"))),
        oracle_rejoin_min_forward_m=float(
            env("ENACTIVE_DAGGER_ORACLE_REJOIN_MIN_FORWARD_M", "0.75")
        ),
        target_path_length_m=float(env("ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M", "1.5")),
        teacher_label_mode=env(
            "ENACTIVE_DAGGER_TEACHER_LABEL_MODE", "reference_path"
        ).strip().lower(),
        evtbench_backward_recovery=evtbench_backward_recovery_from_env(values),
        replay_teacher_decel_zone_m=float(
            env("ENACTIVE_DAGGER_REPLAY_TEACHER_DECEL_ZONE_M", "1.5")
        ),
        replay_teacher_config_path=(
            Path(env("ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_PATH").strip())
            if env("ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_PATH").strip()
            else None
        ),
        replay_teacher_config_sha256=env(
            "ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_SHA256"
        ).strip(),
        post_error_distance_m=max(
            0.0, float(env("ENACTIVE_DAGGER_POST_ERROR_DISTANCE_M", "2.0"))
        ),
        dataset_format=env("ENACTIVE_DAGGER_DATASET_FORMAT", "jsonl").strip().lower()
        or "jsonl",
        demonstration_dataset=Path(demo) if demo else None,
        model_path=model_path,
        prompt_path=prompt_path,
        trajectory_representation=trajectory_representation,
        action_norm_mode=action_norm_mode,
        dagger_mode=env("ENACTIVE_DAGGER_MODE", "hard_failure").strip().lower()
        or "hard_failure",
        beta=(
            float(env("ENACTIVE_DAGGER_BETA"))
            if env("ENACTIVE_DAGGER_BETA").strip()
            else None
        ),
        action_horizon=int(action_horizon),
        valid_action_dim=int(valid_action_dim),
    ).validate()


def load_dagger_config_artifact(
    path: Path | str,
    expected_sha256: str,
    *,
    model_path: str,
    prompt_path: str,
    trajectory_representation: str,
    action_norm_mode: str,
    action_horizon: int,
    valid_action_dim: int,
    positive_yaw_action: int,
    nominal_execute_horizon: int,
) -> DaggerConfig:
    """Load one digest-pinned config and bind it to the active policy ABI."""

    artifact_path = Path(path).expanduser().resolve()
    digest = str(expected_sha256).strip()
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ValueError("DAgger config digest must be a lowercase SHA-256 digest")
    if not artifact_path.is_file():
        raise FileNotFoundError(f"DAgger config artifact does not exist: {artifact_path}")
    payload = artifact_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("DAgger config digest does not match artifact bytes")

    config = DaggerConfig.from_json_bytes(payload)
    if not config.enabled:
        raise ValueError("DAgger config artifact requires config.enabled=true")

    def resolved_runtime_path(value: str) -> Path:
        return Path(value).expanduser().resolve()

    expected = {
        "model_path": resolved_runtime_path(model_path),
        "prompt_path": resolved_runtime_path(prompt_path),
        "trajectory_representation": str(trajectory_representation),
        "action_norm_mode": str(action_norm_mode),
        "action_horizon": int(action_horizon),
        "valid_action_dim": int(valid_action_dim),
        "positive_yaw_action": int(positive_yaw_action),
        "nominal_execute_horizon": int(nominal_execute_horizon),
    }
    actual: dict[str, Any] = {
        "model_path": resolved_runtime_path(config.model_path),
        "prompt_path": resolved_runtime_path(config.prompt_path),
        "trajectory_representation": config.trajectory_representation,
        "action_norm_mode": config.action_norm_mode,
        "action_horizon": config.action_horizon,
        "valid_action_dim": config.valid_action_dim,
        "positive_yaw_action": config.positive_yaw_action,
        "nominal_execute_horizon": config.nominal_execute_horizon,
    }
    mismatches = [name for name, expected_value in expected.items() if actual[name] != expected_value]
    if mismatches:
        details = ", ".join(f"{name}: artifact={actual[name]!s} runtime={expected[name]!s}" for name in mismatches)
        raise ValueError(f"DAgger config does not match policy runtime: {details}")
    return config


@dataclass(frozen=True)
class DaggerLabel:
    teacher_action_chunk: np.ndarray
    execution_action_chunk: np.ndarray | None
    teacher_actions_discrete: list[int]
    failure_type: str
    oracle_stop_label: int
    correction_weight: float
    execute_actions_discrete: list[int] | None = None
    oracle_goal_gps: list[float] | None = None
    oracle_goal_progress_index: int | None = None
    post_error_student_steps: int | None = None
    intervene_flags: np.ndarray | None = None
    loss_weights: np.ndarray | None = None
    label_source: str = "heuristic"
    teacher_action_contract: dict[str, Any] | None = None
    execute_teacher: bool = False
    teacher_execute_horizon: int | None = None
    immediate_oracle_rejoin: bool = False
    record_disposition: Literal[
        "immediate", "stage_cycle", "commit_cycle", "discard_cycle"
    ] = "immediate"
    abort_episode: bool = False


@dataclass(frozen=True)
class DaggerPolicyOutput:
    """Policy output normalized before it enters the DAgger collector."""

    actions_discrete: list[int]
    wants_stop: bool = False
    raw_text: str = ""
    stop_reason: str = ""
    pred_endpoint_dist_m: Any = None
    action_chunk: np.ndarray | None = None
    action_chunk_discrete: np.ndarray | None = None


@dataclass(frozen=True)
class DaggerModelFeatures:
    """Model-side features needed to serialize a trainable correction sample."""

    debug_base_dir: Path
    raw_rgb_np: np.ndarray
    current_view_rgbs: Mapping[str, np.ndarray]
    current_frame_index: int
    understander_frames: Sequence[Any]
    instruction: str
    current_state: np.ndarray
    current_global: Any
    understander_indices: Any
    understander_states_xyzyaw: Any
    past_actions_key: np.ndarray
    past_actions_interp: torch.Tensor
    hist_token_text: str = ""
    summary_used: str = ""
    summary_active_after_step: str = ""


@dataclass(frozen=True)
class DaggerRolloutMetrics:
    """Closed-loop rollout metrics used by simulator-neutral teachers."""

    move_dist: float
    stagnation_count: int
    stop_gate_debug: dict[str, Any]
    gt_path_error_m: float | None = None
    gt_path_error_delta_m: float | None = None
    gt_progress_index: int | None = None
    consecutive_gt_divergence_count: int = 0
    divergent_action_tail: list[int] | None = None
    force_teacher_label: bool = False


@dataclass(frozen=True)
class DaggerStepContext:
    sim_obs: SimulatorObservation
    debug_base_dir: Path
    raw_rgb_np: np.ndarray
    current_view_rgbs: Mapping[str, np.ndarray]
    current_frame_index: int
    understander_frames: Sequence[Any]
    instruction: str
    current_state: np.ndarray
    current_global: Any
    understander_indices: Any
    understander_states_xyzyaw: Any
    past_actions_key: np.ndarray
    past_actions_interp: torch.Tensor
    hist_token_text: str
    summary_used: str
    summary_active_after_step: str
    raw_text: str
    actions_list: list[int]
    wants_stop: bool
    stop_reason: str
    pred_endpoint_dist_m: Any
    recon_traj_4d: np.ndarray | None
    recon_traj_4d_discrete: np.ndarray | None
    move_dist: float
    stagnation_count: int
    stop_gate_debug: dict[str, Any]
    gt_path_error_m: float | None = None
    gt_path_error_delta_m: float | None = None
    gt_progress_index: int | None = None
    consecutive_gt_divergence_count: int = 0
    divergent_action_tail: list[int] | None = None
    force_teacher_label: bool = False
