"""Strict EVTBench pose-replay payload validation and canonical conversion."""

from __future__ import annotations

import hashlib
import copy
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from enactive.core.common.trajectory_ops import relative_deltas_to_absolute
from enactive.data.trajectory.sharded.transforms.pose import CanonicalSpatialTrajectoryTransform


EVTBENCH_REPLAY_TEACHER_CONFIG_SCHEMA = "evtbench_pose_replay_teacher_config_v1"
EVTBENCH_REPLAY_TEACHER_SCHEMA = "evtbench_pose_replay_teacher_v1"
EVTBENCH_REPLAY_TEACHER_LABEL_MODE = "evtbench_pose_replay"
EVTBENCH_REPLAY_TEACHER_SIMPLE_PID_VERSION = "2.0.1"
EVTBENCH_REPLAY_TEACHER_POSE_ALIGNMENT_ATOL = 1.0e-5
EVTBENCH_STT_NATIVE_CONTROL = {
    "ctrl_freq": 40.0,
    "longitudinal_speed": 15.0,
    "lateral_speed": 10.0,
    "angular_speed": 6.28,
}
EVTBENCH_STT_SPATIAL_TARGET_CONTRACT = {
    "version": "evtbench_stt_spatial_target_v1",
    "trajectory_representation": "step_delta",
    "action_horizon": 16,
    "valid_action_dim": 4,
    "translation_unit": "m",
    "yaw_unit": "deg",
    "sampling": "xy_arc_length",
    "target_path_length_m": 1.5,
    "decel_zone_m": 0.0,
    "nominal_control": dict(EVTBENCH_STT_NATIVE_CONTROL),
}
_NORMALIZED_CONTROL_ATOL = 1.0e-6

_CONFIG_KEYS = {
    "schema",
    "source_project",
    "source_commit",
    "teacher_type",
    "simple_pid_version",
    "action_horizon",
    "expected_distance_m",
    "decision_dt_s",
    "distance_pid",
    "angle_pid",
    "max_forward_action_normalized",
    "max_yaw_action_normalized",
    "perturbation_probability",
}
_PAYLOAD_KEYS = {
    "schema",
    "config_sha256",
    "episode_id",
    "source_step",
    "decision_dt_s",
    "action_horizon",
    "actions_normalized",
    "robot_poses_world",
    "action_diagnostics",
    "main_state_digest_before",
    "main_state_digest_after",
    "alignment",
    "simple_pid_version",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_exact_keys(value: Any, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if set(value) != keys:
        raise ValueError(
            f"{label} keys mismatch: expected {sorted(keys)}, got {sorted(value)}"
        )
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def load_evtbench_replay_teacher_config(
    path: str | Path,
) -> tuple[dict[str, Any], str]:
    config_path = Path(path).expanduser().resolve()
    raw = config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"EVTBench replay teacher config is invalid: {config_path}") from exc
    config = dict(_require_exact_keys(value, _CONFIG_KEYS, "EVTBench replay teacher config"))
    if config["schema"] != EVTBENCH_REPLAY_TEACHER_CONFIG_SCHEMA:
        raise ValueError("Unsupported EVTBench replay teacher config schema")
    expected = {
        "source_project": "OmTrackVLA",
        "source_commit": "fdd445ae3cc73e3d2289f1e0e664144bd6ea3ea0",
        "teacher_type": "pose_perturb_v2",
        "simple_pid_version": EVTBENCH_REPLAY_TEACHER_SIMPLE_PID_VERSION,
        "action_horizon": 16,
        "expected_distance_m": 1.5,
        "decision_dt_s": 0.1,
        "max_forward_action_normalized": 1.0,
        "max_yaw_action_normalized": 1.0,
        "perturbation_probability": 0.0,
    }
    for field, expected_value in expected.items():
        if config[field] != expected_value:
            raise ValueError(
                f"EVTBench replay teacher config {field} must be {expected_value!r}"
            )
    gains = {
        "distance_pid": {"kp": 5.0, "ki": 0.1, "kd": 0.05},
        "angle_pid": {
            "kp": 1.909859317102744,
            "ki": 0.01909859317102744,
            "kd": 0.0,
        },
    }
    for field, expected_gains in gains.items():
        actual = _require_exact_keys(config[field], {"kp", "ki", "kd"}, field)
        for name, expected_value in expected_gains.items():
            if _finite_number(actual[name], f"{field}.{name}") != expected_value:
                raise ValueError(
                    f"EVTBench replay teacher config {field}.{name} must be {expected_value}"
                )
    return config, digest


def evtbench_normalized_controls_to_spatial_target(
    actions_normalized: Any,
    *,
    control: Mapping[str, Any],
    decel_zone_m: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the STT spatial H16 target from native normalized PID controls.

    Native integration uses 1 / ctrl_freq, independently of the PID decision
    interval. Translate in the previous body frame, then accumulate yaw, as in
    the original STT nominal-pose preprocessing. The caller selects the sampling
    rule: collection uses replay_teacher_decel_zone_m (default 1.5), matching
    offline PID export. Zero retains uniform sampling for explicit conversion.
    """
    if not math.isfinite(decel_zone_m) or decel_zone_m < 0:
        raise ValueError("decel_zone_m must be finite and non-negative")
    if not isinstance(control, Mapping):
        raise ValueError("STT target requires native control metadata")
    for key, expected in EVTBENCH_STT_NATIVE_CONTROL.items():
        actual = _finite_number(control.get(key), f"native control.{key}")
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(f"STT spatial target requires native control.{key}={expected}")
    actions = np.asarray(actions_normalized, dtype=np.float64)
    if actions.shape != (16, 3) or not np.all(np.isfinite(actions)):
        raise ValueError("STT normalized controls must be finite with shape [16,3]")
    if np.any(np.abs(actions) > 1.0 + _NORMALIZED_CONTROL_ATOL):
        raise ValueError("STT normalized control is outside [-1,1]")
    if np.any(np.abs(actions[:, 1]) > 1.0e-9):
        raise ValueError("EVTBench pose replay teacher lateral actions must be zero")
    # Undoing the old float32 u * 0.1 encoding can exceed 1 by roundoff only.
    actions = np.clip(actions, -1.0, 1.0)
    deltas = np.zeros((16, 4), dtype=np.float64)
    dt = 1.0 / float(control["ctrl_freq"])
    deltas[:, 0] = actions[:, 0] * float(control["longitudinal_speed"]) * dt
    deltas[:, 1] = actions[:, 1] * float(control["lateral_speed"]) * dt
    deltas[:, 3] = np.rad2deg(actions[:, 2] * float(control["angular_speed"]) * dt)
    poses = np.concatenate([np.zeros((1, 4)), relative_deltas_to_absolute(deltas)])
    available_arc = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    if available_arc <= 1.0e-9:
        # XY arc length cannot parameterize a pure turn. Keep all H16 native
        # angular increments, including opposite turns whose net yaw is zero.
        chunk = deltas
    else:
        transform = CanonicalSpatialTrajectoryTransform(
            past_action_key=None,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=decel_zone_m,
        )
        chunk = transform({"action": poses})["action"]
    if chunk.shape != (16, 4) or not np.all(np.isfinite(chunk)):
        raise ValueError("STT spatial target must be finite with shape [16,4]")
    contract = copy.deepcopy(EVTBENCH_STT_SPATIAL_TARGET_CONTRACT)
    contract["decel_zone_m"] = decel_zone_m
    return chunk.astype(np.float32), contract


def canonicalize_evtbench_replay_teacher_payload(
    value: Any,
    *,
    expected_config_sha256: str,
    expected_episode_id: str,
    expected_source_step: int,
    action_horizon: int,
    control: Mapping[str, Any],
    decel_zone_m: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    payload = _require_exact_keys(value, _PAYLOAD_KEYS, "EVTBench replay teacher payload")
    if payload["schema"] != EVTBENCH_REPLAY_TEACHER_SCHEMA:
        raise ValueError("Unsupported EVTBench replay teacher payload schema")
    if not _SHA256.fullmatch(str(expected_config_sha256)):
        raise ValueError("Expected EVTBench replay teacher config hash is invalid")
    if payload["config_sha256"] != expected_config_sha256:
        raise ValueError("EVTBench replay teacher config hash mismatch")
    if str(payload["episode_id"]) != str(expected_episode_id):
        raise ValueError("EVTBench replay teacher episode identity mismatch")
    if isinstance(payload["source_step"], bool) or int(payload["source_step"]) != int(
        expected_source_step
    ):
        raise ValueError("EVTBench replay teacher source step mismatch")
    if payload["simple_pid_version"] != EVTBENCH_REPLAY_TEACHER_SIMPLE_PID_VERSION:
        raise ValueError("EVTBench replay teacher simple-pid version mismatch")
    if _finite_number(payload["decision_dt_s"], "decision_dt_s") != 0.1:
        raise ValueError("EVTBench replay teacher decision_dt_s must be 0.1")
    if isinstance(payload["action_horizon"], bool) or int(payload["action_horizon"]) != int(
        action_horizon
    ):
        raise ValueError("EVTBench replay teacher action horizon mismatch")
    if int(action_horizon) != 16:
        raise ValueError("EVTBench pose replay requires action_horizon=16")

    before = str(payload["main_state_digest_before"])
    after = str(payload["main_state_digest_after"])
    if not _SHA256.fullmatch(before) or before != after:
        raise ValueError("EVTBench replay teacher modified the main simulator state")
    alignment = _require_exact_keys(
        payload["alignment"],
        {"max_pose_error", "action_state_match"},
        "EVTBench replay teacher alignment",
    )
    pose_error = _finite_number(alignment["max_pose_error"], "alignment.max_pose_error")
    if (
        pose_error > EVTBENCH_REPLAY_TEACHER_POSE_ALIGNMENT_ATOL
        or alignment["action_state_match"] is not True
    ):
        raise ValueError("EVTBench replay teacher shadow/main alignment failed")

    actions = np.asarray(payload["actions_normalized"], dtype=np.float64)
    poses = np.asarray(payload["robot_poses_world"], dtype=np.float64)
    if actions.shape != (int(action_horizon), 3):
        raise ValueError(
            f"EVTBench replay teacher actions must have shape [{action_horizon},3], got {actions.shape}"
        )
    if poses.shape != (int(action_horizon) + 1, 4):
        raise ValueError(
            "EVTBench replay teacher poses must have shape "
            f"[{action_horizon + 1},4], got {poses.shape}"
        )
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(poses)):
        raise ValueError("EVTBench replay teacher actions and poses must be finite")
    diagnostics = payload["action_diagnostics"]
    if not isinstance(diagnostics, list) or len(diagnostics) != int(action_horizon):
        raise ValueError("EVTBench replay teacher diagnostics must align with H16")
    for index, item in enumerate(diagnostics):
        values = _require_exact_keys(
            item,
            {"distance_m", "yaw_error_rad"},
            f"action_diagnostics[{index}]",
        )
        _finite_number(values["distance_m"], f"action_diagnostics[{index}].distance_m")
        _finite_number(values["yaw_error_rad"], f"action_diagnostics[{index}].yaw_error_rad")

    chunk, target_contract = evtbench_normalized_controls_to_spatial_target(
        actions, control=control, decel_zone_m=decel_zone_m,
    )
    metadata = {
        "schema": EVTBENCH_REPLAY_TEACHER_SCHEMA,
        "config_sha256": expected_config_sha256,
        "episode_id": str(expected_episode_id),
        "source_step": int(expected_source_step),
        "simple_pid_version": EVTBENCH_REPLAY_TEACHER_SIMPLE_PID_VERSION,
        "teacher_action_contract": target_contract,
    }
    return chunk, metadata


__all__ = [
    "EVTBENCH_REPLAY_TEACHER_CONFIG_SCHEMA",
    "EVTBENCH_REPLAY_TEACHER_LABEL_MODE",
    "EVTBENCH_REPLAY_TEACHER_POSE_ALIGNMENT_ATOL",
    "EVTBENCH_REPLAY_TEACHER_SCHEMA",
    "EVTBENCH_REPLAY_TEACHER_SIMPLE_PID_VERSION",
    "EVTBENCH_STT_NATIVE_CONTROL",
    "EVTBENCH_STT_SPATIAL_TARGET_CONTRACT",
    "canonicalize_evtbench_replay_teacher_payload",
    "evtbench_normalized_controls_to_spatial_target",
    "load_evtbench_replay_teacher_config",
]
