"""Project UE RL scheduling rows onto the public NavBench worker wire."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def decision_calls(max_episode_steps: int, chunk_execute_horizon: int) -> int:
    if isinstance(max_episode_steps, bool) or int(max_episode_steps) <= 0:
        raise ValueError("max_episode_steps must be positive")
    if isinstance(chunk_execute_horizon, bool) or int(chunk_execute_horizon) <= 0:
        raise ValueError("chunk_execute_horizon must be positive")
    return math.ceil(int(max_episode_steps) / int(chunk_execute_horizon))


def to_navbench_assignment(
    row: Mapping[str, Any],
    *,
    assignment_id: str,
    env_id: str,
    gateway_url: str,
    follower: Mapping[str, Any],
    max_episode_steps: int,
    chunk_execute_horizon: int,
    timeout_sec: float,
    seed: int = 0,
    policy_version: int = 0,
    group_id: int = -1,
    group_rollout_index: int = -1,
    reset_state_id: int = -1,
    rollout_index: int = -1,
    reset_generation: int = -1,
    slot_index: int = -1,
    auto_reset: bool = False,
    run_metadata: Mapping[str, Any] | None = None,
    worker_obs_cfg: Mapping[str, Any] | None = None,
    artifact_root: str = "",
) -> dict[str, Any]:
    """Build an assignment accepted by NavBench ``TaskAssignment`` v2."""

    task_type = str(row.get("task_type", "")).strip().lower()
    if task_type != "pointnav":
        raise ValueError("UE RL backend currently supports only task_type=pointnav")
    scene_ref = str(row.get("scene_ref", "")).strip()
    if not scene_ref:
        raise ValueError("canonical scheduling row requires scene_ref")
    timeout = _finite(timeout_sec, "timeout_sec")
    if timeout <= 0:
        raise ValueError("timeout_sec must be positive")
    task_fields = {
        "source_episode_id",
        "dataset_id",
        "task_type",
        "split",
        "scene_dataset",
        "scene_category",
        "scene_id",
        "start",
        "goal",
        "success_radius_cm",
        "require_explicit_stop",
        "embodiment",
        "length_bin",
        "policy_context",
        "evaluation_context",
    }
    missing = sorted(task_fields - set(row))
    if missing:
        raise ValueError(f"canonical scheduling row is missing fields: {missing}")
    task = {name: row[name] for name in task_fields}
    evaluation = dict(task["evaluation_context"])
    evaluation.pop("reference_path_cm", None)
    task["evaluation_context"] = evaluation
    calls = decision_calls(max_episode_steps, chunk_execute_horizon)
    task.update(
        {
            "runtime_mode": "rl",
            "require_explicit_stop": False,
            "budget": {
                "max_path_length_cm": None,
                "max_decision_calls": calls,
                "max_elapsed_sec": timeout,
                "path_ratio": None,
            },
        }
    )
    return {
        "assignment_id": _text(assignment_id, "assignment_id"),
        "env_id": _text(env_id, "env_id"),
        "task_type": task_type,
        "task_id": _text(row.get("task_id"), "task_id"),
        "task": task,
        "scene_ref": scene_ref,
        "gateway_url": _text(gateway_url, "gateway_url"),
        "follower": dict(follower),
        "seed": int(seed),
        "policy_version": int(policy_version),
        "group_id": int(group_id),
        "group_rollout_index": int(group_rollout_index),
        "reset_state_id": int(reset_state_id),
        "rollout_index": int(rollout_index),
        "reset_generation": int(reset_generation),
        "slot_index": int(slot_index),
        "auto_reset": bool(auto_reset),
        "model_max_chunks": calls,
        "chunk_execute_horizon": int(chunk_execute_horizon),
        "inference_timeout_sec": timeout,
        "run_metadata": dict(run_metadata or {}),
        "worker_obs_cfg": dict(worker_obs_cfg or {}),
        "artifact_root": str(artifact_root),
        "schema_version": 2,
    }


def validate_cpp_reset_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the RL task shape produced by NavBench ``build_bench_config``."""

    required = {
        "task_id",
        "source_episode_id",
        "dataset_id",
        "split",
        "task_type",
        "embodiment",
        "scene_dataset",
        "scene_category",
        "scene_id",
        "scene_ref",
        "start",
        "goal",
        "success_radius_cm",
        "length_bin",
        "policy_context",
        "evaluation_context",
        "runtime_mode",
        "require_explicit_stop",
        "budget",
    }
    missing = sorted(required - set(task))
    if missing:
        raise ValueError(f"reset task is missing fields: {missing}")
    if task.get("runtime_mode") != "rl" or task.get("require_explicit_stop") is not False:
        raise ValueError("RL reset task requires runtime_mode=rl and no explicit STOP")
    for name in (
        "task_id",
        "source_episode_id",
        "dataset_id",
        "split",
        "task_type",
        "embodiment",
        "scene_dataset",
        "scene_category",
        "scene_id",
        "scene_ref",
        "length_bin",
    ):
        _text(task.get(name), name)
    if task["task_type"] != "pointnav" or task["embodiment"] not in {"human", "go2"}:
        raise ValueError("unsupported RL task type or embodiment")
    start = _mapping(task["start"], "start")
    if set(start) != {"x", "y", "z", "yaw_deg"}:
        raise ValueError("start must contain x/y/z/yaw_deg")
    _finite_values(start.values(), "start")
    goal = _mapping(task["goal"], "goal")
    if set(goal) != {"x", "y", "z"}:
        raise ValueError("goal must contain x/y/z")
    goal_values = _finite_values([goal["x"], goal["y"], goal["z"]], "goal")
    radius = _finite(task["success_radius_cm"], "success_radius_cm")
    if radius <= 0:
        raise ValueError("success_radius_cm must be positive")
    evaluation = _mapping(task["evaluation_context"], "evaluation_context")
    if list(evaluation.get("goal_position_cm") or []) != goal_values:
        raise ValueError("evaluation goal must equal task goal")
    if float(evaluation.get("success_radius_cm", -1)) != radius:
        raise ValueError("evaluation success radius must match task")
    _text(evaluation.get("reference_id"), "evaluation.reference_id")
    budget = _mapping(task["budget"], "budget")
    if set(budget) != {
        "max_path_length_cm",
        "max_decision_calls",
        "max_elapsed_sec",
        "path_ratio",
    }:
        raise ValueError("budget fields differ from persistent worker contract")
    if budget["max_path_length_cm"] is not None or budget["path_ratio"] is not None:
        raise ValueError("RL path budget fields must be null")
    calls = budget["max_decision_calls"]
    if isinstance(calls, bool) or not isinstance(calls, int) or calls <= 0:
        raise ValueError("max_decision_calls must be a positive integer")
    if _finite(budget["max_elapsed_sec"], "max_elapsed_sec") <= 0:
        raise ValueError("max_elapsed_sec must be positive")
    return dict(task)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty")
    return value.strip()


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return dict(value)


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _finite_values(values: Any, label: str) -> list[float]:
    return [_finite(value, label) for value in values]


__all__ = ["decision_calls", "to_navbench_assignment", "validate_cpp_reset_task"]
