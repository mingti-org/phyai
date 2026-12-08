from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.core.common.policy_protocol import navigation_stop_policy
from enactive.runtime.protocol import SimulatorActionPlan


_DISCRETE_LOW_POLICY_MODES = {
    "discrete",
    "discrete_head",
    "classifier",
    "classification",
}
_ORACLE_LOW_POLICY_MODES = {"gt", "oracle", "gt_oracle", "teacher", "teacher_oracle"}
_CONTINUOUS_ACTION_TRANSPORTS = {"chunk"}


def trajectory_endpoint_requests_stop(
    endpoint_dist_m: float | None,
    endpoint_yaw_deg: float | None,
    *,
    threshold_m: float,
    motion_yaw_tolerance_deg: float | None = None,
    preserve_net_yaw: bool = False,
) -> bool:
    """Geometric STOP for the selected prefix, not an explicit task STOP.

    Navigation backends must not discard executable near-origin net turns.
    UE declares its native follower tolerance; EVTBench only suppresses numerical
    zero. Intermediate motion is deliberately not inspected by this policy.
    """
    if endpoint_dist_m is None or not endpoint_dist_m <= threshold_m:
        return False
    if preserve_net_yaw:
        tolerance, _ = navigation_stop_policy({"motion_yaw_tolerance_deg": motion_yaw_tolerance_deg})
        if endpoint_yaw_deg is None:
            return False
        net_yaw_deg = (float(endpoint_yaw_deg) + 180.0) % 360.0 - 180.0
        return abs(net_yaw_deg) <= tolerance
    return True


@dataclass(frozen=True)
class ModelActionPlan:
    """Backend-neutral execution plan for one model action prediction."""

    full_chunk: np.ndarray
    full_trajectory: np.ndarray
    planning_trajectory: np.ndarray
    nominal_execute_horizon: int
    student_execute_horizon: int
    trajectory_representation: str


@dataclass(frozen=True)
class ContinuousActionSelection:
    """Continuous chunk selected after STOP and DAgger overrides."""

    chunk: np.ndarray | None
    trajectory_representation: str
    execute_horizon: int | None


def validate_low_policy_backend(
    *,
    action_transport: str | None = None,
    supported_action_transports: tuple[str, ...] | list[str] | set[str] | None = None,
    supports_oracle_goal: bool,
    low_policy_mode: str,
    simulator_name: str,
) -> None:
    """Fail fast when a low-policy mode cannot be executed by a backend."""

    transports = {
        str(item).strip().lower()
        for item in (supported_action_transports or ())
        if str(item).strip()
    }
    if action_transport is not None:
        transports.add(str(action_transport).strip().lower())
    mode = str(low_policy_mode).strip().lower()
    if "discrete" not in transports and mode in _DISCRETE_LOW_POLICY_MODES:
        raise ValueError(
            f"low_policy_mode={low_policy_mode!r} requires a discrete simulator transport; "
            f"{simulator_name} supports {sorted(transports)!r}."
        )
    if mode in _ORACLE_LOW_POLICY_MODES and not supports_oracle_goal:
        raise ValueError(
            f"low_policy_mode={low_policy_mode!r} requires oracle-goal execution; "
            f"{simulator_name} does not support it."
        )


def validate_dagger_backend(
    *,
    enabled: bool,
    execute_corrections: bool,
    supports_oracle_goal: bool,
    simulator_name: str,
) -> None:
    """Reject correction execution when the backend has no oracle primitive."""

    if enabled and execute_corrections and not supports_oracle_goal:
        raise ValueError(
            "DAgger execute_corrections requires oracle-goal execution; "
            f"{simulator_name} supports collection-only mode but cannot execute corrections."
        )


def select_discrete_teacher_actions(
    *,
    dagger_record: dict[str, Any],
    nominal_execute_horizon: int,
) -> list[int]:
    """Select the explicit execution prefix owned by a discrete teacher."""

    actions = [int(action) for action in (dagger_record.get("execute_teacher_actions") or [])]
    teacher_wants_stop = bool(dagger_record["teacher_wants_stop"])
    if teacher_wants_stop:
        return [0]
    if not actions:
        return []
    if "teacher_execute_horizon" not in dagger_record:
        raise ValueError(
            "direct teacher intervention is missing teacher_execute_horizon"
        )
    execute_horizon = int(dagger_record["teacher_execute_horizon"])
    if execute_horizon < 1 or execute_horizon > len(actions):
        raise ValueError(
            "teacher_execute_horizon must be positive and no longer than "
            "execute_teacher_actions"
        )
    return actions[:execute_horizon]


def build_simulator_action_plan(
    *,
    action_transport: str,
    wants_stop: bool,
    discrete_actions: list[int],
    continuous_selection: ContinuousActionSelection,
    extra: dict[str, Any],
    replan_required: bool = False,
) -> SimulatorActionPlan:
    """Build the final backend-neutral plan without simulator-name branches."""

    transport = str(action_transport).strip().lower()
    if transport == "discrete":
        if continuous_selection.chunk is not None:
            raise ValueError("discrete transport cannot carry a continuous action chunk")
        return SimulatorActionPlan(
            wants_stop=bool(wants_stop),
            discrete_actions=[int(action) for action in discrete_actions],
            replan_required=bool(replan_required),
            action_transport=transport,
            extra=dict(extra),
        )
    if transport in _CONTINUOUS_ACTION_TRANSPORTS:
        if discrete_actions:
            raise ValueError(f"{transport} transport cannot carry discrete motion actions")
        return SimulatorActionPlan(
            wants_stop=bool(wants_stop),
            action_chunk=continuous_selection.chunk,
            trajectory_representation=continuous_selection.trajectory_representation,
            execute_horizon=continuous_selection.execute_horizon,
            replan_required=bool(replan_required),
            action_transport=transport,
            extra=dict(extra),
        )
    raise ValueError(f"unsupported action transport: {action_transport!r}")


def low_policy_requires_discrete_transport(low_policy_mode: str) -> bool:
    """Whether the selected model policy emits simulator-native discrete ids."""

    return str(low_policy_mode).strip().lower() in _DISCRETE_LOW_POLICY_MODES


def reconstruct_action_trajectory(
    action_chunk: np.ndarray,
    *,
    trajectory_representation: str,
) -> np.ndarray:
    """Convert a checkpoint-native action chunk into cumulative local poses."""

    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] < 4:
        raise ValueError(f"action chunk must be a non-empty [horizon, >=4] array, got {chunk.shape}")
    if not np.isfinite(chunk[:, :4]).all():
        raise ValueError("action chunk must contain only finite values")

    representation = str(trajectory_representation).strip().lower()
    chunk_4d = chunk[:, :4]
    if representation == "chunk_anchor":
        return chunk_4d.copy()
    if representation == "step_delta":
        return relative_action_to_trajectory(
            np.zeros(4, dtype=np.float32),
            chunk_4d,
            degree=True,
        ).astype(np.float32, copy=False)
    raise ValueError(
        "trajectory_representation must be 'step_delta' or 'chunk_anchor', "
        f"got {trajectory_representation!r}"
    )


def build_model_action_plan(
    action_chunk: np.ndarray,
    *,
    trajectory_representation: str,
    nominal_execute_horizon: int,
    single_step_student: bool,
) -> ModelActionPlan:
    """Build the common h16/full-chunk plus execute-prefix contract.

    The model chunk is never truncated. ``nominal_execute_horizon`` controls
    how much of that prediction is executed before the next observation; DAgger
    single-step changes only the student execution prefix to one.
    """

    chunk = np.asarray(action_chunk, dtype=np.float32)
    trajectory = reconstruct_action_trajectory(
        chunk,
        trajectory_representation=trajectory_representation,
    )
    try:
        configured_horizon = int(nominal_execute_horizon)
    except (TypeError, ValueError) as exc:
        raise ValueError("nominal_execute_horizon must be an integer") from exc
    if configured_horizon < 1:
        raise ValueError("nominal_execute_horizon must be positive")

    execute_horizon = min(configured_horizon, int(chunk.shape[0]))
    student_execute_horizon = 1 if single_step_student else execute_horizon
    representation = str(trajectory_representation).strip().lower()
    return ModelActionPlan(
        full_chunk=chunk[:, :4].copy(),
        full_trajectory=trajectory,
        planning_trajectory=trajectory[:execute_horizon].copy(),
        nominal_execute_horizon=execute_horizon,
        student_execute_horizon=student_execute_horizon,
        trajectory_representation=representation,
    )


def select_continuous_action_response(
    *,
    enabled: bool,
    model_action_chunk: np.ndarray | None,
    trajectory_representation: str,
    low_policy_mode: str,
    student_execute_horizon: int,
    nominal_execute_horizon: int,
    wants_stop: bool,
    dagger_record: dict[str, Any] | None,
) -> ContinuousActionSelection:
    """Apply STOP and DAgger overrides without knowing the simulator backend.

    Oracle goals retain the student chunk as a planner-failure fallback. A
    non-oracle teacher correction replaces the student chunk. A confirmed STOP
    carries no executable continuous action.
    """

    representation = str(trajectory_representation).strip().lower()
    if not enabled or str(low_policy_mode).strip().lower() in _DISCRETE_LOW_POLICY_MODES:
        return ContinuousActionSelection(None, representation, None)

    record = dagger_record if isinstance(dagger_record, dict) else None
    execute_teacher = bool(record and record.get("execute_teacher"))
    if wants_stop:
        return ContinuousActionSelection(None, representation, None)

    chunk = None
    execute_horizon = None
    if record is not None and execute_teacher:
        teacher_wants_stop = bool(record["teacher_wants_stop"])
        if teacher_wants_stop:
            return ContinuousActionSelection(None, representation, None)
        if record.get("oracle_goal_gps") is None:
            teacher_chunk = record.get("execute_teacher_action_chunk")
            if teacher_chunk is None:
                raise ValueError(
                    "continuous teacher correction is missing execute_teacher_action_chunk"
                )
            chunk = np.asarray(teacher_chunk, dtype=np.float32)
            representation = "step_delta"
            if "teacher_execute_horizon" not in record:
                raise ValueError(
                    "continuous teacher correction is missing teacher_execute_horizon"
                )
            teacher_horizon = int(record["teacher_execute_horizon"])
            if teacher_horizon < 1 or teacher_horizon > len(chunk):
                raise ValueError(
                    "teacher_execute_horizon must be positive and no longer than "
                    "execute_teacher_action_chunk"
                )
            execute_horizon = teacher_horizon
        elif model_action_chunk is not None:
            # Oracle planners own primary execution. Keep the student chunk as
            # a backend-native planner-failure fallback when one exists.
            chunk = np.asarray(model_action_chunk, dtype=np.float32)
            execute_horizon = min(max(1, int(student_execute_horizon)), len(chunk))
    elif model_action_chunk is not None:
        chunk = np.asarray(model_action_chunk, dtype=np.float32)
        execute_horizon = min(max(1, int(student_execute_horizon)), len(chunk))

    return ContinuousActionSelection(chunk, representation, execute_horizon)
