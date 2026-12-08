from __future__ import annotations

import copy
import json
import logging
import math
import os
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from enactive.core.common.action_representation import CHUNK_ANCHOR, STEP_DELTA
from enactive.core.common.trajectory_ops import relative_deltas_to_absolute
from enactive.core.geometry.coordinate import relative_pose_4d
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS
from enactive.runtime.simulator.habitat_utils import trajectory_to_discrete_actions_close_to_goal

from .export import DatasetViewWriter
from . import path_geometry
from .dynamic_tracking_teacher import DynamicTrackingDaggerTeacher
from .record_io import append_record, record_index_receipt
from .frame_store import DaggerFramePayload, DaggerFrameStore
from .evtbench_replay_teacher import (
    EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
    canonicalize_evtbench_replay_teacher_payload,
)
from .objectnav_teachers import OBJECTNAV_TEACHERS
from .orchestrator import OracleRejoinOrchestrator
from .replay_teacher import (
    REPLAY_TEACHER_LABEL_MODE,
    ReplayTeacherUnavailableError,
    canonicalize_replay_teacher_payload,
    replay_student_action_disagrees,
)
from .schema import (
    is_gt_dense_mode,
    DaggerConfig,
    DaggerLabel,
    DaggerModelFeatures,
    DaggerPolicyOutput,
    DaggerRolloutMetrics,
    DaggerStepContext,
    resolve_dagger_config_from_env,
)
from .utils import first_json_safe_metric, metric_collision, metric_float, sanitize_episode_id, to_jsonable

logger = logging.getLogger(__name__)


class DaggerTeacher(Protocol):
    def label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel: ...


def _default_intervene_flags(label: DaggerLabel, horizon: int) -> np.ndarray:
    flags = label.intervene_flags
    if flags is None:
        fill = bool(float(label.correction_weight) > 0.0)
        return np.full((int(horizon),), fill, dtype=bool)
    arr = np.asarray(flags, dtype=bool).reshape(-1)
    if arr.shape[0] >= int(horizon):
        return arr[: int(horizon)].copy()
    padded = np.zeros((int(horizon),), dtype=bool)
    padded[: arr.shape[0]] = arr
    return padded


def _default_loss_weights(label: DaggerLabel, flags: np.ndarray, horizon: int) -> np.ndarray:
    weights = label.loss_weights
    if weights is None:
        return flags.astype(np.float32) * float(label.correction_weight)
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    if arr.shape[0] >= int(horizon):
        return arr[: int(horizon)].copy()
    padded = np.zeros((int(horizon),), dtype=np.float32)
    padded[: arr.shape[0]] = arr
    return padded


def make_recovery_action_chunk(first_action: int, horizon: int = 16, *, positive_yaw_action: int = 2) -> np.ndarray:
    chunk = np.zeros((horizon, 4), dtype=np.float32)
    turn_sign = 1.0 if positive_yaw_action == 3 else -1.0
    if first_action == 1:
        chunk[:, 0] = 0.25
    elif first_action == 2:
        chunk[:, 3] = -15.0 * turn_sign
    elif first_action == 3:
        chunk[:, 3] = 15.0 * turn_sign
    return chunk


def _sample_future_reference_keypoints(
    *,
    current_pose: np.ndarray,
    reference_xy: np.ndarray,
    progress_index: int | None,
    horizon: int,
    target_path_length_m: float,
) -> tuple[np.ndarray, int, float] | None:
    pose = np.asarray(current_pose, dtype=np.float64).reshape(-1)[:4]
    reference_xy = np.asarray(reference_xy, dtype=np.float64)
    if pose.shape[0] < 4 or reference_xy.ndim != 2 or reference_xy.shape[0] < 2 or reference_xy.shape[1] < 2:
        return None

    dists = np.linalg.norm(reference_xy[:, :2] - pose[None, :2], axis=1)
    nearest = int(np.argmin(dists))
    anchor = max(nearest, int(progress_index or 0))
    anchor = int(np.clip(anchor, 0, reference_xy.shape[0] - 1))

    tail_xy = np.concatenate([pose[None, :2], reference_xy[anchor + 1 :, :2]], axis=0)
    if tail_xy.shape[0] < 2:
        tail_xy = np.concatenate([pose[None, :2], reference_xy[-1:, :2]], axis=0)

    arc = path_geometry.path_arc_lengths(tail_xy)
    available = float(arc[-1]) if arc.size else 0.0
    target = min(max(float(target_path_length_m), 0.0), available)
    if target <= 1e-9:
        repeated = np.repeat(pose[None, :], int(horizon) + 1, axis=0)
        return repeated.astype(np.float32), anchor, float(np.linalg.norm(reference_xy[-1, :2] - pose[:2]))

    sample_s = np.linspace(0.0, target, int(horizon) + 1)
    sampled_xy = np.empty((int(horizon) + 1, 2), dtype=np.float64)
    for dim in range(2):
        sampled_xy[:, dim] = np.interp(sample_s, arc, tail_xy[:, dim])

    # Forward-looking headings: keypoint i faces the next keypoint (a robot
    # turns at a corner, not one step after it). The appended reference
    # endpoint gives the last keypoint its onward direction; keypoint 0 keeps
    # the robot's actual current yaw so the first delta encodes the initial
    # turn toward the path.
    heading_xy = np.concatenate([sampled_xy, reference_xy[-1:, :2]], axis=0)
    headings = np.zeros((int(horizon) + 1,), dtype=np.float64)
    headings[0] = float(pose[3])
    for idx in range(1, int(horizon) + 1):
        delta = heading_xy[idx + 1] - heading_xy[idx]
        if float(np.linalg.norm(delta)) > 1e-6:
            headings[idx] = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
        else:
            headings[idx] = headings[idx - 1]
    headings = path_geometry.unwrap_yaw_deg(headings)

    keypoints = np.zeros((int(horizon) + 1, 4), dtype=np.float32)
    keypoints[:, :2] = sampled_xy.astype(np.float32)
    keypoints[:, 2] = float(pose[2])
    keypoints[:, 3] = headings.astype(np.float32)

    target_idx = anchor
    if reference_xy.shape[0] > 1:
        ref_arc = path_geometry.path_arc_lengths(reference_xy[:, :2])
        target_arc = min(ref_arc[-1], ref_arc[anchor] + target) if anchor < len(ref_arc) else ref_arc[-1]
        target_idx = int(np.searchsorted(ref_arc, target_arc, side="left"))
        target_idx = int(np.clip(target_idx, 0, reference_xy.shape[0] - 1))
    final_dist = float(np.linalg.norm(reference_xy[-1, :2] - pose[:2]))
    return keypoints, target_idx, final_dist


def reference_path_expert_label(
    *,
    current_pose: np.ndarray,
    reference_xy: np.ndarray | None,
    progress_index: int | None,
    distance_to_goal_m: float | None,
    action_horizon: int,
    target_path_length_m: float,
    near_goal_m: float,
    positive_yaw_action: int,
) -> tuple[DaggerLabel, int | None]:
    """Build the training expert target for one server-visible observation."""

    horizon = int(action_horizon)
    zero_chunk = np.zeros((horizon, 4), dtype=np.float32)
    zero_weights = np.zeros((horizon,), dtype=np.float32)
    full_weights = np.ones((horizon,), dtype=np.float32)

    if distance_to_goal_m is not None and float(distance_to_goal_m) <= float(near_goal_m):
        return (
            DaggerLabel(
                teacher_action_chunk=zero_chunk,
                execution_action_chunk=None,
                teacher_actions_discrete=[0],
                failure_type="reference_path_expert_stop",
                oracle_stop_label=1,
                correction_weight=0.0,
                loss_weights=full_weights,
                label_source="reference_path_expert",
            ),
            None,
        )

    sampled = (
        _sample_future_reference_keypoints(
            current_pose=current_pose,
            reference_xy=reference_xy,
            progress_index=progress_index,
            horizon=horizon,
            target_path_length_m=target_path_length_m,
        )
        if reference_xy is not None
        else None
    )
    if sampled is None:
        return (
            DaggerLabel(
                teacher_action_chunk=zero_chunk,
                execution_action_chunk=None,
                teacher_actions_discrete=[],
                failure_type="reference_path_expert_unavailable",
                oracle_stop_label=0,
                correction_weight=0.0,
                loss_weights=zero_weights,
                label_source="reference_path_unavailable",
            ),
            None,
        )

    keypoints, target_idx, final_dist = sampled
    if distance_to_goal_m is None and final_dist <= float(near_goal_m):
        return (
            DaggerLabel(
                teacher_action_chunk=zero_chunk,
                execution_action_chunk=None,
                teacher_actions_discrete=[0],
                failure_type="reference_path_expert_stop",
                oracle_stop_label=1,
                correction_weight=0.0,
                loss_weights=full_weights,
                label_source="reference_path_expert",
            ),
            target_idx,
        )

    teacher_chunk = path_geometry.keypoints_to_relative_actions(keypoints, horizon)
    if not np.any(np.abs(teacher_chunk) > 1e-6):
        return (
            DaggerLabel(
                teacher_action_chunk=zero_chunk,
                execution_action_chunk=None,
                teacher_actions_discrete=[0],
                failure_type="reference_path_expert_unavailable",
                oracle_stop_label=1,
                correction_weight=0.0,
                loss_weights=zero_weights,
                label_source="reference_path_unavailable",
            ),
            target_idx,
        )

    local_traj = np.stack(
        [path_geometry.relative_pose_xyyaw(keypoints[0], point) for point in keypoints],
        axis=0,
    ).astype(np.float32)
    teacher_actions = trajectory_to_discrete_actions_close_to_goal(
        local_traj,
        max_actions=horizon,
        yaw_unit="degree",
        positive_yaw_action=int(positive_yaw_action),
    )
    return (
        DaggerLabel(
            teacher_action_chunk=teacher_chunk,
            execution_action_chunk=None,
            teacher_actions_discrete=[int(action) for action in teacher_actions],
            failure_type="reference_path_expert",
            oracle_stop_label=0,
            correction_weight=0.0,
            loss_weights=full_weights,
            label_source="reference_path_expert",
        ),
        target_idx,
    )


def _action_pose_delta(action: int, *, positive_yaw_action: int = 2) -> np.ndarray:
    if int(action) == 1:
        return np.asarray([0.25, 0.0, 0.0, 0.0], dtype=np.float32)
    if int(action) == 2:
        dyaw = 15.0 if int(positive_yaw_action) == 2 else -15.0
        return np.asarray([0.0, 0.0, 0.0, dyaw], dtype=np.float32)
    if int(action) == 3:
        dyaw = 15.0 if int(positive_yaw_action) == 3 else -15.0
        return np.asarray([0.0, 0.0, 0.0, dyaw], dtype=np.float32)
    return np.zeros(4, dtype=np.float32)


def actions_to_relative_chunk(actions: list[int], horizon: int, *, positive_yaw_action: int = 2) -> np.ndarray:
    chunk = np.zeros((horizon, 4), dtype=np.float32)
    for idx, action in enumerate(actions[:horizon]):
        chunk[idx] = _action_pose_delta(action, positive_yaw_action=positive_yaw_action)
    return chunk


def reference_path_gps(metrics: dict[str, Any]) -> np.ndarray | None:
    path = metrics.get("reference_path_gps")
    if path is None:
        return None
    arr = np.asarray(path, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    return arr[:, :2]


def integrate_discrete_actions(
    actions: list[int],
    *,
    base_pose: np.ndarray | None = None,
    step_size: float = 0.25,
    turn_deg: float = 15.0,
    positive_yaw_action: int = 2,
) -> np.ndarray:
    pose = (
        np.asarray(base_pose, dtype=np.float32).reshape(-1)[:4].copy()
        if base_pose is not None
        else np.zeros(4, dtype=np.float32)
    )
    poses = []
    for action in actions:
        if action == 1:
            yaw = np.deg2rad(float(pose[3]))
            pose[0] += step_size * np.cos(yaw)
            pose[1] += step_size * np.sin(yaw)
        elif action == 2:
            pose[3] += turn_deg if positive_yaw_action == 2 else -turn_deg
        elif action == 3:
            pose[3] += turn_deg if positive_yaw_action == 3 else -turn_deg
        pose[3] = path_geometry.normalize_yaw_deg(float(pose[3]))
        poses.append(pose.copy())
    return np.asarray(poses, dtype=np.float32) if poses else np.zeros((0, 4), dtype=np.float32)


def _relative_trajectory_from_actions(actions: list[int], horizon: int, *, positive_yaw_action: int = 2) -> np.ndarray:
    world = integrate_discrete_actions(actions[:horizon], positive_yaw_action=positive_yaw_action)
    chunk = np.zeros((horizon, 4), dtype=np.float32)
    prev = np.zeros(4, dtype=np.float32)
    for idx, pose in enumerate(world[:horizon]):
        chunk[idx] = relative_pose_4d(prev, pose.astype(np.float32), degree=True).astype(np.float32)
        prev = pose.astype(np.float32)
    return chunk


def inverse_habitat_actions(actions: list[int]) -> list[int]:
    """Executable inverse for a short Habitat action tail.

    For each forward step we first turn around, move forward once, then restore
    heading. Turns are inverted directly. The returned sequence is intentionally
    longer than the original tail because Habitat has no backward action.
    """

    inverse: list[int] = []
    for action in reversed([int(a) for a in actions if int(a) in {1, 2, 3}]):
        if action == 1:
            inverse.extend([2] * 12)
            inverse.append(1)
            inverse.extend([3] * 12)
        elif action == 2:
            inverse.append(3)
        elif action == 3:
            inverse.append(2)
    return inverse


def inverse_actions_label(
    actions: list[int], horizon: int, *, positive_yaw_action: int = 2
) -> tuple[list[int], np.ndarray]:
    execute_actions = inverse_habitat_actions(actions)
    if not execute_actions:
        execute_actions = [0]
    teacher_actions = execute_actions[: int(horizon)]
    teacher_chunk = _relative_trajectory_from_actions(
        execute_actions, int(horizon), positive_yaw_action=positive_yaw_action
    )
    return teacher_actions, teacher_chunk


def oracle_goal_label(
    *,
    current_pose: np.ndarray,
    reference_xy: np.ndarray,
    progress_index: int | None,
    config: DaggerConfig,
) -> tuple[list[int], np.ndarray, list[int], list[float], int] | None:
    pose = np.asarray(current_pose, dtype=np.float32).reshape(-1)[:4]
    dists = np.linalg.norm(reference_xy - pose[None, :2], axis=1)
    nearest = int(np.argmin(dists))
    # progress_index is external input (and the escort skip ladder may push
    # it past the end) — clamp before indexing.
    anchor = min(max(nearest, int(progress_index or 0)), len(reference_xy) - 1)
    target_idx = len(reference_xy) - 1
    cumulative = 0.0
    prev = reference_xy[anchor]
    min_forward_m = max(0.0, float(config.oracle_rejoin_min_forward_m))
    for idx in range(anchor + 1, len(reference_xy)):
        cur = reference_xy[idx]
        cumulative += float(np.linalg.norm(cur - prev))
        prev = cur
        if cumulative >= min_forward_m:
            target_idx = idx
            break
    target_xy = reference_xy[target_idx].astype(np.float32)
    return (
        [],
        np.zeros((int(config.action_horizon), 4), dtype=np.float32),
        [],
        [
            float(target_xy[0]),
            float(target_xy[1]),
        ],
        target_idx,
    )


def resolve_reference_xy(
    ctx: DaggerStepContext,
    cache: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Canonical reference path supplied by the simulator client.

    The path is episode-constant, so the parsed array is cached per
    (episode_id, scene_id) — /act calls this every request.
    """
    key = (ctx.sim_obs.episode_id, ctx.sim_obs.scene_id)
    if cache is not None and cache.get("key") == key:
        return cache.get("ref")
    raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
    metrics = raw.get("metrics", {})
    metrics = metrics if isinstance(metrics, dict) else {}
    if (
        metrics.get("reference_path_gps") is None
        and raw.get("reference_path_gps") is not None
    ):
        # Habitat still supplies its episode reference at the observation
        # top level. Formal UE/NavBench requests use only standard metrics.
        metrics = {**metrics, "reference_path_gps": raw["reference_path_gps"]}
    ref_xy = reference_path_gps(metrics)
    if cache is not None:
        cache["key"] = key
        cache["ref"] = ref_xy
    return ref_xy


def _continuous_chunk_has_motion(value: Any) -> bool:
    if value is None:
        return False
    try:
        chunk = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    return bool(chunk.ndim == 2 and chunk.shape[1] >= 4 and np.any(np.abs(chunk[:, :4]) > 1e-6))


def _continuous_chunk_starts_forward(value: Any) -> bool:
    if value is None:
        return False
    try:
        chunk = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    return bool(chunk.ndim == 2 and chunk.shape[0] > 0 and chunk.shape[1] >= 1 and chunk[0, 0] > 1e-4)


class HeuristicDaggerTeacher:
    """Conservative closed-loop teacher for hard-failure mining.

    The rules intentionally use simulator metrics only through
    ``SimulatorObservation.raw["metrics"]`` so the teacher is independent of
    the Habitat client implementation.
    """

    def __init__(self) -> None:
        self._reference_cache: dict[str, Any] = {"key": None, "ref": None}
        self._dynamic_tracking = DynamicTrackingDaggerTeacher()

    def reset_episode(self) -> None:
        self._reference_cache = {"key": None, "ref": None}
        self._dynamic_tracking.reset_episode()

    def _reference_xy(self, ctx: DaggerStepContext, metrics: dict[str, Any]) -> np.ndarray | None:
        del metrics
        return resolve_reference_xy(ctx, self._reference_cache)

    def _label_gt_dense(
        self,
        ctx: DaggerStepContext,
        config: DaggerConfig,
        metrics: dict[str, Any],
        distance_to_goal: float | None,
    ) -> DaggerLabel:
        ref_xy = self._reference_xy(ctx, metrics)
        fallback_actions = [int(ctx.actions_list[0])] if ctx.actions_list else []
        if ref_xy is None:
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=fallback_actions,
                failure_type="gt_dense_missing_reference_path",
                oracle_stop_label=int(ctx.wants_stop),
                correction_weight=0.0,
                label_source="habitat_gt_dense",
            )

        current_pose = np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4]
        sampled = _sample_future_reference_keypoints(
            current_pose=current_pose,
            reference_xy=ref_xy,
            progress_index=ctx.gt_progress_index,
            horizon=int(config.action_horizon),
            target_path_length_m=float(config.target_path_length_m),
        )
        if sampled is None:
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=fallback_actions,
                failure_type="gt_dense_invalid_reference_path",
                oracle_stop_label=int(ctx.wants_stop),
                correction_weight=0.0,
                label_source="habitat_gt_dense",
            )

        keypoints, target_idx, final_dist = sampled
        should_stop = (
            distance_to_goal is not None and float(distance_to_goal) <= float(config.near_goal_m)
        ) or final_dist <= float(config.near_goal_m)
        if should_stop:
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=[0],
                failure_type="gt_dense_near_goal_stop",
                oracle_stop_label=1,
                correction_weight=1.0,
                execute_actions_discrete=[0],
                post_error_student_steps=0,
                label_source="habitat_gt_dense",
            )

        teacher_chunk = path_geometry.keypoints_to_relative_actions(keypoints, int(config.action_horizon))
        local_traj = np.stack(
            [path_geometry.relative_pose_xyyaw(keypoints[0], point) for point in keypoints],
            axis=0,
        ).astype(np.float32)
        teacher_actions = trajectory_to_discrete_actions_close_to_goal(
            local_traj,
            max_actions=int(config.action_horizon),
            yaw_unit="degree",
            positive_yaw_action=int(config.positive_yaw_action),
        )
        goal_idx = int(np.clip(target_idx, 0, ref_xy.shape[0] - 1))
        goal_xy = ref_xy[goal_idx].astype(np.float32)
        return DaggerLabel(
            teacher_action_chunk=teacher_chunk,
            execution_action_chunk=None,
            teacher_actions_discrete=[int(a) for a in teacher_actions],
            failure_type="gt_dense_reference_path",
            oracle_stop_label=0,
            correction_weight=1.0,
            # Empty execute actions mean "let the simulator oracle execute the
            # returned oracle_goal_gps"; the train target remains teacher_chunk.
            execute_actions_discrete=[],
            oracle_goal_gps=[float(goal_xy[0]), float(goal_xy[1])],
            oracle_goal_progress_index=goal_idx,
            post_error_student_steps=0,
            label_source="habitat_gt_dense",
        )

    def label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel:
        for teacher in OBJECTNAV_TEACHERS.values():
            if teacher.supports(ctx):
                if config.teacher_label_mode != teacher.label_mode:
                    raise ValueError(
                        f"{teacher.failure_prefix.upper()} ObjectNav DAgger requires "
                        f"teacher_label_mode={teacher.label_mode}"
                    )
                return teacher.label(ctx, config)
        if self._dynamic_tracking.supports(ctx):
            if config.teacher_label_mode != EVTBENCH_REPLAY_TEACHER_LABEL_MODE:
                raise ValueError(
                    "dynamic EVTBench DAgger requires teacher_label_mode="
                    f"{EVTBENCH_REPLAY_TEACHER_LABEL_MODE}"
                )
            decision = self._dynamic_tracking.label(ctx, config)
            raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
            try:
                teacher_chunk, teacher_metadata = canonicalize_evtbench_replay_teacher_payload(
                    raw.get("dagger_teacher_rollout"),
                    expected_config_sha256=config.replay_teacher_config_sha256,
                    expected_episode_id=str(raw.get("official_episode_id", "")),
                    expected_source_step=int(raw.get("native_step", -1)),
                    action_horizon=int(config.action_horizon),
                    control=raw.get("dynamic_execution_control"),
                    decel_zone_m=float(config.replay_teacher_decel_zone_m),
                )
            except (TypeError, ValueError) as exc:
                worker_failure = str(raw.get("dagger_teacher_failure") or "").strip()
                detail = worker_failure or str(exc)
                reason = "".join(
                    character.lower() if character.isalnum() else "_"
                    for character in detail
                ).strip("_")
                return replace(
                    decision,
                    teacher_action_chunk=np.zeros(
                        (config.action_horizon, 4), dtype=np.float32
                    ),
                    execution_action_chunk=None,
                    teacher_actions_discrete=[],
                    failure_type=(
                        "evtbench_pose_replay_unavailable_"
                        + (reason[:160] or "unknown")
                    ),
                    correction_weight=0.0,
                    intervene_flags=np.zeros(
                        (config.action_horizon,), dtype=bool
                    ),
                    loss_weights=np.zeros(
                        (config.action_horizon,), dtype=np.float32
                    ),
                    label_source=EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
                    execute_teacher=False,
                    teacher_execute_horizon=None,
                    record_disposition="discard_cycle",
                    abort_episode=True,
                )
            return replace(
                decision,
                teacher_action_chunk=teacher_chunk,
                teacher_actions_discrete=[],
                loss_weights=np.ones(
                    (config.action_horizon,), dtype=np.float32
                ),
                label_source=EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
                teacher_action_contract=teacher_metadata["teacher_action_contract"],
            )
        decision = self._decision_label(ctx, config)
        if is_gt_dense_mode(config.dagger_mode):
            return decision

        raw_metrics = ctx.sim_obs.raw.get("metrics", {}) if isinstance(ctx.sim_obs.raw, dict) else {}
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        expert, _ = reference_path_expert_label(
            current_pose=np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4],
            reference_xy=self._reference_xy(ctx, metrics),
            progress_index=ctx.gt_progress_index,
            distance_to_goal_m=metric_float(metrics, "distance_to_goal", None),
            action_horizon=int(config.action_horizon),
            target_path_length_m=float(config.target_path_length_m),
            near_goal_m=float(config.near_goal_m),
            positive_yaw_action=int(config.positive_yaw_action),
        )
        if (
            config.teacher_label_mode == REPLAY_TEACHER_LABEL_MODE
            and int(expert.oracle_stop_label) == 0
        ):
            raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
            try:
                teacher_chunk, teacher_actions = canonicalize_replay_teacher_payload(
                    raw.get("dagger_teacher_rollout"),
                    action_horizon=int(config.action_horizon),
                    target_path_length_m=float(config.target_path_length_m),
                    decel_zone_m=float(config.replay_teacher_decel_zone_m),
                    expected_progress_index=ctx.gt_progress_index,
                )
            except ReplayTeacherUnavailableError as exc:
                reason = "".join(
                    character.lower() if character.isalnum() else "_"
                    for character in exc.reason
                ).strip("_")
                return replace(
                    decision,
                    teacher_action_chunk=np.zeros(
                        (config.action_horizon, 4), dtype=np.float32
                    ),
                    execution_action_chunk=None,
                    teacher_actions_discrete=[],
                    failure_type=(
                        "habitat_replay_teacher_unavailable_"
                        + (reason[:160] or "unknown")
                    ),
                    oracle_stop_label=0,
                    correction_weight=0.0,
                    intervene_flags=np.zeros(
                        (config.action_horizon,), dtype=bool
                    ),
                    loss_weights=np.zeros(
                        (config.action_horizon,), dtype=np.float32
                    ),
                    label_source=REPLAY_TEACHER_LABEL_MODE,
                    execute_actions_discrete=None,
                    oracle_goal_gps=None,
                    oracle_goal_progress_index=None,
                    teacher_execute_horizon=None,
                    immediate_oracle_rejoin=False,
                    record_disposition="discard_cycle",
                    abort_episode=True,
                )
            expert = replace(
                expert,
                teacher_action_chunk=teacher_chunk,
                teacher_actions_discrete=teacher_actions,
                label_source=REPLAY_TEACHER_LABEL_MODE,
            )
        return replace(
            decision,
            teacher_action_chunk=expert.teacher_action_chunk,
            teacher_actions_discrete=expert.teacher_actions_discrete,
            oracle_stop_label=expert.oracle_stop_label,
            loss_weights=expert.loss_weights,
            label_source=expert.label_source,
        )

    def _decision_label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel:
        raw_metrics = ctx.sim_obs.raw.get("metrics", {}) if isinstance(ctx.sim_obs.raw, dict) else {}
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        distance_to_goal = metric_float(metrics, "distance_to_goal", None)
        success = metric_float(metrics, "success", 0.0) or 0.0
        collision = metric_collision(metrics)
        first_action = int(ctx.actions_list[0]) if ctx.actions_list else None
        has_discrete_motion = any(int(action) in {1, 2, 3} for action in (ctx.actions_list or []))
        has_motion_command = not ctx.wants_stop and (
            has_discrete_motion or _continuous_chunk_has_motion(ctx.recon_traj_4d)
        )
        starts_forward = not ctx.wants_stop and (
            first_action == 1 or (first_action is None and _continuous_chunk_starts_forward(ctx.recon_traj_4d))
        )

        needs_stop = (
            distance_to_goal is not None
            and distance_to_goal <= config.near_goal_m
            and not ctx.wants_stop
            and success < 0.5
        )
        is_gt_divergence = bool(ctx.force_teacher_label) or (
            ctx.gt_path_error_delta_m is not None
            and ctx.gt_path_error_m is not None
            and float(ctx.gt_path_error_delta_m) >= float(config.gt_divergence_delta_m)
            and float(ctx.gt_path_error_m) >= float(config.gt_divergence_abs_m)
            and (bool(ctx.divergent_action_tail) or has_motion_command)
        )
        is_sliding_forward = starts_forward and (
            collision or ctx.stagnation_count >= config.collision_stagnation_steps or float(ctx.move_dist) < 0.03
        )

        if is_gt_dense_mode(config.dagger_mode):
            return self._label_gt_dense(ctx, config, metrics, distance_to_goal)

        if needs_stop:
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=[0],
                failure_type="near_goal_no_stop",
                oracle_stop_label=1,
                correction_weight=1.0,
            )

        if is_gt_divergence:
            ref_xy = self._reference_xy(ctx, metrics)
            oracle_goal = None
            if ref_xy is not None:
                oracle_goal = oracle_goal_label(
                    current_pose=np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4],
                    reference_xy=ref_xy,
                    progress_index=ctx.gt_progress_index,
                    config=config,
                )
            if oracle_goal is not None:
                _, _, execute_actions, goal_gps, goal_idx = oracle_goal
                # Train target: a real local trajectory from the CURRENT
                # (divergent) pose back onto the reference and along it — the
                # same construction gt_dense labels use. oracle_goal_label only
                # provides the EXECUTION waypoint; its placeholder zero chunk
                # must never train (weight 1 + zero chunk teaches freezing —
                # 72/96 weight>0 samples in the first pe8 collection carried
                # exactly that poison label).
                current_pose = np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4]
                actions: list[int] = []
                teacher_chunk = np.zeros((config.action_horizon, 4), dtype=np.float32)
                weight = 0.0
                sampled = _sample_future_reference_keypoints(
                    current_pose=current_pose,
                    reference_xy=ref_xy,
                    progress_index=ctx.gt_progress_index,
                    horizon=int(config.action_horizon),
                    target_path_length_m=float(config.target_path_length_m),
                )
                if sampled is not None:
                    keypoints, _, _ = sampled
                    candidate_chunk = path_geometry.keypoints_to_relative_actions(keypoints, int(config.action_horizon))
                    if float(np.abs(candidate_chunk).max()) > 1e-6:
                        teacher_chunk = candidate_chunk
                        local_traj = np.stack(
                            [path_geometry.relative_pose_xyyaw(keypoints[0], point) for point in keypoints],
                            axis=0,
                        ).astype(np.float32)
                        actions = [
                            int(a)
                            for a in trajectory_to_discrete_actions_close_to_goal(
                                local_traj,
                                max_actions=int(config.action_horizon),
                                yaw_unit="degree",
                                positive_yaw_action=int(config.positive_yaw_action),
                            )
                        ]
                        weight = 1.0
                return DaggerLabel(
                    teacher_action_chunk=teacher_chunk,
                    execution_action_chunk=None,
                    teacher_actions_discrete=actions,
                    failure_type="gt_divergence_habitat_oracle_rejoin",
                    oracle_stop_label=0,
                    correction_weight=weight,
                    execute_actions_discrete=execute_actions,
                    oracle_goal_gps=goal_gps,
                    oracle_goal_progress_index=goal_idx,
                )
            else:
                divergent_tail = list(ctx.divergent_action_tail or [])
                if not divergent_tail:
                    return DaggerLabel(
                        teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                        execution_action_chunk=None,
                        teacher_actions_discrete=[],
                        failure_type="gt_divergence_missing_reference_and_tail",
                        oracle_stop_label=int(ctx.wants_stop),
                        correction_weight=0.0,
                    )
                actions, teacher_chunk = inverse_actions_label(
                    divergent_tail,
                    int(config.action_horizon),
                    positive_yaw_action=int(config.positive_yaw_action),
                )
                execute_actions = inverse_habitat_actions(divergent_tail)
                failure_type = "gt_divergence_inverse_recovery"
            return DaggerLabel(
                teacher_action_chunk=teacher_chunk,
                execution_action_chunk=teacher_chunk.copy(),
                teacher_actions_discrete=actions,
                failure_type=failure_type,
                oracle_stop_label=0,
                correction_weight=1.0,
                execute_actions_discrete=execute_actions,
                teacher_execute_horizon=min(
                    len(execute_actions), int(config.action_horizon)
                ),
            )

        if (
            is_sliding_forward
            and ctx.stagnation_count >= config.wall_stagnation_trigger_steps
        ):
            ref_xy = self._reference_xy(ctx, metrics)
            goal = None
            if ref_xy is not None:
                goal = oracle_goal_label(
                    current_pose=np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4],
                    reference_xy=ref_xy,
                    progress_index=ctx.gt_progress_index,
                    config=config,
                )
            if goal is None:
                return DaggerLabel(
                    teacher_action_chunk=np.zeros(
                        (config.action_horizon, 4), dtype=np.float32
                    ),
                    execution_action_chunk=None,
                    teacher_actions_discrete=[],
                    failure_type="wall_hit_native_oracle_unavailable",
                    oracle_stop_label=0,
                    correction_weight=0.0,
                    intervene_flags=np.zeros(
                        (config.action_horizon,), dtype=bool
                    ),
                    loss_weights=np.zeros(
                        (config.action_horizon,), dtype=np.float32
                    ),
                    record_disposition="discard_cycle",
                    abort_episode=True,
                )
            _, _, _, goal_gps, goal_idx = goal
            return DaggerLabel(
                teacher_action_chunk=np.zeros(
                    (config.action_horizon, 4), dtype=np.float32
                ),
                execution_action_chunk=None,
                teacher_actions_discrete=[],
                failure_type="wall_hit_native_oracle_rejoin",
                oracle_stop_label=0,
                correction_weight=1.0,
                execute_actions_discrete=[],
                oracle_goal_gps=goal_gps,
                oracle_goal_progress_index=goal_idx,
                immediate_oracle_rejoin=True,
            )

        if ctx.recon_traj_4d is not None:
            arr = np.asarray(ctx.recon_traj_4d, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= config.action_horizon:
                return DaggerLabel(
                    teacher_action_chunk=arr[: config.action_horizon, :4].copy(),
                    execution_action_chunk=None,
                    teacher_actions_discrete=([] if first_action is None else [first_action]),
                    failure_type="student_agree",
                    oracle_stop_label=int(ctx.wants_stop),
                    correction_weight=0.0,
                )

        if first_action is None:
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=[],
                failure_type="student_fallback",
                oracle_stop_label=int(ctx.wants_stop),
                correction_weight=0.0,
            )

        return DaggerLabel(
            teacher_action_chunk=make_recovery_action_chunk(
                first_action,
                horizon=config.action_horizon,
                positive_yaw_action=int(config.positive_yaw_action),
            ),
            execution_action_chunk=None,
            teacher_actions_discrete=[first_action],
            failure_type="student_fallback",
            oracle_stop_label=int(first_action == 0),
            correction_weight=0.0,
        )


@dataclass
class _OrchestrationOutcome:
    """Explicit contract between the orchestration decision and the record.

    Built in one place (DaggerCollector._orchestrate) and applied in one place
    (_apply_orchestration_to_record) — no implicit local-variable threading
    across record().
    """

    label: DaggerLabel
    phase: str | None = None
    emit_goal: tuple[list[float], int | None] | None = None
    suppress_oracle: bool = False
    objectnav_control: dict[str, Any] | None = None


@dataclass(frozen=True)
class _PreparedDaggerRecord:
    record_for_index: dict[str, Any]
    frames: tuple[DaggerFramePayload, ...]
    reference_path_sidecar: tuple[Path, dict[str, Any]] | None = None


class DaggerCollector:
    def __init__(self, config: DaggerConfig, teacher: DaggerTeacher | None = None):
        from .objectnav_orchestrator import ObjectNavOrchestrator
        self.objectnav_orchestrator = ObjectNavOrchestrator()
        self.config = config
        self._warned_client_machine = False
        # Escort waypoint-skip ladder: sparse reference keypoints can be
        # physically unreachable for the follower (e.g. a point inside stair
        # geometry). When escort stalls, aim past the stuck keypoint instead
        # of re-emitting it forever.
        self._escort_stagnant = 0
        self._escort_skip = 0
        # Correction-cycle id: every intervention event (trigger->post_error/
        # rejoin/escort entry, or a gt_dense official_goal block) gets one id;
        # all its samples share it so offline curation can cap "K samples per
        # cycle" without re-collection. 0 = no event yet.
        self._correction_cycle_id = 0
        self._in_official_goal = False
        self.orchestrator = OracleRejoinOrchestrator(
            post_error_distance_m=float(config.post_error_distance_m),
            hold_distance_m=float(config.orchestration_hold_distance_m),
            rejoin_max_distance_m=float(config.orchestration_rejoin_max_distance_m),
            rejoin_done_error_m=float(config.gt_divergence_abs_m),
            stop_at_final=bool(config.stop_at_final),
            stop_radius_m=float(config.stop_at_final_radius_m),
            finish_escort=bool(config.finish_escort),
            max_correction_cycles=int(config.max_correction_cycles),
        )
        self.teacher = teacher or HeuristicDaggerTeacher()
        self._frame_store = DaggerFrameStore()
        self._reference_cache: dict[str, Any] = {"key": None, "ref": None}
        self._pending_cycle_records: list[_PreparedDaggerRecord] = []
        self._pending_cycle_frames: dict[Path, DaggerFramePayload] = {}
        self._pending_cycle_active = False

    @classmethod
    def from_env(
        cls,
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
    ) -> "DaggerCollector":
        return cls(
            resolve_dagger_config_from_env(
                default_output_dir=default_output_dir,
                model_path=model_path,
                prompt_path=prompt_path,
                trajectory_representation=trajectory_representation,
                action_norm_mode=action_norm_mode,
                action_horizon=action_horizon,
                valid_action_dim=valid_action_dim,
                positive_yaw_action=positive_yaw_action,
                nominal_execute_horizon=nominal_execute_horizon,
            )
        )

    def describe(self) -> str:
        cfg = self.config
        return (
            f"enabled={cfg.enabled} dir={cfg.output_dir} every_n={cfg.every_n} "
            f"near_goal={cfg.near_goal_m:.2f}m "
            f"wall_stagnation_trigger={cfg.wall_stagnation_trigger_steps} "
            f"execute_corrections={cfg.execute_corrections} single_step={cfg.single_step_student} "
            f"gt_divergence_delta={cfg.gt_divergence_delta_m:.2f} "
            f"gt_divergence_abs={cfg.gt_divergence_abs_m:.2f} "
            f"inverse_rejoin={cfg.inverse_rejoin_steps}x{cfg.inverse_rejoin_lookahead_points} "
            f"oracle_radius={cfg.oracle_goal_radius_m:.2f} oracle_max_steps={cfg.oracle_max_steps} "
            f"oracle_forward={cfg.oracle_rejoin_min_forward_m:.2f}m "
            f"target_path_length={cfg.target_path_length_m:.2f}m "
            f"teacher_label_mode={cfg.teacher_label_mode} "
            f"post_error_distance_m={cfg.post_error_distance_m:.2f} "
            f"mode={cfg.dagger_mode} beta={cfg.beta} "
            f"dataset_format={cfg.dataset_format}"
        )

    def reset_episode(self) -> None:
        from .objectnav_orchestrator import ObjectNavOrchestrator
        self.objectnav_orchestrator = ObjectNavOrchestrator()
        self.orchestrator.reset()
        self._warned_client_machine = False
        self._escort_stagnant = 0
        self._escort_skip = 0
        self._correction_cycle_id = 0
        self._reference_cache = {"key": None, "ref": None}
        self._pending_cycle_records = []
        self._pending_cycle_frames = {}
        self._pending_cycle_active = False
        reset_teacher = getattr(self.teacher, "reset_episode", None)
        if callable(reset_teacher):
            reset_teacher()
        self._in_official_goal = False

    def episode_receipt(self, debug_base_dir: Path) -> dict[str, Any] | None:
        """Seal persisted correction cycles; pending cycles never enter the index."""
        if not self.config.enabled:
            return None
        root = self.config.output_dir
        if not root.is_absolute():
            root = debug_base_dir / root
        root.mkdir(parents=True, exist_ok=True)
        index = root / "all_samples.jsonl"
        with index.open("ab") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        return record_index_receipt(index)

    def _orchestrate_objectnav(self, ctx, label, cfg):
        if not cfg.execute_corrections:
            return _OrchestrationOutcome(label=label)
        contract = label.teacher_action_contract
        teacher = OBJECTNAV_TEACHERS[label.label_source]
        agreement = {"matching_turn": False}
        if (self.objectnav_orchestrator.phase == "student"
                and not ctx.wants_stop and not label.oracle_stop_label):
            agreement = teacher.action_agreement(ctx.recon_traj_4d_discrete, contract=contract)
        previous_corrections = self.objectnav_orchestrator.corrections
        control = self.objectnav_orchestrator.step(
            distance=float(contract["fixed_target_distance_m"]),
            native_step=int(contract["source_step"]),
            clock=teacher.progress_clock(contract),
            policy=teacher.recovery_policy(cfg),
            wants_stop=bool(ctx.wants_stop), teacher_stop=bool(label.oracle_stop_label),
            matching_turn=agreement["matching_turn"],
            matching_forward=agreement.get("matching_forward", False),
            forward_turn_mismatch=agreement.get("forward_turn_mismatch", False),
            position_xy=teacher.progress_position(contract),
        )
        control["action_agreement"] = agreement
        phase = control["phase"]
        if ((control["previous_phase"] == "student" and phase in {"correction", "escort"})
                or control["correction_count"] > previous_corrections):
            self._correction_cycle_id += 1
        label = replace(
            label, execute_teacher=phase in {"correction", "escort", "stop_at_final"},
            correction_weight=1.0 if phase in {"correction", "stop_at_final"} else 0.0,
            failure_type=f"{teacher.failure_prefix}_{control['reason']}",
        )
        if phase == "abort":
            label = replace(label, abort_episode=True, record_disposition="discard_cycle",
                            failure_type=f"{teacher.failure_prefix}_teacher_unavailable_no_goal_progress",
                            loss_weights=np.zeros((cfg.action_horizon,), dtype=np.float32))
        return _OrchestrationOutcome(label=label, phase=phase, objectnav_control=control)

    def _orchestrate(
        self,
        ctx: DaggerStepContext,
        label: DaggerLabel,
        cfg: DaggerConfig,
        *,
        client_machine_flag: bool,
    ) -> "_OrchestrationOutcome":
        """Server-side correction schedule for this request (sim-agnostic).

        Decides — in one place — whether the response stops the episode
        (stop-at-final), keeps the oracle driving (rejoin/hold/official_goal),
        or holds the oracle back while the student keeps driving (post_error).
        """
        if label.label_source in {
            "dynamic_tracking_runtime_teacher",
            EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
        }:
            return _OrchestrationOutcome(label=label)
        if label.abort_episode:
            return _OrchestrationOutcome(label=label)
        if label.label_source in OBJECTNAV_TEACHERS:
            return self._orchestrate_objectnav(ctx, label, cfg)
        if client_machine_flag and not getattr(self, "_warned_client_machine", False):
            self._warned_client_machine = True
            logger.warning(
                "Request carries dagger_force_teacher_label — a client-side "
                "DAgger phase machine appears to be running. Client-side "
                "orchestration was removed; update the benchmark checkout "
                "(the server owns all correction phases)."
            )

        previous_phase = self.orchestrator.phase
        prev_intervening = self.orchestrator.oracle_driving() or previous_phase == "post_error"
        ref_xy = resolve_reference_xy(ctx, self._reference_cache)
        raw_obs = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        obs_metrics = raw_obs.get("metrics", {})
        obs_metrics = obs_metrics if isinstance(obs_metrics, dict) else {}
        distance_to_goal = metric_float(obs_metrics, "distance_to_goal", None)
        is_gt_dense = is_gt_dense_mode(cfg.dagger_mode)
        oracle_driving = is_gt_dense or self.orchestrator.oracle_driving()
        if (
            cfg.execute_corrections
            and oracle_driving
            and self.orchestrator.should_stop_at_final(distance_to_goal)
        ):
            # The oracle drove the agent inside the goal radius: emit STOP
            # with a stop-teacher sample — label and action originate from
            # the same place, so they can never disagree. Plain eval never
            # reaches here (collector disabled / corrections off).
            self.orchestrator.reset()
            return _OrchestrationOutcome(
                label=DaggerLabel(
                    teacher_action_chunk=np.zeros((cfg.action_horizon, 4), dtype=np.float32),
                    execution_action_chunk=None,
                    teacher_actions_discrete=[0],
                    failure_type="orchestrated_stop_at_final",
                    oracle_stop_label=1,
                    correction_weight=1.0,
                    execute_actions_discrete=[0],
                    loss_weights=np.ones((cfg.action_horizon,), dtype=np.float32),
                    label_source="reference_path_expert",
                ),
                phase="stop_at_final",
            )

        if is_gt_dense:
            # gt_dense bypasses the phase machine: the teacher already emits
            # an oracle goal every request by design. The only intervention is
            # the official_goal handoff — when the teacher wants to STOP at
            # the reference end while the official goal is still outside the
            # stop radius, keep the oracle driving toward the official goal
            # (parity with the default client's official_goal phase).
            wants_stop = bool(label.teacher_actions_discrete) and int(label.teacher_actions_discrete[0]) == 0
            official = obs_metrics.get("goal_gps")
            if (
                cfg.execute_corrections
                and cfg.stop_at_final
                and wants_stop
                and isinstance(official, (list, tuple))
                and len(official) >= 2
                and distance_to_goal is not None
                and distance_to_goal > self.orchestrator.stop_radius_m
            ):
                if not self._in_official_goal:
                    self._in_official_goal = True
                    self._correction_cycle_id += 1
                return _OrchestrationOutcome(
                    label=replace(
                        label,
                        correction_weight=0.0,
                        failure_type="orchestrated_official_goal",
                        oracle_goal_gps=None,
                        oracle_goal_progress_index=None,
                        execute_actions_discrete=None,
                    ),
                    phase="official_goal",
                    emit_goal=([float(official[0]), float(official[1])], None),
                )
            self._in_official_goal = False
            return _OrchestrationOutcome(label=label)

        # hard_failure path: the phase machine owns the schedule.
        decision = self.orchestrator.step(
            oracle_triggered=label.oracle_goal_gps is not None,
            immediate_rejoin=bool(label.immediate_oracle_rejoin),
            gt_path_error_m=ctx.gt_path_error_m,
            reference_available=ref_xy is not None,
            move_dist_m=float(ctx.move_dist),
            post_error_action_disagreement=(
                previous_phase == "post_error"
                and cfg.execute_corrections
                and cfg.single_step_student
                and cfg.trajectory_representation == "step_delta"
                and label.label_source == REPLAY_TEACHER_LABEL_MODE
                and not ctx.wants_stop
                and replay_student_action_disagrees(
                    ctx.recon_traj_4d, label.teacher_action_chunk, label.teacher_actions_discrete,
                )
            ),
        )
        # Use THIS request's selected phase, including a rejoin/hold handoff.
        # A wrongful STOP ends student control and enters terminal escort.
        # Include post_error's budget-expiry request, which may already have
        # selected rejoin. Native ObjectNav keeps its own STOP handling above.
        student_stops = bool(ctx.wants_stop)
        student_stuck = int(ctx.stagnation_count) >= int(cfg.stuck_escort_steps)
        if (
            cfg.execute_corrections
            and ref_xy is not None
            and distance_to_goal is not None
            and distance_to_goal > self.orchestrator.stop_radius_m
        ):
            stop_from_student_phase = (
                decision.phase in {"normal", "post_error"} or previous_phase == "post_error"
            )
            if student_stops and int(label.oracle_stop_label) == 0 and stop_from_student_phase:
                decision = self.orchestrator.enter_escort()
                if prev_intervening and previous_phase != "post_error":
                    # A handoff followed by another wrong STOP is a new event;
                    # a STOP inside post_error completes that existing event.
                    self._correction_cycle_id += 1
            elif student_stuck and decision.phase == "normal" and self.orchestrator.finish_escort:
                decision = self.orchestrator.enter_escort()
        if decision.zero_correction_weight:
            label = replace(
                label,
                correction_weight=0.0,
                failure_type=f"orchestrated_{decision.phase}",
            )
        suppress_oracle = decision.suppress_oracle or (
            decision.phase == "normal" and label.oracle_goal_gps is not None
        )
        if suppress_oracle and label.oracle_goal_gps is not None:
            label = replace(
                label,
                oracle_goal_gps=None,
                oracle_goal_progress_index=None,
                execute_actions_discrete=None,
            )
        if decision.phase == "escort":
            if float(ctx.move_dist) < 0.05:
                self._escort_stagnant += 1
            else:
                self._escort_stagnant = 0
            if self._escort_stagnant >= 4 and ref_xy is not None:
                if self._escort_skip < len(ref_xy) - 1:
                    self._escort_skip += 1
                    logger.info(
                        "Escort stalled; skipping ahead %d reference keypoint(s).",
                        self._escort_skip,
                    )
                self._escort_stagnant = 0
        else:
            self._escort_stagnant = 0
            self._escort_skip = 0

        emit_goal = None
        if decision.emit_oracle_goal and ref_xy is not None:
            emission_progress = int(ctx.gt_progress_index or 0)
            if decision.phase == "escort":
                emission_progress += self._escort_skip
            goal = oracle_goal_label(
                current_pose=np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4],
                reference_xy=ref_xy,
                progress_index=emission_progress,
                config=cfg,
            )
            if goal is not None:
                goal_gps, goal_idx = goal[3], goal[4]
                if cfg.stop_at_final and goal_idx >= len(ref_xy) - 1:
                    # Reference exhausted but goal not reached: target the
                    # official episode goal (standard metrics key, model
                    # frame) when the adapter provides it.
                    official = obs_metrics.get("goal_gps")
                    if isinstance(official, (list, tuple)) and len(official) >= 2:
                        goal_gps = [float(official[0]), float(official[1])]
                emit_goal = (goal_gps, goal_idx)
        if decision.phase != "normal" and not prev_intervening:
            self._correction_cycle_id += 1
        return _OrchestrationOutcome(
            label=label,
            phase=decision.phase,
            emit_goal=emit_goal,
            suppress_oracle=suppress_oracle,
        )

    @staticmethod
    def _apply_orchestration_to_record(
        record: dict[str, Any], outcome: "_OrchestrationOutcome", cfg: DaggerConfig
    ) -> None:
        """Apply an orchestration outcome to the canonical record/response.

        Independent of how the outcome was produced — phase machine, gt_dense
        official_goal, or stop-at-final all take the same path here.
        """
        if outcome.phase is not None:
            record["orchestration_phase"] = outcome.phase
        if outcome.objectnav_control is not None:
            record["objectnav_control"] = copy.deepcopy(outcome.objectnav_control)
        if outcome.suppress_oracle:
            for key in (
                "execute_teacher",
                "execute_teacher_actions",
                "execute_teacher_action_chunk",
                "teacher_wants_stop",
                "teacher_execute_horizon",
                "oracle_goal_gps",
                "oracle_goal_progress_index",
                "oracle_goal_radius_m",
                "oracle_max_steps",
                "post_error_student_steps",
            ):
                record.pop(key, None)
        if outcome.emit_goal is not None and cfg.execute_corrections:
            goal_gps, goal_idx = outcome.emit_goal
            # Server-orchestrated oracle drive: empty action list + oracle
            # goal; clients navigate with their native planner. Any post-error
            # budget was already consumed server-side.
            record["execute_teacher"] = True
            record["execute_teacher_actions"] = []
            record["teacher_wants_stop"] = False
            record["oracle_goal_gps"] = [float(x) for x in goal_gps]
            record["oracle_goal_progress_index"] = goal_idx
            record["oracle_goal_radius_m"] = float(cfg.oracle_goal_radius_m)
            record["oracle_max_steps"] = int(cfg.oracle_max_steps)
            record["post_error_student_steps"] = 0

    @staticmethod
    def _execution_record(
        *,
        ctx: DaggerStepContext,
        label: DaggerLabel,
        outcome: "_OrchestrationOutcome",
        cfg: DaggerConfig,
        student_action: np.ndarray | None,
        intervene_flags: np.ndarray,
        loss_weights: np.ndarray,
    ) -> dict[str, Any]:
        """Execution/label fields needed every request, even when not persisted."""

        record: dict[str, Any] = {
            "student_actions_discrete": [int(a) for a in ctx.actions_list],
            "student_wants_stop": bool(ctx.wants_stop),
            "student_action_chunk": student_action,
            "teacher_actions_discrete": [int(a) for a in label.teacher_actions_discrete],
            "teacher_action_chunk": label.teacher_action_chunk,
            "intervene_flags": intervene_flags,
            "loss_weights": loss_weights,
            "label_source": label.label_source,
            "oracle_stop_label": int(label.oracle_stop_label),
            "correction_weight": float(label.correction_weight),
            "failure_type": label.failure_type,
            "abort_episode": bool(label.abort_episode),
        }
        if isinstance(ctx.sim_obs.raw, dict) and "dynamic_tracking_observation" in ctx.sim_obs.raw:
            record["dynamic_tracking_observation"] = copy.deepcopy(ctx.sim_obs.raw["dynamic_tracking_observation"])
        if label.teacher_action_contract is not None:
            record["teacher_action_contract"] = copy.deepcopy(label.teacher_action_contract)
        if (
            cfg.execute_corrections
            and not outcome.suppress_oracle
            and (float(label.correction_weight) > 0.0 or label.execute_teacher)
        ):
            execute_actions = (
                label.execute_actions_discrete
                if label.execute_actions_discrete is not None
                else label.teacher_actions_discrete
            )
            record["execute_teacher"] = True
            record["execute_teacher_actions"] = [int(a) for a in execute_actions]
            record["teacher_wants_stop"] = [int(a) for a in execute_actions] == [0]
            uses_oracle = label.oracle_goal_gps is not None
            if not uses_oracle and not record["teacher_wants_stop"]:
                if label.teacher_execute_horizon is None:
                    raise ValueError(
                        "direct teacher intervention requires teacher_execute_horizon"
                    )
                teacher_horizon = int(label.teacher_execute_horizon)
                if not 1 <= teacher_horizon <= int(cfg.action_horizon):
                    raise ValueError(
                        "teacher_execute_horizon must be within the action horizon"
                    )
                record["teacher_execute_horizon"] = teacher_horizon
            if label.execution_action_chunk is not None:
                execution_chunk = np.asarray(
                    label.execution_action_chunk, dtype=np.float32
                )
                expected_shape = (int(cfg.action_horizon), 4)
                if execution_chunk.shape != expected_shape:
                    raise ValueError(
                        "DAgger execution_action_chunk must have shape "
                        f"{expected_shape}, got {execution_chunk.shape}"
                    )
                if not np.all(np.isfinite(execution_chunk)):
                    raise ValueError(
                        "DAgger execution_action_chunk must contain finite values"
                    )
                record["execute_teacher_action_chunk"] = execution_chunk.copy()
            elif (
                not execute_actions
                and label.oracle_goal_gps is None
                and int(label.oracle_stop_label) == 0
            ):
                raise ValueError(
                    "continuous teacher intervention requires execution_action_chunk"
                )
            if label.oracle_goal_gps is not None:
                record["oracle_goal_gps"] = [float(x) for x in label.oracle_goal_gps]
                record["oracle_goal_progress_index"] = label.oracle_goal_progress_index
                record["oracle_goal_radius_m"] = float(cfg.oracle_goal_radius_m)
                record["oracle_max_steps"] = int(cfg.oracle_max_steps)
                record["post_error_student_steps"] = int(label.post_error_student_steps or 0)

        DaggerCollector._apply_orchestration_to_record(record, outcome, cfg)
        return record

    def _prepare_record(
        self,
        *,
        ctx: DaggerStepContext,
        execution_record: dict[str, Any],
        cfg: DaggerConfig,
    ) -> _PreparedDaggerRecord:
        step_id = ctx.sim_obs.step_id
        root = cfg.output_dir if cfg.output_dir.is_absolute() else ctx.debug_base_dir / cfg.output_dir
        episode_id = ctx.sim_obs.episode_id or ctx.instruction
        episode_dir = root / sanitize_episode_id(episode_id)
        understander_frames = list(ctx.understander_frames or [])
        understander_indices = np.asarray(
            ctx.understander_indices,
            dtype=np.int64,
        ).reshape(-1)
        understander_states_xyzyaw = np.asarray(
            ctx.understander_states_xyzyaw,
            dtype=np.float32,
        )
        if (
            understander_states_xyzyaw.ndim != 2
            or understander_states_xyzyaw.shape[1] < 4
        ):
            raise ValueError(
                "DAgger understander_states_xyzyaw must have shape [N, 4], "
                f"got {understander_states_xyzyaw.shape}"
            )
        history_lengths = {
            len(understander_frames),
            int(understander_indices.shape[0]),
            int(understander_states_xyzyaw.shape[0]),
        }
        if len(history_lengths) != 1 or not understander_frames:
            raise ValueError(
                "DAgger understander history must align images, indices, and poses: "
                f"images={len(understander_frames)} "
                f"indices={understander_indices.shape[0]} "
                f"poses={understander_states_xyzyaw.shape[0]}"
            )
        if np.any(understander_indices < 0):
            raise ValueError(
                "DAgger understander frame indices must be non-negative: "
                f"{understander_indices.tolist()}"
            )
        understander_states_xyzyaw = understander_states_xyzyaw[:, :4]
        if not np.all(np.isfinite(understander_states_xyzyaw)):
            raise ValueError("DAgger understander_states_xyzyaw must contain finite values")

        frame_payloads: dict[Path, DaggerFramePayload] = {}
        understander_image_paths: list[str] = []
        canonical_image_size: tuple[int, int] | None = None
        for frame_identity, frame in zip(
            understander_indices.tolist(),
            understander_frames,
            strict=True,
        ):
            payload = self._frame_store.prepare(
                episode_dir=episode_dir,
                identity=int(frame_identity),
                view="front",
                image=frame,
            )
            frame_size = (int(payload.rgb.shape[1]), int(payload.rgb.shape[0]))
            if canonical_image_size is None:
                canonical_image_size = frame_size
            elif frame_size != canonical_image_size:
                raise ValueError(
                    "DAgger understander frames must share one image size: "
                    f"expected={canonical_image_size} got={frame_size}"
                )
            self._frame_store.merge(frame_payloads, payload)
            understander_image_paths.append(str(payload.path))

        current_view_image_paths: dict[str, str] = {}
        for view_name in NAVIGATION_RGB_VIEWS:
            payload = self._frame_store.prepare(
                episode_dir=episode_dir,
                identity=ctx.current_frame_index,
                view=view_name,
                image=ctx.current_view_rgbs[view_name],
                size=canonical_image_size,
            )
            self._frame_store.merge(frame_payloads, payload)
            current_view_image_paths[view_name] = str(payload.path)

        metrics = {}
        if isinstance(ctx.sim_obs.raw, dict) and isinstance(ctx.sim_obs.raw.get("metrics"), dict):
            metrics = first_json_safe_metric(ctx.sim_obs.raw["metrics"])
        bulky_reference = {
            key: metrics.pop(key) for key in ("reference_path_gps", "reference_path_xy_cm") if key in metrics
        }
        reference_path_sidecar = (
            (episode_dir / "reference_path.json", bulky_reference)
            if bulky_reference
            else None
        )

        raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        persistent_execution_record = copy.deepcopy({
            key: value
            for key, value in execution_record.items()
            if key != "execute_teacher_action_chunk"
        })
        representation = cfg.trajectory_representation or STEP_DELTA
        teacher_contract = persistent_execution_record.setdefault("teacher_action_contract", {})
        source_representation = teacher_contract.get("trajectory_representation", STEP_DELTA)
        if source_representation != representation:
            if (source_representation, representation) != (STEP_DELTA, CHUNK_ANCHOR):
                raise ValueError(f"Unsupported DAgger teacher label conversion {source_representation!r} to {representation!r}")
            persistent_execution_record["teacher_action_chunk"] = relative_deltas_to_absolute(
                persistent_execution_record["teacher_action_chunk"]
            )
        teacher_contract["trajectory_representation"] = representation
        record = {
            "schema": "enactive_dagger_v1",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_path": cfg.model_path,
            "prompt_path": cfg.prompt_path,
            "assignment_id": ctx.sim_obs.assignment_id,
            "env_id": ctx.sim_obs.env_id,
            "request_id": ctx.sim_obs.request_id,
            "episode_id": ctx.sim_obs.episode_id,
            "scene_id": ctx.sim_obs.scene_id,
            "task_type": ctx.sim_obs.task_type,
            "split": ctx.sim_obs.split,
            "suite": raw.get("suite"),
            "dataset_index": raw.get("dataset_index"),
            "official_episode_id": raw.get("official_episode_id"),
            "instruction": ctx.instruction,
            "step_id": step_id,
            "image_path": current_view_image_paths["front"],
            "current_view_image_paths": current_view_image_paths,
            "understander_image_paths": understander_image_paths,
            "debug_base_dir": str(ctx.debug_base_dir),
            "state_xyzyaw": np.asarray(ctx.current_state, dtype=np.float32).reshape(-1)[:4],
            "global_state_xyzyaw": (
                np.asarray(ctx.current_global, dtype=np.float32).reshape(-1)[:4]
                if ctx.current_global is not None
                else None
            ),
            "understander_indices": understander_indices,
            "understander_states_xyzyaw": understander_states_xyzyaw,
            "past_actions_key": np.asarray(ctx.past_actions_key, dtype=np.float32),
            "past_actions_interp": ctx.past_actions_interp.detach().cpu().float().numpy(),
            "hist_token_text": ctx.hist_token_text,
            "summary_used": ctx.summary_used,
            "summary_active_after_step": ctx.summary_active_after_step,
            "raw_text": ctx.raw_text,
            **persistent_execution_record,
            "persisted": True,
            "dagger_mode": cfg.dagger_mode,
            "beta": cfg.beta,
            "metrics_before": metrics,
            "reference_path_gps": (
                bulky_reference.get("reference_path_gps")
                if bulky_reference.get("reference_path_gps") is not None
                else raw.get("reference_path_gps")
            ),
            "pred_endpoint_dist_m": ctx.pred_endpoint_dist_m,
            "physical_move_m": float(ctx.move_dist),
            "stagnation_count": int(ctx.stagnation_count),
            "gt_path_error_m": ctx.gt_path_error_m,
            "gt_path_error_delta_m": ctx.gt_path_error_delta_m,
            "gt_progress_index": ctx.gt_progress_index,
            "consecutive_gt_divergence_count": int(ctx.consecutive_gt_divergence_count),
            "divergent_action_tail": [int(action) for action in (ctx.divergent_action_tail or [])],
            "force_teacher_label": bool(ctx.force_teacher_label),
            "stop_reason": ctx.stop_reason,
            "stop_gate": ctx.stop_gate_debug,
            "correction_cycle_id": int(self._correction_cycle_id),
            "trajectory_representation": representation,
            "action_norm_mode": cfg.action_norm_mode,
            "action_horizon": int(cfg.action_horizon),
            "valid_action_dim": int(cfg.valid_action_dim),
            "recon_traj_4d_discrete": ctx.recon_traj_4d_discrete,
        }

        if record["label_source"] == EVTBENCH_REPLAY_TEACHER_LABEL_MODE:
            # Persist the same validated shadow request used for this label, not
            # the future student trajectory. Offline labels share these inputs.
            record["dagger_teacher_rollout"] = copy.deepcopy(raw["dagger_teacher_rollout"])
            record["dynamic_execution_control"] = copy.deepcopy(raw["dynamic_execution_control"])
            record["native_step"] = int(raw["native_step"])

        jsonl_path = episode_dir / "samples.jsonl"
        record_for_index = copy.deepcopy(
            {**record, "episode_sample_path": str(jsonl_path)}
        )
        return _PreparedDaggerRecord(
            record_for_index=record_for_index,
            frames=tuple(frame_payloads.values()),
            reference_path_sidecar=reference_path_sidecar,
        )

    @staticmethod
    def _materialize_reference_path(
        reference_path_sidecar: tuple[Path, dict[str, Any]] | None,
    ) -> None:
        if reference_path_sidecar is None:
            return
        sidecar, payload = reference_path_sidecar
        if sidecar.exists():
            return
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with open(sidecar, "w", encoding="utf-8") as handle:
            json.dump(to_jsonable(payload), handle)

    def _materialize_prepared_record(
        self,
        prepared: _PreparedDaggerRecord,
    ) -> None:
        self._frame_store.materialize(prepared.frames)
        self._materialize_reference_path(prepared.reference_path_sidecar)

    @staticmethod
    def _publish_record(record_for_index: dict[str, Any], cfg: DaggerConfig) -> dict[str, Any]:
        root = Path(cfg.output_dir)
        if not root.is_absolute():
            root = Path(record_for_index["debug_base_dir"]) / root
        jsonl_path = Path(record_for_index["episode_sample_path"])
        record = {key: value for key, value in record_for_index.items() if key != "episode_sample_path"}
        append_record(jsonl_path, record)
        append_record(root / "all_samples.jsonl", record_for_index)
        records_dir = root / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        append_record(records_dir / "all_samples.jsonl", record_for_index)
        DatasetViewWriter(
            root=root,
            dataset_format=cfg.dataset_format,
            demonstration_dataset=cfg.demonstration_dataset,
        ).write(record_for_index)
        logger.info(
            "DAgger sample saved: %s failure_type=%s correction_weight=%.1f teacher=%s",
            record_for_index["image_path"],
            record_for_index["failure_type"],
            record_for_index["correction_weight"],
            record_for_index["teacher_actions_discrete"],
        )
        return record_for_index

    def _persist_record(
        self,
        *,
        ctx: DaggerStepContext,
        execution_record: dict[str, Any],
        cfg: DaggerConfig,
    ) -> dict[str, Any]:
        prepared = self._prepare_record(
            ctx=ctx,
            execution_record=execution_record,
            cfg=cfg,
        )
        self._materialize_prepared_record(prepared)
        self._publish_record(prepared.record_for_index, cfg)
        return {**execution_record, "persisted": True}

    def observe(
        self,
        *,
        simulator_obs,
        policy_output: DaggerPolicyOutput,
        model_features: DaggerModelFeatures,
        rollout_metrics: DaggerRolloutMetrics,
    ) -> dict[str, Any] | None:
        """Record one closed-loop step from normalized simulator/model outputs.

        This is the preferred integration point for inference servers.  It keeps
        model-specific feature packaging outside the collector and avoids making
        new simulator clients depend on the archived ``DaggerStepContext`` shape.
        """

        return self.record(
            DaggerStepContext(
                sim_obs=simulator_obs,
                debug_base_dir=model_features.debug_base_dir,
                raw_rgb_np=model_features.raw_rgb_np,
                current_view_rgbs=model_features.current_view_rgbs,
                current_frame_index=model_features.current_frame_index,
                understander_frames=model_features.understander_frames,
                instruction=model_features.instruction,
                current_state=model_features.current_state,
                current_global=model_features.current_global,
                understander_indices=model_features.understander_indices,
                understander_states_xyzyaw=(
                    model_features.understander_states_xyzyaw
                ),
                past_actions_key=model_features.past_actions_key,
                past_actions_interp=model_features.past_actions_interp,
                hist_token_text=model_features.hist_token_text,
                summary_used=model_features.summary_used,
                summary_active_after_step=model_features.summary_active_after_step,
                raw_text=policy_output.raw_text,
                actions_list=policy_output.actions_discrete,
                wants_stop=bool(policy_output.wants_stop),
                stop_reason=policy_output.stop_reason,
                pred_endpoint_dist_m=policy_output.pred_endpoint_dist_m,
                recon_traj_4d=policy_output.action_chunk,
                recon_traj_4d_discrete=policy_output.action_chunk_discrete,
                move_dist=float(rollout_metrics.move_dist),
                stagnation_count=int(rollout_metrics.stagnation_count),
                gt_path_error_m=rollout_metrics.gt_path_error_m,
                gt_path_error_delta_m=rollout_metrics.gt_path_error_delta_m,
                gt_progress_index=rollout_metrics.gt_progress_index,
                consecutive_gt_divergence_count=int(rollout_metrics.consecutive_gt_divergence_count),
                divergent_action_tail=rollout_metrics.divergent_action_tail,
                stop_gate_debug=rollout_metrics.stop_gate_debug,
                force_teacher_label=bool(rollout_metrics.force_teacher_label),
            )
        )

    def record(self, ctx: DaggerStepContext) -> dict[str, Any] | None:
        cfg = self.config
        if not cfg.enabled:
            return None
        step_id = ctx.sim_obs.step_id
        should_persist = step_id is None or step_id % cfg.every_n == 0
        # dagger_force_teacher_label in a request means a (removed) client-side
        # DAgger phase machine is running on a stale benchmark checkout —
        # _orchestrate calls it out loudly.
        client_machine_flag = bool(ctx.force_teacher_label)
        if self.orchestrator.phase == "post_error":
            # Divergent states driven during the post-error budget must get
            # teacher labels.
            ctx = replace(ctx, force_teacher_label=True)

        label = self.teacher.label(ctx, cfg)

        outcome = self._orchestrate(ctx, label, cfg, client_machine_flag=client_machine_flag)
        label = outcome.label

        intervene_flags = _default_intervene_flags(label, cfg.action_horizon)
        loss_weights = _default_loss_weights(label, intervene_flags, cfg.action_horizon)
        student_action = (
            np.asarray(ctx.recon_traj_4d, dtype=np.float32)[: cfg.action_horizon, :4]
            if ctx.recon_traj_4d is not None
            else None
        )
        execution_record = self._execution_record(
            ctx=ctx,
            label=label,
            outcome=outcome,
            cfg=cfg,
            student_action=student_action,
            intervene_flags=intervene_flags,
            loss_weights=loss_weights,
        )
        if "dynamic_tracking_observation" in execution_record:
            logger.info("DT_OBSERVATION %s", json.dumps({
                **execution_record["dynamic_tracking_observation"],
                "dataset_index": ctx.sim_obs.raw["dataset_index"],
                "execute_teacher": bool(execution_record.get("execute_teacher", False)),
                "abort_episode": label.abort_episode,
                "disposition": label.record_disposition,
                "failure_type": label.failure_type,
            }))
        disposition = label.record_disposition
        if disposition == "discard_cycle":
            self._pending_cycle_records = []
            self._pending_cycle_frames = {}
            self._pending_cycle_active = False
            return {**execution_record, "persisted": False}
        if disposition == "stage_cycle":
            if not self._pending_cycle_active:
                self._correction_cycle_id += 1
                self._pending_cycle_active = True
            if should_persist:
                prepared = self._prepare_record(
                    ctx=ctx,
                    execution_record=execution_record,
                    cfg=cfg,
                )
                for frame in prepared.frames:
                    self._frame_store.merge(self._pending_cycle_frames, frame)
                self._pending_cycle_records.append(
                    replace(prepared, frames=())
                )
            return {**execution_record, "persisted": False}
        if disposition == "commit_cycle":
            self._frame_store.materialize(self._pending_cycle_frames.values())
            for pending_record in self._pending_cycle_records:
                self._materialize_reference_path(pending_record.reference_path_sidecar)
            for pending_record in self._pending_cycle_records:
                self._publish_record(pending_record.record_for_index, cfg)
            self._pending_cycle_records = []
            self._pending_cycle_frames = {}
            self._pending_cycle_active = False
            if not should_persist:
                return {**execution_record, "persisted": False}
            return self._persist_record(
                ctx=ctx,
                execution_record=execution_record,
                cfg=cfg,
            )
        if not should_persist:
            return {**execution_record, "persisted": False}
        return self._persist_record(
            ctx=ctx,
            execution_record=execution_record,
            cfg=cfg,
        )

    def with_config(self, **kwargs: Any) -> "DaggerCollector":
        return DaggerCollector(replace(self.config, **kwargs), self.teacher)
