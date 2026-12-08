"""OVON fixed-goal shadow-rollout labels for ObjectNav progress control."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, ClassVar

import numpy as np

from .schema import DaggerConfig, DaggerLabel, DaggerStepContext
from .objectnav_action_agreement import planning_prefix
from .objectnav_orchestrator import ObjectNavProgressClock


OVON_TEACHER_LABEL_MODE = "ovon_navmesh_objectnav_v1"
OVON_SUCCESS_DISTANCE_M = 0.25


def _wrap_degrees(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def _shadow_chunk(plan, horizon, length_m):
    from enactive.data.trajectory.sharded.transforms.pose import CanonicalSpatialTrajectoryTransform

    rollout = plan.get("shadow_rollout")
    if not isinstance(rollout, dict) or rollout.get("schema") != "ovon_fixed_goal_shadow_v1":
        raise ValueError("missing OVON shadow rollout")
    required = {"poses_global", "actions", "collisions", "traveled_m", "requested_length_m",
                "stop_reason", "rollout_ms", "main_pose_unchanged"}
    if not required.issubset(rollout):
        raise ValueError("incomplete OVON shadow payload")
    poses = np.asarray(rollout.get("poses_global"), dtype=np.float64)
    actions = rollout.get("actions")
    if (poses.ndim != 2 or poses.shape[1] != 4 or len(poses) < 2
            or not np.isfinite(poses).all() or not isinstance(actions, list)
            or len(actions) != len(poses) - 1
            or any(type(a) is not int or a not in (1, 2, 3) for a in actions)):
        raise ValueError("invalid OVON shadow poses/actions")
    if actions[0] != plan["next_action"] or rollout.get("main_pose_unchanged") is not True:
        raise ValueError("OVON shadow execution/isolation mismatch")
    if not np.isclose(float(rollout["requested_length_m"]), length_m, atol=1e-6, rtol=0):
        raise ValueError("OVON shadow path length config mismatch")
    current = np.asarray(plan.get("current_pose"), dtype=np.float64)
    if (current.shape != (3,) or not np.isfinite(current).all()
            or not np.allclose(current[:2], poses[0, :2], atol=1e-5, rtol=0)
            or abs(_wrap_degrees(math.degrees(current[2]) - poses[0, 3])) > 1e-3):
        raise ValueError("OVON shadow start pose mismatch")
    moved = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
    yaw = (np.diff(poses[:, 3]) + 180) % 360 - 180
    expected_yaw = np.array([{1: 0., 2: 30., 3: -30.}[a] for a in actions])
    turn_mask = np.asarray(actions) != 1
    if (not np.allclose(yaw, expected_yaw, atol=.05, rtol=0)
            or np.any(moved[turn_mask] > 1e-4)
            or not isinstance(rollout["collisions"], list)
            or len(rollout["collisions"]) != len(actions)):
        raise ValueError("OVON shadow primitive/pose mismatch")
    if (moved.sum() <= 1e-7
            or not np.isclose(moved.sum(), float(rollout["traveled_m"]), atol=1e-5)):
        raise ValueError("invalid OVON shadow motion")
    if rollout.get("stop_reason") not in {"path_length", "goal_reached"}:
        raise ValueError("incomplete OVON shadow rollout")
    if rollout["stop_reason"] == "path_length" and moved.sum() < length_m - 1e-5:
        raise ValueError("short OVON shadow rollout")
    # Same spatial canonicalizer as Habitat replay; preserve measured yaw and
    # height instead of deriving yaw from the geometric path tangent.
    origin = poses[0].copy()
    theta = math.radians(origin[3])
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    local = poses.copy()
    local[:, :2] = (poses[:, :2] - origin[:2]) @ rotation
    local[:, 2] -= origin[2]
    local[:, 3] = np.rad2deg(np.unwrap(np.deg2rad(poses[:, 3] - origin[3])))
    transform = CanonicalSpatialTrajectoryTransform(
        action_key="action", past_action_key=None, action_horizon=horizon,
        target_path_length_m=length_m, decel_zone_m=0.0,
    )
    transform.set_metadata({"trajectory_representation": "step_delta"})
    chunk = np.asarray(transform({"action": local})["action"], dtype=np.float32)
    if chunk.shape != (horizon, 4) or not np.isfinite(chunk).all() or not np.any(abs(chunk) > 1e-7):
        raise ValueError("invalid OVON shadow H16 label")
    return chunk


def canonicalize_ovon_teacher_plan(
    plan: Any, *, action_horizon: int, target_path_length_m: float
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], bool]:
    if not isinstance(plan, dict) or plan.get("schema") != "ovon_teacher_plan_v2":
        raise ValueError("missing OVON teacher plan")
    if plan.get("status") != "ready":
        raise ValueError(str(plan.get("reason") or "teacher_unavailable"))
    contract = {
        "schema": OVON_TEACHER_LABEL_MODE,
        "selection_identity": str(plan.get("selection_identity", "")),
        "scene": str(plan.get("scene", "")),
        "episode_id": str(plan.get("episode_id", "")),
        "dataset_index": plan.get("dataset_index"),
        "source_step": plan.get("source_step"),
        "target_identity": plan.get("target_identity"),
        "goal_object_id": plan.get("goal_object_id"),
        "goal_key": plan.get("goal_key"),
        "next_action": plan.get("next_action"),
        "planner_status": "ready",
        "teacher_algorithm": "fixed_goal_shadow_v1",
        "current_pose": plan.get("current_pose"),
        "target_position": plan.get("target_position"),
        "distance_to_goal_m": plan.get("distance_to_goal_m"),
        "fixed_target_distance_m": plan.get("fixed_target_distance_m"),
        "shadow_rollout": plan.get("shadow_rollout"),
    }
    distance = plan.get("distance_to_goal_m")
    if distance is None or not np.isfinite(float(distance)) or float(distance) < 0.0:
        raise ValueError("invalid distance_to_goal_m")
    horizon = int(action_horizon)
    fixed_distance = float(plan.get("fixed_target_distance_m", float("nan")))
    if not np.isfinite(fixed_distance) or fixed_distance < 0:
        raise ValueError("invalid fixed_target_distance_m")
    next_action = plan.get("next_action")
    if type(next_action) is not int or next_action not in {0, 1, 2, 3}:
        raise ValueError("invalid OVON next_action")
    if float(distance) < OVON_SUCCESS_DISTANCE_M:
        if next_action != 0:
            raise ValueError("OVON teacher inside radius did not STOP")
        return np.zeros((horizon, 4), dtype=np.float32), None, contract, True
    if next_action == 0:
        raise ValueError("OVON teacher stopped outside radius")

    chunk = _shadow_chunk(plan, horizon, target_path_length_m)
    execution = np.zeros((horizon, 4), dtype=np.float32)
    if next_action == 1:
        execution[0, 0] = 0.25
    elif next_action == 2:
        execution[0, 3] = 30.0
    else:
        execution[0, 3] = -30.0
    return chunk, execution, contract, False


@dataclass(frozen=True)
class OVONObjectNavTeacher:
    label_mode: ClassVar[str] = OVON_TEACHER_LABEL_MODE
    failure_prefix: ClassVar[str] = "ovon"

    @staticmethod
    def progress_clock(contract: dict[str, Any]) -> ObjectNavProgressClock:
        return ObjectNavProgressClock(
            tick_duration=1.0, no_progress_budget=18.0,
            correction_window=6.0, unit="actions",
        )

    @staticmethod
    def recovery_policy(config: DaggerConfig):
        return config.ovon_recovery

    @staticmethod
    def progress_position(contract):
        return tuple(contract["current_pose"][:2])

    @staticmethod
    def action_agreement(trajectory, *, contract):
        from enactive.runtime.simulator.habitat_utils import trajectory_to_discrete_actions_close_to_goal

        trajectory = planning_prefix(trajectory)
        actions = trajectory_to_discrete_actions_close_to_goal(
            np.concatenate([np.zeros((1, 4), dtype=np.float32), trajectory]),
            step_size=.25, turn_angle_deg=30., yaw_unit="degree", positive_yaw_action=2,
            final_yaw_alignment_distance_m=.25, max_actions=len(trajectory),
        )
        student = (actions or [1])[0]
        teacher = int(contract["next_action"])
        return {"matching_turn": student in (2, 3) and student == teacher,
                "student_native_action": student, "teacher_native_action": teacher,
                "matching_forward": student == teacher == 1,
                "forward_turn_mismatch": ((student == 1 and teacher in (2, 3))
                                          or (teacher == 1 and student in (2, 3)))}

    @staticmethod
    def supports(ctx: DaggerStepContext) -> bool:
        raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        return raw.get("backend") == "ovon" and "ovon_teacher_plan" in raw

    def label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel:
        raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        plan = raw.get("ovon_teacher_plan")
        status = str(plan.get("status", "")) if isinstance(plan, dict) else "unavailable"
        try:
            if not isinstance(plan, dict):
                raise ValueError("missing OVON teacher plan")
            expected = {
                "episode_id": str(ctx.sim_obs.episode_id),
                "dataset_index": raw.get("dataset_index"),
                "source_step": raw.get("native_step"),
            }
            if any(plan.get(key) != value for key, value in expected.items()):
                raise ValueError("OVON teacher plan identity mismatch")
            if str(plan.get("scene", "")) != str(raw.get("source_scene", "")):
                raise ValueError("OVON teacher plan scene mismatch")
            if str(plan.get("selection_identity", "")) != str(raw.get("selection_identity", "")):
                raise ValueError("OVON teacher plan selection identity mismatch")
            chunk, execution, contract, wants_stop = canonicalize_ovon_teacher_plan(
                plan,
                action_horizon=int(config.action_horizon),
                target_path_length_m=float(config.target_path_length_m),
            )
        except (TypeError, ValueError) as exc:
            reason = "".join(
                character.lower() if character.isalnum() else "_" for character in str(exc)
            ).strip("_")
            prefix = "ovon_teacher_precision_limited_" if status == "precision_limited" else "ovon_teacher_unavailable_"
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=[],
                failure_type=prefix + (reason[:160] or "unknown"),
                oracle_stop_label=0,
                correction_weight=0.0,
                intervene_flags=np.zeros((config.action_horizon,), dtype=bool),
                loss_weights=np.zeros((config.action_horizon,), dtype=np.float32),
                label_source=OVON_TEACHER_LABEL_MODE,
                teacher_action_contract={
                    "schema": OVON_TEACHER_LABEL_MODE,
                    "planner_status": status or "unavailable",
                },
                record_disposition="discard_cycle",
                abort_episode=True,
            )

        distance = float(plan["distance_to_goal_m"])
        wrong_stop = bool(ctx.wants_stop and distance >= OVON_SUCCESS_DISTANCE_M)
        failure = "ovon_wrong_stop" if wrong_stop else "ovon_student_agree"
        return DaggerLabel(
            teacher_action_chunk=chunk,
            execution_action_chunk=execution,
            teacher_actions_discrete=[0] if wants_stop else [],
            failure_type="ovon_teacher_stop" if wants_stop else failure,
            oracle_stop_label=int(wants_stop),
            correction_weight=1.0 if wants_stop else 0.0,
            loss_weights=np.ones((config.action_horizon,), dtype=np.float32),
            label_source=OVON_TEACHER_LABEL_MODE,
            teacher_action_contract=contract,
            execute_actions_discrete=[0] if wants_stop else [],
            teacher_execute_horizon=None if wants_stop else 1,
            execute_teacher=bool(wants_stop and config.execute_corrections),
            immediate_oracle_rejoin=False,
        )
