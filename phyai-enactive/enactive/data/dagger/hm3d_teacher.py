"""Pure HM3D ObjectNav navmesh-teacher payload canonicalization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, ClassVar

import numpy as np

from .schema import DaggerConfig, DaggerLabel, DaggerStepContext
from .objectnav_action_agreement import planning_prefix
from .objectnav_orchestrator import ObjectNavProgressClock


HM3D_TEACHER_LABEL_MODE = "hm3d_navmesh_objectnav_v1"


def _wrap_degrees(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def canonicalize_hm3d_teacher_plan(
    plan: Any, *, action_horizon: int, target_path_length_m: float
) -> tuple[np.ndarray, dict[str, Any], bool]:
    from enactive.data.trajectory.sharded.transforms.pose import CanonicalSpatialTrajectoryTransform

    if not isinstance(plan, dict) or plan.get("schema") != "hm3d_teacher_plan_v2":
        raise ValueError("missing HM3D fixed-goal shadow plan")
    if plan.get("status") != "ready":
        raise ValueError(str(plan.get("reason") or "teacher_unavailable"))
    distance = float(plan["distance_to_goal_m"])
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("invalid official goal distance")
    fixed_distance = float(plan.get("fixed_target_distance_m", float("nan")))
    if not np.isfinite(fixed_distance) or fixed_distance < 0:
        raise ValueError("invalid HM3D fixed-target distance contract")
    for key in ("native_step_duration_s", "no_progress_budget_s",
                "native_max_linear_velocity", "native_max_angular_velocity"):
        value = float(plan.get(key, float("nan")))
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid HM3D {key}")
    contract = {key: plan.get(key) for key in (
        "selection_identity", "scene", "episode_id", "dataset_index", "source_step",
        "target_identity", "target_position", "goal_object_id", "current_pose",
        "distance_to_goal_m", "shadow_rollout", "fixed_target_distance_m",
        "native_step_duration_s", "no_progress_budget_s",
        "native_max_linear_velocity", "native_max_angular_velocity")}
    contract.update(schema=HM3D_TEACHER_LABEL_MODE, planner_status="ready",
                    teacher_algorithm="fixed_goal_shadow_v1")
    if distance < .1:
        return np.zeros((action_horizon, 4), dtype=np.float32), contract, True
    rollout = plan.get("shadow_rollout", {})
    if rollout.get("schema") != "hm3d_fixed_goal_shadow_v1" or rollout.get("main_pose_unchanged") is not True:
        raise ValueError("missing or non-isolated HM3D shadow rollout")
    poses = np.asarray(rollout.get("poses_global"), dtype=np.float64)
    controls = np.asarray(rollout.get("controls"), dtype=np.float64)
    if (poses.ndim != 2 or poses.shape[1] != 4 or len(poses) < 2
            or controls.shape != (len(poses) - 1, 3) or not np.isfinite(poses).all()
            or not np.isfinite(controls).all() or np.any(controls[:, 2] <= 0)):
        raise ValueError("invalid HM3D shadow poses/controls")
    current = np.asarray(plan["current_pose"], dtype=np.float64)
    if (current.shape != (3,) or not np.isfinite(current).all()
            or not np.allclose(current[:2], poses[0, :2], atol=1e-5, rtol=0)
            or abs(_wrap_degrees(math.degrees(current[2]) - poses[0, 3])) > .001):
        raise ValueError("HM3D shadow start mismatch")
    moved = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    if (moved <= 1e-7 or not np.isclose(moved, rollout["traveled_m"], atol=1e-5)
            or not np.isclose(rollout["requested_length_m"], target_path_length_m, atol=1e-6)
            or len(rollout.get("collisions", [])) != len(controls)
            or rollout.get("stop_reason") not in {"path_length", "goal_reached"}
            or (rollout["stop_reason"] == "path_length" and moved < target_path_length_m - 1e-5)):
        raise ValueError("incomplete HM3D shadow motion")
    origin = poses[0].copy()
    theta = math.radians(origin[3])
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    local = poses.copy()
    local[:, :2] = (poses[:, :2] - origin[:2]) @ rotation
    local[:, 2] -= origin[2]
    local[:, 3] = np.rad2deg(np.unwrap(np.deg2rad(poses[:, 3] - origin[3])))
    transform = CanonicalSpatialTrajectoryTransform(
        action_key="action", past_action_key=None, action_horizon=action_horizon,
        target_path_length_m=target_path_length_m, decel_zone_m=0.0)
    transform.set_metadata({"trajectory_representation": "step_delta"})
    chunk = np.asarray(transform({"action": local})["action"], dtype=np.float32)
    if chunk.shape != (action_horizon, 4) or not np.isfinite(chunk).all():
        raise ValueError("invalid HM3D shadow label")
    return chunk, contract, False

@dataclass(frozen=True)
class HM3DObjectNavTeacher:
    label_mode: ClassVar[str] = HM3D_TEACHER_LABEL_MODE
    failure_prefix: ClassVar[str] = "hm3d"

    @staticmethod
    def progress_clock(contract: dict[str, Any]) -> ObjectNavProgressClock:
        return ObjectNavProgressClock(
            tick_duration=float(contract["native_step_duration_s"]),
            no_progress_budget=float(contract["no_progress_budget_s"]),
            correction_window=3.0,
            unit="seconds",
        )

    @staticmethod
    def recovery_policy(config: DaggerConfig):
        return config.objectnav_recovery

    @staticmethod
    def progress_position(contract):
        return None

    @staticmethod
    def action_agreement(trajectory, *, contract):
        from enactive.runtime.simulator.hm3d import execution_path
        from enactive.runtime.simulator.hm3d_worker import plan_path_tick

        trajectory = planning_prefix(trajectory)
        dt = float(contract["native_step_duration_s"])
        v, w, _ = plan_path_tick(
            execution_path(trajectory), (0., 0., 0.),
            v_max=float(contract["native_max_linear_velocity"]),
            w_max=float(contract["native_max_angular_velocity"]), time_step=dt,
        )
        tv, tw, tdt = contract["shadow_rollout"]["controls"][0]
        student_turn, teacher_turn = math.degrees(w * dt), math.degrees(tw * tdt)
        matching = (abs(v * dt) <= 1e-6 and abs(tv * tdt) <= 1e-6
                    and abs(student_turn) > 1. and abs(teacher_turn) > 1.
                    and student_turn * teacher_turn > 0
                    and abs(student_turn - teacher_turn) <= 5. + 1e-8)
        return {"matching_turn": bool(matching),
                "student_native_motion": [v * dt, student_turn],
                "teacher_native_motion": [tv * tdt, teacher_turn]}

    @staticmethod
    def supports(ctx: DaggerStepContext) -> bool:
        raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        return raw.get("backend") == "hm3d" and "hm3d_teacher_plan" in raw

    def label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel:
        raw = ctx.sim_obs.raw if isinstance(ctx.sim_obs.raw, dict) else {}
        plan = raw.get("hm3d_teacher_plan")
        try:
            if not isinstance(plan, dict):
                raise ValueError("missing HM3D teacher plan")
            expected = {
                "episode_id": str(ctx.sim_obs.episode_id),
                "dataset_index": raw.get("dataset_index"),
                "source_step": raw.get("native_step"),
            }
            if any(plan.get(key) != value for key, value in expected.items()):
                raise ValueError("HM3D teacher plan identity mismatch")
            if str(plan.get("scene", "")) != str(raw.get("source_scene", plan.get("scene", ""))):
                raise ValueError("HM3D teacher plan scene mismatch")
            if not str(plan.get("selection_identity", "")):
                raise ValueError("HM3D teacher plan lacks selection identity")
            chunk, contract, wants_stop = canonicalize_hm3d_teacher_plan(
                plan,
                action_horizon=int(config.action_horizon),
                target_path_length_m=float(config.target_path_length_m),
            )
        except (TypeError, ValueError) as exc:
            reason = "".join(character.lower() if character.isalnum() else "_" for character in str(exc)).strip("_")
            return DaggerLabel(
                teacher_action_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                execution_action_chunk=None,
                teacher_actions_discrete=[],
                failure_type="hm3d_teacher_unavailable_" + (reason[:160] or "unknown"),
                oracle_stop_label=0,
                correction_weight=0.0,
                intervene_flags=np.zeros((config.action_horizon,), dtype=bool),
                loss_weights=np.zeros((config.action_horizon,), dtype=np.float32),
                label_source=HM3D_TEACHER_LABEL_MODE,
                teacher_action_contract={"schema": HM3D_TEACHER_LABEL_MODE, "planner_status": "unavailable"},
                record_disposition="discard_cycle",
                abort_episode=True,
            )

        distance = None if not isinstance(plan, dict) else plan.get("distance_to_goal_m")
        far_from_goal = distance is None or float(distance) >= 0.1
        wrong_stop = bool(ctx.wants_stop and far_from_goal)
        failure = "hm3d_wrong_stop" if wrong_stop else "hm3d_student_agree"
        execution = None
        execution_horizon = None
        if not wants_stop:
            poses = np.asarray(plan["shadow_rollout"]["poses_global"], dtype=np.float64)
            execution_horizon = 1
            execution = np.zeros_like(chunk)
            for index in range(execution_horizon):
                yaw = math.radians(poses[index, 3])
                delta = poses[index + 1] - poses[index]
                execution[index] = [math.cos(yaw) * delta[0] + math.sin(yaw) * delta[1],
                                    -math.sin(yaw) * delta[0] + math.cos(yaw) * delta[1],
                                    delta[2], _wrap_degrees(delta[3])]
        return DaggerLabel(
            teacher_action_chunk=chunk,
            execution_action_chunk=execution,
            teacher_actions_discrete=[0] if wants_stop else [],
            failure_type="hm3d_teacher_stop" if wants_stop else failure,
            oracle_stop_label=int(wants_stop),
            correction_weight=1.0 if wants_stop else 0.0,
            loss_weights=np.ones((config.action_horizon,), dtype=np.float32),
            label_source=HM3D_TEACHER_LABEL_MODE,
            teacher_action_contract=contract,
            execute_actions_discrete=[0] if wants_stop else [],
            teacher_execute_horizon=execution_horizon,
            execute_teacher=bool(wants_stop and config.execute_corrections),
            immediate_oracle_rejoin=False,
        )
