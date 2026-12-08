"""Tracking recovery decisions using native ticks and immediate distance safety."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from enactive.core.geometry.action import bounded_se2_command_from_spatial_trajectory, relative_action_to_trajectory

from . import path_geometry
from .recovery_policy import TrackingRecoveryPolicy
from .schema import DaggerConfig, DaggerLabel, DaggerStepContext


class DynamicTrackingDaggerTeacher:
    """Native-tick DAgger teacher for moving-target tracking environments."""

    MIN_DISTANCE_M = 1.0
    MAX_DISTANCE_M = 3.0
    MICRO_ADJUSTMENT_M = 0.25
    TICK_PATH_SAMPLES = 33

    def __init__(self) -> None:
        self.reset_episode()

    def reset_episode(self) -> None:
        self.phase = "normal"
        self._reset_observation_windows()

    def _reset_observation_windows(self) -> None:
        self.invisible_start_step: int | None = None
        self.far_start_step: int | None = None
        self.far_start_distance = 0.0
        self.far_extended = False

    def _observe_student(self, *, step: int, distance: float, facing: float, policy: TrackingRecoveryPolicy) -> tuple[str | None, dict[str, Any]]:
        if facing >= 0.5:
            self.invisible_start_step = None
        elif self.invisible_start_step is None:
            self.invisible_start_step = step
        if distance <= self.MAX_DISTANCE_M:
            self.far_start_step = None
            self.far_extended = False
        elif self.far_start_step is None:
            self.far_start_step = step
            self.far_start_distance = distance
        invisible_ticks = 0 if self.invisible_start_step is None else step - self.invisible_start_step
        far_ticks = 0 if self.far_start_step is None else step - self.far_start_step
        progress = 0.0 if self.far_start_step is None else self.far_start_distance - distance
        if far_ticks >= policy.far_observation_ticks and not self.far_extended:
            self.far_extended = progress >= policy.far_progress_m
        reason = None
        if invisible_ticks >= policy.invisible_ticks:
            reason = "not_visible"
        elif far_ticks >= policy.far_extended_ticks or (
            far_ticks >= policy.far_observation_ticks and not self.far_extended
        ):
            reason = "too_far"
        return reason, {
            "native_step": step, "distance_m": distance, "facing": facing,
            "invisible_ticks": invisible_ticks, "far_ticks": far_ticks,
            "far_progress_m": progress, "far_extended": self.far_extended,
            "invisible_budget_ticks": policy.invisible_ticks,
            "far_observation_budget_ticks": policy.far_observation_ticks,
            "far_extended_budget_ticks": policy.far_extended_ticks,
            "far_required_progress_m": policy.far_progress_m,
        }

    @staticmethod
    def supports(ctx: DaggerStepContext) -> bool:
        return isinstance(ctx.sim_obs.raw, dict) and "dynamic_teacher_plan" in ctx.sim_obs.raw

    @classmethod
    def _teacher_chunk_for_path(
        cls,
        *,
        pose: np.ndarray,
        predicted_leader_xy: np.ndarray,
        path_xy: np.ndarray,
        config: DaggerConfig,
    ) -> tuple[np.ndarray, float]:
        tracking_path = path_geometry.deduplicate_path(
            np.concatenate([pose[None, :2], np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)], axis=0)
        )
        available = float(path_geometry.path_arc_lengths(tracking_path)[-1]) if len(tracking_path) > 1 else 0.0
        target = min(float(config.target_path_length_m), available)
        step_distance = float(config.target_path_length_m) / int(config.action_horizon)
        sample_s = np.minimum(
            np.arange(int(config.action_horizon) + 1, dtype=np.float64) * step_distance,
            target,
        )
        sampled_xy = np.repeat(pose[None, :2], int(config.action_horizon) + 1, axis=0)
        if available > 0.0:
            sampled_xy = path_geometry.sample_path_at(tracking_path, sample_s)

        headings = np.full((int(config.action_horizon) + 1,), float(pose[3]), dtype=np.float64)
        for index in range(1, int(config.action_horizon) + 1):
            headings[index] = headings[index - 1]
            leader_delta = predicted_leader_xy - sampled_xy[index]
            if float(np.linalg.norm(leader_delta)) <= 1e-6:
                continue
            desired_yaw = math.degrees(math.atan2(float(leader_delta[1]), float(leader_delta[0])))
            headings[index] = headings[index - 1] + path_geometry.normalize_yaw_deg(desired_yaw - headings[index - 1])

        keypoints = np.zeros((int(config.action_horizon) + 1, 4), dtype=np.float32)
        keypoints[:, :2] = sampled_xy.astype(np.float32)
        keypoints[:, 2] = float(pose[2])
        keypoints[:, 3] = headings.astype(np.float32)
        keypoints[0] = pose.astype(np.float32)
        return path_geometry.keypoints_to_relative_actions(keypoints, int(config.action_horizon)), available

    @classmethod
    def _native_tick_path(
        cls,
        *,
        pose: np.ndarray,
        trajectory: np.ndarray,
        control: dict[str, Any],
    ) -> tuple[np.ndarray, bool]:
        command = bounded_se2_command_from_spatial_trajectory(
            trajectory,
            ctrl_freq=float(control["ctrl_freq"]),
            longitudinal_speed=float(control["longitudinal_speed"]),
            lateral_speed=float(control["lateral_speed"]),
            angular_speed=float(control["angular_speed"]),
            hold_translation_m=cls.MICRO_ADJUSTMENT_M,
        )
        fractions = np.linspace(0.0, 1.0, cls.TICK_PATH_SAMPLES, dtype=np.float64)
        if command.held:
            return np.repeat(pose[None, :2], len(fractions), axis=0), True

        limits = np.asarray(
            [
                float(control["longitudinal_speed"]) / float(control["ctrl_freq"]),
                float(control["lateral_speed"]) / float(control["ctrl_freq"]),
                float(control["angular_speed"]) / float(control["ctrl_freq"]),
            ],
            dtype=np.float64,
        )
        displacement = np.asarray(command.velocity, dtype=np.float64) * limits
        # Collision probes follow native Euler translation at the starting heading.
        local_xy = fractions[:, None] * displacement[None, :2]
        yaw = math.radians(float(pose[3]))
        rotation = np.asarray(
            [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]],
            dtype=np.float64,
        )
        return pose[None, :2] + local_xy @ rotation.T, False

    @staticmethod
    def _leader_tick_path(plan: dict[str, Any], samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = np.asarray(plan["leader_xy_model"], dtype=np.float64).reshape(2)
        end = np.asarray(plan["predicted_leader_xy_model"], dtype=np.float64).reshape(2)
        fractions = np.linspace(0.0, 1.0, samples, dtype=np.float64)[:, None]
        return start + fractions * (end - start), start, end

    @classmethod
    def _tick_distances(
        cls,
        robot_tick_path: np.ndarray,
        plan: dict[str, Any],
    ) -> tuple[float, float, float]:
        leader_tick_path, leader_start, _ = cls._leader_tick_path(plan, len(robot_tick_path))
        distances = np.linalg.norm(robot_tick_path - leader_tick_path, axis=1)
        current_distance = float(np.linalg.norm(robot_tick_path[0] - leader_start))
        return current_distance, float(distances[-1]), float(distances.min())

    @classmethod
    def _recovery_tick_is_safe(
        cls,
        robot_tick_path: np.ndarray,
        plan: dict[str, Any],
    ) -> tuple[bool, float, float]:
        current_distance, end_distance, minimum_distance = cls._tick_distances(robot_tick_path, plan)
        if current_distance < cls.MIN_DISTANCE_M:
            valid = minimum_distance >= current_distance - 1e-3 and end_distance > current_distance + 1e-3
        else:
            # A valid recovery path may first turn or detour away from the leader.
            valid = minimum_distance >= cls.MIN_DISTANCE_M - 1e-3
        return bool(valid), end_distance, minimum_distance

    @classmethod
    def _hold_is_safe(
        cls,
        *,
        pose: np.ndarray,
        plan: dict[str, Any],
        facing: float,
    ) -> bool:
        if facing < 0.5:
            return False
        hold_path = np.repeat(pose[None, :2], cls.TICK_PATH_SAMPLES, axis=0)
        current_distance, end_distance, minimum_distance = cls._tick_distances(hold_path, plan)
        return bool(
            cls.MIN_DISTANCE_M <= current_distance <= cls.MAX_DISTANCE_M
            and cls.MIN_DISTANCE_M <= end_distance <= cls.MAX_DISTANCE_M
            and minimum_distance >= cls.MIN_DISTANCE_M - 1e-3
        )

    @classmethod
    def _select_recovery_chunk(
        cls,
        *,
        ctx: DaggerStepContext,
        config: DaggerConfig,
        plan: dict[str, Any],
    ) -> np.ndarray | None:
        pose = np.asarray(ctx.current_state, dtype=np.float64).reshape(-1)[:4]
        predicted_leader_xy = np.asarray(plan["predicted_leader_xy_model"], dtype=np.float64).reshape(2)
        control = ctx.sim_obs.raw["dynamic_execution_control"]
        safe_candidates = []
        available_candidates = []
        rejected = {"empty": 0, "held": 0, "near": 0}
        ctx.sim_obs.raw.setdefault("dynamic_tracking_observation", {})["candidate_rejections"] = rejected
        for raw_path in plan.get("recovery_path_candidates_xy_model", []):
            path = np.asarray(raw_path, dtype=np.float64).reshape(-1, 2)
            if len(path) == 0:
                rejected["empty"] += 1
                continue
            chunk, path_length = cls._teacher_chunk_for_path(
                pose=pose,
                predicted_leader_xy=predicted_leader_xy,
                path_xy=path,
                config=config,
            )
            execute_horizon = min(int(config.nominal_execute_horizon), len(chunk))
            trajectory = relative_action_to_trajectory(
                np.zeros(4, dtype=np.float32),
                chunk[:execute_horizon],
                degree=True,
            )
            robot_tick_path, held = cls._native_tick_path(
                pose=pose,
                trajectory=trajectory,
                control=control,
            )
            if held:
                rejected["held"] += 1
                continue
            safe, end_distance, minimum_distance = cls._recovery_tick_is_safe(robot_tick_path, plan)
            available_candidates.append((minimum_distance, end_distance, path_length, chunk))
            if safe:
                safe_candidates.append((path_length, -minimum_distance, chunk))
            else:
                rejected["near"] += 1
        if safe_candidates:
            return min(safe_candidates, key=lambda item: item[:2])[2]

        current_distance = float(
            np.linalg.norm(pose[:2] - np.asarray(plan["leader_xy_model"], dtype=np.float64).reshape(2))
        )
        if current_distance < cls.MIN_DISTANCE_M and available_candidates:
            return max(available_candidates, key=lambda item: (item[0], item[1], -item[2]))[3]
        return None

    def _student_is_safe(
        self,
        ctx: DaggerStepContext,
        config: DaggerConfig,
        plan: dict[str, Any],
    ) -> tuple[bool, str]:
        metrics = ctx.sim_obs.raw["metrics"]
        distance = float(metrics["distance_to_leader"])
        if distance < self.MIN_DISTANCE_M:
            return False, "too_close"
        pose = np.asarray(ctx.current_state, dtype=np.float64).reshape(-1)[:4]
        if ctx.wants_stop:
            robot_tick_path = np.repeat(pose[None, :2], self.TICK_PATH_SAMPLES, axis=0)
        else:
            trajectory = np.asarray(ctx.recon_traj_4d_discrete, dtype=np.float64)[
                : int(config.nominal_execute_horizon)
            ]
            robot_tick_path, _ = self._native_tick_path(
                pose=pose,
                trajectory=trajectory,
                control=ctx.sim_obs.raw["dynamic_execution_control"],
            )
        _, end_distance, minimum_distance = self._tick_distances(robot_tick_path, plan)
        if minimum_distance < self.MIN_DISTANCE_M:
            return False, "predicted_too_close"
        if distance > self.MAX_DISTANCE_M:
            return False, "too_far"
        if end_distance > self.MAX_DISTANCE_M:
            return False, "predicted_too_far"
        return True, "safe"

    @staticmethod
    def _label(
        *,
        execution_chunk: np.ndarray,
        config: DaggerConfig,
        failure_type: str,
        correction: bool,
        execute_teacher: bool,
        record_disposition: str,
        abort_episode: bool = False,
    ) -> DaggerLabel:
        loss_weights = np.zeros((config.action_horizon,), dtype=np.float32)
        intervene_flags = np.zeros((config.action_horizon,), dtype=bool)
        if execute_teacher:
            intervene_flags[: min(int(config.nominal_execute_horizon), int(config.action_horizon))] = True
        return DaggerLabel(
            teacher_action_chunk=np.zeros(
                (config.action_horizon, 4), dtype=np.float32
            ),
            execution_action_chunk=(execution_chunk if execute_teacher else None),
            teacher_actions_discrete=[],
            failure_type=failure_type,
            oracle_stop_label=0,
            correction_weight=1.0 if correction else 0.0,
            intervene_flags=intervene_flags,
            loss_weights=loss_weights,
            label_source="dynamic_tracking_runtime_teacher",
            execute_teacher=execute_teacher,
            teacher_execute_horizon=(
                min(int(config.nominal_execute_horizon), int(config.action_horizon)) if execute_teacher else None
            ),
            record_disposition=record_disposition,
            abort_episode=abort_episode,
        )

    def label(self, ctx: DaggerStepContext, config: DaggerConfig) -> DaggerLabel:
        raw = ctx.sim_obs.raw
        metrics = raw.get("metrics", {})
        plan = raw["dynamic_teacher_plan"]
        facing = float(metrics["facing"])
        student_safe, reason = self._student_is_safe(ctx, config, plan)
        distance = float(metrics["distance_to_leader"])
        stable = (
            self.MIN_DISTANCE_M <= distance <= self.MAX_DISTANCE_M
            and facing >= 0.5
            and student_safe
        )
        diagnostic = {
            "native_step": int(raw["native_step"]),
            "distance_m": distance, "facing": facing, "phase_before": self.phase,
        }
        if self.phase == "normal":
            window_reason, window_info = self._observe_student(
                step=int(raw["native_step"]), distance=distance, facing=facing,
                policy=config.tracking_recovery,
            )
            diagnostic.update(window_info)
            takeover_reason = reason if reason in {"too_close", "predicted_too_close"} else window_reason
            if takeover_reason is not None:
                reason = takeover_reason
                self.phase = "recovery"
                self._reset_observation_windows()
        elif facing < 0.5 and reason == "safe":
            reason = "not_visible"
        diagnostic["phase_after"] = "normal" if stable else self.phase
        diagnostic["reason"] = reason
        raw["dynamic_tracking_observation"] = diagnostic

        if self.phase == "recovery":
            if stable:
                self.phase = "normal"
                return self._label(
                    execution_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                    config=config,
                    failure_type="dynamic_tracking_handoff",
                    correction=False,
                    execute_teacher=False,
                    record_disposition="commit_cycle",
                )

            pose = np.asarray(ctx.current_state, dtype=np.float64).reshape(-1)[:4]
            if self._hold_is_safe(pose=pose, plan=plan, facing=facing):
                teacher_chunk = np.zeros((config.action_horizon, 4), dtype=np.float32)
            else:
                teacher_chunk = self._select_recovery_chunk(
                    ctx=ctx,
                    config=config,
                    plan=plan,
                )
            if teacher_chunk is None:
                self.phase = "normal"
                return self._label(
                    execution_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
                    config=config,
                    failure_type=f"dynamic_tracking_teacher_unavailable_{reason}",
                    correction=False,
                    execute_teacher=False,
                    record_disposition="discard_cycle",
                    abort_episode=bool(config.execute_corrections),
                )
            return self._label(
                execution_chunk=teacher_chunk,
                config=config,
                failure_type=f"dynamic_tracking_recovery_{reason}",
                correction=True,
                execute_teacher=True,
                record_disposition="stage_cycle",
            )

        return self._label(
            execution_chunk=np.zeros((config.action_horizon, 4), dtype=np.float32),
            config=config,
            failure_type="dynamic_tracking_student_safe",
            correction=False,
            execute_teacher=False,
            record_disposition="immediate",
        )
