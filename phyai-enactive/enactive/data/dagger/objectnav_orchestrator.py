"""Fixed-viewpoint DAgger scheduling, isolated from VLN and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .recovery_policy import ObjectNavRecoveryPolicy


@dataclass(frozen=True)
class ObjectNavProgressClock:
    """Native execution units and recovery budgets supplied by the teacher."""

    tick_duration: float
    no_progress_budget: float
    correction_window: float
    unit: str


@dataclass
class ObjectNavOrchestrator:
    phase: str = "student"
    last_step: int | None = None
    anchor: float | None = None
    no_progress: float = 0.0
    takeover_distance: float | None = None
    window_elapsed: float = 0.0
    windows: int = 0
    corrections: int = 0
    student_history: list = field(default_factory=list)
    progress_grace_start: float | None = None
    forward_grace_active: bool = False
    stationary_grace_active: bool = False

    def step(self, *, distance: float, native_step: int, clock: ObjectNavProgressClock,
             wants_stop: bool, teacher_stop: bool, policy: ObjectNavRecoveryPolicy,
             matching_turn: bool = False, matching_forward: bool = False,
             position_xy: tuple[float, float] | None = None,
             forward_turn_mismatch: bool = False) -> dict:
        tick_seconds = clock.tick_duration
        budget = clock.no_progress_budget
        window = clock.correction_window
        if not all(math.isfinite(v) and v > 0 for v in (tick_seconds, budget, window)):
            raise ValueError("invalid ObjectNav execution clock")
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("invalid ObjectNav fixed-target distance")
        if position_xy is not None:
            position_xy = tuple(float(v) for v in position_xy)
            if len(position_xy) != 2 or not all(math.isfinite(v) for v in position_xy):
                raise ValueError("invalid ObjectNav XY position")
        elapsed = 0 if self.last_step is None else (native_step - self.last_step) * tick_seconds
        if elapsed < 0:
            raise ValueError("ObjectNav native clock moved backwards without reset")
        self.last_step = native_step
        previous = self.phase
        now = native_step * tick_seconds
        student_progress = None
        student_travel = None
        if previous == "student":
            self.student_history.append((now, distance, position_xy))
            while len(self.student_history) > 1 and self.student_history[1][0] <= now - policy.student_window + 1e-8:
                self.student_history.pop(0)
            if now - self.student_history[0][0] >= policy.student_window - 1e-8:
                student_progress = self.student_history[0][1] - distance
                if all(item[2] is not None for item in self.student_history):
                    student_travel = sum(math.dist(a[2], b[2]) for a, b in
                                         zip(self.student_history, self.student_history[1:]))
        if previous == "student":
            self.anchor = self.student_history[0][1]
            self.no_progress = now - self.student_history[0][0]
        elif self.anchor is None or self.anchor - distance >= policy.teacher_min_progress_m - 1e-8:
            self.anchor = distance
            self.no_progress = 0.0
        else:
            self.no_progress += elapsed
        if self.phase in {"correction", "escort"}:
            self.window_elapsed += elapsed
        reason = "continue"
        stalled = student_progress is not None and student_progress < policy.student_min_progress_m - 1e-8
        if previous == "student" and not stalled:
            self.progress_grace_start = None
            self.forward_grace_active = False
            self.stationary_grace_active = False
        grace_elapsed = 0.0 if self.progress_grace_start is None else now - self.progress_grace_start
        if teacher_stop:
            self.phase, reason = "stop_at_final", "teacher_stop"
        elif self.phase == "student":
            defer_turn = stalled and matching_turn and not wants_stop and grace_elapsed < policy.progress_grace - 1e-8
            defer_forward = (stalled and not wants_stop and grace_elapsed < policy.progress_grace - 1e-8
                             and (matching_forward or self.forward_grace_active))
            stationary_candidate = (forward_turn_mismatch and student_travel is not None
                                    and student_travel < policy.stationary_max_travel_m)
            defer_stationary = (stalled and not wants_stop and grace_elapsed < policy.progress_grace - 1e-8
                                and (stationary_candidate or self.stationary_grace_active))
            if defer_turn or defer_forward or defer_stationary:
                if self.progress_grace_start is None:
                    self.progress_grace_start = now
                self.forward_grace_active = bool(defer_forward)
                self.stationary_grace_active = bool(defer_stationary)
                reason = ("student_stationary_mismatch_grace" if defer_stationary
                          else "student_matching_forward_grace" if defer_forward
                          else "student_matching_turn_grace")
            elif wants_stop or stalled:
                self.phase = "escort" if wants_stop and not policy.wrong_stop_as_correction else "correction"
                reason = "student_wrong_stop" if wants_stop else "student_no_goal_progress"
                if self.phase == "correction":
                    self.corrections += 1
                self.anchor = self.takeover_distance = distance
                self.no_progress = self.window_elapsed = 0.0
                self.windows = 0
                self.student_history.clear()
                self.progress_grace_start = None
                self.forward_grace_active = False
                self.stationary_grace_active = False
        elif self.no_progress >= budget - 1e-8:
            self.phase, reason = "abort", "teacher_no_goal_progress"
        elif self.phase == "correction" and self.window_elapsed >= window - 1e-8:
            self.windows += 1
            self.window_elapsed -= window
            if self.takeover_distance - distance >= policy.handoff_progress_m - 1e-8:
                if self.corrections >= policy.max_corrections or (wants_stop and not policy.wrong_stop_as_correction):
                    self.phase = "escort"
                    reason = ("handoff_student_wrong_stop" if wants_stop and not policy.wrong_stop_as_correction
                              else "correction_limit")
                elif wants_stop:
                    # This round has completed, but handing back would execute
                    # an incorrect STOP. Start the next bounded round instead.
                    self.corrections += 1
                    reason = "handoff_student_wrong_stop_correction"
                    self.anchor = self.takeover_distance = distance
                    self.no_progress = self.window_elapsed = 0.0
                    self.windows = 0
                else:
                    self.phase, reason = "student", "goal_progress_handoff"
                    self.anchor = distance
                    self.no_progress = 0.0
                    self.student_history = [(now, distance, position_xy)]
                    self.progress_grace_start = None
                    self.forward_grace_active = False
                    self.stationary_grace_active = False
            else:
                reason = "continue_correction_window"
        return {
            "previous_phase": previous, "phase": self.phase, "reason": reason,
            "execution_owner": "teacher" if self.phase in {"correction", "escort", "stop_at_final"} else "student",
            "fixed_target_distance_m": distance, "progress_anchor_m": self.anchor,
            "takeover_progress_m": None if self.takeover_distance is None else self.takeover_distance - distance,
            "no_progress_spent": self.no_progress, "no_progress_budget": budget,
            "clock_unit": clock.unit,
            "student_window_budget": policy.student_window, "student_window_progress_m": student_progress,
            "student_min_progress_m": policy.student_min_progress_m,
            "student_window_travel_m": student_travel,
            "forward_turn_mismatch": bool(forward_turn_mismatch),
            "stationary_grace_active": self.stationary_grace_active,
            "matching_forward": bool(matching_forward),
            "forward_grace_active": self.forward_grace_active,
            "matching_turn": bool(matching_turn), "progress_grace_elapsed": grace_elapsed,
            "progress_grace_budget": policy.progress_grace,
            "window_elapsed": self.window_elapsed, "window_budget": window,
            "completed_windows": self.windows, "correction_count": self.corrections,
            "max_corrections": policy.max_corrections,
            "native_step": native_step, "elapsed_native_execution": elapsed,
            "student_wants_stop": wants_stop,
            "teacher_min_progress_m": policy.teacher_min_progress_m,
            "handoff_progress_m": policy.handoff_progress_m,
            "stationary_max_travel_m": policy.stationary_max_travel_m,
            "student_native_action_limit": 1 if self.phase == "student" and self.progress_grace_start is not None else None,
            "wrong_stop_as_correction": bool(policy.wrong_stop_as_correction),
        }
