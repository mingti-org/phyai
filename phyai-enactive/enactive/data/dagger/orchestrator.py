"""Server-side DAgger correction orchestration (sim-agnostic).

The policy server owns the whole correction schedule. Benchmark clients keep a single primitive:
"response carries an oracle goal -> navigate there with the sim-native
planner, then come back with a fresh observation". No countdowns, queues, or
hold phases live client-side.

Phase machine, advanced once per /act request::

    normal ──teacher emits oracle goal──▶ post_error (student keeps driving
        for a fixed DISTANCE, teacher labels forced on those divergent states)
      ──budget spent──▶ rejoin (oracle goal emitted EVERY request until
        gt_path_error drops below the rejoin-done threshold or the distance
        budget runs out)
      ──rejoined──▶ hold (oracle keeps pulling the agent forward along the
        reference for a fixed DISTANCE; those oracle-driven on-path states
        are recorded with correction_weight=0, so correction-only replay
        excludes them while full replay may use a valid reference expert)
      ──▶ normal

    A wrongful reference-path STOP enters terminal escort immediately, from
    either normal or post_error. Ordinary divergence still uses rejoin/hold
    and returns control to the student until max_correction_cycles is reached.
    Escort also handles the collector's stuck guard and native ObjectNav STOP.
    The oracle follows the remaining reference and official goal until
    stop-at-final, subject to planner and episode budgets.

Phase budgets are in METERS (physical displacement accumulated from
``move_dist``), so one config means the same thing on every simulator —
"requests" and "sim steps" cover very different distances on Habitat
(0.25 m/step) vs UE (one A* segment per request). A request-count backstop
ends any phase where the agent stops making progress.
Native ObjectNav teachers use ObjectNavOrchestrator's fixed-goal progress
controller instead of these reference-path phases and request budgets.

The hold phase exists to move the episode past the failure attractor so one
episode can mine several distinct failure modes (breadth), instead of
re-sampling the same divergence spot in a student/oracle tug-of-war.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrchestratorDecision:
    """What the collector should do with the current request."""

    phase: str
    # Label the current (divergent) student state with a teacher target.
    force_teacher_label: bool = False
    # Strip teacher-emitted oracle fields from the response (post_error: the
    # student must keep driving, the client must not start a rejoin yet).
    suppress_oracle: bool = False
    # Emit an oracle goal computed from the current pose/reference (rejoin and
    # hold phases emit one every request, independent of teacher triggers).
    emit_oracle_goal: bool = False
    # Record the sample with correction_weight=0. This excludes the record
    # from correction-only replay without changing its independent loss mask.
    zero_correction_weight: bool = False


class OracleRejoinOrchestrator:
    """Phase budgets and shared transitions for collector interventions."""

    # A phase making no physical progress ends after this many requests, no
    # matter the distance budget (stuck-agent protection).
    MAX_PHASE_REQUESTS = 60
    # Oracle phases also end after this many CONSECUTIVE near-zero-motion
    # requests (e.g. the follower reached its waypoint and only rotates):
    # don't burn episode budget spinning in place.
    STAGNANT_REQUESTS = 5
    STAGNANT_MOVE_M = 0.03
    # Escort is the terminal rescue: it may legitimately cover the whole
    # remaining reference path, so it gets a much larger request backstop
    # (the episode's own max-steps budget is the real bound) and a more
    # tolerant stagnation exit (stair/turn sections move slowly).
    ESCORT_MAX_REQUESTS = 300
    # Escort stagnation exit is generous: the collector first climbs the
    # waypoint-skip ladder (aim past an unreachable keypoint every few stuck
    # requests) before this backstop ends the phase.
    ESCORT_STAGNANT_REQUESTS = 40
    # post_error backstops: the drift budget is metric (same physical meaning
    # on every sim), but a turning-in-place or frozen student accumulates no
    # distance — cap the requests (2x the old 8-step default) and exit on
    # sustained stagnation (tolerant enough for a legitimate 90-degree turn;
    # a truly frozen student is yanked into escort by the collector's
    # stuck-guard well before this fires).
    POST_ERROR_MAX_REQUESTS = 16
    POST_ERROR_STAGNANT_REQUESTS = 10
    POST_ERROR_DISAGREEMENT_REQUESTS = 5

    def __init__(
        self,
        *,
        post_error_distance_m: float,
        hold_distance_m: float,
        rejoin_max_distance_m: float,
        rejoin_done_error_m: float,
        stop_at_final: bool = True,
        stop_radius_m: float = 1.0,
        finish_escort: bool = True,
        max_correction_cycles: int = 3,
    ):
        self.post_error_distance_m = max(0.0, float(post_error_distance_m))
        self.hold_distance_m = max(0.0, float(hold_distance_m))
        self.rejoin_max_distance_m = max(0.1, float(rejoin_max_distance_m))
        self.rejoin_done_error_m = float(rejoin_done_error_m)
        self.stop_at_final = bool(stop_at_final)
        self.stop_radius_m = float(stop_radius_m)
        self.finish_escort = bool(finish_escort)
        self.max_correction_cycles = max(1, int(max_correction_cycles))
        self.phase = "normal"
        self._distance_m = 0.0
        self._requests = 0
        self._stagnant = 0
        self._cycles = 0

    def reset(self) -> None:
        self.phase = "normal"
        self._distance_m = 0.0
        self._requests = 0
        self._stagnant = 0
        self._cycles = 0

    def _enter(self, phase: str) -> None:
        if phase == "rejoin":
            self._cycles += 1
        self.phase = phase
        self._distance_m = 0.0
        self._requests = 0
        self._stagnant = 0

    def enter_escort(self) -> OrchestratorDecision:
        """Terminal rescue: oracle drives until stop-at-final fires."""
        self._enter("escort")
        return OrchestratorDecision(
            phase="escort", emit_oracle_goal=True, zero_correction_weight=True
        )

    def enter_rejoin(self, *, force_teacher_label: bool = False) -> OrchestratorDecision:
        """Start one ordinary correction cycle, including an intercepted STOP."""
        self._enter("rejoin")
        return OrchestratorDecision(
            phase="rejoin", force_teacher_label=force_teacher_label, emit_oracle_goal=True
        )

    def _exhausted_cycles(self) -> bool:
        return self.finish_escort and self._cycles >= self.max_correction_cycles

    def step(
        self,
        *,
        oracle_triggered: bool,
        gt_path_error_m: float | None,
        reference_available: bool,
        move_dist_m: float = 0.0,
        immediate_rejoin: bool = False,
        post_error_action_disagreement: bool = False,
    ) -> OrchestratorDecision:
        if not reference_available:
            # Without a reference path there is nothing to rejoin to.
            self.reset()
            return OrchestratorDecision(phase="normal")

        self._distance_m += max(0.0, float(move_dist_m))
        self._requests += 1
        if float(move_dist_m) < self.STAGNANT_MOVE_M:
            self._stagnant += 1
        else:
            self._stagnant = 0

        # Native ObjectNav uses its own goal-progress controller.
        teacher_budget_out = (
            self._requests >= self.MAX_PHASE_REQUESTS
            or self._stagnant >= self.STAGNANT_REQUESTS
        )

        if self.phase == "normal":
            if oracle_triggered:
                if immediate_rejoin:
                    return self.enter_rejoin()
                if self.post_error_distance_m > 0.0:
                    self._enter("post_error")
                    # The triggering state already got its teacher label from
                    # the regular divergence path; just hold the oracle back.
                    return OrchestratorDecision(phase="post_error", suppress_oracle=True)
                return self.enter_rejoin()
            return OrchestratorDecision(phase="normal")

        if self.phase == "post_error":
            if (
                post_error_action_disagreement
                and self._stagnant >= self.POST_ERROR_DISAGREEMENT_REQUESTS
            ):
                return self.enter_rejoin(force_teacher_label=True)
            if (
                self._distance_m < self.post_error_distance_m
                and self._requests < self.POST_ERROR_MAX_REQUESTS
                and self._stagnant < self.POST_ERROR_STAGNANT_REQUESTS
            ):
                return OrchestratorDecision(
                    phase="post_error", force_teacher_label=True, suppress_oracle=True
                )
            return self.enter_rejoin(force_teacher_label=True)

        if self.phase == "rejoin":
            rejoined = (
                gt_path_error_m is not None and float(gt_path_error_m) < self.rejoin_done_error_m
            )
            budget_out = (
                self._distance_m >= self.rejoin_max_distance_m
                or teacher_budget_out
            )
            if rejoined or budget_out:
                if self.hold_distance_m > 0.0 and rejoined:
                    self._enter("hold")
                    return OrchestratorDecision(
                        phase="hold", emit_oracle_goal=True, zero_correction_weight=True
                    )
                if self._exhausted_cycles():
                    return self.enter_escort()
                self._soft_exit()
                return OrchestratorDecision(phase="normal")
            return OrchestratorDecision(phase="rejoin", emit_oracle_goal=True)

        if self.phase == "hold":
            if (
                self._distance_m >= self.hold_distance_m
                or teacher_budget_out
            ):
                if self._exhausted_cycles():
                    return self.enter_escort()
                self._soft_exit()
                return OrchestratorDecision(phase="normal")
            return OrchestratorDecision(
                phase="hold", emit_oracle_goal=True, zero_correction_weight=True
            )

        if self.phase == "escort":
            if (
                self._requests >= self.ESCORT_MAX_REQUESTS
                or self._stagnant >= self.ESCORT_STAGNANT_REQUESTS
            ):
                # Give up cleanly (planner stuck); the episode's own budget
                # is the final arbiter.
                self.reset()
                return OrchestratorDecision(phase="normal")
            return OrchestratorDecision(
                phase="escort", emit_oracle_goal=True, zero_correction_weight=True
            )

        self.reset()
        return OrchestratorDecision(phase="normal")

    def _soft_exit(self) -> None:
        """Return control to the student but KEEP the per-episode cycle
        count — reset() is only for episode boundaries."""
        cycles = self._cycles
        self.reset()
        self._cycles = cycles

    def oracle_driving(self) -> bool:
        """True while the oracle (not the student) is moving the agent."""
        return self.phase in ("rejoin", "hold", "escort")

    def should_stop_at_final(self, distance_to_goal_m: float | None) -> bool:
        """Stop-at-final check, valid only while the oracle is driving (the
        caller also applies it during gt_dense, where the oracle drives every
        step). Never used in plain eval — stopping for the model there would
        falsify SR; the collector additionally gates this behind
        execute_corrections."""
        return (
            self.stop_at_final
            and distance_to_goal_m is not None
            and float(distance_to_goal_m) <= self.stop_radius_m
        )
