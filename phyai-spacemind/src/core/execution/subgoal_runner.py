"""Clean single-subgoal closed-loop SubgoalRunner (L4b, replaces 3,590-LOC loop.py)."""

from __future__ import annotations

import threading
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.contracts.actions import ExecutionReceipt
from src.contracts.deliberation import EpisodeExecutionContext, Subgoal, SubgoalState
from src.contracts.evidence import EvidenceLog
from src.contracts.observation import Observation
from src.contracts.recording import RecorderSink
from src.contracts.robot import RobotAdapter
from src.core.grounding.locator import LocatedTarget, VisualLocator

from .dispatcher import ActionDispatcher
from .proposer import Proposer


@dataclass(frozen=True)
class CycleRecord:
    index: int
    done: bool
    assessment: str
    receipts: Tuple[ExecutionReceipt, ...] = ()
    error: str = ""
    timing: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SubgoalRunReport:
    subgoal_name: str
    stop_reason: str
    cycles: Tuple[CycleRecord, ...]
    receipts: Tuple[ExecutionReceipt, ...]
    before_obs: Observation
    after_obs: Observation
    frame_epoch_changed: bool = False
    located_target: Optional[LocatedTarget] = None


class SubgoalRunner:
    """Drives one Subgoal with strongly-typed local SubgoalState (zero environment-specific hacks, zero Verifier bypass)."""

    def __init__(
        self,
        *,
        adapter: RobotAdapter,
        observe: Callable[[], Observation],
        locator: VisualLocator,
        proposer: Proposer,
        dispatcher: ActionDispatcher,
        evidence: EvidenceLog,
        recorder: Optional[RecorderSink] = None,
    ) -> None:
        self.adapter = adapter
        self.observe = observe
        self.locator = locator
        self.proposer = proposer
        self.dispatcher = dispatcher
        self.evidence = evidence
        self.recorder = recorder

    @staticmethod
    def _should_reground(
        obs: Observation,
        ref_pos_m: Any,
        reground_count: int,
        *,
        located: Optional[LocatedTarget] = None,
        table_z_m: Optional[float] = None,
    ) -> bool:
        """Eye-in-hand coarse-to-fine re-grounding at clear overhead standoff (never inside finger-occlusion zone)."""
        if reground_count >= 3 or "wrist" not in obs.raw_cameras:
            return False
        dp = obs.pose.position_m - ref_pos_m
        ref_z = (
            float(located.point_m[2])
            if located is not None
            else (float(table_z_m) if table_z_m is not None else 0.0)
        )
        if table_z_m is not None:
            ref_z = max(ref_z, float(table_z_m))
        xy_moved_mm = float((dp[:2] ** 2).sum() ** 0.5) * 1000.0
        # While grasping/holding a part, NEVER re-ground in low contact zone (< 115 mm),
        # but ALLOW high-clearance transport re-grounding (>= 115 mm) after moving >= 55 mm laterally
        # so an initially clipped destination plate/socket is freshly locked once brought into wrist view.
        if obs.telemetry.holding_inferred or obs.telemetry.gripper_commanded == "close":
            if table_z_m is None or float(obs.pose.position_m[2]) < ref_z + 0.115:
                return False
            return xy_moved_mm >= 55.0
        if located is not None and located.source == "rgbd:wrist":
            # Never clobber an unoccluded overhead rgbd:wrist lock once descended into gripper occlusion zone
            if float(obs.pose.position_m[2]) < ref_z + 0.055:
                return False
            return xy_moved_mm >= 60.0
        if (
            table_z_m is not None
            and float(obs.pose.position_m[2]) < float(table_z_m) + 0.055
        ):
            return False
        moved_mm = float((dp**2).sum() ** 0.5) * 1000.0
        return moved_mm >= 80.0

    @staticmethod
    def _reuse_verified_anchor(
        subgoal: Subgoal,
        context: EpisodeExecutionContext,
        obs: Observation,
        state: SubgoalState,
    ) -> Optional[LocatedTarget]:
        """Reuse a freshly verified high-precision rgbd:wrist anchor when TCP is already aligned over the same target."""
        if not subgoal.target or subgoal.gripper_only:
            return None
        if int(context.frame_epoch) != int(obs.telemetry.frame_epoch):
            return None
        arm = obs.telemetry.active_arm
        entry = context.anchor_point_by_arm.get(arm)
        if entry is None:
            return None
        prev_label, prev_pt = entry
        stop = {
            "the",
            "a",
            "an",
            "on",
            "in",
            "of",
            "to",
            "with",
            "at",
            "from",
            "target",
            "aligned",
            "specified",
        }
        toks_a = {
            w
            for w in "".join(
                ch if ch.isalnum() else " " for ch in prev_label.lower()
            ).split()
            if w not in stop
        }
        toks_b = {
            w
            for w in "".join(
                ch if ch.isalnum() else " " for ch in subgoal.target.lower()
            ).split()
            if w not in stop
        }
        if not toks_a or not toks_b:
            return None
        inter = len(toks_a & toks_b)
        union = len(toks_a | toks_b)
        if union == 0 or (inter / float(union)) < 0.50:
            return None
        pt = np.asarray(prev_pt, dtype=float).reshape(3)
        xy_err_m = float(np.linalg.norm(pt[:2] - obs.pose.position_m[:2]))
        if xy_err_m > 0.018:
            return None
        loc = LocatedTarget(
            target=subgoal.target,
            point_m=pt.copy(),
            source="rgbd:wrist",
            error_mm=6.0,
            boxes={},
        )
        state.located_point_m, state.located_source, state.located_error_mm = (
            loc.point_m,
            loc.source,
            loc.error_mm,
        )
        return loc

    @staticmethod
    def _timing(
        locate_s: float,
        propose_s: float,
        motion_s: float,
        locate_calls: int,
        propose_calls: int,
    ) -> Dict[str, Any]:
        return {
            "locate_s": round(locate_s, 3),
            "propose_s": round(propose_s, 3),
            "motion_s": round(motion_s, 3),
            "locate_calls": locate_calls,
            "propose_calls": propose_calls,
        }

    @staticmethod
    def _hit_hard_stop(receipts: Sequence[ExecutionReceipt]) -> bool:
        return any(
            r.stop_reason
            in (
                "emergency_collision_force_limit",
                "emergency_collision_torque_limit",
                "workspace_or_ik_limit",
            )
            for r in receipts
        )

    def _emit_event(self, payload: dict[str, Any]) -> None:
        if self.recorder is not None:
            self.recorder.on_event(payload)

    def run(
        self,
        subgoal: Subgoal,
        context: EpisodeExecutionContext,
        *,
        stop_event: Optional[threading.Event] = None,
        invalidate_anchor_event: Optional[threading.Event] = None,
    ) -> SubgoalRunReport:
        state = SubgoalState(
            subgoal_name=subgoal.name,
            target_label=subgoal.target,
            target_boxes=dict(subgoal.target_boxes),
        )
        before_obs = self.observe()
        start_epoch = before_obs.telemetry.frame_epoch
        current_obs = before_obs
        located: Optional[LocatedTarget] = self._reuse_verified_anchor(
            subgoal, context, before_obs, state
        )
        prev_located: Optional[LocatedTarget] = None
        locate_ref_pos_m = before_obs.pose.position_m.copy()
        reground_count = 0
        cycles: List[CycleRecord] = []
        all_receipts: List[ExecutionReceipt] = []
        stop_reason = "max_cycles"

        self._emit_event(
            {"event": "subgoal_start", "name": subgoal.name, "subgoal": subgoal.subgoal}
        )

        for cycle_idx in range(max(1, int(subgoal.max_cycles))):
            state.cycle_index = cycle_idx
            if self.adapter.episode_over():
                stop_reason = "episode_over"
                break
            if stop_event is not None and stop_event.is_set():
                stop_reason = "monitor_stop"
                break
            if invalidate_anchor_event is not None and invalidate_anchor_event.is_set():
                invalidate_anchor_event.clear()
                state.invalidate_anchor()
                located = None

            locate_s = 0.0
            locate_calls = 0
            if subgoal.target and located is None and not subgoal.gripper_only:
                t_loc = time.monotonic()
                fresh_loc = self.locator.locate(
                    subgoal.target,
                    current_obs,
                    hint_boxes=state.target_boxes if cycle_idx == 0 else None,
                    table_z_m=context.table_z_m
                    if context.table_z_m is not None
                    else self.adapter.capabilities().table_z_m,
                    context=subgoal.subgoal,
                )
                locate_s = time.monotonic() - t_loc
                locate_calls = 1
                locate_ref_pos_m = current_obs.pose.position_m.copy()
                if prev_located is not None and (
                    current_obs.telemetry.holding_inferred
                    or current_obs.telemetry.gripper_commanded == "close"
                ):
                    max_jump_m = 0.045 if prev_located.source == "rgbd:wrist" else 0.120
                    if (
                        fresh_loc is None
                        or float(
                            np.linalg.norm(
                                fresh_loc.point_m[:2] - prev_located.point_m[:2]
                            )
                        )
                        > max_jump_m
                    ):
                        fresh_loc = prev_located
                located = fresh_loc
                prev_located = None
                if located is not None:
                    state.located_point_m = located.point_m
                    state.located_source = located.source
                    state.located_error_mm = located.error_mm

            caps = self.adapter.capabilities()
            t_prop = time.monotonic()
            outcome = self.proposer.propose(
                subgoal=subgoal.subgoal,
                criterion=subgoal.criterion,
                obs=current_obs,
                caps=caps,
                located=located,
                recent_receipts=state.receipts,
            )
            propose_s = time.monotonic() - t_prop
            propose_calls = max(1, len(outcome.attempts) + (1 if outcome.ok else 0))
            self._emit_event(
                {
                    "event": "proposed",
                    "name": subgoal.name,
                    "cycle": cycle_idx,
                    "ok": outcome.ok,
                }
            )

            if not outcome.ok or outcome.proposal is None or outcome.batch is None:
                state.consecutive_gate_rejections += 1
                self.evidence.from_execution_event(
                    subgoal.name, cycle_idx, (), error=outcome.error
                )
                timing = self._timing(
                    locate_s, propose_s, 0.0, locate_calls, propose_calls
                )
                cycles.append(
                    CycleRecord(cycle_idx, False, "", (), outcome.error, timing)
                )
                if state.consecutive_gate_rejections >= 3:
                    stop_reason = "proposal_rejected"
                    break
                continue

            state.consecutive_gate_rejections = 0
            if outcome.proposal.done:
                self.evidence.from_execution_event(
                    subgoal.name,
                    cycle_idx,
                    (),
                    done=True,
                    assessment=outcome.proposal.assessment,
                )
                timing = self._timing(
                    locate_s, propose_s, 0.0, locate_calls, propose_calls
                )
                cycles.append(
                    CycleRecord(
                        cycle_idx, True, outcome.proposal.assessment, (), "", timing
                    )
                )
                stop_reason = "executor_done"
                break

            t_mot = time.monotonic()
            batch_receipts = self.dispatcher.execute_batch(outcome.batch, self.adapter)
            motion_s = time.monotonic() - t_mot
            state.receipts.extend(batch_receipts)
            all_receipts.extend(batch_receipts)
            context.recent_receipts.extend(batch_receipts)
            self.evidence.from_execution_event(
                subgoal.name,
                cycle_idx,
                batch_receipts,
                assessment=outcome.proposal.assessment,
            )
            timing = self._timing(
                locate_s, propose_s, motion_s, locate_calls, propose_calls
            )
            cycles.append(
                CycleRecord(
                    cycle_idx,
                    False,
                    outcome.proposal.assessment,
                    tuple(batch_receipts),
                    "",
                    timing,
                )
            )

            current_obs = self.observe()
            if current_obs.telemetry.frame_epoch != start_epoch:
                context.clear_spatial_caches(current_obs.telemetry.frame_epoch)
                located = None
                stop_reason = "frame_epoch_changed"
                break
            # Invalidate stale target anchor after collision/IK limit, or coarse-to-fine re-ground at high standoff
            hit_hard_stop = self._hit_hard_stop(batch_receipts)
            active_table_z = (
                context.table_z_m
                if context.table_z_m is not None
                else self.adapter.capabilities().table_z_m
            )
            if located is not None and (
                hit_hard_stop
                or self._should_reground(
                    current_obs,
                    locate_ref_pos_m,
                    reground_count,
                    located=located,
                    table_z_m=active_table_z,
                )
            ):
                prev_located = None if hit_hard_stop else located
                located = None
                state.invalidate_anchor()
                reground_count += 0 if hit_hard_stop else 1

        self._emit_event(
            {"event": "subgoal_end", "name": subgoal.name, "stop_reason": stop_reason}
        )
        return SubgoalRunReport(
            subgoal_name=subgoal.name,
            stop_reason=stop_reason,
            cycles=tuple(cycles),
            receipts=tuple(all_receipts),
            before_obs=before_obs,
            after_obs=current_obs,
            frame_epoch_changed=current_obs.telemetry.frame_epoch != start_epoch,
            located_target=located,
        )
