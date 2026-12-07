"""Top-level MissionRunner orchestrating Planner, SubgoalRunner, Monitor, Verifier, and Memory (L4c)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.contracts.actions import ExecutionReceipt
from src.contracts.deliberation import (
    EpisodeExecutionContext,
    MemoryNote,
    Plan,
    Subgoal,
    Verdict,
    gave_up_reason,
)
from src.contracts.evidence import EvidenceLog
from src.contracts.observation import Observation
from src.contracts.recording import RecorderSink
from src.contracts.robot import RobotAdapter
from src.core.execution.subgoal_runner import SubgoalRunReport, SubgoalRunner

from .memory import MemorySummarizer, render_note
from .monitor import InvalidationToken, SceneMonitor
from .planner import Planner, describe_plan
from .verifier import Verifier, task_question

MISSION_BUDGET_S: float = 1800.0
DEFAULT_MAX_REPLANS: int = 10


@dataclass(frozen=True)
class MissionResult:
    task: str
    status: str  # "task_done" | "exhausted" | "aborted" | "episode_over" | "failed"
    elapsed_s: float
    completed_subgoals: Tuple[str, ...]
    replans: int
    total_cycles: int = 0
    plans: Tuple[Dict[str, Any], ...] = ()
    subgoals: Tuple[Dict[str, Any], ...] = ()
    verdicts: Tuple[Dict[str, Any], ...] = ()
    notes: Tuple[Dict[str, Any], ...] = ()
    error: str = ""


class MissionRunner:
    """Drives the end-to-end mission lifecycle with unified VLM Verifier and frame_epoch invalidation."""

    def __init__(
        self,
        *,
        adapter: RobotAdapter,
        observe: Callable[[], Observation],
        planner: Planner,
        subgoal_runner: SubgoalRunner,
        verifier: Verifier,
        evidence: EvidenceLog,
        monitor: Optional[SceneMonitor] = None,
        memory: Optional[MemorySummarizer] = None,
        recorder: Optional[RecorderSink] = None,
        max_replans: int = DEFAULT_MAX_REPLANS,
        max_mission_s: Optional[float] = None,
        max_cycles_per_subgoal: Optional[int] = None,
    ) -> None:
        self.adapter = adapter
        self.observe = observe
        self.planner = planner
        self.subgoal_runner = subgoal_runner
        self.verifier = verifier
        self.evidence = evidence
        self.monitor = monitor
        self.memory = memory
        self.recorder = recorder
        self.max_replans = max(0, int(max_replans))
        self.max_mission_s = max_mission_s
        self.max_cycles_per_subgoal = max_cycles_per_subgoal
        self._dagger_state: Dict[str, Any] = {
            "monitor_stop": False,
            "gate_refusal_streak": 0,
            "stall_cycles": 0,
        }

    def dagger_state(self) -> Dict[str, Any]:
        return dict(self._dagger_state)

    def _budget_expired(self, started_mono: float) -> bool:
        return self.max_mission_s is not None and (
            time.monotonic() - started_mono
        ) >= float(self.max_mission_s)

    def _clamp_subgoal(self, sg: Subgoal) -> Subgoal:
        if self.max_cycles_per_subgoal is None:
            return sg
        return sg.model_copy(
            update={
                "max_cycles": min(
                    sg.max_cycles, max(1, int(self.max_cycles_per_subgoal))
                )
            }
        )

    def _run_one_subgoal(
        self, sg: Subgoal, context: EpisodeExecutionContext
    ) -> Tuple[SubgoalRunReport, bool]:
        if sg.arm and sg.arm != self.adapter.capabilities().active_arm:
            try:
                self.adapter.set_active_arm(sg.arm)
            except (ValueError, RuntimeError) as exc:
                self.evidence.record("arm_switch_refused", sg.name, str(exc))
        token = InvalidationToken()
        if self.monitor is not None:
            self.monitor.start(sg, self.observe, token)
        try:
            report = self.subgoal_runner.run(
                self._clamp_subgoal(sg),
                context,
                stop_event=token.stop_event,
                invalidate_anchor_event=token.invalidate_anchor_event,
            )
        finally:
            if self.monitor is not None:
                self.monitor.stop()
        stopped_by_monitor = token.stop_event.is_set()
        self._dagger_state["monitor_stop"] = stopped_by_monitor
        self._dagger_state["stall_cycles"] = sum(1 for c in report.cycles if c.error)
        return report, stopped_by_monitor

    def _verify_task_completion(
        self,
        task: str,
        obs0: Observation,
        after_obs: Observation,
        receipts: List[ExecutionReceipt],
    ) -> Verdict:
        task_sg = Subgoal(
            name="task", subgoal=task_question(task), criterion=task, max_cycles=1
        )
        vres = self.verifier.verify(
            task=task,
            subgoal=task_sg,
            before_obs=obs0,
            after_obs=after_obs,
            receipts=receipts[-12:],
        )
        return (
            vres.verdict
            if vres.ok and vres.verdict is not None
            else Verdict(status="not_done", because=vres.error, replan=True)
        )

    def _attempt_replan(
        self,
        *,
        task: str,
        obs: Observation,
        completed: List[str],
        reason: str,
        latest_note: Optional[MemoryNote],
        replans: int,
    ) -> Tuple[Optional[Plan], str]:
        replan_res = self.planner.replan(
            task=task,
            obs=obs,
            completed_names=completed,
            evidence=self.evidence,
            reason=reason,
            memory_text=render_note(latest_note),
        )
        if not replan_res.ok or replan_res.plan is None:
            return None, replan_res.error or "replan failed"
        give_up = gave_up_reason(replan_res.plan, replans_so_far=max(0, replans - 1))
        if give_up:
            return None, f"aborted:{give_up}"
        return replan_res.plan, ""

    def _finalize_or_replan(
        self,
        *,
        task: str,
        obs0: Observation,
        last_obs: Observation,
        all_receipts: List[ExecutionReceipt],
        completed: List[str],
        verdicts: List[Dict[str, Any]],
        subgoal_records: List[Dict[str, Any]],
        latest_note: Optional[MemoryNote],
        replans: int,
    ) -> Tuple[Optional[Plan], str, str, int]:
        """Run unified VLM task-level verification after planned subgoals finish; replan if not done."""
        final_v = self._verify_task_completion(task, obs0, last_obs, all_receipts)
        verdicts.append({"subgoal": "task", **final_v.model_dump()})
        subgoal_records.append(
            {
                "name": "task",
                "verdict": {"ok": True, "verdict": final_v.model_dump()},
                "cycles": [],
            }
        )
        self.evidence.record(
            "verdict",
            "task",
            f"{final_v.status}: {final_v.because}",
            final_v.model_dump(),
        )
        if final_v.status in ("task_done", "done") and not final_v.replan:
            return None, "task_done", "", replans
        if final_v.status == "abort":
            return None, "aborted", final_v.because, replans
        if replans >= self.max_replans:
            return (
                None,
                "exhausted",
                final_v.because or "plan finished without task_done verdict",
                replans,
            )
        replans += 1
        new_plan, err = self._attempt_replan(
            task=task,
            obs=last_obs,
            completed=completed,
            reason=final_v.because
            or "planned subgoals completed without full task completion",
            latest_note=latest_note,
            replans=replans,
        )
        if new_plan is None:
            return (
                None,
                ("aborted" if err.startswith("aborted:") else "failed"),
                err.removeprefix("aborted:"),
                replans,
            )
        return new_plan, "", "", replans

    @staticmethod
    def _update_verified_anchor(
        context: EpisodeExecutionContext,
        sg: Subgoal,
        report: SubgoalRunReport,
        verdict: Verdict,
    ) -> None:
        arm_id = report.after_obs.telemetry.active_arm
        loc = report.located_target
        if (
            verdict.status == "done"
            and not verdict.replan
            and loc is not None
            and loc.source == "rgbd:wrist"
            and float(loc.error_mm) <= 10.0
            and sg.target
        ):
            context.anchor_point_by_arm[arm_id] = (sg.target, loc.point_m.copy())
        else:
            context.anchor_point_by_arm.pop(arm_id, None)

    def run(self, task: str) -> MissionResult:
        started = time.monotonic()
        obs0 = self.observe()
        last_obs = obs0
        context = EpisodeExecutionContext(
            frame_epoch=obs0.telemetry.frame_epoch,
            table_z_m=self.adapter.capabilities().table_z_m,
        )
        t_plan = time.monotonic()
        plan_res = self.planner.plan(task, obs0)
        plan_elapsed = time.monotonic() - t_plan
        if not plan_res.ok or plan_res.plan is None:
            return MissionResult(
                task=task,
                status="failed",
                elapsed_s=time.monotonic() - started,
                completed_subgoals=(),
                replans=0,
                error=plan_res.error,
            )

        plan: Plan = plan_res.plan
        plan_records: List[Dict[str, Any]] = [
            {"ok": True, "elapsed_s": round(plan_elapsed, 3), "plan": plan.model_dump()}
        ]
        subgoal_records: List[Dict[str, Any]] = []
        all_receipts: List[ExecutionReceipt] = []
        completed: List[str] = []
        verdicts: List[Dict[str, Any]] = []
        notes: List[Dict[str, Any]] = []
        latest_note: Optional[MemoryNote] = None
        replans = 0
        total_cycles = 0
        idx = 0
        self.evidence.record("plan", "", describe_plan(plan))

        def _make_res(status: str, error: str = "") -> MissionResult:
            return MissionResult(
                task=task,
                status=status,
                elapsed_s=time.monotonic() - started,
                completed_subgoals=tuple(completed),
                replans=replans,
                total_cycles=total_cycles,
                plans=tuple(plan_records),
                subgoals=tuple(subgoal_records),
                verdicts=tuple(verdicts),
                notes=tuple(notes),
                error=error,
            )

        while True:
            if self.adapter.episode_over():
                return _make_res("episode_over")
            if self._budget_expired(started):
                return _make_res("exhausted", "mission time budget reached")

            if idx >= len(plan.subgoals):
                next_plan, term_status, term_err, replans = self._finalize_or_replan(
                    task=task,
                    obs0=obs0,
                    last_obs=last_obs,
                    all_receipts=all_receipts,
                    completed=completed,
                    verdicts=verdicts,
                    subgoal_records=subgoal_records,
                    latest_note=latest_note,
                    replans=replans,
                )
                if next_plan is None:
                    return _make_res(term_status, term_err)
                plan = next_plan
                plan_records.append(
                    {"ok": True, "elapsed_s": 0.0, "plan": plan.model_dump()}
                )
                idx = 0
                continue

            sg = plan.subgoals[idx]
            t_sg = time.monotonic()
            report, stopped_by_monitor = self._run_one_subgoal(sg, context)
            last_obs = report.after_obs
            total_cycles += len(report.cycles)
            all_receipts.extend(report.receipts)

            t_ver = time.monotonic()
            vres = self.verifier.verify(
                task=task,
                subgoal=sg,
                before_obs=report.before_obs,
                after_obs=report.after_obs,
                receipts=report.receipts,
            )
            ver_elapsed = time.monotonic() - t_ver
            verdict = (
                vres.verdict
                if vres.ok and vres.verdict is not None
                else Verdict(status="not_done", because=vres.error, replan=True)
            )
            verdicts.append({"subgoal": sg.name, **verdict.model_dump()})
            subgoal_records.append(
                {
                    "name": sg.name,
                    "elapsed_s": round(time.monotonic() - t_sg, 3),
                    "stopped_by_monitor": stopped_by_monitor,
                    "verdict": {
                        "ok": vres.ok,
                        "elapsed_s": round(ver_elapsed, 3),
                        "verdict": verdict.model_dump(),
                    },
                    "cycles": [
                        {
                            "index": c.index,
                            "done": c.done,
                            "timing": dict(c.timing),
                            "receipts": [r.as_dict() for r in c.receipts],
                        }
                        for c in report.cycles
                    ],
                }
            )
            self.evidence.record(
                "verdict",
                sg.name,
                f"{verdict.status}: {verdict.because}",
                verdict.model_dump(),
            )

            if verdict.status == "task_done":
                completed.append(sg.name)
                return _make_res("task_done")
            if verdict.status == "abort":
                return _make_res("aborted", verdict.because)

            if self.memory is not None:
                mres = self.memory.summarize(task, self.evidence)
                if mres.ok and mres.note is not None:
                    latest_note = mres.note
                    notes.append(mres.note.model_dump())

            # Force replan on ANY frame_epoch change so stale cross-epoch target_boxes are never executed
            if report.frame_epoch_changed:
                if verdict.status == "done":
                    completed.append(sg.name)
                context.clear_spatial_caches(report.after_obs.telemetry.frame_epoch)
                context.table_z_m = self.adapter.capabilities().table_z_m
                new_plan, err = self._attempt_replan(
                    task=task,
                    obs=report.after_obs,
                    completed=completed,
                    reason="active coordinate frame epoch changed; re-anchor remaining subgoals on new views",
                    latest_note=latest_note,
                    replans=replans,
                )
                if new_plan is None:
                    return _make_res(
                        "aborted" if err.startswith("aborted:") else "failed",
                        err.removeprefix("aborted:"),
                    )
                plan = new_plan
                plan_records.append(
                    {"ok": True, "elapsed_s": 0.0, "plan": plan.model_dump()}
                )
                idx = 0
                continue

            self._update_verified_anchor(context, sg, report, verdict)
            if verdict.status == "done" and not verdict.replan:
                completed.append(sg.name)
                idx += 1
                continue

            if replans >= self.max_replans:
                return _make_res(
                    "exhausted", f"max_replans ({self.max_replans}) reached"
                )
            replans += 1
            new_plan, err = self._attempt_replan(
                task=task,
                obs=report.after_obs,
                completed=completed,
                reason=verdict.because or report.stop_reason,
                latest_note=latest_note,
                replans=replans,
            )
            if new_plan is None:
                return _make_res(
                    "aborted" if err.startswith("aborted:") else "failed",
                    err.removeprefix("aborted:"),
                )
            plan = new_plan
            plan_records.append(
                {"ok": True, "elapsed_s": 0.0, "plan": plan.model_dump()}
            )
            idx = 0
            self.evidence.record(
                "plan", "", f"Replan #{replans}: {describe_plan(plan)}"
            )
