"""High-level task Planner and Replanner (L4c, zero single-environment hardcoding)."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Dict, Mapping, Optional, Sequence

from pydantic import ValidationError

from src.contracts.deliberation import Plan
from src.contracts.evidence import EvidenceLog
from src.contracts.observation import Observation
from src.core.execution.telemetry import TelemetryRenderer, assert_clean_prompt_text
from src.vlm.endpoints import image_label_kwargs
from src.core.grounding.box_matching import clean_boxes

from .text_utils import foreign_labels, unique_subgoal_names, without_labels


@dataclass(frozen=True)
class PlanResult:
    plan: Optional[Plan]
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.plan is not None and not self.error


def describe_plan(plan: Plan) -> str:
    lines = [f"Plan ({len(plan.subgoals)} subgoals): {plan.rationale}"]
    for idx, sg in enumerate(plan.subgoals, 1):
        arm_tag = f" [arm={sg.arm}]" if sg.arm else ""
        lines.append(
            f"  {idx}. {sg.name}{arm_tag}: {sg.subgoal} (criterion: {sg.criterion})"
        )
    return "\n".join(lines)


class Planner:
    """Decomposes user instructions into verifiable subgoals and replans on failure or frame switch."""

    def __init__(
        self,
        vlm_client: Any,
        planner_prompts: Mapping[str, Any],
        renderer: TelemetryRenderer,
        *,
        strip_foreign_labels: bool = False,
        max_retries: int = 3,
    ) -> None:
        self.client = vlm_client
        self.prompts = dict(planner_prompts)
        self.renderer = renderer
        self.strip_foreign_labels = bool(strip_foreign_labels)
        self.max_retries = max(0, int(max_retries))

    def _ask_json_kwargs(self, attempt: int, degenerate: bool) -> Dict[str, Any]:
        if attempt <= 0 or not degenerate:
            return {}
        try:
            sig = inspect.signature(self.client.ask_json)
            if "temperature" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return {"temperature": min(0.6, 0.2 * attempt)}
        except (TypeError, ValueError):
            pass
        return {}

    def _ask_plan(
        self, *, task: str, obs: Observation, system: str, prompt: str, label: str
    ) -> PlanResult:
        assert_clean_prompt_text(system)
        assert_clean_prompt_text(prompt)
        feedback = ""
        last_error = f"invalid {label} JSON"
        degenerate = False
        schema_hint = (
            'Each item in "subgoals" MUST use ONLY keys: '
            "name, subgoal, criterion, target, target_boxes, clause, max_cycles "
            "(do NOT emit action_type, skill_name, params, or description)."
        )
        for attempt in range(self.max_retries + 1):
            body = (
                prompt
                if not feedback
                else f"{prompt}\n\nPREVIOUS FORMAT ERROR\n{feedback}\n{schema_hint}\nReturn ONE valid JSON object only."
            )
            extra_kw = {
                **self._ask_json_kwargs(attempt, degenerate),
                **image_label_kwargs(self.client, obs.camera_names),
            }
            reply = self.client.ask_json(
                body, images=list(obs.images), system=system, **extra_kw
            )
            if not reply.ok or not isinstance(reply.data, dict):
                last_error = reply.error or f"invalid {label} JSON"
                feedback = last_error
                raw_txt = str(getattr(reply, "text", "") or "").strip()
                degenerate = (
                    raw_txt in ("", "[]", "{}") or "no JSON object" in last_error
                )
                continue
            try:
                parsed = Plan.model_validate(reply.data)
                return PlanResult(plan=self._postprocess(parsed, task, obs))
            except ValidationError as exc:
                last_error = str(exc)
                feedback = last_error[:600]
                degenerate = False
        return PlanResult(plan=None, error=last_error)

    def _postprocess(self, plan: Plan, task: str, obs: Observation) -> Plan:
        cleaned_subgoals = []
        cams = list(obs.raw_cameras.keys())
        for sg in unique_subgoal_names(plan.subgoals):
            target = sg.target
            if self.strip_foreign_labels and target:
                bad = foreign_labels(target, task)
                if bad:
                    target = without_labels(target, bad)
            boxes, _ = clean_boxes(sg.target_boxes, cameras=cams)
            cleaned_subgoals.append(
                sg.model_copy(update={"target": target, "target_boxes": boxes})
            )
        return plan.model_copy(
            update={
                "subgoals": cleaned_subgoals,
                "boxed_on": list(obs.camera_names),
                "boxed_at": float(obs.capture_time),
            }
        )

    def _live_capabilities(self, obs: Observation) -> str:
        base_lines = [
            ln
            for ln in str(self.prompts.get("capabilities_block") or "").splitlines()
            if not ln.strip().startswith(("- active_frame:", "- active_arm:"))
        ]
        base = "\n".join(base_lines)
        header = (
            f"live_frame: {obs.telemetry.frame_name} (frame_epoch={obs.telemetry.frame_epoch}) | "
            f"live_active_arm: {obs.telemetry.active_arm}"
        )
        if obs.telemetry.panel_frame_source:
            header += f" | panel_frame_source: {obs.telemetry.panel_frame_source}"
        return f"{header}\n{base}".strip()

    def plan(self, task: str, obs: Observation) -> PlanResult:
        cfg = self.prompts.get("plan") or {}
        vocab = str(self.prompts.get("vocabulary") or "")
        system = "\n\n".join(
            part for part in (str(cfg.get("system") or ""), vocab) if part
        )
        tmpl = str(cfg.get("text") or "TASK\n{task}\n{robot}")
        prompt = tmpl.format(
            task=task,
            capabilities=self._live_capabilities(obs),
            cameras=obs.camera_legend,
            skills=self.prompts.get("skills_block", ""),
            robot=self.renderer.render_telemetry(obs.telemetry),
        )
        return self._ask_plan(
            task=task, obs=obs, system=system, prompt=prompt, label="plan"
        )

    def replan(
        self,
        *,
        task: str,
        obs: Observation,
        completed_names: Sequence[str],
        evidence: EvidenceLog,
        reason: str,
        memory_text: str = "",
    ) -> PlanResult:
        cfg = self.prompts.get("replan") or {}
        vocab = str(self.prompts.get("vocabulary") or "")
        system = "\n\n".join(
            part for part in (str(cfg.get("system") or ""), vocab) if part
        )
        tmpl = str(cfg.get("text") or "TASK\n{task}\n{reason}\n{robot}")
        ev_text = (
            "\n".join(
                part
                for part in (memory_text, evidence.render(evidence.rows[-12:]))
                if part
            )
            or "(none)"
        )
        prompt = tmpl.format(
            task=task,
            capabilities=self._live_capabilities(obs),
            skills=self.prompts.get("skills_block", ""),
            robot=self.renderer.render_telemetry(obs.telemetry),
            completed=", ".join(completed_names) or "(none)",
            evidence=ev_text,
            reason=reason,
        )
        return self._ask_plan(
            task=task, obs=obs, system=system, prompt=prompt, label="replan"
        )
