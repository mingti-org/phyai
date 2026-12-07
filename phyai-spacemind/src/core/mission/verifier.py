"""Unified VLM Verifier judging subgoal & task completion strictly from images + objective receipts (L4c)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from pydantic import ValidationError

from src.contracts.actions import ExecutionReceipt
from src.contracts.deliberation import Subgoal, Verdict
from src.contracts.observation import Observation
from src.core.execution.telemetry import TelemetryRenderer, assert_clean_prompt_text
from src.vlm.endpoints import image_label_kwargs


@dataclass(frozen=True)
class VerdictResult:
    verdict: Optional[Verdict]
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict is not None and not self.error


def task_question(task: str, clauses: Sequence[str] = ()) -> str:
    if not clauses:
        return f"Has the full task been accomplished: {task}?"
    joined = "; ".join(f"({i + 1}) {c}" for i, c in enumerate(clauses))
    return f"Evaluate each clause of {task!r}: {joined}"


class Verifier:
    """Single canonical Verifier: always uses VLM + images + objective receipts (zero milestone short-circuits)."""

    def __init__(
        self,
        vlm_client: Any,
        planner_prompts: Mapping[str, Any],
        renderer: TelemetryRenderer,
        *,
        max_retries: int = 2,
    ) -> None:
        self.client = vlm_client
        self.prompts = dict(planner_prompts)
        self.renderer = renderer
        self.max_retries = max(0, int(max_retries))

    def verify(
        self,
        *,
        task: str,
        subgoal: Subgoal,
        before_obs: Observation,
        after_obs: Observation,
        receipts: Sequence[ExecutionReceipt],
    ) -> VerdictResult:
        cfg = self.prompts.get("verify") or {}
        system = str(cfg.get("system") or "")
        tmpl = str(
            cfg.get("text") or "TASK\n{task}\nSUBGOAL\n{subgoal}\n{robot}\n{receipts}"
        )
        robot_txt = self.renderer.render_telemetry(after_obs.telemetry)
        bt, at = before_obs.telemetry, after_obs.telemetry
        if bt.frame_epoch != at.frame_epoch or bt.active_arm != at.active_arm:
            robot_txt = (
                f"{robot_txt}\n"
                f"- state_transition: frame {bt.frame_name}(epoch={bt.frame_epoch}, arm={bt.active_arm}) -> "
                f"{at.frame_name}(epoch={at.frame_epoch}, arm={at.active_arm})"
            )
        prompt = tmpl.format(
            task=task,
            subgoal_name=subgoal.name,
            subgoal=subgoal.subgoal,
            criterion=subgoal.criterion,
            robot=robot_txt,
            receipts=self.renderer.render_receipts(receipts),
        )
        assert_clean_prompt_text(system)
        assert_clean_prompt_text(prompt)
        images = [*list(before_obs.images), *list(after_obs.images)]
        img_labels = [
            *[f"before:{c}" for c in before_obs.camera_names],
            *[f"after:{c}" for c in after_obs.camera_names],
        ]
        feedback = ""
        last_error = "invalid verify JSON"
        for attempt in range(self.max_retries + 1):
            body = (
                prompt
                if not feedback
                else f"{prompt}\n\nPREVIOUS FORMAT ERROR\n{feedback}\n"
                f"IMPORTANT: Reply ONLY with ONE valid JSON object starting with '{{' and ending with '}}' "
                f"(NEVER an empty array '[]'). Keys: status, because, evidence, identity, replan, clauses."
            )
            ask_kw = dict(image_label_kwargs(self.client, img_labels))
            if attempt > 0:
                import inspect

                if "temperature" in inspect.signature(self.client.ask_json).parameters:
                    ask_kw["temperature"] = 0.25
            reply = self.client.ask_json(body, images=images, system=system, **ask_kw)
            if not reply.ok or not isinstance(reply.data, dict):
                last_error = reply.error or "invalid verify JSON"
                feedback = last_error
                continue
            try:
                verdict = Verdict.model_validate(reply.data)
                return VerdictResult(verdict=verdict)
            except ValidationError as exc:
                last_error = str(exc)
                feedback = last_error
        return VerdictResult(verdict=None, error=last_error)
