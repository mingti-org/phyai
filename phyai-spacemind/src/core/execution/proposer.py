"""Executor VLM Proposer validating CommandBatches against SafetyGateChain (L4b)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from pydantic import ValidationError

from src.contracts.actions import (
    ActionError,
    CommandBatch,
    ExecutionReceipt,
    parse_command,
)
from src.contracts.deliberation import Proposal
from src.contracts.observation import Observation
from src.contracts.robot import Capabilities
from src.core.grounding.locator import LocatedTarget

from .safety_gates import SafetyGateChain
from .telemetry import TelemetryRenderer, assert_clean_prompt_text
from src.vlm.endpoints import image_label_kwargs


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    error: str
    raw_text: str = ""


@dataclass(frozen=True)
class ProposalOutcome:
    proposal: Optional[Proposal]
    batch: Optional[CommandBatch]
    attempts: Tuple[AttemptRecord, ...] = ()
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.proposal is not None and not self.error


class Proposer:
    """Asks the Executor VLM for the next CommandBatch and enforces parse + safety gates."""

    def __init__(
        self,
        vlm_client: Any,
        executor_prompts: Mapping[str, Any],
        renderer: TelemetryRenderer,
        gates: SafetyGateChain,
        *,
        allowed_frames: Sequence[str] = ("base",),
        allowed_skills: Sequence[str] = (),
        terminating_skills: Sequence[str] = (),
        max_retries: int = 2,
    ) -> None:
        self.client = vlm_client
        self.prompts = dict(executor_prompts)
        self.renderer = renderer
        self.gates = gates
        self.allowed_frames = tuple(allowed_frames)
        self.allowed_skills = tuple(allowed_skills)
        self.terminating_skills = tuple(terminating_skills)
        self.max_retries = max(0, int(max_retries))

    def propose(
        self,
        *,
        subgoal: str,
        criterion: str,
        obs: Observation,
        caps: Capabilities,
        located: Optional[LocatedTarget],
        recent_receipts: Sequence[ExecutionReceipt],
    ) -> ProposalOutcome:
        propose_cfg = self.prompts.get("propose") or {}
        system = str(propose_cfg.get("system") or "")
        tmpl = str(propose_cfg.get("text") or "{subgoal}\n{robot}")
        live_caps = self.renderer.render_live_capabilities(
            caps, self.prompts.get("capabilities_block", "")
        )
        base_prompt = tmpl.format(
            subgoal=subgoal,
            criterion=criterion,
            capabilities=live_caps,
            skills=self.prompts.get("skills_block", ""),
            cameras=obs.camera_legend,
            robot=self.renderer.render_telemetry(obs.telemetry),
            grounding=self.renderer.render_grounding(located, obs.pose),
            history=self.renderer.render_receipts(recent_receipts[-6:]),
            command_schema=self.prompts.get("command_schema_json", "{}"),
        )
        assert_clean_prompt_text(system)
        assert_clean_prompt_text(base_prompt)

        attempts: List[AttemptRecord] = []
        feedback = ""
        for idx in range(self.max_retries + 1):
            prompt = (
                base_prompt
                if not feedback
                else f"{base_prompt}\n\nPREVIOUS REJECTION\n{feedback}"
            )
            reply = self.client.ask_json(
                prompt,
                images=list(obs.images),
                system=system,
                **image_label_kwargs(self.client, obs.camera_names),
            )
            if not reply.ok or not isinstance(reply.data, dict):
                feedback = f"Invalid JSON reply: {reply.error}"
                attempts.append(AttemptRecord(idx, feedback, reply.text[:200]))
                continue
            try:
                prop = Proposal.model_validate(reply.data)
            except ValidationError as exc:
                feedback = f"Proposal schema error: {exc}"
                attempts.append(AttemptRecord(idx, feedback, reply.text[:200]))
                continue
            if prop.done:
                return ProposalOutcome(
                    proposal=prop, batch=CommandBatch(), attempts=tuple(attempts)
                )
            if prop.command is None:
                feedback = "done=false requires a non-null 'command' object"
                attempts.append(AttemptRecord(idx, feedback, reply.text[:200]))
                continue
            # Dynamically restrict frames strictly to the live active frame + tool (reject stale epochs!)
            effective_frames = tuple(
                dict.fromkeys((caps.frame_name, obs.telemetry.frame_name, "tool"))
            )
            try:
                batch = parse_command(
                    prop.command,
                    allowed_frames=effective_frames,
                    allowed_skills=self.allowed_skills,
                    terminating_skills=self.terminating_skills,
                )
            except ActionError as exc:
                feedback = f"Command parse error: {exc}"
                attempts.append(AttemptRecord(idx, feedback, reply.text[:200]))
                continue
            verdict = self.gates.validate(batch, obs, caps)
            if not verdict.allowed:
                feedback = f"Safety gate refused command: {verdict.reason}"
                attempts.append(AttemptRecord(idx, feedback, reply.text[:200]))
                continue
            return ProposalOutcome(proposal=prop, batch=batch, attempts=tuple(attempts))
        return ProposalOutcome(
            proposal=None,
            batch=None,
            attempts=tuple(attempts),
            error=feedback or "proposal failed",
        )
