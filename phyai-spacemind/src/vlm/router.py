"""Transparent VLM client router supporting single-model and teacher-student DAgger (L3)."""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import yaml

from .client import VlmReply
from .endpoints import client_for


@dataclass(frozen=True)
class InterventionPolicy:
    mode: str = "single"
    roles: Tuple[str, ...] = ("planner", "executor")
    on_invalid_json: bool = True
    on_gate_refusal_streak: int = 2
    on_stall_cycles: int = 3
    on_monitor_stop: bool = True
    probability: float = 0.0
    seed: int = 0

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "InterventionPolicy":
        if not raw:
            return cls()
        inv = raw.get("intervention") or {}
        return cls(
            mode=str(raw.get("mode", "single")),
            roles=tuple(inv.get("roles") or ("planner", "executor")),
            on_invalid_json=bool(inv.get("on_invalid_json", True)),
            on_gate_refusal_streak=int(inv.get("on_gate_refusal_streak", 2)),
            on_stall_cycles=int(inv.get("on_stall_cycles", 3)),
            on_monitor_stop=bool(inv.get("on_monitor_stop", True)),
            probability=float(inv.get("probability", 0.0)),
            seed=int(inv.get("seed", 0)),
        )


def _accepts_routing_kwarg(client: Any) -> bool:
    fn = getattr(client, "ask_json", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "routing" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class DaggerClient:
    """Drop-in wrapper over QwenClient with configurable teacher intervention."""

    def __init__(
        self,
        role: str,
        student: Any,
        teacher: Optional[Any] = None,
        policy: Optional[InterventionPolicy] = None,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.role = role
        self.student = student
        self.teacher = teacher
        self.policy = policy or InterventionPolicy()
        self.state_provider = state_provider
        self._rng = random.Random(self.policy.seed)
        self.interventions: list[Dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.student, name)

    def health(self) -> Tuple[bool, str]:
        ok_s, detail_s = self.student.health()
        if self.teacher is None or self.policy.mode == "single":
            return ok_s, detail_s
        ok_t, detail_t = self.teacher.health()
        return (ok_s and ok_t), f"student=({detail_s}); teacher=({detail_t})"

    def _pre_intervention_reason(self) -> str:
        if (
            self.teacher is None
            or self.policy.mode == "single"
            or self.role not in self.policy.roles
        ):
            return ""
        state = self.state_provider() if self.state_provider is not None else {}
        if self.policy.mode == "dagger_probabilistic" and self.policy.probability > 0.0:
            if self._rng.random() < self.policy.probability:
                return f"probabilistic(p={self.policy.probability})"
        if self.policy.mode == "dagger_on_failure":
            if self.policy.on_monitor_stop and state.get("monitor_stop"):
                return "monitor_stop"
            if (
                int(state.get("gate_refusal_streak", 0))
                >= self.policy.on_gate_refusal_streak
            ):
                return f"gate_refusal_streak>={self.policy.on_gate_refusal_streak}"
            if int(state.get("stall_cycles", 0)) >= self.policy.on_stall_cycles:
                return f"stall_cycles>={self.policy.on_stall_cycles}"
        return ""

    def _ask_tagged(
        self,
        client: Any,
        *,
        actor: str,
        intervened: bool,
        reason: str,
        superseded_call_id: Optional[int],
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> VlmReply:
        meta = {
            "role": self.role,
            "actor": actor,
            "intervened": intervened,
            "intervention_reason": reason,
            "call_id": None,
            "superseded_call_id": superseded_call_id,
        }
        call_kwargs = dict(kwargs)
        if _accepts_routing_kwarg(client):
            call_kwargs["routing"] = dict(meta)
        reply = client.ask_json(*args, **call_kwargs)
        meta["call_id"] = getattr(reply, "recording_call_id", None)
        reply.routing = meta
        if intervened or actor == "teacher_shadow":
            self.interventions.append(meta)
        return reply

    def ask_json(self, *args: Any, **kwargs: Any) -> VlmReply:
        reason = self._pre_intervention_reason()
        if reason and self.teacher is not None:
            return self._ask_tagged(
                self.teacher,
                actor="teacher",
                intervened=True,
                reason=reason,
                superseded_call_id=None,
                args=args,
                kwargs=kwargs,
            )
        reply = self._ask_tagged(
            self.student,
            actor="student",
            intervened=False,
            reason="",
            superseded_call_id=None,
            args=args,
            kwargs=kwargs,
        )
        if (
            self.teacher is not None
            and self.role in self.policy.roles
            and self.policy.mode == "dagger_on_failure"
            and self.policy.on_invalid_json
            and not reply.ok
        ):
            return self._ask_tagged(
                self.teacher,
                actor="teacher",
                intervened=True,
                reason="student_invalid_json",
                superseded_call_id=reply.recording_call_id,
                args=args,
                kwargs=kwargs,
            )
        if (
            self.teacher is not None
            and self.role in self.policy.roles
            and self.policy.mode == "shadow_label"
        ):
            self._ask_tagged(
                self.teacher,
                actor="teacher_shadow",
                intervened=False,
                reason="shadow_label",
                superseded_call_id=reply.recording_call_id,
                args=args,
                kwargs=kwargs,
            )
        return reply


def build_role_client(
    role: str,
    dagger_config_path: Optional[str] = None,
    state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    **kwargs: Any,
) -> Any:
    if not dagger_config_path:
        return client_for(role, **kwargs)
    raw = yaml.safe_load(Path(dagger_config_path).read_text(encoding="utf-8")) or {}
    policy = InterventionPolicy.from_dict(raw)
    if policy.mode == "single":
        return client_for(role, **kwargs)
    student_cfg = raw.get("student") or {}
    teacher_cfg = raw.get("teacher") or {}
    student_kw = dict(kwargs)
    teacher_kw = dict(kwargs)
    if (student_cfg.get("urls") or {}).get(role):
        student_kw["url"] = student_cfg["urls"][role]
    if student_cfg.get("model_id"):
        student_kw["model"] = student_cfg["model_id"]
    if (teacher_cfg.get("urls") or {}).get(role):
        teacher_kw["url"] = teacher_cfg["urls"][role]
    if teacher_cfg.get("model_id"):
        teacher_kw["model"] = teacher_cfg["model_id"]
    return DaggerClient(
        role=role,
        student=client_for(role, **student_kw),
        teacher=client_for(role, **teacher_kw),
        policy=policy,
        state_provider=state_provider,
    )
