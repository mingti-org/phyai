"""Model-agnostic online policy-state transaction helpers."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any


POLICY_MEMORY_MODE_EPISODE = "episode"
POLICY_MEMORY_MODE_RESET_EACH_ACTION = "reset_each_action"
POLICY_MEMORY_MODE_BYPASS = "bypass"
POLICY_MEMORY_MODES = frozenset(
    {
        POLICY_MEMORY_MODE_EPISODE,
        POLICY_MEMORY_MODE_RESET_EACH_ACTION,
        POLICY_MEMORY_MODE_BYPASS,
    }
)


@dataclass(frozen=True)
class StatefulPolicyCall:
    enabled: bool
    input_state: Any = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)


def normalize_policy_memory_mode(value: str | None) -> str:
    mode = str(value or POLICY_MEMORY_MODE_EPISODE).strip().lower()
    if mode not in POLICY_MEMORY_MODES:
        expected = ", ".join(sorted(POLICY_MEMORY_MODES))
        raise ValueError(f"ENACTIVE_SIM_POLICY_MEMORY_MODE must be one of: {expected}")
    return mode


def supports_stateful_policy(capabilities: Any) -> bool:
    return bool(getattr(capabilities, "supports_stateful_policy", False))


def validate_stateful_policy_startup(
    *,
    model: Any,
    capabilities: Any,
    memory_mode: str,
) -> None:
    mode = normalize_policy_memory_mode(memory_mode)
    enabled = supports_stateful_policy(capabilities)
    if not enabled:
        if mode != POLICY_MEMORY_MODE_EPISODE:
            raise ValueError("policy memory controls require a model with stateful-policy capability")
        return
    for name in ("initial_policy_state", "get_action"):
        if not callable(getattr(model, name, None)):
            raise TypeError(f"stateful-policy capability requires model.{name}(...)")


def prepare_stateful_policy_call(
    *,
    model: Any,
    capabilities: Any,
    current_state: Any,
    memory_mode: str,
    batch_size: int,
    device: Any,
) -> StatefulPolicyCall:
    mode = normalize_policy_memory_mode(memory_mode)
    if not supports_stateful_policy(capabilities):
        return StatefulPolicyCall(enabled=False)
    if mode == POLICY_MEMORY_MODE_RESET_EACH_ACTION or current_state is None:
        input_state = model.initial_policy_state(batch_size, device=device)
    else:
        input_state = current_state
    return StatefulPolicyCall(
        enabled=True,
        input_state=input_state,
        kwargs={
            "policy_state": input_state,
            "memory_bypass": mode == POLICY_MEMORY_MODE_BYPASS,
        },
    )


def pop_stateful_policy_candidate(
    result: MutableMapping[str, Any],
    call: StatefulPolicyCall,
) -> Any:
    if not isinstance(result, MutableMapping):
        raise TypeError("policy action result must be a mutable mapping")
    if not call.enabled:
        if "policy_state" in result:
            raise RuntimeError("non-stateful policy returned an unexpected policy_state")
        return None
    if "policy_state" not in result:
        raise RuntimeError("stateful policy action did not return policy_state")
    candidate = result.pop("policy_state")
    if not bool(result.get("valid", True)):
        return None
    if candidate is None or candidate is call.input_state:
        raise RuntimeError("stateful policy must return a new immutable policy-state candidate")
    return candidate


def commit_stateful_policy_candidate(
    runtime: Any,
    candidate: Any,
    *,
    memory_mode: str,
) -> None:
    if candidate is None:
        return
    mode = normalize_policy_memory_mode(memory_mode)
    runtime.policy_state = None if mode == POLICY_MEMORY_MODE_RESET_EACH_ACTION else candidate


__all__ = [
    "POLICY_MEMORY_MODE_BYPASS",
    "POLICY_MEMORY_MODE_EPISODE",
    "POLICY_MEMORY_MODE_RESET_EACH_ACTION",
    "POLICY_MEMORY_MODES",
    "StatefulPolicyCall",
    "commit_stateful_policy_candidate",
    "normalize_policy_memory_mode",
    "pop_stateful_policy_candidate",
    "prepare_stateful_policy_call",
    "supports_stateful_policy",
    "validate_stateful_policy_startup",
]
