"""Canonical L4b unified execution, safety-gate, and objective-telemetry package."""

from __future__ import annotations

from .dispatcher import ActionDispatcher
from .primitives import ConversionError, PrimitiveExecutor
from .proposer import AttemptRecord, ProposalOutcome, Proposer
from .safety_gates import GateVerdict, SafetyGate, SafetyGateChain, build_safety_gates
from .subgoal_runner import CycleRecord, SubgoalRunReport, SubgoalRunner
from .telemetry import (
    ALLOWED_TELEMETRY_FIELDS,
    FORBIDDEN_PROMPT_PATTERNS,
    TelemetryRenderer,
    assert_clean_prompt_text,
    build_observer,
)

__all__ = [
    "ALLOWED_TELEMETRY_FIELDS",
    "ActionDispatcher",
    "AttemptRecord",
    "ConversionError",
    "CycleRecord",
    "FORBIDDEN_PROMPT_PATTERNS",
    "GateVerdict",
    "PrimitiveExecutor",
    "ProposalOutcome",
    "Proposer",
    "SafetyGate",
    "SafetyGateChain",
    "SubgoalRunReport",
    "SubgoalRunner",
    "TelemetryRenderer",
    "assert_clean_prompt_text",
    "build_observer",
    "build_safety_gates",
]
