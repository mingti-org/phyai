"""Simulator-neutral contract for high-level navigation policy providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from threading import Event
from typing import Any

import numpy as np


@dataclass
class HighPolicyInput:
    episode_id: str
    scene_id: str
    step_id: int | None
    instruction: str
    rgb: np.ndarray
    state_xyzyaw: np.ndarray
    depth: np.ndarray | None = None
    recent_rgbs: list[np.ndarray] = field(default_factory=list)
    recent_states_xyzyaw: list[np.ndarray] = field(default_factory=list)
    recent_frame_indices: list[int] = field(default_factory=list)
    selected_history_indices: list[int] = field(default_factory=list)
    current_view_rgbs: dict[str, np.ndarray] = field(default_factory=dict)
    current_history_sampling: dict[str, Any] = field(default_factory=dict)
    available_history_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    history_is_dense: bool = False
    last_executed_actions: list[int] = field(default_factory=list)
    rollout_metrics: dict[str, Any] = field(default_factory=dict)
    segment_outcome: Any = field(default_factory=dict)
    cancel_event: Event | None = field(default=None, repr=False, compare=False)


@dataclass
class HighPolicyOutput:
    enabled: bool = False
    selected_candidate_id: str | None = None
    local_waypoint_xyyaw: tuple[float, float, float] | None = None
    route_hint: str = ""
    confidence: float = 0.0
    task_mode: str = ""
    history_profile: str = ""
    history_sampling: dict[str, Any] | None = None
    request_stop: bool = False
    segment_id: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    debug: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def disabled(cls, *, reason: str = "disabled") -> "HighPolicyOutput":
        return cls(enabled=False, debug={"reason": reason})

    def to_prompt_context(
        self,
        *,
        target_mode: str = "full",
        style: str = "mrr_instruction",
    ) -> str:
        if not self.enabled:
            return ""
        mode = str(target_mode).strip().lower()
        normalized_style = str(style).strip().lower()
        if normalized_style in {"mrr_instruction", "instruction", "vlm_instruction"}:
            return self.route_hint.strip()
        if normalized_style in {"mrr_subgoal", "subgoal", "route"}:
            lines = [
                "High-level map planner subgoal:",
                "Use this as the next route segment from the 3D map/frontier planner; "
                "continue the original instruction after reaching it.",
            ]
        else:
            lines = ["Planner hint:"]
        if self.route_hint.strip():
            lines.append(self.route_hint.strip())
        if self.local_waypoint_xyyaw is not None and mode not in {"hint_only", "no_target", "text_only"}:
            dx, dy, dyaw = self.local_waypoint_xyyaw
            lines.append(f"Next local subgoal: dx={dx:.2f}m, dy={dy:.2f}m, dyaw={dyaw:.1f}deg.")
        if self.selected_candidate_id and mode not in {"hint_only", "text_only"}:
            lines.append(f"Selected candidate: {self.selected_candidate_id}.")
        if self.confidence > 0 and mode not in {"hint_only", "text_only"}:
            lines.append(f"Planner confidence: {self.confidence:.2f}.")
        return "\n".join(lines).strip()


class HighPolicy(ABC):
    name: str

    @abstractmethod
    def reset(self) -> None:
        """Clear episode-local planner state."""

    @abstractmethod
    def plan(self, planner_input: HighPolicyInput) -> HighPolicyOutput:
        """Return a route hint or local waypoint for the lower-level policy."""


__all__ = ["HighPolicy", "HighPolicyInput", "HighPolicyOutput"]
