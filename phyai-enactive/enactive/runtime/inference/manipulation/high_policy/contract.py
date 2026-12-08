"""Contract between a manipulation planner and the canonical policy handler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import threading
from typing import Any

import numpy as np


ARM_ANALYTIC_PRIMITIVES = (
    "move_to",
    "move_pose",
    "rotate_wrist",
    "rotate_pitch",
    "set_gripper",
    "release",
)
MOBILE_BASE_PRIMITIVES = (
    "move_base",
    "navigate_to",
)
ANALYTIC_PRIMITIVES = ARM_ANALYTIC_PRIMITIVES + MOBILE_BASE_PRIMITIVES
COMPLETION_AUTHORITIES = ("environment", "high_policy_visual")


@dataclass
class ManipulationHighPolicyInput:
    episode_id: str
    scene_id: str
    step_id: int | None
    instruction: str
    rgb: np.ndarray
    rgb_views: dict[str, np.ndarray]
    proprio_state: np.ndarray
    task_success: bool = False
    # ``environment`` is the simulator/benchmark success predicate. Real-world
    # clients can declare ``high_policy_visual`` when no privileged predicate
    # exists and the planner must verify completion from live observations.
    completion_authority: str = "environment"
    supported_primitives: tuple[str, ...] = ARM_ANALYTIC_PRIMITIVES
    last_primitive_result: dict[str, Any] = field(default_factory=dict)
    depth_m: np.ndarray | None = None
    camera_to_world: np.ndarray | None = None
    depth_views: dict[str, np.ndarray] = field(default_factory=dict)
    camera_to_world_views: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.completion_authority not in COMPLETION_AUTHORITIES:
            raise ValueError(f"Unsupported completion_authority: {self.completion_authority!r}")


@dataclass
class ManipulationHighPolicyOutput:
    enabled: bool
    action: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    summary: str = ""
    debug: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_vla(self) -> bool:
        return self.enabled and self.action == "vla_act"

    @property
    def is_analytic(self) -> bool:
        return self.enabled and self.action in ANALYTIC_PRIMITIVES

    @property
    def requests_finish(self) -> bool:
        return self.enabled and self.action == "finish"

    @classmethod
    def disabled(cls, reason: str) -> "ManipulationHighPolicyOutput":
        return cls(enabled=False, debug={"reason": reason})


class ManipulationHighPolicy(ABC):
    name: str

    @abstractmethod
    def reset(self) -> None:
        """Clear episode-local planner state while retaining durable memory."""

    def close(self) -> None:
        """Release resources owned by this provider after planner work drains."""

    @abstractmethod
    def plan(
        self,
        planner_input: ManipulationHighPolicyInput,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ManipulationHighPolicyOutput:
        """Select exactly one VLA, analytic, or finish action for this turn."""

    def finalize_episode(
        self, *, termination_kind: str, last_primitive_result: dict[str, Any] | None = None,
        task_success: bool | None = None,
    ) -> None:
        """Consume the final environment receipt before session state is cleared."""

    def status(self) -> dict[str, Any]:
        """Return optional bounded operator-facing progress state."""

        return {}

    def transform_vla_actions(self, actions: np.ndarray) -> np.ndarray:
        """Apply provider-owned safety constraints to one decoded VLA chunk."""

        return actions


__all__ = [
    "ANALYTIC_PRIMITIVES",
    "ARM_ANALYTIC_PRIMITIVES",
    "COMPLETION_AUTHORITIES",
    "ManipulationHighPolicy",
    "ManipulationHighPolicyInput",
    "ManipulationHighPolicyOutput",
    "MOBILE_BASE_PRIMITIVES",
]
