from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import Future
import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .control import ControlCancelled


STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
STEP_SIZE_M = 0.25
TURN_ANGLE_DEG = 15.0
NAVIGATION_RGB_VIEWS = ("front", "left", "right", "rear")


from enactive.runtime.protocol import (  # noqa: E402, F401
    ResetDecision,
    SimulatorActionPlan,
    SimulatorObservation,
    normalize_client_trajectory_xyyaw,
)


@dataclass
class EpisodeSpec:
    """What the deploy client needs to drive and label one simulator episode."""

    episode_id: str
    instruction: str
    scene_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulatorClientCapabilities:
    """Optional controls and observation behavior exposed by a client backend."""

    post_action_observation: bool = False
    action_step_frames: bool = False
    native_action_receipts: bool = False
    episode_reset: bool = False
    camera_pitch_control: bool = False
    default_camera_pitch_deg: float | None = None
    temporal_action_chunks: bool = False
    scheduled_episode_evaluation: bool = False
    # Bound native execution while preserving the complete spatial action plan.
    native_step_student: bool = False
    robot_enable: bool = False
    human_intervention: bool = False
    interruptible_execution: bool = False
    leader_mirroring: bool = False
    rollout_capture: bool = False


from enactive.core.common.policy_protocol import navigation_stop_policy  # noqa: E402, F401


def integrate_actions(
    x: float,
    y: float,
    yaw_deg: float,
    actions: list[int],
    *,
    step_m: float = STEP_SIZE_M,
    turn_deg: float = TURN_ANGLE_DEG,
) -> tuple[float, float, float]:
    """Forward-kinematics for the shared discrete action contract."""

    for action in actions:
        if action == FORWARD:
            yaw_rad = math.radians(yaw_deg)
            x += step_m * math.cos(yaw_rad)
            y += step_m * math.sin(yaw_rad)
        elif action == LEFT:
            yaw_deg += turn_deg
        elif action == RIGHT:
            yaw_deg -= turn_deg
    return x, y, (yaw_deg + 180.0) % 360.0 - 180.0


class SimulatorClient(ABC):
    """Client-side driver that talks to a simulator or robot environment.

    ``SimulatorAdapter`` is the server-side half: it parses one HTTP payload and
    formats one response inside the policy server. ``SimulatorClient`` is the environment
    driver used by live/deploy entrypoints: it reads observations from Habitat,
    Go2, UE, etc., posts them to the policy server, then executes the response.
    """

    name: str = "base"
    deliver_stop_response: bool = False
    terminates_on_policy_stop: bool = True
    action_execution_semantics: tuple[str, ...] | None = None
    chunk_execute_horizon: int | None = None
    max_act_calls: int | None = None
    capabilities = SimulatorClientCapabilities()

    @abstractmethod
    def episodes(self) -> list[EpisodeSpec]:
        """All episodes or live sessions exposed by this simulator client."""

    @abstractmethod
    def reset(self, spec: EpisodeSpec) -> None:
        """Start a new simulator episode or live session."""

    @abstractmethod
    def get_observation(self) -> dict[str, Any]:
        """Current observation in the Enactive online policy-server wire format."""

    @abstractmethod
    def apply_actions(self, result: dict[str, Any]) -> bool | None:
        """Execute one response; return False if control loss cancelled completion."""

    @abstractmethod
    def is_done(self) -> bool:
        """True once the simulator client reached its local episode end."""

    def pose_xyyaw(self) -> tuple[float, float, float]:
        """Current model-frame pose for logging/dashboard display."""

        return (0.0, 0.0, 0.0)

    def reset_episode_history(self) -> None:  # noqa: B027 - optional override
        """Reset client-side episode history without resetting the simulator/robot."""

    def termination_info(self) -> dict[str, Any]:
        """Describe the local terminal event for the current client episode."""

        return {}

    def deployment_diagnostics(self) -> dict[str, Any]:
        """Backend-owned startup facts suitable for generic operator logging."""

        return {}

    def dashboard_initial_instruction(self) -> str:
        """Initial operator text for live backends without dataset episodes."""

        return ""

    def drain_render_frames(self) -> list[np.ndarray]:
        """Return newly rendered native frames for generic artifact persistence."""

        return []

    def enable_human_intervention(self) -> None:
        """Opt in before creating workers; adapters must validate exclusive control."""
        raise NotImplementedError("backend does not support human intervention")

    def begin_intervention_episode(self, episode_id: str) -> dict[str, Any]:
        """Create worker-owned control state for an already recording raw episode."""
        raise NotImplementedError("backend does not support human intervention")

    def request_control_source(self, source: str, *, episode_id: str, reason: str = "operator") -> Future:
        """Revoke the old source immediately; resolve only after a verified handover."""
        raise NotImplementedError("backend does not support interruptible handover")

    def control_state(self) -> Future:
        """Return authoritative control state and lossless transition events."""
        raise NotImplementedError("backend does not support control state")

    def handle_policy_error(self) -> None:  # noqa: B027 - optional override
        """Hold local motion after a policy request failure without ending the episode."""

    def prepare_episode(self) -> bool:
        """Prepare after RUN, before the first policy call; report changed observations."""

        return False

    def enable_robot(self) -> dict[str, Any]:
        """Send the backend's ready pose through an explicit dashboard control."""

        return {"ok": False, "message": "robot enable is unsupported"}

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Attach any client-side act-only payload before POST /act."""

        from .continuous import (
            CONTINUOUS_EXECUTION_SEMANTICS,
            canonical_continuous_client_capabilities,
        )

        prepared = dict(obs)
        prepared.setdefault(
            "client_capabilities",
            canonical_continuous_client_capabilities(
                execution_semantics=self.action_execution_semantics or (CONTINUOUS_EXECUTION_SEMANTICS,),
                chunk_execute_horizon=self.chunk_execute_horizon,
            ),
        )
        if self.capabilities.temporal_action_chunks:
            capabilities = dict(prepared["client_capabilities"])
            capabilities["temporal_action_chunks"] = True
            prepared["client_capabilities"] = capabilities
        if self.capabilities.native_step_student:
            prepared["client_capabilities"] = {
                **prepared["client_capabilities"],
                "native_step_student": True,
            }
        return prepared

    def commit_action_slice(
        self,
        result: dict[str, Any],
        *,
        start: int,
        count: int,
        policy_call_complete: bool,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Commit one temporal slice and return its exact model prefix."""

        if not self.capabilities.temporal_action_chunks:
            raise RuntimeError(f"{self.name} does not support temporal action subchunks")
        actions = np.asarray(result.get("continuous_action"), dtype=np.float32)
        start = int(start)
        count = int(count)
        if actions.ndim != 2 or start < 0 or count <= 0 or start + count > actions.shape[0]:
            raise ValueError(
                "action slice must select a non-empty range inside continuous_action: "
                f"shape={actions.shape}, start={start}, count={count}"
            )
        sliced = dict(result)
        sliced_actions = np.ascontiguousarray(actions[start : start + count])
        sliced["continuous_action"] = sliced_actions
        sliced["actions"] = sliced_actions
        sliced["action_horizon"] = count
        sliced["chunk_execute_horizon"] = count
        sliced["_enactive_temporal_subchunk"] = True
        sliced["_enactive_policy_call_complete"] = bool(policy_call_complete)
        sliced["_enactive_committed_action_slice"] = True
        return sliced, sliced_actions

    def execute_committed_action_slice(self, result: dict[str, Any]) -> None:
        """Execute a committed result, raising ControlCancelled if interrupted."""

        if not bool(result.get("_enactive_committed_action_slice", False)):
            raise ValueError("temporal action slice must be committed before execution")
        if self.apply_actions(result) is False:
            raise ControlCancelled("committed action slice was cancelled before completion")

    def apply_action_slice(
        self,
        result: dict[str, Any],
        *,
        start: int,
        count: int,
        policy_call_complete: bool,
    ) -> None:
        """Commit and execute one temporal subrange."""

        committed, _ = self.commit_action_slice(
            result,
            start=start,
            count=count,
            policy_call_complete=policy_call_complete,
        )
        self.execute_committed_action_slice(committed)

    def scene_reset(self, spec: EpisodeSpec) -> dict[str, Any]:  # noqa: ARG002
        """Switch simulator scene/episode and reset local rollout state if supported.

        This is a live-dashboard control. The default is deliberately unsupported:
        a generic ``reset()`` may be unsafe for real hardware clients such as Go2.
        """

        return {
            "ok": False,
            "message": f"{self.name} does not support dashboard scene reset",
        }

    def available_scenes(self) -> list[dict[str, str]]:
        """Scenes that can be selected from an interactive deployment UI."""

        return []

    def switch_scene(self, spec: EpisodeSpec, target_task_id: str) -> dict[str, Any]:  # noqa: ARG002
        """Switch to a specific interactive simulator task if supported."""

        return {
            "ok": False,
            "message": f"{self.name} does not support selecting a dashboard scene",
        }

    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:  # noqa: ARG002
        """Reset the current interactive episode without advancing scenes."""

        return {
            "ok": False,
            "message": f"{self.name} does not support dashboard episode reset",
        }

    def set_camera_pitch(self, pitch_deg: float) -> dict[str, Any]:  # noqa: ARG002
        """Set simulator camera pitch for live dashboard control if supported."""

        return {
            "ok": False,
            "message": f"{self.name} does not support dashboard camera pitch control",
        }

    def close(self) -> None:  # noqa: B027 - optional override
        """Release simulator/hardware resources."""


def merge_standard_metrics(
    metrics: dict[str, Any] | None,
    *,
    collision: bool | None = None,
    distance_to_goal: float | None = None,
    success: float | None = None,
    reference_path_gps: Any | None = None,
    goal_gps: Any | None = None,
) -> dict[str, Any]:
    """Fill the standard metrics keys consumed by ``enactive.data.dagger``.

    Adapters translate sim-native facts (UE execution events, Habitat metric
    dicts, ...) into these keys so DAgger trigger logic stays sim-agnostic:

    - ``collisions.is_collision`` (bool)  — collision trigger
    - ``distance_to_goal`` (meters)       — near-goal stop trigger
    - ``success`` (0/1)                   — same
    - ``reference_path_gps``              — GT-divergence trigger / gt_dense
    - ``goal_gps`` ([x, y], model frame)  — stop-at-final official-goal target

    Client-provided values always win; adapter-derived values only fill gaps.
    The shape matches Habitat's native metrics dict, so the Habitat adapter
    needs no translation.
    """
    merged: dict[str, Any] = dict(metrics) if isinstance(metrics, dict) else {}
    if collision is not None and "collisions" not in merged:
        merged["collisions"] = {"is_collision": bool(collision)}
    if distance_to_goal is not None and "distance_to_goal" not in merged:
        merged["distance_to_goal"] = float(distance_to_goal)
    if success is not None and "success" not in merged:
        merged["success"] = float(success)
    if reference_path_gps is not None and "reference_path_gps" not in merged:
        merged["reference_path_gps"] = reference_path_gps
    if goal_gps is not None and "goal_gps" not in merged:
        merged["goal_gps"] = goal_gps
    return merged


def standard_reset_decision(
    *,
    prev_episode_id: str | None,
    prev_instruction: str | None,
    prev_step_id: int | None,
    obs: SimulatorObservation,
) -> ResetDecision:
    """Shared episode/instruction/step reset contract for stateful clients."""

    episode_changed = bool(obs.episode_id) and prev_episode_id is not None and obs.episode_id != prev_episode_id
    instruction_changed = prev_instruction is not None and obs.instruction != prev_instruction
    step_restarted = obs.step_id == 0 and prev_step_id is not None and prev_step_id > 0
    if episode_changed:
        return ResetDecision(True, "episode_id_changed")
    if instruction_changed:
        return ResetDecision(True, "instruction_changed")
    if step_restarted:
        return ResetDecision(True, "step_id_restarted")
    return ResetDecision(False, "")


class SimulatorAdapter(Protocol):
    """Adapter boundary between Enactive online inference and a simulator backend."""

    name: str
    # Wire-level default for in-process adapters. Online clients explicitly
    # negotiate the canonical full-chunk + execute-prefix contract.
    action_transport: str
    supported_action_transports: tuple[str, ...]
    # Whether the in-process adapter defaults to native discrete actions.
    # Online clients own simulator-native execution and negotiate ``chunk``.
    discretizes: bool
    # Which derived discrete label id increases the model-frame yaw coordinate.
    # Discrete backends execute it; continuous backends retain it for DAgger
    # labels and diagnostics only.
    positive_yaw_action: int | None
    # Whether this backend can execute an oracle goal emitted by DAgger/GT
    # policy modes. Unsupported backends must fail before an oracle phase starts.
    supports_oracle_goal: bool

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        """Parse an HTTP payload into a simulator-neutral observation."""

    def parse_episode_end_trajectory(
        self, payload: dict[str, Any]
    ) -> np.ndarray | None:
        """Parse the client's final, complete episode trajectory."""
        return normalize_client_trajectory_xyyaw(payload.get("client_trajectory_xyyaw_m"))

    def detect_reset(
        self,
        *,
        prev_episode_id: str | None,
        prev_instruction: str | None,
        prev_step_id: int | None,
        obs: SimulatorObservation,
    ) -> ResetDecision:
        """Decide whether the online model state should be reset."""
        return standard_reset_decision(
            prev_episode_id=prev_episode_id,
            prev_instruction=prev_instruction,
            prev_step_id=prev_step_id,
            obs=obs,
        )

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        """Convert a local continuous trajectory to simulator-native discrete actions."""

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        """Serialize a backend-neutral action plan for the simulator client."""
