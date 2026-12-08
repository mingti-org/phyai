"""Episode and session runtime state containers for navigation inference."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.runtime.inference.navigation.segment_lifecycle import (
    ReplanAckLedger,
    SegmentRuntimeState,
    resolve_replan_request,
)
from enactive.runtime.inference.navigation.session_runtime import PolicySessionRuntime, SessionRuntimeError
from enactive.runtime.protocol import CanonicalAdapter

if TYPE_CHECKING:
    from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler


class EpisodeState:
    """封装所有 episode 级别的可变状态，通过 asyncio.Lock 保证并发安全。"""

    def __init__(self, config, understander_memory_size, max_history_frames):
        self.config = config
        self.lock = asyncio.Lock()
        self.history = HistoryBuffer(
            max_len=max_history_frames,
            understander_memory_size=understander_memory_size,
            action_max_len=config.hist_key_action_horizon,
            understander_sampling=config.understander_sampling_config,
        )
        self.episode_index = 0
        self.last_debug_base_dir = config.debug_dir
        self.high_policy_segment = SegmentRuntimeState()
        self.high_policy_replan = ReplanAckLedger()
        self.reset()

    def reset(self):
        self.history.reset()
        self.consecutive_small_movement_count = 0
        self.consecutive_state_stagnation_count = 0
        self.consecutive_pose_stagnation_count = 0
        self.last_pose_for_stag = None
        self.last_xy_pos = None
        self.episode_frames = []
        self.episode_positions = []
        self.mapping_frames = []
        self.mapping_states_xyzyaw = []
        self.client_trajectory_xyyaw = []
        self.last_instruction_sanitized = None
        self.last_artifact_folder = None
        self.last_summary = ""
        self.last_step_id = None
        self.last_episode_id = None
        self.last_instruction = None
        self.summary_blocked_last_step = False
        self.summary_raw_generated_last_step = ""
        self.summary_parse_source_last_step = "none"
        self.consecutive_stop_predictions = 0
        self.last_non_stop_actions = None
        self.last_stop_blocked_reason = ""
        self.last_executed_actions = []
        self.last_gt_path_error_m = None
        self.gt_progress_index = 0
        self.consecutive_gt_divergence_count = 0
        self.divergent_action_tail = []
        self.last_high_policy_output = None
        self.act_call_index = 0
        self.last_high_policy_act_call = None
        self.last_high_policy_env_step = None
        self.high_policy_segment.reset()
        self.high_policy_replan.reset()
        self.history_scheduler_last_debug = {
            "enabled": False,
            "mode": "off",
            "reason": "reset",
            "selected_config": self.config.understander_sampling_config,
        }
        self.artifact_terminal_event_id = None

    def snapshot_replan_retry_state(self) -> dict[str, Any]:
        fields = (
            "last_summary",
            "summary_blocked_last_step",
            "summary_raw_generated_last_step",
            "summary_parse_source_last_step",
            "consecutive_small_movement_count",
            "consecutive_stop_predictions",
            "last_non_stop_actions",
            "last_stop_blocked_reason",
            "last_executed_actions",
            "history_scheduler_last_debug",
            "act_call_index",
        )
        snapshot = {name: deepcopy(getattr(self, name)) for name in fields}
        snapshot["history_understander_sampling"] = deepcopy(self.history.understander_sampling)
        snapshot["history_visual_diverse_last_debug"] = deepcopy(self.history.visual_diverse_last_debug)
        return snapshot

    def restore_replan_retry_state(self, snapshot: dict[str, Any]) -> None:
        for name, value in snapshot.items():
            if name == "history_understander_sampling":
                self.history.understander_sampling = deepcopy(value)
            elif name == "history_visual_diverse_last_debug":
                self.history.visual_diverse_last_debug = deepcopy(value)
            else:
                setattr(self, name, deepcopy(value))


@dataclass(kw_only=True)
class NavigationSessionRuntime(PolicySessionRuntime):
    handler: NavigationPolicyHandler
    simulator: CanonicalAdapter
    normalization_task: str | None = None

    def validate_cached_replay(self, payload: Mapping[str, Any], response: Mapping[str, Any]) -> None:
        observation = payload.get("observation", {})
        control = observation.get("control_event")
        if not isinstance(control, dict) or control.get("type") != "high_policy_replan_ack" or "error" in response:
            return
        segment = self.episode_state.high_policy_segment
        ledger = self.episode_state.high_policy_replan
        if response.get("replan_required"):
            if not ledger.inflight_token and segment.accepts_replan_token(response["control_event"]["token"]):
                return
        else:
            decision = resolve_replan_request(segment, ledger, ack_event_present=True, ack_token=control.get("token"))
            if decision.action == "cached":
                return
        raise SessionRuntimeError("high-policy replan ACK response cache expired")

    async def reinitialize(self):
        await self.handler._submit_episode_artifacts(
            self,
            event_id=self.handler._local_artifact_event_id(self, "session_reset"),
            termination_kind="aborted",
            terminal_payload={"reason": "session_reset"},
            complete=False,
        )
        await super().reinitialize()
        self.normalization_task = None

    async def close(self, *, aborted):
        if self.closed:
            return
        failures = []
        if aborted:
            try:
                await self.handler._submit_episode_artifacts(
                    self,
                    event_id=self.handler._local_artifact_event_id(self, "session_shutdown"),
                    termination_kind="aborted",
                    terminal_payload={"reason": "session_shutdown"},
                    complete=False,
                )
            except Exception as exc:
                failures.append(exc)
        if self.high_policy_state is not None:
            try:
                self.high_policy_state.reset()
            except Exception as exc:
                failures.append(exc)
        try:
            await super().close(aborted=aborted)
        except Exception as exc:
            failures.append(exc)
        if failures:
            raise RuntimeError("navigation session close failed: " + "; ".join((str(exc) for exc in failures)))


@dataclass(frozen=True)
class _ReplanControlResult:
    ack_token: str
    reuse_observation: bool
    early_response: dict[str, Any] | None = None
    policy_state_candidate: Any = None


