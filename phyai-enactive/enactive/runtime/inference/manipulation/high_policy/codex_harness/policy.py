"""Codex Responses planner orchestration for Harness VLA execution."""

from __future__ import annotations

import copy
from dataclasses import replace
from itertools import count
import json
import threading
import time
from typing import Any

from enactive.runtime.inference.common.openai_responses import (
    ResponsesCancelledError,
    ResponsesClientConfig,
    extract_function_calls,
    image_array_data_url,
)

from ..config import CodexHarnessConfig
from ..contract import (
    ManipulationHighPolicy,
    ManipulationHighPolicyInput,
    ManipulationHighPolicyOutput,
)
from .execution import CodexHarnessExecutionMixin
from .memory import CodexHarnessMemoryMixin
from .perception import CodexHarnessPerceptionMixin
from .prompt import TERMINAL_ACTIONS, initial_user_prompt, observation_prompt, system_prompt, tools_for
from .session import CodexHarnessSessionMixin, PlannerStallDetected
from .sam3 import LocalSam3Runtime
from .tools import CodexHarnessToolsMixin


_PLANNER_COMPLETION_MODE = "planner_visual_environment_scored"
_METADATA_COMPLETION_ORACLE_KEYS = {
    "done",
    "environment_success",
    "episode_truncated",
    "libero_terminated",
    "reward",
    "success",
    "task_success",
    "terminated",
    "truncated",
}
_RESULT_COMPLETION_ORACLE_KEYS = _METADATA_COMPLETION_ORACLE_KEYS - {"success"}
_COMPLETION_REASON_FIELDS = {"reason", "interruption_reason", "stop_reason", "termination_reason"}
_COMPLETION_REASON_VALUES = {
    "task_success",
    "environment_success",
    "terminated",
    "truncated",
    "episode_already_terminated",
}


def _without_completion_oracles(value: Any, *, keys: set[str]) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_completion_oracles(item, keys=keys)
            for key, item in value.items()
            if str(key).lower() not in keys
            and not (
                str(key).lower() in _COMPLETION_REASON_FIELDS
                and isinstance(item, str)
                and item.strip().lower() in _COMPLETION_REASON_VALUES
            )
        }
    if isinstance(value, list):
        return [_without_completion_oracles(item, keys=keys) for item in value]
    if isinstance(value, tuple):
        return tuple(_without_completion_oracles(item, keys=keys) for item in value)
    return value


class CodexHarnessHighPolicy(
    CodexHarnessSessionMixin,
    CodexHarnessToolsMixin,
    CodexHarnessPerceptionMixin,
    CodexHarnessMemoryMixin,
    CodexHarnessExecutionMixin,
    ManipulationHighPolicy,
):
    """Select one retryable VLA or analytic primitive from live RGB-D evidence."""

    name = "codex_harness"

    def _planner_visible_input(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> ManipulationHighPolicyInput:
        if self.config.completion_mode != _PLANNER_COMPLETION_MODE:
            return planner_input
        return replace(
            planner_input,
            task_success=False,
            last_primitive_result=_without_completion_oracles(
                planner_input.last_primitive_result,
                keys=_RESULT_COMPLETION_ORACLE_KEYS,
            ),
            metadata=_without_completion_oracles(
                planner_input.metadata,
                keys=_METADATA_COMPLETION_ORACLE_KEYS,
            ),
        )

    def __init__(
        self,
        config: CodexHarnessConfig,
        *,
        client_config: ResponsesClientConfig,
    ) -> None:
        self.config = config
        self.client_config = client_config
        self._sam3 = LocalSam3Runtime(config.sam3_checkpoint, device=config.sam3_device)
        self._lock = threading.Lock()
        self._closed = False
        self._event_lock = threading.Lock()
        self._replay = self._load_replay(config.response_path)
        self._replay_index = 0
        self._persisted_failure_signatures: set[str] = set()
        self.reset()

    def close(self) -> None:
        """Release process-local perception and episode state."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self.reset()
            finally:
                self._sam3.close()

    def reset(self) -> None:
        self._episode_id = ""
        self._episode_instruction = ""
        self._completion_authority = None
        self._last_planner_input = None
        self._selected_arm = None
        self._geometry_frame_id = None
        self._grasp_macros_supported = False
        self._episode_success_confirmed = False
        self._episode_score = None
        self._episode_end_record: dict[str, Any] | None = None
        self._episode_finalized = False
        self._task_key = ""
        self._benchmark_seed: int | None = None
        self._trace: list[dict[str, Any]] = []
        self._notes: list[dict[str, str]] = []
        self._last_result_identity: str | None = None
        self._active_vla: dict[str, Any] | None = None
        self._pick_recovery: dict[str, Any] | None = None
        self._grounding_sequence = 0
        self._coarse_groundings: dict[str, dict[str, Any]] = {}
        self._grasp_grounding = self._empty_grasp_grounding()
        self._active_action_event_sequence: int | None = None
        self._active_action_semantic_step: int | None = None
        self._active_action_name = ""
        self._task_memory_loaded = False
        self._global_memory_loaded = False
        self._reference_task_memory_loaded = False
        self._reference_global_memory_loaded = False
        self._calibrated_view_names: tuple[str, ...] = ()
        self._system_instructions: str | None = None
        self._tool_specs: list[dict[str, Any]] | None = None
        self._conversation_items: list[dict[str, Any]] = []
        self._initial_context_added = False
        self._planner_turns_used = 0
        self._last_response_timing: dict[str, Any] = {}
        self._pending_terminal_call: dict[str, Any] | None = None
        self._terminal_receipt_request_id = ""
        self._completed_vla_result: dict[str, Any] | None = None
        self._pick_retention_check: dict[str, Any] | None = None
        self._gripper_hold_active = False
        self._held_object_grounding: dict[str, Any] | None = None
        self._held_object_intent: dict[str, Any] | None = None
        self._placement_groundings: list[dict[str, Any]] = []
        self._perception_intent_sequence = 0
        self._last_eef_pos: tuple[float, float, float] | None = None
        self._driver_state_history: dict[int, dict[str, Any]] = {}
        self._observation_history: dict[int, ManipulationHighPolicyInput] = {}
        with self._event_lock:
            self._event_sequence = 0
            self._semantic_step_sequence = 0
            self._events: list[dict[str, Any]] = []
            self._live_output_active = False
            self._live_output = ""
            self._live_output_round: int | None = None
            self._live_summary_raw = ""
            self._live_output_raw = ""
            self._live_visible_summary = ""
            self._stream_semantic_progress_at = 0.0
            self._stream_function_call_started = False
            self._stream_summary_stall_started_at: float | None = None
            self._stream_summary_progress_signature: tuple[str, ...] = ()
            self._stream_output_progress_signature: tuple[str, ...] = ()

    def status(self) -> dict[str, Any]:
        with self._event_lock:
            task_root = self._task_memory_root()
            task_memory_available = bool(
                task_root is not None
                and self._task_key
                and (
                    (task_root / f"{self._task_key}_s0.json").is_file()
                    or (task_root / f"{self._task_key}_s0.jsonl").is_file()
                )
            )
            global_path = self._global_memory_path()
            global_memory_available = bool(
                global_path is not None and global_path.is_file() and global_path.stat().st_size > 0
            )
            reference_root = self._reference_memory_root()
            reference_available = bool(
                reference_root is not None and (reference_root / "memory" / "MEMORY.md").is_file()
            )
            return {
                "high_policy_event_episode_id": self._episode_id,
                "manipulation_high_policy_vla_pick_contract": self.config.vla_pick_contract,
                "manipulation_high_policy_vla_tool_contract": self.config.vla_tool_contract,
                "high_policy_events": [dict(event) for event in self._events],
                "high_policy_live_output_active": self._live_output_active,
                "high_policy_live_output": self._live_output,
                "high_policy_live_output_round": self._live_output_round,
                "manipulation_high_policy_planner_budget": {
                    "planner_turns_used": self._planner_turns_used,
                    "planner_turn_limit": int(self.config.max_planner_turns),
                },
                "manipulation_high_policy_memory": {
                    "memory_mode": self.config.memory_mode,
                    "learning_enabled": bool(self.config.learn_memory),
                    "learning_allowed": self._memory_writes_allowed(),
                    "benchmark_seed": self._benchmark_seed,
                    "task_memory_configured": self._task_memory_root() is not None,
                    "task_memory_available": task_memory_available,
                    "task_memory_loaded": self._task_memory_loaded,
                    "global_memory_configured": self._global_memory_path() is not None,
                    "global_memory_available": global_memory_available,
                    "global_memory_loaded": self._global_memory_loaded,
                    "reference_memory_configured": reference_root is not None,
                    "reference_memory_available": reference_available,
                    "reference_task_memory_loaded": self._reference_task_memory_loaded,
                    "reference_global_memory_loaded": self._reference_global_memory_loaded,
                    "episode_notes": len(self._notes),
                },
                "manipulation_high_policy_perception": {
                    **self._sam3.status(),
                    "calibrated_views": list(self._calibrated_view_names),
                    "coarse_to_fine": self._json_safe(self._grasp_grounding),
                },
            }

    def plan(
        self,
        planner_input: ManipulationHighPolicyInput,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ManipulationHighPolicyOutput:
        with self._lock:
            if self._closed:
                raise RuntimeError("Codex Harness High Policy is closed")
            self._raise_if_cancelled(cancel_event)
            return self._plan_locked(planner_input, cancel_event=cancel_event)

    def _plan_locked(
        self,
        planner_input: ManipulationHighPolicyInput,
        *,
        cancel_event: threading.Event | None,
    ) -> ManipulationHighPolicyOutput:
        self._raise_if_cancelled(cancel_event)
        if planner_input.episode_id and planner_input.episode_id != self._episode_id:
            self.reset()
            self._episode_id = planner_input.episode_id
        if self._episode_finalized:
            raise ValueError("Episode already finalized; start a new episode_id")
        if not self._episode_instruction:
            self._episode_instruction = planner_input.instruction
        elif planner_input.instruction != self._episode_instruction:
            raise ValueError("manipulation instruction changed inside one episode; start a new episode_id")
        if self._completion_authority is None:
            self._completion_authority = planner_input.completion_authority
        elif planner_input.completion_authority != self._completion_authority:
            raise ValueError("completion_authority changed inside one episode; start a new episode_id")
        environment_task_success = bool(planner_input.task_success)
        planner_input = self._planner_visible_input(planner_input)
        self._last_planner_input = planner_input
        self._benchmark_seed = self._benchmark_seed_from_input(planner_input)
        self._task_key = self._memory_key(planner_input)
        self._episode_artifact_dir().mkdir(parents=True, exist_ok=True)
        self._calibrated_view_names = tuple(sorted(planner_input.depth_views))
        self._grasp_macros_supported = self._supports_grasp_macros(planner_input)
        self._record_observation(planner_input)
        self._record_previous_result(planner_input.last_primitive_result)
        continuation = self._continue_vla_macro(planner_input)
        if continuation is not None:
            continuation.debug["planner_turns_used"] = self._planner_turns_used
            continuation.debug["planner_turn_limit"] = int(self.config.max_planner_turns)
            self._trace.append(
                {
                    "action": continuation.action,
                    **continuation.arguments,
                    "continuation": True,
                }
            )
            return self._with_events(continuation)
        if self.config.completion_mode == "environment" and environment_task_success:
            summary = "Environment success predicate reached."
            self._trace.append(
                {
                    "action": "finish",
                    "status": "success",
                    "summary": summary,
                    "source": "environment_success",
                }
            )
            self._write_task_memory(summary=summary)
            semantic_step = self._next_semantic_step()
            self._record_event(
                "decision",
                "finish",
                status="ok",
                arguments={"status": "success"},
                result={"source": "environment_success"},
                semantic_step=semantic_step,
            )
            return self._with_events(
                ManipulationHighPolicyOutput(
                    enabled=True,
                    action="finish",
                    arguments={"status": "success"},
                    confidence=1.0,
                    summary=summary,
                    debug={
                        "provider": self.name,
                        "finish_status": "success",
                        "source": "environment_success",
                        "semantic_step": semantic_step,
                        "planner_turns_used": self._planner_turns_used,
                        "planner_turn_limit": int(self.config.max_planner_turns),
                    },
                )
            )
        previous_result_in_conversation = self._complete_pending_terminal_call(planner_input)
        initial_turn = not self._initial_context_added
        task_memory = self._read_task_memory(planner_input) if initial_turn else ""
        global_memory = self._read_global_memory(planner_input) if initial_turn else ""
        memory_access = self._memory_access_prompt() if initial_turn else ""

        if self._system_instructions is None:
            self._system_instructions = system_prompt(
                sam3_available=self._sam3.available,
                vla_pick_contract=self.config.vla_pick_contract,
                vla_tool_contract=self.config.vla_tool_contract,
                completion_authority=planner_input.completion_authority,
                completion_mode=self.config.completion_mode,
                grasp_macros_supported=self._grasp_macros_supported,
            )
        current_tool_specs = tools_for(
            planner_input.supported_primitives,
            sam3_available=self._sam3.available,
            vla_tool_contract=self.config.vla_tool_contract,
            completion_mode=self.config.completion_mode,
        )
        current_tool_specs = self._tools_for_input(planner_input, current_tool_specs)
        if self._tool_specs is None:
            self._tool_specs = current_tool_specs
        elif current_tool_specs != self._tool_specs:
            raise ValueError("manipulation tool definitions changed inside one episode; start a new episode_id")

        content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": (
                    (
                        initial_user_prompt(
                            planner_input,
                            task_memory=task_memory,
                            global_memory=global_memory,
                            memory_access=memory_access,
                            artifact_dir=str(self._episode_artifact_dir()),
                            vla_pick_contract=self.config.vla_pick_contract,
                            vla_tool_contract=self.config.vla_tool_contract,
                            completion_mode=self.config.completion_mode,
                        )
                        + "\n\n"
                        if initial_turn
                        else ""
                    )
                    + observation_prompt(
                        planner_input,
                        completion_mode=self.config.completion_mode,
                        runtime_grounding=self._runtime_grounding_context(planner_input),
                        recovered_previous_result=(
                            planner_input.last_primitive_result
                            if planner_input.last_primitive_result and not previous_result_in_conversation
                            else None
                        ),
                    )
                ),
            }
        ]
        for view_name in self._observation_image_views(planner_input)[:max(1, int(self.config.max_images))]:
            content.append({"type": "input_text", "text": f"Camera pixel frame: {view_name}"})
            content.append({
                "type": "input_image",
                "image_url": image_array_data_url(planner_input.rgb_views[view_name]),
                "detail": "high",
            })
        input_items = self._prune_history_images(
            [
                *copy.deepcopy(self._conversation_items),
                {"role": "user", "content": content},
            ]
        )
        planner_event_sequence = self._record_event(
            "planner",
            self.name,
            status="running",
            detail=f"环境步 {planner_input.step_id if planner_input.step_id is not None else '-'}",
        )

        try:
            round_progress_signatures: list[str] = []
            stalled_tool_rounds = 0
            for round_index in count():
                self._raise_if_cancelled(cancel_event)
                if self._planner_turns_used >= int(self.config.max_planner_turns):
                    return self._planner_turn_limit_output(planner_event_sequence)
                try:
                    response = self._response(
                        self._system_instructions,
                        input_items,
                        self._tool_specs,
                        planner_round=round_index + 1,
                        cancel_event=cancel_event,
                    )
                finally:
                    self._clear_live_output()
                self._raise_if_cancelled(cancel_event)
                self._planner_turns_used += 1
                calls = extract_function_calls(response)
                if not calls:
                    raise ValueError("Codex Harness response contained no function call")
                selected_tool = str(calls[0].get("name") or "") if len(calls) == 1 else "multiple_tool_calls"
                self._append_complete_trace(
                    {
                        "event": "planner_response",
                        "timestamp": self._last_response_timing.get("request_end"),
                        "planner_turn_index": self._planner_turns_used,
                        "planner_round": round_index + 1,
                        "request_start": self._last_response_timing.get("request_start"),
                        "first_event_time": self._last_response_timing.get("first_event_time"),
                        "request_end": self._last_response_timing.get("request_end"),
                        "latency_s": self._last_response_timing.get("latency_s"),
                        "success": self._last_response_timing.get("success"),
                        "error": self._last_response_timing.get("error"),
                        "selected_tool": selected_tool,
                        "tool_call_count": len(calls),
                        "usage": self._response_usage_summary(response),
                    }
                )

                output_items = response.get("output")
                if isinstance(output_items, list):
                    input_items.extend(item for item in output_items if isinstance(item, dict))
                self._append_missing_response_calls(input_items, calls)
                if len(calls) != 1:
                    rejection = {
                        "ok": False,
                        "error": "Exactly one semantic tool call is allowed per planner round.",
                        "instruction": "Choose one observation tool or one terminal primitive, not both.",
                    }
                    semantic_step = self._next_semantic_step()
                    self._record_event(
                        "error",
                        "multiple_tool_calls",
                        status="error",
                        round_index=round_index + 1,
                        detail=rejection["error"],
                        result=rejection,
                        semantic_step=semantic_step,
                    )
                    input_items.extend(
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": json.dumps(rejection, ensure_ascii=False),
                        }
                        for call in calls
                    )
                    stalled_tool_rounds = self._advance_tool_round_progress(
                        round_progress_signatures,
                        stalled_tool_rounds,
                        name="multiple_tool_calls",
                        arguments=calls,
                        result=rejection,
                    )
                    continue

                call = calls[0]
                name = call["name"]
                semantic_step = self._next_semantic_step()
                if name not in TERMINAL_ACTIONS and name != "execute_program":
                    call_event_sequence = self._record_event(
                        "tool_call",
                        name,
                        status="running",
                        round_index=round_index + 1,
                        arguments=call["arguments"],
                        semantic_step=semantic_step,
                    )
                    tool_start_wall = time.time()
                    tool_start = time.perf_counter()
                    try:
                        self._raise_if_cancelled(cancel_event)
                        self._validate_tool_call(name, call["arguments"])
                        result = self._execute_local_tool(
                            name,
                            call["arguments"],
                            planner_input,
                        )
                    except Exception as exc:
                        result = {
                            "ok": False,
                            "error": str(exc),
                            "instruction": "Use the error as evidence and choose one corrected next step.",
                        }
                        self._update_event(
                            call_event_sequence,
                            status="error",
                            result=result,
                        )
                    self._raise_if_cancelled(cancel_event)
                    attached_images = result.pop("_attached_images", [])
                    result_status = "error" if result.get("error") else "ok"
                    self._update_event(
                        call_event_sequence,
                        status=result_status,
                        result=result,
                    )
                    self._append_complete_trace(
                        {
                            "event": "planner_tool",
                            "timestamp": time.time(),
                            "planner_turn_index": self._planner_turns_used,
                            "planner_round": round_index + 1,
                            "semantic_step": semantic_step,
                            "tool_name": name,
                            "arguments": call["arguments"],
                            "start": tool_start_wall,
                            "end": time.time(),
                            "latency_s": round(time.perf_counter() - tool_start, 6),
                            "success": result_status == "ok",
                            "result_summary": self._trace_result_summary(result),
                        }
                    )
                    stalled_tool_rounds = self._advance_tool_round_progress(
                        round_progress_signatures,
                        stalled_tool_rounds,
                        name=name,
                        arguments=call["arguments"],
                        result=result,
                    )
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": json.dumps(result, ensure_ascii=False),
                        }
                    )
                    if isinstance(attached_images, list) and attached_images:
                        attachment_content: list[dict[str, Any]] = []
                        for attachment in attached_images:
                            if not isinstance(attachment, dict):
                                continue
                            image_url = str(attachment.get("image_url") or "")
                            if not image_url:
                                continue
                            attachment_content.extend(
                                [
                                    {
                                        "type": "input_text",
                                        "text": str(attachment.get("label") or "Tool image attachment."),
                                    },
                                    {
                                        "type": "input_image",
                                        "image_url": image_url,
                                        "detail": "high",
                                    },
                                ]
                            )
                    else:
                        attachment_content = []
                    if attachment_content:
                        input_items.append(
                            {
                                "role": "user",
                                "content": attachment_content,
                            }
                        )
                    continue

                try:
                    self._raise_if_cancelled(cancel_event)
                    tool_start_wall = time.time()
                    tool_start = time.perf_counter()
                    self._validate_tool_call(name, call["arguments"])
                    decision = self._terminal_output(
                        call,
                        planner_input,
                        round_index=round_index,
                        semantic_step=semantic_step,
                        cancel_event=cancel_event,
                    )
                except (TypeError, ValueError) as exc:
                    rejection = {
                        "ok": False,
                        "error": str(exc),
                        "instruction": "Correct the tool arguments and choose one valid primitive.",
                    }
                    self._trace.append({"rejected_terminal_command": rejection})
                    self._record_event(
                        "tool_call",
                        name,
                        status="error",
                        round_index=round_index + 1,
                        arguments=call["arguments"],
                        result=rejection,
                        semantic_step=semantic_step,
                    )
                    self._append_complete_trace(
                        {
                            "event": "planner_tool",
                            "timestamp": time.time(),
                            "planner_turn_index": self._planner_turns_used,
                            "planner_round": round_index + 1,
                            "semantic_step": semantic_step,
                            "tool_name": name,
                            "arguments": call["arguments"],
                            "start": tool_start_wall,
                            "end": time.time(),
                            "latency_s": round(time.perf_counter() - tool_start, 6),
                            "success": False,
                            "result_summary": self._trace_result_summary(rejection),
                        }
                    )
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": json.dumps(rejection, ensure_ascii=False),
                        }
                    )
                    stalled_tool_rounds = self._advance_tool_round_progress(
                        round_progress_signatures,
                        stalled_tool_rounds,
                        name=name,
                        arguments=call["arguments"],
                        result=rejection,
                    )
                    continue
                self._raise_if_cancelled(cancel_event)
                self._update_event(
                    planner_event_sequence,
                    status="ok",
                    detail=f"已选择 {decision.action}",
                )
                self._trace.append({"action": decision.action, **decision.arguments})
                decision.debug["semantic_step"] = semantic_step
                decision_event_sequence = self._record_event(
                    "decision",
                    decision.action,
                    status="ok" if decision.requests_finish else "running",
                    round_index=round_index + 1,
                    arguments=decision.arguments,
                    semantic_step=semantic_step,
                )
                result_summary: dict[str, Any] = {
                    "action": decision.action,
                    "requests_finish": bool(decision.requests_finish),
                }
                if decision.action == "vla_act":
                    result_summary["arguments"] = self._json_safe(decision.arguments)
                    if "planner_requested_prompt" in decision.debug:
                        result_summary["planner_requested_prompt"] = decision.debug.get(
                            "planner_requested_prompt"
                        )
                    if "effective_vla_prompt" in decision.debug:
                        result_summary["effective_prompt"] = decision.debug.get("effective_vla_prompt")
                    if "vla_prompt_policy" in decision.debug:
                        result_summary["vla_prompt_policy"] = decision.debug.get("vla_prompt_policy")
                self._append_complete_trace(
                    {
                        "event": "planner_tool",
                        "timestamp": time.time(),
                        "planner_turn_index": self._planner_turns_used,
                        "planner_round": round_index + 1,
                        "semantic_step": semantic_step,
                        "tool_name": name,
                        "arguments": call["arguments"],
                        "start": tool_start_wall,
                        "end": time.time(),
                        "latency_s": round(time.perf_counter() - tool_start, 6),
                        "success": True,
                        "result_summary": result_summary,
                    }
                )
                if not decision.requests_finish:
                    self._active_action_event_sequence = decision_event_sequence
                    self._active_action_semantic_step = semantic_step
                    self._active_action_name = decision.action
                decision.debug["completion_mode"] = self.config.completion_mode
                decision.debug["planner_turns_used"] = self._planner_turns_used
                decision.debug["planner_turn_limit"] = int(self.config.max_planner_turns)
                if decision.is_vla and self._active_vla is not None:
                    self._active_vla["_event_sequence"] = decision_event_sequence
                    self._active_vla["_semantic_step"] = semantic_step
                    self._update_event(
                        decision_event_sequence,
                        status="running",
                        progress={
                            "current": 0,
                            "total": int(self._active_vla["max_chunks"]),
                            "unit": "chunk",
                        },
                    )
                if decision.requests_finish and planner_input.task_success:
                    self._raise_if_cancelled(cancel_event)
                    self._write_task_memory(summary=decision.summary)
                self._conversation_items = self._prune_history_images(input_items)
                self._initial_context_added = True
                if not decision.requests_finish:
                    self._pending_terminal_call = {
                        "call_id": str(call["call_id"]),
                        "name": decision.action,
                        "arguments": self._json_safe(decision.arguments),
                    }
                    self._completed_vla_result = None
                self._raise_if_cancelled(cancel_event)
                return self._with_events(decision)
            raise AssertionError("unreachable unbounded planner loop")
        except PlannerStallDetected as exc:
            return self._planner_stall_output(planner_event_sequence, exc.stalled_rounds)
        except ResponsesCancelledError:
            self._clear_live_output()
            raise
        except Exception as exc:
            self._update_event(
                planner_event_sequence,
                status="error",
                detail=str(exc),
            )
            self._record_event(
                "error",
                type(exc).__name__,
                status="error",
                detail=str(exc),
                semantic_step=self._next_semantic_step(),
            )
            if self.config.strict:
                raise
            return self._with_events(
                ManipulationHighPolicyOutput.disabled(f"codex_harness_error:{type(exc).__name__}:{exc}")
            )

    def _planner_turn_limit_output(self, planner_event_sequence: int) -> ManipulationHighPolicyOutput:
        limit = int(self.config.max_planner_turns)
        detail = f"planner_turn_limit reached: {self._planner_turns_used}/{limit}"
        self._update_event(
            planner_event_sequence,
            status="ok",
            detail=detail,
        )
        semantic_step = self._next_semantic_step()
        self._record_event(
            "decision",
            "finish",
            status="error",
            detail=detail,
            arguments={"status": "failure", "reason": "planner_turn_limit"},
            semantic_step=semantic_step,
        )
        return self._with_events(
            ManipulationHighPolicyOutput(
                enabled=True,
                action="finish",
                arguments={"status": "failure", "reason": "planner_turn_limit"},
                confidence=0.0,
                summary=detail,
                debug={
                    "provider": self.name,
                    "reason": "planner_turn_limit",
                    "planner_turns_used": self._planner_turns_used,
                    "planner_turn_limit": limit,
                    "semantic_step": semantic_step,
                },
            )
        )

    def _planner_stall_output(
        self,
        planner_event_sequence: int,
        stalled_rounds: int,
    ) -> ManipulationHighPolicyOutput:
        detail = (
            "planner_stall detected after "
            f"{stalled_rounds} repeated tool rounds without semantic progress"
        )
        self._update_event(
            planner_event_sequence,
            status="ok",
            detail=detail,
        )
        semantic_step = self._next_semantic_step()
        self._record_event(
            "decision",
            "finish",
            status="error",
            detail=detail,
            arguments={"status": "failure", "reason": "planner_stall"},
            semantic_step=semantic_step,
        )
        return self._with_events(
            ManipulationHighPolicyOutput(
                enabled=True,
                action="finish",
                arguments={"status": "failure", "reason": "planner_stall"},
                confidence=0.0,
                summary=detail,
                debug={
                    "provider": self.name,
                    "reason": "planner_stall",
                    "planner_turns_used": self._planner_turns_used,
                    "planner_turn_limit": int(self.config.max_planner_turns),
                    "stalled_tool_rounds": int(stalled_rounds),
                    "max_stalled_tool_rounds": int(self.config.max_stalled_tool_rounds),
                    "semantic_step": semantic_step,
                },
            )
        )


__all__ = ["CodexHarnessHighPolicy"]
