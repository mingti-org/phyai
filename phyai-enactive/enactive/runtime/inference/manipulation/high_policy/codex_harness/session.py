"""Responses session, retry, live-output, and event lifecycle."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np

from enactive.core.common.profiling import profiled
from enactive.runtime.inference.common.openai_responses import (
    ResponsesCancelledError,
    ResponsesTransientError,
    extract_function_calls,
    post_responses_tools,
    resolve_endpoint_model_key,
    retry_responses,
)

from ..contract import ManipulationHighPolicyInput, ManipulationHighPolicyOutput
from ._constants import (
    LIVE_BOUNDARY_RE,
    LIVE_OUTPUT_LIMIT,
    LIVE_RAW_LIMIT,
    MAX_HISTORY_IMAGE_BYTES,
    MIN_RECENT_HISTORY_IMAGES,
    OMITTED_HISTORY_IMAGE_TEXT,
    OPERATOR_EVENT_LIMIT,
    OPERATOR_EVENT_VALUE_LIMIT,
    PROTOCOL_LEAD_RE,
    PROTOCOL_META_RE,
)


_STALL_VOLATILE_RESULT_FIELDS = {
    "overlay_path",
    "segment_path",
}
STALL_SIGNATURE_VERSION = "semantic-v1"
logger = logging.getLogger(__name__)


class PlannerStallDetected(RuntimeError):
    def __init__(self, stalled_rounds: int) -> None:
        self.stalled_rounds = int(stalled_rounds)
        super().__init__(
            f"Codex Harness repeated existing tool evidence for {self.stalled_rounds} rounds "
            "without planner progress"
        )


class CodexHarnessSessionMixin:
    """Own one local Responses conversation and bounded operator progress."""

    def _complete_trace_path(self) -> Path:
        return self._episode_artifact_dir() / "complete_high_policy_trace.jsonl"

    def _append_complete_trace(self, record: dict[str, Any]) -> None:
        path = self._complete_trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        safe = self._json_safe(record)
        line = json.dumps(safe, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _complete_pending_terminal_call(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> bool:
        """Attach the receipt or recognize its existing tool output on a canonical retry."""
        request_id = str(planner_input.metadata.get("request_id") or "")
        pending = self._pending_terminal_call
        if pending is None:
            return bool(request_id and request_id == self._terminal_receipt_request_id)
        result = self._completed_vla_result
        if result is None:
            result = dict(planner_input.last_primitive_result or {})
        if not result:
            result = {
                "ok": False,
                "error": "client omitted the result of the preceding primitive",
            }
        self._conversation_items.append(
            {
                "type": "function_call_output",
                "call_id": pending["call_id"],
                "output": json.dumps(self._json_safe(result), ensure_ascii=False),
            }
        )
        self._conversation_items = self._prune_history_images(self._conversation_items)
        self._terminal_receipt_request_id = request_id
        self._pending_terminal_call = None
        self._completed_vla_result = None
        return True

    def finalize_episode(
        self, *, termination_kind: str, last_primitive_result: dict[str, Any] | None = None,
        task_success: bool | None = None,
    ) -> None:
        """Consume the final receipt once and persist the independent score before optional learning."""
        if self._episode_finalized or self._last_planner_input is None:
            return
        if self._episode_end_record is None:
            final_input = self._planner_visible_input(replace(
                self._last_planner_input, last_primitive_result=dict(last_primitive_result or {}),
                task_success=task_success is True,
            ))
            if final_input.last_primitive_result:
                self._record_previous_result(final_input.last_primitive_result)
                self._complete_pending_terminal_call(final_input)
            self._episode_end_record = {
                "event": "episode_end", "timestamp": time.time(),
                "termination_kind": termination_kind,
                "environment_success": task_success,
            }
        self._append_complete_trace(self._episode_end_record)
        self._episode_score = self._episode_end_record["environment_success"]
        self._episode_success_confirmed = self._episode_score is True
        self._episode_finalized = True
        try:
            self._write_task_memory(summary="Independently scored episode success.")
        except OSError as exc:
            logger.warning("Episode %s: could not write learned task memory: %s", self._episode_id, exc)
        try:
            for note in self._notes:
                self._append_global_note(note)
        except OSError as exc:
            logger.warning("Episode %s: could not write learned global memory: %s", self._episode_id, exc)

    @staticmethod
    def _append_missing_response_calls(
        input_items: list[dict[str, Any]],
        calls: list[dict[str, Any]],
    ) -> None:
        existing_call_ids = {
            str(item.get("call_id") or "") for item in input_items if item.get("type") == "function_call"
        }
        for call in calls:
            call_id = str(call.get("call_id") or "")
            if call_id in existing_call_ids:
                continue
            input_items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": str(call.get("name") or ""),
                    "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                }
            )
            existing_call_ids.add(call_id)

    @classmethod
    def _prune_history_images(
        cls,
        input_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        pruned = copy.deepcopy(input_items)
        located: list[tuple[int, int, int]] = []
        for item_index, item in enumerate(pruned):
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for content_index, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "input_image":
                    continue
                located.append(
                    (
                        item_index,
                        content_index,
                        cls._image_data_url_size(str(part.get("image_url") or "")),
                    )
                )
        keep: set[tuple[int, int]] = set()
        total = 0
        for rank, (item_index, content_index, size) in enumerate(reversed(located)):
            if rank < MIN_RECENT_HISTORY_IMAGES or total + size <= MAX_HISTORY_IMAGE_BYTES:
                keep.add((item_index, content_index))
                total += size
        for item_index, content_index, _ in located:
            if (item_index, content_index) not in keep:
                pruned[item_index]["content"][content_index] = {
                    "type": "input_text",
                    "text": OMITTED_HISTORY_IMAGE_TEXT,
                }
        return pruned

    @staticmethod
    def _image_data_url_size(image_url: str) -> int:
        if "," not in image_url:
            return len(image_url.encode("utf-8"))
        encoded = image_url.partition(",")[2]
        padding = len(encoded) - len(encoded.rstrip("="))
        return max(0, (len(encoded) * 3) // 4 - padding)

    def _advance_tool_round_progress(
        self,
        seen_signatures: list[str],
        stalled_rounds: int,
        *,
        name: str,
        arguments: Any,
        result: Any,
    ) -> int:
        payload = {
            "name": str(name),
            "arguments": self._json_safe(arguments),
            "result": self._stall_semantic_result(result),
        }
        signature = hashlib.sha256(
            json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if signature not in seen_signatures:
            seen_signatures.append(signature)
            del seen_signatures[:-64]
            return 0
        stalled_rounds += 1
        if stalled_rounds >= int(self.config.max_stalled_tool_rounds):
            raise PlannerStallDetected(stalled_rounds)
        return stalled_rounds

    @classmethod
    def _stall_semantic_result(cls, value: Any) -> Any:
        safe = cls._json_safe(value)
        if isinstance(safe, dict):
            return {
                key: cls._stall_semantic_result(item)
                for key, item in safe.items()
                if str(key).lower() not in _STALL_VOLATILE_RESULT_FIELDS
            }
        if isinstance(safe, list):
            return [cls._stall_semantic_result(item) for item in safe]
        return safe

    @profiled("planner.response")
    def _response(
        self,
        instructions: str,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        planner_round: int,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        self._raise_if_cancelled(cancel_event)
        if self._replay:
            if self._replay_index >= len(self._replay):
                raise RuntimeError("Codex Harness replay responses exhausted")
            request_start_wall = time.time()
            request_start = time.perf_counter()
            response = self._replay[self._replay_index]
            self._replay_index += 1
            self._raise_if_cancelled(cancel_event)
            self._last_response_timing = {
                "request_start": request_start_wall,
                "first_event_time": None,
                "request_end": time.time(),
                "latency_s": round(time.perf_counter() - request_start, 6),
                "success": True,
                "error": None,
                "replay": True,
            }
            return response
        endpoint, model, api_key = resolve_endpoint_model_key(self.config.model, self.client_config)
        retries = max(0, int(self.config.response_retries))
        active_retry_event: int | None = None
        active_retry_number = 0

        def request(attempt: int) -> dict[str, Any]:
            self._start_live_output(planner_round)
            request_start_wall = time.time()
            request_start = time.perf_counter()
            first_event_time: float | None = None

            def _trace_stream_event(event: dict[str, Any]) -> None:
                nonlocal first_event_time
                if first_event_time is None:
                    first_event_time = time.time()
                self._consume_live_stream_event(event)

            try:
                response = post_responses_tools(
                    endpoint=endpoint,
                    model=model,
                    api_key=api_key,
                    instructions=instructions,
                    input_items=input_items,
                    tools=tools,
                    max_output_tokens=self.config.max_output_tokens,
                    reasoning_effort=self.config.reasoning_effort,
                    timeout_s=float(self.config.progress_timeout_s),
                    tool_choice="required",
                    parallel_tool_calls=False,
                    reasoning_summary=self.config.reasoning_summary or None,
                    stream=True,
                    stream_event_callback=_trace_stream_event,
                    cancel_event=cancel_event,
                )
                if not extract_function_calls(response):
                    raise ResponsesTransientError("Responses completed without the required function call")
            except ResponsesTransientError as exc:
                self._last_response_timing = {
                    "request_start": request_start_wall,
                    "first_event_time": first_event_time,
                    "request_end": time.time(),
                    "latency_s": round(time.perf_counter() - request_start, 6),
                    "success": False,
                    "error": str(exc),
                    "replay": False,
                    "attempt": attempt + 1,
                }
                self._clear_live_output()
                if active_retry_event is not None:
                    self._update_event(
                        active_retry_event,
                        status="error",
                        detail=(f"Codex 第 {active_retry_number}/{retries} 次重试仍中断: {str(exc)[:500]}"),
                    )
                raise
            if active_retry_event is not None:
                self._update_event(
                    active_retry_event,
                    status="ok",
                    detail=f"Codex 第 {active_retry_number}/{retries} 次重试成功",
                )
            self._last_response_timing = {
                "request_start": request_start_wall,
                "first_event_time": first_event_time,
                "request_end": time.time(),
                "latency_s": round(time.perf_counter() - request_start, 6),
                "success": True,
                "error": None,
                "replay": False,
                "attempt": attempt + 1,
            }
            return response

        def on_retry(exc: ResponsesTransientError, attempt: int, delay: float) -> None:
            nonlocal active_retry_event, active_retry_number
            active_retry_number = attempt + 1
            active_retry_event = self._record_event(
                "planner_retry",
                "codex_responses",
                status="running",
                detail=(
                    f"Codex 响应流中断，{delay:g}s 后重试 {active_retry_number}/{retries}: {str(exc)[:500]}"
                ),
            )

        return retry_responses(
            request,
            max_retries=retries,
            base_delay_s=float(self.config.response_retry_base_delay_s),
            max_delay_s=float(self.config.response_retry_max_delay_s),
            cancel_event=cancel_event,
            on_retry=on_retry,
        )

    @staticmethod
    def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ResponsesCancelledError("Responses request was cancelled")

    def _start_live_output(self, planner_round: int) -> None:
        with self._event_lock:
            self._live_output_active = True
            self._live_output = ""
            self._live_output_round = int(planner_round)
            self._live_summary_raw = ""
            self._live_output_raw = ""
            self._live_visible_summary = ""
            self._stream_semantic_progress_at = time.monotonic()
            self._stream_function_call_started = False
            self._stream_summary_stall_started_at = None
            self._stream_summary_progress_signature = ()
            self._stream_output_progress_signature = ()

    def _clear_live_output(self) -> None:
        with self._event_lock:
            self._live_output_active = False
            self._live_output = ""
            self._live_output_round = None
            self._live_summary_raw = ""
            self._live_output_raw = ""
            self._live_visible_summary = ""
            self._stream_semantic_progress_at = 0.0
            self._stream_function_call_started = False
            self._stream_summary_stall_started_at = None
            self._stream_summary_progress_signature = ()
            self._stream_output_progress_signature = ()

    def _consume_live_stream_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("type") or "")
        if event_type == "response.output_text.delta":
            self._append_live_text("output", event.get("delta"))
            return
        if event_type == "response.reasoning_summary_text.delta":
            self._append_live_text("summary", event.get("delta"))
            return
        if event_type == "response.function_call_arguments.delta":
            self._mark_function_call_started()
            return
        if event_type != "response.output_item.added":
            if event_type == "response.completed":
                response = event.get("response")
                if isinstance(response, dict) and extract_function_calls(response):
                    self._mark_function_call_started()
                    return
            self._check_stream_stall()
            return
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") == "function_call":
            self._mark_function_call_started()
            return
        self._check_stream_stall()

    def _append_live_text(self, kind: str, value: Any) -> None:
        text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
        text = "".join(character for character in text if character in "\n\t" or ord(character) >= 32)
        if not text:
            return
        now = time.monotonic()
        transient_error = ""
        with self._event_lock:
            if not self._live_output_active:
                return
            progress_changed = False
            if kind == "summary":
                self._live_summary_raw = (self._live_summary_raw + text)[-LIVE_RAW_LIMIT:]
                raw_segments = self._live_segments(self._live_summary_raw)
                candidates = self._meaningful_live_segments(self._live_summary_raw)
                progress_signature = tuple(self._normalized_live_segment(segment) for segment in candidates[-3:])
                if progress_signature != self._stream_summary_progress_signature:
                    self._stream_summary_progress_signature = progress_signature
                    progress_changed = True
            else:
                self._live_output_raw = (self._live_output_raw + text)[-LIVE_RAW_LIMIT:]
                raw_segments = self._live_segments(self._live_output_raw)
                candidates = self._meaningful_live_segments(self._live_output_raw)
                progress_signature = tuple(self._normalized_live_segment(segment) for segment in candidates[-3:])
                if progress_signature != self._stream_output_progress_signature:
                    self._stream_output_progress_signature = progress_signature
                    progress_changed = True
            latest_is_protocol = bool(raw_segments and self._is_protocol_meta(raw_segments[-1]))
            if latest_is_protocol:
                if self._stream_summary_stall_started_at is None:
                    self._stream_summary_stall_started_at = now
            elif progress_changed:
                self._stream_semantic_progress_at = now
                self._stream_summary_stall_started_at = None
            if candidates:
                self._live_visible_summary = candidates[-1]
            self._live_output = (f"摘要：{self._live_visible_summary}" if self._live_visible_summary else "")[
                -LIVE_OUTPUT_LIMIT:
            ]
            transient_error = self._stream_stall_error_locked(now)
        if transient_error:
            raise ResponsesTransientError(transient_error)

    def _check_stream_stall(self) -> None:
        with self._event_lock:
            if not self._live_output_active:
                return
            transient_error = self._stream_stall_error_locked(time.monotonic())
        if transient_error:
            raise ResponsesTransientError(transient_error)

    def _stream_stall_error_locked(self, now: float) -> str:
        if self._stream_function_call_started:
            return ""
        if self._stream_summary_stall_started_at is not None:
            stalled_s = now - self._stream_summary_stall_started_at
            if stalled_s >= float(self.config.summary_stall_timeout_s):
                return (
                    f"Responses reasoning summary repeated protocol text for {stalled_s:.1f}s without a function call"
                )
        semantic_stall_s = now - self._stream_semantic_progress_at
        if semantic_stall_s >= float(self.config.progress_timeout_s):
            return f"Responses made no semantic progress toward a function call for {semantic_stall_s:.1f}s"
        return ""

    def _mark_function_call_started(self) -> None:
        with self._event_lock:
            if not self._live_output_active:
                return
            self._stream_function_call_started = True
            self._stream_summary_stall_started_at = None

    @classmethod
    def _meaningful_live_segments(cls, raw: str) -> list[str]:
        deduplicated: list[str] = []
        seen: set[str] = set()
        for segment in cls._live_segments(raw):
            normalized = cls._normalized_live_segment(segment)
            if not normalized or normalized in seen or cls._is_protocol_meta(segment):
                continue
            seen.add(normalized)
            deduplicated.append(segment)
        return deduplicated

    @staticmethod
    def _live_segments(raw: str) -> list[str]:
        segments: list[str] = []
        for value in LIVE_BOUNDARY_RE.split(raw):
            value = re.sub(r"[`*_#]+", "", value)
            value = re.sub(r"\s+", " ", value).strip(" -:\t")
            if value:
                segments.append(value)
        return segments

    @staticmethod
    def _normalized_live_segment(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip().casefold()

    @staticmethod
    def _is_protocol_meta(value: str) -> bool:
        return bool(PROTOCOL_META_RE.search(value) or PROTOCOL_LEAD_RE.search(value))

    @staticmethod
    def _load_replay(path: str) -> list[dict[str, Any]]:
        value = str(path or "").strip()
        if not value:
            return []
        raw = json.loads(Path(value).expanduser().read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("responses"), list):
            raw = raw["responses"]
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
            raise ValueError("Codex Harness replay must be a response object or list of objects")
        return list(raw)

    def _record_event(
        self,
        kind: str,
        name: str,
        *,
        status: str = "",
        round_index: int | None = None,
        detail: str = "",
        arguments: Any = None,
        result: Any = None,
        progress: Any = None,
        semantic_step: int | None = None,
    ) -> int:
        with self._event_lock:
            self._event_sequence += 1
            event: dict[str, Any] = {
                "sequence": self._event_sequence,
                "kind": str(kind),
                "name": str(name),
            }
            if status:
                event["status"] = str(status)
            if round_index is not None:
                event["round"] = int(round_index)
            if semantic_step is not None:
                event["semantic_step"] = int(semantic_step)
            if detail:
                event["detail"] = str(detail)[:OPERATOR_EVENT_VALUE_LIMIT]
            if arguments is not None:
                event["arguments"] = self._compact_event_value(arguments)
            if result is not None:
                event["result"] = self._compact_event_value(result)
            if progress is not None:
                event["progress"] = self._compact_event_value(progress)
            self._events.append(event)
            if len(self._events) > OPERATOR_EVENT_LIMIT:
                del self._events[:-OPERATOR_EVENT_LIMIT]
            self._append_complete_trace(
                {
                    "event": "operator_event",
                    "timestamp": time.time(),
                    **event,
                }
            )
            return self._event_sequence

    def _next_semantic_step(self) -> int:
        with self._event_lock:
            self._semantic_step_sequence += 1
            return self._semantic_step_sequence

    def _update_event(
        self,
        sequence: int,
        *,
        status: str | None = None,
        detail: str = "",
        result: Any = None,
        progress: Any = None,
    ) -> None:
        with self._event_lock:
            for event in reversed(self._events):
                if event.get("sequence") != sequence:
                    continue
                if status is not None:
                    event["status"] = str(status)
                if detail:
                    event["detail"] = str(detail)[:OPERATOR_EVENT_VALUE_LIMIT]
                if result is not None:
                    event["result"] = self._compact_event_value(result)
                if progress is not None:
                    event["progress"] = self._compact_event_value(progress)
                self._append_complete_trace(
                    {
                        "event": "operator_event_update",
                        "timestamp": time.time(),
                        **event,
                    }
                )
                return

    @classmethod
    def _response_usage_summary(cls, response: dict[str, Any]) -> dict[str, Any]:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return {
                "input_tokens": None,
                "cached_input_tokens": None,
                "output_tokens": None,
                "reasoning_tokens": None,
            }
        input_details = usage.get("input_tokens_details")
        output_details = usage.get("output_tokens_details")
        input_details = input_details if isinstance(input_details, dict) else {}
        output_details = output_details if isinstance(output_details, dict) else {}
        return {
            "input_tokens": usage.get("input_tokens"),
            "cached_input_tokens": input_details.get("cached_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": output_details.get("reasoning_tokens"),
        }

    @classmethod
    def _trace_result_summary(cls, result: Any) -> Any:
        safe = cls._json_safe(result)
        if not isinstance(safe, dict):
            return cls._compact_event_value(safe)
        summary: dict[str, Any] = {}
        for key in (
            "ok",
            "error",
            "found",
            "accepted",
            "reason",
            "step",
            "camera",
            "score",
            "world_xyz",
            "action",
            "primitive",
            "execution_status",
            "task_success",
            "steps_used",
            "max_steps",
            "bytes_written",
            "path",
            "count",
        ):
            if key in safe:
                summary[key] = safe[key]
        if not summary:
            summary["keys"] = sorted(str(key) for key in safe.keys())[:32]
        return cls._compact_event_value(summary)

    def _with_events(self, output: ManipulationHighPolicyOutput) -> ManipulationHighPolicyOutput:
        status = self.status()
        output.events = list(status["high_policy_events"])
        output.debug.setdefault("event_count", len(output.events))
        return output

    @classmethod
    def _compact_event_value(cls, value: Any) -> Any:
        safe = cls._json_safe(value)
        encoded = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) <= OPERATOR_EVENT_VALUE_LIMIT:
            return safe
        return encoded[: OPERATOR_EVENT_VALUE_LIMIT - 3] + "..."

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return CodexHarnessSessionMixin._json_safe(value.tolist())
        if isinstance(value, np.generic):
            return CodexHarnessSessionMixin._json_safe(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {str(key): CodexHarnessSessionMixin._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [CodexHarnessSessionMixin._json_safe(item) for item in value]
        return value
