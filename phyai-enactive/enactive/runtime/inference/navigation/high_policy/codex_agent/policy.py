from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

from enactive.runtime.inference.navigation.high_policy.config import CodexAgentConfig, CodexClientConfig
from enactive.runtime.inference.navigation.high_policy.contract import HighPolicy, HighPolicyInput, HighPolicyOutput
from enactive.runtime.inference.navigation.high_policy.codex_agent.evidence import (
    EvidenceNotebook,
    PersistentNotebookStore,
    SegmentEvidence,
    clean_text,
)
from enactive.runtime.inference.navigation.high_policy.codex_agent.prompt import (
    TASK_MODES,
    build_agent_tools,
    build_initial_input,
    build_recall_input,
)
from enactive.runtime.inference.common.openai_responses import (
    ResponsesCancelledError,
    extract_function_calls,
    post_responses_tools,
    resolve_endpoint_model_key,
    retry_responses,
)
from enactive.runtime.inference.navigation.history_profiles import (
    default_history_profile,
    history_profiles_for_prompt,
    resolve_history_profile,
)


def _confidence(value: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return float(default)


def _wrap_yaw(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def _safe_float_list(value: Any) -> list[float]:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    return [float(item) for item in arr.tolist()]


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _segment_outcome_payload(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    if not isinstance(value, dict):
        return {}
    metrics = value.get("metrics")
    if not isinstance(metrics, dict):
        metrics = value.get("metadata")
    return {
        "segment_id": _optional_int(value.get("segment_id")),
        "status": clean_text(value.get("status"), max_chars=128),
        "reason": clean_text(value.get("reason"), max_chars=256),
        "source": clean_text(value.get("source"), max_chars=128),
        "start_step": _optional_int(value.get("start_step")),
        "end_step": _optional_int(value.get("end_step")),
        "action_calls": _optional_int(value.get("action_calls")),
        "metrics": _json_safe(metrics) if isinstance(metrics, dict) else {},
        "event_id": clean_text(value.get("event_id"), max_chars=256),
    }


def _to_rgb_image(frame: np.ndarray) -> Image.Image:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected RGB frame with shape HxWx3, got {arr.shape}")
    return Image.fromarray(arr, mode="RGB")


class CodexAgentHighPolicy(HighPolicy):
    """Qwen-RobotNav-style Codex planner adapted to the trained Enactive contract."""

    name = "codex_agent"
    run_in_thread = True

    def __init__(self, config: CodexAgentConfig, *, client_config: CodexClientConfig) -> None:
        self.max_images = config.max_images
        self.timeout_s = config.timeout_s
        self.model = config.model
        self.reasoning_effort = config.reasoning_effort
        self.max_output_tokens = config.max_output_tokens
        self.max_tool_rounds = config.max_tool_rounds
        self.max_retries = config.max_retries
        self.retry_backoff_s = config.retry_backoff_s
        self.stop_min_confidence = config.stop_min_confidence
        self.response_path = config.response_path
        self.strict = config.strict
        self.failure_cooldown_calls = config.failure_cooldown_calls
        self.fallback_ttl_calls = config.fallback_ttl_calls
        self.client_config = client_config
        self.persistent_store = PersistentNotebookStore(config.persistent_notebook or None)
        self._replay_responses: list[dict[str, Any]] | None = None
        self._replay_index = 0
        self.reset()

    def reset(self) -> None:
        self.notebook = EvidenceNotebook()
        self._episode_id = ""
        self._scene_id = ""
        self._instruction = ""
        self._memory_key = ""
        self._active_segment: dict[str, Any] | None = None
        self._next_segment_id = 0
        self._last_plan_frame_index = -1
        self._keyframe_generation = uuid4().hex
        self._keyframes: dict[str, dict[str, Any]] = {}
        self._last_valid_output: HighPolicyOutput | None = None
        self._fallback_uses_remaining = 0
        self._cooldown_remaining = 0
        self._consecutive_failures = 0
        self._replay_index = 0

    def plan(self, planner_input: HighPolicyInput) -> HighPolicyOutput:
        cancel_event = planner_input.cancel_event
        self._check_cancellation(cancel_event)
        self._ensure_episode(planner_input)
        segment_outcome = _segment_outcome_payload(planner_input.segment_outcome)
        if self._terminates_active_segment(segment_outcome):
            # A completed segment must never be revived by API-failure fallback.
            self._last_valid_output = None
            self._fallback_uses_remaining = 0
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return self._failure_output("codex_agent_cooldown")

        episode_root = self._episode_root(planner_input)
        step_dir = episode_root / f"step_{int(planner_input.step_id or 0):05d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        visible_keyframes = self._materialize_visible_keyframes(planner_input, episode_root)
        segment_geometry = self._segment_geometry(planner_input)
        profiles = dict(planner_input.available_history_profiles or {})
        if not profiles:
            profiles = {
                "checkpoint_default": {
                    "sampling": dict(
                        planner_input.current_history_sampling
                        or {"mode": "frame_ebbinghaus", "k": 3.0}
                    ),
                    "description": "Checkpoint-local history sampling.",
                    "requires_dense_history": False,
                }
            }

        request_payload = self._request_payload(
            planner_input,
            segment_geometry=segment_geometry,
            visible_keyframes=visible_keyframes,
            profiles=profiles,
        )
        tools = build_agent_tools(list(profiles))
        (step_dir / "planner_request.json").write_text(
            json.dumps(_json_safe(request_payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (step_dir / "tool_schema.json").write_text(
            json.dumps(tools, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (step_dir / "visible_keyframes.json").write_text(
            json.dumps(_json_safe(visible_keyframes), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        try:
            terminal, assessment, response_debug = self._run_tool_loop(
                request_payload=request_payload,
                visible_keyframes=visible_keyframes,
                tools=tools,
                step_dir=step_dir,
                cancel_event=cancel_event,
            )
            output = self._build_output(
                planner_input,
                terminal=terminal,
                assessment=assessment,
                segment_geometry=segment_geometry,
                profiles=profiles,
                current_evidence_keyframe_ids=self._current_evidence_keyframe_ids(
                    planner_input,
                    visible_keyframes,
                ),
                response_debug=response_debug,
                step_dir=step_dir,
            )
        except ResponsesCancelledError:
            raise
        except Exception as exc:
            (step_dir / "codex_agent_error.txt").write_text(str(exc), encoding="utf-8")
            if self.strict:
                raise
            self._consecutive_failures += 1
            self._cooldown_remaining = self.failure_cooldown_calls
            return self._failure_output(f"codex_agent_failed: {exc}")

        self._consecutive_failures = 0
        self._cooldown_remaining = 0
        if output.enabled and not output.request_stop:
            self._last_valid_output = deepcopy(output)
            self._fallback_uses_remaining = self.fallback_ttl_calls
        return output

    @staticmethod
    def _check_cancellation(cancel_event: Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ResponsesCancelledError("Codex navigation plan was cancelled")

    def _ensure_episode(self, planner_input: HighPolicyInput) -> None:
        episode_id = str(planner_input.episode_id or "episode")
        instruction = str(planner_input.instruction or "")
        if self._episode_id and (
            episode_id != self._episode_id or instruction != self._instruction
        ):
            self.reset()
        if self._episode_id:
            return
        self._episode_id = episode_id
        self._scene_id = str(planner_input.scene_id or "")
        self._instruction = instruction
        digest = hashlib.sha1(instruction.encode("utf-8")).hexdigest()[:12]
        self._memory_key = f"{self._scene_id or 'scene'}:{digest}"
        self.notebook.load_durable(self.persistent_store.get(self._memory_key))

    def _episode_root(self, planner_input: HighPolicyInput) -> Path:
        base = Path(str(planner_input.rollout_metrics.get("debug_dir") or "."))
        episode = str(planner_input.episode_id or "episode").replace("/", "_")
        return base / "high_policy" / self.name / episode

    def _materialize_visible_keyframes(
        self,
        planner_input: HighPolicyInput,
        episode_root: Path,
    ) -> list[dict[str, Any]]:
        keyframe_dir = episode_root / "keyframes" / self._keyframe_generation
        keyframe_dir.mkdir(parents=True, exist_ok=True)
        frames = [np.asarray(frame) for frame in planner_input.recent_rgbs]
        frame_indices = list(planner_input.recent_frame_indices)
        if len(frame_indices) != len(frames):
            frame_indices = list(range(len(frames)))
        frame_by_index = {int(index): frame for index, frame in zip(frame_indices, frames)}
        selected = [int(index) for index in planner_input.selected_history_indices]
        if not selected:
            selected = frame_indices[-self.max_images :]

        side_views = {
            str(name): np.asarray(frame)
            for name, frame in planner_input.current_view_rgbs.items()
            if str(name) != "front"
        }
        front_budget = max(1, self.max_images - len(side_views))
        selected_unique = list(dict.fromkeys(selected))
        if len(selected_unique) > front_budget:
            selected_unique = selected_unique[-front_budget:]

        visible: list[dict[str, Any]] = []
        for frame_index in selected_unique:
            frame = frame_by_index.get(frame_index)
            if frame is None:
                continue
            frame_id = f"front_{frame_index:06d}"
            path = keyframe_dir / f"{frame_id}.png"
            if not path.exists():
                _to_rgb_image(frame).save(path)
            item = {
                "id": frame_id,
                "path": str(path),
                "label": f"front history frame {frame_index}",
                "frame_index": frame_index,
                "view": "front",
            }
            self._keyframes[frame_id] = item
            visible.append(item)

        step_id = int(planner_input.step_id or 0)
        for view_name, frame in side_views.items():
            if len(visible) >= self.max_images:
                break
            frame_id = f"step_{step_id:05d}_{view_name}"
            path = keyframe_dir / f"{frame_id}.png"
            _to_rgb_image(frame).save(path)
            item = {
                "id": frame_id,
                "path": str(path),
                "label": f"current {view_name} view at step {step_id}",
                "frame_index": frame_indices[-1] if frame_indices else None,
                "view": view_name,
            }
            self._keyframes[frame_id] = item
            visible.append(item)
        return visible

    @staticmethod
    def _current_evidence_keyframe_ids(
        planner_input: HighPolicyInput,
        visible_keyframes: list[dict[str, Any]],
    ) -> set[str]:
        """Verify the latest retained front frame against the current observation."""
        frame_indices = planner_input.recent_frame_indices
        current_frame_index = None
        if frame_indices and len(frame_indices) == len(planner_input.recent_rgbs):
            latest_offset = max(range(len(frame_indices)), key=frame_indices.__getitem__)
            if np.array_equal(planner_input.recent_rgbs[latest_offset], planner_input.rgb):
                current_frame_index = int(frame_indices[latest_offset])
        return {
            str(item["id"])
            for item in visible_keyframes
            if str(item.get("view") or "front") != "front"
            or (
                current_frame_index is not None
                and item.get("frame_index") is not None
                and int(item["frame_index"]) == current_frame_index
            )
        }

    def _segment_geometry(self, planner_input: HighPolicyInput) -> dict[str, Any]:
        states = [np.asarray(state, dtype=np.float32).reshape(-1)[:4] for state in planner_input.recent_states_xyzyaw]
        indices = list(planner_input.recent_frame_indices)
        if len(indices) != len(states):
            indices = list(range(len(states)))
        pairs = sorted(zip(indices, states), key=lambda item: int(item[0]))
        if self._active_segment is not None:
            start_index = int(self._active_segment.get("start_frame_index", self._last_plan_frame_index))
            segment_pairs = [pair for pair in pairs if int(pair[0]) >= start_index]
        else:
            segment_pairs = pairs
        if not segment_pairs and pairs:
            segment_pairs = [pairs[-1]]
        if not segment_pairs:
            current = np.asarray(planner_input.state_xyzyaw, dtype=np.float32).reshape(-1)[:4]
            segment_pairs = [(int(planner_input.step_id or 0), current)]

        segment_states = np.stack([state for _, state in segment_pairs], axis=0)
        path_length = 0.0
        if len(segment_states) > 1:
            path_length = float(np.linalg.norm(np.diff(segment_states[:, :2], axis=0), axis=1).sum())
        net_displacement = float(np.linalg.norm(segment_states[-1, :2] - segment_states[0, :2]))
        yaw_delta = _wrap_yaw(float(segment_states[-1, 3] - segment_states[0, 3]))
        end_frame_index = int(segment_pairs[-1][0])
        self._last_plan_frame_index = end_frame_index
        return {
            "start_frame_index": int(segment_pairs[0][0]),
            "end_frame_index": end_frame_index,
            "num_observed_frames": len(segment_pairs),
            "start_state_xyzyaw": _safe_float_list(segment_states[0]),
            "end_state_xyzyaw": _safe_float_list(segment_states[-1]),
            "path_length_xy_m": path_length,
            "net_displacement_xy_m": net_displacement,
            "yaw_delta_deg": yaw_delta,
        }

    def _request_payload(
        self,
        planner_input: HighPolicyInput,
        *,
        segment_geometry: dict[str, Any],
        visible_keyframes: list[dict[str, Any]],
        profiles: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        metrics = planner_input.rollout_metrics
        front_history_frames = int(metrics.get("understander_memory_size") or 0)
        if front_history_frames <= 0:
            front_history_frames = len(planner_input.selected_history_indices)
        if front_history_frames <= 0:
            front_history_frames = min(len(planner_input.recent_rgbs), self.max_images)
        visible_metrics = {
            key: metrics.get(key)
            for key in (
                "move_dist",
                "stagnation_count",
                "pose_stagnation_count",
                "collision",
                "client_history_samples",
                "appended_history_frames",
                "history_buffer_frames",
            )
            if metrics.get(key) is not None
        }
        return {
            "episode_id": planner_input.episode_id,
            "scene_id": planner_input.scene_id,
            "step_id": planner_input.step_id,
            "original_task": planner_input.instruction,
            "current_state_xyzyaw": _safe_float_list(planner_input.state_xyzyaw),
            "previous_active_segment": deepcopy(self._active_segment),
            "segment_outcome": _json_safe(_segment_outcome_payload(planner_input.segment_outcome)),
            "completed_segment_geometry": segment_geometry,
            "last_executed_actions": [int(action) for action in planner_input.last_executed_actions],
            "observable_rollout_metrics": _json_safe(visible_metrics),
            "model_contract": {
                "front_history_frames": int(front_history_frames),
                "current_views": sorted(planner_input.current_view_rgbs),
                "history_is_dense": bool(planner_input.history_is_dense),
                "current_history_sampling": _json_safe(planner_input.current_history_sampling),
                "available_history_profiles": history_profiles_for_prompt(profiles),
                "visual_memory": _json_safe(metrics.get("visual_memory") or {}),
                "trajectory_representation": str(
                    metrics.get("trajectory_representation") or "step_delta"
                ),
                "action_horizon": int(metrics.get("action_horizon") or 0),
                "fixed_constraints": [
                    "checkpoint-defined visual memory",
                    "checkpoint-defined front temporal history count",
                    "current side/rear views are not historical",
                    "checkpoint-defined action trajectory",
                ],
            },
            "evidence_notebook": self.notebook.prompt_view(),
            "visible_keyframes": [
                {key: item.get(key) for key in ("id", "label", "frame_index", "view")}
                for item in visible_keyframes
            ],
            "recallable_keyframes": [
                {"id": item["id"], "label": item.get("label", "")}
                for item in list(self._keyframes.values())[-64:]
            ],
        }

    def _terminates_active_segment(self, segment_outcome: dict[str, Any]) -> bool:
        if self._active_segment is None or not segment_outcome:
            return False
        reported_id = segment_outcome.get("segment_id")
        active_id = _optional_int(self._active_segment.get("segment_id"))
        if reported_id is not None and reported_id != active_id:
            return False
        status = str(segment_outcome.get("status") or "").strip().lower()
        return bool(segment_outcome.get("reason")) or status not in {"", "active", "running", "pending"}

    def _run_tool_loop(
        self,
        *,
        request_payload: dict[str, Any],
        visible_keyframes: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        step_dir: Path,
        cancel_event: Event | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        input_items = build_initial_input(request_payload, visible_keyframes)
        previous_response_id: str | None = None
        latest_assessment = {"outcome": "unknown", "observations": [], "keyframe_ids": []}
        response_ids: list[str] = []
        response_paths: list[str] = []

        for round_index in range(self.max_tool_rounds):
            response = self._next_response(
                input_items=input_items,
                tools=tools,
                previous_response_id=previous_response_id,
                cancel_event=cancel_event,
            )
            self._check_cancellation(cancel_event)
            response_path = step_dir / f"response_round_{round_index}.json"
            response_path.write_text(
                json.dumps(_json_safe(response), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            response_paths.append(str(response_path))
            response_id = str(response.get("id") or "")
            if response_id:
                response_ids.append(response_id)
            calls = extract_function_calls(response)
            if not calls:
                raise ValueError("Codex agent returned no function calls")

            function_outputs: list[dict[str, Any]] = []
            terminal: dict[str, Any] | None = None
            recalled_items: dict[str, dict[str, Any]] = {}
            recall_requested = any(call["name"] == "recall_keyframes" for call in calls)
            for index, call in enumerate(calls):
                name = str(call.get("name") or "")
                call_id = str(call.get("call_id") or f"round_{round_index}_{index}")
                arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                if name == "write_notebook":
                    latest_assessment = self.notebook.apply_update(
                        arguments,
                        known_keyframes=set(self._keyframes),
                    )
                    function_outputs.append(
                        self._function_output(
                            call_id,
                            {"status": "written", "notebook": self.notebook.prompt_view()},
                        )
                    )
                elif name == "recall_keyframes":
                    requested_ids = dict.fromkeys(str(item) for item in arguments.get("keyframe_ids") or [])
                    known_ids = [frame_id for frame_id in requested_ids if frame_id in self._keyframes]
                    for frame_id in known_ids:
                        if len(recalled_items) >= self.max_images:
                            break
                        recalled_items[frame_id] = self._keyframes[frame_id]
                    recalled_ids = [frame_id for frame_id in known_ids if frame_id in recalled_items]
                    omitted_ids = [frame_id for frame_id in known_ids if frame_id not in recalled_items]
                    status = "not_found"
                    if recalled_ids:
                        status = "recalled"
                    elif omitted_ids:
                        status = "image_budget_exhausted"
                    function_outputs.append(
                        self._function_output(
                            call_id,
                            {
                                "status": status,
                                "recalled_ids": recalled_ids,
                                "missing_ids": [frame_id for frame_id in requested_ids if frame_id not in self._keyframes],
                                "omitted_ids": omitted_ids,
                            },
                        )
                    )
                elif name in {"navigate_enactive", "finish_navigation"}:
                    if terminal is not None:
                        raise ValueError("Codex agent returned multiple terminal actions")
                    terminal = {"name": name, "arguments": arguments}
                    if recall_requested:
                        function_outputs.append(
                            self._function_output(
                                call_id,
                                {
                                    "status": "deferred",
                                    "reason": "Issue a new terminal call after reviewing the recall result.",
                                },
                            )
                        )
                else:
                    function_outputs.append(
                        self._function_output(call_id, {"status": "error", "error": "unknown tool"})
                    )

            if terminal is not None and not recall_requested:
                return terminal, latest_assessment, {
                    "rounds": round_index + 1,
                    "response_ids": response_ids,
                    "response_paths": response_paths,
                }
            if not function_outputs:
                raise ValueError("Codex agent produced no terminal action or usable tool output")
            if not response_id and self._replay_responses is None:
                raise ValueError("Responses API omitted response id for a continued tool turn")
            input_items = build_recall_input(
                function_outputs=function_outputs,
                recalled_items=list(recalled_items.values()),
            )
            previous_response_id = response_id or None

        raise RuntimeError(f"Codex agent exceeded {self.max_tool_rounds} tool rounds")

    @staticmethod
    def _function_output(call_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(_json_safe(payload), ensure_ascii=False),
        }

    def _next_response(
        self,
        *,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        previous_response_id: str | None,
        cancel_event: Event | None = None,
    ) -> dict[str, Any]:
        self._check_cancellation(cancel_event)
        replay = self._load_replay_responses()
        if replay is not None:
            if self._replay_index >= len(replay):
                raise RuntimeError("Codex agent replay responses exhausted")
            response = deepcopy(replay[self._replay_index])
            self._replay_index += 1
            return response

        endpoint, model, api_key = resolve_endpoint_model_key(self.model, self.client_config)
        return retry_responses(
            lambda _attempt: post_responses_tools(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
                input_items=input_items,
                tools=tools,
                max_output_tokens=self.max_output_tokens,
                reasoning_effort=self.reasoning_effort,
                timeout_s=self.timeout_s,
                previous_response_id=previous_response_id,
                cancel_event=cancel_event,
            ),
            max_retries=self.max_retries,
            base_delay_s=self.retry_backoff_s,
            cancel_event=cancel_event,
        )

    def _load_replay_responses(self) -> list[dict[str, Any]] | None:
        if not self.response_path:
            return None
        if self._replay_responses is not None:
            return self._replay_responses
        raw = json.loads(Path(self.response_path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("responses"), list):
            values = raw["responses"]
        elif isinstance(raw, list):
            values = raw
        else:
            values = [raw]
        self._replay_responses = [dict(item) for item in values if isinstance(item, dict)]
        if not self._replay_responses:
            raise ValueError("Codex agent replay contains no response objects")
        return self._replay_responses

    def _build_output(
        self,
        planner_input: HighPolicyInput,
        *,
        terminal: dict[str, Any],
        assessment: dict[str, Any],
        segment_geometry: dict[str, Any],
        profiles: dict[str, dict[str, Any]],
        current_evidence_keyframe_ids: set[str],
        response_debug: dict[str, Any],
        step_dir: Path,
    ) -> HighPolicyOutput:
        self._append_completed_segment(
            planner_input,
            assessment=assessment,
            segment_geometry=segment_geometry,
        )
        name = str(terminal.get("name") or "")
        arguments = terminal.get("arguments") if isinstance(terminal.get("arguments"), dict) else {}
        confidence = _confidence(arguments.get("confidence"), 0.5)
        if name == "navigate_enactive":
            task_mode = str(arguments.get("task_mode") or "vln").strip().lower()
            if task_mode not in TASK_MODES:
                task_mode = "vln"
            route_hint = clean_text(arguments.get("instruction"), max_chars=1200)
            if not route_hint:
                route_hint = clean_text(planner_input.instruction, max_chars=1200)
            requested_profile = str(arguments.get("history_profile") or "")
            profile_name, sampling, profile_debug = resolve_history_profile(
                profiles,
                requested_profile,
                dense_history=bool(planner_input.history_is_dense),
            )
            segment_id = self._activate_segment(
                instruction=route_hint,
                task_mode=task_mode,
                history_profile=profile_name,
                planner_input=planner_input,
                segment_geometry=segment_geometry,
            )
            output = HighPolicyOutput(
                enabled=True,
                selected_candidate_id=f"navigate_enactive:{task_mode}",
                route_hint=route_hint,
                confidence=confidence,
                task_mode=task_mode,
                history_profile=profile_name,
                history_sampling=sampling,
                request_stop=False,
                segment_id=segment_id,
                evidence=assessment,
                debug={
                    "policy": self.name,
                    "terminal_tool": name,
                    "reason_code": clean_text(arguments.get("reason_code"), max_chars=256),
                    "history_profile": profile_debug,
                    **response_debug,
                },
            )
        elif name == "finish_navigation":
            finish_keyframe_ids = [
                str(item)
                for item in arguments.get("keyframe_ids") or []
                if str(item) in self._keyframes
            ]
            current_finish_keyframe_ids = [
                frame_id
                for frame_id in finish_keyframe_ids
                if frame_id in current_evidence_keyframe_ids
            ]
            request_stop = bool(
                confidence >= self.stop_min_confidence and current_finish_keyframe_ids
            )
            if request_stop:
                route_hint = "Stop now at the visually confirmed task goal."
            else:
                route_hint = (
                    "Continue cautiously and verify the task goal from the current observation "
                    "before stopping."
                )
            preferred_profile = "recent_context" if "recent_context" in profiles else default_history_profile(profiles)
            profile_name, sampling, profile_debug = resolve_history_profile(
                profiles,
                preferred_profile,
                dense_history=bool(planner_input.history_is_dense),
            )
            segment_id = self._activate_segment(
                instruction=route_hint,
                task_mode="verification",
                history_profile=profile_name,
                planner_input=planner_input,
                segment_geometry=segment_geometry,
            )
            output = HighPolicyOutput(
                enabled=True,
                selected_candidate_id="finish_navigation" if request_stop else "finish_unconfirmed",
                route_hint=route_hint,
                confidence=confidence,
                task_mode="verification",
                history_profile=profile_name,
                history_sampling=sampling,
                request_stop=request_stop,
                segment_id=segment_id,
                evidence=assessment,
                debug={
                    "policy": self.name,
                    "terminal_tool": name,
                    "finish_reason": clean_text(arguments.get("reason"), max_chars=512),
                    "finish_keyframe_ids": finish_keyframe_ids,
                    "current_finish_keyframe_ids": current_finish_keyframe_ids,
                    "finish_rejected_reason": (
                        ""
                        if request_stop
                        else (
                            "confidence_below_threshold"
                            if confidence < self.stop_min_confidence
                            else "no_current_visual_evidence"
                        )
                    ),
                    "stop_min_confidence": self.stop_min_confidence,
                    "verification_segment_created": True,
                    "stop_attempt_segment_created": request_stop,
                    "history_profile": profile_debug,
                    **response_debug,
                },
            )
        else:
            raise ValueError(f"unsupported terminal tool: {name!r}")

        notebook_path = self._write_notebook(step_dir.parent)
        output.debug = {
            **output.debug,
            "notebook_path": str(notebook_path),
            "notebook": self.notebook.prompt_view(),
            "effective_from_act_call": "current",
        }
        return output

    def _activate_segment(
        self,
        *,
        instruction: str,
        task_mode: str,
        history_profile: str,
        planner_input: HighPolicyInput,
        segment_geometry: dict[str, Any],
    ) -> int:
        segment_id = self._next_segment_id
        self._next_segment_id += 1
        self._active_segment = {
            "segment_id": segment_id,
            "instruction": instruction,
            "task_mode": task_mode,
            "history_profile": history_profile,
            "start_step": planner_input.step_id,
            "start_frame_index": segment_geometry.get("end_frame_index"),
        }
        return segment_id

    def _append_completed_segment(
        self,
        planner_input: HighPolicyInput,
        *,
        assessment: dict[str, Any],
        segment_geometry: dict[str, Any],
    ) -> int | None:
        if self._active_segment is None:
            return None
        active_segment = self._active_segment
        active_segment_id = int(active_segment.get("segment_id", -1))
        segment_outcome = _segment_outcome_payload(planner_input.segment_outcome)
        reported_segment_id = segment_outcome.get("segment_id")
        if reported_segment_id is not None and reported_segment_id != active_segment_id:
            raise ValueError(
                "segment_outcome does not match the active segment: "
                f"reported={reported_segment_id} active={active_segment_id}"
            )
        record = SegmentEvidence(
            segment_id=active_segment_id,
            instruction=str(active_segment.get("instruction") or ""),
            task_mode=str(active_segment.get("task_mode") or "vln"),
            history_profile=str(active_segment.get("history_profile") or ""),
            start_step=(
                segment_outcome.get("start_step")
                if segment_outcome.get("start_step") is not None
                else active_segment.get("start_step")
            ),
            end_step=(
                segment_outcome.get("end_step")
                if segment_outcome.get("end_step") is not None
                else planner_input.step_id
            ),
            start_frame_index=active_segment.get("start_frame_index"),
            end_frame_index=segment_geometry.get("end_frame_index"),
            path_length_xy_m=float(segment_geometry.get("path_length_xy_m", 0.0)),
            net_displacement_xy_m=float(segment_geometry.get("net_displacement_xy_m", 0.0)),
            yaw_delta_deg=float(segment_geometry.get("yaw_delta_deg", 0.0)),
            termination_status=str(segment_outcome.get("status") or ""),
            termination_reason=str(segment_outcome.get("reason") or ""),
            termination_source=str(segment_outcome.get("source") or ""),
            termination_action_calls=segment_outcome.get("action_calls"),
            termination_metrics=dict(segment_outcome.get("metrics") or {}),
            termination_event_id=str(segment_outcome.get("event_id") or ""),
            outcome=str(assessment.get("outcome") or "unknown"),
            observations=list(assessment.get("observations") or []),
            keyframe_ids=list(assessment.get("keyframe_ids") or []),
        )
        self.notebook.append_record(record)
        self._active_segment = None
        return active_segment_id

    def _write_notebook(self, episode_root: Path) -> Path:
        path = episode_root / "notebook.json"
        path.write_text(
            json.dumps(self.notebook.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self._memory_key:
            self.persistent_store.put(self._memory_key, self.notebook.durable_view())
        return path

    def _failure_output(self, reason: str) -> HighPolicyOutput:
        if self._last_valid_output is not None and self._fallback_uses_remaining > 0:
            self._fallback_uses_remaining -= 1
            output = deepcopy(self._last_valid_output)
            output.request_stop = False
            output.debug = {
                **(output.debug or {}),
                "fallback": True,
                "fallback_reason": str(reason),
                "fallback_uses_remaining": self._fallback_uses_remaining,
            }
            return output
        return HighPolicyOutput.disabled(reason=str(reason))
