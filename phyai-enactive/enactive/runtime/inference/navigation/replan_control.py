"""Segment replanning, GT-divergence evaluation, and carry-forward summary mixin for NavigationPolicyHandler."""

from __future__ import annotations
import numpy as np
from fastapi import HTTPException
from typing import Any
from enactive.core.common.wire_io import wire_safe_action_response
from enactive.runtime.inference.navigation.summary_generation import (
    extract_summary_text,
    fallback_parse_summary,
    generate_summary_raw_text,
)
from enactive.runtime.inference.navigation.summary_memory import is_completion_summary, lookup_gt_like_stage
from enactive.runtime.inference.navigation.segment_lifecycle import (
    SegmentRuntimeState,
    commit_prepared_replan_response,
    resolve_replan_request,
)
from enactive.runtime.protocol import SimulatorActionPlan


from enactive.runtime.inference.navigation.session_state import (
    NavigationSessionRuntime,
    _ReplanControlResult,
)



class _NavigationReplanControlMixin:
    def _segment_terminal_event_from_observation(self, sim_obs, active_segment_id: int | None) -> dict | None:
        """Translate explicit client facts into a terminal segment event.

        Completing one action chunk is intentionally non-terminal: it does not prove
        that the natural-language subgoal has completed.
        """
        if active_segment_id is None or not isinstance(sim_obs.raw, dict):
            return None
        raw = sim_obs.raw
        explicit = raw.get("segment_event")
        if isinstance(explicit, dict) and bool(explicit.get("terminal", False)):
            reported_segment_id = explicit.get("segment_id")
            try:
                segment_id_matches = reported_segment_id is None or int(reported_segment_id) == int(active_segment_id)
            except (TypeError, ValueError):
                segment_id_matches = False
            if segment_id_matches:
                status = str(explicit.get("status") or "completed").strip().lower()
                return {
                    "status": status,
                    "reason": str(explicit.get("reason") or f"client_{status}"),
                    "source": str(explicit.get("source") or "client"),
                    "metadata": {
                        key: value
                        for (key, value) in explicit.items()
                        if key not in {"status", "reason", "source", "terminal"}
                    },
                }
        execution_event = raw.get("execution_event")
        if isinstance(execution_event, dict):
            event_type = str(execution_event.get("type") or execution_event.get("status") or "").strip().lower()
            if event_type in {"collision_blocked", "blocked"}:
                return {
                    "status": "blocked",
                    "reason": event_type,
                    "source": str(execution_event.get("source") or "client_execution"),
                    "metadata": dict(execution_event),
                }
        metrics = raw.get("metrics")
        if isinstance(metrics, dict):
            collisions = metrics.get("collisions")
            collision = (
                bool(collisions.get("is_collision", False)) if isinstance(collisions, dict) else bool(collisions)
            )
            if collision:
                return {
                    "status": "blocked",
                    "reason": "collision",
                    "source": "simulator_metrics",
                    "metadata": {"collision": True},
                }
        return None

    def _segment_replan_action_plan(self, state: SegmentRuntimeState, *, action_transport: str) -> SimulatorActionPlan:
        outcome = state.pending_outcome
        if outcome is None or not state.replan_token:
            raise ValueError("segment replan response requires a pending outcome and token")
        outcome_payload = {**outcome.to_dict(), "event_id": state.replan_token}
        return SimulatorActionPlan(
            wants_stop=False,
            replan_required=True,
            action_transport=action_transport,
            extra={
                "control_event": {"type": "high_policy_replan", "token": state.replan_token},
                "segment_outcome": outcome_payload,
                "high_policy_segment_id": outcome.segment_id,
                "high_policy_segment_runtime": state.debug_dict(),
            },
        )

    def _annotate_segment_motion_response(
        self, state: SegmentRuntimeState, extra: dict[str, Any], *, episode_id: str
    ) -> None:
        if not state.active or state.active_segment_id is None:
            raise ValueError("segment motion metadata requires an active segment")
        segment_id = int(state.active_segment_id)
        segment_action_call = int(state.action_calls) + 1
        extra.update(
            {
                "high_policy_segment_id": segment_id,
                "high_policy_segment_action_call": segment_action_call,
                "high_policy_plan_id": f"{episode_id or 'episode'}:segment-{segment_id}:action-{segment_action_call}",
                "high_policy_segment_runtime": {
                    **state.debug_dict(),
                    "action_calls": segment_action_call,
                    "awaiting_progress_observation": True,
                },
            }
        )

    def _record_request_safely(self, *args, **kwargs) -> None:
        try:
            self.request_recorder.record(*args, **kwargs)
        except Exception as exc:
            self.logger.exception("Failed to record /act request after response commit: %s", exc)

    def _commit_prepared_replan_response(
        self, runtime: NavigationSessionRuntime, token: str, response: dict[str, Any]
    ) -> None:
        commit_prepared_replan_response(
            runtime.episode_state.high_policy_segment,
            runtime.episode_state.high_policy_replan,
            token=token,
            response=response,
        )

    def _finalize_action_response(
        self,
        runtime: NavigationSessionRuntime,
        req_data: dict[str, Any],
        action_plan: SimulatorActionPlan,
        *,
        actions: list[int],
        record_label: str,
        replan_ack_token: str = "",
        segment_commit: str = "none",
        step_id: int | None = None,
    ) -> dict[str, Any]:
        """Validate, commit, and record one simulator action response."""
        if segment_commit not in {"none", "motion", "reset"}:
            raise ValueError(f"unsupported segment commit: {segment_commit}")
        response = wire_safe_action_response(runtime.simulator.action_response(action_plan))
        if replan_ack_token:
            self._commit_prepared_replan_response(runtime, replan_ack_token, response)
        elif segment_commit == "reset":
            runtime.episode_state.high_policy_segment.reset()
        elif segment_commit == "motion":
            runtime.episode_state.high_policy_segment.note_action_response(step_id=step_id)
        self._record_request_safely(req_data, actions, record_label, action_plan=action_plan, response=response)
        return response

    def _retry_prepared_replan_response(
        self, runtime: NavigationSessionRuntime, req_data: dict[str, Any], token: str
    ) -> dict[str, Any]:
        prepared = runtime.episode_state.high_policy_replan.prepared_for(token)
        if prepared is None:
            raise RuntimeError("replan retry has no prepared action plan")
        return self._finalize_action_response(
            runtime,
            req_data,
            prepared.action_plan,
            actions=[],
            record_label="replan_inflight_retry",
            replan_ack_token=token,
        )

    def _handle_replan_control(
        self, runtime: NavigationSessionRuntime, req_data: dict[str, Any], sim_obs, *, action_transport: str
    ) -> _ReplanControlResult:
        """Resolve ACK/retry control before history or model state can mutate."""
        control_event = (
            sim_obs.raw.get("control_event")
            if isinstance(sim_obs.raw, dict) and isinstance(sim_obs.raw.get("control_event"), dict)
            else {}
        )
        has_ack = control_event.get("type") == "high_policy_replan_ack"
        ack_token = str(control_event.get("token") or "") if has_ack else ""
        decision = resolve_replan_request(
            runtime.episode_state.high_policy_segment,
            runtime.episode_state.high_policy_replan,
            ack_event_present=has_ack,
            ack_token=ack_token,
        )
        if decision.action == "invalid_ack":
            raise HTTPException(status_code=422, detail="high_policy_replan_ack requires a non-empty token")
        if decision.action == "cached":
            self.logger.warning(
                "Returning latest cached response for duplicate high-policy replan ACK token=%s", ack_token
            )
            return _ReplanControlResult(ack_token, False, dict(decision.cached_response or {}))
        if decision.action in {"consumed", "unknown", "conflicting_inflight", "require_inflight_ack"}:
            expected = runtime.episode_state.high_policy_replan.inflight_token
            detail = {
                "consumed": "high-policy replan ACK was already consumed and its response cache expired",
                "unknown": "unknown high-policy replan ACK token",
                "conflicting_inflight": "another high-policy replan ACK is still in flight",
                "require_inflight_ack": "high-policy replan transition is incomplete; retry with the in-flight ACK token",
            }[decision.action]
            if expected:
                detail = f"{detail}: {expected}"
            raise HTTPException(status_code=409, detail=detail)
        if decision.action == "retry_inflight_control":
            if runtime.episode_state.high_policy_replan.prepared_for(ack_token) is None:
                action_plan = self._segment_replan_action_plan(
                    runtime.episode_state.high_policy_segment, action_transport=action_transport
                )
                runtime.episode_state.high_policy_replan.prepare(ack_token, action_plan)
            prepared = runtime.episode_state.high_policy_replan.prepared_for(ack_token)
            response = self._retry_prepared_replan_response(runtime, req_data, ack_token)
            return _ReplanControlResult(ack_token, False, response, prepared.policy_state_candidate)
        if decision.action in {"stale_pending", "resend_pending"}:
            if decision.action == "stale_pending":
                self.logger.warning(
                    "Rejecting stale high-policy replan token=%s expected=%s",
                    ack_token,
                    runtime.episode_state.high_policy_segment.replan_token,
                )
                record_label = "stale_high_policy_replan_ack"
            else:
                self.logger.warning(
                    "Segment replan retry is missing high_policy_replan_ack; resending token=%s",
                    runtime.episode_state.high_policy_segment.replan_token,
                )
                record_label = "missing_high_policy_replan_ack"
            action_plan = self._segment_replan_action_plan(
                runtime.episode_state.high_policy_segment, action_transport=action_transport
            )
            response = self._finalize_action_response(
                runtime, req_data, action_plan, actions=[], record_label=record_label
            )
            return _ReplanControlResult(ack_token, False, response)
        reuse_observation = decision.action in {"accept_pending", "retry_inflight"}
        if decision.action == "retry_inflight":
            prepared = runtime.episode_state.high_policy_replan.prepared_for(ack_token)
            if prepared is not None:
                response = self._retry_prepared_replan_response(runtime, req_data, ack_token)
                return _ReplanControlResult(ack_token, reuse_observation, response, prepared.policy_state_candidate)
            self.logger.warning("Retrying unfinished high-policy replan ACK token=%s without replanning", ack_token)
        elif decision.action == "normal":
            runtime.episode_state.high_policy_replan.retire_response_cache()
        return _ReplanControlResult(ack_token, reuse_observation)

    def _reference_path_for_obs(self, runtime: NavigationSessionRuntime, sim_obs):
        """Episode reference path as (N,2) float32, cached per episode.

        The simulator client owns dataset lookup and coordinate conversion. The
        server consumes only the canonical top-level or metrics wire field.
        Called multiple times per /act, and the path is episode-constant, hence
        the single-slot cache.
        """
        cache = runtime.reference_cache.setdefault("reference_path", {"key": None, "arr": None})
        key = (sim_obs.episode_id, sim_obs.scene_id)
        if cache["key"] == key:
            return cache["arr"]
        raw = sim_obs.raw if isinstance(sim_obs.raw, dict) else {}
        ref = raw.get("reference_path_gps")
        if ref is None:
            metrics = raw.get("metrics")
            if isinstance(metrics, dict):
                ref = metrics.get("reference_path_gps")
        arr = None
        if ref is not None:
            parsed = np.asarray(ref, dtype=np.float32)
            if parsed.ndim == 2 and parsed.shape[0] >= 2 and (parsed.shape[1] >= 2):
                arr = parsed[:, :2]
        cache["key"] = key
        cache["arr"] = arr
        return arr

    def _gt_path_error_and_progress(
        self, runtime: NavigationSessionRuntime, current_xy, sim_obs
    ) -> tuple[float | None, int | None]:
        ref = self._reference_path_for_obs(runtime, sim_obs)
        if ref is None:
            return (None, None)
        xy = np.asarray(current_xy, dtype=np.float32).reshape(1, 2)
        dists = np.linalg.norm(ref - xy, axis=1)
        nearest = int(np.argmin(dists))
        runtime.episode_state.gt_progress_index = max(int(runtime.episode_state.gt_progress_index), nearest)
        starts = ref[:-1]
        segments = ref[1:] - starts
        lengths_sq = np.sum(segments * segments, axis=1)
        fractions = np.divide(
            np.sum((xy - starts) * segments, axis=1),
            lengths_sq,
            out=np.zeros_like(lengths_sq),
            where=lengths_sq > 0,
        )
        closest = starts + np.clip(fractions, 0.0, 1.0)[:, None] * segments
        error = float(np.min(np.linalg.norm(closest - xy, axis=1)))
        return error, int(runtime.episode_state.gt_progress_index)

    def _update_gt_divergence_state(
        self, runtime: NavigationSessionRuntime, error_m: float | None, executed_actions: list[int]
    ) -> float | None:
        prev = runtime.episode_state.last_gt_path_error_m
        delta = None if error_m is None or prev is None else float(error_m - prev)
        meaningful_actions = [int(a) for a in executed_actions if int(a) in {1, 2, 3}]
        if delta is not None and meaningful_actions:
            runtime.episode_state.consecutive_gt_divergence_count += 1
            runtime.episode_state.divergent_action_tail.extend(meaningful_actions)
            runtime.episode_state.divergent_action_tail = runtime.episode_state.divergent_action_tail[
                -runtime.collector.config.inverse_tail_actions :
            ]
        elif delta is not None:
            runtime.episode_state.consecutive_gt_divergence_count = 0
            runtime.episode_state.divergent_action_tail = []
        runtime.episode_state.last_gt_path_error_m = error_m
        return delta

    def _eval_gt_low_policy_response(
        self,
        runtime: NavigationSessionRuntime,
        current_xy,
        sim_obs,
        gt_progress_index: int | None,
        *,
        action_transport: str,
    ) -> dict | None:
        if self.config.low_policy_mode not in {"gt", "oracle", "gt_oracle", "teacher", "teacher_oracle"}:
            return None
        ref = self._reference_path_for_obs(runtime, sim_obs)
        if ref is None:
            self.logger.warning("GT oracle low-policy requested but no reference_path_gps is available.")
            return {
                "actions": [],
                "stop": True,
                "low_policy_mode": self.config.low_policy_mode,
                "eval_gt_low_policy_fallback": "missing_reference_path",
            }
        xy = np.asarray(current_xy, dtype=np.float32).reshape(2)
        final_dist = float(np.linalg.norm(ref[-1] - xy))
        if final_dist <= self.config.gt_oracle_stop_radius:
            return {
                "actions": [0],
                "stop": True,
                "low_policy_mode": self.config.low_policy_mode,
                "eval_gt_low_policy_stop": True,
                "eval_gt_final_dist_m": final_dist,
            }
        if gt_progress_index is None:
            dists = np.linalg.norm(ref - xy.reshape(1, 2), axis=1)
            progress_idx = int(np.argmin(dists))
        else:
            progress_idx = int(gt_progress_index)
        target_idx = min(len(ref) - 1, progress_idx + self.config.gt_oracle_lookahead_points)
        target = ref[target_idx]
        return {
            "actions": [],
            "stop": False,
            "oracle_goal_gps": [float(target[0]), float(target[1])],
            "oracle_goal_progress_index": int(target_idx),
            "oracle_goal_radius": float(self.config.gt_oracle_goal_radius),
            "oracle_max_steps": int(self.config.gt_oracle_max_steps),
            "post_error_student_steps": 0,
            "low_policy_mode": self.config.low_policy_mode,
            "eval_gt_low_policy": True,
            "eval_gt_progress_index": int(progress_idx),
            "eval_gt_final_dist_m": final_dist,
        }

    def _update_carry_forward_summary(self, runtime: NavigationSessionRuntime, vlm_inputs):
        """Generate a memory tag from current prompt and cache it for next step."""
        if not self.enable_summary or self.config.summary_mode in {"empty", "gt_like"}:
            return None
        try:
            runtime.episode_state.summary_blocked_last_step = False
            runtime.episode_state.summary_raw_generated_last_step = ""
            runtime.episode_state.summary_parse_source_last_step = "none"
            raw_text = generate_summary_raw_text(
                self.model, self.processor, vlm_inputs, max_new_tokens=self.config.summary_max_new_tokens
            )
            runtime.episode_state.summary_raw_generated_last_step = raw_text
            tagged_summary = extract_summary_text(raw_text)
            if tagged_summary is not None:
                generated_summary = tagged_summary
                parse_source = "tagged"
            else:
                generated_summary = fallback_parse_summary(raw_text, max_chars=self.config.summary_fallback_max_chars)
                parse_source = "fallback" if generated_summary else "none"
            if generated_summary:
                if self.config.summary_mode == "no_completion" and is_completion_summary(generated_summary):
                    runtime.episode_state.summary_blocked_last_step = True
                    runtime.episode_state.summary_parse_source_last_step = parse_source
                    self.logger.info(
                        "Filtered completion-state summary in no_completion mode: %s", generated_summary[:160]
                    )
                    return generated_summary
                runtime.episode_state.last_summary = generated_summary
                runtime.episode_state.summary_parse_source_last_step = parse_source
                self.logger.info(
                    "Updated carry-forward summary (%s): %s", parse_source, runtime.episode_state.last_summary[:160]
                )
                return runtime.episode_state.last_summary
            self.logger.info(
                "Summary generation produced no usable text; keeping previous summary. raw=%r", raw_text[:240]
            )
            return None
        except Exception as exc:
            self.logger.warning(f"Summary generation failed: {exc}")
            return None

    def _active_summary_for_prompt(
        self,
        runtime: NavigationSessionRuntime,
        obs: dict | None = None,
        instruction: str = "",
        step_id: int | None = None,
    ) -> str:
        if not self.enable_summary or self.config.summary_mode == "empty":
            return ""
        if self.config.summary_mode == "gt_like":
            return lookup_gt_like_stage(
                self.gt_progress_spec,
                episode_id=str((obs or {}).get("episode_id", "") or ""),
                instruction=instruction,
                step_id=step_id,
            )
        summary = runtime.episode_state.last_summary or ""
        if self.config.summary_mode == "no_completion" and is_completion_summary(summary):
            return ""
        return summary

