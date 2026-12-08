"""Extracted pipeline stages for NavigationPolicyHandler._act_impl."""

from __future__ import annotations
import asyncio
from collections.abc import Mapping
import numpy as np
from typing import Any
from fastapi import HTTPException

from enactive.runtime.inference.common.image_utils import to_pil_safe
from enactive.runtime.inference.common.openai_responses import ResponsesCancelledError
from enactive.runtime.inference.navigation.realworld_explain import (
    dump_realworld_explain_step,
    policy_memory_replay_factory,
)
from enactive.data.dagger import DaggerModelFeatures, DaggerPolicyOutput, DaggerRolloutMetrics
from enactive.runtime.inference.navigation.high_policy import HighPolicy, HighPolicyInput, HighPolicyOutput
from enactive.runtime.inference.navigation.high_policy.schedule import (
    high_policy_attempt_consumes_schedule,
)
from enactive.runtime.inference.navigation.segment_lifecycle import (
    consume_segment_outcome,
    start_segment,
)
from enactive.runtime.inference.navigation.visual import rgb_mapping_quality
from enactive.runtime.inference.navigation.snapshots import save_inference_snapshot


async def _run_threaded_plan(planner: HighPolicy, planner_input: HighPolicyInput) -> HighPolicyOutput:
    """Keep the request's session locks held until the planner stops mutating state."""
    worker = asyncio.create_task(asyncio.to_thread(planner.plan, planner_input))
    cancel_event = planner_input.cancel_event
    cancellation = None
    while not worker.done():
        try:
            await asyncio.wait((worker,))
        except asyncio.CancelledError as exc:
            cancellation = exc
            if cancel_event is not None:
                cancel_event.set()
    if cancellation is not None or (cancel_event is not None and cancel_event.is_set()):
        if not worker.cancelled():
            worker.exception()
        if cancellation is not None:
            raise cancellation
        raise ResponsesCancelledError("High Policy planning was cancelled")
    return worker.result()


async def run_high_policy_stage(ctx: dict[str, Any]) -> dict[str, Any]:
    act_call_index = ctx["act_call_index"]
    current_global = ctx["current_global"]
    current_state = ctx["current_state"]
    current_step_id_int = ctx["current_step_id_int"]
    current_view_rgbs = ctx["current_view_rgbs"]
    debug_base_dir = ctx["debug_base_dir"]
    gt_path_error_delta_m = ctx["gt_path_error_delta_m"]
    gt_path_error_m = ctx["gt_path_error_m"]
    gt_progress_index = ctx["gt_progress_index"]
    high_policy_output = ctx["high_policy_output"]
    high_policy_schedule_debug = ctx["high_policy_schedule_debug"]
    history_scheduler_debug = ctx["history_scheduler_debug"]
    instruction = ctx["instruction"]
    move_dist = ctx["move_dist"]
    obs = ctx["obs"]
    planner_selected_history_indices = ctx["planner_selected_history_indices"]
    raw_rgb_np = ctx["raw_rgb_np"]
    req_data = ctx["req_data"]
    replan_ack_token = ctx["replan_ack_token"]
    request_action_execute_horizon = ctx["request_action_execute_horizon"]
    runtime = ctx["runtime"]
    segment_outcome_payload = ctx["segment_outcome_payload"]
    selected_understander_sampling = ctx["selected_understander_sampling"]
    self = ctx["self"]
    should_run_high_policy = ctx["should_run_high_policy"]
    sim_obs = ctx["sim_obs"]
    step_id_for_stop = ctx["step_id_for_stop"]

    if should_run_high_policy:
        try:
            planner_recent_rgbs_all = [
                np.asarray(x, dtype=np.uint8) for x in runtime.episode_state.history.understander_raw_frames
            ]
            planner_recent_states_all = [
                np.asarray(x, dtype=np.float32) for x in runtime.episode_state.history.understander_state_buf
            ]
            planner_recent_rgbs = []
            planner_recent_states = []
            planner_recent_indices = []
            dropped_mapping_frames = []
            for idx, (frame, state_frame) in enumerate(
                zip(planner_recent_rgbs_all, planner_recent_states_all, strict=False)
            ):
                (frame_ok, frame_quality) = rgb_mapping_quality(frame)
                if frame_ok:
                    planner_recent_rgbs.append(frame)
                    planner_recent_states.append(state_frame)
                    planner_recent_indices.append(idx)
                else:
                    dropped_mapping_frames.append(
                        {"index": idx, "reason": frame_quality.get("reason"), "mean": frame_quality.get("mean")}
                    )
            if dropped_mapping_frames:
                self.logger.warning(
                    "High policy skipped %d/%d low-quality mapping frames: %s",
                    len(dropped_mapping_frames),
                    len(planner_recent_rgbs_all),
                    dropped_mapping_frames,
                )
            if len(planner_recent_rgbs) < self.config.high_policy.min_recent_frames:
                high_policy_output = HighPolicyOutput.disabled(
                    reason=f"waiting_for_quality_recent_frames {len(planner_recent_rgbs)}/{self.config.high_policy.min_recent_frames}"
                )
            else:
                planner_input = HighPolicyInput(
                    episode_id=sim_obs.episode_id,
                    scene_id=sim_obs.scene_id,
                    step_id=step_id_for_stop,
                    instruction=instruction,
                    rgb=raw_rgb_np,
                    depth=sim_obs.depth,
                    state_xyzyaw=np.asarray(
                        current_global if current_global is not None else current_state, dtype=np.float32
                    ),
                    recent_rgbs=planner_recent_rgbs,
                    recent_states_xyzyaw=planner_recent_states,
                    recent_frame_indices=planner_recent_indices,
                    selected_history_indices=[int(index) for index in planner_selected_history_indices],
                    current_view_rgbs=current_view_rgbs,
                    current_history_sampling=dict(selected_understander_sampling),
                    available_history_profiles=self.high_policy_history_profiles,
                    history_is_dense=int(history_scheduler_debug.get("client_history_samples", 0)) > 1,
                    last_executed_actions=list(runtime.episode_state.last_executed_actions),
                    segment_outcome=segment_outcome_payload,
                    cancel_event=runtime.high_policy_cancel_event,
                    rollout_metrics={
                        "move_dist": float(move_dist),
                        "stagnation_count": int(runtime.episode_state.consecutive_state_stagnation_count),
                        "pose_stagnation_count": int(runtime.episode_state.consecutive_pose_stagnation_count),
                        "collision": bool(
                            (segment_outcome_payload.get("reason") or "") in {"collision", "collision_blocked"}
                        ),
                        "segment_runtime": runtime.episode_state.high_policy_segment.debug_dict(),
                        "client_history_samples": history_scheduler_debug.get("client_history_samples"),
                        "appended_history_frames": history_scheduler_debug.get("appended_history_frames"),
                        "history_buffer_frames": history_scheduler_debug.get("history_buffer_frames"),
                        "action_execute_horizon": int(request_action_execute_horizon),
                        "understander_memory_size": int(self.num_understander_images),
                        "visual_memory": dict(self.config.visual_memory_config),
                        "trajectory_representation": self.config.trajectory_representation,
                        "action_horizon": int(self.config.hist_token_horizon),
                        "gt_path_error_m": gt_path_error_m,
                        "gt_path_error_delta_m": gt_path_error_delta_m,
                        "gt_progress_index": gt_progress_index,
                        "hfov_deg": float(obs.get("hfov", 79.0)),
                        "min_depth_m": float(req_data.get("min_depth", obs.get("min_depth", 0.2))),
                        "max_depth_m": float(req_data.get("max_depth", obs.get("max_depth", 8.0))),
                        "debug_dir": str(debug_base_dir),
                    },
                )
                if bool(getattr(runtime.high_policy_state, "run_in_thread", False)):
                    high_policy_output = await _run_threaded_plan(runtime.high_policy_state, planner_input)
                else:
                    high_policy_output = runtime.high_policy_state.plan(planner_input)
            if high_policy_output is not None:
                high_policy_output.debug = {
                    **(getattr(high_policy_output, "debug", {}) or {}),
                    "schedule": high_policy_schedule_debug,
                }
            runtime.episode_state.last_high_policy_output = high_policy_output
            if high_policy_attempt_consumes_schedule(high_policy_output):
                runtime.episode_state.last_high_policy_act_call = act_call_index
                runtime.episode_state.last_high_policy_env_step = current_step_id_int
            if (
                self.config.high_policy.scheduler == "segment"
                and high_policy_attempt_consumes_schedule(high_policy_output)
                and bool(getattr(high_policy_output, "enabled", False))
            ):
                new_segment_id = getattr(high_policy_output, "segment_id", None)
                pending_outcome = runtime.episode_state.high_policy_segment.pending_outcome
                can_activate_segment = new_segment_id is not None and (
                    not (pending_outcome is not None and int(new_segment_id) == int(pending_outcome.segment_id))
                )
                if can_activate_segment:
                    if pending_outcome is not None and replan_ack_token:
                        runtime.episode_state.high_policy_replan.begin(replan_ack_token)
                    consumed_outcome = consume_segment_outcome(
                        runtime.episode_state.high_policy_segment, token=replan_ack_token or None
                    )
                    if pending_outcome is not None and consumed_outcome is None:
                        raise RuntimeError(
                            "high policy attempted to activate a segment without consuming the acknowledged outcome"
                        )
                    start_segment(
                        runtime.episode_state.high_policy_segment, int(new_segment_id), step_id=step_id_for_stop
                    )
                elif pending_outcome is not None:
                    self.logger.error(
                        "High policy did not issue a fresh segment after outcome=%s; keeping the segment pending",
                        pending_outcome.to_dict(),
                    )
            self.logger.info(
                "High policy output: enabled=%s selected=%s confidence=%.3f task_mode=%s history_profile=%s request_stop=%s hint=%r target=%s schedule=%s debug=%s",
                bool(getattr(high_policy_output, "enabled", False)),
                getattr(high_policy_output, "selected_candidate_id", None),
                float(getattr(high_policy_output, "confidence", 0.0)),
                getattr(high_policy_output, "task_mode", ""),
                getattr(high_policy_output, "history_profile", ""),
                bool(getattr(high_policy_output, "request_stop", False)),
                getattr(high_policy_output, "route_hint", ""),
                getattr(high_policy_output, "local_waypoint_xyyaw", None),
                high_policy_schedule_debug,
                getattr(high_policy_output, "debug", {}),
            )
        except ResponsesCancelledError as exc:
            raise HTTPException(status_code=409, detail="episode identity is closing") from exc
        except Exception as exc:
            self.logger.exception("High policy failed: %s", exc)
            if self.config.high_policy.strict:
                raise
            self.logger.warning(
                "High policy strict mode is disabled; using low-policy fallback only when no completed segment is pending."
            )
            high_policy_output = None
            runtime.episode_state.last_high_policy_output = None

    return {
        "high_policy_output": high_policy_output,
    }


def build_debug_snapshot_stage(ctx: Mapping[str, Any]) -> dict[str, Any]:
    action_pred_denorm_debug = ctx["action_pred_denorm_debug"]
    action_pred_norm_debug = ctx["action_pred_norm_debug"]
    action_state_raw = ctx["action_state_raw"]
    action_state_source = ctx["action_state_source"]
    actions_list = ctx["actions_list"]
    current_global = ctx["current_global"]
    current_state = ctx["current_state"]
    current_view_images = ctx["current_view_images"]
    current_view_names = ctx["current_view_names"]
    debug_base_dir = ctx["debug_base_dir"]
    discrete_head_action = ctx["discrete_head_action"]
    discrete_head_probs = ctx["discrete_head_probs"]
    effective_instruction = ctx["effective_instruction"]
    generated_enactive_instruction = ctx["generated_enactive_instruction"]
    generated_high_state = ctx["generated_high_state"]
    generator_images = ctx["generator_images"]
    high_policy_output = ctx["high_policy_output"]
    high_policy_prompt_ctx = ctx["high_policy_prompt_ctx"]
    hist_abs_path = ctx["hist_abs_path"]
    hist_source = ctx["hist_source"]
    hist_token_text = ctx["hist_token_text"]
    history_scheduler_debug = ctx["history_scheduler_debug"]
    image_frames = ctx["image_frames"]
    instruction = ctx["instruction"]
    move_dist = ctx["move_dist"]
    past_actions_interp_t = ctx["past_actions_interp_t"]
    past_actions_key_np = ctx["past_actions_key_np"]
    planner_actions = ctx["planner_actions"]
    pred_endpoint_dist_m = ctx["pred_endpoint_dist_m"]
    raw_text = ctx["raw_text"]
    recon_traj_4d_discrete = ctx["recon_traj_4d_discrete"]
    request_action_execute_horizon = ctx["request_action_execute_horizon"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    snapshot_folder_name = ctx["snapshot_folder_name"]
    state_norm_debug = ctx["state_norm_debug"]
    state_prompt_ctx = ctx["state_prompt_ctx"]
    step_id_for_stop = ctx["step_id_for_stop"]
    stop_endpoint_threshold_m = ctx["stop_endpoint_threshold_m"]
    stop_endpoint_threshold_source = ctx["stop_endpoint_threshold_source"]
    stop_gate_debug = ctx["stop_gate_debug"]
    stop_reason = ctx["stop_reason"]
    summary_active_after_step = ctx["summary_active_after_step"]
    summary_blocked_for_prompt = ctx["summary_blocked_for_prompt"]
    summary_blocked_this_step = ctx["summary_blocked_this_step"]
    summary_generated_this_step = ctx["summary_generated_this_step"]
    summary_generation_blocked_this_step = ctx["summary_generation_blocked_this_step"]
    summary_used_this_step = ctx["summary_used_this_step"]
    understander_indices = ctx["understander_indices"]
    vlm_goal_pos = ctx["vlm_goal_pos"]
    generator_pil_list = (
        [to_pil_safe(frame.detach().cpu()) for frame in generator_images[0]]
        if generator_images is not None
        else []
    )
    extra_debug = {
        "summary_mode": self.config.summary_mode,
        "summary_blocked_this_step": summary_blocked_this_step,
        "summary_blocked_for_prompt": summary_blocked_for_prompt,
        "summary_generation_blocked_this_step": summary_generation_blocked_this_step,
        "summary_last_cache": runtime.episode_state.last_summary,
        "summary_parse_source": runtime.episode_state.summary_parse_source_last_step,
        "summary_raw_generated": runtime.episode_state.summary_raw_generated_last_step,
        "state_global_raw": np.asarray(current_global).reshape(-1)[:4]
        if current_global is not None
        else None,
        "state_rel_raw": np.asarray(current_state).reshape(-1)[:4],
        "action_state_source": action_state_source,
        "action_state_raw": action_state_raw,
        "state_norm": state_norm_debug,
        "state_prompt_context": state_prompt_ctx,
        "instruction": effective_instruction,
        "original_instruction": instruction,
        "high_policy_instruction_mode": self.config.high_policy.instruction_mode,
        "high_policy_context": high_policy_prompt_ctx,
        "generated_enactive_instruction": generated_enactive_instruction,
        "generated_high_state": generated_high_state,
        "high_policy_debug": getattr(high_policy_output, "debug", {})
        if high_policy_output is not None
        else {},
        "history_scheduler": history_scheduler_debug,
        "history_scheduler_selected_config": history_scheduler_debug.get("selected_config"),
        "understander_indices": np.asarray(understander_indices, dtype=np.int64),
        "embodiment_id": int(self.config.embodiment_id),
        "hist_source": hist_source,
        "hist_key_action_horizon": int(self.config.hist_key_action_horizon),
        "hist_token_horizon": int(self.config.hist_token_horizon),
        "canonical_history_target_path_length_m": self.config.canonical_history_target_path_length_m,
        "canonical_sampling_rule": self.config.canonical_sampling_rule,
        "disable_past_actions": bool(self.config.disable_past_actions),
        "past_actions_key_count": int(past_actions_key_np.shape[0]),
        "action_execute_horizon": int(request_action_execute_horizon),
        "action_pred_normalized": action_pred_norm_debug,
        "action_pred_denormalized": action_pred_denorm_debug,
        f"past_actions_raw_{self.config.hist_key_action_horizon}": past_actions_key_np,
        "past_actions_key_raw": past_actions_key_np,
        f"past_actions_interp_{self.config.hist_token_horizon}": past_actions_interp_t.detach().cpu().float().numpy(),
        "stop_reason": stop_reason,
        "stop_endpoint_threshold_m": float(stop_endpoint_threshold_m),
        "stop_endpoint_threshold_source": stop_endpoint_threshold_source,
        "pred_endpoint_dist_m": pred_endpoint_dist_m,
        "discrete_head_action": discrete_head_action,
        "discrete_head_probs": discrete_head_probs,
        "low_policy_mode": self.config.low_policy_mode,
        "physical_move_m": float(move_dist),
        "stagnation_count": int(runtime.episode_state.consecutive_state_stagnation_count),
        "step_id": step_id_for_stop,
        "planner_actions_discrete": [int(a) for a in planner_actions or []],
        "student_actions_discrete": [int(a) for a in actions_list],
        "client_trajectory_xyyaw_m": runtime.episode_state.client_trajectory_xyyaw,
        "trajectory_source": "client" if runtime.episode_state.client_trajectory_xyyaw else "server_observation",
    }
    extra_debug.update(stop_gate_debug)

    return {
        "generator_pil_list": generator_pil_list,
        "understander_pil_list": [to_pil_safe(frame) for frame in image_frames],
        "current_view_pil_list": [to_pil_safe(frame) for frame in current_view_images or []],
        "current_view_names": current_view_names if current_view_images else (),
        "pred_traj_4d": recon_traj_4d_discrete,
        "instruction": instruction,
        "base_dir": debug_base_dir,
        "folder_name": snapshot_folder_name,
        "current_state": current_state,
        "vlm_goal_pos": vlm_goal_pos,
        "model_output_text": (
            f"{raw_text}\n\n[summary_used]\n{summary_used_this_step}"
            f"\n\n[summary_raw_generated]\n{runtime.episode_state.summary_raw_generated_last_step}"
            f"\n\n[summary_generated]\n{summary_generated_this_step or ''}"
            f"\n\n[summary_active_after_step]\n{summary_active_after_step}"
        ),
        "cumulative_positions": runtime.episode_state.client_trajectory_xyyaw
        or runtime.episode_state.mapping_states_xyzyaw
        or runtime.episode_state.episode_positions,
        "hist_abs": hist_abs_path,
        "hist_token_text": hist_token_text,
        "positive_yaw_action": runtime.simulator.positive_yaw_action,
        "extra_debug": extra_debug,
    }


def observe_dagger_stage(ctx: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    action_chunking = ctx["action_chunking"]
    action_noise_metadata = ctx["action_noise_metadata"]
    action_transport = ctx["action_transport"]
    actions_list = ctx["actions_list"]
    current_global = ctx["current_global"]
    current_state = ctx["current_state"]
    current_view_images = ctx["current_view_images"]
    current_view_names = ctx["current_view_names"]
    current_view_rgbs = ctx["current_view_rgbs"]
    debug_base_dir = ctx["debug_base_dir"]
    effective_instruction = ctx["effective_instruction"]
    gt_path_error_delta_m = ctx["gt_path_error_delta_m"]
    gt_path_error_m = ctx["gt_path_error_m"]
    gt_progress_index = ctx["gt_progress_index"]
    high_policy_output = ctx["high_policy_output"]
    high_policy_prompt_ctx = ctx["high_policy_prompt_ctx"]
    hist_token_text = ctx["hist_token_text"]
    image_frames = ctx["image_frames"]
    instruction = ctx["instruction"]
    model_action_chunk = ctx["model_action_chunk"]
    model_action_plan = ctx["model_action_plan"]
    move_dist = ctx["move_dist"]
    normalizer = ctx["normalizer"]
    obs = ctx["obs"]
    past_actions_interp_t = ctx["past_actions_interp_t"]
    past_actions_key_np = ctx["past_actions_key_np"]
    pred_endpoint_dist_m = ctx["pred_endpoint_dist_m"]
    prepared_request = ctx["prepared_request"]
    raw_rgb_np = ctx["raw_rgb_np"]
    req_data = ctx["req_data"]
    raw_text = ctx["raw_text"]
    recon_traj_4d_discrete = ctx["recon_traj_4d_discrete"]
    rtc_prefix_length = ctx["rtc_prefix_length"]
    rtc_strategy = ctx["rtc_strategy"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    sim_obs = ctx["sim_obs"]
    stop_endpoint_threshold_m = ctx["stop_endpoint_threshold_m"]
    stop_endpoint_threshold_source = ctx["stop_endpoint_threshold_source"]
    stop_gate_debug = ctx["stop_gate_debug"]
    stop_reason = ctx["stop_reason"]
    student_wants_stop = ctx["student_wants_stop"]
    summary_active_after_step = ctx["summary_active_after_step"]
    summary_used_this_step = ctx["summary_used_this_step"]
    understander_indices = ctx["understander_indices"]
    understander_states_xyzyaw = ctx["understander_states_xyzyaw"]
    dagger_record = runtime.collector.observe(
        simulator_obs=sim_obs,
        policy_output=DaggerPolicyOutput(
            actions_discrete=actions_list,
            wants_stop=student_wants_stop,
            raw_text=raw_text,
            stop_reason=stop_reason,
            pred_endpoint_dist_m=pred_endpoint_dist_m,
            action_chunk=model_action_chunk,
            action_chunk_discrete=recon_traj_4d_discrete,
        ),
        model_features=DaggerModelFeatures(
            debug_base_dir=debug_base_dir,
            raw_rgb_np=raw_rgb_np,
            current_view_rgbs=(
                {
                    name: image.detach().permute(1, 2, 0).cpu().numpy()
                    for name, image in zip(current_view_names, current_view_images or [], strict=True)
                }
                if current_view_images
                else current_view_rgbs
            )
            if runtime.collector.config.enabled
            else {},
            current_frame_index=runtime.episode_state.history.get_current_frame_index(),
            understander_frames=[to_pil_safe(frame) for frame in image_frames]
            if runtime.collector.config.enabled
            else [],
            instruction=instruction,
            current_state=current_state,
            current_global=current_global,
            understander_indices=understander_indices,
            understander_states_xyzyaw=understander_states_xyzyaw,
            past_actions_key=past_actions_key_np,
            past_actions_interp=past_actions_interp_t,
            hist_token_text=hist_token_text,
            summary_used=summary_used_this_step,
            summary_active_after_step=summary_active_after_step,
        ),
        rollout_metrics=DaggerRolloutMetrics(
            move_dist=float(move_dist),
            stagnation_count=int(
                max(
                    runtime.episode_state.consecutive_pose_stagnation_count,
                    runtime.episode_state.consecutive_state_stagnation_count - 8,
                )
            ),
            gt_path_error_m=gt_path_error_m,
            gt_path_error_delta_m=gt_path_error_delta_m,
            gt_progress_index=gt_progress_index,
            consecutive_gt_divergence_count=int(runtime.episode_state.consecutive_gt_divergence_count),
            divergent_action_tail=list(runtime.episode_state.divergent_action_tail),
            force_teacher_label=bool(
                req_data.get("dagger_force_teacher_label", False)
                or (obs.get("dagger_force_teacher_label", False) if isinstance(obs, dict) else False)
            ),
            stop_gate_debug=stop_gate_debug,
        ),
    )
    response_extra = {}
    if self.task_normalizers is not None:
        response_extra["normalization"] = normalizer.selection.to_dict()
    response_extra["action_chunking"] = action_chunking
    response_extra["rtc_strategy"] = rtc_strategy
    response_extra["rtc_prefix_length"] = rtc_prefix_length
    response_extra["stop_endpoint_threshold_m"] = float(stop_endpoint_threshold_m)
    response_extra["stop_endpoint_threshold_source"] = stop_endpoint_threshold_source
    response_extra["action_transport"] = action_transport
    response_extra["num_inference_steps"] = int(self.config.num_inference_steps)
    response_extra["action_noise"] = action_noise_metadata
    response_extra["high_policy_output_enabled"] = bool(getattr(high_policy_output, "enabled", False))
    response_extra["high_policy_instruction"] = high_policy_prompt_ctx
    response_extra["low_policy_instruction"] = effective_instruction
    if model_action_plan is not None:
        response_extra["model_action_horizon"] = int(len(model_action_plan.full_chunk))
        response_extra["action_execute_horizon"] = int(model_action_plan.student_execute_horizon)
    if isinstance(dagger_record, dict):
        if prepared_request.native_step_student and (
            runtime.collector.config.single_step_student
            or dagger_record.get("objectnav_control", {}).get("student_native_action_limit") == 1
        ):
            response_extra["dagger_student_native_action_limit"] = 1
        response_extra["dagger_failure_type"] = dagger_record.get("failure_type")
        response_extra["dagger_correction_weight"] = float(dagger_record.get("correction_weight", 0.0) or 0.0)
        response_extra["dagger_abort_episode"] = bool(dagger_record.get("abort_episode", False))
        response_extra["dagger_student_actions_discrete"] = [
            int(a) for a in dagger_record.get("student_actions_discrete") or []
        ]
        response_extra["dagger_teacher_actions_discrete"] = [
            int(a) for a in dagger_record.get("teacher_actions_discrete") or []
        ]
        response_extra["dagger_final_actions_discrete"] = [int(a) for a in actions_list]
        response_extra["dagger_correction_applied"] = bool(
            float(dagger_record.get("correction_weight", 0.0) or 0.0) > 0.0
        )
        oracle_goal_gps = dagger_record.get("oracle_goal_gps")
        if oracle_goal_gps is not None:
            response_extra["oracle_goal_gps"] = [float(x) for x in oracle_goal_gps]
            response_extra["oracle_goal_progress_index"] = dagger_record.get("oracle_goal_progress_index")
            response_extra["oracle_goal_radius"] = float(
                dagger_record.get("oracle_goal_radius_m", runtime.collector.config.oracle_goal_radius_m)
            )
            response_extra["oracle_max_steps"] = int(
                dagger_record.get("oracle_max_steps", runtime.collector.config.oracle_max_steps)
            )
            response_extra["post_error_student_steps"] = int(dagger_record.get("post_error_student_steps", 0))
            self.logger.info(
                "DAgger requesting %s oracle rejoin: goal_gps=%s progress_idx=%s radius=%.2f max_steps=%d post_error_student_steps=%d",
                runtime.simulator.name,
                response_extra["oracle_goal_gps"],
                response_extra["oracle_goal_progress_index"],
                response_extra["oracle_goal_radius"],
                response_extra["oracle_max_steps"],
                response_extra["post_error_student_steps"],
            )

    return dagger_record, response_extra


def persist_debug_snapshot_stage(
    debug_snapshot_payload: dict[str, Any] | None,
    *,
    action_noise_metadata: dict[str, Any],
    actions_list: list[int],
    dagger_record: dict[str, Any] | None,
) -> None:
    if debug_snapshot_payload is not None:
        extra_debug = debug_snapshot_payload["extra_debug"]
        extra_debug["action_noise"] = action_noise_metadata
        if isinstance(dagger_record, dict):
            extra_debug.update(
                {
                    "dagger_failure_type": dagger_record.get("failure_type"),
                    "dagger_correction_weight": dagger_record.get("correction_weight"),
                    "dagger_intervene_flags": dagger_record.get("intervene_flags"),
                    "dagger_loss_weights": dagger_record.get("loss_weights"),
                    "dagger_teacher_actions_discrete": dagger_record.get("teacher_actions_discrete"),
                    "dagger_execute_teacher_actions": dagger_record.get("execute_teacher_actions"),
                    "dagger_teacher_action_chunk": dagger_record.get("teacher_action_chunk"),
                    "dagger_oracle_goal_gps": dagger_record.get("oracle_goal_gps"),
                    "dagger_oracle_goal_progress_index": dagger_record.get("oracle_goal_progress_index"),
                    "dagger_final_actions_discrete": [int(a) for a in actions_list],
                    "dagger_correction_applied": bool(
                        float(dagger_record.get("correction_weight", 0.0) or 0.0) > 0.0
                    ),
                }
            )
        else:
            extra_debug["dagger_final_actions_discrete"] = [int(a) for a in actions_list]
            extra_debug["dagger_correction_applied"] = False
        save_inference_snapshot(
            generator_pil_list=debug_snapshot_payload["generator_pil_list"],
            understander_pil_list=debug_snapshot_payload["understander_pil_list"],
            current_view_pil_list=debug_snapshot_payload["current_view_pil_list"],
            current_view_names=debug_snapshot_payload["current_view_names"],
            pred_traj_4d=debug_snapshot_payload["pred_traj_4d"],
            actions_list=actions_list,
            instruction=debug_snapshot_payload["instruction"],
            base_dir=debug_snapshot_payload["base_dir"],
            folder_name=debug_snapshot_payload["folder_name"],
            current_state=debug_snapshot_payload["current_state"],
            vlm_goal_pos=debug_snapshot_payload["vlm_goal_pos"],
            model_output_text=debug_snapshot_payload["model_output_text"],
            cumulative_positions=debug_snapshot_payload["cumulative_positions"],
            hist_abs=debug_snapshot_payload["hist_abs"],
            hist_token_text=debug_snapshot_payload["hist_token_text"],
            positive_yaw_action=debug_snapshot_payload["positive_yaw_action"],
            extra_debug=extra_debug,
        )

def record_explain_capture_stage(
    ctx: Mapping[str, Any],
    *,
    dagger_record: dict[str, Any] | None,
    response_extra: dict[str, Any],
) -> None:
    act_call_index = ctx["act_call_index"]
    action_input = ctx["action_input"]
    actions_list = ctx["actions_list"]
    current_global = ctx["current_global"]
    current_state = ctx["current_state"]
    debug_base_dir = ctx["debug_base_dir"]
    discrete_head_action = ctx["discrete_head_action"]
    discrete_head_probs = ctx["discrete_head_probs"]
    dist_sum_meters = ctx["dist_sum_meters"]
    explain_capture_this_step = ctx["explain_capture_this_step"]
    explain_rng_state_before_action = ctx["explain_rng_state_before_action"]
    formatted_texts = ctx["formatted_texts"]
    generator_images = ctx["generator_images"]
    geometry_token_spans = ctx["geometry_token_spans"]
    high_policy_output = ctx["high_policy_output"]
    hist_abs_path = ctx["hist_abs_path"]
    hist_token_text = ctx["hist_token_text"]
    history_scheduler_debug = ctx["history_scheduler_debug"]
    image_frames = ctx["image_frames"]
    move_dist = ctx["move_dist"]
    past_actions_t = ctx["past_actions_t"]
    planner_actions = ctx["planner_actions"]
    policy_call = ctx["policy_call"]
    pp_trajectory_4d_discrete = ctx["pp_trajectory_4d_discrete"]
    pred_endpoint_dist_m = ctx["pred_endpoint_dist_m"]
    prepared_action_noise = ctx["prepared_action_noise"]
    prompt_payload = ctx["prompt_payload"]
    raw_text = ctx["raw_text"]
    recon_traj_4d = ctx["recon_traj_4d"]
    recon_traj_4d_discrete = ctx["recon_traj_4d_discrete"]
    result = ctx["result"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    sim_obs = ctx["sim_obs"]
    snapshot_folder_name = ctx["snapshot_folder_name"]
    state_norm_debug = ctx["state_norm_debug"]
    step_id_for_stop = ctx["step_id_for_stop"]
    stop_endpoint_threshold_m = ctx["stop_endpoint_threshold_m"]
    stop_endpoint_threshold_source = ctx["stop_endpoint_threshold_source"]
    stop_gate_debug = ctx["stop_gate_debug"]
    stop_reason = ctx["stop_reason"]
    summary_active_after_step = ctx["summary_active_after_step"]
    summary_blocked_this_step = ctx["summary_blocked_this_step"]
    summary_generated_this_step = ctx["summary_generated_this_step"]
    summary_used_this_step = ctx["summary_used_this_step"]
    understander_indices = ctx["understander_indices"]
    visual_memory_inputs = ctx["visual_memory_inputs"]
    vlm_goal_pos = ctx["vlm_goal_pos"]
    vlm_inputs = ctx["vlm_inputs"]
    vm_frame_gaps_t = ctx["vm_frame_gaps_t"]
    vm_pose_delta_t = ctx["vm_pose_delta_t"]

    if explain_capture_this_step:
        try:
            decision_payload = {
                "actions": [int(a) for a in actions_list],
                "response_extra": response_extra,
                "raw_text": raw_text,
                "stop_reason": stop_reason,
                "stop_gate": stop_gate_debug,
                "stop_endpoint_threshold_m": float(stop_endpoint_threshold_m),
                "stop_endpoint_threshold_source": stop_endpoint_threshold_source,
                "pred_endpoint_dist_m": pred_endpoint_dist_m,
                "vlm_goal_pos": vlm_goal_pos,
                "dist_sum_meters": dist_sum_meters,
                "physical_move_m": float(move_dist),
                "stagnation_count": int(runtime.episode_state.consecutive_state_stagnation_count),
                "small_movement_count": int(runtime.episode_state.consecutive_small_movement_count),
                "state_global_raw": np.asarray(current_global).reshape(-1)[:4]
                if current_global is not None
                else None,
                "state_rel_raw": np.asarray(current_state).reshape(-1)[:4],
                "state_norm": state_norm_debug,
                "recon_traj_4d": recon_traj_4d,
                "recon_traj_4d_discrete": recon_traj_4d_discrete,
                "pp_trajectory_4d_discrete": pp_trajectory_4d_discrete,
                "planner_actions_discrete": [int(a) for a in planner_actions or []],
                "discrete_head_action": discrete_head_action,
                "discrete_head_probs": discrete_head_probs,
                "summary_used_this_step": summary_used_this_step,
                "summary_generated_this_step": summary_generated_this_step,
                "summary_active_after_step": summary_active_after_step,
                "summary_blocked_this_step": summary_blocked_this_step,
                "history_scheduler": history_scheduler_debug,
                "understander_indices": np.asarray(understander_indices, dtype=np.int64),
                "high_policy_debug": getattr(high_policy_output, "debug", {})
                if high_policy_output is not None
                else {},
                "dagger_record": dagger_record,
            }
            explain_dir = dump_realworld_explain_step(
                model=self.model,
                processor=self.processor,
                config=self.explain_config,
                debug_base_dir=debug_base_dir,
                folder_name=snapshot_folder_name,
                sim_obs=sim_obs,
                step_id=step_id_for_stop,
                act_call_index=act_call_index,
                num_inference_steps=self.config.num_inference_steps,
                action_dim=self.config.action_dim,
                result=result,
                vlm_inputs=vlm_inputs,
                visual_memory_inputs=visual_memory_inputs,
                action_input=action_input,
                past_actions_t=past_actions_t,
                hist_abs_path=hist_abs_path,
                hist_token_text=hist_token_text,
                vm_pose_delta_t=vm_pose_delta_t,
                vm_frame_gaps_t=vm_frame_gaps_t,
                geometry_token_spans=geometry_token_spans,
                generator_images=generator_images,
                pil_videos=[to_pil_safe(frame) for frame in image_frames],
                formatted_prompt=formatted_texts[0] if formatted_texts else "",
                prompt_payload=prompt_payload,
                decision_payload=decision_payload,
                initial_noise=prepared_action_noise.initial_noise,
                rng_state_before_action=explain_rng_state_before_action,
                generator_memory_context_factory=(
                    policy_memory_replay_factory(
                        self.model,
                        policy_call.input_state,
                        action_dim=self.config.action_dim,
                        memory_bypass=policy_call.kwargs["memory_bypass"],
                    )
                    if policy_call.enabled
                    else None
                ),
                logger=self.logger,
            )
            if explain_dir is not None:
                response_extra["explain_dir"] = str(explain_dir)
                self.logger.info("Realworld explain dump saved: %s", explain_dir)
        except Exception as exc:
            self.logger.warning("Realworld explain dump failed: %s", exc)
