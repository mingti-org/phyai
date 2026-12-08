"""Four-stage pipeline implementation for NavigationPolicyHandler._act_impl."""

from __future__ import annotations
import json
from collections.abc import Mapping
import torch
import numpy as np
from enactive.core.common.spatial_sampling import history_max_transitions
from enactive.core.common.image_processing import call_processor_on_device, resize_uint8_image, to_image_tensor
from fastapi import HTTPException
from pathlib import Path
from typing import Any
from enactive.core.config.visual_memory import validate_visual_history_views
from enactive.core.common.action_chunking import (
    resolve_action_prefix_request,
    validate_rtc_response_horizons,
)
from enactive.runtime.inference.navigation.action_execution import (
    build_model_action_plan,
    build_simulator_action_plan,
    select_continuous_action_response,
    trajectory_endpoint_requests_stop,
)
from enactive.core.common.policy_protocol import navigation_stop_policy
from enactive.runtime.inference.navigation.action_history_tokens import (
    canonicalize_hist_actions_like_training,
    format_hist_token_debug,
    interpolate_hist_actions_like_training,
    past_actions_to_hist_abs,
)
from enactive.runtime.inference.common.action_noise import prepare_action_noise, resolve_rollout_index
from enactive.runtime.inference.navigation.high_policy_text import extract_high_policy_text_fields
from enactive.runtime.inference.navigation.goal_text import parse_online_local_goal
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes
from enactive.modeling.models.common.state_input import resolve_understander_state_prompt_dims, uses_und_state
from enactive.core.prompt.state import format_understander_state_prompt
from enactive.core.prompt.markers import cognitive_map_token_spans_from_inputs, geometry_token_spans_from_inputs
from enactive.runtime.inference.navigation.summary_memory import is_completion_summary
from enactive.runtime.inference.navigation.stop_gate import apply_stop_gate
from enactive.runtime.inference.navigation.high_policy.schedule import (
    high_policy_requests_stop,
    high_policy_schedule_decision,
)
from enactive.runtime.inference.navigation.inputs import materialize_sim_inputs
from enactive.runtime.inference.navigation.observation_runtime import update_episode_observation
from enactive.runtime.inference.navigation.prompting import compose_prompt_context
from enactive.runtime.inference.navigation.request_protocol import (
    SimulatorRequestPreparationError,
    prepare_simulator_request,
    resolve_request_stop_gate,
)
from enactive.runtime.inference.navigation.dagger_wire import (
    DAGGER_CONTEXT_CACHE_KEY,
    active_dagger_context,
    build_dagger_execution,
    materialize_dagger_metrics,
)
from enactive.runtime.inference.common.stateful_policy import (
    pop_stateful_policy_candidate,
    prepare_stateful_policy_call,
)
from enactive.runtime.inference.navigation.segment_lifecycle import (
    classify_low_policy_segment_outcome,
    mark_segment_outcome,
    resolve_segment_schedule,
)
from enactive.runtime.inference.navigation.visual import collect_current_view_rgbs
from enactive.core.common.artifacts import artifact_id_from_mapping, episode_artifact_relative_path
from enactive.runtime.protocol import SimulatorActionPlan
from enactive.runtime.inference.navigation.act_stages import (
    run_high_policy_stage,
    build_debug_snapshot_stage,
    observe_dagger_stage,
    persist_debug_snapshot_stage,
    record_explain_capture_stage,
)


async def prepare_act_context_stage(ctx: dict[str, Any]) -> dict[str, Any] | None:
    debug_base_dir = ctx["debug_base_dir"]
    req_data = ctx["req_data"]
    request = ctx["request"]
    runtime = ctx["runtime"]
    self = ctx["self"]

    try:
        prepared_request = prepare_simulator_request(
            req_data, simulator=runtime.simulator, high_policy_scheduler=self.config.high_policy.scheduler
        )
        try:
            (step_stop_gate_config, stop_endpoint_threshold_m, stop_endpoint_threshold_source) = (
                resolve_request_stop_gate(
                    prepared_request.sim_obs,
                    base_config=self.stop_gate_config,
                    scheduler=self.config.high_policy.scheduler,
                )
            )
        except ValueError as exc:
            raise SimulatorRequestPreparationError(
                str(exc), action_transport=prepared_request.action_transport
            ) from exc
    except SimulatorRequestPreparationError as exc:
        self.logger.error(f"Failed to prepare simulator request: {exc}")
        response = {"error": str(exc), "action_transport": exc.action_transport}
        self.request_recorder.record(req_data, [], "parse_error", response=response)
        raise HTTPException(
            status_code=422, detail={"error": str(exc), "action_transport": exc.action_transport}
        ) from exc
    action_transport = prepared_request.action_transport
    sim_obs = prepared_request.sim_obs
    if isinstance(sim_obs.raw.get("rgb_views"), dict):
        try:
            validate_visual_history_views(
                self.config.visual_memory_config,
                current_views=tuple(sim_obs.rgb_views),
                history_views=("front",),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    (action_chunking, rtc_strategy, rtc_prefix) = resolve_action_prefix_request(
        sim_obs.raw, self._runtime_metadata()
    )
    request_action_execute_horizon = request.state.action_execute_horizon
    dagger_context = active_dagger_context(runtime.reference_cache)
    if dagger_context is not None:
        metrics = sim_obs.raw.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        sim_obs.raw["metrics"] = materialize_dagger_metrics(metrics, context=dagger_context)
    reported_executed_actions = prepared_request.reported_executed_actions
    debug_base_dir = sim_obs.debug_output_path or debug_base_dir
    normalizer = request.state.normalizer
    if self.task_normalizers is not None:
        task = normalizer.selection.navigation_task
        if runtime.normalization_task is not None and task != runtime.normalization_task:
            raise HTTPException(status_code=422, detail="navigation_task cannot change within an episode")
    if self.config.save_server_debug:
        debug_base_dir.mkdir(parents=True, exist_ok=True)
    await self._maybe_reset_episode(runtime, sim_obs, debug_base_dir)
    if self.task_normalizers is not None:
        runtime.normalization_task = task
    if dagger_context is not None:
        runtime.reference_cache[DAGGER_CONTEXT_CACHE_KEY] = dagger_context
    if stop_endpoint_threshold_source != "env_default":
        self.logger.info(
            "Per-request STOP endpoint threshold: %.3fm (source=%s)",
            stop_endpoint_threshold_m,
            stop_endpoint_threshold_source,
        )
    replan_control = self._handle_replan_control(runtime, req_data, sim_obs, action_transport=action_transport)
    if replan_control.early_response is not None:
        request.state.enactive_policy_state_candidate = replan_control.policy_state_candidate
        return replan_control.early_response
    replan_ack_token = replan_control.ack_token
    reuse_segment_observation = replan_control.reuse_observation
    (selected_understander_sampling, initial_history_scheduler_debug) = self._select_history_sampling(
        runtime, sim_obs
    )
    observation_runtime = update_episode_observation(
        sim_obs,
        episode_state=runtime.episode_state,
        selected_understander_sampling=selected_understander_sampling,
        history_scheduler_debug=initial_history_scheduler_debug,
        reuse_observation=reuse_segment_observation,
        reported_executed_actions=reported_executed_actions,
        logger=self.logger,
    )
    history_append = observation_runtime.history_append
    raw_rgb_np = observation_runtime.raw_rgb_np
    instruction = observation_runtime.instruction
    obs = observation_runtime.obs
    history_scheduler_debug = observation_runtime.history_scheduler_debug
    step_id_for_stop = observation_runtime.step_id
    current_state = observation_runtime.current_state
    current_global = observation_runtime.current_global
    planner_selected_history_indices = observation_runtime.selected_history_indices
    current_xy = observation_runtime.current_xy
    move_dist = observation_runtime.move_dist
    current_view_rgbs = collect_current_view_rgbs(
        sim_obs,
        raw_rgb_np,
        view_names=tuple((str(view) for view in getattr(self.prompt_module, "CURRENT_VIEW_NAMES", ()) or ())),
        logger=self.logger,
    )
    if not reuse_segment_observation:
        (gt_path_error_m, gt_progress_index) = self._gt_path_error_and_progress(runtime, current_xy, sim_obs)
        gt_path_error_delta_m = self._update_gt_divergence_state(
            runtime, gt_path_error_m, runtime.episode_state.last_executed_actions
        )
    else:
        move_dist = 0.0
        gt_path_error_m = runtime.episode_state.last_gt_path_error_m
        gt_progress_index = runtime.episode_state.gt_progress_index
        gt_path_error_delta_m = None
    self.logger.info(
        "Physical Move: %.4fm, Stagnation Count: %d, GT path err=%s delta=%s progress=%s div_count=%d tail=%s",
        move_dist,
        runtime.episode_state.consecutive_state_stagnation_count,
        f"{gt_path_error_m:.3f}" if gt_path_error_m is not None else "n/a",
        f"{gt_path_error_delta_m:+.3f}" if gt_path_error_delta_m is not None else "n/a",
        gt_progress_index if gt_progress_index is not None else "n/a",
        runtime.episode_state.consecutive_gt_divergence_count,
        runtime.episode_state.divergent_action_tail,
    )
    segment_outcome_payload: dict = {}
    if self.config.high_policy.scheduler == "segment":
        observed_segment_event = self._segment_terminal_event_from_observation(
            sim_obs, runtime.episode_state.high_policy_segment.active_segment_id
        )
        if observed_segment_event is not None:
            mark_segment_outcome(
                runtime.episode_state.high_policy_segment,
                status=observed_segment_event["status"],
                reason=observed_segment_event["reason"],
                source=observed_segment_event["source"],
                step_id=step_id_for_stop,
                metadata=observed_segment_event.get("metadata"),
            )
        resolve_segment_schedule(
            runtime.episode_state.high_policy_segment,
            max_action_calls=self.config.high_policy.segment_max_action_calls,
            stagnation_action_calls=self.config.high_policy.segment_stagnation_action_calls,
            step_id=step_id_for_stop,
        )
        if runtime.episode_state.high_policy_segment.pending_outcome is not None:
            segment_outcome_payload = {
                **runtime.episode_state.high_policy_segment.pending_outcome.to_dict(),
                "event_id": runtime.episode_state.high_policy_segment.replan_token,
            }
    high_policy_output = runtime.episode_state.last_high_policy_output
    act_call_index = int(runtime.episode_state.act_call_index)
    last_planner_call = runtime.episode_state.last_high_policy_act_call
    current_step_id_int = None if step_id_for_stop is None else int(step_id_for_stop)
    (high_policy_due, high_policy_schedule_debug) = high_policy_schedule_decision(
        scheduler=self.config.high_policy.scheduler,
        step_id=current_step_id_int,
        last_env_step=runtime.episode_state.last_high_policy_env_step,
        every_n_env_steps=self.config.high_policy.every_n_env_steps,
        act_call_index=act_call_index,
        last_act_call=last_planner_call,
        every_n_act_calls=self.config.high_policy.every_n_act_calls,
        has_output=high_policy_output is not None,
        segment_active=runtime.episode_state.high_policy_segment.active,
        segment_outcome=runtime.episode_state.high_policy_segment.pending_outcome,
    )
    should_run_high_policy = runtime.high_policy_state is not None and high_policy_due
    _stage_out = await run_high_policy_stage({
        "act_call_index": act_call_index,
        "current_global": current_global,
        "current_state": current_state,
        "current_step_id_int": current_step_id_int,
        "current_view_rgbs": current_view_rgbs,
        "debug_base_dir": debug_base_dir,
        "gt_path_error_delta_m": gt_path_error_delta_m,
        "gt_path_error_m": gt_path_error_m,
        "gt_progress_index": gt_progress_index,
        "high_policy_output": high_policy_output,
        "high_policy_schedule_debug": high_policy_schedule_debug,
        "history_scheduler_debug": history_scheduler_debug,
        "instruction": instruction,
        "move_dist": move_dist,
        "obs": obs,
        "planner_selected_history_indices": planner_selected_history_indices,
        "raw_rgb_np": raw_rgb_np,
        "req_data": req_data,
        "replan_ack_token": replan_ack_token,
        "request_action_execute_horizon": request_action_execute_horizon,
        "runtime": runtime,
        "segment_outcome_payload": segment_outcome_payload,
        "selected_understander_sampling": selected_understander_sampling,
        "self": self,
        "should_run_high_policy": should_run_high_policy,
        "sim_obs": sim_obs,
        "step_id_for_stop": step_id_for_stop,
    })
    high_policy_output = _stage_out["high_policy_output"]
    if (
        replan_ack_token
        and runtime.episode_state.high_policy_replan.is_inflight(replan_ack_token)
        and (runtime.episode_state.high_policy_replan.prepared_for(replan_ack_token) is None)
    ):
        request.state.replan_retry_token = replan_ack_token
        request.state.replan_retry_snapshot = runtime.episode_state.snapshot_replan_retry_state()
    if (
        self.config.high_policy.scheduler == "segment"
        and bool(getattr(high_policy_output, "enabled", False))
        and (not runtime.episode_state.high_policy_segment.active)
        and (not runtime.episode_state.high_policy_segment.awaiting_replan)
    ):
        raise HTTPException(
            status_code=502, detail="enabled segment high-policy output did not provide a valid segment_id"
        )
    if (
        self.config.high_policy.scheduler == "segment"
        and runtime.episode_state.high_policy_segment.awaiting_replan
    ):
        action_plan = self._segment_replan_action_plan(
            runtime.episode_state.high_policy_segment, action_transport=action_transport
        )
        response = self._finalize_action_response(
            runtime, req_data, action_plan, actions=[], record_label="high_policy_replan_pending"
        )
        self.logger.info(
            "Segment=%s remains complete but no valid next segment is available; returning control-only replan",
            runtime.episode_state.high_policy_segment.active_segment_id,
        )
        return response
    (selected_understander_sampling, final_history_scheduler_debug) = self._select_history_sampling(
        runtime, sim_obs
    )
    history_scheduler_debug = {
        **final_history_scheduler_debug,
        "client_history_samples": history_append.history_scheduler_debug.get("client_history_samples", 0),
        "appended_history_frames": history_append.history_scheduler_debug.get("appended_history_frames", 0),
        "history_buffer_frames": history_append.history_scheduler_debug.get("history_buffer_frames", 0),
    }
    sim_inputs = materialize_sim_inputs(
        history_append,
        history=runtime.episode_state.history,
        cfg=self.config,
        device=self.device,
        dtype=self.dtype,
        uses_generator_images=self.uses_generator_images,
        selected_understander_sampling=selected_understander_sampling,
        history_scheduler_debug=history_scheduler_debug,
        logger=self.logger,
    )
    runtime.episode_state.history_scheduler_last_debug = sim_inputs.history_scheduler_debug
    generator_images = sim_inputs.generator_images
    action_input = sim_inputs.action_input
    action_state_source = sim_inputs.action_state_source
    action_state_raw = sim_inputs.action_state_raw
    image_frames = sim_inputs.image_frames
    history_scheduler_debug = sim_inputs.history_scheduler_debug
    understander_indices = runtime.episode_state.history.get_understander_indices()
    runtime.episode_state.act_call_index += 1
    gt_oracle_response = self._eval_gt_low_policy_response(
        runtime, current_xy, sim_obs, gt_progress_index, action_transport=action_transport
    )
    if gt_oracle_response is not None:
        actions_list = [int(a) for a in gt_oracle_response.pop("actions", [])]
        wants_stop = bool(gt_oracle_response.pop("stop"))
        self.logger.info(
            "GT oracle low-policy mode: actions=%s response=%s high_policy_hint=%r",
            actions_list,
            gt_oracle_response,
            getattr(high_policy_output, "route_hint", "") if high_policy_output is not None else "",
        )
        runtime.episode_state.last_executed_actions = actions_list
        gt_segment_dispatches_motion = bool(
            self.config.high_policy.scheduler == "segment"
            and runtime.episode_state.high_policy_segment.active
            and (not wants_stop)
            and (
                any((int(action) != 0 for action in actions_list))
                or gt_oracle_response.get("oracle_goal_gps") is not None
            )
        )
        if gt_segment_dispatches_motion:
            self._annotate_segment_motion_response(
                runtime.episode_state.high_policy_segment, gt_oracle_response, episode_id=sim_obs.episode_id
            )
        action_plan = SimulatorActionPlan(
            wants_stop=wants_stop,
            discrete_actions=actions_list,
            action_transport=action_transport,
            extra=gt_oracle_response,
        )
        if replan_ack_token:
            runtime.episode_state.high_policy_replan.prepare(
                replan_ack_token,
                action_plan,
                segment_commit="motion" if gt_segment_dispatches_motion else "none",
                step_id=step_id_for_stop,
            )
        return self._finalize_action_response(
            runtime,
            req_data,
            action_plan,
            actions=actions_list,
            record_label="eval_gt_low_policy",
            replan_ack_token=replan_ack_token,
            segment_commit="motion" if gt_segment_dispatches_motion else "none",
            step_id=step_id_for_stop,
        )
    ctx["act_call_index"] = act_call_index
    ctx["action_chunking"] = action_chunking
    ctx["action_input"] = action_input
    ctx["action_state_raw"] = action_state_raw
    ctx["action_state_source"] = action_state_source
    ctx["action_transport"] = action_transport
    ctx["current_global"] = current_global
    ctx["current_state"] = current_state
    ctx["current_view_rgbs"] = current_view_rgbs
    ctx["debug_base_dir"] = debug_base_dir
    ctx["generator_images"] = generator_images
    ctx["gt_path_error_delta_m"] = gt_path_error_delta_m
    ctx["gt_path_error_m"] = gt_path_error_m
    ctx["gt_progress_index"] = gt_progress_index
    ctx["high_policy_output"] = high_policy_output
    ctx["high_policy_schedule_debug"] = high_policy_schedule_debug
    ctx["history_scheduler_debug"] = history_scheduler_debug
    ctx["image_frames"] = image_frames
    ctx["instruction"] = instruction
    ctx["move_dist"] = move_dist
    ctx["normalizer"] = normalizer
    ctx["obs"] = obs
    ctx["prepared_request"] = prepared_request
    ctx["raw_rgb_np"] = raw_rgb_np
    ctx["replan_ack_token"] = replan_ack_token
    ctx["request_action_execute_horizon"] = request_action_execute_horizon
    ctx["rtc_prefix"] = rtc_prefix
    ctx["rtc_strategy"] = rtc_strategy
    ctx["sim_obs"] = sim_obs
    ctx["step_id_for_stop"] = step_id_for_stop
    ctx["step_stop_gate_config"] = step_stop_gate_config
    ctx["stop_endpoint_threshold_m"] = stop_endpoint_threshold_m
    ctx["stop_endpoint_threshold_source"] = stop_endpoint_threshold_source
    ctx["understander_indices"] = understander_indices
    return None


def run_model_inference_stage(ctx: dict[str, Any]) -> None:
    act_call_index = ctx["act_call_index"]
    action_input = ctx["action_input"]
    action_state_raw = ctx["action_state_raw"]
    action_state_source = ctx["action_state_source"]
    current_global = ctx["current_global"]
    current_view_rgbs = ctx["current_view_rgbs"]
    debug_base_dir = ctx["debug_base_dir"]
    generator_images = ctx["generator_images"]
    high_policy_output = ctx["high_policy_output"]
    high_policy_schedule_debug = ctx["high_policy_schedule_debug"]
    history_scheduler_debug = ctx["history_scheduler_debug"]
    image_frames = ctx["image_frames"]
    instruction = ctx["instruction"]
    normalizer = ctx["normalizer"]
    obs = ctx["obs"]
    req_data = ctx["req_data"]
    request = ctx["request"]
    rtc_prefix = ctx["rtc_prefix"]
    rtc_strategy = ctx["rtc_strategy"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    sim_obs = ctx["sim_obs"]
    step_id_for_stop = ctx["step_id_for_stop"]
    understander_indices = ctx["understander_indices"]

    action_input = normalizer.normalize_action_input(action_input)
    action_input["state"] = action_input["state"].to(dtype=self.dtype)
    rtc_prefix_length = 0
    encoded_action_prefix = None
    if rtc_prefix is not None:
        encoded_action_prefix = self.model.encode_policy_action_prefix(
            rtc_prefix, device=torch.device(self.device), normalizer=normalizer
        )
        rtc_prefix_length = int(rtc_prefix.shape[0])
    state_norm_debug = action_input["state"][0, 0, :4].detach().cpu().float().numpy()
    self.logger.info(
        "Action state input: source=%s raw=%s normalized=%s",
        action_state_source,
        np.asarray(action_state_raw).reshape(-1)[:4].tolist(),
        state_norm_debug.tolist(),
    )
    if current_global is not None:
        generator_state_for_injection = torch.as_tensor(
            current_global, device=self.device, dtype=self.dtype
        ).reshape(1, -1)
        understander_state_for_injection = generator_state_for_injection
    else:
        generator_state_for_injection = None
        understander_state_for_injection = None
    num_understander_frames = len(image_frames)
    current_view_names = tuple((str(v) for v in getattr(self.prompt_module, "CURRENT_VIEW_NAMES", ()) or ()))
    current_view_images = None
    if current_view_names:
        current_view_images = [
            resize_uint8_image(
                to_image_tensor(current_view_rgbs[name], device=self.device),
                (self.config.understander_image_height, self.config.understander_image_width),
            )
            for name in current_view_names
        ]
    summary_used_this_step = self._active_summary_for_prompt(runtime, obs, instruction, step_id_for_stop)
    summary_blocked_for_prompt = bool(
        self.enable_summary
        and self.config.summary_mode == "no_completion"
        and runtime.episode_state.last_summary
        and (not summary_used_this_step)
        and is_completion_summary(runtime.episode_state.last_summary)
    )
    summary_ctx = self.format_summary_context(summary_used_this_step) if self.enable_summary else ""
    state_prompt_ctx = ""
    prompt_state = None
    if uses_und_state(self.config.state_input_mode):
        state_prompt_dims = resolve_understander_state_prompt_dims(self.model)
        prompt_state = action_input["state"][0, -1, :state_prompt_dims]
        state_prompt_ctx = format_understander_state_prompt(
            self.prompt_module,
            prompt_state,
            dims=state_prompt_dims,
        )
        if state_prompt_ctx:
            summary_ctx = f"{summary_ctx}\n\n{state_prompt_ctx}"
    prompt_context = compose_prompt_context(
        instruction,
        summary_ctx,
        high_policy_output,
        instruction_mode=self.config.high_policy.instruction_mode,
        prompt_target_mode=self.config.high_policy.prompt_target_mode,
        prompt_style=self.config.high_policy.prompt_style,
    )
    effective_instruction = prompt_context.effective_instruction
    summary_ctx = prompt_context.summary_context
    high_policy_prompt_ctx = prompt_context.high_policy_context
    visual_modes = resolve_visual_memory_modes(
        getattr(self.model, "config", None), num_understander_frames=num_understander_frames
    )
    conversation_base = []
    formatted_texts = []
    processor_images = []
    processor_videos = []

    def _build_default_online_inputs():
        nonlocal conversation_base, formatted_texts, processor_images, processor_videos
        rendered = self.prompt_adapter.render_sample(
            processor=self.processor,
            instruction=effective_instruction,
            frames=image_frames,
            use_video_mode=visual_modes.use_video_mode,
            current_image_only=visual_modes.use_video_vit_memory or visual_modes.geometry_current_image_only,
            state=prompt_state,
            summary_context=summary_ctx,
            geometry_tokens_enabled=visual_modes.geometry_memory_enabled,
            cognitive_map_tokens_enabled=visual_modes.cognitive_map_enabled,
            sub_mode=self.context_sub_mode,
            current_view_images=current_view_images,
            current_view_names=current_view_names,
            inference=True,
        )
        conversation_base = rendered.conversation or []
        formatted_texts = [rendered.prompt_text]
        processor_images = rendered.images
        processor_videos = rendered.videos
        if processor_videos:
            inputs = call_processor_on_device(
                self.processor,
                device=self.device,
                text=formatted_texts,
                images=[processor_images] if processor_images else None,
                videos=processor_videos,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=self.prompt_adapter.processor_add_special_tokens,
            )
        else:
            inputs = call_processor_on_device(
                self.processor,
                device=self.device,
                text=formatted_texts,
                images=[processor_images] if processor_images else None,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=self.prompt_adapter.processor_add_special_tokens,
            )
        inputs = {key: value.to(self.device) for (key, value) in inputs.items()}
        memory_inputs = {}
        if visual_modes.use_video_vit_memory:
            memory_inputs = call_processor_on_device(
                self.processor,
                device=self.device,
                text=[""],
                videos=[image_frames],
                return_tensors="pt",
                padding=True,
            )
            memory_inputs = {key: value.to(self.device) for (key, value) in memory_inputs.items()}
        return (inputs, memory_inputs, visual_modes)

    recipe_images = current_view_images or image_frames
    (vlm_inputs, visual_memory_inputs, visual_modes) = self.prompt_adapter.build_inference_inputs(
        default_builder=_build_default_online_inputs,
        processor=self.processor,
        instructions=[effective_instruction],
        batch_images=[recipe_images],
        states=[action_input["state"][0, -1]],
        device=self.device,
        visual_modes=visual_modes,
        formatted_texts=formatted_texts,
        sub_mode=self.context_sub_mode,
    )
    (rollout_index, rollout_index_source) = resolve_rollout_index(req_data, getattr(sim_obs, "raw", None))
    prepared_action_noise = prepare_action_noise(
        model=self.model,
        action_input=action_input,
        mode=self.config.action_noise_mode,
        base_seed=self.config.action_noise_seed,
        namespace=self.config.action_noise_namespace,
        simulator=runtime.simulator.name,
        task_type=getattr(sim_obs, "task_type", ""),
        split=getattr(sim_obs, "split", ""),
        episode_id=getattr(sim_obs, "episode_id", ""),
        scene_id=getattr(sim_obs, "scene_id", ""),
        rollout_index=rollout_index,
        rollout_index_source=rollout_index_source,
        decision_index=act_call_index,
        environment_step=step_id_for_stop,
        std=self.config.action_noise_std,
    )
    action_noise_metadata = prepared_action_noise.metadata
    self.logger.info(
        "Action noise: mode=%s seed=%s hash=%s rollout=%d decision=%d step=%s",
        action_noise_metadata.get("effective_mode"),
        action_noise_metadata.get("seed", "n/a"),
        action_noise_metadata.get("initial_noise_sha256", "n/a"),
        rollout_index,
        act_call_index,
        step_id_for_stop,
    )
    snapshot_relative_path = episode_artifact_relative_path(
        task_type=getattr(sim_obs, "task_type", ""),
        split=getattr(sim_obs, "split", ""),
        episode_id=sim_obs.episode_id,
        instruction=instruction,
        backend=runtime.simulator.name,
        artifact_id=artifact_id_from_mapping(getattr(sim_obs, "raw", None)),
    )
    snapshot_folder_name = str(snapshot_relative_path) if snapshot_relative_path is not None else None
    prompt_payload = {
        "instruction": effective_instruction,
        "original_instruction": instruction,
        "high_policy_instruction_mode": self.config.high_policy.instruction_mode,
        "summary_context": summary_ctx,
        "state_prompt_context": state_prompt_ctx,
        "high_policy_context": high_policy_prompt_ctx,
        "high_policy_debug": getattr(high_policy_output, "debug", {}) if high_policy_output is not None else {},
        "high_policy_schedule": high_policy_schedule_debug,
        "history_scheduler": history_scheduler_debug,
        "num_understander_frames": int(num_understander_frames),
        "current_view_names": list(current_view_names if current_view_images else ()),
        "current_view_count": int(len(current_view_images or [])),
        "processor_image_count": int(len(processor_images or [])),
        "processor_video_count": int(len(processor_videos or [])),
        "image_grid_thw_rows": int(vlm_inputs["image_grid_thw"].shape[0])
        if "image_grid_thw" in vlm_inputs
        else 0,
        "video_grid_thw_rows": int(vlm_inputs["video_grid_thw"].shape[0])
        if "video_grid_thw" in vlm_inputs
        else 0,
        "step_id": int(step_id_for_stop or 0),
        "episode_id": getattr(sim_obs, "episode_id", ""),
        "scene_id": getattr(sim_obs, "scene_id", ""),
        "task_type": getattr(sim_obs, "task_type", ""),
        "split": getattr(sim_obs, "split", ""),
        "artifact_folder": snapshot_folder_name,
        "action_noise": action_noise_metadata,
        "conversation": conversation_base or None,
    }
    if self.config.save_server_debug and debug_base_dir is not None:
        prompt_base_dir = Path(debug_base_dir)
        if snapshot_folder_name:
            prompt_base_dir = prompt_base_dir / snapshot_folder_name
        prompt_dir = prompt_base_dir / "enactive_prompts" / f"step_{step_id_for_stop or 0:05d}"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / "enactive_formatted_prompt.txt").write_text(
            formatted_texts[0] if formatted_texts else "", encoding="utf-8"
        )
        (prompt_dir / "enactive_prompt_payload.json").write_text(
            json.dumps(prompt_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    geometry_token_spans = (
        geometry_token_spans_from_inputs(
            self.prompt_module,
            self.processor.tokenizer,
            vlm_inputs["input_ids"],
            device=self.device,
            context="sim",
        )
        if visual_modes.geometry_memory_enabled
        else None
    )
    cognitive_map_token_spans = (
        cognitive_map_token_spans_from_inputs(
            self.prompt_module,
            self.processor.tokenizer,
            vlm_inputs["input_ids"],
            device=self.device,
            context="sim",
        )
        if visual_modes.cognitive_map_enabled
        else None
    )
    geometry_memory_pixel_values = None
    if visual_modes.geometry_memory_enabled and num_understander_frames >= 1:
        geometry_memory_pixel_values = torch.stack(image_frames, dim=0).unsqueeze(0)
    if self.config.canonical_history_target_path_length_m is not None:
        past_actions_key_np = runtime.episode_state.history.get_past_actions_for_distance_np(
            self.config.canonical_history_target_path_length_m,
            max_actions=history_max_transitions(self.config.canonical_sampling_rule),
        )
        hist_source = f"canonical_distance_{self.config.canonical_history_target_path_length_m:.3f}m"
    else:
        past_actions_key_np = runtime.episode_state.history.get_past_actions_np(
            k=self.config.hist_key_action_horizon
        )
        hist_source = f"fixed_key_{self.config.hist_key_action_horizon}"
    past_actions_key_t = torch.from_numpy(past_actions_key_np).to(dtype=torch.float32)
    if self.config.canonical_history_target_path_length_m is not None:
        past_actions_interp_t = canonicalize_hist_actions_like_training(
            past_actions_key_t,
            target_horizon=self.config.hist_token_horizon,
            target_path_length_m=self.config.canonical_history_target_path_length_m,
            sampling_rule=self.config.canonical_sampling_rule,
        )
    else:
        past_actions_interp_t = interpolate_hist_actions_like_training(
            past_actions_key_t, target_horizon=self.config.hist_token_horizon
        )
    past_actions_t = past_actions_interp_t.unsqueeze(0).to(device=self.device, dtype=torch.float32)
    hist_abs_path = past_actions_to_hist_abs(past_actions_t)
    hist_token_input_t = (
        past_actions_t if not self.config.disable_past_actions and self.action_tokenizer_available else None
    )
    if self.config.disable_past_actions:
        hist_token_text = "History action tokens disabled by ENACTIVE_SIM_DISABLE_PAST_ACTIONS=1"
        self.logger.info(hist_token_text)
    elif not self.action_tokenizer_available:
        hist_token_text = "History action tokens unavailable because no action tokenizer is loaded"
    else:
        hist_token_text = format_hist_token_debug(
            self.model,
            self.processor.tokenizer,
            past_actions_t,
            history_action_bounds=getattr(normalizer, "history_action_bounds", None),
        )
        if hist_token_text:
            self.logger.info("Hist tokens injected:\n%s", hist_token_text)
    try:
        understander_states_xyzyaw = runtime.episode_state.history.get_understander_states_xyzyaw(
            understander_indices
        )
        _vm_pose_delta_np = runtime.episode_state.history.get_understander_pose_deltas(understander_indices)
        _vm_frame_gaps_np = runtime.episode_state.history.get_understander_frame_gaps(understander_indices)
        if _vm_pose_delta_np is None or _vm_pose_delta_np.size == 0:
            vm_pose_delta_t = None
        else:
            vm_pose_delta_t = torch.from_numpy(_vm_pose_delta_np).float().unsqueeze(0).to(self.device)
        if _vm_frame_gaps_np is None or _vm_frame_gaps_np.size == 0:
            vm_frame_gaps_t = None
        else:
            vm_frame_gaps_t = torch.from_numpy(_vm_frame_gaps_np).long().unsqueeze(0).to(self.device)
    except Exception:
        understander_states_xyzyaw = np.zeros((0, 4), dtype=np.float32)
        vm_pose_delta_t = None
        vm_frame_gaps_t = None
    explain_capture_this_step = self.explain_config.should_capture(step_id_for_stop, act_call_index)
    explain_rng_state_before_action = None
    if explain_capture_this_step:
        explain_rng_state_before_action = {
            "cpu": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
    policy_call = prepare_stateful_policy_call(
        model=self.model,
        capabilities=self.stream_capabilities,
        current_state=runtime.policy_state,
        memory_mode=self.config.policy_memory_mode,
        batch_size=1,
        device=self.device,
    )
    with (
        torch.no_grad(),
        torch.autocast(
            device_type=torch.device(self.device).type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ),
    ):
        result = self.model.get_action(
            input_ids=vlm_inputs.get("input_ids"),
            attention_mask=vlm_inputs.get("attention_mask"),
            prompt_input_ids=vlm_inputs.get("input_ids"),
            prompt_attention_mask=vlm_inputs.get("attention_mask"),
            pixel_values=vlm_inputs.get("pixel_values"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            visual_memory_pixel_values_videos=visual_memory_inputs.get("pixel_values_videos"),
            visual_memory_video_grid_thw=visual_memory_inputs.get("video_grid_thw"),
            visual_memory_pose_delta=vm_pose_delta_t,
            visual_memory_frame_gaps=vm_frame_gaps_t,
            geometry_memory_pixel_values=geometry_memory_pixel_values,
            geometry_memory_pose_delta=vm_pose_delta_t,
            geometry_memory_frame_gaps=vm_frame_gaps_t,
            geometry_token_spans=geometry_token_spans,
            prompt_geometry_token_spans=geometry_token_spans,
            cognitive_map_token_spans=cognitive_map_token_spans,
            prompt_cognitive_map_token_spans=cognitive_map_token_spans,
            generator_images=generator_images,
            action_input=action_input,
            initial_noise=prepared_action_noise.initial_noise,
            generator_state=generator_state_for_injection,
            understander_state=understander_state_for_injection,
            num_inference_steps=self.config.num_inference_steps,
            action_dim=self.config.action_dim,
            inject_rel_pose_generator=self.inject_rel_pose_generator,
            normalizer=normalizer,
            logger=self.logger,
            past_actions=hist_token_input_t,
            generator_prompt_only=self.generator_prompt_only,
            infer_generate=self.infer_generate,
            return_intermediates=explain_capture_this_step,
            action_prefix=encoded_action_prefix,
            action_prefix_length=rtc_prefix_length if encoded_action_prefix is not None else None,
            action_prefix_strategy=rtc_strategy,
            **policy_call.kwargs,
        )
    request.state.enactive_policy_state_candidate = pop_stateful_policy_candidate(result, policy_call)
    raw_text = str(result.get("raw_text") or "")
    self.logger.info(f"Model Output Text: {raw_text}")
    ctx["action_input"] = action_input
    ctx["action_noise_metadata"] = action_noise_metadata
    ctx["current_view_images"] = current_view_images
    ctx["current_view_names"] = current_view_names
    ctx["effective_instruction"] = effective_instruction
    ctx["explain_capture_this_step"] = explain_capture_this_step
    ctx["explain_rng_state_before_action"] = explain_rng_state_before_action
    ctx["formatted_texts"] = formatted_texts
    ctx["geometry_token_spans"] = geometry_token_spans
    ctx["high_policy_prompt_ctx"] = high_policy_prompt_ctx
    ctx["hist_abs_path"] = hist_abs_path
    ctx["hist_source"] = hist_source
    ctx["hist_token_text"] = hist_token_text
    ctx["past_actions_interp_t"] = past_actions_interp_t
    ctx["past_actions_key_np"] = past_actions_key_np
    ctx["past_actions_t"] = past_actions_t
    ctx["policy_call"] = policy_call
    ctx["prepared_action_noise"] = prepared_action_noise
    ctx["prompt_payload"] = prompt_payload
    ctx["raw_text"] = raw_text
    ctx["result"] = result
    ctx["rtc_prefix_length"] = rtc_prefix_length
    ctx["snapshot_folder_name"] = snapshot_folder_name
    ctx["state_norm_debug"] = state_norm_debug
    ctx["state_prompt_ctx"] = state_prompt_ctx
    ctx["summary_blocked_for_prompt"] = summary_blocked_for_prompt
    ctx["summary_used_this_step"] = summary_used_this_step
    ctx["understander_states_xyzyaw"] = understander_states_xyzyaw
    ctx["visual_memory_inputs"] = visual_memory_inputs
    ctx["vlm_inputs"] = vlm_inputs
    ctx["vm_frame_gaps_t"] = vm_frame_gaps_t
    ctx["vm_pose_delta_t"] = vm_pose_delta_t
    return None


def postprocess_actions_stage(ctx: dict[str, Any]) -> dict[str, Any] | None:
    action_transport = ctx["action_transport"]
    debug_base_dir = ctx["debug_base_dir"]
    high_policy_output = ctx["high_policy_output"]
    normalizer = ctx["normalizer"]
    prepared_request = ctx["prepared_request"]
    raw_text = ctx["raw_text"]
    replan_ack_token = ctx["replan_ack_token"]
    req_data = ctx["req_data"]
    request = ctx["request"]
    request_action_execute_horizon = ctx["request_action_execute_horizon"]
    result = ctx["result"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    sim_obs = ctx["sim_obs"]
    step_id_for_stop = ctx["step_id_for_stop"]
    step_stop_gate_config = ctx["step_stop_gate_config"]
    stop_endpoint_threshold_m = ctx["stop_endpoint_threshold_m"]
    summary_blocked_for_prompt = ctx["summary_blocked_for_prompt"]
    summary_used_this_step = ctx["summary_used_this_step"]
    vlm_inputs = ctx["vlm_inputs"]

    action_pred_full_for_debug = result.get("action_pred_full")
    if action_pred_full_for_debug is not None:
        action_pred_valid_for_debug = result.get("action_pred")
        self.logger.debug(
            "Action tensor contract: full padded shape=%s, valid action shape=%s",
            tuple(action_pred_full_for_debug.shape),
            tuple(action_pred_valid_for_debug.shape) if action_pred_valid_for_debug is not None else None,
        )
    (generated_enactive_instruction, generated_high_state) = extract_high_policy_text_fields(raw_text)
    if self.enable_summary and generated_high_state:
        runtime.episode_state.last_summary = generated_high_state
        runtime.episode_state.summary_parse_source_last_step = "high_policy_state"
        runtime.episode_state.summary_raw_generated_last_step = raw_text
        runtime.episode_state.summary_blocked_last_step = False
        summary_generated_this_step = generated_high_state
        self.logger.info("Updated carry-forward HIGH_STATE: %s", generated_high_state[:240])
    else:
        summary_generated_this_step = (
            self._update_carry_forward_summary(runtime, vlm_inputs) if self.enable_summary else None
        )
    summary_generation_blocked_this_step = bool(runtime.episode_state.summary_blocked_last_step)
    summary_blocked_this_step = bool(summary_blocked_for_prompt or summary_generation_blocked_this_step)
    summary_active_after_step = runtime.episode_state.last_summary if self.enable_summary else ""
    parsed_local_goal = parse_online_local_goal(raw_text) if raw_text.strip() else None
    vlm_goal_pos = parsed_local_goal.xy if parsed_local_goal is not None else None
    dist_sum_meters = parsed_local_goal.manhattan_xy_m if parsed_local_goal is not None else 0.0
    if parsed_local_goal is not None:
        if dist_sum_meters < 0.25:
            runtime.episode_state.consecutive_small_movement_count += 1
        else:
            runtime.episode_state.consecutive_small_movement_count = 0
        self.logger.info(
            "Parsed Goal: fwd=%sm, lat=%sm, dir=%s, sum=%.3fm",
            vlm_goal_pos[0],
            vlm_goal_pos[1],
            parsed_local_goal.lateral_direction,
            dist_sum_meters,
        )
        if self.config.save_server_debug:
            vlm_poses_file = debug_base_dir / "vlm_poses.csv"
            if not vlm_poses_file.exists():
                with open(vlm_poses_file, "w") as f:
                    f.write("forward,lat,up\n")
            with open(vlm_poses_file, "a") as f:
                f.write(f"{vlm_goal_pos[0]},{vlm_goal_pos[1]},{parsed_local_goal.up_m}\n")
    stop_reason = "none"
    pred_endpoint_dist_m = None
    pred_endpoint_yaw_deg = None
    model_action_plan = None
    model_action_chunk = None
    recon_traj_4d = None
    recon_traj_4d_discrete = None
    pp_trajectory_4d_discrete = None
    planner_actions = None
    discrete_head_action = None
    discrete_head_probs = None
    action_pred_norm_debug = None
    action_pred_denorm_debug = None
    action_pred = result.get("action_pred")
    if action_pred is not None:
        action_pred_4d = action_pred[..., :4]
        action_pred_denorm = normalizer.denormalize_action_pred(action_pred_4d)
        action_pred_norm_debug = action_pred_4d[0].detach().float().cpu().numpy()
        action_pred_denorm_debug = action_pred_denorm[0].detach().float().cpu().numpy()
        model_action_plan = build_model_action_plan(
            action_pred_denorm_debug,
            trajectory_representation=self.config.trajectory_representation,
            nominal_execute_horizon=request_action_execute_horizon,
            single_step_student=runtime.collector.config.enabled
            and runtime.collector.config.single_step_student
            and not prepared_request.native_step_student,
        )
        model_action_chunk = model_action_plan.full_chunk
        recon_traj_4d = model_action_plan.full_trajectory
        recon_traj_4d_discrete = model_action_plan.planning_trajectory
        start_pose = np.zeros((1, 4), dtype=np.float32)
        pp_trajectory_4d_discrete = np.concatenate([start_pose, recon_traj_4d_discrete], axis=0)
        pred_endpoint_dist_m = float(np.linalg.norm(pp_trajectory_4d_discrete[-1, :2]))
        pred_endpoint_yaw_deg = float(pp_trajectory_4d_discrete[-1, 3])
        self.logger.info("Reconstructed Trajectory EndPose: " + f"{pp_trajectory_4d_discrete[-1].tolist()}")
        self.logger.info(
            "Action plan: model_horizon=%d nominal_execute_horizon=%d student_execute_horizon=%d transport=%s",
            len(model_action_plan.full_chunk),
            model_action_plan.nominal_execute_horizon,
            model_action_plan.student_execute_horizon,
            action_transport,
        )
    discrete_action_pred = result.get("discrete_action_pred")
    if discrete_action_pred is not None:
        try:
            discrete_head_action = int(torch.as_tensor(discrete_action_pred).reshape(-1)[0].item())
        except Exception:
            discrete_head_action = None
    discrete_action_logits = result.get("discrete_action_logits")
    if discrete_action_logits is not None:
        try:
            discrete_head_probs = (
                torch.softmax(torch.as_tensor(discrete_action_logits).float(), dim=-1)
                .reshape(-1)
                .detach()
                .cpu()
                .tolist()
            )
        except Exception:
            discrete_head_probs = None
    is_high_policy_stop = high_policy_requests_stop(high_policy_output)
    proposed_wants_stop: bool | None = None
    if is_high_policy_stop:
        stop_reason = "high_policy_stop"
        actions_list = []
        proposed_wants_stop = True
        self.logger.info("Decision: STOP proposed by high policy; applying normal stop gate")
    elif action_pred is None:
        self.logger.warning("No action_pred found, defaulting to STOP")
        stop_reason = "no_action_pred"
        actions_list = []
        proposed_wants_stop = True
    else:
        (stop_yaw_tolerance, preserve_net_yaw) = navigation_stop_policy(sim_obs.raw)
        if trajectory_endpoint_requests_stop(
            pred_endpoint_dist_m,
            pred_endpoint_yaw_deg,
            threshold_m=stop_endpoint_threshold_m,
            motion_yaw_tolerance_deg=stop_yaw_tolerance,
            preserve_net_yaw=preserve_net_yaw,
        ):
            stop_reason = "trajectory_endpoint_reached"
            actions_list = []
            proposed_wants_stop = True
        else:
            stop_reason = "trajectory_follow"
            actions_list = []
            proposed_wants_stop = False
    if (
        self.config.high_policy.scheduler == "segment"
        and runtime.episode_state.high_policy_segment.active
        and (not is_high_policy_stop)
    ):
        segment_stop_predicted = bool(proposed_wants_stop is True)
        segment_terminal = classify_low_policy_segment_outcome(
            stop_reason, segment_stop_predicted, pred_endpoint_dist_m, stop_endpoint_threshold_m
        )
        if segment_terminal is not None:
            outcome = mark_segment_outcome(
                runtime.episode_state.high_policy_segment,
                status=segment_terminal["status"],
                reason=segment_terminal["reason"],
                source=segment_terminal["source"],
                step_id=step_id_for_stop,
                metadata={
                    "low_policy_stop_reason": stop_reason,
                    "pred_endpoint_dist_m": pred_endpoint_dist_m,
                    "endpoint_threshold_m": float(stop_endpoint_threshold_m),
                },
            )
            if outcome is not None:
                action_plan = self._segment_replan_action_plan(
                    runtime.episode_state.high_policy_segment, action_transport=action_transport
                )
                if replan_ack_token:
                    runtime.episode_state.high_policy_replan.prepare(
                        replan_ack_token,
                        action_plan,
                        policy_state_candidate=request.state.enactive_policy_state_candidate,
                    )
                response = self._finalize_action_response(
                    runtime,
                    req_data,
                    action_plan,
                    actions=[],
                    record_label=raw_text,
                    replan_ack_token=replan_ack_token,
                )
                self.logger.info(
                    "Low policy ended segment=%s status=%s reason=%s; returning control-only replan token=%s",
                    outcome.segment_id,
                    outcome.status,
                    outcome.reason,
                    runtime.episode_state.high_policy_segment.replan_token,
                )
                return response
    (actions_list, stop_gate_debug) = apply_stop_gate(
        actions_list,
        state=runtime.episode_state,
        config=step_stop_gate_config,
        stop_reason=stop_reason,
        step_id=step_id_for_stop,
        pred_endpoint_dist_m=pred_endpoint_dist_m,
        summary_used=summary_used_this_step,
        summary_active_after_step=summary_active_after_step,
        wants_stop=proposed_wants_stop,
    )
    student_wants_stop = bool(stop_gate_debug.get("stop_allowed"))
    if not student_wants_stop and model_action_chunk is None:
        student_wants_stop = True
        stop_reason = f"{stop_reason}_forced_stop_no_continuous_fallback"
        stop_gate_debug.update(
            {
                "stop_predicted": True,
                "stop_allowed": True,
                "stop_blocked": False,
                "stop_blocked_reason": "",
                "planner_final_actions": [],
                "forced_stop_reason": "no_continuous_action_fallback",
            }
        )
        self.logger.warning("STOP gate had no continuous action fallback; forcing an explicit STOP")
    actions_list = []
    if stop_gate_debug.get("stop_blocked"):
        self.logger.info(
            "Stop gate blocked STOP (%s); final actions=%s",
            stop_gate_debug.get("stop_blocked_reason", ""),
            actions_list,
        )
    should_save_server_debug = (
        self.config.save_server_debug
        and recon_traj_4d_discrete is not None
        and (
            step_id_for_stop is None
            or step_id_for_stop == 0
            or step_id_for_stop % self.config.server_debug_every_n == 0
            or student_wants_stop
        )
    )
    ctx["action_pred_denorm_debug"] = action_pred_denorm_debug
    ctx["action_pred_norm_debug"] = action_pred_norm_debug
    ctx["actions_list"] = actions_list
    ctx["discrete_head_action"] = discrete_head_action
    ctx["discrete_head_probs"] = discrete_head_probs
    ctx["dist_sum_meters"] = dist_sum_meters
    ctx["generated_enactive_instruction"] = generated_enactive_instruction
    ctx["generated_high_state"] = generated_high_state
    ctx["is_high_policy_stop"] = is_high_policy_stop
    ctx["model_action_chunk"] = model_action_chunk
    ctx["model_action_plan"] = model_action_plan
    ctx["planner_actions"] = planner_actions
    ctx["pp_trajectory_4d_discrete"] = pp_trajectory_4d_discrete
    ctx["pred_endpoint_dist_m"] = pred_endpoint_dist_m
    ctx["recon_traj_4d"] = recon_traj_4d
    ctx["recon_traj_4d_discrete"] = recon_traj_4d_discrete
    ctx["should_save_server_debug"] = should_save_server_debug
    ctx["stop_gate_debug"] = stop_gate_debug
    ctx["stop_reason"] = stop_reason
    ctx["student_wants_stop"] = student_wants_stop
    ctx["summary_active_after_step"] = summary_active_after_step
    ctx["summary_blocked_this_step"] = summary_blocked_this_step
    ctx["summary_generated_this_step"] = summary_generated_this_step
    ctx["summary_generation_blocked_this_step"] = summary_generation_blocked_this_step
    ctx["vlm_goal_pos"] = vlm_goal_pos
    return None


def finalize_act_response_stage(ctx: Mapping[str, Any]) -> dict[str, Any]:
    action_transport = ctx["action_transport"]
    actions_list = ctx["actions_list"]
    is_high_policy_stop = ctx["is_high_policy_stop"]
    model_action_chunk = ctx["model_action_chunk"]
    model_action_plan = ctx["model_action_plan"]
    pred_endpoint_dist_m = ctx["pred_endpoint_dist_m"]
    raw_text = ctx["raw_text"]
    replan_ack_token = ctx["replan_ack_token"]
    req_data = ctx["req_data"]
    request = ctx["request"]
    request_action_execute_horizon = ctx["request_action_execute_horizon"]
    rtc_prefix_length = ctx["rtc_prefix_length"]
    runtime = ctx["runtime"]
    self = ctx["self"]
    sim_obs = ctx["sim_obs"]
    step_id_for_stop = ctx["step_id_for_stop"]
    stop_endpoint_threshold_m = ctx["stop_endpoint_threshold_m"]
    stop_gate_debug = ctx["stop_gate_debug"]
    stop_reason = ctx["stop_reason"]
    student_wants_stop = ctx["student_wants_stop"]

    debug_snapshot_payload = build_debug_snapshot_stage(ctx) if ctx["should_save_server_debug"] else None
    dagger_record, response_extra = observe_dagger_stage(ctx)
    execute_teacher = bool(isinstance(dagger_record, dict) and dagger_record.get("execute_teacher", False))
    if isinstance(dagger_record, dict):
        response_extra["dagger_execute_teacher"] = execute_teacher
    final_wants_stop = (
        bool(dagger_record["teacher_wants_stop"])
        if execute_teacher and isinstance(dagger_record, dict)
        else student_wants_stop
    )
    dagger_context = active_dagger_context(runtime.reference_cache)
    if dagger_context is not None:
        response_extra["dagger_execution"] = build_dagger_execution(
            dagger_record, wants_stop=final_wants_stop, reference_length=len(dagger_context.reference_path_gps)
        )
    if (
        self.config.high_policy.scheduler == "segment"
        and runtime.episode_state.high_policy_segment.active
        and (not is_high_policy_stop)
        and final_wants_stop
    ):
        final_segment_stop_reason = (
            "progress_force_stop" if bool(stop_gate_debug.get("progress_force_stop")) else stop_reason
        )
        segment_terminal = classify_low_policy_segment_outcome(
            final_segment_stop_reason, True, pred_endpoint_dist_m, stop_endpoint_threshold_m
        ) or {"status": "completed", "reason": "low_policy_stop", "source": "low_policy"}
        outcome = mark_segment_outcome(
            runtime.episode_state.high_policy_segment,
            status=segment_terminal["status"],
            reason=segment_terminal["reason"],
            source=segment_terminal["source"],
            step_id=step_id_for_stop,
            metadata={
                "low_policy_stop_reason": final_segment_stop_reason,
                "pred_endpoint_dist_m": pred_endpoint_dist_m,
                "endpoint_threshold_m": float(stop_endpoint_threshold_m),
                "stop_gate": dict(stop_gate_debug),
            },
        )
        if outcome is not None:
            action_plan = self._segment_replan_action_plan(
                runtime.episode_state.high_policy_segment, action_transport=action_transport
            )
            if replan_ack_token:
                runtime.episode_state.high_policy_replan.prepare(
                    replan_ack_token,
                    action_plan,
                    policy_state_candidate=request.state.enactive_policy_state_candidate,
                )
            response = self._finalize_action_response(
                runtime,
                req_data,
                action_plan,
                actions=[],
                record_label=raw_text,
                replan_ack_token=replan_ack_token,
            )
            self.logger.info(
                "Final STOP gate ended segment=%s status=%s reason=%s; returning control-only replan token=%s",
                outcome.segment_id,
                outcome.status,
                final_segment_stop_reason,
                runtime.episode_state.high_policy_segment.replan_token,
            )
            return response
    continuous_selection = select_continuous_action_response(
        enabled=action_transport == "chunk",
        model_action_chunk=model_action_chunk,
        trajectory_representation=self.config.trajectory_representation,
        low_policy_mode=self.config.low_policy_mode,
        student_execute_horizon=model_action_plan.student_execute_horizon
        if model_action_plan is not None
        else request_action_execute_horizon,
        nominal_execute_horizon=model_action_plan.nominal_execute_horizon
        if model_action_plan is not None
        else request_action_execute_horizon,
        wants_stop=final_wants_stop,
        dagger_record=dagger_record,
    )
    if continuous_selection.execute_horizon is not None:
        response_extra["action_execute_horizon"] = int(continuous_selection.execute_horizon)
    if rtc_prefix_length > 0 and continuous_selection.chunk is not None:
        response_horizon = int(np.asarray(continuous_selection.chunk).shape[0])
        response_execute = int(continuous_selection.execute_horizon or 0)
        validate_rtc_response_horizons(
            prefix_length=rtc_prefix_length, execute_horizon=response_execute, action_horizon=response_horizon
        )
    persist_debug_snapshot_stage(
        debug_snapshot_payload,
        action_noise_metadata=ctx["action_noise_metadata"],
        actions_list=actions_list,
        dagger_record=dagger_record,
    )
    self.logger.info(f"Out | Actions Seq: {actions_list} | Goal: '{raw_text}'\n")
    runtime.episode_state.last_executed_actions = [int(a) for a in actions_list]
    response_extra["stop"] = bool(final_wants_stop)
    record_explain_capture_stage(ctx, dagger_record=dagger_record, response_extra=response_extra)
    response_extra.pop("stop", None)
    segment_dispatches_motion = bool(
        self.config.high_policy.scheduler == "segment"
        and runtime.episode_state.high_policy_segment.active
        and (not final_wants_stop)
        and (
            any((int(action) != 0 for action in actions_list))
            or (continuous_selection.chunk is not None and np.asarray(continuous_selection.chunk).size > 0)
            or response_extra.get("oracle_goal_gps") is not None
        )
    )
    if segment_dispatches_motion:
        self._annotate_segment_motion_response(
            runtime.episode_state.high_policy_segment, response_extra, episode_id=sim_obs.episode_id
        )
    action_plan = build_simulator_action_plan(
        action_transport=action_transport,
        wants_stop=final_wants_stop,
        discrete_actions=[int(action) for action in actions_list],
        continuous_selection=continuous_selection,
        extra=response_extra,
    )
    resets_segment = bool(
        self.config.high_policy.scheduler == "segment" and final_wants_stop and is_high_policy_stop
    )
    if replan_ack_token:
        runtime.episode_state.high_policy_replan.prepare(
            replan_ack_token,
            action_plan,
            segment_commit="reset" if resets_segment else "motion" if segment_dispatches_motion else "none",
            step_id=step_id_for_stop,
            policy_state_candidate=request.state.enactive_policy_state_candidate,
        )
    return self._finalize_action_response(
        runtime,
        req_data,
        action_plan,
        actions=actions_list,
        record_label=raw_text,
        replan_ack_token=replan_ack_token,
        segment_commit="reset" if resets_segment else "motion" if segment_dispatches_motion else "none",
        step_id=step_id_for_stop,
    )
