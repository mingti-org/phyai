from __future__ import annotations

from typing import Any, Mapping

import torch
from enactive.core.prompt.markers import cognitive_map_token_spans_from_inputs, geometry_token_spans_from_inputs


def extract_action_pred_full(result: Mapping[str, Any] | None) -> Any:
    """Return the full padded action tensor when modern Enactive models expose it."""
    if result is None:
        return None
    action_pred_full = result.get("action_pred_full")
    if action_pred_full is not None:
        return action_pred_full
    return result.get("action_pred")


def run_policy_inference(
    rt,
    cfg,
    prompt_mod,
    batch,
    vlm_inputs,
    visual_memory_inputs,
    visual_modes,
    *,
    generator_images,
    action_input,
    generator_state,
    understander_state,
    batch_size,
    num_inference_steps,
    action_dim,
    normalizer=None,
):
    """Assemble the same model conditioning for single and batched evaluation."""
    device = rt.device
    prompt_input_ids = batch.get("prompt_input_ids")
    if prompt_input_ids is not None:
        prompt_input_ids = prompt_input_ids[:batch_size].to(device)
    prompt_attention_mask = batch.get("prompt_attention_mask")
    if prompt_attention_mask is not None:
        prompt_attention_mask = prompt_attention_mask[:batch_size].to(device)

    stream_capabilities = rt.model.get_stream_capabilities() if hasattr(rt.model, "get_stream_capabilities") else None
    if (
        stream_capabilities is not None
        and stream_capabilities.understanding_prompt_sync_required
        and rt.generator_prompt_only
    ):
        prompt_input_ids = vlm_inputs["input_ids"]
        prompt_attention_mask = vlm_inputs["attention_mask"]

    vm_pose_delta = batch.get("visual_memory_pose_delta")
    vm_frame_gaps = batch.get("visual_memory_frame_gaps")
    if isinstance(vm_pose_delta, torch.Tensor):
        vm_pose_delta = vm_pose_delta[:batch_size].to(device)
    if isinstance(vm_frame_gaps, torch.Tensor):
        vm_frame_gaps = vm_frame_gaps[:batch_size].to(device)
    geom_pixels = batch.get("geometry_memory_pixel_values")
    geom_pose_delta = batch.get("geometry_memory_pose_delta")
    geom_frame_gaps = batch.get("geometry_memory_frame_gaps")
    if isinstance(geom_pixels, torch.Tensor):
        geom_pixels = geom_pixels[:batch_size].to(device)
    if isinstance(geom_pose_delta, torch.Tensor):
        geom_pose_delta = geom_pose_delta[:batch_size].to(device)
    if isinstance(geom_frame_gaps, torch.Tensor):
        geom_frame_gaps = geom_frame_gaps[:batch_size].to(device)
    geometry_token_spans = (
        geometry_token_spans_from_inputs(
            prompt_mod,
            rt.processor.tokenizer,
            vlm_inputs["input_ids"],
            device=device,
        )
        if visual_modes.geometry_memory_enabled
        else None
    )
    cognitive_map_token_spans = (
        cognitive_map_token_spans_from_inputs(
            prompt_mod,
            rt.processor.tokenizer,
            vlm_inputs["input_ids"],
            device=device,
        )
        if visual_modes.cognitive_map_enabled
        else None
    )

    extra_generator_kwargs = (
        stream_capabilities.filter_generator_sampling_kwargs(
            {
                "num_samples": int(cfg.get("pi_num_samples", 1)),
                "smooth_sigma": float(cfg.get("pi_smooth_sigma", 0.0)),
                "chunk_ensemble": int(cfg.get("pi_chunk_ensemble", 1)),
                "act_lambda": float(cfg.get("pi_act_lambda", 0.1)),
            }
        )
        if stream_capabilities is not None
        else {}
    )

    result = rt.model.get_action(
        input_ids=vlm_inputs["input_ids"],
        attention_mask=vlm_inputs["attention_mask"],
        prompt_input_ids=prompt_input_ids,
        prompt_attention_mask=prompt_attention_mask,
        pixel_values=vlm_inputs.get("pixel_values"),
        image_grid_thw=vlm_inputs.get("image_grid_thw"),
        pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
        video_grid_thw=vlm_inputs.get("video_grid_thw"),
        visual_memory_pixel_values_videos=visual_memory_inputs.get("pixel_values_videos"),
        visual_memory_video_grid_thw=visual_memory_inputs.get("video_grid_thw"),
        visual_memory_pose_delta=vm_pose_delta,
        visual_memory_frame_gaps=vm_frame_gaps,
        geometry_memory_pixel_values=geom_pixels,
        geometry_memory_pose_delta=geom_pose_delta,
        geometry_memory_frame_gaps=geom_frame_gaps,
        geometry_token_spans=geometry_token_spans,
        prompt_geometry_token_spans=geometry_token_spans,
        cognitive_map_token_spans=cognitive_map_token_spans,
        prompt_cognitive_map_token_spans=cognitive_map_token_spans,
        generator_images=generator_images,
        action_input=action_input,
        past_actions=(action_input.get("past_actions") if rt.model.get_action_tokenizer() is not None else None),
        generator_state=generator_state,
        understander_state=understander_state,
        num_inference_steps=num_inference_steps,
        action_dim=action_dim,
        inject_rel_pose_generator=rt.inject_rel_pose_generator,
        normalizer=normalizer if normalizer is not None else rt.normalizer,
        logger=rt.logger,
        generator_prompt_only=rt.generator_prompt_only,
        infer_generate=rt.infer_generate,
        **extra_generator_kwargs,
    )
    return result
