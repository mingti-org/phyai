"""Per-sample MoT forward loop extracted from video_action_flow/runtime.py."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from enactive.modeling.models.layerwise.video_action_flow.sequence_packer import (
    pack_single_sample,
)


def run_mot_batch_loop(state_bag: dict[str, Any]) -> dict[str, Any]:
    """Execute the per-sample MoT forward/loss accumulation loop."""
    from enactive.modeling.models.layerwise.video_action_flow import runtime as _rt

    action_mask = state_bag["action_mask"]
    actions = state_bag["actions"]
    attention_mask = state_bag["attention_mask"]
    batch_size = state_bag["batch_size"]
    cognitive_visual_features = state_bag["cognitive_visual_features"]
    compute_lm_loss = state_bag["compute_lm_loss"]
    condition_frame_mask = state_bag["condition_frame_mask"]
    device = state_bag["device"]
    discrete_action_loss_count = state_bag["discrete_action_loss_count"]
    discrete_action_target = state_bag["discrete_action_target"]
    discrete_classifier = state_bag["discrete_classifier"]
    dtype = state_bag["dtype"]
    enable_ki = state_bag["enable_ki"]
    image_grid_thw = state_bag["image_grid_thw"]
    input_ids = state_bag["input_ids"]
    inputs = state_bag["inputs"]
    latent_actions = state_bag["latent_actions"]
    lm_labels_out = state_bag["lm_labels_out"]
    lm_logits_out = state_bag["lm_logits_out"]
    lm_sample_counts = state_bag["lm_sample_counts"]
    lm_sample_sums = state_bag["lm_sample_sums"]
    manipulation_action_mask = state_bag["manipulation_action_mask"]
    manipulation_actions = state_bag["manipulation_actions"]
    memory_candidates = state_bag["memory_candidates"]
    mobility_action_mask = state_bag["mobility_action_mask"]
    mobility_actions = state_bag["mobility_actions"]
    model = state_bag["model"]
    native_position_ids = state_bag["native_position_ids"]
    pixel_values = state_bag["pixel_values"]
    pixel_values_videos = state_bag["pixel_values_videos"]
    prepared_lm_labels = state_bag["prepared_lm_labels"]
    return_lm_logits = state_bag["return_lm_logits"]
    return_lm_statistics = state_bag["return_lm_statistics"]
    sample_action_losses = state_bag["sample_action_losses"]
    sample_total_losses = state_bag["sample_total_losses"]
    state = state_bag["state"]
    stream_loss_totals = state_bag["stream_loss_totals"]
    supplied_noise = state_bag["supplied_noise"]
    supplied_time = state_bag["supplied_time"]
    supplied_video_noise = state_bag["supplied_video_noise"]
    token_type_ids = state_bag["token_type_ids"]
    total_discrete_action_loss = state_bag["total_discrete_action_loss"]
    total_discrete_action_raw_loss = state_bag["total_discrete_action_raw_loss"]
    total_lm_count = state_bag["total_lm_count"]
    total_lm_sum = state_bag["total_lm_sum"]
    total_vision_loss = state_bag["total_vision_loss"]
    und_ar_mask = state_bag["und_ar_mask"]
    use_action_factorization = state_bag["use_action_factorization"]
    use_dream_forcing = state_bag["use_dream_forcing"]
    use_latent_action = state_bag["use_latent_action"]
    video_grid_thw = state_bag["video_grid_thw"]
    video_latents = state_bag["video_latents"]
    visual_memory_frame_gaps = state_bag["visual_memory_frame_gaps"]
    visual_memory_global_step = state_bag["visual_memory_global_step"]
    visual_memory_image_counts_per_sample = state_bag["visual_memory_image_counts_per_sample"]
    visual_memory_pixel_values_videos = state_bag["visual_memory_pixel_values_videos"]
    visual_memory_pose_delta = state_bag["visual_memory_pose_delta"]
    visual_memory_video_grid_thw = state_bag["visual_memory_video_grid_thw"]

    # Bind runtime-owned helper callables used inside the loop
    _ACTION_STREAMS = _rt._ACTION_STREAMS
    _action_stream_flow_loss = _rt._action_stream_flow_loss
    _action_stream_forward_kwargs = _rt._action_stream_forward_kwargs
    _action_stream_timesteps = _rt._action_stream_timesteps
    _batch_tensor_row = _rt._batch_tensor_row
    _dreamed_sequence_tokens = _rt._dreamed_sequence_tokens
    _dreamed_vision_latents = _rt._dreamed_vision_latents
    _filled_steps = _rt._filled_steps
    _forward_training_tokens = _rt._forward_training_tokens
    _grid_slice = _rt._grid_slice
    _packer_attention_mask_kwargs = _rt._packer_attention_mask_kwargs
    _prepare_memory_conditioning = _rt._prepare_memory_conditioning
    _split_factorized_actions = _rt._split_factorized_actions
    _visual_values_slice = _rt._visual_values_slice
    _memory_context = _rt._memory_context
    _sequence_row = _rt._sequence_row
    _optional_sample_tensor = _rt._optional_sample_tensor

    for batch_index in range(batch_size):
        memory_context = _memory_context(model, inputs, index=batch_index,
                                         create_graph=bool(inputs.get("memory_create_graph", torch.is_grad_enabled())))
        sample_aux_loss = video_latents.new_zeros(())
        sample_action_loss = video_latents.new_zeros(())
        v = video_latents[batch_index : batch_index + 1]
        a = actions[batch_index]
        latent_a = latent_actions[batch_index] if latent_actions is not None else None
        mobility_a = mobility_actions[batch_index] if mobility_actions is not None else None
        manipulation_a = manipulation_actions[batch_index] if manipulation_actions is not None else None
        mobility_mask = mobility_action_mask[batch_index] if mobility_action_mask is not None else None
        manipulation_mask = manipulation_action_mask[batch_index] if manipulation_action_mask is not None else None
        ids = _sequence_row(input_ids, batch_index, batch_size)
        pad_mask = _sequence_row(attention_mask, batch_index, batch_size)
        ar_mask = _optional_sample_tensor(und_ar_mask, batch_index, batch_size)
        sample_token_types = _optional_sample_tensor(token_type_ids, batch_index, batch_size)
        sample_position_ids = None
        if native_position_ids is not None:
            sample_position_ids = native_position_ids[:, batch_index : batch_index + 1] if native_position_ids.ndim == 3 else _optional_sample_tensor(native_position_ids, batch_index, batch_size)
        video_thw, video_start, video_end = _grid_slice(video_grid_thw, counts=None, batch_index=batch_index, batch_size=batch_size)
        video_pv = _visual_values_slice(pixel_values_videos, full_grid=video_grid_thw, grid_start=video_start, grid_end=video_end, batch_index=batch_index, batch_size=batch_size)
        thw, image_grid_start, image_grid_end = _grid_slice(
            image_grid_thw,
            counts=visual_memory_image_counts_per_sample,
            batch_index=batch_index,
            batch_size=batch_size,
        )
        pv = _visual_values_slice(
            pixel_values,
            full_grid=image_grid_thw,
            grid_start=image_grid_start,
            grid_end=image_grid_end,
            batch_index=batch_index,
            batch_size=batch_size,
        )
        vm_counts_sample = _batch_tensor_row(visual_memory_image_counts_per_sample, batch_index, batch_size)
        memory_sample_indices = inputs.get("visual_memory_sample_indices")
        memory_index, memory_batch_size = batch_index, batch_size
        if memory_sample_indices is not None:
            selected = (memory_sample_indices == batch_index).nonzero(as_tuple=True)[0]
            if selected.numel() > 1:
                raise ValueError("Video/action history requires one memory camera group per sample")
            memory_index = int(selected[0]) if selected.numel() else None
            memory_batch_size = memory_sample_indices.numel()
        vm_grid = vm_pixels = vm_views = None
        if memory_index is not None:
            vm_grid, vm_grid_start, vm_grid_end = _grid_slice(
                visual_memory_video_grid_thw, counts=None,
                batch_index=memory_index, batch_size=memory_batch_size,
            )
            vm_pixels = _visual_values_slice(
                visual_memory_pixel_values_videos, full_grid=visual_memory_video_grid_thw,
                grid_start=vm_grid_start, grid_end=vm_grid_end,
                batch_index=memory_index, batch_size=memory_batch_size, preserve_batch=True,
            )
            vm_views = _batch_tensor_row(inputs.get("visual_memory_view_indices"), memory_index, memory_batch_size)
        lm_labels = prepared_lm_labels[batch_index] if compute_lm_loss else None
        discrete_target = _batch_tensor_row(discrete_action_target, batch_index, batch_size)

        if condition_frame_mask is not None:
            cond_v_idxs = condition_frame_mask[batch_index].nonzero(as_tuple=False).flatten().tolist()
            cond_v_idxs = [int(i) for i in cond_v_idxs]
        else:
            cond_v_idxs = [0]

        t_scalar = (torch.randint(1, 1000, (), device=device).float() if supplied_time is None
                    else supplied_time[batch_index].to(device=device, dtype=torch.float32) * 1000)
        alpha = 1.0 - t_scalar / 1000.0
        beta = t_scalar / 1000.0

        v_noise = torch.randn_like(v) if supplied_video_noise is None else supplied_video_noise[batch_index:batch_index + 1].to(v)
        a_noise = torch.randn_like(a) if supplied_noise is None else supplied_noise[batch_index].to(a)
        v_noisy = alpha * v + beta * v_noise
        a_noisy = alpha * a + beta * a_noise

        v_target = v_noise - v
        a_target = a_noise - a
        latent_a_noisy = latent_a_target = None
        mobility_a_noisy = mobility_a_target = None
        manipulation_a_noisy = manipulation_a_target = None
        if use_latent_action:
            latent_noise = torch.randn_like(latent_a)
            latent_a_noisy = alpha * latent_a + beta * latent_noise
            latent_a_target = latent_noise - latent_a
        if use_action_factorization:
            if supplied_noise is None:
                mobility_noise, manipulation_noise = torch.randn_like(mobility_a), torch.randn_like(manipulation_a)
            else:
                mobility_noise, manipulation_noise = _split_factorized_actions(a_noise, model)
            mobility_a_noisy = alpha * mobility_a + beta * mobility_noise
            manipulation_a_noisy = alpha * manipulation_a + beta * manipulation_noise
            mobility_a_target = mobility_noise - mobility_a
            manipulation_a_target = manipulation_noise - manipulation_a

        (
            geometry_inputs, geometry_span, cognitive_map_inputs, cognitive_map_span,
            pad_mask, ar_mask,
        ) = _prepare_memory_conditioning(
            model, inputs, batch_index=batch_index, batch_size=batch_size,
            pad_mask=pad_mask, ar_mask=ar_mask, target_device=device,
            cognitive_visual_features=cognitive_visual_features,
        )

        def _pack_training_sample(
            *,
            vision_tokens: torch.Tensor,
            latent_tokens: torch.Tensor | None,
            action_tokens: torch.Tensor | None,
            mobility_tokens: torch.Tensor | None,
            manipulation_tokens: torch.Tensor | None,
            condition_vision_indexes: list[int],
            _ids=ids,
            _state=state[batch_index:batch_index + 1] if state is not None else None,
        ) -> dict[str, Any]:
            return pack_single_sample(
                input_ids=_ids,
                state_tokens=_state,
                vision_latents=vision_tokens,
                action_tokens=action_tokens,
                latent_action_tokens=latent_tokens,
                mobility_action_tokens=mobility_tokens,
                manipulation_action_tokens=manipulation_tokens,
                transformer_config=model.generator.config,
                condition_vision_frame_indexes=condition_vision_indexes,
                condition_action_frame_indexes=[],
                vae_scale_factor_temporal=model.config.vae_scale_factor_temporal,
                fps=model.config.fps if model.generator.config.enable_fps_modulation else None,
                **_packer_attention_mask_kwargs(model),
                device=device,
            )

        def _training_forward_kwargs(
            packed: dict[str, Any],
            *,
            vision_timesteps: torch.Tensor | None,
            action_stream_timesteps: dict[str, torch.Tensor | None],
            return_und_output: bool,
            _pv=pv,
            _thw=thw,
            _vm_pixels=vm_pixels,
            _vm_grid=vm_grid,
            _batch_index=batch_index,
            _vm_counts_sample=vm_counts_sample,
            _vm_views=vm_views,
            _ar_mask=ar_mask,
            _pad_mask=pad_mask,
            _token_type_ids=sample_token_types,
            _native_position_ids=sample_position_ids,
            _video_pv=video_pv,
            _video_thw=video_thw,
            _geometry_inputs=geometry_inputs,
            _geometry_span=geometry_span,
            _cognitive_map_inputs=cognitive_map_inputs,
            _cognitive_map_span=cognitive_map_span,
        ) -> dict[str, Any]:
            if vision_timesteps is None:
                vision_timesteps = torch.empty(0, device=device, dtype=dtype)
            forward_kwargs = {
                "understander": model.understander,
                "input_ids": packed["input_ids"],
                "text_indexes": packed["text_indexes"],
                "position_ids": packed["position_ids"],
                "und_len": packed["und_len"],
                "sequence_length": packed["sequence_length"],
                "gen_attn_mask": packed.get("gen_attn_mask"),
                "vision_tokens": packed["vision_tokens"],
                "vision_token_shapes": packed["vision_token_shapes"],
                "vision_sequence_indexes": packed["vision_sequence_indexes"],
                "vision_mse_loss_indexes": packed["vision_mse_loss_indexes"],
                "vision_timesteps": vision_timesteps,
                "vision_noisy_frame_indexes": packed["vision_noisy_frame_indexes"],
                "pixel_values": _pv,
                "image_grid_thw": _thw,
                "visual_memory_pixel_values_videos": _vm_pixels,
                "visual_memory_video_grid_thw": _vm_grid,
                "visual_memory_pose_delta": _batch_tensor_row(
                    visual_memory_pose_delta,
                    _batch_index,
                    batch_size,
                ),
                "visual_memory_frame_gaps": _batch_tensor_row(
                    visual_memory_frame_gaps,
                    _batch_index,
                    batch_size,
                ),
                "visual_memory_global_step": visual_memory_global_step,
                "visual_memory_image_counts_per_sample": _vm_counts_sample,
                "visual_memory_view_indices": _vm_views,
                "und_ar_mask": _ar_mask,
                "und_pad_mask": _pad_mask,
                "token_type_ids": _token_type_ids,
                "understander_position_ids": _native_position_ids,
                "pixel_values_videos": _video_pv,
                "video_grid_thw": _video_thw,
                "return_und_output": return_und_output,
            }
            forward_kwargs.update(
                _action_stream_forward_kwargs(
                    model,
                    packed,
                    device=device,
                    timesteps=action_stream_timesteps,
                    domain_enabled={
                        "action": not use_action_factorization,
                        "mobility_action": use_action_factorization,
                        "manipulation_action": use_action_factorization,
                    },
                )
            )
            if _geometry_inputs.get("geometry_inputs_embeds") is not None:
                forward_kwargs["geometry_inputs_embeds"] = _geometry_inputs[
                    "geometry_inputs_embeds"
                ]
                forward_kwargs["geometry_token_spans"] = _geometry_span
            if _cognitive_map_inputs.get("geometry_inputs_embeds") is not None:
                forward_kwargs["cognitive_map_inputs_embeds"] = _cognitive_map_inputs[
                    "geometry_inputs_embeds"
                ]
                forward_kwargs["cognitive_map_token_spans"] = _cognitive_map_span
            return forward_kwargs

        phase_a_packed = _pack_training_sample(
            vision_tokens=v_noisy,
            action_tokens=None if use_dream_forcing or use_action_factorization else a_noisy,
            latent_tokens=latent_a_noisy if use_latent_action else None,
            mobility_tokens=None if use_dream_forcing else mobility_a_noisy if use_action_factorization else None,
            manipulation_tokens=(
                None if use_dream_forcing else manipulation_a_noisy if use_action_factorization else None
            ),
            condition_vision_indexes=cond_v_idxs,
        )
        if lm_labels is not None and int(lm_labels.shape[1]) != int(phase_a_packed["und_len"]):
            raise ValueError(
                f"Video/action flow LM labels length must match packed und_len={phase_a_packed['und_len']}, "
                f"got {tuple(lm_labels.shape)}"
            )

        n_noisy_v = phase_a_packed["num_noisy_vision_tokens"]
        t_val = t_scalar.item()
        need_und_output = lm_labels is not None or (discrete_classifier is not None and discrete_target is not None)

        phase_a_kwargs = _training_forward_kwargs(
            phase_a_packed,
            vision_timesteps=_filled_steps(n_noisy_v, t_val, device=device, dtype=dtype),
            action_stream_timesteps=_action_stream_timesteps(
                phase_a_packed,
                t_val,
                device=device,
                dtype=dtype,
            ),
            return_und_output=need_und_output,
        )
        phase_a_kwargs["memory_context"] = memory_context
        preds_vision, preds_action, und_output, extra_preds, phase_a_und_kv_cache = _forward_training_tokens(
            model,
            phase_a_kwargs,
            need_und_output=need_und_output,
            enable_ki=enable_ki,
        )
        vision_packed = phase_a_packed
        latent_action_packed = phase_a_packed
        action_packed = phase_a_packed
        latent_extra_preds = extra_preds
        action_extra_preds = extra_preds

        if use_dream_forcing:
            preds_latent_action = extra_preds.get("latent_action")
            if preds_latent_action is None:
                raise RuntimeError("Dream Forcing requires Phase A latent-action predictions.")
            dreamed_v = _dreamed_vision_latents(
                clean=v,
                noisy=v_noisy,
                velocity=preds_vision[0],
                noisy_frame_indexes=phase_a_packed["vision_noisy_frame_indexes"][0],
                beta=beta,
            )
            dreamed_latent_a = _dreamed_sequence_tokens(
                clean=latent_a,
                noisy=latent_a_noisy,
                velocity=preds_latent_action[0],
                noisy_frame_indexes=phase_a_packed["latent_action_noisy_frame_indexes"][0],
                beta=beta,
            )
            phase_b_packed = _pack_training_sample(
                vision_tokens=dreamed_v,
                latent_tokens=dreamed_latent_a,
                action_tokens=None if use_action_factorization else a_noisy,
                mobility_tokens=mobility_a_noisy if use_action_factorization else None,
                manipulation_tokens=manipulation_a_noisy if use_action_factorization else None,
                condition_vision_indexes=list(range(int(v.shape[2]))),
            )
            phase_b_kwargs = _training_forward_kwargs(
                phase_b_packed,
                vision_timesteps=None,
                action_stream_timesteps=_action_stream_timesteps(
                    phase_b_packed,
                    t_val,
                    device=device,
                    dtype=dtype,
                    enabled={"action", "mobility_action", "manipulation_action"},
                ),
                return_und_output=False,
            )
            memory_context = _memory_context(model, inputs, index=batch_index,
                                             create_graph=bool(inputs.get("memory_create_graph", torch.is_grad_enabled())))
            phase_b_kwargs["memory_context"] = memory_context
            _, preds_action, _, action_extra_preds, _ = _forward_training_tokens(
                model,
                phase_b_kwargs,
                need_und_output=False,
                enable_ki=enable_ki and phase_a_und_kv_cache is None,
                und_kv_cache=phase_a_und_kv_cache,
            )
            action_packed = phase_b_packed

        if compute_lm_loss:
            if und_output is None:
                raise RuntimeError("Video/action flow LM loss requires understander hidden output")
            lm_outputs = model._compute_und_lm_outputs(
                und_output=und_output.unsqueeze(0),
                lm_labels=lm_labels.to(device=und_output.device),
                return_lm_logits=return_lm_logits,
                return_lm_statistics=return_lm_statistics,
            )
            if "loss_lm_sum" not in lm_outputs or "lm_valid_token_count" not in lm_outputs:
                raise RuntimeError("Video/action flow LM loss requires an LM head returning sum/count")
            total_lm_sum = total_lm_sum + lm_outputs["loss_lm_sum"]
            total_lm_count = total_lm_count + lm_outputs["lm_valid_token_count"]
            sample_aux_loss = sample_aux_loss + lm_outputs["loss_lm_sum"] / lm_outputs["lm_valid_token_count"].clamp_min(1)
            if return_lm_statistics:
                lm_sample_sums[batch_index] = lm_outputs["lm_loss_sum_per_sample"][0]
                lm_sample_counts[batch_index] = lm_outputs["lm_valid_tokens_per_sample"][0]
            if return_lm_logits:
                lm_logits_out = lm_outputs.get("lm_logits")
                lm_labels_out = lm_outputs.get("lm_labels")

        if discrete_classifier is not None and discrete_target is not None and und_output is not None:
            discrete_outputs = model._compute_discrete_action_outputs(
                outputs={},
                und_output=und_output.unsqueeze(0),
                und_pad_mask=pad_mask.unsqueeze(0) if pad_mask is not None and pad_mask.ndim == 1 else pad_mask,
                action_input={"discrete_action_target": discrete_target},
                und_ar_mask=ar_mask.unsqueeze(0) if ar_mask is not None and ar_mask.ndim == 1 else ar_mask,
                add_loss=True,
            )
            weighted_loss_discrete = discrete_outputs.get("loss_discrete_action_weighted")
            if weighted_loss_discrete is not None:
                total_discrete_action_raw_loss = (
                    total_discrete_action_raw_loss + discrete_outputs["loss_discrete_action"]
                )
                total_discrete_action_loss = total_discrete_action_loss + weighted_loss_discrete
                discrete_action_loss_count += 1
                sample_aux_loss = sample_aux_loss + weighted_loss_discrete

        noisy_v_idxs = vision_packed["vision_noisy_frame_indexes"][0]
        if noisy_v_idxs.numel() > 0:
            pred_v = preds_vision[0][0, :, noisy_v_idxs, :, :]
            tgt_v = v_target[0, :, noisy_v_idxs, :, :]
            sample_vision_loss = F.mse_loss(pred_v.float(), tgt_v.float())
            total_vision_loss = total_vision_loss + sample_vision_loss
            sample_aux_loss = sample_aux_loss + sample_vision_loss

        stream_predictions = {
            "action": preds_action,
            "latent_action": latent_extra_preds.get("latent_action"),
            "mobility_action": action_extra_preds.get("mobility_action"),
            "manipulation_action": action_extra_preds.get("manipulation_action"),
        }
        stream_targets = {
            "action": a_target,
            "latent_action": latent_a_target,
            "mobility_action": mobility_a_target,
            "manipulation_action": manipulation_a_target,
        }
        stream_packed = {
            "action": action_packed,
            "latent_action": latent_action_packed,
            "mobility_action": action_packed,
            "manipulation_action": action_packed,
        }
        stream_masks = {
            "action": action_mask[batch_index] if action_mask is not None else None,
            "latent_action": None,
            "mobility_action": mobility_mask,
            "manipulation_action": manipulation_mask,
        }
        for spec in _ACTION_STREAMS:
            stream_loss = _action_stream_flow_loss(
                stream_predictions[spec.name],
                stream_targets[spec.name],
                stream_packed[spec.name],
                spec,
                mask=stream_masks[spec.name],
                raw_action_dim=model.raw_action_dim,
            )
            if stream_loss is not None:
                stream_loss_totals[spec.name] = stream_loss_totals[spec.name] + stream_loss
                sample_action_loss = sample_action_loss + stream_loss
        sample_action_losses.append(sample_action_loss)
        sample_total_losses.append(sample_action_loss + sample_aux_loss)
        if memory_context is not None:
            memory_candidates.append(memory_context.candidate_state())


    return {
        "discrete_action_loss_count": discrete_action_loss_count,
        "lm_labels_out": lm_labels_out,
        "lm_logits_out": lm_logits_out,
        "total_discrete_action_loss": total_discrete_action_loss,
        "total_discrete_action_raw_loss": total_discrete_action_raw_loss,
        "total_lm_count": total_lm_count,
        "total_lm_sum": total_lm_sum,
        "total_vision_loss": total_vision_loss,
    }
