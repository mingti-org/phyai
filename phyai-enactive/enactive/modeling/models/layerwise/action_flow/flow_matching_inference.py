"""Inference denoising and get_action execution mixin for LayerwiseFlowMatchingGenerator."""

from __future__ import annotations

import os

import torch
from transformers.feature_extraction_utils import BatchFeature


from enactive.core.common.action_chunking import (
    RTC_STRATEGY_AUTO,
    RTC_STRATEGY_TRAINED_PREFIX,
    RTC_STRATEGY_TRAINING_FREE,
    normalize_rtc_strategy,
)
from enactive.modeling.components.generator_memory.ttt import (
    GeneratorMemoryContext,
    GeneratorMemoryState,
)
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    normalize_flow_matching_padding_mode,
)




class FlowMatchingInferenceMixin:
    def _run_inference_denoising(
        self,
        und_context: BatchFeature,
        state: torch.Tensor,
        num_inference_steps: int = None,
        cfg_scale: float = None,
        return_und_hidden: bool = False,
        initial_noise: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        action_prefix: torch.Tensor | None = None,
        action_prefix_length: torch.Tensor | int | None = None,
        action_prefix_strategy: str | None = None,
        generator_memory_context_factory=None,
        attention_capture_layers: set[int] | None = None,
        attention_capture_steps: set[int] | None = None,
    ) -> BatchFeature:
        """Shared Pi flow-matching inference path.

        Interpretability tools call this helper directly so they keep the same
        initialization, CFG, and ODE integration semantics as normal eval while
        still allowing gradients through ``und_context`` when needed.
        """
        self._ensure_bound()
        if generator_memory_context_factory is not None and not callable(generator_memory_context_factory):
            raise TypeError("generator_memory_context_factory must be callable or None")

        if (attention_capture_layers is None) != (attention_capture_steps is None):
            raise ValueError("attention capture layers and steps must be provided together")
        # Diagnostic capture needs the eager attention path and never publishes memory.
        compiled_read_suffix = (
            getattr(self, "_compiled_read_suffix", None) if attention_capture_layers is None else None
        )
        if compiled_read_suffix is not None:
            if self.training:
                raise ValueError("Compiled inference requires the flow model to be in eval mode")
            if action_prefix is not None or action_prefix_length is not None or action_prefix_strategy is not None:
                raise ValueError(
                    "Compiled inference does not support dynamic RTC/prefix guidance; "
                    "use inference.compile_mode=none for action_prefix requests"
                )

        use_cfg = bool(getattr(self.config, "pi0_use_cfg", False))
        if cfg_scale is not None:
            use_cfg = True
            guidance_scale = float(cfg_scale)
        elif use_cfg:
            guidance_scale = float(getattr(self.config, "cfg_scale", 1.0))
        else:
            guidance_scale = 1.0

        if use_cfg:
            und_cond = und_context
            und_uncond = self._zero_und_context(und_context)
            und_context = self._duplicate_und_context(und_cond)
            und_context["inputs_embeds"][und_cond["inputs_embeds"].shape[0] :] = und_uncond["inputs_embeds"]
            if und_context.get("deepstack_visual_embeds") and und_uncond.get("deepstack_visual_embeds"):
                offset = und_context["deepstack_visual_embeds"][0].shape[0] // 2
                for deepstack_ctx, deepstack_zero in zip(
                    und_context["deepstack_visual_embeds"],
                    und_uncond["deepstack_visual_embeds"],
                    strict=True,
                ):
                    deepstack_ctx[offset:] = deepstack_zero
            repeated_state = torch.cat([state, state], dim=0)
        else:
            repeated_state = state

        if compiled_read_suffix is not None:
            # CFG constructs a new BatchFeature. Normalize after that boundary,
            # then keep both context and action tokens in the eager path's
            # compute dtype, independently of checkpoint parameter precision.
            und_context, _ = self._prepare_pi_inputs(und_context)
            und_context = dict(und_context)

        batch_size = state.shape[0]
        device = state.device
        dtype = state.dtype
        expected_noise_shape = (batch_size, self.config.action_horizon, self.config.action_dim)
        inference_action_mask = None
        if (
            normalize_flow_matching_padding_mode(getattr(self.config, "flow_matching_padding_mode", None))
            == FLOW_MATCHING_PADDING_MODE_VALID_ONLY
        ):
            if action_mask is None:
                raise ValueError(
                    "flow_matching_padding_mode='valid_only' requires action_input.action_mask during inference"
                )
            try:
                inference_action_mask = torch.broadcast_to(
                    action_mask.to(device=device, dtype=dtype),
                    expected_noise_shape,
                )
            except RuntimeError as exc:
                raise ValueError(
                    "action_input.action_mask must broadcast to the model action shape "
                    f"{expected_noise_shape}, got {tuple(action_mask.shape)}"
                ) from exc
        prefix_actions = None
        prefix_mask = None
        prefix_lengths = None
        prefix_strategy = None
        if action_prefix is None and action_prefix_length is not None:
            raise ValueError("action_prefix_length requires action_prefix")
        if action_prefix is not None:
            prefix_strategy = normalize_rtc_strategy(action_prefix_strategy)
            if prefix_strategy == RTC_STRATEGY_AUTO:
                prefix_strategy = RTC_STRATEGY_TRAINED_PREFIX
            trained_max_delay = int(getattr(self.config, "rtc_training_max_delay_steps", 0))
            if prefix_strategy == RTC_STRATEGY_TRAINED_PREFIX and trained_max_delay <= 0:
                raise ValueError(
                    "action_prefix strategy trained-prefix requires a checkpoint trained with "
                    "rtc_training_max_delay_steps > 0"
                )
            prefix_actions = action_prefix.to(device=device, dtype=dtype)
            if prefix_actions.ndim != 3:
                raise ValueError(
                    f"action_prefix must have shape [batch, prefix, action_dim], got {tuple(prefix_actions.shape)}"
                )
            if (
                prefix_actions.shape[0] != batch_size
                or prefix_actions.shape[2] != self.config.action_dim
                or prefix_actions.shape[1] > self.config.action_horizon
            ):
                raise ValueError(
                    "action_prefix is incompatible with the model action shape: "
                    f"prefix={tuple(prefix_actions.shape)}, expected batch={batch_size}, "
                    f"horizon<={self.config.action_horizon}, action_dim={self.config.action_dim}"
                )
            if not torch.isfinite(prefix_actions).all():
                raise ValueError("action_prefix must contain only finite values")
            if prefix_strategy == RTC_STRATEGY_TRAINED_PREFIX:
                max_prefix_length = min(trained_max_delay, prefix_actions.shape[1])
            elif prefix_strategy == RTC_STRATEGY_TRAINING_FREE:
                max_prefix_length = prefix_actions.shape[1]
            else:
                raise ValueError(f"unsupported action_prefix_strategy={prefix_strategy!r}")
            if action_prefix_length is None:
                prefix_lengths = torch.full(
                    (batch_size,),
                    prefix_actions.shape[1],
                    device=device,
                    dtype=torch.long,
                )
            else:
                prefix_lengths = torch.as_tensor(
                    action_prefix_length,
                    device=device,
                    dtype=torch.long,
                ).reshape(-1)
                if prefix_lengths.numel() == 1 and batch_size > 1:
                    prefix_lengths = prefix_lengths.expand(batch_size)
                if prefix_lengths.shape != (batch_size,):
                    raise ValueError(
                        "action_prefix_length must be scalar or have shape "
                        f"[{batch_size}], got {tuple(prefix_lengths.shape)}"
                    )
            if torch.any(prefix_lengths < 0) or torch.any(prefix_lengths > max_prefix_length):
                raise ValueError(
                    "action_prefix_length must be within the provided prefix and RTC strategy range "
                    f"[0, {max_prefix_length}] for strategy={prefix_strategy}"
                )
            padded_prefix = torch.zeros(expected_noise_shape, device=device, dtype=dtype)
            padded_prefix[:, : prefix_actions.shape[1], :] = prefix_actions
            prefix_actions = padded_prefix
            prefix_mask = (torch.arange(self.config.action_horizon, device=device)[None, :] < prefix_lengths[:, None])[
                :, :, None
            ]
        if initial_noise is not None:
            if tuple(initial_noise.shape) != expected_noise_shape:
                raise ValueError(
                    f"initial_noise must have shape {expected_noise_shape}, got {tuple(initial_noise.shape)}"
                )
            actions = initial_noise.to(device=device, dtype=dtype).clone()
        else:
            init_mode = (
                os.environ.get(
                    "ENACTIVE_PI_INFERENCE_INIT_MODE",
                    str(getattr(self.config, "inference_init_mode", "gaussian")),
                )
                .strip()
                .lower()
            )
            init_std = float(os.environ.get("ENACTIVE_PI_INFERENCE_INIT_STD", "1.0"))
            if init_mode == "zero":
                actions = torch.zeros(size=expected_noise_shape, dtype=dtype, device=device)
            elif init_mode == "gaussian":
                actions = torch.randn(size=expected_noise_shape, dtype=dtype, device=device)
                if init_std != 1.0:
                    actions = actions * init_std
            else:
                raise ValueError(f"Unsupported inference_init_mode={init_mode!r}")

        prefix_conditioning_mask = prefix_mask if prefix_strategy == RTC_STRATEGY_TRAINED_PREFIX else None
        prefix_guidance_mask = prefix_mask if prefix_strategy == RTC_STRATEGY_TRAINING_FREE else None
        if prefix_conditioning_mask is not None:
            actions = torch.where(prefix_conditioning_mask, prefix_actions, actions)

        num_steps = num_inference_steps if num_inference_steps is not None else self.num_inference_timesteps
        if num_steps is None:
            raise ValueError("num_inference_steps must be provided either as argument or in config.")

        # The integration schedule is deterministic once ``num_steps`` is
        # resolved.  Keep the step size as a device tensor for the arithmetic
        # below, but drive the loop from Python values.  Reading ``time.item``
        # in the old ``while`` condition forced a CUDA synchronization before
        # every denoising step.
        dt_value = -1.0 / num_steps
        dt = torch.tensor(dt_value, dtype=torch.float32, device=device)

        # full_cot_hist_act: hist tokens are quantized codes embedded by standard VLM lookup
        # (prepended by build_understander_condition()); no override needed here.

        und_cache, und_output, fa2_unmasked_eligible = self._encode_prefix(
            und_context,
            return_hidden=return_und_hidden,
        )

        captured_attention = {}
        final_generator_memory_context = None
        for step_index in range(num_steps):
            time_value = 1.0 + step_index * dt_value
            time = torch.tensor(time_value, dtype=torch.float32, device=device)
            use_training_free_guidance = prefix_guidance_mask is not None
            with torch.set_grad_enabled(torch.is_grad_enabled() or use_training_free_guidance):
                if use_training_free_guidance:
                    actions = actions.detach().requires_grad_(True)
                clamped_time = float(max(0.0, min(1.0, time_value)))

                if inference_action_mask is not None:
                    actions = actions * inference_action_mask
                if use_cfg:
                    actions_model = torch.cat([actions, actions], dim=0)
                    model_batch = batch_size * 2
                else:
                    actions_model = actions
                    model_batch = batch_size

                if prefix_conditioning_mask is None:
                    time_tensor = torch.full(
                        size=(model_batch,),
                        fill_value=clamped_time,
                        device=device,
                        dtype=torch.float32,
                    )
                else:
                    token_time = torch.full(
                        size=(batch_size, self.config.action_horizon),
                        fill_value=clamped_time,
                        device=device,
                        dtype=torch.float32,
                    ).masked_fill(prefix_conditioning_mask[:, :, 0], 0.0)
                    time_tensor = torch.cat([token_time, token_time], dim=0) if use_cfg else token_time
                generator_memory_context = (
                    generator_memory_context_factory() if generator_memory_context_factory is not None else None
                )
                if use_cfg and generator_memory_context is not None:
                    base = generator_memory_context
                    # Conditional and unconditional evaluations adapt independently
                    # from the same pre-action state, including every ODE step.
                    generator_memory_context = self._new_memory_context(
                        state=GeneratorMemoryState.concatenate([base.base_state, base.base_state]),
                        active_mask=torch.cat([base.active_mask, base.active_mask]),
                        temporal_position=torch.cat([base.temporal_position, base.temporal_position]),
                        create_graph=base.create_graph,
                        bypass=base.memory_bypass,
                        action_dimension_mask=torch.cat([base.action_dimension_mask, base.action_dimension_mask]),
                    )
                actions_model = self._prepare_action_gen_input(
                    actions_model,
                    generator_memory_context=generator_memory_context,
                )
                action_features, adarms_cond = self._build_action_gen(actions_model, time_tensor)
                gen_tokens, gen_input_mask, gen_position_ids = self._build_gen_tokens(
                    und_context=und_context,
                    state=repeated_state,
                    action_features=action_features,
                    generator_memory_context=generator_memory_context,
                )
                if compiled_read_suffix is not None:
                    gen_tokens = gen_tokens.to(dtype=und_context["inputs_embeds"].dtype)
                read_suffix = compiled_read_suffix or self._read_suffix
                suffix_kwargs = dict(
                    und_context=und_context,
                    und_cache=und_cache,
                    gen_tokens=gen_tokens,
                    gen_input_mask=gen_input_mask,
                    gen_position_ids=gen_position_ids,
                    adarms_cond=adarms_cond,
                    fa2_unmasked_eligible=fa2_unmasked_eligible,
                )
                if compiled_read_suffix is not None:
                    suffix_kwargs["_inputs_normalized"] = True
                if generator_memory_context is not None:
                    suffix_kwargs["generator_memory_context"] = generator_memory_context
                weights = None
                if attention_capture_steps is not None and step_index in attention_capture_steps:
                    weights = {}
                    suffix_kwargs.update(attention_capture_layers=attention_capture_layers, attention_weights=weights)
                gen_output = read_suffix(**suffix_kwargs)
                if weights is not None:
                    captured_attention[str(step_index)] = {
                        "time": clamped_time,
                        "und_len": int(und_context["inputs_embeds"].shape[1]),
                        "gen_len": int(gen_tokens.shape[1]),
                        "action_start": int(gen_tokens.shape[1] - action_features.shape[1]),
                        "query_population": "all_generator_tokens",
                        "weights": {layer: tensor[:batch_size].contiguous() for layer, tensor in weights.items()},
                    }
                pred_velocity_all = self._project_action_output(
                    self._select_action_hidden(
                        gen_output,
                        action_token_count=actions_model.shape[1],
                        generator_memory_context=generator_memory_context,
                    )
                )
                final_generator_memory_context = generator_memory_context

                if use_cfg:
                    pred_velocity_cond, pred_velocity_uncond = torch.chunk(pred_velocity_all, 2, dim=0)
                    pred_velocity = pred_velocity_uncond + guidance_scale * (pred_velocity_cond - pred_velocity_uncond)
                else:
                    pred_velocity = pred_velocity_all

                if use_training_free_guidance:
                    endpoint = actions - time.to(dtype=dtype) * pred_velocity
                    guidance_mask = prefix_guidance_mask.to(dtype=dtype)
                    if inference_action_mask is not None:
                        guidance_mask = guidance_mask * inference_action_mask
                    loss_rtc = 0.5 * ((endpoint - prefix_actions).square() * guidance_mask).sum()
                    guidance_grad = -torch.autograd.grad(loss_rtc, actions)[0]
                    beta = 5.0
                    eps = 1e-6
                    time_safe = time.clamp(eps, 1.0 - eps)
                    alpha_raw = (1.0 - time_safe) / time_safe + time_safe / (1.0 - time_safe)
                    alpha = torch.clamp(alpha_raw, max=beta).to(dtype=dtype)
                    actions = actions + dt.to(dtype=dtype) * (pred_velocity - alpha * guidance_grad)
                else:
                    actions = actions + dt * pred_velocity
                if prefix_conditioning_mask is not None:
                    actions = torch.where(prefix_conditioning_mask, prefix_actions, actions)
            if use_training_free_guidance:
                actions = actions.detach()

        result = {"action_pred": actions}
        if attention_capture_steps is not None:
            result["attention_capture"] = captured_attention
        if final_generator_memory_context is not None:
            result["_generator_memory_context"] = final_generator_memory_context
        if prefix_lengths is not None:
            result["rtc_prefix_length"] = prefix_lengths
        if prefix_strategy is not None:
            result["rtc_strategy"] = prefix_strategy
        if und_output is not None:
            if use_cfg:
                und_output = und_output[:batch_size]
            result["und_output"] = und_output
        return BatchFeature(data=result)

    def inference_memory_context_factory(
        self,
        *,
        memory_state: GeneratorMemoryState,
        memory_active_mask: torch.Tensor,
        memory_temporal_position: torch.Tensor,
        memory_valid_action_dim: int | None = None,
        memory_bypass: bool = False,
    ):
        """Fresh per-denoise contexts rooted in one immutable input state."""
        if not isinstance(memory_active_mask, torch.Tensor):
            raise TypeError("memory_active_mask must be a bool tensor")
        if memory_valid_action_dim is None:
            memory_valid_action_dim = int(self.config.action_dim)
        if isinstance(memory_valid_action_dim, bool) or not isinstance(memory_valid_action_dim, int):
            raise TypeError("memory_valid_action_dim must be an integer")
        model_action_dim = int(self.config.action_dim)
        if not 0 < memory_valid_action_dim <= model_action_dim:
            raise ValueError(
                "memory_valid_action_dim must be within the model action dimension: "
                f"valid={memory_valid_action_dim}, model={model_action_dim}"
            )
        action_dimension_mask = (
            torch.arange(model_action_dim, device=memory_active_mask.device)[None, None, :] < memory_valid_action_dim
        ).expand(
            memory_active_mask.shape[0],
            int(self.config.action_horizon),
            model_action_dim,
        )

        def context_factory() -> GeneratorMemoryContext:
            return self._new_memory_context(
                state=memory_state,
                active_mask=memory_active_mask,
                temporal_position=memory_temporal_position,
                create_graph=False,
                bypass=memory_bypass,
                action_dimension_mask=action_dimension_mask,
            )

        return context_factory

    @torch.no_grad()
    def get_action(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        num_inference_steps: int = None,
        cfg_scale: float = None,
        initial_noise: torch.Tensor | None = None,
        action_prefix: torch.Tensor | None = None,
        action_prefix_length: torch.Tensor | int | None = None,
        action_prefix_strategy: str | None = None,
        *,
        memory_state: GeneratorMemoryState | None = None,
        memory_active_mask: torch.Tensor | None = None,
        memory_temporal_position: torch.Tensor | None = None,
        memory_valid_action_dim: int | None = None,
        memory_bypass: bool = False,
    ) -> BatchFeature:
        del observation
        self._ensure_bound()
        generator_memory_context_factory = None
        if self.generator_memory is not None:
            generator_memory_context_factory = self.inference_memory_context_factory(
                memory_state=memory_state,
                memory_active_mask=memory_active_mask,
                memory_temporal_position=memory_temporal_position,
                memory_valid_action_dim=memory_valid_action_dim,
                memory_bypass=memory_bypass,
            )
        elif (
            any(
                value is not None
                for value in (
                    memory_state,
                    memory_active_mask,
                    memory_temporal_position,
                    memory_valid_action_dim,
                )
            )
            or memory_bypass
        ):
            raise ValueError("memory arguments require configured generator memory")

        und_context = self._get_und_context(condition)
        return_und_hidden = bool(condition.get("return_und_hidden", False))
        outputs = self._run_inference_denoising(
            und_context=und_context,
            state=action_input.state,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
            return_und_hidden=return_und_hidden,
            initial_noise=initial_noise,
            action_mask=action_input.get("action_mask"),
            action_prefix=action_prefix,
            action_prefix_length=action_prefix_length,
            action_prefix_strategy=action_prefix_strategy,
            generator_memory_context_factory=generator_memory_context_factory,
        )
        if self.generator_memory is not None:
            context = outputs.pop("_generator_memory_context", None)
            if not isinstance(context, GeneratorMemoryContext):
                raise RuntimeError("denoising did not produce a final generator memory candidate")
            # CFG doubles model evaluations, not the accepted observation batch.
            # Publish only the conditional branch's candidate.
            batch_size = action_input.state.shape[0]
            candidate = context.candidate_state()
            if context.active_mask.shape[0] != batch_size:
                candidate = candidate.select_batch(slice(0, batch_size))
            outputs["memory_state"] = candidate
            outputs["memory_inner_loss"] = context.inner_loss()[:batch_size]
        return outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


__all__ = ["FlowMatchingInferenceMixin"]
