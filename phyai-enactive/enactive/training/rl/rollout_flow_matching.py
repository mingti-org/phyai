"""RL-only stochastic rollout for bound flow-matching generators.

The base policy stays a supervised flow-matching model. This adapter owns
the RL sampling, replay, log-prob, and entropy contract required by RLinf.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal
from transformers import BatchFeature

from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.training.rl.rollout_base import ActionRollout, ActionRolloutAdapter


class LearnedFlowNoiseHead(nn.Module):
    """Small std head for optional RL-only flow noise."""

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        std_range: tuple[float, float] = (0.08, 0.16),
    ) -> None:
        super().__init__()
        min_std, max_std = (float(std_range[0]), float(std_range[1]))
        if min_std <= 0.0 or max_std < min_std:
            raise ValueError("std_range must satisfy 0 < min_std <= max_std")
        layers: list[nn.Module] = []
        prev_dim = int(in_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            layers.append(nn.Tanh())
            prev_dim = int(hidden_dim)
        layers.append(nn.Linear(prev_dim, int(out_dim)))
        self.net = nn.Sequential(*layers)
        self.min_std = min_std
        self.max_std = max_std

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scale = (torch.tanh(self.net(hidden_states)) + 1.0) * 0.5
        return self.min_std + scale * (self.max_std - self.min_std)


class FlowMatchingActionRolloutAdapter(ActionRolloutAdapter):
    """Wrap a bound flow model with RL-only sampling helpers."""

    def __init__(
        self,
        flow_model: nn.Module,
        *,
        noise_method: str = "flow_sde",
        noise_level: float = 0.5,
        noise_anneal: bool = False,
        noise_params: list[float] | None = None,
        noise_std_range: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.__dict__["flow_model"] = flow_model
        self.noise_method = str(noise_method).lower()
        if self.noise_method not in {"flow_sde", "flow_noise", "flow_ode_noise"}:
            raise ValueError("RL noise_method must be flow_sde, flow_noise, or flow_ode_noise")
        self.noise_level = float(noise_level)
        self.noise_anneal = bool(noise_anneal)
        self.noise_params = list(noise_params or [0.7, 0.3, 400])
        self.noise_head: nn.Module | None = None
        if self.noise_method == "flow_noise":
            hidden_dim = int(
                getattr(flow_model, "generator_hidden_size", None)
                or getattr(flow_model.config, "generator_hidden_size", 0)
                or 0
            )
            if hidden_dim <= 0:
                raise RuntimeError("flow_noise requires the flow generator to be bound before RL policy init")
            noise_range = tuple(float(value) for value in (noise_std_range or [0.08, 0.16]))
            if len(noise_range) != 2:
                raise ValueError("noise_std_range must contain [min_std, max_std]")
            self.noise_head = LearnedFlowNoiseHead(
                in_dim=hidden_dim,
                out_dim=int(flow_model.config.action_dim),
                hidden_dims=(128, 64),
                std_range=(noise_range[0], noise_range[1]),
            )
            reference_param = next(flow_model.parameters(), None)
            if reference_param is not None:
                self.noise_head.to(device=reference_param.device, dtype=reference_param.dtype)

    @property
    def config(self):
        return self.flow_model.config

    @property
    def action_dim(self) -> int:
        return int(self.config.action_dim)

    @property
    def action_horizon(self) -> int:
        return int(self.config.action_horizon)

    def sample(
        self,
        *,
        condition: BatchFeature,
        action_input: BatchFeature,
        num_inference_steps: int,
        joint_logprob: bool,
        cfg_scale: float | None = None,
        denoise_step: int | torch.Tensor | None = None,
    ) -> ActionRollout:
        flow = self.flow_model
        flow._ensure_bound()
        und_context = flow._get_und_context(condition)
        use_cfg, guidance_scale, und_context, repeated_state = self._prepare_cfg(
            und_context,
            action_input.state,
            cfg_scale=cfg_scale,
        )
        batch_size = action_input.state.shape[0]
        device = action_input.state.device
        dtype = action_input.state.dtype
        actions = self._initial_actions(batch_size=batch_size, device=device, dtype=dtype)
        num_steps = int(num_inference_steps if num_inference_steps is not None else flow.num_inference_timesteps)
        if num_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if self.noise_method == "flow_ode_noise":
            mean_actions, _gen_hidden = self._run_deterministic_ode(
                und_context=und_context,
                state=repeated_state,
                initial_actions=actions,
                num_steps=num_steps,
                use_cfg=use_cfg,
                guidance_scale=guidance_scale,
            )
            std = _clamp_std(torch.full_like(mean_actions, self.noise_level))
            distribution = Normal(mean_actions, std)
            sampled_actions = distribution.rsample()
            return ActionRollout(
                action_pred=sampled_actions,
                prev_logprobs=distribution.log_prob(sampled_actions).to(torch.float32),
                chain_actions=torch.stack([actions.detach(), sampled_actions.detach()], dim=1),
                transition_times=torch.full((batch_size, 1), float(num_steps), dtype=torch.float32, device=device),
                denoise_steps=torch.zeros((batch_size, 1), dtype=torch.long, device=device),
            )
        denoise_matrix = self._denoise_matrix(
            batch_size=batch_size,
            transition_count=num_steps,
            device=device,
            denoise_step=denoise_step,
            joint_logprob=joint_logprob,
        )
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        und_cache, _, fa2_unmasked_eligible = flow._encode_prefix(und_context)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        chain_actions = [actions]
        transition_times = []
        step_logprob_records = []
        if joint_logprob:
            step_logprob_records.append(_logprob_norm(actions, torch.zeros_like(actions), torch.ones_like(actions)))
        step_index = 0
        while time.item() >= (-dt / 2).item():
            clamped_time = float(max(0.0, min(1.0, time.item())))
            pred_velocity, step_hidden = self._predict_velocity(
                und_context=und_context,
                und_cache=und_cache,
                fa2_unmasked_eligible=fa2_unmasked_eligible,
                state=repeated_state,
                actions=actions,
                clamped_time=clamped_time,
                use_cfg=use_cfg,
                guidance_scale=guidance_scale,
            )
            mean_next = actions + dt * pred_velocity
            transition_times.append(torch.full((batch_size,), clamped_time, dtype=torch.float32, device=device))
            active = denoise_matrix[:, step_index].eq(step_index)
            if bool(active.any()):
                stochastic_mean, stochastic_std = self.transition_mean_std(
                    actions=actions,
                    pred_velocity=pred_velocity,
                    gen_hidden=step_hidden,
                    step_index=step_index,
                    num_steps=num_steps,
                )
                active_mask = active.view(batch_size, 1, 1)
                distribution = Normal(stochastic_mean, _clamp_std(stochastic_std))
                sampled_actions = distribution.rsample()
                actions = torch.where(active_mask, sampled_actions, mean_next)
                step_logprob_records.append(
                    torch.where(
                        active_mask,
                        distribution.log_prob(sampled_actions).to(torch.float32),
                        torch.zeros_like(sampled_actions, dtype=torch.float32),
                    )
                )
            else:
                actions = mean_next
            chain_actions.append(actions)
            time += dt
            step_index += 1

        stacked_logprobs = torch.stack(step_logprob_records, dim=1)
        return ActionRollout(
            action_pred=actions,
            prev_logprobs=stacked_logprobs.mean(dim=1) if joint_logprob else stacked_logprobs.sum(dim=1),
            chain_actions=torch.stack(chain_actions, dim=1),
            transition_times=torch.stack(transition_times, dim=1),
            denoise_steps=denoise_matrix,
        )

    def replay(
        self,
        *,
        condition: BatchFeature,
        action_input: BatchFeature,
        chain_actions: torch.Tensor,
        transition_times: torch.Tensor,
        denoise_steps: torch.Tensor,
        joint_logprob: bool,
        cfg_scale: float | None = None,
    ) -> dict[str, torch.Tensor]:
        flow = self.flow_model
        flow._ensure_bound()
        if chain_actions.ndim != 4:
            raise ValueError("chain_actions must have shape [B, S+1, T, D]")
        if chain_actions.shape[1] != transition_times.shape[1] + 1:
            raise ValueError("chain_actions must contain one more state than transition_times")
        if denoise_steps.ndim == 1:
            denoise_steps = denoise_steps.view(-1, 1).expand(-1, transition_times.shape[1])
        if denoise_steps.shape != transition_times.shape:
            raise ValueError(f"denoise_steps must have shape {tuple(transition_times.shape)}")

        und_context = flow._get_und_context(condition)
        use_cfg, guidance_scale, und_context, repeated_state = self._prepare_cfg(
            und_context,
            action_input.state,
            cfg_scale=cfg_scale,
        )
        batch_size = chain_actions.shape[0]
        if self.noise_method == "flow_ode_noise":
            num_steps = int(round(float(transition_times.reshape(-1)[0].detach().cpu().item())))
            mean_actions, gen_hidden = self._run_deterministic_ode(
                und_context=und_context,
                state=repeated_state,
                initial_actions=chain_actions[:, 0].detach(),
                num_steps=max(num_steps, 1),
                use_cfg=use_cfg,
                guidance_scale=guidance_scale,
            )
            sampled_actions = chain_actions[:, -1].detach()
            std = _clamp_std(torch.full_like(mean_actions, self.noise_level))
            return {
                "logprobs": _logprob_norm(sampled_actions, mean_actions, std),
                "gen_hidden": gen_hidden,
                "entropy": _gaussian_entropy(std),
            }
        und_cache, _, fa2_unmasked_eligible = flow._encode_prefix(und_context)
        step_logprobs = []
        step_entropy = []
        gen_hidden_records = []
        if joint_logprob:
            step_logprobs.append(
                _logprob_norm(
                    chain_actions[:, 0], torch.zeros_like(chain_actions[:, 0]), torch.ones_like(chain_actions[:, 0])
                )
            )
            step_entropy.append(_gaussian_entropy(torch.ones_like(chain_actions[:, 0])))

        for step in range(transition_times.shape[1]):
            active = denoise_steps[:, step].eq(step)
            if not bool(active.any()):
                continue
            actions = chain_actions[:, step].detach()
            next_actions = chain_actions[:, step + 1].detach()
            pred_velocity, step_hidden = self._predict_velocity(
                und_context=und_context,
                und_cache=und_cache,
                fa2_unmasked_eligible=fa2_unmasked_eligible,
                state=repeated_state,
                actions=actions,
                clamped_time=transition_times[:, step],
                use_cfg=use_cfg,
                guidance_scale=guidance_scale,
            )
            mean_next, std_next = self.transition_mean_std(
                actions=actions,
                pred_velocity=pred_velocity,
                gen_hidden=step_hidden,
                step_index=step,
                num_steps=transition_times.shape[1],
            )
            current_logprobs = _logprob_norm(next_actions, mean_next, std_next)
            current_entropy = _gaussian_entropy(std_next)
            active_mask = active.view(batch_size, 1, 1)
            step_logprobs.append(torch.where(active_mask, current_logprobs, torch.zeros_like(current_logprobs)))
            step_entropy.append(torch.where(active_mask, current_entropy, torch.zeros_like(current_entropy)))
            gen_hidden_records.append(torch.where(active_mask, step_hidden, torch.zeros_like(step_hidden)))

        if step_logprobs:
            stacked_logprobs = torch.stack(step_logprobs, dim=1)
            stacked_entropy = torch.stack(step_entropy, dim=1)
            logprobs = stacked_logprobs.mean(dim=1) if joint_logprob else stacked_logprobs.sum(dim=1)
            entropy = stacked_entropy.mean(dim=1) if joint_logprob else stacked_entropy.sum(dim=1)
        else:
            logprobs = torch.zeros_like(chain_actions[:, 0], dtype=torch.float32)
            entropy = torch.zeros_like(logprobs)
        if gen_hidden_records:
            gen_stack = torch.stack(gen_hidden_records, dim=1)
            counts = denoise_steps.eq(torch.arange(transition_times.shape[1], device=denoise_steps.device).view(1, -1))
            counts = counts.to(dtype=gen_stack.dtype).sum(dim=1).view(batch_size, 1, 1).clamp_min(1.0)
            gen_hidden = gen_stack.sum(dim=1) / counts
        else:
            hidden_dim = int(
                getattr(flow, "generator_hidden_size", None)
                or getattr(flow.config, "generator_hidden_size", 0)
                or chain_actions.shape[-1]
            )
            gen_hidden = chain_actions.new_zeros(chain_actions.shape[0], chain_actions.shape[2], hidden_dim)
        return {"logprobs": logprobs, "gen_hidden": gen_hidden, "entropy": entropy}

    def _run_deterministic_ode(
        self,
        *,
        und_context: BatchFeature,
        state: torch.Tensor,
        initial_actions: torch.Tensor,
        num_steps: int,
        use_cfg: bool,
        guidance_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the same ODE denoising path used by regular Enactive inference."""
        flow = self.flow_model
        und_cache, _, fa2_unmasked_eligible = flow._encode_prefix(und_context)
        actions = initial_actions
        dt = torch.tensor(-1.0 / int(num_steps), dtype=torch.float32, device=actions.device)
        time = torch.tensor(1.0, dtype=torch.float32, device=actions.device)
        last_hidden: torch.Tensor | None = None
        while time.item() >= (-dt / 2).item():
            clamped_time = float(max(0.0, min(1.0, time.item())))
            pred_velocity, last_hidden = self._predict_velocity(
                und_context=und_context,
                und_cache=und_cache,
                fa2_unmasked_eligible=fa2_unmasked_eligible,
                state=state,
                actions=actions,
                clamped_time=clamped_time,
                use_cfg=use_cfg,
                guidance_scale=guidance_scale,
            )
            actions = actions + dt * pred_velocity
            time += dt
        if last_hidden is None:
            hidden_dim = int(
                getattr(flow, "generator_hidden_size", None)
                or getattr(flow.config, "generator_hidden_size", 0)
                or actions.shape[-1]
            )
            last_hidden = actions.new_zeros(actions.shape[0], actions.shape[1], hidden_dim)
        return actions, last_hidden

    def transition_mean_std(
        self,
        *,
        actions: torch.Tensor,
        pred_velocity: torch.Tensor,
        gen_hidden: torch.Tensor,
        step_index: int,
        num_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = actions.device
        dtype = actions.dtype
        timesteps = torch.linspace(1.0, 0.0, int(num_steps) + 1, device=device, dtype=dtype)
        idx = torch.full((actions.shape[0],), int(step_index), device=device, dtype=torch.long)
        t_input = timesteps[idx].view(-1, 1, 1).expand_as(actions)
        delta = (timesteps[idx] - timesteps[idx + 1]).view(-1, 1, 1).expand_as(actions)
        x0_pred = actions - pred_velocity * t_input
        x1_pred = actions + pred_velocity * (1.0 - t_input)
        if self.noise_method == "flow_sde":
            noise_level = self._noise_level_tensor(device, dtype)
            denom_timesteps = torch.where(timesteps == 1, timesteps[1], timesteps)
            sigma_ratio = timesteps / (1.0 - denom_timesteps)
            sigmas = noise_level * torch.sqrt(sigma_ratio)[:-1]
            sigma_i = sigmas[idx].view(-1, 1, 1).expand_as(actions)
            x0_weight = 1.0 - (t_input - delta)
            x1_weight = t_input - delta - sigma_i.pow(2) * delta / (2.0 * t_input)
            std = torch.sqrt(delta) * sigma_i
        elif self.noise_method == "flow_noise":
            if self.noise_head is None:
                raise RuntimeError("flow_noise requires an RL noise head")
            x0_weight = 1.0 - (t_input - delta)
            x1_weight = t_input - delta
            std = self.noise_head(gen_hidden.to(dtype=next(self.noise_head.parameters()).dtype)).to(dtype)
        else:
            raise ValueError(f"unsupported RL noise_method={self.noise_method!r}")
        mean = x0_pred * x0_weight + x1_pred * x1_weight
        return mean, std

    def _predict_velocity(
        self,
        *,
        und_context: BatchFeature,
        und_cache,
        fa2_unmasked_eligible: bool,
        state: torch.Tensor,
        actions: torch.Tensor,
        clamped_time: float | torch.Tensor,
        use_cfg: bool,
        guidance_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flow = self.flow_model
        batch_size = actions.shape[0]
        if use_cfg:
            actions_model = torch.cat([actions, actions], dim=0)
            model_batch = batch_size * 2
        else:
            actions_model = actions
            model_batch = batch_size
        if isinstance(clamped_time, torch.Tensor):
            time_tensor = clamped_time.to(device=actions.device, dtype=torch.float32)
            if use_cfg:
                time_tensor = torch.cat([time_tensor, time_tensor], dim=0)
        else:
            time_tensor = torch.full((model_batch,), float(clamped_time), device=actions.device, dtype=torch.float32)
        action_features, adarms_cond = flow._build_action_gen(actions_model, time_tensor)
        gen_tokens, gen_input_mask, gen_position_ids = flow._build_gen_tokens(
            und_context=und_context,
            state=state,
            action_features=action_features,
        )
        gen_output = flow._read_suffix(
            und_context=und_context,
            und_cache=und_cache,
            gen_tokens=gen_tokens,
            gen_input_mask=gen_input_mask,
            gen_position_ids=gen_position_ids,
            adarms_cond=adarms_cond,
            fa2_unmasked_eligible=fa2_unmasked_eligible,
        )
        action_start = 1 if uses_gen_state(getattr(flow.config, "state_input_mode", "gen")) else 0
        step_hidden = gen_output[:, action_start:, :]
        pred_velocity_all = flow._project_action_output(step_hidden)
        if use_cfg:
            pred_cond, pred_uncond = torch.chunk(pred_velocity_all, 2, dim=0)
            hidden_cond, _hidden_uncond = torch.chunk(step_hidden, 2, dim=0)
            return pred_uncond + guidance_scale * (pred_cond - pred_uncond), hidden_cond
        return pred_velocity_all, step_hidden

    def _prepare_cfg(
        self,
        und_context: BatchFeature,
        state: torch.Tensor,
        *,
        cfg_scale: float | None,
    ) -> tuple[bool, float, BatchFeature, torch.Tensor]:
        flow = self.flow_model
        use_cfg = bool(getattr(flow.config, "pi0_use_cfg", False))
        if cfg_scale is not None:
            use_cfg = True
            guidance_scale = float(cfg_scale)
        elif use_cfg:
            guidance_scale = float(getattr(flow.config, "cfg_scale", 1.0))
        else:
            guidance_scale = 1.0
        if not use_cfg:
            return False, guidance_scale, und_context, state
        und_cond = und_context
        und_uncond = flow._zero_und_context(und_context)
        duplicated = flow._duplicate_und_context(und_cond)
        duplicated["inputs_embeds"][und_cond["inputs_embeds"].shape[0] :] = und_uncond["inputs_embeds"]
        if duplicated.get("deepstack_visual_embeds") and und_uncond.get("deepstack_visual_embeds"):
            offset = duplicated["deepstack_visual_embeds"][0].shape[0] // 2
            for deepstack_ctx, deepstack_zero in zip(
                duplicated["deepstack_visual_embeds"],
                und_uncond["deepstack_visual_embeds"],
                strict=True,
            ):
                deepstack_ctx[offset:] = deepstack_zero
        return True, guidance_scale, duplicated, torch.cat([state, state], dim=0)

    def _initial_actions(self, *, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        init_mode = (
            os.environ.get(
                "ENACTIVE_PI_INFERENCE_INIT_MODE",
                str(getattr(self.config, "inference_init_mode", "gaussian")),
            )
            .strip()
            .lower()
        )
        init_std = float(os.environ.get("ENACTIVE_PI_INFERENCE_INIT_STD", "1.0"))
        shape = (batch_size, self.config.action_horizon, self.config.action_dim)
        if init_mode == "zero":
            return torch.zeros(size=shape, dtype=dtype, device=device)
        if init_mode == "gaussian":
            actions = torch.randn(size=shape, dtype=dtype, device=device)
            return actions if init_std == 1.0 else actions * init_std
        raise ValueError(f"Unsupported inference_init_mode={init_mode!r}")

    def _denoise_matrix(
        self,
        *,
        batch_size: int,
        transition_count: int,
        device: torch.device,
        denoise_step: int | torch.Tensor | None,
        joint_logprob: bool,
    ) -> torch.Tensor:
        if joint_logprob:
            return torch.arange(transition_count, device=device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
        if denoise_step is None:
            denoise_steps = torch.randint(transition_count, (batch_size,), device=device)
        elif isinstance(denoise_step, torch.Tensor):
            denoise_steps = denoise_step.to(device=device, dtype=torch.long)
            if denoise_steps.shape != (batch_size,):
                raise ValueError("denoise_step tensor must have shape [B]")
        else:
            denoise_steps = torch.full((batch_size,), int(denoise_step), dtype=torch.long, device=device)
        matrix = denoise_steps.view(-1, 1).expand(-1, transition_count)
        if bool(((matrix < 0) | (matrix >= transition_count)).any()):
            raise ValueError("denoise_step is outside the flow transition range")
        return matrix

    def _noise_level_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.noise_anneal:
            start, end, steps = self.noise_params
            step = float(getattr(self, "global_step", 0))
            ratio = min(step / max(float(steps), 1.0), 1.0)
            noise_level = float(start) + (float(end) - float(start)) * ratio
        else:
            noise_level = self.noise_level
        return torch.full((), float(noise_level), device=device, dtype=dtype)


def _clamp_std(std: torch.Tensor) -> torch.Tensor:
    return torch.clamp(std, min=torch.finfo(std.dtype).eps)


def _logprob_norm(sample: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return Normal(mean, _clamp_std(std)).log_prob(sample).to(torch.float32)


def _gaussian_entropy(std: torch.Tensor) -> torch.Tensor:
    return Normal(torch.zeros_like(std), _clamp_std(std)).entropy().to(torch.float32)


def build_flow_matching_action_rollout(
    model: nn.Module,
    config: Mapping[str, Any],
) -> FlowMatchingActionRolloutAdapter:
    flow_model = getattr(getattr(model, "generator", None), "flow_model", None)
    required_hooks = (
        "_ensure_bound", "_get_und_context", "_encode_prefix", "_duplicate_und_context",
        "_zero_und_context", "_build_action_gen", "_build_gen_tokens", "_read_suffix", "_project_action_output",
    )
    missing = [name for name in required_hooks if not callable(getattr(flow_model, name, None))]
    if missing:
        raise ValueError(
            "The loaded generator does not implement the RL flow-matching rollout and replay hooks: "
            + ", ".join(missing)
        )
    flow_model._ensure_bound()
    return FlowMatchingActionRolloutAdapter(
        flow_model,
        noise_method=str(config.get("noise_method", "flow_sde")),
        noise_level=float(config.get("noise_level", 0.5)),
        noise_anneal=bool(config.get("noise_anneal", False)),
        noise_params=list(config.get("noise_params", [0.7, 0.3, 400])),
        noise_std_range=list(config.get("noise_std_range", [0.08, 0.16])),
    )


__all__ = [
    "LearnedFlowNoiseHead",
    "FlowMatchingActionRolloutAdapter",
    "build_flow_matching_action_rollout",
]
