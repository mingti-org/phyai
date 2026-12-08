from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from diffusers.models.attention import FeedForward

from enactive.modeling.models.common.action_sampling import validate_flow_training_noise
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.rtc_training import sample_rtc_training_prefix_lengths
from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    validate_conditioned_guidance_scale,
)
from enactive.modeling.models.conditioned.generator_config import joint_attention_dit_defaults


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim: int, out_dim: int) -> None:
        super().__init__()
        half_dim = time_dim // 2
        scale = np.log(10000) / (half_dim - 1)
        frequencies = torch.exp(torch.arange(half_dim) * -scale).float()
        self.w = nn.Parameter(frequencies, requires_grad=False)
        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        phase = timestep[..., None] * self.w
        return self.out_net(torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1))


class _PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float) * -(np.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = nn.Parameter(pe.unsqueeze(0).transpose(0, 1), requires_grad=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.pe[: value.shape[0]].repeat((1, value.shape[1], 1)).detach().clone()


class _AdaLayerNormZero(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, value: torch.Tensor, embedding: torch.Tensor):
        if embedding.ndim == 2:
            embedding = embedding.unsqueeze(1)
        elif embedding.ndim != 3:
            raise ValueError(f"Invalid timestep embedding shape: {embedding.shape}")
        embedding = self.linear(self.silu(embedding))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = embedding.chunk(6, dim=-1)
        value = self.norm(value) * (1 + scale_msa) + shift_msa
        return value, gate_msa, shift_mlp, scale_mlp, gate_mlp


class _AdaLayerNormContinuous(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        self.norm = nn.LayerNorm(
            hidden_dim,
            elementwise_affine=False,
            eps=1e-6,
            bias=True,
        )

    def forward(self, value: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.ndim == 2:
            embedding = embedding.unsqueeze(1)
        elif embedding.ndim != 3:
            raise ValueError(f"Invalid timestep embedding shape: {embedding.shape}")
        scale, shift = self.linear(self.silu(embedding).to(value.dtype)).chunk(2, dim=-1)
        return self.norm(value) * (1 + scale) + shift


class _JointAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        context_pre_only: bool,
    ) -> None:
        super().__init__()
        self.heads = num_heads
        self.context_pre_only = context_pre_only
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.to_k = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.to_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.add_k_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.add_v_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.add_q_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim), nn.Dropout(0.0)])
        if not context_pre_only:
            self.to_add_out = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, action_tokens, hidden_dim = hidden_states.shape
        head_dim = hidden_dim // self.heads

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)

        query = torch.cat(
            (split_heads(self.to_q(hidden_states)), split_heads(self.add_q_proj(encoder_hidden_states))),
            dim=2,
        )
        key = torch.cat(
            (split_heads(self.to_k(hidden_states)), split_heads(self.add_k_proj(encoder_hidden_states))),
            dim=2,
        )
        value = torch.cat(
            (split_heads(self.to_v(hidden_states)), split_heads(self.add_v_proj(encoder_hidden_states))),
            dim=2,
        )
        joint_mask = None
        if attention_mask is not None:
            joint_mask = torch.cat(
                (
                    torch.ones(
                        batch_size,
                        1,
                        1,
                        action_tokens,
                        device=attention_mask.device,
                        dtype=torch.bool,
                    ),
                    (attention_mask == 1)[:, None, None, :],
                ),
                dim=-1,
            )
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
            attn_mask=joint_mask,
        )
        output = output.transpose(1, 2).reshape(batch_size, -1, hidden_dim).to(query.dtype)
        action_output = output[:, :action_tokens]
        observation_output = output[:, action_tokens:]
        if not self.context_pre_only:
            observation_output = self.to_add_out(observation_output)
        else:
            observation_output = None
        action_output = self.to_out[1](self.to_out[0](action_output))
        return action_output, observation_output


class ObservationProjection(nn.Module):
    def __init__(self, *, state_dim: int, view_feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.enc_pos = _PositionalEncoding(hidden_dim)
        self.views_proj = nn.Linear(view_feature_dim, hidden_dim, bias=True)
        self._obs_proc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(state_dim, hidden_dim))
        self.post_proc = nn.Dropout(0.1)

    def forward(
        self,
        views: torch.Tensor,
        state: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        view_tokens = self.views_proj(views)
        batch_size, num_views, num_tokens, hidden_dim = view_tokens.shape
        tokens = view_tokens.view(batch_size, num_views * num_tokens, hidden_dim)
        if state is not None:
            tokens = torch.cat((tokens, self._obs_proc(state)), dim=1)
        if attention_mask is not None and state is not None:
            attention_mask = torch.cat(
                (
                    attention_mask,
                    torch.ones(
                        (attention_mask.shape[0], 1),
                        device=attention_mask.device,
                        dtype=attention_mask.dtype,
                    ),
                ),
                dim=1,
            )
        sequence_first = self.post_proc(tokens).transpose(0, 1)
        position = self.enc_pos(sequence_first)
        return (sequence_first + position).transpose(0, 1), attention_mask


class ActionProjectionIn(nn.Module):
    def __init__(self, *, action_horizon: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.ac_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, hidden_dim),
        )
        self.dec_pos = nn.Parameter(torch.empty(action_horizon, hidden_dim), requires_grad=True)
        nn.init.xavier_uniform_(self.dec_pos.data)

    def forward(self, noisy_actions: torch.Tensor) -> torch.Tensor:
        action_tokens = self.ac_proj(noisy_actions.reshape(noisy_actions.shape[0], -1, self.action_dim))
        return action_tokens + self.dec_pos.unsqueeze(0)


class ActionProjectionOut(nn.Module):
    def __init__(self, *, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, action_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )

    def forward(self, value: torch.Tensor, timestep_embedding: torch.Tensor) -> torch.Tensor:
        if timestep_embedding.ndim == 2:
            timestep_embedding = timestep_embedding.unsqueeze(1)
        elif timestep_embedding.ndim != 3:
            raise ValueError(f"Invalid timestep embedding shape: {timestep_embedding.shape}")
        shift, scale = self.adaLN_modulation(timestep_embedding).chunk(2, dim=-1)
        return self.linear(value * scale + shift)


class JointAttentionDiTBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, *, context_pre_only: bool) -> None:
        super().__init__()
        self.context_pre_only = context_pre_only
        self.norm1_act = _AdaLayerNormZero(hidden_dim)
        self.norm1_obs = _AdaLayerNormContinuous(hidden_dim) if context_pre_only else _AdaLayerNormZero(hidden_dim)
        self.attn = _JointAttention(
            hidden_dim,
            num_heads,
            context_pre_only=context_pre_only,
        )
        self.norm2_act = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.ff_act = FeedForward(hidden_dim, activation_fn="gelu-approximate")
        if not context_pre_only:
            self.norm2_obs = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
            self.ff_obs = FeedForward(hidden_dim, activation_fn="gelu-approximate")
        else:
            self.norm2_obs = None
            self.ff_obs = None

    def forward(
        self,
        action_hidden_states: torch.Tensor,
        observation_hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        observation_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        (
            normalized_action,
            gate_msa_action,
            shift_mlp_action,
            scale_mlp_action,
            gate_mlp_action,
        ) = self.norm1_act(action_hidden_states, timestep_embedding)
        block_timestep = timestep_embedding[:, -1] if timestep_embedding.ndim > 2 else timestep_embedding
        if self.context_pre_only:
            normalized_observation = self.norm1_obs(
                observation_hidden_states,
                block_timestep,
            )
            observation_gates = None
        else:
            normalized_observation, *observation_gates = self.norm1_obs(
                observation_hidden_states,
                block_timestep,
            )
        action_attention, observation_attention = self.attn(
            normalized_action,
            normalized_observation,
            attention_mask=observation_mask,
        )
        action_hidden_states = action_hidden_states + gate_msa_action * action_attention
        normalized_action = self.norm2_act(action_hidden_states)
        normalized_action = normalized_action * (1 + scale_mlp_action) + shift_mlp_action
        action_hidden_states = action_hidden_states + gate_mlp_action * self.ff_act(normalized_action)
        if self.context_pre_only:
            return action_hidden_states, None

        gate_msa_obs, shift_mlp_obs, scale_mlp_obs, gate_mlp_obs = observation_gates
        observation_hidden_states = observation_hidden_states + gate_msa_obs * observation_attention
        normalized_observation = self.norm2_obs(observation_hidden_states)
        normalized_observation = normalized_observation * (1 + scale_mlp_obs) + shift_mlp_obs
        observation_hidden_states = observation_hidden_states + gate_mlp_obs * self.ff_obs(normalized_observation)
        return action_hidden_states, observation_hidden_states


class JointAttentionDiT(nn.Module):
    """Joint action/observation transformer with an SD3-style two-stream update."""

    def __init__(self, config: FlowmatchingGeneratorConfig) -> None:
        super().__init__()
        self.config = config
        shape = {
            name: getattr(config, name, default)
            for name, default in joint_attention_dit_defaults()["generator_cfg"].items()
        }
        hidden_dim = int(shape["joint_hidden_dim"])
        num_blocks = int(shape["joint_num_blocks"])
        num_heads = int(shape["joint_num_attention_heads"])
        attention_head_dim = int(shape["joint_attention_head_dim"])
        time_dim = int(shape["joint_time_dim"])
        view_feature_dim = int(config.und_embedding_dim)
        state_dim = int(config.max_state_dim)
        if hidden_dim != num_heads * attention_head_dim:
            raise ValueError("joint_hidden_dim must equal joint_num_attention_heads * joint_attention_head_dim")
        if time_dim % 2:
            raise ValueError("joint_time_dim must be even")

        self.time_ins_embed = _TimeNetwork(time_dim, hidden_dim)
        self.obs_proj = ObservationProjection(
            state_dim=state_dim,
            view_feature_dim=view_feature_dim,
            hidden_dim=hidden_dim,
        )
        self.action_proj_in = ActionProjectionIn(
            action_horizon=int(config.action_horizon),
            action_dim=int(config.action_dim),
            hidden_dim=hidden_dim,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                JointAttentionDiTBlock(
                    hidden_dim,
                    num_heads,
                    context_pre_only=index == num_blocks - 1,
                )
                for index in range(num_blocks)
            ]
        )
        self.action_proj_out = ActionProjectionOut(
            hidden_dim=hidden_dim,
            action_dim=int(config.action_dim),
        )

    def forward(
        self,
        *,
        action_samples: torch.Tensor,
        observation_tokens: torch.Tensor,
        state: torch.Tensor,
        timestep: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if uses_gen_state(self.config.state_input_mode):
            if state.ndim == 2:
                state = state.unsqueeze(1)
            state = state[:, -1:, :]
        else:
            state = None
        if observation_tokens.ndim == 3:
            observation_tokens = observation_tokens.unsqueeze(1)
        timestep_embedding = self.time_ins_embed(timestep)
        action_hidden_states = self.action_proj_in(action_samples)
        observation_hidden_states, observation_mask = self.obs_proj(
            observation_tokens,
            state,
            attention_mask.float() if attention_mask is not None else None,
        )
        for block in self.transformer_blocks:
            action_hidden_states, observation_hidden_states = block(
                action_hidden_states,
                observation_hidden_states,
                timestep_embedding,
                observation_mask,
            )
        return self.action_proj_out(action_hidden_states, timestep_embedding)


class JointAttentionFlowMatchingGenerator(JointAttentionDiT):
    """Uniform-time flow-matching objective around a joint attention DiT."""

    def __init__(self, config: FlowmatchingGeneratorConfig) -> None:
        validate_conditioned_guidance_scale(
            CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT, vars(config).get("cfg_scale")
        )
        config.cfg_scale = 1.0
        super().__init__(config)
        self.config = config
        self.action_horizon = int(config.action_horizon)
        self.num_inference_timesteps = int(
            config.num_inference_timesteps or joint_attention_dit_defaults()["generator_cfg"]["num_inference_timesteps"]
        )
        self._norm_stats = None

    def action_normalization_bounds(self):
        return None

    def set_flow_matching_norm_stats(self, norm_stats) -> None:
        self._norm_stats = norm_stats

    def set_trainable_parameters(
        self,
        *,
        tune_projector: bool,
        tune_diffusion_model: bool,
    ) -> None:
        if bool(tune_projector) != bool(tune_diffusion_model):
            raise ValueError("joint_attention_dit is one trainable generator component")
        self.requires_grad_(bool(tune_diffusion_model))

    def forward(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        *,
        noise: Optional[torch.Tensor] = None,
        sigmas: Optional[torch.Tensor] = None,
        rtc_prefix_lengths: Optional[torch.Tensor] = None,
        rtc_prefix_seeds: Optional[torch.Tensor] = None,
    ) -> BatchFeature:
        del observation
        action = action_input.action
        validate_flow_training_noise(action, noise=noise, sigmas=sigmas)
        action_mask = action_input.action_mask
        batch_size = action.shape[0]
        if sigmas is None:
            sigmas = torch.rand((batch_size,), device=action.device).float()
        else:
            sigmas = sigmas.to(device=action.device, dtype=torch.float32)
        rtc_max_delay = int(getattr(self.config, "rtc_training_max_delay_steps", 0) or 0)
        prefix_mask = None
        if rtc_max_delay > 0:
            rtc_prefix_lengths = sample_rtc_training_prefix_lengths(
                action_mask,
                rtc_max_delay,
                prefix_lengths=rtc_prefix_lengths,
                seeds=rtc_prefix_seeds,
            )
            prefix_mask = (
                torch.arange(action.shape[1], device=action.device)[None, :]
                < rtc_prefix_lengths[:, None]
            )
            token_sigmas = sigmas[:, None].expand(-1, action.shape[1]).clone()
            token_sigmas.masked_fill_(prefix_mask, 0.0)
            timestep = token_sigmas * int(self.config.num_timestep_buckets)
            sigma_action = token_sigmas.unsqueeze(-1)
        else:
            if rtc_prefix_lengths is not None or rtc_prefix_seeds is not None:
                raise ValueError(
                    "RTC prefix inputs require rtc_training_max_delay_steps > 0"
                )
            # Preserve the historical scalar-time path exactly when RTC is disabled.
            timestep = sigmas * int(self.config.num_timestep_buckets)
            sigma_action = sigmas.view(-1, 1, 1)
        if noise is None:
            noise = torch.randn(action.shape, device=action.device)
        else:
            noise = noise.to(device=action.device, dtype=action.dtype)
        noisy_action = (1 - sigma_action) * action + sigma_action * noise
        target = noise - action
        prediction = super().forward(
            action_samples=noisy_action,
            observation_tokens=condition.nav_embeddings,
            state=action_input.state,
            timestep=timestep,
            attention_mask=condition.get("attention_mask"),
        )
        element_loss = F.mse_loss(prediction.float(), target.float(), reduction="none")
        loss_mask = action_mask
        if prefix_mask is not None:
            loss_mask = loss_mask * (~prefix_mask).unsqueeze(-1).to(loss_mask.dtype)
        per_dim_loss = (element_loss * loss_mask).sum(dim=1).mean(dim=0)
        if int(self.config.action_dim) == 7:
            weights = per_dim_loss.new_tensor([0.1] * 3 + [0.2] * 3 + [0.1])
            loss = (per_dim_loss * weights).sum()
        else:
            loss = per_dim_loss.mean()
        data = {
            "loss": loss,
            "prediction": prediction,
            "target": target,
            "noise": noise,
            "sigmas": sigmas,
            "timesteps": timestep,
        }
        if rtc_prefix_lengths is not None:
            data["fm_rtc_prefix_length"] = rtc_prefix_lengths.detach()
        return BatchFeature(data=data)

    def _prepare_action_prefix(
        self,
        *,
        action_prefix: torch.Tensor | None,
        action_prefix_length: torch.Tensor | int | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if action_prefix is None:
            if action_prefix_length is not None:
                raise ValueError("action_prefix_length requires action_prefix")
            return None, None, None

        trained_max_delay = int(
            getattr(self.config, "rtc_training_max_delay_steps", 0) or 0
        )
        if trained_max_delay <= 0:
            raise ValueError(
                "action_prefix requires a checkpoint trained with "
                "rtc_training_max_delay_steps > 0"
            )
        prefix = action_prefix.to(device=device, dtype=torch.float32)
        if prefix.ndim != 3:
            raise ValueError(
                "action_prefix must have shape [batch, prefix, action_dim], got "
                f"{tuple(prefix.shape)}"
            )
        if (
            prefix.shape[0] != batch_size
            or prefix.shape[2] != int(self.config.action_dim)
            or prefix.shape[1] > int(self.config.action_horizon)
        ):
            raise ValueError(
                "action_prefix is incompatible with the model action shape: "
                f"prefix={tuple(prefix.shape)}, expected batch={batch_size}, "
                f"horizon<={self.config.action_horizon}, action_dim={self.config.action_dim}"
            )
        if not torch.isfinite(prefix).all():
            raise ValueError("action_prefix must contain only finite values")
        if action_prefix_length is None:
            prefix_lengths = torch.full(
                (batch_size,),
                prefix.shape[1],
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
        maximum = min(trained_max_delay, prefix.shape[1])
        if torch.any(prefix_lengths <= 0) or torch.any(prefix_lengths > maximum):
            raise ValueError(
                "action_prefix_length must be within the provided prefix and trained RTC range "
                f"[1, {maximum}]"
            )

        padded_prefix = torch.zeros(
            batch_size,
            int(self.config.action_horizon),
            int(self.config.action_dim),
            device=device,
            dtype=torch.float32,
        )
        padded_prefix[:, : prefix.shape[1], :] = prefix
        prefix_mask = (
            torch.arange(int(self.config.action_horizon), device=device)[None, :]
            < prefix_lengths[:, None]
        )
        return padded_prefix, prefix_mask, prefix_lengths

    @torch.no_grad()
    def get_action(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        num_inference_steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        initial_noise: Optional[torch.Tensor] = None,
        action_prefix: Optional[torch.Tensor] = None,
        action_prefix_length: torch.Tensor | int | None = None,
    ) -> BatchFeature:
        del observation
        validate_conditioned_guidance_scale(CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT, cfg_scale)
        from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
            FlowMatchEulerDiscreteScheduler,
        )

        state = action_input.state
        batch_size = state.shape[0]
        expected_noise_shape = (
            batch_size,
            int(self.config.action_horizon),
            int(self.config.action_dim),
        )
        prefix_actions, prefix_mask, prefix_lengths = self._prepare_action_prefix(
            action_prefix=action_prefix,
            action_prefix_length=action_prefix_length,
            batch_size=batch_size,
            device=state.device,
        )
        if initial_noise is None:
            action_samples = torch.randn(
                *expected_noise_shape,
                device=state.device,
                dtype=torch.float32,
            )
        else:
            if tuple(initial_noise.shape) != expected_noise_shape:
                raise ValueError(
                    f"initial_noise must have shape {expected_noise_shape}, "
                    f"got {tuple(initial_noise.shape)}"
                )
            action_samples = initial_noise.to(device=state.device, dtype=torch.float32)
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=int(self.config.num_timestep_buckets))
        scheduler.set_timesteps(int(num_inference_steps or self.num_inference_timesteps))
        for timestep in scheduler.timesteps:
            if prefix_mask is None:
                model_timestep = timestep.expand(batch_size).to(state.device)
            else:
                model_timestep = timestep.to(state.device).expand(
                    batch_size,
                    int(self.config.action_horizon),
                ).clone()
                model_timestep.masked_fill_(prefix_mask, 0.0)
                action_samples = torch.where(
                    prefix_mask.unsqueeze(-1),
                    prefix_actions,
                    action_samples,
                )
            prediction = super().forward(
                action_samples=action_samples,
                observation_tokens=condition.nav_embeddings,
                state=state,
                timestep=model_timestep,
                attention_mask=condition.get("attention_mask"),
            )
            action_samples = scheduler.step(
                model_output=prediction,
                timestep=timestep,
                sample=action_samples,
            ).prev_sample
        data = {"action_pred": action_samples}
        if prefix_lengths is not None:
            data["rtc_prefix_length"] = prefix_lengths
        return BatchFeature(data=data)


__all__ = [
    "JointAttentionFlowMatchingGenerator",
    "JointAttentionDiT",
]
