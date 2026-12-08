# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright (c) 2025 Weikai Xie.
# SPDX-License-Identifier: Apache-2.0
#
# This file is based on code from NVIDIA CORPORATION & AFFILIATES, originally
# licensed under the Apache License, Version 2.0, with modifications by
# Weikai Xie made in 2025.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from torch import nn
from torch.distributions import Beta
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.models.common.action_sampling import validate_flow_training_noise
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.modeling.models.common.flow_matching_loss import (
    compute_flow_matching_action_losses,
    trajectory_mode_from_config,
)
from enactive.modeling.models.common.flow_matching_state import (
    configure_flow_matching_norm_stats,
    flow_matching_action_bounds,
    get_abs_loss_state,
    initialize_flow_matching_state,
    set_abs_loss_state,
)
from enactive.modeling.models.common.action_encoding import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
from enactive.modeling.models.conditioned.cross_attention_dit import (
    CrossAttentionDiT,
    SelfAttentionTransformer,
)


class CrossAttentionFlowMatchingGenerator(nn.Module):
    config_class = FlowmatchingGeneratorConfig
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: FlowmatchingGeneratorConfig,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        self.model = CrossAttentionDiT(**config.diffusion_model_cfg)
        if config.input_embedding_dim != self.model.inner_dim:
            raise ValueError("input_embedding_dim != num_heads * attention_head_dim")
        if self.model.config.cross_attention_dim != config.und_embedding_dim:
            raise ValueError("cross_attention_dim != und_embedding_dim")
        self.query_dim = config.input_embedding_dim
        self.kv_dim = config.und_embedding_dim
        self.q_sources = tuple(config.q_sources)
        self.kv_sources = tuple(config.kv_sources)
        if "action" not in self.q_sources:
            raise ValueError("q_sources must include 'action' so we can decode actions.")
        if not self.kv_sources:
            raise ValueError("kv_sources must contain at least one source.")
        shared_sources = set(self.q_sources).intersection(self.kv_sources)
        if shared_sources and self.query_dim != self.kv_dim:
            raise ValueError(
                f"Sources {sorted(shared_sources)} occur in both q_sources and kv_sources, "
                f"but query_dim ({self.query_dim}) != kv_dim ({self.kv_dim})."
            )
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        state_dim_out = self.kv_dim if "state" in self.kv_sources else self.query_dim

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=state_dim_out,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.query_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.vlln = (
            nn.LayerNorm(config.und_embedding_dim) if config.use_vlln else nn.Identity()
        )
        self.vl_self_attention = (
            SelfAttentionTransformer(**config.vl_self_attention_cfg)
            if config.use_vlln and config.vl_self_attention_cfg is not None
            else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.query_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(
            torch.tensor(config.noise_beta_alpha, dtype=torch.float32),
            torch.tensor(config.noise_beta_beta, dtype=torch.float32)
        )
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        initialize_flow_matching_state(self)
        self.tune_projector = config.tune_projector
        self.tune_diffusion_model = config.tune_diffusion_model

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)

    def action_normalization_bounds(self):
        return flow_matching_action_bounds(self)

    def set_flow_matching_norm_stats(self, stats: dict | None):
        configure_flow_matching_norm_stats(self, stats, component=type(self).__name__)

    def _trajectory_mode(self) -> str:
        return trajectory_mode_from_config(self.config)

    def _encode_state(self, state: torch.Tensor, embodiment_id: torch.Tensor) -> torch.Tensor | None:
        if not uses_gen_state(self.config.state_input_mode) or "state" not in (*self.q_sources, *self.kv_sources):
            return None
        return self.state_encoder(state, embodiment_id)

    def prepare_transformer_inputs(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        state_features: torch.Tensor | None,
        action_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, slice]:
        """Route [batch, tokens, width] inputs; place action queries last for decoding."""
        token_bank = {
            "action": action_features,
            "vision": observation.vision_tokens,
            "condition": condition.nav_embeddings,
        }
        if state_features is not None:
            token_bank["state"] = state_features
        for src, tensor in token_bank.items():
            if src in self.q_sources and tensor.shape[-1] != self.query_dim:
                raise ValueError(f"{src} query width is {tensor.shape[-1]}, expected {self.query_dim}")
            if src in self.kv_sources and tensor.shape[-1] != self.kv_dim:
                raise ValueError(f"{src} key/value width is {tensor.shape[-1]}, expected {self.kv_dim}")
        q_tensors = [token_bank[src] for src in self.q_sources if src != "action" and src in token_bank]
        action_offset = sum(tensor.shape[1] for tensor in q_tensors)
        q_tensors.append(action_features)
        action_slice = slice(action_offset, action_offset + action_features.shape[1])
        query_tokens = torch.cat(q_tensors, dim=1) if len(q_tensors) > 1 else q_tensors[0]
        kv_tensors = [token_bank[src] for src in self.kv_sources if src in token_bank]
        if not kv_tensors:
            raise ValueError("kv_sources must retain at least one source when generator state tokens are disabled")
        context_tokens = torch.cat(kv_tensors, dim=1) if len(kv_tensors) > 1 else kv_tensors[0]
        return query_tokens, context_tokens, action_slice

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def sample_time(self, batch_size, device, dtype):
        # Beta distribution sampling is not implemented for BFloat16 in PyTorch
        # So we sample in Float32 and then cast to the target dtype
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=torch.float32)
        sample = sample * 0.999 + 0.001
        return sample.to(dtype=dtype)

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_condition(self, condition: BatchFeature) -> BatchFeature:
        nav_embeddings = condition.nav_embeddings
        nav_embeddings = self.vlln(nav_embeddings)
        nav_embeddings = self.vl_self_attention(nav_embeddings)
        condition.nav_embeddings = nav_embeddings
        return condition

    def forward(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        noise: torch.Tensor | None = None,
        sigmas: torch.Tensor | None = None,
        rtc_prefix_seeds: torch.Tensor | None = None,
    ) -> BatchFeature:
        """Train with optional action-shaped noise and one sigma per sample."""
        if rtc_prefix_seeds is not None:
            raise ValueError("cross_attention_dit does not support RTC prefix training")
        validate_flow_training_noise(action_input.action, noise=noise, sigmas=sigmas)
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        condition = self.process_condition(condition)

        if self.config.expand_batch is not None:
            def repeat_tensor(value: torch.Tensor) -> torch.Tensor:
                return value.repeat(self.config.expand_batch, *([1] * (value.ndim - 1)))

            condition, action_input, observation = (
                BatchFeature({key: repeat_tensor(value) for key, value in feature.items()})
                for feature in (condition, action_input, observation)
            )
            if noise is not None:
                noise = repeat_tensor(noise)
            if sigmas is not None:
                sigmas = repeat_tensor(sigmas)

        # Get vision and language embeddings.
        vl_embs = condition.nav_embeddings
        device = vl_embs.device

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed noised action trajectory. Sampling/mixing in float32 (matching
        # OpenPI), downcast once for the network/loss — bf16 sampling would
        # quantize the interpolation and the timestep bucketing.
        actions = action_input.action
        actions_f32 = actions.to(dtype=torch.float32)
        valid_dim_mask_f32 = action_input.action_mask.to(device=actions.device, dtype=torch.float32)
        actions_f32 = actions_f32 * valid_dim_mask_f32
        noise = (
            torch.randn(actions.shape, device=actions.device, dtype=torch.float32)
            if noise is None else noise.to(device=actions.device, dtype=torch.float32)
        )
        t = (
            self.sample_time(actions.shape[0], device=actions.device, dtype=torch.float32)
            if sigmas is None else sigmas.to(device=actions.device, dtype=torch.float32)
        )
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (t * noise + (1 - t) * actions_f32).to(dtype=actions.dtype)
        velocity = (noise - actions_f32).to(dtype=actions.dtype)

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(
            noisy_trajectory, t_discretized[:, None].expand(-1, actions.shape[1]), embodiment_id
        )

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        state_features = self._encode_state(action_input.state, embodiment_id)
        query_tokens, context_tokens, action_slice = self.prepare_transformer_inputs(
            condition, observation, state_features, action_features
        )

        model_output = self.model(
            hidden_states=query_tokens,
            encoder_hidden_states=context_tokens,
            timestep=t_discretized,
            return_all_hidden_states=False,
        )
        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, action_slice]
        if pred_actions.shape[1] != actions.shape[1]:
            raise ValueError(
                f"Action token count mismatch: got {pred_actions.shape[1]} from q_sources, expected {actions.shape[1]} from action_input."
            )

        abs_loss_scale, abs_scale_step = get_abs_loss_state(self)
        output_dict, abs_loss_scale, abs_scale_step = compute_flow_matching_action_losses(
            pred_velocity=pred_actions,
            target_velocity=velocity,
            action_mask=action_input.action_mask,
            config=self.config,
            trajectory_mode=self._trajectory_mode(),
            use_aux_abs_loss=bool(self.use_abs_loss),
            noisy_trajectory=noisy_trajectory,
            clean_actions=actions,
            t=t.to(dtype=actions.dtype),
            action_min=getattr(self, "action_min", None),
            action_max=getattr(self, "action_max", None),
            traj_min=getattr(self, "traj_min", None),
            traj_max=getattr(self, "traj_max", None),
            abs_loss_scale=abs_loss_scale,
            abs_scale_step=abs_scale_step,
            training=bool(self.training),
        )
        set_abs_loss_state(self, abs_loss_scale, abs_scale_step)
        return BatchFeature(data=output_dict)

    @torch.no_grad()
    def get_action(
        self,
        condition: BatchFeature,
        observation: BatchFeature,
        action_input: BatchFeature,
        num_inference_steps: int | None = None,
        cfg_scale: float | None = None,
        initial_noise: torch.Tensor | None = None,
        action_prefix: torch.Tensor | None = None,
        action_prefix_length: torch.Tensor | int | None = None,
    ) -> BatchFeature:
        """Denoise optional ``[B, action_horizon, action_dim]`` initial noise."""
        if action_prefix is not None or action_prefix_length is not None:
            raise ValueError("action-prefix conditioning is not supported by the cross_attention_dit generator")
        condition = self.process_condition(condition)

        # Get vision and language embeddings.
        vl_embs = condition.nav_embeddings

        # Build CFG condition pair: conditional + unconditional(zeros)
        nav_cond = vl_embs
        nav_uncond = torch.zeros_like(nav_cond)
        nav_combined = torch.cat([nav_cond, nav_uncond], dim=0)

        if cfg_scale is None:
            cfg_scale = float(self.config.cfg_scale)
        else:
            cfg_scale = float(cfg_scale)

        def _repeat_batch_feature(feature: BatchFeature) -> BatchFeature:
            repeated = {}
            for key, value in feature.items():
                if torch.is_tensor(value):
                    repeated[key] = torch.cat([value, value], dim=0)
                else:
                    repeated[key] = value
            return BatchFeature(data=repeated)

        observation_combined = _repeat_batch_feature(observation)
        action_input_combined = _repeat_batch_feature(action_input)
        embodiment_id_combined = action_input_combined.embodiment_id

        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        noise_shape = (batch_size, self.config.action_horizon, self.config.action_dim)
        if initial_noise is None:
            actions = torch.randn(size=noise_shape, dtype=vl_embs.dtype, device=device)
        else:
            if tuple(initial_noise.shape) != noise_shape:
                raise ValueError(f"initial_noise must have shape {noise_shape}, got {tuple(initial_noise.shape)}")
            actions = initial_noise.to(device=device, dtype=vl_embs.dtype)

        # Determine number of inference steps
        if num_inference_steps is not None:
            num_steps = num_inference_steps
        else:
            num_steps = self.num_inference_timesteps
        if num_steps is None:
            raise ValueError("num_inference_steps must be provided either as argument or in config.")
        dt = -1.0 / num_steps

        # Run denoising steps.
        time = 1.0
        while time >= -dt / 2:
            clamped_time = max(0.0, min(1.0, time))
            t_discretized = int(clamped_time * self.num_timestep_buckets)

            # Duplicate current actions to match [cond; uncond] batch layout.
            actions_combined = torch.cat([actions, actions], dim=0)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size * 2,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(
                actions_combined,
                timesteps_tensor[:, None].expand(-1, self.action_horizon),
                embodiment_id_combined,
            )
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            condition_combined = BatchFeature({'nav_embeddings': nav_combined})
            state_features = self._encode_state(action_input_combined.state, embodiment_id_combined)
            query_tokens, context_tokens, action_slice = self.prepare_transformer_inputs(
                condition_combined, observation_combined, state_features, action_features
            )

            model_output = self.model(
                hidden_states=query_tokens,
                encoder_hidden_states=context_tokens,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output, embodiment_id_combined)

            pred_velocity_all = pred[:, action_slice]

            pred_velocity_cond, pred_velocity_uncond = torch.chunk(pred_velocity_all, 2, dim=0)
            pred_velocity = pred_velocity_uncond + cfg_scale * (pred_velocity_cond - pred_velocity_uncond)
            if pred_velocity.shape[1] != self.action_horizon:
                raise ValueError(
                    f"Action token count mismatch during inference: got {pred_velocity.shape[1]}, expected {self.action_horizon}."
                )

            # Update actions using Euler integration.
            actions = actions + dt * pred_velocity
            time += dt
        return BatchFeature(data={"action_pred": actions})

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
