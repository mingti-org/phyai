"""RLinf interfaces for native lightweight RLT components (no policy loader)."""

from __future__ import annotations

import torch
from torch import nn
from rlinf.models.embodiment.base_policy import ForwardType

from enactive.modeling.components.rlt.model import RLTActorCriticComponent


class RLTActorCritic(RLTActorCriticComponent):
    """RLinf forward dispatch and online critic calibration for the shared module."""

    def __init__(self, actor_config, *, critic_mask_execution=False, critic_input_projection=None):
        self._initialize_component({
            "component_type": "rlt_actor_critic", "component_version": 1,
            "actor_config": actor_config, "critic_input_projection": critic_input_projection,
        }, critic_mask_execution=critic_mask_execution)

    @classmethod
    def from_component_spec(cls, spec, *, critic_mask_execution=False):
        model = cls.__new__(cls)
        model._initialize_component(spec, critic_mask_execution=critic_mask_execution)
        return model

    def _initialize_component(self, spec, *, critic_mask_execution):
        from enactive.modeling.models.common.component_factory import build_component

        component = build_component(spec)
        if not isinstance(component, RLTActorCriticComponent):
            raise ValueError("The online RLT adapter requires an rlt_actor_critic component")
        nn.Module.__init__(self)
        self.actor = component.actor
        self.q_head = component.q_head
        self.critic_input_projection = component.critic_input_projection
        self.critic_input_normalization = component.critic_input_normalization
        self._no_split_modules = component._no_split_modules
        self.critic_mask_execution = critic_mask_execution

    @torch.no_grad()
    def configure_critic_input_normalization(self, mode, *, initialize=True):
        """Configure native critic coordinates after loading the admitted actor.

        Fresh weights are reparameterized once; snapshot weights already use
        their contract's coordinates and must be loaded without this transform.
        No actor buffers or state-dict keys are added or changed.
        """
        if type(mode) is not str or mode not in {"none", "actor_stats_v1"}:
            raise ValueError("Unknown critic_input_normalization mode")
        if getattr(self, "_critic_coordinates_configured", False):
            raise RuntimeError("Critic input coordinates are already configured")
        if mode == "none":
            self._critic_coordinates_configured = True
            return
        if self.critic_input_projection is not None:
            raise ValueError("actor_stats_v1 cannot be combined with Critic input projection")
        if not self.actor.input_normalization:
            raise ValueError("Critic actor_stats_v1 requires calibrated actor statistics")
        mean = torch.cat((self.actor.z_mean, self.actor.proprio_mean))
        scale = torch.cat((self.actor.z_std, self.actor.proprio_std))
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Critic calibration statistics must be finite with positive scales")
        if initialize:
            # Deterministic actual-forward gate: no replay statistics or RNG use.
            offsets = torch.linspace(-2, 2, 7, device=mean.device, dtype=mean.dtype)[:, None]
            coordinates = torch.sin(torch.arange(len(mean), device=mean.device, dtype=mean.dtype))[None, :]
            raw = mean + scale * (offsets + coordinates)
            actions = torch.linspace(
                -0.8, 0.8, 7 * self.actor.chunk_size * self.actor.action_dim, device=mean.device, dtype=mean.dtype
            ).reshape(7, self.actor.chunk_size, -1)
            valid = torch.ones(7, self.actor.chunk_size, dtype=torch.bool, device=mean.device)
            valid[::2, -1] = False
            obs = {"z_rl": raw[:, : self.actor.z_dim], "proprio": raw[:, self.actor.z_dim :], "valid_mask": valid}
            expected = self(ForwardType.SAC_Q, obs, actions)
            action_width = self.actor.chunk_size * self.actor.action_dim
            full_mean = torch.cat((mean, mean.new_zeros(action_width)))
            full_scale = torch.cat((scale, scale.new_ones(action_width)))
            first_layers = [head.net[0] for head in self.q_head.qs]
            if not first_layers or any(
                not isinstance(layer, nn.Linear) or layer.in_features != len(full_mean) for layer in first_layers
            ):
                raise RuntimeError("Critic affine initialization requires native first Linear layers")
            for layer in first_layers:
                weight = layer.weight.clone()
                layer.bias.add_(weight @ full_mean)
                layer.weight.copy_(weight * full_scale[None, :])
        self.critic_input_normalization = mode
        if initialize:
            actual = self(ForwardType.SAC_Q, obs, actions)
            error = (actual - expected).abs().max()
            if not torch.isfinite(error) or float(error) > 1e-5:
                raise RuntimeError(
                    f"Critic affine initialization changed initial function: max_abs_error={float(error)}"
                )
            self.critic_initial_equivalence_max_abs_error = float(error)
        self._critic_coordinates_configured = True

    def forward(
        self,
        forward_type,
        obs,
        actions=None,
        apply_reference_dropout=False,
        reference_dropout_prob=0.0,
        bc_prediction_source="sampled",
        **kwargs,
    ):
        if type(bc_prediction_source) is not str or bc_prediction_source not in {"sampled", "mean"}:
            raise ValueError("bc_prediction_source must be sampled or mean")
        if bc_prediction_source == "mean" and (
            forward_type != ForwardType.SAC or (apply_reference_dropout and reference_dropout_prob != 0)
        ):
            raise ValueError("Mean BC prediction requires SAC forward without reference dropout")
        if forward_type == ForwardType.SAC:
            action = self.actor(
                obs,
                deterministic=bc_prediction_source == "mean",
                reference_dropout=reference_dropout_prob if apply_reference_dropout else 0.0,
                exploration_scale=float(obs.get("_rlt_sampling_scale", 1.0)),
            )
            # RLT has no entropy objective; log probabilities are not used for updates.
            return action.flatten(1), torch.zeros_like(action.flatten(1)), None
        if forward_type == ForwardType.SAC_Q:
            return self.q_values(obs, actions)
        raise ValueError(f"Unsupported RLT forward type: {forward_type}")
