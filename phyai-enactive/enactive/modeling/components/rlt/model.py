"""RLT actor and action-value ensemble over frozen representation features."""

import torch
from torch import nn
from rlinf.models.embodiment.modules.q_head import MultiQHead, QHead

from enactive.modeling.components.rlt.config import (
    DEFAULT_HIDDEN_DIMS, normalize_critic_input_projection, normalize_hidden_dims, positive_width, validate_component_version,
)
from enactive.modeling.models.common.rlt_actor import RLTActor


def _modality_projection(input_dim: int, output_dim: int, *, normalize_input: bool) -> nn.Sequential:
    linear = nn.Linear(input_dim, output_dim)
    nn.init.xavier_uniform_(linear.weight, gain=nn.init.calculate_gain("tanh"))
    nn.init.zeros_(linear.bias)
    layers = [nn.LayerNorm(input_dim)] if normalize_input else []
    return nn.Sequential(*layers, linear, nn.LayerNorm(output_dim), nn.Tanh())


class ProjectedRLTQHead(QHead):
    def __init__(self, *, z_dim, proprio_dim, action_feature_dim, projection, hidden_dims):
        super().__init__(
            hidden_size=projection["z_dim"] + projection["proprio_dim"],
            action_feature_dim=projection["action_dim"], hidden_dims=hidden_dims,
        )
        self.state_widths = (z_dim, proprio_dim)
        self.z_proj = _modality_projection(z_dim, projection["z_dim"], normalize_input=True)
        self.proprio_proj = _modality_projection(proprio_dim, projection["proprio_dim"], normalize_input=True)
        self.action_proj = _modality_projection(action_feature_dim, projection["action_dim"], normalize_input=False)

    def forward(self, state_features, action_features):
        latent, proprio = state_features.split(self.state_widths, dim=-1)
        state = torch.cat((self.z_proj(latent), self.proprio_proj(proprio)), dim=-1)
        return super().forward(state, self.action_proj(action_features))


class ProjectedRLTMultiQHead(MultiQHead):
    def __init__(self, *, num_q_heads, **head_config):
        nn.Module.__init__(self)
        self.num_q_heads = num_q_heads
        self.qs = nn.ModuleList(ProjectedRLTQHead(**head_config) for _ in range(num_q_heads))


class RLTActorCriticComponent(nn.Module):
    """The actor consumes the reference; critics consume state features and candidate actions."""

    _no_split_modules = ["RLTActor", "MultiQHead"]

    def __init__(self, *, component_version, actor_config, critic_hidden_dims=DEFAULT_HIDDEN_DIMS,
                 num_q_heads=2, critic_input_projection=None):
        super().__init__()
        validate_component_version(component_version)
        widths = normalize_hidden_dims(critic_hidden_dims, "critic.hidden_dims")
        count = positive_width(num_q_heads, "critic.num_q_heads")
        self.critic_input_projection = normalize_critic_input_projection(critic_input_projection)
        self.actor = RLTActor(**actor_config)
        action_width = self.actor.action_dim * self.actor.chunk_size
        if self.critic_input_projection is None:
            self.q_head = MultiQHead(
                hidden_size=self.actor.z_dim + self.actor.proprio_dim, action_feature_dim=action_width,
                hidden_dims=widths, num_q_heads=count, output_dim=1,
            )
        else:
            self.q_head = ProjectedRLTMultiQHead(
                z_dim=self.actor.z_dim, proprio_dim=self.actor.proprio_dim, action_feature_dim=action_width,
                projection=self.critic_input_projection, hidden_dims=widths, num_q_heads=count,
            )
            self._no_split_modules = ["RLTActor", "ProjectedRLTMultiQHead"]
        self.critic_mask_execution = True
        self.critic_input_normalization = "none"

    def q_values(self, obs, actions):
        values = actions.reshape(-1, self.actor.chunk_size, self.actor.action_dim)
        if self.critic_mask_execution and "valid_mask" in obs:
            values = values.masked_fill(~obs["valid_mask"][..., None], 0)
        latent, proprio = obs["z_rl"], obs["proprio"]
        if self.critic_input_normalization == "actor_stats_v1":
            latent = (latent - self.actor.z_mean) / self.actor.z_std
            proprio = (proprio - self.actor.proprio_mean) / self.actor.proprio_std
        features = torch.cat((latent, proprio), -1)
        return self.q_head(features, values.flatten(1)).reshape(values.shape[0], -1)
