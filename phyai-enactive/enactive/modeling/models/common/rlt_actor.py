"""Lightweight RLT actor, portable independently of the RL training engine.

Architecture follows RLinf's Apache-2.0 RLTMLPPolicy (db66ac56).
The checkpoint declares tanh or identity in its normalized action coordinates.
"""

from __future__ import annotations

import math
import torch
from torch import nn

from enactive.modeling.components.rlt.config import DEFAULT_HIDDEN_DIMS, action_std_buffer, normalize_hidden_dims
from enactive.modeling.models.common.rlt_action import RLTActionEncoding


def resolve_actor_hidden_dims(
    *, hidden_dim: int | None = None, hidden_dims: list[int] | tuple[int, ...] | None = None,
) -> list[int]:
    """Resolve Actor layer widths, including the three-layer scalar form used by v1 artifacts."""
    if hidden_dim is not None and hidden_dims is not None:
        raise ValueError("Specify only one of hidden_dim and hidden_dims for the RLT actor")
    if hidden_dims is None:
        hidden_dims = DEFAULT_HIDDEN_DIMS if hidden_dim is None else [hidden_dim] * 3
    return normalize_hidden_dims(hidden_dims, "actor.hidden_dims")


class RLTActor(nn.Module):
    def __init__(
        self,
        *,
        action_encoding,
        z_dim=2048,
        proprio_dim=14,
        action_dim=14,
        chunk_size=25,
        hidden_dim=None,
        hidden_dims=None,
        action_std=None,
        input_normalization=False,
    ):
        super().__init__()
        self.z_dim, self.proprio_dim = int(z_dim), int(proprio_dim)
        self.action_dim, self.chunk_size = int(action_dim), int(chunk_size)
        if min(self.z_dim, self.proprio_dim, self.action_dim, self.chunk_size) <= 0:
            raise ValueError("RLT actor dimensions must be positive")
        widths = resolve_actor_hidden_dims(hidden_dim=hidden_dim, hidden_dims=hidden_dims)
        self.encoding = RLTActionEncoding(self.action_dim, action_encoding)
        self.output_activation = self.encoding.output_activation
        if self.encoding.uses_proprio_anchor and self.proprio_dim != self.action_dim:
            raise ValueError("Chunk-anchor actor requires matching joint proprio and action dimensions")
        self.input_normalization = bool(input_normalization)
        if self.input_normalization:
            for name, size in (("z", self.z_dim), ("proprio", self.proprio_dim)):
                self.register_buffer(name + "_mean", torch.zeros(size, dtype=torch.float32))
                self.register_buffer(name + "_std", torch.ones(size, dtype=torch.float32))
        width = self.z_dim + self.proprio_dim + self.chunk_size * self.action_dim
        layers = []
        for output_width in widths:
            linear = nn.Linear(width, output_width, dtype=torch.float32)
            nn.init.orthogonal_(linear.weight, math.sqrt(2))
            nn.init.zeros_(linear.bias)
            layers.extend((linear, nn.Tanh()))
            width = output_width
        self.backbone = nn.Sequential(*layers)
        self.actor_mean = nn.Linear(width, self.chunk_size * self.action_dim, dtype=torch.float32)
        nn.init.orthogonal_(self.actor_mean.weight, 0.01 * math.sqrt(2))
        nn.init.zeros_(self.actor_mean.bias)
        # Standard deviation is in normalized coordinates before output activation.
        self.register_buffer("action_std", action_std_buffer(action_std, self.action_dim))

    def reference(self, obs):
        ref = obs["ref_chunk"][:, : self.chunk_size]
        if ref.shape[1:] != (self.chunk_size, self.action_dim):
            raise ValueError("Reference chunk is shorter than the actor horizon or has wrong action width")
        return self.encoding.encode(ref, obs["proprio"])

    def physical_actions(self, obs, **kwargs):
        return self.encoding.decode(self(obs, **kwargs), obs["proprio"])

    @torch.no_grad()
    def fit_input_statistics(self, obs, *, std_floor=0.01):
        """Fit frozen actor-input statistics on the training episode split only."""
        if not self.input_normalization or not math.isfinite(std_floor) or std_floor <= 0:
            raise ValueError("Input statistics require normalization and positive std_floor")
        for name, key in (("z", "z_rl"), ("proprio", "proprio")):
            value = obs[key].float()
            if value.ndim != 2 or len(value) < 2 or not torch.isfinite(value).all():
                raise ValueError("Input statistics require at least two finite observations")
            getattr(self, name + "_mean").copy_(value.mean(0))
            getattr(self, name + "_std").copy_(value.std(0, unbiased=False).clamp_min(std_floor))

    def forward(
        self, obs, *, deterministic=True, reference_dropout=0.0, exploration_scale=1.0, return_distribution=False
    ):
        ref = self.reference(obs)
        if not 0 <= reference_dropout <= 1:
            raise ValueError("reference_dropout must be in [0, 1]")
        if reference_dropout:
            keep = torch.rand(ref.shape[0], 1, 1, device=ref.device) >= reference_dropout
            ref = ref * keep
        z, proprio = obs["z_rl"], obs["proprio"]
        if self.input_normalization:
            z = (z - self.z_mean) / self.z_std
            proprio = (proprio - self.proprio_mean) / self.proprio_std
        # Physical proprio remains untouched for the action encoding/decoder.
        features = torch.cat((ref.flatten(1), z, proprio), dim=-1)
        mean = self.actor_mean(self.backbone(features)).reshape(-1, self.chunk_size, self.action_dim)
        actions = mean
        if not deterministic:
            if not math.isfinite(exploration_scale) or not 0 <= exploration_scale <= 1:
                raise ValueError("exploration_scale must be finite and in [0, 1]")
            actions = actions + torch.randn_like(actions) * self.action_std * exploration_scale
        output = torch.tanh(actions) if self.output_activation == "tanh" else actions
        return (output, mean, actions) if return_distribution else output
