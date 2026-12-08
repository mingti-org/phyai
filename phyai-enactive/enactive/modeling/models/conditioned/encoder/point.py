from __future__ import annotations

import torch
import torch.nn as nn


class PointGoalEncoder(nn.Module):
    """Encode goal poses ``[B, 4]`` (x, y, z, yaw) as ``[B, num_tokens, embed_dim]``.

    A two-layer MLP produces one embedding, repeated across the token sequence.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_tokens: int = 16,
        mlp_hidden_multiplier: int = 2,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        hidden = mlp_hidden_multiplier * embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if points.dim() != 2 or points.size(-1) != 4:
            raise ValueError(f"points must have shape (B, 4); got {tuple(points.shape)}")
        embedding = self.mlp(points)
        return embedding.unsqueeze(1).expand(points.shape[0], self.num_tokens, self.embed_dim).contiguous()
