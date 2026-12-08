# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright (c) 2025 Weikai Xie.
# SPDX-License-Identifier: Apache-2.0

"""Shared action and timestep encoding primitives used by Enactive action generators."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Encode ``[batch, horizon]`` timesteps as sinusoidal features."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float()
        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(
            half_dim,
            dtype=torch.float,
            device=timesteps.device,
        ) * (torch.log(torch.tensor(10000.0)) / half_dim)
        frequencies = timesteps.unsqueeze(-1) * exponent.exp()
        return torch.cat([torch.sin(frequencies), torch.cos(frequencies)], dim=-1)


class CategorySpecificLinear(nn.Module):
    """Apply category-selected parameters to ``[batch, tokens, input_dim]`` inputs.

    Parameters retain their storage dtype; selected weights and biases follow
    the input dtype so FP32 optimizer parameters can serve BF16 activations.
    """

    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        selected_W = self.W[cat_ids].to(dtype=x.dtype)
        selected_b = self.b[cat_ids].to(dtype=x.dtype)
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    """Encode actions ``[B, T, D]`` with per-token timesteps ``[B, T]`` and IDs ``[B]``.

    A generator using one timestep per sample expands it to the action horizon
    before calling this shared layer. Parameter names define the checkpoint ABI.
    """

    def __init__(self, action_dim: int, hidden_size: int, num_embodiments: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(
        self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor
    ) -> torch.Tensor:
        if timesteps.shape != actions.shape[:2]:
            raise ValueError(
                f"timesteps must have shape {tuple(actions.shape[:2])}, got {tuple(timesteps.shape)}"
            )
        action_features = self.W1(actions, cat_ids)
        time_features = self.pos_encoding(timesteps).to(dtype=action_features.dtype)
        features = torch.cat([action_features, time_features], dim=-1)
        return self.W3(swish(self.W2(features, cat_ids)), cat_ids)


__all__ = [
    "CategorySpecificLinear",
    "CategorySpecificMLP",
    "MultiEmbodimentActionEncoder",
    "SinusoidalPositionalEncoding",
    "swish",
]
