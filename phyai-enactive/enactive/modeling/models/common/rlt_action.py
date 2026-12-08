"""Checkpoint-owned RLT action coordinates: anchored targets or affine commands."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from enactive.core.common.joint_action import validate_joint_delta_mask


def validate_actor_output_activation(config: Mapping) -> str:
    """Resolve the checkpoint's Actor output map. Older actors used tanh."""
    activation = config.get("output_activation", "tanh")
    if type(activation) is not str or activation not in {"tanh", "identity"}:
        raise ValueError("action_encoding.output_activation must be tanh or identity")
    return activation


class RLTActionEncoding(nn.Module):
    def __init__(self, action_dim: int, config: dict):
        super().__init__()
        if not isinstance(config, dict) or config.get("version") not in {"chunk_anchor_v1", "direct_affine_v1"}:
            raise ValueError("RLT requires explicit chunk_anchor_v1 or direct_affine_v1 action_encoding")
        self.output_activation = validate_actor_output_activation(config)
        self.uses_proprio_anchor = config["version"] == "chunk_anchor_v1"
        if self.uses_proprio_anchor:
            mask = validate_joint_delta_mask(config["delta_mask"], action_dim=action_dim)
            if not any(mask):
                raise ValueError("Chunk-anchor encoding requires joint delta dimensions")
            self.register_buffer("delta_mask", torch.tensor(mask, dtype=torch.bool))
        elif "delta_mask" in config:
            raise ValueError("Direct affine commands do not use a proprio delta_mask")
        for key in ("scale", "center", "source_to_robot_scale", "source_to_robot_offset"):
            value = torch.tensor(config[key], dtype=torch.float32)
            if value.shape != (action_dim,) or not torch.isfinite(value).all():
                raise ValueError(f"action_encoding.{key} must contain {action_dim} finite values")
            if key == "scale" and (value <= 0).any():
                raise ValueError("Action normalization scale must be positive")
            if key == "source_to_robot_scale" and (value.abs() < 1e-8).any():
                raise ValueError("Source-to-robot action mapping must be invertible")
            self.register_buffer(key, value)
        if self.uses_proprio_anchor and self.center[self.delta_mask].ne(0).any():
            raise ValueError("Relative joint normalization must be centered at zero")

    def _anchor(self, proprio: torch.Tensor) -> torch.Tensor:
        if not self.uses_proprio_anchor:
            return self.center[None, None, :]
        if proprio.ndim != 2 or proprio.shape[-1] != self.scale.numel():
            raise ValueError("Chunk anchor requires matching [batch, action_dim] robot proprio")
        return torch.where(self.delta_mask, proprio, self.center)[:, None, :]

    def to_robot(self, source_actions: torch.Tensor) -> torch.Tensor:
        return source_actions * self.source_to_robot_scale + self.source_to_robot_offset

    def encode(self, source_actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.encode_robot(self.to_robot(source_actions), proprio)

    def encode_robot(self, robot_actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Encode [batch, steps, action_dim] targets already in robot coordinates."""
        # Do not clamp: clipping a teacher target or an execution receipt would
        # hide a contract violation and misrepresent the transition to the critic.
        return (robot_actions - self._anchor(proprio)) / self.scale

    def decode_robot(self, normalized_actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self._anchor(proprio) + normalized_actions * self.scale

    def decode(self, normalized_actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        # Preserve source policy coordinates; the environment applies any
        # source-to-robot mapping exactly once.
        return (
            self.decode_robot(normalized_actions, proprio) - self.source_to_robot_offset
        ) / self.source_to_robot_scale
