from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class GeometryMemoryOutput:
    """Canonical geometry-memory output before projection into VLM hidden space."""

    tokens: torch.Tensor | None = None
    token_mask: torch.Tensor | None = None
    token_type: torch.Tensor | None = None
    token_pos: torch.Tensor | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, torch.Tensor] | None = None


class GeometryMemoryEncoder(nn.Module):
    """Base interface for history-to-geometry encoders such as VGGT-Omega."""

    def forward(
        self,
        images: torch.Tensor | None = None,
        *,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        arc_gap_m: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> GeometryMemoryOutput:
        raise NotImplementedError


class NullGeometryMemoryEncoder(GeometryMemoryEncoder):
    """Disabled geometry memory. Keeps call sites simple and side-effect free."""

    def forward(self, *args, **kwargs) -> GeometryMemoryOutput:
        del args, kwargs
        return GeometryMemoryOutput()


class GeometryTokenProjector(nn.Module):
    """Project VGGT-Omega geometry tokens into the VLM hidden dimension.

    Paper-aligned design (VGGT-Omega arXiv:2605.15195): the registers (and the
    optional text-alignment embedding from the 256-text checkpoint) are passed
    through a single Linear + LayerNorm, then concatenated to the VLM input
    stream.

    When ``output_dim`` / ``input_dim`` are not provided the projector is a
    parameter-free stub so the geometry-disabled path (e.g. Run31) adds nothing
    to ``named_parameters`` and DeepSpeed wrap-up stays clean.
    """

    def __init__(
        self,
        *,
        output_dim: int | None,
        input_dim: int | None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self._enabled = output_dim is not None and input_dim is not None
        if not self._enabled:
            self.output_dim = None
            self.input_dim = None
            return

        self.output_dim = int(output_dim)
        self.input_dim = int(input_dim)
        self.proj = nn.Linear(self.input_dim, self.output_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(self.output_dim)

    def forward(
        self,
        output: GeometryMemoryOutput,
        *,
        target_dtype: torch.dtype,
        target_device: torch.device | str,
        target_dim: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if output.tokens is None or not self._enabled:
            return {}
        if target_dim is not None and int(target_dim) != self.output_dim:
            raise ValueError(
                f"GeometryTokenProjector configured for output_dim={self.output_dim}, "
                f"but received target_dim={target_dim}"
            )

        tokens = output.tokens.to(device=target_device, dtype=target_dtype)
        if tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"GeometryTokenProjector configured for input_dim={self.input_dim}, "
                f"but received tokens with last-dim={tokens.shape[-1]}"
            )

        embeds = self.out_norm(self.dropout(self.proj(tokens)))

        if output.token_mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device)
        else:
            mask = output.token_mask.to(device=embeds.device, dtype=torch.bool)

        return {
            "geometry_inputs_embeds": embeds,
            "geometry_attention_mask": mask,
            "geometry_token_type_ids": None,
        }
