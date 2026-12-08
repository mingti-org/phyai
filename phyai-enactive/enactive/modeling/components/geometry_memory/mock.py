from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from enactive.modeling.components.geometry_memory.base import GeometryMemoryEncoder, GeometryMemoryOutput
from enactive.modeling.components.geometry_memory.config import normalize_geometry_memory_config


class MockGeometryMemoryEncoder(GeometryMemoryEncoder):
    """Small deterministic geometry encoder for smoke tests.

    It is not a model-quality backend. It only verifies that dataset, projector,
    Qwen understanding fusion, and action-flow wiring can train end-to-end without VGGT
    gated weights.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        self.config = normalize_geometry_memory_config(config)
        self.output_dim = int(self.config.get("mock_output_dim", 64))

    def forward(
        self,
        images: torch.Tensor | None = None,
        *,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        arc_gap_m: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> GeometryMemoryOutput:
        del pose_delta, frame_gaps, arc_gap_m, intrinsics
        if images is None:
            return GeometryMemoryOutput()
        if images.ndim == 4:
            images = images.unsqueeze(0)
        x = images.float()
        if float(x.detach().amax().item()) > 2.0:
            x = x / 255.0
        pooled = F.adaptive_avg_pool2d(x.flatten(0, 1), output_size=(4, 4)).flatten(1)
        batch, frames = images.shape[:2]
        pooled = pooled.reshape(batch, frames, -1)
        if pooled.shape[-1] < self.output_dim:
            pooled = F.pad(pooled, (0, self.output_dim - pooled.shape[-1]))
        tokens = pooled[..., : self.output_dim]
        token_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        token_type = torch.zeros(tokens.shape[:2], dtype=torch.long, device=tokens.device)
        return GeometryMemoryOutput(
            tokens=tokens,
            token_mask=token_mask,
            token_type=token_type,
            diagnostics={"mock_geometry_tokens": float(tokens.shape[1])},
        )
