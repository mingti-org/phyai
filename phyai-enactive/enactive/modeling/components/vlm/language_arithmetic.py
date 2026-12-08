"""Optional compiled language operators without changing parameters or runtime precision."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from transformers.models.gemma.modeling_gemma import GemmaMLP

from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.arithmetic_spec import GLU_PRODUCT_COMPILE, GLU_PRODUCT_EAGER, GLU_PRODUCT_TRITON_FUSED
from enactive.modeling.ops.config import OperatorSelection
from enactive.modeling.ops.arithmetic import GLU


@dataclass(frozen=True)
class RotaryEmbeddingSpec:
    layout: str
    frequency_arithmetic: str
    frequency_base: float


@dataclass(frozen=True)
class RotaryEmbeddingWithPositions:
    values: tuple[torch.Tensor, torch.Tensor]
    position_ids: torch.Tensor
    spec: RotaryEmbeddingSpec | None = None

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


class CompiledGLUGemmaMLP(GemmaMLP):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        glu = GLU.resolve(GLU_PRODUCT_COMPILE)
        return self.down_proj(glu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.act_fn))


class FusedGLUGemmaMLP(GemmaMLP):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        glu = GLU.resolve(GLU_PRODUCT_TRITON_FUSED)
        return self.down_proj(glu(self.gate_proj(hidden_states), self.up_proj(hidden_states), self.act_fn))


def configure_gemma_glu(
    mlp: GemmaMLP,
    *,
    selection: OperatorSelection | tuple[str, str] | Mapping[str, Any],
) -> None:
    resolved = normalize_optional_operator_selection("glu", selection, default=GLU_PRODUCT_EAGER)
    if resolved in {GLU_PRODUCT_COMPILE, GLU_PRODUCT_TRITON_FUSED}:
        if type(mlp) not in {GemmaMLP, CompiledGLUGemmaMLP, FusedGLUGemmaMLP} or "forward" in mlp.__dict__:
            raise ValueError(
                f"operators.glu={resolved.key!r} requires an ordinary GemmaMLP without a custom forward"
            )
        mlp.__class__ = CompiledGLUGemmaMLP if resolved == GLU_PRODUCT_COMPILE else FusedGLUGemmaMLP
    elif type(mlp) in {CompiledGLUGemmaMLP, FusedGLUGemmaMLP}:
        mlp.__class__ = GemmaMLP
