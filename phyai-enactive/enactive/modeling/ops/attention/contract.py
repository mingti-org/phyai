from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from enactive.modeling.ops.attention.common import SDPAMask
from enactive.modeling.ops.selection_spec import OperatorSelection


@dataclass(frozen=True)
class AttentionResult:
    """Attention output and the two-part operator selection that produced it.

    ``output`` is contiguous ``[B, Q, H, D]``. Metadata is per call and holds
    neither module state nor a history of tensors or autograd graphs.
    """

    output: torch.Tensor
    requested_implementation: OperatorSelection
    executed_implementation: OperatorSelection
    fallback_reason: str | None = None


class ProjectedAttentionOperator(Protocol):
    """Attention on projected BHSD Q/K/V, returning contiguous BQHD output."""

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | SDPAMask | None,
        *,
        num_key_value_groups: int = 1,
        query_scale: float | None = None,
    ) -> AttentionResult: ...
