from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from enactive.modeling.ops.arithmetic import VISION_QUERY_SCALE
from enactive.modeling.ops.selection_spec import OperatorSelection


def attention_with_input_dtype(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: OperatorSelection | tuple[str, str] | Mapping[str, Any],
    dropout: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map BHSD Q/K/V to BSHD output and BHSS attention weights."""
    scaled_query = VISION_QUERY_SCALE.resolve(scaling)(query)
    weights = torch.matmul(scaled_query, key.transpose(-1, -2))
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            weights = weights.masked_fill(~attention_mask.to(device=query.device), torch.finfo(weights.dtype).min)
        else:
            weights = weights + attention_mask.to(device=query.device, dtype=weights.dtype)
    weights = F.softmax(weights, dim=-1, dtype=query.dtype)
    if dropout:
        weights = F.dropout(weights, p=dropout, training=training)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights
