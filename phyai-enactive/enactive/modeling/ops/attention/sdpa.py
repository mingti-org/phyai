from __future__ import annotations

import torch
import torch.nn.functional as F

from enactive.modeling.ops.attention.common import SDPAMask, repeat_kv_heads
from enactive.modeling.ops.attention.contract import AttentionResult
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA


def sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> AttentionResult:
    """Run SDPA, preserving finite-sentinel behavior for fully masked queries."""

    groups = int(num_key_value_groups)
    grouped_value_states = value
    key = repeat_kv_heads(key, groups)
    value = repeat_kv_heads(value, groups)
    prepared = None
    if mask is not None:
        sdpa_mask = mask if isinstance(mask, SDPAMask) else SDPAMask(mask)
        prepared = sdpa_mask.prepare(
            dtype=query.dtype, device=query.device, key_length=value.shape[-2],
        )
    attn_output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=prepared[0] if prepared is not None else None,
        dropout_p=0.0,
        scale=query_scale,
    )
    if prepared is not None:
        _, fully_masked_queries, uniform_probabilities = prepared
        grouped_fully_masked_output = torch.einsum(
            "s,bhsd->bhd",
            uniform_probabilities,
            grouped_value_states,
        )
        fully_masked_output = repeat_kv_heads(
            grouped_fully_masked_output.unsqueeze(2),
            groups,
        ).squeeze(2)
        attn_output = torch.where(
            fully_masked_queries[:, None, :, None],
            fully_masked_output.unsqueeze(2),
            attn_output,
        )
    return AttentionResult(
        attn_output.transpose(1, 2).contiguous(),
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )
