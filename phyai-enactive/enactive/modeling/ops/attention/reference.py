from __future__ import annotations

import torch

from enactive.modeling.ops.attention.common import SDPAMask, repeat_kv_heads
from enactive.modeling.ops.attention.contract import AttentionResult
from enactive.modeling.ops.attention_spec import (
    ATTENTION_POSTSCALED_FP32_EAGER,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
)


def qk_softmax_fp32_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> AttentionResult:
    """Scale Q in its input dtype, accumulate grouped QK and softmax in FP32."""

    if isinstance(mask, SDPAMask):
        mask = mask.mask
    batch, query_heads, query_length, head_dim = query.shape
    key_value_heads = key.shape[1]
    groups = int(num_key_value_groups)
    if query_heads != key_value_heads * groups:
        raise ValueError(
            "MoT attention head mismatch: "
            f"query_heads={query_heads}, key_value_heads={key_value_heads}, groups={groups}"
        )
    scaling = query.shape[-1] ** -0.5 if query_scale is None else float(query_scale)
    scaled_query = query * scaling
    grouped_query = scaled_query.reshape(
        batch,
        key_value_heads,
        groups,
        query_length,
        head_dim,
    ).permute(0, 3, 1, 2, 4)
    sequenced_key = key.permute(0, 2, 1, 3)
    with torch.autocast(device_type=query.device.type, enabled=False):
        attention_weights = torch.einsum(
            "btkgh,bskh->bkgts",
            grouped_query.to(dtype=torch.float32),
            sequenced_key.to(dtype=torch.float32),
        )
    if mask is not None:
        attention_weights = attention_weights.masked_fill(
            ~mask[:, None, None, :, :],
            -2.3819763e38,
        )
    attention_weights = torch.softmax(attention_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    sequenced_value = value.permute(0, 2, 1, 3)
    encoded = torch.einsum("bkgts,bskh->btkgh", attention_weights, sequenced_value)
    output = encoded.reshape(batch, query_length, query_heads, head_dim).contiguous()
    return AttentionResult(output, ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_QK_SOFTMAX_FP32_EAGER)


def postscaled_fp32_eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> AttentionResult:
    """Repeat KV heads and scale QK logits using the eager attention formula."""

    if isinstance(mask, SDPAMask):
        mask = mask.mask
    output = postscaled_fp32_attention_output(
        query, key, value, mask, num_key_value_groups, query_scale, eager_postscale
    )
    return AttentionResult(output, ATTENTION_POSTSCALED_FP32_EAGER, ATTENTION_POSTSCALED_FP32_EAGER)


def postscaled_fp32_attention_output(query, key, value, mask, groups, query_scale, postscale):
    key = repeat_kv_heads(key, int(groups))
    value = repeat_kv_heads(value, int(groups))
    scaling = query.shape[-1] ** -0.5 if query_scale is None else float(query_scale)
    attention_weights = postscale(torch.matmul(query, key.transpose(-2, -1)), mask, scaling)
    attention_weights = torch.softmax(attention_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    encoded = torch.matmul(attention_weights, value)
    return encoded.transpose(1, 2).contiguous()


def eager_postscale(logits, mask, scaling):
    logits.mul_(scaling)
    if mask is None:
        return logits
    bias = torch.zeros_like(mask, dtype=logits.dtype).masked_fill_(
        ~mask, torch.finfo(logits.dtype).min
    ).unsqueeze(1)
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return logits + bias
    return logits.add_(bias)
