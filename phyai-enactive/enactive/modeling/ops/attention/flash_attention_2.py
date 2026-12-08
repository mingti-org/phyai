from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from enactive.modeling.ops.attention.common import SDPAMask
from enactive.modeling.ops.attention.contract import AttentionResult
from enactive.modeling.ops.attention.sdpa import sdpa_attention
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2


def flash_attention_2(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> AttentionResult:
    """Run native-GQA FA2, with SDPA fallback for explicit dense masks."""

    if mask is not None:
        result = sdpa_attention(
            query,
            key,
            value,
            mask,
            num_key_value_groups=num_key_value_groups,
            query_scale=query_scale,
        )
        return AttentionResult(
            result.output,
            ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
            result.executed_implementation,
            "dense_attention_mask",
        )
    if query.device.type != "cuda":
        raise RuntimeError(
            f"operators.mot_attention={ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.key!r} requires CUDA tensors"
        )
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"operators.mot_attention={ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.key!r} "
            f"requires float16 or bfloat16 tensors; got {query.dtype}"
        )
    if key.device != query.device or value.device != query.device:
        raise ValueError("FlashAttention query, key, and value must be on the same CUDA device")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("FlashAttention query, key, and value must have the same dtype")

    query_heads = query.shape[1]
    key_value_heads = key.shape[1]
    groups = int(num_key_value_groups)
    if query_heads != key_value_heads * groups:
        raise ValueError(
            "FlashAttention GQA head mismatch: "
            f"query_heads={query_heads}, key_value_heads={key_value_heads}, groups={groups}"
        )
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                scale=query_scale,
                enable_gqa=groups > 1,
            )
    except RuntimeError as exc:
        raise RuntimeError(
            f"operators.mot_attention={ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.key!r} is unavailable "
            "for these CUDA tensors; use scaled_dot_product/torch_sdpa or a supported FP16/BF16 FlashAttention2 shape"
        ) from exc
    return AttentionResult(
        output.transpose(1, 2).contiguous(),
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    )


def flash_attention_2_varlen(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_cu_seqlens: torch.Tensor,
    key_cu_seqlens: torch.Tensor,
    max_query_length: int,
    max_key_length: int,
    query_scale: float | None = None,
) -> torch.Tensor:
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as exc:  # pragma: no cover - CUDA optional dependency
        raise RuntimeError(
            f"operators.mot_attention={ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.key!r} requires flash-attn"
        ) from exc

    return flash_attn_varlen_func(
        query,
        key,
        value,
        query_cu_seqlens,
        key_cu_seqlens,
        max_query_length,
        max_key_length,
        dropout_p=0.0,
        softmax_scale=query_scale,
    )
