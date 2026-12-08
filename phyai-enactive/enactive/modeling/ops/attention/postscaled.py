from __future__ import annotations

import torch

from enactive.modeling.ops.attention.common import SDPAMask
from enactive.modeling.ops.attention.contract import AttentionResult
from enactive.modeling.ops.attention.reference import eager_postscale, postscaled_fp32_attention_output
from enactive.modeling.ops.attention_spec import ATTENTION_POSTSCALED_FP32_EAGER, ATTENTION_POSTSCALED_FP32_TRITON


def _fallback_reason(logits, mask):
    if not logits.is_cuda:
        return "requires_cuda"
    if mask is None:
        return "no_mask"
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_dtype"
    if (
        mask.dtype != torch.bool
        or mask.device != logits.device
        or mask.shape != (logits.shape[0], logits.shape[2], logits.shape[3])
        or not logits.is_contiguous()
        or any(stride >= 2**31 for stride in mask.stride())
        or mask.numel() >= 2**31
    ):
        return "unsupported_layout"
    if not 0 < logits.numel() < 2**31:
        return "input_size"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return "graph_transform"
    if torch.autograd.forward_ad.unpack_dual(logits).tangent is not None:
        return "forward_ad"
    return None


def postscaled_fp32_triton_attention(
    query,
    key,
    value,
    mask,
    *,
    num_key_value_groups=1,
    query_scale=None,
):
    if isinstance(mask, SDPAMask):
        mask = mask.mask
    fallback = None

    def postscale(logits, visibility, scale):
        nonlocal fallback
        fallback = _fallback_reason(logits, visibility)
        if fallback is None:
            try:
                from enactive.modeling.ops.attention.postscale_triton import postscale_bias
            except ModuleNotFoundError as error:
                if error.name != "triton":
                    raise
                fallback = "triton_unavailable"
            else:
                return postscale_bias(logits, visibility, scale)
        return eager_postscale(logits, visibility, scale)

    output = postscaled_fp32_attention_output(
        query, key, value, mask, num_key_value_groups, query_scale, postscale
    )
    return AttentionResult(
        output,
        ATTENTION_POSTSCALED_FP32_TRITON,
        ATTENTION_POSTSCALED_FP32_EAGER if fallback else ATTENTION_POSTSCALED_FP32_TRITON,
        fallback,
    )
