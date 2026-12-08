from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _postscale_bias_kernel(
    logits_ptr,
    mask_ptr,
    output_ptr,
    size,
    scale,
    sentinel,
    HEADS: tl.constexpr,
    QUERY: tl.constexpr,
    KEYS: tl.constexpr,
    MASK_BATCH: tl.constexpr,
    MASK_QUERY: tl.constexpr,
    MASK_KEY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < size
    key = offsets % KEYS
    query = (offsets // KEYS) % QUERY
    batch = offsets // (KEYS * QUERY * HEADS)
    keep = tl.load(mask_ptr + batch * MASK_BATCH + query * MASK_QUERY + key * MASK_KEY, mask=live, other=True)
    logits = tl.load(logits_ptr + offsets, mask=live, other=0)
    scaled = (logits.to(tl.float32) * scale).to(logits.dtype).to(tl.float32)
    bias = tl.where(keep, 0.0, sentinel)
    tl.store(output_ptr + offsets, scaled + bias, mask=live)


class _PostscaleBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, mask, scale):
        ctx.scale = scale
        _, heads, queries, keys = logits.shape
        output = torch.empty_like(logits)
        with torch.cuda.device(logits.device):
            _postscale_bias_kernel[(triton.cdiv(logits.numel(), 1024),)](
                logits,
                mask,
                output,
                logits.numel(),
                scale,
                torch.finfo(logits.dtype).min,
                heads,
                queries,
                keys,
                *mask.stride(),
                1024,
                enable_fp_fusion=False,
            )
        return output

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.scale, None, None


postscale_bias = _PostscaleBias.apply
