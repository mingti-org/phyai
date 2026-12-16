"""Fused BF16 LayerNorm and identity-mode row quantization for vision MLP FC1."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_quant_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    q_ptr,
    sa_ptr,
    h_ptr,
    n_cols,
    eps,
    WRITE_H: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_offset = row.to(tl.int64) * n_cols
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # Stage 30 _layernorm_fwd_kernel, HAS_BIAS=True. Keep n_cols runtime
    # and retain the original division and default affine contraction policy.
    x = tl.load(x_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
    n = n_cols.to(tl.float32)
    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / n
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n
    rstd = tl.rsqrt(var + eps)
    x_hat = diff * rstd
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_hat * w
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = y + b
    h = y.to(tl.bfloat16)
    if WRITE_H:
        tl.store(h_ptr + row_offset + cols, h, mask=mask)

    # Stage 36 quant_kernel<true> consumes the rounded BF16 activation.
    value = h.to(tl.float32)
    maximum = tl.max(tl.where(mask, tl.abs(value), 0.0), axis=0)
    scale = tl.maximum(tl.div_rn(maximum, 127.0), 1.0e-10)
    tl.store(sa_ptr + row, scale)
    inv = tl.div_rn(1.0, scale)
    rounded = tl.inline_asm_elementwise(
        asm="{ .reg .f32 p; mul.rn.f32 p, $1, $2; cvt.rni.s32.f32 $0, p; }",
        constraints="=r,f,f",
        args=[value, inv],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
    tl.store(q_ptr + row_offset + cols, q, mask=mask)


def _byte_range(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.device != device or tensor.shape != shape:
        raise ValueError(f"{name} must be on {device} with shape {shape}")
    if (
        tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_conj()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be contiguous and have resolved view bits")
    start = tensor.data_ptr()
    return name, start, start + tensor.numel() * tensor.element_size()


def norm_quant(x, w, bias, eps, q, sa, h=None):
    """Write preallocated q, sa and optional BF16 h. Return (q, sa) in both modes."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim != 2 or x.shape[1] != 1152 or not 0 < x.shape[0] <= 0x7FFFFFFF:
        raise ValueError("expected x[M,1152] with positive M <= INT32_MAX")
    if not isinstance(eps, (float, int)) or isinstance(eps, bool):
        raise TypeError("pass module.variance_epsilon as a Python scalar")
    m, k = x.shape
    device = x.device
    read = [
        _byte_range("x", x, (m, k), torch.bfloat16, device),
        _byte_range("w", w, (k,), torch.bfloat16, device),
        _byte_range("bias", bias, (k,), torch.bfloat16, device),
    ]
    written = [
        _byte_range("q", q, (m, k), torch.int8, device),
        _byte_range("sa", sa, (m,), torch.float32, device),
    ]
    if h is not None:
        written.append(_byte_range("h", h, (m, k), torch.bfloat16, device))
    for name, start, end in written:
        for other, lo, hi in read:
            if start < hi and lo < end:
                raise ValueError(f"{name} overlaps {other}")
        read.append((name, start, end))

    if torch.cuda.get_device_capability(device) != (8, 7):
        raise ValueError("norm_quant requires SM87")
    # Triton uses the current torch CUDA stream on the active device.
    with torch.cuda.device(device):
        _norm_quant_kernel[(m,)](
            x,
            w,
            bias,
            q,
            sa,
            h if h is not None else x,
            k,
            float(eps),
            WRITE_H=h is not None,
            BLOCK_SIZE=2048,
            num_warps=8,
        )
    return q, sa
