"""Stage42 rowwise AdaRMS + int8 quantization, with optional BF16 residual."""

import triton
import triton.language as tl


@triton.jit
def _norm_quant_kernel(
    x_ptr,
    mod_ptr,
    q_ptr,
    scales_ptr,
    gate_ptr,
    normalized_ptr,
    residual_ptr,
    residual_gate_ptr,
    residual_out_ptr,
    x_row_stride,
    normalized_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    WITH_RESIDUAL: tl.constexpr,
    WRITE_NORMALIZED: tl.constexpr,
):
    # Keep the reference's single-row, 1024-element, four-warp RMS topology.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)

    if WITH_RESIDUAL:
        residual = tl.load(residual_ptr + row * n_cols + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        gate_prev = tl.load(residual_gate_ptr + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        # torch.addcmul(value=1): fp32 arithmetic, then a real BF16 boundary.
        updated = tl.fma(x, gate_prev, residual).to(
            tl.bfloat16, fp_downcast_rounding="rtne"
        )
        tl.store(residual_out_ptr + row * n_cols + cols, updated, mask=mask)
        x = updated.to(tl.float32)

    # Same expressions as _adarmsnorm_fwd_kernel; keep affine FMA enabled.
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    x_hat = x * rstd
    scale = tl.load(mod_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(mod_ptr + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    out = x_hat * (1.0 + scale) + shift
    normalized = out.to(tl.bfloat16, fp_downcast_rounding="rtne")
    if WRITE_NORMALIZED:
        tl.store(
            normalized_ptr + row * normalized_row_stride + cols,
            normalized,
            mask=mask,
        )

    # Quantization must consume the rounded BF16 value, even without debug.
    value = normalized.to(tl.float32)
    magnitude = tl.abs(value)
    # CUDA fmaxf starts at zero and ignores NaNs. Finite rows are the contract.
    magnitude = tl.where(magnitude == magnitude, magnitude, 0.0)
    amax = tl.max(magnitude, axis=0)
    row_scale = tl.maximum(tl.div_rn(amax, 127.0), 1.0e-10)
    tl.store(scales_ptr + row, row_scale)
    inverse = tl.div_rn(1.0, row_scale)

    # Match __float2int_rn(__fmul_rn(value, inverse)); no reciprocal shortcut,
    # truncating float-to-int conversion, or multiply/add contraction here.
    code = tl.inline_asm_elementwise(
        asm="""{
            .reg .f32 scaled;
            mul.rn.f32 scaled, $1, $2;
            cvt.rni.s32.f32 $0, scaled;
        }""",
        constraints="=r,f,f",
        args=[value, inverse],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    code = tl.maximum(-127, tl.minimum(127, code))
    tl.store(q_ptr + row * n_cols + cols, code.to(tl.int8), mask=mask)

    # All ten rows share one modulation row; exactly one writes the gate.
    if row == 0:
        gate = tl.load(mod_ptr + 2 * n_cols + cols, mask=mask, other=0.0)
        tl.store(gate_ptr + cols, gate.to(tl.bfloat16), mask=mask)
