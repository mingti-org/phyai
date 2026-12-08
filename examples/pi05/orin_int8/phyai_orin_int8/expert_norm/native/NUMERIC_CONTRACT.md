# Stage42 numeric contract

This is a forward-only, preallocated Triton implementation for the expert's
single-step `[10,1024]` rows and one shared `[1,3072]` modulation row. It has
one fused launch per call, specialized for either AdaRMS + quantization or
BF16 residual addcmul + AdaRMS + quantization. There is no runtime fallback,
autotuning, allocation of output tensors, or synchronization in this API.

The implementation targets these exact local references, which are not edited:

- `AIwork/30_Orin_gateup与流水线优化_20261127/mapping/source_snapshot/_extra/phyai-kernel/phyai_kernel/triton/ada_rms_norm.py`,
  `_adarmsnorm_fwd_kernel`, `BLOCK_SIZE=1024`, `num_warps=4`.
- `AIwork/28_Orin_PhyAI_融合优化_20261127/fusion.cu`,
  `quant_cached_kernel<1024,256,false>`.
- For the optional residual prefix, the original operation is
  `torch.addcmul(residual, branch, gate_prev)` with its default `value=1` and
  a BF16 result. `branch` is the API's `x` argument in this mode.

Import with the stage42 directory on `sys.path`:

```python
from native.ops import launch

result = launch(x, modulation, q, scales, gate_out, normalized_out)
# result == (q, scales, gate_out, normalized_out, None), by object identity.

result = launch(
    branch, modulation, q, scales, gate_out, normalized_out,
    residual=residual, residual_gate=gate_prev, residual_out=updated,
)
# result == (q, scales, gate_out, normalized_out, updated), by object identity.
```

Every tensor is contiguous, strided, and on the same CUDA device. The API
validates shape, dtype, device, and overlap using metadata. Buffers belong
to the caller. There is no content-dependent host validation or host readback.

| Argument | Shape | Dtype | Requirement |
| --- | --- | --- | --- |
| `x` | `[10,1024]` | BF16 | Input; branch when residual is supplied |
| `modulation` | `[1,3072]` | BF16 or FP32 | One step, split into scale/shift/gate |
| `q` | `[10,1024]` | int8 | Output codes |
| `scales` | `[10]` | FP32 | Output quantization scales |
| `gate_out` | `[1,1024]` | BF16 | Output from modulation's final 1024 values |
| `normalized_out` | `[10,1024]` | BF16 | Output debug/normalized values; may be `None` |
| `residual` | `[10,1024]` | BF16 | Optional original residual |
| `residual_gate` | `[1,1024]` | BF16 | Required with residual; broadcasts over rows |
| `residual_out` | `[10,1024]` | BF16 | Required with residual; updated residual output |

`launch` returns `(q, scales, gate_out, normalized_out, residual_out)` without
waiting for completion, on the current PyTorch stream for `x.device`.
`eps` defaults to `1e-6`; it must round to a positive finite FP32 value.
`num_warps` must be the integer `4`; alternative warp counts are rejected.
The kernel grid is exactly `(10,)` with one 1024-element row per program.
There is no autograd implementation.

Outputs must be mutually disjoint. `residual_out` may exactly alias `residual`
or `x`, and `normalized_out` may exactly alias `x`. Other output/input overlaps,
including partial row overlaps and writes overlapping shared modulation or
`residual_gate`, are rejected. If an allowed alias also overlaps another live
input, that input must independently satisfy the overlap rules. In particular,
`gate_out` cannot overwrite `residual_gate` while other programs still read it.
Without a residual, both residual-specific arguments must be `None`.

The numeric sequence below is the intended comparison contract, not a report
of GPU validation. FP32 operations have their ordinary rounding unless a
specific instruction is stated. Both BF16 casts use round-to-nearest-even.

1. Without a residual, convert BF16 `x` to FP32. With a residual, load BF16
   `branch`, `residual`, and `gate_prev` as FP32, form
   `fma(branch, gate_prev, residual)`, round to BF16, store `residual_out`,
   and convert this rounded value back to FP32 before any RMS work. There
   is no separate BF16 product. For BF16 operands with a representable normal
   FP32 product, that product is exact in FP32, so an FP32 fused add and a
   separate FP32 multiply/add agree. The target PyTorch build's addcmul must
   still be compared directly, including adversarial rounding cases.
2. Retain the reference's source-level RMS expressions:
   `var = tl.sum(x * x, axis=0) / n_cols`, `rstd = tl.rsqrt(var + eps)`,
   `x_hat = x * rstd`. `n_cols=1024` and `eps` remain runtime arguments as
   in the reference; `BLOCK_SIZE=1024` and `num_warps=4` are fixed.
   `tl.rsqrt` is the same Triton primitive as the reference, rather than a
   replacement using sqrt followed by division.
3. Load the shared scale and shift chunks as FP32 and evaluate
   `out = x_hat * (1.0 + scale) + shift` with `enable_fp_fusion=True`,
   preserving the reference's default affine FMA behavior. Cast to BF16.
   Materialize this value if `normalized_out` is supplied; in all cases,
   convert the BF16 value back to FP32 for quantization. The FP32 affine
   result must never bypass this BF16 boundary.
4. Reduce the absolute maximum of those rounded values. The CUDA reference
   uses 256 threads, eight values per active thread, and `fmaxf` reductions.
   Finite maximum is order-independent, so Triton's rowwise `tl.max` has
   the same mathematical result. Magnitudes of NaNs are replaced with zero
   to reproduce the reference's zero-initialized, NaN-ignoring max reduction;
   nonfinite rows remain outside the validated domain below.
5. Store `scale_q = max(div_rn(amax, 127.0f), 1e-10f)` in FP32. Form the
   inverse with a second independent RN division, `div_rn(1.0f, scale_q)`.
   Both divisions use `tl.div_rn`; the clamp uses the FP32 representation
   of `1e-10`. Do not use `/` or a reciprocal approximation for either
   quantization division. This is the original inverse-multiply sequence,
   rather than directly dividing each normalized value by the row scale.
6. Multiply each rounded normalized FP32 value by the inverse using explicit
   PTX `mul.rn.f32`. Convert with `cvt.rni.s32.f32` (nearest integer, ties
   to even), clamp the integer to `[-127,127]`, then store signed int8.
   Conversion is deliberately independent of Triton's default float-to-int
   truncation. For a zero normalized row, the scale is FP32 `1e-10` and
   all codes are zero.
7. Program zero alone writes the shared BF16 gate from modulation's final
   chunk. In residual mode this new gate is distinct from the previous
   gate supplied as `residual_gate`.

The intended domain is finite inference activations/modulation with finite
normal FP32 intermediates (or exact zeros). NaN/Inf behavior, FP32 overflow,
and denormal/flush-to-zero differences across PyTorch/CUDA/Triton builds
are not certified by this implementation. No host scan enforces that domain.
FP32 modulation is supported by applying the same reference casts, but BF16
modulation is the primary stage42 use case.

Only local Python AST parsing and host-side API checks are performed here.
No GPU execution, Triton compilation, timing, or numerical equality is claimed.
Four warps and the same source expressions constrain the RMS reduction;
compiler layout decisions can still affect FP32 sum order. The main runner
must compare the compiled kernel to the exact reference on the target Orin
and Triton/PyTorch versions. Compiler version changes require revalidation.

The main runner should require bitwise equality of BF16 normalized output,
BF16 gate, int8 codes, FP32 scale bit patterns, and BF16 residual output against
`torch.addcmul -> adarmsnorm -> quant_cached_kernel<1024,256,false>` (omit
addcmul in the non-residual mode). Cover zero rows, amax values around the
`127 * 1e-10` scale-clamp boundary, quantization half-integers of both signs,
BF16 affine/residual rounding ties, changing per-step modulation, both debug
store modes, and supported exact aliases. Compare residual output separately
before diagnosing RMS differences. Check the same graph/capture and stream
usage intended by the integration. Performance claims require target timing.
