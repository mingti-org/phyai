"""Self-contained Triton chunked Gated DeltaNet (GDN) prefill for Iluvatar GPU.

Adapted from Flash Linear Attention (FLA, MIT License) with all NVIDIA PTX
inline assembly (``softplus_nv``, Blackwell workarounds) replaced by portable
Triton math and with inference-only simplifications (no backward tensors ``A`` /
``rstd``, fused gate-cumsum + beta-sigmoid, direct writes to caller
output/state buffers, and always-on device-side static chunk indices for CUDA
Graph compatibility).

MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from phyai_kernel.iluvatar._gdn import checked_offsets, prepare_buffers
from phyai_kernel.iluvatar.norm import _tensors_overlap

_RCP_LN2 = tl.constexpr(1.4426950408889634)
_CHUNK_SIZE: int = 64


@triton.jit
def _unflatten_pid(X, Y=None):
    pid = tl.program_id(0).to(tl.int64)
    if Y is None:
        return pid % X, pid // X
    else:
        return pid % X, (pid // X) % Y, pid // (X * Y)


@triton.jit
def _softplus(x):
    x_f32 = x.to(tl.float32)
    # Correct for rounding in 1 + exp(x), which can otherwise erase the
    # entire negative tail before multiplication by exp(A_log).
    e = tl.exp(tl.minimum(x_f32, 20.0))
    u = 1.0 + e
    log1p = tl.where(u == 1.0, e, tl.log(u) * (e / (u - 1.0)))
    return tl.where(x_f32 > 20.0, x_f32, log1p)


@triton.jit
def _exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def _apply_decay(value, exponent):
    # A prefix factor can underflow before a large state is scaled. Keep
    # each factor normal while the product can still affect FP32 output.
    first = tl.maximum(exponent, -120.0)
    rest = exponent - first
    second = tl.maximum(rest, -120.0)
    return ((value * _exp2(first)) * _exp2(second)) * _exp2(rest - second)


# ---------------------------------------------------------------------------
# 1. Inference-only L2-norm (no rstd write)
# ---------------------------------------------------------------------------


@triton.autotune(
    configs=[
        triton.Config({"BT": BT}, num_warps=nw)
        for BT in (16, 32, 64)
        for nw in (2, 4, 8)
    ],
    key=["D"],
)
@triton.jit(do_not_specialize=["T"])
def _l2norm_fwd_kernel(
    x,
    y,
    eps,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    p_x = x + o_t[:, None] * D + o_d[None, :]
    p_y = y + o_t[:, None] * D + o_d[None, :]

    b_x = tl.load(p_x, mask=m_x, other=0.0).to(tl.float32)
    if x.dtype.element_ty != tl.float16:
        # Scale only rows at risk of overflowing the FP32 sum of squares.
        scale = tl.where(tl.max(tl.abs(b_x), axis=1) > 2.0**59, 2.0**-72, 1.0)
        b_x = b_x * scale[:, None]
        row_eps = eps * scale * scale
    else:
        row_eps = eps
    b_rstd = 1.0 / tl.sqrt(tl.sum(b_x * b_x, axis=1) + row_eps)
    b_y = b_x * b_rstd[:, None]
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)


def _l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    shape = x.shape
    D = shape[-1]
    x_2d = x.contiguous().view(-1, D)
    T = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)
    if T == 0:
        return y_2d.view(shape)
    BD = triton.next_power_of_2(D)

    def grid(meta):
        return (triton.cdiv(T, meta["BT"]),)

    _l2norm_fwd_kernel[grid](x_2d, y_2d, eps, T, D=D, BD=BD)
    return y_2d.view(shape)


# ---------------------------------------------------------------------------
# 2. Fused gate activation + chunk-local cumsum (base-2) + beta sigmoid
# ---------------------------------------------------------------------------


@triton.autotune(
    configs=[triton.Config({}, num_warps=nw) for nw in (1, 2, 4)],
    key=["H", "BT", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gate_cumsum_beta_kernel(
    a,
    b,
    A_log,
    dt_bias,
    g_out,
    beta_out,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr,
):
    i_bh, i_t = _unflatten_pid(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    offs = (bos + o_t) * H + i_h

    b_a = tl.load(a + offs, mask=m_t, other=0.0).to(tl.float32)
    b_bias = tl.load(dt_bias + i_h).to(tl.float32)
    b_A = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    b_gate = -b_A * _softplus(b_a + b_bias)
    # exp2(-150) already rounds to zero in FP32. Bound each increment,
    # not the prefix: a reset must not erase subsequent interval decays.
    log2_decay = tl.maximum(b_gate * _RCP_LN2, -150.0)
    b_g = tl.cumsum(log2_decay, axis=0)
    tl.store(g_out + offs, b_g, mask=m_t)

    b_b = tl.load(b + offs, mask=m_t, other=0.0).to(tl.float32)
    tl.store(beta_out + offs, tl.sigmoid(b_b), mask=m_t)


# ---------------------------------------------------------------------------
# 3. Intra-chunk 16x16 -> 32x32 diagonal solve & 64x64 merge + WY (w, u)
# ---------------------------------------------------------------------------


@triton.jit
def _forward_substitution_16x16(b_A, row_base, T):
    """Solve L = (I - b_A)^{-1} - I on a strictly lower-triangular [16, 16] tile."""
    o_i = tl.arange(0, 16)
    limit = min(16, T - row_base)
    for i in range(2, limit):
        b_a = tl.sum(tl.where((o_i == i)[:, None], b_A, 0.0), axis=0)
        b_a += tl.sum(b_a[:, None] * b_A, axis=0)
        b_A = tl.where((o_i == i)[:, None], b_a, b_A)
    return b_A


@triton.autotune(
    configs=[
        triton.Config({"BK": BK}, num_warps=1, num_stages=ns)
        for BK in (32, 64)
        for ns in (2, 3)
    ],
    key=["H", "HV", "K", "BT"],
)
@triton.jit(do_not_specialize=["B", "T"])
def _chunk_gdn_fwd_intra_sub_chunk_kernel(
    k,
    g,
    beta,
    Ai,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr,
):
    """Compute both 32x32 diagonal blocks of (I + A)^{-1} in FP32 (written to Ai)."""
    i_bh, i_i, i_t = _unflatten_pid(B * HV, BT // (2 * BC))
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    i_tc0 = i_t * BT + i_i * 2 * BC
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC

    k += (bos * H + i_h) * K
    beta += bos * HV + i_hv
    g += bos * HV + i_hv
    Ai += (bos * HV + i_hv) * (2 * BC)

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck0 = m_tc0[:, None] & m_k[None, :]
        p_k0 = k + o_c0[:, None] * (H * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_ck0, other=0.0)
        b_kt0 = tl.trans(b_k0)
        b_A00 = tl.dot(b_k0, b_kt0, b_A00, input_precision="ieee")

        if i_tc1 < T:
            m_ck1 = m_tc1[:, None] & m_k[None, :]
            p_k1 = k + o_c1[:, None] * (H * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_ck1, other=0.0)
            b_A11 = tl.dot(b_k1, tl.trans(b_k1), b_A11, input_precision="ieee")
            b_A10 = tl.dot(b_k1, b_kt0, b_A10, input_precision="ieee")

    b_b0 = tl.load(beta + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
    b_g0 = tl.load(g + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
    b_A00 *= tl.where(
        m_d & m_tc0[:, None] & m_tc0[None, :],
        _exp2(b_g0[:, None] - b_g0[None, :]),
        0.0,
    )
    b_Ai00 = -b_A00 * b_b0[:, None]
    b_Ai00 = _forward_substitution_16x16(b_Ai00, i_tc0, T) + m_I

    p_Ai00 = Ai + o_c0[:, None] * (HV * 2 * BC) + o_i[None, :]
    p_Ai01 = Ai + o_c0[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
    tl.store(p_Ai00, b_Ai00, mask=m_tc0[:, None])
    tl.store(p_Ai01, tl.zeros([BC, BC], dtype=tl.float32), mask=m_tc0[:, None])

    if i_tc1 < T:
        b_b1 = tl.load(beta + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        b_g1 = tl.load(g + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        b_A10 *= tl.where(
            m_tc1[:, None] & m_tc0[None, :],
            _exp2(b_g1[:, None] - b_g0[None, :]),
            0.0,
        )
        b_A11 *= tl.where(
            m_d & m_tc1[:, None] & m_tc1[None, :],
            _exp2(b_g1[:, None] - b_g1[None, :]),
            0.0,
        )
        b_A10 = b_A10 * b_b1[:, None]
        b_A10 = tl.dot(b_A10, b_Ai00, input_precision="ieee")

        b_Ai11 = -b_A11 * b_b1[:, None]
        b_Ai11 = _forward_substitution_16x16(b_Ai11, i_tc1, T) + m_I
        b_Ai10 = -tl.dot(b_Ai11, b_A10, input_precision="ieee")

        p_Ai10 = Ai + o_c1[:, None] * (HV * 2 * BC) + o_i[None, :]
        p_Ai11 = Ai + o_c1[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
        tl.store(p_Ai10, b_Ai10, mask=m_tc1[:, None])
        tl.store(p_Ai11, b_Ai11, mask=m_tc1[:, None])


def _prune_inter_solve_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    min_bk = min(c.kwargs["BK"] for c in configs)
    min_bv = min(c.kwargs["BV"] for c in configs)
    max_bk = max(min_bk, triton.next_power_of_2(args["K"]))
    max_bv = max(min_bv, triton.next_power_of_2(args["V"]))
    return [c for c in configs if c.kwargs["BK"] <= max_bk and c.kwargs["BV"] <= max_bv]


@triton.autotune(
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=nw, num_stages=ns)
        for BK, BV in ((32, 32), (64, 64))
        for nw in (2, 4)
        for ns in (2, 3)
    ],
    key=["H", "HV", "K", "V", "BT"],
    prune_configs_by={"early_config_prune": _prune_inter_solve_configs},
)
@triton.jit(do_not_specialize=["B", "T"])
def _chunk_gdn_fwd_inter_solve_kernel(
    k,
    v,
    g,
    beta,
    Ai,
    w,
    u,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr,
):
    """Merge bottom-left 32x32 block of (I + A)^{-1} in registers and produce w, u."""
    i_bh, i_t = _unflatten_pid(B * HV)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    BC: tl.constexpr = BT // 2
    i_tc0 = i_t * BT
    if i_tc0 >= T:
        return
    i_tc2 = i_tc0 + BC

    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    g += bos * HV + i_hv
    Ai += (bos * HV + i_hv) * BC
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0)
    p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
    b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)
    b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0)

    if i_tc2 >= T:
        b_A01 = b_Ai01.to(k.dtype.element_ty)
        b_g01_exp = _exp2(b_g01)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_kb01 = b_k01.to(tl.float32) * b_b01[:, None] * b_g01_exp[:, None]
            b_w01 = tl.dot(b_Ai01, b_kb01, input_precision="ieee")
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
            b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
            b_u01 = tl.dot(
                b_A01,
                (b_v01 * b_b01[:, None]).to(b_v01.dtype),
                input_precision="ieee",
            )
            tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        return

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0)
    b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0)

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        m_ck23 = m_tc23[:, None] & m_k[None, :]
        p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
        p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
        b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
        b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
        b_A20 = tl.dot(b_k23, tl.trans(b_k01), input_precision="ieee")
    else:
        b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_A20 = tl.dot(b_k23, tl.trans(b_k01), b_A20, input_precision="ieee")

    b_A20 *= tl.where(
        m_tc23[:, None] & m_tc01[None, :],
        _exp2(b_g23.to(tl.float32)[:, None] - b_g01.to(tl.float32)[None, :]),
        0.0,
    )
    b_A20 = b_A20 * b_b23.to(tl.float32)[:, None]

    p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
    b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
    b_A20 = tl.dot(b_Ai23, b_A20, input_precision="ieee")
    b_Ai20 = -tl.dot(b_A20, b_Ai01, input_precision="ieee")

    b_A01 = b_Ai01.to(k.dtype.element_ty)
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)
    b_g01_exp = _exp2(b_g01)
    b_g23_exp = _exp2(b_g23)

    if K <= BK:
        p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        b_kb01 = b_k01.to(tl.float32) * b_b01[:, None] * b_g01_exp[:, None]
        b_kb23 = b_k23.to(tl.float32) * b_b23[:, None] * b_g23_exp[:, None]
        b_w01 = tl.dot(b_Ai01, b_kb01, input_precision="ieee")
        b_w23 = tl.dot(
            b_Ai23,
            b_kb23,
            tl.dot(b_Ai20, b_kb01, input_precision="ieee"),
            input_precision="ieee",
        )
        tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
    else:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_kb01 = b_k01.to(tl.float32) * b_b01[:, None] * b_g01_exp[:, None]
            b_kb23 = b_k23.to(tl.float32) * b_b23[:, None] * b_g23_exp[:, None]
            b_w01 = tl.dot(b_Ai01, b_kb01, input_precision="ieee")
            b_w23 = tl.dot(
                b_Ai23,
                b_kb23,
                tl.dot(b_Ai20, b_kb01, input_precision="ieee"),
                input_precision="ieee",
            )
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        m_cv23 = m_tc23[:, None] & m_v[None, :]
        p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_v23 = v + o_c23[:, None] * (HV * V) + o_v[None, :]
        p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_u23 = u + o_c23[:, None] * (HV * V) + o_v[None, :]
        b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
        b_v23 = tl.load(p_v23, mask=m_cv23, other=0.0)
        b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
        b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
        b_u01 = tl.dot(b_A01, b_vb01, input_precision="ieee")
        b_u23 = tl.dot(
            b_A23,
            b_vb23,
            tl.dot(b_A20, b_vb01, input_precision="ieee"),
            input_precision="ieee",
        )
        tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        tl.store(p_u23, b_u23.to(p_u23.dtype.element_ty), mask=m_cv23)


# ---------------------------------------------------------------------------
# 4. Inter-chunk recurrent state update (keeps state in FP32 registers)
# ---------------------------------------------------------------------------


def _prune_fwd_h_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    min_bv = min(c.kwargs["BV"] for c in configs)
    max_bv = max(min_bv, triton.next_power_of_2(args["V"]))
    return [c for c in configs if c.kwargs["BV"] <= max_bv]


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=nw, num_stages=ns)
        for BV in (32, 64)
        for nw in (4, 8)
        for ns in (1, 2)
    ],
    key=["H", "HV", "K", "V", "BT"],
    prune_configs_by={"early_config_prune": _prune_fwd_h_configs},
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdn_fwd_h_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Inter-chunk state recurrence with state_v_first=True ([N, HV, V, K])."""
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        if bos < 0:
            return
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * HV + i_h).to(tl.int64) * K * V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    v_new += (bos * HV + i_h).to(tl.int64) * V
    g += (bos * HV + i_h).to(tl.int64)

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    if USE_INITIAL_STATE:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        b_h1 += tl.trans(
            tl.load(p_h0_1, mask=m_v[:, None] & m_k1[None, :], other=0.0)
        ).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            b_h2 += tl.trans(
                tl.load(p_h0_2, mask=m_v[:, None] & m_k2[None, :], other=0.0)
            ).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            b_h3 += tl.trans(
                tl.load(p_h0_3, mask=m_v[:, None] & m_k3[None, :], other=0.0)
            ).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            b_h4 += tl.trans(
                tl.load(p_h0_4, mask=m_v[:, None] & m_k4[None, :], other=0.0)
            ).to(tl.float32)

    for i_t in range(NT):
        i_t_i64 = i_t.to(tl.int64)
        o_t = i_t_i64 * BT + tl.arange(0, BT)
        m_t = o_t < T

        p_h1 = h + i_t_i64 * HV * K * V + o_v[:, None] * K + o_k1[None, :]
        tl.store(
            p_h1,
            tl.trans(b_h1.to(p_h1.dtype.element_ty)),
            mask=m_v[:, None] & m_k1[None, :],
        )
        if K > 64:
            p_h2 = h + i_t_i64 * HV * K * V + o_v[:, None] * K + o_k2[None, :]
            tl.store(
                p_h2,
                tl.trans(b_h2.to(p_h2.dtype.element_ty)),
                mask=m_v[:, None] & m_k2[None, :],
            )
        if K > 128:
            p_h3 = h + i_t_i64 * HV * K * V + o_v[:, None] * K + o_k3[None, :]
            tl.store(
                p_h3,
                tl.trans(b_h3.to(p_h3.dtype.element_ty)),
                mask=m_v[:, None] & m_k3[None, :],
            )
        if K > 192:
            p_h4 = h + i_t_i64 * HV * K * V + o_v[:, None] * K + o_k4[None, :]
            tl.store(
                p_h4,
                tl.trans(b_h4.to(p_h4.dtype.element_ty)),
                mask=m_v[:, None] & m_k4[None, :],
            )

        p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype), input_precision="ieee")
        if K > 64:
            p_w = w + o_t[:, None] * (HV * K) + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h2.to(b_w.dtype), b_v, input_precision="ieee")
        if K > 128:
            p_w = w + o_t[:, None] * (HV * K) + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h3.to(b_w.dtype), b_v, input_precision="ieee")
        if K > 192:
            p_w = w + o_t[:, None] * (HV * K) + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h4.to(b_w.dtype), b_v, input_precision="ieee")

        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        p_vn = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + last_idx.to(tl.int64) * HV).to(tl.float32)
        b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
        b_v = _apply_decay(b_v, (b_g_last - b_g)[:, None])
        b_v = b_v.to(h.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * (H * K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 = _apply_decay(b_h1, b_g_last)
        b_h1 = tl.dot(b_k.to(b_v.dtype), b_v, b_h1, input_precision="ieee")
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 = _apply_decay(b_h2, b_g_last)
            b_h2 = tl.dot(b_k.to(b_v.dtype), b_v, b_h2, input_precision="ieee")
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 = _apply_decay(b_h3, b_g_last)
            b_h3 = tl.dot(b_k.to(b_v.dtype), b_v, b_h3, input_precision="ieee")
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 = _apply_decay(b_h4, b_g_last)
            b_h4 = tl.dot(b_k.to(b_v.dtype), b_v, b_h4, input_precision="ieee")

    if STORE_FINAL_STATE:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(
            p_ht,
            tl.trans(b_h1.to(p_ht.dtype.element_ty)),
            mask=m_v[:, None] & m_k1[None, :],
        )
        if K > 64:
            p_ht = ht + o_v[:, None] * K + o_k2[None, :]
            tl.store(
                p_ht,
                tl.trans(b_h2.to(p_ht.dtype.element_ty)),
                mask=m_v[:, None] & m_k2[None, :],
            )
        if K > 128:
            p_ht = ht + o_v[:, None] * K + o_k3[None, :]
            tl.store(
                p_ht,
                tl.trans(b_h3.to(p_ht.dtype.element_ty)),
                mask=m_v[:, None] & m_k3[None, :],
            )
        if K > 192:
            p_ht = ht + o_v[:, None] * K + o_k4[None, :]
            tl.store(
                p_ht,
                tl.trans(b_h4.to(p_ht.dtype.element_ty)),
                mask=m_v[:, None] & m_k4[None, :],
            )


# ---------------------------------------------------------------------------
# 5. Fused chunk output: (q @ h * exp2(g) + causal(q @ k^T) @ v_new) * scale
# ---------------------------------------------------------------------------


@triton.autotune(
    configs=[
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
        triton.Config({"BK": 128, "BV": 128}, num_warps=8, num_stages=2),
        triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=3),
    ],
    key=["H", "HV", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdn_fwd_o_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr,
):
    i_v, i_t = _unflatten_pid(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    v += (bos * HV + i_h) * V
    o += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (H * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0.0)
        b_o = tl.dot(b_q.to(b_h.dtype), tl.trans(b_h), b_o, input_precision="ieee")
        b_A = tl.dot(b_q, b_k, b_A, input_precision="ieee")

    g += bos * HV + i_h
    b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0)
    b_o = _apply_decay(b_o, b_g[:, None])
    b_A = b_A * _exp2(b_g[:, None] - b_g[None, :])
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A, 0.0)

    p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
    p_o = o + o_t[:, None] * (HV * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v, input_precision="ieee")) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


# ---------------------------------------------------------------------------
# Device-side static chunk index builder (CUDA Graph safe, zero host sync)
# ---------------------------------------------------------------------------


def _prepare_chunk_indices_static(
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    nt_max: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cu = cu_seqlens.to(dtype=torch.int64).contiguous()
    lens = cu[1:] - cu[:-1]
    chunks = (lens + (chunk_size - 1)).div(chunk_size, rounding_mode="floor")
    chunk_offsets = F.pad(chunks.cumsum(0), (1, 0))
    slots = torch.arange(nt_max, device=cu.device, dtype=torch.int64)
    num_seqs = cu.shape[0] - 1
    i_n_raw = torch.searchsorted(chunk_offsets, slots, right=True) - 1
    valid = slots < chunk_offsets[-1]
    i_n_safe = i_n_raw.clamp(0, max(num_seqs - 1, 0))
    i_t = slots - chunk_offsets[i_n_safe]
    i_n = torch.where(valid, i_n_safe, torch.full_like(i_n_safe, -1))
    i_t = torch.where(valid, i_t, torch.zeros_like(i_t))
    return torch.stack([i_n, i_t], dim=1), chunk_offsets


# ---------------------------------------------------------------------------
# Public prefill entry point
# ---------------------------------------------------------------------------


def chunk_gated_delta_rule_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run Triton chunked GDN prefill over padded 4D or ragged 3D inputs."""
    N, out, out_buf = prepare_buffers(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        initial_state,
        output_state,
        output,
        cu_seqlens,
    )
    ragged = cu_seqlens is not None
    cu_i64 = None
    if ragged:
        total_tokens, H, K = q.shape
        HV, V = v.shape[1], v.shape[2]
        cu_i64 = checked_offsets(cu_seqlens, total_tokens, q.device, torch.int64)
        out_buf.zero_()
        q_in = q.contiguous().unsqueeze(0)
        k_in = k.contiguous().unsqueeze(0)
        v_in = v.contiguous().unsqueeze(0)
        a_in = a.contiguous().unsqueeze(0)
        b_in = b.contiguous().unsqueeze(0)
        B, T = 1, total_tokens
    else:
        B, T, H, K = q.shape
        HV, V = v.shape[2], v.shape[3]
        q_in = q.contiguous()
        k_in = k.contiguous()
        v_in = v.contiguous()
        a_in = a.contiguous()
        b_in = b.contiguous()

    if scale is None:
        scale = 1.0 / math.sqrt(K)

    out_4d = out_buf.view(B, T, HV, V)

    if T == 0 or N == 0:
        if output_state is not None:
            if ragged:
                output_state.copy_(
                    torch.where(
                        cu_i64[0] == 0,
                        initial_state if initial_state is not None else 0.0,
                        output_state,
                    )
                )
            elif initial_state is not None:
                if _tensors_overlap(initial_state, output_state):
                    initial_state = initial_state.clone()
                output_state.copy_(initial_state)
            else:
                output_state.zero_()
        return out, output_state

    if use_qk_l2norm:
        q_in = _l2norm_fwd(q_in, eps=l2norm_eps)
        k_in = _l2norm_fwd(k_in, eps=l2norm_eps)

    BT = _CHUNK_SIZE
    BC = 16
    if ragged:
        nt_max = min(T, triton.cdiv(T, BT) + N - 1)
        chunk_indices, chunk_offsets = _prepare_chunk_indices_static(cu_i64, BT, nt_max)
        NT = nt_max
        use_graph = True
    else:
        chunk_indices = None
        chunk_offsets = None
        NT = triton.cdiv(T, BT)
        use_graph = False

    a_log_c = a_log.contiguous()
    dt_bias_c = dt_bias.contiguous()

    g_cumsum = torch.empty((B, T, HV), device=q.device, dtype=torch.float32)
    beta = torch.empty((B, T, HV), device=q.device, dtype=torch.float32)
    _chunk_gate_cumsum_beta_kernel[(B * HV * NT,)](
        a_in,
        b_in,
        a_log_c,
        dt_bias_c,
        g_cumsum,
        beta,
        cu_i64,
        chunk_indices,
        T,
        B=B,
        H=HV,
        BT=BT,
        IS_VARLEN=ragged,
        USE_GRAPH=use_graph,
    )

    NC = BT // (2 * BC)
    Ai = torch.empty((B, T, HV, 2 * BC), device=q.device, dtype=torch.float32)
    _chunk_gdn_fwd_intra_sub_chunk_kernel[(B * HV * NC * NT,)](
        k_in,
        g_cumsum,
        beta,
        Ai,
        cu_i64,
        chunk_indices,
        B,
        T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        IS_VARLEN=ragged,
        USE_GRAPH=use_graph,
    )

    # Preserve both FP16 range and small differences between FP32 state
    # coefficients when W or the query is multiplied by the state.
    state_dtype = torch.float32
    w = torch.empty((B, T, HV, K), device=q.device, dtype=state_dtype)
    u = torch.empty_like(v_in, dtype=state_dtype)
    _chunk_gdn_fwd_inter_solve_kernel[(B * HV * NT,)](
        k_in,
        v_in,
        g_cumsum,
        beta,
        Ai,
        w,
        u,
        cu_i64,
        chunk_indices,
        B,
        T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        IS_VARLEN=ragged,
        USE_GRAPH=use_graph,
    )

    h = torch.empty((B, NT, HV, V, K), device=q.device, dtype=state_dtype)
    v_new = torch.empty_like(u)
    h0 = initial_state.contiguous() if initial_state is not None else None
    ht_buf = output_state.contiguous() if output_state is not None else None
    if (
        h0 is not None
        and ht_buf is not None
        and h0.untyped_storage().data_ptr() == ht_buf.untyped_storage().data_ptr()
    ):
        # Protect aliased initial/output state from repeated writes during
        # Triton autotuning benchmarks.
        h0 = h0.clone()

    def grid_h(meta):
        return (triton.cdiv(V, meta["BV"]) * N * HV,)

    _chunk_gdn_fwd_h_kernel[grid_h](
        k_in,
        u,
        w,
        v_new,
        g_cumsum,
        h,
        h0,
        ht_buf,
        cu_i64,
        chunk_offsets,
        T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
    )

    if output_state is not None and ht_buf is not output_state:
        output_state.copy_(ht_buf)

    def grid_o(meta):
        return (triton.cdiv(V, meta["BV"]) * NT, B * HV)

    _chunk_gdn_fwd_o_kernel[grid_o](
        q_in,
        k_in,
        v_new,
        h,
        g_cumsum,
        out_4d,
        cu_i64,
        chunk_indices,
        scale,
        T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        IS_VARLEN=ragged,
        USE_GRAPH=use_graph,
    )

    if out_buf is not out:
        out.copy_(out_buf)
    return out, output_state


__all__ = ["chunk_gated_delta_rule_triton"]
