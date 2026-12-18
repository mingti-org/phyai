"""Selection, numerical parity, and CUDA Graph contracts for Iluvatar native kernels."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
import torch

from phyai.kernel.device import probe_device
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery
from phyai.layers.rotary_embedding import apply_rope, gather_cos_sin

ILUVATAR_DEVICE = "iluvatar:iluvatar-gpu"
_ON_ILUVATAR = torch.cuda.is_available() and probe_device().vendor == "iluvatar"
requires_iluvatar = pytest.mark.skipif(
    not _ON_ILUVATAR, reason="requires an Iluvatar CoreX GPU"
)


def _selector_with_all_libs(monkeypatch: pytest.MonkeyPatch) -> Selector:
    monkeypatch.setattr(
        "phyai.kernel.selector.library_facts",
        lambda names: {f"lib.{name}": True for name in names},
    )
    return Selector(build_catalog(), device=ILUVATAR_DEVICE)


def _t5_gelu_ref(x: torch.Tensor) -> torch.Tensor:
    return (
        0.5
        * x
        * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3.0))))
    )


def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
    )


# --------------------------------------------------------------------------- #
# Catalog selection contracts (device-independent via synthetic Iluvatar profile)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dt", ("bf16", "fp16", "fp32"))
def test_iluvatar_norm_selection(monkeypatch: pytest.MonkeyPatch, dt: str) -> None:
    selector = _selector_with_all_libs(monkeypatch)

    assert (
        selector.explain(
            KernelQuery.build(
                "rmsnorm",
                dtype={"input": dt, "weight": dt},
                shape={"tokens": 32, "hidden": 2048},
                attrs={"variant": "standard"},
            )
        ).selected
        == "iluvatar.rmsnorm"
    )
    assert (
        selector.explain(
            KernelQuery.build(
                "rmsnorm_cast_affine",
                dtype={"input": dt, "weight": dt},
                shape={"tokens": 32, "hidden": 2048},
                attrs={"rank": 2},
            )
        ).selected
        == "iluvatar.rmsnorm_cast_affine"
    )
    for variant in ("standard", "gemma"):
        assert (
            selector.explain(
                KernelQuery.build(
                    "rmsnorm_add",
                    dtype={"input": dt, "weight": dt, "residual": dt},
                    shape={"tokens": 32, "hidden": 2048},
                    attrs={"variant": variant},
                )
            ).selected
            == "iluvatar.rmsnorm_add"
        )
    # Hidden size > 8192 (above Triton single-block cap) still selects iluvatar.
    assert (
        selector.explain(
            KernelQuery.build(
                "rmsnorm_silu_mul",
                dtype={"input": dt, "weight": dt},
                shape={"tokens": 32, "hidden": 12288},
            )
        ).selected
        == "iluvatar.rmsnorm_silu_mul"
    )
    assert (
        selector.explain(
            KernelQuery.build(
                "adarmsnorm",
                dtype={"input": dt, "modulation": dt},
                shape={"tokens": 50, "hidden": 1024, "cond_dim": 1024},
            )
        ).selected
        == "iluvatar.adarmsnorm"
    )


@pytest.mark.parametrize(
    ("dt", "expected_id"),
    (
        ("bf16", "iluvatar.activation.t5_gelu"),
        ("fp16", "iluvatar.activation.t5_gelu"),
        ("fp32", "torch.activation.t5_gelu"),
    ),
)
def test_iluvatar_t5_gelu_selection(
    monkeypatch: pytest.MonkeyPatch, dt: str, expected_id: str
) -> None:
    selector = _selector_with_all_libs(monkeypatch)
    selection = selector.explain(
        KernelQuery.build(
            "activation",
            dtype={"input": dt},
            shape={"tokens": 64, "hidden": 4096},
            attrs={"activation": "t5_gelu", "gated": False},
        )
    )
    assert selection.selected == expected_id


@pytest.mark.parametrize("dt", ("bf16", "fp16", "fp32"))
@pytest.mark.parametrize(
    ("head_dim", "rotary_dim"), ((128, 128), (256, 256), (256, 64))
)
def test_iluvatar_rope_full_and_partial_selection(
    monkeypatch: pytest.MonkeyPatch, dt: str, head_dim: int, rotary_dim: int
) -> None:
    selector = _selector_with_all_libs(monkeypatch)
    selection = selector.explain(
        KernelQuery.build(
            "rope",
            dtype={"input": dt},
            shape={
                "tokens": 16,
                "head_dim": head_dim,
                "rotary_dim": rotary_dim,
                "heads_q": 8,
                "heads_k": 2,
            },
            attrs={"rope_type": "default", "interleave": False},
        )
    )
    assert selection.selected == "iluvatar.rope"


# --------------------------------------------------------------------------- #
# Real Iluvatar GPU numerical + CUDA Graph verification
# --------------------------------------------------------------------------- #


@requires_iluvatar
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("layout", ("contiguous", "transpose", "slice", "offset"))
def test_iluvatar_t5_gelu_all_half_values(dtype: torch.dtype, layout: str) -> None:
    from phyai_kernel.iluvatar.activation import t5_gelu

    values = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .to(torch.uint16)
        .view(dtype)
    )
    if layout == "transpose":
        values = values.view(256, 256).T
    elif layout == "slice":
        values = values.repeat_interleave(2)[::2]
    elif layout == "offset":
        values = torch.cat((values[:1], values))[1:]
    _assert_bit_exact(t5_gelu(values), _t5_gelu_ref(values))


@requires_iluvatar
def test_iluvatar_t5_gelu_views_out_and_cuda_graph() -> None:
    from phyai_kernel.iluvatar.activation import t5_gelu

    # Broadcast / empty / scalar / overlapping-output rejection.
    x_expand = torch.randn(1, 17, 65, device="cuda", dtype=torch.bfloat16).expand(
        3, -1, -1
    )
    _assert_bit_exact(t5_gelu(x_expand), _t5_gelu_ref(x_expand))

    x_empty = torch.empty(2, 0, 16, device="cuda", dtype=torch.bfloat16)
    assert t5_gelu(x_empty).shape == (2, 0, 16)

    x_scalar = torch.tensor(1.25, device="cuda", dtype=torch.bfloat16)
    _assert_bit_exact(t5_gelu(x_scalar), _t5_gelu_ref(x_scalar))

    x_alias = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="overlap"):
        t5_gelu(x_alias, out=x_alias)

    # CUDA Graph capture + replay with strided input and caller-owned out buffer.
    base = torch.randn(17, 130, device="cuda", dtype=torch.bfloat16)
    view = base[:, 1::2]
    out = torch.empty(view.shape, device="cuda", dtype=torch.bfloat16)
    t5_gelu(view, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        t5_gelu(view, out=out)
    base.normal_()
    graph.replay()
    _assert_bit_exact(out, _t5_gelu_ref(view))


@requires_iluvatar
@pytest.mark.parametrize(
    ("dtype", "tol"),
    ((torch.float16, 1e-3), (torch.bfloat16, 2e-2), (torch.float32, 5e-5)),
)
@pytest.mark.parametrize("hidden", (64, 96, 128, 256, 4096, 12288))
def test_iluvatar_rmsnorm_family_and_cuda_graph(
    dtype: torch.dtype, tol: float, hidden: int
) -> None:
    from phyai_kernel.iluvatar import norm

    torch.manual_seed(7)
    x = torch.randn(5, hidden, device="cuda", dtype=dtype)
    r = torch.randn_like(x)
    g = torch.randn_like(x)
    w = torch.randn(hidden, device="cuda", dtype=dtype) * 0.5 + 1.0
    eps = 1e-6

    # 1. rmsnorm_cast_affine
    xf = x.float()
    exp_ca = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dtype) * w
    torch.testing.assert_close(
        norm.rmsnorm_cast_affine(x, w, eps), exp_ca, rtol=tol, atol=tol
    )

    # 2. fused_add_rmsnorm (standard)
    summed_f = x.float() + r.float()
    exp_r = summed_f.to(dtype)
    exp_x = (
        summed_f
        * torch.rsqrt(summed_f.square().mean(-1, keepdim=True) + eps)
        * w.float()
    ).to(dtype)
    ax, ar = norm.fused_add_rmsnorm(x.clone(), r.clone(), w, eps)
    torch.testing.assert_close(ar, exp_r, rtol=tol, atol=tol)
    torch.testing.assert_close(ax, exp_x, rtol=tol, atol=tol)

    # 3. gemma_fused_add_rmsnorm
    wg = w * 0.1 - 0.5
    summed_g = x + r
    xfg = summed_g.float()
    exp_xg = (
        xfg
        * torch.rsqrt(xfg.square().mean(-1, keepdim=True) + eps)
        * (1.0 + wg.float())
    ).to(dtype)
    axg, arg = norm.gemma_fused_add_rmsnorm(x.clone(), r.clone(), wg, eps)
    torch.testing.assert_close(arg, summed_g, rtol=tol, atol=tol)
    torch.testing.assert_close(axg, exp_xg, rtol=tol, atol=tol)

    # 4. rmsnorm_silu_mul
    n_round = (
        (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dtype).float()
    )
    exp_silu = (n_round * w.float() * torch.nn.functional.silu(g.float())).to(dtype)
    torch.testing.assert_close(
        norm.rmsnorm_silu_mul(x, g, w, eps),
        exp_silu,
        rtol=max(tol, 2e-3 if dtype == torch.float16 else tol),
        atol=max(tol, 2e-3 if dtype == torch.float16 else tol),
    )

    # 5. CUDA Graph capture + replay for fused_add_rmsnorm & rmsnorm_silu_mul
    if hidden == 256 and dtype == torch.bfloat16:
        gx = x.clone()
        gr = r.clone()
        gg = g.clone()
        norm.fused_add_rmsnorm(gx.clone(), gr.clone(), w, eps)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            norm.fused_add_rmsnorm(gx, gr, w, eps)
            gout = norm.rmsnorm_silu_mul(gx, gg, w, eps)
        new_x = torch.randn_like(x)
        new_r = torch.randn_like(r)
        new_g = torch.randn_like(g)
        gx.copy_(new_x)
        gr.copy_(new_r)
        gg.copy_(new_g)
        graph.replay()
        ref_x, ref_r = norm.fused_add_rmsnorm(new_x.clone(), new_r.clone(), w, eps)
        ref_out = norm.rmsnorm_silu_mul(ref_x, new_g, w, eps)
        torch.testing.assert_close(gr, ref_r, rtol=0, atol=0)
        torch.testing.assert_close(gx, ref_x, rtol=0, atol=0)
        torch.testing.assert_close(gout, ref_out, rtol=0, atol=0)


@requires_iluvatar
@pytest.mark.parametrize(
    ("dtype", "tol"),
    ((torch.float16, 2e-3), (torch.bfloat16, 2e-2), (torch.float32, 1e-5)),
)
@pytest.mark.parametrize(("head_dim", "rotary_dim"), ((256, 256), (256, 64), (128, 64)))
@pytest.mark.parametrize("interleave", (False, True))
def test_iluvatar_partial_and_full_rope(
    dtype: torch.dtype, tol: float, head_dim: int, rotary_dim: int, interleave: bool
) -> None:
    from phyai_kernel.iluvatar.rope import rope_cached

    torch.manual_seed(11)
    tokens, heads_q, heads_k = 13, 8, 2
    positions = torch.randint(0, 64, (tokens,), device="cuda", dtype=torch.int32)
    angles = torch.randn(64, rotary_dim // 2, device="cuda", dtype=torch.float32)
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    q = torch.randn(tokens, heads_q, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(tokens, heads_k, head_dim, device="cuda", dtype=dtype)

    cos, sin = gather_cos_sin(cache, positions, interleave=interleave)
    exp_q, exp_k = apply_rope(
        q, k, cos, sin, interleave=interleave, rotary_dim=rotary_dim
    )
    act_q, act_k = rope_cached(
        positions,
        q.reshape(tokens, -1),
        k.reshape(tokens, -1),
        cache,
        head_dim,
        interleave,
    )
    act_q = act_q.view_as(q)
    act_k = act_k.view_as(k)
    torch.testing.assert_close(act_q, exp_q, rtol=tol, atol=tol)
    torch.testing.assert_close(act_k, exp_k, rtol=tol, atol=tol)
    if rotary_dim < head_dim:
        assert torch.equal(act_q[..., rotary_dim:], q[..., rotary_dim:])
        assert torch.equal(act_k[..., rotary_dim:], k[..., rotary_dim:])


@pytest.mark.parametrize(
    ("dt", "k", "expected_id"),
    (
        ("bf16", 4304, "iluvatar.gemm.kpad"),
        ("fp16", 4304, "iluvatar.gemm.kpad"),
        ("bf16", 4096, "torch.gemm.bf16"),
        ("bf16", 128, "torch.gemm.bf16"),
    ),
)
def test_iluvatar_gemm_kpad_selection(
    monkeypatch: pytest.MonkeyPatch, dt: str, k: int, expected_id: str
) -> None:
    selector = _selector_with_all_libs(monkeypatch)
    selection = selector.explain(
        KernelQuery.build(
            "gemm",
            dtype={"input": dt, "weight": dt, "output": dt},
            quant={"format": dt, "layout": None},
            shape={"M": 768, "N": 1152, "K": k},
        )
    )
    assert selection.selected == expected_id


@requires_iluvatar
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("use_bias", (False, True))
def test_iluvatar_gemm_kpad_parity_invalidation_and_cuda_graph(
    dtype: torch.dtype, use_bias: bool
) -> None:
    from types import SimpleNamespace
    import torch.nn.functional as F

    from phyai_kernel.iluvatar.gemm import _KPAD_CACHE, linear_kpad32

    torch.manual_seed(17)
    m, n, k = 128, 1152, 4304
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype) * 0.02
    b = torch.randn(n, device="cuda", dtype=dtype) * 0.02 if use_bias else None

    class _DummyLayer:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight

    layer = _DummyLayer(w)
    out = linear_kpad32(layer, x, b)
    ref = F.linear(x, w, b)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
    assert layer in _KPAD_CACHE

    # In-place weight update (e.g. reload) must invalidate the cached padded copy.
    w_new = torch.randn_like(w) * 0.02
    layer.weight.copy_(w_new)
    out_new = linear_kpad32(layer, x, b)
    ref_new = F.linear(x, w_new, b)
    torch.testing.assert_close(out_new, ref_new, rtol=tol, atol=tol)

    # Warm up cuBLASLt workspace on a non-default stream before first CUDA Graph capture.
    gx = x.clone()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        linear_kpad32(layer, gx, b)
    torch.cuda.current_stream().wait_stream(side_stream)

    # Warm-cache CUDA Graph capture + replay on the warmed capture stream.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side_stream):
        gout = linear_kpad32(layer, gx, b)
    nx = torch.randn_like(x)
    gx.copy_(nx)
    graph.replay()
    torch.testing.assert_close(gout, linear_kpad32(layer, nx, b), rtol=0, atol=0)

    # Cold-cache capture must work and must not retain a graph-pool tensor in cache.
    cold_layer = _DummyLayer(w_new.clone())
    assert cold_layer not in _KPAD_CACHE
    cold_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cold_graph, stream=side_stream):
        cold_out = linear_kpad32(cold_layer, gx, b)
    assert cold_layer not in _KPAD_CACHE
    cold_graph.replay()
    torch.testing.assert_close(
        cold_out, F.linear(gx, cold_layer.weight, b), rtol=tol, atol=tol
    )

    # Non-weakrefable layer object still works cleanly without failing.
    ns = SimpleNamespace(weight=w_new)
    torch.testing.assert_close(
        linear_kpad32(ns, nx, b), F.linear(nx, w_new, b), rtol=tol, atol=tol
    )


@requires_iluvatar
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
@pytest.mark.parametrize("interleave", (False, True))
def test_iluvatar_strided_rope_and_cuda_graph(
    dtype: torch.dtype, interleave: bool
) -> None:
    from phyai_kernel.iluvatar.rope import rope_cached

    torch.manual_seed(23)
    tokens, heads_q, heads_k, head_dim = 50, 8, 1, 256
    q_dim = heads_q * head_dim
    kv_dim = heads_k * head_dim
    fused = torch.randn(tokens, q_dim + 2 * kv_dim, device="cuda", dtype=dtype)
    q_strided, k_strided, _ = fused.split([q_dim, kv_dim, kv_dim], dim=-1)
    assert not q_strided.is_contiguous()
    assert not k_strided.is_contiguous()

    positions = torch.arange(tokens, device="cuda", dtype=torch.int32)
    angles = torch.randn(64, head_dim // 2, device="cuda", dtype=torch.float32)
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    ref_q, ref_k = rope_cached(
        positions,
        q_strided.contiguous(),
        k_strided.contiguous(),
        cache,
        head_dim,
        interleave,
    )
    act_q, act_k = rope_cached(
        positions, q_strided, k_strided, cache, head_dim, interleave
    )
    assert act_q.is_contiguous() and act_k.is_contiguous()
    torch.testing.assert_close(act_q, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(act_k, ref_k, rtol=0, atol=0)

    # Odd-stride scalar fallback on both fused qk and single-tensor paths.
    from phyai_kernel.iluvatar.rope import _rotate

    odd_buf = torch.randn(tokens, q_dim + kv_dim + 1, device="cuda", dtype=dtype)
    q_odd = odd_buf[:, :q_dim]
    k_odd = odd_buf[:, q_dim : q_dim + kv_dim]
    assert q_odd.stride(0) % 2 == 1 and k_odd.stride(0) % 2 == 1
    ref_oq, ref_ok = rope_cached(
        positions, q_odd.contiguous(), k_odd.contiguous(), cache, head_dim, interleave
    )
    act_oq, act_ok = rope_cached(positions, q_odd, k_odd, cache, head_dim, interleave)
    torch.testing.assert_close(act_oq, ref_oq, rtol=0, atol=0)
    torch.testing.assert_close(act_ok, ref_ok, rtol=0, atol=0)

    pos_i32 = positions.to(dtype=torch.int32)
    ref_single = _rotate(
        q_odd.contiguous(), pos_i32, cache, head_dim, head_dim, interleave
    )
    act_single = _rotate(q_odd, pos_i32, cache, head_dim, head_dim, interleave)
    torch.testing.assert_close(act_single, ref_single, rtol=0, atol=0)

    # CUDA Graph capture + replay with strided QKV slices.
    if dtype == torch.bfloat16 and not interleave:
        gfused = fused.clone()
        gq, gk, _ = gfused.split([q_dim, kv_dim, kv_dim], dim=-1)
        rope_cached(positions, gq, gk, cache, head_dim, interleave)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            goq, gok = rope_cached(positions, gq, gk, cache, head_dim, interleave)
        nfused = torch.randn_like(fused)
        gfused.copy_(nfused)
        graph.replay()
        nq, nk, _ = nfused.split([q_dim, kv_dim, kv_dim], dim=-1)
        rq, rk = rope_cached(
            positions, nq.contiguous(), nk.contiguous(), cache, head_dim, interleave
        )
        torch.testing.assert_close(goq, rq, rtol=0, atol=0)
        torch.testing.assert_close(gok, rk, rtol=0, atol=0)


@requires_iluvatar
@pytest.mark.parametrize(
    ("dtype", "tol"),
    ((torch.float16, 2e-3), (torch.bfloat16, 2e-2), (torch.float32, 5e-5)),
)
@pytest.mark.parametrize("hidden", (64, 96, 1024, 4096))
def test_iluvatar_adarmsnorm_and_cuda_graph(
    dtype: torch.dtype, tol: float, hidden: int
) -> None:
    from phyai.layers.layer_norm import AdaRMSNorm

    layer = AdaRMSNorm(
        hidden_size=hidden, cond_dim=128, eps=1e-6, dtype=dtype, device="cuda"
    )
    x = torch.randn(50, hidden, device="cuda", dtype=dtype)
    mod = torch.randn(1, 3 * hidden, device="cuda", dtype=dtype)
    layer(x, modulation=mod)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(x, modulation=mod)
    x.normal_()
    mod.normal_()
    graph.replay()
    y, gate = layer(x, modulation=mod)
    torch.testing.assert_close(captured, (y, gate), rtol=0, atol=0)
    scale, shift, expected_gate = mod.float().chunk(3, dim=-1)
    normed = torch.nn.functional.rms_norm(x.float(), (hidden,), eps=1e-6)
    expected = (normed * (1 + scale) + shift).to(dtype)
    torch.testing.assert_close(y, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(gate, expected_gate.to(dtype), rtol=0, atol=0)


@requires_iluvatar
def test_iluvatar_adarmsnorm_broadcast_and_mixed_dtype() -> None:
    from phyai_kernel.iluvatar import norm

    hidden = 64
    r = torch.randn(2, 4, hidden, device="cuda", dtype=torch.bfloat16)
    non_prefix_mod = torch.randn(1, 4, 3 * hidden, device="cuda", dtype=torch.bfloat16)

    # Non-prefix PyTorch broadcasts fall back to exact FP32 math instead of failing.
    y, g = norm.adarmsnorm(r, non_prefix_mod, eps=1e-6)
    ref_s, ref_sh, ref_g = non_prefix_mod.chunk(3, dim=-1)
    r_f = r.float()
    ref_norm = r_f * torch.rsqrt(r_f.square().mean(dim=-1, keepdim=True) + 1e-6)
    ref_y = (ref_norm * (1.0 + ref_s.float()) + ref_sh.float()).to(r.dtype)
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g, ref_g, rtol=0, atol=0)

    # Genuinely unbroadcastable shapes still raise ValueError.
    r_div = torch.randn(2, 6, hidden, device="cuda", dtype=torch.bfloat16)
    bad_div_mod = torch.randn(4, 1, 3 * hidden, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cannot broadcast"):
        norm.adarmsnorm(r_div, bad_div_mod)

    # Mixed FP16 input + FP32 weight/modulation must match FP32 affine references
    # (narrowing FP32 gamma=100000 to FP16 overflows to inf and produces 0*inf=NaN;
    # narrowing scale=-1+1e-5 to FP16 rounds to -1 and zeroes the output).
    x_fp16 = torch.randn(4, hidden, device="cuda", dtype=torch.float16)
    x_fp16[:, 0] = 0.0
    large_w = torch.ones((hidden,), device="cuda", dtype=torch.float32)
    large_w[0] = 100000.0
    out_rms = norm.rmsnorm(x_fp16, large_w, 1e-6)
    x_f32 = x_fp16.float()
    ref_rms = (
        x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + 1e-6) * large_w
    ).to(torch.float16)
    assert torch.isfinite(out_rms).all()
    assert (out_rms[:, 0] == 0).all()
    torch.testing.assert_close(out_rms, ref_rms, rtol=1e-2, atol=1e-2)

    big_mod = torch.zeros(4, 3 * hidden, device="cuda", dtype=torch.float32)
    big_mod[:, :hidden] = -1.0 + 1e-5
    x_ada = torch.full((4, hidden), 10.0, device="cuda", dtype=torch.float16)
    out_ada, _ = norm.adarmsnorm(x_ada, big_mod, 1e-6)
    x_ada_f = x_ada.float()
    n_ada = x_ada_f * torch.rsqrt(x_ada_f.square().mean(dim=-1, keepdim=True) + 1e-6)
    ref_ada = (n_ada * (1.0 + big_mod[:, :hidden])).to(torch.float16)
    assert torch.isfinite(out_ada).all()
    assert (out_ada != 0).all()
    torch.testing.assert_close(out_ada, ref_ada, rtol=1e-2, atol=1e-4)

    # Extra leading singleton dims must produce identical shapes in native and Torch paths.
    x_3d = torch.randn(2, 4, hidden, device="cuda", dtype=torch.float16)
    mod_4d_f16 = torch.randn(1, 2, 1, 3 * hidden, device="cuda", dtype=torch.float16)
    mod_4d_f32 = mod_4d_f16.float()
    y_nat, g_nat = norm.adarmsnorm(x_3d, mod_4d_f16, 1e-6)
    y_mix, g_mix = norm.adarmsnorm(x_3d, mod_4d_f32, 1e-6)
    assert y_nat.shape == (2, 4, hidden) and y_mix.shape == (2, 4, hidden)
    assert g_nat.shape == (1, 2, 1, hidden) and g_mix.shape == (1, 2, 1, hidden)
    torch.testing.assert_close(y_mix, y_nat, rtol=1e-2, atol=1e-2)


@requires_iluvatar
def test_iluvatar_native_launch_uses_tensor_device():
    from phyai_kernel.iluvatar import activation, norm

    if torch.cuda.device_count() < 2 or probe_device("cuda:1").vendor != "iluvatar":
        pytest.skip("requires a second Iluvatar device")
    with torch.cuda.device(1), torch.cuda.stream(torch.cuda.Stream(device=1)):
        x = torch.randn(16, 128, device="cuda:1", dtype=torch.bfloat16)
        weight = x.new_ones(128)
        cases = (
            (activation.silu_and_mul, (x,)),
            (activation.t5_gelu, (x,)),
            (activation.t5_gelu, (x[:, ::2],)),
            (norm.rmsnorm, (x, weight, 1e-6)),
            (norm.layernorm, (x, weight)),
            (norm.adarmsnorm, (x, x.new_zeros(1, 384))),
        )
        for fn, args in cases:
            expected = fn(*args)
            with torch.cuda.device(0):
                actual = fn(*args)
                assert torch.cuda.current_device() == 0
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_iluvatar
def test_iluvatar_empty_adarmsnorm_validates_broadcast():
    from phyai_kernel.iluvatar import norm

    x = torch.empty(2, 0, 64, device="cuda", dtype=torch.float16)
    bad_mod = x.new_empty(3, 1, 192)
    good_mod = x.new_empty(2, 0, 192)
    assert norm.adarmsnorm(x, good_mod)[1].shape == x.shape
    with pytest.raises(ValueError, match="modulation leading shape"):
        norm.adarmsnorm(x, bad_mod)


@requires_iluvatar
def test_iluvatar_norm_zero_width_and_alias_and_multiwarp_layernorm() -> None:
    from phyai_kernel.iluvatar import activation, norm

    # Zero hidden width (2, 0) must not fail on .view(-1, 0).
    z0 = torch.empty(2, 0, device="cuda", dtype=torch.bfloat16)
    w0 = torch.empty(0, device="cuda", dtype=torch.bfloat16)
    m0 = torch.empty(2, 0, device="cuda", dtype=torch.bfloat16)
    assert activation.silu_and_mul(z0).shape == (2, 0)
    assert norm.rmsnorm(z0, w0, 1e-6).shape == (2, 0)
    assert norm.layernorm(z0, w0, w0, 1e-5).shape == (2, 0)
    assert norm.rmsnorm_silu_mul(z0, z0, w0, 1e-6).shape == (2, 0)
    ay, ag = norm.adarmsnorm(z0, m0, 1e-6)
    assert ay.shape == (2, 0) and ag.shape == (2, 0)

    # fused_add_rmsnorm(x, x, w) aliasing must leave residual == 2*x, not normed.
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    expected_res = (x.float() + x.float()).to(x.dtype)
    w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    normed, res_out = norm.fused_add_rmsnorm(x, x, w, 1e-6)
    torch.testing.assert_close(res_out, expected_res, rtol=1e-2, atol=1e-2)
    expected_norm = norm.rmsnorm(expected_res, w, 1e-6)
    torch.testing.assert_close(normed, expected_norm, rtol=1e-2, atol=1e-2)

    # Multi-warp LayerNorm stress test (regression for block_sum shared-mem barrier).
    for cols in (1024, 2048, 3072, 4096):
        lx = torch.randn(64, cols, device="cuda", dtype=torch.bfloat16)
        lw = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
        lb = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
        ref = torch.nn.functional.layer_norm(
            lx.float(), (cols,), lw.float(), lb.float(), 1e-5
        ).to(torch.bfloat16)
        for _ in range(5):
            got = norm.layernorm(lx, lw, lb, 1e-5)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@requires_iluvatar
def test_iluvatar_gemm_clear_kpad_cache_and_hot_refresh() -> None:
    from phyai_kernel.iluvatar.gemm import _KPAD_CACHE, clear_kpad_cache, linear_kpad32

    layer = torch.nn.Linear(272, 128, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4, 272, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)

    out1 = linear_kpad32(layer, x, layer.bias)
    assert layer in _KPAD_CACHE
    torch.testing.assert_close(out1, expected, rtol=1e-2, atol=1e-2)

    # Simulate WeightLoadSession param.data.copy_ (does NOT bump weight._version)
    # followed by layer.refresh_gemm_weights(layer) as invoked by post_load().
    old_pad_ptr = _KPAD_CACHE[layer][5].data_ptr()
    new_weight = torch.randn_like(layer.weight)
    layer.weight.data.copy_(new_weight)
    layer.refresh_gemm_weights(layer)
    assert _KPAD_CACHE[layer][5].data_ptr() == old_pad_ptr
    out_refreshed = linear_kpad32(layer, x, layer.bias)
    expected_new = torch.nn.functional.linear(x, new_weight, layer.bias)
    torch.testing.assert_close(out_refreshed, expected_new, rtol=1e-2, atol=1e-2)

    clear_kpad_cache()
    assert layer not in _KPAD_CACHE
    out2 = linear_kpad32(layer, x, layer.bias)
    assert layer in _KPAD_CACHE
    torch.testing.assert_close(out2, expected_new, rtol=1e-2, atol=1e-2)


@requires_iluvatar
def test_iluvatar_gdn_edge_cases() -> None:
    from phyai_kernel.iluvatar.gdn import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    device = torch.device("cuda")
    B, T, H, HV, K, V = 2, 1, 2, 4, 64, 64
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16)
    a = torch.randn(B, T, HV, device=device, dtype=torch.bfloat16)
    b = torch.randn(B, T, HV, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(HV, device=device, dtype=torch.float32)
    dt_bias = torch.randn(HV, device=device, dtype=torch.bfloat16)

    # 1. Contiguous fp32 output buffer with bf16 QKV must not corrupt dtype.
    out_fp32 = torch.empty(B, T, HV, V, device=device, dtype=torch.float32)
    out_ref, _ = fused_recurrent_gated_delta_rule(q, k, v, a, b, a_log, dt_bias)
    out_got, _ = fused_recurrent_gated_delta_rule(
        q, k, v, a, b, a_log, dt_bias, output=out_fp32
    )
    assert out_got is out_fp32 and out_got.dtype == torch.float32
    torch.testing.assert_close(out_got, out_ref.float(), rtol=1e-2, atol=1e-2)

    # 2. Aliased pool with swapped state_indices / output_state_indices ([0,1] -> [1,0]).
    pool_base = torch.randn(3, HV, V, K, device=device, dtype=torch.float32)
    in_idx = torch.tensor([0, 1], device=device, dtype=torch.int32)
    out_idx = torch.tensor([1, 0], device=device, dtype=torch.int32)
    ref_pool = pool_base.clone()
    ref_out, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        initial_state=pool_base.clone(),
        output_state=ref_pool,
        state_indices=in_idx,
        output_state_indices=out_idx,
    )
    aliased_pool = pool_base.clone()
    got_out, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        initial_state=aliased_pool,
        output_state=aliased_pool,
        state_indices=in_idx,
        output_state_indices=out_idx,
    )
    torch.testing.assert_close(got_out, ref_out, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(aliased_pool, ref_pool, rtol=1e-3, atol=1e-3)

    # 3. in_slot >= 0 with out_slot == -1 computes output and skips state writeback.
    skip_pool = pool_base.clone()
    skip_out_idx = torch.tensor([0, -1], device=device, dtype=torch.int32)
    skip_out, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        initial_state=pool_base.clone(),
        output_state=skip_pool,
        state_indices=in_idx,
        output_state_indices=skip_out_idx,
    )
    torch.testing.assert_close(skip_out[1], ref_out[1], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(skip_pool[1], pool_base[1], rtol=0, atol=0)

    # 4. Zero-length T=0 recurrent call copies initial_state into output_state.
    q0 = torch.empty(B, 0, H, K, device=device, dtype=torch.bfloat16)
    k0 = torch.empty(B, 0, H, K, device=device, dtype=torch.bfloat16)
    v0 = torch.empty(B, 0, HV, V, device=device, dtype=torch.bfloat16)
    a0 = torch.empty(B, 0, HV, device=device, dtype=torch.bfloat16)
    b0 = torch.empty(B, 0, HV, device=device, dtype=torch.bfloat16)
    st_in = torch.randn(B, HV, V, K, device=device, dtype=torch.float32)
    st_out = torch.zeros_like(st_in)
    o0, _ = fused_recurrent_gated_delta_rule(
        q0, k0, v0, a0, b0, a_log, dt_bias, initial_state=st_in, output_state=st_out
    )
    assert o0.shape == (B, 0, HV, V)
    torch.testing.assert_close(st_out, st_in, rtol=0, atol=0)

    # 5. Small V <= 16 chunked prefill + non-contiguous output_state matches contiguous state.
    q_s = torch.randn(1, 64, 2, 32, device=device, dtype=torch.bfloat16)
    k_s = torch.randn(1, 64, 2, 32, device=device, dtype=torch.bfloat16)
    v_s = torch.randn(1, 64, 4, 16, device=device, dtype=torch.bfloat16)
    a_s = torch.randn(1, 64, 4, device=device, dtype=torch.bfloat16)
    b_s = torch.randn(1, 64, 4, device=device, dtype=torch.bfloat16)
    st_t = torch.full(
        (1, 4, 32, 16), float("nan"), device=device, dtype=torch.float32
    ).transpose(-1, -2)
    st_ref = torch.empty(1, 4, 16, 32, device=device, dtype=torch.float32)
    out_s, _ = chunk_gated_delta_rule(
        q_s, k_s, v_s, a_s, b_s, a_log, dt_bias, output_state=st_t
    )
    out_ref, _ = chunk_gated_delta_rule(
        q_s, k_s, v_s, a_s, b_s, a_log, dt_bias, output_state=st_ref
    )
    assert out_s.shape == (1, 64, 4, 16)
    torch.testing.assert_close(out_s, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(st_t, st_ref, rtol=1e-2, atol=1e-2)

    # 5b. Aliased initial_state is output_state matches separate buffers even on autotune.
    st_init = torch.randn(1, 4, 16, 32, device=device, dtype=torch.float32)
    st_alias = st_init.clone()
    st_sep = torch.empty_like(st_init)
    out_alias, _ = chunk_gated_delta_rule(
        q_s,
        k_s,
        v_s,
        a_s,
        b_s,
        a_log,
        dt_bias,
        initial_state=st_alias,
        output_state=st_alias,
    )
    out_sep, _ = chunk_gated_delta_rule(
        q_s,
        k_s,
        v_s,
        a_s,
        b_s,
        a_log,
        dt_bias,
        initial_state=st_init,
        output_state=st_sep,
    )
    torch.testing.assert_close(out_alias, out_sep, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(st_alias, st_sep, rtol=1e-2, atol=1e-2)

    # 6. head_k_dim > 256 raises ValueError cleanly.
    q_big = torch.randn(1, 4, 1, 320, device=device, dtype=torch.bfloat16)
    k_big = torch.randn(1, 4, 1, 320, device=device, dtype=torch.bfloat16)
    v_big = torch.randn(1, 4, 1, 64, device=device, dtype=torch.bfloat16)
    a_big = torch.randn(1, 4, 1, device=device, dtype=torch.bfloat16)
    b_big = torch.randn(1, 4, 1, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="head_k_dim <= 256"):
        chunk_gated_delta_rule(
            q_big, k_big, v_big, a_big, b_big, a_log[:1], dt_bias[:1]
        )


@requires_iluvatar
def test_iluvatar_rope_oob_positions_safe() -> None:
    from phyai_kernel.iluvatar.rope import rope_cached

    device = torch.device("cuda")
    cache = torch.randn(16, 64, device=device, dtype=torch.float32)
    q = torch.randn(5, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(5, 128, device=device, dtype=torch.bfloat16)
    # Include valid negative index (-1 -> 15), valid index (5), OOB (999),
    # int32-wrapping int64 (2**32 -> must NOT wrap to 0), and negative OOB (-999).
    positions = torch.tensor(
        [-1, 5, 999, 1 << 32, -999], device=device, dtype=torch.int64
    )
    q_out, k_out = rope_cached(positions, q, k, cache, head_dim=64, interleave=False)
    torch.cuda.synchronize()
    # Token 0 (-1) matches row 15; token 1 (5) matches single-token row 5.
    q0, k0 = rope_cached(
        torch.tensor([15], device=device, dtype=torch.int64),
        q[0:1],
        k[0:1],
        cache,
        head_dim=64,
        interleave=False,
    )
    q1, k1 = rope_cached(
        positions[1:2], q[1:2], k[1:2], cache, head_dim=64, interleave=False
    )
    torch.testing.assert_close(q_out[0:1], q0, rtol=0, atol=0)
    torch.testing.assert_close(k_out[0:1], k0, rtol=0, atol=0)
    torch.testing.assert_close(q_out[1:2], q1, rtol=0, atol=0)
    torch.testing.assert_close(k_out[1:2], k1, rtol=0, atol=0)
    # Genuinely OOB rows (2, 3, 4) deterministically pass input through unrotated.
    for row in (2, 3, 4):
        torch.testing.assert_close(q_out[row], q[row], rtol=0, atol=0)
        torch.testing.assert_close(k_out[row], k[row], rtol=0, atol=0)

    # Disjoint strided view for t5_gelu is accepted; overlapping view is rejected.
    from phyai_kernel.iluvatar.activation import t5_gelu

    buf = torch.randn(16, device=device, dtype=torch.float16)
    src_strided = buf.as_strided((2,), (4,), storage_offset=0)  # elements {0, 4}
    dst_disjoint = buf.as_strided((2,), (1,), storage_offset=1)  # elements {1, 2}
    res = t5_gelu(src_strided, out=dst_disjoint)
    assert res.data_ptr() == dst_disjoint.data_ptr()
    dst_overlap = buf.as_strided((2,), (1,), storage_offset=3)  # elements {3, 4}
    with pytest.raises(RuntimeError, match="overlap"):
        t5_gelu(src_strided, out=dst_overlap)


def test_iluvatar_mixed_dtype_norms_and_gdn_catalog_predicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selector = _selector_with_all_libs(monkeypatch)
    # Mixed BF16 input + FP32 weight must not pick iluvatar native rmsnorm / silu_mul.
    assert (
        selector.explain(
            KernelQuery.build(
                "rmsnorm",
                dtype={"input": "bf16", "weight": "fp32"},
                shape={"tokens": 32, "hidden": 2048},
                attrs={"variant": "standard"},
            )
        ).selected
        != "iluvatar.rmsnorm"
    )
    # Mixed BF16 input + FP32 modulation stays on iluvatar.adarmsnorm (which
    # preserves FP32 modulation and handles non-prefix broadcasts) rather than
    # falling through to Triton.
    assert (
        selector.explain(
            KernelQuery.build(
                "adarmsnorm",
                dtype={"input": "bf16", "modulation": "fp32"},
                shape={"tokens": 32, "hidden": 1024, "cond_dim": 1024},
            )
        ).selected
        == "iluvatar.adarmsnorm"
    )
    assert (
        selector.explain(
            KernelQuery.build(
                "rmsnorm_silu_mul",
                dtype={"input": "bf16", "weight": "fp32"},
                shape={"tokens": 32, "hidden": 128},
            )
        ).selected
        != "iluvatar.rmsnorm_silu_mul"
    )
    # GDN catalog rejects head_dim > 256 and fp64 gate dtypes.
    assert (
        selector.explain(
            KernelQuery.build(
                "attention_gdn",
                dtype={
                    "input": "bf16",
                    "key": "bf16",
                    "value": "bf16",
                    "a": "bf16",
                    "b": "bf16",
                    "a_log": "fp32",
                    "dt_bias": "bf16",
                },
                shape={"head_dim": 320, "tokens": 16},
                attrs={"layout": "padded"},
            )
        ).selected
        is None
    )
    assert (
        selector.explain(
            KernelQuery.build(
                "attention_gdn",
                dtype={
                    "input": "bf16",
                    "key": "bf16",
                    "value": "bf16",
                    "a": "fp64",
                    "b": "bf16",
                    "a_log": "fp32",
                    "dt_bias": "bf16",
                },
                shape={"head_dim": 128, "tokens": 16},
                attrs={"layout": "padded"},
            )
        ).selected
        is None
    )


def test_iluvatar_jit_cache_dir_handles_readonly_primary_and_symlink_tmp(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import stat

    from phyai_kernel.iluvatar import _library

    # Reset fallback cache between sub-checks.
    monkeypatch.setattr(_library, "_fallback_cache_dir", None)
    monkeypatch.setattr(_library, "_private_cache", None)
    xdg_dir = tmp_path / "ro_xdg"
    xdg_dir.mkdir(mode=0o700)
    os.chmod(xdg_dir, 0o700)
    primary = xdg_dir / "phyai" / "iluvatar"
    primary.parent.mkdir(mode=0o700)
    os.chmod(primary.parent, 0o700)
    primary.mkdir(mode=0o700)
    os.chmod(primary, 0o700)
    prebuilt = primary / "_iluvatar_fake.so"
    prebuilt.write_bytes(b"fake")
    os.chmod(prebuilt, 0o755)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    # Pre-existing binary in a trusted read-only primary cache is discoverable.
    monkeypatch.setattr(_library, "_is_writable_dir", lambda p: p != primary)
    assert _library.find_cached_binary("_iluvatar_fake.so") == prebuilt

    # World-writable primary cache or binary is rejected as untrusted.
    os.chmod(primary, 0o777)
    assert _library.find_cached_binary("_iluvatar_fake.so") is None
    os.chmod(primary, 0o700)
    os.chmod(prebuilt, 0o777)
    assert _library.find_cached_binary("_iluvatar_fake.so") is None
    os.chmod(prebuilt, 0o755)

    # When /tmp/phyai-iluvatar-{uid} is a symlink, jit_cache_dir falls back to a
    # private 0700 mkdtemp directory instead of trusting the symlink.
    fake_tmp = tmp_path / "tmp"
    fake_tmp.mkdir()
    decoy_target = tmp_path / "decoy"
    decoy_target.mkdir()
    symlink_path = fake_tmp / f"phyai-iluvatar-{os.getuid()}"
    symlink_path.symlink_to(decoy_target)
    monkeypatch.setattr(_library.tempfile, "gettempdir", lambda: str(fake_tmp))

    chosen = _library.jit_cache_dir()
    assert chosen != primary
    assert chosen != symlink_path
    assert chosen.parent == fake_tmp
    assert not chosen.is_symlink()
    mode = stat.S_IMODE(os.lstat(chosen).st_mode)
    assert (mode & 0o077) == 0
    assert _library.jit_cache_dir() == chosen
    assert Path(_library._private_cache.name) == chosen
    _library._private_cache.cleanup()
    assert not chosen.exists()


@requires_iluvatar
def test_iluvatar_parallel_lm_head_kpad_post_load_refresh(fake_mesh) -> None:
    from phyai.layers.vocab_embedding import ParallelLMHead
    from phyai_kernel.iluvatar import gemm

    fake_mesh()
    gemm.clear_kpad_cache()
    lm_head = ParallelLMHead(
        embedding_dim=272,
        num_embeddings=64,
        params_dtype=torch.bfloat16,
        device="cuda",
    )
    with torch.no_grad():
        lm_head.weight.data.normal_()
    x = torch.randn(4, 272, device="cuda", dtype=torch.bfloat16)
    y1 = lm_head(x)
    torch.testing.assert_close(
        y1, torch.nn.functional.linear(x, lm_head.weight), rtol=2e-2, atol=2e-2
    )
    cached_ptr = gemm._KPAD_CACHE[lm_head][5].data_ptr()
    assert callable(getattr(lm_head, "post_load", None))

    # Simulate WeightLoadSession updating param.data + calling post_load().
    new_w = torch.randn_like(lm_head.weight)
    lm_head.weight.data.copy_(new_w)
    lm_head.post_load()
    assert gemm._KPAD_CACHE[lm_head][5].data_ptr() == cached_ptr
    y2 = lm_head(x)
    torch.testing.assert_close(
        y2, torch.nn.functional.linear(x, new_w), rtol=2e-2, atol=2e-2
    )
    gemm.clear_kpad_cache()


@requires_iluvatar
def test_iluvatar_moe_validation_and_zero_topk() -> None:
    pytest.importorskip("ixmm")
    from phyai_kernel.iluvatar.moe import fused_moe

    hidden = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    fc1 = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
    fc2 = torch.randn(2, 64, 64, device="cuda", dtype=torch.bfloat16)

    # top_k == 0 returns zeros cleanly without launching ixmm.
    out0 = fused_moe(
        hidden,
        torch.empty(4, 0, device="cuda", dtype=torch.int32),
        torch.empty(4, 0, device="cuda", dtype=torch.float32),
        fc1,
        fc2,
    )
    assert out0.shape == hidden.shape and torch.count_nonzero(out0) == 0

    ids = torch.zeros(4, 1, device="cuda", dtype=torch.int32)
    weights = torch.ones(4, 1, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="routing_weights"):
        fused_moe(hidden, ids, torch.ones(4, 2, device="cuda"), fc1, fc2)
    with pytest.raises(ValueError, match="fc1_expert_weights hidden dim"):
        fused_moe(
            hidden,
            ids,
            weights,
            torch.randn(2, 128, 32, device="cuda", dtype=torch.bfloat16),
            fc2,
        )
    with pytest.raises(ValueError, match="fc2_expert_weights"):
        fused_moe(
            hidden,
            ids,
            weights,
            fc1,
            torch.randn(2, 64, 32, device="cuda", dtype=torch.bfloat16),
        )


def test_iluvatar_availability_checks_vendor_before_dlopen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    from phyai_kernel.iluvatar import availability

    def _forbid_cdll(*_args, **_kwargs):
        raise AssertionError("libcuinfer.so must not be opened on non-Iluvatar hosts")

    monkeypatch.setattr(ctypes, "CDLL", _forbid_cdll)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert availability.available() is False


@requires_iluvatar
def test_iluvatar_gemm_kpad_inplace_on_version_change_and_inference_mode() -> None:
    from phyai_kernel.iluvatar import gemm

    gemm.clear_kpad_cache()
    layer = torch.nn.Linear(272, 64, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4, 272, device="cuda", dtype=torch.bfloat16)

    # First call under torch.inference_mode() must allocate a normal mutable
    # padded buffer so later no_grad refreshes never fail on inference tensors.
    with torch.inference_mode():
        y1 = gemm.linear_kpad32(layer, x)
    torch.testing.assert_close(
        y1, torch.nn.functional.linear(x, layer.weight), rtol=2e-2, atol=2e-2
    )
    cached_ptr = gemm._KPAD_CACHE[layer][5].data_ptr()

    # In-place weight mutation without explicit refresh_kpad_weights must reuse
    # the same padded buffer address on the next eager call.
    new_w1 = torch.randn_like(layer.weight)
    with torch.no_grad():
        layer.weight.copy_(new_w1)
    y2 = gemm.linear_kpad32(layer, x)
    assert gemm._KPAD_CACHE[layer][5].data_ptr() == cached_ptr
    torch.testing.assert_close(
        y2, torch.nn.functional.linear(x, new_w1), rtol=2e-2, atol=2e-2
    )

    # Explicit refresh_kpad_weights under no_grad must also mutate in place.
    new_w2 = torch.randn_like(layer.weight)
    with torch.no_grad():
        layer.weight.copy_(new_w2)
        gemm.refresh_kpad_weights(layer)
    assert gemm._KPAD_CACHE[layer][5].data_ptr() == cached_ptr
    y3 = gemm.linear_kpad32(layer, x)
    torch.testing.assert_close(
        y3, torch.nn.functional.linear(x, new_w2), rtol=2e-2, atol=2e-2
    )
    gemm.clear_kpad_cache()


@requires_iluvatar
def test_iluvatar_gdn_state_dtype_gate_alignment_and_overlap() -> None:
    from phyai_kernel.iluvatar.gdn import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    device = torch.device("cuda")
    B, T, H, HV, K, V = 2, 4, 2, 2, 128, 64
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16)
    a = torch.randn(B, T, HV, device=device, dtype=torch.bfloat16)
    b = torch.randn(B, T, HV, device=device, dtype=torch.float32)
    a_log = torch.zeros(HV, device=device, dtype=torch.float32)
    dt_bias = torch.zeros(HV, device=device, dtype=torch.float32)

    # 1. Both entry points must reject non-FP32 initial_state / output_state.
    bf16_state = torch.zeros(B, HV, V, K, device=device, dtype=torch.bfloat16)
    for fn in (fused_recurrent_gated_delta_rule, chunk_gated_delta_rule):
        with pytest.raises(ValueError, match="initial_state must be float32"):
            fn(q, k, v, a, b, a_log, dt_bias, initial_state=bf16_state)
        with pytest.raises(ValueError, match="output_state must be float32"):
            fn(q, k, v, a, b, a_log, dt_bias, output_state=bf16_state)

    # 2. Mixed a (BF16) and b (FP32) must not round b down to BF16 in recurrent.
    q_f32 = torch.randn(1, 33, H, K, device=device, dtype=torch.float32)
    k_f32 = torch.randn(1, 33, H, K, device=device, dtype=torch.float32)
    v_f32 = torch.randn(1, 33, HV, V, device=device, dtype=torch.float32)
    a_bf16 = torch.zeros(1, 33, HV, device=device, dtype=torch.bfloat16)
    b_f32 = torch.full((1, 33, HV), 1.00390625, device=device, dtype=torch.float32)
    out_short, _ = chunk_gated_delta_rule(
        q_f32[:, :4],
        k_f32[:, :4],
        v_f32[:, :4],
        a_bf16[:, :4],
        b_f32[:, :4],
        a_log,
        dt_bias,
    )
    out_long, _ = chunk_gated_delta_rule(
        q_f32, k_f32, v_f32, a_bf16, b_f32, a_log, dt_bias
    )
    torch.testing.assert_close(out_short[:, 0], out_long[:, 0], atol=1e-4, rtol=1e-4)

    # 3. Misaligned K=128 BF16 view (odd element offset -> 2B aligned, not 4B).
    q_pad = torch.randn(q.numel() + 1, device=device, dtype=torch.bfloat16)
    k_pad = torch.randn(k.numel() + 1, device=device, dtype=torch.bfloat16)
    q_mis = q_pad[1:].view(q.shape)
    k_mis = k_pad[1:].view(k.shape)
    assert q_mis.data_ptr() % 4 == 2
    out_mis, _ = fused_recurrent_gated_delta_rule(q_mis, k_mis, v, a, b, a_log, dt_bias)
    out_aligned, _ = fused_recurrent_gated_delta_rule(
        q_mis.clone(), k_mis.clone(), v, a, b, a_log, dt_bias
    )
    torch.testing.assert_close(out_mis, out_aligned, atol=0, rtol=0)

    # 4. Overlapping state views without state_indices: pool[:2] -> pool[1:3].
    pool = torch.randn(3, HV, V, K, device=device, dtype=torch.float32)
    ref_in = pool[:2].clone()
    ref_out_state = torch.empty_like(ref_in)
    ref_y, _ = fused_recurrent_gated_delta_rule(
        q, k, v, a, b, a_log, dt_bias, initial_state=ref_in, output_state=ref_out_state
    )
    ov_y, _ = fused_recurrent_gated_delta_rule(
        q, k, v, a, b, a_log, dt_bias, initial_state=pool[:2], output_state=pool[1:3]
    )
    torch.testing.assert_close(ov_y, ref_y, atol=0, rtol=0)
    torch.testing.assert_close(pool[1:3], ref_out_state, atol=0, rtol=0)

    # 5. Triton chunked prefill output precision must be independent of output strides.
    T_long = 40
    ql = torch.randn(1, T_long, H, K, device=device, dtype=torch.bfloat16)
    kl = torch.randn(1, T_long, H, K, device=device, dtype=torch.bfloat16)
    vl = torch.randn(1, T_long, HV, V, device=device, dtype=torch.bfloat16)
    al = torch.randn(1, T_long, HV, device=device, dtype=torch.bfloat16)
    bl = torch.randn(1, T_long, HV, device=device, dtype=torch.bfloat16)
    out_contig = torch.empty(1, T_long, HV, V, device=device, dtype=torch.float32)
    out_strided = torch.empty(
        1, HV, T_long, V, device=device, dtype=torch.float32
    ).transpose(1, 2)
    chunk_gated_delta_rule(ql, kl, vl, al, bl, a_log, dt_bias, output=out_contig)
    chunk_gated_delta_rule(ql, kl, vl, al, bl, a_log, dt_bias, output=out_strided)
    torch.testing.assert_close(out_contig, out_strided, atol=0, rtol=0)


@requires_iluvatar
def test_iluvatar_norm_expanded_x() -> None:
    from phyai_kernel.iluvatar.norm import fused_add_rmsnorm

    device = torch.device("cuda")
    # Expanded (internally overlapping) x must not raise on copy_.
    for w_dtype in (torch.bfloat16, torch.float32):
        x_base = torch.randn(1, 64, device=device, dtype=torch.bfloat16)
        x_exp = x_base.expand(2, 64)
        res = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
        w = torch.randn(64, device=device, dtype=w_dtype)
        ref_x, ref_r = fused_add_rmsnorm(x_exp.clone(), res.clone(), w, 1e-6)
        got_x, got_r = fused_add_rmsnorm(x_exp, res, w, 1e-6)
        torch.testing.assert_close(got_x, ref_x, atol=0, rtol=0)
        torch.testing.assert_close(got_r, ref_r, atol=0, rtol=0)


@requires_iluvatar
@pytest.mark.parametrize("weight_dtype", (torch.bfloat16, torch.float32))
def test_iluvatar_fused_norm_residual_storage(
    weight_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phyai_kernel.iluvatar import norm

    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, device="cuda", dtype=weight_dtype)
    storage = torch.randn(131, device="cuda", dtype=x.dtype)
    # Even and odd element positions interleave, but each is written only once.
    residual = storage.as_strided(x.shape, (3, 2))
    expected_x, expected_r = norm.fused_add_rmsnorm(x.clone(), residual.clone(), weight)
    got_x, got_r = norm.fused_add_rmsnorm(x, residual, weight)
    assert got_r is residual
    torch.testing.assert_close(got_x, expected_x, rtol=0, atol=0)
    torch.testing.assert_close(residual, expected_r, rtol=0, atol=0)

    monkeypatch.setattr(norm, "_load", lambda: pytest.fail("unexpected native launch"))
    before_x, before_storage = x.clone(), storage.clone()
    for strides in ((0, 1), (4, 2)):
        overlapping = storage.as_strided(x.shape, strides)
        with pytest.raises(ValueError, match="residual.*overlap"):
            norm.fused_add_rmsnorm(x, overlapping, weight)
        torch.testing.assert_close(x, before_x, rtol=0, atol=0)
        torch.testing.assert_close(storage, before_storage, rtol=0, atol=0)


@requires_iluvatar
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_iluvatar_layernorm_requires_vector_affine(dtype):
    from phyai_kernel.iluvatar.norm import layernorm

    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    affine = x.to(dtype)
    with pytest.raises(ValueError, match="weight must have shape"):
        layernorm(x, affine)
    with pytest.raises(ValueError, match="bias must have shape"):
        layernorm(x, affine[0], affine)
    assert layernorm(x, affine[0], None).shape == x.shape


@requires_iluvatar
def test_iluvatar_t5_gelu_high_rank_equal_stride_disjoint_view() -> None:
    from phyai_kernel.iluvatar.activation import t5_gelu

    device = torch.device("cuda")
    buf = torch.randn(120_000, device=device, dtype=torch.bfloat16)
    # (2,)*12 with every stride == 8192 reads only multiples of 8192 (0..98304).
    # A contiguous 4096-element output starting at 49153 touches [49153, 53249),
    # which contains no multiple of 8192.
    x = buf.as_strided((2,) * 12, (8192,) * 12)
    out = buf[49153 : 49153 + 4096].view((2,) * 12)
    got = t5_gelu(x, out=out)
    assert got.data_ptr() == out.data_ptr()
    ref = t5_gelu(x.contiguous())
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@requires_iluvatar
def test_iluvatar_t5_gelu_exact_overlap_cuda_graph() -> None:
    from phyai_kernel.iluvatar.activation import t5_gelu

    # Distinct subset sums exhaust the symbolic budget. Seven strides reach
    # at most 732512; eight reach at least 800255, leaving room for the output.
    strides = tuple(100_000 + (1 << i) for i in range(15))
    storage = torch.randn(sum(strides) + 1, device="cuda", dtype=torch.bfloat16)
    x = storage.as_strided((2,) * len(strides), strides)
    out = storage[732_513 : 732_513 + x.numel()].view_as(x)
    with pytest.raises(RuntimeError, match="overlap"):
        t5_gelu(x, out=storage[732_512 : 732_512 + x.numel()].view_as(x))
    t5_gelu(x, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        t5_gelu(x, out=out)
    storage.normal_()
    graph.replay()
    _assert_bit_exact(out.flatten(), _t5_gelu_ref(x.flatten()))


def test_iluvatar_jit_cache_rejects_untrusted_symlink_and_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phyai_kernel.iluvatar import _library

    # Symlink inside a world-writable parent must not be accepted.
    bad_parent = tmp_path / "world_writable"
    bad_parent.mkdir(mode=0o777)
    os.chmod(bad_parent, 0o777)
    real_base = tmp_path / "real_base"
    real_cache = real_base / "phyai" / "iluvatar"
    real_cache.mkdir(parents=True)
    os.chmod(real_base, 0o700)
    os.chmod(real_base / "phyai", 0o700)
    os.chmod(real_cache, 0o700)
    fake_so = real_cache / "_iluvatar_test.so"
    fake_so.write_bytes(b"elf")
    os.chmod(fake_so, 0o755)
    link = bad_parent / "xdg_link"
    link.symlink_to(real_base)

    monkeypatch.setenv("XDG_CACHE_HOME", str(link))
    assert _library.find_cached_binary("_iluvatar_test.so") is None

    # Untrusted non-sticky world-writable TMPDIR must be skipped in jit_cache_dir.
    monkeypatch.setattr(_library, "_fallback_cache_dir", None)
    monkeypatch.setattr(_library.tempfile, "gettempdir", lambda: str(bad_parent))
    cache_dir = _library.jit_cache_dir()
    assert not str(cache_dir).startswith(str(bad_parent.resolve()))
