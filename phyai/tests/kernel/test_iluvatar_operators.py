"""Selection, numerical parity, and CUDA Graph contracts for Iluvatar native kernels."""

from __future__ import annotations

import math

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
                "adarmsnorm_gated_residual",
                dtype={"input": dt, "branch": dt, "gate": dt, "modulation": dt},
                shape={"tokens": 50, "hidden": 1024, "cond_dim": 1024},
            )
        ).selected
        == "iluvatar.adarmsnorm_gated_residual"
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
def test_iluvatar_adarmsnorm_gated_residual_and_cuda_graph(
    dtype: torch.dtype, tol: float, hidden: int
) -> None:
    from phyai.layers.layer_norm import AdaRMSNorm
    from phyai_kernel.iluvatar import norm

    torch.manual_seed(31)
    eps = 1e-6

    # Case A: PI0.5-style (rows=50, D) with broadcast (1, D) gate and (1, 3D) modulation.
    rows = 50
    residual = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    branch = torch.randn_like(residual)
    gate_in = torch.randn(1, hidden, device="cuda", dtype=dtype)
    mod = torch.randn(1, 3 * hidden, device="cuda", dtype=dtype)

    ref_h = torch.addcmul(residual, branch, gate_in)
    ref_y, ref_g = norm.adarmsnorm(ref_h, mod, eps)
    act_y, act_h, act_g = norm.adarmsnorm_gated_residual(
        residual, branch, gate_in, mod, eps
    )
    torch.testing.assert_close(act_h, ref_h, rtol=tol, atol=tol)
    torch.testing.assert_close(act_y, ref_y, rtol=tol, atol=tol)
    torch.testing.assert_close(act_g, ref_g, rtol=0, atol=0)

    # Case B: 3-D (B, S, D) with (B, 1, D) gate and (B, cond_dim) cond through AdaRMSNorm layer.
    if hidden == 1024:
        layer = AdaRMSNorm(
            hidden_size=hidden, cond_dim=128, eps=eps, dtype=dtype, device="cuda"
        )
        layer.dense.weight.data.normal_(0.0, 0.02)
        layer.dense.bias.data.normal_(0.0, 0.02)
        r3 = torch.randn(2, 16, hidden, device="cuda", dtype=dtype)
        b3 = torch.randn_like(r3)
        g3 = torch.randn(2, 1, hidden, device="cuda", dtype=dtype)
        cond = torch.randn(2, 128, device="cuda", dtype=dtype)

        ref_h3 = torch.addcmul(r3, b3, g3)
        ref_y3, ref_g3 = layer(ref_h3, cond)
        act_y3, act_h3, act_g3 = layer.forward_gated_residual(r3, b3, g3, cond)
        torch.testing.assert_close(act_h3, ref_h3, rtol=tol, atol=tol)
        torch.testing.assert_close(act_y3, ref_y3, rtol=tol, atol=tol)
        torch.testing.assert_close(act_g3, ref_g3, rtol=0, atol=0)

        # Verify backend="torch" selects reference path and matches numerically.
        ref_layer = AdaRMSNorm(
            hidden_size=hidden,
            cond_dim=128,
            eps=eps,
            backend="torch",
            dtype=dtype,
            device="cuda",
        )
        ref_layer.dense.weight.data.copy_(layer.dense.weight.data)
        ref_layer.dense.bias.data.copy_(layer.dense.bias.data)
        ty3, th3, tg3 = ref_layer.forward_gated_residual(r3, b3, g3, cond)
        torch.testing.assert_close(act_h3, th3, rtol=tol, atol=tol)
        torch.testing.assert_close(act_y3, ty3, rtol=tol, atol=tol)
        torch.testing.assert_close(act_g3, tg3, rtol=0, atol=0)

        # CUDA Graph capture + replay.
        if dtype == torch.bfloat16:
            gr = residual.clone()
            gb = branch.clone()
            gg = gate_in.clone()
            gm = mod.clone()
            layer.forward_gated_residual(gr, gb, gg, modulation=gm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gy, gh, gng = layer.forward_gated_residual(gr, gb, gg, modulation=gm)
            nr = torch.randn_like(residual)
            nb = torch.randn_like(branch)
            ng = torch.randn_like(gate_in)
            nm = torch.randn_like(mod)
            gr.copy_(nr)
            gb.copy_(nb)
            gg.copy_(ng)
            gm.copy_(nm)
            graph.replay()
            ey, eh, eng = layer.forward_gated_residual(nr, nb, ng, modulation=nm)
            torch.testing.assert_close(gy, ey, rtol=0, atol=0)
            torch.testing.assert_close(gh, eh, rtol=0, atol=0)
            torch.testing.assert_close(gng, eng, rtol=0, atol=0)


@requires_iluvatar
def test_iluvatar_adarmsnorm_rejects_non_prefix_broadcast() -> None:
    from phyai_kernel.iluvatar import norm

    hidden = 64
    r = torch.randn(2, 4, hidden, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(r)
    good_gate = torch.randn(2, 1, hidden, device="cuda", dtype=torch.bfloat16)
    bad_gate = torch.randn(1, 4, hidden, device="cuda", dtype=torch.bfloat16)
    good_mod = torch.randn(2, 1, 3 * hidden, device="cuda", dtype=torch.bfloat16)
    bad_mod = torch.randn(1, 4, 3 * hidden, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="contiguous prefix"):
        norm.adarmsnorm(r, bad_mod)
    with pytest.raises(ValueError, match="contiguous prefix"):
        norm.adarmsnorm_gated_residual(r, b, bad_gate, good_mod)
    with pytest.raises(ValueError, match="contiguous prefix"):
        norm.adarmsnorm_gated_residual(r, b, good_gate, bad_mod)

    r_div = torch.randn(2, 6, hidden, device="cuda", dtype=torch.bfloat16)
    bad_div_mod = torch.randn(4, 1, 3 * hidden, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cannot broadcast"):
        norm.adarmsnorm(r_div, bad_div_mod)


@requires_iluvatar
def test_iluvatar_gemm_clear_kpad_cache() -> None:
    from phyai_kernel.iluvatar.gemm import _KPAD_CACHE, clear_kpad_cache, linear_kpad32

    layer = torch.nn.Linear(272, 128, bias=True, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4, 272, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)

    out1 = linear_kpad32(layer, x, layer.bias)
    assert layer in _KPAD_CACHE
    torch.testing.assert_close(out1, expected, rtol=1e-2, atol=1e-2)

    clear_kpad_cache()
    assert layer not in _KPAD_CACHE
    out2 = linear_kpad32(layer, x, layer.bias)
    assert layer in _KPAD_CACHE
    torch.testing.assert_close(out2, expected, rtol=1e-2, atol=1e-2)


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
