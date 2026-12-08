"""GPU numerical verification and microbenchmark for fused Triton GLU, RMSNorm, and RoPE."""

from __future__ import annotations

import json
from functools import partial

import torch
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from enactive.modeling.components.vlm.normalization import configure_gemma_rms_norm
from enactive.modeling.ops.arithmetic import GELU, GLU, ROTARY
from enactive.modeling.ops.arithmetic_spec import (
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_FIRST_ORDER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_EAGER,
    GLU_PRODUCT_TRITON_FUSED,
    RMS_NORM_PROVIDER_INHERIT,
    RMS_NORM_TRITON_FUSED,
    ROTARY_PROVIDER_INHERIT,
    ROTARY_PROVIDER_TRITON_FUSED,
)


def _time_fwd_bwd(fn, inputs, warmup=5, iters=20):
    for _ in range(warmup):
        for t in inputs:
            if t.grad is not None:
                t.grad = None
        out = fn()
        out.sum().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        for t in inputs:
            if t.grad is not None:
                t.grad = None
        out = fn()
        out.sum().backward()
    end.record()
    torch.cuda.synchronize()
    peak_extra_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
    return start.elapsed_time(end) / iters, peak_extra_mib


def bench_glu(device):
    results = {}
    for label, gelu_sel in [
        ("torch_tanh", GELU_TANH_TORCH),
        ("torch_erf", GELU_ERF_TORCH),
        ("flax_tanh", GELU_FLAX_TANH_FIRST_ORDER),
    ]:
        act = GELU.resolve(gelu_sel)().to(device)
        for shape in [(8, 968, 16384), (8, 50, 4096)]:
            torch.manual_seed(0)
            g0 = torch.randn(shape, device=device, dtype=torch.bfloat16)
            u0 = torch.randn(shape, device=device, dtype=torch.bfloat16)
            dy = torch.randn(shape, device=device, dtype=torch.bfloat16)

            g_ref = g0.clone().requires_grad_(True)
            u_ref = u0.clone().requires_grad_(True)
            y_ref = GLU.resolve(GLU_PRODUCT_EAGER)(g_ref, u_ref, act)
            y_ref.backward(dy)

            g_tri = g0.clone().requires_grad_(True)
            u_tri = u0.clone().requires_grad_(True)
            y_tri = GLU.resolve(GLU_PRODUCT_TRITON_FUSED)(g_tri, u_tri, act)
            y_tri.backward(dy)

            eager_ms, eager_mib = _time_fwd_bwd(
                partial(GLU.resolve(GLU_PRODUCT_EAGER), g_ref, u_ref, act),
                [g_ref, u_ref],
            )
            triton_ms, triton_mib = _time_fwd_bwd(
                partial(GLU.resolve(GLU_PRODUCT_TRITON_FUSED), g_tri, u_tri, act),
                [g_tri, u_tri],
            )
            results[f"{label}/{shape}"] = {
                "out_max_abs": float((y_tri - y_ref).abs().max().item()),
                "dgate_max_abs": float((g_tri.grad - g_ref.grad).abs().max().item()),
                "dup_max_abs": float((u_tri.grad - u_ref.grad).abs().max().item()),
                "eager_ms": round(eager_ms, 3),
                "triton_ms": round(triton_ms, 3),
                "speedup": round(eager_ms / triton_ms, 3),
                "eager_extra_mib": round(eager_mib, 1),
                "triton_extra_mib": round(triton_mib, 1),
                "dispatch": dict(act._enactive_glu_execution),
            }
    return results


def bench_rms_norm(device):
    results = {}
    for shape in [(8, 968, 2048), (8, 50, 1024)]:
        dim = shape[-1]
        torch.manual_seed(0)
        x0 = torch.randn(shape, device=device, dtype=torch.bfloat16)
        dy = torch.randn(shape, device=device, dtype=torch.bfloat16)
        w0 = torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.1

        ref_mod = GemmaRMSNorm(dim, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        ref_mod.weight.data.copy_(w0)
        configure_gemma_rms_norm(ref_mod, selection=RMS_NORM_PROVIDER_INHERIT)

        tri_mod = GemmaRMSNorm(dim, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        tri_mod.weight.data.copy_(w0)
        configure_gemma_rms_norm(tri_mod, selection=RMS_NORM_TRITON_FUSED)

        x_ref = x0.clone().requires_grad_(True)
        y_ref = ref_mod(x_ref)
        y_ref.backward(dy)

        x_tri = x0.clone().requires_grad_(True)
        y_tri = tri_mod(x_tri)
        y_tri.backward(dy)

        # Determinism check
        x_tri2 = x0.clone().requires_grad_(True)
        tri_mod.weight.grad = None
        y_tri2 = tri_mod(x_tri2)
        y_tri2.backward(dy)
        det_dx = bool(torch.equal(x_tri.grad.view(torch.int16), x_tri2.grad.view(torch.int16)))

        eager_ms, eager_mib = _time_fwd_bwd(partial(ref_mod, x_ref), [x_ref, ref_mod.weight])
        triton_ms, triton_mib = _time_fwd_bwd(partial(tri_mod, x_tri), [x_tri, tri_mod.weight])
        results[str(shape)] = {
            "out_max_abs": float((y_tri - y_ref).abs().max().item()),
            "dx_max_abs": float((x_tri.grad - x_ref.grad).abs().max().item()),
            "dw_max_abs": float((tri_mod.weight.grad - ref_mod.weight.grad).abs().max().item()),
            "deterministic_dx": det_dx,
            "eager_ms": round(eager_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(eager_ms / triton_ms, 3),
            "eager_extra_mib": round(eager_mib, 1),
            "triton_extra_mib": round(triton_mib, 1),
            "dispatch": dict(tri_mod._enactive_rms_norm_execution),
        }
    return results


def bench_rotary(device):
    results = {}
    for shape in [(8, 8, 968, 256), (8, 8, 50, 256)]:
        b, _h, s, d = shape
        torch.manual_seed(0)
        x0 = torch.randn(shape, device=device, dtype=torch.bfloat16)
        dy = torch.randn(shape, device=device, dtype=torch.bfloat16)
        rad = torch.randn((b, s, d // 2), device=device, dtype=torch.float32)
        cos, sin = torch.cos(rad), torch.sin(rad)

        x_ref = x0.clone().requires_grad_(True)
        y_ref = ROTARY.resolve(ROTARY_PROVIDER_INHERIT)(x_ref, cos, sin, None)
        y_ref.backward(dy)

        x_tri = x0.clone().requires_grad_(True)
        y_tri = ROTARY.resolve(ROTARY_PROVIDER_TRITON_FUSED)(x_tri, cos, sin, None)
        y_tri.backward(dy)

        eager_ms, eager_mib = _time_fwd_bwd(
            partial(ROTARY.resolve(ROTARY_PROVIDER_INHERIT), x_ref, cos, sin, None), [x_ref]
        )
        triton_ms, triton_mib = _time_fwd_bwd(
            partial(ROTARY.resolve(ROTARY_PROVIDER_TRITON_FUSED), x_tri, cos, sin, None), [x_tri]
        )
        results[str(shape)] = {
            "out_max_abs": float((y_tri - y_ref).abs().max().item()),
            "dx_max_abs": float((x_tri.grad - x_ref.grad).abs().max().item()),
            "eager_ms": round(eager_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(eager_ms / triton_ms, 3),
            "eager_extra_mib": round(eager_mib, 1),
            "triton_extra_mib": round(triton_mib, 1),
        }
    return results


def main():
    device = torch.device("cuda")
    payload = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "glu": bench_glu(device),
        "rms_norm": bench_rms_norm(device),
        "rotary": bench_rotary(device),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
