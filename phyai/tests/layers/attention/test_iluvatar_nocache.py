"""Numerical and CUDA-graph tests for the Iluvatar cacheless attention backend."""

from __future__ import annotations

import pytest
import torch

from phyai.kernel.call import explain
from phyai.kernel.device import probe_device
from phyai.kernel.library import library_available
from phyai.layers.attention import Attention, AttnMask
from phyai.runtime.cuda_graph_manager import CudaGraph


def _is_iluvatar() -> bool:
    return (
        torch.cuda.is_available()
        and probe_device("cuda").vendor == "iluvatar"
        and library_available("iluvatar")
    )


pytestmark = pytest.mark.skipif(
    not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer"
)


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 3e-2, 2e-2
    return 5e-3, 5e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("lens_q", "lens_k", "heads", "kv_heads", "head_dim", "causal", "sw", "softcap"),
    [
        ([256, 256], [256, 256], 16, 16, 64, False, None, None),
        ([17, 130, 45], [17, 130, 45], 16, 8, 128, True, None, None),
        ([40, 20], [160, 80], 16, 8, 64, False, None, None),
        ([40, 20], [160, 80], 16, 8, 128, True, None, None),
        ([64, 64], [64, 64], 8, 4, 48, False, None, None),
        ([128, 64], [128, 64], 8, 4, 128, True, 32, None),
        ([64, 64], [64, 64], 8, 4, 128, False, None, 50.0),
    ],
)
def test_iluvatar_ragged_matches_eager(
    dtype, lens_q, lens_k, heads, kv_heads, head_dim, causal, sw, softcap
):
    torch.manual_seed(0)
    cu_q = torch.tensor(
        [0, *torch.tensor(lens_q).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(lens_k).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    q = torch.randn(sum(lens_q), heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(sum(lens_k), kv_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(sum(lens_k), kv_heads, head_dim, device="cuda", dtype=dtype)

    layer = Attention(
        heads,
        head_dim,
        num_kv_heads=kv_heads,
        causal=causal,
        sliding_window=sw,
        logits_soft_cap=softcap,
    )
    ref_layer = Attention(
        heads,
        head_dim,
        num_kv_heads=kv_heads,
        causal=causal,
        sliding_window=sw,
        logits_soft_cap=softcap,
        backend="eager",
    )

    out = layer(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k)
    ref = ref_layer(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k)
    assert {b.name for b in layer._resolved_backends.values()} == {"iluvatar"}
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("b", "sq", "sk", "heads", "kv_heads", "head_dim", "causal", "masked"),
    [
        (1, 160, 160, 16, 8, 128, True, False),
        (1, 160, 160, 32, 32, 64, False, True),
        (1, 40, 160, 32, 32, 48, False, True),
        (2, 40, 160, 16, 8, 64, True, True),
        (3, 256, 256, 16, 16, 72, False, False),
    ],
)
def test_iluvatar_padded_matches_eager(
    dtype, b, sq, sk, heads, kv_heads, head_dim, causal, masked
):
    torch.manual_seed(1)
    q = torch.randn(b, sq, heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(b, sk, kv_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(b, sk, kv_heads, head_dim, device="cuda", dtype=dtype)
    mask = None
    if masked:
        key_mask = torch.ones(b, sk, dtype=torch.bool, device="cuda")
        key_mask[:, sk // 2 :] = False
        mask = AttnMask.from_key_mask(key_mask)

    layer = Attention(heads, head_dim, num_kv_heads=kv_heads, causal=causal)
    ref_layer = Attention(
        heads, head_dim, num_kv_heads=kv_heads, causal=causal, backend="eager"
    )
    out = layer(q, k, v, mask=mask)
    ref = ref_layer(q, k, v, mask=mask)
    assert {b_.name for b_ in layer._resolved_backends.values()} == {"iluvatar"}
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def test_iluvatar_ragged_and_masked_padded_capture_under_cuda_graph():
    torch.manual_seed(2)
    # Ragged vision-style attention (Qwen3-VL shape)
    cu = torch.tensor([0, 256, 512], dtype=torch.int32, device="cuda")
    q_r = torch.randn(512, 16, 64, device="cuda", dtype=torch.bfloat16)
    k_r = torch.randn(512, 16, 64, device="cuda", dtype=torch.bfloat16)
    v_r = torch.randn(512, 16, 64, device="cuda", dtype=torch.bfloat16)
    ragged_layer = Attention(16, 64, causal=False)
    ref_r = ragged_layer(q_r, k_r, v_r, cu_seqlens_q=cu)

    graph_r = CudaGraph()
    graph_r.capture(
        lambda q, k, v: ragged_layer(q, k, v, cu_seqlens_q=cu),
        {"q": q_r, "k": k_r, "v": v_r},
    )
    out_r = graph_r.replay({"q": q_r, "k": k_r, "v": v_r})
    torch.testing.assert_close(out_r, ref_r, atol=0.0, rtol=0.0)

    # Padded masked d=48 cross-attention (GR00T DiT shape)
    q_p = torch.randn(1, 40, 32, 48, device="cuda", dtype=torch.bfloat16)
    k_p = torch.randn(1, 160, 32, 48, device="cuda", dtype=torch.bfloat16)
    v_p = torch.randn(1, 160, 32, 48, device="cuda", dtype=torch.bfloat16)
    key_mask = torch.ones(1, 160, dtype=torch.bool, device="cuda")
    key_mask[:, 100:] = False
    mask = AttnMask.from_key_mask(key_mask)
    padded_layer = Attention(32, 48, causal=False)
    ref_p = padded_layer(q_p, k_p, v_p, mask=mask)

    graph_p = CudaGraph()
    graph_p.capture(
        lambda q, k, v: padded_layer(q, k, v, mask=mask),
        {"q": q_p, "k": k_p, "v": v_p},
    )
    out_p = graph_p.replay({"q": q_p, "k": k_p, "v": v_p})
    torch.testing.assert_close(out_p, ref_p, atol=0.0, rtol=0.0)


def test_iluvatar_selection_defers_segments_and_bias_to_sdpa():
    trace_seg = explain(
        "attention",
        role="attention",
        device=torch.device("cuda"),
        dtype={"input": torch.bfloat16, "key": torch.bfloat16, "value": torch.bfloat16},
        shape={
            "tokens": 16,
            "kv_tokens": 16,
            "heads": 4,
            "kv_heads": 4,
            "head_dim": 64,
        },
        attrs={"layout": "padded", "causal": False, "mask_kind": "segments"},
    )
    assert trace_seg.selected == "sdpa.attention"

    trace_bias = explain(
        "attention",
        role="attention",
        device=torch.device("cuda"),
        dtype={"input": torch.bfloat16, "key": torch.bfloat16, "value": torch.bfloat16},
        shape={
            "tokens": 16,
            "kv_tokens": 16,
            "heads": 4,
            "kv_heads": 4,
            "head_dim": 64,
        },
        attrs={"layout": "padded", "causal": False, "has_attn_bias": True},
    )
    assert trace_bias.selected == "sdpa.attention"


def test_sdpa_masked_cuda_graph_capture_on_iluvatar():
    device = torch.device("cuda")
    torch.manual_seed(2026)
    attn = Attention(32, 48, causal=False, backend="sdpa")
    q = torch.randn(1, 42, 32, 48, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 160, 32, 48, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 160, 32, 48, device=device, dtype=torch.bfloat16)
    key_mask = torch.ones(1, 160, device=device, dtype=torch.bool)
    key_mask[:, 156:] = False
    mask = AttnMask.from_key_mask(key_mask)

    ref = attn(q, k, v, mask=mask)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out = attn(q, k, v, mask=mask)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)


def test_iluvatar_padded_sliced_mask_stale_stride():
    """Sliced size-1 mask dims carry stale PyTorch strides that cuinfer rejects unless canonicalized."""
    from phyai_kernel.iluvatar.attention import batch_prefill_padded

    device = torch.device("cuda")
    torch.manual_seed(42)
    q = torch.randn(1, 32, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16)
    mask_buf = torch.ones(1, 1, 2, 16, device=device, dtype=torch.bool)
    mask_buf[:, :, :, 12:] = False
    sliced_mask = mask_buf[:, :, :1, :]
    assert sliced_mask.stride()[0] > sliced_mask.numel()

    out = batch_prefill_padded(
        q, k, v, softmax_scale=64**-0.5, causal=False, mask=sliced_mask
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=sliced_mask,
        scale=64**-0.5,
    ).transpose(1, 2)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
