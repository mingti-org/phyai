"""Regression tests for LingBot V2 Action attention and QKV preparation."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from phyai.cache import KVCachePool
from phyai.layers.attention import (
    AttnLayout,
    AttnMode,
    PagedAttention,
    PagedAttnCtx,
    PagedAttnMetadata,
    SdpaPagedBackend,
)
from phyai.models.lingbot_v2.action_attention import ActionSdpaBackend
from phyai.models.lingbot_v2.action_qkv import try_fused_action_qkv_rope


@pytest.mark.parametrize("length", [50, 279])
@torch.inference_mode()
def test_action_attention_preserves_query_rows_and_cache(length):
    device = torch.device("cuda")
    torch.manual_seed(804)
    layer = PagedAttention(
        32, 128, layer_id=0, causal=False, num_kv_heads=8, backend="sdpa"
    )
    q = torch.randn(50, 32, 256, device=device)[..., ::2]
    k = torch.randn(50, 8, 128, device=device)
    v = torch.randn_like(k)
    slots = torch.randperm(320, device=device)[:length].int()
    meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=50,
        cu_seqlens_q=torch.tensor([0, 50], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, length], dtype=torch.int32),
        paged_kv_indices=slots,
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32),
        write_indices=slots[-50:].long(),
    )
    initial = tuple(torch.randn(320, 1, 8, 128, device=device) for _ in range(2))
    outputs, caches = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for backend in (SdpaPagedBackend(), ActionSdpaBackend()):
            pool = KVCachePool(
                num_layers=1,
                num_slots=320,
                num_kv_heads=8,
                head_dim=128,
                dtype=torch.float32,
                device=device,
            )
            for buffer, seed in zip(pool.kv_buffer(0), initial, strict=True):
                buffer.copy_(seed)
            backend.init_cuda_graph_state(
                max_batch_size=1,
                max_num_tokens=50,
                max_paged_kv_indices=length,
                device=device,
                params_dtype=torch.float32,
                layer_proto=layer,
            )
            plan = backend.init_forward_metadata(meta)
            ctx = PagedAttnCtx(
                backend, plan, meta.mode, meta.layout, pool, meta.write_indices
            )
            outputs.append(layer(q, k, v, ctx))
            caches.append(pool.kv_buffer(0))
    if length == 50:
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    else:
        torch.testing.assert_close(outputs[0], outputs[1], atol=1e-5, rtol=1e-4)
    for reference, actual in zip(*caches, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@torch.inference_mode()
def test_fused_qkv_rope_matches_separate_rounding_on_strided_input():
    torch.manual_seed(805)
    packed = torch.randn(1, 50, 6208, device="cuda", dtype=torch.bfloat16)[..., 16:6160]
    cos, sin = (torch.randn(1, 50, 160, device="cuda")[..., 8:136] for _ in range(2))
    before = packed.clone(), cos.clone(), sin.clone()
    actual = try_fused_action_qkv_rope(packed, cos, sin)
    assert actual is not None

    def rotate(tensor, heads):
        tensor = tensor.reshape(50, heads, 128)
        low, high = tensor.chunk(2, dim=-1)
        return (
            tensor * cos[0, :, None] + torch.cat((-high, low), dim=-1) * sin[0, :, None]
        )

    q, k, v = packed[0].float().split((4096, 1024, 1024), dim=-1)
    expected = rotate(q, 32), rotate(k, 8), v.reshape(50, 8, 128)
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            result.view(torch.int32), ref.contiguous().view(torch.int32), atol=0, rtol=0
        )
    for result, ref in zip((packed, cos, sin), before, strict=True):
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
    assert try_fused_action_qkv_rope(packed[:, :49], cos[:, :49], sin[:, :49]) is None
    assert try_fused_action_qkv_rope(packed.float(), cos, sin) is None
