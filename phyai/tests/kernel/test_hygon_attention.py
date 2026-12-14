"""Check Hygon routing and paged attention graph replay."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from phyai.cache import KVCachePool
from phyai.kernel import library
from phyai.kernel.device import probe_device
from phyai.kernel.ops import attention
from phyai.kernel.registry import Catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.nocache.base import AttnCtx
from phyai.layers.attention.nocache.backends import hygon as nocache_hygon
from phyai.layers.attention.nocache.backends.sdpa import SdpaAttentionPlan
from phyai.layers.attention.paged.base import PagedAttnCtx, PagedAttnMetadata
from phyai.layers.attention.paged.backends.hygon import (
    HygonExtendPlan,
    HygonPagedBackend,
)
from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend
from phyai.layers.attention.shared import select_paged_backend


@pytest.mark.parametrize("available", [False, True])
def test_hygon_nocache_prefers_available_flash(available, monkeypatch):
    monkeypatch.setattr(nocache_hygon, "_flash_available", lambda: available)
    backend = nocache_hygon.HygonAttentionBackend()
    expected = [SDPBackend.FLASH_ATTENTION] if available else []
    assert backend.sdp_backends == [*expected, SDPBackend.MATH]
    explicit_math = nocache_hygon.HygonAttentionBackend(use_flash=False)
    assert explicit_math.sdp_backends == [SDPBackend.MATH]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_hygon_nocache_default_matches_expected_backend(dtype):
    if not torch.version.hip or str(probe_device("cuda").arch) != "gfx936":
        pytest.skip("Requires a Hygon gfx936 device.")
    backend = nocache_hygon.HygonAttentionBackend()
    if SDPBackend.FLASH_ATTENTION not in backend.sdp_backends:
        pytest.skip("Requires Hygon Flash Attention.")
    expected = nocache_hygon.HygonAttentionBackend(use_flash=dtype == torch.bfloat16)
    ctx = AttnCtx(
        backend=backend,
        plan=SdpaAttentionPlan(),
        mode=AttnMode.PREFILL,
        layout=AttnLayout.PADDED_4D,
    )
    layer = SimpleNamespace(
        num_heads=16,
        num_kv_heads=16,
        scale=72**-0.5,
        causal=False,
        sliding_window=None,
        logits_soft_cap=None,
    )
    q, k, v = (
        torch.randn(2, 256, 16, 72, device="cuda", dtype=dtype) for _ in range(3)
    )
    actual = backend.forward(layer, q, k, v, ctx)
    reference = expected.forward(layer, q, k, v, replace(ctx, backend=expected))
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.parametrize("runner_tag", ["pi05.expert", "other_runner"])
def test_hygon_paged_selection(runner_tag):
    layer = SimpleNamespace(num_heads=8, num_kv_heads=1, head_dim=256, causal=False)
    result = select_paged_backend(
        "attention_paged",
        layer,
        None,
        device="amd:gfx936",
        params_dtype=torch.bfloat16,
        num_tokens=50,
        capture=True,
        runner_tag=runner_tag,
    )
    assert isinstance(result, HygonPagedBackend)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("use_extend", [False, True])
def test_hygon_paged_replays_new_sequence_offsets(causal, use_extend):
    if not torch.version.hip or str(probe_device("cuda").arch) != "gfx936":
        pytest.skip("Requires a Hygon gfx936 device.")
    dtype = torch.bfloat16
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(42)
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=1,
        head_dim=256,
        scale=256**-0.5,
        causal=causal,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=2048,
        num_kv_heads=1,
        head_dim=256,
        dtype=dtype,
        device=device,
    )
    pool.k_buffers[0].normal_(generator=generator)
    pool.v_buffers[0].normal_(generator=generator)
    q = torch.randn(50, 8, 256, dtype=dtype, device=device, generator=generator)
    k = torch.randn(50, 1, 256, dtype=dtype, device=device, generator=generator)
    v = torch.randn(50, 1, 256, dtype=dtype, device=device, generator=generator)
    write_indices = torch.arange(1, 51, device=device)

    def metadata(q_mid: int, kv_mid: int, kv_total: int) -> PagedAttnMetadata:
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=2,
            num_query_tokens=50,
            cu_seqlens_q=torch.tensor([0, q_mid, 50], dtype=torch.int32, device=device),
            paged_kv_indptr=torch.tensor(
                [0, kv_mid, kv_total], dtype=torch.int32, device=device
            ),
            paged_kv_indices=torch.randperm(2047, device=device, generator=generator)[
                :kv_total
            ].to(torch.int32)
            + 1,
        )

    backend, reference = HygonPagedBackend(use_extend=use_extend), SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=2,
            max_num_tokens=50,
            max_paged_kv_indices=1018,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )
    seed = metadata(25, 100, 200)
    plan = backend.init_capture_metadata(seed)
    if use_extend and not isinstance(plan, HygonExtendPlan):
        pytest.skip("Requires Hygon aiter Extend Attention.")
    assert isinstance(plan, HygonExtendPlan) == use_extend
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=write_indices,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend.forward(layer, q, k, v, ctx)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend.forward(layer, q, k, v, ctx)
    for meta in (
        metadata(7, 500, 1018),
        metadata(21, 0, 500),
        metadata(25, 3, 7),
        metadata(21, 0, 0),
        seed,
    ):
        backend.replay_metadata(plan, meta)
        graph.replay()
        with sdpa_kernel(SDPBackend.MATH):
            expected = reference.forward(
                layer,
                q,
                k,
                v,
                replace(
                    ctx, backend=reference, plan=reference.init_forward_metadata(meta)
                ),
            )
        torch.testing.assert_close(captured, expected, atol=0.02, rtol=0.02)
        eager_ctx = replace(ctx, plan=backend.init_forward_metadata(meta))
        eager = backend.forward(layer, q, k, v, eager_ctx)
        torch.testing.assert_close(eager, expected, atol=0.02, rtol=0.02)


def test_hygon_ragged_selection(monkeypatch):
    monkeypatch.setattr(library, "_probes", {"flash_attn": True})
    catalog = Catalog()
    attention.register(catalog)
    selector = Selector(catalog)
    query = KernelQuery.build(
        "attention",
        device="amd:gfx936",
        dtype={"input": "bf16", "key": "bf16", "value": "bf16"},
        shape={
            "tokens": 512,
            "kv_tokens": 512,
            "heads": 16,
            "kv_heads": 16,
            "head_dim": 72,
        },
        attrs={"layout": "ragged", "causal": False},
        mode="capture",
    )
    assert selector.explain(query).selected == "hygon.attention"
    windowed = replace(query, attrs={**dict(query.attrs), "sliding_window": 8})
    assert selector.explain(windowed).selected == "eager.attention"
    monkeypatch.setitem(library._probes, "flash_attn", False)
    assert selector.explain(query).selected == "eager.attention"


@pytest.mark.parametrize(
    "head_dim,dtype,causal",
    [
        (64, torch.float16, True),
        (72, torch.bfloat16, False),
        (128, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_hygon_ragged_replays_new_offsets(head_dim, dtype, causal):
    if probe_device("cuda").arch != "gfx936":
        pytest.skip("Requires a Hygon gfx936 device.")
    pytest.importorskip("flash_attn")
    from phyai.layers.attention.nocache import Attention

    layer = Attention(8, head_dim, causal=causal)
    reference = Attention(8, head_dim, causal=causal, backend="eager")
    qkv = torch.randn(96, 3, 8, head_dim, device="cuda", dtype=dtype)
    q, k, v = qkv.unbind(1)
    cu = torch.tensor([0, 48, 96], device="cuda", dtype=torch.int32)
    cu_kv = cu.clone() if head_dim == 128 else None

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(q, k, v, cu_seqlens_q=cu, cu_seqlens_kv=cu_kv)
    torch.cuda.current_stream().wait_stream(stream)
    assert {b.name for b in layer._resolved_backends.values()} == {"hygon"}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(q, k, v, cu_seqlens_q=cu, cu_seqlens_kv=cu_kv)
    for boundary in (48, 32):
        cu[1] = boundary
        qkv.normal_()
        graph.replay()
        expected = reference(q, k, v, cu_seqlens_q=cu, cu_seqlens_kv=cu_kv)
        torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
