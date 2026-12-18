"""Check MetaX attention selection and replay."""

import sys
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from phyai.kernel import library
from phyai.kernel.device import _probe_device_cached, probe_device, profile_torch_device
from phyai.kernel.ops import attention
from phyai.kernel.registry import Catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import DeviceProfile, KernelQuery


def test_metax_device_uses_cuda_without_nvidia_sm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(name="MetaX C500"),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    _probe_device_cached.cache_clear()
    try:
        profile = probe_device("cuda:0")
        assert profile == DeviceProfile(vendor="metax", index=0)
        assert profile_torch_device(profile) == torch.device("cuda:0")
    finally:
        _probe_device_cached.cache_clear()


def test_metax_selection_requires_vendor_wheel_and_aot(monkeypatch, tmp_path):
    versions = {"flashinfer": "0.2.6"}

    def version(name):
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    def get_uri(backend, q, k, o, index, qk, vo, position, window, cap, reduction):
        assert backend == "fa2" and q == k == o
        assert index == torch.int32 and qk == vo
        assert (position, window, cap, reduction) == (0, False, False, False)
        return f"prefill_{q}_{qk}"

    monkeypatch.setattr(library, "version", version)
    monkeypatch.setattr(library, "_probes", {})
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit",
        SimpleNamespace(
            env=SimpleNamespace(FLASHINFER_AOT_DIR=tmp_path),
            get_batch_prefill_uri=get_uri,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.prefill",
        SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=object),
    )

    catalog = Catalog()
    attention.register(catalog)
    query = KernelQuery.build(
        "attention_paged",
        device="metax:xcore1000",
        dtype={"input": "bf16"},
        shape={"tokens": 50, "heads": 8, "kv_heads": 1, "head_dim": 256},
        attrs={"layout": "paged", "causal": False},
        mode="capture",
    )
    selector = Selector(catalog)
    assert selector.explain(query).selected == "sdpa.attention_paged"

    assert not library.library_available("mcflashinfer_norm")
    (tmp_path / "norm").mkdir()
    (tmp_path / "norm" / "norm.so").touch()
    library.reset_library_probes()
    assert library.library_available("mcflashinfer_norm")

    for uri in ("prefill_torch.bfloat16_256", "prefill_torch.float16_128"):
        (tmp_path / uri).mkdir()
        (tmp_path / uri / f"{uri}.so").touch()
    library.reset_library_probes()
    assert selector.explain(query).selected == "mcflashinfer.attention_paged"
    assert selector.explain(
        replace(query, attrs={**dict(query.attrs), "causal": True})
    ).selected == ("mcflashinfer.attention_paged")
    fp16_query = replace(
        query,
        shape={**dict(query.shape.dims), "head_dim": 128},
        dtype={"input": "fp16"},
    )
    assert selector.explain(fp16_query).selected == "mcflashinfer.attention_paged"
    for unsupported in (
        replace(query, shape={**dict(query.shape.dims), "head_dim": 128}),
        replace(query, dtype={"input": "fp32"}),
    ):
        assert selector.explain(unsupported).selected == "sdpa.attention_paged"
    assert selector.explain(replace(query, device="nvidia:sm80")).selected == (
        "flashinfer.attention_paged"
    )

    versions["flashinfer-python"] = "0.7.4"
    library.reset_library_probes()
    assert selector.explain(query).selected == "sdpa.attention_paged"


@pytest.mark.parametrize("half", ["bf16", "fp16"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_metax_paged_eager_and_replay_match_math_sdpa(half, head_dim, causal):
    device = torch.device("cuda", 0)
    if not torch.cuda.is_available() or probe_device(device).vendor != "metax":
        pytest.skip("Requires a MetaX GPU")
    library_name = library.MCFLASHINFER_PREFILLS[(half, head_dim)]
    if not library.library_available(library_name):
        pytest.skip(f"Requires the McFlashInfer {half} head_dim={head_dim} AOT kernel")

    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phyai.cache.kv_cache_pool import KVCachePool
    from phyai.layers.attention.enums import AttnLayout, AttnMode
    from phyai.layers.attention.paged.base import PagedAttnCtx, PagedAttnMetadata
    from phyai.layers.attention.paged.backends.flashinfer import FlashInferPagedBackend
    from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend
    from phyai.layers.attention.shared import select_paged_backend

    dtype = torch.bfloat16 if half == "bf16" else torch.float16
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=1,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=causal,
        layer_id=0,
    )
    backend = select_paged_backend(
        "attention_paged",
        layer,
        None,
        device=device,
        params_dtype=dtype,
        num_tokens=50,
        capture=True,
        runner_tag="pi05.expert",
    )
    assert isinstance(backend, FlashInferPagedBackend)
    reference = SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=50,
            max_paged_kv_indices=700,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    pool = KVCachePool(
        num_layers=1,
        num_slots=701,
        num_kv_heads=1,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(42)
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)
    q, k, v = (
        torch.randn(
            50, heads, head_dim, dtype=dtype, device=device, generator=generator
        )
        for heads in (8, 1, 1)
    )
    write_indices = torch.arange(1, 51, device=device)

    def metadata(kv_len, q_len=50):
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=1,
            num_query_tokens=q_len,
            cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device),
            paged_kv_indptr=torch.tensor([0, kv_len], dtype=torch.int32, device=device),
            paged_kv_indices=torch.arange(
                1, kv_len + 1, dtype=torch.int32, device=device
            ),
            paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
        )

    backend.init_forward_metadata(metadata(200, q_len=32))
    seed = metadata(200)
    plan = backend.init_capture_metadata(seed)
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=seed.mode,
        layout=seed.layout,
        kv_pool=pool,
        write_indices=write_indices,
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        backend.forward(layer, q, k, v, ctx)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend.forward(layer, q, k, v, ctx)

    for meta in (metadata(700), metadata(52), seed):
        backend.replay_metadata(plan, meta)
        graph.replay()
        eager = backend.forward(
            layer, q, k, v, replace(ctx, plan=backend.init_forward_metadata(meta))
        )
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
        torch.testing.assert_close(eager, expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(captured, expected, atol=0.02, rtol=0.02)


def test_metax_cacheless_selection_keeps_fallbacks(monkeypatch):
    monkeypatch.setattr(library, "_probes", {"flash_attn": True, "flashinfer": False})
    catalog = Catalog()
    attention.register(catalog)
    query = KernelQuery.build(
        "attention",
        device="metax:xcore1000",
        dtype={"input": "bf16", "key": "bf16", "value": "bf16"},
        shape={
            "tokens": 50,
            "kv_tokens": 72,
            "heads": 8,
            "kv_heads": 2,
            "head_dim": 72,
        },
        attrs={"layout": "padded", "causal": True},
        mode="capture",
    )
    selector = Selector(catalog)
    assert selector.explain(query).selected == "metax.attention"
    for attr, value in (
        ("mask_kind", "lengths"),
        ("has_attn_bias", True),
        ("sliding_window", 8),
        ("logits_soft_cap", 1.0),
    ):
        assert (
            selector.explain(
                replace(query, attrs={**dict(query.attrs), attr: value})
            ).selected
            == "sdpa.attention"
        )
    monkeypatch.setitem(library._probes, "flash_attn", False)
    assert selector.explain(query).selected == "sdpa.attention"


def test_metax_explicit_context_preserves_mask_and_bias():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phyai.layers.attention.enums import AttnLayout, AttnMode
    from phyai.layers.attention.mask import AttnMask
    from phyai.layers.attention.nocache.backends.metax import MetaXAttentionBackend
    from phyai.layers.attention.nocache.backends.sdpa import SdpaAttentionPlan
    from phyai.layers.attention.nocache.base import AttnCtx
    from phyai.layers.attention.nocache.layer import Attention

    attention_layer = Attention(1, 32, causal=False)
    ctx = AttnCtx(
        MetaXAttentionBackend(),
        SdpaAttentionPlan(),
        AttnMode.PREFILL,
        AttnLayout.PADDED_4D,
    )
    q = torch.zeros(1, 1, 1, 32)
    k = torch.zeros(1, 2, 1, 32)
    v = torch.ones_like(k)
    v[:, 1].fill_(100)
    mask = AttnMask.from_lengths(torch.tensor([1]))
    bias = torch.tensor([[0.0, float("-inf")]])
    unmasked = torch.full_like(q, 50.5)
    flash = Mock(return_value=unmasked)

    with (
        patch.dict(sys.modules, {"flash_attn": SimpleNamespace(flash_attn_func=flash)}),
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]),
    ):
        for masked in (replace(ctx, mask=mask), replace(ctx, attn_bias=bias)):
            torch.testing.assert_close(
                attention_layer(q, k, v, masked), torch.ones_like(q)
            )
        assert attention_layer(q, k, v, ctx) is unmasked
    flash.assert_called_once()


@pytest.mark.parametrize(
    "head_dim,dtype,ragged,causal",
    [
        (32, torch.float16, False, False),
        (64, torch.bfloat16, True, True),
        (72, torch.bfloat16, False, False),
        (96, torch.float16, True, False),
        (128, torch.bfloat16, False, True),
        (192, torch.float16, False, True),
        (256, torch.bfloat16, True, True),
    ],
)
@torch.inference_mode()
def test_metax_cacheless_attention_replay(head_dim, dtype, ragged, causal):
    if not torch.cuda.is_available() or probe_device("cuda:0").vendor != "metax":
        pytest.skip("Requires a MetaX GPU")
    if not library.library_available("flash_attn"):
        pytest.skip("Requires the MACA build of FlashAttention")

    from phyai.layers.attention.nocache.layer import Attention

    attention = Attention(8, head_dim, num_kv_heads=2, causal=causal)
    reference = Attention(8, head_dim, num_kv_heads=2, causal=causal, backend="eager")
    q = torch.randn(2, 25, 8, head_dim, dtype=dtype, device="cuda")
    k, v = (
        torch.randn(2, 36, 2, head_dim, dtype=dtype, device="cuda") for _ in range(2)
    )
    kwargs = {}
    if ragged:
        q, k, v = (t.flatten(0, 1) for t in (q, k, v))
        kwargs = {
            "cu_seqlens_q": torch.tensor([0, 32, 50], dtype=torch.int32, device="cuda"),
            "cu_seqlens_kv": torch.tensor(
                [0, 48, 72], dtype=torch.int32, device="cuda"
            ),
        }

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = attention(q, k, v, **kwargs)
    torch.cuda.current_stream().wait_stream(stream)
    assert {backend.name for backend in attention._resolved_backends.values()} == {
        "metax"
    }
    torch.testing.assert_close(
        eager, reference(q, k, v, **kwargs), atol=0.02, rtol=0.02
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = attention(q, k, v, **kwargs)

    q.mul_(0.5)
    v.add_(0.25)
    if ragged:
        kwargs["cu_seqlens_q"][1] = 24
        kwargs["cu_seqlens_kv"][1] = 38
    graph.replay()
    torch.testing.assert_close(
        replayed, reference(q, k, v, **kwargs), atol=0.02, rtol=0.02
    )
    if not ragged:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        sdpa = Attention(8, head_dim, num_kv_heads=2, causal=causal, backend="sdpa")
        with sdpa_kernel(SDPBackend.MATH):
            torch.testing.assert_close(
                attention(q, k, v), sdpa(q, k, v), atol=0, rtol=0
            )
        if head_dim == 72:
            from phyai.layers.attention.mask import AttnMask

            mask = AttnMask.from_lengths(torch.tensor([20, 30], device=q.device))
            torch.testing.assert_close(
                attention(q, k, v, mask=mask),
                reference(q, k, v, mask=mask),
                atol=0.02,
                rtol=0.02,
            )
            assert "sdpa" in {
                backend.name for backend in attention._resolved_backends.values()
            }
