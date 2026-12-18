"""Selection, lifecycle, numerical, and CUDA-graph tests for Iluvatar paged attention."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from phyai.cache import KVCachePool
from phyai.kernel.device import probe_device
from phyai.kernel.library import library_available
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.paged.backends.iluvatar import (
    IluvatarPagedBackend,
    IluvatarPagedPlan,
)
from phyai.layers.attention.paged.backends.sdpa import SdpaPagedBackend
from phyai.layers.attention.paged.base import PagedAttnCtx, PagedAttnMetadata
from phyai.layers.attention.shared import select_paged_backend
from phyai.runtime.cuda_graph_manager import CudaGraph


def _is_iluvatar() -> bool:
    return (
        torch.cuda.is_available()
        and probe_device("cuda").vendor == "iluvatar"
        and library_available("iluvatar")
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or probe_device("cuda").vendor != "iluvatar",
    reason="requires an Iluvatar GPU",
)
def test_iluvatar_corex_installation():
    assert library_available(
        "iluvatar"
    ), "Cannot load libcuinfer.so on Iluvatar. Check COREX_PATH and LD_LIBRARY_PATH."


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 3e-2, 2e-2
    return 1e-2, 1e-2


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
def test_iluvatar_graph_buffer_init_is_retryable(monkeypatch):
    backend = IluvatarPagedBackend()
    kwargs = dict(
        max_batch_size=2,
        max_num_tokens=8,
        max_paged_kv_indices=16,
        device=torch.device("cuda"),
        params_dtype=torch.float16,
        layer_proto=None,
    )
    with monkeypatch.context() as patch:

        def fail_alloc(*args, **kwargs):
            raise torch.OutOfMemoryError("test allocation failure")

        patch.setattr(torch, "zeros_like", fail_alloc)
        with pytest.raises(torch.OutOfMemoryError):
            backend.init_cuda_graph_state(**kwargs)
    assert backend._cu_q_buf is None and backend._max_seqlen_q == 0
    backend.init_cuda_graph_state(**kwargs)
    buf = backend._kv_indices_buf
    assert buf.numel() == 16
    backend.init_cuda_graph_state(**kwargs)
    assert backend._kv_indices_buf is buf


def test_iluvatar_paged_selection_rules(monkeypatch):
    from phyai.kernel import library

    monkeypatch.setattr(
        library,
        "_probes",
        {"phyai_kernel": True, "iluvatar": True, "flashinfer": False},
    )
    selector = Selector(build_catalog())
    base = KernelQuery.build(
        "attention_paged",
        device="iluvatar:iluvatar-gpu",
        dtype={"input": "bf16"},
        shape={"tokens": 50, "heads": 8, "kv_heads": 1, "head_dim": 256},
        attrs={"layout": "paged", "causal": True},
        mode="capture",
    )
    for half in ("bf16", "fp16"):
        for dim in (64, 128, 256):
            q = replace(
                base,
                dtype={"input": half},
                shape={**dict(base.shape.dims), "head_dim": dim},
            )
            assert selector.explain(q).selected == "iluvatar.attention_paged"

    for unsupported in (
        replace(base, shape={**dict(base.shape.dims), "head_dim": 72}),
        replace(base, dtype={"input": "fp32"}),
    ):
        assert selector.explain(unsupported).selected == "sdpa.attention_paged"

    monkeypatch.setitem(library._probes, "iluvatar", False)
    assert selector.explain(base).selected == "sdpa.attention_paged"


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
def test_iluvatar_paged_lifecycle_and_capacity_check():
    device = torch.device("cuda")
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=1,
        head_dim=128,
        scale=128**-0.5,
        causal=True,
        layer_id=0,
    )
    backend = IluvatarPagedBackend()
    backend.init_cuda_graph_state(
        max_batch_size=2,
        max_num_tokens=64,
        max_paged_kv_indices=256,
        device=device,
        params_dtype=torch.bfloat16,
        layer_proto=layer,
    )

    def make_meta(batch: int, kv_len: int) -> PagedAttnMetadata:
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=batch,
            num_query_tokens=batch * 16,
            cu_seqlens_q=torch.arange(
                0, (batch + 1) * 16, 16, dtype=torch.int32, device=device
            ),
            paged_kv_indptr=torch.arange(
                0, (batch + 1) * kv_len, kv_len, dtype=torch.int32, device=device
            ),
            paged_kv_indices=torch.arange(
                1, batch * kv_len + 1, dtype=torch.int32, device=device
            ),
            paged_kv_last_page_len=torch.ones(batch, dtype=torch.int32, device=device),
        )

    plan = backend.init_capture_metadata(make_meta(batch=2, kv_len=32))
    assert isinstance(plan, IluvatarPagedPlan)
    ptrs = (
        plan.cu_seqlens_q.data_ptr(),
        plan.paged_kv_indptr.data_ptr(),
        plan.paged_kv_indices.data_ptr(),
        plan.paged_kv_last_page_len.data_ptr(),
    )

    backend.replay_metadata(plan, make_meta(batch=1, kv_len=48))
    assert plan.batch == 1
    assert (
        plan.cu_seqlens_q.data_ptr(),
        plan.paged_kv_indptr.data_ptr(),
        plan.paged_kv_indices.data_ptr(),
        plan.paged_kv_last_page_len.data_ptr(),
    ) == ptrs

    with pytest.raises(ValueError, match="exceeds the captured capacity"):
        backend.replay_metadata(plan, make_meta(batch=3, kv_len=16))
    backend.replay_metadata(plan, make_meta(batch=2, kv_len=32))
    assert plan.batch == 2

    small = backend.init_capture_metadata(make_meta(batch=1, kv_len=32))
    with pytest.raises(ValueError, match="exceeds the captured capacity 1"):
        backend.replay_metadata(small, make_meta(batch=2, kv_len=16))
    assert small.batch == 1


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_iluvatar_paged_eager_and_graph_replay_match_math_sdpa(dtype, head_dim, causal):
    device = torch.device("cuda")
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
    assert isinstance(backend, IluvatarPagedBackend)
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
    q = torch.randn(50, 8, head_dim, dtype=dtype, device=device, generator=generator)
    k = torch.randn(50, 1, head_dim, dtype=dtype, device=device, generator=generator)
    v = torch.randn(50, 1, head_dim, dtype=dtype, device=device, generator=generator)
    write_indices = torch.arange(1, 51, device=device)

    def metadata(kv_len: int) -> PagedAttnMetadata:
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=1,
            num_query_tokens=50,
            cu_seqlens_q=torch.tensor([0, 50], dtype=torch.int32, device=device),
            paged_kv_indptr=torch.tensor([0, kv_len], dtype=torch.int32, device=device),
            paged_kv_indices=torch.arange(
                1, kv_len + 1, dtype=torch.int32, device=device
            ),
            paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
        )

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

    graph = CudaGraph()
    graph.capture(
        lambda q_in, k_in, v_in: backend.forward(layer, q_in, k_in, v_in, ctx),
        {"q_in": q, "k_in": k, "v_in": v},
    )

    atol, rtol = _tol(dtype)
    for meta in (metadata(700), metadata(52), seed):
        backend.replay_metadata(plan, meta)
        captured = graph.replay({"q_in": q, "k_in": k, "v_in": v})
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
        torch.testing.assert_close(eager, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(captured, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_iluvatar_paged_multibatch_permuted_pages_and_prefix_rewrite(causal):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    head_dim = 128
    generator = torch.Generator(device=device).manual_seed(123)
    layer = SimpleNamespace(
        num_heads=8,
        num_kv_heads=2,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=causal,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=512,
        num_kv_heads=2,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)

    q = torch.randn(48, 8, head_dim, dtype=dtype, device=device, generator=generator)
    k = torch.randn(48, 2, head_dim, dtype=dtype, device=device, generator=generator)
    v = torch.randn(48, 2, head_dim, dtype=dtype, device=device, generator=generator)
    write_indices = torch.arange(1, 49, device=device)

    backend = IluvatarPagedBackend()
    reference = SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=2,
            max_num_tokens=48,
            max_paged_kv_indices=400,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    def metadata(q_mid: int, kv_mid: int, kv_total: int) -> PagedAttnMetadata:
        perm = torch.randperm(511, device=device, generator=generator)[:kv_total] + 1
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=2,
            num_query_tokens=48,
            cu_seqlens_q=torch.tensor([0, q_mid, 48], dtype=torch.int32, device=device),
            paged_kv_indptr=torch.tensor(
                [0, kv_mid, kv_total], dtype=torch.int32, device=device
            ),
            paged_kv_indices=perm.to(torch.int32),
            paged_kv_last_page_len=torch.ones(2, dtype=torch.int32, device=device),
        )

    seed = metadata(24, 96, 192)
    plan = backend.init_capture_metadata(seed)
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=seed.mode,
        layout=seed.layout,
        kv_pool=pool,
        write_indices=write_indices,
    )

    graph = CudaGraph()
    graph.capture(
        lambda q_in, k_in, v_in: backend.forward(layer, q_in, k_in, v_in, ctx),
        {"q_in": q, "k_in": k, "v_in": v},
    )

    atol, rtol = _tol(dtype)
    for meta in (metadata(16, 120, 320), metadata(30, 64, 140), seed):
        backend.replay_metadata(plan, meta)
        captured = graph.replay({"q_in": q, "k_in": k, "v_in": v})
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
        torch.testing.assert_close(captured, expected, atol=atol, rtol=rtol)

    # Use a pool without captured writers: the next request reuses the plan
    # but an external writer changes the prefix outside write_indices.
    eager_pool = KVCachePool(
        num_layers=1,
        num_slots=512,
        num_kv_heads=2,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    eager_pool.k_buffer(0).normal_(generator=generator)
    eager_pool.v_buffer(0).normal_(generator=generator)
    eager_ctx = replace(
        ctx, kv_pool=eager_pool, plan=backend.init_forward_metadata(seed)
    )
    before = backend.forward(layer, q, k, v, eager_ctx)
    eager_pool.write_kv(
        0,
        torch.arange(100, 200, device=device),
        torch.empty_like(eager_pool.k_buffer(0)[100:200, 0]).normal_(
            generator=generator
        ),
        torch.empty_like(eager_pool.v_buffer(0)[100:200, 0]).normal_(
            generator=generator
        ),
    )
    after = backend.forward(layer, q, k, v, eager_ctx)
    assert not torch.equal(before, after)
    with sdpa_kernel(SDPBackend.MATH):
        expected = reference.forward(
            layer,
            q,
            k,
            v,
            replace(
                eager_ctx,
                backend=reference,
                plan=reference.init_forward_metadata(seed),
            ),
        )
    torch.testing.assert_close(after, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@torch.inference_mode()
def test_unit_page_pack_refreshes_slot_zero():
    """Padding tokens must not clobber slot_to_pos[0] when slot 0 holds live KV."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 4, 2, 64
    generator = torch.Generator(device=device).manual_seed(99)

    # Sequence has 10 valid tokens (slots 0..9) inside a 16-token padded pack so
    # padding exists and slot 0 is a valid attended KV entry.
    kv_len = 10
    max_kv = 16
    pool = KVCachePool(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_slots=32,
        page_size=1,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0)[:kv_len].normal_(generator=generator)
    pool.v_buffer(0)[:kv_len].normal_(generator=generator)

    layer = SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=False,
        layer_id=0,
    )
    backend = IluvatarPagedBackend()
    backend.init_cuda_graph_state(
        max_batch_size=1,
        max_num_tokens=1,
        max_paged_kv_indices=max_kv,
        device=device,
        params_dtype=dtype,
        layer_proto=layer,
    )
    reference = SdpaPagedBackend()
    reference.init_cuda_graph_state(
        max_batch_size=1,
        max_num_tokens=1,
        max_paged_kv_indices=max_kv,
        device=device,
        params_dtype=dtype,
        layer_proto=layer,
    )

    meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=1,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, kv_len], dtype=torch.int32, device=device),
        paged_kv_indices=torch.arange(kv_len, dtype=torch.int32, device=device),
        paged_kv_last_page_len=torch.tensor([1], dtype=torch.int32, device=device),
    )
    plan = backend.init_forward_metadata(meta)

    q = torch.randn(
        1, num_heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    k0 = pool.k_buffer(0)[0:1, 0].clone()
    v0 = pool.v_buffer(0)[0:1, 0].clone()
    write_zero = torch.tensor([0], dtype=torch.int64, device=device)

    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=write_zero,
    )
    k0_new = torch.full_like(k0, 2.0)
    v0_new = torch.full_like(v0, -3.0)
    backend.forward(layer, q, k0, v0, ctx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.forward(layer, q, k0, v0, ctx)
        refreshed = backend.forward(layer, q, k0_new, v0_new, ctx)
    graph.replay()
    assert backend._pack_state.refreshes == 1
    # Verify the fused path wrote k0_new/v0_new into ctx.kv_pool BEFORE the SDPA
    # reference overwrites the same slot.
    torch.testing.assert_close(pool.k_buffer(0)[0, 0], k0_new[0], rtol=0, atol=0)
    torch.testing.assert_close(pool.v_buffer(0)[0, 0], v0_new[0], rtol=0, atol=0)

    with sdpa_kernel(SDPBackend.MATH):
        expected = reference.forward(
            layer,
            q,
            k0_new,
            v0_new,
            replace(ctx, backend=reference, plan=reference.init_forward_metadata(meta)),
        )
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(refreshed, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_iluvatar_paged_multistep_cuda_graph_refresh_and_variable_replay(causal):
    """Multi-step CUDA graphs pack once on step 0 and fused-refresh later steps."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 8, 1, 256
    q_len = 50
    num_steps = 4
    generator = torch.Generator(device=device).manual_seed(2026)

    layer = SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=causal,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=800,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)

    backend = IluvatarPagedBackend()
    reference = SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=q_len,
            max_paged_kv_indices=700,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    suffix_slots = torch.arange(700, 700 + q_len, dtype=torch.int64, device=device)

    def metadata(prefix_len: int) -> tuple[PagedAttnMetadata, torch.Tensor]:
        prefix_slots = (
            torch.randperm(699, device=device, generator=generator)[:prefix_len] + 1
        )
        all_slots = torch.cat(
            [prefix_slots.to(torch.int32), suffix_slots.to(torch.int32)]
        )
        meta = PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=1,
            num_query_tokens=q_len,
            cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device),
            paged_kv_indptr=torch.tensor(
                [0, prefix_len + q_len], dtype=torch.int32, device=device
            ),
            paged_kv_indices=all_slots,
            paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
        )
        return meta, all_slots

    q_steps = torch.randn(
        num_steps,
        q_len,
        num_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    k_steps = torch.randn(
        num_steps,
        q_len,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    v_steps = torch.randn(
        num_steps,
        q_len,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )

    seed_meta, _ = metadata(150)
    plan = backend.init_capture_metadata(seed_meta)
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=seed_meta.mode,
        layout=seed_meta.layout,
        kv_pool=pool,
        write_indices=suffix_slots,
    )

    def run_steps(qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor) -> torch.Tensor:
        outs = []
        for s in range(num_steps):
            outs.append(backend.forward(layer, qs[s], ks[s], vs[s], ctx))
        return torch.stack(outs, dim=0)

    backend._pack_state.full_packs = 0
    backend._pack_state.refreshes = 0
    graph = CudaGraph()
    graph.capture(run_steps, {"qs": q_steps, "ks": k_steps, "vs": v_steps})
    # Only the captured steps share a pack. Eager warmups have no reuse boundary.
    assert backend._pack_state.full_packs == 1
    assert backend._pack_state.refreshes == num_steps - 1

    atol, rtol = _tol(dtype)
    meta = seed_meta
    for prefix_len in (600, 12, 150, None):
        if prefix_len is None:
            # Same layout and plan, different prefix on the next replay.
            pool.k_buffer(0)[:700].normal_(generator=generator)
            pool.v_buffer(0)[:700].normal_(generator=generator)
        else:
            meta, _ = metadata(prefix_len)
            backend.replay_metadata(plan, meta)
        captured = graph.replay({"qs": q_steps, "ks": k_steps, "vs": v_steps})
        # Verify the fused replay updated the suffix slots in pool BEFORE SDPA runs.
        torch.testing.assert_close(
            pool.k_buffer(0)[suffix_slots, 0], k_steps[-1], rtol=0, atol=0
        )
        torch.testing.assert_close(
            pool.v_buffer(0)[suffix_slots, 0], v_steps[-1], rtol=0, atol=0
        )

        ref_outs = []
        ref_plan = reference.init_forward_metadata(meta)
        ref_ctx = replace(ctx, backend=reference, plan=ref_plan)
        with sdpa_kernel(SDPBackend.MATH):
            for s in range(num_steps):
                ref_outs.append(
                    reference.forward(
                        layer, q_steps[s], k_steps[s], v_steps[s], ref_ctx
                    )
                )
        expected = torch.stack(ref_outs, dim=0)
        torch.testing.assert_close(captured, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@torch.inference_mode()
def test_iluvatar_paged_shared_pool_two_backends_invalidates_refresh():
    """A second backend mutating a shared KV pool must not leave stale packs."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 4, 2, 128
    generator = torch.Generator(device=device).manual_seed(777)

    layer = SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=False,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=128,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)

    state_backend = IluvatarPagedBackend()
    action_backend = IluvatarPagedBackend()
    ref_state = SdpaPagedBackend()
    ref_action = SdpaPagedBackend()
    for impl in (state_backend, action_backend, ref_state, ref_action):
        impl.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=16,
            max_paged_kv_indices=64,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    prefix_slots = torch.arange(1, 21, dtype=torch.int32, device=device)
    state_slots = torch.arange(21, 29, dtype=torch.int64, device=device)
    action_slots = torch.arange(29, 37, dtype=torch.int64, device=device)

    state_meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=8,
        cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 28], dtype=torch.int32, device=device),
        paged_kv_indices=torch.cat([prefix_slots, state_slots.to(torch.int32)]),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )
    action_meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=8,
        cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 36], dtype=torch.int32, device=device),
        paged_kv_indices=torch.cat(
            [prefix_slots, state_slots.to(torch.int32), action_slots.to(torch.int32)]
        ),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )

    state_plan = state_backend.init_capture_metadata(state_meta)
    action_plan = action_backend.init_capture_metadata(action_meta)
    state_ctx = PagedAttnCtx(
        backend=state_backend,
        plan=state_plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=state_slots,
    )
    action_ctx = PagedAttnCtx(
        backend=action_backend,
        plan=action_plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=action_slots,
    )

    num_steps = 3
    qs = torch.randn(
        num_steps,
        8,
        num_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    ks_s = torch.randn(
        num_steps,
        8,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    vs_s = torch.randn(
        num_steps,
        8,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    ks_a = torch.randn(
        num_steps,
        8,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    vs_a = torch.randn(
        num_steps,
        8,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )

    def run_coupled(q_in, ks_in, vs_in, ka_in, va_in):
        outs = []
        for s in range(num_steps):
            state_backend.forward(layer, q_in[s], ks_in[s], vs_in[s], state_ctx)
            outs.append(
                action_backend.forward(layer, q_in[s], ka_in[s], va_in[s], action_ctx)
            )
        return torch.stack(outs, dim=0)

    eager_out = run_coupled(qs, ks_s, vs_s, ks_a, vs_a)
    graph = CudaGraph()
    graph.capture(
        run_coupled,
        {"q_in": qs, "ks_in": ks_s, "vs_in": vs_s, "ka_in": ks_a, "va_in": vs_a},
    )
    graph_out = graph.replay(
        {"q_in": qs, "ks_in": ks_s, "vs_in": vs_s, "ka_in": ks_a, "va_in": vs_a}
    )

    ref_s_ctx = replace(
        state_ctx, backend=ref_state, plan=ref_state.init_forward_metadata(state_meta)
    )
    ref_a_ctx = replace(
        action_ctx,
        backend=ref_action,
        plan=ref_action.init_forward_metadata(action_meta),
    )
    ref_outs = []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(num_steps):
            ref_state.forward(layer, qs[s], ks_s[s], vs_s[s], ref_s_ctx)
            ref_outs.append(
                ref_action.forward(layer, qs[s], ks_a[s], vs_a[s], ref_a_ctx)
            )
    expected = torch.stack(ref_outs, dim=0)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(eager_out, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(graph_out, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@torch.inference_mode()
def test_iluvatar_paged_strided_kv_write_and_back_to_back_captures():
    """Strided QKV slices and back-to-back raw CUDA graphs without reset stay exact."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 8, 2, 128
    q_len = 16
    generator = torch.Generator(device=device).manual_seed(314)

    layer = SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=True,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=128,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)

    backend = IluvatarPagedBackend()
    reference = SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=q_len,
            max_paged_kv_indices=64,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    # Build non-contiguous strided K/V views from an interleaved buffer.
    qkv = torch.randn(
        q_len,
        num_heads + 2 * num_kv_heads,
        2,
        head_dim,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    q = qkv[:, :num_heads, 0, :].contiguous()
    k = qkv[:, num_heads : num_heads + num_kv_heads, 0, :]
    v = qkv[:, num_heads + num_kv_heads :, 0, :]
    assert not k.is_contiguous() and not v.is_contiguous()

    write_slots = torch.arange(32, 32 + q_len, dtype=torch.int64, device=device)
    meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=q_len,
        cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 48], dtype=torch.int32, device=device),
        paged_kv_indices=torch.arange(0, 48, dtype=torch.int32, device=device),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )
    plan = backend.init_capture_metadata(meta)
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=write_slots,
    )

    # Warmup once, then capture two raw graphs back-to-back with no eager call
    # or invalidate() in between.
    backend.forward(layer, q, k, v, ctx)
    g1 = torch.cuda.CUDAGraph()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        _ = backend.forward(layer, q, k, v, ctx)
    packs_after_g1 = backend._pack_state.full_packs
    with torch.cuda.graph(g2):
        out2 = backend.forward(layer, q, k, v, ctx)
    assert backend._pack_state.full_packs == packs_after_g1 + 1

    # Mutate prefix KV in-place before replaying g2: g2 must have recorded its
    # own full pack so it sees the mutated prefix rather than stale g1 buffers.
    pool.k_buffer(0)[:32].normal_(generator=generator)
    pool.v_buffer(0)[:32].normal_(generator=generator)
    g2.replay()
    torch.cuda.synchronize()

    with sdpa_kernel(SDPBackend.MATH):
        expected = reference.forward(
            layer,
            q,
            k.contiguous(),
            v.contiguous(),
            replace(ctx, backend=reference, plan=reference.init_forward_metadata(meta)),
        )
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out2, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
def test_iluvatar_paged_static_buffer_bounds() -> None:
    device = torch.device("cuda")
    layer = SimpleNamespace(
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        scale=64**-0.5,
        causal=True,
        layer_id=0,
    )
    backend = IluvatarPagedBackend()
    backend.init_cuda_graph_state(
        max_batch_size=2,
        max_num_tokens=16,
        max_paged_kv_indices=8,
        device=device,
        params_dtype=torch.bfloat16,
        layer_proto=layer,
    )

    # Re-initializing with smaller-or-equal capacity is a no-op; larger raises.
    backend.init_cuda_graph_state(
        max_batch_size=2,
        max_num_tokens=16,
        max_paged_kv_indices=8,
        device=device,
        params_dtype=torch.bfloat16,
        layer_proto=layer,
    )
    with pytest.raises(ValueError, match="already initialized with capacity"):
        backend.init_cuda_graph_state(
            max_batch_size=3,
            max_num_tokens=16,
            max_paged_kv_indices=8,
            device=device,
            params_dtype=torch.bfloat16,
            layer_proto=layer,
        )

    too_many_indices = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=4,
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 10], dtype=torch.int32, device=device),
        paged_kv_indices=torch.arange(10, dtype=torch.int32, device=device),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )
    with pytest.raises(ValueError, match="paged_kv_indices length"):
        backend.init_forward_metadata(too_many_indices)

    too_many_batches = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=3,
        num_query_tokens=3,
        cu_seqlens_q=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device),
        paged_kv_indices=torch.arange(3, dtype=torch.int32, device=device),
        paged_kv_last_page_len=torch.ones(3, dtype=torch.int32, device=device),
    )
    with pytest.raises(ValueError, match="batch 3 exceeds static capacity 2"):
        backend.init_forward_metadata(too_many_batches)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@pytest.mark.parametrize("causal", (False, True))
@torch.inference_mode()
def test_iluvatar_paged_replays_edge_offsets_and_smaller_batch(causal: bool) -> None:
    """Verify zero-KV sequences, q_len > kv_len, None last_page_len, and smaller-batch replay."""
    from phyai_kernel.iluvatar.attention import batch_prefill_paged

    device = torch.device("cuda")
    dtype = torch.bfloat16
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
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)
    q = torch.randn(50, 8, 256, dtype=dtype, device=device, generator=generator)
    k = torch.randn(50, 1, 256, dtype=dtype, device=device, generator=generator)
    v = torch.randn(50, 1, 256, dtype=dtype, device=device, generator=generator)
    write_indices = torch.arange(1, 51, device=device)

    # Direct batch_prefill_paged with empty kv_indices must return zeros, not uninitialized memory.
    empty_out = batch_prefill_paged(
        q,
        pool.k_buffer(0),
        pool.v_buffer(0),
        torch.tensor([0, 50], dtype=torch.int32, device=device),
        torch.tensor([0, 0], dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.int32, device=device),
        torch.ones(1, dtype=torch.int32, device=device),
        max_seqlen_q=50,
        max_seqlen_kv=0,
        softmax_scale=layer.scale,
        causal=causal,
    )
    assert torch.count_nonzero(empty_out) == 0

    def metadata_2(q_mid: int, kv_mid: int, kv_total: int) -> PagedAttnMetadata:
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

    backend, reference = IluvatarPagedBackend(), SdpaPagedBackend()
    for impl in (backend, reference):
        impl.init_cuda_graph_state(
            max_batch_size=2,
            max_num_tokens=50,
            max_paged_kv_indices=1018,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    seed = metadata_2(25, 100, 200)
    plan = backend.init_capture_metadata(seed)
    ctx = PagedAttnCtx(
        backend=backend,
        plan=plan,
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=write_indices,
    )
    backend.forward(layer, q, k, v, ctx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backend.forward(layer, q, k, v, ctx)

    smaller_batch = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=50,
        cu_seqlens_q=torch.tensor([0, 50], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 128], dtype=torch.int32, device=device),
        paged_kv_indices=torch.arange(1, 129, dtype=torch.int32, device=device),
    )

    for meta in (
        metadata_2(7, 500, 1018),
        metadata_2(21, 0, 500),
        metadata_2(25, 3, 7),
        metadata_2(21, 0, 0),
        smaller_batch,
        seed,
    ):
        backend.replay_metadata(plan, meta)
        graph.replay()
        torch.cuda.synchronize()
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
        torch.testing.assert_close(captured, expected, atol=0.04, rtol=0.03)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires Iluvatar ixinfer")
def test_iluvatar_paged_duplicate_slots_refresh_and_compact_pack() -> None:
    """Refresh every shared slot copy and bound the number of packed K/V rows."""
    from phyai_kernel.iluvatar.attention import (
        PagePackState,
        batch_prefill_paged,
        write_kv_unit,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_slots, kv_heads, q_heads, head_dim = 128, 2, 4, 64
    k_cache = torch.randn(num_slots, 1, kv_heads, head_dim, device=device, dtype=dtype)
    v_cache = torch.randn(num_slots, 1, kv_heads, head_dim, device=device, dtype=dtype)
    q = torch.randn(4, q_heads, head_dim, device=device, dtype=dtype)
    cu_q = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    # Two sequences sharing physical slots [1, 2, 3] in their prefix.
    kv_indptr = torch.tensor([0, 5, 10], dtype=torch.int32, device=device)
    kv_indices = torch.tensor(
        [1, 2, 3, 4, 5, 1, 2, 3, 6, 7], dtype=torch.int32, device=device
    )
    last_lens = torch.ones(2, dtype=torch.int32, device=device)

    pack_state = PagePackState()
    dirty = torch.tensor([2], dtype=torch.int64, device=device)
    # Initial full pack.
    batch_prefill_paged(
        q,
        k_cache,
        v_cache,
        cu_q,
        kv_indptr,
        kv_indices,
        last_lens,
        max_seqlen_q=2,
        max_seqlen_kv=10,
        softmax_scale=head_dim**-0.5,
        causal=True,
        pack_state=pack_state,
        pack_key=0,
        dirty_slots=dirty,
    )
    assert pack_state.full_packs == 1

    # Mutate shared slot 2 via fused write+refresh; both sequence copies must update.
    new_k = torch.randn(1, kv_heads, head_dim, device=device, dtype=dtype) * 5.0
    new_v = torch.randn(1, kv_heads, head_dim, device=device, dtype=dtype) * 5.0
    refreshed = batch_prefill_paged(
        q,
        k_cache,
        v_cache,
        cu_q,
        kv_indptr,
        kv_indices,
        last_lens,
        max_seqlen_q=2,
        max_seqlen_kv=10,
        softmax_scale=head_dim**-0.5,
        causal=True,
        pack_state=pack_state,
        pack_key=0,
        dirty_slots=dirty,
        new_k=new_k,
        new_v=new_v,
    )
    assert pack_state.refreshes == 1
    torch.testing.assert_close(k_cache[2, 0], new_k[0], rtol=0, atol=0)
    torch.testing.assert_close(v_cache[2, 0], new_v[0], rtol=0, atol=0)
    fresh = batch_prefill_paged(
        q,
        k_cache,
        v_cache,
        cu_q,
        kv_indptr,
        kv_indices,
        last_lens,
        max_seqlen_q=2,
        max_seqlen_kv=10,
        softmax_scale=head_dim**-0.5,
        causal=True,
    )
    torch.testing.assert_close(refreshed, fresh, rtol=0, atol=0)

    # Compact O(total_kv) packing check for B=8 with large total max_seqlen_kv.
    batch = 8
    per_seq = 32
    total_kv = batch * per_seq
    k_big = torch.randn(total_kv + 4, 1, kv_heads, head_dim, device=device, dtype=dtype)
    v_big = torch.randn_like(k_big)
    q_big = torch.randn(batch, q_heads, head_dim, device=device, dtype=dtype)
    cu_q_big = torch.arange(batch + 1, dtype=torch.int32, device=device)
    indptr_big = torch.arange(
        0, total_kv + 1, per_seq, dtype=torch.int32, device=device
    )
    indices_big = torch.arange(total_kv, dtype=torch.int32, device=device)
    last_big = torch.ones(batch, dtype=torch.int32, device=device)
    ps_big = PagePackState()
    batch_prefill_paged(
        q_big,
        k_big,
        v_big,
        cu_q_big,
        indptr_big,
        indices_big,
        last_big,
        max_seqlen_q=1,
        max_seqlen_kv=total_kv,
        softmax_scale=head_dim**-0.5,
        causal=True,
        pack_state=ps_big,
        pack_key=0,
    )
    entry = ps_big.entries[0]
    assert entry.packed_k.shape[0] <= (total_kv // 16) + batch

    # Native page_size=16 with empty kv_indices returns zeros without crashing.
    k_p16 = torch.randn(4, 16, kv_heads, head_dim, device=device, dtype=dtype)
    v_p16 = torch.randn_like(k_p16)
    empty_p16 = batch_prefill_paged(
        q,
        k_p16,
        v_p16,
        cu_q,
        torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.int32, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
        max_seqlen_q=2,
        max_seqlen_kv=16,
        softmax_scale=head_dim**-0.5,
        causal=True,
    )
    assert torch.count_nonzero(empty_p16) == 0

    # write_kv_unit rejects mismatched dtypes or non-contiguous caches.
    with pytest.raises(ValueError, match="dtype"):
        write_kv_unit(
            k_cache,
            v_cache.float(),
            dirty,
            new_k,
            new_v.float(),
        )
    with pytest.raises(ValueError, match="contiguous"):
        write_kv_unit(
            k_cache.transpose(2, 3),
            v_cache.transpose(2, 3),
            dirty,
            new_k.transpose(1, 2),
            new_v.transpose(1, 2),
        )

    # batch_prefill_paged rejects mismatched k_cache/v_cache shapes.
    with pytest.raises(ValueError, match="k_cache shape"):
        batch_prefill_paged(
            q,
            k_cache,
            v_cache[:, :, :1, :].contiguous(),
            cu_q,
            kv_indptr,
            kv_indices,
            last_lens,
            max_seqlen_q=2,
            max_seqlen_kv=10,
            softmax_scale=head_dim**-0.5,
            causal=True,
        )

    # Standalone refresh with duplicate dirty slot IDs updates all packed copies.
    dup_dirty = torch.tensor([2, 2, 2, 2], dtype=torch.int64, device=device)
    k_dup = torch.randn(1, kv_heads, head_dim, device=device, dtype=dtype) * 3.0
    v_dup = torch.randn(1, kv_heads, head_dim, device=device, dtype=dtype) * 3.0
    k_cache[2, 0].copy_(k_dup[0])
    v_cache[2, 0].copy_(v_dup[0])
    dup_out = batch_prefill_paged(
        q,
        k_cache,
        v_cache,
        cu_q,
        kv_indptr,
        kv_indices,
        last_lens,
        max_seqlen_q=2,
        max_seqlen_kv=10,
        softmax_scale=head_dim**-0.5,
        causal=True,
        pack_state=pack_state,
        pack_key=0,
        dirty_slots=dup_dirty,
    )
    fresh_dup = batch_prefill_paged(
        q,
        k_cache,
        v_cache,
        cu_q,
        kv_indptr,
        kv_indices,
        last_lens,
        max_seqlen_q=2,
        max_seqlen_kv=10,
        softmax_scale=head_dim**-0.5,
        causal=True,
    )
    torch.testing.assert_close(dup_out, fresh_dup, rtol=0, atol=0)


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@torch.inference_mode()
def test_standalone_kv_write_invalidates_pack_after_epoch_change(monkeypatch):
    from phyai_kernel.iluvatar import attention

    monkeypatch.setattr(attention, "_cache_write_seq", {})
    monkeypatch.setattr(attention, "_default_write_seq", 0)
    monkeypatch.setattr(attention, "_write_seq_counter", 0)
    cache = torch.zeros(16, 1, 1, 64, dtype=torch.bfloat16, device="cuda")
    values = torch.zeros_like(cache)
    q = torch.zeros(1, 2, 64, dtype=cache.dtype, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    indices = torch.tensor([8], dtype=torch.int32, device="cuda")
    last = torch.ones(1, dtype=torch.int32, device="cuda")
    dirty = torch.tensor([1], device="cuda")
    state = attention.PagePackState()

    def read():
        return attention.batch_prefill_paged(
            q,
            cache,
            values,
            cu,
            cu,
            indices,
            last,
            1,
            1,
            0.125,
            False,
            pack_state=state,
            pack_key=0,
            dirty_slots=dirty,
        )

    torch.testing.assert_close(read(), torch.zeros_like(q))
    read()
    assert state.full_packs == 1
    for i, value in enumerate((4.0, 8.0, 12.0, 16.0)):
        offset = 1 if i >= 2 else 0
        attention.write_kv_unit(
            cache[offset:] if i != 3 else cache[offset:].clone(),
            values[offset:],
            indices.long() - offset,
            cache[:1, 0].clone(),
            torch.full_like(values[:1, 0], value),
        )
        if i == 0:
            # Evict the write before a reader with the original zero stamp runs.
            attention._cache_write_seq.update(dict.fromkeys(range(4096), 1))
            attention._notify_cache_write(cache.clone(), values.clone())
            assert cache.data_ptr() not in attention._cache_write_seq
        torch.testing.assert_close(read(), torch.full_like(q, value))
        assert state.full_packs == i + 2


@pytest.mark.parametrize(
    "page_size,missing", [(1, "new_k"), (1, "new_v"), (1, "dirty_slots"), (16, None)]
)
def test_reject_unsupported_deferred_kv_write(page_size, missing):
    from phyai_kernel.iluvatar.attention import batch_prefill_paged

    q = torch.empty(1, 1, 64, dtype=torch.bfloat16)
    cache = q.unsqueeze(1).expand(1, page_size, 1, 64)
    slots = torch.zeros(1, dtype=torch.int32)
    kwargs = dict(new_k=q, new_v=q, dirty_slots=slots)
    if missing:
        del kwargs[missing]
    with pytest.raises(ValueError, match="Deferred writes"):
        batch_prefill_paged(
            q, cache, cache, slots, slots, slots, slots, 1, 1, 0.125, False, **kwargs
        )


@pytest.mark.skipif(not _is_iluvatar(), reason="requires an Iluvatar GPU with ixinfer")
@torch.inference_mode()
def test_iluvatar_paged_eager_read_after_other_backend_graph_replay():
    """Eager backend reading a shared pool must see writes from another backend's graph replay."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 4, 2, 128
    generator = torch.Generator(device=device).manual_seed(909)

    layer = SimpleNamespace(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=head_dim**-0.5,
        causal=False,
        layer_id=0,
    )
    pool = KVCachePool(
        num_layers=1,
        num_slots=64,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    pool.k_buffer(0).normal_(generator=generator)
    pool.v_buffer(0).normal_(generator=generator)

    writer_backend = IluvatarPagedBackend()
    reader_backend = IluvatarPagedBackend()
    ref_backend = SdpaPagedBackend()
    for impl in (writer_backend, reader_backend, ref_backend):
        impl.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=8,
            max_paged_kv_indices=32,
            device=device,
            params_dtype=dtype,
            layer_proto=layer,
        )

    shared_slots = torch.arange(1, 9, dtype=torch.int64, device=device)
    reader_slots = torch.arange(9, 17, dtype=torch.int64, device=device)
    writer_meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=8,
        cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 8], dtype=torch.int32, device=device),
        paged_kv_indices=shared_slots.to(torch.int32),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )
    reader_meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=8,
        cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32, device=device),
        paged_kv_indptr=torch.tensor([0, 16], dtype=torch.int32, device=device),
        paged_kv_indices=torch.cat(
            [shared_slots.to(torch.int32), reader_slots.to(torch.int32)]
        ),
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32, device=device),
    )

    writer_ctx = PagedAttnCtx(
        backend=writer_backend,
        plan=writer_backend.init_capture_metadata(writer_meta),
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=shared_slots,
    )
    reader_ctx = PagedAttnCtx(
        backend=reader_backend,
        plan=reader_backend.init_forward_metadata(reader_meta),
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        kv_pool=pool,
        write_indices=reader_slots,
    )

    q = torch.randn(
        8, num_heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    k_w1 = torch.randn(
        8, num_kv_heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    v_w1 = torch.randn(
        8, num_kv_heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    k_r = torch.randn(
        8, num_kv_heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    v_r = torch.randn(
        8, num_kv_heads, head_dim, dtype=dtype, device=device, generator=generator
    )

    # 1. Capture writer_backend writing shared_slots.
    graph = CudaGraph()
    graph.capture(
        lambda q_in, k_in, v_in: writer_backend.forward(
            layer, q_in, k_in, v_in, writer_ctx
        ),
        {"q_in": q, "k_in": k_w1, "v_in": v_w1},
    )

    # The graph can outlive the backend. Keep its metadata buffers alive.
    writer_plan = writer_ctx.plan
    writer_state = weakref.ref(writer_backend._pack_state)
    del writer_ctx, writer_backend
    gc.collect()
    assert writer_state() is None
    reader_backend.forward(layer, q, k_r, v_r, reader_ctx)
    assert len(reader_backend._pack_state.entries) == 0

    def replay(k, v):
        graph.replay({"q_in": q, "k_in": k, "v_in": v})
        torch.testing.assert_close(pool.k_buffer(0)[shared_slots, 0], k, rtol=0, atol=0)
        torch.testing.assert_close(pool.v_buffer(0)[shared_slots, 0], v, rtol=0, atol=0)

    ref_ctx = replace(
        reader_ctx,
        backend=ref_backend,
        plan=ref_backend.init_forward_metadata(reader_meta),
    )
    atol, rtol = _tol(dtype)
    k_w2 = torch.full_like(k_w1, 3.0)
    v_w2 = torch.full_like(v_w1, -4.0)
    replay(k_w2, v_w2)
    got_live = reader_backend.forward(layer, q, k_r, v_r, reader_ctx)
    with sdpa_kernel(SDPBackend.MATH):
        expected_live = ref_backend.forward(layer, q, k_r, v_r, ref_ctx)
    torch.testing.assert_close(got_live, expected_live, atol=atol, rtol=rtol)

    k_w3 = torch.full_like(k_w1, -2.5)
    v_w3 = torch.full_like(v_w1, 5.0)
    replay(k_w3, v_w3)
    del graph, writer_plan
    gc.collect()

    got = reader_backend.forward(layer, q, k_r, v_r, reader_ctx)
    with sdpa_kernel(SDPBackend.MATH):
        expected = ref_backend.forward(layer, q, k_r, v_r, ref_ctx)
    torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
