"""LingBot V2 State paged SDPA with two layers in one CUDA graph."""

from dataclasses import replace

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
from phyai.models.lingbot_v2.state_kv import StateWorkspaceSdpaBackend


@pytest.mark.parametrize(
    "kv_length,use_workspace",
    [pytest.param(229, True, id="packed"), pytest.param(236, False, id="fallback")],
)
@torch.inference_mode()
def test_state_paged_sdpa_graph_replays_with_updated_slots(kv_length, use_workspace):
    device = torch.device("cuda")
    torch.manual_seed(43)
    layers = tuple(
        PagedAttention(
            num_heads=32,
            num_kv_heads=8,
            head_dim=128,
            layer_id=layer_id,
            causal=False,
            backend="sdpa",
        )
        for layer_id in range(2)
    )
    pool, reference_pool = (
        KVCachePool(
            num_layers=len(layers),
            num_slots=512,
            num_kv_heads=8,
            head_dim=128,
            dtype=torch.float32,
            device=device,
        )
        for _ in range(2)
    )
    for layer in layers:
        for cache, reference_cache in zip(
            pool.kv_buffer(layer.layer_id), reference_pool.kv_buffer(layer.layer_id)
        ):
            reference_cache.copy_(cache.normal_())

    backend, reference = StateWorkspaceSdpaBackend(), SdpaPagedBackend()
    for candidate in (backend, reference):
        candidate.init_cuda_graph_state(
            max_batch_size=1,
            max_num_tokens=1,
            max_paged_kv_indices=kv_length,
            device=device,
            params_dtype=torch.float32,
            layer_proto=layers[0],
        )

    slots = torch.randperm(pool.num_slots, dtype=torch.int32, device=device)
    meta = PagedAttnMetadata(
        mode=AttnMode.PREFILL,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=1,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, kv_length], dtype=torch.int32),
        paged_kv_indices=slots[:kv_length],
        paged_kv_last_page_len=torch.ones(1, dtype=torch.int32),
        write_indices=slots[kv_length - 1 : kv_length].long(),
    )
    main = torch.cuda.current_stream()
    owner, caller = torch.cuda.Stream(), torch.cuda.Stream()
    seed_plan = backend.init_capture_metadata(meta)
    plan = backend.with_workspace(seed_plan, owner)
    assert (plan is not seed_plan) == use_workspace
    ctx = PagedAttnCtx(backend, plan, meta.mode, meta.layout, pool, meta.write_indices)
    reference_ctx = replace(
        ctx,
        backend=reference,
        plan=reference.init_forward_metadata(meta),
        kv_pool=reference_pool,
    )
    inputs = tuple(
        tuple(torch.randn(1, heads, 128, device=device) for heads in (32, 8, 8))
        for _ in layers
    )

    graph = torch.cuda.CUDAGraph()
    with sdpa_kernel(SDPBackend.MATH):
        owner.wait_stream(main)
        with torch.cuda.stream(owner):
            for layer, layer_inputs in zip(layers, inputs):
                layer(*layer_inputs, ctx)
            with torch.cuda.graph(graph, stream=owner):
                actual = tuple(
                    layer(*layer_inputs, ctx)
                    for layer, layer_inputs in zip(layers, inputs)
                )
        main.wait_stream(owner)

        # Move both the read and write slots while keeping their captured buffers.
        for start in (0, 256, 128):
            indices = slots[start : start + kv_length]
            write_indices = indices[-1:].long()
            refreshed = replace(
                meta, paged_kv_indices=indices, write_indices=write_indices
            )
            for layer_inputs in inputs:
                for tensor in layer_inputs:
                    tensor.normal_()
            caller.wait_stream(main)
            with torch.cuda.stream(caller):
                ctx.write_indices.copy_(write_indices)
                backend.replay_metadata(plan, refreshed)
                graph.replay()
            main.wait_stream(caller)

            reference.replay_metadata(reference_ctx.plan, refreshed)
            step_reference = replace(reference_ctx, write_indices=write_indices)
            for layer, layer_inputs, output in zip(layers, inputs, actual):
                expected = layer(*layer_inputs, step_reference)
                torch.testing.assert_close(output, expected, atol=4e-6, rtol=4e-6)
                for cache, reference_cache in zip(
                    pool.kv_buffer(layer.layer_id),
                    reference_pool.kv_buffer(layer.layer_id),
                ):
                    torch.testing.assert_close(cache, reference_cache, atol=0, rtol=0)
