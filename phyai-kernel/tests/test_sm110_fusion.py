"""Pi0.5 projection parity against FlashInfer/cuDNN, graph replay and hot loads."""

from types import SimpleNamespace

import pytest
import torch

from phyai_kernel.cuda.sm110.fusion import (
    DenseMLPFusion,
    _ProjectionState,
    refresh_packed_mlp_weights,
)


def check_projection(actual, expected):
    assert torch.isfinite(actual).all()
    relative_error = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm()
    assert relative_error < 0.0045, relative_error.item()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("gated", [True, False])
def test_projection_storage_survives_weight_load_and_graph_replay(gated):
    # Exercise the same packing and storage publication on any CUDA GPU.
    with torch.inference_mode():
        weight = torch.randn(16, 8, dtype=torch.bfloat16, device="cuda")
        bias = None if gated else torch.zeros(16, dtype=weight.dtype, device="cuda")
        projection = SimpleNamespace(weight=weight, bias=bias)
        state = _ProjectionState(weight, bias, gated)
    mlp = SimpleNamespace(
        gated=gated,
        _sm110_projection_state=state,
        gate_up_proj=projection,
        fc1=projection,
    )
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        output = state.weight.clone()
        bias_output = None if gated else state.bias.clone()
    # The existing graph retains its original data pointers when a loader
    # supplies new storage, even when the originals were inference tensors.
    with torch.cuda.stream(torch.cuda.Stream()):
        projection.weight = torch.randn_like(weight)
        if not gated:
            projection.bias = torch.randn_like(bias)
        refresh_packed_mlp_weights(mlp)
    graph.replay()
    expected = (
        projection.weight.reshape(2, 8, 8).transpose(0, 1)
        if gated
        else projection.weight
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    if not gated:
        torch.testing.assert_close(bias_output, projection.bias, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0),
    reason="requires SM110",
)
@pytest.mark.parametrize(
    "gated,rows", ((False, 512), (True, 528), (True, 560), (True, 624), (True, 712))
)
@torch.no_grad()
def test_fused_projection_matches_default_gemm_and_activation(gated, rows):
    from flashinfer.activation import gelu_and_mul
    from flashinfer.gemm import mm_bf16

    torch.manual_seed(1021)
    hidden, intermediate = (2048, 16384) if gated else (1152, 4304)
    width = 2 * intermediate if gated else intermediate
    weight = (
        torch.randn(width, hidden, device="cuda", dtype=torch.bfloat16) * hidden**-0.5
    )
    bias = None if gated else torch.randn(width, device="cuda", dtype=weight.dtype)
    projection = SimpleNamespace(weight=weight, bias=bias)
    mlp = SimpleNamespace(gated=gated, gate_up_proj=projection, fc1=projection)
    mlp.down_proj = mlp.fc2 = lambda x: (x, None)
    facts = SimpleNamespace(
        lookup={"shape.tokens": rows, "attrs.gated": gated}.__getitem__
    )
    operation = DenseMLPFusion(facts)
    x = torch.randn(rows, hidden, dtype=weight.dtype, device="cuda")

    def reference():
        value = mm_bf16(x, weight.t(), bias=bias, out_dtype=x.dtype, backend="cudnn")
        return (
            gelu_and_mul(value)
            if gated
            else torch.nn.functional.gelu(value, approximate="none")
        )

    check_projection(operation(mlp, x), reference())
    packed_ptr = mlp._sm110_projection_state.weight.data_ptr()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        operation(mlp, x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = operation(mlp, x)
        x.add_(0.0625)
        graph.replay()
        check_projection(output, reference())
    assert mlp._sm110_projection_state.weight.data_ptr() == packed_ptr
    torch.cuda.current_stream().wait_stream(stream)
    weight.mul_(0.75)
    refresh_packed_mlp_weights(mlp)
    graph.replay()
    check_projection(output, reference())
