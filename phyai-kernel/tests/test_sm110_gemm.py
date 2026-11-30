"""Pi0.5 BF16 GEMM contracts, graph replay and checkpoint hot loads."""

from types import SimpleNamespace

import pytest
import torch

from phyai_kernel.cuda.sm110 import gemm


def _check_gemm(actual, expected):
    assert torch.isfinite(actual).all()
    relative = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-12)
    assert relative < 0.0045, relative.item()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
thor = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0),
    reason="requires SM110",
)


@cuda
@pytest.mark.parametrize("packed", (True, False))
@pytest.mark.parametrize("inference", (True, False))
def test_replayed_gemm_sees_reloaded_weights(monkeypatch, packed, inference):
    # Exercise the real wrapper and graph on any GPU; only the math plan is replaced.
    class MatmulPlan:
        def __init__(self, config, flat, state, output, stream):
            self.bias = state.bias

        def run(self, flat, weight, output, stream):
            torch.mm(flat, weight if packed else weight.t(), out=output)
            output.add_(self.bias)

    monkeypatch.setattr(gemm, "_prepare_plan", MatmulPlan)
    config = dict(target="test", m=3, n=8, k=16, bias=True, packed=packed)
    kernel = gemm.Gemm(config)
    with torch.inference_mode(inference):
        weight = torch.zeros((8, 16), device="cuda", dtype=torch.bfloat16)
        bias = torch.arange(8, device=weight.device, dtype=weight.dtype)
    x = torch.ones((1, 3, 16), dtype=weight.dtype, device=weight.device)
    layer = SimpleNamespace(weight=weight, bias=bias)
    kernel(layer, x, bias)
    state = layer._sm110_gemm_states[(packed, True)]
    address = state.weight.data_ptr()
    bias_address = state.bias.data_ptr()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kernel(layer, x, bias)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = kernel(layer, x, bias)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(output, bias.expand_as(output), rtol=0, atol=0)
    assert len(state.plans) == 2
    assert state.weight.data_ptr() == address

    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        layer.weight.data.fill_(2)
        layer.bias.data.fill_(1)
        layer.refresh_gemm_weights(layer)
    graph.replay()
    assert torch.equal(output, torch.full_like(output, 33))

    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        layer.weight = torch.full_like(weight, 3)
        layer.bias = torch.full_like(bias, 4)
        layer.refresh_gemm_weights(layer)
    graph.replay()
    assert torch.equal(output, torch.full_like(output, 52))
    assert state.weight.data_ptr() == address
    assert state.bias.data_ptr() == bias_address

    # Eager execution also notices a replaced Parameter and its normal version counter.
    layer.weight = torch.zeros_like(weight)
    assert torch.equal(kernel(layer, x, layer.bias), torch.full_like(output, 4))
    layer.weight.fill_(1)
    assert torch.equal(kernel(layer, x, layer.bias), torch.full_like(output, 20))
    graph.replay()
    assert torch.equal(output, torch.full_like(output, 20))


@cuda
def test_capture_requires_warmed_gemm_weights_and_stream():
    x = torch.zeros((3, 16), device="cuda", dtype=torch.bfloat16)
    weight = x.new_ones((8, 16))
    layer = SimpleNamespace(weight=weight, bias=None)
    op = gemm.Gemm(dict(target="test", m=3, n=8, k=16, bias=False, packed=True))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        with pytest.raises(RuntimeError, match="Warm up Thor GEMM weights"):
            op(layer, x, None)
        x.clone()
    gemm._weights(layer, weight, None, True)
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        with pytest.raises(
            RuntimeError, match="Warm up Thor GEMM on its capture stream"
        ):
            op(layer, x, None)
        x.clone()


@cuda
def test_invalid_gemm_contract_rejected_before_compilation():
    config = dict(target="test", m=3, n=8, k=16, bias=True, packed=True)
    x = torch.empty((3, 16), device="cuda", dtype=torch.bfloat16)
    weight = x.new_empty((8, 16))
    bias = x.new_zeros(8)
    op = gemm.Gemm(config)
    for value, param, vector in (
        (x.float(), weight, bias),
        (x[:1], weight, bias),
        (x[:, :8], weight, bias),
        (x, weight.t().contiguous().t(), bias),
        (x, weight, None),
        (x, weight, bias[1:]),
        (x, weight, bias.float()),
    ):
        with pytest.raises(ValueError, match="Thor GEMM"):
            op(SimpleNamespace(weight=param), value, vector)


@thor
@pytest.mark.parametrize(
    "config", gemm.configurations(), ids=lambda row: f"{row['target']}-{row['m']}"
)
@torch.no_grad()
def test_gemm_stream_graph_and_hot_load_against_cudnn(config):
    from flashinfer.gemm import mm_bf16

    torch.manual_seed(1021)
    m, n, k = (config[name] for name in ("m", "n", "k"))
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((n, k), dtype=x.dtype, device=x.device) * k**-0.5
    bias = torch.randn(n, dtype=x.dtype, device=x.device) if config["bias"] else None
    layer = SimpleNamespace(weight=weight, bias=bias)
    op = gemm.Gemm(config)

    def reference():
        return mm_bf16(
            x, layer.weight.t(), bias=layer.bias, out_dtype=x.dtype, backend="cudnn"
        )

    _check_gemm(op(layer, x, bias), reference())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(layer, x, bias)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = op(layer, x, bias)
        x.add_(0.125)
        output.fill_(float("nan"))
        graph.replay()
        _check_gemm(output, reference())
    torch.cuda.current_stream().wait_stream(stream)
    layer.weight = weight.clone().mul_(0.75)
    if bias is not None:
        layer.bias = bias.clone().add_(0.125)
    layer.refresh_gemm_weights(layer)
    graph.replay()
    _check_gemm(output, reference())
