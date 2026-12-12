"""Check selection and CUDA Graph replay for MetaX PI0.5 operators."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from phyai.kernel.device import probe_device
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.types import KernelQuery


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize(
    ("kernel_id", "reference"),
    [
        ("phyai_kernel.adarmsnorm", "torch.adarmsnorm"),
        ("mcflashinfer.rmsnorm", "torch.rmsnorm"),
        ("phyai_kernel.rope", "eager.rope"),
        ("phyai_kernel.activation.gelu_and_mul", "torch.activation.gelu_and_mul"),
        (
            "phyai_kernel.activation.gelu_tanh_and_mul",
            "torch.activation.gelu_tanh_and_mul",
        ),
        ("phyai_kernel.activation.silu_and_mul", "torch.activation.silu_and_mul"),
    ],
)
@torch.inference_mode()
def test_metax_operators_replay(kernel_id, reference, short):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or probe_device(device).vendor != "metax":
        pytest.skip("Requires a MetaX GPU")

    dtype = torch.float16 if short else torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(42)

    def rand(*dims):
        return torch.randn(*dims, device=device, dtype=dtype, generator=generator)

    op = reference.split(".")[1]
    dtypes = {"input": dtype}
    attrs = {}
    if op == "adarmsnorm":
        hidden = 768 if short else 1024
        modulation = rand(1, 1, 3 * hidden)
        if short:
            modulation = modulation.float()
        dtypes["modulation"] = modulation.dtype
        shape = {"tokens": 50, "hidden": hidden, "cond_dim": hidden}
        args = (rand(1, 50, hidden), modulation, 1e-6)
    elif op == "rmsnorm":
        hidden = 1152 if short else 2048
        variant = "default" if short else "gemma"
        dtypes["weight"] = dtype
        shape = {"tokens": 624, "hidden": hidden}
        attrs = {"rank": 3, "variant": variant}
        args = (rand(1, 624, hidden), rand(hidden) * 0.1, 1e-6)
    elif op == "rope":
        dim = 72 if short else 256
        shape = {
            "tokens": 50,
            "head_dim": dim,
            "rotary_dim": dim,
            "heads_q": 8,
            "heads_k": 1,
        }
        attrs = {"rope_type": "default", "interleave": short, "rank": 3}
        positions = torch.arange(50, device=device, dtype=torch.int32)
        angles = torch.randn((128, dim // 2), device=device, generator=generator)
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
        args = (positions, rand(50, 8, dim), rand(50, 1, dim), cache)
    else:
        hidden = 1152 if short else 8192
        shape = {"tokens": 50, "hidden": hidden}
        attrs = {
            "activation": reference.split(".")[2].removesuffix("_and_mul"),
            "gated": True,
        }
        args = (rand(50, hidden),)

    selector = Selector(build_catalog())
    query = KernelQuery.build(
        op, device=device, dtype=dtypes, shape=shape, attrs=attrs, mode="capture"
    )
    actual = selector.select(query)
    expected = selector.select(query, prefer=(reference,))
    assert actual.kernel_id == kernel_id
    assert expected.kernel_id == reference

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        actual.execute(*args)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = actual.execute(*args)

    args[0].add_(1)
    graph.replay()
    tolerance = 0.0 if op == "rope" or (op == "activation" and not short) else 0.02
    torch.testing.assert_close(
        captured, expected.execute(*args), atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize(
    "m,n,k,bias",
    [
        (10, 512, 32, False),
        (50, 1024, 32, True),
        (100, 2048, 32, True),
        (200, 1024, 32, False),
        (50, 32, 1024, True),
        (100, 32, 1024, False),
    ],
)
@torch.inference_mode()
def test_metax_bf16_gemm_replay(m, n, k, bias):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or probe_device(device).vendor != "metax":
        pytest.skip("Requires a MetaX GPU")

    dtype = torch.bfloat16
    selector = Selector(build_catalog())
    query = KernelQuery.build(
        "gemm",
        device=device,
        dtype={"input": dtype, "weight": dtype, "output": dtype},
        shape={"M": m, "N": n, "K": k},
        quant={"format": "bf16"},
        mode="capture",
    )
    implementation = selector.select(query)
    assert implementation.kernel_id == "phyai_kernel.gemm.metax_bf16"

    x = torch.randn(1, m, k, device=device, dtype=dtype)
    weight = torch.randn(n, k, device=device, dtype=dtype) * 0.02
    bias = torch.randn(n, device=device, dtype=dtype) * 0.02 if bias else None
    layer = SimpleNamespace(weight=weight)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        implementation.execute(layer, x, bias)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = implementation.execute(layer, x, bias)

    x.mul_(0.5)
    weight.add_(0.01)
    graph.replay()
    fallback = (m, n, k) == (100, 32, 1024)
    torch.testing.assert_close(
        captured,
        torch.nn.functional.linear(x, weight, bias),
        atol=0 if fallback else 0.001,
        rtol=0 if fallback else 0.008,
    )
    strided = x.transpose(-1, -2).contiguous().transpose(-1, -2)
    torch.testing.assert_close(
        implementation.execute(layer, strided, bias),
        torch.nn.functional.linear(strided, weight, bias),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "n,k,kernel_name", [(512, 32, "_short_input"), (32, 1024, "_short_output")]
)
def test_metax_bf16_gemm_validates_input_width(n, k, kernel_name):
    pytest.importorskip("triton")
    from phyai_kernel.triton import metax_gemm

    weight = torch.empty((n, k), dtype=torch.bfloat16)
    with patch.object(metax_gemm, kernel_name) as kernel:
        wrong_width = torch.empty((50, k // 2), dtype=weight.dtype)
        with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
            metax_gemm.bf16_linear(wrong_width, weight, None)
        kernel.__getitem__.assert_not_called()

        matching_width = torch.empty((50, k), dtype=weight.dtype)
        assert metax_gemm.bf16_linear(matching_width, weight, None).shape == (50, n)
        kernel.__getitem__.return_value.assert_called_once()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("variant", ["default", "gemma"])
@torch.inference_mode()
def test_metax_fused_rmsnorm_exposes_both_outputs(dtype, variant):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or probe_device(device).vendor != "metax":
        pytest.skip("Requires a MetaX GPU")

    selector = Selector(build_catalog())
    query = KernelQuery.build(
        "rmsnorm_add",
        device=device,
        dtype={"input": dtype, "weight": dtype, "residual": dtype},
        shape={"tokens": 50, "hidden": 1024},
        attrs={"variant": variant},
        mode="capture",
    )
    implementation = selector.select(query)
    reference = selector.select(query, prefer=("torch.rmsnorm_add",))
    assert implementation.kernel_id == "mcflashinfer.rmsnorm_add"

    x = torch.randn(1, 50, 1024, device=device, dtype=dtype)
    residual = torch.randn_like(x) * 0.25
    weight = torch.randn(1024, device=device, dtype=dtype) * 0.1
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        implementation.execute(x.clone(), residual.clone(), weight, 1e-6)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        normalized, new_residual = implementation.execute(x, residual, weight, 1e-6)

    x.normal_()
    residual.normal_()
    expected, expected_residual = reference.execute(
        x.clone(), residual.clone(), weight, 1e-6
    )
    graph.replay()
    assert normalized is x and new_residual is residual
    torch.testing.assert_close(normalized, expected, atol=0.02, rtol=0.02)
    torch.testing.assert_close(new_residual, expected_residual, atol=0, rtol=0)
