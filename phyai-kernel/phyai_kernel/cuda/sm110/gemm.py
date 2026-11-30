"""Pi0.5 BF16 GEMMs for Thor with model-owned weights and stream-local plans."""

from functools import cache
from threading import Lock

import torch

from phyai_kernel.cuda.sm110 import configurations
from phyai_kernel.cuda.sm110.common import (
    GraphWeights,
    NativePlan,
    aligned_contiguous,
    load_native_module,
    valid_parameter,
    weight_key,
)


class _ExpertPlan:
    def __init__(self, compiled):
        self.compiled = compiled

    def run(self, flat, weight, output, stream):
        m, k = flat.shape
        n = output.shape[1]
        self.compiled(
            weight.as_strided((n, k, 1), (1, n, n * k)),
            flat.as_strided((m, k, 1), (k, 1, m * k)),
            output.as_strided((n, m, 1), (1, n, n * m)),
        )


@cache
def _expert_plan(target, device_index):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor, make_fake_stream

    from phyai_kernel.cuda.sm110.expert_gemm import GemmBlackwellFP16

    config = next(row for row in configurations() if row["target"] == target)
    m, n, k = (config[key] for key in ("m", "n", "k"))
    spec = config["dsl"]
    kernel = GemmBlackwellFP16(
        target=target,
        acc_dtype=cutlass.Float32,
        mma_tiler_mn=tuple(spec["tile"]),
        cluster_shape_mn=tuple(spec["cluster"]),
        use_2cta=spec["use_2cta"],
        mma_inst_tile_k=spec["k_mult"],
        ab_stages=spec["stages"],
    )
    tensors = [
        make_fake_tensor(cutlass.BFloat16, shape, stride=stride, assumed_align=16)
        for shape, stride in (
            ((n, k, 1), (1, n, n * k)),
            ((m, k, 1), (k, 1, m * k)),
            ((n, m, 1), (1, n, n * m)),
        )
    ]
    return _ExpertPlan(
        cute.compile(
            kernel,
            *tensors,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --gpu-arch=sm_110a",
        )
    )


def _prepare_plan(config, flat, state, output, stream):
    if torch.cuda.get_device_capability(flat.device) != (11, 0):
        raise RuntimeError("Thor GEMM requires SM110")
    if config["dsl"]:
        return _expert_plan(config["target"], flat.device.index)
    flags = [f"-D{key}={value}" for key, value in config["defines"].items()]
    flags += ["-arch=sm_110a", "-lineinfo", "-DNDEBUG"]
    module = load_native_module(
        "sm110_gemm",
        config["target"],
        config["m"],
        flat.device.index,
        config["source"],
        tuple(flags),
    )
    return NativePlan(
        module,
        config["n"],
        flat,
        state.weight,
        state.bias,
        output,
        stream,
        config["swizzle"] or 0,
        config["raster"],
    )


_creation_lock = Lock()


def _weights(layer, weight, bias, packed):
    layout = (packed, bias is not None)
    states = getattr(layer, "_sm110_gemm_states", None)
    state = None if states is None else states.get(layout)
    if state is not None:
        return state
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up Thor GEMM weights before CUDA graph capture")
    with _creation_lock:
        states = getattr(layer, "_sm110_gemm_states", None)
        if states is None:
            states = layer._sm110_gemm_states = {}
        if layout not in states:
            states[layout] = GraphWeights(weight, bias, torch.t if packed else None)
            layer.refresh_gemm_weights = refresh_packed_weights
        return states[layout]


def refresh_packed_weights(layer):
    """Publish a completed load to every graph that uses this linear layer."""
    with _creation_lock:
        states = tuple(getattr(layer, "_sm110_gemm_states", {}).items())
    for (_, uses_bias), state in states:
        bias = getattr(layer, "bias", state.source_storage[1]) if uses_bias else None
        with state.lock, torch.cuda.device(state.weight.device):
            state.refresh(layer.weight, bias)


class Gemm:
    def __init__(self, config):
        self.config = config

    def __call__(self, layer, x, bias):
        config = self.config
        m, n, k = (config[name] for name in ("m", "n", "k"))
        weight = layer.weight
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim < 1
            or x.shape[-1] != k
            or x.numel() != m * k
            or not valid_parameter(weight, (n, k), x.device)
            or (bias is not None) != config["bias"]
            or (
                bias is not None
                and (
                    bias.shape != (n,)
                    or bias.device != x.device
                    or bias.dtype != x.dtype
                )
            )
        ):
            raise ValueError("Unsupported input, weight layout or bias for Thor GEMM")
        with torch.cuda.device(x.device):
            flat = aligned_contiguous(x.reshape(m, k))
            state = _weights(layer, weight, bias, config["packed"])
            stream = torch.cuda.current_stream(x.device).cuda_stream
            key = (config["target"], m, stream)
            with state.lock:
                if state.source_keys != (weight_key(weight), weight_key(bias)):
                    state.refresh(weight, bias)
                output = torch.empty((m, n), dtype=x.dtype, device=x.device)
                plan = state.plans.get(key)
                if plan is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Warm up Thor GEMM on its capture stream")
                    plan = _prepare_plan(config, flat, state, output, stream)
                    state.plans[key] = plan
                plan.run(flat, state.weight, output, stream)
        return output.reshape(*x.shape[:-1], n)
