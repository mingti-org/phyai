"""Pi0.5 BF16 input projection and GELU for Thor."""

from functools import cache
import json
from pathlib import Path
from threading import Lock

import torch

from phyai_kernel.cuda.sm110.common import (
    GraphWeights,
    NativePlan,
    aligned_contiguous,
    load_native_module,
    source_digest,
    valid_parameter,
    weight_key,
)
from phyai_kernel.jit_utils.compile import load_cuda_jit


@cache
def projection_config(name: str, rows: int) -> dict:
    configs = json.loads(Path(__file__).with_name("fusion_configs.json").read_text())
    config = configs[name]
    bucket = config["buckets"].get(str(rows))
    if bucket is None:
        raise ValueError(f"No Thor {name} MLP kernel for {rows} rows")
    return {**config, "defines": {**config["defines"], **bucket}}


@cache
def load_projection(name: str, rows: int, device_index: int):
    config = projection_config(name, rows)
    source = config["source"]
    flags = [f"-D{key}={value}" for key, value in config["defines"].items()]
    flags += ["-arch=sm_110a", "-DNDEBUG"]
    return load_native_module(
        "sm110_projection", name, rows, device_index, source, tuple(flags)
    )


@cache
def gated_table(device_index: int):
    source = "gated_table.cu"
    flags = ["-arch=sm_110a", "--use_fast_math"]
    with torch.cuda.device(device_index):
        module = load_cuda_jit(
            "sm110_gelu_table",
            source_digest(source, flags),
            cuda_files=["sm110/" + source],
            cuda_wrappers=[("create_table", "phyai_sm110_fusion::CreateTable")],
            extra_cuda_cxx_flags=flags,
        )
        table = torch.empty(
            65536, dtype=torch.float32, device=torch.device("cuda", device_index)
        )
        stream = torch.cuda.current_stream(device_index)
        module.create_table(table.data_ptr(), device_index, stream.cuda_stream)
        stream.synchronize()
        return table


class _ProjectionState(GraphWeights):
    def __init__(self, weight, bias, gated):
        super().__init__(weight, bias, self.interleaved if gated else None)

    @staticmethod
    def interleaved(weight):
        rows, hidden = weight.shape
        return weight.reshape(2, rows // 2, hidden).transpose(0, 1)


def refresh_packed_mlp_weights(mlp):
    """Refresh graph-owned buffers after projection parameters have been loaded."""
    state = getattr(mlp, "_sm110_projection_state", None)
    if state is None:
        return
    projection = mlp.gate_up_proj if mlp.gated else mlp.fc1
    with state.lock, torch.cuda.device(projection.weight.device):
        state.refresh(projection.weight, projection.bias)


_creation_lock = Lock()


class DenseMLPFusion:
    def __init__(self, facts):
        self.rows = int(facts.lookup("shape.tokens"))
        self.name = "prefix" if facts.lookup("attrs.gated") else "vision"
        self.config = projection_config(self.name, self.rows)

    def __call__(self, mlp, x):
        config = self.config
        projection = mlp.gate_up_proj if mlp.gated else mlp.fc1
        weight, bias = projection.weight, projection.bias
        hidden = config["hidden"]
        intermediate = config["intermediate"]
        width = 2 * intermediate if mlp.gated else intermediate
        if (
            x.device.type != "cuda"
            or x.dtype != torch.bfloat16
            or x.shape[-1] != hidden
            or x.numel() != self.rows * hidden
            or not valid_parameter(weight, (width, hidden), x.device)
            or mlp.gated != (self.name == "prefix")
            or (bias is None) != mlp.gated
            or (
                bias is not None
                and not valid_parameter(bias, (intermediate,), x.device)
            )
        ):
            raise ValueError(
                f"Unsupported input or projection layout for Thor {self.name} MLP"
            )
        with torch.cuda.device(x.device):
            flat = aligned_contiguous(x.reshape(self.rows, hidden))
            state = getattr(mlp, "_sm110_projection_state", None)
            if state is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up the Thor MLP before CUDA graph capture")
                with _creation_lock:
                    state = getattr(mlp, "_sm110_projection_state", None)
                    if state is None:
                        state = _ProjectionState(weight, bias, mlp.gated)
                        mlp._sm110_projection_state = state
            stream = torch.cuda.current_stream(x.device).cuda_stream
            with state.lock:
                if state.source_keys != (weight_key(weight), weight_key(bias)):
                    state.refresh(weight, bias)
                output = torch.empty(
                    (self.rows, intermediate), dtype=x.dtype, device=x.device
                )
                key = (self.rows, stream)
                plan = state.plans.get(key)
                if plan is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Warm up the Thor MLP geometry on its capture stream"
                        )
                    module = load_projection(self.name, self.rows, x.device.index)
                    auxiliary = gated_table(x.device.index) if mlp.gated else state.bias
                    plan = NativePlan(
                        module,
                        width,
                        flat,
                        state.weight,
                        auxiliary,
                        output,
                        stream,
                        config["swizzle"],
                        0,
                    )
                    state.plans[key] = plan
                plan.run(flat, state.weight, output, stream)
        down = mlp.down_proj if mlp.gated else mlp.fc2
        return down(output.reshape(*x.shape[:-1], intermediate))[0]
