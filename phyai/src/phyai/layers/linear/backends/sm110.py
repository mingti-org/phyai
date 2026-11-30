"""Select a Pi0.5 Thor GEMM using the current tensors and execution stream."""

import torch

from phyai.kernel.call import select
from phyai.kernel.execution import current_execution
from phyai.kernel.library import library_available
from phyai.kernel.ops.gemm import sm110_configurations
from phyai.kernel.sm110 import supports_sm110_stream
from phyai_kernel.cuda.sm110.common import valid_parameter


def select_gemm(
    layer, x: torch.Tensor, bias: torch.Tensor | None, m: int, n: int, k: int
):
    weight = layer.weight
    output_dtype = getattr(layer, "out_dtype", layer.params_dtype)
    signature = layer.spec.physical_signature
    geometry = (m, n, k, bias is not None)
    config = sm110_configurations().get(geometry)
    compatible = (
        config is not None
        and current_execution() == "inference"
        and x.is_cuda
        and x.dtype == output_dtype == torch.bfloat16
        and signature.format == "bf16"
        and signature.layout is None
        and x.shape[-1] == k
        and x.numel() == m * k
        and x.data_ptr() % 16 == 0
        and valid_parameter(weight, (n, k), x.device)
        and (bias is None or valid_parameter(bias, (n,), x.device))
        and not (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        )
        and (not config["dsl"] or library_available("cutlass"))
        and supports_sm110_stream(x.device)
    )
    # A frozen call site cannot distinguish a later rollout or green stream.
    return select(
        "gemm",
        role=layer.kernel_role,
        device=x.device,
        dtype={
            "input": x.dtype,
            "output": output_dtype,
            "weight": weight.dtype,
            "bias": None if bias is None else bias.dtype,
        },
        quant=signature,
        shape={"M": m, "N": n, "K": k},
        attrs={
            "bias": bias is not None,
            "sm110_geometry": geometry if compatible else None,
        },
    )


def prepare(facts, params):
    from phyai.kernel.policy import PolicyError
    from phyai_kernel.cuda.sm110.gemm import Gemm

    if params:
        raise PolicyError("SM110 GEMM has no configurable parameters")
    m, n, k = (facts.lookup(f"shape.{name}") for name in ("M", "N", "K"))
    geometry = (m, n, k, facts.lookup("attrs.bias"))
    if facts.lookup("attrs.sm110_geometry") != geometry:
        raise ValueError("SM110 geometry must match this GEMM's M, N, K and bias")
    return Gemm(sm110_configurations()[geometry])
