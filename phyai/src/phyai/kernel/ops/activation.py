"""Define directly selectable gated and plain activation kernels."""

from __future__ import annotations

import math

from phyai.kernel.facts import lib, attrs, dtype, device, shape
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of

ACTIVATION = OpSpec(
    name="activation",
    dims=("tokens", "hidden"),
    dtypes=("input",),
    attributes=("activation", "gated"),
    signature="(x) -> Tensor",
    doc=(
        "Elementwise activation, optionally consuming a gate half. Exact and "
        "tanh-approximated GELU are separate kernel IDs."
    ),
)

# FlashInfer supports only gated forms with half-precision inputs.
FLASHINFER_GATED = all_of(
    lib.has("flashinfer"),
    device.vendor == "nvidia",
    attrs.gated,
    dtype.input.in_({"bf16", "fp16"}),
)


def _flashinfer(function_name: str):
    """Prepare one named FlashInfer activation function."""

    def prepare(facts, params):
        from flashinfer import activation as module

        return getattr(module, function_name)

    return prepare


def _aiter(function_name: str):
    """Prepare one named aiter gated activation."""

    def prepare(facts, params):
        from phyai_kernel.aiter import activation as module

        return getattr(module, function_name)

    return prepare


def _triton_gated(activation: str):
    def prepare(facts, params):
        from functools import partial

        from phyai_kernel.triton.gated_activation import gated_activation

        return partial(gated_activation, activation=activation)

    return prepare


def _iluvatar(function_name: str):
    """Prepare one named Iluvatar gated activation."""

    def prepare(facts, params):
        from phyai_kernel.iluvatar import activation as module

        return getattr(module, function_name)

    return prepare


def _torch(name: str, *, gated: bool):
    """Prepare one exact Torch activation topology."""

    def prepare(facts, params):
        import torch

        activations = {
            "situ": lambda value: 4.0 * torch.tanh(value / 4.0) * torch.sigmoid(value),
            "silu": torch.nn.functional.silu,
            "gelu": lambda value: torch.nn.functional.gelu(value, approximate="none"),
            "gelu_tanh": lambda value: torch.nn.functional.gelu(
                value, approximate="tanh"
            ),
            "t5_gelu": lambda value: (
                0.5
                * value
                * (
                    1.0
                    + torch.tanh(
                        math.sqrt(2.0 / math.pi) * (value + 0.044715 * value.pow(3.0))
                    )
                )
            ),
        }
        activate = activations[name]

        def execute(value):
            if not gated:
                return activate(value)
            lhs, rhs = value.chunk(2, dim=-1)
            if name == "situ":
                rhs = 25.0 * torch.tanh(rhs / 25.0)
            return activate(lhs) * rhs

        return execute

    return prepare


def _t5_gelu(facts, params):
    from phyai_kernel import t5_gelu

    return t5_gelu


def _triton_situ(facts, params):
    from phyai_kernel import situ_and_mul

    return situ_and_mul


FLASHINFER_KERNELS = (
    ("silu", "silu_and_mul"),
    ("gelu", "gelu_and_mul"),
    ("gelu_tanh", "gelu_tanh_and_mul"),
)

TORCH_KERNELS = (
    ("situ", True, "situ_and_mul"),
    ("silu", False, "silu"),
    ("gelu", False, "gelu"),
    ("gelu_tanh", False, "gelu_tanh"),
    ("t5_gelu", False, "t5_gelu"),
    ("silu", True, "silu_and_mul"),
    ("gelu", True, "gelu_and_mul"),
    ("gelu_tanh", True, "gelu_tanh_and_mul"),
)


def register(catalog: Catalog) -> None:
    catalog.register_op(ACTIVATION)
    catalog.register_many(
        tuple(
            Impl(
                kernel_id=f"{package}.activation.{function_name}",
                op="activation",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(eligible, attrs.activation == activation),
                prepare=prepare,
                metadata={
                    "package": package,
                    "activation": activation,
                    "gated": True,
                },
            )
            for activation, function_name in FLASHINFER_KERNELS
            for package, eligible, prepare in (
                ("flashinfer", FLASHINFER_GATED, _flashinfer(function_name)),
                (
                    "phyai_kernel",
                    all_of(
                        device.vendor == "metax",
                        lib.has("phyai_kernel"),
                        attrs.gated,
                        dtype.input.in_({"bf16", "fp16"}),
                        shape.hidden > 0,
                        shape.hidden % 2 == 0,
                    ),
                    _triton_gated(activation),
                ),
            )
        )
        + tuple(
            Impl(
                kernel_id=f"aiter.activation.{function_name}",
                op="activation",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    device.vendor == "amd",
                    lib.has("phyai_kernel"),
                    lib.has("aiter"),
                    attrs.gated,
                    dtype.input.in_({"bf16", "fp16"}),
                    attrs.activation == activation,
                ),
                prepare=_aiter(function_name),
                metadata={"package": "aiter", "activation": activation, "gated": True},
            )
            for activation, function_name in FLASHINFER_KERNELS
        )
        + tuple(
            Impl(
                kernel_id=f"iluvatar.activation.{function_name}",
                op="activation",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    device.vendor == "iluvatar",
                    lib.has("phyai_kernel"),
                    attrs.gated,
                    dtype.input.in_({"bf16", "fp16"}),
                    attrs.activation == activation,
                ),
                prepare=_iluvatar(function_name),
                metadata={
                    "package": "iluvatar",
                    "activation": activation,
                    "gated": True,
                },
            )
            for activation, function_name in FLASHINFER_KERNELS
        )
        + (
            Impl(
                kernel_id="iluvatar.activation.t5_gelu",
                op="activation",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    device.vendor == "iluvatar",
                    lib.has("phyai_kernel"),
                    dtype.input.in_({"bf16", "fp16"}),
                    attrs.activation == "t5_gelu",
                    attrs.gated == False,
                ),
                prepare=_iluvatar("t5_gelu"),
                metadata={
                    "package": "iluvatar",
                    "activation": "t5_gelu",
                    "gated": False,
                },
            ),
            Impl(
                kernel_id="phyai_kernel.activation.t5_gelu",
                op="activation",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    lib.has("phyai_kernel"),
                    lib.has("flashinfer"),
                    device.vendor == "nvidia",
                    dtype.input.in_({"bf16", "fp16"}),
                    attrs.activation == "t5_gelu",
                    attrs.gated == False,
                ),
                prepare=_t5_gelu,
                metadata={
                    "package": "phyai_kernel",
                    "activation": "t5_gelu",
                    "gated": False,
                },
            ),
            Impl(
                kernel_id="phyai_kernel.activation.situ_and_mul",
                op="activation",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    lib.has("phyai_kernel"),
                    device.vendor.in_({"nvidia", "iluvatar"}),
                    dtype.input.in_({"bf16", "fp16", "fp32"}),
                    attrs.activation == "situ",
                    attrs.gated,
                ),
                prepare=_triton_situ,
                metadata={
                    "package": "phyai-kernel",
                    "activation": "situ",
                    "gated": True,
                },
            ),
        )
        + tuple(
            Impl(
                kernel_id=f"torch.activation.{kernel_name}",
                op="activation",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    attrs.activation == activation,
                    attrs.gated == gated,
                ),
                prepare=_torch(activation, gated=gated),
                metadata={
                    "package": "torch",
                    "activation": activation,
                    "gated": gated,
                },
            )
            for activation, gated, kernel_name in TORCH_KERNELS
        )
    )


__all__ = ["ACTIVATION", "register"]
