"""Define GEMM implementations by backend and storage format."""

from __future__ import annotations

from functools import cache

from phyai.kernel.facts import lib, attrs, dtype, model, quant, shape, device
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of, any_of, implies, none_of
from phyai.kernel.sm110 import SM110_GEMM


def _bench_args(facts, device):
    """Synthesize a dense GEMM call for autotune; quantized layouts decline.

    A quantized layer carries scale tensors in backend-specific layouts, so a
    faked layer would measure the wrong thing. Those calls raise, and the
    catalog's priority order stands.
    """

    import torch
    from types import SimpleNamespace

    from phyai.kernel.call import torch_dtype
    from phyai.kernel.facts import MISSING

    if facts.lookup("quant.format") not in {"bf16", "fp16"}:
        raise NotImplementedError("only dense GEMM calls are synthesized")
    m, n, k = (facts.lookup(f"shape.{name}") for name in ("M", "N", "K"))
    if MISSING in (m, n, k):
        raise NotImplementedError("benchmark needs the M, N and K dimensions")
    dt = torch_dtype(str(facts.lookup("dtype.input")))
    x = torch.randn(int(m), int(k), device=device, dtype=dt)
    weight = torch.randn(int(n), int(k), device=device, dtype=dt)
    bias = (
        torch.randn(int(n), dtype=dt, device=device)
        if facts.lookup("attrs.bias") is True
        else None
    )
    return (SimpleNamespace(weight=weight), x, bias)


GEMM = OpSpec(
    name="gemm",
    dims=("M", "N", "K"),
    dtypes=("input", "output"),
    optional_dtypes=("weight", "bias"),
    attributes=(),
    optional_attributes=("bias", "sm110_geometry"),
    signature="(layer, x, bias) -> Tensor",
    bench_args=_bench_args,
    doc="Linear projection, possibly with quantized weights.",
)


NVIDIA_FLASHINFER = lib.has("flashinfer") & (device.vendor == "nvidia")


# Shared capability for torch FP8 scaled matrix multiplication.
TORCH_SCALED_MM = all_of(
    quant.format == "fp8_e4m3",
    quant.layout.is_none(),
    device.vendor == "nvidia",
    device.arch.at_least("sm89"),
    shape.K % 16 == 0,
    shape.N % 16 == 0,
)

# Torch block-scaled FP8 uses the reference dequantize-and-matmul path.
TORCH_FP8_BLOCK = all_of(
    quant.format == "fp8_e4m3",
    quant.layout.is_none(),
    quant.granularity == "block",
    device.vendor == "nvidia",
    device.arch.at_least("sm89"),
)


def _flashinfer_bf16(facts, params):
    from functools import partial

    from phyai.kernel.call import torch_dtype
    from phyai.layers.linear.backends.flashinfer import gemm_bf16

    return partial(
        gemm_bf16,
        out_dtype=torch_dtype(str(facts.lookup("dtype.output"))),
        **params,
    )


def _flashinfer_fp8_block(facts, params):
    from phyai.layers.linear.backends.flashinfer import gemm_block_fp8

    return gemm_block_fp8


def _flashinfer_nvfp4(facts, params):
    from phyai.layers.linear.backends.flashinfer import gemm_nvfp4

    return gemm_nvfp4


def _aiter_bf16(facts, params):
    from phyai_kernel.aiter.gemm import ensure_tuned_config, mm

    ensure_tuned_config()

    def gemm(layer, x, bias):
        return mm(x, layer.weight, bias)

    return gemm


def _metax_bf16(facts, params):
    from phyai_kernel.triton.metax_gemm import bf16_linear

    def gemm(layer, x, bias):
        return bf16_linear(x, layer.weight, bias)

    return gemm


def _iluvatar_kpad(facts, params):
    from phyai_kernel.iluvatar.gemm import linear_kpad32

    return linear_kpad32


def _torch_fp8_per_tensor(facts, params):
    from phyai.layers.linear.backends.torch import gemm_fp8_per_tensor

    return gemm_fp8_per_tensor


def _torch_fp8_per_channel(facts, params):
    from phyai.layers.linear.backends.torch import gemm_fp8_per_channel

    return gemm_fp8_per_channel


def _torch_fp8_block(facts, params):
    from phyai.layers.linear.backends.torch import gemm_fp8_block

    return gemm_fp8_block


def _torch_nvfp4_reference(facts, params):
    from phyai.layers.linear.backends.torch import gemm_nvfp4_reference

    return gemm_nvfp4_reference


def _torch_dense(facts, params):
    """Prepare the unquantized torch linear implementation."""

    import torch
    import torch.nn.functional as F

    from phyai.kernel.call import torch_dtype

    out_dtype = torch_dtype(str(facts.lookup("dtype.output")))

    def dense(layer, x, bias):
        if x.dtype == out_dtype:
            return F.linear(x, layer.weight, bias)
        with torch.amp.autocast(x.device.type, enabled=False):
            if x.is_cuda:
                output = torch.mm(
                    x.reshape(-1, x.shape[-1]),
                    layer.weight.t(),
                    out_dtype=out_dtype,
                ).reshape(*x.shape[:-1], layer.weight.shape[0])
            else:
                # torch.mm's independent output dtype is CUDA-only.
                output = F.linear(x.to(out_dtype), layer.weight.to(out_dtype))
            return output if bias is None else output + bias

    return dense


def _humming(facts, params):
    from phyai.layers.linear.backends.humming import prepare

    return prepare(facts, params)


@cache
def sm110_configurations() -> dict[tuple[int, int, int, bool], dict]:
    from phyai_kernel.cuda.sm110 import configurations

    return {
        (row["m"], row["n"], row["k"], row["bias"]): row for row in configurations()
    }


def _sm110(facts, params):
    from phyai.layers.linear.backends.sm110 import prepare

    return prepare(facts, params)


def _register_humming(catalog: Catalog) -> None:
    floating_io = any_of(
        all_of(dtype.input == "fp16", device.arch.at_least("sm75")),
        all_of(dtype.input == "bf16", device.arch.at_least("sm80")),
    )
    common = all_of(
        lib.has("humming"),
        device.vendor == "nvidia",
        quant.layout == "humming",
        dtype.input == dtype.output,
        floating_io,
        shape.N % 64 == 0,
        shape.K % 32 == 0,
    )
    a16 = quant.field("activation") == "a16"
    a8 = any_of(
        quant.field("activation") == "int8",
        all_of(
            quant.field("activation").in_({"fp8_e4m3", "fp8_e5m2"}),
            device.arch.at_least("sm89"),
        ),
    )
    rows = (
        ("w4a16", quant.format == "int4", a16),
        ("w8a16", quant.format == "int8", a16),
        ("fp8_a16", quant.format.in_({"fp8_e4m3", "fp8_e5m2"}), a16),
        ("mxfp4_a16", quant.format == "mxfp4", a16),
        ("nvfp4_a16", quant.format == "nvfp4", a16),
        (
            "fp8_a8",
            any_of(
                all_of(
                    quant.format == "fp8_e4m3",
                    quant.field("activation") == "fp8_e4m3",
                ),
                all_of(
                    quant.format == "fp8_e5m2",
                    quant.field("activation") == "fp8_e5m2",
                    dtype.output == "bf16",
                ),
            ),
            all_of(a8, shape.K % 64 == 0),
        ),
        (
            "int8_a8",
            quant.format == "int8",
            all_of(quant.field("activation") == "int8", shape.K % 64 == 0),
        ),
        (
            "int4_a8",
            quant.format == "int4",
            all_of(
                a8,
                quant.field("activation").in_({"int8", "fp8_e4m3"}),
                shape.K % 64 == 0,
            ),
        ),
    )
    for name, weight, activation in rows:
        catalog.register(
            Impl(
                kernel_id=f"humming.gemm.{name}",
                op="gemm",
                priority=Priority.SPECIALIZED,
                when=all_of(common, weight, activation),
                prepare=_humming,
                metadata={"package": "humming-kernels"},
            )
        )


def register(catalog: Catalog) -> None:
    catalog.register_op(GEMM)

    rows = (
        # FlashInfer.
        Impl(
            kernel_id="flashinfer.gemm.bf16",
            op="gemm",
            priority=Priority.OPTIMIZED + 2,
            when=all_of(
                NVIDIA_FLASHINFER,
                quant.format == "bf16",
                device.arch.at_least("sm80"),
                dtype.input == "bf16",
                dtype.weight == "bf16",
                dtype.output.in_({"bf16", "fp32"}),
            ),
            prepare=_flashinfer_bf16,
            metadata={"package": "flashinfer", "note": "mm_bf16"},
        ),
        Impl(
            kernel_id=SM110_GEMM,
            op="gemm",
            priority=Priority.GENERAL,
            when=all_of(
                NVIDIA_FLASHINFER,
                lib.has("phyai_kernel"),
                model.family == "pi05",
                device.arch == "sm110",
                quant.format == "bf16",
                quant.layout.is_none(),
                dtype.input == "bf16",
                dtype.weight.is_set(),
                dtype.weight == "bf16",
                dtype.output == "bf16",
                attrs.sm110_geometry.is_set(),
                attrs.sm110_geometry.in_(sm110_configurations()),
                attrs.bias.is_set(),
                implies(attrs.bias, all_of(dtype.bias.is_set(), dtype.bias == "bf16")),
            ),
            prepare=_sm110,
            metadata={"package": "phyai-kernel", "note": "Pi0.5 Thor BF16 GEMM"},
        ),
        Impl(
            kernel_id="flashinfer.gemm.fp8_block",
            op="gemm",
            priority=Priority.SPECIALIZED,
            when=all_of(
                NVIDIA_FLASHINFER,
                quant.format == "fp8_e4m3",
                quant.layout.is_none(),
                quant.granularity == "block",
                device.arch.at_least("sm100"),
            ),
            prepare=_flashinfer_fp8_block,
            metadata={"package": "flashinfer", "note": "gemm_fp8_nt_groupwise"},
        ),
        Impl(
            kernel_id="flashinfer.gemm.nvfp4_128x4",
            op="gemm",
            priority=Priority.SPECIALIZED,
            when=all_of(
                NVIDIA_FLASHINFER,
                quant.format == "nvfp4",
                quant.layout == "128x4",
                quant.block_k == 16,
                device.arch.at_least("sm100"),
                shape.K % 16 == 0,
            ),
            prepare=_flashinfer_nvfp4,
            metadata={"package": "flashinfer"},
        ),
        # aiter.
        Impl(
            kernel_id="aiter.gemm.bf16",
            op="gemm",
            priority=Priority.OPTIMIZED,
            when=all_of(
                device.vendor == "amd",
                lib.has("phyai_kernel"),
                lib.has("aiter"),
                quant.format == "bf16",
                dtype.input == "bf16",
                dtype.weight == "bf16",
                dtype.output == "bf16",
            ),
            prepare=_aiter_bf16,
            metadata={"package": "aiter", "note": "tgemm with tuned shapes"},
        ),
        Impl(
            kernel_id="phyai_kernel.gemm.metax_bf16",
            op="gemm",
            priority=Priority.OPTIMIZED,
            when=all_of(
                device.vendor == "metax",
                lib.has("phyai_kernel"),
                lib.has("triton"),
                quant.format == "bf16",
                dtype.input == "bf16",
                dtype.weight == "bf16",
                dtype.output == "bf16",
            ),
            prepare=_metax_bf16,
            metadata={
                "package": "phyai-kernel",
                "note": "C550 short projections with mcPyTorch fallback",
            },
        ),
        Impl(
            kernel_id="iluvatar.gemm.kpad",
            op="gemm",
            priority=Priority.OPTIMIZED,
            when=all_of(
                device.vendor == "iluvatar",
                lib.has("phyai_kernel"),
                quant.format.in_({"bf16", "fp16"}),
                quant.layout.is_none(),
                dtype.input == dtype.weight,
                dtype.output == dtype.input,
                shape.K >= 256,
                none_of(shape.K % 32 == 0),
            ),
            prepare=_iluvatar_kpad,
            metadata={
                "package": "phyai-kernel",
                "note": "pad K to multiple of 32 for fast non-split-K ixblas TCU tiles",
            },
        ),
        # Torch.
        Impl(
            kernel_id="torch.gemm.bf16",
            op="gemm",
            priority=Priority.REFERENCE,
            reference=True,
            when=all_of(
                quant.format.in_({"bf16", "fp16"}),
                dtype.input == dtype.weight,
                any_of(
                    dtype.output == dtype.input,
                    all_of(
                        dtype.input.in_({"bf16", "fp16"}),
                        dtype.output == "fp32",
                    ),
                ),
            ),
            prepare=_torch_dense,
            metadata={"package": "torch", "note": "F.linear"},
        ),
        Impl(
            kernel_id="torch.gemm.fp8_per_tensor",
            op="gemm",
            priority=Priority.GENERAL,
            when=all_of(TORCH_SCALED_MM, quant.granularity == "per_tensor"),
            prepare=_torch_fp8_per_tensor,
            metadata={"package": "torch", "note": "torch._scaled_mm"},
        ),
        Impl(
            kernel_id="torch.gemm.fp8_per_channel",
            op="gemm",
            priority=Priority.GENERAL,
            when=all_of(TORCH_SCALED_MM, quant.granularity == "per_channel"),
            prepare=_torch_fp8_per_channel,
            metadata={"package": "torch", "note": "torch._scaled_mm"},
        ),
        Impl(
            kernel_id="torch.gemm.fp8_block",
            op="gemm",
            priority=Priority.REFERENCE,
            reference=True,
            when=TORCH_FP8_BLOCK,
            prepare=_torch_fp8_block,
            metadata={"package": "torch", "note": "dequantize reference"},
        ),
        Impl(
            kernel_id="torch.gemm.nvfp4_linear",
            op="gemm",
            priority=Priority.REFERENCE,
            reference=True,
            when=all_of(
                quant.format == "nvfp4",
                quant.layout == "linear",
                quant.block_k == 16,
            ),
            prepare=_torch_nvfp4_reference,
            metadata={"package": "torch", "note": "unpack + dequantize reference"},
        ),
    )
    catalog.register_many(rows)
    _register_humming(catalog)


__all__ = ["GEMM", "register"]
