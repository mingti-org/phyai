"""Define RMSNorm, LayerNorm, AdaRMSNorm, and fused normalization operations."""

from __future__ import annotations

from phyai.kernel.facts import lib, attrs, dtype, shape, device
from phyai.kernel.opspec import (
    Impl,
    OpSpec,
    Priority,
    fixed,
    any_float,
    matches_activation,
)
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of, any_of, implies

NVIDIA = device.vendor == "nvidia"
NVIDIA_FLASHINFER = lib.has("flashinfer") & NVIDIA
AMD_AITER = all_of(
    device.vendor == "amd",
    lib.has("phyai_kernel"),
    lib.has("aiter"),
)
ILUVATAR = all_of(device.vendor == "iluvatar", lib.has("phyai_kernel"))
AMD_TRITON = lib.has("phyai_kernel") & (device.vendor == "amd")
# CoreX ships Triton and exposes the GPU as a CUDA device. The same kernels
# are eligible there; FlashInfer and the SM110 CUDA kernels stay NVIDIA-only.
TRITON_DEVICE = device.vendor.in_({"nvidia", "iluvatar"})

#: The dtypes the Triton norm entry points accept.
TRITON_FLOATS = frozenset({"bf16", "fp16", "fp32"})


def _bench_tensor(facts, device, role: str, *shape_dims: int):
    """Synthesize one benchmark tensor from a call's dtype facts."""

    import torch

    from phyai.kernel.call import torch_dtype
    from phyai.kernel.facts import MISSING

    name = facts.lookup(f"dtype.{role}")
    if name in (MISSING, None):
        raise NotImplementedError(f"benchmark needs dtype.{role}")
    return torch.randn(*shape_dims, device=device, dtype=torch_dtype(str(name)))


def _bench_dims(facts) -> tuple[int, int]:
    from phyai.kernel.facts import MISSING

    tokens, hidden = facts.lookup("shape.tokens"), facts.lookup("shape.hidden")
    if MISSING in (tokens, hidden):
        raise NotImplementedError("benchmark needs the tokens and hidden dimensions")
    return int(tokens), int(hidden)


def _bench_rmsnorm(facts, device):
    if facts.lookup("attrs.rank") == 3:
        # A dense 2-D sample cannot represent the 3-D row gaps. Keep the
        # policy order until this benchmark can synthesize the actual layout.
        raise NotImplementedError("3-D RMSNorm layout is not synthesized")
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    return (x, weight, 1e-6)


def _bench_rmsnorm_add(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    residual = _bench_tensor(facts, device, "residual", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    # The fused kernels mutate x and residual in place; values drifting
    # between timing iterations does not change the measured work.
    return (x, residual, weight, 1e-6)


def _bench_layernorm(facts, device):
    from phyai.kernel.facts import MISSING

    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    bias = None
    if facts.lookup("attrs.bias") not in (MISSING, None, False):
        bias = _bench_tensor(facts, device, "bias", hidden)
    return (x, weight, bias, 1e-6)


def _bench_rmsnorm_silu_mul(facts, device):
    tokens, hidden = _bench_dims(facts)
    x = _bench_tensor(facts, device, "input", tokens, hidden)
    gate = _bench_tensor(facts, device, "input", tokens, hidden)
    weight = _bench_tensor(facts, device, "weight", hidden)
    return (x, gate, weight, 1e-6)


RMSNORM = OpSpec(
    name="rmsnorm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=("variant",),
    optional_attributes=("rank",),
    params=("weight",),
    signature="(x, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm,
)

RMSNORM_ADD = OpSpec(
    name="rmsnorm_add",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight", "residual"),
    attributes=("variant",),
    params=("weight",),
    signature="(x, residual, weight, eps) -> (Tensor, Tensor)",
    bench_args=_bench_rmsnorm_add,
    doc="Fused residual add followed by RMSNorm, in place.",
)

RMSNORM_CAST_AFFINE = OpSpec(
    name="rmsnorm_cast_affine",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=("rank",),
    params=("weight",),
    signature="(x, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm,
    doc="RMSNorm with an activation-dtype cast before affine multiplication.",
)

LAYERNORM = OpSpec(
    name="layernorm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    optional_dtypes=("bias",),
    attributes=("bias",),
    params=("weight", "bias"),
    signature="(x, weight, bias, eps) -> Tensor",
    bench_args=_bench_layernorm,
)

LAYERNORM_GATED_RESIDUAL = OpSpec(
    name="layernorm_gated_residual",
    dims=("tokens", "hidden"),
    dtypes=("input", "branch", "gate", "weight"),
    optional_dtypes=("bias",),
    attributes=("bias",),
    params=("weight", "bias"),
    signature="(x, branch, gate, weight, bias, eps) -> (Tensor, Tensor)",
    doc="Gated residual update with separately rounded operations, then affine LayerNorm.",
)

CHANNEL_L2_NORM = OpSpec(
    name="channel_l2_norm",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight", "compute"),
    optional_dtypes=("bias",),
    attributes=("channel_first", "bias", "fused_compatible", "restore_input_dtype"),
    params=("weight", "bias"),
    signature="(x, weight, bias, eps, *, channel_first, compute_dtype) -> Tensor",
    doc="Channel L2 normalization with separately rounded scale and affine operations.",
)

ADARMSNORM = OpSpec(
    name="adarmsnorm",
    dims=("tokens", "hidden", "cond_dim"),
    dtypes=("input", "modulation"),
    attributes=(),
    signature="(x, modulation, eps) -> (Tensor, Tensor)",
    doc="RMSNorm modulated by an external (scale, shift, gate) triple.",
)

ADARMSNORM_GATED_RESIDUAL = OpSpec(
    name="adarmsnorm_gated_residual",
    dims=("tokens", "hidden", "cond_dim"),
    dtypes=("input", "branch", "gate", "modulation"),
    attributes=(),
    signature="(residual, branch, gate, modulation, eps) -> (Tensor, Tensor, Tensor)",
    doc="Gated residual update (residual + branch * gate) fused with AdaRMSNorm.",
)

RMSNORM_SILU_MUL = OpSpec(
    name="rmsnorm_silu_mul",
    dims=("tokens", "hidden"),
    dtypes=("input", "weight"),
    attributes=(),
    signature="(x, gate, weight, eps) -> Tensor",
    bench_args=_bench_rmsnorm_silu_mul,
)


# FlashInfer RMSNorm requires bf16 input and weight tensors.
FLASHINFER_RMSNORM = all_of(
    NVIDIA_FLASHINFER, dtype.input == "bf16", dtype.weight == "bf16"
)
MCFLASHINFER_RMSNORM = all_of(
    device.vendor == "metax",
    lib.has("mcflashinfer_norm"),
    shape.hidden > 0,
    shape.hidden % 8 == 0,
    dtype.input.in_({"bf16", "fp16"}),
    dtype.weight == dtype.input,
)

# The fused form also requires a bf16 residual tensor.
FLASHINFER_RMSNORM_ADD = all_of(FLASHINFER_RMSNORM, dtype.residual == "bf16")

# FlashInfer LayerNorm requires fp32 affine parameters when present.
FLASHINFER_LAYERNORM = all_of(
    NVIDIA_FLASHINFER,
    dtype.input == "bf16",
    dtype.weight == "fp32",
    implies(attrs.bias, dtype.bias == "fp32"),
)

# aiter's HIP RMSNorm takes a half-precision weight in the input dtype; an
# fp32 weight produces inf.
AITER_RMSNORM = all_of(
    AMD_AITER, dtype.input.in_({"bf16", "fp16"}), dtype.weight == dtype.input
)

TRITON_NORM_INPUT = lib.has("phyai_kernel") & dtype.input.in_(TRITON_FLOATS)
TRITON_NORM = TRITON_NORM_INPUT & TRITON_DEVICE
PORTABLE_TRITON_NORM = TRITON_NORM_INPUT & device.vendor.in_(
    {"nvidia", "metax", "iluvatar"}
)
RMSNORM_LAYOUT = any_of(attrs.rank.is_none(), attrs.rank.in_({2, 3}))


def _gemma(facts) -> bool:
    return facts.lookup("attrs.variant") == "gemma"


def _rmsnorm_flattened(function):
    def wrapped(x, weight, eps):
        original_shape = x.shape
        flattened = x.contiguous().view(-1, original_shape[-1])
        return function(flattened, weight, eps).view(original_shape)

    return wrapped


def _flashinfer_rmsnorm(facts, params):
    from flashinfer.norm import rmsnorm, gemma_rmsnorm

    gemma = _gemma(facts)
    function = gemma_rmsnorm if gemma else rmsnorm
    # McFlashInfer AOT and the Gemma CUDA JIT fallback take 2-D activations.
    if facts.lookup("device.vendor") == "metax" or (
        gemma and facts.lookup("attrs.rank") == 3
    ):
        return _rmsnorm_flattened(function)
    return function


def _flashinfer_rmsnorm_add(facts, params):
    from flashinfer.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    fused = gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm

    def wrapped(x, residual, weight, eps):
        # Normalize the in-place CUDA operation to the declared tuple result.
        result = fused(x, residual, weight, eps)
        return (x, residual) if result is None else result

    return wrapped


def _mcflashinfer_rmsnorm_add(facts, params):
    fused = _flashinfer_rmsnorm_add(facts, params)
    fallback = _torch_rmsnorm_add(facts, params)

    def wrapped(x, residual, weight, eps):
        if (
            x.shape != residual.shape
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or not weight.is_contiguous()
            or x.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr()
        ):
            return fallback(x, residual, weight, eps)
        width = x.shape[-1]
        fused(x.view(-1, width), residual.view(-1, width), weight, eps)
        return x, residual

    return wrapped


def _aiter_rmsnorm(facts, params):
    from phyai_kernel.aiter.norm import gemma_rmsnorm, rmsnorm

    return _rmsnorm_flattened(gemma_rmsnorm if _gemma(facts) else rmsnorm)


def _iluvatar_rmsnorm(facts, params):
    from phyai_kernel.iluvatar.norm import gemma_rmsnorm, rmsnorm

    return _rmsnorm_flattened(gemma_rmsnorm if _gemma(facts) else rmsnorm)


def _iluvatar_layernorm(facts, params):
    from phyai_kernel.iluvatar.norm import layernorm

    return layernorm


def _iluvatar_adarmsnorm(facts, params):
    from phyai_kernel.iluvatar.norm import adarmsnorm

    return adarmsnorm


def _iluvatar_adarmsnorm_gated_residual(facts, params):
    from phyai_kernel.iluvatar.norm import adarmsnorm_gated_residual

    return adarmsnorm_gated_residual


def _iluvatar_rmsnorm_cast_affine(facts, params):
    from phyai_kernel.iluvatar.norm import rmsnorm_cast_affine

    return rmsnorm_cast_affine


def _iluvatar_rmsnorm_add(facts, params):
    from phyai_kernel.iluvatar.norm import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    return gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm


def _iluvatar_rmsnorm_silu_mul(facts, params):
    from phyai_kernel.iluvatar.norm import rmsnorm_silu_mul

    return rmsnorm_silu_mul


def _triton_rmsnorm(facts, params):
    from phyai_kernel import rmsnorm, gemma_rmsnorm

    function = gemma_rmsnorm if _gemma(facts) else rmsnorm
    if facts.lookup("attrs.rank") == 3:
        # Pass contiguous output geometry to the 2-D Triton implementation;
        # arbitrary outer strides can otherwise make its output reshape copy.
        return _rmsnorm_flattened(function)
    return function


def _triton_rmsnorm_add(facts, params):
    from phyai_kernel import fused_add_rmsnorm, gemma_fused_add_rmsnorm

    return gemma_fused_add_rmsnorm if _gemma(facts) else fused_add_rmsnorm


def _triton_rmsnorm_cast_affine(facts, params):
    from phyai_kernel import rmsnorm_cast_affine

    return rmsnorm_cast_affine


def _torch_rmsnorm_cast_affine(facts, params):
    import torch

    def rmsnorm_cast_affine(x, weight, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        return normalized.to(x.dtype) * weight

    return rmsnorm_cast_affine


def _torch_rmsnorm_fn(gemma: bool):
    import torch

    def rmsnorm(x, weight, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        multiplier = 1.0 + weight.float() if gemma else weight.float()
        return (normalized * multiplier).to(x.dtype)

    return rmsnorm


def _torch_rmsnorm(facts, params):
    return _torch_rmsnorm_fn(_gemma(facts))


def _torch_rmsnorm_add(facts, params):
    inner = _torch_rmsnorm_fn(_gemma(facts))

    def fused(x, residual, weight, eps):
        residual.add_(x)
        return inner(residual, weight, eps), residual

    return fused


def _flashinfer_layernorm(facts, params):
    from flashinfer.norm import layernorm

    return layernorm


def _triton_layernorm(facts, params):
    from phyai_kernel import layernorm

    return layernorm


def _torch_layernorm(facts, params):
    import torch

    def layernorm(x, weight, bias, eps):
        # Cast affine tensors to the input dtype for the reference operator.
        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)

    return layernorm


def _triton_layernorm_gated_residual(facts, params):
    from phyai_kernel.triton.layer_norm_residual import layernorm_gated_residual

    return layernorm_gated_residual


def _torch_layernorm_gated_residual(facts, params):
    import torch.nn.functional as F

    def layernorm_gated_residual(x, branch, gate, weight, bias, eps):
        updated = (x + branch * gate.unsqueeze(1)).contiguous()
        normalized = F.layer_norm(
            updated.float(),
            (x.shape[-1],),
            weight.float(),
            None if bias is None else bias.float(),
            eps,
        ).to(x.dtype)
        return normalized.contiguous(), updated

    return layernorm_gated_residual


def _triton_channel_l2_norm(facts, params):
    from phyai_kernel import channel_l2_norm

    return channel_l2_norm


def _torch_channel_l2_norm(facts, params):
    import torch.nn.functional as F

    restore_input_dtype = facts.lookup("attrs.restore_input_dtype") is not False

    def channel_l2_norm(x, weight, bias, eps, *, channel_first, compute_dtype):
        value = x if compute_dtype is None else x.to(compute_dtype)
        dim = 1 if channel_first else -1
        normalized = F.normalize(value, dim=dim, eps=eps)
        if restore_input_dtype:
            normalized = normalized.to(x.dtype)
        output = normalized * weight.numel() ** 0.5 * weight
        return output if bias is None else output + bias

    return channel_l2_norm


def _triton_adarmsnorm(facts, params):
    from phyai_kernel import adarmsnorm

    return adarmsnorm


def _torch_adarmsnorm(facts, params):
    import torch

    def adarmsnorm(x, modulation, eps):
        promoted = x.float()
        normalized = promoted * torch.rsqrt(
            promoted.square().mean(dim=-1, keepdim=True) + eps
        )
        scale, shift, gate = modulation.chunk(3, dim=-1)
        out = (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)
        return out, gate.to(x.dtype)

    return adarmsnorm


def _triton_adarmsnorm_gated_residual(facts, params):
    import torch
    from phyai_kernel import adarmsnorm

    def adarmsnorm_gated_residual(residual, branch, gate, modulation, eps):
        gate_b = gate.unsqueeze(1) if residual.dim() == 3 and gate.dim() == 2 else gate
        updated = torch.addcmul(residual, branch, gate_b)
        normed, next_gate = adarmsnorm(updated, modulation, eps)
        return normed, updated, next_gate

    return adarmsnorm_gated_residual


def _torch_adarmsnorm_gated_residual(facts, params):
    import torch

    inner = _torch_adarmsnorm(facts, params)

    def adarmsnorm_gated_residual(residual, branch, gate, modulation, eps):
        gate_b = gate.unsqueeze(1) if residual.dim() == 3 and gate.dim() == 2 else gate
        updated = torch.addcmul(residual, branch, gate_b)
        normed, next_gate = inner(updated, modulation, eps)
        return normed, updated, next_gate

    return adarmsnorm_gated_residual


def _triton_rmsnorm_silu_mul(facts, params):
    from phyai_kernel import rmsnorm_silu_mul

    return rmsnorm_silu_mul


def _torch_rmsnorm_silu_mul(facts, params):
    import torch

    inner = _torch_rmsnorm_fn(False)

    def rmsnorm_silu_mul(x, gate, weight, eps):
        return inner(x, weight, eps) * torch.nn.functional.silu(gate.float()).to(
            x.dtype
        )

    return rmsnorm_silu_mul


def register(catalog: Catalog) -> None:
    for spec in (
        RMSNORM,
        RMSNORM_ADD,
        RMSNORM_CAST_AFFINE,
        LAYERNORM,
        LAYERNORM_GATED_RESIDUAL,
        CHANNEL_L2_NORM,
        ADARMSNORM,
        ADARMSNORM_GATED_RESIDUAL,
        RMSNORM_SILU_MUL,
    ):
        catalog.register_op(spec)

    catalog.register_many(
        (
            Impl(
                kernel_id="phyai_kernel.layernorm_gated_residual",
                op="layernorm_gated_residual",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    TRITON_NORM,
                    shape.hidden <= 8192,
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    dtype.weight.in_(TRITON_FLOATS),
                    implies(attrs.bias, dtype.bias.in_(TRITON_FLOATS)),
                ),
                prepare=_triton_layernorm_gated_residual,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="torch.layernorm_gated_residual",
                op="layernorm_gated_residual",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    dtype.weight.in_(TRITON_FLOATS),
                    implies(attrs.bias, dtype.bias.in_(TRITON_FLOATS)),
                ),
                prepare=_torch_layernorm_gated_residual,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    RMSNORM_LAYOUT,
                    dtype.input == dtype.weight,
                ),
                prepare=_iluvatar_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    PORTABLE_TRITON_NORM, RMSNORM_LAYOUT, dtype.input == dtype.weight
                ),
                prepare=_triton_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="torch.rmsnorm_cast_affine",
                op="rmsnorm_cast_affine",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.in_(TRITON_FLOATS),
                    RMSNORM_LAYOUT,
                    dtype.input == dtype.weight,
                ),
                prepare=_torch_rmsnorm_cast_affine,
                params={"weight": matches_activation()},
            ),
            # RMSNorm.
            Impl(
                kernel_id="flashinfer.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(FLASHINFER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_flashinfer_rmsnorm,
                # Allocate gamma in the activation dtype.
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="mcflashinfer.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(MCFLASHINFER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_flashinfer_rmsnorm,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="aiter.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(AITER_RMSNORM, RMSNORM_LAYOUT),
                prepare=_aiter_rmsnorm,
                params={"weight": matches_activation()},
                metadata={"package": "aiter"},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    RMSNORM_LAYOUT,
                ),
                prepare=_iluvatar_rmsnorm,
                params={"weight": any_float()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm",
                op="rmsnorm",
                priority=Priority.OPTIMIZED,
                when=all_of(TRITON_NORM, RMSNORM_LAYOUT),
                prepare=_triton_rmsnorm,
                params={"weight": any_float()},
            ),
            Impl(
                kernel_id="torch.rmsnorm",
                op="rmsnorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(dtype.input.is_set(), RMSNORM_LAYOUT),
                prepare=_torch_rmsnorm,
                params={"weight": any_float()},
            ),
            # Fused RMSNorm and residual add.
            Impl(
                kernel_id="flashinfer.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_RMSNORM_ADD,
                prepare=_flashinfer_rmsnorm_add,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="mcflashinfer.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    MCFLASHINFER_RMSNORM,
                    dtype.residual == dtype.input,
                    shape.tokens > 0,
                ),
                prepare=_mcflashinfer_rmsnorm_add,
                params={"weight": matches_activation()},
            ),
            Impl(
                kernel_id="iluvatar.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.residual == dtype.input,
                ),
                prepare=_iluvatar_rmsnorm_add,
                params={"weight": any_float()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.OPTIMIZED,
                when=all_of(PORTABLE_TRITON_NORM, dtype.residual.in_(TRITON_FLOATS)),
                prepare=_triton_rmsnorm_add,
                params={"weight": any_float()},
            ),
            Impl(
                kernel_id="torch.rmsnorm_add",
                op="rmsnorm_add",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_rmsnorm_add,
                params={"weight": any_float()},
            ),
            # LayerNorm.
            Impl(
                kernel_id="iluvatar.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(ILUVATAR, dtype.input.in_({"bf16", "fp16", "fp32"})),
                prepare=_iluvatar_layernorm,
                params={"weight": any_float(), "bias": any_float()},
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="flashinfer.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_LAYERNORM,
                prepare=_flashinfer_layernorm,
                params={"weight": fixed("fp32"), "bias": fixed("fp32")},
            ),
            Impl(
                kernel_id="phyai_kernel.layernorm",
                op="layernorm",
                priority=Priority.OPTIMIZED,
                when=TRITON_NORM,
                prepare=_triton_layernorm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="torch.layernorm",
                op="layernorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_layernorm,
                # The reference path accepts any floating affine dtype.
                params={"weight": any_float(), "bias": any_float()},
            ),
            # Channel L2 normalization.
            Impl(
                kernel_id="phyai_kernel.channel_l2_norm",
                op="channel_l2_norm",
                priority=Priority.OPTIMIZED,
                when=all_of(PORTABLE_TRITON_NORM, attrs.fused_compatible),
                prepare=_triton_channel_l2_norm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            Impl(
                kernel_id="torch.channel_l2_norm",
                op="channel_l2_norm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_channel_l2_norm,
                params={"weight": any_float(), "bias": any_float()},
            ),
            # AdaRMSNorm.
            Impl(
                kernel_id="iluvatar.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(ILUVATAR, dtype.input.in_({"bf16", "fp16", "fp32"})),
                prepare=_iluvatar_adarmsnorm,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.OPTIMIZED,
                when=any_of(
                    TRITON_NORM,
                    all_of(AMD_TRITON, dtype.input.in_(TRITON_FLOATS)),
                    all_of(
                        device.vendor == "metax",
                        lib.has("phyai_kernel"),
                        shape.hidden > 0,
                        shape.hidden <= 8192,
                        dtype.input.in_(TRITON_FLOATS),
                        dtype.modulation.in_(TRITON_FLOATS),
                    ),
                ),
                prepare=_triton_adarmsnorm,
            ),
            Impl(
                kernel_id="torch.adarmsnorm",
                op="adarmsnorm",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_adarmsnorm,
            ),
            # AdaRMSNorm with fused gated residual.
            Impl(
                kernel_id="iluvatar.adarmsnorm_gated_residual",
                op="adarmsnorm_gated_residual",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(
                    ILUVATAR,
                    dtype.input.in_(TRITON_FLOATS),
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    dtype.modulation.in_(TRITON_FLOATS),
                ),
                prepare=_iluvatar_adarmsnorm_gated_residual,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.adarmsnorm_gated_residual",
                op="adarmsnorm_gated_residual",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                    any_of(
                        TRITON_NORM,
                        all_of(AMD_TRITON, dtype.input.in_(TRITON_FLOATS)),
                        all_of(
                            device.vendor == "metax",
                            lib.has("phyai_kernel"),
                            shape.hidden > 0,
                            shape.hidden <= 8192,
                            dtype.input.in_(TRITON_FLOATS),
                            dtype.modulation.in_(TRITON_FLOATS),
                        ),
                    ),
                ),
                prepare=_triton_adarmsnorm_gated_residual,
            ),
            Impl(
                kernel_id="torch.adarmsnorm_gated_residual",
                op="adarmsnorm_gated_residual",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.is_set(),
                    dtype.branch == dtype.input,
                    dtype.gate == dtype.input,
                ),
                prepare=_torch_adarmsnorm_gated_residual,
            ),
            # RMSNorm with SiLU gating.
            Impl(
                kernel_id="iluvatar.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.OPTIMIZED + 2,
                when=all_of(ILUVATAR, dtype.input.in_(TRITON_FLOATS)),
                prepare=_iluvatar_rmsnorm_silu_mul,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="phyai_kernel.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.OPTIMIZED,
                when=all_of(TRITON_NORM, shape.hidden <= 8192),
                prepare=_triton_rmsnorm_silu_mul,
            ),
            Impl(
                kernel_id="torch.rmsnorm_silu_mul",
                op="rmsnorm_silu_mul",
                priority=Priority.REFERENCE,
                reference=True,
                when=dtype.input.is_set(),
                prepare=_torch_rmsnorm_silu_mul,
            ),
        )
    )


__all__ = [
    "ADARMSNORM",
    "ADARMSNORM_GATED_RESIDUAL",
    "LAYERNORM",
    "CHANNEL_L2_NORM",
    "RMSNORM",
    "RMSNORM_ADD",
    "RMSNORM_SILU_MUL",
    "register",
]
