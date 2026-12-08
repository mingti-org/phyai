"""Reusable two-part arithmetic operators (GELU, GLU, RMSNorm, rotary, gated residual, pixel/query/text scaling)."""

from __future__ import annotations

from collections.abc import Callable
import math

import torch
import torch.nn.functional as F
from torch import nn

from enactive.modeling.ops.registry import OperatorRegistry
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GATED_RESIDUAL_EAGER,
    GATED_RESIDUAL_TRITON_FUSED,
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_FLAX_TANH_FIRST_ORDER,
    GELU_FLAX_TANH_LOOKUP,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
    GLU_PRODUCT_TRITON_FUSED,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
    RMS_NORM_TRITON_FUSED,
    ROTARY_FP32_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
    ROTARY_PROVIDER_INHERIT,
    ROTARY_PROVIDER_TRITON_FUSED,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)


# --- GELU ---

class EagerTanhGELU(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Match Flax's unfused approximate GELU at the activation dtype."""
        sqrt_2_over_pi = hidden_states.new_full((), math.sqrt(2.0 / math.pi))
        return hidden_states * (
            0.5 * (1.0 + torch.tanh(sqrt_2_over_pi * (hidden_states + 0.044715 * hidden_states.pow(3))))
        )


class TorchTanhGELU(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(hidden_states, approximate="tanh")


class LookupTanhGELU(EagerTanhGELU):
    selection = GELU_FLAX_TANH_LOOKUP

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from enactive.modeling.ops.flax_lookup import apply_lookup

        return apply_lookup(self, hidden_states, super().forward, self.selection)


class FirstOrderLookupTanhGELU(LookupTanhGELU):
    selection = GELU_FLAX_TANH_FIRST_ORDER


class TorchErfGELU(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(hidden_states, approximate="none")


GELU = OperatorRegistry[type[nn.Module]](
    "GELU",
    {
        GELU_FLAX_TANH_EAGER: EagerTanhGELU,
        GELU_FLAX_TANH_LOOKUP: LookupTanhGELU,
        GELU_FLAX_TANH_FIRST_ORDER: FirstOrderLookupTanhGELU,
        GELU_TANH_TORCH: TorchTanhGELU,
        GELU_ERF_TORCH: TorchErfGELU,
    },
)


# --- GLU ---

def glu_product(gate: torch.Tensor, value: torch.Tensor, activation: nn.Module) -> torch.Tensor:
    """Apply the selected activation and multiply by the projected up branch."""
    return activation(gate) * value


compiled_glu_product = torch.compile(glu_product)


def _classify_glu_activation(activation: nn.Module) -> str | None:
    if isinstance(activation, TorchTanhGELU):
        return "torch_tanh"
    if isinstance(activation, TorchErfGELU):
        return "torch_erf"
    if isinstance(activation, EagerTanhGELU):
        return "flax_tanh"
    return None


def _glu_triton_fallback_reason(gate: torch.Tensor, value: torch.Tensor, kind: str | None) -> str | None:
    if kind is None:
        return "unsupported_activation"
    if not gate.is_cuda or not value.is_cuda:
        return "requires_cuda"
    if gate.dtype != value.dtype or gate.shape != value.shape:
        return "input_mismatch"
    if gate.layout != torch.strided or value.layout != torch.strided:
        return "input_layout"
    if not gate.is_contiguous() or not value.is_contiguous() or gate.is_neg() or value.is_neg():
        return "input_layout"
    if not 0 < gate.numel() < 2**31:
        return "input_size"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return "graph_transform"
    if (
        torch.autograd.forward_ad.unpack_dual(gate).tangent is not None
        or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
    ):
        return "forward_ad"
    if kind == "flax_tanh":
        from enactive.modeling.ops.flax_lookup import _backend

        _, reason = _backend(gate)
        return reason
    if gate.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_dtype"
    return None


def triton_fused_glu_product(gate: torch.Tensor, value: torch.Tensor, activation: nn.Module) -> torch.Tensor:
    """Dispatch the requested fused GLU with explicit fallback telemetry."""
    kind = _classify_glu_activation(activation)
    reason = _glu_triton_fallback_reason(gate, value, kind)
    dispatch = {
        "requested": GLU_PRODUCT_TRITON_FUSED.key,
        "forward": "torch_eager",
        "fallback_reason": reason,
    }
    activation._enactive_glu_execution = dispatch
    if reason is not None:
        return glu_product(gate, value, activation)

    from enactive.modeling.ops.glu_triton import _FlaxLookupGLU, _TorchGELUGLU

    if kind == "flax_tanh":
        amp = torch.is_autocast_enabled("cuda")
        dispatch["forward"] = "triton_flax_lookup_glu"
        return _FlaxLookupGLU.apply(gate, value, amp, dispatch)
    tanh_approx = kind == "torch_tanh"
    cast_act_bf16 = gate.dtype == torch.bfloat16
    dispatch["forward"] = "triton_torch_gelu_glu"
    return _TorchGELUGLU.apply(gate, value, tanh_approx, cast_act_bf16, dispatch)


GLU = OperatorRegistry[Callable[[torch.Tensor, torch.Tensor, nn.Module], torch.Tensor]](
    "GLU",
    {
        GLU_PRODUCT_EAGER: glu_product,
        GLU_PRODUCT_COMPILE: compiled_glu_product,
        GLU_PRODUCT_TRITON_FUSED: triton_fused_glu_product,
    },
)


# --- RMSNorm ---

_MAX_FUSED_RMS_NORM_DIM = 16384


def shared_fp32_rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Share one FP32 input across RMS branches before their backward merge."""
    float_states = hidden_states.float()
    variance = torch.mean(torch.square(float_states), dim=-1, keepdim=True)
    return float_states * torch.rsqrt(variance + eps)


def _rms_norm_triton_fallback_reason(hidden_states: torch.Tensor, weight: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or not weight.is_cuda:
        return "requires_cuda"
    if hidden_states.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_dtype"
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return "unsupported_weight_dtype"
    if hidden_states.layout != torch.strided or weight.layout != torch.strided:
        return "input_layout"
    if not hidden_states.is_contiguous() or not weight.is_contiguous() or hidden_states.is_neg() or weight.is_neg():
        return "input_layout"
    if hidden_states.ndim < 1 or weight.ndim != 1 or hidden_states.shape[-1] != weight.shape[0]:
        return "shape_mismatch"
    if hidden_states.numel() == 0 or hidden_states.shape[-1] > _MAX_FUSED_RMS_NORM_DIM:
        return "input_size"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return "graph_transform"
    if (
        torch.autograd.forward_ad.unpack_dual(hidden_states).tangent is not None
        or torch.autograd.forward_ad.unpack_dual(weight).tangent is not None
    ):
        return "forward_ad"
    return None


def _record_rms_norm_dispatch(module: nn.Module, reason: str | None) -> dict[str, str | None]:
    dispatch = {
        "requested": RMS_NORM_TRITON_FUSED.key,
        "forward": "torch_eager",
        "fallback_reason": reason,
    }
    module._enactive_rms_norm_execution = dispatch
    return dispatch


def apply_fused_gemma_rms_norm(
    module: nn.Module, hidden_states: torch.Tensor, reference_forward: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Dispatch fused GemmaRMSNorm or its provider arithmetic."""
    reason = _rms_norm_triton_fallback_reason(hidden_states, module.weight)
    dispatch = _record_rms_norm_dispatch(module, reason)
    if reason is not None:
        return reference_forward(hidden_states)

    from enactive.modeling.ops.rms_norm_triton import _FusedGemmaRMSNorm

    dispatch["forward"] = "triton_fused"
    return _FusedGemmaRMSNorm.apply(hidden_states, module.weight, float(module.eps), dispatch)


def apply_fused_add_gemma_rms_norm(
    module: nn.Module,
    residual: torch.Tensor,
    delta: torch.Tensor,
    reference_forward: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch fused Residual-Add + GemmaRMSNorm or the provider fallback."""
    reason = _rms_norm_triton_fallback_reason(residual, module.weight)
    if reason is None:
        if not delta.is_cuda or delta.dtype != residual.dtype or delta.shape != residual.shape:
            reason = "delta_mismatch"
        elif delta.layout != torch.strided or not delta.is_contiguous() or delta.is_neg():
            reason = "delta_layout"
        elif torch.autograd.forward_ad.unpack_dual(delta).tangent is not None:
            reason = "forward_ad"
    dispatch = _record_rms_norm_dispatch(module, reason)
    if reason is not None:
        updated = residual + delta
        return updated, reference_forward(updated)

    from enactive.modeling.ops.rms_norm_triton import _FusedAddGemmaRMSNorm

    dispatch["forward"] = "triton_add_rms_fused"
    return _FusedAddGemmaRMSNorm.apply(residual, delta, module.weight, float(module.eps), dispatch)


# --- Rotary Embedding ---

def apply_provider_rotary(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor | None
) -> torch.Tensor:
    """Rotate BHSD input using precomputed frequencies and FP32 arithmetic."""
    first, second = hidden_states.float().chunk(2, dim=-1)
    cos_f32 = cos[:, None, :, :].float()
    sin_f32 = sin[:, None, :, :].float()
    rotated = torch.cat(
        (first * cos_f32 - second * sin_f32, second * cos_f32 + first * sin_f32), dim=-1
    )
    return rotated.to(dtype=hidden_states.dtype)


@torch.compile
def fused_rotary_embedding(
    hidden_states: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Rotate BTHD values with FP32 frequencies and one output-dtype boundary."""
    head_dim = hidden_states.shape[-1]
    frequency_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=hidden_states.device
    )
    timescale = max_wavelength**frequency_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    first, second = torch.chunk(hidden_states, 2, dim=-1)
    rotated = torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)
    return rotated.to(hidden_states.dtype)


@torch.compile(dynamic=False)
def fused_static_rotary_embedding(
    hidden_states: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Compile the same formula separately for each input shape."""
    return fused_rotary_embedding.__wrapped__(hidden_states, positions=positions, max_wavelength=max_wavelength)


RotaryOperator = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]


def apply_compiled_rotary(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor | None
) -> torch.Tensor:
    if position_ids is None:
        raise ValueError("Compiled rotary embeddings require the original position IDs")
    return fused_rotary_embedding(hidden_states.transpose(1, 2), positions=position_ids).transpose(1, 2)


def apply_compiled_static_rotary(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor | None
) -> torch.Tensor:
    if position_ids is None:
        raise ValueError("Compiled rotary embeddings require the original position IDs")
    return fused_static_rotary_embedding(hidden_states.transpose(1, 2), positions=position_ids).transpose(1, 2)


def apply_triton_provider_rotary(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor | None
) -> torch.Tensor:
    if not hidden_states.is_cuda or not cos.is_cuda or not sin.is_cuda:
        return apply_provider_rotary(hidden_states, cos, sin, position_ids)

    from enactive.modeling.ops.rotary_triton import apply_fused_provider_rotary

    return apply_fused_provider_rotary(hidden_states, cos, sin, position_ids)


ROTARY = OperatorRegistry[RotaryOperator](
    "rotary embedding",
    {
        ROTARY_PROVIDER_INHERIT: apply_provider_rotary,
        ROTARY_PROVIDER_TRITON_FUSED: apply_triton_provider_rotary,
        ROTARY_FP32_COMPILE: apply_compiled_rotary,
        ROTARY_FP32_COMPILE_STATIC: apply_compiled_static_rotary,
    },
)


# --- Gated Residual ---

def eager_gated_residual(residual: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return residual + gate * value


@torch.compile
def compiled_gated_residual(residual: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return residual + value * gate


def triton_fused_gated_residual(residual: torch.Tensor, value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not residual.is_cuda or not value.is_cuda or not gate.is_cuda:
        return eager_gated_residual(residual, value, gate)

    from enactive.modeling.ops.gated_residual_triton import fused_gated_residual

    return fused_gated_residual(residual, value, gate)


GATED_RESIDUAL = OperatorRegistry[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]](
    "gated residual",
    {
        GATED_RESIDUAL_EAGER: eager_gated_residual,
        GATED_RESIDUAL_COMPILE: compiled_gated_residual,
        GATED_RESIDUAL_TRITON_FUSED: triton_fused_gated_residual,
    },
)


# --- Pixel Normalization & Scaling ---

def normalize_pixels_tensor_rescale(pixels: torch.Tensor) -> torch.Tensor:
    """Return contiguous FP32 pixels in [-1, 1] from uint8 input."""
    return (pixels.float() / 255.0 * 2.0 - 1.0).contiguous()


def normalize_pixels_fp32_divide(pixels: torch.Tensor) -> torch.Tensor:
    """Use FP64 division temporarily to obtain the FP32-rounded quotient."""
    return pixels.double().div(255.0).float().mul(2.0).sub(1.0).contiguous()


PIXEL_NORMALIZATION = OperatorRegistry[Callable[[torch.Tensor], torch.Tensor]](
    "pixel normalization",
    {
        PIXEL_NORM_TENSOR_RESCALE_EAGER: normalize_pixels_tensor_rescale,
        PIXEL_NORM_FP32_DIVIDE_EAGER: normalize_pixels_fp32_divide,
    },
)


def tensor_divide_query(query: torch.Tensor) -> torch.Tensor:
    denominator = torch.sqrt(query.new_full((), query.shape[-1]))
    return query / denominator


def scalar_multiply_query(query: torch.Tensor) -> torch.Tensor:
    return query * math.sqrt(1.0 / float(query.shape[-1]))


VISION_QUERY_SCALE = OperatorRegistry[Callable[[torch.Tensor], torch.Tensor]](
    "vision query scaling",
    {
        VISION_SCALING_TENSOR_DIVIDE_EAGER: tensor_divide_query,
        VISION_SCALING_SCALAR_MULTIPLY_EAGER: scalar_multiply_query,
    },
)


def tensor_multiply_embedding(embedding: torch.Tensor, hidden_size: int) -> torch.Tensor:
    scale = embedding.new_full((), hidden_size**0.5)
    return embedding * scale


def scalar_multiply_embedding(embedding: torch.Tensor, hidden_size: int) -> torch.Tensor:
    return embedding * math.sqrt(hidden_size)


TEXT_EMBEDDING_SCALE = OperatorRegistry[Callable[[torch.Tensor, int], torch.Tensor]](
    "text embedding scaling",
    {
        TEXT_SCALING_TENSOR_MULTIPLY_EAGER: tensor_multiply_embedding,
        TEXT_SCALING_SCALAR_MULTIPLY_EAGER: scalar_multiply_embedding,
    },
)
