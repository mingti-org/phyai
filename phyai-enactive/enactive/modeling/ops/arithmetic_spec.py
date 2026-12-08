"""Two-part arithmetic operator selections."""

from __future__ import annotations

from enactive.modeling.ops.selection_spec import OperatorSelection

GELU_FLAX_TANH_EAGER = OperatorSelection("flax_tanh", "torch_eager")
GELU_FLAX_TANH_LOOKUP = OperatorSelection("flax_tanh", "triton_lookup_vjp")
GELU_FLAX_TANH_FIRST_ORDER = OperatorSelection("flax_tanh", "triton_lookup_first_order")
GELU_TANH_TORCH = OperatorSelection("tanh", "torch_gelu")
GELU_ERF_TORCH = OperatorSelection("erf", "torch_gelu")

GLU_PRODUCT_EAGER = OperatorSelection("activation_product", "torch_eager")
GLU_PRODUCT_COMPILE = OperatorSelection("activation_product", "torch_compile")
GLU_PRODUCT_TRITON_FUSED = OperatorSelection("activation_product", "triton_fused")

RMS_NORM_PROVIDER_INHERIT = OperatorSelection("provider_default", "inherit")
RMS_NORM_FP32_EAGER = OperatorSelection("fp32_rms", "torch_eager")
RMS_NORM_TRITON_FUSED = OperatorSelection("provider_default", "triton_fused")

ROTARY_PROVIDER_INHERIT = OperatorSelection("provider_default", "inherit")
ROTARY_PROVIDER_TRITON_FUSED = OperatorSelection("provider_default", "triton_fused")
ROTARY_FP32_COMPILE = OperatorSelection("fp32_rotation", "torch_compile")
ROTARY_FP32_COMPILE_STATIC = OperatorSelection("fp32_rotation", "torch_compile_static")

GATED_RESIDUAL_EAGER = OperatorSelection("gated_add", "torch_eager")
GATED_RESIDUAL_COMPILE = OperatorSelection("gated_add", "torch_compile")
GATED_RESIDUAL_TRITON_FUSED = OperatorSelection("gated_add", "triton_fused")

PIXEL_NORM_TENSOR_RESCALE_EAGER = OperatorSelection("tensor_rescale", "torch_eager")
PIXEL_NORM_FP32_DIVIDE_EAGER = OperatorSelection("fp32_divide", "torch_eager")

VISION_SCALING_TENSOR_DIVIDE_EAGER = OperatorSelection("tensor_divide", "torch_eager")
VISION_SCALING_SCALAR_MULTIPLY_EAGER = OperatorSelection("scalar_multiply", "torch_eager")

TEXT_SCALING_TENSOR_MULTIPLY_EAGER = OperatorSelection("tensor_multiply", "torch_eager")
TEXT_SCALING_SCALAR_MULTIPLY_EAGER = OperatorSelection("scalar_multiply", "torch_eager")

ARITHMETIC: dict[str, tuple[OperatorSelection, ...]] = {
    "gelu": (
        GELU_FLAX_TANH_EAGER,
        GELU_FLAX_TANH_LOOKUP,
        GELU_FLAX_TANH_FIRST_ORDER,
        GELU_TANH_TORCH,
        GELU_ERF_TORCH,
    ),
    "glu": (
        GLU_PRODUCT_EAGER,
        GLU_PRODUCT_COMPILE,
        GLU_PRODUCT_TRITON_FUSED,
    ),
    "rms_norm": (
        RMS_NORM_PROVIDER_INHERIT,
        RMS_NORM_FP32_EAGER,
        RMS_NORM_TRITON_FUSED,
    ),
    "rotary_embedding": (
        ROTARY_PROVIDER_INHERIT,
        ROTARY_PROVIDER_TRITON_FUSED,
        ROTARY_FP32_COMPILE,
        ROTARY_FP32_COMPILE_STATIC,
    ),
    "gated_residual": (
        GATED_RESIDUAL_EAGER,
        GATED_RESIDUAL_COMPILE,
        GATED_RESIDUAL_TRITON_FUSED,
    ),
    "pixel_normalization": (
        PIXEL_NORM_TENSOR_RESCALE_EAGER,
        PIXEL_NORM_FP32_DIVIDE_EAGER,
    ),
    "vision_attention_scaling": (
        VISION_SCALING_TENSOR_DIVIDE_EAGER,
        VISION_SCALING_SCALAR_MULTIPLY_EAGER,
    ),
    "text_embedding_scaling": (
        TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
        TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    ),
}
