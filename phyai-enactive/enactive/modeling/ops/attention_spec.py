"""Two-part selections for projected attention and the provider-owned vision adapter."""

from __future__ import annotations

from enactive.modeling.ops.selection_spec import OperatorSelection

# Scale Q at input precision, FP32 QK and softmax, round probabilities
# before AV. The finite mask sentinel gives uniform fully masked rows.
ATTENTION_QK_SOFTMAX_FP32_EAGER = OperatorSelection("qk_softmax_fp32", "torch_eager")
# SDPA semantics with the Enactive fully masked row correction.
ATTENTION_SCALED_DOT_PRODUCT_SDPA = OperatorSelection("scaled_dot_product", "torch_sdpa")
# CUDA flash SDPA / packed FA2. Dense masks explicitly fall back to SDPA.
ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2 = OperatorSelection("scaled_dot_product", "flash_attention_2")
# Repeat KV heads and scale post-matmul QK logits in eager FP32 softmax.
ATTENTION_POSTSCALED_FP32_EAGER = OperatorSelection("postscaled_logits_fp32_softmax", "torch_eager")
ATTENTION_POSTSCALED_FP32_TRITON = OperatorSelection("postscaled_logits_fp32_softmax", "triton_fused")
# Inherit the VLM provider's own attention implementation.
ATTENTION_PROVIDER_DEFAULT_INHERIT = OperatorSelection("provider_default", "inherit")

VISION_ATTENTION_INPUT_DTYPE_EAGER = OperatorSelection("input_dtype_softmax", "torch_eager")
# Full packed-QKV attention.  The numerical contract describes the projection
# layout; the backend identifies the execution provider.
VISION_ATTENTION_PACKED_QKV = OperatorSelection("packed_qkv", "torch_mha")
VISION_ATTENTION_PROVIDER_AUTO = OperatorSelection("provider_default", "auto")
VISION_ATTENTION_PROVIDER_EAGER = OperatorSelection("provider_default", "torch_eager")
VISION_ATTENTION_PROVIDER_SDPA = OperatorSelection("provider_default", "torch_sdpa")
VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2 = OperatorSelection("provider_default", "flash_attention_2")
VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_3 = OperatorSelection("provider_default", "flash_attention_3")
VISION_ATTENTION_PROVIDER_FLEX_ATTENTION = OperatorSelection("provider_default", "torch_flex_attention")

MOT_ATTENTION: tuple[OperatorSelection, ...] = (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
)
PREFIX_ATTENTION: tuple[OperatorSelection, ...] = (
    *MOT_ATTENTION,
    ATTENTION_POSTSCALED_FP32_EAGER,
    ATTENTION_POSTSCALED_FP32_TRITON,
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
)
VISION_ATTENTION: tuple[OperatorSelection, ...] = (
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_AUTO,
    VISION_ATTENTION_PROVIDER_EAGER,
    VISION_ATTENTION_PROVIDER_SDPA,
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2,
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_3,
    VISION_ATTENTION_PROVIDER_FLEX_ATTENTION,
)
CUSTOM_VISION_ATTENTION: frozenset[OperatorSelection] = frozenset({
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
    VISION_ATTENTION_PACKED_QKV,
})

# Boundary translation for Hugging Face Transformers provider-owned attn_implementation strings.
HF_VISION_ATTENTION_BACKENDS: dict[OperatorSelection, str] = {
    VISION_ATTENTION_PROVIDER_AUTO: "auto",
    VISION_ATTENTION_PROVIDER_EAGER: "eager",
    VISION_ATTENTION_PROVIDER_SDPA: "sdpa",
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2: "flash_attention_2",
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_3: "flash_attention_3",
    VISION_ATTENTION_PROVIDER_FLEX_ATTENTION: "flex_attention",
}
HF_BACKEND_TO_VISION_SELECTION: dict[str, OperatorSelection] = {
    hf_name: selection for selection, hf_name in HF_VISION_ATTENTION_BACKENDS.items()
}
