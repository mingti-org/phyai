"""Projected-QKV attention implementations sharing one typed contract."""

from enactive.modeling.ops.attention.common import SDPAMask, repeat_kv_heads
from enactive.modeling.ops.attention.contract import AttentionResult, ProjectedAttentionOperator
from enactive.modeling.ops.attention.flash_attention_2 import flash_attention_2 as _flash_attention_2
from enactive.modeling.ops.attention.postscaled import postscaled_fp32_triton_attention
from enactive.modeling.ops.attention.reference import postscaled_fp32_eager_attention, qk_softmax_fp32_attention
from enactive.modeling.ops.attention.sdpa import sdpa_attention
from enactive.modeling.ops.registry import OperatorRegistry
from enactive.modeling.ops.attention_spec import (
    ATTENTION_POSTSCALED_FP32_EAGER,
    ATTENTION_POSTSCALED_FP32_TRITON,
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


ATTENTION = OperatorRegistry[ProjectedAttentionOperator](
    "projected attention",
    {
        ATTENTION_POSTSCALED_FP32_EAGER: postscaled_fp32_eager_attention,
        ATTENTION_POSTSCALED_FP32_TRITON: postscaled_fp32_triton_attention,
        ATTENTION_QK_SOFTMAX_FP32_EAGER: qk_softmax_fp32_attention,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA: sdpa_attention,
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2: _flash_attention_2,
    },
)

__all__ = [
    "ATTENTION",
    "AttentionResult",
    "ProjectedAttentionOperator",
    "SDPAMask",
    "repeat_kv_heads",
]
