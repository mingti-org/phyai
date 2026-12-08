"""Real decoder-layer FSDP owns the fused RoPE metadata and all new operators."""

from __future__ import annotations

import os

import pytest
import torch

from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GLU_PRODUCT_COMPILE,
    ROTARY_FP32_COMPILE,
)
from tools.ci import test_joint_training_attention_fsdp as shared

pytest_plugins = ("tools.ci.test_joint_training_attention_fsdp",)


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and CUDA required",
)
@pytest.mark.parametrize("checkpointing", [False, True])
def test_fused_language_decoder_layer_fsdp_full_gradients_and_updates(
    fsdp_process_group,
    checkpointing,
    monkeypatch,  # noqa: F811
):
    original_factory = shared._configured_model

    def configured():
        model = original_factory()
        model.config.apply_vision_qkv_layout_override("packed")
        model.config.apply_operators_override(
            {
                "gelu": GELU_ERF_TORCH,
                "glu": GLU_PRODUCT_COMPILE,
                "rotary_embedding": ROTARY_FP32_COMPILE,
                "gated_residual": GATED_RESIDUAL_COMPILE,
            }
        )
        model._configure_pi_model_numerics()
        model.rlt_module.configure_sdpa_backend("math")
        return model

    # Reuse the full two-update FSDP oracle unchanged, selecting a different
    # public configuration at construction. No model function is replaced.
    monkeypatch.setattr(shared, "_configured_model", configured)
    shared.test_joint_nested_fsdp_matches_unwrapped_gradients_and_update(fsdp_process_group, checkpointing)
