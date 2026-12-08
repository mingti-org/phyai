"""Static RoPE specialization across shape histories and real FULL_SHARD updates."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from enactive.modeling.ops.arithmetic import fused_rotary_embedding, fused_static_rotary_embedding
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GLU_PRODUCT_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
)
from tools.ci import test_joint_training_attention_fsdp as shared

pytest_plugins = ("tools.ci.test_joint_training_attention_fsdp",)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _vjp(function, value, positions):
    x = value.detach().clone().requires_grad_()
    output = function(x, positions=positions)
    cotangent = torch.linspace(-0.7, 0.9, x.numel(), device=x.device).reshape_as(x).to(x.dtype)
    (gradient,) = torch.autograd.grad(output, (x,), grad_outputs=cotangent)
    assert output.dtype == x.dtype and gradient.dtype == x.dtype
    assert gradient.isfinite().all() and gradient.count_nonzero()
    return output.detach(), gradient.detach()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_static_rotary_output_and_full_vjp_ignore_other_shape_history(dtype):
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch._dynamo.reset()
    torch.manual_seed(531)
    positions = torch.arange(14, device="cuda").unsqueeze(0)
    value = torch.randn(1, 14, 1, 8, device="cuda", dtype=dtype)
    cold = _vjp(fused_static_rotary_embedding, value, positions)
    # Independent cold use of the unchanged existing fused operator must keep
    # the same output and derivative for this concrete input shape.
    original = _vjp(fused_rotary_embedding, value, positions)
    for left, right in zip(cold, original, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for tokens, heads in ((14, 2), (3, 2), (3, 1)):
        other = torch.randn(1, tokens, heads, 8, device="cuda", dtype=dtype)
        _vjp(fused_static_rotary_embedding, other, positions[:, :tokens])
    warm = _vjp(fused_static_rotary_embedding, value, positions)
    for left, right in zip(cold, warm, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch._dynamo.reset()


@pytest.mark.skipif(os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1", reason="Explicit FSDP opt-in required")
@pytest.mark.parametrize("checkpointing", [False, True])
def test_static_rotary_decoder_layer_fsdp_full_gradients_and_updates(
    fsdp_process_group,
    checkpointing,
    monkeypatch,  # noqa: F811
):
    # Each case starts cold. Its two complete model passes exercise the prefix
    # Q/K and suffix shapes before the second, warm optimizer update.
    torch._dynamo.reset()
    original_factory = shared._configured_model

    def configured():
        model = original_factory()
        model.config.apply_vision_qkv_layout_override("packed")
        model.config.apply_operators_override(
            {
                "gelu": GELU_ERF_TORCH,
                "glu": GLU_PRODUCT_COMPILE,
                "rotary_embedding": ROTARY_FP32_COMPILE_STATIC,
                "gated_residual": GATED_RESIDUAL_COMPILE,
            }
        )
        model._configure_pi_model_numerics()
        model.rlt_module.configure_sdpa_backend("math")
        return model

    monkeypatch.setattr(shared, "_configured_model", configured)
    report = os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR")
    if report:
        monkeypatch.setenv("ENACTIVE_FSDP_TEST_REPORT_DIR", str(Path(report) / "compiled_static"))
    shared.test_joint_nested_fsdp_matches_unwrapped_gradients_and_update(fsdp_process_group, checkpointing)
    torch._dynamo.reset()
