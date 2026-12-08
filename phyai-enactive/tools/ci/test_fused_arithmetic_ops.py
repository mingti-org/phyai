import builtins
from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter
from enactive.modeling.components.vlm.language_arithmetic import FusedGLUGemmaMLP
from enactive.modeling.ops.arithmetic import GATED_RESIDUAL, GELU, GLU, ROTARY
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_EAGER,
    GATED_RESIDUAL_TRITON_FUSED,
    GELU_TANH_TORCH,
    GLU_PRODUCT_TRITON_FUSED,
    RMS_NORM_TRITON_FUSED,
    ROTARY_PROVIDER_INHERIT,
    ROTARY_PROVIDER_TRITON_FUSED,
)
from enactive.modeling.ops.attention_spec import VISION_ATTENTION_PROVIDER_SDPA


@pytest.fixture(autouse=True)
def _reject_triton_kernel_imports(monkeypatch):
    original_import = builtins.__import__
    kernel_modules = {
        "enactive.modeling.ops.glu_triton",
        "enactive.modeling.ops.rotary_triton",
        "enactive.modeling.ops.gated_residual_triton",
        "enactive.modeling.ops.rms_norm_triton",
    }

    def guarded_import(name, *args, **kwargs):
        if name in kernel_modules:
            pytest.fail(f"CPU operator attempted to import {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


@pytest.mark.parametrize(
    "activation,reason",
    [(GELU.resolve(GELU_TANH_TORCH), "requires_cuda"), (torch.nn.SiLU, "unsupported_activation")],
    ids=["torch-gelu", "unsupported-activation"],
)
def test_fused_glu_cpu_fallback_matches_eager(activation, reason):
    act = activation()
    gate = torch.randn(2, 8, 16, requires_grad=True)
    up = torch.randn(2, 8, 16, requires_grad=True)
    out = GLU.resolve(GLU_PRODUCT_TRITON_FUSED)(gate, up, act)
    expected = act(gate) * up
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert act._enactive_glu_execution["requested"] == GLU_PRODUCT_TRITON_FUSED.key
    assert act._enactive_glu_execution["forward"] == "torch_eager"
    assert act._enactive_glu_execution["fallback_reason"] == reason


def test_fused_rotary_cpu_fallback_matches_provider():
    x = torch.randn(2, 4, 12, 32, requires_grad=True)
    cos = torch.randn(2, 12, 16)
    sin = torch.randn(2, 12, 16)
    actual = ROTARY.resolve(ROTARY_PROVIDER_TRITON_FUSED)(x, cos, sin, None)
    expected = ROTARY.resolve(ROTARY_PROVIDER_INHERIT)(x, cos, sin, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fused_gated_residual_cpu_fallback_matches_eager():
    residual = torch.randn(2, 3, 16, requires_grad=True)
    value = torch.randn_like(residual, requires_grad=True)
    gate = torch.randn(2, 1, 16, requires_grad=True)
    inputs = (residual, value, gate)
    actual = GATED_RESIDUAL.resolve(GATED_RESIDUAL_TRITON_FUSED)(*inputs)
    expected = GATED_RESIDUAL.resolve(GATED_RESIDUAL_EAGER)(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    incoming = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, incoming), torch.autograd.grad(expected, inputs, incoming), rtol=0, atol=0
    )


def test_fused_add_rms_norm_cpu_fallback_matches_provider():
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

    from enactive.modeling.components.vlm.normalization import configure_gemma_rms_norm

    layer = torch.nn.Module()
    norm = layer.post_attention_layernorm = GemmaRMSNorm(16)
    configure_gemma_rms_norm(layer, selection=RMS_NORM_TRITON_FUSED)
    decoder = LayerAlignedDecoderAdapter(SimpleNamespace(language_model=layer))
    residual = torch.randn(2, 3, 16, requires_grad=True)
    delta = torch.randn_like(residual, requires_grad=True)
    actual = decoder.post_attention_residual_norm(layer, residual, delta)
    updated = residual + delta
    expected = (updated, GemmaRMSNorm.forward(norm, updated))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (residual, delta, norm.weight)
    incoming = tuple(torch.randn_like(value) for value in expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, incoming), torch.autograd.grad(expected, inputs, incoming), rtol=0, atol=0
    )
    assert norm._enactive_rms_norm_execution == {
        "requested": RMS_NORM_TRITON_FUSED.key,
        "forward": "torch_eager",
        "fallback_reason": "requires_cuda",
    }


def test_fused_ops_dispatch_after_assembly_and_portable_reload(tmp_path):
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

    source = tiny_joint_model(mixed=False)
    source.config.apply_operators_override(
        {
            "gelu": GELU_TANH_TORCH,
            "glu": GLU_PRODUCT_TRITON_FUSED,
            "rms_norm": RMS_NORM_TRITON_FUSED,
            "rotary_embedding": ROTARY_PROVIDER_TRITON_FUSED,
            "gated_residual": GATED_RESIDUAL_TRITON_FUSED,
            "vision_attention": VISION_ATTENTION_PROVIDER_SDPA,
        }
    )
    configured = LayerwiseModel(source.config).float()
    configured.load_state_dict(source.state_dict(), strict=True)
    configured.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype=torch.float32)

    batch = joint_batch()
    losses = []
    for model in (configured, restored):
        model.train()
        model.set_knowledge_insulation(False)
        model.configure_representation_training(enabled=True)
        assert model.config.operator("glu") == GLU_PRODUCT_TRITON_FUSED
        assert model.config.operator("rms_norm") == RMS_NORM_TRITON_FUSED
        assert model.config.operator("rotary_embedding") == ROTARY_PROVIDER_TRITON_FUSED
        assert model.config.operator("gated_residual") == GATED_RESIDUAL_TRITON_FUSED
        loss = model(**batch)["loss"]
        loss.backward()
        losses.append(loss.detach())

        glu_modules = [m for m in model.modules() if type(m) is FusedGLUGemmaMLP]
        assert len(glu_modules) >= 2
        for mlp in glu_modules:
            assert mlp.act_fn._enactive_glu_execution["requested"] == GLU_PRODUCT_TRITON_FUSED.key
            assert mlp.act_fn._enactive_glu_execution["forward"] == "torch_eager"
            assert mlp.act_fn._enactive_glu_execution["fallback_reason"] == "requires_cuda"

        rms_modules = [
            m
            for m in model.modules()
            if isinstance(m, GemmaRMSNorm) and getattr(m, "dense", None) is None and hasattr(m, "_enactive_rms_norm_execution")
        ]
        assert len(rms_modules) >= 2
        for norm in rms_modules:
            assert norm._enactive_rms_norm_execution["requested"] == RMS_NORM_TRITON_FUSED.key
            assert norm._enactive_rms_norm_execution["forward"] == "torch_eager"
            assert norm._enactive_rms_norm_execution["fallback_reason"] == "requires_cuda"

    assert torch.equal(*losses)
