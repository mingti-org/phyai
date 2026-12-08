"""Representation-local kernel selection, real gradients and portable config."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from enactive.modeling.components.representation_tokens import RLTTokenTransformer, normalize_rlt_config


def tiny(backend="auto"):
    return RLTTokenTransformer(
        input_dim=16, embed_dim=16, prefix_seq_len=16, num_layers=2, num_heads=4, mlp_ratio=2.0, sdpa_backend=backend
    )


def flags():
    return tuple(
        getattr(torch.backends.cuda, name + "_sdp_enabled")() for name in ("flash", "mem_efficient", "math", "cudnn")
    )


@pytest.mark.parametrize("invalid", [None, True, 1, "efficient", "MATH"])
def test_invalid_backend_is_rejected_before_model_allocation(invalid):
    from enactive.core.config.validation import validate_config_bundle

    with pytest.raises(ValueError, match="sdpa_backend"):
        normalize_rlt_config({"sdpa_backend": invalid})
    report = validate_config_bundle(
        model_config={
            "model": {"model_type": "layerwise", "generator_core": "action_flow", "rlt": {"sdpa_backend": invalid}}
        }
    )
    assert any("sdpa_backend" in issue.message for issue in report.errors)


@pytest.mark.parametrize("masked", [False, True])
def test_local_math_matches_outer_math_complete_gradients_and_restores_flags(masked):
    torch.manual_seed(802)
    baseline, local = tiny(), tiny("math")
    local.load_state_dict(baseline.state_dict())
    hidden = torch.randn(2, 11, 16)
    mask = torch.ones(2, 11, dtype=torch.bool) if masked else None
    if mask is not None:
        mask[:, [1, 5, 9]] = False
    before = flags()
    with sdpa_kernel(SDPBackend.MATH):
        expected, _ = baseline(hidden, mask)
        expected.backward()
    # The inner selection must work even if the surrounding scope disables math.
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        enclosing = flags()
        actual, _ = local(hidden, mask)
        actual.backward()
        assert flags() == enclosing
    assert flags() == before
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for (name, ref), (other, param) in zip(baseline.named_parameters(), local.named_parameters()):
        assert name == other and ref.grad is not None and param.grad is not None
        torch.testing.assert_close(param.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("grad_enabled", [False, True])
def test_math_inference_uses_sdpa_instead_of_mha_fastpath(grad_enabled):
    model = tiny("math").eval()
    hidden = torch.randn(1, 7, 16)
    with (
        torch.set_grad_enabled(grad_enabled),
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof,
    ):
        model.encode(hidden)
    keys = {event.key for event in prof.key_averages()}
    assert "aten::_scaled_dot_product_attention_math" in keys
    assert "aten::_native_multi_head_attention" not in keys


def test_saved_backend_and_full_gradients_survive_real_model_roundtrip(tmp_path):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config
    from tools.ci.test_rlt_representation import batch

    config = tiny_rlt_config()
    config.rlt["sdpa_backend"] = "math"
    model = LayerwiseModel(config).float().train()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype="auto").train()
    assert restored.config.rlt["sdpa_backend"] == "math"
    for owner in (model, restored):
        owner(**batch())["loss"].backward()
    for (name, ref), (other, param) in zip(model.named_parameters(), restored.named_parameters()):
        assert name == other
        if ref.grad is None:
            assert param.grad is None
        else:
            torch.testing.assert_close(param.grad, ref.grad, rtol=0, atol=0)
    from cli.commands.ckpt import _checkpoint_summary

    assert _checkpoint_summary(tmp_path)["rlt"]["sdpa_backend"] == "math"


def test_backend_only_override_preserves_parameters_and_shape_and_omission():
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config

    model = LayerwiseModel(tiny_rlt_config()).float()
    params = {name: id(param) for name, param in model.named_parameters()}
    for backend in ("math", "auto", "math"):
        model.apply_training_overrides(SimpleNamespace(rlt={"sdpa_backend": backend}))
        assert model.config.rlt["sdpa_backend"] == backend
        assert all(
            layer.sdpa_backend == backend
            for layer in [*model.rlt_module.encoder.layers, *model.rlt_module.decoder.layers]
        )
        assert params == {name: id(param) for name, param in model.named_parameters()}
    model.apply_training_overrides(SimpleNamespace(rlt=None))
    assert model.config.rlt["sdpa_backend"] == "math"
    structural = {k: v for k, v in model.config.rlt.items() if k != "sdpa_backend"}
    model.apply_training_overrides(SimpleNamespace(rlt=structural))
    assert model.config.rlt["sdpa_backend"] == "math"
    with pytest.raises(ValueError, match="checkpoint-owned"):
        model.apply_training_overrides(SimpleNamespace(rlt={**structural, "embed_dim": 32}))
    assert normalize_rlt_config(structural)["sdpa_backend"] == "auto"
