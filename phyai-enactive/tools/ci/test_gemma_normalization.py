"""Gemma normalization options preserve the model's dtype and ownership contracts."""

from __future__ import annotations

from copy import deepcopy
import pickle

import pytest
import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from enactive.modeling.components.vlm.normalization import configure_gemma_rms_norm
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER, RMS_NORM_PROVIDER_INHERIT, RMS_NORM_TRITON_FUSED


def _output(value):
    return value[0] if isinstance(value, tuple) else value


def _fixture(dtype=torch.float32):
    torch.manual_seed(309)
    norm = GemmaRMSNorm(16, eps=1e-6).to(dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-0.3, 0.3, 16, dtype=dtype))
    return norm


def test_reference_is_a_noop_and_invalid_selection_does_not_mutate():
    norm = _fixture()
    original_attributes = dict(norm.__dict__)
    original_method = norm._norm
    assert configure_gemma_rms_norm(norm, selection=RMS_NORM_PROVIDER_INHERIT) == 1
    assert norm.__dict__.keys() == original_attributes.keys()
    assert norm._norm == original_method
    with pytest.raises(ValueError, match="operators.rms_norm"):
        configure_gemma_rms_norm(norm, selection="native")
    assert norm.__dict__.keys() == original_attributes.keys()
    assert norm._norm == original_method


@pytest.mark.parametrize("hidden_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shared_fp32_real_forward_backward_and_update(hidden_dtype, weight_dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    norm = _fixture(weight_dtype).to(device)
    optimizer = torch.optim.AdamW(norm.parameters(), lr=0.003, foreach=False)
    parameter = norm.weight
    initial = parameter.detach().clone()
    state_keys = tuple(norm.state_dict())
    assert configure_gemma_rms_norm(norm, selection=RMS_NORM_FP32_EAGER) == 1
    assert configure_gemma_rms_norm(norm, selection=RMS_NORM_FP32_EAGER) == 1
    assert norm.weight is parameter and optimizer.param_groups[0]["params"][0] is parameter
    assert tuple(norm.state_dict()) == state_keys
    values = torch.linspace(-2, 2, 96, device=device).reshape(2, 3, 16).to(hidden_dtype)
    hidden = values.detach().requires_grad_(True)
    actual = _output(norm(hidden))
    expected_input = values.detach().requires_grad_(True)
    expected_weight = initial.detach().clone().requires_grad_(True)
    # Independent affine RMS expression with the declared shared-FP32 graph.
    float_input = expected_input.float()
    inverse_rms = torch.rsqrt(float_input.square().mean(dim=-1, keepdim=True) + 1e-6)
    expected = (float_input * inverse_rms * (1 + expected_weight.float())).to(hidden_dtype)
    cotangent = torch.linspace(0.25, 1.25, 96, device=device).reshape(2, 3, 16).to(hidden_dtype)
    actual.backward(cotangent)
    expected.backward(cotangent)
    assert actual.dtype == hidden_dtype and parameter.dtype == weight_dtype
    assert parameter.grad.dtype == weight_dtype and hidden.grad.dtype == hidden_dtype
    for value in (parameter.grad, hidden.grad):
        assert value.isfinite().all() and value.count_nonzero()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, expected_input.grad, rtol=0, atol=0)
    torch.testing.assert_close(parameter.grad, expected_weight.grad, rtol=0, atol=0)
    reference_optimizer = torch.optim.AdamW([expected_weight], lr=0.003, foreach=False)
    optimizer.step()
    reference_optimizer.step()
    assert not torch.equal(parameter, initial)
    torch.testing.assert_close(parameter, expected_weight, rtol=0, atol=0)
    assert parameter.dtype == optimizer.state[parameter]["exp_avg"].dtype == weight_dtype
    assert optimizer.state[parameter]["exp_avg_sq"].dtype == weight_dtype


@pytest.mark.parametrize("copy_mode", ["deepcopy", "pickle", "state_dict"])
def test_copy_and_checkpoint_reconstruction_keep_instance_binding(copy_mode):
    original = _fixture()
    configure_gemma_rms_norm(original, selection=RMS_NORM_FP32_EAGER)
    if copy_mode == "deepcopy":
        restored = deepcopy(original)
    elif copy_mode == "pickle":
        restored = pickle.loads(pickle.dumps(original))
    else:
        restored = _fixture()
        configure_gemma_rms_norm(restored, selection=RMS_NORM_FP32_EAGER)
        restored.load_state_dict(original.state_dict(), strict=True)
    assert restored.weight is not original.weight
    assert restored._norm.args[0] is restored
    hidden = torch.linspace(-2, 2, 16).reshape(1, 1, 16)
    torch.testing.assert_close(_output(restored(hidden)), _output(original(hidden)), rtol=0, atol=0)
    _output(restored(hidden)).square().sum().backward()
    assert restored.weight.grad is not None and original.weight.grad is None
    configure_gemma_rms_norm(restored, selection=RMS_NORM_PROVIDER_INHERIT)
    assert "_norm" not in restored.__dict__
    assert "_norm" in original.__dict__


@pytest.mark.parametrize("selection", [RMS_NORM_FP32_EAGER, RMS_NORM_TRITON_FUSED])
def test_reference_restores_original_forward_backward_without_touching_other_instances(selection):
    original = _fixture()
    candidate = deepcopy(original)
    native_forward = type(original).forward
    native_norm = type(original)._norm
    configure_gemma_rms_norm(candidate, selection=selection)
    assert type(original).forward is native_forward and type(original)._norm is native_norm
    assert "_norm" not in original.__dict__
    configure_gemma_rms_norm(candidate, selection=RMS_NORM_PROVIDER_INHERIT)
    configure_gemma_rms_norm(candidate, selection=RMS_NORM_PROVIDER_INHERIT)
    assert candidate.__dict__.keys() == original.__dict__.keys()
    values = torch.linspace(-2, 2, 96).reshape(2, 3, 16).bfloat16()
    results = []
    for norm in (original, candidate):
        hidden = values.detach().requires_grad_(True)
        output = _output(norm(hidden))
        output.float().square().sum().backward()
        results.append((output.detach(), hidden.grad, norm.weight.grad))
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_only_gemma_norms_in_supplied_subtree_are_configured():
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import ParameterFreeRMSNorm

    model = nn.ModuleDict(
        {
            "prefix": nn.ModuleList([_fixture(), _fixture()]),
            "suffix": _fixture(),
            "layer_norm": nn.LayerNorm(16),
            "split_adarms": ParameterFreeRMSNorm(),
        }
    )
    parameters = {name: value for name, value in model.named_parameters()}
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    assert configure_gemma_rms_norm(model["prefix"], selection=RMS_NORM_FP32_EAGER) == 2
    assert "_norm" not in model["suffix"].__dict__
    assert configure_gemma_rms_norm(model["layer_norm"], selection=RMS_NORM_FP32_EAGER) == 0
    assert configure_gemma_rms_norm(model["split_adarms"], selection=RMS_NORM_FP32_EAGER) == 0
    assert all(value is parameters[name] for name, value in model.named_parameters())
    assert state.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_existing_instance_override_is_restored():
    norm = _fixture()

    def existing_override(value):
        return value.float() * 0.5

    norm._norm = existing_override
    configure_gemma_rms_norm(norm, selection=RMS_NORM_FP32_EAGER)
    configure_gemma_rms_norm(norm, selection=RMS_NORM_PROVIDER_INHERIT)
    assert norm._norm is existing_override


def test_adaptive_gemma_is_excluded():
    # The supported OpenPI-patched Transformers build has adaptive Gemma norms;
    # this marker exercises that boundary in both supported library variants.
    norm = _fixture()
    norm.dense = nn.Linear(16, 48)
    original = norm._norm
    assert configure_gemma_rms_norm(norm, selection=RMS_NORM_FP32_EAGER) == 0
    assert norm._norm == original


def test_shared_fp32_supports_compiled_forward_and_backward():
    norm = _fixture()
    configure_gemma_rms_norm(norm, selection=RMS_NORM_FP32_EAGER)
    hidden = torch.linspace(-2, 2, 96).reshape(2, 3, 16).bfloat16().requires_grad_()
    eager = _output(norm(hidden))
    compiled = _output(torch.compile(norm, backend="eager", fullgraph=True)(hidden))
    torch.testing.assert_close(compiled, eager, rtol=0, atol=0)
    compiled.float().square().sum().backward()
    assert hidden.grad is not None and hidden.grad.isfinite().all()
    assert norm.weight.grad is not None and norm.weight.grad.isfinite().all()


@pytest.mark.parametrize(
    "value,default,expected",
    [
        (RMS_NORM_PROVIDER_INHERIT, None, RMS_NORM_PROVIDER_INHERIT),
        (RMS_NORM_FP32_EAGER.to_dict(), None, RMS_NORM_FP32_EAGER),
        (None, RMS_NORM_PROVIDER_INHERIT, RMS_NORM_PROVIDER_INHERIT),
        (None, RMS_NORM_FP32_EAGER, RMS_NORM_FP32_EAGER),
    ],
)
def test_normalization_selection(value, default, expected):
    assert normalize_optional_operator_selection("rms_norm", value, default=default) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        "native",
        "fp32",
        "",
        False,
        {"numerics": "fp32_rms", "backend": "torch_eager", "extra": True},
    ],
)
def test_normalization_rejects_unknown_or_implicit_selection(value):
    with pytest.raises(ValueError, match="rms_norm"):
        normalize_optional_operator_selection("rms_norm", value)
