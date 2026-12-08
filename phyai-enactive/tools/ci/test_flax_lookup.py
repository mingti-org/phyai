from unittest.mock import patch

import pytest
import torch

from enactive.modeling.ops.arithmetic import EagerTanhGELU, GELU
from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_FIRST_ORDER, GELU_FLAX_TANH_LOOKUP
from enactive.modeling.ops.flax_lookup import _LookupVJP


def _derivatives(function, states, incoming):
    value = function(states)
    first, = torch.autograd.grad(value, states, incoming, create_graph=True)
    return (value, first, *torch.autograd.grad(first, (states, incoming), states.detach().sin()))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
@pytest.mark.parametrize("selection", [GELU_FLAX_TANH_FIRST_ORDER, GELU_FLAX_TANH_LOOKUP])
def test_lookup_cpu_uses_reference_without_loading_kernel(dtype, selection):
    states = torch.linspace(-3, 3, 257, dtype=dtype).requires_grad_()
    incoming = states.detach().cos().requires_grad_()
    activation = GELU.resolve(selection)()
    with patch("enactive.modeling.ops.flax_lookup._device_backend", side_effect=AssertionError):
        actual = _derivatives(activation, states, incoming)
    expected = _derivatives(EagerTanhGELU(), states, incoming)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert activation._enactive_gelu_execution["fallback_reason"] == "requires_cuda_bfloat16"


def test_composed_hessian_retains_original_branch_accumulation():
    reference = EagerTanhGELU()
    states = torch.linspace(-3, 3, 1001, dtype=torch.bfloat16).requires_grad_()
    dispatch = {}

    def candidate(values):
        return _LookupVJP.apply(reference(values), values, None, False, dispatch)

    def evaluate(function):
        first, = torch.autograd.grad(function(states).square().sum(), states, create_graph=True)
        second, = torch.autograd.grad(first.sum(), states)
        return second.view(torch.int16)

    assert torch.equal(evaluate(candidate), evaluate(reference))
    assert dispatch["backward_reason"] == "higher_order_graph"


def test_first_order_rejects_higher_derivative_before_returning_gradient():
    from unittest.mock import Mock

    backend = Mock()
    backend.lookup.side_effect = lambda states, amp: states.clone()
    activation = GELU.resolve(GELU_FLAX_TANH_FIRST_ORDER)()
    states = torch.ones(4, requires_grad=True)
    with patch("enactive.modeling.ops.flax_lookup._backend", return_value=(backend, None)):
        value = activation(states)
    with pytest.raises(RuntimeError, match="create_graph=True"):
        torch.autograd.grad(value.square().sum(), states, create_graph=True)
    assert backend.lookup.call_count == 1


@pytest.mark.parametrize("selection", [GELU_FLAX_TANH_FIRST_ORDER, GELU_FLAX_TANH_LOOKUP])
def test_lookup_dispatch_after_assembly_and_portable_reload(tmp_path, selection):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model

    source = tiny_joint_model(mixed=False)
    source.config.apply_operators_override({"gelu": selection})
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
        assert model.config.operator("gelu") == selection
        loss = model(**batch)["loss"]
        loss.backward()
        losses.append(loss.detach())
        paths = []
        for path, module in model.named_modules():
            if type(module) is GELU.resolve(selection):
                assert module._enactive_gelu_execution["requested"] == selection.key
                assert module._enactive_gelu_execution["forward"] == "torch_eager"
                assert module._enactive_gelu_execution["fallback_reason"] == "requires_cuda_bfloat16"
                paths.append(path)
        for scope in ("vision", "language_model", "generator_model"):
            assert sum(scope in path for path in paths) == 2
    assert torch.equal(*losses)
