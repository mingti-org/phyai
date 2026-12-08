"""Recurrent memory checkpoints replay computation without publishing new state."""
from copy import deepcopy

import pytest
import torch

from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from tools.ci.test_action_flow_ttt_backends import BACKENDS, _model_and_inputs, _state_tensors
from tools.ci.test_layerwise_physical_history import _case


def memory_model(core, backend):
    if core == "action_flow":
        model, batch = _model_and_inputs(backend)
    else:
        model, batch = _case(core, backend, 1)
        memory = {"type": "ttt", "num_register_tokens": 2, "fast_hidden_size": 8, "gate_init": 0.1}
        model._execution.configure_generator_memory(model, memory)
        model.config.generator_memory = memory
        model._configure_execution(model.config)
    return model, batch


def _run(core, backend, checkpointed, memory_only):
    model, batch = memory_model(core, backend)
    model.configure_training(ModelTrainingPolicy(
        train_architecture="memory_only" if memory_only else "full",
        tune_understander=not memory_only, tune_generator=not memory_only, tune_bridge=not memory_only,
        use_gradient_checkpointing=checkpointed,
    ))
    initial = model.initial_fast_state(1)
    state = initial
    snapshot = [value.detach().clone() for value in _state_tensors(initial)]
    counts = []
    model.generator_memory_module().layers[0].register_forward_pre_hook(lambda *args: counts.append(1))
    loss = 0
    for position in range(2):
        output = model(**{**batch, "noise": torch.ones(1, 2, 4), "time": torch.tensor([.5]),
                          "compute_lm_loss": False}, memory_state=state,
                       memory_active_mask=torch.ones(1, dtype=torch.bool),
                       memory_temporal_position=torch.tensor([position]), memory_create_graph=True)
        loss = loss + output["loss"]
        state = output["memory_state"]
    before_backward = deepcopy([tensor.detach() for tensor in _state_tensors(state)])
    loss.backward()
    for before, after in zip(before_backward, _state_tensors(state), strict=True):
        torch.testing.assert_close(after.detach(), before, rtol=0, atol=0)
    for before, after in zip(snapshot, _state_tensors(initial), strict=True):
        torch.testing.assert_close(after.detach(), before, rtol=0, atol=0)
    gradients = {name: None if value.grad is None else value.grad.detach().clone()
                 for name, value in model.named_parameters() if value.requires_grad}
    assert model.generator_memory_module().layers[0].w0_fc1_weight.grad.abs().sum() > 0
    return loss.detach(), before_backward, gradients, len(counts)


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("memory_only", [False, True])
def test_memory_checkpoint_replay_preserves_two_step_gradients_and_candidates(core, backend, memory_only):
    expected = _run(core, backend, False, memory_only)
    actual = _run(core, backend, True, memory_only)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    for a, b in zip(actual[1], expected[1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert actual[2].keys() == expected[2].keys()
    for name, gradient in expected[2].items():
        if gradient is None:
            assert actual[2][name] is None, name
        else:
            torch.testing.assert_close(actual[2][name], gradient, rtol=1e-5, atol=1e-7, msg=name)
    assert actual[3] > expected[3]


@pytest.mark.parametrize("active", [[True, True], [True, False], [False, False]])
@pytest.mark.parametrize("mask", [[[True, True, True], [True, False, False]], [[False] * 3, [True] * 3]])
def test_explicit_inner_update_matches_autograd_and_meta_gradients(active, mask):
    from enactive.modeling.components.generator_memory.ttt_layer import TTTFastState, TTTKVBLayer

    torch.manual_seed(830)
    key, value = (torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True) for _ in range(2))
    state = TTTFastState(*(torch.randn(shape, dtype=torch.float64, requires_grad=True)
                          for shape in ((2, 5, 4), (2, 5), (2, 4, 5), (2, 4))))
    state_tensors = TTTKVBLayer._state_tensors(state)
    update_mask = torch.tensor(mask)
    active_mask = torch.tensor(active)
    prediction = TTTKVBLayer._functional_mlp(key, state)
    valid = (update_mask & active_mask[:, None])[:, :, None]
    denominator = update_mask.sum(dim=1).clamp_min(1) * 4
    expected_loss = ((prediction - value).square() * valid).sum(dim=(1, 2)) / denominator
    expected_gradient = torch.autograd.grad(expected_loss.sum(), state_tensors, create_graph=True)
    actual_loss, actual_gradient = TTTKVBLayer._inner_loss_and_gradients(
        key, value, state, update_mask, active_mask,
    )
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-13, atol=1e-13)
    for actual, expected in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    weights = tuple(torch.randn_like(gradient) for gradient in expected_gradient)
    expected_meta = torch.autograd.grad(sum((g * w).sum() for g, w in zip(expected_gradient, weights, strict=True)),
                                        (key, value, *state_tensors), retain_graph=True)
    actual_meta = torch.autograd.grad(sum((g * w).sum() for g, w in zip(actual_gradient, weights, strict=True)),
                                      (key, value, *state_tensors))
    for actual, expected in zip(actual_meta, expected_meta, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)


def test_inactive_inner_loss_stays_zero_when_unused_squared_error_overflows():
    from enactive.modeling.components.generator_memory.ttt_layer import TTTKVBLayer

    layer = TTTKVBLayer(4, 5)
    state = layer.initial_fast_state(2)
    key = torch.ones(2, 3, 4)
    key[1] *= 1e20
    loss, _ = layer._inner_loss_and_gradients(
        key, torch.zeros_like(key), state, torch.ones(2, 3, dtype=torch.bool), torch.tensor([True, False]),
    )
    assert torch.isfinite(loss).all()
    assert loss[1] == 0
