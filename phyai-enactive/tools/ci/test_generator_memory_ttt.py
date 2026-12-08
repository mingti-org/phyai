from __future__ import annotations

import importlib
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from enactive.modeling.models.common.model_catalog import model_component_specs
from enactive.modeling.models.common.registry import registered_model_types
from enactive.modeling.components.generator_memory.ttt import TTTFastState, TTTKVBLayer


def _identity_projections(layer: TTTKVBLayer) -> None:
    with torch.no_grad():
        identity = torch.eye(layer.hidden_size, dtype=layer.query.weight.dtype)
        layer.query.weight.copy_(identity)
        layer.key.weight.copy_(identity)
        layer.value.weight.copy_(identity)


def _explicit_state(
    *,
    batch_size: int,
    hidden_size: int,
    fast_hidden_size: int,
    requires_grad: bool = False,
) -> TTTFastState:
    return TTTFastState(
        fc1_weight=torch.zeros(
            batch_size,
            fast_hidden_size,
            hidden_size,
            requires_grad=requires_grad,
        ),
        fc1_bias=torch.zeros(batch_size, fast_hidden_size, requires_grad=requires_grad),
        fc2_weight=torch.zeros(
            batch_size,
            hidden_size,
            fast_hidden_size,
            requires_grad=requires_grad,
        ),
        fc2_bias=torch.zeros(batch_size, hidden_size, requires_grad=requires_grad),
    )


def _state_tensors(state: TTTFastState) -> tuple[torch.Tensor, ...]:
    return (state.fc1_weight, state.fc1_bias, state.fc2_weight, state.fc2_bias)


def _stack_state_rows(state: TTTFastState, batch_size: int) -> TTTFastState:
    return TTTFastState(*(tensor.repeat((batch_size,) + (1,) * (tensor.ndim - 1)) for tensor in _state_tensors(state)))


def _run(
    layer: TTTKVBLayer,
    hidden_states: torch.Tensor,
    fast_state: TTTFastState,
    *,
    token_mask: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    temporal_position: torch.Tensor | None = None,
    create_graph: bool = False,
):
    batch_size, token_count, _ = hidden_states.shape
    if token_mask is None:
        token_mask = torch.ones(batch_size, token_count, dtype=torch.bool)
    if active_mask is None:
        active_mask = torch.ones(batch_size, dtype=torch.bool)
    if temporal_position is None:
        temporal_position = torch.zeros(batch_size, dtype=torch.long)
    return layer(
        hidden_states,
        fast_state,
        token_mask=token_mask,
        active_mask=active_mask,
        temporal_position=temporal_position,
        create_graph=create_graph,
    )


def test_hand_calculated_update_then_apply_uses_new_state() -> None:
    layer = TTTKVBLayer(2, 2, inner_base_lr=1.0, gate_init=0.2)
    _identity_projections(layer)
    state = _explicit_state(batch_size=1, hidden_size=2, fast_hidden_size=2, requires_grad=True)
    state = replace(state, fc1_weight=torch.eye(2).unsqueeze(0).requires_grad_())
    hidden_states = torch.tensor([[[1.0, 0.0]]])

    result = _run(layer, hidden_states, state, create_graph=True)

    gelu_one = F.gelu(torch.tensor(1.0))
    expected_fc2_weight = torch.tensor([[[gelu_one, 0.0], [0.0, 0.0]]])
    expected_fc2_bias = torch.tensor([[1.0, 0.0]])
    expected_memory = gelu_one.square() + 1.0
    expected_hidden = torch.tensor([[[1.0 + torch.tanh(torch.tensor(0.2)) * expected_memory, 0.0]]])

    torch.testing.assert_close(result.inner_loss, torch.tensor([0.5]))
    torch.testing.assert_close(result.fast_state.fc1_weight, state.fc1_weight)
    torch.testing.assert_close(result.fast_state.fc1_bias, state.fc1_bias)
    torch.testing.assert_close(result.fast_state.fc2_weight, expected_fc2_weight)
    torch.testing.assert_close(result.fast_state.fc2_bias, expected_fc2_bias)
    torch.testing.assert_close(result.hidden_states, expected_hidden)
    assert not torch.equal(result.hidden_states, hidden_states)


def test_batch_size_invariance_and_row_isolation() -> None:
    torch.manual_seed(7)
    layer = TTTKVBLayer(4, 3, gate_init=0.2)
    single_state = layer.initial_fast_state(1).detached()
    single_hidden = torch.randn(1, 2, 4)

    single = _run(layer, single_hidden, single_state)
    paired_state = _stack_state_rows(single_state, 2)
    paired_hidden = single_hidden.repeat(2, 1, 1)
    paired = _run(layer, paired_hidden, paired_state)

    torch.testing.assert_close(paired.hidden_states[0], single.hidden_states[0])
    torch.testing.assert_close(paired.inner_loss[0], single.inner_loss[0])
    for paired_tensor, single_tensor in zip(
        _state_tensors(paired.fast_state),
        _state_tensors(single.fast_state),
        strict=True,
    ):
        torch.testing.assert_close(paired_tensor[0], single_tensor[0])

    changed_second_row = paired_hidden.clone()
    changed_second_row[1].mul_(17.0)
    isolated = _run(layer, changed_second_row, paired_state)
    torch.testing.assert_close(isolated.hidden_states[0], paired.hidden_states[0])
    for isolated_tensor, paired_tensor in zip(
        _state_tensors(isolated.fast_state),
        _state_tensors(paired.fast_state),
        strict=True,
    ):
        torch.testing.assert_close(isolated_tensor[0], paired_tensor[0])


def test_token_and_active_masks_preserve_unselected_values() -> None:
    torch.manual_seed(11)
    layer = TTTKVBLayer(4, 3, gate_init=0.3)
    state = layer.initial_fast_state(2).detached()
    snapshots = tuple(tensor.clone() for tensor in _state_tensors(state))
    hidden_states = torch.randn(2, 2, 4)
    result = _run(
        layer,
        hidden_states,
        state,
        token_mask=torch.tensor([[True, False], [False, False]]),
        active_mask=torch.tensor([True, False]),
    )

    torch.testing.assert_close(result.hidden_states[0, 1], hidden_states[0, 1])
    torch.testing.assert_close(result.hidden_states[1], hidden_states[1])
    torch.testing.assert_close(result.inner_loss[1], torch.tensor(0.0))
    assert any(
        not torch.equal(updated[0], original[0])
        for updated, original in zip(_state_tensors(result.fast_state), snapshots, strict=True)
    )
    for updated, original in zip(_state_tensors(result.fast_state), snapshots, strict=True):
        torch.testing.assert_close(updated[1], original[1])
    for current, original in zip(_state_tensors(state), snapshots, strict=True):
        torch.testing.assert_close(current, original)


def test_state_initialization_and_updates_do_not_alias_or_mutate_inputs() -> None:
    torch.manual_seed(13)
    layer = TTTKVBLayer(4, 3)
    state = layer.initial_fast_state(2).detached()
    snapshots = tuple(tensor.clone() for tensor in _state_tensors(state))
    assert all(tensor.stride(0) != 0 for tensor in _state_tensors(state))

    result = _run(layer, torch.randn(2, 2, 4), state)

    for original, snapshot, updated in zip(
        _state_tensors(state),
        snapshots,
        _state_tensors(result.fast_state),
        strict=True,
    ):
        torch.testing.assert_close(original, snapshot)
        assert original.untyped_storage().data_ptr() != updated.untyped_storage().data_ptr()


def test_training_path_produces_all_slow_gradients_and_detach_cuts_history() -> None:
    torch.manual_seed(17)
    layer = TTTKVBLayer(4, 5, gate_init=0.1)
    state = layer.initial_fast_state(2)
    result = _run(layer, torch.randn(2, 3, 4), state, create_graph=True)

    result.hidden_states.square().mean().backward()

    expected_parameters = {
        "query.weight",
        "key.weight",
        "value.weight",
        "w0_fc1_weight",
        "w0_fc1_bias",
        "w0_fc2_weight",
        "w0_fc2_bias",
        "log_inner_lr",
        "gate",
    }
    parameters = dict(layer.named_parameters())
    assert expected_parameters == set(parameters)
    for name in expected_parameters:
        gradient = parameters[name].grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient), name

    detached = result.fast_state.detached()
    for tensor in _state_tensors(detached):
        assert tensor.grad_fn is None
        assert not tensor.requires_grad
    continued = _run(layer, torch.randn(2, 1, 4), detached, create_graph=True)
    assert all(tensor.requires_grad for tensor in _state_tensors(continued.fast_state))


def test_deployment_updates_inside_outer_no_grad_without_slow_gradients() -> None:
    torch.manual_seed(19)
    layer = TTTKVBLayer(4, 5, gate_init=0.2)
    state = layer.initial_fast_state(1)
    snapshots = tuple(tensor.detach().clone() for tensor in _state_tensors(state))
    layer.zero_grad(set_to_none=True)

    with torch.no_grad():
        result = _run(layer, torch.randn(1, 3, 4), state, create_graph=False)

    assert any(
        not torch.equal(updated, original)
        for updated, original in zip(_state_tensors(result.fast_state), snapshots, strict=True)
    )
    assert all(parameter.grad is None for parameter in layer.parameters())
    assert not result.hidden_states.requires_grad
    assert result.hidden_states.grad_fn is None
    assert not result.inner_loss.requires_grad
    for tensor in _state_tensors(result.fast_state):
        assert not tensor.requires_grad
        assert tensor.grad_fn is None


def test_bfloat16_w0_creates_float32_state_and_bfloat16_output() -> None:
    torch.manual_seed(23)
    layer = TTTKVBLayer(4, 3).to(dtype=torch.bfloat16)
    assert all(parameter.dtype == torch.bfloat16 for _, parameter in layer._w0_parameters())
    state = layer.initial_fast_state(2)
    assert all(tensor.dtype == torch.float32 for tensor in _state_tensors(state))
    assert all(tensor.device == layer.w0_fc1_weight.device for tensor in _state_tensors(state))

    hidden_states = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    result = _run(layer, hidden_states, state)

    assert result.hidden_states.dtype == torch.bfloat16
    assert all(tensor.dtype == torch.float32 for tensor in _state_tensors(result.fast_state))
    assert result.inner_loss.dtype == torch.float32


def test_constructor_places_slow_parameters_and_w0_on_requested_dtype_device() -> None:
    layer = TTTKVBLayer(4, 3, device="cpu", dtype=torch.float64)

    slow_parameters = (
        layer.query.weight,
        layer.key.weight,
        layer.value.weight,
        layer.log_inner_lr,
        layer.gate,
    )
    assert all(parameter.device.type == "cpu" for parameter in slow_parameters)
    assert all(parameter.dtype == torch.float64 for parameter in slow_parameters)
    assert all(parameter.device.type == "cpu" for _, parameter in layer._w0_parameters())
    assert all(parameter.dtype == torch.float64 for _, parameter in layer._w0_parameters())


def test_temporal_rope_changes_positions_and_is_deterministic() -> None:
    torch.manual_seed(29)
    layer = TTTKVBLayer(4, 4, gate_init=0.4)
    _identity_projections(layer)
    state = layer.initial_fast_state(1).detached()
    hidden_states = torch.tensor([[[0.2, -0.7, 1.1, 0.3]]])

    position_zero = _run(layer, hidden_states, state, temporal_position=torch.tensor([0]))
    position_zero_repeat = _run(layer, hidden_states, state, temporal_position=torch.tensor([0]))
    position_one = _run(layer, hidden_states, state, temporal_position=torch.tensor([1]))

    torch.testing.assert_close(position_zero.hidden_states, position_zero_repeat.hidden_states)
    for first, second in zip(
        _state_tensors(position_zero.fast_state),
        _state_tensors(position_zero_repeat.fast_state),
        strict=True,
    ):
        torch.testing.assert_close(first, second)
    assert not torch.allclose(position_zero.hidden_states, position_one.hidden_states)


def test_constructor_and_input_contracts_fail_fast() -> None:
    with pytest.raises(ValueError, match="positive even"):
        TTTKVBLayer(3, 2)
    with pytest.raises(ValueError, match="fast_hidden_size"):
        TTTKVBLayer(4, 0)
    with pytest.raises(TypeError, match="batch_size"):
        TTTKVBLayer(4, 2).initial_fast_state(True)

    layer = TTTKVBLayer(4, 2)
    state = layer.initial_fast_state(1).detached()
    hidden_states = torch.randn(1, 2, 4)
    valid_kwargs = {
        "token_mask": torch.ones(1, 2, dtype=torch.bool),
        "active_mask": torch.ones(1, dtype=torch.bool),
        "temporal_position": torch.zeros(1, dtype=torch.long),
        "create_graph": False,
    }

    with pytest.raises(ValueError, match="hidden_states"):
        layer(hidden_states[0], state, **valid_kwargs)
    with pytest.raises(TypeError, match="token_mask"):
        layer(hidden_states, state, **(valid_kwargs | {"token_mask": torch.ones(1, 2)}))
    with pytest.raises(ValueError, match="active_mask"):
        layer(hidden_states, state, **(valid_kwargs | {"active_mask": torch.ones(2, dtype=torch.bool)}))
    with pytest.raises(TypeError, match="temporal_position"):
        layer(hidden_states, state, **(valid_kwargs | {"temporal_position": torch.zeros(1)}))
    with pytest.raises(ValueError, match="non-negative"):
        layer(hidden_states, state, **(valid_kwargs | {"temporal_position": torch.tensor([-1])}))
    with pytest.raises(TypeError, match="create_graph"):
        layer(hidden_states, state, **(valid_kwargs | {"create_graph": 1}))
    with pytest.raises(ValueError, match="at least one valid token"):
        layer(
            hidden_states,
            state,
            **(valid_kwargs | {"token_mask": torch.zeros(1, 2, dtype=torch.bool)}),
        )
    with pytest.raises(TypeError, match="fc1_weight"):
        layer(hidden_states, replace(state, fc1_weight=state.fc1_weight.bfloat16()), **valid_kwargs)
    with pytest.raises(ValueError, match="fc1_bias"):
        layer(hidden_states, replace(state, fc1_bias=torch.zeros(1, 3)), **valid_kwargs)
    with pytest.raises(ValueError, match="device"):
        layer(
            hidden_states,
            replace(state, fc1_weight=torch.empty(1, 2, 4, device="meta")),
            **valid_kwargs,
        )
    with pytest.raises(TypeError, match="query.weight dtype"):
        layer(hidden_states.bfloat16(), state, **valid_kwargs)


def test_runtime_fast_state_is_not_registered_or_persisted() -> None:
    layer = TTTKVBLayer(4, 3)
    state = layer.initial_fast_state(2)
    parameter_names = set(dict(layer.named_parameters()))
    buffer_names = set(dict(layer.named_buffers()))
    state_dict_names = set(layer.state_dict())

    assert {
        "w0_fc1_weight",
        "w0_fc1_bias",
        "w0_fc2_weight",
        "w0_fc2_bias",
    }.issubset(state_dict_names)
    assert not buffer_names
    assert all("fast_state" not in name for name in parameter_names | buffer_names | state_dict_names)
    parameter_ids = {id(parameter) for parameter in layer.parameters()}
    assert all(id(tensor) not in parameter_ids for tensor in _state_tensors(state))


def test_import_has_no_model_registry_or_component_catalog_side_effect() -> None:
    modes_before = registered_model_types()
    components_before = model_component_specs()

    module = importlib.import_module("enactive.modeling.components.generator_memory.ttt")

    assert registered_model_types() == modes_before
    assert model_component_specs() == components_before
    assert "layerwise" in registered_model_types()
    assert "pi_ttt" not in registered_model_types()
    assert "layerwise" in {component.name for component in model_component_specs()}
    assert not hasattr(module, "MODEL_CLASS")
