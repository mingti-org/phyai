from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from torch import nn

from enactive.modeling.models.common.flow_matching_config import (
    FlowmatchingGeneratorConfig,
)
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.layerwise.action_flow.runtime import generate_memory_policy_action
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import (
    LayerwiseFlowMatchingGenerator,
)
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.components import resolve_generator_core_spec
from enactive.modeling.components.generator_memory.policy import (
    GeneratorPolicyState,
    initial_policy_state,
    validate_policy_state,
)
from enactive.modeling.components.generator_memory.ttt import TTTFastState


class _GeneratorModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.config = SimpleNamespace(initializer_range=0.02)


class _DecoderAdapter:
    supports_fsdp_layer_forward = False

    def layers(self, model):
        return list(model.layers)

    def is_linear_attention_layer(self, layer):
        del layer
        return False


def _flow() -> LayerwiseFlowMatchingGenerator:
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=2,
            action_horizon=3,
            max_state_dim=2,
            generator_hidden_size=4,
            generator_attention_layout="full",
            state_input_mode="gen",
        )
    )
    flow.generator_model = _GeneratorModel()
    flow.generator_hidden_size = 4
    flow.state_proj = nn.Linear(2, 4)
    flow.action_in_proj = nn.Linear(2, 4)
    flow.__dict__["_und_model"] = nn.Identity()
    flow.__dict__["_decoder_adapter"] = _DecoderAdapter()
    flow.configure_generator_memory(
        {
                    "type": "ttt",
        "fast_hidden_size": 3,
            "num_register_tokens": 16,
            "inner_base_lr": 0.1,
                "rope_theta": 10000.0,
            "gate_init": 0.001,
            }
    )
    return flow


class _GeneratorHarness(nn.Module):
    def __init__(self, flow: LayerwiseFlowMatchingGenerator) -> None:
        super().__init__()
        self.flow_model = flow

    def initial_fast_state(self, batch_size: int, *, device=None):
        return self.flow_model.initial_fast_state(
            batch_size,
            device=device,
        )


def _model() -> LayerwiseModel:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    model.generator = _GeneratorHarness(_flow())
    return model


def _offset_fast_state(
    state: GeneratorMemoryState,
    offset: float,
) -> GeneratorMemoryState:
    return GeneratorMemoryState(
        tuple(
            TTTFastState(
                fc1_weight=layer.fc1_weight + offset,
                fc1_bias=layer.fc1_bias + offset,
                fc2_weight=layer.fc2_weight + offset,
                fc2_bias=layer.fc2_bias + offset,
            )
            for layer in state.layers
        )
    )


def test_policy_state_initialization_is_explicit_strict_and_not_persistent() -> None:
    model = _model()
    state = initial_policy_state(model, 2, device="cpu")

    assert isinstance(state, GeneratorPolicyState)
    assert validate_policy_state(model, state) == 2
    assert state.temporal_position.dtype == torch.int64
    assert state.temporal_position.tolist() == [0, 0]
    assert state.observation_sequence == 0
    assert len(state.memory_state.layers) == 2
    assert all(
        tensor.dtype == torch.float32
        for layer in state.memory_state.layers
        for tensor in (
            layer.fc1_weight,
            layer.fc1_bias,
            layer.fc2_weight,
            layer.fc2_bias,
        )
    )
    assert all(
        not tensor.requires_grad and tensor.grad_fn is None
        for layer in state.memory_state.layers
        for tensor in (
            layer.fc1_weight,
            layer.fc1_bias,
            layer.fc2_weight,
            layer.fc2_bias,
        )
    )
    assert all("policy_state" not in key for key in model.state_dict())

    with pytest.raises(TypeError, match="GeneratorPolicyState"):
        validate_policy_state(model, object())
    with pytest.raises(TypeError, match="torch.int64"):
        validate_policy_state(
            model,
            GeneratorPolicyState(
                state.memory_state,
                state.temporal_position.to(torch.int32),
                0,
            ),
        )
    with pytest.raises(ValueError, match=r"shape \[B\]"):
        validate_policy_state(
            model,
            GeneratorPolicyState(
                state.memory_state,
                state.temporal_position[:, None],
                0,
            ),
        )
    with pytest.raises(TypeError, match="non-negative integer"):
        validate_policy_state(
            model,
            GeneratorPolicyState(
                state.memory_state,
                state.temporal_position,
                True,
            ),
        )
    wrong_device_state = GeneratorMemoryState(
        tuple(
            TTTFastState(
                fc1_weight=layer.fc1_weight.to("meta"),
                fc1_bias=layer.fc1_bias.to("meta"),
                fc2_weight=layer.fc2_weight.to("meta"),
                fc2_bias=layer.fc2_bias.to("meta"),
            )
            for layer in state.memory_state.layers
        )
    )
    with pytest.raises(TypeError, match="FP32 on cpu"):
        validate_policy_state(
            model,
            GeneratorPolicyState(
                wrong_device_state,
                state.temporal_position,
                0,
            ),
        )
    grad_layer = state.memory_state.layers[0]
    grad_state = GeneratorMemoryState(
        (
            TTTFastState(
                fc1_weight=grad_layer.fc1_weight.detach().requires_grad_(True),
                fc1_bias=grad_layer.fc1_bias,
                fc2_weight=grad_layer.fc2_weight,
                fc2_bias=grad_layer.fc2_bias,
            ),
            *state.memory_state.layers[1:],
        )
    )
    with pytest.raises(ValueError, match="must be detached"):
        validate_policy_state(
            model,
            GeneratorPolicyState(
                grad_state,
                state.temporal_position,
                0,
            ),
        )


@pytest.mark.parametrize(
    ("requested_action_dim", "expected_action_dim"),
    ((None, 4), (1, 1)),
)
def test_policy_runtime_passes_resolved_valid_action_dim_to_generator(
    monkeypatch,
    requested_action_dim,
    expected_action_dim,
) -> None:
    captured = {}

    def fake_generate(model, understander_condition, *, generator_call_kwargs, **kwargs):
        del model, understander_condition
        captured["generator_call_kwargs"] = generator_call_kwargs
        captured["kwargs"] = kwargs
        return {"action_pred": torch.zeros(1, 3, expected_action_dim)}

    monkeypatch.setattr(
        "enactive.modeling.models.layerwise.action_flow.runtime.generate_mot_policy_action",
        fake_generate,
    )
    model = SimpleNamespace(resolve_action_dim=lambda: 4)
    kwargs = {
        "memory_state": object(),
        "memory_active_mask": torch.ones(1, dtype=torch.bool),
        "memory_temporal_position": torch.zeros(1, dtype=torch.long),
    }
    if requested_action_dim is not None:
        kwargs["action_dim"] = requested_action_dim

    generate_memory_policy_action(model, object(), **kwargs)

    assert (
        captured["generator_call_kwargs"]["memory_valid_action_dim"]
        == expected_action_dim
    )
    assert captured["kwargs"].get("action_dim") == requested_action_dim


def test_model_get_action_advances_only_the_returned_candidate(
    monkeypatch,
) -> None:
    model = _model()
    initial = model.initial_policy_state(1, device="cpu")
    initial_values = tuple(
        tensor.clone()
        for layer in initial.memory_state.layers
        for tensor in (
            layer.fc1_weight,
            layer.fc1_bias,
            layer.fc2_weight,
            layer.fc2_bias,
        )
    )
    calls = []

    def fake_base_get_action(self, *args, **kwargs):
        del self, args
        calls.append(
            {
                "fast_state": kwargs["memory_state"],
                "position": kwargs["memory_temporal_position"].clone(),
                "active": kwargs["memory_active_mask"].clone(),
                "memory_bypass": kwargs["memory_bypass"],
                "num_inference_steps": kwargs.get("num_inference_steps"),
            }
        )
        candidate = (
            kwargs["memory_state"] if kwargs["memory_bypass"] else _offset_fast_state(kwargs["memory_state"], 1.0)
        )
        return {
            "action_pred": torch.zeros(1, 3, 2),
            "memory_state": candidate,
            "valid": True,
        }

    monkeypatch.setattr(EnactiveBase, "get_action", fake_base_get_action)

    first = model.get_action(
        input_ids=torch.ones(1, 1, dtype=torch.long),
        policy_state=initial,
        num_inference_steps=3,
    )
    second = model.get_action(
        input_ids=torch.ones(1, 1, dtype=torch.long),
        policy_state=first["policy_state"],
        num_inference_steps=9,
    )

    assert calls[0]["position"].tolist() == [0]
    assert calls[1]["position"].tolist() == [1]
    assert calls[0]["active"].tolist() == [True]
    assert calls[0]["num_inference_steps"] == 3
    assert calls[1]["num_inference_steps"] == 9
    assert first["policy_state"].temporal_position.tolist() == [1]
    assert second["policy_state"].temporal_position.tolist() == [2]
    assert first["policy_state"].observation_sequence == 1
    assert second["policy_state"].observation_sequence == 2
    assert "memory_state" not in first

    current_values = tuple(
        tensor
        for layer in initial.memory_state.layers
        for tensor in (
            layer.fc1_weight,
            layer.fc1_bias,
            layer.fc2_weight,
            layer.fc2_bias,
        )
    )
    for before, after in zip(initial_values, current_values, strict=True):
        torch.testing.assert_close(before, after)


def test_invalid_action_does_not_advance_and_bypass_keeps_fast_weights(
    monkeypatch,
) -> None:
    model = _model()
    initial = model.initial_policy_state(1, device="cpu")

    def invalid_base_get_action(self, *args, **kwargs):
        del self, args, kwargs
        return {"action_pred": torch.zeros(1, 3, 2), "valid": False}

    monkeypatch.setattr(EnactiveBase, "get_action", invalid_base_get_action)
    invalid = model.get_action(
        input_ids=torch.ones(1, 1, dtype=torch.long),
        policy_state=initial,
    )
    assert invalid["policy_state"] is initial
    assert invalid["policy_state"].observation_sequence == 0

    def bypass_base_get_action(self, *args, **kwargs):
        del self, args
        assert kwargs["memory_bypass"] is True
        return {
            "action_pred": torch.zeros(1, 3, 2),
            "memory_state": kwargs["memory_state"],
            "valid": True,
        }

    monkeypatch.setattr(EnactiveBase, "get_action", bypass_base_get_action)
    bypass = model.get_action(
        input_ids=torch.ones(1, 1, dtype=torch.long),
        policy_state=initial,
        memory_bypass=True,
    )["policy_state"]
    assert bypass is not initial
    assert bypass.temporal_position.tolist() == [1]
    assert bypass.observation_sequence == 1
    for old_layer, new_layer in zip(
        initial.memory_state.layers,
        bypass.memory_state.layers,
        strict=True,
    ):
        torch.testing.assert_close(
            old_layer.fc1_weight,
            new_layer.fc1_weight,
        )


def test_public_get_action_runs_common_condition_flow_with_policy_state(
    monkeypatch,
) -> None:
    model = _model()
    initial = model.initial_policy_state(1, device="cpu")
    calls = {}

    def build_condition(self, inputs):
        del self
        calls["condition"] = inputs
        return {
            "understander_condition": torch.ones(1, 2, 4),
            "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
            "raw_text": "continue",
            "raw_texts": ["continue"],
            "matched_text": None,
            "matched_texts": [None],
        }

    def generate_action(self, **inputs):
        del self
        calls["generator"] = inputs
        return {
            "action_pred": torch.zeros(1, 16, 4),
            "memory_state": _offset_fast_state(
                inputs["memory_state"],
                0.25,
            ),
        }

    monkeypatch.setattr(
        "enactive.modeling.models.layerwise.action_flow.model.build_mot_understander_condition",
        build_condition,
    )
    model.generate_policy_action = MethodType(generate_action, model)
    result = model.get_action(
        input_ids=torch.tensor([[1, 2]], dtype=torch.long),
        attention_mask=torch.ones(1, 2, dtype=torch.long),
        policy_state=initial,
        num_inference_steps=4,
    )

    assert calls["condition"]["input_ids"].tolist() == [[1, 2]]
    assert all(
        name not in calls["condition"]
        for name in (
            "memory_state",
            "memory_active_mask",
            "memory_temporal_position",
            "memory_bypass",
        )
    )
    assert calls["generator"]["memory_state"] is initial.memory_state
    assert calls["generator"]["memory_active_mask"].tolist() == [True]
    assert calls["generator"]["memory_temporal_position"].tolist() == [0]
    assert result["action_pred"].shape == (1, 16, 4)
    assert result["raw_text"] == "continue"
    assert result["valid"] is True
    assert result["policy_state"].temporal_position.tolist() == [1]
    assert result["policy_state"].observation_sequence == 1


def test_model_get_action_requires_policy_state() -> None:
    model = _model()
    with pytest.raises(TypeError, match="policy_state"):
        model.get_action(input_ids=torch.ones(1, 1, dtype=torch.long))
