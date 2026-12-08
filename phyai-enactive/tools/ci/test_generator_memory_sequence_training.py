from __future__ import annotations

from dataclasses import dataclass
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import BatchFeature

from enactive.core.common.trajectory_sequence_collator import TrajectorySequenceCollator
from enactive.modeling.models.common.flow_matching_loss import compute_flow_matching_action_losses
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.components import resolve_generator_core_spec
from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from enactive.modeling.components.generator_memory.ttt import TTTKVBLayer


class _TTTLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(2, 2, bias=False)
        self.key = nn.Linear(2, 2, bias=False)
        self.value = nn.Linear(2, 2, bias=False)
        self.w0_fc1_weight = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
        self.w0_fc1_bias = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        self.w0_fc2_weight = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
        self.w0_fc2_bias = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        self.log_inner_lr = nn.Parameter(torch.zeros(()))
        self.gate = nn.Parameter(torch.zeros(2))

    def _w0_parameters(self):
        return (
            ("w0_fc1_weight", self.w0_fc1_weight),
            ("w0_fc1_bias", self.w0_fc1_bias),
            ("w0_fc2_weight", self.w0_fc2_weight),
            ("w0_fc2_bias", self.w0_fc2_bias),
        )


class _Flow(nn.Module):
    set_trainable_parameters = LayerwiseFlowMatchingGenerator.set_trainable_parameters

    def validate_layout_modules(self):
        pass

    def __init__(self) -> None:
        super().__init__()
        for name in (
            "state_proj", "action_in_proj", "action_time_mlp_in", "action_time_mlp_out",
            "adarms_proj", "adarms_input_proj", "adarms_post_proj", "adarms_final_proj", "action_out_proj",
        ):
            setattr(self, name, None)
        self.slow = nn.Linear(2, 2)
        self.generator_memory = nn.Module()
        self.generator_memory.register_tokens = nn.Parameter(torch.ones(2, 2))
        self.generator_memory.layers = nn.ModuleList([_TTTLayer(), _TTTLayer()])


class _Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_model = _Flow()


def _training_shell() -> LayerwiseModel:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    model.config = SimpleNamespace(visual_memory={"type": "native"})
    model.understander = nn.Linear(2, 2)
    model.generator = _Generator()
    model._validate_training_modules = MethodType(lambda _self: None, model)
    return model


def test_memory_only_trainability_is_an_exact_allowlist_and_optimizer_safe() -> None:
    model = _training_shell()
    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=False,
            tune_bridge=False,
            train_architecture="memory_only",
        )
    )

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected = {"generator.flow_model.generator_memory.register_tokens"}
    for layer_index in range(2):
        prefix = f"generator.flow_model.generator_memory.layers.{layer_index}"
        expected.update(
            {
                f"{prefix}.query.weight",
                f"{prefix}.key.weight",
                f"{prefix}.value.weight",
                f"{prefix}.w0_fc1_weight",
                f"{prefix}.w0_fc1_bias",
                f"{prefix}.w0_fc2_weight",
                f"{prefix}.w0_fc2_bias",
                f"{prefix}.log_inner_lr",
                f"{prefix}.gate",
            }
        )
    assert trainable == expected

    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1.0e-2,
    )
    loss = sum(parameter.float().sum() for parameter in model.parameters() if parameter.requires_grad)
    loss.backward()
    optimizer.step()

    for name, parameter in model.named_parameters():
        if name in expected:
            assert not torch.equal(parameter.detach(), before[name])
        else:
            assert torch.equal(parameter.detach(), before[name])


def test_full_joint_trainability_updates_action_expert_and_ttt_with_one_optimizer() -> None:
    model = _training_shell()
    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=True,
            tune_bridge=False,
            train_architecture="full",
        )
    )

    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected = {name for name, _parameter in model.named_parameters() if name.startswith("generator.")}
    assert trainable == expected

    action_expert = model.generator.flow_model.slow.weight
    ttt_layer = model.generator.flow_model.generator_memory.layers[0].query.weight
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith(("understander.", "bridge."))
    }
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=2.0e-6,
    )
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == 2.0e-6

    loss = action_expert.float().square().mean() + ttt_layer.float().square().mean()
    loss.backward()
    assert action_expert.grad is not None and torch.count_nonzero(action_expert.grad)
    assert ttt_layer.grad is not None and torch.count_nonzero(ttt_layer.grad)
    action_before = action_expert.detach().clone()
    ttt_before = ttt_layer.detach().clone()
    optimizer.step()

    assert not torch.equal(action_expert.detach(), action_before)
    assert not torch.equal(ttt_layer.detach(), ttt_before)
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            assert torch.equal(parameter.detach(), frozen_before[name])


def test_memory_only_rejects_full_model_tuning() -> None:
    model = _training_shell()
    with pytest.raises(ValueError, match="requires tune_vlm=false"):
        model.configure_training(
            ModelTrainingPolicy(
                tune_understander=True,
                tune_generator=False,
                tune_bridge=False,
                train_architecture="memory_only",
            )
        )


def test_flow_loss_sample_mask_does_not_mutate_action_input_supervision() -> None:
    pred = torch.zeros(2, 2, 4)
    pred[0] = 10.0
    target = torch.zeros_like(pred)
    action_mask = torch.ones_like(pred, dtype=torch.bool)
    action_mask_before = action_mask.clone()

    outputs, _, _ = compute_flow_matching_action_losses(
        pred_velocity=pred,
        target_velocity=target,
        action_mask=action_mask,
        config=SimpleNamespace(),
        trajectory_mode="relative",
        use_aux_abs_loss=False,
        noisy_trajectory=torch.zeros_like(pred),
        clean_actions=torch.ones_like(pred),
        t=torch.ones(2, 1, 1),
        supervision_sample_mask=torch.tensor([False, True]),
    )

    assert outputs["loss"].item() == 0.0
    assert torch.equal(action_mask, action_mask_before)


@dataclass(frozen=True)
class _FastState:
    value: torch.Tensor
    detach_count: int = 0

    def detached(self) -> _FastState:
        return _FastState(self.value.detach(), self.detach_count + 1)


def _sequence_step(batch_size: int, target: float) -> dict:
    return {"action_input": BatchFeature({"action": torch.full((batch_size, 1, 1), target)})}


def _run_sequence_adapter(model: LayerwiseModel, **inputs):
    def forward_step(step_inputs):
        outputs = model(**step_inputs)
        return outputs["loss"], outputs

    def backward_fragment(loss, *, final_fragment):
        del final_fragment
        loss.backward()
        return loss.detach()

    return EpisodeSequenceBackwardAdapter()(
        model=model,
        inputs=inputs,
        forward_step=forward_step,
        backward_fragment=backward_fragment,
    )


def test_sequence_backward_reaches_joint_action_expert_and_ttt_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    model.action_expert = nn.Parameter(torch.tensor(0.5))
    model.ttt_slow_weight = nn.Parameter(torch.tensor(0.25))
    model.initial_fast_state = MethodType(
        lambda _self, batch_size, device=None: _FastState(torch.zeros(batch_size, device=device)),
        model,
    )

    def fake_single_forward(
        _self,
        *,
        action_input,
        memory_state,
        memory_active_mask,
        action_loss_sample_mask,
        **_kwargs,
    ):
        if memory_state is None:
            memory_state = _self.initial_fast_state(memory_active_mask.shape[0], device=memory_active_mask.device)
        candidate = _FastState(
            memory_state.value + _self.ttt_slow_weight * memory_active_mask.float(),
            memory_state.detach_count,
        )
        prediction = _self.action_expert * candidate.value
        target = action_input.action[:, 0, 0]
        mask = action_loss_sample_mask.float()
        per_row = (prediction - target).square()
        loss = (per_row * mask).sum() / mask.sum().clamp_min(1.0)
        return {"loss": loss, "loss_action": loss, "loss_action_per_sample": per_row, "memory_state": candidate}

    monkeypatch.setattr(ActionFlowCore, "forward", staticmethod(fake_single_forward))
    mask = torch.ones(1, 2, dtype=torch.bool)
    _run_sequence_adapter(
        model,
        sequence_steps=[_sequence_step(1, 1.0), _sequence_step(1, 1.0)],
        step_mask=mask,
        action_loss_mask=mask.clone(),
        sequence_tbptt_segment_length=2,
        compute_lm_loss=False,
    )

    assert model.action_expert.grad is not None
    assert torch.count_nonzero(model.action_expert.grad)
    assert model.ttt_slow_weight.grad is not None
    assert torch.count_nonzero(model.ttt_slow_weight.grad)


def test_temporal_forward_carries_state_masks_padding_and_detaches_tbptt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    model.write = nn.Parameter(torch.tensor(0.25))
    model.initial_fast_state = MethodType(
        lambda _self, batch_size, device=None: _FastState(torch.zeros(batch_size, device=device)),
        model,
    )
    calls: list[dict] = []

    def fake_single_forward(
        _self,
        *,
        action_input,
        memory_state,
        memory_active_mask,
        memory_temporal_position,
        action_loss_sample_mask,
        noise,
        time,
        **_kwargs,
    ):
        if memory_state is None:
            memory_state = _self.initial_fast_state(memory_active_mask.shape[0], device=memory_active_mask.device)
        candidate = _FastState(
            memory_state.value + model.write * memory_active_mask.float(),
            memory_state.detach_count,
        )
        target = action_input.action[:, 0, 0]
        per_row = (candidate.value - target).square()
        mask = action_loss_sample_mask.float()
        loss = (per_row * mask).sum() / mask.sum().clamp_min(1.0)
        calls.append(
            {
                "position": memory_temporal_position.detach().clone(),
                "active": memory_active_mask.detach().clone(),
                "noise": noise.detach().clone(),
                "time": time.detach().clone(),
            }
        )
        return {"loss": loss, "loss_action": loss, "loss_action_per_sample": per_row, "memory_state": candidate}

    monkeypatch.setattr(ActionFlowCore, "forward", staticmethod(fake_single_forward))
    step_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 0]],
        dtype=torch.bool,
    )
    noise = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1, 1)
    time = torch.arange(16, dtype=torch.float32).reshape(2, 8)

    outputs = _run_sequence_adapter(
        model,
        sequence_steps=[_sequence_step(2, float(index)) for index in range(8)],
        step_mask=step_mask,
        action_loss_mask=step_mask.clone(),
        sequence_tbptt_segment_length=2,
        sequence_noise=noise,
        sequence_time=time,
        compute_lm_loss=False,
    )
    assert len(calls) == 8
    assert [call["position"].tolist() for call in calls] == [
        [0, 0],
        [1, 1],
        [2, 2],
        [3, 3],
        [4, 4],
        [5, 5],
        [6, 6],
        [7, 7],
    ]
    assert [call["noise"].flatten().tolist() for call in calls] == [
        [0.0, 8.0],
        [1.0, 9.0],
        [2.0, 10.0],
        [3.0, 11.0],
        [4.0, 12.0],
        [5.0, 13.0],
        [6.0, 14.0],
        [7.0, 15.0],
    ]
    assert outputs["memory_state"].value.tolist() == [2.0, 1.75]
    assert outputs["memory_state"].detach_count == 4
    assert outputs["metric_trajectory_batch"].item() == 2
    assert outputs["metric_environment_timesteps"].item() == 15
    assert model.write.grad is not None
    assert torch.isfinite(model.write.grad)


def test_temporal_forward_isolates_rows_and_padding_carrier_from_state_and_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(history: list[torch.Tensor], targets: list[torch.Tensor]):
        model = object.__new__(LayerwiseModel)
        nn.Module.__init__(model)
        model._execution = ActionFlowCore()
        model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
        model.dummy = nn.Parameter(torch.zeros(()))
        model.initial_fast_state = MethodType(
            lambda _self, batch_size, device=None: _FastState(torch.zeros(batch_size, device=device)),
            model,
        )
        per_row_losses: list[torch.Tensor] = []

        def fake_single_forward(
            _self,
            *,
            action_input,
            history_delta,
            memory_state,
            memory_active_mask,
            action_loss_sample_mask,
            **_kwargs,
        ):
            if memory_state is None:
                memory_state = _self.initial_fast_state(memory_active_mask.shape[0], device=memory_active_mask.device)
            candidate = _FastState(
                memory_state.value + history_delta * memory_active_mask.float(),
                memory_state.detach_count,
            )
            per_row = (candidate.value - action_input.action[:, 0, 0]).square()
            per_row_losses.append(per_row.detach().clone())
            mask = action_loss_sample_mask.float()
            loss = (per_row * mask).sum() / mask.sum().clamp_min(1.0)
            return {"loss": loss, "loss_action": loss, "loss_action_per_sample": per_row, "memory_state": candidate}

        monkeypatch.setattr(ActionFlowCore, "forward", staticmethod(fake_single_forward))
        step_mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
        outputs = _run_sequence_adapter(
            model,
            sequence_steps=[
                {
                    "action_input": BatchFeature({"action": target[:, None, None]}),
                    "history_delta": delta,
                }
                for delta, target in zip(history, targets, strict=True)
            ],
            step_mask=step_mask,
            action_loss_mask=step_mask.clone(),
            sequence_tbptt_segment_length=2,
            compute_lm_loss=False,
        )
        return outputs, per_row_losses

    baseline, baseline_per_row = run(
        [torch.tensor([1.0, 3.0]), torch.tensor([2.0, 99.0])],
        [torch.tensor([0.0, 0.0]), torch.tensor([0.0, 999.0])],
    )
    changed, changed_per_row = run(
        [torch.tensor([9.0, 3.0]), torch.tensor([8.0, -999.0])],
        [torch.tensor([7.0, 0.0]), torch.tensor([4.0, -777.0])],
    )

    assert baseline["loss"].item() == pytest.approx(19.0 / 3.0)
    assert baseline["memory_state"].value[1].item() == 3.0
    assert changed["memory_state"].value[1].item() == 3.0
    assert baseline_per_row[0][1].item() == changed_per_row[0][1].item() == 9.0

    carrier_only_changed, _ = run(
        [torch.tensor([1.0, 3.0]), torch.tensor([2.0, -12345.0])],
        [torch.tensor([0.0, 0.0]), torch.tensor([0.0, 54321.0])],
    )
    torch.testing.assert_close(carrier_only_changed["loss"], baseline["loss"])
    torch.testing.assert_close(
        carrier_only_changed["memory_state"].value,
        baseline["memory_state"].value,
    )


def test_temporal_forward_tbptt_keeps_values_and_cuts_only_prior_segment_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_single_forward(
        _self,
        *,
        action_input,
        memory_state,
        memory_active_mask,
        memory_temporal_position,
        action_loss_sample_mask,
        **_kwargs,
    ):
        del action_input
        timestep = int(memory_temporal_position[0].item())
        if memory_state is None:
            memory_state = _self.initial_fast_state(memory_active_mask.shape[0], device=memory_active_mask.device)
        candidate = _FastState(
            memory_state.value + _self.writes[timestep] * memory_active_mask.float(),
            memory_state.detach_count,
        )
        per_row = candidate.value.square() if timestep == 1 else candidate.value * 0.0
        mask = action_loss_sample_mask.float()
        loss = (per_row * mask).sum() / mask.sum().clamp_min(1.0)
        return {"loss": loss, "loss_action": loss, "loss_action_per_sample": per_row, "memory_state": candidate}

    monkeypatch.setattr(ActionFlowCore, "forward", staticmethod(fake_single_forward))

    def run(segment_length: int):
        model = object.__new__(LayerwiseModel)
        nn.Module.__init__(model)
        model._execution = ActionFlowCore()
        model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
        model.writes = nn.ParameterList([nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(2.0))])
        model.initial_fast_state = MethodType(
            lambda _self, batch_size, device=None: _FastState(torch.zeros(batch_size, device=device)),
            model,
        )
        mask = torch.ones(1, 2, dtype=torch.bool)
        outputs = _run_sequence_adapter(
            model,
            sequence_steps=[_sequence_step(1, 0.0), _sequence_step(1, 0.0)],
            step_mask=mask,
            action_loss_mask=mask.clone(),
            sequence_tbptt_segment_length=segment_length,
            compute_lm_loss=False,
        )
        return model, outputs

    connected_model, connected = run(2)
    detached_model, detached = run(1)

    torch.testing.assert_close(
        connected["memory_state"].value,
        detached["memory_state"].value,
    )
    assert connected_model.writes[0].grad is not None
    assert torch.count_nonzero(connected_model.writes[0].grad)
    assert detached_model.writes[0].grad is not None
    assert torch.count_nonzero(detached_model.writes[0].grad) == 0
    assert detached_model.writes[1].grad is not None
    assert torch.count_nonzero(detached_model.writes[1].grad)


def test_sequence_noise_and_time_reject_missing_or_misaligned_timestep_axes() -> None:
    with pytest.raises(ValueError, match="contain 2 timesteps"):
        EpisodeSequenceBackwardAdapter._sequence_value([torch.zeros(1)], 0, sequence_length=2)
    with pytest.raises(TypeError, match="timestep axis"):
        EpisodeSequenceBackwardAdapter._sequence_value(torch.zeros(2), 0, sequence_length=2)
    with pytest.raises(ValueError, match="timestep axis must be 2"):
        EpisodeSequenceBackwardAdapter._sequence_value(torch.zeros(1, 3, 1), 0, sequence_length=2)


def test_temporal_forward_rejects_mixed_payload_and_strict_noise_time_contracts() -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    mask = torch.ones(2, 2, dtype=torch.bool)
    base = {
        "sequence_steps": [_sequence_step(2, 0.0), _sequence_step(2, 1.0)],
        "step_mask": mask,
        "action_loss_mask": mask.clone(),
        "sequence_tbptt_segment_length": 2,
        "compute_lm_loss": False,
    }

    with pytest.raises(TypeError, match="top-level single-step payloads.*action_input"):
        _run_sequence_adapter(model, **base, action_input=BatchFeature({"action": torch.zeros(2, 1, 1)}))
    with pytest.raises(ValueError, match=r"sequence_noise must have shape \(2, 2, 1, 1\)"):
        _run_sequence_adapter(model, **base, sequence_noise=torch.zeros(1, 2, 1, 1))
    with pytest.raises(TypeError, match="sequence_noise.*floating dtype"):
        _run_sequence_adapter(model, **base, sequence_noise=torch.zeros(2, 2, 1, 1, dtype=torch.long))
    with pytest.raises(ValueError, match=r"sequence_time must have shape \(2, 2\)"):
        _run_sequence_adapter(model, **base, sequence_time=torch.zeros(2, 2, 1))
    with pytest.raises(TypeError, match="sequence_time.*floating dtype"):
        _run_sequence_adapter(model, **base, sequence_time=torch.zeros(2, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="action device"):
        _run_sequence_adapter(model, **base, sequence_noise=torch.zeros(2, 2, 1, 1, device="meta"))

    mismatched_steps = [_sequence_step(2, 0.0), _sequence_step(1, 1.0)]
    with pytest.raises(ValueError, match="action shape must be"):
        _run_sequence_adapter(model, **{**base, "sequence_steps": mismatched_steps})


def test_fast_state_is_not_a_parameter_buffer_or_optimizer_state() -> None:
    layer = TTTKVBLayer(4, 3).to(dtype=torch.bfloat16)
    fast_state = layer.initial_fast_state(2)
    fast_tensors = {
        id(fast_state.fc1_weight),
        id(fast_state.fc1_bias),
        id(fast_state.fc2_weight),
        id(fast_state.fc2_bias),
    }
    parameters = tuple(layer.parameters())
    parameter_set = set(parameters)
    assert fast_tensors.isdisjoint({id(parameter) for parameter in parameters})
    assert fast_tensors.isdisjoint({id(buffer) for buffer in layer.buffers()})

    optimizer = torch.optim.AdamW(parameters, lr=1.0e-3)
    result = layer(
        torch.randn(2, 2, 4, dtype=torch.bfloat16),
        fast_state,
        token_mask=torch.ones(2, 2, dtype=torch.bool),
        active_mask=torch.ones(2, dtype=torch.bool),
        temporal_position=torch.zeros(2, dtype=torch.long),
        create_graph=True,
    )
    result.hidden_states.float().square().mean().backward()
    optimizer.step()

    assert set(optimizer.state).issubset(parameter_set)
    assert all("fast_state" not in key for key in layer.state_dict())


def test_action_flow_memory_wraps_only_the_trajectory_sequence_contract() -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    collator = model.wrap_training_collator(
        base_collator=lambda features: {"sample_meta": features},
        collation_contract="trajectory_sequence",
        sequence_tbptt_segment_length=8,
    )
    assert isinstance(collator, TrajectorySequenceCollator)

    with pytest.raises(ValueError, match="requires trajectory_sequence"):
        model.wrap_training_collator(
            base_collator=lambda features: features,
            collation_contract="other",
            sequence_tbptt_segment_length=8,
        )
