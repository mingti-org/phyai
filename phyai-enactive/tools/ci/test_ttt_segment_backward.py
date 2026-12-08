from __future__ import annotations

import weakref
from dataclasses import dataclass
from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
import torch
from accelerate.utils import DistributedType
from torch import nn
from transformers import BatchFeature, TrainingArguments

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.layerwise.components import resolve_generator_core_spec
from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from enactive.training.sft.vla_trainer import VLACoTrainer


@dataclass(frozen=True)
class _State:
    value: torch.Tensor

    def detached(self) -> _State:
        return _State(self.value.detach())


class _SavedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, saved_refs):
        saved = value.detach().clone()
        saved_refs.append(weakref.ref(saved))
        ctx.save_for_backward(saved)
        return value.square()

    @staticmethod
    def backward(ctx, grad_output):
        (saved,) = ctx.saved_tensors
        return grad_output * 2.0 * saved, None


def _model_shell(weight: float = 0.4) -> LayerwiseModel:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    model.weight = nn.Parameter(torch.tensor(weight))
    model.initial_fast_state = MethodType(
        lambda _self, batch_size, device=None: _State(torch.zeros(batch_size, device=device)),
        model,
    )
    return model


def _query_batch(*, valid_lengths: tuple[int, ...], sequence_length: int, segment_length: int) -> dict:
    batch_size = len(valid_lengths)
    step_mask = torch.stack(
        [torch.arange(sequence_length) < valid_length for valid_length in valid_lengths]
    )
    return {
        "sequence_steps": [
            {
                "action_input": BatchFeature(
                    {"action": torch.full((batch_size, 1, 1), float(timestep + 1))}
                )
            }
            for timestep in range(sequence_length)
        ],
        "step_mask": step_mask,
        "action_loss_mask": step_mask.clone(),
        "sequence_tbptt_segment_length": segment_length,
        "compute_lm_loss": False,
        "run_generator": True,
    }


def _run_adapter(model: LayerwiseModel, batch: dict):
    events: list[tuple[str, int | bool]] = []
    saved_refs: list[weakref.ReferenceType] = []

    def forward_step(step_inputs):
        timestep = int(step_inputs["memory_temporal_position"].max().item())
        if timestep == 2:
            events.append(("released", all(reference() is None for reference in saved_refs)))
            saved_refs.clear()
        state = step_inputs["memory_state"]
        active = step_inputs["memory_active_mask"].float()
        if state is None:
            state = model.initial_fast_state(active.shape[0], device=active.device)
        candidate = _State(state.value + model.weight * active)
        target = step_inputs["action_input"].action[:, 0, 0]
        query_mask = step_inputs["action_loss_sample_mask"].float()
        per_row = _SavedSquare.apply(candidate.value - target, saved_refs)
        loss = (per_row * query_mask).sum() / query_mask.sum().clamp_min(1.0)
        events.append(("forward", timestep))
        outputs = {"loss": loss, "loss_action": loss, "loss_action_per_sample": per_row, "memory_state": candidate}
        return loss, outputs

    def backward_fragment(loss, *, final_fragment):
        events.append(("backward", final_fragment))
        loss.backward()
        return loss.detach()

    outputs = EpisodeSequenceBackwardAdapter()(
        model=model,
        inputs=batch,
        forward_step=forward_step,
        backward_fragment=backward_fragment,
    )
    return outputs, events


@pytest.mark.parametrize(
    "sequence_length,segment_length,expected_fragments",
    [(128, 8, 16), (5, 2, 3), (2, 8, 1), (1, 1, 1)],
)
def test_tbptt_processes_every_step_and_backwards_the_short_tail(
    sequence_length, segment_length, expected_fragments,
) -> None:
    model = _model_shell()
    batch = _query_batch(
        valid_lengths=(sequence_length,),
        sequence_length=sequence_length,
        segment_length=segment_length,
    )
    outputs, events = _run_adapter(model, batch)
    assert [value for event, value in events if event == "forward"] == list(range(sequence_length))
    flags = [value for event, value in events if event == "backward"]
    assert flags == [False] * (expected_fragments - 1) + [True]
    assert outputs["metric_backward_fragments"].item() == expected_fragments
    assert outputs["sequence_valid_count"].item() == sequence_length
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)
    torch.testing.assert_close(
        outputs["memory_state"].value, torch.tensor([0.4 * sequence_length]),
    )


def test_fragment_backward_is_immediate_and_uses_valid_timestep_denominator() -> None:
    model = _model_shell()
    batch = _query_batch(valid_lengths=(3, 2), sequence_length=3, segment_length=2)
    outputs, events = _run_adapter(model, batch)

    reference_weight = torch.tensor(0.4, requires_grad=True)
    state = torch.zeros(2)
    numerator = torch.zeros(())
    for timestep in range(3):
        active = batch["step_mask"][:, timestep].float()
        state = state + reference_weight * active
        target = batch["sequence_steps"][timestep]["action_input"].action[:, 0, 0]
        query = batch["action_loss_mask"][:, timestep].float()
        per_step = ((state - target).square() * query).sum() / query.sum().clamp_min(1.0)
        numerator = numerator + per_step * query.sum()
        if timestep == 1:
            state = state.detach()
    reference_loss = numerator / batch["action_loss_mask"].sum()
    reference_loss.backward()

    assert events == [
        ("forward", 0),
        ("forward", 1),
        ("backward", False),
        ("released", True),
        ("forward", 2),
        ("backward", True),
    ]
    torch.testing.assert_close(outputs["loss"], reference_loss.detach())
    torch.testing.assert_close(model.weight.grad, reference_weight.grad)
    assert outputs["metric_backward_fragments"].item() == 2


def test_inactive_tail_still_executes_forward_and_connected_backward() -> None:
    model = _model_shell()
    batch = _query_batch(valid_lengths=(2, 2), sequence_length=4, segment_length=2)
    outputs, events = _run_adapter(model, batch)

    assert events == [
        ("forward", 0),
        ("forward", 1),
        ("backward", False),
        ("released", True),
        ("forward", 2),
        ("released", False),
        ("forward", 2),
        ("backward", True),
    ]
    assert outputs["metric_backward_fragments"].item() == 2
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)


class _DeepSpeedBackward:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def backward(self, loss, *, sync_gradients, **kwargs):
        self.calls.append(
            {
                "loss": loss.detach().clone(),
                "sync_gradients": sync_gradients,
                "kwargs": kwargs,
            }
        )


def test_deepspeed_boundary_is_false_until_outer_final_fragment(tmp_path) -> None:
    trainer = VLACoTrainer(
        model=_LossModel(),
        args=TrainingArguments(output_dir=tmp_path, report_to=[], use_cpu=True),
        training_step_adapter=_OneFragmentAdapter(),
    )
    wrapped = _DeepSpeedBackward()
    trainer.accelerator = SimpleNamespace(
        distributed_type=DistributedType.DEEPSPEED,
        num_processes=1,
        sync_gradients=True,
        deepspeed_engine_wrapped=wrapped,
    )
    trainer._prepare_context_parallel_inputs = lambda model, inputs: (nullcontext, inputs)
    trainer._prepare_inputs = lambda inputs: inputs
    trainer._model_inputs = lambda inputs, **kwargs: inputs
    trainer._training_diagnostics = SimpleNamespace(prepare_grad_coverage_hooks=lambda model: None)

    def adapter(*, backward_fragment, **kwargs):
        backward_fragment(torch.tensor(6.0, requires_grad=True), final_fragment=False)
        backward_fragment(torch.tensor(10.0, requires_grad=True), final_fragment=True)
        return {"loss": torch.tensor(16.0)}

    adapter.is_episode_sequence = True
    trainer.training_step_adapter = adapter
    result, _, _, _ = trainer._training_step_with_adapter(
        trainer.model, {"sequence_global_valid_count": 1},
    )
    assert [call["sync_gradients"] for call in wrapped.calls] == [False, True]
    # Episode loss is already divided by the global update count. ZeRO must
    # not divide it again by gradient accumulation.
    assert [call["loss"].item() for call in wrapped.calls] == [6.0, 10.0]
    assert all(call["kwargs"] == {"scale_wrt_gas": False} for call in wrapped.calls)
    assert result.item() == 16.0


def test_adapter_and_gradient_router_are_mutually_exclusive(tmp_path) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        VLACoTrainer(
            model=nn.Linear(1, 1),
            args=TrainingArguments(output_dir=tmp_path, report_to=[], use_cpu=True),
            training_step_adapter=EpisodeSequenceBackwardAdapter(),
            gradient_router=object(),
        )


class _LossModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, value):
        loss = self.weight * value.float().mean()
        return {"loss": loss, "loss_action": loss}


class _OneFragmentAdapter:
    is_episode_sequence = True
    def __init__(self) -> None:
        self.inputs = None

    def __call__(self, *, model, inputs, forward_step, backward_fragment, **kwargs):
        del model
        self.inputs = inputs
        loss, outputs = forward_step({"value": inputs["value"]})
        backward_fragment(loss, final_fragment=True)
        return outputs


def test_trainer_prepares_complete_adapter_batch_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    model = _LossModel()
    adapter = _OneFragmentAdapter()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=tmp_path, report_to=[], use_cpu=True),
        training_step_adapter=adapter,
        filter_forward_inputs=True,
    )
    trainer.current_gradient_accumulation_steps = 1
    prepare_calls = 0
    original_prepare = trainer._prepare_inputs

    def counted_prepare(inputs):
        nonlocal prepare_calls
        prepare_calls += 1
        return original_prepare(inputs)

    trainer._prepare_inputs = counted_prepare
    loss = trainer.training_step(
        model,
        {"value": torch.tensor([3.0]), "adapter_owned": torch.tensor([7.0]), "sequence_global_valid_count": 1},
    )

    assert prepare_calls == 1
    assert adapter.inputs is not None and "adapter_owned" in adapter.inputs
    assert loss.item() == 6.0
    assert model.weight.grad is not None and model.weight.grad.item() == 3.0
