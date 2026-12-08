"""Observing training must preserve updates, EMA and random-number state."""

from copy import deepcopy
import json

import pytest
import torch
from transformers import TrainerCallback, TrainingArguments

from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(2, 1)
        self.dropout = torch.nn.Dropout(0.2)
        self.losses = []

    def forward(self, features, labels):
        loss = (self.projection(self.dropout(features)) - labels).square().mean()
        self.losses.append(loss.detach().clone())
        return {"loss": loss}


class _Observer(TrainerCallback):
    def __init__(self):
        self.backward_gradients = []
        self.updates = []

    def on_backward_end(self, args, state, control, *, trainer, model, inputs, loss):
        self.backward_gradients.append([p.grad.detach().clone() for p in model.parameters()])

    def on_update_end(self, args, state, control, *, trainer, model, grad_norm):
        self.updates.append((
            state.global_step, trainer._parameter_ema.step, float(grad_norm),
            {name: value.clone() for name, value in trainer._parameter_ema.shadow.items()},
        ))


def _run(path, accumulation, observer):
    torch.manual_seed(37)
    model = _Model()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(path), use_cpu=True, report_to=[], disable_tqdm=True,
            per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
            num_train_epochs=1, learning_rate=0.02, max_grad_norm=0.1,
            save_strategy="no", logging_strategy="no", seed=91,
        ),
        train_dataset=[{
            "features": torch.tensor([float(i + 1), -2.0]), "labels": torch.tensor([3.0]),
        } for i in range(5)],
        trainer_runtime_config=TrainerRuntimeConfig(
            parameter_ema_decay=0.5, train_diagnostics_grad_coverage_steps=0,
        ),
        callbacks=[] if observer is None else [observer],
    )
    clipped_gradients = []
    trainer.create_optimizer()
    trainer.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: clipped_gradients.append(
        [p.grad.detach().clone() for p in model.parameters()]
    ))
    trainer.train()
    return {
        "weights": deepcopy(model.state_dict()),
        "optimizer": deepcopy(trainer.optimizer.state_dict()),
        "ema": {name: value.clone() for name, value in trainer._parameter_ema.shadow.items()},
        "losses": model.losses,
        "clipped_gradients": clipped_gradients,
        "rng": torch.get_rng_state(),
        "steps": trainer.state.global_step,
    }


def _assert_exact(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_exact(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _assert_exact(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("accumulation", [1, 2])
def test_observer_preserves_training_with_accumulation_and_tail(tmp_path, accumulation):
    baseline = _run(tmp_path / "baseline", accumulation, None)
    observer = _Observer()
    observed = _run(tmp_path / "observed", accumulation, observer)
    _assert_exact(observed, baseline)
    assert len(observer.backward_gradients) == 5
    assert [(step, ema_step) for step, ema_step, _, _ in observer.updates] == [
        (step, step) for step in range(1, observed["steps"] + 1)
    ]
    assert any(norm > 0.1 for _, _, norm, _ in observer.updates)
    assert any(torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients])) > 0.1
               for gradients in observer.backward_gradients)
    for gradients in observed["clipped_gradients"]:
        assert torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients])) <= 0.100001
    _assert_exact(observer.updates[-1][3], observed["ema"])


class _EventObserver(TrainerCallback):
    def __init__(self):
        self.backward_steps = []
        self.update_steps = []

    def on_backward_end(self, args, state, control, **kwargs):
        self.backward_steps.append(state.global_step)

    def on_update_end(self, args, state, control, **kwargs):
        self.update_steps.append(state.global_step)


def _event_trainer(path, observer, *, save_strategy="no"):
    return VLACoTrainer(
        model=_Model(),
        args=TrainingArguments(
            output_dir=str(path), use_cpu=True, report_to=[], disable_tqdm=True,
            per_device_train_batch_size=1, max_steps=2,
            save_strategy=save_strategy, save_steps=1, logging_strategy="no",
        ),
        train_dataset=[{
            "features": torch.tensor([float(i + 1), -2.0]), "labels": torch.tensor([3.0]),
        } for i in range(2)],
        trainer_runtime_config=TrainerRuntimeConfig(train_diagnostics_grad_coverage_steps=0),
        callbacks=[observer],
    )


def test_update_observation_restarts_with_each_train_call(tmp_path):
    observer = _EventObserver()
    trainer = _event_trainer(tmp_path, observer)
    for _ in range(2):
        observer.backward_steps.clear()
        observer.update_steps.clear()
        trainer.train()
        assert observer.backward_steps == [0, 1]
        assert observer.update_steps == [1, 2]


@pytest.mark.parametrize("resume_step", [1, 2])
def test_resume_observes_only_new_updates(tmp_path, resume_step):
    original = _event_trainer(tmp_path / "original", _EventObserver(), save_strategy="steps")
    original.train()
    observer = _EventObserver()
    resumed = _event_trainer(tmp_path / "resumed", observer)
    checkpoint = tmp_path / "original" / f"checkpoint-{resume_step}"
    # The observer fixture uses a plain module without policy sidecar writers.
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps({"runtime": {
        "artifact_stage": "training", "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32",
        "parameter_precision": "fp32", "optimizer_precision": "fp32",
        "parameter_precision_overrides": {},
    }}))
    resumed.train(resume_from_checkpoint=checkpoint)
    assert observer.backward_steps == list(range(resume_step, 2))
    assert observer.update_steps == list(range(resume_step + 1, 3))
