"""Exercise Enactive's real Trainer entrypoint against a microbatch-mean reference."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from accelerate.utils import DistributedType
from accelerate.state import PartialState
from torch import nn
from transformers import TrainingArguments

from enactive.training.sft.model_wiring import UnderstanderActionGradientRouter
from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


class _LossModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.understander = nn.Linear(2, 1)
        self.generator = nn.Linear(2, 1)

    def forward(self, features, labels, **kwargs):
        und = self.understander(features)
        gen = self.generator(features)
        action = (gen - 0.3).square().mean() + und.square().mean()
        token_losses = (und + 0.7).square().expand_as(labels)
        valid = labels != -100
        language_sum = token_losses.masked_select(valid).sum() if bool(valid.any()) else und.sum() * 0
        token_count = valid.sum()
        language = language_sum / token_count if bool(token_count) else language_sum
        return {
            "loss": action + language,
            "loss_action": action,
            "loss_lm": language,
            "loss_lm_sum": language_sum,
            "lm_valid_token_count": token_count,
        }

    @staticmethod
    def count_lm_valid_tokens(batch):
        return (batch["labels"] != -100).sum()


def _trainer(model, tmp_path, ga, router=None):
    return VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to=[],
            gradient_accumulation_steps=ga, per_device_train_batch_size=2,
            disable_tqdm=True,
        ),
        trainer_runtime_config=TrainerRuntimeConfig(train_diagnostics_grad_coverage_steps=0),
        loss_runtime_config=LossRuntimeConfig(
            reweight_action_loss=True, action_loss_weight=2.0, language_loss_weight=0.5,
        ),
        model_forward_kwargs={"compute_lm_loss": True},
        gradient_router=router,
    )


def _batches(count, valid_labels):
    return [dict(
        features=torch.tensor([[0.2 + index, -0.7], [0.8, 0.3 - index]]),
        labels=torch.tensor([[1, -100], [2, 3]]) if valid_labels else torch.full((2, 2), -100),
    ) for index in range(count)]


@pytest.mark.parametrize("ga,window", [(1, 1), (2, 2), (4, 4), (4, 1), (4, 3)])
@pytest.mark.parametrize("valid_labels", [True, False])
def test_training_step_averages_actual_window_and_matches_adam_update(tmp_path, ga, window, valid_labels):
    torch.manual_seed(77)
    model = _LossModel()
    reference = deepcopy(model)
    trainer = _trainer(model, tmp_path, ga)
    trainer.current_gradient_accumulation_steps = window
    assert trainer.accelerator.gradient_accumulation_steps == 1  # Trainer owns GA, not Accelerator.
    batches = _batches(window, valid_labels)
    num_items = sum((batch["labels"] != -100).sum() for batch in batches)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, eps=1e-3, weight_decay=0.01)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, eps=1e-3, weight_decay=0.01)
    for batch in batches:
        expected = reference(**batch)
        loss = 2 * expected["loss_action"] + 0.5 * expected["loss_lm"]
        raw_loss = trainer.compute_loss(model, batch, num_items_in_batch=num_items)
        torch.testing.assert_close(raw_loss, loss)
        actual = trainer.training_step(model, batch, num_items_in_batch=num_items)
        torch.testing.assert_close(actual, loss.detach() / window)
        (loss / window).backward()
    assert trainer.model_accepts_loss_kwargs is False
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
    optimizer.step()
    reference_optimizer.step()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)
    # The native batch-fetch contract returns the full GA-window token count.
    fetched, count = trainer.get_batch_samples(iter(batches), window, trainer.args.device)
    assert len(fetched) == window
    assert int(count.item()) == (3 * window if valid_labels else 0)


@pytest.mark.parametrize("window", [1, 2, 3])
def test_component_router_keeps_its_own_single_average(tmp_path, window):
    torch.manual_seed(77)
    model = _LossModel()
    reference = deepcopy(model)
    router = UnderstanderActionGradientRouter(model, last_n_layers=0)
    trainer = _trainer(model, tmp_path, 4, router=router)
    trainer.current_gradient_accumulation_steps = window
    for batch in _batches(window, True):
        trainer.training_step(model, batch, num_items_in_batch=torch.tensor(3 * window))
        # Router removes only understander's action gradient, retaining generator and language gradients.
        action = (reference.generator(batch["features"]) - 0.3).square().mean()
        language = reference(**batch)["loss_lm"]
        ((2 * action + 0.5 * language) / window).backward()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_deepspeed_does_not_silently_discard_requested_gradient_routing(tmp_path, monkeypatch):
    # Exercise initialization without claiming to run a DeepSpeed GPU engine.
    monkeypatch.setattr(VLACoTrainer, "_is_deepspeed_runtime", lambda self: True)
    model = _LossModel()
    router = UnderstanderActionGradientRouter(model, last_n_layers=0)
    with pytest.raises(ValueError, match="requested understander action-gradient policy cannot be applied"):
        _trainer(model, tmp_path, 1, router=router)
    assert _trainer(model, tmp_path, 1).gradient_router is None


@pytest.mark.parametrize("last_n,action_weight,has_understander", [
    (None, 1.0, True), (-1, 1.0, True), (0, 0.0, True),
    (0, 1.0, True), (0, 1.0, False), (1, 1.0, True), (-2, 1.0, True),
])
def test_shared_builder_honors_gradient_routing_configuration(tmp_path, last_n, action_weight, has_understander):
    from enactive.training.sft.train_builder import _create_vla_trainer

    model = _LossModel() if has_understander else nn.Linear(2, 1)
    runtime_args = SimpleNamespace()
    if last_n is not None:
        runtime_args.understander_action_grad_last_n_layers = last_n
    kwargs = dict(
        model=model, model_args=SimpleNamespace(), runtime_args=runtime_args, data_args=SimpleNamespace(),
        training_args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        vla_build=SimpleNamespace(train_dataset=None, eval_dataset=None, checkpoint_norm_stats=None, norm_stats=None),
        collator=None, action_tokenizer=None, metadata_payload={"metadata": {}, "manifest": {}},
        trainer_runtime_config=TrainerRuntimeConfig(train_diagnostics_grad_coverage_steps=0),
        loss_runtime_config=LossRuntimeConfig(action_loss_weight=action_weight, reweight_action_loss=True),
    )
    if not has_understander or last_n in {-2, 1}:
        with pytest.raises(ValueError, match="requires model.understander|must be >= -1|requires model decoder layers"):
            _create_vla_trainer(**kwargs)
    else:
        trainer, _ = _create_vla_trainer(**kwargs)
        assert (trainer.gradient_router is not None) is (last_n == 0 and action_weight > 0)


def test_lm_loss_uses_one_valid_token_mean_across_the_ga_window(tmp_path):
    torch.manual_seed(91)
    model = _LossModel()
    reference = deepcopy(model)
    trainer = _trainer(model, tmp_path, ga=2)
    trainer.current_gradient_accumulation_steps = 2
    batches = _batches(2, True)
    batches[0]["labels"] = torch.tensor([[1, -100], [-100, -100]])
    batches[1]["labels"] = torch.tensor([[1, 2], [2, 3]])
    global_token_count = sum(int((batch["labels"] != -100).sum()) for batch in batches)

    action_terms = []
    language_sums = []
    for batch in batches:
        trainer.training_step(model, batch, num_items_in_batch=torch.tensor(global_token_count))
        outputs = reference(**batch)
        action_terms.append(outputs["loss_action"])
        language_sums.append(outputs["loss_lm_sum"])

    reference_loss = (
        2.0 * torch.stack(action_terms).mean()
        + 0.5 * torch.stack(language_sums).sum() / global_token_count
    )
    reference_loss.backward()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_lm_loss_matches_global_token_reference_after_data_parallel_average(tmp_path, monkeypatch):
    torch.manual_seed(123)
    initial = _LossModel()
    rank_models = [deepcopy(initial), deepcopy(initial)]
    reference = deepcopy(initial)
    rank_batches = [_batches(2, True), _batches(2, True)]
    rank_batches[0][0]["labels"] = torch.tensor([[1, -100], [-100, -100]])
    rank_batches[0][1]["labels"] = torch.tensor([[1, 2], [-100, -100]])
    rank_batches[1][0]["labels"] = torch.tensor([[1, 2], [2, 3]])
    rank_batches[1][1]["labels"] = torch.full((2, 2), -100)
    global_token_count = sum(
        int((batch["labels"] != -100).sum())
        for batches in rank_batches
        for batch in batches
    )

    trainers = [_trainer(model, tmp_path / f"rank{rank}", ga=2) for rank, model in enumerate(rank_models)]
    # Accelerator autocast refreshes its process metadata from PartialState.
    monkeypatch.setattr(PartialState(), "num_processes", 2)
    monkeypatch.setattr(trainers[0].accelerator.state, "num_processes", 2)
    for trainer, batches in zip(trainers, rank_batches):
        trainer.current_gradient_accumulation_steps = 2
        for batch in batches:
            trainer.training_step(
                trainer.model,
                batch,
                num_items_in_batch=torch.tensor(global_token_count),
            )

    action_terms = []
    language_sums = []
    for batches in rank_batches:
        for batch in batches:
            outputs = reference(**batch)
            action_terms.append(outputs["loss_action"])
            language_sums.append(outputs["loss_lm_sum"])
    reference_loss = (
        2.0 * torch.stack(action_terms).mean()
        + 0.5 * torch.stack(language_sums).sum() / global_token_count
    )
    reference_loss.backward()

    for parameter_index, expected in enumerate(reference.parameters()):
        averaged = torch.stack(
            [list(model.parameters())[parameter_index].grad for model in rank_models]
        ).mean(dim=0)
        torch.testing.assert_close(averaged, expected.grad)


def test_deepspeed_dispatch_passes_already_averaged_loss_without_second_scaling(tmp_path, monkeypatch):
    """Real Trainer/Accelerator dispatch, CPU engine stand-in; not a ZeRO-2 engine test."""
    model = _LossModel()
    trainer = _trainer(model, tmp_path, 2)
    trainer.current_gradient_accumulation_steps = 2
    batch = _batches(1, True)[0]
    raw_loss = trainer.compute_loss(model, batch, num_items_in_batch=torch.tensor(3)).detach()
    calls = []

    def backward(loss, **kwargs):
        calls.append((loss.detach(), kwargs))
        loss.backward()

    monkeypatch.setattr(PartialState(), "distributed_type", DistributedType.DEEPSPEED)
    monkeypatch.setattr(trainer.accelerator.state, "distributed_type", DistributedType.DEEPSPEED)
    monkeypatch.setattr(
        trainer.accelerator, "deepspeed_engine_wrapped", SimpleNamespace(backward=backward), raising=False,
    )
    trainer.training_step(model, batch, num_items_in_batch=torch.tensor(3))
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0], raw_loss / 2)
    assert calls[0][1]["scale_wrt_gas"] is False
