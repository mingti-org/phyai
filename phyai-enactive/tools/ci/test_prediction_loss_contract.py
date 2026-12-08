"""Validation LM loss uses all real tokens, independent of GA and batch grouping."""

from __future__ import annotations

import os
from datetime import timedelta
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import TrainerCallback, TrainingArguments, default_data_collator

from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.data.common.dataloaders import EpochAwareDataLoader
from tools.ci.test_gradient_accumulation_contract import _LossModel


class _PredictionModel(_LossModel):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(keys_to_ignore_at_inference=[
            "loss_action", "loss_lm", "loss_lm_sum", "lm_valid_token_count", "loss_aux",
        ])

    def forward(self, features, labels=None, compute_lm_loss=True, return_lm_statistics=False, **kwargs):
        if labels is None:
            return {"logits": self.understander(features)}
        outputs = super().forward(features, labels, **kwargs)
        if not compute_lm_loss:
            outputs = {"loss": outputs["loss_action"], "loss_action": outputs["loss_action"]}
        elif return_lm_statistics:
            counts = (labels != -100).sum(dim=1)
            outputs.update(
                lm_loss_sum_per_sample=(self.understander(features).squeeze(-1) + 0.7).square() * counts,
                lm_valid_tokens_per_sample=counts,
            )
        aux = self.understander.weight.square().sum() * 0.13
        outputs.update(loss=outputs["loss"] + aux, loss_aux=aux, logits=self.understander(features))
        return outputs


def _examples(zero_tokens=False):
    labels = [[1, -100], [-100, -100], [2, 3], [4, -100], [5, 6]]
    return [
        {"features": torch.tensor([0.2 + index, -0.7]),
         "labels": torch.full((2,), -100) if zero_tokens else torch.tensor(label)}
        for index, label in enumerate(labels)
    ]


def _trainer(tmp_path, *, ga=2, batch_size=2, lm=True, zero_tokens=False):
    torch.manual_seed(77)
    return VLACoTrainer(
        model=_PredictionModel(),
        args=TrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, report_to=[], disable_tqdm=True,
            gradient_accumulation_steps=ga, per_device_train_batch_size=2,
            per_device_eval_batch_size=batch_size, label_names=["labels"],
            dataloader_pin_memory=False,
        ),
        eval_dataset=_examples(zero_tokens),
        trainer_runtime_config=TrainerRuntimeConfig(train_diagnostics_grad_coverage_steps=0),
        loss_runtime_config=LossRuntimeConfig(
            reweight_action_loss=True, action_loss_weight=2.0,
            language_loss_weight=0.5 if lm else 0.0,
        ),
        model_forward_kwargs={"compute_lm_loss": lm},
    )


def _reference_loss(model, batch, *, lm=True):
    outputs = model(**batch, compute_lm_loss=lm)
    loss = 2 * outputs["loss_action"] + outputs["loss_aux"]
    if lm:
        loss = loss + 0.5 * outputs["loss_lm"]
    return loss


@pytest.mark.parametrize("ga", [1, 2])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("zero_tokens", [False, True])
def test_native_evaluate_and_predict_use_dataset_token_mean_without_ga_scaling(
    tmp_path, ga, batch_size, zero_tokens,
):
    trainer = _trainer(tmp_path, ga=ga, batch_size=batch_size, zero_tokens=zero_tokens)
    trainer.current_gradient_accumulation_steps = ga  # Including validation between training steps.
    examples = trainer.eval_dataset
    before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    with torch.no_grad():
        expected = _reference_loss(trainer.model, default_data_collator(examples)).item()
        lm_reference = trainer.model(**default_data_collator(examples))["loss_lm"].item()
    assert trainer.model_accepts_loss_kwargs is False
    assert trainer._get_num_items_in_batch(
        [default_data_collator(examples[:2])], trainer.args.device,
    ) is None
    context = object()
    trainer._last_forward_context = context
    evaluated = trainer.evaluate()
    predicted = trainer.predict(examples)
    assert evaluated["eval_loss"] == pytest.approx(expected, rel=1e-6)
    assert predicted.metrics["test_loss"] == pytest.approx(expected, rel=1e-6)
    assert evaluated["eval_lm_loss"] == pytest.approx(lm_reference, rel=1e-6)
    assert predicted.metrics["test_lm_loss"] == pytest.approx(lm_reference, rel=1e-6)
    assert evaluated["eval_lm_valid_tokens"] == (0 if zero_tokens else 6)
    assert predicted.predictions.shape == (5, 1)
    assert predicted.label_ids.tolist() == [row["labels"].tolist() for row in examples]
    assert trainer._last_forward_context is context
    assert trainer._computing_prediction_loss is False
    assert trainer._evaluation_lm_accumulator is None
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_prediction_context_is_explicit_and_resets_after_error(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    batch = default_data_collator(_examples()[:2])
    # Direct prediction_step callers need not toggle model.training to select loss semantics.
    assert trainer.model.training
    loss, _, _ = trainer.prediction_step(trainer.model, batch, prediction_loss_only=True)
    assert torch.isfinite(loss)
    assert trainer._computing_prediction_loss is False
    with pytest.raises(ValueError, match="global valid-token count"):
        trainer.compute_loss(trainer.model, batch)
    with monkeypatch.context() as patch:
        patch.setattr(trainer.model, "count_lm_valid_tokens", lambda batch: torch.tensor(99))
        with pytest.raises(RuntimeError, match="valid-token count changed"):
            trainer.prediction_step(trainer.model, batch, prediction_loss_only=True)
    assert trainer._computing_prediction_loss is False
    with pytest.raises(ValueError, match="global valid-token count"):
        trainer.compute_loss(trainer.model, batch)


@pytest.mark.parametrize("reweight", [True, False])
@pytest.mark.parametrize("lm", [True, False])
def test_prediction_loss_weights_and_unlabelled_inputs(tmp_path, reweight, lm):
    trainer = _trainer(tmp_path, lm=lm)
    trainer.loss_runtime_config = LossRuntimeConfig(
        reweight_action_loss=reweight, action_loss_weight=2.0,
        language_loss_weight=0.5 if lm else 0.0,
    )
    batch = default_data_collator(_examples()[:2])
    with torch.no_grad():
        outputs = trainer.model(**batch, compute_lm_loss=lm)
        expected = outputs["loss"] + (outputs["loss_action"] if reweight else 0)
        if reweight and lm:
            expected = expected - 0.5 * outputs["loss_lm"]
    loss, _, _ = trainer.prediction_step(trainer.model, batch, prediction_loss_only=True)
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(torch.tensor(trainer.evaluate()["eval_loss"]))
    prediction = trainer.predict([{"features": row["features"]} for row in _examples()])
    assert prediction.predictions.shape == (5, 1)
    assert prediction.label_ids is None
    assert "test_loss" not in prediction.metrics


def test_dataset_metrics_reach_callbacks_and_reset_between_datasets(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    observations = []
    requests = []

    class Capture(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics, **kwargs):
            observations.append(dict(metrics))

    trainer.add_callback(Capture())
    forward = trainer.model.forward

    @wraps(forward)
    def recorded(*args, **kwargs):
        requests.append(bool(kwargs.get("return_lm_statistics", False)))
        return forward(*args, **kwargs)

    monkeypatch.setattr(trainer.model, "forward", recorded)
    results = trainer.evaluate({"full": _examples(), "empty_lm": _examples(True)})
    assert requests == [True] * 6  # One forward per batch, no second model pass.
    assert results["eval_full_lm_valid_tokens"] == 6
    assert results["eval_empty_lm_lm_valid_tokens"] == 0
    assert observations[0]["eval_full_lm_loss"] == results["eval_full_lm_loss"]
    assert observations[1]["eval_empty_lm_lm_loss"] == 0
    assert trainer.state.log_history[-2]["eval_full_loss"] == results["eval_full_loss"]
    assert trainer._evaluation_lm_accumulator is None
    requests.clear()
    batch = default_data_collator(_examples()[:2])
    trainer.current_gradient_accumulation_steps = 1
    trainer.training_step(trainer.model, batch, num_items_in_batch=torch.tensor(1))
    assert requests == [False]
    assert all(parameter.grad is not None for parameter in trainer.model.parameters())


@pytest.mark.parametrize("bad_statistic", ["missing", "shape", "count", "missing_lm"])
def test_invalid_statistics_fail_without_leaking_validation_state(tmp_path, monkeypatch, bad_statistic):
    trainer = _trainer(tmp_path)
    forward = trainer.model.forward

    @wraps(forward)
    def invalid(*args, **kwargs):
        outputs = forward(*args, **kwargs)
        if bad_statistic == "missing":
            outputs.pop("lm_loss_sum_per_sample")
        elif bad_statistic == "missing_lm":
            outputs.pop("loss_lm")
        elif bad_statistic == "shape":
            outputs["lm_loss_sum_per_sample"] = outputs["lm_loss_sum_per_sample"].sum()
        else:
            outputs["lm_valid_tokens_per_sample"] += 1
        return outputs

    with monkeypatch.context() as patch:
        patch.setattr(trainer.model, "forward", invalid)
        with pytest.raises(ValueError, match="LM evaluation"):
            trainer.evaluate()
    assert trainer._evaluation_lm_accumulator is None
    assert trainer._computing_prediction_loss is False
    assert trainer.evaluate()["eval_lm_valid_tokens"] == 6


def test_legacy_prediction_loop_cannot_silently_bypass_global_statistics(tmp_path):
    with pytest.raises(ValueError, match="use_legacy_prediction_loop=False"):
        VLACoTrainer(
            model=_PredictionModel(),
            args=TrainingArguments(
                output_dir=str(tmp_path), use_cpu=True, report_to=[], use_legacy_prediction_loop=True,
            ),
        )


def test_explicit_eval_loader_is_prepared_once_and_honors_dataset_override(tmp_path):
    trainer = _trainer(tmp_path)
    trainer._explicit_eval_dataloader = EpochAwareDataLoader(
        trainer.eval_dataset, batch_size=2, collate_fn=default_data_collator,
    )
    prepared = trainer.get_eval_dataloader()
    assert prepared is not trainer._explicit_eval_dataloader
    assert prepared.dataset is trainer.eval_dataset
    assert trainer.get_eval_dataloader() is prepared
    assert trainer.evaluate()["eval_lm_valid_tokens"] == 6
    assert trainer.evaluate(_examples(True))["eval_lm_valid_tokens"] == 0
    assert trainer.get_eval_dataloader() is prepared


def _distributed_prediction_worker(rank, rendezvous, output_dir):
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1", MASTER_PORT="29500", ACCELERATE_USE_CPU="true",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
    )
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        for batch_size, sample_count, zero_tokens, explicit_loader in (
            (2, 5, False, False), (2, 5, True, False), (1, 5, False, False),
            (2, 3, False, False), (3, 5, False, False), (1, 1, False, False),
            (2, 5, False, True), (1, 1, False, True),
        ):
            trainer = _trainer(output_dir, zero_tokens=zero_tokens, batch_size=batch_size)
            trainer.eval_dataset = trainer.eval_dataset[:sample_count]
            if explicit_loader:
                trainer._explicit_eval_dataloader = EpochAwareDataLoader(
                    trainer.eval_dataset, batch_size=batch_size, collate_fn=default_data_collator,
                )
            trainer.current_gradient_accumulation_steps = 2
            assert trainer.accelerator.num_processes == 2
            # Non-LM terms retain native batch means and padding treatment.
            reference = []
            with torch.no_grad():
                for batch in trainer.get_eval_dataloader():
                    outputs = trainer.model(**batch)
                    local = 2 * outputs["loss_action"] + outputs["loss_aux"]
                    reference.append(trainer.accelerator.gather_for_metrics(
                        local.repeat(len(batch["labels"])),
                    ))
            expected = torch.cat(reference)
            assert len(expected) == sample_count  # Native trimming, including dataset < world size.
            lm_reference = trainer.model(**default_data_collator(trainer.eval_dataset))["loss_lm"].item()
            token_count = sum(int((row["labels"] != -100).sum()) for row in trainer.eval_dataset)
            expected_total = expected.mean().item() + 0.5 * lm_reference
            evaluated = trainer.evaluate()
            predicted = trainer.predict(trainer.eval_dataset)
            assert evaluated["eval_loss"] == pytest.approx(expected_total, rel=1e-6)
            assert predicted.metrics["test_loss"] == pytest.approx(expected_total, rel=1e-6)
            assert evaluated["eval_lm_loss"] == pytest.approx(lm_reference, rel=1e-6)
            assert predicted.metrics["test_lm_valid_tokens"] == token_count
            assert predicted.predictions.shape == (sample_count, 1)
            assert predicted.label_ids.shape == (sample_count, 2)
    finally:
        dist.destroy_process_group()


def test_two_process_cpu_validation_keeps_native_tail_and_loss_contract(tmp_path):
    mp.spawn(
        _distributed_prediction_worker,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "trainer")),
        nprocs=2, join=True,
    )
