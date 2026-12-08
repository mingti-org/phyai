"""Reuse CPU microbatch counts while independently checking final model labels."""

from copy import deepcopy
from types import MethodType, SimpleNamespace
from torch.nn import functional as F

import pytest
import torch
from accelerate.state import PartialState

from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.models.common.lm_statistics import LM_STATISTIC_KEYS
from tools.ci.test_gradient_accumulation_contract import _LossModel, _trainer
from tools.ci.test_lm_evaluation_statistics import _pi_model as _statistics_pi_model


def _action_flow_model():
    model = _statistics_pi_model()
    model.understander_backend = VLMBackend()
    return model


def _batch(valid_tokens=2):
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.full_like(ids, -100)
    targets = [(0, 1), (0, 3), (1, 1), (1, 2)]
    for sample, position in targets[:valid_tokens]:
        labels[sample, position] = ids[sample, position]
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)


def lm_count_pair(device="cpu", dtype=torch.float32, valid_tokens=3):
    """Bounded real action-flow LM-head parity; CUDA is used only by an explicit caller."""
    device = torch.device(device)
    torch.manual_seed(27)
    model = _action_flow_model().to(device=device, dtype=dtype)
    reference = deepcopy(model)
    original_head = reference._compute_und_lm_outputs

    def reference_head(self, **kwargs):
        outputs = original_head(**kwargs)
        logits = outputs["lm_logits"]
        labels = outputs["lm_labels"]
        count = (labels != -100).sum()
        loss_sum = (
            F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum")
            if count.item() else logits.sum() * 0.0
        )
        outputs["loss_lm_sum"] = loss_sum
        outputs["loss_lm"] = loss_sum / count.clamp_min(1)
        return outputs

    reference._compute_und_lm_outputs = MethodType(reference_head, reference)
    cpu_inputs = _batch(valid_tokens)
    count = int(model.count_lm_valid_tokens(cpu_inputs).item())
    inputs = {key: value.to(device=device) for key, value in cpu_inputs.items()}
    rng = torch.get_rng_state().clone()
    device_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    expected = reference(**inputs, return_lm_logits=True, return_lm_statistics=True)
    actual = model(
        **inputs,
        return_lm_logits=True, return_lm_statistics=True,
    )
    assert torch.equal(rng, torch.get_rng_state())
    for key in (
        "loss", "loss_action", "loss_lm", "loss_lm_sum", "lm_valid_token_count",
        "lm_labels", "lm_logits", *LM_STATISTIC_KEYS,
    ):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["loss_lm"].requires_grad
    expected["loss"].backward()
    actual["loss"].backward()
    for left, right in zip(model.parameters(), reference.parameters()):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
    for module in (model, reference):
        torch.optim.AdamW(module.parameters(), lr=0.01).step()
    for left, right in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())
    if device_rng is not None:
        assert torch.equal(device_rng, torch.cuda.get_rng_state(device))
    return {"device": str(device), "dtype": str(dtype), "valid_tokens": count, "exact": True}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("valid_tokens", [0, 3])
def test_branchless_head_preserves_loss_gradients_adam_and_statistics(dtype, valid_tokens):
    lm_count_pair(dtype=dtype, valid_tokens=valid_tokens)


@pytest.mark.parametrize("valid_tokens", [0, 3])
def test_lm_head_does_not_read_actual_count_to_select_branch(monkeypatch, valid_tokens):
    model = _action_flow_model()
    inputs = _batch(valid_tokens)
    labels = model._shift_lm_labels_for_und(**inputs)
    hidden = torch.ones(2, 4, 2, requires_grad=True)

    def unexpected_item(_self, *args):
        raise AssertionError("LM branch selection read a tensor scalar")

    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "item", unexpected_item)
        actual = model._compute_und_lm_outputs(
            und_output=hidden, lm_labels=labels,
        )
    assert actual["lm_valid_token_count"].item() == valid_tokens
    actual["loss_lm"].backward()
    assert hidden.grad is not None


def test_ga_fetch_preserves_shift_visual_padding_rules_and_avoids_recount(tmp_path, monkeypatch):
    model = _action_flow_model()
    model.understander.config = SimpleNamespace(image_token_id=7, video_token_id=8)
    batch = dict(
        input_ids=torch.tensor([[1, 7, 2, 3, 0], [4, 8, 5, 0, 0]]),
        attention_mask=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 0, 0]]),
        labels=torch.tensor([[-100, 2, 3, 4, 6], [-100, 2, 3, 4, 6]]),
    )
    trainer = _trainer(model, tmp_path, ga=4)
    trainer.filter_forward_inputs = True
    fetched, total = trainer.get_batch_samples(iter([batch]), 4, torch.device("cpu"))
    assert len(fetched) == 1  # A short final GA window is valid.
    assert fetched[0]["lm_valid_token_count_cpu"] == 4
    assert type(fetched[0]["lm_valid_token_count_cpu"]) is int
    assert total.item() == 4
    assert (batch["labels"] != -100).sum().item() == 8
    prepared = trainer._prepare_inputs(fetched[0])
    assert "lm_valid_token_count_cpu" not in trainer._model_inputs(prepared)

    def unexpected_recount(*args, **kwargs):
        raise AssertionError("Trainer recounted a saved CPU microbatch")

    monkeypatch.setattr(trainer, "_count_lm_valid_tokens", unexpected_recount)
    trainer.current_gradient_accumulation_steps = 1
    loss, outputs = trainer.compute_loss(model, prepared, return_outputs=True, num_items_in_batch=total)
    assert outputs["lm_valid_token_count"].item() == 4
    assert torch.isfinite(loss)


@pytest.mark.parametrize("actual_count,bad_hint", [(2, 0), (2, 3), (0, 1)])
def test_wrong_hint_fails_before_backward_or_optimizer_update(tmp_path, monkeypatch, actual_count, bad_hint):
    model = _action_flow_model()
    trainer = _trainer(model, tmp_path, ga=1)
    fetched, total = trainer.get_batch_samples(iter([_batch(actual_count)]), 1, torch.device("cpu"))
    fetched[0]["lm_valid_token_count_cpu"] = bad_hint
    before = [parameter.detach().clone() for parameter in model.parameters()]

    def forbidden_backward(*args, **kwargs):
        raise AssertionError("An invalid LM count reached backward")

    monkeypatch.setattr(trainer.accelerator, "backward", forbidden_backward)
    with pytest.raises(RuntimeError, match="LM valid-token count changed"):
        trainer.training_step(model, fetched[0], num_items_in_batch=total)
    for parameter, expected in zip(model.parameters(), before):
        assert parameter.grad is None
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_final_labels_are_checked_independently_of_the_cpu_hint(tmp_path, monkeypatch):
    model = _action_flow_model()
    trainer = _trainer(model, tmp_path, ga=1)
    fetched, total = trainer.get_batch_samples(iter([_batch(2)]), 1, torch.device("cpu"))
    generator_forward = model.generator.forward

    def change_final_labels(**kwargs):
        output = generator_forward(**kwargs)
        output["und_aux_labels"] = output["und_aux_labels"].clone()
        output["und_aux_labels"][0, 0] = -100
        return output

    monkeypatch.setattr(model.generator, "forward", change_final_labels)
    with pytest.raises(RuntimeError, match="pre_count=2, forward_count=1"):
        trainer.compute_loss(model, fetched[0], num_items_in_batch=total)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("rank_counts", [([1, 2, 0], [4, 1, 0]), ([0, 0, 0], [4, 1, 0]), ([0, 0, 0], [0, 0, 0])])
def test_rank_zero_uneven_and_all_zero_tail_windows_match_global_reference(tmp_path, monkeypatch, rank_counts):
    """Simulate the data-parallel gradient average on CPU; no GPU or process launch."""
    torch.manual_seed(123)
    initial = _action_flow_model()
    models = [deepcopy(initial), deepcopy(initial)]
    reference = deepcopy(initial)
    trainers = [_trainer(model, tmp_path / f"rank{rank}", ga=4) for rank, model in enumerate(models)]
    # Accelerator autocast refreshes its process metadata from PartialState.
    monkeypatch.setattr(PartialState(), "num_processes", 2)
    monkeypatch.setattr(trainers[0].accelerator.state, "num_processes", 2)
    batches_by_rank = [[_batch(count) for count in counts] for counts in rank_counts]
    global_count = sum(sum(counts) for counts in rank_counts)
    reductions = []

    def reduce_count(count, *, reduction):
        assert reduction == "sum"
        reductions.append(count.item())
        return torch.tensor(global_count)

    for trainer, batches in zip(trainers, batches_by_rank):
        monkeypatch.setattr(trainer.accelerator, "reduce", reduce_count)
        fetched, total = trainer.get_batch_samples(iter(batches), 4, torch.device("cpu"))
        trainer.current_gradient_accumulation_steps = len(fetched)
        assert len(fetched) == 3
        for batch in fetched:
            trainer.training_step(trainer.model, batch, num_items_in_batch=total)
    assert reductions == [sum(counts) for counts in rank_counts]

    all_outputs = [
        reference(**{key: value for key, value in batch.items() if key != "lm_valid_token_count_cpu"})
        for batches in batches_by_rank for batch in batches
    ]
    expected_loss = (
        2.0 * torch.stack([output["loss_action"] for output in all_outputs]).mean()
        + 0.5 * torch.stack([output["loss_lm_sum"] for output in all_outputs]).sum() / max(1, global_count)
    )
    expected_loss.backward()
    for index, expected in enumerate(reference.parameters()):
        actual = torch.stack([list(model.parameters())[index].grad for model in models]).mean(dim=0)
        torch.testing.assert_close(actual, expected.grad)
        list(models[0].parameters())[index].grad = actual
    for module in (models[0], reference):
        torch.optim.AdamW(module.parameters(), lr=0.01).step()
    for actual, expected in zip(models[0].parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)


def test_prediction_without_ga_hint_retains_independent_count_and_statistics(tmp_path):
    model = _action_flow_model()
    trainer = _trainer(model, tmp_path, ga=2)
    batch = _batch(2)
    outputs = model(**batch, return_lm_statistics=True)
    loss = trainer._resolve_total_loss(outputs, batch, for_prediction=True)
    torch.testing.assert_close(loss, 2.0 * outputs["loss_action"] + 0.5 * outputs["loss_lm"])
    assert outputs["lm_valid_tokens_per_sample"].sum().item() == 2


def test_model_forward_kwargs_cannot_override_the_batch_owned_hint(tmp_path):
    from enactive.training.sft.vla_trainer import VLACoTrainer

    with pytest.raises(ValueError, match="owned by each batch"):
        VLACoTrainer(
            model=_action_flow_model(),
            model_forward_kwargs={"lm_valid_token_count_cpu": 0},
        )


def test_cpu_count_stays_trainer_owned_for_models_without_the_hint_argument(tmp_path):
    class StrictLossModel(_LossModel):
        def forward(self, features, labels, compute_lm_loss=True):
            return super().forward(features, labels)

    model = StrictLossModel()
    trainer = _trainer(model, tmp_path, ga=1)
    trainer.current_gradient_accumulation_steps = 1
    batch = dict(features=torch.ones(2, 2), labels=torch.tensor([[1, -100], [2, 3]]))
    fetched, total = trainer.get_batch_samples(iter([batch]), 1, torch.device("cpu"))
    assert fetched[0]["lm_valid_token_count_cpu"] == 3
    assert "lm_valid_token_count_cpu" not in trainer._model_inputs(fetched[0])
    trainer.training_step(model, fetched[0], num_items_in_batch=total)
    assert all(parameter.grad is not None for parameter in model.parameters())
