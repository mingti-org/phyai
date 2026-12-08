"""Exact model-owned LM statistics without changing the default training graph."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BatchFeature

from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.lm_statistics import LM_STATISTIC_KEYS, lm_statistics
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    resolve_conditioned_assembly,
)
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.modeling.models.layerwise.components import build_generator_core, generator_core_spec
from enactive.modeling.models.layerwise.model import LayerwiseModel


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("zero_tokens", [False, True])
def test_statistics_match_individual_tokens_and_do_not_touch_gradients_or_rng(dtype, zero_tokens):
    torch.manual_seed(81)
    logits = torch.randn(3, 4, 9, dtype=dtype, requires_grad=True)
    labels = torch.tensor([[1, -100, 2, -100], [-100] * 4, [3, 4, 5, 6]])
    if zero_tokens:
        labels.fill_(-100)
    rng = torch.get_rng_state().clone()
    statistics = lm_statistics(logits, labels)
    expected = torch.zeros(3, dtype=torch.float64)
    for sample in range(3):
        for token in range(4):
            if labels[sample, token] != -100:
                expected[sample] += F.cross_entropy(
                    logits[sample, token].float().unsqueeze(0), labels[sample, token].unsqueeze(0),
                ).item()
    torch.testing.assert_close(statistics[LM_STATISTIC_KEYS[0]], expected, rtol=0, atol=0)
    assert statistics[LM_STATISTIC_KEYS[1]].tolist() == ([0, 0, 0] if zero_tokens else [2, 0, 4])
    assert not statistics[LM_STATISTIC_KEYS[0]].requires_grad
    assert logits.grad is None
    assert torch.equal(rng, torch.get_rng_state())


def test_causal_statistics_apply_exactly_one_shift_and_handle_nan_empty_backend_mean():
    torch.manual_seed(4)
    logits = torch.randn(2, 5, 8)
    labels = torch.tensor([[7, 1, -100, 2, -100], [6, -100, -100, -100, -100]])
    reference = lm_statistics(logits[:, :-1], labels[:, 1:])
    outputs = EnactiveBase._causal_lm_outputs_from_mean(
        loss_lm=torch.tensor(12.0), labels=labels, logits=logits, return_lm_statistics=True,
    )
    for key in LM_STATISTIC_KEYS:
        torch.testing.assert_close(outputs[key], reference[key])
    assert outputs["lm_valid_token_count"].item() == 2
    empty = EnactiveBase._causal_lm_outputs_from_mean(
        loss_lm=torch.tensor(float("nan")), labels=torch.full_like(labels, -100),
        logits=logits, return_lm_statistics=True,
    )
    assert empty["loss_lm"].item() == 0
    with pytest.raises(ValueError, match="require logits"):
        EnactiveBase._causal_lm_outputs_from_mean(
            loss_lm=torch.tensor(1.0), labels=labels, return_lm_statistics=True,
        )


class _PiGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, *, condition, **kwargs):
        hidden = condition["pi_und_context"]["inputs_embeds"]
        return BatchFeature({
            "loss": hidden.square().mean() + self.scale.square(),
            "und_output": hidden, "und_aux_labels": condition.get("und_aux_labels"),
        })


def _pi_model():
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.stream_capabilities = generator_core_spec("action_flow").capabilities
    model.config = SimpleNamespace(generator_core="action_flow", cognitive_map={})
    model.understander = nn.Module()
    model.understander.lm_head = nn.Linear(2, 9)
    model.understander_runtime = SimpleNamespace(build_context=lambda input_ids, **_: BatchFeature({
        "inputs_embeds": input_ids.float().unsqueeze(-1).expand(-1, -1, 2) * 0.1,
        "und_pad_mask": torch.ones_like(input_ids, dtype=torch.bool),
        "position_ids": torch.arange(input_ids.shape[1]).expand_as(input_ids),
    }))
    model.generator = _PiGenerator()
    model._discrete_action_classifier = lambda: None
    model._compute_discrete_action_outputs = lambda **_: {}
    return model


@pytest.mark.parametrize("zero_tokens", [False, True])
def test_pi_forward_statistics_preserve_default_loss_gradients_and_adam_update(zero_tokens):
    torch.manual_seed(27)
    model = _pi_model()
    reference = deepcopy(model)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[-100, 2, -100, 4], [-100] * 4])
    if zero_tokens:
        labels.fill_(-100)
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
    plain = reference(**inputs)
    statistics = model(**inputs, return_lm_statistics=True)
    assert all(key not in plain for key in LM_STATISTIC_KEYS)
    for key in ("loss", "loss_lm", "loss_lm_sum", "lm_valid_token_count"):
        torch.testing.assert_close(plain[key], statistics[key], rtol=0, atol=0)
    assert statistics["lm_valid_tokens_per_sample"].tolist() == ([0, 0] if zero_tokens else [2, 0])
    plain["loss"].backward()
    statistics["loss"].backward()
    for a, b in zip(reference.parameters(), model.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for module in (reference, model):
        torch.optim.AdamW(module.parameters(), lr=0.01).step()
    for a, b in zip(reference.parameters(), model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


class _CausalUnderstander(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(9, 2)
        self.lm_head = nn.Linear(2, 9)
        self.calls = 0

    def forward(self, input_ids, labels=None, **kwargs):
        assert "return_lm_statistics" not in kwargs
        self.calls += 1
        hidden = self.embedding(input_ids)
        logits = self.lm_head(hidden)
        loss = None if labels is None else F.cross_entropy(
            logits[:, :-1].reshape(-1, 9), labels[:, 1:].reshape(-1), ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=(hidden,), past_key_values=())


class _ConditionedGenerator(nn.Module):
    def forward(self, *, condition, **kwargs):
        return {"loss": condition["nav_embeddings"].square().mean()}


def _conditioned_model(source):
    model = object.__new__(ConditionedModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.conditioned_assembly = resolve_conditioned_assembly(
        condition_source=source, condition_projector="identity",
    )
    model.condition_projector_type = "identity"
    model.num_latent_tokens = 2
    model.latent_token_ids_tensor = torch.tensor([7, 8])
    model.understander = _CausalUnderstander()
    model.generator = _ConditionedGenerator()
    model._append_condition_source_tokens = lambda ids, mask: (
        torch.cat((ids, torch.full((ids.shape[0], 2), 7, dtype=ids.dtype)), dim=1),
        torch.cat((mask, torch.ones((mask.shape[0], 2), dtype=mask.dtype)), dim=1),
    )
    model._condition_from_vlm_output = lambda vlm_out, input_ids, attention_mask: (
        vlm_out.hidden_states[-1], attention_mask,
    )
    model.eval()
    return model


@pytest.mark.parametrize("source", [CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS, CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES])
@pytest.mark.parametrize("conditioned_branch", [False, True])
@pytest.mark.parametrize("run_generator", [False, True])
@pytest.mark.parametrize("zero_tokens", [False, True])
def test_conditioned_forward_statistics_cover_both_contexts_and_generator_modes(source, conditioned_branch, run_generator, zero_tokens):
    torch.manual_seed(27)
    model = _conditioned_model(source)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[-100, 2, -100, 4], [-100] * 4])
    if zero_tokens:
        labels.fill_(-100)
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                  generator_prompt_only=conditioned_branch, run_generator=run_generator)
    if conditioned_branch:
        inputs.update(prompt_input_ids=ids[:, :2], prompt_attention_mask=torch.ones_like(ids[:, :2]))
    plain = model(**inputs)
    calls = model.understander.calls
    outputs = model(**inputs, return_lm_statistics=True)
    assert model.understander.calls == 2 * calls  # No additional VLM forward for statistics.
    assert all(key not in plain for key in LM_STATISTIC_KEYS)
    assert outputs["lm_valid_tokens_per_sample"].tolist() == ([0, 0] if zero_tokens else [2, 0])
    assert torch.isfinite(outputs["loss"])
    if not zero_tokens:
        torch.testing.assert_close(outputs["loss"], plain["loss"])
        torch.testing.assert_close(outputs["loss_lm"], plain["loss_lm"])
