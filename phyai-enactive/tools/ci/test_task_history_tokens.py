"""Task-selected history tokens must agree between training and inference."""

from types import SimpleNamespace

import pytest
import torch

from enactive.core.common.navigation_normalization import NavigationNormalization, NavigationStats, select_normalization
from enactive.modeling.components.fast_tokenizer import create_action_tokenizer
from enactive.runtime.inference.navigation.normalization import BatchTaskNormalizer, TaskNormalizer
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.flow_matching_state import (
    configure_flow_matching_norm_stats, flow_matching_action_bounds, initialize_flow_matching_state,
)
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


def _table():
    return NavigationNormalization(tuple((task, NavigationStats.from_dict({
        "state": {"min": [-10, -10, 0, -180], "max": [10, 10, 2, 180]},
        "action": {"q01": [-1, -1, 0, -yaw], "q99": [1, 1, 0, yaw]},
    })) for task, yaw in (("vln", 100), ("tracking", 7))))


class _HistoryModel:
    _history_action_token_ids = EnactiveBase._history_action_token_ids
    _inject_history_action_tokens = EnactiveBase._inject_history_action_tokens
    get_action = EnactiveBase.get_action

    def __init__(self):
        self.tokenizer = create_action_tokenizer("nvidia", num_bins=257, action_dim=4, H_fut=16)
        names = [*self.tokenizer.special_token_names, *self.tokenizer.delimiter_names.values(), "<|vision_end|>"]
        self.ids = {name: index + 10 for index, name in enumerate(names)}
        self.understander_processor = SimpleNamespace(tokenizer=SimpleNamespace(
            convert_tokens_to_ids=self.ids.__getitem__, pad_token_id=0,
        ))

    def get_action_tokenizer(self):
        return self.tokenizer

    def action_normalization_bounds(self):
        raise AssertionError("A task request must never query global normalization")

    def build_understander_condition(self, **inputs):
        self.seen_bounds = inputs["history_action_bounds"]
        self.seen_tokens = self._history_action_token_ids(inputs["past_actions"], self.seen_bounds)
        return {"understander_condition": object()}

    def generate_policy_action(self, **inputs):
        assert "history_action_bounds" not in inputs
        return {"action_pred": torch.zeros(2, 16, 4)}


def test_training_history_quantization_matches_selected_inference_task_per_row():
    table = _table()
    collator = object.__new__(VLACoTrainDataCollator)
    collator.set_navigation_normalization(table.to_dict())
    model = _HistoryModel()
    history = torch.tensor([[[0.3, -0.1, 0., 5.], [9., -9., 0., -5.]]]).repeat(2, 1, 1)
    normalizer = BatchTaskNormalizer([TaskNormalizer(select_normalization(table, task)) for task in table.tasks])

    actual = model._history_action_token_ids(history, normalizer.history_action_bounds)

    for row, task in enumerate(table.tasks):
        codes = model.tokenizer.encode_hist(collator._normalize_past_actions(history[row], task))
        expected = [model.ids[model.tokenizer.special_token_names[code]] for code in codes]
        assert actual[row][1:-1] == expected
    assert actual[0] != actual[1]

    model.get_action(input_ids=torch.ones(2, 1, dtype=torch.long), past_actions=history, normalizer=normalizer)
    assert model.seen_tokens == actual
    explicit = normalizer.normalizers[0].history_action_bounds
    model.get_action(input_ids=torch.ones(2, 1, dtype=torch.long), past_actions=history,
                     normalizer=normalizer, history_action_bounds=explicit)
    assert model.seen_tokens[0] == model.seen_tokens[1] == actual[0]


def test_task_table_never_exposes_global_flow_bounds_and_rejects_auxiliary_loss():
    module = torch.nn.Module()
    module.config = SimpleNamespace(action_horizon=16, enable_relative_aux_abs_loss=False)
    initialize_flow_matching_state(module)
    configure_flow_matching_norm_stats(module, _table().to_dict(), component="test")
    with pytest.raises(ValueError, match="explicit history_action_bounds"):
        flow_matching_action_bounds(module)
    module.config.enable_relative_aux_abs_loss = True
    with pytest.raises(ValueError, match="auxiliary absolute loss"):
        configure_flow_matching_norm_stats(module, _table().to_dict(), component="test")

    module.config.enable_relative_aux_abs_loss = False
    configure_flow_matching_norm_stats(module, {"action": {"q01": [-1.] * 4, "q99": [1.] * 4}}, component="test")
    low, high = flow_matching_action_bounds(module)
    torch.testing.assert_close(low, torch.full((4,), -1.))
    torch.testing.assert_close(high, torch.ones(4))


@pytest.mark.parametrize("family", ["layerwise", "conditioned"])
def test_condition_builder_passes_selected_bounds_to_history_injection(family):
    from enactive.modeling.models.conditioned.model import ConditionedModel
    from enactive.modeling.models.layerwise.action_flow.runtime import build_mot_understander_condition

    model = _HistoryModel()
    normalizer = TaskNormalizer(select_normalization(_table(), "tracking"))
    history = torch.tensor([[[0.3, -0.1, 0., 5.]]])
    expected = model._history_action_token_ids(history, normalizer.history_action_bounds)

    class HistoryCaptured(Exception):
        pass

    def capture(ids, mask, actions, *, history_action_bounds):
        actual_ids, actual_mask = EnactiveBase._inject_history_action_tokens(
            model, ids, mask, actions, history_action_bounds,
        )
        assert actual_ids[0, :-1].tolist() == expected[0]
        assert actual_mask.all()
        raise HistoryCaptured

    model._inject_history_action_tokens = capture
    model._ensure_attention_mask = lambda ids, mask: mask
    model._select_action_context_inputs = lambda **inputs: (inputs["input_ids"], inputs["attention_mask"])
    inputs = {"input_ids": torch.ones(1, 1, dtype=torch.long),
              "attention_mask": torch.ones(1, 1, dtype=torch.long),
              "past_actions": history, "history_action_bounds": normalizer.history_action_bounds}
    with pytest.raises(HistoryCaptured):
        if family == "layerwise":
            build_mot_understander_condition(model, inputs)
        else:
            ConditionedModel.build_understander_condition(model, **inputs)
