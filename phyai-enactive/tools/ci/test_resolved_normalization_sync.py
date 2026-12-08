"""Evaluation compares its checkpoint to the dataset's resolved transform stats."""
from types import SimpleNamespace

import pytest
import torch

from enactive.evaluation.open_loop.single.runtime import _assert_metadata_in_sync


def test_resolved_dataset_stats_match_checkpoint():
    normalizer = SimpleNamespace(action_q01=torch.tensor([-1., -2.]), action_q99=torch.tensor([1., 2.]))
    _assert_metadata_in_sync(normalizer, {"action": {"q01": [-1., -2.], "q99": [1., 2.]}})


@pytest.mark.parametrize("bounds", [[1., 3.], [[1., 2.]], [1., 2., 3.]])
def test_resolved_dataset_stats_reject_different_values_or_shapes(bounds):
    normalizer = SimpleNamespace(action_q01=torch.tensor([-1., -2.]), action_q99=torch.tensor([1., 2.]))
    with pytest.raises(ValueError, match="action q99 does not match"):
        _assert_metadata_in_sync(normalizer, {"action": {"q01": [-1., -2.], "q99": bounds}})


def test_missing_resolved_dataset_stats_is_an_error():
    with pytest.raises(ValueError, match="did not resolve"):
        _assert_metadata_in_sync(SimpleNamespace(), None)
