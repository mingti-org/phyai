from __future__ import annotations

import numpy as np

from tools.model_interpretability.enactive_analyze_realworld_explain import (
    _attention_winner,
    _direction_match,
    _lateral_direction,
    _normalize_heatmap,
    _shared_heatmap_range,
    _summarize_left_right_action_rows,
)


def test_current_view_heatmaps_share_one_pooled_percentile_range() -> None:
    views = [
        np.linspace(10.0, 20.0, 120, dtype=np.float32).reshape(8, 15),
        np.linspace(4.0, 8.0, 120, dtype=np.float32).reshape(8, 15),
        np.linspace(2.0, 4.0, 120, dtype=np.float32).reshape(8, 15),
        np.linspace(0.0, 1.0, 120, dtype=np.float32).reshape(8, 15),
    ]

    value_range = _shared_heatmap_range(views)
    pooled = np.concatenate([view.reshape(-1) for view in views])

    np.testing.assert_allclose(value_range, np.percentile(pooled, [5, 95]))
    normalized = [_normalize_heatmap(view, value_range=value_range) for view in views]
    assert normalized[0].mean() > normalized[1].mean() > normalized[2].mean() > normalized[3].mean()
    assert normalized[3].max() < 0.1


def test_shared_heatmap_range_handles_constant_values() -> None:
    views = [np.ones((8, 15), dtype=np.float32) for _ in range(4)]

    value_range = _shared_heatmap_range(views)

    assert value_range == (1.0, 1.0)
    assert not np.any(_normalize_heatmap(views[0], value_range=value_range))


def test_left_right_attention_relation_uses_endpoint_y_sign() -> None:
    assert _lateral_direction(0.25) == "left"
    assert _lateral_direction(-0.25) == "right"
    assert _lateral_direction(0.0) == "center"
    assert _attention_winner(0.3, 0.2) == "left"
    assert _attention_winner(0.2, 0.3) == "right"
    assert _direction_match("left", "left") is True
    assert _direction_match("left", "right") is False
    assert _direction_match("center", "right") is None

    rows = [
        {
            "action_output": {"lateral_direction": "left"},
            "left_right_attention": {"max_winner": "left", "mean_winner": "right"},
        },
        {
            "action_output": {"lateral_direction": "right"},
            "left_right_attention": {"max_winner": "left", "mean_winner": "right"},
        },
        {
            "action_output": {"lateral_direction": "center"},
            "left_right_attention": {"max_winner": "right", "mean_winner": "tie"},
        },
    ]

    summary = _summarize_left_right_action_rows(rows)

    assert summary["total_steps"] == 3
    assert summary["max_relation"]["crosstab"]["left"]["left"] == 1
    assert summary["max_relation"]["crosstab"]["left"]["right"] == 1
    assert summary["max_relation"]["same_direction_steps"] == 1
    assert summary["max_relation"]["opposite_direction_steps"] == 1
    assert summary["max_relation"]["other_steps"] == 1
    assert summary["mean_relation"]["same_direction_steps"] == 1
    assert summary["mean_relation"]["opposite_direction_steps"] == 1
    assert summary["mean_relation"]["other_steps"] == 1
