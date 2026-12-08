"""Fixed record windows preserve boundary padding and sampling serialization."""

import json

import numpy as np
import pytest

from enactive.core.common.understander_sampling import (
    normalize_understander_sampling_config,
    sample_history_indices,
)
from enactive.core.config.visual_memory import normalize_visual_memory_config


@pytest.mark.parametrize("current", [0, 1, 27, 100, 249, 250, 251, 500])
def test_fixed_window_offsets_and_boundary(current):
    # A 250-record span, ten slots: preserve the original 50 Hz training grid.
    offsets = np.array([250, 222, 194, 167, 139, 111, 83, 56, 28, 0])
    config = {"mode": "frame_uniform", "window_frames": 250,
              "num_frames": 10, "include_start": False}
    expected = np.maximum(current - offsets, 0)
    np.testing.assert_array_equal(
        sample_history_indices(current_index=current, max_length=current + 1, config=config), expected,
    )
    # Record sampling is unchanged by irregular physical timestamps.
    timestamps = np.arange(current + 1, dtype=float) ** 1.2
    np.testing.assert_array_equal(sample_history_indices(timestamps=timestamps, config=config), expected)


def test_rounding_single_frame_and_start_anchor():
    config = {"mode": "frame_uniform", "window_frames": 5, "num_frames": 3, "include_start": False}
    np.testing.assert_array_equal(sample_history_indices(current_index=10, max_length=11, config=config), [5, 8, 10])
    np.testing.assert_array_equal(sample_history_indices(current_index=10, max_length=11, config={**config, "num_frames": 1}), [10])
    np.testing.assert_array_equal(sample_history_indices(current_index=10, max_length=11, config={**config, "include_start": True}), [0, 8, 10])


@pytest.mark.parametrize("window", [None, 0, -1, 2.5, True])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="window_frames"):
        normalize_understander_sampling_config({"mode": "frame_uniform", "window_frames": window})


def test_checkpoint_history_roundtrip():
    config = {"type": "video_vit", "history": {
        "num_frames": 10, "views": ["base", "left_wrist"],
        "interval_seconds": 0.02,
        "sampling": {"mode": "frame_uniform", "window_frames": 250, "include_start": False},
    }}
    normalized = normalize_visual_memory_config(config)
    assert normalize_visual_memory_config(json.loads(json.dumps(normalized))) == normalized
    with pytest.raises(ValueError, match="only supported"):
        normalize_understander_sampling_config({"mode": "latest", "window_frames": 250})
