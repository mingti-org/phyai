from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image


TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "model_interpretability"
    / "enactive_replay_snapshot_counterfactuals.py"
)
SPEC = importlib.util.spec_from_file_location("snapshot_counterfactuals", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_left_right_word_swap() -> None:
    assert MODULE.swap_left_right_words("Turn left, then RIGHT.") == "Turn right, then left."
    assert MODULE.variant_inputs("instruction_swap_left_right", "go forward").intervention_applied is False


def test_lower_blur_preserves_upper_pixels_and_slot_count() -> None:
    array = np.zeros((20, 30, 3), dtype=np.uint8)
    array[10:, ::2] = 255
    images = [Image.fromarray(array) for _ in range(4)]
    names = ("front", "left", "right", "rear")
    transform = MODULE.variant_inputs("left_lower_blur", "go").current_view_transform
    output = transform(names, images)
    assert len(output) == 4
    assert np.array_equal(np.asarray(output[1])[:10], array[:10])
    assert not np.array_equal(np.asarray(output[1])[10:], array[10:])
    assert np.array_equal(np.asarray(output[0]), array)


def test_fused_front_frame_scope_targets_history_without_changing_count() -> None:
    images = [Image.fromarray(np.full((20, 30, 3), index * 20, dtype=np.uint8)) for index in range(10)]
    images[-1] = Image.fromarray(np.tile(np.arange(30, dtype=np.uint8), (20, 1))[:, :, None].repeat(3, axis=2))
    transform = MODULE.variant_inputs("fused_front_last_lower_blur", "go").history_transform
    output = transform(images)
    assert len(output) == 10
    assert np.array_equal(np.asarray(output[0]), np.asarray(images[0]))
    assert np.array_equal(np.asarray(output[-1])[:10], np.asarray(images[-1])[:10])
    assert not np.array_equal(np.asarray(output[-1])[10:], np.asarray(images[-1])[10:])


def test_action_metrics_use_h8_and_h16_endpoints() -> None:
    trajectory = np.zeros((16, 4), dtype=np.float64)
    trajectory[:, 0] = np.arange(1, 17)
    trajectory[:, 1] = np.linspace(-0.1, -1.6, 16)
    h8 = MODULE._trajectory_metrics(trajectory, 8)
    h16 = MODULE._trajectory_metrics(trajectory, 16)
    assert h8["endpoint_x_m"] == 8.0
    assert h16["endpoint_x_m"] == 16.0
    assert h8["lateral_direction"] == "right"
