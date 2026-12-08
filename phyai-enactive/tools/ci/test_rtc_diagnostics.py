"""Offline diagnostics preserve prediction, committed-prefix and feedback semantics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.eval import plot_rtc_diagnostics as diagnostics


def _step(call: int, *, status: str = "completed", delay: int = 0) -> dict:
    return {
        "call": call,
        "continuous_action": [[float(index), .001 * index] for index in range(6)],
        "chunk_execute_horizon": 3,
        "rtc_prefix_length": delay,
        "rtc_action_prefix": [[-5.0, .05] for _ in range(delay)] if delay else None,
        "action_execution_status": status,
        "action_chunking": "rtc",
        "rtc_strategy": "trained-prefix",
        "rtc_measured_delay_steps": delay + 1,
        "rtc_scheduled_delay_steps": delay,
        "rtc_inference_ms": 23.0 + call,
    }


def _dimensions() -> list[dict]:
    return [
        {"index": 0, "name": "hinge", "unit": "rad", "group": "arm",
         "feedback_timestamp_key": "arm_clock"},
        {"index": 1, "name": "gripper", "unit": "m", "group": "gripper",
         "feedback_timestamp_key": "gripper_clock"},
    ]


def test_adjacent_prediction_alignment_uses_window_and_recorded_safe_prefix() -> None:
    steps = [_step(0), _step(1, delay=2), _step(2, delay=1)]
    steps[1]["chunk_execute_horizon"] = 4
    comparisons = diagnostics.prediction_comparisons({"steps": steps})
    assert comparisons[0]["previous_chunk"] is None
    assert comparisons[0]["prefix"] is None
    np.testing.assert_array_equal(comparisons[1]["previous_x"], np.arange(6) - 3)
    np.testing.assert_array_equal(comparisons[2]["previous_x"], np.arange(6) - 4)
    np.testing.assert_array_equal(comparisons[1]["x"], np.arange(6))
    np.testing.assert_array_equal(comparisons[1]["prefix"], [[-5.0, .05], [-5.0, .05]])
    assert not np.array_equal(comparisons[1]["prefix"], comparisons[1]["chunk"][:2])
    assert comparisons[2]["planned_start"] == 1
    assert comparisons[2]["timing"]["rtc_scheduled_delay_steps"] == 1
    assert comparisons[2]["timing"]["rtc_measured_delay_steps"] == 2


@pytest.mark.parametrize("status", ["failed", "not_started", "not_requested"])
def test_failures_and_call_gaps_break_prediction_comparisons(status: str) -> None:
    steps = [_step(0), _step(1, status=status), _step(2), _step(4), _step(5)]
    comparisons = diagnostics.prediction_comparisons({"steps": steps})
    assert [item["previous_call"] for item in comparisons] == [None, None, None, None, 4]
    assert comparisons[1]["execution_status"] == status


def test_missing_chunks_and_legacy_prefix_are_not_reconstructed() -> None:
    first, second = _step(0), _step(2, delay=2)
    second.pop("action_execution_status")
    second.pop("rtc_action_prefix")
    comparisons = diagnostics.prediction_comparisons({"steps": [first, {"call": 1}, second]})
    assert comparisons[1]["previous_chunk"] is None
    assert comparisons[1]["prefix"] is None
    assert comparisons[1]["execution_status"] == "unknown"
    assert any("not reconstructed" in note for note in comparisons[1]["notes"])


def test_feedback_signed_velocity_respects_units_and_per_dimension_clocks() -> None:
    episode = {
        "action_dimensions": _dimensions(),
        "rtc_feedback_trace": [
            {"action_step": 0, "positions": [1, .1], "timestamps": {"arm_clock": 10, "gripper_clock": 10}},
            {"action_step": 1, "positions": [.5, .2], "timestamps": {"arm_clock": 10.5, "gripper_clock": 12}},
            {"action_step": 2, "positions": [.75, .1], "timestamps": {"arm_clock": 11, "gripper_clock": 14}},
        ],
    }
    dimensions = diagnostics.action_dimensions(episode, 2)
    series = diagnostics.feedback_series(episode, dimensions)
    np.testing.assert_allclose(series[0]["runs"][0]["time"], [0, .5, 1])
    np.testing.assert_allclose(series[0]["runs"][0]["velocity"][1:], [-1, .5])
    np.testing.assert_allclose(series[1]["runs"][0]["time"], [0, 2, 4])
    np.testing.assert_allclose(series[1]["runs"][0]["velocity"][1:], [.05, -.05])
    assert dimensions[1]["unit"] == "m"
    assert dimensions[0]["unit"] == "rad"


def test_duplicate_backward_and_missing_feedback_time_break_lines_and_derivatives() -> None:
    episode = {
        "action_dimensions": _dimensions()[:1],
        "rtc_feedback_trace": [
            {"positions": [position], "timestamps": {"arm_clock": timestamp}}
            for position, timestamp in [(0, 10), (1, 11), (100, 11), (101, 12),
                                        (200, 9), (201, 10), (999, None), (300, 14)]
        ],
    }
    series = diagnostics.feedback_series(episode, diagnostics.action_dimensions(episode, 1))[0]
    assert [len(run["time"]) for run in series["runs"]] == [2, 2, 2, 1]
    assert series["time_discontinuities"] == 2
    assert series["invalid_samples"] == 1
    for run in series["runs"]:
        assert np.isnan(run["velocity"][0])
        np.testing.assert_array_equal(run["velocity"][1:], np.ones(len(run["time"]) - 1))
    assert series["runs"][-1]["position"].tolist() == [300.0]


def test_unknown_metadata_does_not_guess_arm_clocks_even_for_fourteen_dimensions() -> None:
    episode = {"rtc_feedback_trace": [
        {"positions": [0.0] * 14, "timestamps": {"left": 10, "right": 10}},
        {"positions": [1.0] * 14, "timestamps": {"left": 11, "right": 11}},
    ]}
    dimensions = diagnostics.action_dimensions(episode, 14)
    assert all(item["unit"] == "action units" for item in dimensions)
    assert dimensions[7]["name"] == "action_7"
    series = diagnostics.feedback_series(episode, dimensions)
    assert all(not item["runs"] for item in series)
    np.testing.assert_array_equal(series[7]["sample_positions"], [0.0, 1.0])
    assert all(any("timestamp mapping" in note for note in item["notes"]) for item in series)
    assert all(not item["runs"] for item in diagnostics.feedback_series({}, dimensions))


def test_cli_exports_nested_results_without_modifying_input_and_draws_prefix(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "run" / "episode" / "client_result.json"
    source.parent.mkdir(parents=True)
    episode = {"episode_id": "synthetic", "steps": [_step(0, delay=1)],
               "action_dimensions": _dimensions()}
    source.write_text(json.dumps(episode), encoding="utf-8")
    original_bytes = source.read_bytes()
    saved_figures = []
    save = diagnostics._save_figure

    def capture(figure, path):
        saved_figures.append(figure)
        return save(figure, path)

    monkeypatch.setattr(diagnostics, "_save_figure", capture)
    assert diagnostics.main(["--input", str(source.parent.parent)]) == 0
    summary = json.loads((source.parent.parent / "rtc_diagnostics" / "summary.json").read_text())
    assert source.read_bytes() == original_bytes
    report = summary["episodes"][0]
    assert report["feedback_samples_recorded"] == 0
    assert any("No RTC feedback" in note for note in report["notes"])
    assert len(report["plots"]) == 4
    assert {Path(path).suffix for path in report["plots"]} == {".png", ".pdf"}
    assert all(Path(path).is_file() for path in report["plots"])
    prediction = saved_figures[0].axes[0]
    prefix_line = next(line for line in prediction.lines if line.get_label().startswith("Committed RTC prefix"))
    assert prefix_line.get_ydata().tolist() == [-5.0]
    assert all("executed" not in line.get_label().lower() for line in prediction.lines)
    assert saved_figures[1].axes[3].get_ylabel() == "m/s"


def test_file_input_default_and_explicit_output_paths(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "client_result.json"
    source.write_text('{"steps": []}', encoding="utf-8")
    calls = []
    monkeypatch.setattr(diagnostics, "render_episode", lambda path, output: calls.append((path, output)) or {})
    assert diagnostics.main(["--input", str(source)]) == 0
    assert calls[-1][1] == tmp_path / "rtc_diagnostics"
    assert diagnostics.main(["--input", str(source), "--output", str(tmp_path / "custom")]) == 0
    assert calls[-1][1] == tmp_path / "custom"
