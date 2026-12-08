#!/usr/bin/env python3
"""从 client_result.json 导出 RTC 预测衔接、关节反馈位置和估算速度图。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


LIMITATIONS = [
    "Full chunks are raw policy predictions; shaded windows are requested plans, not executed rows.",
    "RTC prefixes are the recorded committed model inputs, not reconstructed predictions.",
    "Execution status describes the apply call only; published commands and tracking error are unavailable.",
    "Prediction x is relative model step; feedback x is relative recorded feedback time.",
    "Signed velocity is a finite difference of feedback positions, not instantaneous sensor velocity.",
    "Older artifacts may omit first/synchronous chunks; interrupted or motion-disabled runs may lack feedback.",
]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _matrix(value: Any) -> np.ndarray | None:
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.ndim != 2 or 0 in matrix.shape or not np.isfinite(matrix).all():
        return None
    return matrix


def action_dimensions(episode: dict[str, Any], width: int) -> list[dict[str, Any]]:
    """Use explicit backend metadata, never infer robot layout from width."""
    metadata = episode.get("action_dimensions") or []
    by_index = {
        _integer(item.get("index")): item
        for item in metadata
        if isinstance(item, dict)
    }
    dimensions = []
    for index in range(width):
        item = by_index.get(index, {})
        dimensions.append(
            {
                "index": index,
                "name": str(item.get("name") or f"action_{index}"),
                "unit": str(item.get("unit") or "action units"),
                "group": str(item.get("group") or ""),
                "feedback_timestamp_key": item.get("feedback_timestamp_key"),
            }
        )
    return dimensions


def prediction_comparisons(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Prepare independent adjacent-call comparisons on relative model steps."""
    comparisons = []
    previous = None
    for index, step in enumerate(episode.get("steps") or []):
        if not isinstance(step, dict):
            previous = None
            continue
        chunk = _matrix(step.get("continuous_action"))
        if chunk is None:
            previous = None
            continue
        call = _integer(step.get("call"))
        status = step.get("action_execution_status") or "unknown"
        eligible = status in {"completed", "unknown"} and not step.get("error")
        horizon = _integer(step.get("chunk_execute_horizon"))
        prefix_length = _integer(step.get("rtc_prefix_length")) or 0
        prefix = _matrix(step.get("rtc_action_prefix"))
        notes = []
        if prefix is not None and prefix.shape[1] != chunk.shape[1]:
            notes.append("Recorded prefix width does not match prediction; prefix omitted.")
            prefix = None
        if prefix_length > 0 and prefix is None:
            notes.append("Requested RTC prefix is absent or invalid; it was not reconstructed.")
        if prefix is not None and len(prefix) != prefix_length:
            notes.append("Recorded prefix length differs from response prefix length.")
        if status == "unknown":
            notes.append("Legacy artifact has no action execution status.")
        paired = (
            eligible
            and previous is not None
            and previous["eligible"]
            and call is not None
            and previous["call"] is not None
            and call == previous["call"] + 1
            and previous["chunk"].shape[1] == chunk.shape[1]
            and previous["execute_horizon"] is not None
            and 0 < previous["execute_horizon"] <= len(previous["chunk"])
        )
        if not paired:
            notes.append("No adjacent successful comparison; this prediction is shown independently.")
        item = {
            "step_index": index,
            "call": call,
            "execution_status": status,
            "eligible": eligible,
            "chunk": chunk,
            "x": np.arange(len(chunk)),
            "previous_chunk": previous["chunk"] if paired else None,
            "previous_x": (
                np.arange(len(previous["chunk"])) - previous["execute_horizon"]
                if paired else None
            ),
            "previous_call": previous["call"] if paired else None,
            "execute_horizon": horizon,
            "planned_start": max(0, prefix_length),
            "prefix": prefix,
            "notes": notes,
            "timing": {
                key: step.get(key)
                for key in (
                    "rtc_inference_ms", "rtc_measured_delay_steps", "rtc_scheduled_delay_steps",
                    "rtc_prefix_length", "action_chunking", "rtc_strategy",
                )
            },
        }
        comparisons.append(item)
        previous = item
    return comparisons


def feedback_series(
    episode: dict[str, Any], dimensions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Split traces at missing or non-increasing time; difference within runs only."""
    trace = episode.get("rtc_feedback_trace") or []
    series = []
    for dimension in dimensions:
        key = dimension["feedback_timestamp_key"]
        sample_positions: list[float] = []
        runs: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []
        invalid = 0
        discontinuities = 0
        for sample in trace:
            sample = sample if isinstance(sample, dict) else {}
            timestamps = sample.get("timestamps")
            timestamp = _number(timestamps.get(key)) if isinstance(timestamps, dict) and key else None
            positions = sample.get("positions")
            index = dimension["index"]
            position = (
                _number(positions[index])
                if isinstance(positions, list) and index < len(positions) else None
            )
            sample_positions.append(position if position is not None else float("nan"))
            if timestamp is None or position is None:
                invalid += 1
                if current:
                    runs.append(current)
                current = []
                continue
            if current and timestamp <= current[-1][0]:
                discontinuities += 1
                runs.append(current)
                current = []
            current.append((timestamp, position))
        if current:
            runs.append(current)
        notes = []
        if not key:
            notes.append("Missing explicit feedback timestamp mapping; positions use sample index and velocity is unavailable.")
        elif not runs:
            notes.append("No valid position/time samples for this dimension.")
        if invalid:
            notes.append(f"{invalid} samples have missing or invalid position/time; lines break at these samples.")
        if discontinuities:
            notes.append(f"{discontinuities} non-increasing timestamps split the trace; no derivative crosses them.")
        series.append({"dimension": dimension, "runs": runs, "notes": notes,
                       "sample_positions": np.asarray(sample_positions),
                       "invalid_samples": invalid, "time_discontinuities": discontinuities})
    origin = min((run[0][0] for item in series for run in item["runs"]), default=0.0)
    for item in series:
        prepared = []
        for run in item["runs"]:
            values = np.asarray(run)
            velocity = np.full(len(values), np.nan)
            velocity[1:] = np.diff(values[:, 1]) / np.diff(values[:, 0])
            prepared.append({"time": values[:, 0] - origin,
                             "position": values[:, 1], "velocity": velocity})
        item["runs"] = prepared
        item["time_origin"] = origin
    return series


def _save_figure(figure, path: Path) -> list[str]:
    paths = []
    for extension in ("png", "pdf"):
        target = path.with_suffix(f".{extension}")
        figure.savefig(target, dpi=150, bbox_inches="tight")
        paths.append(str(target))
    return paths


def render_episode(source: Path, output: Path) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episode = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(episode, dict):
        raise ValueError("client_result.json must contain an episode object")
    output.mkdir(parents=True, exist_ok=True)
    comparisons = prediction_comparisons(episode)
    trace = episode.get("rtc_feedback_trace") or []
    width = max((item["chunk"].shape[1] for item in comparisons), default=0)
    for sample in trace:
        if isinstance(sample, dict) and isinstance(sample.get("positions"), list):
            width = max(width, len(sample["positions"]))
    dimensions = action_dimensions(episode, width)
    report: dict[str, Any] = {
        "source": str(source.resolve()), "episode_id": episode.get("episode_id"),
        "plots": [], "predictions": [], "feedback": [], "notes": [],
    }
    for item in comparisons:
        count = item["chunk"].shape[1]
        figure, axes = plt.subplots(math.ceil(count / 2), 2, squeeze=False,
                                    figsize=(13, 2.7 * math.ceil(count / 2) + 1.2))
        for index, axis in enumerate(axes.flat):
            if index >= count:
                axis.set_visible(False)
                continue
            if item["previous_chunk"] is not None:
                axis.plot(item["previous_x"], item["previous_chunk"][:, index],
                          color="#7586a6", label="Previous prediction", linewidth=1.4)
            axis.plot(item["x"], item["chunk"][:, index], color="#2367b0",
                      label="Current prediction", linewidth=1.7)
            if item["prefix"] is not None:
                axis.plot(np.arange(len(item["prefix"])), item["prefix"][:, index],
                          color="#ba4b24", marker="o", markersize=3,
                          label="Committed RTC prefix (model input)", linewidth=2.0)
            end = item["execute_horizon"]
            if end is not None and item["planned_start"] < end <= len(item["chunk"]):
                axis.axvspan(item["planned_start"], end, color="#f6b84d", alpha=.14,
                             label="Requested window (plan)")
            axis.axvline(0, color="#b4b8c0", linewidth=.7, linestyle=":")
            axis.set(title=dimensions[index]["name"], xlabel="Model step relative to current chunk",
                     ylabel=dimensions[index]["unit"])
            axis.grid(alpha=.18)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .965),
                      ncol=2, frameon=False, fontsize=9)
        timing = item["timing"]
        figure.suptitle(
            f"RTC prediction | call {item['call']} | apply: {item['execution_status']}\n"
            f"prefix={timing['rtc_prefix_length']}  measured delay={timing['rtc_measured_delay_steps']}  "
            f"scheduled delay={timing['rtc_scheduled_delay_steps']}  inference={timing['rtc_inference_ms']} ms",
            fontsize=11, y=1.01,
        )
        figure.text(.5, .006, "Predictions and planned windows do not identify published or executed commands.",
                    ha="center", fontsize=9, color="#555555")
        figure.tight_layout(rect=(0, .03, 1, .91))
        report["plots"].extend(_save_figure(figure, output / f"prediction_{item['step_index']:04d}"))
        plt.close(figure)
        report["predictions"].append({
            key: item[key] for key in (
                "step_index", "call", "previous_call", "execution_status", "execute_horizon", "timing", "notes"
            )
        })
    feedback = feedback_series(episode, dimensions)
    if dimensions:
        figure, axes = plt.subplots(len(dimensions), 2, squeeze=False,
                                    figsize=(13, 2.5 * len(dimensions) + 1))
        for item, pair in zip(feedback, axes):
            dimension = item["dimension"]
            for run in item["runs"]:
                pair[0].plot(run["time"], run["position"], ".-", color="#2367b0", markersize=3)
                pair[1].plot(run["time"], run["velocity"], ".-", color="#a34354", markersize=3)
            for axis in pair:
                axis.set_xlabel("Relative feedback time (s)")
                axis.grid(alpha=.18)
            pair[0].set(title=f"{dimension['name']} | measured position", ylabel=dimension["unit"])
            pair[1].set(title=f"{dimension['name']} | estimated signed velocity", ylabel=f"{dimension['unit']}/s")
            sample_positions = item["sample_positions"]
            has_sample_positions = np.isfinite(sample_positions).any()
            if not dimension["feedback_timestamp_key"] and has_sample_positions:
                pair[0].plot(np.arange(len(sample_positions)), sample_positions, ".-", color="#2367b0", markersize=3)
                pair[0].set_xlabel("Recorded feedback sample (time mapping unavailable)")
                pair[1].text(.5, .5, "Feedback timestamp mapping unavailable", transform=pair[1].transAxes,
                             ha="center", color="#777777")
            elif not item["runs"]:
                for axis in pair:
                    axis.text(.5, .5, "No matched position/time samples", transform=axis.transAxes,
                              ha="center", color="#777777")
            elif not any(np.isfinite(run["velocity"]).any() for run in item["runs"]):
                pair[1].text(.5, .5, "No consecutive increasing timestamps", transform=pair[1].transAxes,
                             ha="center", color="#777777")
            report["feedback"].append({
                "dimension": dimension,
                "sample_count": (
                    sum(len(run["time"]) for run in item["runs"])
                    if dimension["feedback_timestamp_key"] else int(np.isfinite(sample_positions).sum())
                ),
                "velocity_count": sum(int(np.isfinite(run["velocity"]).sum()) for run in item["runs"]),
                "time_origin": item["time_origin"], "invalid_samples": item["invalid_samples"],
                "time_discontinuities": item["time_discontinuities"], "notes": item["notes"],
            })
        figure.suptitle("Recorded joint feedback | position and finite-difference velocity", fontsize=13)
        figure.text(.5, .004, "Missing/non-increasing timestamps break lines. Feedback coverage depends on the recorded artifact.",
                    ha="center", fontsize=9, color="#555555")
        figure.tight_layout(rect=(0, .025, 1, .97))
        report["plots"].extend(_save_figure(figure, output / "feedback"))
        plt.close(figure)
    if not comparisons:
        report["notes"].append("No finite continuous_action chunks were recorded.")
    if not trace:
        report["notes"].append("No RTC feedback was recorded; no measured velocity is available.")
    report["feedback_samples_recorded"] = len(trace)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="client_result.json or a directory containing episode results recursively")
    parser.add_argument("--output", type=Path,
                        help="Output directory; defaults to input directory / rtc_diagnostics")
    args = parser.parse_args(argv)
    source = args.input.expanduser().resolve()
    if not source.exists():
        parser.error(f"Input does not exist: {source}")
    if source.is_file() and source.name != "client_result.json":
        parser.error("File input must be named client_result.json")
    sources = [source] if source.is_file() else sorted(source.rglob("client_result.json"))
    if not sources:
        parser.error("No client_result.json files found")
    root = source.parent if source.is_file() else source
    output = (args.output.expanduser().resolve() if args.output else root / "rtc_diagnostics")
    output.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"source_input": str(source), "limitations": LIMITATIONS,
                               "episodes": [], "errors": []}
    for path in sources:
        destination = output if source.is_file() else output / path.parent.relative_to(root)
        try:
            summary["episodes"].append(render_episode(path, destination))
        except (OSError, ValueError, TypeError) as exc:
            summary["errors"].append({"source": str(path), "error": str(exc)})
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary_path)
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
