#!/usr/bin/env python3
"""Build a CPU-only, step-aligned failure timeline for a NavBench run.

The analyzer joins four immutable artifact sources:

* decision observations and the executed h8 prefix from ``episodes/*/frames.jsonl``;
* full h16 model trajectories and saved generator attention from an exact replay root;
* GT reference paths from the NavBench dataset shards;
* collisions, surface failures, termination, and final benchmark metrics.

The temporal contract is explicit: the model sees observation ``t``, emits h16,
the client executes its h8 prefix, and observation ``t + 1`` is the measured
execution outcome.  The output is diagnostic evidence, not a new eval/runtime
entrypoint and not a claim that the GT reference is the only valid route.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import numpy as np


VIEW_NAMES = ("front", "left", "right", "rear")
DIRECTIONAL = {"left", "right"}


@dataclass(frozen=True)
class Projection:
    distance_m: float
    progress_m: float
    point_xy_m: np.ndarray
    tangent_xy: np.ndarray


@dataclass(frozen=True)
class ReferencePath:
    points_xy_m: np.ndarray
    segment_lengths_m: np.ndarray
    cumulative_m: np.ndarray

    @property
    def length_m(self) -> float:
        return float(self.cumulative_m[-1])


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    return rows


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build_reference_path(points_xyz_cm: Iterable[Iterable[float]]) -> ReferencePath:
    points = np.asarray([[float(row[0]), float(row[1])] for row in points_xyz_cm], dtype=np.float64) / 100.0
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
        raise ValueError("reference path must contain at least two XY points")
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    keep = np.concatenate(([True], lengths > 1e-9))
    points = points[keep]
    if len(points) < 2:
        raise ValueError("reference path contains no non-zero segment")
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    return ReferencePath(points, lengths, cumulative)


def project_to_reference(
    reference: ReferencePath,
    point_xy_m: Iterable[float],
    *,
    min_progress_m: float = 0.0,
) -> Projection:
    """Project onto the closest eligible point at or after ``min_progress_m``."""

    point = np.asarray(list(point_xy_m), dtype=np.float64)[:2]
    starts = reference.points_xy_m[:-1]
    deltas = np.diff(reference.points_xy_m, axis=0)
    lengths_sq = np.square(reference.segment_lengths_m)
    fractions = np.einsum("ij,ij->i", point - starts, deltas) / lengths_sq
    fractions = np.clip(fractions, 0.0, 1.0)
    minimum_fractions = np.clip(
        (float(min_progress_m) - reference.cumulative_m[:-1]) / reference.segment_lengths_m,
        0.0,
        1.0,
    )
    fractions = np.maximum(fractions, minimum_fractions)
    eligible = reference.cumulative_m[1:] >= float(min_progress_m) - 1e-9
    projected = starts + fractions[:, None] * deltas
    distances = np.linalg.norm(projected - point, axis=1)
    distances[~eligible] = np.inf
    index = int(np.argmin(distances))
    if not math.isfinite(float(distances[index])):
        index = len(distances) - 1
        fractions[index] = 1.0
        projected[index] = reference.points_xy_m[-1]
        distances[index] = np.linalg.norm(projected[index] - point)
    tangent = deltas[index] / reference.segment_lengths_m[index]
    return Projection(
        distance_m=float(distances[index]),
        progress_m=float(reference.cumulative_m[index] + fractions[index] * reference.segment_lengths_m[index]),
        point_xy_m=projected[index],
        tangent_xy=tangent,
    )


def point_at_progress(reference: ReferencePath, progress_m: float) -> np.ndarray:
    progress = min(max(float(progress_m), 0.0), reference.length_m)
    index = min(int(np.searchsorted(reference.cumulative_m, progress, side="right") - 1), len(reference.segment_lengths_m) - 1)
    fraction = (progress - reference.cumulative_m[index]) / reference.segment_lengths_m[index]
    return reference.points_xy_m[index] + fraction * (
        reference.points_xy_m[index + 1] - reference.points_xy_m[index]
    )


def _ue_world_body_axes(yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical body-forward/body-left axes expressed in UE world XY."""

    yaw = math.radians(float(yaw_deg))
    forward = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    # UE world/body uses +Y right while the canonical action contract uses +Y
    # left.  UE AgentRight is [-sin(yaw), cos(yaw)], so canonical body-left is
    # its negation.
    left = np.asarray([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    return forward, left


def world_delta_to_body(delta_xy_m: Iterable[float], yaw_deg: float) -> np.ndarray:
    """Convert UE world XY into canonical x-forward/y-left at the decision pose."""

    delta = np.asarray(list(delta_xy_m), dtype=np.float64)[:2]
    forward, left = _ue_world_body_axes(yaw_deg)
    return np.asarray([float(delta @ forward), float(delta @ left)], dtype=np.float64)


def body_point_to_world(
    body_xy_m: Iterable[float],
    origin_xy_m: Iterable[float],
    yaw_deg: float,
) -> np.ndarray:
    body = np.asarray(list(body_xy_m), dtype=np.float64)[:2]
    origin = np.asarray(list(origin_xy_m), dtype=np.float64)[:2]
    forward, left = _ue_world_body_axes(yaw_deg)
    return origin + body[0] * forward + body[1] * left


def lateral_direction(value_m: float | None, threshold_m: float) -> str:
    if value_m is None or not math.isfinite(float(value_m)):
        return "unavailable"
    if float(value_m) > float(threshold_m):
        return "left"
    if float(value_m) < -float(threshold_m):
        return "right"
    return "center"


def first_sustained_index(values: list[float], threshold: float, count: int) -> int | None:
    if count <= 0:
        raise ValueError("sustained count must be positive")
    run = 0
    for index, value in enumerate(values):
        run = run + 1 if math.isfinite(value) and value >= threshold else 0
        if run >= count:
            return index - count + 1
    return None


def _load_dataset_episodes(
    dataset_root: Path,
    *,
    task_type: str,
    split: str,
    episode_ids: set[str],
) -> dict[str, dict[str, Any]]:
    manifest_path = dataset_root / task_type / f"{split}.json"
    manifest = _read_json(manifest_path)
    episodes: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("shards") or []:
        shard_path = manifest_path.parent / str(entry["path"])
        shard = _read_json(shard_path)
        for episode in shard.get("episodes") or []:
            episode_id = str(episode.get("episode_id") or "")
            if episode_id in episode_ids:
                episodes[episode_id] = episode
        if len(episodes) == len(episode_ids):
            break
    missing = sorted(episode_ids - set(episodes))
    if missing:
        raise ValueError(f"dataset is missing {len(missing)} requested episodes: {missing[:8]}")
    return episodes


def _load_raw_step_index(raw_root: Path) -> dict[tuple[str, int], Path]:
    index: dict[tuple[str, int], Path] = {}
    for metadata_path in sorted(raw_root.glob("episodes/*/enactive_explain/sample_*/metadata.json")):
        metadata = _read_json(metadata_path)
        key = (str(metadata.get("episode_id") or metadata_path.parents[2].name), int(metadata.get("step_id", -1)))
        if key[1] < 0:
            continue
        if key in index:
            raise ValueError(f"duplicate raw explain step {key}: {index[key]} and {metadata_path}")
        index[key] = metadata_path.parent
    return index


def _trajectory_from_raw(sample_dir: Path | None, frame: dict[str, Any]) -> tuple[list[list[float]], bool, dict[str, Any]]:
    if sample_dir is not None:
        metadata = _read_json(sample_dir / "metadata.json")
        decision = metadata.get("decision") or {}
        extra = decision.get("response_extra") or {}
        trajectory = extra.get("trajectory") or decision.get("trajectory") or []
        return trajectory, bool(extra.get("stop", False)), metadata
    parsed = frame.get("parsed_action") or {}
    if parsed.get("kind") == "stop":
        return [], True, {}
    values = parsed.get("values") or []
    if not values:
        return [], False, {}
    cumulative = np.cumsum(np.asarray(values, dtype=np.float64), axis=0)
    return cumulative.tolist(), False, {}


def _infer_merge(thw_rows: list[list[int]], token_count: int) -> int:
    for merge in (2, 1, 4, 3, 5, 6, 8):
        counts = []
        for row in thw_rows:
            t, height, width = (int(row[0]), int(row[1]), int(row[2]))
            if height % merge or width % merge:
                counts = []
                break
            counts.append(t * (height // merge) * (width // merge))
        if counts and sum(counts) == token_count:
            return merge
    raise ValueError(f"cannot infer visual spatial merge for token_count={token_count}, grids={thw_rows}")


def _region_stats(values: np.ndarray) -> dict[str, float | int]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0, "max": float("nan"), "mean": float("nan")}
    return {"count": int(finite.size), "max": float(np.max(finite)), "mean": float(np.mean(finite))}


def _winner(left: float, right: float) -> str:
    if not math.isfinite(left) or not math.isfinite(right):
        return "unavailable"
    if left > right:
        return "left"
    if right > left:
        return "right"
    return "tie"


def _comparison(left_values: np.ndarray, right_values: np.ndarray) -> dict[str, Any]:
    left = _region_stats(left_values)
    right = _region_stats(right_values)
    return {
        "left": left,
        "right": right,
        "max_winner": _winner(float(left["max"]), float(right["max"])),
        "mean_winner": _winner(float(left["mean"]), float(right["mean"])),
    }


def attention_regions(sample_dir: Path | None) -> dict[str, Any] | None:
    if sample_dir is None:
        return None
    attention_path = sample_dir / "attention_average_per_token.npy"
    tokens_path = sample_dir / "tokens.json"
    grids_path = sample_dir / "visual_token_grids.json"
    if not attention_path.is_file() or not tokens_path.is_file() or not grids_path.is_file():
        return None
    attention = np.load(attention_path)
    tokens = _read_json(tokens_path).get("tokens") or []
    image_indices = sorted(int(token["index"]) for token in tokens if token.get("segment") == "image")
    thw_rows = _read_json(grids_path).get("image_grid_thw") or []
    if len(thw_rows) != len(VIEW_NAMES) or not image_indices:
        return None
    merge = _infer_merge(thw_rows, len(image_indices))
    maps: dict[str, np.ndarray] = {}
    offset = 0
    for name, row in zip(VIEW_NAMES, thw_rows, strict=True):
        t, height, width = (int(row[0]), int(row[1]), int(row[2]))
        grid_height, grid_width = height // merge, width // merge
        count = t * grid_height * grid_width
        indices = image_indices[offset : offset + count]
        offset += count
        values = np.asarray([float(attention[index]) for index in indices], dtype=np.float64)
        maps[name] = values.reshape(t, grid_height, grid_width)[-1]
    if offset != len(image_indices):
        raise ValueError(f"unused image tokens in {sample_dir}: used={offset} total={len(image_indices)}")

    lower = {name: values[values.shape[0] // 2 :, :] for name, values in maps.items()}
    front = lower["front"]
    midpoint = front.shape[1] // 2
    front_left = front[:, :midpoint]
    front_right = front[:, front.shape[1] - midpoint :]
    side_left = lower["left"]
    side_right = lower["right"]
    return {
        "scope": "lower_half_visual_tokens",
        "front_center_column_excluded": bool(front.shape[1] % 2),
        "grid_shape": [int(maps["front"].shape[0]), int(maps["front"].shape[1])],
        "side_views_lower": _comparison(side_left, side_right),
        "front_halves_lower": _comparison(front_left, front_right),
        "combined_front_side_lower": _comparison(
            np.concatenate((front_left.reshape(-1), side_left.reshape(-1))),
            np.concatenate((front_right.reshape(-1), side_right.reshape(-1))),
        ),
        "views": {
            name: {"full": _region_stats(maps[name]), "lower": _region_stats(lower[name])}
            for name in VIEW_NAMES
        },
    }


def _event_index(events: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    index: dict[tuple[str, int], dict[str, Any]] = defaultdict(
        lambda: {"collision_count": 0, "surface_failure_count": 0, "reasons": []}
    )
    for event in events:
        phase = str(event.get("phase") or "")
        if phase not in {"collision", "surface_query"}:
            continue
        event_step = int(event.get("step", 0))
        decision_step = max(0, event_step - 1)
        row = index[(str(event.get("episode_id") or ""), decision_step)]
        reason = str(event.get("reason") or "")
        if phase == "collision":
            row["collision_count"] += 1
        if phase == "surface_query" and (
            "no_hit" in reason or "height_out_of_range" in reason or "slope_exceeded" in reason
        ):
            row["surface_failure_count"] += 1
        if reason:
            row["reasons"].append(reason)
    return dict(index)


def _instruction_tags(instruction: str) -> list[str]:
    text = " " + instruction.lower().replace("-", " ") + " "
    tags = []
    for tag, phrases in {
        "turn_left": (" turn left ", " bear left ", " veer left "),
        "turn_right": (" turn right ", " bear right ", " veer right "),
        "straight": (" straight ", " forward ", " continue "),
        "stop": (" stop", " wait"),
        "turn_around": (" turn around ", " u turn "),
    }.items():
        if any(phrase in text for phrase in phrases):
            tags.append(tag)
    return tags


def _plan_metrics(
    trajectory: list[list[float]],
    *,
    horizon: int,
    origin_xy_m: np.ndarray,
    yaw_deg: float,
    reference: ReferencePath,
    current_projection: Projection,
) -> dict[str, Any]:
    usable = [row for row in trajectory[:horizon] if isinstance(row, list) and len(row) >= 2]
    if not usable:
        return {
            "horizon": horizon,
            "available": False,
            "endpoint_x_m": None,
            "endpoint_y_m": None,
            "endpoint_yaw_deg": None,
            "lateral_direction": "unavailable",
            "endpoint_reference_distance_m": None,
            "reference_progress_gain_m": None,
            "path_length_m": None,
        }
    body_xy = np.asarray([[float(row[0]), float(row[1])] for row in usable], dtype=np.float64)
    endpoint = body_xy[-1]
    world_endpoint = body_point_to_world(endpoint, origin_xy_m, yaw_deg)
    closest_projection = project_to_reference(reference, world_endpoint)
    progress_projection = project_to_reference(
        reference,
        world_endpoint,
        min_progress_m=max(0.0, current_projection.progress_m - 1.0),
    )
    points = np.vstack((np.zeros((1, 2), dtype=np.float64), body_xy))
    path_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    endpoint_yaw = float(usable[-1][3]) if len(usable[-1]) >= 4 else None
    return {
        "horizon": horizon,
        "available": True,
        "endpoint_x_m": float(endpoint[0]),
        "endpoint_y_m": float(endpoint[1]),
        "endpoint_yaw_deg": endpoint_yaw,
        # Match the browser's existing contract: every non-zero endpoint y is a
        # lateral bias, even when it is too small to constitute a turn.
        "lateral_direction": lateral_direction(float(endpoint[1]), 0.0),
        "endpoint_reference_distance_m": closest_projection.distance_m,
        "reference_progress_gain_m": progress_projection.progress_m - current_projection.progress_m,
        "path_length_m": path_length,
    }


def _relation_summary(step_rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = ("oracle_direction", "h8_direction", "h16_direction", "actual_direction")
    comparisons = ("side_views_lower", "front_halves_lower", "combined_front_side_lower")
    relations: dict[str, Any] = {}
    triples: dict[str, Counter[str]] = {comparison: Counter() for comparison in comparisons}
    for comparison in comparisons:
        for statistic in ("max", "mean"):
            attention_key = f"{statistic}_winner"
            for target in targets:
                same = opposite = other = 0
                for row in step_rows:
                    attention = row.get("attention") or {}
                    winner = ((attention.get(comparison) or {}).get(attention_key))
                    direction = row.get(target)
                    if winner in DIRECTIONAL and direction in DIRECTIONAL:
                        if winner == direction:
                            same += 1
                        else:
                            opposite += 1
                    else:
                        other += 1
                comparable = same + opposite
                relations[f"{comparison}.{statistic}_vs_{target}"] = {
                    "same": same,
                    "opposite": opposite,
                    "other": other,
                    "comparable": comparable,
                    "same_percent": 100.0 * same / comparable if comparable else None,
                }
        for row in step_rows:
            attention = row.get("attention") or {}
            winner = ((attention.get(comparison) or {}).get("mean_winner"))
            oracle = row.get("oracle_direction")
            action = row.get("h8_direction")
            if winner in DIRECTIONAL and oracle in DIRECTIONAL and action in DIRECTIONAL:
                triples[comparison][f"oracle={oracle}|h8={action}|attention={winner}"] += 1
    return {
        "pairwise": relations,
        "three_way_mean": {key: dict(value) for key, value in triples.items()},
    }


def _gpu_counterfactual_analysis(
    results_dir: Path,
    step_rows_by_episode: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    summary = _read_json(results_dir / "summary.json")
    records = _read_jsonl(results_dir / "records.jsonl")
    index: dict[tuple[str, int, str], dict[str, Any]] = {}
    for record in records:
        key = (str(record["episode_id"]), int(record["step_id"]), str(record["variant"]))
        if key in index:
            raise ValueError(f"duplicate GPU counterfactual record: {key}")
        index[key] = record
    expected = int(summary["selected_steps"]) * len(summary["variants"])
    if len(records) != expected or int(summary["records"]) != expected:
        raise ValueError(
            f"incomplete GPU counterfactuals in {results_dir}: records={len(records)} expected={expected}"
        )
    step_index = {
        (episode_id, int(row["step_id"])): row
        for episode_id, rows in step_rows_by_episode.items()
        for row in rows
    }
    comparisons = {
        "front_halves_lower": (
            "fused_front_left_lower_blur",
            "fused_front_right_lower_blur",
        ),
        "side_views_lower": ("left_lower_blur", "right_lower_blur"),
        "combined_front_side_lower": (
            "fused_left_pair_lower_blur",
            "fused_right_pair_lower_blur",
        ),
    }
    causal_alignment: dict[str, Any] = {}
    baseline_rows = [record for record in records if record["variant"] == "baseline"]
    for comparison, (left_variant, right_variant) in comparisons.items():
        for statistic in ("max", "mean"):
            hotter_larger = hotter_smaller = tied = unavailable = 0
            for baseline in baseline_rows:
                episode_id = str(baseline["episode_id"])
                step_id = int(baseline["step_id"])
                cpu_row = step_index.get((episode_id, step_id))
                attention = (cpu_row or {}).get("attention") or {}
                winner = ((attention.get(comparison) or {}).get(f"{statistic}_winner"))
                left = index.get((episode_id, step_id, left_variant))
                right = index.get((episode_id, step_id, right_variant))
                if winner not in DIRECTIONAL or left is None or right is None:
                    unavailable += 1
                    continue
                left_effect = float(left["delta_h8_endpoint_l2_m"])
                right_effect = float(right["delta_h8_endpoint_l2_m"])
                if math.isclose(left_effect, right_effect, rel_tol=0.0, abs_tol=1e-9):
                    tied += 1
                elif (winner == "left" and left_effect > right_effect) or (
                    winner == "right" and right_effect > left_effect
                ):
                    hotter_larger += 1
                else:
                    hotter_smaller += 1
            causal_alignment[f"{comparison}.{statistic}"] = {
                "hotter_side_larger_h8_effect": hotter_larger,
                "hotter_side_smaller_h8_effect": hotter_smaller,
                "effect_tie": tied,
                "unavailable": unavailable,
                "comparable": hotter_larger + hotter_smaller,
            }
    return {
        "results_dir": str(results_dir),
        "checkpoint": summary["checkpoint"],
        "device": summary["device"],
        "selected_steps": int(summary["selected_steps"]),
        "variants": list(summary["variants"]),
        "records": len(records),
        "baseline_exact_replays": int(summary["baseline_exact_replays"]),
        "peak_torch_memory_allocated_gib": summary.get("peak_torch_memory_allocated_gib"),
        "variant_summary": summary["variant_summary"],
        "attention_causal_sensitivity": causal_alignment,
    }


def _summary_stats(values: list[float]) -> dict[str, float | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(finite),
        "mean": mean(finite),
        "median": median(finite),
        "min": min(finite),
        "max": max(finite),
    }


def _phase(progress_fraction: float | None) -> str:
    if progress_fraction is None or not math.isfinite(float(progress_fraction)):
        return "unknown"
    if progress_fraction < 0.25:
        return "early_0_25pct"
    if progress_fraction <= 0.75:
        return "middle_25_75pct"
    return "late_75_100pct"


def _episode_signature(
    result: dict[str, Any],
    steps: list[dict[str, Any]],
    onset_index: int | None,
) -> str:
    if bool(result.get("success_3m")):
        return "success_3m"
    termination = str(result.get("termination_kind") or result.get("termination_reason") or "")
    if termination == "collision" or str(result.get("termination_reason") or "") == "persistent_collision":
        return "persistent_collision"
    if termination == "unsupported_surface":
        return "unsupported_surface"
    stop_steps = [row for row in steps if row["stop"]]
    if stop_steps and float(stop_steps[-1]["goal_distance_m"]) > 3.0:
        return "premature_stop_over_3m"
    if onset_index is not None:
        start = max(0, onset_index - 1)
        causal_rows = steps[start : onset_index + 1]
        if any(int(row["collision_count"]) > 0 for row in causal_rows):
            return "collision_associated_divergence"
        if any(bool(row["plan_error_signature"]) for row in causal_rows):
            return "model_plan_divergence"
        if any(bool(row["execution_mismatch"]) for row in causal_rows):
            return "execution_tracking_divergence"
        return "reference_divergence_unattributed"
    if str(result.get("termination_reason")) == "path_budget":
        return "path_budget_without_large_deviation"
    return "failed_without_sustained_1m_deviation"


def _select_gpu_steps(
    episodes: list[dict[str, Any]],
    step_rows_by_episode: dict[str, list[dict[str, Any]]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(category: str, episode: dict[str, Any], row: dict[str, Any], reason: str, priority: float) -> None:
        sample_dir = row.get("raw_sample_dir")
        source_snapshot = row.get("source_snapshot_relative")
        if not sample_dir or not source_snapshot:
            return
        candidates[category].append(
            {
                "category": category,
                "episode_id": episode["episode_id"],
                "step_id": int(row["step_id"]),
                "reason": reason,
                "priority": float(priority),
                "source_snapshot_relative": source_snapshot,
                "gt_progress_fraction": row["gt_progress_fraction"],
                "reference_deviation_m": row["reference_deviation_m"],
                "goal_distance_m": row["goal_distance_m"],
                "h8_direction": row["h8_direction"],
                "oracle_direction": row["oracle_direction"],
            }
        )

    for episode in episodes:
        episode_id = episode["episode_id"]
        rows = step_rows_by_episode[episode_id]
        onset_step = episode.get("first_sustained_deviation_step")
        if onset_step is not None:
            onset_index = next(index for index, row in enumerate(rows) if row["step_id"] == onset_step)
            causal_index = max(0, onset_index - 1)
            causal = rows[causal_index]
            stage = str(episode["failure_stage"])
            category = {
                "early_0_25pct": "early_pre_divergence",
                "middle_25_75pct": "middle_pre_divergence",
                "late_75_100pct": "late_pre_divergence",
            }.get(stage, "unknown_pre_divergence")
            add(
                category,
                episode,
                causal,
                "action at t immediately before sustained deviation observed at t+1",
                float(rows[onset_index]["reference_deviation_m"]),
            )
            add(
                "recovery_after_divergence",
                episode,
                rows[onset_index],
                "first decision after sustained deviation; tests recovery use of current observation",
                float(rows[onset_index]["reference_deviation_m"]),
            )
        collision_rows = [row for row in rows if int(row["collision_count"]) > 0]
        if collision_rows:
            worst = max(collision_rows, key=lambda row: (int(row["collision_count"]), float(row["reference_deviation_m"])))
            add(
                "collision_response",
                episode,
                worst,
                "decision whose executed h8 encountered collision",
                float(worst["collision_count"]) + float(worst["reference_deviation_m"]),
            )
        stop_rows = [row for row in rows if row["stop"] and float(row["goal_distance_m"]) > 3.0]
        if stop_rows:
            stop_row = stop_rows[-1]
            add(
                "premature_stop",
                episode,
                stop_row,
                "model STOP while more than 3m from GT goal",
                float(stop_row["goal_distance_m"]),
            )
        if bool(episode["success_3m"]):
            decisive = [row for row in rows if row["oracle_direction"] in DIRECTIONAL]
            control = decisive[0] if decisive else rows[min(len(rows) - 1, max(0, len(rows) // 2))]
            add(
                "success_control",
                episode,
                control,
                "successful 3m control at a representative decision",
                1.0,
            )

    category_order = (
        "early_pre_divergence",
        "middle_pre_divergence",
        "late_pre_divergence",
        "recovery_after_divergence",
        "collision_response",
        "premature_stop",
        "success_control",
        "unknown_pre_divergence",
    )
    for rows in candidates.values():
        rows.sort(key=lambda row: (-float(row["priority"]), row["episode_id"], row["step_id"]))
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    while len(selected) < limit:
        changed = False
        for category in category_order:
            rows = candidates.get(category) or []
            while rows and (rows[0]["episode_id"], rows[0]["step_id"]) in seen:
                rows.pop(0)
            if not rows:
                continue
            row = rows.pop(0)
            selected.append(row)
            seen.add((row["episode_id"], row["step_id"]))
            changed = True
            if len(selected) >= limit:
                break
        if not changed:
            break
    for index, row in enumerate(selected):
        row["selection_index"] = index
    return selected


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    eval_root = args.eval_root.resolve(strict=True)
    raw_root = args.raw_root.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run = _read_json(eval_root / "run.json")
    eval_payload = _read_json(eval_root / "eval_results.json")
    result_by_episode = {str(row["episode_id"]): row for row in eval_payload.get("episodes") or []}
    episode_ids = set(result_by_episode)
    if not episode_ids:
        raise ValueError("eval_results.json contains no episodes")
    dataset_episodes = _load_dataset_episodes(
        args.dataset_root.resolve(strict=True),
        task_type=str(run["task_type"]),
        split=str(run["split"]),
        episode_ids=episode_ids,
    )
    raw_index = _load_raw_step_index(raw_root)
    events = _read_jsonl(eval_root / "episode_events.jsonl")
    event_index = _event_index(events)

    step_rows: list[dict[str, Any]] = []
    step_rows_by_episode: dict[str, list[dict[str, Any]]] = {}
    episode_rows: list[dict[str, Any]] = []
    reference_validation_deltas: list[float] = []

    for episode_id in sorted(episode_ids):
        result = result_by_episode[episode_id]
        dataset_episode = dataset_episodes[episode_id]
        reference = build_reference_path(dataset_episode["evaluation"]["reference_path_cm"])
        goal_xy_m = np.asarray(dataset_episode["evaluation"]["goal_position_cm"][:2], dtype=np.float64) / 100.0
        episode_dir = eval_root / "episodes" / episode_id
        frames = sorted(_read_jsonl(episode_dir / "frames.jsonl"), key=lambda row: int(row["step"]))
        trajectory_meta_path = episode_dir / "trajectory_meta.json"
        recorded_deviation = {}
        if trajectory_meta_path.is_file():
            trajectory_meta = _read_json(trajectory_meta_path)
            recorded_deviation = {
                int(row["step_id"]): float(row["distance_cm"]) / 100.0
                for row in ((trajectory_meta.get("reference_deviation") or {}).get("steps") or [])
            }
        previous_progress = 0.0
        rows: list[dict[str, Any]] = []
        for frame_index, frame in enumerate(frames):
            step_id = int(frame["step"])
            observation = frame.get("observation") or {}
            position_xy_m = np.asarray(observation["pos_xyz_cm"][:2], dtype=np.float64) / 100.0
            yaw_deg = float(observation["yaw_deg"])
            closest_projection = project_to_reference(reference, position_xy_m)
            progress_projection = project_to_reference(
                reference,
                position_xy_m,
                min_progress_m=max(0.0, previous_progress - 1.0),
            )
            projection = Projection(
                distance_m=closest_projection.distance_m,
                progress_m=progress_projection.progress_m,
                point_xy_m=progress_projection.point_xy_m,
                tangent_xy=progress_projection.tangent_xy,
            )
            previous_progress = max(previous_progress, progress_projection.progress_m)
            if step_id in recorded_deviation:
                reference_validation_deltas.append(abs(projection.distance_m - recorded_deviation[step_id]))
            future_point = point_at_progress(
                reference,
                min(reference.length_m, projection.progress_m + float(args.oracle_lookahead_m)),
            )
            oracle_body = world_delta_to_body(future_point - position_xy_m, yaw_deg)
            oracle_direction = lateral_direction(float(oracle_body[1]), float(args.oracle_lateral_threshold_m))

            sample_dir = raw_index.get((episode_id, step_id))
            trajectory, stop, raw_metadata = _trajectory_from_raw(sample_dir, frame)
            h8 = _plan_metrics(
                trajectory,
                horizon=8,
                origin_xy_m=position_xy_m,
                yaw_deg=yaw_deg,
                reference=reference,
                current_projection=projection,
            )
            h16 = _plan_metrics(
                trajectory,
                horizon=16,
                origin_xy_m=position_xy_m,
                yaw_deg=yaw_deg,
                reference=reference,
                current_projection=projection,
            )
            actual_endpoint = None
            actual_direction = "unavailable"
            execution_l2 = None
            execution_mismatch = False
            if not stop and frame_index + 1 < len(frames):
                next_position_xy_m = np.asarray(
                    (frames[frame_index + 1].get("observation") or {})["pos_xyz_cm"][:2],
                    dtype=np.float64,
                ) / 100.0
                actual_endpoint = world_delta_to_body(next_position_xy_m - position_xy_m, yaw_deg)
                actual_direction = lateral_direction(float(actual_endpoint[1]), 0.0)
                if h8["available"]:
                    execution_l2 = float(
                        np.linalg.norm(
                            actual_endpoint
                            - np.asarray([h8["endpoint_x_m"], h8["endpoint_y_m"]], dtype=np.float64)
                        )
                    )
                    execution_mismatch = execution_l2 > float(args.execution_mismatch_m)

            event = event_index.get(
                (episode_id, step_id),
                {"collision_count": 0, "surface_failure_count": 0, "reasons": []},
            )
            plan_opposes_oracle = (
                oracle_direction in DIRECTIONAL
                and h8["lateral_direction"] in DIRECTIONAL
                and oracle_direction != h8["lateral_direction"]
            )
            plan_reference_regression = bool(
                h8["available"]
                and float(h8["endpoint_reference_distance_m"]) > projection.distance_m + float(args.plan_regression_m)
            )
            remaining_m = reference.length_m - projection.progress_m
            plan_no_progress = bool(
                h8["available"]
                and float(h8["path_length_m"]) >= 0.4
                and remaining_m > 1.0
                and float(h8["reference_progress_gain_m"]) < 0.1
            )
            replay_validation = raw_metadata.get("replay_validation") or (
                (raw_metadata.get("decision") or {}).get("replay_validation") or {}
            )
            source_snapshot_relative = (
                ((raw_metadata.get("config") or {}).get("source_snapshot"))
                or replay_validation.get("source_snapshot_relative")
            )
            attention = attention_regions(sample_dir)
            row = {
                "episode_id": episode_id,
                "step_id": step_id,
                "instruction": str((dataset_episode.get("task") or {}).get("instruction") or observation.get("instruction") or ""),
                "instruction_tags": _instruction_tags(str(observation.get("instruction") or "")),
                "position_x_m": float(position_xy_m[0]),
                "position_y_m": float(position_xy_m[1]),
                "yaw_deg": yaw_deg,
                "reference_deviation_m": projection.distance_m,
                "gt_progress_m": projection.progress_m,
                "gt_progress_fraction": projection.progress_m / reference.length_m if reference.length_m else 0.0,
                "gt_remaining_m": remaining_m,
                "goal_distance_m": float(np.linalg.norm(position_xy_m - goal_xy_m)),
                "oracle_lookahead_body_x_m": float(oracle_body[0]),
                "oracle_lookahead_body_y_m": float(oracle_body[1]),
                "oracle_direction": oracle_direction,
                "stop": stop,
                "h8": h8,
                "h16": h16,
                "h8_direction": h8["lateral_direction"],
                "h16_direction": h16["lateral_direction"],
                "actual_body_x_m": float(actual_endpoint[0]) if actual_endpoint is not None else None,
                "actual_body_y_m": float(actual_endpoint[1]) if actual_endpoint is not None else None,
                "actual_direction": actual_direction,
                "execution_endpoint_l2_m": execution_l2,
                "execution_mismatch": execution_mismatch,
                "plan_opposes_oracle": plan_opposes_oracle,
                "plan_reference_regression": plan_reference_regression,
                "plan_no_progress": plan_no_progress,
                "plan_error_signature": plan_opposes_oracle or plan_reference_regression or plan_no_progress,
                "collision_count": int(event["collision_count"]),
                "surface_failure_count": int(event["surface_failure_count"]),
                "event_reasons": sorted(set(event["reasons"])),
                "attention": attention,
                "raw_sample_dir": str(sample_dir) if sample_dir is not None else None,
                "source_snapshot_relative": source_snapshot_relative,
                "exact_replay": bool(replay_validation.get("exact_replay")),
            }
            rows.append(row)
            step_rows.append(row)

        deviations = [float(row["reference_deviation_m"]) for row in rows]
        onset_index = first_sustained_index(
            deviations,
            float(args.deviation_threshold_m),
            int(args.sustained_steps),
        )
        onset_row = rows[onset_index] if onset_index is not None else None
        recovered = False
        recovery_step = None
        if onset_index is not None:
            for row in rows[onset_index + 1 :]:
                if float(row["reference_deviation_m"]) <= float(args.recovery_threshold_m):
                    recovered = True
                    recovery_step = int(row["step_id"])
                    break
        stop_rows = [row for row in rows if row["stop"]]
        primary_row = onset_row or (stop_rows[-1] if stop_rows else rows[-1])
        signature = _episode_signature(result, rows, onset_index)
        episode_row = {
            "episode_id": episode_id,
            "scene_ref": result.get("scene_ref"),
            "length_bin": result.get("length_bin"),
            "reference_length_m": reference.length_m,
            "dataset_turn_count": (dataset_episode.get("difficulty") or {}).get("turn_count"),
            "instruction": rows[0]["instruction"] if rows else "",
            "instruction_tags": rows[0]["instruction_tags"] if rows else [],
            "decision_steps": len(rows),
            "success_1m": bool(result.get("success_1m")),
            "success_3m": bool(result.get("success_3m")),
            "spl_1m": result.get("spl_1m"),
            "spl_3m": result.get("spl_3m"),
            "model_stop_called": bool(result.get("model_stop_called")),
            "termination_kind": result.get("termination_kind"),
            "termination_reason": result.get("termination_reason"),
            "collision_count": int(result.get("collision_count", 0)),
            "first_sustained_deviation_step": int(onset_row["step_id"]) if onset_row else None,
            "causal_action_step_before_deviation": int(rows[max(0, onset_index - 1)]["step_id"]) if onset_index is not None else None,
            "first_sustained_deviation_progress_fraction": onset_row["gt_progress_fraction"] if onset_row else None,
            "sustained_deviation_stage": _phase(onset_row["gt_progress_fraction"]) if onset_row else None,
            "failure_stage": _phase(primary_row["gt_progress_fraction"]),
            "automatic_failure_signature": signature,
            "max_reference_deviation_m": max(deviations) if deviations else None,
            "final_reference_progress_fraction": rows[-1]["gt_progress_fraction"] if rows else None,
            "min_goal_distance_m": min(float(row["goal_distance_m"]) for row in rows),
            "stop_goal_distance_m": float(stop_rows[-1]["goal_distance_m"]) if stop_rows else None,
            "recovered_below_threshold": recovered,
            "recovery_step": recovery_step,
            "plan_error_steps": sum(bool(row["plan_error_signature"]) for row in rows),
            "execution_mismatch_steps": sum(bool(row["execution_mismatch"]) for row in rows),
            "attention_steps": sum(row["attention"] is not None for row in rows),
            "exact_replay_steps": sum(bool(row["exact_replay"]) for row in rows),
        }
        step_rows_by_episode[episode_id] = rows
        episode_rows.append(episode_row)

    failure_signatures = Counter(str(row["automatic_failure_signature"]) for row in episode_rows)
    failure_stages = Counter(str(row["failure_stage"]) for row in episode_rows if not row["success_3m"])
    sustained_onset_stages = Counter(
        str(row["sustained_deviation_stage"])
        for row in episode_rows
        if row["sustained_deviation_stage"] is not None
    )
    termination = Counter(str(row["termination_kind"]) for row in episode_rows)
    instruction_buckets: dict[str, dict[str, Any]] = {}
    for tag in sorted({tag for row in episode_rows for tag in row["instruction_tags"]}):
        tagged = [row for row in episode_rows if tag in row["instruction_tags"]]
        instruction_buckets[tag] = {
            "episodes": len(tagged),
            "success_3m": sum(bool(row["success_3m"]) for row in tagged),
            "success_3m_percent": 100.0 * sum(bool(row["success_3m"]) for row in tagged) / len(tagged),
            "failure_signatures": dict(Counter(str(row["automatic_failure_signature"]) for row in tagged)),
        }
    length_bins: dict[str, dict[str, Any]] = {}
    for length_bin in sorted({str(row["length_bin"]) for row in episode_rows}):
        binned = [row for row in episode_rows if str(row["length_bin"]) == length_bin]
        length_bins[length_bin] = {
            "episodes": len(binned),
            "success_3m": sum(bool(row["success_3m"]) for row in binned),
            "success_3m_percent": 100.0 * sum(bool(row["success_3m"]) for row in binned) / len(binned),
            "sustained_deviation": sum(row["first_sustained_deviation_step"] is not None for row in binned),
            "premature_stop_over_3m": sum(
                row["automatic_failure_signature"] == "premature_stop_over_3m" for row in binned
            ),
        }
    gpu_steps = _select_gpu_steps(
        episode_rows,
        step_rows_by_episode,
        limit=int(args.gpu_samples),
    )
    relation = _relation_summary(step_rows)
    execution_errors = [
        float(row["execution_endpoint_l2_m"])
        for row in step_rows
        if row["execution_endpoint_l2_m"] is not None
    ]
    summary = {
        "schema": "enactive_closed_loop_failure_timeline",
        "schema_version": 1,
        "inputs": {
            "eval_root": str(eval_root),
            "raw_root": str(raw_root),
            "dataset_root": str(args.dataset_root.resolve()),
        },
        "alignment_contract": "observation_t -> model_h16_t -> execute_h8_t -> observation_t_plus_1",
        "thresholds": {
            "deviation_threshold_m": float(args.deviation_threshold_m),
            "sustained_steps": int(args.sustained_steps),
            "recovery_threshold_m": float(args.recovery_threshold_m),
            "oracle_lookahead_m": float(args.oracle_lookahead_m),
            "oracle_lateral_threshold_m": float(args.oracle_lateral_threshold_m),
            "plan_regression_m": float(args.plan_regression_m),
            "execution_mismatch_m": float(args.execution_mismatch_m),
        },
        "coverage": {
            "episodes": len(episode_rows),
            "steps": len(step_rows),
            "attention_steps": sum(row["attention"] is not None for row in step_rows),
            "exact_replay_steps": sum(bool(row["exact_replay"]) for row in step_rows),
            "reference_distance_validation_max_abs_m": max(reference_validation_deltas) if reference_validation_deltas else None,
        },
        "outcome": {
            "success_1m": sum(bool(row["success_1m"]) for row in episode_rows),
            "success_3m": sum(bool(row["success_3m"]) for row in episode_rows),
            "termination_kinds": dict(termination),
            "length_bins": length_bins,
        },
        "failure_timing": {
            "stages": dict(failure_stages),
            "sustained_onset_stages": dict(sustained_onset_stages),
            "episodes_with_sustained_deviation": sum(row["first_sustained_deviation_step"] is not None for row in episode_rows),
            "episodes_recovered_below_threshold": sum(bool(row["recovered_below_threshold"]) for row in episode_rows),
            "onset_progress_fraction": _summary_stats(
                [
                    float(row["first_sustained_deviation_progress_fraction"])
                    for row in episode_rows
                    if row["first_sustained_deviation_progress_fraction"] is not None
                ]
            ),
        },
        "failure_signatures": dict(failure_signatures),
        "instruction_buckets": instruction_buckets,
        "planning_execution": {
            "plan_error_steps": sum(bool(row["plan_error_signature"]) for row in step_rows),
            "plan_opposes_oracle_steps": sum(bool(row["plan_opposes_oracle"]) for row in step_rows),
            "plan_reference_regression_steps": sum(bool(row["plan_reference_regression"]) for row in step_rows),
            "plan_no_progress_steps": sum(bool(row["plan_no_progress"]) for row in step_rows),
            "execution_mismatch_steps": sum(bool(row["execution_mismatch"]) for row in step_rows),
            "execution_endpoint_l2_m": _summary_stats(execution_errors),
            "premature_stop_goal_distance_m": _summary_stats(
                [
                    float(row["stop_goal_distance_m"])
                    for row in episode_rows
                    if row["automatic_failure_signature"] == "premature_stop_over_3m"
                ]
            ),
        },
        "attention_relations": relation,
        "gpu_selection": gpu_steps,
        "episodes": episode_rows,
    }
    if args.gpu_results_dir is not None:
        summary["gpu_counterfactuals"] = _gpu_counterfactual_analysis(
            args.gpu_results_dir.resolve(strict=True),
            step_rows_by_episode,
        )

    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "gpu_key_steps.json", {"schema_version": 1, "steps": gpu_steps})
    episodes_dir = output_dir / "episodes"
    for episode in episode_rows:
        _write_json(
            episodes_dir / f"{episode['episode_id']}.json",
            {
                "episode": episode,
                "steps": step_rows_by_episode[episode["episode_id"]],
            },
        )
    _write_step_csv(output_dir / "steps.csv", step_rows)
    _write_episode_csv(output_dir / "episodes.csv", episode_rows)
    report = _render_report(summary)
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    if args.analysis_document is not None:
        document = args.analysis_document.resolve()
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(report, encoding="utf-8")
    return summary


def _write_step_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "episode_id",
        "step_id",
        "reference_deviation_m",
        "gt_progress_fraction",
        "goal_distance_m",
        "oracle_direction",
        "h8_direction",
        "h16_direction",
        "actual_direction",
        "h8_endpoint_x_m",
        "h8_endpoint_y_m",
        "h16_endpoint_x_m",
        "h16_endpoint_y_m",
        "actual_body_x_m",
        "actual_body_y_m",
        "execution_endpoint_l2_m",
        "plan_opposes_oracle",
        "plan_reference_regression",
        "plan_no_progress",
        "execution_mismatch",
        "collision_count",
        "surface_failure_count",
        "stop",
        "side_lower_max_winner",
        "side_lower_mean_winner",
        "front_lower_max_winner",
        "front_lower_mean_winner",
        "combined_lower_max_winner",
        "combined_lower_mean_winner",
        "source_snapshot_relative",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            attention = row.get("attention") or {}
            writer.writerow(
                {
                    **{key: row.get(key) for key in fields},
                    "h8_endpoint_x_m": row["h8"].get("endpoint_x_m"),
                    "h8_endpoint_y_m": row["h8"].get("endpoint_y_m"),
                    "h16_endpoint_x_m": row["h16"].get("endpoint_x_m"),
                    "h16_endpoint_y_m": row["h16"].get("endpoint_y_m"),
                    "side_lower_max_winner": (attention.get("side_views_lower") or {}).get("max_winner"),
                    "side_lower_mean_winner": (attention.get("side_views_lower") or {}).get("mean_winner"),
                    "front_lower_max_winner": (attention.get("front_halves_lower") or {}).get("max_winner"),
                    "front_lower_mean_winner": (attention.get("front_halves_lower") or {}).get("mean_winner"),
                    "combined_lower_max_winner": (attention.get("combined_front_side_lower") or {}).get("max_winner"),
                    "combined_lower_mean_winner": (attention.get("combined_front_side_lower") or {}).get("mean_winner"),
                }
            )


def _write_episode_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "episode_id",
        "scene_ref",
        "length_bin",
        "reference_length_m",
        "dataset_turn_count",
        "decision_steps",
        "success_1m",
        "success_3m",
        "termination_kind",
        "termination_reason",
        "collision_count",
        "first_sustained_deviation_step",
        "causal_action_step_before_deviation",
        "first_sustained_deviation_progress_fraction",
        "sustained_deviation_stage",
        "failure_stage",
        "automatic_failure_signature",
        "max_reference_deviation_m",
        "final_reference_progress_fraction",
        "min_goal_distance_m",
        "stop_goal_distance_m",
        "recovered_below_threshold",
        "plan_error_steps",
        "execution_mismatch_steps",
        "attention_steps",
        "exact_replay_steps",
        "instruction",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def _fmt_percent(value: float | None) -> str:
    return "-" if value is None else f"{float(value):.1f}%"


def _fmt_number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _render_report(summary: dict[str, Any]) -> str:
    coverage = summary["coverage"]
    outcome = summary["outcome"]
    timing = summary["failure_timing"]
    planning = summary["planning_execution"]
    gpu_available = summary.get("gpu_counterfactuals") is not None
    lines = [
        "# UE VLN Debug：CPU/GPU 失败归因分析",
        "",
        "## 当前状态",
        "",
        "- CPU 全量判定：已完成。",
        "- GPU 反事实：已完成 fixed-noise 关键-step 验证。"
        if gpu_available
        else "- GPU 反事实：待运行；关键 step 已由 CPU 规则自动选择。",
        "- 第五视角消融：本轮明确不执行。",
        "",
        "## 输入与时间对齐合同",
        "",
        f"- Eval：`{summary['inputs']['eval_root']}`",
        f"- Exact replay / attention：`{summary['inputs']['raw_root']}`",
        f"- Dataset GT：`{summary['inputs']['dataset_root']}`",
        f"- 对齐：`{summary['alignment_contract']}`。因此 step t+1 首次偏离时，直接导致它的是 step t 输出并执行的 h8。",
        "- 坐标：模型 h8/h16 是 canonical x-forward/y-left；UE observation/world 是 x-forward/y-right，实际位移与 GT lookahead 使用 decision yaw 下的 AgentForward 与 -AgentRight 转回 canonical body frame。",
        "- GT reference path 是参考路线而非唯一合法路线。本文的 `sustained deviation` 是自动诊断签名，不等价于人工确认的错误原因。",
        "",
        "## 覆盖与终局结果",
        "",
        f"- Episode：{coverage['episodes']}；决策 step：{coverage['steps']}。",
        f"- 有 attention：{coverage['attention_steps']}/{coverage['steps']}；exact replay：{coverage['exact_replay_steps']}/{coverage['steps']}。",
        f"- Success@1m：{outcome['success_1m']}/{coverage['episodes']}；Success@3m：{outcome['success_3m']}/{coverage['episodes']}。",
        f"- GT deviation 与已有 trajectory_meta 的最大复算误差：{coverage['reference_distance_validation_max_abs_m']:.6g}m。",
        "",
        "### 终止类型",
        "",
        "| termination | episodes |",
        "|---|---:|",
    ]
    for key, value in sorted(outcome["termination_kinds"].items()):
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "### 路径长度分桶",
            "",
            "| length bin | episodes | success@3m | SR | sustained deviation | premature stop |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, value in sorted(outcome["length_bins"].items()):
        lines.append(
            f"| {key} | {value['episodes']} | {value['success_3m']} | "
            f"{_fmt_percent(value['success_3m_percent'])} | {value['sustained_deviation']} | "
            f"{value['premature_stop_over_3m']} |"
        )
    lines.extend(
        [
            "",
            "## 失败发生阶段",
            "",
            f"主判定为连续 {summary['thresholds']['sustained_steps']} 个决策位姿距离 GT reference ≥ {summary['thresholds']['deviation_threshold_m']:.1f}m。阶段按 GT 路径进度划分，而不是按 raw step 三等分。",
            "",
            "| sustained-deviation onset stage | episodes |",
            "|---|---:|",
        ]
    )
    for key, value in sorted(timing["sustained_onset_stages"].items()):
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            f"- 出现持续偏离：{timing['episodes_with_sustained_deviation']} 个 episode。",
            f"- 偏离后重新回到 ≤{summary['thresholds']['recovery_threshold_m']:.1f}m：{timing['episodes_recovered_below_threshold']} 个 episode。",
            "- 未出现该持续偏离的失败 episode，其 stop/终止阶段另存于 `episodes.csv:failure_stage`，不混入上表。",
            "",
            "### 自动失败签名",
            "",
            "这些是可复现筛选标签，不是人工因果标签。",
            "",
            "| signature | episodes |",
            "|---|---:|",
        ]
    )
    for key, value in sorted(summary["failure_signatures"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {key} | {value} |")
    execution_stats = planning["execution_endpoint_l2_m"]
    stop_distance_stats = planning["premature_stop_goal_distance_m"]
    lines.extend(
        [
            "",
            "## 规划与执行分解",
            "",
            f"- h8 自动规划错误签名 step：{planning['plan_error_steps']}/{coverage['steps']}。",
            f"- h8 与 GT lookahead 左右相反：{planning['plan_opposes_oracle_steps']} step。",
            f"- h8 endpoint 使 reference deviation 增加：{planning['plan_reference_regression_steps']} step。",
            f"- 有明显动作但 GT progress 几乎不增加：{planning['plan_no_progress_steps']} step。",
            f"- h8 计划 endpoint 与下一观测实际位移相差 >{summary['thresholds']['execution_mismatch_m']:.1f}m：{planning['execution_mismatch_steps']} step。",
            f"- 可对齐执行误差：median={execution_stats['median']:.3f}m，mean={execution_stats['mean']:.3f}m。" if execution_stats["median"] is not None else "- 没有可对齐的执行误差。",
            f"- {summary['failure_signatures'].get('premature_stop_over_3m', 0)} 个远距离提前 STOP 的 stop 时 GT goal distance：median={stop_distance_stats['median']:.2f}m，mean={stop_distance_stats['mean']:.2f}m。",
            "",
            "## 下半图 attention、模型动作、实际位移与 GT 方向",
            "",
            "这里的 attention 仍是 routing/association，不是因果热力图。h8/h16 方向沿用前端定义：endpoint y 只要非零就计为左/右偏，不要求发生转弯；actual direction 是 observation t 到 t+1 的 UE 世界位移按 x-forward/y-left 转到决策时刻 body frame 后的左右符号；front token grid 若为奇数列，中间列从左右半区比较中排除，避免重复计数。",
            "",
            "| comparison | comparable | same | opposite | same % |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    pairwise = summary["attention_relations"]["pairwise"]
    preferred = [
        "side_views_lower.max_vs_h8_direction",
        "side_views_lower.mean_vs_h8_direction",
        "front_halves_lower.max_vs_h8_direction",
        "front_halves_lower.mean_vs_h8_direction",
        "combined_front_side_lower.max_vs_h8_direction",
        "combined_front_side_lower.mean_vs_h8_direction",
        "combined_front_side_lower.max_vs_oracle_direction",
        "combined_front_side_lower.mean_vs_oracle_direction",
        "combined_front_side_lower.max_vs_actual_direction",
        "combined_front_side_lower.mean_vs_actual_direction",
        "combined_front_side_lower.max_vs_h16_direction",
        "combined_front_side_lower.mean_vs_h16_direction",
    ]
    for key in preferred:
        value = pairwise[key]
        lines.append(
            f"| {key} | {value['comparable']} | {value['same']} | {value['opposite']} | {_fmt_percent(value['same_percent'])} |"
        )
    combined_max = pairwise["combined_front_side_lower.max_vs_h8_direction"]
    combined_mean = pairwise["combined_front_side_lower.mean_vs_h8_direction"]
    combined_actual_max = pairwise["combined_front_side_lower.max_vs_actual_direction"]
    combined_actual_mean = pairwise["combined_front_side_lower.mean_vs_actual_direction"]
    combined_oracle_max = pairwise["combined_front_side_lower.max_vs_oracle_direction"]
    combined_oracle_mean = pairwise["combined_front_side_lower.mean_vs_oracle_direction"]
    early_onsets = int(timing["sustained_onset_stages"].get("early_0_25pct", 0))
    sustained_total = int(timing["episodes_with_sustained_deviation"])
    lines.extend(
        [
            "",
            "### CPU 判定",
            "",
            f"- 简单的“下半图更热侧驱动同侧动作”不成立：组合区域与 h8 的 max 同向 {combined_max['same']}/{combined_max['comparable']}（{_fmt_percent(combined_max['same_percent'])}），mean 同向 {combined_mean['same']}/{combined_mean['comparable']}（{_fmt_percent(combined_mean['same_percent'])}）；与实际 t→t+1 位移的 max 同向 {combined_actual_max['same']}/{combined_actual_max['comparable']}（{_fmt_percent(combined_actual_max['same_percent'])}），mean 同向 {combined_actual_mean['same']}/{combined_actual_mean['comparable']}（{_fmt_percent(combined_actual_mean['same_percent'])}）。",
            f"- 修正 UE Y-right→canonical Y-left 后，组合热侧与 GT lookahead 反而更常同向：max {combined_oracle_max['same']}/{combined_oracle_max['comparable']}（{_fmt_percent(combined_oracle_max['same_percent'])}），mean {combined_oracle_mean['same']}/{combined_oracle_mean['comparable']}（{_fmt_percent(combined_oracle_mean['same_percent'])}）。这提示热点可能在关联 GT 方向一侧的路径/结构证据，但模型输出未稳定把该关联转成同侧动作；attention 本身仍不能证明因果或方向语义。",
            f"- 持续偏离的 60 条中，{early_onsets}/{sustained_total}（{_fmt_percent(100.0 * early_onsets / sustained_total if sustained_total else None)}）在 GT 路径前 25% 已发生，onset 中位进度为 {_fmt_percent(100.0 * float(timing['onset_progress_fraction']['median']))}。",
            "- 因此不能再仅用“热点表示障碍物、模型在避开它”解释反向关系；GPU 模糊与左右互换仍只验证因果敏感性，signed occlusion 才能进一步判断具体区域把 endpoint/yaw 推向哪一侧。",
        ]
    )
    lines.extend(
        [
            "",
            "## 指令自动分桶",
            "",
            "分桶只判断指令是否包含高精度方向/停止词，不尝试自动确定长指令当前执行到哪一子句。",
            "",
            "| tag | episodes | success@3m | SR |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, value in sorted(summary["instruction_buckets"].items()):
        lines.append(
            f"| {key} | {value['episodes']} | {value['success_3m']} | {_fmt_percent(value['success_3m_percent'])} |"
        )
    lines.extend(
        [
            "",
            "## GPU 反事实关键 step",
            "",
            "选择规则优先覆盖：偏离前的因果动作、偏离后的恢复决策、碰撞决策、远距离 STOP 和成功 control；不会对 2617 步盲目全量重放。",
            "",
            "| # | category | episode | step | GT progress | deviation | goal dist | h8/oracle | reason |",
            "|---:|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in summary["gpu_selection"]:
        lines.append(
            f"| {row['selection_index']} | {row['category']} | {row['episode_id']} | {row['step_id']} | "
            f"{100.0 * float(row['gt_progress_fraction']):.1f}% | {float(row['reference_deviation_m']):.2f}m | "
            f"{float(row['goal_distance_m']):.2f}m | {row['h8_direction']}/{row['oracle_direction']} | {row['reason']} |"
        )
    lines.extend(["", "## GPU 反事实结果", ""])
    gpu = summary.get("gpu_counterfactuals")
    if gpu is None:
        lines.append(
            "待运行后更新。计划使用同一 checkpoint、同一步 snapshot、原始 stable Gaussian noise，只改变一个输入因素；第五视角不在变体集合内。"
        )
    else:
        lines.extend(
            [
                f"- 覆盖：{gpu['records']} records = {gpu['selected_steps']} steps × {len(gpu['variants'])} variants；baseline exact replay {gpu['baseline_exact_replays']}/{gpu['selected_steps']}。",
                f"- GPU：`{gpu['device']}`；本分析进程 peak Torch allocated={_fmt_number(gpu['peak_torch_memory_allocated_gib'], 2)}GiB。",
                "- 所有干预保持 4 个当前视角槽位、state、历史动作、pose 与 stable Gaussian noise 不变；不含第五视角。",
                "- `video_vit` 会用 10 帧融合的 current token 替换 native front placeholder；因此 native-front blur 是合同负对照，`fused_front_*` 才是对融合 front 的真实干预。",
                "",
                "| variant | applied | median h8 endpoint ΔL2 | median h16 endpoint ΔL2 | h8 sign flips | oracle + / - | stop flips |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        variant_summary = gpu["variant_summary"]
        preferred_gpu_variants = (
            "native_front_full_blur_control",
            "fused_front_full_blur",
            "fused_front_lower_blur",
            "fused_front_left_lower_blur",
            "fused_front_right_lower_blur",
            "fused_front_last_lower_blur",
            "fused_front_history9_lower_blur",
            "left_lower_blur",
            "right_lower_blur",
            "fused_left_pair_lower_blur",
            "fused_right_pair_lower_blur",
            "swap_left_right_views",
            "rear_lower_blur",
            "instruction_swap_left_right",
        )
        for variant in preferred_gpu_variants:
            if variant not in variant_summary:
                continue
            value = variant_summary[variant]
            lines.append(
                f"| {variant} | {value['applied_records']} | "
                f"{_fmt_number(value['h8_endpoint_l2_delta_m']['median'])}m | "
                f"{_fmt_number(value['h16_endpoint_l2_delta_m']['median'])}m | "
                f"{value['h8_lateral_sign_flips']} | "
                f"{value['h8_oracle_alignment_improved']} / {value['h8_oracle_alignment_worsened']} | "
                f"{value['proposed_stop_flips']} |"
            )
        lines.extend(
            [
                "",
                "### Attention 热侧是否也是因果敏感侧",
                "",
                "这里比较：左/右区域中 attention 更高的一侧，被单独模糊后是否产生更大的 h8 endpoint ΔL2。",
                "",
                "| attention comparison | hotter side larger | hotter side smaller | effect tie | comparable |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, value in sorted(gpu["attention_causal_sensitivity"].items()):
            lines.append(
                f"| {key} | {value['hotter_side_larger_h8_effect']} | "
                f"{value['hotter_side_smaller_h8_effect']} | {value['effect_tie']} | {value['comparable']} |"
            )
        native = variant_summary.get("native_front_full_blur_control")
        fused_full = variant_summary.get("fused_front_full_blur")
        fused_lower = variant_summary.get("fused_front_lower_blur")
        last = variant_summary.get("fused_front_last_lower_blur")
        history9 = variant_summary.get("fused_front_history9_lower_blur")
        if all(value is not None for value in (native, fused_full, fused_lower, last, history9)):
            causal = gpu["attention_causal_sensitivity"]
            front_max_causal = causal["front_halves_lower.max"]
            combined_max_causal = causal["combined_front_side_lower.max"]
            instruction_swap = variant_summary.get("instruction_swap_left_right")
            long_bins = [
                outcome["length_bins"][name]
                for name in ("long", "extra_long")
                if name in outcome["length_bins"]
            ]
            long_success = sum(int(value["success_3m"]) for value in long_bins)
            long_total = sum(int(value["episodes"]) for value in long_bins)
            premature_count = int(summary["failure_signatures"].get("premature_stop_over_3m", 0))
            lines.extend(
                [
                    "",
                    "### GPU 判定",
                    "",
                    f"- Native front 负对照的 h8 ΔL2 最大值为 {_fmt_number(native['h8_endpoint_l2_delta_m']['max'], 6)}m；融合 front 全图模糊的中位 h8 ΔL2 为 {_fmt_number(fused_full['h8_endpoint_l2_delta_m']['median'])}m，验证真正起作用的是 video_vit 融合 token，而不是被替换掉的 native front 像素。",
                    f"- 仅融合 front 下半区模糊的中位 h8 ΔL2 为 {_fmt_number(fused_lower['h8_endpoint_l2_delta_m']['median'])}m；仅最后一帧为 {_fmt_number(last['h8_endpoint_l2_delta_m']['median'])}m，仅前 9 帧为 {_fmt_number(history9['h8_endpoint_l2_delta_m']['median'])}m。三者是敏感性证据，不自动等价于哪一路视觉“有害”。",
                    "- oracle + / - 没有包含闭环执行，也不是成功率；只有当某变体在重新闭环评估中稳定改善 SR/SPL，才能称为输入消融收益。",
                    "",
                    "### 综合解释",
                    "",
                    f"- 你的红点线索没有断，但含义需要改写：红色不是“动作吸引力”。全量 2617 步上热侧更常与动作反向；但在 16 个 fixed-noise 关键步上，front 最大热侧有 {front_max_causal['hotter_side_larger_h8_effect']}/{front_max_causal['comparable']} 次、front+side 最大热侧有 {combined_max_causal['hotter_side_larger_h8_effect']}/{combined_max_causal['comparable']} 次对应更大的模糊效应。max hotspot 更像“模型对哪侧内容敏感”，不直接编码“往哪侧走”。",
                    f"- 融合 front 的下半区比单个 native side 下半区更能改变动作（前者 median h8 ΔL2={_fmt_number(fused_lower['h8_endpoint_l2_delta_m']['median'])}m；left/right side 分别为 {_fmt_number(variant_summary['left_lower_blur']['h8_endpoint_l2_delta_m']['median'])}m/{_fmt_number(variant_summary['right_lower_blur']['h8_endpoint_l2_delta_m']['median'])}m）。front 不是无效输入；此前严格零变化只说明 native front 像素已被融合 token 替换。",
                    f"- 在这 16 步中，仅最后一帧下半区的影响中位数高于仅前 9 帧（{_fmt_number(last['h8_endpoint_l2_delta_m']['median'])}m vs {_fmt_number(history9['h8_endpoint_l2_delta_m']['median'])}m）；目前没有证据支持“历史 9 帧普遍主导并干扰动作”。不过全 10 帧联合效应明显且非线性，仍值得在后续闭环 ablation 中验证。",
                    f"- 指令 left/right 全局互换的 median h8 ΔL2={_fmt_number((instruction_swap or {}).get('h8_endpoint_l2_delta_m', {}).get('median'))}m，且 h8 sign flip={int((instruction_swap or {}).get('h8_lateral_sign_flips', 0))}。这提示这些关键步的即时左右输出对整段方向词不强敏感，但长指令同时包含多个 left/right 子句，不能据此断言模型不理解文本。",
                    f"- 当前最强的系统级失败信号仍是长程：long/extra_long success@3m={long_success}/{long_total}；{sustained_total} 条持续偏离中 {early_onsets} 条在路径前 25% 已发生；{premature_count} 条在离目标中位 {_fmt_number(stop_distance_stats['median'], 2)}m 时提前 STOP。优先级应是早期路径跟随与长程进度/STOP，而不是先把 attention 热侧当作转向标签。",
                ]
            )
    lines.extend(
        [
            "",
            "## 产物",
            "",
            "- `summary.json`：全量聚合、阈值与可选 GPU 汇总。",
            "- `episodes.csv`：80 个 episode 的自动时间与失败签名。",
            "- `steps.csv`：逐决策 h8/h16/实际位姿/GT/attention 对齐。",
            "- `episodes/<episode_id>.json`：逐 episode 完整 step 数据。",
            "- `gpu_key_steps.json`：GPU 精确重放 manifest。",
            "- `gpu_counterfactuals*/records.jsonl`：逐关键 step、逐变体的 fixed-noise h8/h16 输出。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("benchmarks/UE-Navigation-Benchmark/datasets/navigation"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--analysis-document", type=Path, default=None)
    parser.add_argument("--deviation-threshold-m", type=float, default=1.0)
    parser.add_argument("--sustained-steps", type=int, default=2)
    parser.add_argument("--recovery-threshold-m", type=float, default=0.5)
    parser.add_argument("--oracle-lookahead-m", type=float, default=1.5)
    parser.add_argument("--oracle-lateral-threshold-m", type=float, default=0.10)
    parser.add_argument("--plan-regression-m", type=float, default=0.25)
    parser.add_argument("--execution-mismatch-m", type=float, default=0.50)
    parser.add_argument("--gpu-samples", type=int, default=16)
    parser.add_argument(
        "--gpu-results-dir",
        type=Path,
        default=None,
        help="Optional completed fixed-noise counterfactual output to include in the report.",
    )
    args = parser.parse_args()
    if args.sustained_steps <= 0:
        parser.error("--sustained-steps must be positive")
    if args.gpu_samples <= 0:
        parser.error("--gpu-samples must be positive")
    return args


def main() -> None:
    summary = analyze(parse_args())
    print(
        f"[done] episodes={summary['coverage']['episodes']} steps={summary['coverage']['steps']} "
        f"gpu_steps={len(summary['gpu_selection'])}"
    )


if __name__ == "__main__":
    main()
