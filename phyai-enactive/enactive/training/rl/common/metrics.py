"""Pure navigation metrics used by online RL rewards."""

from __future__ import annotations

import math
from typing import Any


def xy_path_from_cm_payload(raw: Any, *, min_len: int = 1) -> list[tuple[float, float]]:
    """Return XY points from a path-like payload measured in centimeters."""
    if not isinstance(raw, list) or len(raw) < min_len:
        return []
    points: list[tuple[float, float]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            return []
        points.append((float(row[0]), float(row[1])))
    return points


def valid_action_indices(mask: list[bool]) -> list[int]:
    return [index for index, valid in enumerate(mask) if bool(valid)]


def path_length_cm(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    return float(
        sum(
            math.hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(points[:-1], points[1:], strict=True)
        )
    )


def distance_to_reference_path_cm(
    point: tuple[float, float],
    reference_path: list[tuple[float, float]],
) -> float | None:
    """Return the nearest XY distance from ``point`` to a reference polyline."""
    if len(reference_path) < 2:
        return None
    best_distance = math.inf
    px, py = point
    for start, end in zip(reference_path[:-1], reference_path[1:], strict=True):
        sx, sy = start
        ex, ey = end
        dx = ex - sx
        dy = ey - sy
        length_sq = dx * dx + dy * dy
        if length_sq <= 1.0e-12:
            continue
        t = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length_sq))
        proj_x = sx + t * dx
        proj_y = sy + t * dy
        best_distance = min(best_distance, math.hypot(px - proj_x, py - proj_y))
    return None if not math.isfinite(best_distance) else float(best_distance)


def project_progress(
    point: tuple[float, float],
    reference_path: list[tuple[float, float]],
) -> float:
    """Project a point onto a reference path and return along-path progress."""
    best_distance = math.inf
    best_progress = 0.0
    cumulative = 0.0
    px, py = point
    for start, end in zip(reference_path[:-1], reference_path[1:], strict=True):
        sx, sy = start
        ex, ey = end
        dx = ex - sx
        dy = ey - sy
        length_sq = dx * dx + dy * dy
        if length_sq <= 1.0e-12:
            continue
        t = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length_sq))
        proj_x = sx + t * dx
        proj_y = sy + t * dy
        distance = math.hypot(px - proj_x, py - proj_y)
        segment_len = math.sqrt(length_sq)
        if distance < best_distance:
            best_distance = distance
            best_progress = cumulative + t * segment_len
        cumulative += segment_len
    return best_progress


def per_action_progress_cm(
    *,
    actual_path: list[tuple[float, float]],
    reference_path: list[tuple[float, float]],
    action_count: int,
) -> list[float]:
    if action_count <= 0 or len(actual_path) < 2 or len(reference_path) < 2:
        return [0.0] * max(action_count, 0)
    progress_values = [
        project_progress(point, reference_path) for point in actual_path
    ]
    rewards: list[float] = []
    for index in range(action_count):
        start = min(index, len(progress_values) - 1)
        end = min(index + 1, len(progress_values) - 1)
        rewards.append(max(0.0, progress_values[end] - progress_values[start]))
    return rewards


def final_distance_cm(outcome: dict[str, Any]) -> float:
    value = outcome.get("final_distance_cm")
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    actual = xy_path_from_cm_payload(outcome.get("actual_pose_trajectory_xyzyaw_cm_deg", []), min_len=1)
    reference = xy_path_from_cm_payload(outcome.get("ground_truth_path_xyz_cm", []), min_len=1)
    if not actual or not reference:
        return 0.0
    ax, ay = actual[-1]
    gx, gy = reference[-1]
    return float(math.hypot(ax - gx, ay - gy))


def spl_from_outcome_or_paths(outcome: dict[str, Any]) -> float:
    value = outcome.get("spl")
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if not bool(outcome.get("success", False)):
        return 0.0
    actual = xy_path_from_cm_payload(outcome.get("actual_pose_trajectory_xyzyaw_cm_deg", []), min_len=2)
    reference = xy_path_from_cm_payload(outcome.get("ground_truth_path_xyz_cm", []), min_len=2)
    actual_len = path_length_cm(actual)
    optimal_len = path_length_cm(reference)
    if optimal_len <= 0.0:
        return 0.0
    return float(optimal_len / max(optimal_len, actual_len, 1.0))


__all__ = [
    "distance_to_reference_path_cm",
    "final_distance_cm",
    "path_length_cm",
    "per_action_progress_cm",
    "project_progress",
    "spl_from_outcome_or_paths",
    "valid_action_indices",
    "xy_path_from_cm_payload",
]
