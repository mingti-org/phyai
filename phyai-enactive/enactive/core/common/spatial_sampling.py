"""Versioned spatial sampling shared by training, statistics and history.

H actions describe geometry, not H ticks. Holds carry no duration here. Raw
window selection remains bounded by XY distance and real transition count.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Integral
from types import MappingProxyType
import math

import numpy as np


EVENT_SPATIAL_RULE = MappingProxyType({
    "version": "event_spatial_v1",
    "max_window_transitions": 128,
    "rotation_reference_deg": 15.0,
    "position_tolerance_m": 1e-9,
    "angle_tolerance_deg": 1e-6,
    "max_segment_angle_deg": 179.0,
})
ARC_LENGTH_RULE = MappingProxyType({"version": "arc_length_v1"})


def resolve_sampling_rule(value="arc_length_v1") -> dict:
    """Resolve a supported algorithm or validate its complete recorded contract."""
    name = value.get("version") if isinstance(value, Mapping) else value
    rules = {"arc_length_v1": ARC_LENGTH_RULE, "event_spatial_v1": EVENT_SPATIAL_RULE}
    if not isinstance(name, str) or name not in rules:
        raise ValueError(f"Unknown canonical sampling rule: {value!r}")
    resolved = dict(rules[name])
    if isinstance(value, Mapping) and dict(value) != resolved:
        raise ValueError(f"Canonical sampling rule does not match {name}: {value!r}")
    return resolved


def history_max_transitions(rule) -> int:
    contract = resolve_sampling_rule(rule)
    return int(contract["max_window_transitions"]) if contract["version"] == "event_spatial_v1" else 512


@dataclass(frozen=True)
class SpatialSample:
    keypoints: np.ndarray
    window_end_reason: str
    source_bounds: tuple[float, float]
    covered_path_length_m: float
    rotation_slots: int


def spatial_window_bounds(poses, target_path_length_m, *, direction, max_transitions=128):
    """Inclusive raw-pose bounds; N transitions require N+1 poses.

    A distance hit ends at its first pose; subsequent stationary events lie
    outside that window. History applies the same boundary in reverse.
    """
    if direction not in {"future", "history"}:
        raise ValueError(f"Unknown spatial window direction: {direction}")
    poses = np.asarray(poses)
    if poses.ndim != 2 or not len(poses) or poses.shape[1] < 2 or not np.isfinite(poses[:, :2]).all():
        raise ValueError("Spatial window requires nonempty finite XY poses")
    if isinstance(max_transitions, bool) or not isinstance(max_transitions, Integral) or max_transitions < 0:
        raise ValueError("max_transitions must be a nonnegative integer")
    if not math.isfinite(target_path_length_m):
        raise ValueError("Spatial window distance must be finite")
    n = len(poses)
    if target_path_length_m <= 0:
        anchor = 0 if direction == "future" else n - 1
        return anchor, anchor
    start, end = (0, min(n - 1, max_transitions)) if direction == "future" else (max(0, n - 1 - max_transitions), n - 1)
    lengths = np.linalg.norm(np.diff(np.asarray(poses)[start:end + 1, :2], axis=0), axis=1)
    cumulative = np.cumsum(lengths if direction == "future" else lengths[::-1])
    hits = np.flatnonzero(cumulative >= target_path_length_m)
    if hits.size:
        count = int(hits[0]) + 1
        if direction == "future":
            end = start + count
        else:
            start = end - count
    return start, end



def _interpolate(points, axis, at):
    return np.column_stack([np.interp(at, axis, points[:, dim]) for dim in range(points.shape[1])])


def _clip_arc(points, lower, upper):
    """Clip along XY without deleting rotations at either distance boundary."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    left = int(np.searchsorted(arc, lower, side="left"))
    right = int(np.searchsorted(arc, upper, side="right"))
    kept = list(points[left:right])
    if left > 0 and arc[left] > lower:
        f = (lower - arc[left - 1]) / (arc[left] - arc[left - 1])
        kept.insert(0, points[left - 1] + f * (points[left] - points[left - 1]))
    if right < len(points) and arc[right - 1] < upper:
        f = (upper - arc[right - 1]) / (arc[right] - arc[right - 1])
        kept.append(points[right - 1] + f * (points[right] - points[right - 1]))
    return np.asarray(kept)


def _motion_segments(points):
    """Group motion types/reversals; split again before accumulated yaw reaches 180."""
    pos_tol = EVENT_SPATIAL_RULE["position_tolerance_m"]
    yaw_tol = EVENT_SPATIAL_RULE["angle_tolerance_deg"]
    runs = []
    previous = None
    yaw_direction = 0.0
    for a, b in zip(points[:-1], points[1:]):
        d = b[:4] - a[:4]
        moving = np.linalg.norm(d[:3]) > pos_tol
        kind = ("move" if np.linalg.norm(d[:2]) > pos_tol else "vertical") if moving else "rotate"
        if not moving and abs(d[3]) <= yaw_tol:
            continue
        turn = np.sign(d[3]) if abs(d[3]) > yaw_tol else 0.0
        reverse = previous is not None and (
            (turn * yaw_direction < 0)
            or (kind != "rotate" and np.dot(d[:3], previous[:3]) < -pos_tol**2)
        )
        if not runs or runs[-1][0] != kind or reverse:
            runs.append((kind, [a.copy(), b.copy()]))
            yaw_direction = 0.0
        else:
            runs[-1][1].append(b.copy())
        if turn:
            yaw_direction = turn
        previous = d
    if runs:
        runs[0][1][0] = points[0].copy()
        runs[-1][1][-1] = points[-1].copy()
    segments = []
    limit = EVENT_SPATIAL_RULE["max_segment_angle_deg"]
    for kind, run in runs:
        current = [run[0]]
        angle = 0.0
        for endpoint in run[1:]:
            start = current[-1]
            remaining = abs(endpoint[3] - start[3])
            while angle + remaining >= limit:
                fraction = (limit - angle) / remaining
                cut = start + fraction * (endpoint - start)
                current.append(cut)
                segments.append((kind, np.asarray(current)))
                current = [cut]
                start = cut
                remaining = abs(endpoint[3] - start[3])
                angle = 0.0
            if np.any(endpoint[:4] != current[-1][:4]):
                current.append(endpoint)
            angle += remaining
        if len(current) > 1:
            segments.append((kind, np.asarray(current)))
    return segments


def _allocate(weights, horizon):
    """Constrained proportional allocation, then stable largest remainder."""
    weights = np.asarray(weights, dtype=np.float64)
    q = np.ones(len(weights), dtype=np.float64)
    free = np.ones(len(weights), dtype=bool)
    remaining = float(horizon)
    while free.any():
        trial = remaining * weights[free] / weights[free].sum()
        small = trial < 1.0
        if not small.any():
            q[free] = trial
            break
        indices = np.flatnonzero(free)[small]
        free[indices] = False
        remaining -= len(indices)
    result = np.floor(q).astype(int)
    extra = horizon - int(result.sum())
    result[np.argsort(-(q - result), kind="stable")[:extra]] += 1
    return result


def sample_spatial_trajectory(poses, *, horizon, target_path_length_m, sampling_rule="arc_length_v1", direction="future", decel_zone_m=0.0, goal_dist=None):
    """Return H+1 poses and diagnostics under the explicitly selected rule."""
    from enactive.core.common.trajectory_ops import decel_arc_schedule

    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or not len(poses) or poses.shape[1] < 4:
        raise ValueError(f"Expected nonempty [N, >=4] poses, got {poses.shape}")
    if not np.isfinite(poses[:, :4]).all():
        raise ValueError("Spatial poses must be finite")
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("Spatial horizon must be a positive integer")
    if not math.isfinite(target_path_length_m) or target_path_length_m <= 0:
        raise ValueError("Spatial target distance must be positive and finite")
    if not math.isfinite(decel_zone_m) or decel_zone_m < 0:
        raise ValueError("Spatial deceleration zone must be finite and nonnegative")
    if goal_dist is not None and (not math.isfinite(goal_dist) or goal_dist < 0):
        raise ValueError("Spatial goal distance must be finite and nonnegative")
    if direction not in {"future", "history"}:
        raise ValueError(f"Unknown spatial window direction: {direction}")
    contract = resolve_sampling_rule(sampling_rule)
    poses = poses[:, :4].copy()
    poses[:, 3] = np.rad2deg(np.unwrap(np.deg2rad(poses[:, 3])))
    if contract["version"] == "arc_length_v1":
        return _sample_arc(poses, horizon, target_path_length_m, direction, decel_zone_m, goal_dist)
    full_arc = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    first, last = spatial_window_bounds(poses, target_path_length_m, direction=direction)
    points = np.column_stack([poses[first:last + 1], np.arange(first, last + 1, dtype=float)])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    available = float(arc[-1])
    lower = max(0.0, available - target_path_length_m) if direction == "history" else 0.0
    upper = available if direction == "history" else min(available, target_path_length_m)
    schedule = decel_arc_schedule(
        lower, upper, horizon, available_arc_length=float(full_arc if goal_dist is None else goal_dist),
        target_path_length_m=target_path_length_m, decelerate=direction == "future", decel_zone_m=decel_zone_m,
    )
    points = _clip_arc(points, lower, float(schedule[-1]))
    segments = _motion_segments(points)
    reason = "target_distance" if available >= target_path_length_m else "recorded_window"
    if not segments:
        anchor = points[0] if direction == "future" else points[-1]
        return SpatialSample(np.repeat(anchor[None, :4], horizon + 1, axis=0), reason, (float(anchor[4]), float(anchor[4])), 0.0, 0)

    # Preserve the old non-event moving result, including its deceleration curve.
    if len(segments) == 1 and segments[0][0] == "move" and available > 1e-9:
        original = np.column_stack([poses[first:last + 1], np.arange(first, last + 1, dtype=float)])
        sampled = _interpolate(original, arc, schedule)
        if np.isclose(schedule[0], arc[0]):
            sampled[0] = original[0]
        if np.isclose(schedule[-1], arc[-1]):
            sampled[-1] = original[-1]
        return SpatialSample(sampled[:, :4], reason, (float(sampled[0, 4]), float(sampled[-1, 4])), float(schedule[-1] - schedule[0]), 0)

    if len(segments) > horizon:
        segments = segments[:horizon] if direction == "future" else segments[-horizon:]
        reason = "representation_budget"
    weights = []
    axes = []
    for kind, segment in segments:
        lengths = (np.linalg.norm(np.diff(segment[:, :3], axis=0), axis=1) if kind != "rotate"
                   else np.abs(np.diff(segment[:, 3])))
        axis = np.r_[0.0, np.cumsum(lengths)]
        axes.append(axis)
        ref = target_path_length_m / horizon if kind != "rotate" else EVENT_SPATIAL_RULE["rotation_reference_deg"]
        weights.append(float(axis[-1]) / ref)
    slots = _allocate(weights, horizon)
    pieces = []
    rotation_slots = 0
    # Map moving distance to the old deceleration curve; rotations never use it.
    moving_s = lower
    if reason == "representation_budget" and direction == "history":
        moving_s += np.linalg.norm(np.diff(points[points[:, 4] <= segments[0][1][0, 4], :2], axis=0), axis=1).sum()
    for (kind, segment), axis, count in zip(segments, axes, slots):
        at = np.linspace(0.0, float(axis[-1]), int(count) + 1)
        xy_length = float(np.linalg.norm(np.diff(segment[:, :2], axis=0), axis=1).sum())
        if kind == "move" and direction == "future" and decel_zone_m > 0 and xy_length > 1e-9:
            unique_s, indices = np.unique(schedule, return_index=True)
            ticks = np.arange(horizon + 1, dtype=float)[indices]
            lo, hi = np.interp([moving_s, moving_s + xy_length], unique_s, ticks)
            mapped = np.interp(np.linspace(lo, hi, int(count) + 1), ticks, unique_s)
            at = (mapped - moving_s) / xy_length * axis[-1]
            at[0], at[-1] = 0.0, axis[-1]
        if kind == "rotate":
            rotation_slots += int(count)
        sampled = _interpolate(segment, axis, at)
        sampled[0], sampled[-1] = segment[0], segment[-1]
        pieces.append(sampled if not pieces else sampled[1:])
        moving_s += xy_length
    sampled = np.concatenate(pieces)
    if np.any(np.abs(np.diff(sampled[:, 3])) >= 180):
        raise ValueError("Spatial segment turn exceeds representation budget")
    covered = sum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1).sum() for _, s in segments)
    return SpatialSample(sampled[:, :4], reason, (float(sampled[0, 4]), float(sampled[-1, 4])), float(covered), rotation_slots)


def _sample_arc(poses, horizon, target, direction, decel_zone_m, goal_dist):
    """XY arc interpolation: rotations at zero distance have no action slots."""
    from enactive.core.common.trajectory_ops import decel_arc_schedule

    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    available = float(arc[-1])
    lower = max(0.0, available - target) if direction == "history" else 0.0
    upper = available if direction == "history" else min(target, available)
    reason = "target_distance" if available >= target else "recorded_window"
    if upper - lower <= 1e-9:
        index = len(poses) - 1 if direction == "history" else 0
        return SpatialSample(np.repeat(poses[index:index + 1], horizon + 1, axis=0), reason, (float(index), float(index)), 0.0, 0)
    at = decel_arc_schedule(lower, upper, horizon,
        available_arc_length=available if goal_dist is None else goal_dist,
        target_path_length_m=target, decelerate=direction == "future", decel_zone_m=decel_zone_m)
    indexed = np.column_stack([poses, np.arange(len(poses), dtype=float)])
    sampled = _interpolate(indexed, arc, at)
    if np.isclose(at[0], arc[0]):
        sampled[0] = indexed[0]
    if np.isclose(at[-1], arc[-1]):
        sampled[-1] = indexed[-1]
    return SpatialSample(sampled[:, :4], reason, (float(sampled[0, 4]), float(sampled[-1, 4])), float(at[-1] - at[0]), 0)
