"""Path sampling shared by reference-path and dynamic-tracking teachers."""

from __future__ import annotations

import numpy as np

from enactive.core.geometry.coordinate import relative_pose_4d


def normalize_yaw_deg(yaw: float) -> float:
    return float(((float(yaw) + 180.0) % 360.0) - 180.0)


def unwrap_yaw_deg(values: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(values, dtype=np.float64))))


def relative_pose_xyyaw(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    return relative_pose_4d(
        np.asarray(start, dtype=np.float64).reshape(-1)[:4],
        np.asarray(end, dtype=np.float64).reshape(-1)[:4],
        degree=True,
    ).astype(np.float32)


def keypoints_to_relative_actions(keypoints: np.ndarray, horizon: int) -> np.ndarray:
    keypoints = np.asarray(keypoints, dtype=np.float64)
    actions = np.zeros((int(horizon), 4), dtype=np.float32)
    if keypoints.ndim != 2 or keypoints.shape[0] < 2:
        return actions
    pairs = zip(keypoints[:-1], keypoints[1:])
    for idx, (start, end) in enumerate(pairs):
        if idx >= int(horizon):
            break
        actions[idx] = relative_pose_xyyaw(start, end)
    return actions


def path_arc_lengths(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape[0] <= 1:
        return np.zeros((xy.shape[0],), dtype=np.float64)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1))])


def deduplicate_path(path_xy: np.ndarray) -> np.ndarray:
    path = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
    if len(path) < 2:
        return path.copy()
    keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6])
    return path[keep]


def sample_path_at(path_xy: np.ndarray, distances: np.ndarray | float) -> np.ndarray:
    path = deduplicate_path(path_xy)
    values = np.asarray(distances, dtype=np.float64)
    flat = values.reshape(-1)
    if len(path) == 1:
        sampled = np.repeat(path, len(flat), axis=0)
    else:
        arc = path_arc_lengths(path)
        query = np.clip(flat, 0.0, float(arc[-1]))
        sampled = np.stack(
            [np.interp(query, arc, path[:, dim]) for dim in range(2)],
            axis=1,
        )
    return sampled.reshape((*values.shape, 2))
