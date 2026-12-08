from __future__ import annotations

import numpy as np


def aggregate_post_transform_delta_pose_stats(stats_with_weights):
    """Aggregate per-dataset post-transform delta_pose stats for a train config."""
    if not stats_with_weights:
        return None

    mins = []
    maxs = []
    q01s = []
    q99s = []
    means = []
    stds = []
    weights = []

    for stats, weight in stats_with_weights:
        min_v = np.asarray(stats.get("min", []), dtype=np.float64)
        max_v = np.asarray(stats.get("max", []), dtype=np.float64)
        q01_v = np.asarray(stats.get("q01", stats.get("min", [])), dtype=np.float64)
        q99_v = np.asarray(stats.get("q99", stats.get("max", [])), dtype=np.float64)
        mean_v = np.asarray(stats.get("mean", []), dtype=np.float64)
        std_v = np.asarray(stats.get("std", []), dtype=np.float64)

        if min_v.size == 0 or max_v.size == 0:
            continue
        if mean_v.size != min_v.size:
            mean_v = (min_v + max_v) / 2.0
        if std_v.size != min_v.size:
            std_v = np.maximum((max_v - min_v) / 2.0, 0.0)
        if q01_v.size != min_v.size:
            q01_v = min_v
        if q99_v.size != min_v.size:
            q99_v = max_v

        mins.append(min_v)
        maxs.append(max_v)
        q01s.append(q01_v)
        q99s.append(q99_v)
        means.append(mean_v)
        stds.append(std_v)
        weights.append(float(weight) if float(weight) > 0 else 1.0)

    if not mins:
        return None

    mins_arr = np.stack(mins, axis=0)
    maxs_arr = np.stack(maxs, axis=0)
    q01_arr = np.stack(q01s, axis=0)
    q99_arr = np.stack(q99s, axis=0)
    means_arr = np.stack(means, axis=0)
    stds_arr = np.stack(stds, axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    mean = np.sum(means_arr * w[:, None], axis=0)
    second_moment = np.sum((stds_arr**2 + means_arr**2) * w[:, None], axis=0)
    std = np.sqrt(np.maximum(second_moment - mean**2, 0.0))

    return {
        "min": mins_arr.min(axis=0).tolist(),
        "max": maxs_arr.max(axis=0).tolist(),
        "q01": q01_arr.min(axis=0).tolist(),
        "q99": q99_arr.max(axis=0).tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
