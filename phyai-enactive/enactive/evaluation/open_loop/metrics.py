from __future__ import annotations

import math
import re
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np

from enactive.core.common.action_representation import CHUNK_ANCHOR, normalize_navigation_action_representation
from enactive.evaluation.open_loop.goal_parsing import (
    calculate_direction_angle,
    parse_coordinate_string,
    transform_point_from_understander_to_generator,
)
from enactive.evaluation.open_loop.metrics_plot import compute_midpoint_metrics, init_discrete_action_metrics
from enactive.evaluation.open_loop.types import OpenLoopSampleMetrics


SUCCESS_DIST_THRESHOLD = 0.20
DIRECTION_ANGLE_THRESHOLD = 15.0
BETTER_THAN_TEACHER_TOLERANCE_M = 0.05


STOP_RE = re.compile(
    r"\b(stop|stopped|wait|waiting|pause|remain|stand|arrived|reached|once you are|at the)\b",
    re.IGNORECASE,
)

DEFAULT_THRESHOLDS = {
    "endpoint_threshold_m": 0.20,
    "length_ratio_high": 1.50,
    "short_gt_len_m": 0.25,
    "stop_extra_m": 0.25,
    "yaw_error_high_deg": 30.0,
    "yaw_sign_min_deg": 10.0,
    "lateral_sign_min_m": 0.10,
}


def _path_length_xy(path: np.ndarray) -> float:
    xy = path[:, :2]
    segments = np.diff(xy, axis=0, prepend=np.zeros_like(xy[:1]))
    return float(np.linalg.norm(segments, axis=1).sum())


def _finite_world_pose(state: np.ndarray | None) -> np.ndarray | None:
    if state is None or state.ndim != 1 or state.size < 4:
        return None
    pose = state[:4].astype(np.float64, copy=False)
    return pose if np.isfinite(pose).all() else None


def compute_open_loop_sample_metrics(
    *,
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    trajectory_representation: str,
    predicted_goal_text: str | None,
    gt_goal_text: str | None,
    instruction: str,
    sample_id: int,
    enable_text_metrics: bool,
    understander_state: np.ndarray | None = None,
    generator_state: np.ndarray | None = None,
) -> OpenLoopSampleMetrics:
    """Compare [horizon, 4] chunks and project text goals using world X/Y/Z/yaw poses."""
    from enactive.core.geometry.action import relative_action_to_trajectory

    pred_traj_np = np.asarray(pred_traj)
    gt_traj_np = np.asarray(gt_traj)
    if (
        pred_traj_np.ndim != 2
        or pred_traj_np.shape[0] == 0
        or pred_traj_np.shape[1] != 4
        or pred_traj_np.shape != gt_traj_np.shape
    ):
        raise ValueError(
            "Navigation open-loop metrics require matching non-empty [horizon, 4] arrays; "
            f"got pred={pred_traj_np.shape}, target={gt_traj_np.shape}"
        )
    if not np.isfinite(pred_traj_np).all():
        raise ValueError(f"Sample {sample_id} navigation prediction contains non-finite action values")
    if not np.isfinite(gt_traj_np).all():
        raise ValueError(f"Sample {sample_id} navigation target contains non-finite action values")

    pred_goal_pt = parse_coordinate_string(predicted_goal_text) if enable_text_metrics else None
    gt_goal_pt = parse_coordinate_string(gt_goal_text) if enable_text_metrics else None

    representation = normalize_navigation_action_representation(trajectory_representation)
    if representation == CHUNK_ANCHOR:
        pred_abs_path = pred_traj_np.astype(np.float64, copy=False)
        gt_abs_path = gt_traj_np.astype(np.float64, copy=False)
    else:
        origin = np.zeros(4)
        pred_abs_path = relative_action_to_trajectory(origin, pred_traj_np, degree=True)
        gt_abs_path = relative_action_to_trajectory(origin, gt_traj_np, degree=True)

    goal_dist_error = None
    goal_angle_diff = None
    is_goal_success = 0
    is_dir_success = 0
    if pred_goal_pt is not None and gt_goal_pt is not None:
        goal_dist_error = math.dist(pred_goal_pt[:2], gt_goal_pt[:2])
        goal_angle_diff = float(calculate_direction_angle(pred_goal_pt[:2], gt_goal_pt[:2]))
        is_goal_success = int(goal_dist_error < SUCCESS_DIST_THRESHOLD)
        is_dir_success = int(goal_angle_diff < DIRECTION_ANGLE_THRESHOLD)

    displacement_errors = np.linalg.norm(pred_abs_path[:, :2] - gt_abs_path[:, :2], axis=1)
    ade_score = float(np.mean(displacement_errors))
    fde_score = float(displacement_errors[-1])
    is_traj_success = int(fde_score < SUCCESS_DIST_THRESHOLD)
    midpoint_step, ade_half_score, fde_half_score = compute_midpoint_metrics(displacement_errors)
    is_traj_success_half = int(fde_half_score < SUCCESS_DIST_THRESHOLD)

    pred_length = _path_length_xy(pred_abs_path)
    gt_length = _path_length_xy(gt_abs_path)
    length_ratio = float(np.clip(pred_length / (gt_length + 1e-5), 0.0, 10.0))

    is_strict_understander_success = int(
        is_goal_success == 1 and (goal_angle_diff is None or goal_angle_diff < 30.0)
    )
    dist_pred_to_goal = None
    dist_teacher_to_goal = None
    is_traj_reach_goal = 0
    is_better_than_teacher = 0
    understander_pose = _finite_world_pose(understander_state)
    generator_pose = _finite_world_pose(generator_state)
    if gt_goal_pt is not None and understander_pose is not None and generator_pose is not None:
        goal_xy = transform_point_from_understander_to_generator(gt_goal_pt, understander_pose, generator_pose)[:2]
        dist_pred_to_goal = math.dist(pred_abs_path[-1, :2], goal_xy)
        dist_teacher_to_goal = math.dist(gt_abs_path[-1, :2], goal_xy)
        is_traj_reach_goal = int(dist_pred_to_goal < SUCCESS_DIST_THRESHOLD)
        is_better_than_teacher = int(
            dist_pred_to_goal <= dist_teacher_to_goal + BETTER_THAN_TEACHER_TOLERANCE_M
        )

    geometry_bucket = compute_geometry_bucket_record(
        sample_id=sample_id,
        instruction=instruction,
        ade=ade_score,
        fde=fde_score,
        length_ratio=length_ratio,
        pred_length=pred_length,
        gt_length=gt_length,
        pred_abs_path=pred_abs_path,
        gt_abs_path=gt_abs_path,
        success=is_traj_success,
    )
    return OpenLoopSampleMetrics(
        pred_traj_np=pred_traj_np,
        gt_traj_np=gt_traj_np,
        pred_abs_path=pred_abs_path,
        gt_abs_path=gt_abs_path,
        pred_goal_pt=pred_goal_pt,
        gt_goal_pt=gt_goal_pt,
        goal_dist_error=goal_dist_error,
        goal_angle_diff=goal_angle_diff,
        is_goal_success=is_goal_success,
        is_dir_success=is_dir_success,
        is_strict_understander_success=is_strict_understander_success,
        ade_score=ade_score,
        fde_score=fde_score,
        is_traj_success=is_traj_success,
        midpoint_step=midpoint_step,
        ade_half_score=ade_half_score,
        fde_half_score=fde_half_score,
        is_traj_success_half=is_traj_success_half,
        pred_length=pred_length,
        gt_length=gt_length,
        length_ratio=length_ratio,
        displacement_errors=displacement_errors,
        dist_pred_to_goal=dist_pred_to_goal,
        dist_teacher_to_goal=dist_teacher_to_goal,
        is_traj_reach_goal=is_traj_reach_goal,
        is_better_than_teacher=is_better_than_teacher,
        geometry_bucket=geometry_bucket,
    )


def new_open_loop_metrics(*, enable_text_metrics: bool) -> dict[str, list]:
    stats = {
        "ade": [],
        "fde": [],
        "ade_half": [],
        "fde_half": [],
        "length_ratio": [],
        "traj_success_half_20cm": [],
        "traj_success_20cm": [],
    }
    init_discrete_action_metrics(stats)
    if enable_text_metrics:
        stats.update({
            "goal_dist": [],
            "strict_understander_success": [],
            "goal_success_20cm": [],
            "goal_dir_success": [],
            "pred_to_goal_dist": [],
            "teacher_to_goal_dist": [],
            "traj_reach_goal_20cm": [],
            "traj_better_than_teacher": [],
        })
    return stats


def record_open_loop_sample_metrics(
    stats: dict[str, list], metrics: OpenLoopSampleMetrics, *, enable_text_metrics: bool
) -> None:
    """Append one canonical result to an aggregate metrics dictionary."""
    stats["ade"].append(metrics.ade_score)
    stats["fde"].append(metrics.fde_score)
    stats["ade_half"].append(metrics.ade_half_score)
    stats["fde_half"].append(metrics.fde_half_score)
    stats["length_ratio"].append(metrics.length_ratio)
    stats["traj_success_half_20cm"].append(metrics.is_traj_success_half)
    stats["traj_success_20cm"].append(metrics.is_traj_success)

    if not enable_text_metrics or metrics.gt_goal_pt is None:
        return
    if metrics.goal_dist_error is not None:
        stats["goal_dist"].append(metrics.goal_dist_error)
    stats["goal_success_20cm"].append(metrics.is_goal_success)
    stats["goal_dir_success"].append(metrics.is_dir_success)
    stats["strict_understander_success"].append(metrics.is_strict_understander_success)
    if metrics.dist_pred_to_goal is not None:
        stats["pred_to_goal_dist"].append(metrics.dist_pred_to_goal)
        stats["teacher_to_goal_dist"].append(metrics.dist_teacher_to_goal)
        stats["traj_reach_goal_20cm"].append(metrics.is_traj_reach_goal)
        stats["traj_better_than_teacher"].append(metrics.is_better_than_teacher)


def format_open_loop_mean(values: Sequence[float], format_spec: str, unit: str = "") -> str:
    """Format a metric over its eligible observations."""
    return f"{mean(map(float, values)):{format_spec}}{unit}" if len(values) else "N/A"


def wrap_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def sign_mismatch(pred: float, gt: float, threshold: float) -> bool:
    return abs(gt) >= threshold and abs(pred) >= threshold and pred * gt < 0


def as_float(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def compute_geometry_bucket_record(
    *,
    sample_id: int,
    instruction: str,
    ade: float,
    fde: float,
    length_ratio: float,
    pred_length: float,
    gt_length: float,
    pred_abs_path: Iterable[Iterable[float]],
    gt_abs_path: Iterable[Iterable[float]],
    success: bool | int,
    thresholds: Mapping[str, float] | None = None,
) -> Dict[str, Any]:
    """Build one per-sample geometry bucket record for eval summaries."""
    cfg = {**DEFAULT_THRESHOLDS, **dict(thresholds or {})}
    pred_abs = np.asarray(pred_abs_path, dtype=float)
    gt_abs = np.asarray(gt_abs_path, dtype=float)
    if pred_abs.ndim != 2 or gt_abs.ndim != 2 or len(pred_abs) == 0 or len(gt_abs) == 0:
        raise ValueError("pred_abs_path and gt_abs_path must be non-empty 2D arrays")

    pred_final = pred_abs[-1]
    gt_final = gt_abs[-1]
    pred_x, pred_y, pred_yaw = pred_final[0], pred_final[1], pred_final[3]
    gt_x, gt_y, gt_yaw = gt_final[0], gt_final[1], gt_final[3]

    yaw_error = abs(wrap_deg(pred_yaw - gt_yaw))
    yaw_sign_mismatch = sign_mismatch(pred_yaw, gt_yaw, cfg["yaw_sign_min_deg"])
    lateral_sign_mismatch = sign_mismatch(pred_y, gt_y, cfg["lateral_sign_min_m"])
    stop_text = bool(STOP_RE.search(instruction or ""))
    short_target = as_float(gt_length, 0.0) <= cfg["short_gt_len_m"]

    endpoint_fail = as_float(fde) > cfg["endpoint_threshold_m"]
    length_overshoot = as_float(length_ratio) > cfg["length_ratio_high"]
    stop_overshoot = (stop_text or short_target) and (
        as_float(pred_length, 0.0) > as_float(gt_length, 0.0) + cfg["stop_extra_m"]
    )
    yaw_large = yaw_error > cfg["yaw_error_high_deg"]
    sign_mismatch_flag = yaw_sign_mismatch or lateral_sign_mismatch

    return {
        "sample_id": int(sample_id),
        "instruction": instruction or "",
        "ade": as_float(ade),
        "fde": as_float(fde),
        "length_ratio": as_float(length_ratio),
        "pred_length": as_float(pred_length),
        "gt_length": as_float(gt_length),
        "success": int(bool(success)),
        "final_pred_x": as_float(pred_x),
        "final_pred_y": as_float(pred_y),
        "final_pred_yaw": as_float(pred_yaw),
        "final_gt_x": as_float(gt_x),
        "final_gt_y": as_float(gt_y),
        "final_gt_yaw": as_float(gt_yaw),
        "final_forward_error": abs(as_float(pred_x) - as_float(gt_x)),
        "final_lateral_error": abs(as_float(pred_y) - as_float(gt_y)),
        "final_yaw_error_deg": yaw_error,
        "stop_text": int(stop_text),
        "short_target": int(short_target),
        "endpoint_fail": int(endpoint_fail),
        "length_overshoot": int(length_overshoot),
        "stop_overshoot": int(stop_overshoot),
        "yaw_large": int(yaw_large),
        "yaw_sign_mismatch": int(yaw_sign_mismatch),
        "lateral_sign_mismatch": int(lateral_sign_mismatch),
        "sign_mismatch": int(sign_mismatch_flag),
    }


def _mean(rows: List[Mapping[str, Any]], key: str) -> float:
    vals = [as_float(row.get(key)) for row in rows]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else 0.0


def summarize_geometry_buckets(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(records)
    buckets = {
        "endpoint_fail": [row for row in rows if row.get("endpoint_fail")],
        "length_overshoot": [row for row in rows if row.get("length_overshoot")],
        "stop_overshoot": [row for row in rows if row.get("stop_overshoot")],
        "yaw_large": [row for row in rows if row.get("yaw_large")],
        "sign_mismatch": [row for row in rows if row.get("sign_mismatch")],
    }

    summary = {"total": len(rows), "buckets": {}}
    for name, bucket_rows in buckets.items():
        n = len(bucket_rows)
        top = sorted(bucket_rows, key=lambda row: as_float(row.get("fde")), reverse=True)[:8]
        summary["buckets"][name] = {
            "n": n,
            "rate": (n / len(rows)) if rows else 0.0,
            "mean_ade": _mean(bucket_rows, "ade"),
            "mean_fde": _mean(bucket_rows, "fde"),
            "mean_length_ratio": _mean(bucket_rows, "length_ratio"),
            "mean_yaw_error_deg": _mean(bucket_rows, "final_yaw_error_deg"),
            "success_rate": _mean(bucket_rows, "success") if bucket_rows else 0.0,
            "top_fde_sample_ids": [int(row["sample_id"]) for row in top],
        }
    return summary


def format_geometry_bucket_report(
    records: Iterable[Mapping[str, Any]],
    *,
    title: str = "Geometry failure buckets",
) -> str:
    rows = list(records)
    summary = summarize_geometry_buckets(rows)
    lines = [
        f"\n【{title}】",
        "bucket                n/rate           mean ADE   mean FDE   mean len   mean yaw   success   top FDE sample ids",
        "--------------------  ---------------  ---------  ---------  ---------  ---------  --------  ------------------",
    ]
    for name in ("endpoint_fail", "length_overshoot", "stop_overshoot", "yaw_large", "sign_mismatch"):
        bucket = summary["buckets"][name]
        ids = " ".join(str(x) for x in bucket["top_fde_sample_ids"]) or "-"
        count_rate = f"{bucket['n']}/{summary['total']} ({bucket['rate']:.1%})"
        lines.append(
            f"{name:<20}  "
            f"{count_rate:<15}  "
            f"{bucket['mean_ade']:>9.4f}  "
            f"{bucket['mean_fde']:>9.4f}  "
            f"{bucket['mean_length_ratio']:>9.2f}  "
            f"{bucket['mean_yaw_error_deg']:>8.1f}deg  "
            f"{bucket['success_rate']:>7.1%}  "
            f"{ids}"
        )
    return "\n".join(lines) + "\n"
