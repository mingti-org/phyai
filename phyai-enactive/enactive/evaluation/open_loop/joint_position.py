"""Open-loop metrics and visualization for physical joint-position policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from enactive.data.trajectory.studio.kinematics import (
    DerivedArticulation,
    DerivedKinematicScene,
)


@dataclass(frozen=True)
class JointPositionSampleMetrics:
    mae: float
    rmse: float
    final_mae: float
    max_abs_error: float
    per_dimension_mae: tuple[float, ...]
    per_dimension_rmse: tuple[float, ...]
    per_dimension_final_abs_error: tuple[float, ...]
    valid_steps: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "mae": self.mae,
            "rmse": self.rmse,
            "final_mae": self.final_mae,
            "max_abs_error": self.max_abs_error,
            "per_dimension_mae": list(self.per_dimension_mae),
            "per_dimension_rmse": list(self.per_dimension_rmse),
            "per_dimension_final_abs_error": list(self.per_dimension_final_abs_error),
            "valid_steps": self.valid_steps,
        }


def compute_joint_position_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    valid_steps: int | None = None,
) -> JointPositionSampleMetrics:
    """Compare two absolute physical action chunks in their native coordinates."""

    predicted = np.asarray(pred, dtype=np.float32)
    expected = np.asarray(target, dtype=np.float32)
    if predicted.ndim != 2 or predicted.shape != expected.shape or predicted.shape[1] <= 0:
        raise ValueError(
            "Joint-position open-loop metrics require matching [horizon, dimension] arrays; "
            f"got pred={predicted.shape}, target={expected.shape}"
        )
    steps = predicted.shape[0] if valid_steps is None else int(valid_steps)
    if steps <= 0 or steps > predicted.shape[0]:
        raise ValueError(f"valid_steps must be in [1, {predicted.shape[0]}], got {steps}")
    predicted = predicted[:steps]
    expected = expected[:steps]
    if not (np.isfinite(predicted).all() and np.isfinite(expected).all()):
        raise ValueError("Joint-position metrics require finite prediction and target values at every scored step")
    error = np.subtract(predicted, expected, dtype=np.float64)
    absolute_error = np.abs(error)
    squared_error = np.square(error)
    return JointPositionSampleMetrics(
        mae=float(np.mean(absolute_error)),
        rmse=float(np.sqrt(np.mean(squared_error))),
        final_mae=float(np.mean(absolute_error[-1])),
        max_abs_error=float(np.max(absolute_error)),
        per_dimension_mae=tuple(float(value) for value in np.mean(absolute_error, axis=0)),
        per_dimension_rmse=tuple(float(value) for value in np.sqrt(np.mean(squared_error, axis=0))),
        per_dimension_final_abs_error=tuple(float(value) for value in absolute_error[-1]),
        valid_steps=steps,
    )


def summarize_joint_position_metrics(
    samples: Iterable[JointPositionSampleMetrics],
    *,
    dimension_names: tuple[str, ...],
) -> dict[str, Any]:
    rows = list(samples)
    if not rows:
        raise ValueError("Cannot summarize zero joint-position samples")
    dimension = len(rows[0].per_dimension_mae)
    if len(dimension_names) != dimension:
        raise ValueError("dimension_names width does not match joint-position metrics")
    for row in rows:
        if len(row.per_dimension_mae) != dimension:
            raise ValueError("Joint-position samples do not share one action dimension")
    weights = np.asarray([row.valid_steps for row in rows], dtype=np.float64)
    per_dimension_mae = np.asarray(
        [row.per_dimension_mae for row in rows], dtype=np.float64
    )
    per_dimension_rmse = np.asarray(
        [row.per_dimension_rmse for row in rows], dtype=np.float64
    )
    return {
        "sample_count": len(rows),
        "mean_mae": float(np.average([row.mae for row in rows], weights=weights)),
        "mean_rmse": float(
            np.sqrt(np.average(np.square([row.rmse for row in rows]), weights=weights))
        ),
        "mean_final_mae": float(np.mean([row.final_mae for row in rows])),
        "max_abs_error": float(np.max([row.max_abs_error for row in rows])),
        "dimension_names": list(dimension_names),
        "per_dimension_mae": np.average(
            per_dimension_mae, weights=weights, axis=0
        ).tolist(),
        "per_dimension_rmse": np.sqrt(
            np.average(np.square(per_dimension_rmse), weights=weights, axis=0)
        ).tolist(),
        "per_dimension_final_abs_error": np.mean(
            np.asarray([row.per_dimension_final_abs_error for row in rows], dtype=np.float64), axis=0
        ).tolist(),
    }


def _compact_dimension_names(names: tuple[str, ...]) -> tuple[str, ...]:
    split = [name.split(".") for name in names]
    common = 0
    while split and all(len(parts) > common for parts in split):
        candidate = split[0][common]
        if not all(parts[common] == candidate for parts in split):
            break
        common += 1
    compact = tuple(".".join(parts[common:]) or name for name, parts in zip(names, split))
    return compact


def _draw_joint_position_summary(
    figure,
    subplot_spec,
    *,
    rgb_views: dict[str, Any],
    pred: np.ndarray,
    target: np.ndarray,
    dimension_names: tuple[str, ...],
    instruction: str,
    sample_id: int,
    metrics: JointPositionSampleMetrics,
) -> None:
    """Draw the static camera and per-dimension comparison panel."""

    predicted = np.asarray(pred, dtype=np.float32)
    expected = np.asarray(target, dtype=np.float32)
    dimension = predicted.shape[1]
    if len(dimension_names) != dimension:
        raise ValueError("dimension_names width does not match plotted actions")
    view_items = list(rgb_views.items())
    plot_columns = min(4, max(1, dimension))
    plot_rows = int(math.ceil(dimension / plot_columns))
    summary = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=subplot_spec,
        height_ratios=[1.0, max(1.8, 0.9 * plot_rows)],
        hspace=0.18,
    )

    top = gridspec.GridSpecFromSubplotSpec(
        1,
        max(1, len(view_items)),
        subplot_spec=summary[0],
        wspace=0.08,
    )
    for index, (view_name, image) in enumerate(view_items):
        axis = figure.add_subplot(top[0, index])
        axis.imshow(np.asarray(image))
        axis.set_title(str(view_name).replace("_", " ").title(), fontsize=10)
        axis.axis("off")
    if not view_items:
        figure.add_subplot(top[0, 0]).axis("off")

    bottom = gridspec.GridSpecFromSubplotSpec(
        plot_rows,
        plot_columns,
        subplot_spec=summary[1],
        hspace=0.52,
        wspace=0.28,
    )
    compact_names = _compact_dimension_names(dimension_names)
    steps = np.arange(metrics.valid_steps)
    for dim in range(dimension):
        axis = figure.add_subplot(bottom[dim // plot_columns, dim % plot_columns])
        axis.plot(steps, predicted[: metrics.valid_steps, dim], color="#2463a9", marker="o", label="Pred")
        axis.plot(steps, expected[: metrics.valid_steps, dim], color="#c73b3b", linestyle="--", marker="s", label="GT")
        axis.set_title(
            f"d{dim}: {compact_names[dim]}  |  MAE {metrics.per_dimension_mae[dim]:.4f}",
            fontsize=8,
        )
        if dim // plot_columns == plot_rows - 1:
            axis.set_xlabel("Action step", fontsize=8)
        if dim % plot_columns == 0:
            axis.set_ylabel("Physical value", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(True, alpha=0.25)
        if dim == 0:
            axis.legend(fontsize=8)
    for empty in range(dimension, plot_rows * plot_columns):
        figure.add_subplot(bottom[empty // plot_columns, empty % plot_columns]).axis("off")

    title_instruction = " ".join(str(instruction).split())
    figure.suptitle(
        f"Sample {sample_id} | joint-position open loop | "
        f"MAE {metrics.mae:.4f}, RMSE {metrics.rmse:.4f}\n{title_instruction}",
        fontsize=12,
    )


def _action_articulation(scene: DerivedKinematicScene) -> DerivedArticulation:
    matches = [item for item in scene.articulations if item.source_type == "action"]
    if len(matches) != 1:
        raise ValueError(
            "Joint-position skeleton animation requires exactly one registered action "
            f"articulation, found {len(matches)}"
        )
    return matches[0]


def _state_articulation(scene: DerivedKinematicScene) -> DerivedArticulation | None:
    matches = [item for item in scene.articulations if item.source_type == "state"]
    return matches[0] if len(matches) == 1 else None


def _eef_trajectories(
    scene: DerivedKinematicScene,
    *,
    source_type: str,
) -> dict[str, np.ndarray]:
    return {
        item.role: np.asarray(item.positions, dtype=np.float64)
        for item in scene.trajectories
        if item.source_type == source_type and item.role.endswith("_eef")
    }


def _set_equal_3d_bounds(axis, points: np.ndarray) -> None:
    lower = np.nanmin(points, axis=0)
    upper = np.nanmax(points, axis=0)
    center = (lower + upper) / 2.0
    radius = max(float(np.max(upper - lower)) * 0.58, 0.18)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1.0, 1.0, 1.0))


def _save_gif_frames(
    figure,
    path: Path,
    *,
    frame_count: int,
    frame_rate: int,
    update,
) -> None:
    """Render full frames with one shared palette so the static panel is pixel-stable."""

    frames: list[Image.Image] = []
    try:
        for frame_index in range(frame_count):
            update(frame_index)
            figure.canvas.draw()
            rgba = np.asarray(figure.canvas.buffer_rgba(), dtype=np.uint8).copy()
            frames.append(Image.fromarray(rgba, mode="RGBA").convert("RGB"))
        palette = frames[0].convert(
            "P",
            palette=Image.Palette.ADAPTIVE,
            colors=256,
        )
        quantized = [
            frame.quantize(palette=palette, dither=Image.Dither.NONE)
            for frame in frames
        ]
        quantized[0].save(
            path,
            save_all=True,
            append_images=quantized[1:],
            duration=round(1000 / frame_rate),
            loop=0,
            disposal=2,
            optimize=False,
        )
    finally:
        plt.close(figure)


def save_joint_position_comparison_animation(
    output_path: str | Path,
    *,
    rgb_views: dict[str, Any],
    pred: np.ndarray,
    target: np.ndarray,
    dimension_names: tuple[str, ...],
    metrics: JointPositionSampleMetrics,
    pred_scene: DerivedKinematicScene | None,
    target_scene: DerivedKinematicScene | None,
    instruction: str,
    sample_id: int,
    source_fps: float,
    playback_fps: int = 5,
) -> None:
    """Save one GIF with a fixed diagnostic panel above an animated FK comparison."""

    predicted = np.asarray(pred, dtype=np.float32)
    expected = np.asarray(target, dtype=np.float32)
    if predicted.ndim != 2 or predicted.shape != expected.shape:
        raise ValueError(
            "Joint-position comparison animation requires matching [step, dimension] arrays; "
            f"got pred={predicted.shape}, target={expected.shape}"
        )
    if len(dimension_names) != predicted.shape[1]:
        raise ValueError("dimension_names width does not match animated actions")
    if (pred_scene is None) != (target_scene is None):
        raise ValueError("Predicted and target kinematic scenes must both be provided or both omitted")

    plot_columns = min(4, max(1, predicted.shape[1]))
    plot_rows = int(math.ceil(predicted.shape[1] / plot_columns))
    figure_width = max(12.0, 3.2 * plot_columns)
    figure_height = 9.0 + 2.8 * plot_rows
    figure = plt.figure(
        figsize=(figure_width, figure_height),
        dpi=90,
    )
    outer = gridspec.GridSpec(
        2,
        1,
        figure=figure,
        height_ratios=[max(4.0, 1.0 + 1.2 * plot_rows), 3.4],
        hspace=0.08,
        left=0.055,
        right=0.97,
        bottom=0.035,
        top=0.93,
    )
    _draw_joint_position_summary(
        figure,
        outer[0],
        rgb_views=rgb_views,
        pred=predicted,
        target=expected,
        dimension_names=dimension_names,
        instruction=instruction,
        sample_id=sample_id,
        metrics=metrics,
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_rate = max(1, int(playback_fps))

    if pred_scene is None or target_scene is None:
        axis = figure.add_subplot(outer[1])
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "Registered 3D skeleton unavailable for this robot contract",
            ha="center",
            va="center",
            fontsize=12,
        )
        _save_gif_frames(
            figure,
            path,
            frame_count=1,
            frame_rate=frame_rate,
            update=lambda _frame: (),
        )
        return

    pred_articulation = _action_articulation(pred_scene)
    target_articulation = _action_articulation(target_scene)
    pred_points = np.asarray(pred_articulation.points, dtype=np.float64)
    target_points = np.asarray(target_articulation.points, dtype=np.float64)
    if pred_points.ndim != 3 or pred_points.shape != target_points.shape:
        raise ValueError(
            "Predicted and target action skeletons must have matching [step, joint, xyz] "
            f"arrays; got pred={pred_points.shape}, target={target_points.shape}"
        )
    if pred_points.shape[0] <= 0:
        raise ValueError("Joint-position skeleton animation requires at least one action step")
    if pred_articulation.edges != target_articulation.edges:
        raise ValueError("Predicted and target skeletons use different registered link graphs")
    if not np.all(np.isfinite(pred_points)) or not np.all(np.isfinite(target_points)):
        raise ValueError("Joint-position skeleton animation received non-finite FK points")

    pred_eef = _eef_trajectories(pred_scene, source_type="action")
    target_eef = _eef_trajectories(target_scene, source_type="action")
    current_eef = _eef_trajectories(target_scene, source_type="state")
    shared_roles = sorted(set(pred_eef).intersection(target_eef, current_eef))
    current_articulation = _state_articulation(target_scene)
    current_points = (
        np.asarray(current_articulation.points[0], dtype=np.float64)
        if current_articulation is not None and len(current_articulation.points)
        else None
    )
    bounds_parts = [pred_points.reshape(-1, 3), target_points.reshape(-1, 3)]
    if current_points is not None:
        bounds_parts.append(current_points.reshape(-1, 3))
    bounds = np.concatenate(bounds_parts, axis=0)

    axis = figure.add_subplot(outer[1], projection="3d")
    pred_color = "#2463a9"
    target_color = "#c74440"
    current_color = "#707b80"
    role_markers = {"left_eef": "o", "right_eef": "^"}

    def draw_skeleton(
        points: np.ndarray,
        *,
        color: str,
        linestyle: str,
        alpha: float,
        linewidth: float,
    ) -> None:
        for start, end in pred_articulation.edges:
            segment = points[[start, end]]
            axis.plot(
                segment[:, 0],
                segment[:, 1],
                segment[:, 2],
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha,
            )
        axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=color,
            s=16,
            alpha=alpha,
            depthshade=False,
        )

    def update(frame: int) -> tuple[()]:
        axis.clear()
        if current_points is not None:
            draw_skeleton(
                current_points,
                color=current_color,
                linestyle=":",
                alpha=0.94 if frame == 0 else 0.34,
                linewidth=2.0 if frame == 0 else 1.0,
            )
        action_frame = frame - 1
        if action_frame >= 0:
            draw_skeleton(
                target_points[action_frame],
                color=target_color,
                linestyle="--",
                alpha=0.82,
                linewidth=2.0,
            )
            draw_skeleton(
                pred_points[action_frame],
                color=pred_color,
                linestyle="-",
                alpha=0.9,
                linewidth=2.2,
            )
        for role in shared_roles:
            marker = role_markers.get(role, "o")
            origin = current_eef[role][0]
            if action_frame < 0:
                axis.scatter(
                    *origin,
                    color=current_color,
                    marker=marker,
                    s=28,
                    depthshade=False,
                )
                continue
            target_path = np.concatenate(
                [origin[None, :], target_eef[role][: action_frame + 1]],
                axis=0,
            )
            pred_path = np.concatenate(
                [origin[None, :], pred_eef[role][: action_frame + 1]],
                axis=0,
            )
            axis.plot(
                target_path[:, 0],
                target_path[:, 1],
                target_path[:, 2],
                color=target_color,
                linestyle="--",
                marker=marker,
                markersize=3.5,
                linewidth=1.5,
                alpha=0.8,
            )
            axis.plot(
                pred_path[:, 0],
                pred_path[:, 1],
                pred_path[:, 2],
                color=pred_color,
                linestyle="-",
                marker=marker,
                markersize=3.5,
                linewidth=1.7,
                alpha=0.9,
            )

        _set_equal_3d_bounds(axis, bounds)
        axis.view_init(elev=24, azim=-58)
        axis.set_xlabel("X forward (m)")
        axis.set_ylabel("Y left (m)")
        axis.set_zlabel("Z up (m)")
        axis.grid(True, alpha=0.24)
        if action_frame < 0:
            title = f"Sample {sample_id} | frame 0 | Current state (shared trajectory origin)"
        else:
            elapsed = action_frame / float(source_fps) if source_fps > 0 else 0.0
            title = (
                f"Sample {sample_id} | action target {action_frame + 1}/{len(pred_points)} | "
                f"source offset +{elapsed:.3f}s"
            )
        axis.set_title(title, fontsize=10)
        handles = [
            Line2D([0], [0], color=pred_color, linewidth=2.2, label="Prediction"),
            Line2D(
                [0],
                [0],
                color=target_color,
                linestyle="--",
                linewidth=2.0,
                label="Ground truth",
            ),
        ]
        if current_points is not None:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=current_color,
                    linestyle=":",
                    linewidth=1.0,
                    label="Current state",
                )
            )
        for role in shared_roles:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=current_color,
                    marker=role_markers.get(role, "o"),
                    linewidth=0,
                    label=f"{role.removesuffix('_eef').title()} EEF trail",
                )
            )
        axis.legend(handles=handles, loc="upper left", fontsize=8)
        return ()

    _save_gif_frames(
        figure,
        path,
        frame_count=pred_points.shape[0] + 1,
        frame_rate=frame_rate,
        update=update,
    )


__all__ = [
    "JointPositionSampleMetrics",
    "compute_joint_position_metrics",
    "save_joint_position_comparison_animation",
    "summarize_joint_position_metrics",
]
