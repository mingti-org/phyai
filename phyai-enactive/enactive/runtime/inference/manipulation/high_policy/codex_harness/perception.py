"""Observation history, SAM3, and calibrated RGB-D perception tools."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import numpy as np
from PIL import Image

from enactive.runtime.inference.common.openai_responses import image_array_data_url

from ..contract import ManipulationHighPolicyInput
from ._constants import (
    COLOR_IDENTITY_CONFLICT_FRACTION,
    COLOR_IDENTITY_MIN_FRACTION,
    RECENT_OBSERVATION_LIMIT,
    SAM3_MIN_SCORE,
)


class CodexHarnessPerceptionMixin:
    """Retain calibrated observations and derive non-privileged geometry."""

    @staticmethod
    def _step_for_input(planner_input: ManipulationHighPolicyInput) -> int:
        return int(planner_input.step_id) if planner_input.step_id is not None else 0

    def _effector_pose(self, planner_input: ManipulationHighPolicyInput) -> dict[str, Any] | None:
        poses = planner_input.metadata.get("eef_poses", {})
        arm = self._selected_arm
        if arm is None and len(poses) == 1:
            arm = next(iter(poses))
        return poses.get(arm)

    def _eef_position(self, planner_input: ManipulationHighPolicyInput) -> np.ndarray | None:
        pose = self._effector_pose(planner_input)
        if pose is None:
            return None
        xyz = np.asarray(pose["position_xyz"], dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("eef_poses.position_xyz must contain three finite metres")
        return xyz

    def _gripper_opening(self, planner_input: ManipulationHighPolicyInput) -> float | None:
        pose = self._effector_pose(planner_input)
        if pose is None or "gripper_opening_m" not in pose:
            return None
        opening = float(pose["gripper_opening_m"])
        if not np.isfinite(opening) or opening < 0:
            raise ValueError("eef_poses.gripper_opening_m must be finite and nonnegative")
        return opening

    def _record_observation(self, planner_input: ManipulationHighPolicyInput) -> None:
        step = self._step_for_input(planner_input)
        frame_id = planner_input.metadata.get("geometry_frame_id", planner_input.metadata.get("geometry_frame"))
        if self._geometry_frame_id is not None and frame_id != self._geometry_frame_id:
            self._grasp_grounding = self._empty_grasp_grounding()
            self._coarse_groundings.clear()
            self._held_object_grounding = None
            self._placement_groundings.clear()
        self._geometry_frame_id = frame_id
        proprio = np.asarray(planner_input.proprio_state, dtype=np.float64).reshape(-1)
        eef = self._eef_position(planner_input)
        self._last_eef_pos = tuple(eef) if eef is not None else None
        state = {
            "step": step,
            "task_language": planner_input.instruction,
            "state": {
                "proprio_schema": planner_input.metadata.get("proprio_schema", []),
                "eef_poses": copy.deepcopy(planner_input.metadata.get("eef_poses", {})),
                "geometry_frame": planner_input.metadata.get("geometry_frame"),
                "proprio": proprio.round(6).tolist(),
            },
            "task_success": bool(planner_input.task_success),
            "episode_truncated": bool(planner_input.metadata.get("episode_truncated", False)),
            "log": {
                "command": planner_input.last_primitive_result.get("command"),
                "result": self._json_safe(planner_input.last_primitive_result) or None,
                "elapsed_s": planner_input.last_primitive_result.get("elapsed_s"),
            },
        }
        self._driver_state_history[step] = state
        snapshot = ManipulationHighPolicyInput(
            episode_id=planner_input.episode_id,
            scene_id=planner_input.scene_id,
            step_id=step,
            instruction=planner_input.instruction,
            rgb=np.asarray(planner_input.rgb).copy(),
            rgb_views={key: np.asarray(value).copy() for key, value in planner_input.rgb_views.items()},
            proprio_state=np.asarray(planner_input.proprio_state).copy(),
            task_success=bool(planner_input.task_success),
            supported_primitives=tuple(planner_input.supported_primitives),
            last_primitive_result=copy.deepcopy(planner_input.last_primitive_result),
            depth_m=None if planner_input.depth_m is None else np.asarray(planner_input.depth_m).copy(),
            camera_to_world=(
                None if planner_input.camera_to_world is None else np.asarray(planner_input.camera_to_world).copy()
            ),
            depth_views={key: np.asarray(value).copy() for key, value in planner_input.depth_views.items()},
            camera_to_world_views={
                key: np.asarray(value).copy() for key, value in planner_input.camera_to_world_views.items()
            },
            metadata=copy.deepcopy(planner_input.metadata),
            completion_authority=planner_input.completion_authority,
        )
        self._observation_history[step] = snapshot
        while len(self._observation_history) > RECENT_OBSERVATION_LIMIT:
            del self._observation_history[next(iter(self._observation_history))]

    def _observation_for_tool(
        self,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> ManipulationHighPolicyInput:
        raw_step = arguments.get("step")
        if raw_step is None:
            step = max(self._observation_history, default=self._step_for_input(planner_input))
        else:
            step = int(raw_step)
        source = self._observation_history.get(step)
        if source is None:
            raise ValueError(
                f"calibrated observation for step {step} is not retained; only the latest five steps are available"
            )
        return source

    def _segment(
        self,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        if not self._sam3.configured:
            return {"error": "SAM3 is not configured", "fallback": "Use back_project."}
        camera, resolution, view_name = self._resolve_perception_view(
            arguments,
            planner_input,
        )
        image = planner_input.rgb_views.get(view_name)
        depth = planner_input.depth_views.get(view_name)
        transform = planner_input.camera_to_world_views.get(view_name)
        if image is None or depth is None or transform is None:
            return {
                "error": (f"SAM3 {camera} {resolution} view lacks paired live RGB-D calibration"),
                "fallback": "Use an available calibrated camera with back_project.",
            }
        prompt = arguments.get("prompt")
        prompt = str(prompt).strip() if prompt is not None else ""
        point = arguments.get("point")
        has_prompt = bool(prompt)
        has_point = point is not None
        if has_prompt == has_point:
            return {"error": "segment requires exactly one of prompt or point"}
        if has_point and (not isinstance(point, list) or len(point) != 2):
            return {"error": "segment point must be [row, col]"}
        try:
            result = self._sam3.segment(
                np.asarray(image),
                text_prompt=prompt if has_prompt else None,
                point=None if has_prompt else [int(point[0]), int(point[1])],
                min_score=float(arguments.get("min_score", SAM3_MIN_SCORE)),
            )
            if not result.found:
                failed = {
                    "found": False,
                    "step": self._step_for_input(planner_input),
                    "camera": camera,
                    "resolution": resolution,
                    "score": result.score,
                    "box": result.box,
                    "world_xyz": None,
                    "world_error": str(result.reason or "SAM3 found no mask"),
                    "error": str(result.reason or "SAM3 found no mask"),
                    "fallback": "Inspect the live image and use back_project.",
                }
                self._store_segment_artifact(failed, arguments=arguments)
                return failed
            if result.mask is None:
                raise RuntimeError("SAM3 found a segment but omitted its mask")
            mask = np.asarray(result.mask, dtype=bool)
            world = self._mask_to_world(mask, depth, transform)
            overlay = np.asarray(image, dtype=np.uint8).copy()
            if overlay.shape[:2] != mask.shape:
                raise ValueError(f"SAM3 mask/image mismatch: mask={mask.shape}, image={overlay.shape[:2]}")
            overlay[mask] = (
                0.55 * overlay[mask].astype(np.float32) + 0.45 * np.asarray([255.0, 0.0, 0.0], dtype=np.float32)
            ).astype(np.uint8)
        except Exception as exc:  # noqa: BLE001
            return {
                "error": f"Local SAM3 inference failed: {exc}",
                "camera": camera,
                "resolution": resolution,
                "fallback": "Inspect the live image and use back_project.",
            }
        output = {
            "found": True,
            "step": self._step_for_input(planner_input),
            "camera": camera,
            "resolution": resolution,
            "score": (round(float(result.score), 3) if result.score is not None else None),
            "box": result.box,
            **world,
            "color_profile": self._mask_color_profile(np.asarray(image), mask),
            "overlay_attached": True,
            "_attached_images": [
                {
                    "label": (
                        "SAM3 mask overlay for the preceding segment call. Verify that the red mask "
                        "matches the intended semantic entity before moving."
                    ),
                    "image_url": image_array_data_url(overlay),
                }
            ],
        }
        if has_prompt:
            identity_warning = self._color_identity_warning(prompt, output["color_profile"])
            output["color_identity_match"] = identity_warning is None
            if identity_warning is not None:
                output.update(
                    {
                        "identity_mismatch": identity_warning,
                        "error": (
                            "SAM3 candidate rejected by visible-color identity check: " + identity_warning
                        ),
                        "fallback": (
                            "Inspect the attached candidate overlay, refine the visible descriptor, or point-ground "
                            "the intended instance. Do not approach this rejected candidate."
                        ),
                    }
                )
        self._store_segment_artifact(output, arguments=arguments, overlay=overlay)
        return output

    @staticmethod
    def _mask_color_profile(image: np.ndarray, mask: np.ndarray) -> dict[str, float | str]:
        """Summarize visible mask colors for identity checks, independent of SAM text scores."""
        rgb_image = np.asarray(image, dtype=np.float32)
        if rgb_image.ndim != 3 or rgb_image.shape[2] < 3 or rgb_image.shape[:2] != mask.shape:
            return {}
        pixels = rgb_image[..., :3][mask]
        if pixels.size == 0:
            return {}
        pixels = np.clip(pixels / 255.0, 0.0, 1.0)
        red, green, blue = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        high = pixels.max(axis=1)
        low = pixels.min(axis=1)
        chroma = high - low
        fractions = {
            "red": np.mean((red > 0.30) & (red > 1.25 * green) & (red > 1.25 * blue)),
            "yellow": np.mean(
                (red > 0.35) & (green > 0.30) & (blue < 0.78 * np.minimum(red, green))
            ),
            "green": np.mean((green > 0.25) & (green > 1.20 * red) & (green > 1.20 * blue)),
            "blue": np.mean((blue > 0.25) & (blue > 1.20 * red) & (blue > 1.20 * green)),
            "white": np.mean((chroma < 0.18) & (high > 0.58)),
            "gray": np.mean((chroma < 0.16) & (high >= 0.20) & (high <= 0.68)),
            "black": np.mean(high < 0.20),
            "brown": np.mean(
                (red > 0.20)
                & (red > 1.12 * blue)
                & (green > 0.45 * red)
                & (green < 0.90 * red)
            ),
        }
        rounded = {name: round(float(value), 3) for name, value in fractions.items()}
        rounded["dominant"] = max(fractions, key=fractions.get)
        return rounded

    @staticmethod
    def _color_identity_warning(prompt: str, profile: dict[str, float | str]) -> str | None:
        tokens = set(re.findall(r"[a-z]+", prompt.casefold()))
        aliases = {"grey": "gray"}
        requested = {aliases.get(token, token) for token in tokens} & {
            "black",
            "blue",
            "brown",
            "gray",
            "green",
            "red",
            "white",
            "yellow",
        }
        if not requested or not profile:
            return None

        fractions = {
            name: float(profile.get(name, 0.0))
            for name in ("black", "blue", "brown", "gray", "green", "red", "white", "yellow")
        }
        for color in sorted(requested):
            visible = fractions[color]
            if color == "white":
                visible = fractions["white"] + fractions["gray"]
            elif color == "gray":
                visible = fractions["gray"] + fractions["white"]
            if visible < COLOR_IDENTITY_MIN_FRACTION:
                return f"prompt requests {color}, but its visible mask fraction is only {visible:.3f}"

        requested_saturated = requested & {"blue", "green", "red", "yellow"}
        for conflicting in ("red", "yellow", "green", "blue"):
            if conflicting in requested_saturated:
                continue
            conflict_fraction = fractions[conflicting]
            requested_fraction = max(
                [
                    fractions[color]
                    for color in requested_saturated
                    if color in fractions
                ]
                + [fractions["white"] + fractions["gray"] if requested & {"white", "gray"} else 0.0]
            )
            white_mug_conflict = bool(
                "mug" in tokens
                and requested & {"white", "gray"}
                and conflict_fraction >= COLOR_IDENTITY_CONFLICT_FRACTION
            )
            if (
                white_mug_conflict
                or (
                    conflict_fraction >= COLOR_IDENTITY_CONFLICT_FRACTION
                    and conflict_fraction > 1.5 * max(requested_fraction, 0.01)
                )
            ):
                return (
                    f"mask is predominantly {conflicting} ({conflict_fraction:.3f}) rather than the requested "
                    f"color identity ({requested_fraction:.3f})"
                )
        return None

    def _store_segment_artifact(
        self,
        result: dict[str, Any],
        *,
        arguments: dict[str, Any],
        overlay: np.ndarray | None = None,
    ) -> None:
        step = int(result.get("step", 0))
        segments_dir = self._episode_artifact_dir() / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)
        index = 0
        while (segments_dir / f"segment_{step:02d}_{index:02d}.json").exists():
            index += 1
        segment_path = segments_dir / f"segment_{step:02d}_{index:02d}.json"
        overlay_path = segments_dir / f"segment_overlay_{step:02d}_{index:02d}.png"
        artifact = {
            key: self._json_safe(value)
            for key, value in result.items()
            if not key.startswith("_") and key != "overlay_attached"
        }
        artifact.update(
            {
                "mode": "text" if str(arguments.get("prompt") or "").strip() else "point",
                "min_score": float(arguments.get("min_score", SAM3_MIN_SCORE)),
            }
        )
        if artifact["mode"] == "text":
            artifact["prompt"] = str(arguments.get("prompt") or "").strip()
        else:
            artifact["point"] = self._json_safe(arguments.get("point"))
        segment_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
        result["segment_path"] = str(segment_path)
        if overlay is not None:
            Image.fromarray(np.asarray(overlay, dtype=np.uint8)).save(overlay_path)
            result["overlay_path"] = str(overlay_path)

    @staticmethod
    def _mask_to_world(
        mask: np.ndarray,
        depth: np.ndarray,
        transform: np.ndarray,
    ) -> dict[str, Any]:
        depth_array = np.asarray(depth, dtype=np.float64)
        if depth_array.ndim == 3:
            depth_array = depth_array[..., 0]
        transform_array = np.asarray(transform, dtype=np.float64)
        if mask.shape != depth_array.shape or transform_array.shape != (4, 4):
            return {
                "world_xyz": None,
                "world_error": (
                    f"SAM3 mask/depth calibration mismatch: mask={mask.shape}, "
                    f"depth={depth_array.shape}, transform={transform_array.shape}"
                ),
                "n_pixels": int(mask.sum()),
                "n_valid": 0,
            }
        rows, cols = np.where(mask)
        if rows.size == 0:
            return {"world_xyz": None, "world_error": "empty mask", "n_pixels": 0, "n_valid": 0}
        z = depth_array[rows, cols]
        valid = np.isfinite(z) & (z > 0)
        rows = rows[valid]
        cols = cols[valid]
        z = z[valid]
        if z.size < 10:
            return {
                "world_xyz": None,
                "world_error": f"too few valid depth pixels ({z.size})",
                "n_pixels": int(mask.sum()),
                "n_valid": int(z.size),
            }
        camera_points = np.stack((cols * z, rows * z, z, np.ones_like(z)), axis=0)
        world_points = (transform_array @ camera_points)[:3].T
        valid_world = np.isfinite(world_points).all(axis=1)
        world_points = world_points[valid_world]
        if world_points.shape[0] < 10:
            return {
                "world_xyz": None,
                "world_error": f"too few valid world points ({world_points.shape[0]})",
                "n_pixels": int(mask.sum()),
                "n_valid": int(world_points.shape[0]),
            }
        return {
            "centroid_pixel": [
                int(round(float(np.median(cols)))),
                int(round(float(np.median(rows)))),
            ],
            "n_pixels": int(mask.sum()),
            "n_valid": int(world_points.shape[0]),
            "world_xyz": np.median(world_points, axis=0).round(4).tolist(),
            "world_min_xyz": world_points.min(axis=0).round(4).tolist(),
            "world_max_xyz": world_points.max(axis=0).round(4).tolist(),
        }

    def _back_project(
        self,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        if arguments.get("row") is None or arguments.get("col") is None:
            return {
                "error": (
                    "provide either (row, col) for a single pixel, or row_range=[r0,r1] "
                    "and col_range=[c0,c1] for a region center"
                )
            }
        camera, resolution, view_name = self._resolve_perception_view(
            arguments,
            planner_input,
        )
        depth = planner_input.depth_views.get(view_name)
        transform = planner_input.camera_to_world_views.get(view_name)
        if view_name == "base":
            depth = planner_input.depth_m if depth is None else depth
            transform = planner_input.camera_to_world if transform is None else transform
        if view_name not in planner_input.rgb_views:
            return {"error": f"current observation has no {camera} {resolution} RGB view"}
        if depth is None or transform is None:
            return {"error": (f"current client did not provide calibrated RGB-D for {camera} {resolution}")}
        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        transform = np.asarray(transform, dtype=np.float64)
        if depth.ndim != 2 or transform.shape != (4, 4):
            return {"error": "invalid calibrated RGB-D shape"}
        row = int(round(float(arguments.get("row", -1))))
        col = int(round(float(arguments.get("col", -1))))
        if row < 0 or col < 0 or row >= depth.shape[0] or col >= depth.shape[1]:
            return {"error": f"pixel {(row, col)} is outside image shape {depth.shape}"}
        z = float(depth[row, col])
        if not np.isfinite(z) or z <= 0:
            return {"error": f"pixel {(row, col)} has invalid depth {z}"}
        camera_point = np.array([col * z, row * z, z, 1.0], dtype=np.float64)
        world = transform @ camera_point
        return {
            "camera": camera,
            "resolution": resolution,
            "pixel": [row, col],
            "depth_m": z,
            "world_xyz": world[:3].round(6).tolist(),
            "step": self._step_for_input(planner_input),
            "image_size": list(depth.shape),
            "source_artifact": view_name,
        }

    def _project_region(
        self,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        camera, resolution, view_name = self._resolve_perception_view(arguments, planner_input)
        depth = planner_input.depth_views.get(view_name)
        transform = planner_input.camera_to_world_views.get(view_name)
        if view_name == "base":
            depth = planner_input.depth_m if depth is None else depth
            transform = planner_input.camera_to_world if transform is None else transform
        if view_name not in planner_input.rgb_views:
            return {"error": f"current observation has no {camera} {resolution} RGB view"}
        if depth is None or transform is None:
            return {"error": f"current client did not provide calibrated RGB-D for {camera} {resolution}"}
        depth_array = np.asarray(depth, dtype=np.float64)
        if depth_array.ndim == 3:
            depth_array = depth_array[..., 0]
        transform_array = np.asarray(transform, dtype=np.float64)
        if depth_array.ndim != 2 or transform_array.shape != (4, 4):
            return {"error": "invalid calibrated RGB-D shape"}

        try:
            row_range = arguments.get("row_range")
            col_range = arguments.get("col_range")
            if not isinstance(row_range, list) or len(row_range) != 2:
                raise ValueError("row_range must be [min, max]")
            if not isinstance(col_range, list) or len(col_range) != 2:
                raise ValueError("col_range must be [min, max]")
            row_start, row_end = sorted(int(value) for value in row_range)
            col_start, col_end = sorted(int(value) for value in col_range)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}
        height, width = depth_array.shape
        row_start, row_end = max(0, row_start), min(height, row_end)
        col_start, col_end = max(0, col_start), min(width, col_end)
        if row_end <= row_start or col_end <= col_start:
            return {
                "error": (
                    f"empty region after clamping to image {height}x{width}: "
                    f"rows [{row_start}, {row_end}], cols [{col_start}, {col_end}]"
                )
            }

        rows, cols = np.mgrid[row_start:row_end, col_start:col_end]
        z = depth_array[row_start:row_end, col_start:col_end]
        valid = np.isfinite(z) & (z > 0)
        rows = rows[valid]
        cols = cols[valid]
        z = z[valid]
        if z.size == 0:
            return {"error": "region has no valid positive depth pixels"}
        camera_points = np.stack((cols * z, rows * z, z, np.ones_like(z)), axis=0)
        world_points = (transform_array @ camera_points)[:3].T
        valid_world = np.isfinite(world_points).all(axis=1)
        world_points = world_points[valid_world]
        valid_before_z = int(world_points.shape[0])
        try:
            z_min = None if arguments.get("z_min") is None else float(arguments["z_min"])
            z_max = None if arguments.get("z_max") is None else float(arguments["z_max"])
        except (TypeError, ValueError):
            return {"error": "z_min and z_max must be finite numbers or null"}
        if any(value is not None and not np.isfinite(value) for value in (z_min, z_max)):
            return {"error": "z_min and z_max must be finite numbers or null"}
        if z_min is not None and z_max is not None and z_min > z_max:
            return {"error": "z_min cannot exceed z_max"}
        if z_min is not None:
            world_points = world_points[world_points[:, 2] >= z_min]
        if z_max is not None:
            world_points = world_points[world_points[:, 2] <= z_max]
        if world_points.shape[0] < 8:
            return {
                "error": (
                    "too few valid region pixels after world-z filtering "
                    f"({world_points.shape[0]}); widen the rectangle or z band"
                ),
                "n_valid_before_z_filter": valid_before_z,
            }
        minimum = world_points.min(axis=0)
        maximum = world_points.max(axis=0)
        median = np.median(world_points, axis=0)
        center = np.asarray(
            [
                (minimum[0] + maximum[0]) / 2.0,
                (minimum[1] + maximum[1]) / 2.0,
                median[2],
            ]
        )
        return {
            "camera": camera,
            "resolution": resolution,
            "mode": "region",
            "row_range": [row_start, row_end],
            "col_range": [col_start, col_end],
            "z_band": [z_min, z_max],
            "center_xyz": center.round(6).tolist(),
            "median_xyz": median.round(6).tolist(),
            "world_min_xyz": minimum.round(6).tolist(),
            "world_max_xyz": maximum.round(6).tolist(),
            "n_valid": int(world_points.shape[0]),
            "step": self._step_for_input(planner_input),
            "image_size": [height, width],
            "source_artifact": view_name,
        }

    @staticmethod
    def _observation_image_views(planner_input: ManipulationHighPolicyInput) -> list[str]:
        """Prefer supplied high-resolution images without duplicating their low pixel frames."""
        views = planner_input.rgb_views
        preferred = [name for name in ("agentview_high", "wrist_high") if name in views]
        replaced = {low for high, low in (("agentview_high", "base"), ("wrist_high", "left_wrist"))
                    if high in views}
        return preferred + [name for name in views if name not in preferred and name not in replaced]

    @classmethod
    def _resolve_perception_view(
        cls,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> tuple[str, str, str]:
        # Tool inputs name one supplied pixel frame. Resolution roles are private
        # to the existing single-effector grounding controller, never aliases.
        if "resolution" in arguments:
            raise ValueError("Select a named camera pixel frame; resolution is not a separate argument")
        names = cls._observation_image_views(planner_input)
        view_name = str(arguments.get("camera") or (names[0] if names else ""))
        if view_name not in planner_input.rgb_views:
            return view_name, "native", "__missing__"
        role, resolution = {
            "agentview_high": ("agentview", "high"),
            "base": ("agentview", "low"),
            "wrist_high": ("wrist", "high"),
            "left_wrist": ("wrist", "low"),
        }.get(view_name, (view_name, "native"))
        return role, resolution, view_name
