from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from enactive.runtime.inference.navigation.high_policy.config import CodexClientConfig, MRRConfig
from enactive.runtime.inference.navigation.high_policy.contract import HighPolicy, HighPolicyInput, HighPolicyOutput
from enactive.runtime.inference.navigation.high_policy.mrr.astar import astar_path
from enactive.runtime.inference.navigation.high_policy.mrr.align import align_lingbot_points_to_enactive_local
from enactive.runtime.inference.navigation.high_policy.mrr.grid import (
    build_grid_from_depth,
    build_grid_from_points,
    extract_frontier_candidates,
    fallback_candidates,
)
from enactive.runtime.inference.navigation.high_policy.mrr.lingbot_map import LingBotMapBackend
from enactive.runtime.inference.navigation.high_policy.mrr.mlm import build_mllm_provider
from enactive.runtime.inference.navigation.high_policy.mrr.point_render import (
    RenderedPath,
    estimate_camera_height,
    estimate_global_up_from_extrinsic,
    flatten_colored_points,
    image_nonbackground_ratio,
    interpolate_path,
    prune_similar_rendered_images,
    render_virtual_camera_sequence,
    save_rendered_paths,
)
from enactive.runtime.inference.navigation.high_policy.mrr.render import (
    render_candidate_path_images,
    render_topdown_candidates,
)


class MRRHighPolicy(HighPolicy):
    """System 2 Mapping-Rendering-Reasoning high policy."""

    name = "mrr"

    def __init__(self, config: MRRConfig, *, codex_client_config: CodexClientConfig):
        if config.require_lingbot and (not config.lingbot.enabled or not config.lingbot.model_path.strip()):
            raise ValueError("mrr.require_lingbot requires mrr.lingbot.enabled and mrr.lingbot.model_path")
        self.map_backend = LingBotMapBackend(config.lingbot)
        self.mllm = build_mllm_provider(config, client_config=codex_client_config)
        self.call_count = 0
        self._last_episode_key: tuple[str, str] | None = None
        self._last_selected_candidate_id: str | None = None
        self._last_selected_candidate_xy: tuple[float, float] | None = None
        self._selected_candidate_start_error_m: float | None = None
        self._blocked_candidate_ids: set[str] = set()
        self._blocked_candidate_xy: list[tuple[float, float]] = []
        self._blacklist_enabled = config.blacklist_enabled
        self._blacklist_delta_m = config.blacklist_gt_delta_m
        self._blacklist_radius_m = config.blacklist_radius_m
        self.lingbot_to_enactive_mode = config.lingbot_to_enactive_mode
        self.strict_lingbot = config.require_lingbot
        self.path_interp_spacing_m = config.render_spacing_m
        self.max_render_poses_per_path = config.render_max_poses
        self.max_render_points = config.render_max_points
        self.min_render_valid_ratio = config.render_min_valid_ratio
        self.min_render_confidence = config.render_min_confidence
        self.render_point_radius_px = config.render_point_radius_px
        self.render_prune_similarity_threshold = config.render_prune_similarity_threshold
        self.render_prune_backend = config.render_prune_backend
        self.render_prune_model = config.render_prune_model
        self.render_prune_device = config.render_prune_device
        self.path_evidence_mode = config.path_evidence_mode
        self.real_rgb_evidence_frames = config.real_rgb_evidence_frames
        self.render_up_mode = config.render_up_mode
        self.max_candidates = config.max_candidates
        self.allow_directional_fallback = config.allow_directional_fallback
        self.align_lingbot_to_enactive = config.align_lingbot_to_enactive
        self.align_min_motion_m = config.align_min_motion_m
        self.align_max_rmse_m = config.align_max_rmse_m
        self.scale_lingbot_to_depth = config.scale_lingbot_to_depth
        self.scale_depth_percentile = config.scale_depth_percentile
        self.scale_min = config.scale_min
        self.scale_max = config.scale_max
        self.lingbot_ground_axes = config.lingbot_ground_axes
        self.lingbot_height_axis = config.lingbot_height_axis
        self.force_candidate = config.force_candidate

    def reset(self) -> None:
        self.call_count = 0
        self._last_episode_key = None
        self._last_selected_candidate_id = None
        self._last_selected_candidate_xy = None
        self._selected_candidate_start_error_m = None
        self._blocked_candidate_ids.clear()
        self._blocked_candidate_xy.clear()
        self.map_backend.reset()

    def plan(self, planner_input: HighPolicyInput) -> HighPolicyOutput:
        self.call_count += 1
        episode_key = (str(planner_input.scene_id), str(planner_input.episode_id))
        if self._last_episode_key != episode_key:
            self._last_episode_key = episode_key
            self._last_selected_candidate_id = None
            self._last_selected_candidate_xy = None
            self._selected_candidate_start_error_m = None
            self._blocked_candidate_ids.clear()
            self._blocked_candidate_xy.clear()
        current_gt_error_m = _maybe_float(planner_input.rollout_metrics.get("gt_path_error_m"))
        if (
            self._blacklist_enabled
            and
            self._last_selected_candidate_id
            and current_gt_error_m is not None
            and self._selected_candidate_start_error_m is not None
            and current_gt_error_m - self._selected_candidate_start_error_m >= self._blacklist_delta_m
        ):
            self._blocked_candidate_ids.add(self._last_selected_candidate_id)
            if self._last_selected_candidate_xy is not None:
                self._blocked_candidate_xy.append(self._last_selected_candidate_xy)
            self._last_selected_candidate_id = None
            self._last_selected_candidate_xy = None
            self._selected_candidate_start_error_m = None
        state = np.asarray(planner_input.state_xyzyaw, dtype=np.float32).reshape(-1)
        agent_xy = (float(state[0]), float(state[1]))
        planner_agent_xy = agent_xy
        yaw_deg = float(state[3]) if state.size >= 4 else 0.0
        debug_dir = None
        raw_debug_dir = planner_input.rollout_metrics.get("debug_dir")
        if raw_debug_dir:
            debug_dir = Path(raw_debug_dir) / "high_policy" / f"step_{planner_input.step_id or 0:05d}"
            debug_dir.mkdir(parents=True, exist_ok=True)

        map_output = self.map_backend.reconstruct(planner_input.recent_rgbs, debug_dir=debug_dir)
        world_points = map_output.world_points
        confidence = map_output.confidence
        rgb_frames = map_output.rgb_frames
        if world_points is not None:
            world_points = np.asarray(world_points)
        if confidence is not None:
            confidence = np.asarray(confidence)
            confidence = confidence.reshape(-1)
        lingbot_scale_debug = {"enabled": False, "scale": 1.0}
        lingbot_align_debug = {"enabled": bool(self.align_lingbot_to_enactive), "applied": False}
        render_ground_axes = self.lingbot_ground_axes
        render_height_axis = self.lingbot_height_axis
        render_camera_height_m = None
        render_global_up = None

        if world_points is not None:
            if self.align_lingbot_to_enactive:
                aligned = align_lingbot_points_to_enactive_local(
                    world_points=world_points,
                    camera_extrinsic_w2c=map_output.camera_extrinsic_w2c,
                    recent_states_xyzyaw=planner_input.recent_states_xyzyaw,
                    ground_axes=self.lingbot_ground_axes,
                    height_axis=self.lingbot_height_axis,
                    current_yaw_deg=yaw_deg,
                    min_motion_m=self.align_min_motion_m,
                    max_rmse_m=self.align_max_rmse_m,
                )
                lingbot_align_debug = aligned.debug()
                if aligned.applied and aligned.world_points is not None:
                    world_points = aligned.world_points
                    render_ground_axes = (0, 2)
                    render_height_axis = 1
                    render_camera_height_m = 0.0
                    render_global_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
            if (
                not bool(lingbot_align_debug.get("applied", False))
                and self.scale_lingbot_to_depth
                and planner_input.depth is not None
            ):
                world_points, lingbot_scale_debug = _scale_lingbot_points_to_depth(
                    world_points=world_points,
                    habitat_depth=planner_input.depth,
                    forward_axis=int(self.lingbot_ground_axes[1]),
                    depth_percentile=self.scale_depth_percentile,
                    min_scale=self.scale_min,
                    max_scale=self.scale_max,
                    max_depth_m=float(planner_input.rollout_metrics.get("max_depth_m", 8.0)),
                )
            planner_agent_xy = (0.0, 0.0)
            local = build_grid_from_points(
                agent_xy=planner_agent_xy,
                world_points=world_points,
                confidence=confidence,
                min_confidence=self.min_render_confidence,
                ground_axes=render_ground_axes,
                height_axis=render_height_axis,
            )
            candidate_source = "lingbot_points_aligned_enactive" if bool(lingbot_align_debug.get("applied", False)) else "lingbot_points"
        elif self.strict_lingbot:
            raise RuntimeError(f"LingBot-Map did not produce world_points: {map_output.debug}")
        elif planner_input.depth is not None:
            local = build_grid_from_depth(
                agent_xy=agent_xy,
                depth=planner_input.depth,
                yaw_deg=yaw_deg,
                hfov_deg=float(planner_input.rollout_metrics.get("hfov_deg", 79.0)),
                min_depth_m=float(planner_input.rollout_metrics.get("min_depth_m", 0.2)),
                max_depth_m=float(planner_input.rollout_metrics.get("max_depth_m", 8.0)),
            )
            rgb_frames = np.asarray(planner_input.rgb)
            candidate_source = "habitat_depth"
        else:
            raise RuntimeError(f"LingBot-Map did not produce world_points and Habitat depth is unavailable: {map_output.debug}")
        candidates = extract_frontier_candidates(local, agent_xy=planner_agent_xy, max_candidates=self.max_candidates)
        fallback_only = False
        if not candidates:
            paths = {}
            artifact_debug = self._save_planner_artifacts(
                debug_dir=debug_dir,
                local=local,
                agent_xy=planner_agent_xy,
                yaw_deg=yaw_deg,
                candidate_source=candidate_source,
                candidates=[],
                paths=paths,
                fallback_only=False,
            )
            if not self.allow_directional_fallback:
                return HighPolicyOutput(
                    enabled=False,
                    debug={
                        "reason": "no_frontier_candidates",
                        "planner": self.name,
                        "call_count": self.call_count,
                        "candidate_source": candidate_source,
                        "lingbot": map_output.debug or {},
                        "lingbot_align": lingbot_align_debug,
                        "lingbot_scale": lingbot_scale_debug,
                        "artifacts": artifact_debug,
                        "debug_dir": str(debug_dir) if debug_dir else "",
                    },
                )
            fallback_yaw = 0.0 if candidate_source.startswith("lingbot_points") else yaw_deg
            candidates = fallback_candidates(agent_xy=planner_agent_xy, yaw_deg=fallback_yaw)
            candidate_source = f"{candidate_source}_fallback_directional"
            fallback_only = True
        original_candidates = list(candidates)
        blacklist_removed_ids: list[str] = []
        blacklist_filter_relaxed = False
        if self._blocked_candidate_ids or self._blocked_candidate_xy:
            id_filtered = [c for c in candidates if c.candidate_id not in self._blocked_candidate_ids]
            blacklist_removed_ids = [
                c.candidate_id
                for c in candidates
                if c.candidate_id in self._blocked_candidate_ids
                or _is_near_blocked_candidate(c.xy, self._blocked_candidate_xy, self._blacklist_radius_m)
            ]
            xy_filtered = [
                c
                for c in id_filtered
                if not _is_near_blocked_candidate(c.xy, self._blocked_candidate_xy, self._blacklist_radius_m)
            ]
            if xy_filtered:
                candidates = xy_filtered
            elif id_filtered:
                candidates = id_filtered
                blacklist_filter_relaxed = True
            else:
                blacklist_filter_relaxed = True

        paths = {
            candidate.candidate_id: astar_path(local, planner_agent_xy, candidate.xy)
            for candidate in candidates
        }
        artifact_debug = self._save_planner_artifacts(
            debug_dir=debug_dir,
            local=local,
            agent_xy=planner_agent_xy,
            yaw_deg=yaw_deg,
            candidate_source=candidate_source,
            candidates=candidates,
            paths=paths,
            fallback_only=fallback_only,
        )
        topdown = render_topdown_candidates(
            local=local,
            agent_xy=planner_agent_xy,
            candidates=candidates,
            paths=paths,
            output_path=(debug_dir / "topdown_candidates.png") if debug_dir else None,
        )
        rendered_paths, path_images = self._render_frontier_paths(
            debug_dir=debug_dir,
            local=local,
            agent_xy=planner_agent_xy,
            candidates=candidates,
            paths=paths,
            world_points=world_points,
            rgb_frames=rgb_frames,
            confidence=map_output.confidence,
            camera_extrinsic_w2c=map_output.camera_extrinsic_w2c,
            hfov_deg=float(planner_input.rollout_metrics.get("hfov_deg", 79.0)),
            max_depth_m=float(planner_input.rollout_metrics.get("max_depth_m", 8.0)),
            ground_axes=render_ground_axes,
            height_axis=render_height_axis,
            camera_height_m_override=render_camera_height_m,
            global_up_override=render_global_up,
        )
        renderable_candidate_ids = {
            r.candidate_id
            for r in rendered_paths
            if _has_virtual_rgb_render(r)
        }
        dropped_unrenderable_candidate_ids = [
            c.candidate_id
            for c in candidates
            if c.candidate_id not in renderable_candidate_ids
        ]
        if dropped_unrenderable_candidate_ids:
            _save_renderable_filter_artifact(
                debug_dir=debug_dir,
                rendered_paths=rendered_paths,
                kept_candidate_ids=sorted(renderable_candidate_ids),
                dropped_candidate_ids=dropped_unrenderable_candidate_ids,
            )
            candidates = [
                c
                for c in candidates
                if c.candidate_id in renderable_candidate_ids
            ]
            paths = {
                candidate_id: path
                for candidate_id, path in paths.items()
                if candidate_id in renderable_candidate_ids
            }
            rendered_paths = [
                r
                for r in rendered_paths
                if r.candidate_id in renderable_candidate_ids
            ]
            path_images = [
                image
                for rendered_path in rendered_paths
                for image in rendered_path.images
            ]
            artifact_debug = self._save_planner_artifacts(
                debug_dir=debug_dir,
                local=local,
                agent_xy=planner_agent_xy,
                yaw_deg=yaw_deg,
                candidate_source=candidate_source,
                candidates=candidates,
                paths=paths,
                fallback_only=fallback_only,
            )
            topdown = render_topdown_candidates(
                local=local,
                agent_xy=planner_agent_xy,
                candidates=candidates,
                paths=paths,
                output_path=(debug_dir / "topdown_candidates.png") if debug_dir else None,
            )
        if not candidates:
            return HighPolicyOutput(
                enabled=False,
                debug={
                    "reason": "no_renderable_frontier_candidates",
                    "planner": self.name,
                    "call_count": self.call_count,
                    "candidate_source": candidate_source,
                    "dropped_unrenderable_candidate_ids": dropped_unrenderable_candidate_ids,
                    "lingbot": map_output.debug or {},
                    "lingbot_align": lingbot_align_debug,
                    "lingbot_scale": lingbot_scale_debug,
                    "artifacts": artifact_debug,
                    "debug_dir": str(debug_dir) if debug_dir else "",
                },
            )
        forced_candidate_id = self.force_candidate
        if forced_candidate_id:
            forced = next((c for c in candidates if c.candidate_id == forced_candidate_id), None)
            if forced is None:
                raise RuntimeError(
                    f"mrr.force_candidate={forced_candidate_id!r} "
                    f"not in {[c.candidate_id for c in candidates]}"
                )
            from enactive.runtime.inference.navigation.high_policy.mrr.mlm import PlannerChoice

            choice = PlannerChoice(
                forced.candidate_id,
                _forced_route_hint(forced),
                1.0,
                reason="Forced by mrr.force_candidate for diagnostic execution.",
                raw={"forced_candidate": forced.candidate_id},
            )
        else:
            choice = self.mllm.choose(
                instruction=planner_input.instruction,
                candidates=candidates,
                topdown_image=topdown,
                current_image=Image.fromarray(np.asarray(planner_input.rgb, dtype=np.uint8)).convert("RGB"),
                path_images=path_images,
                rendered_paths=rendered_paths,
                debug_dir=debug_dir,
            )
        if debug_dir is not None:
            (debug_dir / "planner_choice.json").write_text(
                json.dumps(
                    {
                        "provider": self.mllm.name,
                        "selected_candidate": choice.selected_candidate_id,
                        "route_hint": choice.route_hint,
                        "confidence": float(choice.confidence),
                        "reason": choice.reason,
                        "raw": choice.raw,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        selected = next((c for c in candidates if c.candidate_id == choice.selected_candidate_id), candidates[0])
        if self._last_selected_candidate_id != selected.candidate_id:
            self._selected_candidate_start_error_m = current_gt_error_m
        self._last_selected_candidate_id = selected.candidate_id
        self._last_selected_candidate_xy = (float(selected.xy[0]), float(selected.xy[1]))
        selected_path_xy = paths.get(selected.candidate_id) or [planner_agent_xy, selected.xy]
        selected_path_xyyaw_grid = _path_xy_to_xyyaw(selected_path_xy)
        action_probe = _candidate_action_probe(
            candidates=candidates,
            paths=paths,
            origin_xy=planner_agent_xy,
        )
        world_dx = float(selected.xy[0] - planner_agent_xy[0])
        world_dy = float(selected.xy[1] - planner_agent_xy[1])
        if candidate_source.startswith("lingbot_points"):
            converted_path = _lingbot_path_to_enactive_local(
                selected_path_xy,
                planner_agent_xy,
                mode=self.lingbot_to_enactive_mode,
            )
            dx = float(converted_path[-1][0])
            dy = float(converted_path[-1][1])
            selected_path_xyyaw = _path_xy_to_xyyaw(converted_path, initial_yaw_deg=yaw_deg)
        else:
            yaw_rad = np.deg2rad(yaw_deg)
            dx = float(world_dx * np.cos(yaw_rad) + world_dy * np.sin(yaw_rad))
            dy = float(-world_dx * np.sin(yaw_rad) + world_dy * np.cos(yaw_rad))
            selected_path_xyyaw = _path_xy_to_xyyaw(selected_path_xy, initial_yaw_deg=yaw_deg)
        dyaw = float(np.rad2deg(np.arctan2(dy, dx)))
        dyaw = (dyaw + 180.0) % 360.0 - 180.0
        selected_grid_bearing_deg = float(np.rad2deg(np.arctan2(world_dy, world_dx)))
        return HighPolicyOutput(
            enabled=True,
            selected_candidate_id=selected.candidate_id,
            local_waypoint_xyyaw=(dx, dy, dyaw),
            route_hint=choice.route_hint,
            confidence=min(choice.confidence, 0.35) if fallback_only else choice.confidence,
            debug={
                "planner": self.name,
                "call_count": self.call_count,
                "candidate_source": candidate_source,
                "lingbot_to_enactive_mode": self.lingbot_to_enactive_mode,
                "fallback_only": fallback_only,
                "blacklist_gt_enabled": bool(self._blacklist_enabled),
                "blocked_candidate_ids": sorted(self._blocked_candidate_ids),
                "blocked_candidate_xy": [[float(x), float(y)] for x, y in self._blocked_candidate_xy],
                "original_candidate_ids": [c.candidate_id for c in original_candidates],
                "blacklist_removed_candidate_ids": blacklist_removed_ids,
                "blacklist_filter_relaxed": bool(blacklist_filter_relaxed),
                "dropped_unrenderable_candidate_ids": dropped_unrenderable_candidate_ids,
                "gt_path_error_m_at_plan": current_gt_error_m,
                "selected_candidate_start_error_m": self._selected_candidate_start_error_m,
                "mllm_provider": self.mllm.name,
                "render_min_valid_ratio": float(self.min_render_valid_ratio),
                "choice_reason": choice.reason,
                "candidates": [
                    {
                        "id": c.candidate_id,
                        "xy": [float(c.xy[0]), float(c.xy[1])],
                        "score": float(c.score),
                        "reason": c.reason,
                    }
                    for c in candidates
                ],
                "paths": {k: len(v) for k, v in paths.items()},
                "action_probe": action_probe,
                "selected_path_xyyaw_grid": selected_path_xyyaw_grid,
                "selected_path_xyyaw": selected_path_xyyaw,
                "selected_grid_bearing_deg": selected_grid_bearing_deg,
                "selected_local_waypoint_bearing_deg": dyaw,
                "rendered_paths": [
                    {
                        "candidate_id": r.candidate_id,
                        "num_poses": len(r.poses),
                        "poses": [[float(x), float(y), float(yaw)] for x, y, yaw in r.poses],
                        "image_paths": r.image_paths,
                    }
                    for r in rendered_paths
                ],
                "lingbot": map_output.debug or {},
                "lingbot_align": lingbot_align_debug,
                "lingbot_scale": lingbot_scale_debug,
                "artifacts": artifact_debug,
                "debug_dir": str(debug_dir) if debug_dir else "",
            },
        )

    def _render_frontier_paths(
        self,
        *,
        debug_dir: Path | None,
        local,
        agent_xy: tuple[float, float],
        candidates,
        paths,
        world_points: np.ndarray | None,
        rgb_frames: np.ndarray | None,
        confidence: np.ndarray | None,
        camera_extrinsic_w2c: np.ndarray | None,
        hfov_deg: float,
        max_depth_m: float,
        ground_axes: tuple[int, int],
        height_axis: int,
        camera_height_m_override: float | None = None,
        global_up_override: np.ndarray | None = None,
    ) -> tuple[list[RenderedPath], list]:
        observed_rgb = self.path_evidence_mode in {"real_rgb", "rgb", "observed_rgb", "observed"}
        if rgb_frames is None or (world_points is None and (self.strict_lingbot or not observed_rgb)):
            if self.strict_lingbot:
                raise RuntimeError("Cannot render frontier paths without LingBot world_points and rgb_frames")
            return [], []
        camera_height_m = camera_height_m_override
        if world_points is not None:
            points_xyz, colors_rgb = flatten_colored_points(
                world_points=world_points,
                rgbs=rgb_frames,
                confidence=confidence,
                min_confidence=self.min_render_confidence,
                max_points=self.max_render_points,
            )
            if camera_height_m is None:
                camera_height_m = estimate_camera_height(points_xyz=points_xyz, height_axis=height_axis)
        camera_origin_xy = (float(agent_xy[0]), float(agent_xy[1]))
        lingbot_camera_center = _latest_camera_center(camera_extrinsic_w2c)
        if camera_height_m_override is None and lingbot_camera_center is not None:
            camera_height_m = float(lingbot_camera_center[int(height_axis)])
            camera_origin_xy = (
                float(lingbot_camera_center[int(ground_axes[0])]),
                float(lingbot_camera_center[int(ground_axes[1])]),
            )
        global_up_source = "override"
        if global_up_override is not None:
            global_up = global_up_override
        elif self.render_up_mode in {"extrinsic", "lingbot", "pose"}:
            global_up = estimate_global_up_from_extrinsic(camera_extrinsic_w2c)
            global_up_source = "extrinsic"
        else:
            global_up = np.zeros(3, dtype=np.float32)
            global_up[int(height_axis)] = 1.0
            global_up_source = "height_axis"
        path_map_images = render_candidate_path_images(
            local=local,
            agent_xy=agent_xy,
            candidates=candidates,
            paths=paths,
            output_dir=(debug_dir / "candidate_path_maps") if debug_dir is not None else None,
        )
        rendered: list[RenderedPath] = []
        flat_images = []
        for idx, candidate in enumerate(candidates):
            poses = interpolate_path(
                paths.get(candidate.candidate_id) or [],
                spacing_m=self.path_interp_spacing_m,
                max_poses=self.max_render_poses_per_path,
            )
            if observed_rgb:
                perspective_images = _sample_real_rgb_evidence(
                    rgb_frames=rgb_frames,
                    candidate_index=idx,
                    num_candidates=len(candidates),
                    max_images=max(1, self.real_rgb_evidence_frames),
                )
            else:
                render_poses = _offset_path_poses(
                    poses,
                    from_origin=agent_xy,
                    to_origin=camera_origin_xy,
                )
                perspective_images = render_virtual_camera_sequence(
                    points_xyz=points_xyz,
                    colors_rgb=colors_rgb,
                    poses_xyyaw=render_poses,
                    hfov_deg=hfov_deg,
                    max_depth_m=max_depth_m,
                    camera_height_m=camera_height_m,
                    point_radius_px=self.render_point_radius_px,
                    ground_axes=ground_axes,
                    height_axis=height_axis,
                    global_up=global_up,
                )
            valid_perspective_images = []
            valid_poses = []
            valid_ratios = [1.0]
            raw_valid_ratios = []
            for pose, image in zip(poses, perspective_images, strict=False):
                ratio = 1.0 if observed_rgb else image_nonbackground_ratio(image)
                raw_valid_ratios.append(float(ratio))
                if self.min_render_valid_ratio <= 0.0 or ratio >= self.min_render_valid_ratio:
                    valid_perspective_images.append(image)
                    valid_poses.append(pose)
                    valid_ratios.append(float(ratio))
            if observed_rgb:
                pruned_perspective_images = valid_perspective_images
                pruned_poses = valid_poses
                similarity_pruning = {
                    "enabled": False,
                    "reason": "disabled_for_real_rgb_evidence",
                    "input_count": len(valid_perspective_images),
                    "kept_indices": list(range(len(valid_perspective_images))),
                    "dropped_indices": [],
                }
            else:
                (
                    pruned_perspective_images,
                    pruned_poses,
                    similarity_pruning,
                ) = prune_similar_rendered_images(
                    images=valid_perspective_images,
                    poses=valid_poses,
                    threshold=self.render_prune_similarity_threshold,
                    backend=self.render_prune_backend,
                    model_path=self.render_prune_model,
                    device=self.render_prune_device,
                )
            pruned_valid_ratios = [1.0] + [
                float(valid_ratios[1 + idx])
                for idx in (similarity_pruning.get("kept_indices") or [])
                if 1 + int(idx) < len(valid_ratios)
            ]
            images = [path_map_images[idx]] + valid_perspective_images
            if similarity_pruning.get("enabled", False):
                images = [path_map_images[idx]] + pruned_perspective_images
            rendered_path = RenderedPath(
                candidate_id=candidate.candidate_id,
                images=images,
                poses=pruned_poses if similarity_pruning.get("enabled", False) else valid_poses,
                image_paths=[],
                valid_ratios=pruned_valid_ratios if similarity_pruning.get("enabled", False) else valid_ratios,
                raw_valid_ratios=raw_valid_ratios,
                similarity_pruning=similarity_pruning,
            )
            rendered.append(rendered_path)
            flat_images.extend(images)
        if debug_dir is not None:
            save_rendered_paths(rendered=rendered, output_dir=debug_dir / "rendered_paths")
            render_meta = {
                "camera_height_m": float(camera_height_m) if camera_height_m is not None else None,
                "camera_origin_xy": [float(camera_origin_xy[0]), float(camera_origin_xy[1])],
                "lingbot_camera_center": (
                    lingbot_camera_center.astype(float).tolist()
                    if lingbot_camera_center is not None
                    else None
                ),
                "global_up": global_up.astype(float).tolist() if global_up is not None else None,
                "global_up_source": global_up_source,
                "render_up_mode": self.render_up_mode,
                "ground_axes": [int(ground_axes[0]), int(ground_axes[1])],
                "height_axis": int(height_axis),
                "point_radius_px": int(self.render_point_radius_px),
                "max_render_points": int(self.max_render_points),
                "min_render_valid_ratio": float(self.min_render_valid_ratio),
                "render_prune_similarity_threshold": float(self.render_prune_similarity_threshold),
                "render_prune_backend": self.render_prune_backend,
                "render_prune_model": self.render_prune_model,
                "render_prune_device": self.render_prune_device,
                "path_evidence_mode": self.path_evidence_mode,
                "real_rgb_evidence_frames": int(self.real_rgb_evidence_frames),
                "backend": "real_rgb" if observed_rgb else "cpu_project",
                "per_path_raw_valid_ratios": {
                    r.candidate_id: getattr(r, "raw_valid_ratios", [])
                    for r in rendered
                },
                "per_path_similarity_pruning": {
                    r.candidate_id: (getattr(r, "similarity_pruning", None) or {})
                    for r in rendered
                },
                "all_virtual_renders_filtered": {
                    r.candidate_id: len(r.images) <= 1 for r in rendered if not observed_rgb
                },
            }
            (debug_dir / "rendered_paths" / "render_meta.json").write_text(
                json.dumps(render_meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return rendered, flat_images

    def _save_planner_artifacts(
        self,
        *,
        debug_dir: Path | None,
        local,
        agent_xy: tuple[float, float],
        yaw_deg: float,
        candidate_source: str,
        candidates,
        paths,
        fallback_only: bool,
    ) -> dict:
        if debug_dir is None:
            return {}
        np.savez_compressed(
            debug_dir / "local_grid.npz",
            grid=local.grid,
            origin_xy=np.asarray(local.origin_xy, dtype=np.float32),
            resolution_m=np.asarray([local.resolution_m], dtype=np.float32),
            agent_xy=np.asarray(agent_xy, dtype=np.float32),
            yaw_deg=np.asarray([yaw_deg], dtype=np.float32),
        )
        meta = {
            "agent_xy": [float(agent_xy[0]), float(agent_xy[1])],
            "yaw_deg": float(yaw_deg),
            "candidate_source": candidate_source,
            "fallback_only": bool(fallback_only),
            "grid_shape": list(local.grid.shape),
            "grid_origin_xy": [float(local.origin_xy[0]), float(local.origin_xy[1])],
            "grid_resolution_m": float(local.resolution_m),
            "candidates": [
                {
                    "id": c.candidate_id,
                    "xy": [float(c.xy[0]), float(c.xy[1])],
                    "score": float(c.score),
                    "reason": c.reason,
                    "path": [
                        [float(x), float(y)]
                        for x, y in paths.get(c.candidate_id, [])
                    ],
                }
                for c in candidates
            ],
        }
        meta_path = debug_dir / "planner_artifacts.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "grid_npz": str(debug_dir / "local_grid.npz"),
            "planner_json": str(meta_path),
        }


def _forced_route_hint(candidate) -> str:
    x = float(candidate.xy[0])
    y = float(candidate.xy[1])
    bearing = float(np.rad2deg(np.arctan2(y, x)))
    bearing = (bearing + 180.0) % 360.0 - 180.0
    if bearing >= 157.5 or bearing < -157.5:
        direction = "turn left around and move toward the left-side opening"
    elif bearing < -112.5:
        direction = "turn back-left toward the nearby opening"
    elif bearing < -67.5:
        direction = "turn back toward the nearby opening"
    elif bearing < -22.5:
        direction = "turn back-right toward the nearby opening"
    elif bearing < 22.5:
        direction = "move right toward the nearby opening"
    elif bearing < 67.5:
        direction = "move front-right toward the nearby opening"
    elif bearing < 112.5:
        direction = "move forward toward the opening"
    else:
        direction = "move front-left toward the opening"
    return (
        f"Diagnostic forced frontier {candidate.candidate_id}: {direction}. "
        "Prioritize this local direction over the broader route description for the next few steps."
    )


def _has_virtual_rgb_render(rendered_path: RenderedPath) -> bool:
    return len(rendered_path.images) > 1 and len(rendered_path.poses) > 0


def _save_renderable_filter_artifact(
    *,
    debug_dir: Path | None,
    rendered_paths: list[RenderedPath],
    kept_candidate_ids: list[str],
    dropped_candidate_ids: list[str],
) -> None:
    if debug_dir is None:
        return
    payload = {
        "policy": "keep_only_frontier_candidates_with_at_least_one_3d_virtual_camera_rgb_render",
        "kept_candidate_ids": kept_candidate_ids,
        "dropped_candidate_ids": dropped_candidate_ids,
        "per_candidate": [
            {
                "candidate_id": rendered_path.candidate_id,
                "num_total_images": len(rendered_path.images),
                "num_virtual_rgb_images": max(0, len(rendered_path.images) - 1),
                "num_valid_poses": len(rendered_path.poses),
                "valid_ratios": [
                    float(x)
                    for x in (rendered_path.valid_ratios or [])
                ],
                "raw_valid_ratios": [
                    float(x)
                    for x in (getattr(rendered_path, "raw_valid_ratios", []) or [])
                ],
                "similarity_pruning": getattr(rendered_path, "similarity_pruning", None) or {},
            }
            for rendered_path in rendered_paths
        ],
    }
    (debug_dir / "renderable_frontier_filter.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _scale_lingbot_points_to_depth(
    *,
    world_points: np.ndarray,
    habitat_depth: np.ndarray,
    forward_axis: int,
    depth_percentile: float,
    min_scale: float,
    max_scale: float,
    max_depth_m: float,
) -> tuple[np.ndarray, dict]:
    pts = np.asarray(world_points, dtype=np.float32)
    flat = pts.reshape(-1, pts.shape[-1])
    forward = flat[:, int(forward_axis)]
    forward = forward[np.isfinite(forward) & (forward > 0.05)]

    dep = np.asarray(habitat_depth, dtype=np.float32)
    if dep.ndim == 3:
        dep = dep[..., 0]
    dep = dep[np.isfinite(dep) & (dep > 0.05)]
    if dep.size and float(np.nanmax(dep)) <= 1.05:
        dep = dep * float(max_depth_m)
    dep = dep[(dep > 0.05) & (dep <= float(max_depth_m))]

    if forward.size < 32 or dep.size < 32:
        return pts, {
            "enabled": True,
            "applied": False,
            "reason": "insufficient_depth_samples",
            "scale": 1.0,
            "lingbot_forward_samples": int(forward.size),
            "habitat_depth_samples": int(dep.size),
        }

    pct = float(np.clip(depth_percentile, 5.0, 95.0))
    lingbot_depth = float(np.nanpercentile(forward, pct))
    habitat_depth_m = float(np.nanpercentile(dep, pct))
    if not np.isfinite(lingbot_depth) or lingbot_depth <= 1e-3 or not np.isfinite(habitat_depth_m):
        return pts, {
            "enabled": True,
            "applied": False,
            "reason": "invalid_depth_percentile",
            "scale": 1.0,
            "lingbot_depth_percentile_m": lingbot_depth,
            "habitat_depth_percentile_m": habitat_depth_m,
        }

    raw_scale = habitat_depth_m / lingbot_depth
    scale = float(np.clip(raw_scale, float(min_scale), float(max_scale)))
    return (pts * scale).astype(np.float32), {
        "enabled": True,
        "applied": True,
        "scale": scale,
        "raw_scale": float(raw_scale),
        "percentile": pct,
        "lingbot_depth_percentile_m": lingbot_depth,
        "habitat_depth_percentile_m": habitat_depth_m,
        "min_scale": float(min_scale),
        "max_scale": float(max_scale),
    }


def _latest_camera_center(extrinsic_w2c: np.ndarray | None) -> np.ndarray | None:
    if extrinsic_w2c is None:
        return None
    arr = np.asarray(extrinsic_w2c, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-2:] != (3, 4) or arr.shape[0] == 0:
        return None
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :4] = arr[-1]
    try:
        c2w = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return None
    center = c2w[:3, 3].astype(np.float32)
    if not np.isfinite(center).all():
        return None
    return center


def _offset_path_poses(
    poses: list[tuple[float, float, float]],
    *,
    from_origin: tuple[float, float],
    to_origin: tuple[float, float],
) -> list[tuple[float, float, float]]:
    dx = float(to_origin[0] - from_origin[0])
    dy = float(to_origin[1] - from_origin[1])
    return [(float(x) + dx, float(y) + dy, float(yaw)) for x, y, yaw in poses]


def _sample_real_rgb_evidence(
    *,
    rgb_frames: np.ndarray,
    candidate_index: int,
    num_candidates: int,
    max_images: int,
) -> list[Image.Image]:
    frames = np.asarray(rgb_frames)
    if frames.ndim >= 5:
        frames = frames.reshape(-1, *frames.shape[-3:])
    if frames.ndim == 3:
        frames = frames[None, ...]
    if frames.ndim != 4 or frames.shape[-1] not in {3, 4}:
        return []
    count = int(frames.shape[0])
    if count <= 0:
        return []
    max_images = max(1, int(max_images))
    num_candidates = max(1, int(num_candidates))
    tail_start = max(0, count - max_images * num_candidates)
    window = frames[tail_start:]
    if window.shape[0] == 0:
        window = frames
    chunks = np.array_split(np.arange(window.shape[0]), num_candidates)
    indices = chunks[min(int(candidate_index), len(chunks) - 1)]
    if indices.size == 0:
        indices = np.linspace(0, window.shape[0] - 1, min(max_images, window.shape[0])).round().astype(np.int64)
    elif indices.size > max_images:
        pick = np.linspace(0, indices.size - 1, max_images).round().astype(np.int64)
        indices = indices[pick]
    elif indices.size < max_images:
        pad_value = int(indices[-1]) if indices.size else int(window.shape[0] - 1)
        indices = np.concatenate(
            [
                indices.astype(np.int64),
                np.full(max_images - int(indices.size), pad_value, dtype=np.int64),
            ]
        )
    images: list[Image.Image] = []
    for idx in indices:
        arr = np.asarray(window[int(idx)])
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(arr).convert("RGB"))
    return images


def _maybe_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _lingbot_path_to_enactive_local(
    path_xy,
    origin_xy: tuple[float, float],
    *,
    mode: str = "swap_xy",
) -> list[tuple[float, float]]:
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    normalized = mode.strip().lower()
    if normalized == "swap_xy_negate_y":
        return [(float(y) - oy, -(float(x) - ox)) for x, y in path_xy]
    if normalized == "identity":
        return [(float(x) - ox, float(y) - oy) for x, y in path_xy]
    if normalized == "identity_flip_y":
        return [(float(x) - ox, -(float(y) - oy)) for x, y in path_xy]
    if normalized != "swap_xy":
        raise ValueError(
            "mrr.lingbot_to_enactive_mode must be one of "
            "swap_xy, swap_xy_negate_y, identity, identity_flip_y"
        )
    return [(float(y) - oy, float(x) - ox) for x, y in path_xy]


def _is_near_blocked_candidate(xy, blocked_xy: list[tuple[float, float]], radius_m: float) -> bool:
    if not blocked_xy or radius_m <= 0.0:
        return False
    x, y = float(xy[0]), float(xy[1])
    radius2 = float(radius_m) * float(radius_m)
    return any((x - bx) * (x - bx) + (y - by) * (y - by) <= radius2 for bx, by in blocked_xy)


def _path_xy_to_xyyaw(path_xy, *, initial_yaw_deg: float | None = None) -> list[list[float]]:
    points = [(float(x), float(y)) for x, y in path_xy]
    if not points:
        return [[0.0, 0.0, 0.0, 0.0]]
    poses = []
    for idx, (x, y) in enumerate(points):
        if idx + 1 < len(points):
            nx, ny = points[idx + 1]
        elif idx > 0:
            nx, ny = points[idx]
            x0, y0 = points[idx - 1]
            poses.append([x, y, 0.0, float(np.rad2deg(np.arctan2(ny - y0, nx - x0)))])
            continue
        else:
            nx, ny = x + 1.0, y
        yaw = float(np.rad2deg(np.arctan2(ny - y, nx - x)))
        if idx == 0 and initial_yaw_deg is not None:
            yaw = float(initial_yaw_deg)
        poses.append([x, y, 0.0, yaw])
    return poses


def _candidate_action_probe(*, candidates, paths, origin_xy: tuple[float, float]) -> dict:
    probe = {}
    modes = ("swap_xy", "swap_xy_negate_y", "identity", "identity_flip_y")
    for candidate in candidates:
        path_xy = paths.get(candidate.candidate_id) or [origin_xy, candidate.xy]
        mode_probe = {}
        for mode in modes:
            converted = _lingbot_path_to_enactive_local(path_xy, origin_xy, mode=mode)
            xyyaw = _path_xy_to_xyyaw(converted, initial_yaw_deg=0.0)
            actions = _trajectory_to_actions_probe(xyyaw, max_actions=8)
            end = converted[-1] if converted else (0.0, 0.0)
            mode_probe[mode] = {
                "target_xy": [float(end[0]), float(end[1])],
                "target_bearing_deg": float(_normalize_deg(np.rad2deg(np.arctan2(end[1], end[0])))),
                "actions8": [int(a) for a in actions],
            }
        probe[candidate.candidate_id] = mode_probe
    return probe




def _trajectory_to_actions_probe(xyyaw, *, max_actions: int = 8) -> list[int]:
    traj = np.asarray(xyyaw, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[0] < 2 or traj.shape[1] < 2:
        return []
    pos = traj[0, :2].copy()
    yaw = np.deg2rad(float(traj[0, 3])) if traj.shape[1] >= 4 else 0.0
    path = traj[:, :2]
    actions: list[int] = []
    step_size = 0.25
    turn_angle = np.deg2rad(15.0)
    waypoint_idx = 1
    lookahead_distance = step_size
    waypoint_tolerance = 0.1875
    while len(actions) < int(max_actions) and waypoint_idx < len(path):
        while waypoint_idx < len(path) and np.linalg.norm(pos - path[waypoint_idx]) <= waypoint_tolerance:
            waypoint_idx += 1
        if waypoint_idx >= len(path):
            break
        target_idx = waypoint_idx
        covered = 0.0
        while target_idx < len(path) - 1 and covered < lookahead_distance:
            covered += float(np.linalg.norm(path[target_idx + 1] - path[target_idx]))
            target_idx += 1
        target = path[target_idx]
        to_target = target - pos
        if float(np.linalg.norm(to_target)) < 1e-8:
            waypoint_idx += 1
            continue
        target_yaw = float(np.arctan2(to_target[1], to_target[0]))
        yaw_err = np.deg2rad(_normalize_deg(np.rad2deg(target_yaw - yaw)))
        if yaw_err > turn_angle * 0.5:
            actions.append(3)
            yaw = np.deg2rad(_normalize_deg(np.rad2deg(yaw + turn_angle)))
        elif yaw_err < -turn_angle * 0.5:
            actions.append(2)
            yaw = np.deg2rad(_normalize_deg(np.rad2deg(yaw - turn_angle)))
        else:
            actions.append(1)
            pos = pos + step_size * np.asarray([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
    return actions


def _normalize_deg(angle: float) -> float:
    return float((float(angle) + 180.0) % 360.0 - 180.0)
