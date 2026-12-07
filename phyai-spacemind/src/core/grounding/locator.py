"""Generic multi-view VLM 2D->3D RGB-D visual target locator (L4a, zero simulator hacks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.contracts.observation import Observation
from src.contracts.pose import CameraFrame
from src.kinematics.camera_geometry import (
    box_aim,
    box_on_plane,
    box_to_px,
    decode_depth_metres,
    on_plane,
    plane_error_mm,
    points_in_box,
    recessed_cavity_center_on_plane,
    triangulate,
    usable,
)
from src.kinematics.plane_fit import measure_cluster_principal_axes
from src.vlm.endpoints import image_label_kwargs, thinking_call_kwargs

from .box_matching import clean_boxes, match_multiview_boxes


@dataclass(frozen=True)
class LocatedTarget:
    """Pure 3D measurement of a VLM-located target in the active coordinate frame."""

    target: str
    point_m: np.ndarray
    source: str
    error_mm: float
    boxes: Mapping[str, List[int]] = field(default_factory=dict)
    skew_mm: Optional[float] = None
    cluster_span_mm: Optional[Tuple[float, float, float]] = None


class VisualLocator:
    """Resolves a target description + multi-view cameras into a 3D LocatedTarget."""

    def __init__(
        self,
        vlm_client: Any,
        locate_prompt: Mapping[str, Any],
        *,
        max_skew_mm: float = 60.0,
        max_range_m: Optional[float] = None,
    ) -> None:
        self.client = vlm_client
        self.prompt_cfg = dict(locate_prompt)
        self.max_skew_mm = float(max_skew_mm)
        self.max_range_m = max_range_m

    def locate(
        self,
        target: str,
        obs: Observation,
        *,
        hint_boxes: Optional[Mapping[str, Sequence[int]]] = None,
        table_z_m: Optional[float] = None,
        context: str = "",
    ) -> Optional[LocatedTarget]:
        """Locate ``target`` via hint boxes or VLM 2D box detection + RGB-D / triangulation.

        When an unoccluded close-up ``wrist`` camera is available and plan-time ``hint_boxes``
        only supply a coarse overview camera (e.g. ``scene``), always query the VLM locator
        for a fresh close-up ``wrist`` box rather than blindly projecting the coarse overview hint.
        """
        boxes: Dict[str, List[int]] = {}
        used_hint_only = False
        if hint_boxes:
            boxes, _ = clean_boxes(hint_boxes, cameras=list(obs.raw_cameras.keys()))
            used_hint_only = bool(boxes)

        wrist_cam = obs.raw_cameras.get("wrist")
        has_usable_wrist = wrist_cam is not None and usable(wrist_cam)
        need_vlm_refresh = (not boxes) or (has_usable_wrist and "wrist" not in boxes)
        if need_vlm_refresh and self.client is not None and obs.images:
            fresh = self._ask_vlm_boxes(target, obs, context=context)
            if fresh:
                boxes = {**boxes, **fresh}
                used_hint_only = False
        if not boxes:
            return None

        located = self.fuse_boxes_to_3d(
            target, boxes, obs.raw_cameras, table_z_m=table_z_m
        )
        # Refresh weak plan-time hint projections (non-RGB-D plane fallback or oversized overview cluster)
        weak_hint = used_hint_only and (
            located is None
            or not located.source.startswith("rgbd:")
            or (
                located.source != "rgbd:wrist"
                and located.cluster_span_mm is not None
                and max(located.cluster_span_mm) > 160.0
            )
        )
        if weak_hint and self.client is not None and obs.images:
            fresh = self._ask_vlm_boxes(target, obs, context=context)
            if fresh:
                retried = self.fuse_boxes_to_3d(
                    target, fresh, obs.raw_cameras, table_z_m=table_z_m
                )
                if retried is not None:
                    return retried
        return located

    def _select_locate_views(self, obs: Observation) -> Tuple[List[str], List[Any]]:
        """Drop irrelevant inactive-arm cameras (e.g. capture_wrist during operating phase)."""
        pairs = list(zip(obs.camera_names, obs.images))
        if not pairs:
            return [], []
        names = [n for n, _ in pairs]
        if "wrist" in names and "scene" in names:
            filtered = [(n, im) for n, im in pairs if n in ("scene", "wrist")]
            if filtered:
                return [n for n, _ in filtered], [im for _, im in filtered]
        return [n for n, _ in pairs], [im for _, im in pairs]

    def _ask_vlm_boxes(
        self, target: str, obs: Observation, *, context: str = ""
    ) -> Dict[str, List[int]]:
        system = str(self.prompt_cfg.get("system") or "")
        tmpl = str(
            self.prompt_cfg.get("text") or "Locate: {target}\nCameras: {cameras}"
        )
        cam_names, cam_images = self._select_locate_views(obs)
        if not cam_images:
            return {}
        target_block = target
        ctx = str(context or "").strip()
        if ctx and ctx.lower() != str(target or "").strip().lower():
            target_block = f"{target}\nSUBGOAL CONTEXT: {ctx}"
        if obs.telemetry.frame_name:
            target_block = (
                f"{target_block}\nACTIVE WORKSURFACE FRAME: {obs.telemetry.frame_name}"
            )
        ordered_schema_cams = sorted(
            cam_names, key=lambda c: (0 if "wrist" in c else 1, c)
        )
        schema_entries = ", ".join(
            f'"{c}": [x0, y0, x1, y1]' for c in ordered_schema_cams
        )
        base_prompt = tmpl.format(target=target_block, cameras=", ".join(cam_names))
        if '"boxes":' in base_prompt:
            # Replace static schema keys with exact active camera names so capture_wrist is never mislabeled "wrist"
            head = base_prompt.rsplit("OUTPUT JSON SCHEMA", 1)[0].rstrip()
            base_prompt = f'{head}\n\nOUTPUT JSON SCHEMA\n{{"boxes": {{{schema_entries}}}, "notes": ""}}'
        call_kw = {
            **thinking_call_kwargs(self.client, "QWEN_LOCATE_THINKING"),
            **image_label_kwargs(self.client, cam_names),
        }
        feedback = ""
        for _ in range(2):
            prompt = (
                base_prompt
                if not feedback
                else f"{base_prompt}\n\nPREVIOUS BOX REJECTED\n{feedback}\n"
                f"Draw a TIGHT bounding box strictly around the single target object (never the whole image)."
            )
            reply = self.client.ask_json(
                prompt, images=cam_images, system=system, **call_kw
            )
            if not reply.ok or not isinstance(reply.data, dict):
                return {}
            raw = (
                reply.data.get("boxes")
                if isinstance(reply.data.get("boxes"), dict)
                else reply.data
            )
            cleaned, notes = clean_boxes(raw, cameras=list(obs.raw_cameras.keys()))
            if cleaned:
                return cleaned
            if not notes:
                return {}
            feedback = "; ".join(notes)
        return {}

    def _rgbd_candidate(
        self,
        cam_name: str,
        box: Sequence[int],
        cam: CameraFrame,
        target: str,
        boxes: Dict[str, List[int]],
        table_z_m: Optional[float],
    ) -> Optional[LocatedTarget]:
        if not usable(cam) or not cam.depth_png16:
            return None
        depth = decode_depth_metres(cam)
        if depth is None:
            return None
        px = box_to_px(box, cam.width, cam.height)
        if table_z_m is not None and cam_name == "wrist":
            cavity = recessed_cavity_center_on_plane(cam, px, depth, float(table_z_m))
            if cavity is not None:
                c_pt, c_span = cavity
                return LocatedTarget(
                    target=target,
                    point_m=c_pt,
                    source=f"rgbd:{cam_name}",
                    error_mm=6.0,
                    boxes=dict(boxes),
                    cluster_span_mm=c_span,
                )
        pts = points_in_box(cam, px, depth, step=2)
        if pts is None or pts.shape[0] < 12:
            return None
        if self.max_range_m is not None and cam.cam2base is not None:
            eye = np.asarray(cam.cam2base, dtype=float)[:3, 3]
            pts = pts[np.linalg.norm(pts - eye, axis=1) <= self.max_range_m]
        if table_z_m is not None and pts.shape[0] >= 12:
            z_lo, z_hi = float(table_z_m) - 0.06, float(table_z_m) + 0.14
            pts = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
            if pts.shape[0] >= 16 and cam_name == "wrist":
                panel_pts = pts[
                    (pts[:, 2] >= float(table_z_m) - 0.005)
                    & (pts[:, 2] <= float(table_z_m) + 0.085)
                ]
                z90 = (
                    float(np.percentile(panel_pts[:, 2], 90))
                    if panel_pts.shape[0] >= 12
                    else float(table_z_m)
                )
                if panel_pts.shape[0] >= 12 and z90 >= float(table_z_m) + 0.012:
                    protruding = panel_pts[
                        panel_pts[:, 2] >= max(float(table_z_m) + 0.008, z90 - 0.018)
                    ]
                    if protruding.shape[0] >= 12:
                        pts = protruding
                elif (
                    z90 < float(table_z_m) + 0.010
                    and float((pts[:, 2] < float(table_z_m) - 0.008).mean()) >= 0.15
                ):
                    u_mid = 0.5 * (float(px[0]) + float(px[2]))
                    p_top = on_plane(
                        cam, u_mid, min(float(px[1]), float(px[3])), float(table_z_m)
                    )
                    p_bot = on_plane(
                        cam, u_mid, max(float(px[1]), float(px[3])), float(table_z_m)
                    )
                    if p_top is not None and p_bot is not None:
                        span_xy = float(np.linalg.norm(p_top[:2] - p_bot[:2])) * 1000.0
                        if span_xy <= 220.0:
                            return LocatedTarget(
                                target=target,
                                point_m=np.asarray(0.5 * (p_top + p_bot), dtype=float),
                                source=f"rgbd:{cam_name}",
                                error_mm=10.0,
                                boxes=dict(boxes),
                                cluster_span_mm=(
                                    round(span_xy, 1),
                                    round(span_xy, 1),
                                    0.0,
                                ),
                            )
        if pts.shape[0] < 12:
            return None
        pca = measure_cluster_principal_axes(pts)
        centroid = pca[0] if pca is not None else np.median(pts, axis=0)
        span_mm = (
            None if pca is None else tuple(round(float(v) * 1000.0, 1) for v in pca[2])
        )
        max_span_mm = 220.0 if cam_name == "wrist" else 350.0
        if span_mm is not None and max(span_mm) > max_span_mm:
            return None
        return LocatedTarget(
            target=target,
            point_m=np.asarray(centroid, dtype=float),
            source=f"rgbd:{cam_name}",
            error_mm=10.0,
            boxes=dict(boxes),
            cluster_span_mm=span_mm,
        )

    def _plane_candidate(
        self,
        cam_name: str,
        box: Sequence[int],
        cam: CameraFrame,
        target: str,
        boxes: Dict[str, List[int]],
        table_z_m: float,
    ) -> Optional[LocatedTarget]:
        px = box_to_px(box, cam.width, cam.height)
        if cam.depth_png16:
            depth_a = decode_depth_metres(cam)
            if depth_a is not None:
                dh, dw = depth_a.shape[:2]
                sx = float(dw) / float(cam.width) if cam.width else 1.0
                sy = float(dh) / float(cam.height) if cam.height else 1.0
                x1, y1 = (
                    max(0, int(min(px[0], px[2]) * sx)),
                    max(0, int(min(px[1], px[3]) * sy)),
                )
                x2, y2 = (
                    min(dw - 1, int(max(px[0], px[2]) * sx)),
                    min(dh - 1, int(max(px[1], px[3]) * sy)),
                )
                patch = depth_a[y1 : y2 + 1, x1 : x2 + 1]
                if (
                    patch.size > 0
                    and float(
                        ((patch > 0.01) & (patch < 3.5) & np.isfinite(patch)).mean()
                    )
                    < 0.08
                ):
                    return None
                # Reject boxes whose measured 3D depth points lie off the active worksurface plane
                # (prevents cross-spacecraft phantom hits in both overview and wrist views while
                # preserving close-range wrist foreground occlusion fallback when depth <= 0.30 m).
                box_step = 1 if min(x2 - x1, y2 - y1) < 24 else 3
                pts_box = points_in_box(cam, px, depth_a, step=box_step)
                if pts_box is not None and pts_box.shape[0] >= 4:
                    z_vals = pts_box[:, 2]
                    on_surface = (z_vals >= float(table_z_m) - 0.12) & (
                        z_vals <= float(table_z_m) + 0.18
                    )
                    if cam_name != "wrist":
                        if float(on_surface.mean()) < 0.10:
                            return None
                    else:
                        eye = (
                            np.asarray(cam.cam2base, dtype=float)[:3, 3]
                            if cam.cam2base is not None
                            else np.zeros(3)
                        )
                        dists = np.linalg.norm(pts_box - eye, axis=1)
                        close_fg = (z_vals > float(table_z_m) + 0.18) & (dists <= 0.30)
                        if float((on_surface | close_fg).mean()) < 0.10:
                            return None
        pt = box_on_plane(cam, px, float(table_z_m))
        if pt is None:
            return None
        if self.max_range_m is not None and cam.cam2base is not None:
            eye = np.asarray(cam.cam2base, dtype=float)[:3, 3]
            if float(np.linalg.norm(pt - eye)) > float(self.max_range_m):
                return None
        err, _ = plane_error_mm(cam, px, float(table_z_m))
        if float(err) > 180.0:
            return None
        return LocatedTarget(
            target=target,
            point_m=pt,
            source=f"plane:{cam_name}",
            error_mm=float(err),
            boxes=dict(boxes),
        )

    def fuse_boxes_to_3d(
        self,
        target: str,
        boxes: Dict[str, List[int]],
        cameras: Mapping[str, CameraFrame],
        *,
        table_z_m: Optional[float] = None,
    ) -> Optional[LocatedTarget]:
        ordered = match_multiview_boxes(boxes)
        # 1. Direct 16-bit RGB-D point-cloud unprojection inside each box
        rgbd_cands: Dict[str, LocatedTarget] = {}
        for cam_name, box in ordered:
            cam = cameras.get(cam_name)
            if cam is None:
                continue
            cand = self._rgbd_candidate(cam_name, box, cam, target, boxes, table_z_m)
            if cand is not None:
                rgbd_cands[cam_name] = cand

        if "wrist" in rgbd_cands:
            cw = rgbd_cands["wrist"]
            if table_z_m is not None and "scene" in boxes and "scene" in cameras:
                wb = boxes["wrist"]
                border_touch = (
                    min(wb[0], wb[2]) <= 12
                    or max(wb[0], wb[2]) >= 988
                    or min(wb[1], wb[3]) <= 12
                    or max(wb[1], wb[3]) >= 988
                )
                elevated_off_panel = (
                    cw.error_mm > 6.5
                    and float(cw.point_m[2]) > float(table_z_m) + 0.055
                )
                if border_touch or elevated_off_panel:
                    cs = rgbd_cands.get("scene")
                    if cs is None and usable(cameras["scene"]):
                        cs = self._plane_candidate(
                            "scene",
                            boxes["scene"],
                            cameras["scene"],
                            target,
                            boxes,
                            float(table_z_m),
                        )
                    if cs is not None:
                        xy_diff = float(np.linalg.norm(cw.point_m[:2] - cs.point_m[:2]))
                        if (
                            xy_diff > 0.180
                            and abs(float(cs.point_m[2]) - float(table_z_m)) <= 0.060
                        ):
                            return cs
            return cw

        for cam_name, _ in ordered:
            if cam_name in rgbd_cands:
                return rgbd_cands[cam_name]

        # 2. Multi-view ray triangulation when >= 2 calibrated cameras saw the target
        usable_views = [
            (name, box, cameras[name])
            for name, box in ordered
            if name in cameras and usable(cameras[name])
        ]
        if len(usable_views) >= 2:
            name_a, box_a, cam_a = usable_views[0]
            name_b, box_b, cam_b = usable_views[1]
            uv_a = box_to_px(
                box_aim(cam_a, box_a) + box_aim(cam_a, box_a), cam_a.width, cam_a.height
            )[:2]
            uv_b = box_to_px(
                box_aim(cam_b, box_b) + box_aim(cam_b, box_b), cam_b.width, cam_b.height
            )[:2]
            pt, skew = triangulate(cam_a, uv_a, cam_b, uv_b)
            if (
                pt is not None
                and skew is not None
                and (skew * 1000.0) <= self.max_skew_mm
            ):
                return LocatedTarget(
                    target=target,
                    point_m=pt,
                    source=f"triangulate:{name_a}+{name_b}",
                    error_mm=max(10.0, skew * 1000.0),
                    boxes=dict(boxes),
                    skew_mm=round(skew * 1000.0, 1),
                )

        # 3. Single calibrated view onto table/panel plane fallback (skip empty deep-space boxes)
        if table_z_m is not None and usable_views:
            for name_a, box_a, cam_a in usable_views:
                cand = self._plane_candidate(
                    name_a, box_a, cam_a, target, boxes, float(table_z_m)
                )
                if cand is not None:
                    return cand
        return None
