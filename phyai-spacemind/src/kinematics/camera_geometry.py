"""Pinhole camera projection, ray triangulation, and 16-bit RGB-D unprojection (L1)."""

from __future__ import annotations

import base64
import io
import math
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from src.contracts.pose import DOWN, DOWN_WITHIN_DEG, CameraFrame, Pose

from .transforms import approach_axis

try:
    import cv2
except ImportError:
    cv2 = None

NORMALISED_SPAN = 1000.0
FOOTPRINT_PUSH = 0.25
NADIR_WITHIN_DEG = 20.0
PLANE_ERROR_FLOOR_MM = 20.0
CENTRED_ERROR_MM = 10.0
UNCHECKED_FROM_HEIGHT_MM = 76.0
MAX_UNMEASURED_HEIGHT_MM = 160.0
OCCLUSION_MARGIN = 0.01

CameraLike = Union[CameraFrame, Mapping[str, Any]]


def _as_dict(camera: CameraLike) -> Mapping[str, Any]:
    return camera.as_dict() if isinstance(camera, CameraFrame) else camera


def to_pixels(point: Sequence[float], width: int, height: int) -> Tuple[float, float]:
    u, v = float(point[0]), float(point[1])
    return u / NORMALISED_SPAN * float(width), v / NORMALISED_SPAN * float(height)


def box_to_px(box: Sequence[float], width: int, height: int) -> list[float]:
    return list(to_pixels(box[:2], width, height)) + list(
        to_pixels(box[2:4], width, height)
    )


def _matrices(camera: CameraLike) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    cam = _as_dict(camera)
    k, t = cam.get("intrinsic"), cam.get("cam2base")
    if k is None or t is None:
        return None
    return np.asarray(k, dtype=float).reshape(3, 3), np.asarray(t, dtype=float).reshape(
        4, 4
    )


def usable(camera: CameraLike) -> bool:
    cam = _as_dict(camera)
    return (
        _matrices(cam) is not None
        and bool(cam.get("width"))
        and bool(cam.get("height"))
    )


def project(
    camera: CameraLike, point: Sequence[float]
) -> Optional[Tuple[float, float]]:
    pair = _matrices(camera)
    if pair is None:
        return None
    k, t = pair
    in_cam = t[:3, :3].T @ (np.asarray(point, dtype=float).reshape(3) - t[:3, 3])
    if in_cam[2] <= 1e-6:
        return None
    uv = k @ in_cam
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def ray(
    camera: CameraLike, u: float, v: float
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    pair = _matrices(camera)
    if pair is None:
        return None, None
    k, t = pair
    direction = t[:3, :3] @ (
        np.linalg.inv(k) @ np.array([float(u), float(v), 1.0], dtype=float)
    )
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None, None
    return t[:3, 3].copy(), direction / norm


def on_plane(
    camera: CameraLike, u: float, v: float, z_m: float
) -> Optional[np.ndarray]:
    origin, direction = ray(camera, u, v)
    if origin is None or direction is None or abs(float(direction[2])) < 1e-3:
        return None
    dist = (float(z_m) - float(origin[2])) / float(direction[2])
    return None if dist <= 0.0 else origin + dist * direction


def triangulate(
    camera_a: CameraLike,
    pixel_a: Sequence[float],
    camera_b: CameraLike,
    pixel_b: Sequence[float],
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    o1, d1 = ray(camera_a, float(pixel_a[0]), float(pixel_a[1]))
    o2, d2 = ray(camera_b, float(pixel_b[0]), float(pixel_b[1]))
    if o1 is None or d1 is None or o2 is None or d2 is None:
        return None, None
    a = np.array([[d1 @ d1, -(d1 @ d2)], [d1 @ d2, -(d2 @ d2)]], dtype=float)
    b = np.array([(o2 - o1) @ d1, (o2 - o1) @ d2], dtype=float)
    if abs(float(np.linalg.det(a))) < 1e-12:
        return None, None
    t = np.linalg.solve(a, b)
    if t[0] <= 0.0 or t[1] <= 0.0:
        return None, None
    p1, p2 = o1 + t[0] * d1, o2 + t[1] * d2
    return (p1 + p2) / 2.0, float(np.linalg.norm(p1 - p2))


def looking_down(camera: CameraLike) -> bool:
    pair = _matrices(camera)
    if pair is None:
        return False
    axis = pair[1][:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return False
    return float(-axis[2] / norm) >= math.cos(math.radians(NADIR_WITHIN_DEG))


def _lowering_moves_down(camera: CameraLike, v: float) -> bool:
    pair = _matrices(camera)
    if pair is None:
        return True
    down = -pair[1][2, :3]
    return float((pair[0] @ down)[1] - float(v) * down[2]) >= 0.0


def stands_at_top(camera: CameraLike, box_px: Sequence[float]) -> bool:
    if looking_down(camera):
        return False
    return not any(
        _lowering_moves_down(camera, float(v)) for v in (box_px[1], box_px[3])
    )


def contact_row(camera: CameraLike, box_px: Sequence[float]) -> float:
    rows = (float(box_px[1]), float(box_px[3]))
    return min(rows) if stands_at_top(camera, box_px) else max(rows)


def box_middle(box: Sequence[float]) -> Tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def box_aim(camera: CameraLike, box: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if looking_down(camera):
        return box_middle(box)
    cam = _as_dict(camera)
    if cam.get("width") and stands_at_top(
        cam, box_to_px(box, int(cam["width"]), int(cam["height"]))
    ):
        return (x1 + x2) / 2.0, min(y1, y2)
    return (x1 + x2) / 2.0, max(y1, y2)


def footprint_on_plane(
    camera: CameraLike,
    box_px: Sequence[float],
    z_m: float,
    push: float = FOOTPRINT_PUSH,
) -> Optional[np.ndarray]:
    x1, _, x2, _ = (float(v) for v in box_px[:4])
    bottom = contact_row(camera, box_px)
    point = on_plane(camera, (x1 + x2) / 2.0, bottom, z_m)
    if point is None or push <= 0.0:
        return point
    left, right = on_plane(camera, x1, bottom, z_m), on_plane(camera, x2, bottom, z_m)
    if left is None or right is None:
        return point
    width = float(np.linalg.norm((left - right)[:2]))
    pair = _matrices(camera)
    if pair is None:
        return point
    away = point[:2] - pair[1][:2, 3]
    span = float(np.linalg.norm(away))
    if span < 1e-9:
        return point
    out = point.copy()
    out[:2] = point[:2] + away / span * width * push
    return out


def box_on_plane_corners(
    camera: CameraLike,
    box_px: Sequence[float],
    z_m: float,
    top_z_m: Optional[float] = None,
) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = (float(v) for v in box_px[:4])
    top, bottom = min(y1, y2), max(y1, y2)
    if not looking_down(camera):
        pts = [on_plane(camera, u, contact_row(camera, box_px), z_m) for u in (x1, x2)]
        return None if any(p is None for p in pts) else np.asarray(pts, dtype=float)
    planes = [float(z_m)] + ([] if top_z_m is None else [float(top_z_m)])
    rings = [
        [on_plane(camera, u, v, z) for u in (x1, x2) for v in (top, bottom)]
        for z in planes
    ]
    if any(p is None for ring in rings for p in ring):
        return None
    pair = _matrices(camera)
    if pair is None:
        return None
    axes = pair[1][:2, :2].T
    ends = np.asarray([[axes @ p[:2] for p in ring if p is not None] for ring in rings])
    low, high = ends.min(axis=1).max(axis=0), ends.max(axis=1).min(axis=0)
    apart = low > high
    low = np.where(apart, ends[-1].min(axis=0), low)
    high = np.where(apart, ends[-1].max(axis=0), high)
    flat = [
        np.linalg.solve(axes, [u, v])
        for v in (high[1], low[1])
        for u in (low[0], high[0])
    ]
    return np.asarray([[x, y, planes[-1]] for x, y in flat], dtype=float)


def box_on_plane(
    camera: CameraLike,
    box_px: Sequence[float],
    z_m: float,
    top_z_m: Optional[float] = None,
) -> Optional[np.ndarray]:
    if looking_down(camera):
        corners = box_on_plane_corners(camera, box_px, z_m, top_z_m)
        return None if corners is None else corners.mean(axis=0)
    edge = footprint_on_plane(camera, box_px, z_m, push=0.0)
    pair = _matrices(camera)
    if top_z_m is not None and edge is not None and pair is not None:
        mid = on_plane(camera, *box_middle(box_px), (float(z_m) + float(top_z_m)) / 2.0)
        eye = pair[1][:3, 3]
        if mid is not None and float(np.linalg.norm(mid[:2] - eye[:2])) >= float(
            np.linalg.norm(edge[:2] - eye[:2])
        ):
            return mid
    return footprint_on_plane(camera, box_px, z_m)


def along(vector: Sequence[float], axis: Optional[Sequence[float]] = None) -> float:
    return float(
        np.dot(
            np.asarray(vector, dtype=float),
            DOWN if axis is None else np.asarray(axis, dtype=float),
        )
    )


def across(
    offset: Sequence[float], axis: Optional[Sequence[float]] = None
) -> np.ndarray:
    vec = np.asarray(offset, dtype=float)
    if axis is None or float(axis[2]) == -1.0 or vec.shape[0] < 3:
        return vec[:2]
    ax = np.asarray(axis, dtype=float)
    return vec - along(vec, ax) * ax


def to_level(pose: Optional[Pose], z_m: Optional[float]) -> Optional[float]:
    if pose is None or z_m is None:
        return None
    axis = approach_axis(pose)
    if -float(axis[2]) < math.cos(math.radians(DOWN_WITHIN_DEG)):
        return None
    return (float(pose.position_m[2]) - float(z_m)) / -float(axis[2])


def decode_depth_metres(camera: CameraLike) -> Optional[np.ndarray]:
    """Decode base64 16-bit PNG depth frame into metres (H, W) float32 array."""
    cam = _as_dict(camera)
    raw = cam.get("depth_png16")
    if not raw:
        return None
    buf = base64.b64decode(raw)
    if cv2 is not None:
        arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        arr = np.asarray(Image.open(io.BytesIO(buf)))
    if arr is None:
        return None
    return arr.astype(np.float32) * float(cam.get("depth_scale", 0.001))


def scaled_intrinsic_for_depth(
    intrinsic: np.ndarray,
    depth_shape: Tuple[int, int],
    camera: CameraLike,
) -> np.ndarray:
    """Scale RGB pinhole intrinsic K to match a depth buffer whose resolution differs from RGB."""
    cam = _as_dict(camera)
    dh, dw = int(depth_shape[0]), int(depth_shape[1])
    cam_w = float(cam.get("width") or dw)
    cam_h = float(cam.get("height") or dh)
    k = np.asarray(intrinsic, dtype=float).reshape(3, 3).copy()
    if (
        dh > 0
        and dw > 0
        and cam_w > 0.0
        and cam_h > 0.0
        and (abs(cam_w - dw) > 0.5 or abs(cam_h - dh) > 0.5)
    ):
        sx = float(dw) / cam_w
        sy = float(dh) / cam_h
        k[0, 0] *= sx
        k[0, 2] *= sx
        k[1, 1] *= sy
        k[1, 2] *= sy
    return k


def unproject_points(
    camera: CameraLike,
    *,
    stride: int = 2,
    min_depth_m: float = 0.02,
    max_depth_m: float = 4.0,
) -> np.ndarray:
    """Unproject valid depth pixels from a calibrated camera into base-frame 3D points (N, 3)."""
    pair = _matrices(camera)
    depth_m = decode_depth_metres(camera)
    if pair is None or depth_m is None:
        return np.zeros((0, 3), dtype=float)
    k_rgb, t = pair
    h, w = depth_m.shape[:2]
    k = scaled_intrinsic_for_depth(k_rgb, (h, w), camera)
    step = max(1, int(stride))
    rows, cols = np.mgrid[0:h:step, 0:w:step]
    z = depth_m[rows, cols]
    good = (z >= float(min_depth_m)) & (z <= float(max_depth_m)) & np.isfinite(z)
    if not bool(good.any()):
        return np.zeros((0, 3), dtype=float)
    zv = z[good]
    xv = (cols[good] - k[0, 2]) / k[0, 0] * zv
    yv = (rows[good] - k[1, 2]) / k[1, 1] * zv
    cam_pts = np.stack((xv, yv, zv), axis=1)
    return (t[:3, :3] @ cam_pts.T).T + t[:3, 3]


def points_in_box(
    camera: CameraLike,
    box_px: Sequence[float],
    depth_m: Optional[np.ndarray] = None,
    step: int = 4,
) -> Optional[np.ndarray]:
    """Unproject depth returns inside ``box_px`` (in RGB pixel coordinates) into the base frame."""
    pair = _matrices(camera)
    if pair is None:
        return None
    d = decode_depth_metres(camera) if depth_m is None else depth_m
    if d is None:
        return None
    k_rgb, t = pair
    h, w = d.shape[:2]
    cam = _as_dict(camera)
    cam_w = float(cam.get("width") or w)
    cam_h = float(cam.get("height") or h)
    sx = float(w) / cam_w if cam_w > 0.0 else 1.0
    sy = float(h) / cam_h if cam_h > 0.0 else 1.0
    k = scaled_intrinsic_for_depth(k_rgb, (h, w), camera)
    x1, y1, x2, y2 = (float(v) for v in box_px[:4])
    left, right = max(0, int(min(x1, x2) * sx)), min(w - 1, int(max(x1, x2) * sx))
    top, bottom = max(0, int(min(y1, y2) * sy)), min(h - 1, int(max(y1, y2) * sy))
    if right <= left or bottom <= top:
        return None
    rows, cols = np.mgrid[
        top : bottom + 1 : max(1, int(step)), left : right + 1 : max(1, int(step))
    ]
    z = d[rows, cols]
    good = (z > 0.0) & np.isfinite(z)
    if not bool(good.any()):
        return None
    zv = z[good]
    xv = (cols[good] - k[0, 2]) / k[0, 0] * zv
    yv = (rows[good] - k[1, 2]) / k[1, 1] * zv
    return (t[:3, :3] @ np.stack((xv, yv, zv), axis=1).T).T + t[:3, 3]


def longest_across(outline: Optional[Sequence[Sequence[float]]]) -> Optional[float]:
    if outline is None:
        return None
    pts = np.asarray(outline, dtype=float)[:, :2]
    if pts.shape[0] < 2:
        return None
    gaps = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return float(np.max(gaps)) * 1000.0


def plane_error_mm(
    camera: CameraLike,
    box_px: Sequence[float],
    z_m: float,
    top_z_m: Optional[float] = None,
    tallest_mm: Optional[float] = None,
) -> Tuple[float, str]:
    if looking_down(camera):
        if top_z_m is None:
            err = max(
                CENTRED_ERROR_MM,
                float(tallest_mm or MAX_UNMEASURED_HEIGHT_MM)
                * math.tan(math.radians(NADIR_WITHIN_DEG)),
            )
            return err, "top-down view without measured object height"
        return CENTRED_ERROR_MM, "top-down view with measured surface height"
    width = longest_across(box_on_plane_corners(camera, box_px, z_m))
    if width is None:
        return PLANE_ERROR_FLOOR_MM, "oblique view footprint"
    return max(
        PLANE_ERROR_FLOOR_MM, FOOTPRINT_PUSH * width
    ), f"oblique view footprint (~{width:.0f} mm across)"


def hiding_the_base(
    box: Sequence[float], others: Sequence[Sequence[float]]
) -> Optional[Sequence[float]]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bottom, middle = max(y1, y2), (x1 + x2) / 2.0
    margin = OCCLUSION_MARGIN * NORMALISED_SPAN
    for other in others or ():
        ox1, oy1, ox2, oy2 = (float(v) for v in other[:4])
        if (
            min(ox1, ox2) <= middle <= max(ox1, ox2)
            and max(oy1, oy2) > bottom + margin
            and min(oy1, oy2) < bottom
        ):
            return other
    return None


def _label_binary_mask_4conn(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Label 4-connected True components in a 2D bool mask (cv2 fast path + pure-Python fallback)."""
    if cv2 is not None:
        num, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
        return labels, int(num)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    for r in range(h):
        for c in range(w):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            cur += 1
            stack = [(r, c)]
            labels[r, c] = cur
            while stack:
                cr, cc = stack.pop()
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and mask[nr, nc]
                        and labels[nr, nc] == 0
                    ):
                        labels[nr, nc] = cur
                        stack.append((nr, nc))
    return labels, cur + 1


def recessed_cavity_center_on_plane(
    camera: CameraLike,
    box_px: Sequence[float],
    depth_m: np.ndarray,
    table_z_m: float,
    *,
    pad_px: int = 48,
    depth_drop_m: float = 0.003,
    min_cavity_span_m: float = 0.008,
    max_cavity_span_m: float = 0.115,
) -> Optional[Tuple[np.ndarray, Tuple[float, float, float]]]:
    """Refine a recessed opening/cavity overlapping box_px via depth connected-component ray projection.

    Robust to +-25-35 px 2D box jitter, through-holes (deep or infinite sky returns), and foreground
    held-object corners above the panel plane. Returns None whenever the box targets a protruding
    panel-mounted fixture rather than a recessed cavity.
    """
    pair = _matrices(camera)
    if pair is None or depth_m is None or depth_m.ndim != 2:
        return None
    k_rgb, t = pair
    h, w = int(depth_m.shape[0]), int(depth_m.shape[1])
    cam = _as_dict(camera)
    cam_w = float(cam.get("width") or w)
    cam_h = float(cam.get("height") or h)
    sx = float(w) / cam_w if cam_w > 0.0 else 1.0
    sy = float(h) / cam_h if cam_h > 0.0 else 1.0
    k = scaled_intrinsic_for_depth(k_rgb, (h, w), camera)
    x1, y1, x2, y2 = (float(v) for v in box_px[:4])
    left, right = max(0, int(min(x1, x2) * sx)), min(w - 1, int(max(x1, x2) * sx))
    top, bottom = max(0, int(min(y1, y2) * sy)), min(h - 1, int(max(y1, y2) * sy))
    if right <= left or bottom <= top:
        return None

    px_pad_x, px_pad_y = (
        max(8, int(round(pad_px * sx))),
        max(8, int(round(pad_px * sy))),
    )
    w_left, w_right = max(0, left - px_pad_x), min(w - 1, right + px_pad_x)
    w_top, w_bot = max(0, top - px_pad_y), min(h - 1, bottom + px_pad_y)
    sub_d = np.asarray(
        depth_m[w_top : w_bot + 1, w_left : w_right + 1], dtype=np.float64
    )
    rows, cols = np.mgrid[w_top : w_bot + 1, w_left : w_right + 1]
    valid = (sub_d > 0.01) & (sub_d < 3.5) & np.isfinite(sub_d)
    r_z = t[2, :3]
    eye = t[:3, 3]
    xc = (cols - k[0, 2]) / k[0, 0]
    yc = (rows - k[1, 2]) / k[1, 1]
    z_base = (r_z[0] * xc + r_z[1] * yc + r_z[2]) * sub_d + eye[2]

    fg_mask = valid & (z_base > float(table_z_m) + 0.052)
    protruding_mask = (
        valid
        & (z_base >= float(table_z_m) + 0.012)
        & (z_base <= float(table_z_m) + 0.052)
    )
    cavity_mask = ((~valid) | (z_base < float(table_z_m) - float(depth_drop_m))) & (
        ~fg_mask
    )

    in_box = (rows >= top) & (rows <= bottom) & (cols >= left) & (cols <= right)
    non_fg_box = in_box & (~fg_mask)
    n_non_fg = int(non_fg_box.sum())
    if n_non_fg < 20:
        return None
    if float((in_box & protruding_mask).sum()) / float(n_non_fg) >= 0.07:
        return None
    if float((in_box & cavity_mask).sum()) / float(n_non_fg) < 0.06:
        return None

    labels, num = _label_binary_mask_4conn(cavity_mask)
    if num <= 1:
        return None

    box_labels = labels[in_box & cavity_mask]
    if box_labels.size < 10:
        return None
    uniq, counts = np.unique(box_labels, return_counts=True)
    order = np.argsort(-counts)
    rot = t[:3, :3]
    for idx in order:
        lbl = int(uniq[idx])
        if lbl == 0 or int(counts[idx]) < 10:
            continue
        comp = labels == lbl
        # A genuine recessed socket/cavity is enclosed by the panel surface, never flooding to the window border
        if (
            comp[0, :].any()
            or comp[-1, :].any()
            or comp[:, 0].any()
            or comp[:, -1].any()
        ):
            continue
        dil = comp.copy()
        for _ in range(2):
            ext = dil.copy()
            ext[1:, :] |= dil[:-1, :]
            ext[:-1, :] |= dil[1:, :]
            ext[:, 1:] |= dil[:, :-1]
            ext[:, :-1] |= dil[:, 1:]
            dil = ext
        ring = dil & (~comp) & (~fg_mask)
        n_ring = int(ring.sum())
        if n_ring < 12:
            continue
        panel_ring = (
            ring
            & valid
            & (z_base >= float(table_z_m) - 0.006)
            & (z_base <= float(table_z_m) + 0.015)
        )
        if float(panel_ring.sum()) / float(n_ring) < 0.50:
            continue
        comp_xc = xc[comp]
        comp_yc = yc[comp]
        dirs = rot @ np.vstack((comp_xc, comp_yc, np.ones_like(comp_xc)))
        dz = dirs[2, :]
        ok = np.abs(dz) > 1e-3
        if int(ok.sum()) < 10:
            continue
        dist = (float(table_z_m) - float(eye[2])) / dz[ok]
        pos = dist > 0.0
        if int(pos.sum()) < 10:
            continue
        pts_plane = eye[:, None] + dirs[:, ok][:, pos] * dist[pos][None, :]
        x_lo, x_hi = np.percentile(pts_plane[0, :], [2.0, 98.0])
        y_lo, y_hi = np.percentile(pts_plane[1, :], [2.0, 98.0])
        span_x, span_y = float(x_hi - x_lo), float(y_hi - y_lo)
        if max(span_x, span_y) > float(max_cavity_span_m) or max(
            span_x, span_y
        ) < float(min_cavity_span_m):
            continue
        if (
            min(span_x, span_y) < 0.005
            or max(span_x, span_y) / max(min(span_x, span_y), 1e-6) > 3.5
        ):
            continue
        center = np.array(
            [
                0.5 * (float(x_lo) + float(x_hi)),
                0.5 * (float(y_lo) + float(y_hi)),
                float(table_z_m),
            ],
            dtype=float,
        )
        return center, (round(span_x * 1000.0, 1), round(span_y * 1000.0, 1), 0.0)
    return None
