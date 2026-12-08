from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class RenderedPath:
    candidate_id: str
    images: list[Image.Image]
    poses: list[tuple[float, float, float]]
    image_paths: list[str]
    valid_ratios: list[float] | None = None
    raw_valid_ratios: list[float] | None = None
    similarity_pruning: dict | None = None


_IMAGE_EMBEDDER_CACHE: dict[tuple[str, str, str], object] = {}


def flatten_colored_points(
    *,
    world_points: np.ndarray,
    rgbs: np.ndarray,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.0,
    max_points: int = 250000,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(world_points, dtype=np.float32)
    colors = np.asarray(rgbs, dtype=np.uint8)
    if pts.ndim >= 5:
        pts = pts.reshape(-1, *pts.shape[-3:])
    if colors.ndim >= 5:
        colors = colors.reshape(-1, *colors.shape[-3:])
    if pts.ndim == 4:
        frames, h, w, _ = pts.shape
        colors = _resize_rgb_stack(colors, frames=frames, height=h, width=w)
    elif pts.ndim == 3:
        h, w, _ = pts.shape
        pts = pts[None, ...]
        colors = _resize_rgb_stack(colors, frames=1, height=h, width=w)
    else:
        pts = pts.reshape(1, -1, 1, 3)
        colors = _resize_rgb_stack(colors, frames=1, height=pts.shape[1], width=1)

    mask = np.isfinite(pts).all(axis=-1)
    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float32)
        if conf.ndim >= 4:
            conf = conf.reshape(-1, *conf.shape[-2:])
        if conf.ndim == 2:
            conf = conf[None, ...]
        if conf.shape[:3] == mask.shape:
            mask &= conf >= float(min_confidence)

    flat_pts = pts[mask].reshape(-1, 3)
    flat_rgb = colors[mask].reshape(-1, 3)
    if flat_pts.shape[0] > max_points:
        idx = np.linspace(0, flat_pts.shape[0] - 1, max_points).astype(np.int64)
        flat_pts = flat_pts[idx]
        flat_rgb = flat_rgb[idx]
    return flat_pts.astype(np.float32), flat_rgb.astype(np.uint8)


def interpolate_path(
    path: list[tuple[float, float]],
    *,
    spacing_m: float = 0.5,
    max_poses: int = 8,
) -> list[tuple[float, float, float]]:
    if len(path) < 2:
        return []
    poses: list[tuple[float, float, float]] = []
    for start, end in zip(path[:-1], path[1:], strict=False):
        sx, sy = float(start[0]), float(start[1])
        ex, ey = float(end[0]), float(end[1])
        dx, dy = ex - sx, ey - sy
        dist = float(math.hypot(dx, dy))
        steps = max(1, int(math.ceil(dist / max(1e-3, spacing_m))))
        yaw = math.degrees(math.atan2(dy, dx)) if dist > 1e-6 else 0.0
        for i in range(steps):
            t = i / steps
            poses.append((sx + dx * t, sy + dy * t, yaw))
    lx, ly = path[-1]
    if len(path) >= 2:
        px, py = path[-2]
        yaw = math.degrees(math.atan2(float(ly) - float(py), float(lx) - float(px)))
    else:
        yaw = 0.0
    poses.append((float(lx), float(ly), yaw))
    if len(poses) > max_poses:
        idx = np.linspace(0, len(poses) - 1, max_poses).round().astype(np.int64)
        poses = [poses[int(i)] for i in idx]
    return poses


def render_virtual_camera_sequence(
    *,
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    poses_xyyaw: list[tuple[float, float, float]],
    camera_height_m: float | None = None,
    render_size: tuple[int, int] = (384, 384),
    hfov_deg: float = 79.0,
    max_depth_m: float = 8.0,
    point_radius_px: int = 1,
    ground_axes: tuple[int, int] = (0, 1),
    height_axis: int = 2,
    global_up: np.ndarray | None = None,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    if camera_height_m is None:
        camera_height_m = estimate_camera_height(points_xyz=points_xyz, height_axis=height_axis)
    up_vec = _normalize_vector(global_up) if global_up is not None else None
    for x, y, yaw_deg in poses_xyyaw:
        images.append(
            render_virtual_camera(
                points_xyz=points_xyz,
                colors_rgb=colors_rgb,
                pose_xyyaw=(x, y, yaw_deg),
                camera_height_m=camera_height_m,
                render_size=render_size,
                hfov_deg=hfov_deg,
                max_depth_m=max_depth_m,
                point_radius_px=point_radius_px,
                ground_axes=ground_axes,
                height_axis=height_axis,
                global_up=up_vec,
            )
        )
    return images


def estimate_camera_height(*, points_xyz: np.ndarray, height_axis: int) -> float:
    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    if pts.size == 0:
        return 0.0
    height = pts[:, int(height_axis)]
    height = height[np.isfinite(height)]
    if height.size == 0:
        return 0.0
    # LingBot's unprojected coordinates are camera/map local, not Habitat's
    # gravity-aligned meter frame. Use a robust upper-body height in that local
    # frame instead of a hard-coded 1.25m Habitat camera height.
    return float(np.nanpercentile(height, 65))


def render_virtual_camera(
    *,
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    pose_xyyaw: tuple[float, float, float],
    camera_height_m: float,
    render_size: tuple[int, int],
    hfov_deg: float,
    max_depth_m: float,
    point_radius_px: int,
    ground_axes: tuple[int, int],
    height_axis: int,
    global_up: np.ndarray | None = None,
) -> Image.Image:
    width, image_height = int(render_size[0]), int(render_size[1])
    canvas = np.full((image_height, width, 3), 18, dtype=np.uint8)
    zbuf = np.full((image_height, width), np.inf, dtype=np.float32)

    pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
    if pts.size == 0:
        return Image.fromarray(canvas)

    x, y, yaw_deg = pose_xyyaw
    eye = np.zeros(3, dtype=np.float32)
    eye[int(ground_axes[0])] = float(x)
    eye[int(ground_axes[1])] = float(y)
    eye[int(height_axis)] = float(camera_height_m)
    rel = (pts - eye.reshape(1, 3)).astype(np.float32)
    yaw = math.radians(float(yaw_deg))
    forward_vec = np.zeros(3, dtype=np.float32)
    forward_vec[int(ground_axes[0])] = math.cos(yaw)
    forward_vec[int(ground_axes[1])] = math.sin(yaw)
    forward_vec = _normalize_vector(forward_vec)
    up_vec = _normalize_vector(global_up) if global_up is not None else None
    if up_vec is None:
        up_vec = np.zeros(3, dtype=np.float32)
        up_vec[int(height_axis)] = 1.0
    right_vec = _normalize_vector(np.cross(forward_vec, up_vec))
    if right_vec is None:
        right_vec = np.zeros(3, dtype=np.float32)
        right_vec[int(ground_axes[1])] = 1.0
    up_vec = _normalize_vector(np.cross(right_vec, forward_vec))
    if up_vec is None:
        up_vec = np.zeros(3, dtype=np.float32)
        up_vec[int(height_axis)] = 1.0

    forward = rel @ forward_vec
    right = rel @ right_vec
    up = rel @ up_vec

    valid = (forward > 0.05) & (forward < float(max_depth_m)) & np.isfinite(rel).all(axis=1)
    if not np.any(valid):
        return Image.fromarray(canvas)
    forward, right, up, rgb = forward[valid], right[valid], up[valid], rgb[valid]

    fx = width / (2.0 * math.tan(math.radians(float(hfov_deg)) / 2.0))
    fy = fx
    px = np.round(width / 2.0 + right / forward * fx).astype(np.int32)
    py = np.round(image_height / 2.0 - up / forward * fy).astype(np.int32)
    in_img = (px >= 0) & (px < width) & (py >= 0) & (py < image_height)
    if not np.any(in_img):
        return Image.fromarray(canvas)
    px, py, depth, rgb = px[in_img], py[in_img], forward[in_img], rgb[in_img]

    order = np.argsort(depth)[::-1]
    radius = max(0, int(point_radius_px))
    for idx in order:
        x0, y0 = int(px[idx]), int(py[idx])
        d = float(depth[idx])
        color = rgb[idx]
        if radius <= 0:
            if d < zbuf[y0, x0]:
                zbuf[y0, x0] = d
                canvas[y0, x0] = color
            continue
        y1, y2 = max(0, y0 - radius), min(image_height, y0 + radius + 1)
        x1, x2 = max(0, x0 - radius), min(width, x0 + radius + 1)
        patch = zbuf[y1:y2, x1:x2]
        closer = d < patch
        patch[closer] = d
        canvas[y1:y2, x1:x2][closer] = color
    return Image.fromarray(canvas)


def estimate_global_up_from_extrinsic(extrinsic_w2c: np.ndarray | None) -> np.ndarray | None:
    if extrinsic_w2c is None:
        return None
    arr = np.asarray(extrinsic_w2c, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-2:] != (3, 4):
        return None
    mats = np.tile(np.eye(4, dtype=np.float32), (arr.shape[0], 1, 1))
    mats[:, :3, :4] = arr
    try:
        c2w = np.linalg.inv(mats)
    except np.linalg.LinAlgError:
        return None
    # LingBot/OpenCV camera y points downward. The MRR renderer uses the
    # median of -camera_y as the world up vector for virtual look-at views.
    up = np.nanmedian(-c2w[:, :3, 1], axis=0)
    return _normalize_vector(up)


def _normalize_vector(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != 3 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return None
    return (arr / norm).astype(np.float32)


def save_rendered_paths(
    *,
    rendered: list[RenderedPath],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in rendered:
        for idx, image in enumerate(path.images):
            image_path = output_dir / f"render_{path.candidate_id}_{idx:02d}.png"
            image.save(image_path)
            path.image_paths.append(str(image_path))


def image_nonbackground_ratio(image: Image.Image, *, background: int = 18, threshold: float = 15.0) -> float:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.size == 0:
        return 0.0
    # Open3D may return pure black for empty renders even when the configured
    # background is dark gray.  Treat both as background and require actual
    # chroma/brightness variation from rendered points.
    max_channel = arr.max(axis=2)
    min_channel = arr.min(axis=2)
    chroma = max_channel - min_channel
    bright = max_channel > max(float(background) + float(threshold), 30.0)
    non_black = max_channel > 8.0
    textured = chroma > 8.0
    valid = (bright | textured) & non_black
    return float(np.mean(valid))


def prune_similar_rendered_images(
    *,
    images: list[Image.Image],
    poses: list[tuple[float, float, float]],
    threshold: float,
    backend: str = "auto",
    model_path: str = "",
    device: str = "cpu",
) -> tuple[list[Image.Image], list[tuple[float, float, float]], dict]:
    """Prune redundant virtual-camera images using consecutive cosine similarity.

    This mirrors the MRR paper's CLIP pruning rule: keep the next rendered frame
    when its feature cosine similarity to the last kept frame is below tau.
    When a local CLIP/SigLIP-compatible model is unavailable, the fallback is a
    deterministic low-resolution image embedding and is recorded in metadata.
    """
    if not images:
        return (
            [],
            [],
            {
                "enabled": bool(float(threshold) > 0.0),
                "backend": "none",
                "threshold": float(threshold),
                "input_count": 0,
                "kept_indices": [],
                "dropped_indices": [],
                "cosine_to_previous_kept": [],
            },
        )
    if threshold <= 0.0 or len(images) <= 1:
        return (
            images,
            poses,
            {
                "enabled": False,
                "backend": "disabled",
                "threshold": float(threshold),
                "input_count": len(images),
                "kept_indices": list(range(len(images))),
                "dropped_indices": [],
                "cosine_to_previous_kept": [],
            },
        )

    features, resolved_backend, error = _image_features(
        images,
        backend=backend,
        model_path=model_path,
        device=device,
    )
    kept_indices = [0]
    dropped_indices: list[int] = []
    cosine_records: list[dict] = []
    last_kept = 0
    for idx in range(1, len(images)):
        sim = float(np.dot(features[last_kept], features[idx]))
        cosine_records.append(
            {
                "index": int(idx),
                "previous_kept_index": int(last_kept),
                "cosine": sim,
            }
        )
        if sim < float(threshold):
            kept_indices.append(idx)
            last_kept = idx
        else:
            dropped_indices.append(idx)

    pruned_images = [images[idx] for idx in kept_indices]
    pruned_poses = [poses[idx] for idx in kept_indices if idx < len(poses)]
    return (
        pruned_images,
        pruned_poses,
        {
            "enabled": True,
            "backend": resolved_backend,
            "model_path": model_path,
            "threshold": float(threshold),
            "input_count": len(images),
            "kept_indices": [int(x) for x in kept_indices],
            "dropped_indices": [int(x) for x in dropped_indices],
            "cosine_to_previous_kept": cosine_records,
            "error": error,
        },
    )


def _image_features(
    images: list[Image.Image],
    *,
    backend: str,
    model_path: str,
    device: str,
) -> tuple[np.ndarray, str, str]:
    normalized_backend = (backend or "auto").strip().lower()
    if normalized_backend in {"auto", "clip", "siglip", "transformers"}:
        features, resolved_backend, error = _transformers_image_features(
            images,
            model_path=model_path,
            device=device,
        )
        if features is not None:
            return features, resolved_backend, error
        if normalized_backend in {"clip", "siglip", "transformers"}:
            return _fallback_image_features(images), "fallback_lowres_after_transformers_error", error
    return _fallback_image_features(images), "fallback_lowres", ""


def _transformers_image_features(
    images: list[Image.Image],
    *,
    model_path: str,
    device: str,
) -> tuple[np.ndarray | None, str, str]:
    resolved_path = str(model_path).strip()
    if not resolved_path:
        return None, "transformers_unavailable", "set RENDER_PRUNE_MODEL to a local CLIP/SigLIP model path"
    cache_key = ("transformers", resolved_path, device)
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        from enactive.core.common.image_processing import process_images_on_device

        cached = _IMAGE_EMBEDDER_CACHE.get(cache_key)
        if cached is None:
            processor = AutoImageProcessor.from_pretrained(resolved_path, local_files_only=True)
            model = AutoModel.from_pretrained(resolved_path, local_files_only=True)
            model.eval()
            model.to(device)
            cached = (processor, model)
            _IMAGE_EMBEDDER_CACHE[cache_key] = cached
        processor, model = cached
        batch = [image.convert("RGB") for image in images]
        inputs = process_images_on_device(processor, images=batch, device=device, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            if hasattr(model, "get_image_features"):
                feats = model.get_image_features(**inputs)
            else:
                out = model(**inputs)
                feats = getattr(out, "pooler_output", None)
                if feats is None:
                    hidden = getattr(out, "last_hidden_state", None)
                    if hidden is None:
                        raise RuntimeError("transformers image model returned no usable image features")
                    feats = hidden.mean(dim=1)
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.detach().cpu().numpy().astype(np.float32), f"transformers:{Path(resolved_path).name}", ""
    except Exception as exc:
        return None, "transformers_error", str(exc)


def _fallback_image_features(images: list[Image.Image]) -> np.ndarray:
    feats = []
    for image in images:
        arr = np.asarray(image.convert("RGB").resize((16, 16), Image.BILINEAR), dtype=np.float32) / 255.0
        lowres = arr.reshape(-1)
        hist_parts = []
        for channel in range(3):
            hist, _ = np.histogram(arr[..., channel], bins=16, range=(0.0, 1.0), density=False)
            hist_parts.append(hist.astype(np.float32))
        feat = np.concatenate([lowres, *hist_parts], axis=0)
        feat = feat - float(feat.mean())
        norm = float(np.linalg.norm(feat))
        if norm < 1e-6:
            feat = np.zeros_like(feat)
        else:
            feat = feat / norm
        feats.append(feat.astype(np.float32))
    return np.stack(feats, axis=0)


def _resize_rgb_stack(colors: np.ndarray, *, frames: int, height: int, width: int) -> np.ndarray:
    arr = np.asarray(colors)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[0] != frames:
        arr = arr[-1:][np.zeros(frames, dtype=np.int64)]
    if arr.shape[1] == height and arr.shape[2] == width:
        return arr.astype(np.uint8)
    out = np.empty((frames, height, width, 3), dtype=np.uint8)
    for idx in range(frames):
        out[idx] = np.asarray(Image.fromarray(arr[idx].astype(np.uint8)).resize((width, height), Image.BILINEAR))
    return out
