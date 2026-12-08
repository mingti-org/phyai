#!/usr/bin/env python3
"""Inspect explicit VGGT-Omega geometry outputs on Enactive eval samples.

This tool intentionally bypasses Enactive's geometry-memory wrapper. The wrapper
uses the VGGT-Omega aggregator tokens for training speed, while this inspector
runs the original VGGT-Omega camera/depth heads to answer:

    Are depth, camera pose and point cloud outputs reasonable on our 10-frame
    navigation histories?

It reads samples through the same eval dataloader/collator path used by Enactive
evaluation, then saves depth maps, pose plots, point-cloud GLB files and token
statistics for manual inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from enactive_analyze_eval_attention import load_eval_dataloader, load_model  # noqa: E402
from enactive.modeling.components.geometry_memory.config import VGGT_OMEGA_256_TEXT_CHECKPOINT  # noqa: E402
from enactive.modeling.components.geometry_memory.vggt_omega import VGGTOmegaGeometryMemoryEncoder  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/model_analysis/vggt_omega_explicit_outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="Enactive checkpoint used only for eval collation.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__seg_ce_r2r_rxr_plus_minti_all__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default="none=1.0")
    p.add_argument("--sample_ids", default="")
    p.add_argument("--num_samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_resolution", type=int, default=256)
    p.add_argument("--vggt_model_path", default=str(PROJECT_ROOT / "output/VGGT-Omega"))
    p.add_argument("--vggt_checkpoint_filename", default=VGGT_OMEGA_256_TEXT_CHECKPOINT)
    p.add_argument("--conf_percentile", type=float, default=20.0)
    p.add_argument("--max_points", type=int, default=200000)
    p.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    return p.parse_args()


def _to_device(value: Any, device: str, dtype: torch.dtype | None = None) -> Any:
    if not isinstance(value, torch.Tensor):
        return value
    if dtype is not None and value.is_floating_point():
        return value.to(device=device, dtype=dtype)
    return value.to(device=device)


def _resolve_indices(dataset_len: int, args: argparse.Namespace) -> list[int]:
    if args.sample_ids:
        return [int(x) for x in args.sample_ids.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)
    return rng.choice(dataset_len, size=min(args.num_samples, dataset_len), replace=False).tolist()


def _prepare_vggt_images(images: torch.Tensor, image_resolution: int) -> torch.Tensor:
    if images.ndim == 4:
        images = images.unsqueeze(0)
    images = images.float()
    if float(images.detach().amax().item()) > 2.0:
        images = images / 255.0
    images = images.clamp(0.0, 1.0)
    b, f, c, h, w = images.shape
    if c != 3:
        raise ValueError(f"Expected RGB images, got {c} channels")
    if image_resolution > 0 and (h != image_resolution or w != image_resolution):
        flat = images.reshape(b * f, c, h, w)
        flat = F.interpolate(flat, size=(image_resolution, image_resolution), mode="bilinear", align_corners=False)
        images = flat.reshape(b, f, c, image_resolution, image_resolution)
    return images


def _decode_pose(predictions: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
    from vggt_omega.utils.pose_enc import encoding_to_camera

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    return (
        extrinsic.detach().float().cpu().numpy()[0],
        intrinsic.detach().float().cpu().numpy()[0],
    )


def _unproject_depth(depth_map: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    depth = depth_map[..., 0]
    frames, height, width = depth.shape
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (frames, height, width))
    y = np.broadcast_to(y[None], (frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]
    camera_points = np.stack(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        axis=-1,
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def _save_depth_contact_sheet(
    depth: np.ndarray,
    depth_conf: np.ndarray,
    images: np.ndarray,
    out_path: Path,
) -> None:
    frames = depth.shape[0]
    fig, axes = plt.subplots(3, frames, figsize=(2.4 * frames, 7.0), squeeze=False)
    depth_scalar = depth[..., 0]
    valid = np.isfinite(depth_scalar)
    vmax = np.percentile(depth_scalar[valid], 95) if valid.any() else 1.0
    vmax = max(float(vmax), 1e-3)
    for i in range(frames):
        img = images[i]
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        axes[0, i].imshow(np.clip(img, 0, 1))
        axes[0, i].set_title(f"rgb {i}")
        im0 = axes[1, i].imshow(depth_scalar[i], cmap="magma", vmin=0.0, vmax=vmax)
        axes[1, i].set_title("depth")
        im1 = axes[2, i].imshow(depth_conf[i], cmap="viridis")
        axes[2, i].set_title("conf")
        for row in range(3):
            axes[row, i].axis("off")
    fig.colorbar(im0, ax=axes[1, :].tolist(), shrink=0.55)
    fig.colorbar(im1, ax=axes[2, :].tolist(), shrink=0.55)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _camera_centers_from_extrinsics(extrinsic: np.ndarray) -> np.ndarray:
    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return -np.einsum("sij,sj->si", np.transpose(rotation, (0, 2, 1)), translation)


def _save_pose_plot(extrinsic: np.ndarray, out_path: Path) -> dict[str, Any]:
    centers = _camera_centers_from_extrinsics(extrinsic)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(centers[:, 0], centers[:, 1], centers[:, 2], marker="o")
    for i, c in enumerate(centers):
        ax.text(c[0], c[1], c[2], str(i), fontsize=8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("VGGT-Omega predicted camera centers")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    step = np.linalg.norm(np.diff(centers, axis=0), axis=1) if len(centers) > 1 else np.zeros(0)
    return {
        "camera_centers": centers.tolist(),
        "center_step_l2": step.tolist(),
        "center_path_length": float(step.sum()),
        "center_extent": (centers.max(axis=0) - centers.min(axis=0)).tolist() if len(centers) else [0, 0, 0],
    }


def _filter_pointcloud(
    predictions_np: dict[str, np.ndarray],
    *,
    conf_percentile: float,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = predictions_np["world_points_from_depth"]
    conf = predictions_np["depth_conf"]
    images = predictions_np["images"]
    if images.ndim == 4 and images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    vertices = points.reshape(-1, 3)
    colors = (images.reshape(-1, 3) * 255).clip(0, 255).astype(np.uint8)
    conf = conf.reshape(-1)
    mask = np.isfinite(vertices).all(axis=1) & np.isfinite(conf)
    if conf_percentile > 0 and np.any(mask):
        threshold = np.percentile(conf[mask], conf_percentile)
        mask &= conf >= threshold
    mask &= conf > 1e-5
    vertices = vertices[mask]
    colors = colors[mask]
    if max_points > 0 and len(vertices) > max_points:
        pick = np.linspace(0, len(vertices) - 1, max_points).astype(np.int64)
        vertices = vertices[pick]
        colors = colors[pick]
    return vertices.astype(np.float32), colors.astype(np.uint8)


def _save_ply(vertices: np.ndarray, colors: np.ndarray, out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(vertices, colors):
            f.write(
                f"{float(point[0]):.6f} {float(point[1]):.6f} {float(point[2]):.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def _save_pointcloud_topdown(vertices: np.ndarray, colors: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    if len(vertices):
        # Use x/z as a generic top-down view because VGGT camera/world axes are
        # model-defined; this is for structure sanity, not metric map alignment.
        ax.scatter(vertices[:, 0], vertices[:, 2], s=0.2, c=colors / 255.0, linewidths=0)
    ax.set_xlabel("world x")
    ax.set_ylabel("world z")
    ax.set_title("VGGT-Omega depth-unprojected point cloud, x-z view")
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_pointcloud_outputs(
    predictions_np: dict[str, np.ndarray],
    sample_dir: Path,
    *,
    conf_percentile: float,
    max_points: int,
) -> dict[str, str]:
    vertices, colors = _filter_pointcloud(
        predictions_np,
        conf_percentile=conf_percentile,
        max_points=max_points,
    )
    ply_path = sample_dir / "pointcloud.ply"
    topdown_path = sample_dir / "pointcloud_topdown.png"
    _save_ply(vertices, colors, ply_path)
    _save_pointcloud_topdown(vertices, colors, topdown_path)

    files = {
        "pointcloud_ply": str(ply_path),
        "pointcloud_topdown": str(topdown_path),
    }
    try:
        from visual_util import predictions_to_glb

        glb_path = sample_dir / "pointcloud_cameras.glb"
        scene = predictions_to_glb(
            predictions_np,
            conf_thres=conf_percentile,
            show_cam=True,
            max_points=max_points,
            filter_depth_edges=True,
        )
        scene.export(file_obj=str(glb_path))
        files["pointcloud_cameras_glb"] = str(glb_path)
    except Exception as exc:
        files["pointcloud_cameras_glb_error"] = repr(exc)
    return files


def _token_stats(camera_and_register_tokens: np.ndarray) -> dict[str, Any]:
    # [F, 17, D], token 0 camera, rest registers.
    camera = camera_and_register_tokens[:, :1]
    registers = camera_and_register_tokens[:, 1:]
    def stats(x: np.ndarray) -> dict[str, float]:
        norm = np.linalg.norm(x.reshape(-1, x.shape[-1]), axis=-1)
        return {
            "mean": float(x.mean()),
            "std": float(x.std()),
            "norm_mean": float(norm.mean()),
            "norm_std": float(norm.std()),
        }
    return {
        "shape": list(camera_and_register_tokens.shape),
        "camera": stats(camera),
        "registers": stats(registers),
    }


def _run_vggt(model, images: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.inference_mode():
        return model(images)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load Enactive only to reuse its exact eval collator and history-frame selection.
    enactive_model, _ = load_model(args.checkpoint, args.device)
    dataset, collator, _processor = load_eval_dataloader(enactive_model, args.checkpoint, args)
    indices = _resolve_indices(len(dataset), args)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    vggt_cfg = {
        "enabled": True,
        "type": "vggt_omega",
        "model_path": args.vggt_model_path,
        "checkpoint_filename": args.vggt_checkpoint_filename,
        "local_files_only": True,
        "image_resolution": args.image_resolution,
        "frozen": True,
    }
    vggt_adapter = VGGTOmegaGeometryMemoryEncoder(vggt_cfg)
    vggt = vggt_adapter.model.to(args.device).eval()
    # Re-enable the original VGGT heads; the adapter disables them for Enactive training speed.
    from vggt_omega.models.heads import CameraHead, DenseHead

    if vggt.camera_head is None:
        vggt.camera_head = CameraHead(dim_in=2048).to(args.device).eval()
    if vggt.dense_head is None:
        vggt.dense_head = DenseHead(dim_in=2048, patch_size=16).to(args.device).eval()
    state = torch.load(vggt_adapter._resolve_checkpoint_path(), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = vggt.load_state_dict(state, strict=False)
    print(f"[vggt] reloaded explicit heads: missing={len(missing)} unexpected={len(unexpected)}")

    summaries = []
    for local_idx, batch in enumerate(loader):
        dataset_index = int(indices[local_idx])
        sample_dir = output_dir / f"sample_{local_idx:03d}_idx{dataset_index}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        hist = batch.get("geometry_memory_pixel_values")
        if hist is None:
            raise RuntimeError("Batch has no geometry_memory_pixel_values; checkpoint/collator is not geometry-enabled.")
        images = _prepare_vggt_images(_to_device(hist, args.device), args.image_resolution)
        predictions = _run_vggt(vggt, images)
        extrinsic, intrinsic = _decode_pose(predictions)

        predictions_np: dict[str, np.ndarray] = {}
        for key, value in predictions.items():
            if isinstance(value, torch.Tensor):
                arr = value.detach().float().cpu().numpy()
                if arr.shape[0] == 1:
                    arr = arr[0]
                predictions_np[key] = arr
        predictions_np["extrinsic"] = extrinsic
        predictions_np["intrinsic"] = intrinsic
        predictions_np["world_points_from_depth"] = _unproject_depth(predictions_np["depth"], extrinsic, intrinsic)

        np.savez_compressed(sample_dir / "vggt_predictions.npz", **predictions_np)
        _save_depth_contact_sheet(
            predictions_np["depth"],
            predictions_np["depth_conf"],
            predictions_np["images"],
            sample_dir / "depth_contact_sheet.png",
        )
        pose_summary = _save_pose_plot(extrinsic, sample_dir / "camera_pose_3d.png")
        pointcloud_files = _save_pointcloud_outputs(
            predictions_np,
            sample_dir,
            conf_percentile=args.conf_percentile,
            max_points=args.max_points,
        )

        depth = predictions_np["depth"][..., 0]
        conf = predictions_np["depth_conf"]
        token_summary = _token_stats(predictions_np["camera_and_register_tokens"])
        summary = {
            "local_index": local_idx,
            "dataset_index": dataset_index,
            "frames": int(images.shape[1]),
            "image_resolution": int(args.image_resolution),
            "depth": {
                "min": float(np.nanmin(depth)),
                "p50": float(np.nanpercentile(depth, 50)),
                "p95": float(np.nanpercentile(depth, 95)),
                "max": float(np.nanmax(depth)),
            },
            "depth_conf": {
                "min": float(np.nanmin(conf)),
                "p50": float(np.nanpercentile(conf, 50)),
                "p95": float(np.nanpercentile(conf, 95)),
                "max": float(np.nanmax(conf)),
            },
            "pose": pose_summary,
            "camera_and_register_tokens": token_summary,
            "files": {
                "predictions": str(sample_dir / "vggt_predictions.npz"),
                "depth_contact_sheet": str(sample_dir / "depth_contact_sheet.png"),
                "camera_pose_3d": str(sample_dir / "camera_pose_3d.png"),
                **pointcloud_files,
            },
        }
        with (sample_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        summaries.append(summary)
        print(f"[save] sample={local_idx} dataset_index={dataset_index} -> {sample_dir}")

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"[done] wrote {len(summaries)} samples to {output_dir}")


if __name__ == "__main__":
    main()
