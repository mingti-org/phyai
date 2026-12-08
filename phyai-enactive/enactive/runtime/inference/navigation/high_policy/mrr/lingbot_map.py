from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from enactive.core.common.image_processing import resize_uint8_image, to_image_tensor
from enactive.runtime.inference.navigation.high_policy.config import LingBotMapConfig


@dataclass
class LingBotMapOutput:
    world_points: np.ndarray | None = None
    confidence: np.ndarray | None = None
    rgb_frames: np.ndarray | None = None
    camera_extrinsic_w2c: np.ndarray | None = None
    camera_intrinsic: np.ndarray | None = None
    debug: dict | None = None


class LingBotMapBackend:
    """Optional LingBot-Map wrapper used by the high policy.

    It runs reconstruction on a bounded recent-frame window at planner cadence.
    This intentionally stays outside Enactive model internals.
    """

    def __init__(self, config: LingBotMapConfig):
        self.enabled = config.enabled
        self.model_path = config.model_path.strip()
        self.global_max_frames = config.global_max_frames
        self.persistent_kv = config.persistent_kv
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.model_max_frame_num = config.model_max_frame_num
        self.num_scale_frames = config.num_scale_frames
        self.keyframe_interval = config.keyframe_interval
        self.use_sdpa = config.use_sdpa
        self.unproject_world_points = config.unproject_world_points
        self.debug_max_points = config.debug_max_points
        self._model = None
        self._load_error: str | None = None
        self._frame_buffer: list[np.ndarray] = []
        self._processed_frames = 0
        self._stream_pred_chunks: dict[str, list[torch.Tensor]] = {}
        self._stream_rgb_chunks: list[torch.Tensor] = []

    def reset(self) -> None:
        self._frame_buffer.clear()
        self._processed_frames = 0
        self._stream_pred_chunks.clear()
        self._stream_rgb_chunks.clear()
        if self._model is not None and hasattr(self._model, "clean_kv_cache"):
            self._model.clean_kv_cache()

    def reconstruct(self, frames: list[np.ndarray], debug_dir: Path | None = None) -> LingBotMapOutput:
        if not self.enabled:
            return LingBotMapOutput(debug={"enabled": False, "reason": "disabled"})
        if not self.model_path:
            return LingBotMapOutput(debug={"enabled": False, "reason": "mrr.lingbot.model_path is empty"})
        try:
            model = self._load_model()
        except Exception as exc:
            self._load_error = str(exc)
            return LingBotMapOutput(debug={"enabled": False, "reason": self._load_error})

        # The MRR paper builds an online map. Keep an episode frame buffer
        # for artifacts, but in persistent_kv mode only forward newly observed
        # frames so LingBot's aggregator/camera KV cache survives planner calls.
        self._append_new_frames(frames)
        chosen = self._frame_buffer if self.persistent_kv else self._frame_buffer[-self.global_max_frames :]
        if not chosen:
            return LingBotMapOutput(debug={"enabled": False, "reason": "no frames"})

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        if self.persistent_kv:
            pred, rgb_images, stream_debug = self._forward_persistent_kv(
                model=model,
                frames=chosen,
                dtype=dtype,
            )
        else:
            images = self._preprocess_frames(chosen, device=next(model.parameters()).device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                pred = model.inference_streaming(
                    images,
                    num_scale_frames=min(self.num_scale_frames, int(images.shape[0])),
                    keyframe_interval=max(1, self.keyframe_interval),
                    output_device=torch.device("cpu"),
                )
            rgb_images = images.detach().cpu()
            stream_debug = {"mode": "episode_buffer_reconstruction", "new_frames": len(chosen)}
        execution_debug = {
            "map_scope": stream_debug["mode"],
            "persistent_kv": stream_debug["mode"] == "persistent_kv_online",
            "processed_frames": self._processed_frames if self.persistent_kv else len(chosen),
            "buffer_frames": len(self._frame_buffer),
        }
        world_points = pred.get("world_points")
        confidence = pred.get("world_points_conf")
        camera_debug_arrays = {}
        camera_extrinsic_w2c = None
        camera_intrinsic = None
        world_points_source = "pred_world_points"
        if (
            world_points is None
            and self.unproject_world_points
            and pred.get("depth") is not None
            and pred.get("pose_enc") is not None
        ):
            world_points_source = "unprojected_depth_pose"
            from lingbot_map.utils.geometry import unproject_depth_map_to_point_map
            from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

            extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], rgb_images.shape[-2:])
            camera_debug_arrays["extrinsic_w2c"] = extrinsic
            camera_debug_arrays["intrinsic"] = intrinsic
            depth = pred["depth"]
            if torch.is_tensor(depth):
                depth = depth.detach().cpu().float().numpy()
            if torch.is_tensor(extrinsic):
                extrinsic = extrinsic.detach().cpu().float().numpy()
            if torch.is_tensor(intrinsic):
                intrinsic = intrinsic.detach().cpu().float().numpy()
            if depth.ndim == 5 and depth.shape[0] == 1:
                depth = depth[0]
            if extrinsic.ndim == 4 and extrinsic.shape[0] == 1:
                extrinsic = extrinsic[0]
            if intrinsic.ndim == 4 and intrinsic.shape[0] == 1:
                intrinsic = intrinsic[0]
            camera_extrinsic_w2c = extrinsic
            camera_intrinsic = intrinsic
            world_points = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
            confidence = pred.get("depth_conf", confidence)
        if torch.is_tensor(world_points):
            world_points = world_points.detach().cpu().float().numpy()
        if torch.is_tensor(confidence):
            confidence = confidence.detach().cpu().float().numpy()
        if isinstance(world_points, np.ndarray) and world_points.ndim == 5 and world_points.shape[0] == 1:
            world_points = world_points[0]
        if isinstance(confidence, np.ndarray) and confidence.ndim == 4 and confidence.shape[0] == 1:
            confidence = confidence[0]
        rgb_frames = rgb_images.detach().cpu().float().numpy()
        if rgb_frames.ndim == 5 and rgb_frames.shape[0] == 1:
            rgb_frames = rgb_frames[0]
        rgb_frames = np.transpose(rgb_frames, (0, 2, 3, 1))
        rgb_frames = np.clip(rgb_frames * 255.0, 0, 255).astype(np.uint8)
        world_points, confidence, rgb_frames, camera_extrinsic_w2c, camera_intrinsic, pred = self._trim_outputs(
            world_points=world_points,
            confidence=confidence,
            rgb_frames=rgb_frames,
            camera_extrinsic_w2c=camera_extrinsic_w2c,
            camera_intrinsic=camera_intrinsic,
            pred=pred,
        )
        artifact_debug = self._save_debug_artifacts(
            debug_dir=debug_dir,
            pred=pred,
            world_points=world_points,
            confidence=confidence,
            rgb_frames=rgb_frames,
            world_points_source=world_points_source if world_points is not None else "",
            camera_debug_arrays=camera_debug_arrays,
            execution_debug=execution_debug,
        )
        return LingBotMapOutput(
            world_points=world_points,
            confidence=confidence,
            rgb_frames=rgb_frames,
            camera_extrinsic_w2c=camera_extrinsic_w2c,
            camera_intrinsic=camera_intrinsic,
            debug={
                "enabled": True,
                "frames": len(chosen),
                **execution_debug,
                "stream": stream_debug,
                "model_path": self.model_path,
                "world_points_shape": list(world_points.shape) if world_points is not None else None,
                "world_points_source": world_points_source if world_points is not None else "",
                "rgb_frames_shape": list(rgb_frames.shape),
                "unproject_world_points": self.unproject_world_points,
                "pred_keys": sorted(str(k) for k in pred.keys()),
                "artifacts": artifact_debug,
            },
        )

    def _append_new_frames(self, frames: list[np.ndarray]) -> None:
        incoming = [np.asarray(frame, dtype=np.uint8) for frame in frames]
        if not incoming:
            return
        if not self._frame_buffer:
            self._frame_buffer.extend(incoming)
            return
        # The caller normally passes the full episode buffer.  Consecutive
        # Habitat observations can be pixel-identical while still being new
        # timesteps with different poses, so content-based deduplication would
        # freeze LingBot's online map at the first repeated view.
        if len(incoming) > len(self._frame_buffer):
            self._frame_buffer.extend(incoming[len(self._frame_buffer) :])
            return

        max_overlap = min(len(self._frame_buffer), len(incoming))
        overlap = 0
        for k in range(max_overlap, 0, -1):
            if all(np.array_equal(self._frame_buffer[-k + i], incoming[i]) for i in range(k)):
                overlap = k
                break
        for arr in incoming[overlap:]:
            if not self._frame_buffer or not np.array_equal(arr, self._frame_buffer[-1]):
                self._frame_buffer.append(arr)

    def _forward_persistent_kv(
        self,
        *,
        model,
        frames: list[np.ndarray],
        dtype: torch.dtype,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict]:
        device = next(model.parameters()).device
        total = len(frames)
        new_frames = max(0, total - self._processed_frames)
        if new_frames > 0:
            scale_frames = min(self.num_scale_frames, total)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                if self._processed_frames == 0:
                    scale_images = self._preprocess_frames(frames[:scale_frames], device=device)
                    scale_out = model.forward(
                        scale_images,
                        num_frame_for_scale=scale_frames,
                        num_frame_per_block=scale_frames,
                        causal_inference=True,
                    )
                    self._append_stream_output(scale_out, scale_images.detach().cpu())
                    self._processed_frames = scale_frames
                    del scale_out, scale_images

                while self._processed_frames < total:
                    idx = self._processed_frames
                    frame_images = self._preprocess_frames(frames[idx : idx + 1], device=device)
                    is_keyframe = self.keyframe_interval <= 1 or (
                        (idx - scale_frames) % max(1, self.keyframe_interval) == 0
                    )
                    if not is_keyframe and hasattr(model, "_set_skip_append"):
                        model._set_skip_append(True)
                    frame_out = model.forward(
                        frame_images,
                        num_frame_for_scale=scale_frames,
                        num_frame_per_block=1,
                        causal_inference=True,
                    )
                    if not is_keyframe and hasattr(model, "_set_skip_append"):
                        model._set_skip_append(False)
                    self._append_stream_output(frame_out, frame_images.detach().cpu())
                    self._processed_frames += 1
                    del frame_out, frame_images
        pred = {key: torch.cat(chunks, dim=1) for key, chunks in self._stream_pred_chunks.items() if chunks}
        rgb_images = (
            torch.cat(self._stream_rgb_chunks, dim=1) if self._stream_rgb_chunks else torch.empty(1, 0, 3, 1, 1)
        )
        return (
            pred,
            rgb_images,
            {
                "mode": "persistent_kv_online",
                "new_frames": int(new_frames),
                "cached_prediction_frames": int(rgb_images.shape[1]),
            },
        )

    def _append_stream_output(self, pred: dict, images: torch.Tensor) -> None:
        for key in ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf"):
            val = pred.get(key)
            if torch.is_tensor(val):
                self._stream_pred_chunks.setdefault(key, []).append(val.detach().cpu())
        self._stream_rgb_chunks.append(self._normalize_rgb_chunk(images).detach().cpu())

    @staticmethod
    def _normalize_rgb_chunk(images: torch.Tensor) -> torch.Tensor:
        """Return image chunks as [B, T, C, H, W] for streaming concat."""
        if not torch.is_tensor(images):
            raise TypeError(f"expected tensor images, got {type(images)!r}")
        if images.ndim == 4:
            # [T, C, H, W] or [C, H, W] for a single image batch from LingBot.
            if images.shape[0] == 3 and images.shape[1] != 3:
                images = images.unsqueeze(0).unsqueeze(0)
            else:
                images = images.unsqueeze(0)
        if images.ndim != 5:
            raise ValueError(f"unexpected LingBot image tensor shape: {tuple(images.shape)}")
        if images.shape[2] == 3:
            return images.contiguous()
        if images.shape[1] == 3:
            # Some single-frame paths return [B, C, T, H, W].
            return images.permute(0, 2, 1, 3, 4).contiguous()
        raise ValueError(f"cannot identify channel dimension in LingBot image tensor: {tuple(images.shape)}")

    def _preprocess_frames(self, frames: list[np.ndarray], *, device: torch.device) -> torch.Tensor:
        """Run LingBot's crop geometry on the model device, using decoded RGB.

        Matches the original ``load_and_preprocess_images(mode="crop")``:
        patch-aligned height, Pillow bicubic, center crop and white batch pad.
        No file decoding or EXIF conversion is needed for simulator RGB arrays.
        """
        if not frames:
            raise ValueError("LingBot preprocessing requires at least one RGB frame")
        if self.patch_size is None:
            raise RuntimeError("Load the LingBot checkpoint before preprocessing frames")
        images = []
        for frame in frames:
            image = to_image_tensor(frame, device=device).to(torch.uint8)
            height, width = image.shape[-2:]
            resized_height = round(height * (self.image_size / width) / self.patch_size) * self.patch_size
            image = resize_uint8_image(image, (resized_height, self.image_size), interpolation="bicubic")
            image = image.float() / 255.0
            if resized_height > self.image_size:
                top = (resized_height - self.image_size) // 2
                image = image[:, top : top + self.image_size]
            images.append(image)
        height = max(image.shape[-2] for image in images)
        width = max(image.shape[-1] for image in images)
        padded = []
        for image in images:
            dh, dw = height - image.shape[-2], width - image.shape[-1]
            padded.append(torch.nn.functional.pad(image, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=1.0))
        return torch.stack(padded)

    def _trim_outputs(
        self,
        *,
        world_points,
        confidence,
        rgb_frames: np.ndarray,
        camera_extrinsic_w2c,
        camera_intrinsic,
        pred: dict,
    ):
        if rgb_frames.shape[0] <= self.global_max_frames:
            return world_points, confidence, rgb_frames, camera_extrinsic_w2c, camera_intrinsic, pred
        start = rgb_frames.shape[0] - self.global_max_frames
        rgb_frames = rgb_frames[start:]
        if isinstance(world_points, np.ndarray) and world_points.ndim >= 4:
            world_points = world_points[start:]
        if isinstance(confidence, np.ndarray) and confidence.ndim >= 3:
            confidence = confidence[start:]
        if isinstance(camera_extrinsic_w2c, np.ndarray) and camera_extrinsic_w2c.ndim >= 3:
            camera_extrinsic_w2c = camera_extrinsic_w2c[start:]
        if isinstance(camera_intrinsic, np.ndarray) and camera_intrinsic.ndim >= 3:
            camera_intrinsic = camera_intrinsic[start:]
        trimmed_pred = {}
        for key, val in pred.items():
            if torch.is_tensor(val) and val.ndim >= 2 and val.shape[1] > self.global_max_frames:
                trimmed_pred[key] = val[:, -self.global_max_frames :].detach().cpu()
            else:
                trimmed_pred[key] = val
        return world_points, confidence, rgb_frames, camera_extrinsic_w2c, camera_intrinsic, trimmed_pred

    def _save_debug_artifacts(
        self,
        *,
        debug_dir: Path | None,
        pred: dict,
        world_points: np.ndarray | None,
        confidence: np.ndarray | None,
        rgb_frames: np.ndarray | None,
        world_points_source: str,
        execution_debug: dict,
        camera_debug_arrays: dict | None = None,
    ) -> dict:
        if debug_dir is None:
            return {}
        lingbot_dir = debug_dir / "lingbot_map"
        lingbot_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "pred_keys": sorted(str(k) for k in pred.keys()),
            **execution_debug,
            "world_points_shape": list(world_points.shape) if world_points is not None else None,
            "world_points_source": world_points_source,
            "confidence_shape": list(confidence.shape) if isinstance(confidence, np.ndarray) else None,
            "rgb_frames_shape": list(rgb_frames.shape) if isinstance(rgb_frames, np.ndarray) else None,
            "unproject_world_points": self.unproject_world_points,
            "model_path": self.model_path,
        }
        arrays = {}
        for key, val in (camera_debug_arrays or {}).items():
            if torch.is_tensor(val):
                arr = val.detach().cpu().float().numpy()
            elif isinstance(val, np.ndarray):
                arr = val
            else:
                arr = None
            if arr is not None:
                summary[f"{key}_shape"] = list(arr.shape)
                arrays[key] = arr.astype(np.float32)
        for key in ("depth", "depth_conf", "pose_enc"):
            val = pred.get(key)
            if torch.is_tensor(val):
                arr = val.detach().cpu().float().numpy()
            elif isinstance(val, np.ndarray):
                arr = val
            else:
                arr = None
            if arr is not None:
                summary[f"{key}_shape"] = list(arr.shape)
                arrays[key] = arr
        if world_points is not None:
            wp = np.asarray(world_points, dtype=np.float32)
            summary["world_points_min"] = np.nanmin(wp.reshape(-1, wp.shape[-1]), axis=0).astype(float).tolist()
            summary["world_points_max"] = np.nanmax(wp.reshape(-1, wp.shape[-1]), axis=0).astype(float).tolist()
            flat = wp.reshape(-1, wp.shape[-1])
            max_points = self.debug_max_points
            if flat.shape[0] > max_points:
                idx = np.linspace(0, flat.shape[0] - 1, max_points).astype(np.int64)
                flat = flat[idx]
            arrays["world_points_sample"] = flat.astype(np.float32)
            _write_ply(lingbot_dir / "world_points_sample.ply", flat[:, :3])
        if isinstance(confidence, np.ndarray):
            arrays["confidence"] = confidence.astype(np.float32)
        if isinstance(rgb_frames, np.ndarray):
            arrays["rgb_frames"] = rgb_frames.astype(np.uint8)
        if arrays:
            np.savez_compressed(lingbot_dir / "lingbot_outputs.npz", **arrays)
        for key in ("depth", "depth_conf"):
            if key in arrays:
                _save_preview(lingbot_dir / f"{key}_preview.png", arrays[key])
        (lingbot_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "dir": str(lingbot_dir),
            "summary": str(lingbot_dir / "summary.json"),
            "npz": str(lingbot_dir / "lingbot_outputs.npz") if arrays else "",
            "ply": str(lingbot_dir / "world_points_sample.ply") if world_points is not None else "",
        }

    def _load_model(self):
        if self._model is not None:
            return self._model
        checkpoint = torch.load(Path(self.model_path).expanduser(), map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
        patch_size = _checkpoint_patch_size(state, image_size=self.image_size, expected_patch_size=self.patch_size)
        from lingbot_map.models.gct_stream import GCTStream

        model = GCTStream(
            img_size=self.image_size,
            patch_size=patch_size,
            enable_3d_rope=True,
            max_frame_num=self.model_max_frame_num,
            kv_cache_sliding_window=64,
            kv_cache_scale_frames=max(1, self.num_scale_frames),
            kv_cache_cross_frame_special=True,
            kv_cache_include_scale_frames=True,
            use_sdpa=self.use_sdpa,
            camera_num_iterations=1,
        )
        model.load_state_dict(state, strict=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(device).eval()
        self.patch_size = patch_size
        return self._model


def _checkpoint_patch_size(state: Mapping, *, image_size: int, expected_patch_size: int | None) -> int:
    prefix = "aggregator.patch_embed."
    projection = state.get(prefix + "patch_embed.proj.weight") if isinstance(state, Mapping) else None
    if not torch.is_tensor(projection) or projection.ndim != 4 or projection.shape[-2] != projection.shape[-1]:
        raise ValueError("LingBot checkpoint is missing its square patch projection")
    patch_size = projection.shape[-1]
    if patch_size < 1 or (expected_patch_size is not None and expected_patch_size != patch_size):
        raise ValueError(f"mrr.lingbot.patch_size={expected_patch_size} disagrees with checkpoint patch size {patch_size}")
    if image_size % patch_size:
        raise ValueError(f"mrr.lingbot.image_size must be divisible by checkpoint patch size {patch_size}")
    positional = state.get(prefix + "pos_embed")
    if torch.is_tensor(positional):
        grid_size = isqrt(positional.shape[1] - 1)
        if positional.shape[1] != 1 + grid_size**2 or image_size != grid_size * patch_size:
            raise ValueError("mrr.lingbot.image_size disagrees with the checkpoint patch grid")
    return patch_size


def _save_preview(path: Path, arr: np.ndarray) -> None:
    data = np.asarray(arr)
    data = np.squeeze(data)
    if data.ndim == 3:
        data = data[-1]
    elif data.ndim > 3:
        data = data.reshape(-1, *data.shape[-2:])[-1]
    if data.ndim != 2:
        data = data.reshape(1, -1)
    data = np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(np.percentile(data, 2)), float(np.percentile(data, 98))
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((data - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def _write_ply(path: Path, points: np.ndarray) -> None:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for x, y, z in pts:
            f.write(f"{float(x):.6f} {float(y):.6f} {float(z):.6f}\n")
