#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, BatchFeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.modeling.components.fast_tokenizer import load_action_tokenizer  # noqa: E402
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths  # noqa: E402
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds  # noqa: E402
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.checkpoint_runtime import (  # noqa: E402
    resolve_reduce_action_horizon_stats,
    resolve_trajectory_representation,
    resolve_understander_image_size_from_checkpoint,
)
from enactive.core.checkpoint.loading import find_action_tokenizer_config
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.models.common.registry import load_enactive_model  # noqa: E402
from enactive.core.common.video_codec import transcode_mp4_to_h264  # noqa: E402


ACTION_NAMES = {0: "stop", 1: "forward", 2: "turn_left", 3: "turn_right"}


@dataclass(frozen=True)
class Runtime:
    checkpoint: Path
    device: str
    dtype: torch.dtype
    model: Any
    processor: Any
    normalizer: MetadataNormalizer
    trajectory_representation: str
    action_dim: int
    num_waypoints: int
    inject_rel_pose_generator: bool


@dataclass
class StepSample:
    episode_id: str
    instruction: str
    sample_dir: Path
    step_id: int
    act_call_index: int
    metadata: dict[str, Any]
    replay: dict[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_pt(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _safe_name(text: str, fallback: str = "episode") -> str:
    text = str(text or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text, flags=re.UNICODE)
    return text[:120] or fallback


def _instruction(meta: dict[str, Any]) -> str:
    prompt = meta.get("prompt") or {}
    return str(prompt.get("original_instruction") or prompt.get("instruction") or "")


def _step_id(meta: dict[str, Any], sample_dir: Path) -> int:
    if meta.get("step_id") is not None:
        return int(meta["step_id"])
    m = re.search(r"sample_(\d+)", sample_dir.name)
    return int(m.group(1)) if m else 0


def _act_call_index(meta: dict[str, Any], step_id: int) -> int:
    if meta.get("act_call_index") is not None:
        return int(meta["act_call_index"])
    return step_id


def _collect_samples(root: Path, episodes: list[str] | None, latest: int, max_steps: int) -> list[StepSample]:
    rows: list[StepSample] = []
    for meta_path in sorted(root.glob("go2_live_*/enactive_explain/sample_*/metadata.json")):
        sample_dir = meta_path.parent
        replay_path = sample_dir / "replay_inputs.pt"
        if not replay_path.exists():
            continue
        try:
            meta = _load_json(meta_path)
        except Exception as exc:
            print(f"[warn] skip bad metadata {meta_path}: {exc}")
            continue
        episode_id = str(meta.get("episode_id") or sample_dir.parents[1].name)
        instr = _instruction(meta)
        if episodes:
            if episode_id not in episodes and not any(x in episode_id or x in instr for x in episodes):
                continue
        step = _step_id(meta, sample_dir)
        rows.append(
            StepSample(
                episode_id=episode_id,
                instruction=instr,
                sample_dir=sample_dir,
                step_id=step,
                act_call_index=_act_call_index(meta, step),
                metadata=meta,
                replay={},
            )
        )
    rows.sort(key=lambda r: (r.episode_id, r.step_id, str(r.sample_dir)))
    if latest > 0:
        seen: list[str] = []
        for row in rows:
            if row.episode_id not in seen:
                seen.append(row.episode_id)
        keep = set(seen[-latest:])
        rows = [r for r in rows if r.episode_id in keep]
    if max_steps > 0:
        rows = rows[:max_steps]
    return rows


def _to_device_tree(value: Any, device: str, dtype: torch.dtype | None = None) -> Any:
    if torch.is_tensor(value):
        out = value.to(device)
        if dtype is not None and out.is_floating_point():
            out = out.to(dtype=dtype)
        return out
    if isinstance(value, BatchFeature):
        return BatchFeature({k: _to_device_tree(v, device, dtype=dtype) for k, v in value.items()})
    if isinstance(value, dict):
        return {k: _to_device_tree(v, device, dtype=dtype) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_device_tree(v, device, dtype=dtype) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_device_tree(v, device, dtype=dtype) for v in value)
    return value


def _resolve_checkpoint(arg: str) -> Path:
    if arg:
        return Path(arg).expanduser().resolve()
    env = os.getenv("ENACTIVE_SIM_MODEL_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    fallback = Path(
        "output/enactive_ovon_h16_mix_b10_discrete_task_adaptive_sys2_from69000_20260617/checkpoint-210000"
    )
    if fallback.exists():
        return fallback.resolve()
    raise FileNotFoundError("Pass --checkpoint or set ENACTIVE_SIM_MODEL_PATH.")


def _load_runtime(args: argparse.Namespace) -> Runtime:
    checkpoint = _resolve_checkpoint(args.checkpoint)
    device = str(args.device)
    dtype = torch.bfloat16 if "cuda" in device else torch.float32
    print(f"[load] checkpoint={checkpoint}")
    model = load_enactive_model(str(checkpoint), torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained(str(checkpoint), fix_mistral_regex=True)

    visual_memory = resolve_visual_memory_config(checkpoint)
    height, width = resolve_understander_image_size_from_checkpoint(checkpoint)
    if hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=visual_memory,
            num_frames=args.num_understander_frames,
        )
    if hasattr(model, "set_visual_memory_config"):
        model.set_visual_memory_config(visual_memory)
    elif hasattr(model, "config"):
        model.config.visual_memory = visual_memory

    tok_cfg = find_action_tokenizer_config(checkpoint)
    if tok_cfg is not None:
        tok = load_action_tokenizer(str(tok_cfg))
        added = tok.add_tokens_to_tokenizer(processor.tokenizer)
        if added > 0:
            model.understander.resize_token_embeddings(len(processor.tokenizer))
        model.set_action_tokenizer(tok)
        print(f"[load] action tokenizer loaded (+{added})")

    metadata_path = args.metadata or ""
    if not metadata_path:
        metadata_path, _ = find_checkpoint_metadata_paths(str(checkpoint))
    if not metadata_path:
        raise FileNotFoundError(f"No vla_metadata.json near {checkpoint}; pass --metadata.")
    trajectory_representation = args.trajectory_representation or resolve_trajectory_representation(checkpoint)
    normalizer = MetadataNormalizer(
        metadata_path,
        device=device,
        dtype=torch.float64,
        trajectory_representation=trajectory_representation,
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(checkpoint),
    )
    restore_history_action_bounds(model, normalizer, action_dim=args.action_dim)

    if hasattr(model, "set_state_input_mode") and args.state_input_mode:
        model.set_state_input_mode(args.state_input_mode)
    inject_rel_pose_generator = bool(getattr(model.config, "inject_rel_pose_generator", False))
    model.to(device)
    model.eval()
    print(
        "[load] device={device} dtype={dtype} visual_memory={vm} image_size={w}x{h} traj_repr={tr}".format(
            device=device,
            dtype=dtype,
            vm=visual_memory,
            w=width,
            h=height,
            tr=trajectory_representation,
        )
    )
    return Runtime(
        checkpoint=checkpoint,
        device=device,
        dtype=dtype,
        model=model,
        processor=processor,
        normalizer=normalizer,
        trajectory_representation=trajectory_representation,
        action_dim=int(args.action_dim),
        num_waypoints=int(args.num_waypoints),
        inject_rel_pose_generator=inject_rel_pose_generator,
    )


@contextmanager
def _temporary_rng_state(rng_state: dict[str, Any] | None, device: str):
    cpu_now = torch.random.get_rng_state()
    cuda_now = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and "cuda" in device else None
    try:
        if rng_state:
            cpu = rng_state.get("cpu")
            if torch.is_tensor(cpu):
                torch.random.set_rng_state(cpu.detach().cpu())
            cuda = rng_state.get("cuda")
            if cuda is not None and torch.cuda.is_available() and "cuda" in device:
                torch.cuda.set_rng_state_all([x.detach().cpu() for x in cuda])
        yield
    finally:
        torch.random.set_rng_state(cpu_now)
        if cuda_now is not None:
            torch.cuda.set_rng_state_all(cuda_now)


def _clone_inputs(replay: dict[str, Any], rt: Runtime) -> dict[str, Any]:
    raw = replay.get("raw_model_inputs") or {}
    vlm = replay.get("vlm_inputs") or {}
    visual_memory = replay.get("visual_memory_inputs") or {}
    action_input = replay.get("action_input") or raw.get("action_input")
    if not isinstance(action_input, BatchFeature):
        action_input = BatchFeature(action_input or {})
    return {
        "input_ids": raw.get("input_ids", vlm.get("input_ids")),
        "attention_mask": raw.get("attention_mask", vlm.get("attention_mask")),
        "prompt_input_ids": raw.get("prompt_input_ids", vlm.get("input_ids")),
        "prompt_attention_mask": raw.get("prompt_attention_mask", vlm.get("attention_mask")),
        "pixel_values": raw.get("pixel_values", vlm.get("pixel_values")),
        "pixel_values_videos": raw.get("pixel_values_videos", vlm.get("pixel_values_videos")),
        "image_grid_thw": raw.get("image_grid_thw", vlm.get("image_grid_thw")),
        "video_grid_thw": raw.get("video_grid_thw", vlm.get("video_grid_thw")),
        "visual_memory_pixel_values_videos": visual_memory.get("pixel_values_videos"),
        "visual_memory_video_grid_thw": visual_memory.get("video_grid_thw"),
        "visual_memory_pose_delta": replay.get("vm_pose_delta"),
        "visual_memory_frame_gaps": replay.get("vm_frame_gaps"),
        "geometry_token_spans": replay.get("geometry_token_spans"),
        "prompt_geometry_token_spans": replay.get("geometry_token_spans"),
        "generator_images": raw.get("generator_images"),
        "action_input": action_input,
        "past_actions": replay.get("past_actions"),
    }


def _move_inputs(payload: dict[str, Any], rt: Runtime) -> dict[str, Any]:
    out = {}
    for key, value in payload.items():
        if key in {"input_ids", "attention_mask", "prompt_input_ids", "prompt_attention_mask"}:
            out[key] = _to_device_tree(value, rt.device, dtype=None)
        elif key in {"image_grid_thw", "video_grid_thw", "visual_memory_video_grid_thw", "visual_memory_frame_gaps"}:
            out[key] = _to_device_tree(value, rt.device, dtype=None)
        elif key in {"action_input"}:
            out[key] = _to_device_tree(value, rt.device, dtype=rt.dtype)
        elif key in {"past_actions", "visual_memory_pose_delta", "pixel_values", "pixel_values_videos", "visual_memory_pixel_values_videos"}:
            out[key] = _to_device_tree(value, rt.device, dtype=rt.dtype)
        else:
            out[key] = _to_device_tree(value, rt.device, dtype=rt.dtype)
    return out


def _predict(rt: Runtime, replay: dict[str, Any], variant_inputs: dict[str, Any]) -> dict[str, Any]:
    payload = _move_inputs(variant_inputs, rt)
    rng_state = replay.get("rng_state_before_action")
    with torch.no_grad(), _temporary_rng_state(rng_state if isinstance(rng_state, dict) else None, rt.device):
        result = rt.model.get_action(
            input_ids=payload.get("input_ids"),
            attention_mask=payload.get("attention_mask"),
            prompt_input_ids=payload.get("prompt_input_ids"),
            prompt_attention_mask=payload.get("prompt_attention_mask"),
            pixel_values=payload.get("pixel_values"),
            pixel_values_videos=payload.get("pixel_values_videos"),
            image_grid_thw=payload.get("image_grid_thw"),
            video_grid_thw=payload.get("video_grid_thw"),
            visual_memory_pixel_values_videos=payload.get("visual_memory_pixel_values_videos"),
            visual_memory_video_grid_thw=payload.get("visual_memory_video_grid_thw"),
            visual_memory_pose_delta=payload.get("visual_memory_pose_delta"),
            visual_memory_frame_gaps=payload.get("visual_memory_frame_gaps"),
            geometry_token_spans=payload.get("geometry_token_spans"),
            prompt_geometry_token_spans=payload.get("prompt_geometry_token_spans"),
            generator_images=payload.get("generator_images"),
            action_input=payload.get("action_input"),
            generator_state=None,
            understander_state=None,
            num_inference_steps=4,
            action_dim=rt.action_dim,
            inject_rel_pose_generator=rt.inject_rel_pose_generator,
            normalizer=rt.normalizer,
            past_actions=payload.get("past_actions"),
            generator_prompt_only=True,
            infer_generate=False,
        )
    return result


def _action_pred(result: dict[str, Any], action_dim: int) -> torch.Tensor:
    pred = result.get("action_pred")
    if pred is None:
        pred = result.get("action_pred_full")
    if pred is None:
        raise RuntimeError("model result has no action_pred")
    return pred[..., :action_dim].detach().cpu()


def _denorm_traj(rt: Runtime, action_pred: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    action = action_pred[..., : rt.action_dim].to(device=rt.device, dtype=torch.float64)
    denorm = rt.normalizer.denormalize_action_pred(action)[0].detach().float().cpu().numpy()
    denorm_short = denorm[: rt.num_waypoints]
    if rt.trajectory_representation == "chunk_anchor":
        traj = denorm
        traj_short = denorm_short
    else:
        base = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        traj = relative_action_to_trajectory(base, denorm, degree=True)
        traj_short = relative_action_to_trajectory(base, denorm_short, degree=True)
    return traj, np.concatenate([np.zeros((1, 4), dtype=np.float32), traj_short], axis=0)


def _pred_action_name(result: dict[str, Any]) -> str:
    pred = result.get("discrete_action_pred")
    if torch.is_tensor(pred) and pred.numel():
        val = int(pred.detach().cpu().reshape(-1)[0].item())
        return ACTION_NAMES.get(val, str(val))
    return "unknown"


def _trajectory_delta_metrics(rt: Runtime, result: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | str]:
    pred = _action_pred(result, rt.action_dim)
    base = _action_pred(baseline, rt.action_dim)
    traj, short = _denorm_traj(rt, pred)
    base_traj, base_short = _denorm_traj(rt, base)
    n = min(len(traj), len(base_traj))
    n_short = min(len(short), len(base_short))
    endpoint = short[-1]
    base_endpoint = base_short[-1]
    delta_endpoint = endpoint - base_endpoint
    ade = float(np.linalg.norm(traj[:n, :2] - base_traj[:n, :2], axis=1).mean()) if n else 0.0
    short_ade = float(np.linalg.norm(short[:n_short, :2] - base_short[:n_short, :2], axis=1).mean()) if n_short else 0.0
    action_l2 = float(torch.linalg.norm(pred.float() - base.float()).item())
    return {
        "endpoint_x": float(endpoint[0]),
        "endpoint_y": float(endpoint[1]),
        "endpoint_yaw_deg": float(endpoint[3]),
        "endpoint_dist": float(np.linalg.norm(endpoint[:2])),
        "delta_endpoint_x": float(delta_endpoint[0]),
        "delta_endpoint_y": float(delta_endpoint[1]),
        "delta_endpoint_xy_l2": float(np.linalg.norm(delta_endpoint[:2])),
        "delta_endpoint_yaw_deg": float(delta_endpoint[3]),
        "traj_xy_ade": ade,
        "short_traj_xy_ade": short_ade,
        "action_norm_l2": action_l2,
        "pred_action": _pred_action_name(result),
        "baseline_action": _pred_action_name(baseline),
        "discrete_flipped": str(_pred_action_name(result) != _pred_action_name(baseline)),
    }


def _video_grid(replay: dict[str, Any]) -> tuple[int, int, int, int]:
    vm = replay.get("visual_memory_inputs") or {}
    grid = vm.get("video_grid_thw")
    if torch.is_tensor(grid) and grid.numel() >= 3:
        t, h, w = [int(x) for x in grid[0].detach().cpu().tolist()[:3]]
    else:
        pix = vm.get("pixel_values_videos")
        t = int((replay.get("vm_pose_delta").shape[1] if torch.is_tensor(replay.get("vm_pose_delta")) else 1))
        h, w = 16, 30
        if torch.is_tensor(pix):
            t = max(1, int(pix.shape[0] // max(1, h * w)))
    return t, h, w, h * w


def _ablate_frame(inputs: dict[str, Any], frame_idx: int, mode: str, replay: dict[str, Any]) -> dict[str, Any]:
    out = dict(inputs)
    pix = inputs.get("visual_memory_pixel_values_videos")
    if not torch.is_tensor(pix):
        return out
    t, _h, _w, tokens_per_frame = _video_grid(replay)
    frame_idx = int(max(0, min(t - 1, frame_idx)))
    mod = pix.clone()
    s = frame_idx * tokens_per_frame
    e = s + tokens_per_frame
    if mode == "zero":
        mod[s:e] = 0
    elif mode == "mean":
        mod[s:e] = pix.mean(dim=0, keepdim=True)
    else:
        mod[s:e] = 0
    out["visual_memory_pixel_values_videos"] = mod
    return out


def _ablate_patch(
    inputs: dict[str, Any],
    frame_idx: int,
    row: int,
    col: int,
    grid_n: int,
    mode: str,
    replay: dict[str, Any],
) -> dict[str, Any]:
    out = dict(inputs)
    pix = inputs.get("visual_memory_pixel_values_videos")
    if not torch.is_tensor(pix):
        return out
    t, h, w, tokens_per_frame = _video_grid(replay)
    frame_idx = int(max(0, min(t - 1, frame_idx)))
    y0 = int(round(row * h / grid_n))
    y1 = int(round((row + 1) * h / grid_n))
    x0 = int(round(col * w / grid_n))
    x1 = int(round((col + 1) * w / grid_n))
    idxs = []
    base = frame_idx * tokens_per_frame
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            idxs.append(base + yy * w + xx)
    mod = pix.clone()
    if not idxs:
        return out
    if mode == "zero":
        mod[idxs] = 0
    elif mode == "mean":
        mod[idxs] = pix.mean(dim=0, keepdim=True)
    else:
        mod[idxs] = 0
    out["visual_memory_pixel_values_videos"] = mod
    return out


def _ablate_merged_token(
    inputs: dict[str, Any],
    frame_idx: int,
    token_row: int,
    token_col: int,
    merge_size: int,
    mode: str,
    replay: dict[str, Any],
) -> dict[str, Any]:
    out = dict(inputs)
    pix = inputs.get("visual_memory_pixel_values_videos")
    if not torch.is_tensor(pix):
        return out
    t, h, w, tokens_per_frame = _video_grid(replay)
    frame_idx = int(max(0, min(t - 1, frame_idx)))
    merge = max(1, int(merge_size))
    gh = max(1, h // merge)
    gw = max(1, w // merge)
    token_row = int(max(0, min(gh - 1, token_row)))
    token_col = int(max(0, min(gw - 1, token_col)))
    y0 = token_row * merge
    y1 = min(h, (token_row + 1) * merge)
    x0 = token_col * merge
    x1 = min(w, (token_col + 1) * merge)
    idxs = []
    base = frame_idx * tokens_per_frame
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            idxs.append(base + yy * w + xx)
    mod = pix.clone()
    if not idxs:
        return out
    if mode == "zero":
        mod[idxs] = 0
    elif mode == "mean":
        mod[idxs] = pix.mean(dim=0, keepdim=True)
    else:
        mod[idxs] = 0
    out["visual_memory_pixel_values_videos"] = mod
    return out


def _frame_paths(sample_dir: Path) -> list[Path]:
    return sorted((sample_dir / "frames").glob("understander_*.jpg"))


def _raw_frame_span(video_frame_idx: int, video_t: int, raw_count: int) -> tuple[int, int]:
    if raw_count <= 0:
        return (0, 0)
    if video_t <= 0:
        video_t = raw_count
    start = int(math.floor(video_frame_idx * raw_count / video_t))
    end = int(math.ceil((video_frame_idx + 1) * raw_count / video_t)) - 1
    start = max(0, min(raw_count - 1, start))
    end = max(start, min(raw_count - 1, end))
    return start, end


def _representative_frame(frame_paths: list[Path], video_frame_idx: int, video_t: int) -> tuple[Path | None, tuple[int, int]]:
    if not frame_paths:
        return None, (0, 0)
    span = _raw_frame_span(video_frame_idx, video_t, len(frame_paths))
    return frame_paths[span[1]], span


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    paths = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    lo = float(np.percentile(arr[finite], 5))
    hi = float(np.percentile(arr[finite], 95))
    if hi <= lo:
        hi = float(np.max(arr[finite]))
        lo = float(np.min(arr[finite]))
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _overlay_heat(img: Image.Image, heat: np.ndarray, alpha: float = 0.48) -> Image.Image:
    base = np.asarray(img.convert("RGB"))
    h, w = base.shape[:2]
    heat_u8 = (_normalize(heat) * 255).astype(np.uint8)
    big = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    color = cv2.applyColorMap(big, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    over = (base * (1.0 - alpha) + color * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(over)


def _write_patch_heatmaps(sample: StepSample, patch_rows: list[dict[str, Any]], out_dir: Path, grid_n: int, video_t: int) -> list[str]:
    frame_paths = _frame_paths(sample.sample_dir)
    if not frame_paths or not patch_rows:
        return []
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in patch_rows:
        by_frame.setdefault(int(row["frame_idx"]), []).append(row)
    outputs = []
    for frame_idx, rows in sorted(by_frame.items()):
        heat = np.zeros((grid_n, grid_n), dtype=np.float32)
        for row in rows:
            heat[int(row["patch_row"]), int(row["patch_col"])] = float(row["delta_endpoint_xy_l2"])
        source_path, raw_span = _representative_frame(frame_paths, frame_idx, video_t)
        img = Image.open(source_path).convert("RGB") if source_path is not None else Image.new("RGB", (480, 270), (20, 20, 20))
        over = _overlay_heat(img, heat)
        draw = ImageDraw.Draw(over)
        font = _load_font(15, bold=True)
        draw.rectangle([0, 0, 290, 54], fill=(0, 0, 0))
        draw.text((8, 6), f"visual memory patch ablation f{frame_idx}", fill=(255, 255, 255), font=font)
        draw.text((8, 28), f"raw frames {raw_span[0]}-{raw_span[1]}; color=endpoint delta", fill=(255, 255, 255), font=_load_font(13))
        path = out_dir / f"step_{sample.step_id:05d}_vm_patch_f{frame_idx:02d}_heatmap.jpg"
        over.save(path, quality=92)
        outputs.append(str(path))
    return outputs


def _write_token_heatmaps(sample: StepSample, token_rows: list[dict[str, Any]], out_dir: Path, video_t: int) -> list[str]:
    frame_paths = _frame_paths(sample.sample_dir)
    if not frame_paths or not token_rows:
        return []
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for row in token_rows:
        by_frame.setdefault(int(row["frame_idx"]), []).append(row)
    outputs = []
    for frame_idx, rows in sorted(by_frame.items()):
        gh = max(int(row.get("merged_grid_h", 0)) for row in rows)
        gw = max(int(row.get("merged_grid_w", 0)) for row in rows)
        if gh <= 0 or gw <= 0:
            continue
        heat = np.zeros((gh, gw), dtype=np.float32)
        for row in rows:
            heat[int(row["token_row"]), int(row["token_col"])] = float(row["delta_endpoint_xy_l2"])
        source_path, raw_span = _representative_frame(frame_paths, frame_idx, video_t)
        img = Image.open(source_path).convert("RGB") if source_path is not None else Image.new("RGB", (480, 270), (20, 20, 20))
        over = _overlay_heat(img, heat)
        draw = ImageDraw.Draw(over)
        font = _load_font(15, bold=True)
        draw.rectangle([0, 0, 330, 54], fill=(0, 0, 0))
        draw.text((8, 6), f"visual memory token ablation f{frame_idx}", fill=(255, 255, 255), font=font)
        draw.text((8, 28), f"raw {raw_span[0]}-{raw_span[1]} grid={gh}x{gw}; color=endpoint delta", fill=(255, 255, 255), font=_load_font(13))
        path = out_dir / f"step_{sample.step_id:05d}_vm_token_f{frame_idx:02d}_heatmap.jpg"
        over.save(path, quality=92)
        outputs.append(str(path))
    return outputs


def _write_frame_bar(sample: StepSample, frame_rows: list[dict[str, Any]], out_path: Path, video_t: int) -> None:
    frame_paths = _frame_paths(sample.sample_dir)
    if not frame_rows:
        return
    thumbs = []
    font = _load_font(13)
    for row in sorted(frame_rows, key=lambda r: int(r["frame_idx"])):
        frame_idx = int(row["frame_idx"])
        src, raw_span = _representative_frame(frame_paths, frame_idx, video_t)
        img = Image.open(src).convert("RGB") if src else Image.new("RGB", (480, 270), (20, 20, 20))
        img = img.resize((192, 108))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 192, 42], fill=(0, 0, 0))
        draw.text((5, 4), f"f{frame_idx} raw{raw_span[0]}-{raw_span[1]} dxy={row['delta_endpoint_xy_l2']:.3f}", fill=(255, 255, 255), font=font)
        draw.text((5, 21), f"dyaw={row['delta_endpoint_yaw_deg']:.1f}", fill=(255, 255, 255), font=font)
        thumbs.append(img)
    cols = min(5, max(1, len(thumbs)))
    rows_n = int(math.ceil(len(thumbs) / cols))
    canvas = Image.new("RGB", (cols * 192, rows_n * 108), (18, 18, 18))
    for i, img in enumerate(thumbs):
        canvas.paste(img, ((i % cols) * 192, (i // cols) * 108))
    canvas.save(out_path, quality=92)


def _run_step(rt: Runtime, sample: StepSample, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    replay = _load_pt(sample.sample_dir / "replay_inputs.pt")
    sample.replay = replay
    base_inputs = _clone_inputs(replay, rt)
    baseline = _predict(rt, replay, base_inputs)
    saved_pred_path = sample.sample_dir / "action_pred.pt"
    baseline_metrics = _trajectory_delta_metrics(rt, baseline, baseline)
    if saved_pred_path.exists():
        saved = {"action_pred": _load_pt(saved_pred_path)}
        try:
            saved_cmp = _trajectory_delta_metrics(rt, saved, baseline)
            baseline_metrics["replay_vs_saved_endpoint_xy_l2"] = saved_cmp["delta_endpoint_xy_l2"]
            baseline_metrics["replay_vs_saved_yaw_delta_deg"] = saved_cmp["delta_endpoint_yaw_deg"]
        except Exception:
            pass

    t, h, w, _tokens_per_frame = _video_grid(replay)
    frame_rows = []
    for frame_idx in range(t):
        variant = _ablate_frame(base_inputs, frame_idx, args.ablation_mode, replay)
        result = _predict(rt, replay, variant)
        row = {
            "variant": "frame",
            "frame_idx": frame_idx,
            **_trajectory_delta_metrics(rt, result, baseline),
        }
        frame_rows.append(row)

    patch_rows = []
    patch_frames = _parse_patch_frames(args.patch_frames, t)
    for frame_idx in patch_frames:
        for rr in range(args.patch_grid):
            for cc in range(args.patch_grid):
                variant = _ablate_patch(base_inputs, frame_idx, rr, cc, args.patch_grid, args.ablation_mode, replay)
                result = _predict(rt, replay, variant)
                patch_rows.append(
                    {
                        "variant": "patch",
                        "frame_idx": frame_idx,
                        "patch_row": rr,
                        "patch_col": cc,
                        "raw_grid_h": h,
                        "raw_grid_w": w,
                        **_trajectory_delta_metrics(rt, result, baseline),
                    }
                )

    token_rows = []
    token_frames = _parse_patch_frames(args.token_frames, t) if args.token_frames else []
    merge = max(1, int(args.spatial_merge_size))
    merged_h = max(1, h // merge)
    merged_w = max(1, w // merge)
    if token_frames:
        for frame_idx in token_frames:
            for rr in range(merged_h):
                for cc in range(merged_w):
                    variant = _ablate_merged_token(base_inputs, frame_idx, rr, cc, merge, args.ablation_mode, replay)
                    result = _predict(rt, replay, variant)
                    token_rows.append(
                        {
                            "variant": "merged_token",
                            "frame_idx": frame_idx,
                            "token_row": rr,
                            "token_col": cc,
                            "raw_grid_h": h,
                            "raw_grid_w": w,
                            "spatial_merge_size": merge,
                            "merged_grid_h": merged_h,
                            "merged_grid_w": merged_w,
                            **_trajectory_delta_metrics(rt, result, baseline),
                        }
                    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / f"step_{sample.step_id:05d}_visual_memory_ablation.json", {
        "episode_id": sample.episode_id,
        "instruction": sample.instruction,
        "step_id": sample.step_id,
        "sample_dir": str(sample.sample_dir),
        "video_grid_thw": [t, h, w],
        "ablation_mode": args.ablation_mode,
        "baseline": baseline_metrics,
        "frame_ablation": frame_rows,
        "patch_ablation": patch_rows,
        "token_ablation": token_rows,
    })
    _write_csv(out_dir / f"step_{sample.step_id:05d}_visual_memory_frame_ablation.csv", frame_rows)
    _write_csv(out_dir / f"step_{sample.step_id:05d}_visual_memory_patch_ablation.csv", patch_rows)
    _write_csv(out_dir / f"step_{sample.step_id:05d}_visual_memory_token_ablation.csv", token_rows)
    heatmaps = _write_patch_heatmaps(sample, patch_rows, out_dir, args.patch_grid, t)
    token_heatmaps = _write_token_heatmaps(sample, token_rows, out_dir, t)
    _write_frame_bar(sample, frame_rows, out_dir / f"step_{sample.step_id:05d}_vm_frame_ablation.jpg", t)
    return {
        "episode_id": sample.episode_id,
        "instruction": sample.instruction,
        "step_id": sample.step_id,
        "video_grid_thw": [t, h, w],
        "baseline": baseline_metrics,
        "frame_ablation": frame_rows,
        "patch_ablation": patch_rows,
        "token_ablation": token_rows,
        "heatmaps": heatmaps,
        "token_heatmaps": token_heatmaps,
    }


def _parse_patch_frames(spec: str, t: int) -> list[int]:
    spec = str(spec or "current").strip().lower()
    if spec in {"all", "*"}:
        return list(range(t))
    if spec in {"current", "last", ""}:
        return [max(0, t - 1)]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = t - 1 if part in {"current", "last"} else int(part)
        if idx < 0:
            idx = t + idx
        if 0 <= idx < t:
            out.append(idx)
    return sorted(set(out)) or [max(0, t - 1)]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    for row in rows[1:]:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _episode_dir(out_root: Path, sample: StepSample) -> Path:
    return out_root / f"{sample.episode_id}_{_safe_name(sample.instruction, 'no_instruction')}"


def _write_episode_summary(ep_out: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame_items = []
    patch_items = []
    token_items = []
    for row in rows:
        for item in row.get("frame_ablation", []):
            frame_items.append({"step_id": row["step_id"], **item})
        for item in row.get("patch_ablation", []):
            patch_items.append({"step_id": row["step_id"], **item})
        for item in row.get("token_ablation", []):
            token_items.append({"step_id": row["step_id"], **item})
    _write_csv(ep_out / "visual_memory_frame_ablation_all.csv", frame_items)
    _write_csv(ep_out / "visual_memory_patch_ablation_all.csv", patch_items)
    _write_csv(ep_out / "visual_memory_token_ablation_all.csv", token_items)
    top_frames = sorted(frame_items, key=lambda r: float(r["delta_endpoint_xy_l2"]), reverse=True)[:12]
    top_patches = sorted(patch_items, key=lambda r: float(r["delta_endpoint_xy_l2"]), reverse=True)[:12]
    top_tokens = sorted(token_items, key=lambda r: float(r["delta_endpoint_xy_l2"]), reverse=True)[:12]
    summary = {
        "steps": len(rows),
        "top_frame_ablation_by_endpoint_xy": top_frames,
        "top_patch_ablation_by_endpoint_xy": top_patches,
        "top_token_ablation_by_endpoint_xy": top_tokens,
        "mean_frame_endpoint_xy_delta": float(np.mean([float(x["delta_endpoint_xy_l2"]) for x in frame_items])) if frame_items else 0.0,
        "mean_patch_endpoint_xy_delta": float(np.mean([float(x["delta_endpoint_xy_l2"]) for x in patch_items])) if patch_items else 0.0,
        "mean_token_endpoint_xy_delta": float(np.mean([float(x["delta_endpoint_xy_l2"]) for x in token_items])) if token_items else 0.0,
    }
    _write_json(ep_out / "visual_memory_ablation_summary.json", summary)
    lines = [
        "# Visual Memory Ablation",
        "",
        f"- steps: {summary['steps']}",
        f"- mean frame endpoint XY delta: {summary['mean_frame_endpoint_xy_delta']:.4f}m",
        f"- mean patch endpoint XY delta: {summary['mean_patch_endpoint_xy_delta']:.4f}m",
        f"- mean token endpoint XY delta: {summary['mean_token_endpoint_xy_delta']:.4f}m",
        "",
        "## Top Frames",
        "",
    ]
    for item in top_frames[:8]:
        lines.append(
            "- step={step_id} frame={frame_idx} dxy={delta_endpoint_xy_l2:.4f} "
            "dyaw={delta_endpoint_yaw_deg:.1f} action={baseline_action}->{pred_action}".format(**item)
        )
    lines.extend(["", "## Top Patches", ""])
    for item in top_patches[:8]:
            lines.append(
                "- step={step_id} frame={frame_idx} patch=({patch_row},{patch_col}) dxy={delta_endpoint_xy_l2:.4f} "
                "dyaw={delta_endpoint_yaw_deg:.1f} action={baseline_action}->{pred_action}".format(**item)
            )
    lines.extend(["", "## Top Merged Tokens", ""])
    if top_tokens:
        for item in top_tokens[:8]:
            lines.append(
                "- step={step_id} frame={frame_idx} token=({token_row},{token_col}) dxy={delta_endpoint_xy_l2:.4f} "
                "dyaw={delta_endpoint_yaw_deg:.1f} action={baseline_action}->{pred_action}".format(**item)
            )
    else:
        lines.append("- Token ablation was not enabled for this run.")
    (ep_out / "VISUAL_MEMORY_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _make_episode_video(ep_out: Path, rows: list[dict[str, Any]]) -> None:
    frames = []
    font = _load_font(16, bold=True)
    small = _load_font(13)
    for row in rows:
        step = int(row["step_id"])
        frame_img_path = ep_out / "steps" / f"step_{step:05d}" / f"step_{step:05d}_vm_frame_ablation.jpg"
        heatmaps = [Path(p) for p in (row.get("token_heatmaps") or row.get("heatmaps") or [])]
        left = Image.open(frame_img_path).convert("RGB") if frame_img_path.exists() else Image.new("RGB", (960, 216), (20, 20, 20))
        left = left.resize((720, 162))
        right = Image.open(heatmaps[-1]).convert("RGB") if heatmaps else Image.new("RGB", (480, 270), (20, 20, 20))
        right = right.resize((480, 270))
        canvas = Image.new("RGB", (1200, 360), (248, 248, 246))
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 18), f"step {step} visual-memory ablation", fill=(25, 25, 25), font=font)
        draw.text((24, 45), "left: frame ablation endpoint delta; right: patch ablation heatmap", fill=(80, 80, 80), font=small)
        canvas.paste(left, (24, 86))
        canvas.paste(right, (720, 72))
        frames.append(canvas)
    if not frames:
        return
    out = ep_out / "visual_memory_ablation_video.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 1.5, frames[0].size)
    if writer.isOpened():
        for frame in frames:
            writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
        writer.release()
        transcode_mp4_to_h264(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal visual-memory frame/patch ablation from realworld replay dumps.")
    parser.add_argument("--root", type=Path, default=Path("output/live_go2_server"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/realworld/analysis/realworld_go2_visual_memory_ablation_20260702"))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--metadata", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", nargs="*", default=None)
    parser.add_argument("--latest", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--num-understander-frames", type=int, default=10)
    parser.add_argument("--action-dim", type=int, default=4)
    parser.add_argument("--num-waypoints", type=int, default=8)
    parser.add_argument("--trajectory-representation", default="")
    parser.add_argument("--state-input-mode", default="")
    parser.add_argument("--ablation-mode", choices=("zero", "mean"), default="zero")
    parser.add_argument("--patch-grid", type=int, default=4)
    parser.add_argument("--patch-frames", default="current", help="current/all or comma-separated frame indices.")
    parser.add_argument("--token-frames", default="", help="Enable merged-token ablation on current/all or comma-separated frame indices.")
    parser.add_argument("--spatial-merge-size", type=int, default=2)
    args = parser.parse_args()

    rt = _load_runtime(args)
    samples = _collect_samples(args.root.resolve(), args.episodes, args.latest, args.max_steps)
    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[info] samples={len(samples)} output={out_root}")

    by_episode: dict[str, list[dict[str, Any]]] = {}
    all_rows = []
    for i, sample in enumerate(samples):
        ep_out = _episode_dir(out_root, sample)
        step_out = ep_out / "steps" / f"step_{sample.step_id:05d}"
        print(f"[{i+1}/{len(samples)}] {sample.episode_id} step={sample.step_id} instr={sample.instruction}")
        try:
            row = _run_step(rt, sample, args, step_out)
        except Exception as exc:
            print(f"[warn] failed {sample.sample_dir}: {exc}")
            row = {
                "episode_id": sample.episode_id,
                "instruction": sample.instruction,
                "step_id": sample.step_id,
                "sample_dir": str(sample.sample_dir),
                "error": repr(exc),
            }
        by_episode.setdefault(sample.episode_id, []).append(row)
        all_rows.append(row)

    summaries = []
    for episode_id, rows in by_episode.items():
        sample0 = next(s for s in samples if s.episode_id == episode_id)
        ep_out = _episode_dir(out_root, sample0)
        ep_out.mkdir(parents=True, exist_ok=True)
        summary = _write_episode_summary(ep_out, rows)
        summary["episode_id"] = episode_id
        summary["instruction"] = sample0.instruction
        summary["analysis_dir"] = str(ep_out)
        summaries.append(summary)
        _make_episode_video(ep_out, rows)

    _write_json(out_root / "visual_memory_ablation_steps.json", all_rows)
    _write_json(out_root / "summary.json", summaries)
    lines = ["# Go2 Visual Memory Ablation", ""]
    for summary in summaries:
        rel = Path(summary["analysis_dir"]).name
        lines.append(
            f"- [{summary['episode_id']}]({rel}/VISUAL_MEMORY_ABLATION.md): "
            f"steps={summary['steps']} mean_frame_dxy={summary['mean_frame_endpoint_xy_delta']:.4f} "
            f"mean_patch_dxy={summary['mean_patch_endpoint_xy_delta']:.4f}"
        )
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] {out_root}")


if __name__ == "__main__":
    main()
