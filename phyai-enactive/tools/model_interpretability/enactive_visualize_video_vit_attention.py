#!/usr/bin/env python3
"""Visualize video_vit temporal attention on navigation frames.

The current video_vit design inserts a temporal ViT attention block every few
Qwen vision layers. For ``joint_causal_replace`` checkpoints, that block
replaces the original spatial attention on those layers: a query patch in the
current frame can attend to every patch in the current and past frames.

This script computes attention from current-frame query patches to all video
memory key patches, then renders:

  * frame-wise attention heatmaps overlaid on the original 10 input frames;
  * a frame-to-frame matrix: current-frame queries -> key frames;
  * a JSON summary with cross-frame mass and top attended patches.

It intentionally does not hook or store the full [T*S, T*S] attention tensor.
Instead it reuses the trained q/k weights and computes the needed query chunks
directly, which keeps memory bounded while matching the model's temporal block.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from transformers import BatchFeature
from enactive.runtime.inference.common.image_utils import to_pil_safe as _to_pil_safe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools/model_interpretability"))

from enactive_analyze_eval_attention import (  # noqa: E402
    compute_trajectory_metrics,
    load_eval_dataloader,
    load_model,
    resolve_metadata_path,
)
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.components.visual_memory.temporal_vit import (  # noqa: E402
    TemporalVitConfig,
    _apply_qwen_vision_rotary,
    _slice_position_embeddings,
    _temporal_input_for_sample,
    build_block_causal_additive_mask,
)
from sample_sources import select_eval_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize video_vit temporal attention")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__seg_ce_r2r_rxr_plus_minti_all__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="", help="Optional single dataset path override")
    p.add_argument("--eval_data_config", default="", help="Optional dataset config override with --eval_dataset_path")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--sample_ids", default="", help="Comma-separated dataset indices")
    p.add_argument("--num_samples", type=int, default=2)
    p.add_argument(
        "--layers",
        default="",
        help="Comma-separated ViT layer indices. Empty means all video_vit temporal layers.",
    )
    p.add_argument("--query_frame", default="current", help="'current' or a 0-based frame index")
    p.add_argument("--top_queries", type=int, default=32, help="Number of current-frame query patches to average")
    p.add_argument("--top_patches", type=int, default=12, help="Number of key patches listed in JSON")
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/video_vit_attention"),
    )
    return p.parse_args()


def _visual_module(model):
    core = getattr(model.understander, "model", model.understander)
    visual = getattr(core, "visual", None)
    if visual is None:
        visual = getattr(model.understander, "visual", None)
    if visual is None:
        raise AttributeError("Qwen visual module not found")
    return visual


def _visual_memory_host(model):
    runtime = getattr(model, "understander_runtime", None)
    host = getattr(runtime, "visual_memory_host", None)
    if host is None:
        raise AttributeError("model.understander_runtime.visual_memory_host not found")
    return host


def _temporal_config(model) -> TemporalVitConfig:
    cfg = getattr(getattr(model, "config", None), "visual_memory", {}) or {}
    return TemporalVitConfig(
        temporal_attention_every=max(1, int(cfg.get("temporal_attention_every", 4))),
        temporal_causal=bool(cfg.get("temporal_causal", True)),
        temporal_pos_embed=str(cfg.get("temporal_pos_embed", "fixed_sinusoidal_zero_current")),
        pose_dim=int(cfg.get("pose_dim", 4)),
        temporal_norm_attr="temporal_norm1",
        temporal_attn_mode=str(cfg.get("temporal_attn_mode", "same_patch")),
        cross_frame_bias_start=float(cfg.get("cross_frame_bias_start", -10.0)),
        cross_frame_bias_hold_steps=int(cfg.get("cross_frame_bias_hold_steps", 1500)),
        cross_frame_bias_warmup_steps=int(cfg.get("cross_frame_bias_warmup_steps", 2500)),
    )


def _temporal_layers(visual, config: TemporalVitConfig, explicit: str) -> list[int]:
    if explicit.strip():
        return [int(x) for x in explicit.split(",") if x.strip()]
    return [
        idx
        for idx, block in enumerate(getattr(visual, "blocks", []))
        if config.uses_temporal_attention(idx) and hasattr(block, "temporal_attn")
    ]


def _grid_after_merge(grid_thw: torch.Tensor, spatial_merge_size: int) -> tuple[int, int, int]:
    t, h, w = [int(x) for x in grid_thw[0].tolist()]
    merge = int(spatial_merge_size)
    return t, h // merge, w // merge


def _select_query_indices(attn_to_keys: torch.Tensor, query_frame: int, top_queries: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select current-frame query patches with largest cross-frame mass."""
    T, S = attn_to_keys.shape[0], attn_to_keys.shape[1]
    q = attn_to_keys[query_frame]  # [S, T, S]
    if T > 1:
        cross_mass = q[:, :query_frame, :].sum(dim=(1, 2))
    else:
        cross_mass = q.sum(dim=(1, 2))
    if int(top_queries) <= 0 or int(top_queries) >= S:
        idx = torch.arange(S, device=attn_to_keys.device)
    else:
        idx = torch.topk(cross_mass, k=int(top_queries)).indices
    return idx, cross_mass


def _top_patches(frame_maps: np.ndarray, top_n: int) -> list[dict[str, Any]]:
    rows = []
    T, H, W = frame_maps.shape
    flat = frame_maps.reshape(-1)
    order = np.argsort(flat)[::-1][: max(0, int(top_n))]
    for rank, flat_idx in enumerate(order, start=1):
        f = int(flat_idx // (H * W))
        rem = int(flat_idx % (H * W))
        r = int(rem // W)
        c = int(rem % W)
        rows.append({"rank": rank, "frame": f, "row": r, "col": c, "attention": float(flat[flat_idx])})
    return rows


def _expand_temporal_maps_to_raw_frames(
    frame_maps: np.ndarray,
    frame_mass: np.ndarray,
    num_raw_frames: int,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Repeat each temporal attention map over the raw frames it represents."""
    temporal_steps = int(frame_maps.shape[0])
    if num_raw_frames == temporal_steps:
        return frame_maps, frame_mass, [[i] for i in range(temporal_steps)]
    if num_raw_frames <= 0 or temporal_steps <= 0:
        return frame_maps, frame_mass, []

    groups: list[list[int]] = []
    expanded_maps = []
    expanded_mass = []
    for t in range(temporal_steps):
        start = int(round(t * num_raw_frames / temporal_steps))
        end = int(round((t + 1) * num_raw_frames / temporal_steps))
        end = max(end, start + 1)
        raw_idxs = list(range(start, min(end, num_raw_frames)))
        if not raw_idxs:
            raw_idxs = [min(num_raw_frames - 1, start)]
        groups.append(raw_idxs)
        for _ in raw_idxs:
            expanded_maps.append(frame_maps[t])
            expanded_mass.append(float(frame_mass[t]) / max(1, len(raw_idxs)))
    return np.stack(expanded_maps, axis=0), np.asarray(expanded_mass, dtype=np.float32), groups


def _compute_temporal_attention(
    block,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    position_embeddings,
    *,
    sample_idx: int,
    sample_offset: int,
    config: TemporalVitConfig,
    pose_delta: torch.Tensor | None,
    frame_gaps: torch.Tensor | None,
    query_frame: int,
    top_queries: int,
) -> dict[str, Any]:
    """Return attention maps for one sample and one temporal layer."""
    num_frames_t, h_t, w_t = [int(x) for x in grid_thw[sample_idx].tolist()]
    T, H, W = num_frames_t, h_t, w_t
    S = H * W
    start = sample_offset
    end = start + T * S
    sample = hidden_states[start:end]

    temporal_input = _temporal_input_for_sample(
        block,
        sample,
        sample_idx=sample_idx,
        num_frames=T,
        spatial_tokens=S,
        config=config,
        pose_delta=pose_delta,
        frame_gaps=frame_gaps,
    )
    normed = getattr(block, str(config.temporal_norm_attr))(temporal_input)
    attn = block.temporal_attn

    q, k, _ = (
        attn.qkv(normed)
        .reshape(T * S, 3, attn.num_heads, attn.head_dim)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    pos_slice = _slice_position_embeddings(position_embeddings, start, end)
    if pos_slice is not None:
        q, k = _apply_qwen_vision_rotary(q, k, pos_slice[0], pos_slice[1])

    q = q.reshape(T, S, attn.num_heads, attn.head_dim)
    k = k.reshape(T * S, attn.num_heads, attn.head_dim)
    key = k.permute(1, 0, 2).contiguous()  # [heads, T*S, head_dim]
    query_frame = T - 1 if str(query_frame) == "current" else int(query_frame)
    query_frame = max(0, min(T - 1, int(query_frame)))

    scale = 1.0 / math.sqrt(float(attn.head_dim))
    mask = build_block_causal_additive_mask(
        num_frames=T,
        spatial_tokens=S,
        device=normed.device,
        dtype=torch.float32,
        causal=bool(config.temporal_causal),
        cross_frame_bias=0.0,
    )[query_frame * S : (query_frame + 1) * S]  # [S, T*S]

    weights = []
    chunk = 64
    for q0 in range(0, S, chunk):
        q_chunk = q[query_frame, q0 : q0 + chunk].permute(1, 0, 2).float()  # [heads, Q, D]
        logits = torch.matmul(q_chunk, key.float().transpose(-1, -2)) * scale  # [heads, Q, T*S]
        logits = logits + mask[q0 : q0 + chunk].unsqueeze(0)
        weights.append(torch.softmax(logits, dim=-1).mean(dim=0))  # [Q, T*S]
    query_to_keys = torch.cat(weights, dim=0).reshape(S, T, S)  # [S, T, S]
    attn_to_keys = query_to_keys.reshape(1, S, T, S).expand(T, -1, -1, -1)
    query_idx, cross_mass = _select_query_indices(attn_to_keys, query_frame, int(top_queries))
    selected = query_to_keys.index_select(0, query_idx).mean(dim=0)  # [T, S]

    frame_maps = selected.reshape(T, H, W).detach().float().cpu().numpy()
    frame_mass = frame_maps.reshape(T, -1).sum(axis=1)
    total = float(frame_mass.sum() + 1e-12)
    frame_mass = frame_mass / total

    full_matrix = query_to_keys.sum(dim=2).detach().float().cpu().numpy()  # [query S, key T]
    frame_matrix = np.zeros((T, T), dtype=np.float64)
    for qf in range(T):
        frame_matrix[qf] = full_matrix.mean(axis=0)
    row_sums = frame_matrix.sum(axis=1, keepdims=True) + 1e-12
    frame_matrix = frame_matrix / row_sums

    return {
        "query_frame": query_frame,
        "query_patch_indices": query_idx.detach().cpu().tolist(),
        "query_cross_mass": cross_mass.detach().float().cpu().numpy(),
        "frame_maps": frame_maps,
        "frame_mass": frame_mass,
        "frame_matrix": frame_matrix,
    }


def _plot_layer(
    *,
    pil_images: list[Image.Image],
    layer_idx: int,
    sample_id: int,
    instruction: str,
    metrics: dict[str, float],
    attn_data: dict[str, Any],
    output_path: Path,
) -> None:
    frame_maps = attn_data["frame_maps"]
    frame_mass = attn_data["frame_mass"]
    frame_matrix = attn_data["frame_matrix"]
    query_frame = int(attn_data["query_frame"])
    num_images = len(pil_images)
    cols = min(num_images, 5)
    rows = int(math.ceil(num_images / cols))
    fig = plt.figure(figsize=(4.2 * cols, 3.4 * rows + 4.0))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1.0] * rows + [1.15], hspace=0.28, wspace=0.08)

    vmax = float(np.percentile(frame_maps, 99.5)) if np.any(frame_maps > 0) else 1.0
    vmax = max(vmax, 1e-12)
    for i, img in enumerate(pil_images):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        img_np = np.asarray(img.convert("RGB"))
        h, w = img_np.shape[:2]
        heat = frame_maps[i]
        heat = heat / vmax
        heat = np.clip(heat, 0.0, 1.0)
        heat_up = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)) / 255.0
        color = plt.cm.jet(heat_up)[..., :3]
        overlay = (0.48 * img_np / 255.0 + 0.52 * color)
        ax.imshow(np.clip(overlay, 0.0, 1.0))
        raw_groups = attn_data.get("raw_frame_groups") or []
        group_label = ""
        for temporal_idx, raw_idxs in enumerate(raw_groups):
            if i in raw_idxs:
                group_label = f"t{temporal_idx}"
                break
        q_mark = "query " if (group_label == f"t{query_frame}" or (not group_label and i == query_frame)) else ""
        ax.set_title(f"{q_mark}frame {i} {group_label} | mass={frame_mass[i]:.2f}", fontsize=10)
        ax.axis("off")
    for j in range(num_images, rows * cols):
        ax = fig.add_subplot(gs[j // cols, j % cols])
        ax.axis("off")

    ax_m = fig.add_subplot(gs[rows, : max(1, cols // 2)])
    im = ax_m.imshow(frame_matrix, vmin=0, vmax=max(frame_matrix.max(), 1e-6), cmap="viridis")
    ax_m.set_xlabel("key frame")
    ax_m.set_ylabel("query frame")
    ax_m.set_title("Temporal-step attention mass")
    matrix_t = int(frame_matrix.shape[0])
    ax_m.set_xticks(range(matrix_t))
    ax_m.set_yticks(range(matrix_t))
    fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)

    ax_t = fig.add_subplot(gs[rows, max(1, cols // 2) :])
    ax_t.axis("off")
    summary = (
        f"sample={sample_id}  layer={layer_idx}  query_frame={query_frame}\n"
        f"ADE={metrics.get('ade', float('nan')):.3f}  FDE={metrics.get('fde', float('nan')):.3f}  "
        f"LenRatio={metrics.get('length_ratio', float('nan')):.2f}\n\n"
        f"{instruction[:900]}"
    )
    ax_t.text(0.0, 1.0, summary, va="top", ha="left", fontsize=10, wrap=True)

    fig.suptitle("video_vit temporal attention: current-frame queries over video memory", fontsize=14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


@contextmanager
def _capture_temporal_layers(model, layers: set[int], config: TemporalVitConfig, store: dict[int, dict[str, Any]]):
    _visual_module(model)
    host = _visual_memory_host(model)
    original = host._forward_visual_with_temporal

    def wrapped(host_self, visual_arg, pixel_values, grid_thw, pose_delta=None, frame_gaps=None, global_step=None):
        hidden_states = visual_arg.patch_embed(pixel_values)
        pos_embeds = visual_arg.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = visual_arg.rot_pos_emb(grid_thw)
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        deepstack_feature_lists = []
        deepstack_indexes = list(getattr(visual_arg, "deepstack_visual_indexes", []))
        for layer_idx, block in enumerate(visual_arg.blocks):
            sample_offsets = []
            offset = 0
            for t, h, w in grid_thw.tolist():
                sample_offsets.append(offset)
                offset += int(t) * int(h) * int(w)

            if config.uses_temporal_attention(layer_idx):
                if layer_idx in layers:
                    store[layer_idx] = {
                        "hidden_states": hidden_states.detach(),
                        "grid_thw": grid_thw.detach().clone(),
                        "position_embeddings": tuple(x.detach() for x in position_embeddings),
                        "pose_delta": pose_delta.detach() if isinstance(pose_delta, torch.Tensor) else None,
                        "frame_gaps": frame_gaps.detach() if isinstance(frame_gaps, torch.Tensor) else None,
                        "sample_offsets": sample_offsets,
                    }
                if config.replaces_spatial_attention:
                    from enactive.modeling.components.visual_memory.temporal_vit import apply_temporal_replace_block

                    hidden_states = apply_temporal_replace_block(
                        block,
                        hidden_states,
                        grid_thw,
                        ops=host_self.temporal_ops,
                        config=config,
                        pose_delta=pose_delta,
                        frame_gaps=frame_gaps,
                        global_step=global_step,
                        position_embeddings=position_embeddings,
                    )
                else:
                    hidden_states = block(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
                    from enactive.modeling.components.visual_memory.temporal_vit import apply_temporal_attention

                    hidden_states = apply_temporal_attention(
                        block,
                        hidden_states,
                        grid_thw,
                        ops=host_self.temporal_ops,
                        config=config,
                        pose_delta=pose_delta,
                        frame_gaps=frame_gaps,
                        global_step=global_step,
                        position_embeddings=position_embeddings,
                    )
            else:
                hidden_states = block(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
            if layer_idx in deepstack_indexes:
                merger_idx = deepstack_indexes.index(layer_idx)
                deepstack_feature_lists.append(visual_arg.deepstack_merger_list[merger_idx](hidden_states))

        return visual_arg.merger(hidden_states), deepstack_feature_lists

    host._forward_visual_with_temporal = MethodType(wrapped, host)
    try:
        yield
    finally:
        host._forward_visual_with_temporal = original


def _move_batch_to_device(batch: dict, device: str, dtype: torch.dtype) -> tuple[BatchFeature, dict[str, Any]]:
    action_input = BatchFeature({
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.get("action_input", {}).items()
    })
    tensors = {}
    for key in [
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "visual_memory_pixel_values_videos",
        "visual_memory_video_grid_thw",
        "visual_memory_pose_delta",
        "visual_memory_frame_gaps",
    ]:
        value = batch.get(key)
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and key != "visual_memory_pose_delta":
                value = value.to(device=device, dtype=dtype)
            else:
                value = value.to(device=device)
        tensors[key] = value
    return action_input, tensors


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, dtype = load_model(args.checkpoint, args.device)
    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)
    visual = _visual_module(model)
    config = _temporal_config(model)
    if config.temporal_attn_mode != "joint_causal_replace":
        print(f"[warn] checkpoint temporal_attn_mode={config.temporal_attn_mode}; visualization still runs but interpretation differs.")

    layers = _temporal_layers(visual, config, args.layers)
    if not layers:
        raise RuntimeError("No temporal video_vit layers found. Is this a video_vit checkpoint?")
    print(f"[info] temporal layers: {layers}")

    if args.sample_ids.strip():
        indices = [int(x) for x in args.sample_ids.split(",") if x.strip()]
    else:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False).tolist()
    loader = DataLoader(
        select_eval_dataset(vla_dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    metadata_path = resolve_metadata_path(args.checkpoint, args.metadata)
    normalizer = MetadataNormalizer(
        metadata_path,
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    all_records = []
    for batch_idx, batch in enumerate(loader):
        sample_id = indices[batch_idx]
        instruction = str(batch.get("instruction", [""])[0])
        print(f"[sample] {sample_id}: {instruction[:120]}")
        action_input, tensors = _move_batch_to_device(batch, args.device, dtype)
        state = action_input.get("state")
        if state is None:
            state_dim = model.generator.flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=args.device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=args.device, dtype=dtype)

        capture: dict[int, dict[str, Any]] = {}
        with torch.no_grad(), _capture_temporal_layers(model, set(layers), config, capture):
            condition_result = model.build_understander_condition(
                input_ids=tensors["input_ids"],
                attention_mask=tensors["attention_mask"],
                pixel_values=tensors["pixel_values"],
                image_grid_thw=tensors["image_grid_thw"],
                visual_memory_pixel_values_videos=tensors["visual_memory_pixel_values_videos"],
                visual_memory_video_grid_thw=tensors["visual_memory_video_grid_thw"],
                visual_memory_pose_delta=tensors["visual_memory_pose_delta"],
                visual_memory_frame_gaps=tensors["visual_memory_frame_gaps"],
                past_actions=action_input.get("past_actions"),
            )
            und_context = condition_result["understander_condition"]
            pred_norm = model.generator.flow_model.get_action(
                condition=BatchFeature({"nav_embeddings": und_context, "pi_und_context": und_context}),
                observation=BatchFeature({}),
                action_input=action_input,
                num_inference_steps=args.num_inference_steps,
            )["action_pred"][..., :4]

        gt_norm = action_input.get("action")[..., :4]
        pred = normalizer.denormalize_action_pred(pred_norm).detach().cpu()
        gt = normalizer.denormalize_action_pred(gt_norm).detach().cpu()
        metrics = compute_trajectory_metrics(pred, gt)

        pil_images = [_to_pil_safe(batch["understander_images"][0, i]) for i in range(batch["understander_images"].shape[1])]
        if not capture:
            raise RuntimeError("No temporal layer activations captured.")

        sample_record = {
            "sample_id": sample_id,
            "instruction": instruction,
            "metrics": metrics,
            "layers": {},
        }
        for layer_idx in layers:
            if layer_idx not in capture:
                continue
            cap = capture[layer_idx]
            block = visual.blocks[layer_idx]
            query_frame_arg: Any = "current" if str(args.query_frame).strip().lower() == "current" else int(args.query_frame)
            attn_data = _compute_temporal_attention(
                block,
                cap["hidden_states"],
                cap["grid_thw"],
                cap["position_embeddings"],
                sample_idx=0,
                sample_offset=cap["sample_offsets"][0],
                config=config,
                pose_delta=cap["pose_delta"],
                frame_gaps=cap["frame_gaps"],
                query_frame=query_frame_arg,
                top_queries=args.top_queries,
            )
            temporal_frame_maps = attn_data["frame_maps"]
            _, h_grid, w_grid = temporal_frame_maps.shape
            plot_frame_maps, plot_frame_mass, raw_frame_groups = _expand_temporal_maps_to_raw_frames(
                temporal_frame_maps,
                attn_data["frame_mass"],
                len(pil_images),
            )
            plot_attn_data = dict(attn_data)
            plot_attn_data["frame_maps"] = plot_frame_maps
            plot_attn_data["frame_mass"] = plot_frame_mass
            plot_attn_data["raw_frame_groups"] = raw_frame_groups
            plot_images = pil_images

            png_path = out_dir / f"sample{sample_id}_layer{layer_idx}_video_vit_attention.png"
            _plot_layer(
                pil_images=plot_images,
                layer_idx=layer_idx,
                sample_id=sample_id,
                instruction=instruction,
                metrics=metrics,
                attn_data=plot_attn_data,
                output_path=png_path,
            )
            sample_record["layers"][str(layer_idx)] = {
                "plot": str(png_path),
                "query_frame": int(attn_data["query_frame"]),
                "raw_frame_groups_by_temporal_step": raw_frame_groups,
                "grid_hw": [int(h_grid), int(w_grid)],
                "frame_mass": [float(x) for x in attn_data["frame_mass"].tolist()],
                "current_query_to_key_frame_matrix": attn_data["frame_matrix"].tolist(),
                "top_key_patches": _top_patches(temporal_frame_maps, args.top_patches),
            }
            print(f"  layer {layer_idx}: wrote {png_path}")
        all_records.append(sample_record)

    summary_path = out_dir / "video_vit_attention_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)
    print(f"[done] summary: {summary_path}")


if __name__ == "__main__":
    main()
