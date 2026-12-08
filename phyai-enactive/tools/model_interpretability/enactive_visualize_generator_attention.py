#!/usr/bin/env python3
"""
generator 导航决策可视化 — 每个样本输出一张综合图，回答"模型看了哪里、听了什么、
用了多少历史来决定下一步动作"。

===========================================================================
每个样本输出一张图（gradient_saliency.png），布局如下：
===========================================================================

  Row 0  图片热力图（4帧：3帧历史视频 + 1帧当前图像）
  ─────
    方法：像素级遮蔽（Pixel-Level Occlusion）
      把每张图片切成 N×N 网格（默认 8×8），逐个区域灰化（RGB=128），
      然后从 PIL 图片开始重跑完整推理流水线：
        灰化 PIL → Processor → ViT(32层) → VLM(28层) → hist注入 → generator
      每个区域的显著性 = L2(action_原始 - action_遮蔽)，即遮住这块后
      action 输出偏移多大。
    颜色：jet colormap 叠加在原图上（alpha=0.55）
      蓝色 = 遮住后 action 几乎不变（不重要）
      红色 = 遮住后 action 变化大（对导航决策关键）
      右侧 colorbar 标注 ADE 数值
    标题：每帧显示该帧在梯度显著性中的占比（如 "Hist 0 (vid) (1.2%)"）

    为什么要像素级而非 embedding 级遮蔽：
      VLM 的 28 层 self-attention 会把视觉信息扩散到 text 和 hist token 中。
      如果在 VLM 输出后才遮蔽 image embedding，视觉语义已经"搬家"到其他
      token 里了，遮蔽无效——导致所有样本热力图一模一样。
      像素级遮蔽在 ViT 之前操作，灰化的区域在 ViT 编码后就是"空白"信号，
      VLM 无法从中恢复任何语义，从而正确测量空间区域的因果贡献。

    为什么没有位置偏差：
      灰化不改变图片尺寸，ViT patch 数量和 position_ids 完全不变。

    计算开销：每张图 N×N 次全流水线推理。4帧 × 8×8 = 256 次/样本。

  Row 1  轨迹图 + 注意力分布条形图
  ─────
    左侧轨迹图：
      蓝线 = 模型预测轨迹，红虚线 = GT 轨迹，绿三角 = 起点
      粉线 = 历史轨迹，历史点按梯度显著性着色（绿=低、红=高）
      梯度高的历史步画红色菱形标记——表示 generator 对该历史步最敏感
    右侧条形图：
      各类 token 的梯度显著性占比（image / video / hist_action / text）
      蓝=image  绿=video  黄=hist_action  灰=text

  Row 2  Prompt 文本逐词着色
  ─────
    每个词按梯度显著性着色：灰色=低关注，红色=高关注，加粗=top-10%
    文本范围 = instruction + 输入侧 summary context（如果该样本有）
    梯度显著性原理：对 generator 的 inputs_embeds 开启梯度，跑完整 flow
    matching denoising 推理后反传，每个 token 的梯度 L2 范数 = 该 token
    对 action 预测的局部敏感度（Simonyan et al., 2014）。

  标题
  ─────
    完整显示 user prompt 文本（自动换行），以及样本 ID、质量等级。

===========================================================================
运行
===========================================================================

  cd <repo> && CUDA_VISIBLE_DEVICES=2 uv run python tools/model_interpretability/enactive_visualize_generator_attention.py \\
    --checkpoint <checkpoint-dir> \\
    --data-config scripts/configs/data/<experiment>.yaml \\
    --device cuda:0 --num_samples 50 --occlusion_grid 8

依赖：
  - enactive_analyze_eval_attention.py: 模型加载、数据加载、轨迹评价、token 分段
  - enactive_prove_visual_info_transfer.py: build_und_context(), run_action_inference()
    （用于像素级遮蔽的全流水线重跑）
"""

import argparse
import ast
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from transformers import BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.evaluation.open_loop.metrics_plot import compute_summary_f1
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_reduce_action_horizon_stats
from enactive.runtime.inference.navigation.history_bounds import history_action_bounds_from_normalizer
from enactive.runtime.inference.common.image_utils import to_pil_safe as _to_pil_safe
from enactive.core.prompt.config import load_prompt_adapter, prompt_has_summary

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(__file__))

# Reuse infrastructure from enactive_analyze_eval_attention
from enactive_analyze_eval_attention import (
    load_model,
    load_eval_dataloader,
    resolve_prompt_path,
    segment_und_tokens_hist,
    extract_attention_cached_inference,
    compute_trajectory_metrics,
    classify_sample,
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
)
from enactive_prove_visual_info_transfer import run_action_inference
from sample_sources import (
    IndexedIterableDataset,
    closed_loop_frame_paths as _closed_loop_frame_paths,
    parse_snapshot_scalar as _parse_scalar_field,
    select_closed_loop_snapshot_paths as _pick_closed_loop_txt_paths,
    snapshot_episode_id as _episode_id_from_snapshot_dir,
)

OUTPUT_BASE_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis")


def resolve_metadata_path(checkpoint_path: str, metadata_arg: str | None) -> str:
    if metadata_arg:
        return metadata_arg if os.path.isabs(metadata_arg) else os.path.join(PROJECT_ROOT, metadata_arg)
    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if metadata_path:
        return metadata_path
    raise FileNotFoundError(
        f"No vla_metadata.json found near checkpoint {checkpoint_path}. Pass --metadata explicitly."
    )


def resolve_dataset_config_path(checkpoint_path: str, dataset_config_arg: str | None) -> str:
    """Resolve an explicitly supplied external dataset config.

    Interpretability plots must use the same action-window construction as eval.
    """
    if not dataset_config_arg:
        raise ValueError(
            "--data-config is required when --source dataset; checkpoints do not contain dataset configuration"
        )
    candidate = (
        dataset_config_arg if os.path.isabs(dataset_config_arg) else os.path.join(PROJECT_ROOT, dataset_config_arg)
    )
    if not os.path.isfile(candidate):
        raise FileNotFoundError(f"Dataset config does not exist: {candidate}")
    return candidate


import re as _re


def parse_args():
    p = argparse.ArgumentParser(description="Fine-grained generator attention visualization")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument(
        "--source",
        choices=("dataset", "closed_loop"),
        default="dataset",
        help="dataset reads training/eval samples; closed_loop reads saved eval_canary snapshots.",
    )
    p.add_argument("--closed_loop_dir", type=str, default="", help="Required when --source closed_loop.")
    p.add_argument(
        "--steps",
        default="auto",
        help="closed_loop only: auto or comma-separated episode:step / infer_*.txt paths.",
    )
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--sample_ids", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument(
        "--layers",
        type=str,
        default="0,6,13,20,27",
        help="Comma-separated generator layers to visualize (default: 0,6,13,20,27)",
    )
    p.add_argument("--denoise_step", type=int, default=0, help="Denoising step (0=t=1.0)")
    p.add_argument("--top_pct", type=float, default=0.1, help="Top percentile for high attention")
    p.add_argument(
        "--data-config",
        dest="dataset_config",
        type=str,
        default=None,
        help="External dataset YAML; required when --source dataset.",
    )
    p.add_argument("--dataset_backend", type=str, default="auto")
    p.add_argument(
        "--eval_dataset_path",
        type=str,
        default="",
        help="Optional single dataset path override, mirroring eval data --dataset-path.",
    )
    p.add_argument(
        "--eval_data_config",
        type=str,
        default="",
        help="Optional dataset config override for --eval_dataset_path, mirroring eval data --dataset-config.",
    )
    p.add_argument("--prompt_path", type=str, default=None)
    p.add_argument("--metadata", type=str, default="")
    p.add_argument("--context_mix", type=str, default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument(
        "--occlusion_grid", type=int, default=8, help="Occlusion grid size NxN per image (0=disable occlusion heatmap)"
    )
    p.add_argument(
        "--num_dit_seeds",
        type=int,
        default=10,
        help="Number of random seeds to average over for denoising (reduces noise)",
    )
    return p.parse_args()


def _parse_list_field(text: str, key: str) -> list | None:
    match = _re.search(rf"^{_re.escape(key)}:\s*(\[.*?\])\s*$", text, flags=_re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def _parse_table_block(text: str, key: str) -> list[list[float]]:
    marker = f"[{key}]"
    if marker not in text:
        return []
    tail = text.split(marker, 1)[1].split("\n[", 1)[0]
    rows: list[list[float]] = []
    for line in tail.splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            rows.append([float(v) for v in parts[1:5]])
        except ValueError:
            continue
    return rows


def _find_action_tokenizer_config(checkpoint_path: str) -> str | None:
    for candidate in (
        Path(checkpoint_path) / "action_tokenizer_config.json",
        Path(checkpoint_path).parent / "action_tokenizer_config.json",
    ):
        if candidate.exists():
            return str(candidate)
    return None


def _attach_action_tokenizer_if_available(
    model,
    processor,
    checkpoint_path: str,
    metadata_path: str,
    dtype: torch.dtype,
    device: str,
) -> None:
    tok_cfg_path = _find_action_tokenizer_config(checkpoint_path)
    if not tok_cfg_path:
        return
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

    action_tok = load_action_tokenizer(tok_cfg_path)
    num_added = action_tok.add_tokens_to_tokenizer(processor.tokenizer)
    understander_processor = getattr(model, "understander_processor", None)
    if understander_processor is not None and getattr(understander_processor, "tokenizer", None) is not None:
        num_added = max(num_added, action_tok.add_tokens_to_tokenizer(understander_processor.tokenizer))
    if num_added > 0 and hasattr(model, "understander"):
        model.understander.resize_token_embeddings(len(processor.tokenizer))
    model.set_action_tokenizer(action_tok)

    normalizer = MetadataNormalizer(
        metadata_path,
        device=device,
        dtype=torch.float32 if device == "cpu" else dtype,
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(checkpoint_path),
    )
    ah = getattr(getattr(model, "generator", None), "generator", None)
    if ah is not None:
        action_dim = int(getattr(ah, "action_dim", 4) or 4)
        action_min, action_max = history_action_bounds_from_normalizer(normalizer, action_dim=action_dim)
        try:
            target_device = next(ah.parameters()).device
        except StopIteration:
            target_device = torch.device(device)
        for name, value in (
            ("action_min", action_min.to(device=target_device)),
            ("action_max", action_max.to(device=target_device)),
        ):
            buffers = getattr(ah, "_buffers", {})
            if name in buffers:
                buffers[name] = value
            elif hasattr(ah, name):
                setattr(ah, name, value)
            else:
                ah.register_buffer(name, value)
    print(f"[load] action tokenizer loaded for closed_loop visualization (+{num_added} tokens)")


def _load_closed_loop_samples(args, generator, dtype):
    if not args.closed_loop_dir:
        raise ValueError("--source closed_loop requires --closed_loop_dir")
    paths = _pick_closed_loop_txt_paths(args.closed_loop_dir, args.steps, args.num_samples)
    samples = []
    device = args.device
    for i, txt_path in enumerate(paths):
        text = txt_path.read_text(errors="ignore")
        instruction = _parse_scalar_field(text, "instruction")
        episode = _parse_scalar_field(text, "episode_id") or _episode_id_from_snapshot_dir(txt_path.parent)
        step_s = _parse_scalar_field(text, "step_id")
        step = int(step_s) if step_s.isdigit() else i
        understander_indices = [
            int(x)
            for x in (_parse_list_field(text, "understander_indices") or [])
            if str(x).strip().lstrip("-").isdigit()
        ]
        frame_paths = _closed_loop_frame_paths(txt_path, understander_indices)
        if not frame_paths:
            print(
                f"[warn] skip closed-loop snapshot without real understander frames: {txt_path}. "
                "Rerun closed-loop after the frame-saving patch."
            )
            continue
        pil_images = [Image.open(path).convert("RGB") for path in frame_paths]

        state_dim = generator.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        state_norm = _parse_list_field(text, "state_norm") or []
        for j, value in enumerate(state_norm[: min(4, state_dim)]):
            state[0, 0, j] = float(value)

        past_rows = _parse_table_block(text, "past_actions_interp_16")
        past_actions = torch.tensor(past_rows, device=device, dtype=dtype).unsqueeze(0) if past_rows else None
        if understander_indices:
            gaps = np.asarray(understander_indices, dtype=np.int64) - int(understander_indices[-1])
        else:
            gaps = np.arange(len(pil_images), dtype=np.int64) - int(len(pil_images) - 1)
        samples.append(
            {
                "sample_id": f"cl_ep{episode}_step{step:05d}",
                "instruction": instruction,
                "summary_context": "",
                "state_context": "",
                "pil_images": pil_images,
                "past_actions": past_actions,
                "state": state,
                "gt_actions": None,
                "visual_memory_pose_delta": torch.zeros((1, len(pil_images), 4), dtype=torch.float32),
                "visual_memory_frame_gaps": torch.from_numpy(gaps).long().unsqueeze(0),
                "source_path": str(txt_path),
            }
        )
    if not samples:
        raise RuntimeError(
            f"No usable closed-loop samples with real understander frames under {args.closed_loop_dir}. "
            "Do not use old outputs where only infer_*.png exists."
        )
    return samples


# =====================================================================
# Attention Computation
# =====================================================================


def get_per_token_attention(attn_weights: torch.Tensor, und_len: int) -> np.ndarray:
    """
    从 generator 某层的 attention weights 计算每个 und token 的被关注程度。

    方法（学术标准）：
    - Average across all attention heads（Abnar & Zuidema 2020）
    - Average across all gen tokens（action queries）
    - 只取 cross-attention 部分（und tokens）

    Args:
        attn_weights: [B, num_heads, gen_len, und_len + gen_len]
        und_len: und token 数量

    Returns:
        np.ndarray[und_len] — 每个 und token 的平均 attention weight
    """
    # Average over batch, heads, gen queries
    avg = attn_weights.float().mean(dim=(0, 1, 2))  # [und_len + gen_len]
    und_attn = avg[:und_len].numpy()
    return und_attn


def get_segment_attention_summary(per_token_attn: np.ndarray, segments: dict, und_len: int, self_ratio: float) -> dict:
    """计算各 segment 的注意力占比，用于条形图。"""
    seg_attn = defaultdict(float)
    for pos, seg_type in segments.items():
        if pos < und_len and pos < len(per_token_attn):
            seg_attn[seg_type] += per_token_attn[pos]
    total_cross = sum(seg_attn.values())
    result = {}
    for seg_type in ["image", "video", "hist_action", "cot", "text"]:
        val = seg_attn.get(seg_type, 0)
        result[seg_type] = val / total_cross * 100 if total_cross > 0 else 0
    result["self"] = self_ratio * 100
    return result


# =====================================================================
# Gradient Saliency (替代 raw attention)
# =====================================================================


def _compute_gradient_saliency_single(
    generator,
    und_context: BatchFeature,
    state: torch.Tensor,
    num_inference_steps: int = 4,
    seed: int = None,
    valid_action_dim: int = 4,
) -> dict:
    """单次 gradient saliency 计算（指定 seed）。"""
    # 0. Disable param gradients — only compute grad on embeds (saves memory)
    prev_grad_state = {}
    for name, p in generator.named_parameters():
        prev_grad_state[name] = p.requires_grad
        p.requires_grad_(False)

    # 1. Clone inputs_embeds with requires_grad=True
    embeds = und_context["inputs_embeds"].detach().clone().requires_grad_(True)
    ctx = BatchFeature({k: v for k, v in und_context.items()})
    ctx["inputs_embeds"] = embeds

    # 3. Flow matching denoising through the same helper used by eval. This
    # keeps init mode/std, CFG, and ODE stepping aligned with generator.get_action.
    if seed is not None:
        torch.manual_seed(seed)
    actions = generator._run_inference_denoising(
        und_context=ctx,
        state=state,
        num_inference_steps=num_inference_steps,
    )["action_pred"]

    # 4. Backward: valid action L2 norm → inputs_embeds grad.
    # The generator output is padded to 32 dims, but navigation only supervises the
    # first valid dims (dx, dy, dz, dyaw). Including padded dims makes saliency
    # depend on meaningless output channels.
    loss = actions[..., :valid_action_dim].norm()
    loss.backward()

    # 5. Per-token saliency = gradient L2 norm across hidden dim
    saliency = embeds.grad[0].float().norm(dim=-1).cpu().numpy()  # [und_len]

    # 6. Restore param grad state
    for name, p in generator.named_parameters():
        if name in prev_grad_state:
            p.requires_grad_(prev_grad_state[name])

    return {
        "saliency": saliency,
        "action_pred": actions.detach(),
    }


def compute_gradient_saliency(
    generator,
    und_context: BatchFeature,
    state: torch.Tensor,
    num_inference_steps: int = 4,
    num_seeds: int = 1,
    valid_action_dim: int = 4,
) -> dict:
    """
    计算 action 输出对 und inputs_embeds 的梯度 L2 范数（per-token saliency）。
    当 num_seeds > 1 时，对多个随机种子的结果取平均，消除 denoising 初始噪声的随机性。

    Returns:
        {
            "saliency": np.ndarray[und_len],
            "action_pred": Tensor[B, H, D],  # 平均后的 action
        }
    """
    if num_seeds <= 1:
        return _compute_gradient_saliency_single(
            generator,
            und_context,
            state,
            num_inference_steps,
            seed=42,
            valid_action_dim=valid_action_dim,
        )

    all_saliency = []
    all_actions = []
    for s in range(num_seeds):
        result = _compute_gradient_saliency_single(
            generator,
            und_context,
            state,
            num_inference_steps,
            seed=42 + s,
            valid_action_dim=valid_action_dim,
        )
        all_saliency.append(result["saliency"])
        all_actions.append(result["action_pred"])

    avg_saliency = np.mean(all_saliency, axis=0)
    avg_actions = torch.stack(all_actions).mean(dim=0)

    return {
        "saliency": avg_saliency,
        "action_pred": avg_actions,
    }


# =====================================================================
# Occlusion-based Spatial Saliency (position-bias-free)
# =====================================================================


def _run_denoising_loop(generator, und_context, state, num_inference_steps=4, seed=42):
    """Backward-compatible wrapper around the eval-aligned FM inference helper."""
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        return generator._run_inference_denoising(
            und_context=und_context,
            state=state,
            num_inference_steps=num_inference_steps,
        )["action_pred"]


def compute_occlusion_saliency(
    model,
    processor,
    pil_images: list,
    instruction: str,
    summary_context: str,
    state_context: str,
    past_actions,
    prompt_path: str,
    generator,
    state: torch.Tensor,
    original_action: torch.Tensor,
    expanded_maps: list,
    normalizer,
    occlusion_grid: int = 4,
    num_inference_steps: int = 4,
    seed: int = 42,
    valid_action_dim: int = 4,
    current_image_only: bool = False,
    visual_memory_pose_delta: torch.Tensor | None = None,
    visual_memory_frame_gaps: torch.Tensor | None = None,
    return_signed: bool = False,
) -> list:
    """
    像素级空间遮蔽：逐区域灰化 PIL 图片，重跑完整 ViT+VLM+generator 流水线。

    与旧版 embedding-level 遮蔽不同，这里遮蔽发生在 ViT 之前，
    确保 VLM 28 层 self-attention 无法从 text token 恢复被遮蔽的视觉信息。

    Returns: list[np.ndarray[N, N]] per expanded_map frame.
    """
    from PIL import ImageDraw
    from enactive.core.geometry.action import relative_action_to_trajectory

    device = state.device
    results = []
    signed_results = {
        "delta_endpoint_x": [],
        "delta_endpoint_y": [],
        "delta_final_yaw_deg": [],
        "delta_path_length": [],
    }
    init_pose = np.array([0, 0, 0, 0], dtype=np.float64)

    def _physical_pose_path(action_tensor: torch.Tensor) -> np.ndarray:
        denorm = normalizer.denormalize_action_pred(action_tensor[..., :valid_action_dim])
        arr = denorm[0].detach().cpu().float().numpy()
        return relative_action_to_trajectory(init_pose, arr[:, :4], degree=True)

    def _path_length(xy: np.ndarray) -> float:
        if xy.shape[0] < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())

    original_pose = _physical_pose_path(original_action)
    original_xy = original_pose[:, :2]
    original_end = original_pose[-1]
    original_path_len = _path_length(original_xy)

    for frame_map in expanded_maps:
        pil_idx = frame_map.get("_pil_idx", 0)
        orig_img = pil_images[pil_idx]
        w_img, h_img = orig_img.size

        saliency = np.zeros((occlusion_grid, occlusion_grid))
        signed_maps = {
            "delta_endpoint_x": np.zeros((occlusion_grid, occlusion_grid), dtype=np.float32),
            "delta_endpoint_y": np.zeros((occlusion_grid, occlusion_grid), dtype=np.float32),
            "delta_final_yaw_deg": np.zeros((occlusion_grid, occlusion_grid), dtype=np.float32),
            "delta_path_length": np.zeros((occlusion_grid, occlusion_grid), dtype=np.float32),
        }

        for r in range(occlusion_grid):
            for c in range(occlusion_grid):
                y0 = r * h_img // occlusion_grid
                y1 = (r + 1) * h_img // occlusion_grid
                x0 = c * w_img // occlusion_grid
                x1 = (c + 1) * w_img // occlusion_grid

                # Gray out target region in PIL image
                img_mod = orig_img.copy()
                draw = ImageDraw.Draw(img_mod)
                draw.rectangle([x0, y0, x1, y1], fill=(128, 128, 128))

                # Replace target frame, keep others unchanged
                pil_mod = list(pil_images)
                pil_mod[pil_idx] = img_mod

                # Re-run full pipeline: ViT → VLM → hist injection → generator
                und_ctx = _build_und_context_for_visualize(
                    model,
                    processor,
                    pil_mod,
                    instruction,
                    past_actions,
                    prompt_path,
                    device,
                    summary_context=summary_context,
                    state_context=state_context,
                    current_image_only=current_image_only,
                    visual_memory_pose_delta=visual_memory_pose_delta,
                    visual_memory_frame_gaps=visual_memory_frame_gaps,
                )
                action_mod = run_action_inference(
                    generator,
                    und_ctx,
                    state,
                    num_inference_steps,
                    seed,
                )

                mod_pose = _physical_pose_path(action_mod)
                mod_xy = mod_pose[:, :2]
                h = min(original_xy.shape[0], mod_xy.shape[0])
                saliency[r, c] = float(np.linalg.norm(original_xy[:h] - mod_xy[:h], axis=1).mean())
                mod_end = mod_pose[-1]
                signed_maps["delta_endpoint_x"][r, c] = float(mod_end[0] - original_end[0])
                signed_maps["delta_endpoint_y"][r, c] = float(mod_end[1] - original_end[1])
                signed_maps["delta_final_yaw_deg"][r, c] = float(mod_end[3] - original_end[3])
                signed_maps["delta_path_length"][r, c] = float(_path_length(mod_xy) - original_path_len)

        results.append(saliency)
        for key, value in signed_maps.items():
            signed_results[key].append(value)

    if return_signed:
        return results, signed_results
    return results


# =====================================================================
# Image Token → Grid Mapping
# =====================================================================


def map_image_tokens_to_grid(input_ids: torch.Tensor, image_grid_thw, video_grid_thw, segments: dict) -> list:
    """
    找到 und 中每张图/视频对应的 token 范围和 grid 尺寸。

    Returns:
        list of dict: [{
            "start": int,    # token 起始位置
            "end": int,      # token 结束位置（exclusive）
            "h": int,        # grid height
            "w": int,        # grid width
            "type": "image" | "video",
            "index": int,    # 第几张图/视频
        }]
    """
    ids = input_ids[0].tolist()
    results = []

    # Collect contiguous runs of image/video tokens
    runs = []
    current_type = None
    current_start = None
    for i, tok_id in enumerate(ids):
        if tok_id == IMAGE_TOKEN_ID:
            if current_type != "image":
                if current_start is not None:
                    runs.append((current_type, current_start, i))
                current_type = "image"
                current_start = i
        elif tok_id == VIDEO_TOKEN_ID:
            if current_type != "video":
                if current_start is not None:
                    runs.append((current_type, current_start, i))
                current_type = "video"
                current_start = i
        else:
            if current_start is not None:
                runs.append((current_type, current_start, i))
                current_type = None
                current_start = None
    if current_start is not None:
        runs.append((current_type, current_start, len(ids)))

    # Match runs with grid_thw
    img_idx = 0
    vid_idx = 0
    for rtype, rstart, rend in runs:
        count = rend - rstart
        if rtype == "image" and image_grid_thw is not None and img_idx < image_grid_thw.shape[0]:
            thw = image_grid_thw[img_idx].tolist()
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            results.append(
                {
                    "start": rstart,
                    "end": rend,
                    "h": h,
                    "w": w,
                    "t": t,
                    "type": "image",
                    "index": img_idx,
                }
            )
            img_idx += 1
        elif rtype == "video" and video_grid_thw is not None and vid_idx < video_grid_thw.shape[0]:
            thw = video_grid_thw[vid_idx].tolist()
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            results.append(
                {
                    "start": rstart,
                    "end": rend,
                    "h": h,
                    "w": w,
                    "t": t,
                    "type": "video",
                    "index": vid_idx,
                }
            )
            vid_idx += 1
        else:
            # Fallback: guess square grid
            side = int(np.sqrt(count))
            if side * side != count:
                side = count  # not square, treat as 1D
            results.append(
                {
                    "start": rstart,
                    "end": rend,
                    "h": side if side * side == count else 1,
                    "w": side if side * side == count else count,
                    "t": 1,
                    "type": rtype,
                    "index": img_idx if rtype == "image" else vid_idx,
                }
            )

    return results


# =====================================================================
# Visualization: Image Attention Heatmap
# =====================================================================


def overlay_attention_on_image(
    pil_image: Image.Image,
    token_attn: np.ndarray,
    h_grid: int,
    w_grid: int,
    top_pct: float = 0.1,
    global_threshold: float = None,
) -> np.ndarray:
    """
    将 attention weights 叠加到原图上。

    - Reshape token attention → (h_grid, w_grid)
    - Bilinear upsample 到原图分辨率
    - jet colormap 半透明叠加
    - Top-K% patch 画红色边框

    Returns:
        np.ndarray [H, W, 3] uint8 — 叠加后的图
    """
    img_np = np.array(pil_image.convert("RGB"))
    img_h, img_w = img_np.shape[:2]

    expected = h_grid * w_grid
    if len(token_attn) != expected:
        # Video frames: temporal dimension, take mean over frames
        t = len(token_attn) // expected if expected > 0 else 1
        if t > 1 and t * expected == len(token_attn):
            token_attn = token_attn.reshape(t, expected).mean(axis=0)
        else:
            # Truncate or pad
            if len(token_attn) > expected:
                token_attn = token_attn[:expected]
            else:
                token_attn = np.pad(token_attn, (0, expected - len(token_attn)))

    attn_map = token_attn.reshape(h_grid, w_grid)

    # Min-max normalization to [0, 1]
    a_min, a_max = attn_map.min(), attn_map.max()
    if a_max > a_min:
        attn_norm = (attn_map - a_min) / (a_max - a_min)
    else:
        attn_norm = np.zeros_like(attn_map)

    # Upsample to image resolution
    attn_upsampled = cv2.resize(attn_norm, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    # Apply jet colormap
    heatmap = plt.cm.jet(attn_upsampled)[:, :, :3]  # [H, W, 3] float 0-1
    heatmap = (heatmap * 255).astype(np.uint8)

    # Blend
    alpha = 0.4
    blended = img_np.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha
    blended = blended.clip(0, 255).astype(np.uint8)

    # Draw red boxes on top-K% patches
    # Red boxes: unified ranking across all token types
    threshold = global_threshold if global_threshold is not None else np.percentile(attn_map, (1 - top_pct) * 100)
    patch_h = img_h / h_grid
    patch_w = img_w / w_grid
    for r in range(h_grid):
        for c in range(w_grid):
            if attn_map[r, c] >= threshold:
                y1, y2 = int(r * patch_h), int((r + 1) * patch_h)
                x1, x2 = int(c * patch_w), int((c + 1) * patch_w)
                cv2.rectangle(blended, (x1, y1), (x2, y2), (255, 0, 0), 2)

    return blended


# =====================================================================
# Visualization: Text Attention Highlight
# =====================================================================


def render_text_attention(
    ax,
    input_ids: torch.Tensor,
    orig_segments: dict,
    shifted_segments: dict,
    per_token_attn: np.ndarray,
    processor,
    hist_shift: int = 0,
    top_pct: float = 0.1,
    global_threshold: float = None,
):
    """
    在 ax 上渲染 user prompt text（instruction + optional summary context），按 attention weight 着色。

    方法：
    - 用 orig_segments（未偏移）定位 instruction tokens 在 input_ids 中的位置
    - 用 shifted_segments 查 per_token_attn 中的 attention 值
    - 过滤 special tokens、nav_bpe、chat markers
    - 合并 subword → 完整词，attention = max(subwords)
    """
    tokenizer = processor.tokenizer

    # ── 用原始 segments 定位 instruction 区域 ──
    vision_positions = [p for p, t in orig_segments.items() if t in ("image", "video")]
    last_vision = max(vision_positions) if vision_positions else -1

    # text tokens after last vision in ORIGINAL input_ids
    instr_positions_orig = sorted(
        [p for p, t in orig_segments.items() if t == "text" and p > last_vision and p < input_ids.shape[1]]
    )
    # Map to shifted positions for attention lookup:
    # tokens before hist injection point keep same position,
    # tokens after are shifted by hist_shift
    inject_pos = last_vision + 1  # hist injected right after last vision token
    instr_positions = instr_positions_orig  # for input_ids access
    instr_positions_shifted = [
        p + hist_shift if p >= inject_pos else p for p in instr_positions_orig
    ]  # for per_token_attn access

    if not instr_positions:
        ax.text(
            0.5,
            0.5,
            "(no instruction tokens found)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="gray",
        )
        ax.axis("off")
        return

    # ── 过滤 special tokens ──
    special_undes = ("<|", "<nav_bpe_", "<reason>", "</reason>", "<answer>", "</answer>")
    skip_ids = set()
    for tok_name in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|traj_history_start|>",
        "<|traj_history_end|>",
        "<|cot_start|>",
        "<|cot_end|>",
    ]:
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int):
            skip_ids.add(tid)
    skip_words = {"system", "user", "assistant"}

    filtered_orig = []
    filtered_shifted = []
    for p_orig, p_shifted in zip(instr_positions, instr_positions_shifted):
        if p_orig >= input_ids.shape[1]:
            continue
        tid = input_ids[0, p_orig].item()
        if tid in skip_ids:
            continue
        tok_str = tokenizer.decode([tid])
        if any(tok_str.strip().startswith(pfx) for pfx in special_undes):
            continue
        if tok_str.strip() in skip_words:
            continue
        filtered_orig.append(p_orig)
        filtered_shifted.append(p_shifted)

    if not filtered_orig:
        ax.text(
            0.5,
            0.5,
            "(instruction tokens filtered out)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="gray",
        )
        ax.axis("off")
        return

    text_ids = [input_ids[0, p].item() for p in filtered_orig]
    text_attn = np.array([per_token_attn[p] if p < len(per_token_attn) else 0 for p in filtered_shifted])
    token_strs = [tokenizer.decode([tid]) for tid in text_ids]

    # ── 合并 subword → 完整词 ──
    words = []
    word_attns = []
    current_word = ""
    current_attn = []
    for tstr, tattn in zip(token_strs, text_attn):
        if tstr.startswith(" ") or tstr.startswith("\n") or not current_word:
            if current_word:
                words.append(current_word)
                word_attns.append(max(current_attn))
            current_word = tstr.lstrip()
            current_attn = [tattn]
        else:
            current_word += tstr
            current_attn.append(tattn)
    if current_word:
        words.append(current_word)
        word_attns.append(max(current_attn))

    # Final cleanup: remove empty/whitespace-only
    filtered = [(w, a) for w, a in zip(words, word_attns) if w.strip()]
    if not filtered:
        ax.axis("off")
        return
    words, word_attns = zip(*filtered)
    word_attns = np.array(word_attns)

    # ── 颜色映射 ──
    a_min, a_max = word_attns.min(), word_attns.max()
    if a_max > a_min:
        norm_attn = (word_attns - a_min) / (a_max - a_min)
    else:
        norm_attn = np.zeros_like(word_attns)

    # Unified ranking: use global threshold so text competes with vision+hist
    threshold = (
        global_threshold
        if global_threshold is not None
        else (np.percentile(word_attns, (1 - top_pct) * 100) if len(word_attns) > 3 else a_max)
    )
    cmap = plt.cm.YlOrRd

    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ── 渲染带换行 ──
    x, y = 0.01, 0.85
    fontsize = 9
    line_height = 0.22
    char_width = 0.007
    for word, attn_val, norm_val in zip(words, word_attns, norm_attn):
        color = cmap(0.3 + norm_val * 0.7)
        weight = "bold" if attn_val >= threshold else "normal"
        display = word + " "
        est_width = len(display) * char_width

        # Wrap before overflow
        if x + est_width > 0.98:
            x = 0.01
            y -= line_height
            if y < 0.02:
                ax.text(x, y, "...", fontsize=fontsize, color="gray", transform=ax.transAxes, va="top")
                break

        ax.text(
            x,
            y,
            display,
            fontsize=fontsize,
            color=color,
            fontweight=weight,
            transform=ax.transAxes,
            verticalalignment="top",
            fontfamily="monospace",
        )
        x += est_width


def collect_text_importance(
    input_ids: torch.Tensor, orig_segments: dict, per_token_values: np.ndarray, processor, hist_shift: int = 0
) -> list[dict]:
    """Return the same post-vision prompt words used by render_text_attention."""
    tokenizer = processor.tokenizer

    vision_positions = [p for p, t in orig_segments.items() if t in ("image", "video")]
    last_vision = max(vision_positions) if vision_positions else -1
    instr_positions_orig = sorted(
        [p for p, t in orig_segments.items() if t == "text" and p > last_vision and p < input_ids.shape[1]]
    )
    inject_pos = last_vision + 1
    instr_positions_shifted = [p + hist_shift if p >= inject_pos else p for p in instr_positions_orig]

    special_undes = ("<|", "<nav_bpe_", "<reason>", "</reason>", "<answer>", "</answer>")
    skip_ids = set()
    for tok_name in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|traj_history_start|>",
        "<|traj_history_end|>",
        "<|cot_start|>",
        "<|cot_end|>",
    ]:
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int):
            skip_ids.add(tid)
    skip_words = {"system", "user", "assistant"}

    words = []
    current_word = ""
    current_values = []
    current_orig = []
    current_shifted = []
    for p_orig, p_shifted in zip(instr_positions_orig, instr_positions_shifted):
        tid = input_ids[0, p_orig].item()
        if tid in skip_ids:
            continue
        tok_str = tokenizer.decode([tid])
        if any(tok_str.strip().startswith(pfx) for pfx in special_undes):
            continue
        if tok_str.strip() in skip_words:
            continue
        value = float(per_token_values[p_shifted]) if p_shifted < len(per_token_values) else 0.0
        starts_word = tok_str.startswith(" ") or tok_str.startswith("\n") or not current_word
        if starts_word and current_word:
            words.append(
                {
                    "word": current_word,
                    "value": float(max(current_values)) if current_values else 0.0,
                    "value_mean": float(np.mean(current_values)) if current_values else 0.0,
                    "orig_positions": current_orig,
                    "shifted_positions": current_shifted,
                }
            )
            current_word = tok_str.lstrip()
            current_values = [value]
            current_orig = [int(p_orig)]
            current_shifted = [int(p_shifted)]
        else:
            current_word += tok_str.lstrip() if not current_word else tok_str
            current_values.append(value)
            current_orig.append(int(p_orig))
            current_shifted.append(int(p_shifted))
    if current_word:
        words.append(
            {
                "word": current_word,
                "value": float(max(current_values)) if current_values else 0.0,
                "value_mean": float(np.mean(current_values)) if current_values else 0.0,
                "orig_positions": current_orig,
                "shifted_positions": current_shifted,
            }
        )

    words = [w for w in words if w["word"].strip()]
    total = sum(max(0.0, w["value"]) for w in words)
    for idx, word in enumerate(words):
        word["index"] = idx
        word["fraction"] = float(max(0.0, word["value"]) / total) if total > 0 else 0.0
    return words


def _jsonify_metrics(metrics: dict) -> dict:
    out = {}
    for key, value in metrics.items():
        if value is None:
            out[key] = None
        elif isinstance(value, (str, bool, int, float)):
            out[key] = value
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                out[key] = str(value)
    return out


# =====================================================================
# Visualization: Hist Action on Trajectory
# =====================================================================


def render_hist_on_trajectory(
    ax, hist_abs: np.ndarray, hist_token_attn: np.ndarray, top_pct: float = 0.1, global_threshold: float = None
):
    """
    在已画好的轨迹图 ax 上，根据 hist token attention 给 history 轨迹点着色。

    hist tokens 是 BPE 编码的：多个 token 对应一个 action step。
    这里均匀分配 attention 到对应的轨迹步（如果步数不匹配则插值）。
    """
    num_hist_steps = hist_abs.shape[0]
    num_hist_tokens = len(hist_token_attn)

    if num_hist_steps == 0 or num_hist_tokens == 0:
        return

    # Map token attention to trajectory steps
    if num_hist_tokens == num_hist_steps:
        step_attn = hist_token_attn
    elif num_hist_tokens > num_hist_steps:
        # Multiple tokens per step: chunk and average
        tokens_per_step = num_hist_tokens / num_hist_steps
        step_attn = np.array(
            [
                hist_token_attn[int(i * tokens_per_step) : int((i + 1) * tokens_per_step)].mean()
                for i in range(num_hist_steps)
            ]
        )
    else:
        # Fewer tokens than steps: interpolate
        x_old = np.linspace(0, 1, num_hist_tokens)
        x_new = np.linspace(0, 1, num_hist_steps)
        step_attn = np.interp(x_new, x_old, hist_token_attn)

    # Normalize for colormap
    a_min, a_max = step_attn.min(), step_attn.max()
    if a_max > a_min:
        norm_attn = (step_attn - a_min) / (a_max - a_min)
    else:
        norm_attn = np.zeros_like(step_attn)

    # Unified ranking: use global threshold so hist competes with vision+text
    threshold = (
        global_threshold
        if global_threshold is not None
        else (np.percentile(step_attn, (1 - top_pct) * 100) if len(step_attn) > 3 else a_max)
    )

    # Scatter plot with attention-based coloring
    cmap = plt.cm.RdYlGn_r  # Green=low, Red=high
    cmap(norm_attn)
    sizes = np.where(step_attn >= threshold, 120, 40)

    ax.scatter(
        hist_abs[:, 0],
        hist_abs[:, 1],
        c=norm_attn,
        cmap=cmap,
        s=sizes,
        edgecolors="black",
        linewidth=0.5,
        zorder=8,
        label="Hist (attn colored)",
    )

    # Mark top-K% steps with large red diamonds
    top_mask = step_attn >= threshold
    if top_mask.any():
        ax.scatter(
            hist_abs[top_mask, 0],
            hist_abs[top_mask, 1],
            c="red",
            s=160,
            marker="D",
            edgecolors="black",
            linewidth=1.5,
            zorder=9,
            label=f"Hist top-{int(top_pct * 100)}%",
        )


# =====================================================================
# Visualization: Segment Distribution Bar
# =====================================================================


def plot_segment_bar(ax, seg_summary: dict):
    """画注意力分布条形图。"""
    labels = []
    values = []
    colors_map = {
        "image": "#4285F4",  # blue
        "video": "#34A853",  # green
        "hist_action": "#FBBC04",  # yellow
        "cot": "#9C27B0",  # purple
        "text": "#757575",  # gray
        "self": "#EA4335",  # red
    }
    for seg_type in ["image", "video", "hist_action", "cot", "text", "self"]:
        val = seg_summary.get(seg_type, 0)
        if val > 0.1:  # Skip near-zero
            labels.append(seg_type)
            values.append(val)

    colors = [colors_map.get(lbl, "#999") for lbl in labels]
    bars = ax.barh(labels, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("%", fontsize=9)
    ax.set_title("Attention Distribution", fontsize=10)
    ax.set_xlim(0, max(values) * 1.15 if values else 100)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)


# =====================================================================
# Main Plot Assembly
# =====================================================================


def plot_sample(
    sample_id: int,
    pil_images: list,
    image_maps: list,
    per_token_attn: np.ndarray,
    orig_segments: dict,
    shifted_segments: dict,
    seg_summary: dict,
    input_ids: torch.Tensor,
    processor,
    pred_traj_np: np.ndarray,
    gt_traj_np: np.ndarray,
    hist_abs: np.ndarray | None,
    prompt_text: str,
    traj_metrics: dict,
    und_len: int,
    hist_shift: int,
    top_pct: float,
    output_path: str,
    layer_label: str,
    occlusion_maps: list | None = None,
):
    """组装完整的细粒度注意力可视化图。"""
    from enactive.core.geometry.action import relative_action_to_trajectory

    # Unified ranking threshold across all und token types (vision+text+hist)
    global_threshold = (
        np.percentile(per_token_attn, (1 - top_pct) * 100) if len(per_token_attn) > 3 else per_token_attn.max()
    )

    num_images = len(pil_images)
    if num_images < 1:
        num_images = 1

    # Figure layout: 3 rows
    fig = plt.figure(figsize=(5 * num_images, 16))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.0, 1.5, 0.5], hspace=0.25)

    # ── Row 0: Images with attention heatmap ──
    gs_img = gridspec.GridSpecFromSubplotSpec(1, num_images, subplot_spec=gs[0], wspace=0.05)
    occ_global_min = None
    occ_global_max = None
    if occlusion_maps is not None and len(occlusion_maps) > 0:
        non_empty_maps = [np.asarray(m, dtype=np.float32) for m in occlusion_maps if np.asarray(m).size > 0]
        if non_empty_maps:
            occ_global_min = float(min(m.min() for m in non_empty_maps))
            occ_global_max = float(max(m.max() for m in non_empty_maps))

    for idx, pil_img in enumerate(pil_images):
        ax = fig.add_subplot(gs_img[0, idx])

        # Find occlusion map for this frame
        occ_map = None
        if occlusion_maps is not None:
            for mi, im in enumerate(image_maps):
                if im.get("_pil_idx") == idx and mi < len(occlusion_maps):
                    occ_map = occlusion_maps[mi]
                    break

        if occ_map is not None:
            # Overlay occlusion heatmap (high opacity for visibility)
            img_np = np.array(pil_img.convert("RGB"))
            h, w = img_np.shape[:2]
            if occ_global_min is not None and occ_global_max is not None:
                o_min, o_max = occ_global_min, occ_global_max
            else:
                o_min, o_max = float(occ_map.min()), float(occ_map.max())
            if o_max > o_min:
                norm_map = ((occ_map - o_min) / (o_max - o_min)).astype(np.float32)
                cb_label = "traj ADE (m)"
            else:
                norm_map = np.zeros_like(occ_map, dtype=np.float32)
                cb_label = f"flat traj ADE={float(o_max):.4g}m"
            upsampled = cv2.resize(norm_map, (w, h), interpolation=cv2.INTER_LINEAR)
            heatmap = (plt.cm.jet(upsampled)[:, :, :3] * 255).astype(np.uint8)
            alpha = 0.55
            blended = (
                (img_np.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha)
                .clip(0, 255)
                .astype(np.uint8)
            )
            ax.imshow(blended)
            # Mini colorbar: blue=low, red=high
            sm = plt.cm.ScalarMappable(
                cmap="jet", norm=plt.Normalize(vmin=o_min, vmax=(o_max if o_max > o_min else o_min + 1e-6))
            )
            sm.set_array([])
            cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label(cb_label, fontsize=6)
            cb.ax.tick_params(labelsize=5)
        else:
            ax.imshow(np.array(pil_img))

        # Compute this frame's saliency share
        matched_map = None
        for im in image_maps:
            if im["_pil_idx"] == idx:
                matched_map = im
                break

        is_current = idx == num_images - 1
        frame_label = "Current (img)" if is_current else f"Hist {idx} (vid)"
        if matched_map is not None:
            token_saliency_slice = per_token_attn[matched_map["start"] : matched_map["end"]]
            total = per_token_attn.sum()
            pct = token_saliency_slice.sum() / total * 100 if total > 0 else 0
            ax.set_title(f"{frame_label} ({pct:.1f}%)", fontsize=9)
        else:
            ax.set_title(f"{frame_label}", fontsize=9)
        ax.axis("off")

    # ── Row 1: Trajectory + Segment Bar ──
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[1], wspace=0.3)
    ax_traj = fig.add_subplot(gs_mid[0, :3])
    ax_bar = fig.add_subplot(gs_mid[0, 3:])

    # Trajectory plot
    init_pose = np.array([0, 0, 0, 0])
    pred_abs = relative_action_to_trajectory(init_pose, pred_traj_np, degree=True)
    gt_abs = relative_action_to_trajectory(init_pose, gt_traj_np, degree=True)

    origin = np.zeros((1, pred_abs.shape[1]))
    pred_abs_plot = np.concatenate([origin, pred_abs], axis=0)
    gt_abs_plot = np.concatenate([origin, gt_abs], axis=0)

    ax_traj.plot(
        pred_abs_plot[:, 0], pred_abs_plot[:, 1], "b-", linewidth=2, label="Predicted", marker="o", markersize=3
    )
    ax_traj.plot(
        gt_abs_plot[:, 0], gt_abs_plot[:, 1], "r--", linewidth=2, label="Ground Truth", marker="s", markersize=3
    )
    ax_traj.scatter(0, 0, c="green", s=100, marker="^", label="Start", zorder=5)

    # History trajectory with attention coloring
    if hist_abs is not None and hist_abs.shape[0] > 0:
        hist_abs_plot = np.concatenate([hist_abs, origin], axis=0)
        ax_traj.plot(hist_abs_plot[:, 0], hist_abs_plot[:, 1], "-", color="hotpink", linewidth=1, alpha=0.4)

        # Get hist token attention (use shifted segments for attention lookup)
        hist_positions = sorted([p for p, t in shifted_segments.items() if t == "hist_action"])
        if hist_positions:
            hist_attn = np.array([per_token_attn[p] if p < len(per_token_attn) else 0 for p in hist_positions])
            render_hist_on_trajectory(ax_traj, hist_abs, hist_attn, top_pct, global_threshold)

    ax_traj.set_xlabel("X (meters)", fontsize=9)
    ax_traj.set_ylabel("Y (meters)", fontsize=9)
    fde = traj_metrics.get("fde")
    ade = traj_metrics.get("ade")
    if fde is None or ade is None:
        metric_title = "Trajectory (closed-loop snapshot, no GT action)"
    else:
        metric_title = f"Trajectory (FDE={float(fde):.3f}, ADE={float(ade):.3f})"
    ax_traj.set_title(metric_title, fontsize=10, fontweight="bold")
    ax_traj.legend(loc="best", fontsize=7)
    ax_traj.grid(True, alpha=0.3)
    ax_traj.axis("equal")

    # Segment bar chart
    plot_segment_bar(ax_bar, seg_summary)

    # ── Row 2: Instruction text attention ──
    ax_text = fig.add_subplot(gs[2])
    ax_text.set_title("Prompt Text Importance (instruction + summary input)", fontsize=9, loc="left", style="italic")
    render_text_attention(
        ax_text,
        input_ids,
        orig_segments,
        shifted_segments,
        per_token_attn,
        processor,
        hist_shift=hist_shift,
        top_pct=top_pct,
        global_threshold=global_threshold,
    )

    # Title — 展示完整 user prompt text，按 70 字符自动换行
    import textwrap

    wrapped = textwrap.fill(prompt_text.strip(), width=70)
    quality = traj_metrics.get("quality")
    if not quality:
        try:
            quality = classify_sample(traj_metrics)
        except Exception:
            quality = "closed_loop_no_gt"
    fig.suptitle(
        f"Sample {sample_id} | {layer_label} | {str(quality).upper()}\n{wrapped}",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )

    # Save
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {output_path}")


def plot_signed_occlusion_maps(
    sample_id: int,
    pil_images: list,
    image_maps: list,
    signed_maps: dict[str, list[np.ndarray]],
    output_path: str,
):
    """Plot signed occlusion effects.

    Positive/negative values answer "which way does the prediction move when
    this patch is hidden?", unlike the main ADE heatmap which only shows
    unsigned sensitivity.
    """
    metrics = [
        ("delta_endpoint_x", "occluded - base endpoint x (m)"),
        ("delta_endpoint_y", "occluded - base endpoint y (m)"),
        ("delta_final_yaw_deg", "occluded - base final yaw (deg)"),
        ("delta_path_length", "occluded - base path length (m)"),
    ]
    rows = []
    for idx, pil_img in enumerate(pil_images):
        map_idx = None
        for mi, im in enumerate(image_maps):
            if im.get("_pil_idx") == idx:
                map_idx = mi
                break
        if map_idx is not None:
            rows.append((idx, pil_img, map_idx))

    if not rows:
        return

    fig = plt.figure(figsize=(4.5 * len(metrics), 2.6 * len(rows)))
    gs = gridspec.GridSpec(len(rows), len(metrics), hspace=0.35, wspace=0.25)

    for col, (metric_key, title) in enumerate(metrics):
        metric_values = [
            np.asarray(signed_maps.get(metric_key, [])[map_idx], dtype=np.float32)
            for _, _, map_idx in rows
            if map_idx < len(signed_maps.get(metric_key, []))
        ]
        max_abs = max((float(np.max(np.abs(v))) for v in metric_values if v.size > 0), default=0.0)
        if max_abs <= 0:
            max_abs = 1e-6

        for row, (img_idx, pil_img, map_idx) in enumerate(rows):
            ax = fig.add_subplot(gs[row, col])
            arr = np.asarray(signed_maps.get(metric_key, [])[map_idx], dtype=np.float32)
            img_np = np.array(pil_img.convert("RGB"))
            h, w = img_np.shape[:2]
            upsampled = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
            normed = np.clip((upsampled + max_abs) / (2 * max_abs), 0.0, 1.0)
            heatmap = (plt.cm.coolwarm(normed)[:, :, :3] * 255).astype(np.uint8)
            blended = (
                (img_np.astype(np.float32) * 0.45 + heatmap.astype(np.float32) * 0.55).clip(0, 255).astype(np.uint8)
            )
            ax.imshow(blended)
            label = "Current" if img_idx == len(pil_images) - 1 else f"Hist {img_idx}"
            ax.set_title(f"{label}\nmin={arr.min():+.3f} max={arr.max():+.3f}", fontsize=8)
            ax.axis("off")
            if row == 0:
                sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=-max_abs, vmax=max_abs))
                sm.set_array([])
                cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
                cb.set_label(title, fontsize=6)
                cb.ax.tick_params(labelsize=5)

    fig.suptitle(
        f"Sample {sample_id} | Signed Pixel Occlusion Maps\n"
        "Blue = hiding the patch decreases the metric; red = hiding it increases the metric",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {output_path}")


# =====================================================================
# Main
# =====================================================================


def _build_clean_vlm_inputs(
    processor,
    pil_images,
    instruction,
    prompt_path,
    device,
    summary_context: str = "",
    state_context: str = "",
    current_image_only: bool = False,
):
    """
    与 eval_trained_data.py 一致：手动构建干净 inference prompt（无 CoT、无 future tokens）。
    Returns vlm_inputs dict + use_video_mode flag + full_user_text.
    """
    prompt_adapter = load_prompt_adapter(prompt_path)
    _mod = prompt_adapter.prompt_module

    num_frames = len(pil_images)
    use_video_mode = num_frames >= 3

    summary_ctx = ""
    _fmt_summary = getattr(_mod, "format_summary_context", None)
    if callable(_fmt_summary):
        summary_ctx = _fmt_summary(summary_context or "")
    elif summary_context:
        summary_ctx = summary_context
    if state_context:
        summary_ctx = f"{summary_ctx}\n\n{state_context}" if summary_ctx else state_context

    rendered = prompt_adapter.render_sample(
        processor=processor,
        instruction=instruction,
        frames=pil_images,
        use_video_mode=use_video_mode,
        current_image_only=current_image_only,
        summary_context=summary_ctx,
        inference=True,
    )
    sample_images = rendered.images
    sample_videos = rendered.videos
    formatted_texts = [rendered.prompt_text]

    if use_video_mode:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[sample_images] if sample_images else None,
            videos=sample_videos if sample_videos else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
    else:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[sample_images] if sample_images else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

    if current_image_only and use_video_mode:
        visual_memory_inputs = processor(
            text=[""],
            videos=[pil_images],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        if "pixel_values_videos" in visual_memory_inputs:
            vlm_inputs["visual_memory_pixel_values_videos"] = visual_memory_inputs["pixel_values_videos"]
        if "video_grid_thw" in visual_memory_inputs:
            vlm_inputs["visual_memory_video_grid_thw"] = visual_memory_inputs["video_grid_thw"]

    vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}
    full_user_text = ""
    for item in rendered.conversation[-1].get("content", []):
        if item.get("type") == "text":
            full_user_text += str(item.get("text", ""))
    return vlm_inputs, use_video_mode, full_user_text


def _build_und_context_for_visualize(
    model,
    processor,
    pil_images,
    instruction,
    past_actions,
    prompt_path,
    device,
    summary_context: str = "",
    state_context: str = "",
    current_image_only: bool = False,
    visual_memory_pose_delta: torch.Tensor | None = None,
    visual_memory_frame_gaps: torch.Tensor | None = None,
):
    vlm_inputs, _, _ = _build_clean_vlm_inputs(
        processor,
        pil_images,
        instruction,
        prompt_path,
        device,
        summary_context=summary_context,
        state_context=state_context,
        current_image_only=current_image_only,
    )
    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs["attention_mask"],
            pixel_values=vlm_inputs.get("pixel_values"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            visual_memory_pixel_values_videos=vlm_inputs.get("visual_memory_pixel_values_videos"),
            visual_memory_video_grid_thw=vlm_inputs.get("visual_memory_video_grid_thw"),
            visual_memory_pose_delta=visual_memory_pose_delta,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
            past_actions=past_actions,
        )
    understander_condition = condition_result["understander_condition"]
    if isinstance(understander_condition, BatchFeature):
        return understander_condition
    if isinstance(understander_condition, dict):
        return BatchFeature(understander_condition)
    return model.generator.flow_model._get_und_context(understander_condition)


def _compute_self_ratio(attn_weights, und_len):
    """计算 self vs cross attention 比例。"""
    avg_all = attn_weights.float().mean(dim=(0, 1, 2))
    self_sum = avg_all[und_len:].sum().item()
    cross_sum = avg_all[:und_len].sum().item()
    total = self_sum + cross_sum
    return self_sum / total if total > 0 else 0


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]

    if args.output_dir:
        output_dir = args.output_dir
    else:
        ckpt_path = os.path.normpath(args.checkpoint)
        ckpt_name = os.path.basename(ckpt_path)
        step_suffix = ckpt_name
        if ckpt_name.startswith("checkpoint-"):
            try:
                step = int(ckpt_name.split("-", 1)[1])
                step_suffix = f"ckpt{step // 1000}k" if step % 1000 == 0 else f"ckpt{step}"
            except Exception:
                step_suffix = ckpt_name.replace("checkpoint-", "ckpt")
        else:
            step_suffix = ckpt_name
        output_dir = os.path.join(
            OUTPUT_BASE_DIR,
            f"enactive_visualize_generator_attention_{step_suffix}_grid{args.occlusion_grid}",
        )
    args.output_dir = output_dir
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model, dtype = load_model(args.checkpoint, args.device)
    generator = model.generator.flow_model

    processor = None
    vla_dataset = None
    collator = None
    if args.source == "dataset":
        vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)
    else:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.checkpoint, fix_mistral_regex=True)

    # Normalizer
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer

    metadata_path = resolve_metadata_path(args.checkpoint, args.metadata)
    normalizer = MetadataNormalizer(
        metadata_path,
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
            args.checkpoint,
        ),
    )
    if args.source == "closed_loop":
        _attach_action_tokenizer_if_available(
            model,
            processor,
            args.checkpoint,
            metadata_path,
            dtype=dtype,
            device=args.device,
        )

    prompt_path = resolve_prompt_path(args.checkpoint, getattr(args, "prompt_path", None))
    print(f"[info] prompt_path={prompt_path}")
    from enactive.modeling.models.common.state_input import (
        normalize_state_input_mode,
        uses_und_state,
    )
    from enactive.core.prompt.state import format_discrete_state_prompt
    from enactive.modeling.components.visual_memory import resolve_visual_memory_type

    state_input_mode = normalize_state_input_mode(getattr(model.config, "state_input_mode", "gen"))
    visual_memory_type = resolve_visual_memory_type(getattr(model.config, "visual_memory", None))
    current_image_only = bool(visual_memory_type == "video_vit")
    print(f"[info] state_input_mode={state_input_mode}, visual_memory_type={visual_memory_type}")

    _enable_summary = prompt_has_summary(prompt_path)
    print(f"[info] enable_summary={_enable_summary}")
    _summary_stats = {
        "f1": [],
        "exact_match": [],
        "generated_count": 0,
        "gt_count": 0,
        "gen_texts": [],
    }

    if args.source == "dataset":
        from enactive.data.common.dataloaders import is_streaming_vla_dataset

        streaming_dataset = is_streaming_vla_dataset(vla_dataset)
        if args.sample_ids:
            indices = [int(x) for x in args.sample_ids.split(",")]
        elif streaming_dataset:
            indices = list(range(min(args.num_samples, len(vla_dataset))))
        else:
            np.random.seed(42)
            indices = np.random.choice(
                len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False
            ).tolist()

        if streaming_dataset:
            test_subset = IndexedIterableDataset(vla_dataset, indices)
        else:
            test_subset = Subset(vla_dataset, indices)
        test_iter = enumerate(DataLoader(test_subset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0))
        total_samples = len(indices)
    else:
        closed_loop_samples = _load_closed_loop_samples(args, generator, dtype)
        indices = [s["sample_id"] for s in closed_loop_samples]
        test_iter = enumerate(closed_loop_samples)
        total_samples = len(closed_loop_samples)

    print(
        f"\n[info] Visualizing {total_samples} samples from {args.source} (gradient saliency), "
        f"denoise_steps={args.num_inference_steps}, top_pct={args.top_pct}"
    )

    for i, batch in test_iter:
        sample_id = indices[i]
        print(f"\n{'=' * 70}")
        print(f"Sample {sample_id} ({i + 1}/{len(indices)})")
        print(f"{'=' * 70}")

        device = args.device
        ACTION_DIM = 4

        if args.source == "dataset":
            action_input = batch.get("action_input", {})
            action_input_device = {}
            for k, v in action_input.items():
                action_input_device[k] = v.to(device) if isinstance(v, torch.Tensor) else v
            action_input = BatchFeature(action_input_device)
            gt_actions = action_input.get("action")
            past_actions_t = action_input.get("past_actions")
            instruction = batch.get("instruction", [""])[0]
            summary_contexts = batch.get("cot_summary_contexts", [""])
            summary_context = (
                summary_contexts[0] if isinstance(summary_contexts, (list, tuple)) and len(summary_contexts) > 0 else ""
            )
            closed_loop_state = None
            vm_pose_delta = batch.get("visual_memory_pose_delta")
            vm_frame_gaps = batch.get("visual_memory_frame_gaps")
        else:
            action_input = BatchFeature({})
            gt_actions = batch.get("gt_actions")
            past_actions_t = batch.get("past_actions")
            instruction = batch.get("instruction", "")
            summary_context = batch.get("summary_context", "")
            closed_loop_state = batch.get("state")
            vm_pose_delta = batch.get("visual_memory_pose_delta")
            vm_frame_gaps = batch.get("visual_memory_frame_gaps")
        print(f"  Instruction: {instruction}")
        if summary_context:
            print(f"  Summary ctx: {summary_context}")
        state_context = ""
        if uses_und_state(state_input_mode):
            try:
                state_for_prompt = closed_loop_state if closed_loop_state is not None else action_input.get("state")
                state_context = format_discrete_state_prompt(state_for_prompt[0, -1, :4])
            except Exception:
                state_context = ""
            if state_context:
                print(f"  State ctx: {state_context}")

        # ── PIL images ──
        pil_images = []
        if args.source == "dataset":
            understander_images = batch.get("understander_images")
            if understander_images is not None:
                for f_idx in range(understander_images.shape[1]):
                    pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        else:
            pil_images = list(batch["pil_images"])
        num_frames = len(pil_images)
        print(f"  Frames: {num_frames} (video:{max(0, num_frames - 1)} + image:1)")

        # ── Build CLEAN inference prompt ──
        vlm_inputs, _, full_user_text = _build_clean_vlm_inputs(
            processor,
            pil_images,
            instruction,
            prompt_path,
            device,
            summary_context=summary_context,
            state_context=state_context,
            current_image_only=current_image_only,
        )
        input_ids = vlm_inputs["input_ids"]
        attention_mask = vlm_inputs["attention_mask"]

        # ── Summary quality evaluation ──
        # GT summary: parse <summary>...</summary> from goal_texts
        # Generated summary: model._generate_coord_sequences() (same as get_action internal path)
        if _enable_summary:
            _gt_goal_texts = batch.get("goal_texts")
            _gt_goal_str = (
                str(_gt_goal_texts[0]) if isinstance(_gt_goal_texts, (list, tuple)) and _gt_goal_texts else ""
            ) or ""
            _gt_s_match = _re.search(r"<summary>(.*?)</summary>", _gt_goal_str, _re.DOTALL)
            _gt_summary = _gt_s_match.group(1).strip() if _gt_s_match else ""
            if _gt_summary:
                _summary_stats["gt_count"] += 1

            # Always attempt generation to evaluate model's summary output capability
            # NOTE: <summary></summary> are special tokens → skip_special_tokens=True strips them.
            _gen_summary = None
            try:
                _gen_seqs, _, _s_raw_texts, _ = model._generate_coord_sequences(
                    input_ids=vlm_inputs["input_ids"],
                    attention_mask=vlm_inputs["attention_mask"],
                    pixel_values=vlm_inputs.get("pixel_values"),
                    image_grid_thw=vlm_inputs.get("image_grid_thw"),
                    video_grid_thw=vlm_inputs.get("video_grid_thw"),
                    pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
                )
                _s_raw = _s_raw_texts[0] if _s_raw_texts else ""
                # Re-decode with skip_special_tokens=False to preserve <summary> tags
                _s_new_tokens = _gen_seqs[:, vlm_inputs["input_ids"].shape[1] :]
                _s_raw_full = processor.tokenizer.decode(_s_new_tokens[0], skip_special_tokens=False)
                _s_match = _re.search(r"<summary>(.*?)</summary>", _s_raw_full, _re.DOTALL)
                if _s_match:
                    _gen_summary = _s_match.group(1).strip()
                    _summary_stats["generated_count"] += 1

                # Compute F1 only when both GT and generated summary exist
                if _gt_summary and _gen_summary:
                    _sf1 = compute_summary_f1(_gen_summary, _gt_summary)
                    _sem = 1 if _gen_summary.lower() == _gt_summary.lower() else 0
                    _summary_stats["f1"].append(_sf1)
                    _summary_stats["exact_match"].append(_sem)

                _summary_stats["gen_texts"].append((sample_id, _gen_summary, _gt_summary))
                print(f"  Summary GT:  {_gt_summary or '(empty at this timestep)'}")
                print(f"  Summary Gen: {_gen_summary or '(no <summary> tag in output)'}")
                if _gt_summary and _gen_summary:
                    print(f"  Summary F1:  {_summary_stats['f1'][-1]:.3f}")
                print(f"  VLM raw (no special skip): {_s_raw_full[:300]}")
                print(f"  VLM raw (skip special):    {_s_raw[:300]}")
            except Exception as _s_exc:
                print(f"  Summary generation failed: {_s_exc}")
                _summary_stats["gen_texts"].append((sample_id, None, _gt_summary))

        # ── Segment und tokens ──
        segments = segment_und_tokens_hist(input_ids, processor)

        # ── Build und context with hist injection ──
        with torch.no_grad():
            condition_result = model.build_understander_condition(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=vlm_inputs.get("pixel_values"),
                image_grid_thw=vlm_inputs.get("image_grid_thw"),
                pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
                video_grid_thw=vlm_inputs.get("video_grid_thw"),
                visual_memory_pixel_values_videos=vlm_inputs.get("visual_memory_pixel_values_videos"),
                visual_memory_video_grid_thw=vlm_inputs.get("visual_memory_video_grid_thw"),
                visual_memory_pose_delta=vm_pose_delta.to(device) if isinstance(vm_pose_delta, torch.Tensor) else None,
                visual_memory_frame_gaps=vm_frame_gaps.to(device) if isinstance(vm_frame_gaps, torch.Tensor) else None,
                past_actions=past_actions_t,
            )
            understander_condition = condition_result["understander_condition"]
            if isinstance(understander_condition, BatchFeature):
                und_context = understander_condition
            elif isinstance(understander_condition, dict):
                und_context = BatchFeature(understander_condition)
            else:
                und_context = generator._get_und_context(understander_condition)

        actual_und_len = und_context["inputs_embeds"].shape[1]

        # Re-segment after hist injection
        orig_segments = dict(segments)
        hist_shift = 0
        if actual_und_len != len(segments):
            new_segments = {}
            vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ids_list = input_ids[0].tolist()
            positions = [j for j, tid in enumerate(ids_list) if tid == vision_end_id]
            inject_pos = positions[-1] + 1 if positions else 0
            hist_shift = actual_und_len - len(segments)

            for pos, seg in segments.items():
                if pos < inject_pos:
                    new_segments[pos] = seg
                else:
                    new_segments[pos + hist_shift] = seg
            for h in range(hist_shift):
                new_segments[inject_pos + h] = "hist_action"
            segments = new_segments

        seg_counts = defaultdict(int)
        for s in segments.values():
            seg_counts[s] += 1
        print(
            f"  Und: {actual_und_len} tokens | "
            + " | ".join(f"{k}:{v}" for k, v in sorted(seg_counts.items(), key=lambda x: -x[1]))
        )

        # ── Map image tokens to grid & expand video frames ──
        image_grid_thw = vlm_inputs.get("image_grid_thw")
        video_grid_thw = vlm_inputs.get("video_grid_thw")
        image_maps = map_image_tokens_to_grid(input_ids, image_grid_thw, video_grid_thw, segments)

        if current_image_only:
            current_pil_idx = max(0, len(pil_images) - 1)
            for im in image_maps:
                im["_pil_idx"] = current_pil_idx
            current_token_map = image_maps[0] if image_maps else None
            expanded_maps = []
            for f_idx in range(len(pil_images)):
                if f_idx == current_pil_idx and current_token_map is not None:
                    im = dict(current_token_map)
                    im["_pil_idx"] = f_idx
                    im["type"] = "current_image"
                else:
                    im = {
                        "start": 0,
                        "end": 0,
                        "h": args.occlusion_grid,
                        "w": args.occlusion_grid,
                        "type": "visual_memory_frame",
                        "index": f_idx,
                        "_pil_idx": f_idx,
                    }
                expanded_maps.append(im)
            image_maps = expanded_maps
        else:
            pil_idx = 0
            for im in image_maps:
                if im["type"] == "video":
                    im["_pil_idx"] = pil_idx
                    pil_idx += im.get("t", 1)
                else:
                    im["_pil_idx"] = pil_idx
                    pil_idx += 1

            expanded_maps = []
            for im in image_maps:
                if im["type"] == "video" and im.get("t", 1) > 1:
                    t = im["t"]
                    tpf = (im["end"] - im["start"]) // t
                    for f in range(t):
                        expanded_maps.append(
                            {
                                "start": im["start"] + f * tpf,
                                "end": im["start"] + (f + 1) * tpf,
                                "h": im["h"],
                                "w": im["w"],
                                "type": "video_frame",
                                "index": f,
                                "_pil_idx": im["_pil_idx"] + f,
                            }
                        )
                else:
                    expanded_maps.append(im)

        # ── Build state ──
        state = closed_loop_state if closed_loop_state is not None else action_input.get("state")
        if state is None:
            state_dim = generator.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=device, dtype=dtype)

        # ── Compute gradient saliency ──
        print(
            f"  Computing gradient saliency (end-to-end, {args.num_inference_steps} denoise steps, "
            f"{args.num_dit_seeds} seeds)..."
        )
        saliency_result = compute_gradient_saliency(
            generator,
            und_context,
            state,
            num_inference_steps=args.num_inference_steps,
            num_seeds=args.num_dit_seeds,
            valid_action_dim=ACTION_DIM,
        )
        saliency = saliency_result["saliency"]  # [und_len]
        action_pred = saliency_result["action_pred"]
        und_len = actual_und_len

        print(
            f"  Saliency: min={saliency.min():.6f}, max={saliency.max():.6f}, "
            f"mean={saliency.mean():.6f}, nonzero={np.count_nonzero(saliency)}/{len(saliency)}"
        )

        # ── Trajectory metrics ──
        action_pred_4d = action_pred[..., :ACTION_DIM]
        pred_denorm = normalizer.denormalize_action_pred(action_pred_4d)
        gt_4d = gt_actions[..., :ACTION_DIM] if gt_actions is not None else None
        gt_denorm = normalizer.denormalize_action_pred(gt_4d) if gt_4d is not None else None
        pred_np = pred_denorm[0].cpu().float().numpy()
        gt_np = gt_denorm[0].cpu().float().numpy() if gt_denorm is not None else pred_np
        if gt_denorm is not None:
            traj_metrics = compute_trajectory_metrics(pred_denorm, gt_denorm)
            print(
                f"  FDE={traj_metrics['fde']:.4f}, ADE={traj_metrics['ade']:.4f}, "
                f"quality={classify_sample(traj_metrics)}"
            )
        else:
            traj_metrics = {"fde": None, "ade": None, "quality": "closed_loop_no_gt"}
            print("  Closed-loop snapshot: no GT action target in snapshot; plotting prediction only.")

        # ── Segment summary ──
        seg_summary = get_segment_attention_summary(saliency, segments, und_len, self_ratio=0)
        print("  Saliency: " + " | ".join(f"{k}:{v:.1f}%" for k, v in seg_summary.items() if v > 0.5))

        # ── History trajectory ──
        hist_abs = None
        if past_actions_t is not None and past_actions_t.ndim >= 2:
            from enactive.core.geometry.action import relative_action_to_trajectory

            pa = (
                past_actions_t[0].cpu().float().numpy()
                if past_actions_t.ndim == 3
                else past_actions_t.cpu().float().numpy()
            )
            if pa.ndim == 1:
                pa = pa.reshape(1, -1)
            pa_4d = pa[:, :ACTION_DIM]
            if pa_4d.shape[0] > 0:
                pa_reversed_neg = -pa_4d[::-1].copy()
                hist_abs_backward = relative_action_to_trajectory(np.array([0, 0, 0, 0]), pa_reversed_neg, degree=True)
                hist_abs = hist_abs_backward[::-1].copy()

        # ── Per-sample subfolder ──
        sample_stem = f"sample_{sample_id:06d}" if isinstance(sample_id, int) else f"sample_{str(sample_id)}"
        sample_stem = _re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_stem)
        sample_dir = os.path.join(args.output_dir, sample_stem)
        os.makedirs(sample_dir, exist_ok=True)
        token_importance_payload = {
            "sample_id": sample_id,
            "instruction": instruction,
            "summary_context": summary_context,
            "state_context": state_context,
            "hist_shift": int(hist_shift),
            "trajectory_metrics": _jsonify_metrics(traj_metrics),
            "segment_summary": {
                "gradient_saliency": {k: float(v) for k, v in seg_summary.items()},
            },
            "text": {
                "gradient_saliency": collect_text_importance(
                    input_ids=input_ids,
                    orig_segments=orig_segments,
                    per_token_values=saliency,
                    processor=processor,
                    hist_shift=hist_shift,
                ),
                "attention_layers": {},
            },
        }

        # ── Occlusion-based spatial saliency (position-bias-free heatmap) ──
        occlusion_maps = None
        signed_occlusion_maps = None
        if args.occlusion_grid > 0:
            n_regions = args.occlusion_grid**2 * len(expanded_maps)
            n_occ_seeds = min(args.num_dit_seeds, 3)  # occlusion 已有空间平均，3 seeds 足够
            print(
                f"  Computing pixel-level occlusion ({args.occlusion_grid}x{args.occlusion_grid} grid, "
                f"{n_regions} re-runs x {n_occ_seeds} seeds)..."
            )
            all_occ_maps = []
            all_signed_maps = []
            for s in range(n_occ_seeds):
                occ_seed = 42 + s
                baseline_action = run_action_inference(
                    generator,
                    und_context,
                    state,
                    args.num_inference_steps,
                    seed=occ_seed,
                )
                occ_maps_s, signed_maps_s = compute_occlusion_saliency(
                    model,
                    processor,
                    pil_images,
                    instruction,
                    summary_context,
                    state_context,
                    past_actions_t,
                    prompt_path,
                    generator,
                    state,
                    original_action=baseline_action,
                    expanded_maps=expanded_maps,
                    normalizer=normalizer,
                    occlusion_grid=args.occlusion_grid,
                    num_inference_steps=args.num_inference_steps,
                    seed=occ_seed,
                    valid_action_dim=ACTION_DIM,
                    current_image_only=current_image_only,
                    visual_memory_pose_delta=vm_pose_delta.to(device)
                    if isinstance(vm_pose_delta, torch.Tensor)
                    else None,
                    visual_memory_frame_gaps=vm_frame_gaps.to(device)
                    if isinstance(vm_frame_gaps, torch.Tensor)
                    else None,
                    return_signed=True,
                )
                all_occ_maps.append(occ_maps_s)
                all_signed_maps.append(signed_maps_s)
            # Average across seeds
            occlusion_maps = []
            for fi in range(len(expanded_maps)):
                avg_map = np.mean([m[fi] for m in all_occ_maps], axis=0)
                occlusion_maps.append(avg_map)
            signed_occlusion_maps = {}
            for metric_key in all_signed_maps[0]:
                signed_occlusion_maps[metric_key] = []
                for fi in range(len(expanded_maps)):
                    avg_map = np.mean([m[metric_key][fi] for m in all_signed_maps], axis=0)
                    signed_occlusion_maps[metric_key].append(avg_map)
            for mi, om in enumerate(occlusion_maps):
                fidx = expanded_maps[mi].get("_pil_idx", mi)
                print(f"    Frame {fidx}: max_ade={om.max():.4f}, mean_ade={om.mean():.4f}")

        # ── Plot gradient saliency (with occlusion heatmap) ──
        plot_sample(
            sample_id=sample_id,
            pil_images=pil_images,
            image_maps=expanded_maps,
            per_token_attn=saliency,
            orig_segments=orig_segments,
            shifted_segments=segments,
            seg_summary=seg_summary,
            input_ids=input_ids,
            processor=processor,
            pred_traj_np=pred_np,
            gt_traj_np=gt_np,
            hist_abs=hist_abs,
            prompt_text=full_user_text,
            traj_metrics=traj_metrics,
            und_len=und_len,
            hist_shift=hist_shift,
            top_pct=args.top_pct,
            output_path=os.path.join(sample_dir, "gradient_saliency.png"),
            layer_label="Gradient Saliency + Occlusion Heatmap",
            occlusion_maps=occlusion_maps,
        )
        if signed_occlusion_maps is not None:
            plot_signed_occlusion_maps(
                sample_id=sample_id,
                pil_images=pil_images,
                image_maps=expanded_maps,
                signed_maps=signed_occlusion_maps,
                output_path=os.path.join(sample_dir, "signed_occlusion.png"),
            )

        # ==============================================================
        # Part 2: Raw Attention (per-layer)
        # ==============================================================
        print(f"  Extracting attention (layers={target_layers})...")
        with torch.no_grad():
            attn_results = extract_attention_cached_inference(
                generator,
                und_context,
                state,
                num_inference_steps=args.num_inference_steps,
                target_layers=target_layers,
                target_denoise_steps=[0],
            )

        step_data = attn_results.get(0)
        if step_data is not None:
            attn_und_len = step_data["und_len"]

            # Per-layer attention plots
            all_per_token_attn = {}
            for layer in target_layers:
                attn_weights = step_data["weights"].get(layer)
                if attn_weights is None:
                    continue

                per_token_attn = get_per_token_attention(attn_weights, attn_und_len)
                all_per_token_attn[layer] = per_token_attn

                self_ratio = _compute_self_ratio(attn_weights, attn_und_len)
                attn_seg = get_segment_attention_summary(per_token_attn, segments, attn_und_len, self_ratio)
                print(
                    f"  Attn L{layer:>2}: self={self_ratio * 100:.1f}% | "
                    + " | ".join(f"{k}:{v:.1f}%" for k, v in attn_seg.items() if v > 0.5)
                )
                token_importance_payload["segment_summary"][f"attention_layer_{layer}"] = {
                    k: float(v) for k, v in attn_seg.items()
                }
                token_importance_payload["text"]["attention_layers"][str(layer)] = collect_text_importance(
                    input_ids=input_ids,
                    orig_segments=orig_segments,
                    per_token_values=per_token_attn,
                    processor=processor,
                    hist_shift=hist_shift,
                )

                plot_sample(
                    sample_id=sample_id,
                    pil_images=pil_images,
                    image_maps=expanded_maps,
                    per_token_attn=per_token_attn,
                    orig_segments=orig_segments,
                    shifted_segments=segments,
                    seg_summary=attn_seg,
                    input_ids=input_ids,
                    processor=processor,
                    pred_traj_np=pred_np,
                    gt_traj_np=gt_np,
                    hist_abs=hist_abs,
                    prompt_text=full_user_text,
                    traj_metrics=traj_metrics,
                    und_len=attn_und_len,
                    hist_shift=hist_shift,
                    top_pct=args.top_pct,
                    output_path=os.path.join(sample_dir, f"attention_layer_{layer:02d}.png"),
                    layer_label=f"Attention Layer {layer}",
                )

            # Average across all layers
            if len(all_per_token_attn) > 1:
                avg_attn = np.mean(list(all_per_token_attn.values()), axis=0)
                avg_self = np.mean(
                    [
                        _compute_self_ratio(step_data["weights"][layer_idx], attn_und_len)
                        for layer_idx in all_per_token_attn
                    ]
                )
                avg_seg = get_segment_attention_summary(avg_attn, segments, attn_und_len, avg_self)
                print(
                    f"  Attn AVG: self={avg_self * 100:.1f}% | "
                    + " | ".join(f"{k}:{v:.1f}%" for k, v in avg_seg.items() if v > 0.5)
                )

                plot_sample(
                    sample_id=sample_id,
                    pil_images=pil_images,
                    image_maps=expanded_maps,
                    per_token_attn=avg_attn,
                    orig_segments=orig_segments,
                    shifted_segments=segments,
                    seg_summary=avg_seg,
                    input_ids=input_ids,
                    processor=processor,
                    pred_traj_np=pred_np,
                    gt_traj_np=gt_np,
                    hist_abs=hist_abs,
                    prompt_text=full_user_text,
                    traj_metrics=traj_metrics,
                    und_len=attn_und_len,
                    hist_shift=hist_shift,
                    top_pct=args.top_pct,
                    output_path=os.path.join(sample_dir, "attention_average.png"),
                    layer_label=f"Attention Average (L{','.join(str(layer_idx) for layer_idx in all_per_token_attn)})",
                )
                token_importance_payload["segment_summary"]["attention_average"] = {
                    k: float(v) for k, v in avg_seg.items()
                }
                token_importance_payload["text"]["attention_average"] = collect_text_importance(
                    input_ids=input_ids,
                    orig_segments=orig_segments,
                    per_token_values=avg_attn,
                    processor=processor,
                    hist_shift=hist_shift,
                )

        with open(os.path.join(sample_dir, "token_importance.json"), "w", encoding="utf-8") as f:
            json.dump(token_importance_payload, f, ensure_ascii=False, indent=2)

    # ── Summary quality aggregate ──
    if _enable_summary and len(_summary_stats["gen_texts"]) > 0:
        _s_total = len(_summary_stats["gen_texts"])
        _s_gt_n = _summary_stats["gt_count"]
        _s_gen_n = _summary_stats["generated_count"]
        _s_no_gt_n = _s_total - _s_gt_n
        _s_recall_n = sum(1 for _, g, gt in _summary_stats["gen_texts"] if g and gt)
        _s_recall = _s_recall_n / _s_gt_n if _s_gt_n > 0 else 0
        _s_fp_n = sum(1 for _, g, gt in _summary_stats["gen_texts"] if g and not gt)
        _s_fp_rate = _s_fp_n / _s_no_gt_n if _s_no_gt_n > 0 else 0
        _s_avg_f1 = np.mean(_summary_stats["f1"]) if _summary_stats["f1"] else 0
        _s_avg_em = np.mean(_summary_stats["exact_match"]) if _summary_stats["exact_match"] else 0
        print(f"\n{'=' * 70}")
        print(f"Summary Quality ({_s_total} samples, {_s_gt_n} with GT summary)")
        print(f"  Recall:          {_s_recall:.1%} ({_s_recall_n}/{_s_gt_n})")
        print(f"  False Positive:  {_s_fp_rate:.1%} ({_s_fp_n}/{_s_no_gt_n})")
        print(f"  Token F1:        {_s_avg_f1:.3f}")
        print(f"  Exact Match:     {_s_avg_em:.1%}")
        print(f"{'=' * 70}")

        log_path = os.path.join(args.output_dir, "summary_quality.txt")
        with open(log_path, "w", encoding="utf-8") as _lf:
            _lf.write(f"Summary Quality Report\n{'=' * 60}\n")
            _lf.write(f"Total: {_s_total}, GT: {_s_gt_n}, Generated: {_s_gen_n}\n")
            _lf.write(f"Recall: {_s_recall:.1%} ({_s_recall_n}/{_s_gt_n})\n")
            _lf.write(f"False Positive: {_s_fp_rate:.1%} ({_s_fp_n}/{_s_no_gt_n})\n")
            _lf.write(f"Avg Token F1: {_s_avg_f1:.3f}, Exact Match: {_s_avg_em:.1%}\n\n")
            for _sd_idx, _sd_gen, _sd_gt in _summary_stats["gen_texts"]:
                _sd_f1 = compute_summary_f1(_sd_gen or "", _sd_gt or "") if _sd_gen else 0
                _lf.write(f"Sample {_sd_idx}: F1={_sd_f1:.3f}\n")
                _lf.write(f"  GT:  {_sd_gt or '(empty)'}\n")
                _lf.write(f"  Gen: {_sd_gen or '(empty/no <summary> tag)'}\n\n")
        print(f"[saved] {log_path}")

    print(f"\n[done] All visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()
