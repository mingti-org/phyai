#!/usr/bin/env python3
"""
原版 Qwen3-VL-2B-Instruct 注意力可视化 — 对比 Enactive generator 版本，验证
"视觉信息通过 VLM self-attention 编码到 text token"是否是架构固有行为。

===========================================================================
方法论
===========================================================================

本脚本对原版 Qwen3-VL（无 hist_action、无 generator/DiT）做与 Enactive 版相同的
两类显著性分析。由于原版 VLM 没有 action 输出，用 next-token logits 替代：

─── 1. 梯度显著性 ───

  手动拆解 Qwen3VLModel.forward()：
    text_embeds = embed_tokens(input_ids)
    image_embeds = ViT(pixel_values) → masked_scatter 到 text_embeds
    inputs_embeds.requires_grad_(True)
    → language_model(inputs_embeds, deepstack, ...) → lm_head → logits
    loss = logits[:, -1, :].norm()  ← last-token logits 的 L2 范数
    loss.backward()
    saliency[i] = grad[0, i, :].norm()  ← 每个 token 的梯度

  对标 Enactive 版（用 action L2 反传），这里用 logits L2 反传。
  如果 image/video token 梯度占比也很低 → 证明信息迁移是 VLM 固有行为。

─── 2. 像素级遮蔽 ───

  和 Enactive 版完全一样：灰化 PIL 区域 → 重跑完整 VLM 流水线。
  比较指标：last-token hidden state 的 L2 变化量（对标 Enactive 的 action ADE）。

─── 输出布局 ───

  Row 0: 各帧图片 + 像素级遮蔽热力图
  Row 1: 左=梯度显著性条形图（image/video/text），右=VLM 生成文本预览
  Row 2: 指令文本逐词梯度着色
  标题: 完整 Instruction（自动换行）

===========================================================================
运行
===========================================================================

  cd <repo> && uv run python tools/model_interpretability/enactive_visualize_generator_attention_vlm.py \\
    --model_path output/Qwen3-VL-2B-Instruct \\
    --device cpu --num_samples 5 --occlusion_grid 4
"""

import argparse
import os
import sys
import textwrap
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from PIL import ImageDraw
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from enactive_analyze_eval_attention import (
    load_eval_dataloader,
    segment_und_tokens_hist,
)
from enactive_visualize_generator_attention import (
    render_text_attention,
    plot_segment_bar,
    map_image_tokens_to_grid,
    _to_pil_safe,
    get_segment_attention_summary,
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis/enactive_visualize_generator_attention_vlm_qwvl2b")


def parse_args():
    p = argparse.ArgumentParser(description="Qwen3-VL-2B attention visualization (no Enactive)")
    p.add_argument("--model_path", type=str, required=True,
                   help="Path to Qwen3-VL-2B-Instruct")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--sample_ids", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    p.add_argument("--top_pct", type=float, default=0.1)
    p.add_argument("--dataset_config", type=str,
                   default="scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml")
    p.add_argument("--prompt_path", type=str,
                   default="scripts/configs/prompts/cot_4img.py")
    p.add_argument("--metadata", type=str, default="")
    p.add_argument("--occlusion_grid", type=int, default=4,
                   help="Occlusion grid NxN (0=disable)")
    # Enactive checkpoint is still needed for dataset loading (collator, tokenizer config)
    p.add_argument("--enactive_checkpoint", type=str,
                   required=True,
                   help="Enactive checkpoint for dataset/collator loading only")
    return p.parse_args()


# =====================================================================
# Model Loading
# =====================================================================

def load_vlm(model_path: str, device: str):
    """加载原版 Qwen3-VL-2B-Instruct。"""
    dtype = torch.bfloat16 if "cuda" in device else torch.float32
    print(f"[load] Loading Qwen3-VL from: {model_path}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=dtype,
        attn_implementation="eager",  # 需要 eager 以支持 output_attentions
    )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    print(f"[load] Qwen3VL, device={device}, dtype={dtype}, attn=eager")
    return model, processor, dtype


# =====================================================================
# VLM Input Construction (no hist_action, generic prompt)
# =====================================================================

def build_vlm_inputs(processor, pil_images, instruction, device):
    """构建原版 VLM 的输入（无 hist_action、无 Enactive prompt config）。"""
    num_frames = len(pil_images)
    use_video_mode = (num_frames >= 3)

    user_content = []
    if use_video_mode:
        user_content.append({"type": "video", "video": pil_images[:-1]})
        user_content.append({"type": "image", "image": pil_images[-1]})
    else:
        for img in pil_images:
            user_content.append({"type": "image", "image": img})

    user_content.append({
        "type": "text",
        "text": (
            "You are a navigation agent. Based on the images, "
            "describe where you should go next.\n\n"
            f"Instruction: {instruction}"
        ),
    })

    conversations = [[{"role": "user", "content": user_content}]]
    formatted_texts = [processor.apply_chat_template(
        conv, tokenize=False, add_generation_prompt=True,
    ) for conv in conversations]

    if use_video_mode:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[[pil_images[-1]]],
            videos=[pil_images[:-1]],
            return_tensors="pt", padding=True, truncation=True,
        )
    else:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[pil_images],
            return_tensors="pt", padding=True, truncation=True,
        )

    vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}
    return vlm_inputs, use_video_mode


# =====================================================================
# Gradient Saliency (VLM: logits L2 反传)
# =====================================================================

def compute_vlm_gradient_saliency(model, vlm_inputs):
    """
    对原版 VLM 计算梯度显著性：last-token logits L2 → inputs_embeds 梯度。

    手动拆解 Qwen3VLModel.forward() 的前半段以获取 inputs_embeds，
    然后 requires_grad 后走 language_model → lm_head → backward。
    """
    inner = model.model  # Qwen3VLModel

    input_ids = vlm_inputs["input_ids"]
    attention_mask = vlm_inputs.get("attention_mask")
    pixel_values = vlm_inputs.get("pixel_values")
    pixel_values_videos = vlm_inputs.get("pixel_values_videos")
    image_grid_thw = vlm_inputs.get("image_grid_thw")
    video_grid_thw = vlm_inputs.get("video_grid_thw")

    # Step 1: text embeddings
    inputs_embeds = inner.get_input_embeddings()(input_ids)

    # Step 2: ViT → masked_scatter (replicate Qwen3VLModel.forward logic)
    image_mask = None
    video_mask = None
    deepstack_image_embeds = None
    deepstack_video_embeds = None

    with torch.no_grad():
        if pixel_values is not None:
            image_embeds_list, deepstack_image_embeds = inner.get_image_features(
                pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds_list, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = inner.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds_list, deepstack_video_embeds = inner.get_video_features(
                pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds_list, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = inner.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    # Build deepstack args
    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        im = image_mask[..., 0]
        vm = video_mask[..., 0]
        visual_pos_masks = im | vm
        deepstack_visual_embeds = []
        im_joint = im[visual_pos_masks]
        vm_joint = vm[visual_pos_masks]
        for img_e, vid_e in zip(deepstack_image_embeds, deepstack_video_embeds):
            joint = img_e.new_zeros(visual_pos_masks.sum(), img_e.shape[-1])
            joint[im_joint, :] = img_e
            joint[vm_joint, :] = vid_e
            deepstack_visual_embeds.append(joint)
    elif image_mask is not None:
        visual_pos_masks = image_mask[..., 0]
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        visual_pos_masks = video_mask[..., 0]
        deepstack_visual_embeds = deepstack_video_embeds

    # Step 3: position_ids
    with torch.no_grad():
        position_ids, rope_deltas = inner.get_rope_index(
            input_ids, image_grid_thw, video_grid_thw, attention_mask=attention_mask)

    # Step 4: detach + requires_grad
    embeds = inputs_embeds.detach().clone().requires_grad_(True)

    # Disable param grads
    prev_grad = {}
    for name, p in model.named_parameters():
        prev_grad[name] = p.requires_grad
        p.requires_grad_(False)

    # Step 5: forward through language_model
    lm_out = inner.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        inputs_embeds=embeds,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
    )
    hidden = lm_out.last_hidden_state  # [1, seq_len, 2048]

    # Step 6: lm_head on last token
    logits_last = model.lm_head(hidden[:, -1, :])  # [1, vocab_size]
    loss = logits_last.norm()
    loss.backward()

    # Step 7: per-token saliency
    saliency = embeds.grad[0].float().norm(dim=-1).cpu().numpy()

    # Restore param grads
    for name, p in model.named_parameters():
        if name in prev_grad:
            p.requires_grad_(prev_grad[name])

    return saliency


# =====================================================================
# VLM Forward (full pipeline, for occlusion baseline)
# =====================================================================

def compute_vlm_attention_distribution(model, vlm_inputs, segments):
    """
    从 VLM 的 self-attention 提取 last-token 对各 token 类型的注意力分布。

    与 gradient saliency 对比，验证 Qwen3-VL 是否存在架构固有的
    "视觉 token 高注意力、低梯度贡献" 矛盾。

    Returns:
        per_layer: dict[int, dict[str, float]]  — 各层各类型注意力百分比
        avg: dict[str, float]  — 跨层平均
    """
    seq_len = vlm_inputs["input_ids"].shape[1]

    try:
        with torch.no_grad():
            outputs = model(
                input_ids=vlm_inputs["input_ids"],
                attention_mask=vlm_inputs.get("attention_mask"),
                pixel_values=vlm_inputs.get("pixel_values"),
                pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
                image_grid_thw=vlm_inputs.get("image_grid_thw"),
                video_grid_thw=vlm_inputs.get("video_grid_thw"),
                output_attentions=True,
            )
    except Exception as e:
        print(f"  [warn] Failed to extract attention: {e}")
        return None, None

    attentions = getattr(outputs, "attentions", None)
    if attentions is None:
        print("  [warn] Model did not return attention weights "
              "(check attn_implementation='eager')")
        return None, None

    n_layers = len(attentions)

    # token type → positions
    type_pos = defaultdict(list)
    for pos, stype in segments.items():
        if pos < seq_len:
            type_pos[stype].append(pos)

    check_layers = sorted(set(
        max(0, min(layer_idx, n_layers - 1))
        for layer_idx in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]
    ))

    per_layer = {}
    for li in check_layers:
        attn_w = attentions[li]  # [1, heads, seq, seq]
        # head 平均, last-token 的注意力分布
        avg_attn = attn_w[0].float().mean(dim=0)  # [seq, seq]
        last_attn = avg_attn[-1, :seq_len]  # [seq_len]

        type_attn = {}
        for stype, positions in type_pos.items():
            type_attn[stype] = last_attn[positions].sum().item()
        total = sum(type_attn.values())
        if total > 0:
            type_attn = {k: v / total * 100 for k, v in type_attn.items()}
        per_layer[li] = type_attn

    # 跨层平均
    avg = defaultdict(float)
    for la in per_layer.values():
        for k, v in la.items():
            avg[k] += v
    n = len(per_layer)
    avg = {k: v / n for k, v in avg.items()} if n else {}

    # 释放大张量
    del attentions, outputs
    return per_layer, dict(avg)


def vlm_forward_last_hidden(model, vlm_inputs):
    """跑完整 VLM forward，返回 last-token 的 hidden state。"""
    with torch.no_grad():
        outputs = model.model(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs.get("attention_mask"),
            pixel_values=vlm_inputs.get("pixel_values"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
        )
    return outputs.last_hidden_state[:, -1, :]  # [1, hidden_dim]


# =====================================================================
# Pixel-Level Occlusion
# =====================================================================

def compute_occlusion_saliency_vlm(
    model, processor, pil_images, instruction, device,
    original_hidden, expanded_maps,
    occlusion_grid=4,
):
    """
    像素级遮蔽：灰化 PIL 区域 → 重跑 VLM → 比较 last-token hidden state 变化。
    """
    results = []
    for frame_map in expanded_maps:
        pil_idx = frame_map.get("_pil_idx", 0)
        orig_img = pil_images[pil_idx]
        w_img, h_img = orig_img.size

        saliency = np.zeros((occlusion_grid, occlusion_grid))
        for r in range(occlusion_grid):
            for c in range(occlusion_grid):
                y0 = r * h_img // occlusion_grid
                y1 = (r + 1) * h_img // occlusion_grid
                x0 = c * w_img // occlusion_grid
                x1 = (c + 1) * w_img // occlusion_grid

                img_mod = orig_img.copy()
                draw = ImageDraw.Draw(img_mod)
                draw.rectangle([x0, y0, x1, y1], fill=(128, 128, 128))

                pil_mod = list(pil_images)
                pil_mod[pil_idx] = img_mod

                vlm_inputs_mod, _ = build_vlm_inputs(
                    processor, pil_mod, instruction, device)
                hidden_mod = vlm_forward_last_hidden(model, vlm_inputs_mod)

                diff = (original_hidden - hidden_mod).float()
                saliency[r, c] = diff.norm().item()

        results.append(saliency)
    return results


# =====================================================================
# Plot Assembly
# =====================================================================

def plot_sample_vlm(
    sample_id, pil_images, image_maps, saliency, segments,
    seg_summary, input_ids, processor, instruction,
    top_pct, output_path, generated_text,
    occlusion_maps=None,
):
    """组装 VLM 版可视化图。"""
    len(saliency)
    global_threshold = (np.percentile(saliency, (1 - top_pct) * 100)
                        if len(saliency) > 3 else saliency.max())

    num_images = max(len(pil_images), 1)
    fig = plt.figure(figsize=(5 * num_images, 14))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.0, 1.2, 0.5], hspace=0.25)

    # ── Row 0: Images with heatmap ──
    gs_img = gridspec.GridSpecFromSubplotSpec(1, num_images, subplot_spec=gs[0], wspace=0.05)
    for idx, pil_img in enumerate(pil_images):
        ax = fig.add_subplot(gs_img[0, idx])

        occ_map = None
        if occlusion_maps is not None:
            for mi, im in enumerate(image_maps):
                if im.get("_pil_idx") == idx and mi < len(occlusion_maps):
                    occ_map = occlusion_maps[mi]
                    break

        if occ_map is not None and occ_map.max() > occ_map.min():
            img_np = np.array(pil_img.convert("RGB"))
            h, w = img_np.shape[:2]
            o_min, o_max = occ_map.min(), occ_map.max()
            norm_map = ((occ_map - o_min) / (o_max - o_min)).astype(np.float32)
            upsampled = cv2.resize(norm_map, (w, h), interpolation=cv2.INTER_LINEAR)
            heatmap = (plt.cm.jet(upsampled)[:, :, :3] * 255).astype(np.uint8)
            alpha = 0.55
            blended = (img_np.astype(np.float32) * (1 - alpha) +
                        heatmap.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
            ax.imshow(blended)
            sm = plt.cm.ScalarMappable(cmap="jet",
                                        norm=plt.Normalize(vmin=o_min, vmax=o_max))
            sm.set_array([])
            cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label("hidden L2", fontsize=6)
            cb.ax.tick_params(labelsize=5)
        else:
            ax.imshow(np.array(pil_img))

        # Frame saliency share
        matched_map = None
        for im in image_maps:
            if im.get("_pil_idx") == idx:
                matched_map = im
                break
        is_current = (idx == num_images - 1)
        frame_label = "Current (img)" if is_current else f"Hist {idx} (vid)"
        if matched_map is not None:
            token_slice = saliency[matched_map["start"]:matched_map["end"]]
            total = saliency.sum()
            pct = token_slice.sum() / total * 100 if total > 0 else 0
            ax.set_title(f"{frame_label} ({pct:.1f}%)", fontsize=9)
        else:
            ax.set_title(frame_label, fontsize=9)
        ax.axis("off")

    # ── Row 1: Bar chart + generated text ──
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.3)
    ax_bar = fig.add_subplot(gs_mid[0, 0])
    ax_gen = fig.add_subplot(gs_mid[0, 1])

    plot_segment_bar(ax_bar, seg_summary)

    # Generated text preview
    ax_gen.axis("off")
    ax_gen.set_title("VLM Generated Text", fontsize=10, fontweight="bold")
    wrapped_gen = textwrap.fill(generated_text.strip(), width=60) if generated_text else "(no generation)"
    ax_gen.text(0.05, 0.95, wrapped_gen, transform=ax_gen.transAxes,
                fontsize=8, verticalalignment="top", fontfamily="monospace",
                wrap=True)

    # ── Row 2: Instruction text attention ──
    ax_text = fig.add_subplot(gs[2])
    ax_text.set_title("Instruction Word Saliency (gray=low, red=high, bold=top-10%)",
                       fontsize=9, loc="left", style="italic")
    # For VLM there's no hist_shift, segments == orig_segments
    render_text_attention(ax_text, input_ids, segments, segments,
                          saliency, processor, hist_shift=0, top_pct=top_pct,
                          global_threshold=global_threshold)

    # Title
    wrapped = textwrap.fill(instruction.strip(), width=70)
    fig.suptitle(
        f"Sample {sample_id} | Qwen3-VL-2B Gradient Saliency + Occlusion\n"
        f"Instruction: {wrapped}",
        fontsize=11, fontweight="bold", y=0.99,
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {output_path}")


# =====================================================================
# Main
# =====================================================================

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load VLM
    model, vlm_processor, dtype = load_vlm(args.model_path, args.device)
    device = args.device

    # Load dataset (reuse Enactive infrastructure for data loading only)
    from enactive.modeling.models.common.registry import load_enactive_model
    enactive_dtype = torch.bfloat16 if "cuda" in device else torch.float32
    enactive_model = load_enactive_model(args.enactive_checkpoint, torch_dtype=enactive_dtype)
    # We only need the dataset, not the Enactive model on device
    vla_dataset, collator, enactive_processor = load_eval_dataloader(
        enactive_model, args.enactive_checkpoint, args)
    del enactive_model  # free memory

    # Determine samples
    if args.sample_ids:
        indices = [int(x) for x in args.sample_ids.split(",")]
    else:
        np.random.seed(42)
        indices = np.random.choice(
            len(vla_dataset),
            size=min(args.num_samples, len(vla_dataset)),
            replace=False,
        ).tolist()

    print(f"\n[info] VLM visualization: {len(indices)} samples, "
          f"occlusion_grid={args.occlusion_grid}")

    test_subset = Subset(vla_dataset, indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False,
                             collate_fn=collator, num_workers=0)

    for i, batch in enumerate(test_loader):
        sample_id = indices[i]
        print(f"\n{'='*70}")
        print(f"Sample {sample_id} ({i+1}/{len(indices)})")
        print(f"{'='*70}")

        instruction = batch.get("instruction", [""])[0]
        print(f"  Instruction: {instruction}")

        # ── PIL images ──
        understander_images = batch.get("understander_images")
        pil_images = []
        if understander_images is not None:
            for f_idx in range(understander_images.shape[1]):
                pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        print(f"  Frames: {len(pil_images)}")

        # ── Build VLM inputs ──
        vlm_inputs, _ = build_vlm_inputs(
            vlm_processor, pil_images, instruction, device)
        input_ids = vlm_inputs["input_ids"]

        # ── Segment tokens ──
        segments = segment_und_tokens_hist(input_ids, vlm_processor)
        und_len = input_ids.shape[1]

        seg_counts = defaultdict(int)
        for s in segments.values():
            seg_counts[s] += 1
        print(f"  Und: {und_len} tokens | " +
              " | ".join(f"{k}:{v}" for k, v in sorted(seg_counts.items(), key=lambda x: -x[1])))

        # ── Map image tokens to grid ──
        image_grid_thw = vlm_inputs.get("image_grid_thw")
        video_grid_thw = vlm_inputs.get("video_grid_thw")
        image_maps = map_image_tokens_to_grid(
            input_ids, image_grid_thw, video_grid_thw, segments)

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
                    expanded_maps.append({
                        "start": im["start"] + f * tpf,
                        "end": im["start"] + (f + 1) * tpf,
                        "h": im["h"], "w": im["w"],
                        "type": "video_frame", "index": f,
                        "_pil_idx": im["_pil_idx"] + f,
                    })
            else:
                expanded_maps.append(im)

        # ── Gradient saliency ──
        print("  Computing gradient saliency (logits L2 → inputs_embeds)...")
        saliency = compute_vlm_gradient_saliency(model, vlm_inputs)
        print(f"  Saliency: min={saliency.min():.6f}, max={saliency.max():.6f}, "
              f"mean={saliency.mean():.6f}")

        seg_summary = get_segment_attention_summary(
            saliency, segments, und_len, self_ratio=0)
        print("  Saliency: " +
              " | ".join(f"{k}:{v:.1f}%" for k, v in seg_summary.items() if v > 0.5))

        # ── Attention distribution (last-token → all tokens) ──
        print("  Computing attention distribution...")
        per_layer_attn, avg_attn = compute_vlm_attention_distribution(
            model, vlm_inputs, segments)
        if avg_attn:
            print("  Attention AVG: " +
                  " | ".join(f"{k}:{v:.1f}%" for k, v in
                             sorted(avg_attn.items(), key=lambda x: -x[1])))
            # Gradient vs Attention comparison
            print("  === Gradient vs Attention Comparison (VLM Base) ===")
            all_types = sorted(set(list(seg_summary.keys()) + list(avg_attn.keys())))
            for stype in all_types:
                grad_pct = seg_summary.get(stype, 0)
                attn_pct = avg_attn.get(stype, 0)
                diff = grad_pct - attn_pct
                print(f"    {stype:>10}: Grad={grad_pct:5.1f}%  Attn={attn_pct:5.1f}%  Diff={diff:+6.1f}pp")
            if per_layer_attn:
                print("  --- Per-Layer Attention ---")
                for li in sorted(per_layer_attn.keys()):
                    parts = " | ".join(f"{k}:{v:.1f}%"
                                       for k, v in sorted(per_layer_attn[li].items(),
                                                          key=lambda x: -x[1]))
                    print(f"    L{li:2d}: {parts}")

        # ── Generate text preview ──
        print("  Generating text preview...")
        with torch.no_grad():
            gen_ids = model.generate(
                **{k: v for k, v in vlm_inputs.items()},
                max_new_tokens=64,
                do_sample=False,
            )
        gen_text = vlm_processor.decode(
            gen_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  Generated: {gen_text[:100]}...")

        # ── Per-sample subfolder ──
        sample_dir = os.path.join(args.output_dir, f"sample_{sample_id:06d}")
        os.makedirs(sample_dir, exist_ok=True)

        # ── Pixel-level occlusion ──
        occlusion_maps = None
        if args.occlusion_grid > 0:
            original_hidden = vlm_forward_last_hidden(model, vlm_inputs)
            n_regions = args.occlusion_grid ** 2 * len(expanded_maps)
            print(f"  Computing pixel-level occlusion ({args.occlusion_grid}x{args.occlusion_grid} grid, "
                  f"{n_regions} full-pipeline re-runs)...")
            occlusion_maps = compute_occlusion_saliency_vlm(
                model, vlm_processor, pil_images, instruction, device,
                original_hidden, expanded_maps,
                occlusion_grid=args.occlusion_grid,
            )
            for mi, om in enumerate(occlusion_maps):
                fidx = expanded_maps[mi].get("_pil_idx", mi)
                print(f"    Frame {fidx}: max={om.max():.4f}, mean={om.mean():.4f}")

        # ── Plot ──
        plot_sample_vlm(
            sample_id=sample_id, pil_images=pil_images,
            image_maps=expanded_maps, saliency=saliency,
            segments=segments, seg_summary=seg_summary,
            input_ids=input_ids, processor=vlm_processor,
            instruction=instruction, top_pct=args.top_pct,
            output_path=os.path.join(sample_dir, "gradient_saliency.png"),
            generated_text=gen_text,
            occlusion_maps=occlusion_maps,
        )

    print(f"\n[done] All visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()
