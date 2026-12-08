#!/usr/bin/env python3
"""
证明（或证伪）视觉信息通过 VLM 自注意力迁移到 text/hist token 的 hidden states。

三个实验：
A) Image Ablation — 灰图/噪声图替换原图后 action 预测是否变化
B) Image Swap — 交换两个样本的图像后 action 是否变化
C) Hidden State Delta — 原图 vs 灰图时 text/hist token hidden state 在各层的余弦距离

运行: cd <repo> && CUDA_VISIBLE_DEVICES=1 uv run python tools/model_interpretability/enactive_prove_visual_info_transfer.py \
  --checkpoint <checkpoint-dir> \
  --device cpu --num_samples 10
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from transformers import BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.runtime.inference.common.image_utils import to_pil_safe as _to_pil_safe
from enactive.core.prompt.config import load_prompt_adapter

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from enactive_analyze_eval_attention import (
    load_model,
    load_eval_dataloader,
    segment_und_tokens_hist,
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis/enactive_prove_visual_info_transfer")


def resolve_metadata_path(checkpoint_path: str, metadata_arg: str | None) -> str:
    if metadata_arg:
        return metadata_arg if os.path.isabs(metadata_arg) else os.path.join(PROJECT_ROOT, metadata_arg)
    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if metadata_path:
        return metadata_path
    raise FileNotFoundError(
        f"No vla_metadata.json found near checkpoint {checkpoint_path}. "
        "Pass --metadata explicitly."
    )


def parse_args():
    p = argparse.ArgumentParser(description="Prove visual info transfer through VLM layers")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--sample_ids", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    p.add_argument("--dataset_config", type=str, default="scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml")
    p.add_argument("--prompt_path", type=str, default="scripts/configs/prompts/cot_4img.py")
    p.add_argument("--metadata", type=str, default="")
    p.add_argument("--num_inference_steps", type=int, default=4)
    return p.parse_args()


def _build_clean_vlm_inputs(
    processor,
    pil_images,
    instruction,
    prompt_path,
    device,
    summary_context: str = "",
):
    """构建干净的 inference prompt（无 CoT、无 future tokens）。"""
    prompt_adapter = load_prompt_adapter(prompt_path)
    prompt_mod = prompt_adapter.prompt_module

    num_frames = len(pil_images)
    use_video_mode = (num_frames >= 3)

    _summary_ctx_str = ""
    _fmt_summary = getattr(prompt_mod, "format_summary_context", None)
    if callable(_fmt_summary):
        _summary_ctx_str = _fmt_summary(summary_context or "")

    rendered = prompt_adapter.render_sample(
        processor=processor,
        instruction=instruction,
        frames=pil_images,
        use_video_mode=use_video_mode,
        summary_context=_summary_ctx_str,
        inference=True,
    )
    formatted_texts = [rendered.prompt_text]
    full_user_text = rendered.user_text

    if use_video_mode:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[rendered.images] if rendered.images else None,
            videos=rendered.videos,
            return_tensors="pt", padding=True, truncation=True,
        )
    else:
        vlm_inputs = processor(
            text=formatted_texts,
            images=[rendered.images],
            return_tensors="pt", padding=True, truncation=True,
        )

    vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}
    return vlm_inputs, use_video_mode, full_user_text


# =====================================================================
# Core functions
# =====================================================================

def build_und_context(model, processor, pil_images, instruction,
                         past_actions, prompt_path, device,
                         summary_context: str = ""):
    """PIL images → vlm_inputs → build_understander_condition → und_context."""
    vlm_inputs, _, _ = _build_clean_vlm_inputs(
        processor, pil_images, instruction, prompt_path, device, summary_context=summary_context
    )
    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs["attention_mask"],
            pixel_values=vlm_inputs.get("pixel_values"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            past_actions=past_actions,
        )
    understander_condition = condition_result["understander_condition"]
    if isinstance(understander_condition, BatchFeature):
        return understander_condition
    elif isinstance(understander_condition, dict):
        return BatchFeature(understander_condition)
    else:
        return model.generator.flow_model._get_und_context(understander_condition)


def run_action_inference(flow_model, und_context, state,
                         num_inference_steps=4, seed=42):
    """Run the same FM inference path as eval, with an optional fixed seed.

    The fixed seed keeps perturbation comparisons clean: original and ablated
    inputs differ only in visual/text content, not in the sampled FM latent.
    """
    with torch.no_grad():
        if seed is not None:
            torch.manual_seed(seed)
        return flow_model._run_inference_denoising(
            und_context=und_context,
            state=state,
            num_inference_steps=num_inference_steps,
        )["action_pred"]


def make_ablated_images(pil_images, mode="gray"):
    """生成 ablated 图片（灰色或噪声），保持尺寸一致。"""
    result = []
    for img in pil_images:
        if mode == "gray":
            result.append(Image.new("RGB", img.size, (128, 128, 128)))
        elif mode == "noise":
            arr = np.random.randint(0, 256, (img.size[1], img.size[0], 3), dtype=np.uint8)
            result.append(Image.fromarray(arr))
    return result


def action_ade(a1, a2):
    """计算两个 action tensor 之间的 ADE（平均位移误差），在 relative action 的累积轨迹上。"""
    p1 = a1[0, :, :2].float().cpu().numpy()
    p2 = a2[0, :, :2].float().cpu().numpy()
    H = min(p1.shape[0], p2.shape[0])
    traj1 = np.cumsum(p1[:H], axis=0)
    traj2 = np.cumsum(p2[:H], axis=0)
    return float(np.mean(np.linalg.norm(traj1 - traj2, axis=1)))


def action_max_dev(a1, a2):
    """最大轨迹偏差。"""
    p1 = a1[0, :, :2].float().cpu().numpy()
    p2 = a2[0, :, :2].float().cpu().numpy()
    H = min(p1.shape[0], p2.shape[0])
    traj1 = np.cumsum(p1[:H], axis=0)
    traj2 = np.cumsum(p2[:H], axis=0)
    return float(np.max(np.linalg.norm(traj1 - traj2, axis=1)))


# =====================================================================
# Experiment C: Hidden state capture via hooks
# =====================================================================

def capture_hidden_states(flow_model, und_context, target_layers):
    """
    在 VLM und forward 中 hook input_layernorm，
    捕获每个 target layer 入口处的 hidden state。

    返回 dict: {layer_idx: Tensor[B, seq_len, hidden_dim]} (CPU, float32)
    """
    captured = {}
    handles = []

    und_model = flow_model.__dict__["_und_model"]
    for li in target_layers:
        layer = und_model.layers[li]

        def hook_fn(module, args, output, layer_idx=li):
            # input_layernorm 的输入 = 进入该层的 hidden state
            inp = args[0] if isinstance(args, tuple) else args
            captured[layer_idx] = inp.detach().float().cpu()

        handles.append(layer.input_layernorm.register_forward_hook(hook_fn))

    with torch.no_grad():
        flow_model._encode_prefix(und_context)

    for h in handles:
        h.remove()

    return captured


def compute_hidden_delta(hs_orig, hs_ablated, segments, target_layers):
    """
    对比原图 vs 灰图的 hidden states，按 segment 类型计算余弦距离。

    Returns: dict[layer] -> dict[seg_type] -> cosine_distance (0=identical, 1=orthogonal)
    """
    results = {}
    seg_types = ["text", "image", "video", "hist_action"]

    for li in target_layers:
        if li not in hs_orig or li not in hs_ablated:
            continue

        h_o = hs_orig[li][0]   # [seq_len, hidden]
        h_a = hs_ablated[li][0]

        layer_result = {}
        for seg_type in seg_types:
            positions = [p for p, s in segments.items()
                         if s == seg_type and p < h_o.shape[0]]
            if len(positions) == 0:
                continue
            pos_t = torch.tensor(positions, dtype=torch.long)
            ho_seg = h_o[pos_t]  # [N, hidden]
            ha_seg = h_a[pos_t]

            # 逐 token cosine similarity 再平均
            cos_sim = F.cosine_similarity(ho_seg, ha_seg, dim=-1)
            cos_dist = 1.0 - cos_sim.mean().item()
            layer_result[seg_type] = cos_dist

        results[li] = layer_result

    return results


# =====================================================================
# Main
# =====================================================================

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    prompt_path = os.path.join(PROJECT_ROOT, args.prompt_path)
    target_layers = [0, 6, 13, 20, 27]

    # ── Load model ──
    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)

    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata), device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    # ── Select samples ──
    if args.sample_ids:
        indices = [int(x) for x in args.sample_ids.split(",")]
    else:
        rng = np.random.RandomState(42)
        indices = sorted(rng.choice(len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False).tolist())
    print(f"Samples: {indices}")

    test_subset = Subset(vla_dataset, indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False,
                             collate_fn=collator, num_workers=0)

    ACTION_DIM = 4
    device = args.device

    # ── Storage for results ──
    ablation_results = []  # Experiment A
    sample_cache = []      # For Experiment B & C

    # ================================================================
    # Phase 1: Per-sample inference (Experiments A & C)
    # ================================================================
    print(f"\n{'='*70}")
    print("Phase 1: Per-sample experiments (A: Ablation, C: Hidden State Delta)")
    print(f"{'='*70}")

    for i, batch in enumerate(test_loader):
        sample_id = indices[i]
        print(f"\n--- Sample {sample_id} ({i+1}/{len(indices)}) ---")

        # ── Extract raw data ──
        action_input = batch.get("action_input", {})
        action_input_device = {}
        for k, v in action_input.items():
            action_input_device[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        action_input = BatchFeature(action_input_device)

        gt_actions = action_input.get("action")
        past_actions_t = action_input.get("past_actions")
        instruction = batch.get("instruction", [""])[0]

        # ── PIL images ──
        understander_images = batch.get("understander_images")
        pil_images = []
        if understander_images is not None:
            for f_idx in range(understander_images.shape[1]):
                pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        print(f"  Frames: {len(pil_images)}, Instruction: {instruction[:60]}...")

        # ── Build state ──
        state = action_input.get("state")
        if state is None:
            state_dim = flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=device, dtype=dtype)

        # ── Seed for this sample ──
        sample_seed = 42 + i

        # ============================================================
        # Experiment A: Image Ablation
        # ============================================================
        print("  [A] Ablation: orig vs gray vs noise...")

        # Original
        ctx_orig = build_und_context(
            model, processor, pil_images, instruction, past_actions_t, prompt_path, device)
        act_orig = run_action_inference(
            flow_model, ctx_orig, state, args.num_inference_steps, seed=sample_seed)

        # Gray
        gray_images = make_ablated_images(pil_images, "gray")
        ctx_gray = build_und_context(
            model, processor, gray_images, instruction, past_actions_t, prompt_path, device)
        act_gray = run_action_inference(
            flow_model, ctx_gray, state, args.num_inference_steps, seed=sample_seed)

        # Noise
        np.random.seed(sample_seed + 1000)
        noise_images = make_ablated_images(pil_images, "noise")
        ctx_noise = build_und_context(
            model, processor, noise_images, instruction, past_actions_t, prompt_path, device)
        act_noise = run_action_inference(
            flow_model, ctx_noise, state, args.num_inference_steps, seed=sample_seed)

        # Denormalize for GT comparison
        act_orig_d = normalizer.denormalize_action_pred(act_orig[..., :ACTION_DIM])
        act_gray_d = normalizer.denormalize_action_pred(act_gray[..., :ACTION_DIM])
        act_noise_d = normalizer.denormalize_action_pred(act_noise[..., :ACTION_DIM])

        gt_4d = gt_actions[..., :ACTION_DIM] if gt_actions is not None else None
        gt_d = normalizer.denormalize_action_pred(gt_4d) if gt_4d is not None else None

        ade_orig_gray = action_ade(act_orig_d, act_gray_d)
        ade_orig_noise = action_ade(act_orig_d, act_noise_d)
        maxdev_orig_gray = action_max_dev(act_orig_d, act_gray_d)
        maxdev_orig_noise = action_max_dev(act_orig_d, act_noise_d)

        if gt_d is not None:
            ade_orig_gt = action_ade(act_orig_d, gt_d)
            ade_gray_gt = action_ade(act_gray_d, gt_d)
            ade_noise_gt = action_ade(act_noise_d, gt_d)
        else:
            ade_orig_gt = ade_gray_gt = ade_noise_gt = float("nan")

        result_a = {
            "sample_id": sample_id,
            "ade_orig_gray": ade_orig_gray,
            "ade_orig_noise": ade_orig_noise,
            "maxdev_orig_gray": maxdev_orig_gray,
            "maxdev_orig_noise": maxdev_orig_noise,
            "ade_orig_gt": ade_orig_gt,
            "ade_gray_gt": ade_gray_gt,
            "ade_noise_gt": ade_noise_gt,
            "delta_gt_ade": ade_gray_gt - ade_orig_gt,
        }
        ablation_results.append(result_a)

        print(f"      ADE(orig,gray)={ade_orig_gray:.4f}  ADE(orig,noise)={ade_orig_noise:.4f}")
        print(f"      ADE(orig,GT)={ade_orig_gt:.4f}  ADE(gray,GT)={ade_gray_gt:.4f}  Δ={result_a['delta_gt_ade']:+.4f}")

        # ============================================================
        # Experiment C: Hidden State Delta
        # ============================================================
        print(f"  [C] Hidden state delta (layers {target_layers})...")

        # Get segments for identifying text/hist/vision positions
        vlm_inputs_orig, _, _ = _build_clean_vlm_inputs(
            processor, pil_images, instruction, prompt_path, device)
        segments = segment_und_tokens_hist(vlm_inputs_orig["input_ids"], processor)

        # Re-segment after hist injection (same logic as enactive_visualize_generator_attention.py)
        actual_len = ctx_orig["inputs_embeds"].shape[1]
        if actual_len != len(segments):
            new_segments = {}
            vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ids_list = vlm_inputs_orig["input_ids"][0].tolist()
            positions = [j for j, tid in enumerate(ids_list) if tid == vision_end_id]
            inject_pos = positions[-1] + 1 if positions else 0
            hist_shift = actual_len - len(segments)
            for pos, seg in segments.items():
                if pos < inject_pos:
                    new_segments[pos] = seg
                else:
                    new_segments[pos + hist_shift] = seg
            for h in range(hist_shift):
                new_segments[inject_pos + h] = "hist_action"
            segments = new_segments

        # Capture hidden states for orig and gray
        hs_orig = capture_hidden_states(flow_model, ctx_orig, target_layers)
        hs_gray = capture_hidden_states(flow_model, ctx_gray, target_layers)

        delta_c = compute_hidden_delta(hs_orig, hs_gray, segments, target_layers)

        for li in target_layers:
            if li in delta_c:
                parts = [f"{k}={v:.4f}" for k, v in delta_c[li].items()]
                print(f"      L{li:>2}: {', '.join(parts)}")

        # ── Cache sample data for Experiment B ──
        sample_cache.append({
            "sample_id": sample_id,
            "pil_images": pil_images,
            "instruction": instruction,
            "past_actions_t": past_actions_t,
            "state": state,
            "act_orig_d": act_orig_d,
            "segments": segments,
            "delta_c": delta_c,
            "seed": sample_seed,
        })

        # Free GPU memory
        del ctx_orig, ctx_gray, ctx_noise
        del act_orig, act_gray, act_noise
        del hs_orig, hs_gray

    # ================================================================
    # Phase 2: Experiment B — Image Swap
    # ================================================================
    print(f"\n{'='*70}")
    print("Phase 2: Experiment B — Image Swap")
    print(f"{'='*70}")

    swap_results = []
    n = len(sample_cache)
    # Swap pairs: (0,1), (2,3), (4,5), ... (or (i, i+1) for consecutive pairs)
    for idx in range(0, n - 1, 2):
        sa = sample_cache[idx]
        sb = sample_cache[idx + 1]
        print(f"\n  Pair ({sa['sample_id']}, {sb['sample_id']})")

        # A's context + B's images
        ctx_a_swapb = build_und_context(
            model, processor, sb["pil_images"], sa["instruction"],
            sa["past_actions_t"], prompt_path, device,
        )
        act_a_swapb = run_action_inference(
            flow_model, ctx_a_swapb, sa["state"],
            args.num_inference_steps, seed=sa["seed"],
        )
        act_a_swapb_d = normalizer.denormalize_action_pred(act_a_swapb[..., :ACTION_DIM])

        # B's context + A's images
        ctx_b_swapa = build_und_context(
            model, processor, sa["pil_images"], sb["instruction"],
            sb["past_actions_t"], prompt_path, device,
        )
        act_b_swapa = run_action_inference(
            flow_model, ctx_b_swapa, sb["state"],
            args.num_inference_steps, seed=sb["seed"],
        )
        act_b_swapa_d = normalizer.denormalize_action_pred(act_b_swapa[..., :ACTION_DIM])

        ade_a_swap = action_ade(sa["act_orig_d"], act_a_swapb_d)
        ade_b_swap = action_ade(sb["act_orig_d"], act_b_swapa_d)
        ade_ab_full = action_ade(sa["act_orig_d"], sb["act_orig_d"])

        swap_results.append({
            "id_a": sa["sample_id"],
            "id_b": sb["sample_id"],
            "ade_a_swap": ade_a_swap,
            "ade_b_swap": ade_b_swap,
            "ade_full_diff": ade_ab_full,
            "ratio_a": ade_a_swap / ade_ab_full * 100 if ade_ab_full > 1e-6 else 0,
            "ratio_b": ade_b_swap / ade_ab_full * 100 if ade_ab_full > 1e-6 else 0,
        })

        print(f"    ADE(A,A_swapB)={ade_a_swap:.4f}  ADE(B,B_swapA)={ade_b_swap:.4f}  "
              f"ADE(A,B)={ade_ab_full:.4f}")
        print(f"    swap/full ratio: A={ade_a_swap/ade_ab_full*100:.1f}%  "
              f"B={ade_b_swap/ade_ab_full*100:.1f}%" if ade_ab_full > 1e-6 else "")

        del ctx_a_swapb, ctx_b_swapa, act_a_swapb, act_b_swapa

    # ================================================================
    # Phase 3: Print Summary Tables
    # ================================================================
    print(f"\n\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")

    # ── Experiment A ──
    print(f"\n{'='*70}")
    print("Experiment A: Image Ablation")
    print(f"{'='*70}")
    print(f"{'Sample':>8} | {'ADE(o,gray)':>11} | {'ADE(o,noise)':>12} | "
          f"{'MaxDev(o,g)':>11} | {'ADE(o,GT)':>9} | {'ADE(g,GT)':>9} | {'Δ GT-ADE':>8}")
    print(f"{'-'*8}-+-{'-'*11}-+-{'-'*12}-+-{'-'*11}-+-{'-'*9}-+-{'-'*9}-+-{'-'*8}")
    for r in ablation_results:
        print(f"{r['sample_id']:>8} | {r['ade_orig_gray']:>11.4f} | {r['ade_orig_noise']:>12.4f} | "
              f"{r['maxdev_orig_gray']:>11.4f} | {r['ade_orig_gt']:>9.4f} | "
              f"{r['ade_gray_gt']:>9.4f} | {r['delta_gt_ade']:>+8.4f}")

    avg_og = np.mean([r["ade_orig_gray"] for r in ablation_results])
    avg_on = np.mean([r["ade_orig_noise"] for r in ablation_results])
    avg_ogt = np.mean([r["ade_orig_gt"] for r in ablation_results])
    avg_ggt = np.mean([r["ade_gray_gt"] for r in ablation_results])
    avg_delta = np.mean([r["delta_gt_ade"] for r in ablation_results])
    print(f"{'MEAN':>8} | {avg_og:>11.4f} | {avg_on:>12.4f} | "
          f"{'':>11} | {avg_ogt:>9.4f} | {avg_ggt:>9.4f} | {avg_delta:>+8.4f}")

    # ── Experiment B ──
    print(f"\n{'='*70}")
    print("Experiment B: Image Swap")
    print(f"{'='*70}")
    print(f"{'Pair(A,B)':>15} | {'ADE(A,swapB)':>12} | {'ADE(B,swapA)':>12} | "
          f"{'ADE(A,B)':>8} | {'ratio_A':>7} | {'ratio_B':>7}")
    print(f"{'-'*15}-+-{'-'*12}-+-{'-'*12}-+-{'-'*8}-+-{'-'*7}-+-{'-'*7}")
    for r in swap_results:
        print(f"({r['id_a']:>6},{r['id_b']:>6}) | {r['ade_a_swap']:>12.4f} | "
              f"{r['ade_b_swap']:>12.4f} | {r['ade_full_diff']:>8.4f} | "
              f"{r['ratio_a']:>6.1f}% | {r['ratio_b']:>6.1f}%")

    if swap_results:
        avg_ratio = np.mean([r["ratio_a"] for r in swap_results] +
                            [r["ratio_b"] for r in swap_results])
        print(f"Mean swap/full ratio: {avg_ratio:.1f}%")

    # ── Experiment C ──
    print(f"\n{'='*70}")
    print("Experiment C: Hidden State Delta (cosine distance, orig vs gray)")
    print(f"{'='*70}")

    # Aggregate across samples
    seg_types_all = ["text", "hist_action", "image", "video"]
    header = f"{'Layer':>5} |"
    for st in seg_types_all:
        header += f" {st:>12}"
    print(header)
    print(f"{'-'*5}-+-" + "-+-".join(["-" * 12] * len(seg_types_all)))

    for li in target_layers:
        row = f"{li:>5} |"
        for st in seg_types_all:
            vals = []
            for sc in sample_cache:
                if li in sc["delta_c"] and st in sc["delta_c"][li]:
                    vals.append(sc["delta_c"][li][st])
            if vals:
                row += f" {np.mean(vals):>12.4f}"
            else:
                row += f" {'N/A':>12}"
        print(row)

    # ================================================================
    # Conclusion
    # ================================================================
    print(f"\n{'='*70}")
    print("CONCLUSION")
    print(f"{'='*70}")

    # Determine which hypothesis is supported
    visual_matters = avg_og > 0.005  # threshold: gray ablation changes action by >0.005
    visual_degrades_gt = avg_delta > 0.001  # removing images makes GT prediction worse

    # Check if text delta grows with layer depth (info migration)
    text_deltas = []
    for li in target_layers:
        vals = [sc["delta_c"][li].get("text", 0) for sc in sample_cache if li in sc["delta_c"]]
        text_deltas.append(np.mean(vals) if vals else 0)

    delta_increases = all(text_deltas[j] <= text_deltas[j+1] + 0.01
                          for j in range(len(text_deltas) - 1))
    text_final_delta = text_deltas[-1] if text_deltas else 0

    print("\n  Exp A — 图像消融:")
    print(f"    平均 ADE(orig, gray) = {avg_og:.4f}")
    print(f"    平均 ADE(orig, noise) = {avg_on:.4f}")
    print(f"    平均 Δ GT-ADE (gray-orig) = {avg_delta:+.4f}")
    if visual_matters:
        print("    → 移除图像后 action 发生显著变化 → 视觉信息有用（排除假说 2）")
    else:
        print("    → 移除图像后 action 几乎不变 → 模型未有效利用视觉信息（假说 2 成立）")

    if visual_degrades_gt:
        print("    → 移除图像后 GT 误差增大 → 原图提供有用的导航信息")

    if swap_results:
        print("\n  Exp B — 图像交换:")
        print(f"    平均 swap/full ADE ratio = {avg_ratio:.1f}%")
        if avg_ratio > 5:
            print("    → 换图导致 action 变化，且变化量 < 完全不同样本 → 视觉信息参与决策但非唯一因素")
        else:
            print("    → 换图对 action 影响极小")

    print("\n  Exp C — Hidden State 迁移:")
    print(f"    Text token cosine distance by layer: {['%.4f' % d for d in text_deltas]}")
    if text_final_delta > 0.01 and delta_increases:
        print("    → text token hidden state 随层数加深与原图偏离越大")
        print("    → 证明: 视觉信息通过 VLM 自注意力逐层迁移到 text token（假说 1 成立）")
    elif text_final_delta > 0.01:
        print("    → text token 受图像影响，但非单调递增")
    else:
        print("    → text token 几乎不受图像影响")

    # Final verdict
    if visual_matters and text_final_delta > 0.01:
        print("\n  最终结论: 假说 1（信息迁移）成立")
        print("    视觉信息有用（Exp A），且通过 VLM 迁移到 text/hist token（Exp C）。")
        print("    Gradient saliency 显示 image <3% 是因为信息已在 VLM 中分散到所有 token。")
    elif visual_matters and text_final_delta <= 0.01:
        print("\n  最终结论: 需进一步调查")
        print("    视觉信息有用（Exp A），但 text token 不受图像影响（Exp C）。")
        print("    可能是梯度路径问题（假说 3）或信息通过其他通道传递。")
    else:
        print("\n  最终结论: 假说 2（视觉无用）可能成立")
        print("    图像消融后 action 几乎不变。模型主要依赖历史轨迹和文本指令。")

    # Save results to file
    results_path = os.path.join(args.output_dir, "results.txt")
    with open(results_path, "w") as f:
        # Re-print summary to file
        f.write("Prove Visual Info Transfer — Results\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Samples: {indices}\n\n")
        f.write(f"Exp A — Avg ADE(orig,gray)={avg_og:.4f}, ADE(orig,noise)={avg_on:.4f}, "
                f"Δ GT-ADE={avg_delta:+.4f}\n")
        if swap_results:
            f.write(f"Exp B — Avg swap/full ratio={avg_ratio:.1f}%\n")
        f.write(f"Exp C — Text cosine dist by layer: {['%.4f' % d for d in text_deltas]}\n")
        f.write(f"\nVisual matters: {visual_matters}\n")
        f.write(f"Text delta grows with depth: {delta_increases}\n")
        f.write(f"Text final delta: {text_final_delta:.4f}\n")
    print(f"\n[done] Results saved to {results_path}")


if __name__ == "__main__":
    main()
