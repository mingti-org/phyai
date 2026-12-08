"""
诊断视觉依赖性：模型是否过度依赖历史轨迹惯性而非视觉导航？

===========================================================================
背景与动机
===========================================================================

梯度显著性分析显示：generator 的 inputs_embeds 梯度中 hist_action 占 59%、text 占
38%、image/video 仅占 2%。这引出一个关键疑问：模型是否学到了 shortcut —— 仅靠
历史轨迹惯性外推，而非真正利用视觉信息做导航决策？

但梯度占比低不等于视觉不重要。VLM 28 层 self-attention 会把视觉语义融合到 text
和 hist token 中（信息迁移），使得 generator 看到的 text embedding 已包含视觉信息。
因此，需要 **因果消融实验** 来定量回答这个问题。

===========================================================================
方法论：四组消融实验
===========================================================================

每个样本跑 4 个条件，通过对比 action 输出变化来测量各信号源的因果贡献。
所有条件都从 PIL 图片开始重跑完整流水线（ViT → VLM → hist 注入 → generator），
确保消融发生在信息融合之前。

─── 实验 1：Image Ablation by Quality Group ───

  条件：原图 vs 灰图（所有帧替换为 RGB=128 纯灰）
  指标：
    - visual_impact = ADE(action_原图, action_灰图)
      → 去掉视觉后 action 输出变化多少（原始空间，不比较 GT）
    - gt_degradation = ADE(action_灰图, GT) - ADE(action_原图, GT)
      → 去掉视觉后预测精度恶化多少
  按 good/medium/bad 分组统计，检验视觉贡献是否在各质量等级都存在。

  解读：
    如果 visual_impact 很小 → 模型确实没用视觉（shortcut 假设成立）
    如果 visual_impact 大且 gt_degradation > 0 → 视觉是有效的导航信号

─── 实验 2：Turning Point Analysis ───

  从 GT 动作序列中检测转弯点（|delta_yaw| > 阈值的 timestep），统计：
    - 每样本转弯次数、最大转弯角、累积转弯角、路径长度
  按质量分组，检验 bad 样本是否集中在需要视觉导航决策的转弯场景。

  解读：
    如果 bad 样本转弯多 → 模型在需要"看路"的场景失败 → 视觉利用不足
    如果 bad 样本转弯不多 → 失败原因不在转弯，需要其他解释

─── 实验 3：History Ablation ───

  条件：原图+原历史 vs 原图+零历史（past_actions 全零）
  指标：
    - hist_impact = ADE(action_原始, action_零历史)
    - V/H ratio = visual_impact / hist_impact
  按质量分组对比。

  解读：
    V/H > 1 → 视觉比历史更重要（正常）
    V/H < 0.3 → 严重依赖历史惯性（shortcut 假设成立）
    V/H ∈ [0.3, 0.7] → 偏向历史但视觉有一定作用

─── 实验 4：Cross Ablation ───

  四个条件的完整对比：
    - original: 原图 + 原历史
    - no_image: 灰图 + 原历史
    - no_history: 原图 + 零历史
    - no_both: 灰图 + 零历史（纯文本基线）
  所有条件都算 ADE vs GT。

  解读：
    如果 ADE(no_both) ≈ ADE(original) → 模型靠纯文本模板匹配（严重问题）
    如果 ADE(no_both) >> ADE(original) → 视觉和/或历史是有效信号

===========================================================================
自动诊断逻辑
===========================================================================

根据 V/H ratio 和 text-only degradation 自动输出结论：
  - V/H < 0.3: 严重依赖历史轨迹，建议增加视觉训练信号
  - V/H ∈ [0.3, 0.7): 偏向历史但视觉有一定作用
  - V/H >= 0.7: 视觉和历史依赖较均衡（正常）
  - ADE(no_both) / ADE(orig) < 1.5: 警告——可能靠文本模板匹配

===========================================================================
运行
===========================================================================

  cd <repo> && CUDA_VISIBLE_DEVICES=2 uv run python tools/model_interpretability/enactive_diagnose_visual_dependency.py \\
    --checkpoint <checkpoint-dir> \\
    --device cuda:0 --num_samples 100

计算开销：每样本 4 次全流水线推理 ≈ 3s，100 样本 ≈ 5 分钟。

依赖：
  - enactive_prove_visual_info_transfer.py: build_und_context(), run_action_inference(),
    make_ablated_images(), action_ade()
  - enactive_analyze_eval_attention.py: load_model(), load_eval_dataloader(),
    compute_trajectory_metrics(), classify_sample()
  - enactive_visualize_generator_attention.py: _build_clean_vlm_inputs(), _to_pil_safe()
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from enactive_analyze_eval_attention import (
    load_model, load_eval_dataloader, compute_trajectory_metrics, classify_sample,
)
from enactive_visualize_generator_attention import _to_pil_safe
from enactive_prove_visual_info_transfer import (
    build_und_context, run_action_inference, make_ablated_images, action_ade,
)
from sample_sources import select_eval_dataset

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis/enactive_diagnose_visual_dependency")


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
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    p.add_argument("--dataset_config", type=str, default="scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml")
    p.add_argument("--prompt_path", type=str, default="scripts/configs/prompts/cot_4img.py")
    p.add_argument("--metadata", type=str, default="")
    p.add_argument("--context_mix", type=str, default="none=1.0")
    p.add_argument("--sample_ids", type=str, default="")
    p.add_argument("--num_inference_steps", type=int, default=4)
    return p.parse_args()


def detect_turning_points(gt_actions_np, threshold_yaw_deg=25.0):
    """从 GT 动作中检测转弯点。gt_actions_np: [H, 4] (dx, dy, dz, dyaw_deg)"""
    dyaw = gt_actions_np[:, 3]  # delta yaw per step
    dx = gt_actions_np[:, 0]
    dy = gt_actions_np[:, 1]

    abs_x = np.cumsum(dx)
    abs_y = np.cumsum(dy)
    total_path = np.sqrt(abs_x[-1]**2 + abs_y[-1]**2)

    turning_steps = np.where(np.abs(dyaw) > threshold_yaw_deg)[0]
    max_yaw = np.abs(dyaw).max()
    cum_yaw = np.abs(dyaw).sum()

    return {
        "n_turns": len(turning_steps),
        "max_yaw_change": float(max_yaw),
        "cumulative_yaw": float(cum_yaw),
        "total_path_length": float(total_path),
        "turning_steps": turning_steps.tolist(),
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device
    ACTION_DIM = 4

    # Load model
    model, dtype = load_model(args.checkpoint, device)
    flow_model = model.generator.flow_model

    # Load data
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)

    # Normalizer
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    metadata_path = resolve_metadata_path(args.checkpoint, args.metadata)
    normalizer = MetadataNormalizer(
        metadata_path, device=device,
        dtype=torch.bfloat16 if "cuda" in device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
    )

    prompt_path = os.path.join(PROJECT_ROOT, args.prompt_path)

    # Sample selection
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    streaming_dataset = is_streaming_vla_dataset(vla_dataset)
    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
        n = len(indices)
    elif streaming_dataset:
        n = min(args.num_samples, len(vla_dataset))
        indices = list(range(n))
    else:
        np.random.seed(42)
        n = min(args.num_samples, len(vla_dataset))
        indices = np.random.choice(len(vla_dataset), size=n, replace=False).tolist()

    print(f"\n[info] Diagnosing visual dependency on {n} samples, ckpt={args.checkpoint}")

    test_subset = select_eval_dataset(vla_dataset, indices)
    test_loader = DataLoader(test_subset, batch_size=1, shuffle=False,
                             collate_fn=collator, num_workers=0)

    # ── Collect per-sample data ──
    records = []
    for i, batch in enumerate(test_loader):
        sample_id = indices[i]
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{n}] sample {sample_id}...")

        action_input = batch.get("action_input", {})
        action_input_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                           for k, v in action_input.items()}
        action_input_dev = BatchFeature(action_input_dev)

        gt_actions = action_input_dev.get("action")
        past_actions_t = action_input_dev.get("past_actions")
        instruction = batch.get("instruction", [""])[0]

        # PIL images
        understander_images = batch.get("understander_images")
        pil_images = []
        if understander_images is not None:
            for f_idx in range(understander_images.shape[1]):
                pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        if not pil_images:
            continue

        # State
        state = action_input_dev.get("state")
        if state is None:
            state_dim = flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=device, dtype=dtype)

        seed = 42 + i

        # ── Condition 1: Original ──
        und_orig = build_und_context(
            model, processor, pil_images, instruction, past_actions_t, prompt_path, device)
        action_orig = run_action_inference(flow_model, und_orig, state,
                                           args.num_inference_steps, seed)

        # ── Condition 2: Gray images ──
        gray_images = make_ablated_images(pil_images, mode="gray")
        und_gray = build_und_context(
            model, processor, gray_images, instruction, past_actions_t, prompt_path, device)
        action_gray = run_action_inference(flow_model, und_gray, state,
                                           args.num_inference_steps, seed)

        # ── Condition 3: No history (zero past_actions) ──
        if past_actions_t is not None:
            zero_hist = torch.zeros_like(past_actions_t)
        else:
            zero_hist = None
        und_no_hist = build_und_context(
            model, processor, pil_images, instruction, zero_hist, prompt_path, device)
        action_no_hist = run_action_inference(flow_model, und_no_hist, state,
                                              args.num_inference_steps, seed)

        # ── Condition 4: No image + No history ──
        und_no_both = build_und_context(
            model, processor, gray_images, instruction, zero_hist, prompt_path, device)
        action_no_both = run_action_inference(flow_model, und_no_both, state,
                                              args.num_inference_steps, seed)

        # ── Metrics ──
        visual_impact = action_ade(action_orig, action_gray)
        hist_impact = action_ade(action_orig, action_no_hist)

        # Denormalize for GT comparison
        gt_4d = gt_actions[..., :ACTION_DIM] if gt_actions is not None else None
        pred_4d = action_orig[..., :ACTION_DIM]
        gt_denorm = normalizer.denormalize_action_pred(gt_4d) if gt_4d is not None else None
        pred_denorm = normalizer.denormalize_action_pred(pred_4d)
        gray_denorm = normalizer.denormalize_action_pred(action_gray[..., :ACTION_DIM])
        no_hist_denorm = normalizer.denormalize_action_pred(action_no_hist[..., :ACTION_DIM])
        no_both_denorm = normalizer.denormalize_action_pred(action_no_both[..., :ACTION_DIM])

        traj_metrics = compute_trajectory_metrics(pred_denorm, gt_denorm)
        quality = classify_sample(traj_metrics)

        ade_orig_gt = action_ade(pred_denorm, gt_denorm) if gt_denorm is not None else 0.0
        ade_gray_gt = action_ade(gray_denorm, gt_denorm) if gt_denorm is not None else 0.0
        ade_no_hist_gt = action_ade(no_hist_denorm, gt_denorm) if gt_denorm is not None else 0.0
        ade_no_both_gt = action_ade(no_both_denorm, gt_denorm) if gt_denorm is not None else 0.0

        # Turning points from denormalized GT
        gt_np = gt_denorm[0].cpu().float().numpy() if gt_denorm is not None else None
        turn_info = detect_turning_points(gt_np) if gt_np is not None else {
            "n_turns": 0, "max_yaw_change": 0, "cumulative_yaw": 0,
            "total_path_length": 0, "turning_steps": [],
        }

        records.append({
            "sample_id": sample_id,
            "quality": quality,
            "fde": traj_metrics["fde"],
            "ade_orig_gt": ade_orig_gt,
            "ade_gray_gt": ade_gray_gt,
            "ade_no_hist_gt": ade_no_hist_gt,
            "ade_no_both_gt": ade_no_both_gt,
            "visual_impact": visual_impact,
            "hist_impact": hist_impact,
            **turn_info,
        })

    # =====================================================================
    # Report
    # =====================================================================
    groups = defaultdict(list)
    for r in records:
        groups[r["quality"]].append(r)

    lines = []

    def pr(s=""):
        print(s)
        lines.append(s)

    pr("=" * 70)
    pr("Visual Dependency Diagnostic Report")
    pr(f"Checkpoint: {args.checkpoint} | Samples: {len(records)}")
    pr("=" * 70)

    # ── Experiment 1: Image Ablation by Quality ──
    pr(f"\n{'='*70}")
    pr("Experiment 1: Image Ablation by Quality Group")
    pr(f"{'='*70}")
    pr(f"{'Quality':>8} | {'N':>3} | {'visual_impact':>14} | {'gt_degrad':>10} | {'ADE_orig':>9} | {'ADE_gray':>9}")
    pr(f"{'-'*8}-+-{'-'*3}-+-{'-'*14}-+-{'-'*10}-+-{'-'*9}-+-{'-'*9}")
    for q in ["good", "medium", "bad"]:
        g = groups.get(q, [])
        if not g:
            continue
        vi = np.mean([r["visual_impact"] for r in g])
        ao = np.mean([r["ade_orig_gt"] for r in g])
        ag = np.mean([r["ade_gray_gt"] for r in g])
        pr(f"{q:>8} | {len(g):>3} | {vi:>14.4f} | {ag - ao:>+10.4f} | {ao:>9.4f} | {ag:>9.4f}")

    # ── Experiment 2: Turning Points ──
    pr(f"\n{'='*70}")
    pr("Experiment 2: Turning Point Analysis by Quality")
    pr(f"{'='*70}")
    pr(f"{'Quality':>8} | {'N':>3} | {'avg_turns':>10} | {'max_yaw':>8} | {'cum_yaw':>8} | {'path_len':>9}")
    pr(f"{'-'*8}-+-{'-'*3}-+-{'-'*10}-+-{'-'*8}-+-{'-'*8}-+-{'-'*9}")
    for q in ["good", "medium", "bad"]:
        g = groups.get(q, [])
        if not g:
            continue
        at = np.mean([r["n_turns"] for r in g])
        my = np.mean([r["max_yaw_change"] for r in g])
        cy = np.mean([r["cumulative_yaw"] for r in g])
        pl = np.mean([r["total_path_length"] for r in g])
        pr(f"{q:>8} | {len(g):>3} | {at:>10.1f} | {my:>8.1f} | {cy:>8.1f} | {pl:>9.3f}")

    # ── Experiment 3: History Ablation ──
    pr(f"\n{'='*70}")
    pr("Experiment 3: History vs Visual Ablation Impact")
    pr(f"{'='*70}")
    pr(f"{'Quality':>8} | {'N':>3} | {'visual_impact':>14} | {'hist_impact':>12} | {'ratio V/H':>10}")
    pr(f"{'-'*8}-+-{'-'*3}-+-{'-'*14}-+-{'-'*12}-+-{'-'*10}")
    for q in ["good", "medium", "bad"]:
        g = groups.get(q, [])
        if not g:
            continue
        vi = np.mean([r["visual_impact"] for r in g])
        hi = np.mean([r["hist_impact"] for r in g])
        ratio = vi / hi if hi > 1e-6 else float("inf")
        pr(f"{q:>8} | {len(g):>3} | {vi:>14.4f} | {hi:>12.4f} | {ratio:>10.2f}")

    # ── Experiment 4: Cross Ablation ──
    pr(f"\n{'='*70}")
    pr("Experiment 4: Cross Ablation (all samples)")
    pr(f"{'='*70}")
    conditions = [
        ("original",   "ade_orig_gt"),
        ("no_image",   "ade_gray_gt"),
        ("no_history", "ade_no_hist_gt"),
        ("no_both",    "ade_no_both_gt"),
    ]
    pr(f"{'Condition':>15} | {'ADE vs GT (mean)':>17} | {'ADE vs GT (std)':>16}")
    pr(f"{'-'*15}-+-{'-'*17}-+-{'-'*16}")
    for name, key in conditions:
        vals = [r[key] for r in records]
        pr(f"{name:>15} | {np.mean(vals):>17.4f} | {np.std(vals):>16.4f}")

    # ── Conclusion ──
    pr(f"\n{'='*70}")
    pr("AUTO-DIAGNOSIS")
    pr(f"{'='*70}")

    all_vi = np.mean([r["visual_impact"] for r in records])
    all_hi = np.mean([r["hist_impact"] for r in records])
    orig_ade = np.mean([r["ade_orig_gt"] for r in records])
    no_both_ade = np.mean([r["ade_no_both_gt"] for r in records])

    np.mean([r["visual_impact"] for r in groups.get("bad", records)])
    np.mean([r["visual_impact"] for r in groups.get("good", records)])
    bad_turns = np.mean([r["n_turns"] for r in groups.get("bad", records)])
    good_turns = np.mean([r["n_turns"] for r in groups.get("good", records)])

    ratio_vh = all_vi / all_hi if all_hi > 1e-6 else float("inf")

    pr(f"\n  visual_impact (avg all): {all_vi:.4f}")
    pr(f"  hist_impact (avg all):   {all_hi:.4f}")
    pr(f"  V/H ratio:               {ratio_vh:.2f}")
    pr(f"  ADE_orig vs GT:          {orig_ade:.4f}")
    pr(f"  ADE_no_both vs GT:       {no_both_ade:.4f}")
    pr(f"  text-only degradation:   {no_both_ade - orig_ade:+.4f} ({(no_both_ade/orig_ade - 1)*100:+.0f}%)")

    if ratio_vh < 0.3:
        pr(f"\n  [DIAGNOSIS] 模型严重依赖历史轨迹 (V/H={ratio_vh:.2f} < 0.3)。")
        pr("  视觉信号对 action 预测的因果影响远小于历史惯性。")
        if bad_turns > good_turns * 1.3:
            pr(f"  bad 样本平均转弯次数 ({bad_turns:.1f}) > good ({good_turns:.1f})，")
            pr("  证实：需要视觉导航决策的场景（转弯）是失败的主因。")
        pr("  建议：增加视觉依赖的训练信号（如 visual grounding loss）或减少 hist 长度。")
    elif ratio_vh < 0.7:
        pr(f"\n  [DIAGNOSIS] 模型偏向历史但视觉有一定作用 (V/H={ratio_vh:.2f})。")
        pr("  视觉信号参与决策但不是主导。可能需要加强视觉利用。")
    else:
        pr(f"\n  [DIAGNOSIS] 模型对视觉和历史的依赖较均衡 (V/H={ratio_vh:.2f})。")
        pr("  视觉信息正常参与导航决策。")

    if no_both_ade / orig_ade < 1.5:
        pr(f"  [WARNING] 去掉图+历史后 ADE 仅增加 {(no_both_ade/orig_ade - 1)*100:.0f}%，")
        pr("  模型可能主要靠文本模板匹配，视觉和历史都不是关键信号。")

    # Save report
    report_path = os.path.join(args.output_dir, "report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[saved] {report_path}")


if __name__ == "__main__":
    main()
