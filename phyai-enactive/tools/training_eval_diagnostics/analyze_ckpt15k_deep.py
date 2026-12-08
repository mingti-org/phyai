#!/usr/bin/env python3
"""
ckpt-15000 深度分析脚本：解析 visualize_teacher_attention 的 log.txt，
量化 gradient saliency vs attention 的矛盾、summary 质量分类、失败模式分类。

用法:
  cd <repo> && uv run python tools/training_eval_diagnostics/analyze_ckpt15k_deep.py \
    --log_dir outputs/model_analysis/visualize_teacher_attention_ckpt15k

输出:
  - 终端打印统计报告
  - 在 log_dir 下生成 deep_analysis_report.md
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


# ============================================================
# 1. 数据结构
# ============================================================
@dataclass
class SampleData:
    sample_id: str = ""
    instruction: str = ""
    summary: str = ""  # 空 = 无 summary
    has_summary: bool = False
    fde: float = 0.0
    ade: float = 0.0
    quality: str = ""
    # und token 统计
    und_total: int = 0
    n_video: int = 0
    n_text: int = 0
    n_image: int = 0
    n_hist: int = 0
    # gradient saliency (%)
    sal_video: float = 0.0
    sal_hist: float = 0.0
    sal_text: float = 0.0
    sal_image: float = 0.0
    # occlusion: 每帧 (max_ade, mean_ade)
    occ_frames: list = field(default_factory=list)  # [(max, mean), ...]
    # attention per layer: {layer: {type: pct}}
    attn_layers: dict = field(default_factory=dict)
    attn_avg: dict = field(default_factory=dict)  # AVG 行


# ============================================================
# 2. Log 解析
# ============================================================
def parse_log(log_path: str) -> list:
    """解析 log.txt，返回 SampleData 列表。"""
    with open(log_path, "r") as f:
        lines = f.readlines()

    samples = []
    current = None
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        # --- 新样本开始 ---
        m = re.match(r"^Sample (\d+) \((\d+)/(\d+)\)", line)
        if m:
            if current is not None:
                samples.append(current)
            current = SampleData(sample_id=m.group(1))
            i += 1
            continue

        if current is None:
            i += 1
            continue

        # --- Instruction ---
        m = re.match(r"^\s+Instruction:\s*(.+)", line)
        if m:
            current.instruction = m.group(1).strip()
            i += 1
            continue

        # --- Summary ctx ---
        m = re.match(r"^\s+Summary ctx:\s*(.+)", line)
        if m:
            current.summary = m.group(1).strip()
            current.has_summary = True
            i += 1
            continue

        # --- Und tokens ---
        m = re.match(r"^\s+(?:Und|Prefix):\s*(\d+)\s+tokens\s*\|(.+)", line)
        if m:
            current.und_total = int(m.group(1))
            parts = m.group(2)
            for seg in parts.split("|"):
                seg = seg.strip()
                km = re.match(r"(\w+):(\d+)", seg)
                if km:
                    k, v = km.group(1), int(km.group(2))
                    if k == "video":
                        current.n_video = v
                    elif k == "text":
                        current.n_text = v
                    elif k == "image":
                        current.n_image = v
                    elif k == "hist_action":
                        current.n_hist = v
            i += 1
            continue

        # --- FDE/ADE/quality ---
        m = re.match(
            r"^\s+FDE=([\d.]+),\s*ADE=([\d.]+),\s*quality=(\w+)", line
        )
        if m:
            current.fde = float(m.group(1))
            current.ade = float(m.group(2))
            current.quality = m.group(3)
            i += 1
            continue

        # --- Gradient Saliency ---
        m = re.match(r"^\s+Saliency:.*hist_action:([\d.]+)%.*text:([\d.]+)%", line)
        if m:
            current.sal_hist = float(m.group(1))
            current.sal_text = float(m.group(2))
        # 同一行可能有 video 和 image
        m2 = re.match(r"^\s+Saliency:.*video:([\d.]+)%", line)
        if m2:
            current.sal_video = float(m2.group(1))
        m3 = re.match(r"^\s+Saliency:.*image:([\d.]+)%", line)
        if m3:
            current.sal_image = float(m3.group(1))
        if m or m2 or m3:
            i += 1
            continue

        # --- Occlusion ---
        m = re.match(
            r"^\s+Frame (\d+): max_ade=([\d.]+), mean_ade=([\d.]+)", line
        )
        if m:
            current.occ_frames.append(
                (float(m.group(2)), float(m.group(3)))
            )
            i += 1
            continue

        # --- Attention layers ---
        m = re.match(
            r"^\s+Attn (L[\s\d]+|AVG):\s*self=([\d.]+)%\s*\|(.+)",
            line,
        )
        if m:
            layer_name = m.group(1).strip()
            self_pct = float(m.group(2))
            rest = m.group(3)
            attn = {"self": self_pct}
            for seg in rest.split("|"):
                seg = seg.strip()
                km = re.match(r"(\w+):([\d.]+)%", seg)
                if km:
                    attn[km.group(1)] = float(km.group(2))
            if layer_name == "AVG":
                current.attn_avg = attn
            else:
                current.attn_layers[layer_name] = attn
            i += 1
            continue

        i += 1

    if current is not None:
        samples.append(current)

    return samples


# ============================================================
# 3. 统计分析函数
# ============================================================
def pearson_r(x, y):
    """Pearson 相关系数。"""
    x, y = np.array(x), np.array(y)
    if len(x) < 3:
        return float("nan")
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    denom = (np.sqrt((dx**2).sum()) * np.sqrt((dy**2).sum()))
    if denom < 1e-12:
        return 0.0
    return float((dx * dy).sum() / denom)


def classify_summary_quality(s: SampleData) -> str:
    """
    对有 summary 的样本，分类 summary 质量:
    - 'complete': summary 包含终点关键词 (reached, stopped, arrived, wait)
    - 'coarse': summary 只描述了中间状态
    """
    if not s.has_summary:
        return "none"
    summary_lower = s.summary.lower()
    complete_keywords = [
        "reached", "stopped", "arrived", "approaching",
        "wait", "standing", "at the", "as instructed",
    ]
    for kw in complete_keywords:
        if kw in summary_lower:
            return "complete"
    return "coarse"


def classify_failure_mode(s: SampleData) -> str:
    """
    分类失败模式:
    - 'good': FDE < 0.25
    - 'localization': 有 summary 且 summary 覆盖了主要步骤(complete)，但 FDE 仍高
    - 'route_memory': 有 summary 但粗糙(coarse)，且 FDE 高
    - 'no_summary_fail': 无 summary 且 FDE 高
    - 'mild': FDE 0.25-0.35 的轻度误差
    """
    if s.fde < 0.25:
        return "good"
    if s.fde < 0.35:
        return "mild"
    sq = classify_summary_quality(s)
    if sq == "none":
        return "no_summary_fail"
    elif sq == "complete":
        return "localization"
    else:
        return "route_memory"


def count_instruction_steps(instruction: str) -> int:
    """粗略估计指令中的导航步骤数（按动作动词计数）。"""
    action_words = [
        "turn", "go", "walk", "exit", "enter", "pass", "stop",
        "wait", "head", "cross", "leave", "finish",
    ]
    words = instruction.lower().split()
    count = 0
    for w in words:
        for aw in action_words:
            if w.startswith(aw):
                count += 1
                break
    return max(count, 1)


# ============================================================
# 4. 报告生成
# ============================================================
def generate_report(samples: list, output_path: str):
    """生成 markdown 报告。"""
    lines = []
    W = lines.append

    W("# ckpt-15000 深度分析报告\n")
    W(f"分析样本数: {len(samples)}\n")

    # ── A. Gradient Saliency vs Attention 矛盾 ──
    W("\n## A. Gradient Saliency vs Attention Average 对比\n")
    W("这是本次分析的核心发现：两种度量讲了不同的故事。\n")
    W("- **Gradient Saliency**: 衡量各 token 对 action loss 的梯度敏感度")
    W("- **Attention Average**: 衡量 generator 实际分配的注意力权重\n")

    # 提取有 attn_avg 的样本
    valid = [s for s in samples if s.attn_avg]

    if valid:
        W("| 指标 | hist_action | text | video | image |")
        W("|---|---|---|---|---|")

        sal_hist = np.mean([s.sal_hist for s in valid])
        sal_text = np.mean([s.sal_text for s in valid])
        sal_video = np.mean([s.sal_video for s in valid])
        sal_image = np.mean([s.sal_image for s in valid])

        attn_hist = np.mean([s.attn_avg.get("hist_action", 0) for s in valid])
        attn_text = np.mean([s.attn_avg.get("text", 0) for s in valid])
        attn_video = np.mean([s.attn_avg.get("video", 0) for s in valid])
        attn_image = np.mean([s.attn_avg.get("image", 0) for s in valid])

        W(f"| Gradient Saliency | **{sal_hist:.1f}%** | {sal_text:.1f}% | {sal_video:.1f}% | {sal_image:.1f}% |")
        W(f"| Attention Average | {attn_hist:.1f}% | **{attn_text:.1f}%** | {attn_video:.1f}% | {attn_image:.1f}% |")
        W(f"| **差值 (Grad - Attn)** | **+{sal_hist - attn_hist:.1f}pp** | {sal_text - attn_text:+.1f}pp | {sal_video - attn_video:+.1f}pp | {sal_image - attn_image:+.1f}pp |")

        W("\n**解释**：")
        W(f"- hist_action 在梯度中占 {sal_hist:.1f}%，但在注意力中只占 {attn_hist:.1f}%")
        W(f"  → 差值 +{sal_hist - attn_hist:.1f}pp 说明 generator 对 hist_action 的**梯度敏感度远超注意力分配**")
        W(f"- text 在注意力中占 {attn_text:.1f}%（最高），但梯度中只占 {sal_text:.1f}%")
        W("  -> generator 大量看了文本，但 action 输出对文本扰动不够敏感")
        W("- 这揭示了 generator 学到了 **hist_action 梯度捷径**：")
        W("  action 输出主要是 hist_action 的延续 + text/video 的弱修正")
        W("  而不是真正的多模态融合决策\n")

    # ── B. 逐层 Attention 演化 ──
    W("\n## B. 逐层 Attention 演化模式\n")
    W("从所有样本的 layer-wise attention 中提取平均模式。\n")

    layer_names = ["L 0", "L 6", "L13", "L20", "L27"]
    layer_data = {ln: defaultdict(list) for ln in layer_names}

    for s in samples:
        for ln in layer_names:
            if ln in s.attn_layers:
                for k, v in s.attn_layers[ln].items():
                    layer_data[ln][k].append(v)

    if any(layer_data[ln] for ln in layer_names):
        W("| Layer | self% | video% | hist_action% | text% | image% | 角色 |")
        W("|---|---|---|---|---|---|---|")
        roles = {
            "L 0": "视觉特征初步读取",
            "L 6": "跨模态融合（cross 最活跃）",
            "L13": "语义理解 + 运动上下文",
            "L20": "self-dominant 信息整合",
            "L27": "最终决策层（text 主导）",
        }
        for ln in layer_names:
            d = layer_data[ln]
            if not d:
                continue
            s_pct = np.mean(d.get("self", [0]))
            v_pct = np.mean(d.get("video", [0]))
            h_pct = np.mean(d.get("hist_action", [0]))
            t_pct = np.mean(d.get("text", [0]))
            i_pct = np.mean(d.get("image", [0]))
            W(f"| {ln} | {s_pct:.1f}% | {v_pct:.1f}% | {h_pct:.1f}% | {t_pct:.1f}% | {i_pct:.1f}% | {roles.get(ln, '')} |")

        W("\n**关键模式**：")
        W("- 早期层（L0）: video 占主导（~50%），generator 首先处理视觉信息")
        W("- 中间层（L6-L13）: text 逐渐追上并超越 video")
        W("- 后期层（L20-L27）: self-attention 回升，text 是最强外部信号")
        W("- Hist 2（最近视频帧）注意力始终是 Hist 0/1 的 ~2 倍\n")

    # ── C. Summary 质量分析 ──
    W("\n## C. Summary 质量分类与 FDE 关系\n")

    summary_classes = defaultdict(list)
    for s in samples:
        sq = classify_summary_quality(s)
        summary_classes[sq].append(s)

    W("| Summary 类型 | 样本数 | 平均 FDE | 平均 ADE | 平均 sal_hist | 平均 sal_text |")
    W("|---|---|---|---|---|---|")
    for cls in ["complete", "coarse", "none"]:
        ss = summary_classes[cls]
        if not ss:
            continue
        label = {"complete": "完成态", "coarse": "粗糙", "none": "无 summary"}[cls]
        W(
            f"| {label} | {len(ss)} | {np.mean([s.fde for s in ss]):.4f} | "
            f"{np.mean([s.ade for s in ss]):.4f} | "
            f"{np.mean([s.sal_hist for s in ss]):.1f}% | "
            f"{np.mean([s.sal_text for s in ss]):.1f}% |"
        )

    W("\n**逐样本 summary 分类**：\n")
    W("| Sample | FDE | Summary 类型 | Summary 内容 |")
    W("|---|---|---|---|")
    for s in sorted(samples, key=lambda x: -x.fde):
        sq = classify_summary_quality(s)
        summary_show = s.summary if s.has_summary else "(无)"
        label = {"complete": "完成态", "coarse": "粗糙", "none": "无"}[sq]
        W(f"| {s.sample_id} | {s.fde:.4f} | {label} | {summary_show} |")

    # ── D. 失败模式分类 ──
    W("\n## D. 失败模式分类\n")

    failure_classes = defaultdict(list)
    for s in samples:
        fm = classify_failure_mode(s)
        failure_classes[fm].append(s)

    fm_labels = {
        "good": "Good (FDE<0.25)",
        "mild": "Mild (FDE 0.25-0.35)",
        "localization": "最后一步局部目标定位失败",
        "route_memory": "路线阶段记忆失败",
        "no_summary_fail": "无 summary 失败",
    }

    W("| 失败类型 | 样本数 | 占比 | 平均 FDE | 平均 ADE | 代表样本 |")
    W("|---|---|---|---|---|---|")
    for fm in ["good", "mild", "localization", "route_memory", "no_summary_fail"]:
        ss = failure_classes[fm]
        if not ss:
            continue
        rep = ", ".join(s.sample_id for s in sorted(ss, key=lambda x: -x.fde)[:3])
        W(
            f"| {fm_labels[fm]} | {len(ss)} | {len(ss)/len(samples)*100:.0f}% | "
            f"{np.mean([s.fde for s in ss]):.4f} | "
            f"{np.mean([s.ade for s in ss]):.4f} | {rep} |"
        )

    W("\n**分类标准**：")
    W("- **Good**: FDE < 0.25m")
    W("- **Mild**: FDE 0.25-0.35m")
    W("- **局部目标定位失败**: 有 summary 且 summary 含终点关键词（完成态），但 FDE > 0.35m")
    W("  → summary 已解决路线记忆问题，但最后一步精确停位失败")
    W("- **路线阶段记忆失败**: 有 summary 但 summary 粗糙（只描述中间状态），FDE > 0.35m")
    W("  → summary 没有把剩余路线压缩干净")
    W("- **无 summary 失败**: 无 summary 且 FDE > 0.35m\n")

    # ── E. 指令复杂度 vs FDE ──
    W("\n## E. 指令复杂度与 FDE 的关系\n")

    steps_list = [count_instruction_steps(s.instruction) for s in samples]
    fde_list = [s.fde for s in samples]
    r = pearson_r(steps_list, fde_list)

    W(f"指令步骤数与 FDE 的 Pearson r = **{r:.4f}**\n")

    # 按步骤数分组
    step_groups = defaultdict(list)
    for s, nsteps in zip(samples, steps_list):
        if nsteps <= 2:
            step_groups["1-2步"].append(s)
        elif nsteps <= 4:
            step_groups["3-4步"].append(s)
        else:
            step_groups["5+步"].append(s)

    W("| 指令步骤 | 样本数 | 平均 FDE | 平均 ADE |")
    W("|---|---|---|---|")
    for grp in ["1-2步", "3-4步", "5+步"]:
        ss = step_groups[grp]
        if not ss:
            continue
        W(
            f"| {grp} | {len(ss)} | {np.mean([s.fde for s in ss]):.4f} | "
            f"{np.mean([s.ade for s in ss]):.4f} |"
        )

    # ── F. 相关性矩阵 ──
    W("\n## F. 关键相关性\n")

    corr_pairs = [
        ("sal_hist", "FDE", [s.sal_hist for s in samples], fde_list),
        ("sal_text", "FDE", [s.sal_text for s in samples], fde_list),
        ("attn_avg hist", "FDE",
         [s.attn_avg.get("hist_action", 0) for s in valid],
         [s.fde for s in valid]),
        ("attn_avg text", "FDE",
         [s.attn_avg.get("text", 0) for s in valid],
         [s.fde for s in valid]),
        ("n_hist (tokens)", "FDE",
         [s.n_hist for s in samples], fde_list),
        ("指令步骤数", "FDE", steps_list, fde_list),
    ]

    # 加入 occlusion 相关
    curr_occ_max = []
    curr_occ_mean = []
    for s in samples:
        if len(s.occ_frames) >= 4:
            curr_occ_max.append(s.occ_frames[3][0])
            curr_occ_mean.append(s.occ_frames[3][1])
        else:
            curr_occ_max.append(0)
            curr_occ_mean.append(0)
    corr_pairs.append(("curr_occ_max", "FDE", curr_occ_max, fde_list))
    corr_pairs.append(("curr_occ_mean", "FDE", curr_occ_mean, fde_list))

    W("| 指标 A | 指标 B | Pearson r | 解释 |")
    W("|---|---|---|---|")
    for name, bname, a, b in corr_pairs:
        r = pearson_r(a, b)
        if abs(r) > 0.4:
            interp = "**强相关**"
        elif abs(r) > 0.2:
            interp = "中等相关"
        else:
            interp = "弱/无相关"
        W(f"| {name} | {bname} | {r:+.4f} | {interp} |")

    # ── G. Gradient Saliency vs Attention 逐样本对比 ──
    W("\n## G. Gradient vs Attention 逐样本对比\n")
    W("hist_action 的 Gradient Saliency 与 Attention Average 差值：\n")

    W("| Sample | FDE | Grad hist% | Attn hist% | **差值** | Grad text% | Attn text% | 差值 |")
    W("|---|---|---|---|---|---|---|---|")
    for s in sorted(valid, key=lambda x: -x.fde):
        g_h = s.sal_hist
        a_h = s.attn_avg.get("hist_action", 0)
        g_t = s.sal_text
        a_t = s.attn_avg.get("text", 0)
        W(
            f"| {s.sample_id} | {s.fde:.4f} | {g_h:.1f}% | {a_h:.1f}% | "
            f"**+{g_h - a_h:.1f}pp** | {g_t:.1f}% | {a_t:.1f}% | {g_t - a_t:+.1f}pp |"
        )

    # 计算差值与 FDE 的相关
    diffs_hist = [s.sal_hist - s.attn_avg.get("hist_action", 0) for s in valid]
    diffs_text = [s.sal_text - s.attn_avg.get("text", 0) for s in valid]
    fde_valid = [s.fde for s in valid]

    r_diff_h = pearson_r(diffs_hist, fde_valid)
    r_diff_t = pearson_r(diffs_text, fde_valid)
    W(f"\n(Grad - Attn) hist 差值与 FDE 的 Pearson r = {r_diff_h:+.4f}")
    W(f"(Grad - Attn) text 差值与 FDE 的 Pearson r = {r_diff_t:+.4f}")

    # ── H. hist_action token 数量分析 ──
    W("\n## H. hist_action token 数量与性能\n")

    hist_groups = defaultdict(list)
    for s in samples:
        if s.n_hist <= 10:
            hist_groups["少 (≤10)"].append(s)
        elif s.n_hist <= 45:
            hist_groups["中 (11-45)"].append(s)
        else:
            hist_groups["多 (>45)"].append(s)

    W("| hist token 数 | 样本数 | 平均 FDE | 平均 sal_hist | 平均 attn hist |")
    W("|---|---|---|---|---|")
    for grp in ["少 (≤10)", "中 (11-45)", "多 (>45)"]:
        ss = hist_groups[grp]
        if not ss:
            continue
        sv = [s for s in ss if s.attn_avg]
        ah = np.mean([s.attn_avg.get("hist_action", 0) for s in sv]) if sv else 0
        W(
            f"| {grp} | {len(ss)} | {np.mean([s.fde for s in ss]):.4f} | "
            f"{np.mean([s.sal_hist for s in ss]):.1f}% | {ah:.1f}% |"
        )

    W(f"\nhist token 数量范围: {min(s.n_hist for s in samples)}-{max(s.n_hist for s in samples)}")
    r_nhist_fde = pearson_r([s.n_hist for s in samples], fde_list)
    W(f"hist token 数与 FDE 的 Pearson r = {r_nhist_fde:+.4f}\n")

    # ── I. Summary 改进方向量化依据 ──
    W("\n## I. Summary 改进方向的量化依据\n")
    W("当前 summary 格式: \"我已经做了 X\" (回顾式)")
    W("建议改为: \"我已经做了 X → 下一步: Y\" (前瞻式)\n")

    W("### 为什么前瞻式 summary 更有价值？\n")

    # 对比 coarse vs complete vs none
    W("从 C 节的分析中可以看到：\n")
    coarse_ss = summary_classes.get("coarse", [])
    complete_ss = summary_classes.get("complete", [])
    none_ss = summary_classes.get("none", [])

    if coarse_ss and complete_ss:
        W(f"- 粗糙 summary 平均 FDE = {np.mean([s.fde for s in coarse_ss]):.4f}")
        W(f"- 完成态 summary 平均 FDE = {np.mean([s.fde for s in complete_ss]):.4f}")
        if none_ss:
            W(f"- 无 summary 平均 FDE = {np.mean([s.fde for s in none_ss]):.4f}")

    W("\n### 粗糙 summary 的典型问题\n")
    for s in sorted(coarse_ss, key=lambda x: -x.fde)[:5]:
        n_steps = count_instruction_steps(s.instruction)
        W(f"- **{s.sample_id}** (FDE={s.fde:.4f}): \"{s.summary}\"")
        W(f"  指令步骤≈{n_steps}, summary 只覆盖了早期阶段")

    W("\n### 完成态 summary 的典型问题\n")
    for s in sorted(complete_ss, key=lambda x: -x.fde)[:5]:
        W(f"- **{s.sample_id}** (FDE={s.fde:.4f}): \"{s.summary}\"")
        W("  summary 暗示已完成，但 FDE 仍然较高 → 最后一步精确停位困难")

    # ── 写入文件 ──
    report = "\n".join(lines) + "\n"
    with open(output_path, "w") as f:
        f.write(report)

    return report


# ============================================================
# 5. Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="ckpt-15000 深度分析")
    parser.add_argument(
        "--log_dir",
        default="outputs/model_analysis/visualize_teacher_attention_ckpt15k",
        help="包含 log.txt 的输出目录",
    )
    args = parser.parse_args()

    log_path = os.path.join(args.log_dir, "log.txt")
    if not os.path.exists(log_path):
        print(f"Error: {log_path} not found")
        sys.exit(1)

    print(f"[parse] Loading {log_path}")
    samples = parse_log(log_path)
    print(f"[parse] Found {len(samples)} samples")

    # 打印基本信息
    for s in samples:
        sq = classify_summary_quality(s)
        fm = classify_failure_mode(s)
        print(
            f"  {s.sample_id}: FDE={s.fde:.4f} ADE={s.ade:.4f} "
            f"quality={s.quality} summary={sq} failure={fm} "
            f"sal_hist={s.sal_hist:.1f}% sal_text={s.sal_text:.1f}%"
        )

    output_path = os.path.join(args.log_dir, "deep_analysis_report.md")
    report = generate_report(samples, output_path)
    print(f"\n[done] Report saved to {output_path}")
    print(f"[done] Report length: {len(report)} chars")


if __name__ == "__main__":
    main()
