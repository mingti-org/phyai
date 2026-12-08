#!/usr/bin/env python3
"""Post-process vggt_geometry_usage.json: compare success vs failure samples
to test the hypothesis that Run33b fails because VGGT geometry tokens are
deadweight (action-flow generator ignores them).

Reads outputs/model_analysis/vggt_geometry_usage/vggt_geometry_usage.json produced
by enactive_analyze_vggt_geometry_usage.py, groups rows by quality (computed from the
underlying eval FDE) or by an externally provided success/failure split, and
emits:
  - summary.txt: per-segment saliency/attention means (success vs failure)
  - failure_vs_success_compare.png: side-by-side bar plots
  - ablation_compare.png: endpoint-delta of zero/mask/shuffle ablations,
    grouped by quality
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="outputs/model_analysis/vggt_geometry_usage/vggt_geometry_usage.json",
        help="Path to vggt_geometry_usage.json",
    )
    p.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to same dir as --input",
    )
    p.add_argument(
        "--success_ids",
        default=None,
        help="Comma-separated sample IDs marked as success. Overrides quality field.",
    )
    p.add_argument(
        "--failure_ids",
        default=None,
        help="Comma-separated sample IDs marked as failure. Overrides quality field.",
    )
    p.add_argument(
        "--fde_success_threshold",
        type=float,
        default=0.2,
        help="If --success_ids/--failure_ids not given, use FDE < threshold = success",
    )
    return p.parse_args()


def _split_rows(rows: list[dict], args) -> tuple[list[dict], list[dict]]:
    if args.success_ids and args.failure_ids:
        succ = {int(x) for x in args.success_ids.split(",") if x.strip()}
        fail = {int(x) for x in args.failure_ids.split(",") if x.strip()}
        success = [r for r in rows if int(r["sample_id"]) in succ]
        failure = [r for r in rows if int(r["sample_id"]) in fail]
        return success, failure
    success, failure = [], []
    for r in rows:
        fde = r.get("traj_metrics", {}).get("fde")
        if fde is None:
            continue
        (success if float(fde) < args.fde_success_threshold else failure).append(r)
    return success, failure


def _mean_or_nan(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def _segment_stats(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Return per-segment mean of gradient saliency pct and ablation endpoint delta."""
    seg_keys = ["geometry", "image", "text", "hist_action", "video", "cot"]
    out: dict[str, dict[str, float]] = {}
    for seg in seg_keys:
        sal = [float(r["saliency"].get(f"{seg}_pct", 0.0)) for r in rows]
        out[seg] = {"saliency_pct_mean": _mean_or_nan(sal)}
    # ablation deltas
    abl = {"zero": [], "mask": [], "shuffle": []}
    for r in rows:
        for mode in abl:
            d = r.get("ablations", {}).get(mode, {}).get("delta_vs_baseline", {})
            ep = d.get("endpoint_l2")
            if ep is not None:
                abl[mode].append(float(ep))
    out["__ablation"] = {f"{mode}_endpoint_l2_mean": _mean_or_nan(vals) for mode, vals in abl.items()}
    # FDE / ADE summary
    fdes = [float(r["traj_metrics"].get("fde", float("nan"))) for r in rows]
    out["__fde"] = {"fde_mean": _mean_or_nan([f for f in fdes if not np.isnan(f)])}
    return out


def _write_text_summary(success_stats, failure_stats, n_succ, n_fail, out_path: Path) -> None:
    lines = []
    lines.append("=" * 72)
    lines.append("Run33b VGGT geometry usage:  success vs failure samples")
    lines.append("=" * 72)
    lines.append(f"  N(success) = {n_succ}    N(failure) = {n_fail}")
    lines.append(f"  mean FDE  success={success_stats['__fde']['fde_mean']:.3f}  failure={failure_stats['__fde']['fde_mean']:.3f}")
    lines.append("")
    lines.append("Gradient saliency share (mean across samples), by und segment:")
    lines.append(f"  {'segment':<14} {'success':>12} {'failure':>12} {'delta(f-s)':>14}")
    for seg in ["geometry", "image", "text", "hist_action", "video", "cot"]:
        s = success_stats[seg]["saliency_pct_mean"]
        f = failure_stats[seg]["saliency_pct_mean"]
        delta = f - s if not (np.isnan(s) or np.isnan(f)) else float("nan")
        lines.append(f"  {seg:<14} {s:>12.4f} {f:>12.4f} {delta:>+14.4f}")

    lines.append("")
    lines.append("Causal ablation endpoint delta (action L2 vs baseline, mean):")
    lines.append(f"  {'mode':<14} {'success':>12} {'failure':>12} {'delta(f-s)':>14}")
    for mode in ["zero", "mask", "shuffle"]:
        s = success_stats["__ablation"][f"{mode}_endpoint_l2_mean"]
        f = failure_stats["__ablation"][f"{mode}_endpoint_l2_mean"]
        delta = f - s if not (np.isnan(s) or np.isnan(f)) else float("nan")
        lines.append(f"  {mode:<14} {s:>12.4f} {f:>12.4f} {delta:>+14.4f}")

    lines.append("")
    lines.append("Interpretation guide:")
    lines.append("  - If geometry_pct is LOW in BOTH groups → VGGT was deadweight throughout")
    lines.append("    training. Pi never learned to use it.")
    lines.append("  - If geometry zero/mask endpoint delta is NEAR-ZERO → confirms Pi action")
    lines.append("    is invariant to VGGT tokens (causal proof of deadweight).")
    lines.append("  - If text/image saliency dominates → Pi over-relies on instruction + 4-img")
    lines.append("    qwen-native baseline, never grounding to the geometry signal.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _plot_compare(success_stats, failure_stats, out_dir: Path) -> None:
    segs = ["geometry", "image", "text", "hist_action", "video", "cot"]
    s_vals = [success_stats[s]["saliency_pct_mean"] for s in segs]
    f_vals = [failure_stats[s]["saliency_pct_mean"] for s in segs]
    s_vals = [0 if np.isnan(v) else v for v in s_vals]
    f_vals = [0 if np.isnan(v) else v for v in f_vals]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(segs))
    w = 0.38
    ax.bar(x - w / 2, s_vals, width=w, color="#1b9e77", label="success")
    ax.bar(x + w / 2, f_vals, width=w, color="#d95f02", label="failure")
    ax.set_xticks(x)
    ax.set_xticklabels(segs, rotation=20)
    ax.set_ylabel("Gradient saliency share")
    ax.set_title("Run33b und saliency: success vs failure samples")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "failure_vs_success_saliency.png", dpi=160)
    plt.close(fig)

    modes = ["zero", "mask", "shuffle"]
    s_a = [success_stats["__ablation"][f"{m}_endpoint_l2_mean"] for m in modes]
    f_a = [failure_stats["__ablation"][f"{m}_endpoint_l2_mean"] for m in modes]
    s_a = [0 if np.isnan(v) else v for v in s_a]
    f_a = [0 if np.isnan(v) else v for v in f_a]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(modes))
    ax.bar(x - w / 2, s_a, width=w, color="#1b9e77", label="success")
    ax.bar(x + w / 2, f_a, width=w, color="#d95f02", label="failure")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Endpoint L2 delta vs baseline")
    ax.set_title("Run33b VGGT-ablation causal effect: success vs failure")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "failure_vs_success_ablation.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"input json not found: {input_path}")
    out_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        raise RuntimeError(f"empty json: {input_path}")

    success, failure = _split_rows(rows, args)
    if not success or not failure:
        print(f"[warn] success={len(success)} failure={len(failure)}; need both groups non-empty.")

    s_stats = _segment_stats(success)
    f_stats = _segment_stats(failure)

    summary_path = out_dir / "failure_vs_success_summary.txt"
    _write_text_summary(s_stats, f_stats, len(success), len(failure), summary_path)
    _plot_compare(s_stats, f_stats, out_dir)
    print(f"\n[save] {summary_path}")
    print(f"[save] {out_dir / 'failure_vs_success_saliency.png'}")
    print(f"[save] {out_dir / 'failure_vs_success_ablation.png'}")


if __name__ == "__main__":
    main()
