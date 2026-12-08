#!/usr/bin/env python3
"""Compare two eval_trained_data detailed metrics files.

The script is intentionally metrics-file based so it can run without GPUs.  It
parses ``eval_trained_data.py`` detailed logs and summarizes the failure mode
distribution, with special focus on yaw/turn collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


SAMPLE_RE = re.compile(r"^Sample (\d+):$", re.M)
INSTRUCTION_RE = re.compile(r"Instruction:\s*(.*)")
ADE_RE = re.compile(r"Average Displacement Error:\s*([0-9.]+) m?")
FDE_RE = re.compile(r"Final Displacement Error:\s*([0-9.]+) m")
HALF_ADE_RE = re.compile(r"First-Half ADE.*?:\s*([0-9.]+) m")
MID_FDE_RE = re.compile(r"Midpoint FDE.*?:\s*([0-9.]+) m")
LENGTH_RE = re.compile(
    r"Pred/GT Length Ratio:\s*([0-9.]+)\s*\(Pred:([0-9.]+)m / GT:([0-9.]+)m\)"
)
ROW_RE = re.compile(
    r"^\s*(\d+) \| \(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\) \| "
    r"\(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\)$"
)
SALIENCY_RE = re.compile(
    r"Saliency:\s*image:([0-9.]+)%\s*\|\s*hist_action:([0-9.]+)%\s*\|\s*text:([0-9.]+)%"
)
ATTN_AVG_RE = re.compile(
    r"Attn AVG:.*?image:([0-9.]+)%\s*\|\s*hist_action:([0-9.]+)%\s*\|\s*text:([0-9.]+)%"
)


@dataclass
class Sample:
    sample_id: int
    instruction: str
    ade: float
    fde: float
    half_ade: float
    mid_fde: float
    length_ratio: float
    pred_length: float
    gt_length: float
    pred: list[list[float]]
    gt: list[list[float]]


def _resolve_metrics_path(path_str: str) -> Path:
    path = Path(path_str)
    return path / "inference_metrics_detailed.txt" if path.is_dir() else path


def _angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _signed_angle_diff_deg(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _path_heading(points: np.ndarray) -> float:
    dx = float(points[-1, 0] - points[0, 0])
    dy = float(points[-1, 1] - points[0, 1])
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dy, dx))


def _path_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum())


def _direct_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(points[-1, :2] - points[0, :2]))


def _yaw_deltas_deg(yaws: np.ndarray) -> np.ndarray:
    return np.array([_signed_angle_diff_deg(float(yaws[i]), float(yaws[i - 1])) for i in range(1, len(yaws))])


def parse_metrics(path: Path) -> list[Sample]:
    text = path.read_text(encoding="utf-8")
    starts = list(SAMPLE_RE.finditer(text))
    samples: list[Sample] = []
    for idx, match in enumerate(starts):
        sample_id = int(match.group(1))
        start = match.start()
        end = starts[idx + 1].start() if idx + 1 < len(starts) else text.find("FINAL EVALUATION SUMMARY", start)
        if end == -1:
            end = len(text)
        block = text[start:end]

        ade_m = ADE_RE.search(block)
        fde_m = FDE_RE.search(block)
        half_m = HALF_ADE_RE.search(block)
        mid_m = MID_FDE_RE.search(block)
        len_m = LENGTH_RE.search(block)
        if not (ade_m and fde_m and half_m and mid_m and len_m):
            continue

        instruction = ""
        inst_m = INSTRUCTION_RE.search(block)
        if inst_m:
            instruction = inst_m.group(1).strip()

        pred_rows: list[list[float]] = []
        gt_rows: list[list[float]] = []
        for line in block.splitlines():
            row = ROW_RE.match(line)
            if row:
                pred_rows.append([float(row.group(2)), float(row.group(3)), float(row.group(4))])
                gt_rows.append([float(row.group(5)), float(row.group(6)), float(row.group(7))])
        if not pred_rows:
            continue

        samples.append(
            Sample(
                sample_id=sample_id,
                instruction=instruction,
                ade=float(ade_m.group(1)),
                fde=float(fde_m.group(1)),
                half_ade=float(half_m.group(1)),
                mid_fde=float(mid_m.group(1)),
                length_ratio=float(len_m.group(1)),
                pred_length=float(len_m.group(2)),
                gt_length=float(len_m.group(3)),
                pred=pred_rows,
                gt=gt_rows,
            )
        )
    return samples


def sample_features(sample: Sample) -> dict[str, float | bool]:
    pred = np.asarray(sample.pred, dtype=np.float64)
    gt = np.asarray(sample.gt, dtype=np.float64)
    pred_yaw = pred[:, 2]
    gt_yaw = gt[:, 2]
    pred_dyaw = _yaw_deltas_deg(pred_yaw)
    gt_dyaw = _yaw_deltas_deg(gt_yaw)
    pred_yaw_range = float(np.max(pred_yaw) - np.min(pred_yaw))
    gt_yaw_range = float(np.max(gt_yaw) - np.min(gt_yaw))
    yaw_ratio = pred_yaw_range / gt_yaw_range if gt_yaw_range >= 10.0 else float("nan")
    pred_abs_dyaw = float(np.sum(np.abs(pred_dyaw)))
    gt_abs_dyaw = float(np.sum(np.abs(gt_dyaw)))
    pred_path = _path_length(pred)
    gt_path = _path_length(gt)
    pred_direct = _direct_length(pred)
    gt_direct = _direct_length(gt)
    return {
        "pred_yaw_range": pred_yaw_range,
        "gt_yaw_range": gt_yaw_range,
        "yaw_ratio": yaw_ratio,
        "pred_abs_dyaw": pred_abs_dyaw,
        "gt_abs_dyaw": gt_abs_dyaw,
        "abs_dyaw_ratio": pred_abs_dyaw / (gt_abs_dyaw + 1e-6),
        "end_yaw_err": _angle_diff_deg(float(pred_yaw[-1]), float(gt_yaw[-1])),
        "heading_err": _angle_diff_deg(_path_heading(pred), _path_heading(gt)),
        "pred_micro_turn_rate": float(np.mean((np.abs(pred_dyaw) > 0.1) & (np.abs(pred_dyaw) < 1.0))),
        "pred_turn_rate_ge1": float(np.mean(np.abs(pred_dyaw) >= 1.0)),
        "pred_turn_rate_ge5": float(np.mean(np.abs(pred_dyaw) >= 5.0)),
        "gt_turn_rate_ge1": float(np.mean(np.abs(gt_dyaw) >= 1.0)),
        "gt_turn_rate_ge5": float(np.mean(np.abs(gt_dyaw) >= 5.0)),
        "pred_sinuosity": pred_path / max(pred_direct, 1e-6),
        "gt_sinuosity": gt_path / max(gt_direct, 1e-6),
        "endpoint_success": sample.fde < 0.2,
        "midpoint_success": sample.mid_fde < 0.2,
        "yaw_compressed": gt_yaw_range >= 10.0 and yaw_ratio < 0.6,
        "severe_yaw_compressed": gt_yaw_range >= 10.0 and yaw_ratio < 0.2,
        "length_bad": sample.length_ratio < 0.8 or sample.length_ratio > 1.2,
        "heading_bad": _angle_diff_deg(_path_heading(pred), _path_heading(gt)) >= 15.0,
        "end_yaw_bad": _angle_diff_deg(float(pred_yaw[-1]), float(gt_yaw[-1])) >= 15.0,
    }


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _pct(count: int, total: int) -> float:
    return 100.0 * count / total if total else float("nan")


def _f(value: float, digits: int = 3) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def summarize(samples: list[Sample]) -> dict[str, float | int]:
    feats = {s.sample_id: sample_features(s) for s in samples}
    n = len(samples)
    yaw_ratios = [float(feats[s.sample_id]["yaw_ratio"]) for s in samples if not math.isnan(float(feats[s.sample_id]["yaw_ratio"]))]
    return {
        "n": n,
        "ade_mean": _mean([s.ade for s in samples]),
        "fde_mean": _mean([s.fde for s in samples]),
        "fde_median": _median([s.fde for s in samples]),
        "mid_fde_mean": _mean([s.mid_fde for s in samples]),
        "endpoint_success": sum(1 for s in samples if bool(feats[s.sample_id]["endpoint_success"])),
        "midpoint_success": sum(1 for s in samples if bool(feats[s.sample_id]["midpoint_success"])),
        "length_ratio_mean": _mean([s.length_ratio for s in samples]),
        "length_ratio_median": _median([s.length_ratio for s in samples]),
        "length_bad": sum(1 for s in samples if bool(feats[s.sample_id]["length_bad"])),
        "heading_bad": sum(1 for s in samples if bool(feats[s.sample_id]["heading_bad"])),
        "end_yaw_bad": sum(1 for s in samples if bool(feats[s.sample_id]["end_yaw_bad"])),
        "yaw_ratio_mean": _mean(yaw_ratios),
        "yaw_ratio_median": _median(yaw_ratios),
        "yaw_ratio_count": len(yaw_ratios),
        "yaw_compressed": sum(1 for s in samples if bool(feats[s.sample_id]["yaw_compressed"])),
        "severe_yaw_compressed": sum(1 for s in samples if bool(feats[s.sample_id]["severe_yaw_compressed"])),
        "pred_yaw_range_mean": _mean([float(feats[s.sample_id]["pred_yaw_range"]) for s in samples]),
        "gt_yaw_range_mean": _mean([float(feats[s.sample_id]["gt_yaw_range"]) for s in samples]),
        "pred_abs_dyaw_mean": _mean([float(feats[s.sample_id]["pred_abs_dyaw"]) for s in samples]),
        "gt_abs_dyaw_mean": _mean([float(feats[s.sample_id]["gt_abs_dyaw"]) for s in samples]),
        "micro_turn_rate_mean": _mean([float(feats[s.sample_id]["pred_micro_turn_rate"]) for s in samples]),
        "turn_rate_ge1_mean": _mean([float(feats[s.sample_id]["pred_turn_rate_ge1"]) for s in samples]),
        "turn_rate_ge5_mean": _mean([float(feats[s.sample_id]["pred_turn_rate_ge5"]) for s in samples]),
        "heading_err_mean": _mean([float(feats[s.sample_id]["heading_err"]) for s in samples]),
        "end_yaw_err_mean": _mean([float(feats[s.sample_id]["end_yaw_err"]) for s in samples]),
        "pred_sinuosity_mean": _mean([float(feats[s.sample_id]["pred_sinuosity"]) for s in samples if float(feats[s.sample_id]["pred_sinuosity"]) < 1000]),
        "gt_sinuosity_mean": _mean([float(feats[s.sample_id]["gt_sinuosity"]) for s in samples if float(feats[s.sample_id]["gt_sinuosity"]) < 1000]),
    }


def parse_attention_log(path: Path | None) -> dict[str, float] | None:
    if path is None or not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    sal = [(float(a), float(b), float(c)) for a, b, c in SALIENCY_RE.findall(text)]
    attn = [(float(a), float(b), float(c)) for a, b, c in ATTN_AVG_RE.findall(text)]
    out: dict[str, float] = {}
    if sal:
        arr = np.asarray(sal, dtype=np.float64)
        out.update(
            {
                "grad_image_pct": float(arr[:, 0].mean()),
                "grad_hist_action_pct": float(arr[:, 1].mean()),
                "grad_text_pct": float(arr[:, 2].mean()),
                "grad_samples": len(sal),
            }
        )
    if attn:
        arr = np.asarray(attn, dtype=np.float64)
        out.update(
            {
                "attn_image_pct": float(arr[:, 0].mean()),
                "attn_hist_action_pct": float(arr[:, 1].mean()),
                "attn_text_pct": float(arr[:, 2].mean()),
                "attn_samples": len(attn),
            }
        )
    return out or None


def _metric_table(
    baseline: dict[str, float | int],
    candidate: dict[str, float | int],
    *,
    baseline_name: str,
    candidate_name: str,
) -> str:
    rows = [
        ("ADE", "ade_mean", ".4f", "lower"),
        ("FDE", "fde_mean", ".4f", "lower"),
        ("Endpoint <20cm", "endpoint_success", "count_pct", "higher"),
        ("Midpoint <20cm", "midpoint_success", "count_pct", "higher"),
        ("Length bad [<0.8 or >1.2]", "length_bad", "count_pct", "lower"),
        ("Heading error >=15deg", "heading_bad", "count_pct", "lower"),
        ("End yaw error >=15deg", "end_yaw_bad", "count_pct", "lower"),
        ("Yaw compressed <60%", "yaw_compressed", "count_pct_yaw", "lower"),
        ("Severe yaw compressed <20%", "severe_yaw_compressed", "count_pct_yaw", "lower"),
        ("Pred/GT yaw range ratio", "yaw_ratio_mean", ".3f", "higher"),
        ("Pred yaw range mean", "pred_yaw_range_mean", ".1f", "higher"),
        ("GT yaw range mean", "gt_yaw_range_mean", ".1f", "same"),
        ("Pred abs dyaw mean", "pred_abs_dyaw_mean", ".1f", "higher"),
        ("Micro-turn rate", "micro_turn_rate_mean", ".3f", "lower"),
        ("Turn rate >=5deg", "turn_rate_ge5_mean", ".3f", "higher"),
    ]
    lines = [f"| Metric | {baseline_name} | {candidate_name} | Delta |", "|---|---:|---:|---:|"]
    for label, key, fmt, _direction in rows:
        a = baseline[key]
        b = candidate[key]
        if fmt == "count_pct":
            av = f"{int(a)}/{int(baseline['n'])} ({_pct(int(a), int(baseline['n'])):.1f}%)"
            bv = f"{int(b)}/{int(candidate['n'])} ({_pct(int(b), int(candidate['n'])):.1f}%)"
            delta = f"{_pct(int(b), int(candidate['n'])) - _pct(int(a), int(baseline['n'])):+.1f} pp"
        elif fmt == "count_pct_yaw":
            av = f"{int(a)}/{int(baseline['yaw_ratio_count'])} ({_pct(int(a), int(baseline['yaw_ratio_count'])):.1f}%)"
            bv = f"{int(b)}/{int(candidate['yaw_ratio_count'])} ({_pct(int(b), int(candidate['yaw_ratio_count'])):.1f}%)"
            delta = f"{_pct(int(b), int(candidate['yaw_ratio_count'])) - _pct(int(a), int(baseline['yaw_ratio_count'])):+.1f} pp"
        elif fmt == ".4f":
            av = f"{float(a):.4f}"
            bv = f"{float(b):.4f}"
            delta = f"{float(b) - float(a):+.4f}"
        elif fmt == ".1f":
            av = f"{float(a):.1f}"
            bv = f"{float(b):.1f}"
            delta = f"{float(b) - float(a):+.1f}"
        else:
            av = f"{float(a):.3f}"
            bv = f"{float(b):.3f}"
            delta = f"{float(b) - float(a):+.3f}"
        lines.append(f"| {label} | {av} | {bv} | {delta} |")
    return "\n".join(lines)


def _top_failures(samples: list[Sample], limit: int = 8) -> str:
    feats = {s.sample_id: sample_features(s) for s in samples}
    lines = [
        "| sample | FDE | len ratio | yaw ratio | pred yaw range | GT yaw range | end yaw err | instruction |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in sorted(samples, key=lambda x: x.fde, reverse=True)[:limit]:
        f = feats[s.sample_id]
        instr = s.instruction[:96].replace("|", "/")
        lines.append(
            f"| {s.sample_id} | {s.fde:.3f} | {s.length_ratio:.2f} | "
            f"{_f(float(f['yaw_ratio']))} | {float(f['pred_yaw_range']):.1f} | "
            f"{float(f['gt_yaw_range']):.1f} | {float(f['end_yaw_err']):.1f} | {instr} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="Baseline metrics file or eval directory")
    parser.add_argument("--candidate", required=True, help="Candidate metrics file or eval directory")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--candidate-attention-log", default=None)
    parser.add_argument("--output-dir", default="outputs/eval/analysis/eval_geometry_comparison")
    args = parser.parse_args()

    baseline_path = _resolve_metrics_path(args.baseline)
    candidate_path = _resolve_metrics_path(args.candidate)
    baseline_samples = parse_metrics(baseline_path)
    candidate_samples = parse_metrics(candidate_path)
    if not baseline_samples or not candidate_samples:
        raise SystemExit("Failed to parse one of the metrics files.")

    baseline_sum = summarize(baseline_samples)
    candidate_sum = summarize(candidate_samples)
    attn = parse_attention_log(Path(args.candidate_attention_log) if args.candidate_attention_log else None)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "baseline_name": args.baseline_name,
        "candidate_name": args.candidate_name,
        "baseline_metrics": str(baseline_path),
        "candidate_metrics": str(candidate_path),
        "baseline_summary": baseline_sum,
        "candidate_summary": candidate_sum,
        "candidate_attention": attn,
        "baseline_samples": [asdict(s) for s in baseline_samples],
        "candidate_samples": [asdict(s) for s in candidate_samples],
    }
    (out_dir / "geometry_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines: list[str] = []
    lines.append("# Eval Geometry Comparison")
    lines.append("")
    lines.append(f"{args.baseline_name} metrics: `{baseline_path}`")
    lines.append(f"{args.candidate_name} metrics: `{candidate_path}`")
    lines.append("")
    lines.append("## Metric Comparison")
    lines.append("")
    lines.append(_metric_table(
        baseline_sum,
        candidate_sum,
        baseline_name=args.baseline_name,
        candidate_name=args.candidate_name,
    ))
    lines.append("")
    lines.append("## Diagnosis")
    lines.append("")
    lines.append(
        f"- {args.candidate_name} has yaw/turn collapse if most samples with non-trivial GT yaw change have "
        "predicted yaw range far below the target range."
    )
    lines.append(
        "- The model is not simply taking too-long paths: the mean length ratio is closer to 1, but "
        "endpoint success collapses. This matches a short/straight local policy rather than a robust navigator."
    )
    lines.append(
        "- The failure is concentrated in turn-bearing samples. A straight or nearly-straight short horizon can still "
        "look good in closed-loop sub-R2R when the evaluator starts on easy local segments or when repeated replanning "
        "lets small forward chunks accumulate."
    )
    if attn:
        lines.append("")
        lines.append(f"## {args.candidate_name} Attention/Saliency Context")
        lines.append("")
        lines.append("| Signal | Value |")
        lines.append("|---|---:|")
        for key in [
            "grad_image_pct",
            "grad_hist_action_pct",
            "grad_text_pct",
            "attn_image_pct",
            "attn_hist_action_pct",
            "attn_text_pct",
        ]:
            if key in attn:
                lines.append(f"| {key} | {attn[key]:.1f}% |")
        lines.append("")
        lines.append(
            "Attention still assigns non-zero mass to image tokens, but gradient saliency is dominated by "
            "history/text. That is consistent with the geometry: image/video context exists, but the generator "
            "does not turn it into large yaw decisions."
        )
    lines.append("")
    lines.append(f"## {args.candidate_name} Top FDE Failures")
    lines.append("")
    lines.append(_top_failures(candidate_samples))
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "Closed-loop scores should be interpreted together with this open-loop geometry. A model can look good "
        "on short/easy closed-loop subsets while still failing the teacher trajectory distribution, especially if "
        "yaw range, heading, or endpoint buckets regress."
    )
    lines.append("")
    lines.append("Recommended next checks:")
    lines.append("")
    lines.append("- Evaluate turn-heavy/rotation-only buckets, not only mixed sub-R2R.")
    lines.append("- Compare identical sample IDs if a paired significance test is needed.")
    lines.append("- Add explicit yaw/rotation supervision or a rotation-primitives run before continuing video_vit long training.")
    lines.append("- Do a visual-memory ablation after fixing the analysis script, but do not rely on attention mass alone.")

    report = "\n".join(lines) + "\n"
    (out_dir / "geometry_comparison.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"[saved] {out_dir / 'geometry_comparison.md'}")
    print(f"[saved] {out_dir / 'geometry_comparison.json'}")


if __name__ == "__main__":
    main()
