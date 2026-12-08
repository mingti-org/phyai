#!/usr/bin/env python3
"""Bucket Enactive eval failures by trajectory geometry and summary behavior."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median


STOP_RE = re.compile(
    r"\b(stop|stopped|wait|waiting|pause|remain|stand|arrived|reached|once you are|at the)\b",
    re.IGNORECASE,
)
SAMPLE_RE = re.compile(r"^Sample\s+(\d+):\s*$")
FLOAT_RE = r"[-+]?\d+(?:\.\d+)?"
TRAJ_RE = re.compile(
    rf"^\s*(\d+)\s+\|\s+\(\s*({FLOAT_RE}),\s*({FLOAT_RE}),\s*({FLOAT_RE})\)\s+\|\s+"
    rf"\(\s*({FLOAT_RE}),\s*({FLOAT_RE}),\s*({FLOAT_RE})\)"
)


@dataclass
class Sample:
    sample_id: int
    instruction: str = ""
    ade: float = math.nan
    fde: float = math.nan
    first_half_ade: float = math.nan
    midpoint_fde: float = math.nan
    length_ratio: float = math.nan
    pred_len: float = math.nan
    gt_len: float = math.nan
    pred_traj: list[tuple[float, float, float]] = field(default_factory=list)
    gt_traj: list[tuple[float, float, float]] = field(default_factory=list)
    success: bool = False
    half_success: bool = False
    summary_gt: str | None = None
    summary_gen: str | None = None

    @property
    def final_pred(self) -> tuple[float, float, float]:
        return self.pred_traj[-1] if self.pred_traj else (math.nan, math.nan, math.nan)

    @property
    def final_gt(self) -> tuple[float, float, float]:
        return self.gt_traj[-1] if self.gt_traj else (math.nan, math.nan, math.nan)


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def sign_mismatch(pred: float, gt: float, threshold: float) -> bool:
    return abs(gt) >= threshold and abs(pred) >= threshold and pred * gt < 0


def fmt(value: float, digits: int = 3) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def parse_metrics(path: Path) -> list[Sample]:
    samples: list[Sample] = []
    current: Sample | None = None
    lines = path.read_text(encoding="utf-8").splitlines()

    for line in lines:
        sample_match = SAMPLE_RE.match(line.strip())
        if sample_match:
            current = Sample(sample_id=int(sample_match.group(1)))
            samples.append(current)
            continue
        if current is None:
            continue

        stripped = line.strip()
        if stripped.startswith("Instruction:"):
            current.instruction = stripped.split("Instruction:", 1)[1].strip()
        elif stripped.startswith("Average Displacement Error:"):
            current.ade = float(stripped.rsplit(":", 1)[1].split()[0])
        elif stripped.startswith("Final Displacement Error:"):
            current.fde = float(stripped.rsplit(":", 1)[1].split()[0])
        elif stripped.startswith("First-Half ADE") and ":" in stripped:
            current.first_half_ade = float(stripped.rsplit(":", 1)[1].split()[0])
        elif stripped.startswith("Midpoint FDE") and ":" in stripped:
            current.midpoint_fde = float(stripped.rsplit(":", 1)[1].split()[0])
        elif stripped.startswith("Pred/GT Length Ratio:"):
            match = re.search(rf"Ratio:\s+({FLOAT_RE}).*Pred:({FLOAT_RE})m\s*/\s*GT:({FLOAT_RE})m", stripped)
            if match:
                current.length_ratio = float(match.group(1))
                current.pred_len = float(match.group(2))
                current.gt_len = float(match.group(3))
        elif stripped.startswith("> Trajectory Success"):
            current.success = ":YES" in stripped
        elif stripped.startswith("> Half-Trajectory Success"):
            current.half_success = ": YES" in stripped or ":YES" in stripped
        else:
            traj_match = TRAJ_RE.match(line)
            if traj_match:
                values = [float(v) for v in traj_match.groups()[1:]]
                current.pred_traj.append((values[0], values[1], values[2]))
                current.gt_traj.append((values[3], values[4], values[5]))

    parse_summary_comparison(lines, {sample.sample_id: sample for sample in samples})
    return samples


def parse_summary_comparison(lines: list[str], by_id: dict[int, Sample]) -> None:
    current: Sample | None = None
    for line in lines:
        match = re.match(r"^\s*Sample\s+(\d+):\s+F1=", line)
        if match:
            current = by_id.get(int(match.group(1)))
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("GT:"):
            current.summary_gt = stripped.split("GT:", 1)[1].strip()
        elif stripped.startswith("Gen:"):
            current.summary_gen = stripped.split("Gen:", 1)[1].strip()


def sample_features(sample: Sample, args: argparse.Namespace) -> dict[str, float | bool]:
    pred_x, pred_y, pred_yaw = sample.final_pred
    gt_x, gt_y, gt_yaw = sample.final_gt
    yaw_error = abs(wrap_deg(pred_yaw - gt_yaw))
    lateral_error = abs(pred_y - gt_y)
    forward_error = abs(pred_x - gt_x)
    yaw_sign_bad = sign_mismatch(pred_yaw, gt_yaw, args.yaw_sign_min_deg)
    lateral_sign_bad = sign_mismatch(pred_y, gt_y, args.lateral_sign_min_m)
    stop_text = bool(STOP_RE.search(sample.instruction))
    short_target = not math.isnan(sample.gt_len) and sample.gt_len <= args.short_gt_len_m
    summary_gt_empty = sample.summary_gt in {None, "(empty/no <summary> tag)"}
    summary_gen_empty = sample.summary_gen in {None, "(empty/no <summary> tag)"}

    return {
        "yaw_error": yaw_error,
        "lateral_error": lateral_error,
        "forward_error": forward_error,
        "yaw_sign_mismatch": yaw_sign_bad,
        "lateral_sign_mismatch": lateral_sign_bad,
        "sign_mismatch": yaw_sign_bad or lateral_sign_bad,
        "stop_text": stop_text,
        "short_target": short_target,
        "summary_fp": summary_gt_empty and not summary_gen_empty,
        "endpoint_fail": sample.fde > args.endpoint_threshold_m,
        "length_overshoot": sample.length_ratio > args.length_ratio_high,
        "length_undershoot": sample.length_ratio < args.length_ratio_low,
        "stop_overshoot": (stop_text or short_target) and sample.pred_len > sample.gt_len + args.stop_extra_m,
        "yaw_large": yaw_error > args.yaw_error_high_deg,
    }


def summarize(name: str, rows: list[tuple[Sample, dict[str, float | bool]]]) -> str:
    if not rows:
        return f"| {name} | 0 | - | - | - | - | - |\n"

    samples = [row[0] for row in rows]
    features = [row[1] for row in rows]
    success_rate = 100.0 * sum(sample.success for sample in samples) / len(samples)
    high_ids = " ".join(str(sample.sample_id) for sample in sorted(samples, key=lambda item: item.fde, reverse=True)[:8])
    return (
        f"| {name} | {len(samples)} | {mean(sample.ade for sample in samples):.4f} | "
        f"{mean(sample.fde for sample in samples):.4f} | "
        f"{mean(sample.length_ratio for sample in samples):.2f} | "
        f"{mean(float(feature['yaw_error']) for feature in features):.1f} | "
        f"{success_rate:.1f}% | {high_ids} |\n"
    )


def build_report(samples: list[Sample], args: argparse.Namespace) -> str:
    rows = [(sample, sample_features(sample, args)) for sample in samples]
    buckets = {
        "all": rows,
        f"endpoint_fail(FDE>{args.endpoint_threshold_m:.2f})": [row for row in rows if row[1]["endpoint_fail"]],
        f"length_overshoot(ratio>{args.length_ratio_high:.2f})": [row for row in rows if row[1]["length_overshoot"]],
        f"length_undershoot(ratio<{args.length_ratio_low:.2f})": [row for row in rows if row[1]["length_undershoot"]],
        f"stop_or_short_target_overshoot(+>{args.stop_extra_m:.2f}m)": [row for row in rows if row[1]["stop_overshoot"]],
        f"yaw_large(>{args.yaw_error_high_deg:.0f}deg)": [row for row in rows if row[1]["yaw_large"]],
        "yaw_or_lateral_sign_mismatch": [row for row in rows if row[1]["sign_mismatch"]],
        "summary_false_positive": [row for row in rows if row[1]["summary_fp"]],
    }

    lines = [
        "# Enactive eval geometry bucket analysis",
        "",
        f"- metrics: `{args.metrics}`",
        f"- samples: {len(samples)}",
        f"- median length ratio: {fmt(median(sample.length_ratio for sample in samples), 2)}",
        "",
        "## Bucket summary",
        "",
        "| bucket | n | mean ADE | mean FDE | mean length ratio | mean final yaw err deg | success | top FDE sample ids |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, bucket_rows in buckets.items():
        lines.append(summarize(name, bucket_rows).rstrip())

    lines.extend(["", "## Top endpoint failures", ""])
    lines.append(
        "| sample | ADE | FDE | length ratio | pred/gt len | final pred xyz | final gt xyz | yaw err | flags | instruction |"
    )
    lines.append("|---:|---:|---:|---:|---:|---|---|---:|---|---|")
    for sample, features in sorted(rows, key=lambda row: row[0].fde, reverse=True)[: args.top_k]:
        pred_x, pred_y, pred_yaw = sample.final_pred
        gt_x, gt_y, gt_yaw = sample.final_gt
        flags = [
            name
            for name in (
                "length_overshoot",
                "length_undershoot",
                "stop_overshoot",
                "yaw_large",
                "sign_mismatch",
                "summary_fp",
            )
            if features[name]
        ]
        instruction = sample.instruction.replace("|", "/")
        if len(instruction) > 140:
            instruction = instruction[:137] + "..."
        lines.append(
            f"| {sample.sample_id} | {sample.ade:.4f} | {sample.fde:.4f} | {sample.length_ratio:.2f} | "
            f"{sample.pred_len:.2f}/{sample.gt_len:.2f} | "
            f"({pred_x:.2f},{pred_y:.2f},{pred_yaw:.1f}) | ({gt_x:.2f},{gt_y:.2f},{gt_yaw:.1f}) | "
            f"{float(features['yaw_error']):.1f} | {','.join(flags) or '-'} | {instruction} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--endpoint-threshold-m", type=float, default=0.2)
    parser.add_argument("--length-ratio-high", type=float, default=1.5)
    parser.add_argument("--length-ratio-low", type=float, default=0.67)
    parser.add_argument("--short-gt-len-m", type=float, default=0.25)
    parser.add_argument("--stop-extra-m", type=float, default=0.25)
    parser.add_argument("--yaw-error-high-deg", type=float, default=30.0)
    parser.add_argument("--yaw-sign-min-deg", type=float, default=10.0)
    parser.add_argument("--lateral-sign-min-m", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=15)
    args = parser.parse_args()

    samples = parse_metrics(args.metrics)
    report = build_report(samples, args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
