#!/usr/bin/env python3
"""Analyze yaw/curvature failure modes from eval_trained_data.py metrics.

This is intentionally file-based: it does not load the model and is safe to run
while training is using the GPUs.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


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
SUMMARY_DETAIL_RE = re.compile(
    r"Sample (\d+): F1=([0-9.]+)\n\s+GT:\s*(.*?)\n\s+Gen:\s*(.*?)(?=\n\s+Sample |\Z)",
    re.S,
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
    pred: np.ndarray
    gt: np.ndarray
    generated_summary: str | None = None
    gt_summary: str | None = None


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


def _yaw_deltas_deg(yaws: np.ndarray) -> np.ndarray:
    return np.array([_signed_angle_diff_deg(float(yaws[i]), float(yaws[i - 1])) for i in range(1, len(yaws))])


def _parse_summary_details(text: str) -> dict[int, tuple[str | None, str | None]]:
    out: dict[int, tuple[str | None, str | None]] = {}
    for match in SUMMARY_DETAIL_RE.finditer(text):
        sample_id = int(match.group(1))
        gt = match.group(3).strip()
        gen = match.group(4).strip()
        gt = None if gt == "(empty/no <summary> tag)" else gt
        gen = None if gen == "(empty/no <summary> tag)" else gen
        out[sample_id] = (gen, gt)
    return out


def parse_metrics(path: Path) -> list[Sample]:
    text = path.read_text(encoding="utf-8")
    summary_map = _parse_summary_details(text)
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

        pred_rows = []
        gt_rows = []
        for line in block.splitlines():
            row = ROW_RE.match(line)
            if row:
                pred_rows.append([float(row.group(2)), float(row.group(3)), float(row.group(4))])
                gt_rows.append([float(row.group(5)), float(row.group(6)), float(row.group(7))])
        if not pred_rows:
            continue

        gen_summary, gt_summary = summary_map.get(sample_id, (None, None))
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
                pred=np.asarray(pred_rows, dtype=np.float64),
                gt=np.asarray(gt_rows, dtype=np.float64),
                generated_summary=gen_summary,
                gt_summary=gt_summary,
            )
        )
    return samples


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(ys) < 2:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def _sample_features(sample: Sample) -> dict[str, float]:
    pred_yaw = sample.pred[:, 2]
    gt_yaw = sample.gt[:, 2]
    pred_dyaw = _yaw_deltas_deg(pred_yaw)
    gt_dyaw = _yaw_deltas_deg(gt_yaw)
    pred_range = float(np.max(pred_yaw) - np.min(pred_yaw))
    gt_range = float(np.max(gt_yaw) - np.min(gt_yaw))
    yaw_ratio = pred_range / gt_range if gt_range >= 10.0 else float("nan")
    end_yaw_err = _angle_diff_deg(float(pred_yaw[-1]), float(gt_yaw[-1]))
    last16_yaw_err = _mean([_angle_diff_deg(float(a), float(b)) for a, b in zip(pred_yaw[16:], gt_yaw[16:])])
    heading_err = _angle_diff_deg(_path_heading(sample.pred), _path_heading(sample.gt))
    final_xy_err = float(np.linalg.norm(sample.pred[-1, :2] - sample.gt[-1, :2]))
    lateral_signed = float(
        (sample.gt[-1, 0] * sample.pred[-1, 1] - sample.gt[-1, 1] * sample.pred[-1, 0])
        / (np.linalg.norm(sample.gt[-1, :2]) + 1e-6)
    )
    return {
        "pred_yaw_range": pred_range,
        "gt_yaw_range": gt_range,
        "yaw_ratio": yaw_ratio,
        "end_yaw_err": end_yaw_err,
        "last16_yaw_err": last16_yaw_err,
        "pred_abs_dyaw": float(np.sum(np.abs(pred_dyaw))),
        "gt_abs_dyaw": float(np.sum(np.abs(gt_dyaw))),
        "abs_dyaw_ratio": float(np.sum(np.abs(pred_dyaw)) / (np.sum(np.abs(gt_dyaw)) + 1e-6)),
        "pred_micro_turn_rate": float(np.mean((np.abs(pred_dyaw) > 0.1) & (np.abs(pred_dyaw) < 1.0))),
        "gt_micro_turn_rate": float(np.mean((np.abs(gt_dyaw) > 0.1) & (np.abs(gt_dyaw) < 1.0))),
        "pred_turn_rate": float(np.mean(np.abs(pred_dyaw) >= 1.0)),
        "gt_turn_rate": float(np.mean(np.abs(gt_dyaw) >= 1.0)),
        "heading_err": heading_err,
        "final_xy_err": final_xy_err,
        "lateral_signed": lateral_signed,
    }


def _print_group(label: str, samples: list[Sample], feats: dict[int, dict[str, float]]) -> None:
    if not samples:
        return
    ids = [s.sample_id for s in samples]
    print(f"\n## {label} (N={len(samples)})")
    print(f"FDE mean/median: {_mean([s.fde for s in samples]):.4f} / {_median([s.fde for s in samples]):.4f}")
    print(f"Length ratio mean/median: {_mean([s.length_ratio for s in samples]):.2f} / {_median([s.length_ratio for s in samples]):.2f}")
    print(f"Heading err mean/median: {_mean([feats[i]['heading_err'] for i in ids]):.1f} / {_median([feats[i]['heading_err'] for i in ids]):.1f} deg")
    print(f"End yaw err mean/median: {_mean([feats[i]['end_yaw_err'] for i in ids]):.1f} / {_median([feats[i]['end_yaw_err'] for i in ids]):.1f} deg")
    ratios = [feats[i]["yaw_ratio"] for i in ids if not math.isnan(feats[i]["yaw_ratio"])]
    if ratios:
        print(f"Yaw range ratio mean/median: {_mean(ratios):.2f} / {_median(ratios):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "metrics",
        nargs="?",
        default=str(REPO_ROOT / "outputs/eval/VLN-CE-r2r_checkpoint-9000_full_cot_hist_act_rel_e2e_4step_pi_fast/inference_metrics_detailed.txt"),
        help="metrics file or eval output directory",
    )
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()

    path = _resolve_metrics_path(args.metrics)
    samples = parse_metrics(path)
    if not samples:
        raise SystemExit(f"No samples parsed from {path}")
    feats = {s.sample_id: _sample_features(s) for s in samples}

    print(f"Metrics: {path}")
    print(f"Parsed samples: {len(samples)}")
    print("\n## Overall")
    print(f"ADE mean/median: {_mean([s.ade for s in samples]):.4f} / {_median([s.ade for s in samples]):.4f}")
    print(f"FDE mean/median: {_mean([s.fde for s in samples]):.4f} / {_median([s.fde for s in samples]):.4f}")
    print(f"Mid FDE mean/median: {_mean([s.mid_fde for s in samples]):.4f} / {_median([s.mid_fde for s in samples]):.4f}")
    print(f"Length ratio mean/median: {_mean([s.length_ratio for s in samples]):.2f} / {_median([s.length_ratio for s in samples]):.2f}")

    ids = [s.sample_id for s in samples]
    print("\n## Correlations with FDE")
    for key in [
        "heading_err",
        "end_yaw_err",
        "last16_yaw_err",
        "pred_yaw_range",
        "gt_yaw_range",
        "abs_dyaw_ratio",
        "pred_micro_turn_rate",
        "lateral_signed",
    ]:
        xs = [feats[i][key] for i in ids if not math.isnan(feats[i][key])]
        ys = [s.fde for s in samples if not math.isnan(feats[s.sample_id][key])]
        print(f"{key:>22}: r={_corr(xs, ys): .3f}")

    good_len_bad_fde = [s for s in samples if 0.8 <= s.length_ratio <= 1.2 and s.fde >= 0.4]
    bad_len = [s for s in samples if s.length_ratio < 0.8 or s.length_ratio > 1.2]
    bad_heading = [s for s in samples if feats[s.sample_id]["heading_err"] >= 15.0]
    yaw_compressed = [
        s for s in samples
        if not math.isnan(feats[s.sample_id]["yaw_ratio"]) and feats[s.sample_id]["yaw_ratio"] < 0.6
    ]
    micro_turn_heavy = [s for s in samples if feats[s.sample_id]["pred_micro_turn_rate"] >= 0.35]

    _print_group("Length OK but FDE >= 0.4", good_len_bad_fde, feats)
    _print_group("Length ratio outside [0.8, 1.2]", bad_len, feats)
    _print_group("Endpoint heading error >= 15 deg", bad_heading, feats)
    _print_group("Yaw range compressed (<60%, GT range >=10 deg)", yaw_compressed, feats)
    _print_group("Pred micro-turn heavy (>35% steps in 0.1-1.0 deg)", micro_turn_heavy, feats)

    generated = [s for s in samples if s.generated_summary]
    not_generated = [s for s in samples if not s.generated_summary]
    print("\n## Generated-summary correlation check")
    print("Note: eval_trained_data.py generates summary after action prediction for logging; this is correlation, not causal input.")
    _print_group("Generated <summary>", generated, feats)
    _print_group("No generated <summary>", not_generated, feats)

    print(f"\n## Top {args.top_k} FDE failures")
    print("| sample | FDE | len | heading_err | end_yaw | yaw_ratio | micro_turn | summary? | instruction |")
    print("|---:|---:|---:|---:|---:|---:|---:|:---:|---|")
    for s in sorted(samples, key=lambda x: x.fde, reverse=True)[: args.top_k]:
        f = feats[s.sample_id]
        yaw_ratio = "nan" if math.isnan(f["yaw_ratio"]) else f"{f['yaw_ratio']:.2f}"
        summary_flag = "Y" if s.generated_summary else "N"
        instruction = s.instruction[:90].replace("|", "/")
        print(
            f"| {s.sample_id} | {s.fde:.3f} | {s.length_ratio:.2f} | "
            f"{f['heading_err']:.1f} | {f['end_yaw_err']:.1f} | {yaw_ratio} | "
            f"{f['pred_micro_turn_rate']:.2f} | {summary_flag} | {instruction} |"
        )


if __name__ == "__main__":
    main()
