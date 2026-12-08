#!/usr/bin/env python3

import argparse
import re
from pathlib import Path


METRICS = [
    ("ADE", "lower"),
    ("FDE", "lower"),
    ("First-Half ADE", "lower"),
    ("Midpoint FDE", "lower"),
    ("Mean Length Ratio", "target_1"),
    ("Median Length Ratio", "target_1"),
    ("Traj Endpoint (<20cm)", "higher"),
    ("Mid Traj Endpoint (<20cm)", "higher"),
    ("Recall", "higher"),
    ("False Positive", "lower"),
    ("Token F1 (paired)", "higher"),
    ("Exact Match", "higher"),
]


def _resolve_metrics_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_dir():
        return path / "inference_metrics_detailed.txt"
    return path


def _parse_value(text: str, key: str):
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith(key):
            continue
        rest = line[len(key):].strip()
        match = re.match(r"^([0-9.]+)(?:\s*m|%)?(?:\s{2,}.*)?$", rest)
        if match:
            return float(match.group(1))
    return None


def _load_metrics(path: Path):
    text = path.read_text(encoding="utf-8")
    data = {}
    for key, _ in METRICS:
        value = _parse_value(text, key)
        if value is not None:
            data[key] = value
    return data


def _format_value(key: str, value: float) -> str:
    if key in {"ADE", "FDE", "First-Half ADE", "Midpoint FDE"}:
        return f"{value:.4f} m"
    if key in {"Traj Endpoint (<20cm)", "Mid Traj Endpoint (<20cm)", "Recall", "False Positive", "Exact Match"}:
        return f"{value:.1f}%"
    return f"{value:.3f}" if key == "Token F1 (paired)" else f"{value:.2f}"


def _delta_label(key: str, baseline: float, new: float, direction: str) -> str:
    tol = 1e-12
    if direction == "lower":
        if abs(new - baseline) <= tol:
            better = None
        else:
            better = new < baseline
        delta = new - baseline
    elif direction == "higher":
        if abs(new - baseline) <= tol:
            better = None
        else:
            better = new > baseline
        delta = new - baseline
    else:
        new_dist = abs(new - 1.0)
        baseline_dist = abs(baseline - 1.0)
        if abs(new_dist - baseline_dist) <= tol:
            better = None
        else:
            better = new_dist < baseline_dist
        delta = abs(new - 1.0) - abs(baseline - 1.0)

    if direction in {"higher"} and key in {"Traj Endpoint (<20cm)", "Mid Traj Endpoint (<20cm)", "Recall", "False Positive", "Exact Match"}:
        delta_str = f"{delta:+.1f} pp"
    elif direction == "lower":
        if key in {"ADE", "FDE", "First-Half ADE", "Midpoint FDE"}:
            delta_str = f"{delta:+.4f} m"
        else:
            delta_str = f"{delta:+.3f}"
    elif direction == "higher":
        delta_str = f"{delta:+.3f}"
    else:
        delta_str = f"{delta:+.3f} vs |x-1|"

    if better is None:
        verdict = "same"
    else:
        verdict = "better" if better else "worse"
    return delta_str, verdict


def main():
    parser = argparse.ArgumentParser(description="Compare two eval_trained_data.py summaries.")
    parser.add_argument("--baseline", required=True, help="Baseline metrics file or directory")
    parser.add_argument("--new", required=True, help="New metrics file or directory")
    args = parser.parse_args()

    baseline_path = _resolve_metrics_path(args.baseline)
    new_path = _resolve_metrics_path(args.new)

    baseline = _load_metrics(baseline_path)
    new = _load_metrics(new_path)

    print(f"Baseline: {baseline_path}")
    print(f"New:      {new_path}")
    print()
    print("| Metric | Baseline | New | Delta | Verdict |")
    print("|---|---:|---:|---:|---|")
    for key, direction in METRICS:
        if key not in baseline or key not in new:
            continue
        delta_str, verdict = _delta_label(key, baseline[key], new[key], direction)
        print(
            f"| {key} | {_format_value(key, baseline[key])} | {_format_value(key, new[key])} | {delta_str} | {verdict} |"
        )


if __name__ == "__main__":
    main()
