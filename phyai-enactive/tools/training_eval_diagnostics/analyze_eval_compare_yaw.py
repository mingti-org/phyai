#!/usr/bin/env python3

import argparse
import re
from pathlib import Path


SAMPLE_RE = re.compile(r"^Sample (\d+):$", re.M)
FDE_RE = re.compile(r"Final Displacement Error:\s*([0-9.]+) m")
ROW_RE = re.compile(
    r"^\s*(\d+) \| \(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\) \| "
    r"\(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\)$"
)


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _resolve_metrics_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_dir():
        return path / "inference_metrics_detailed.txt"
    return path


def _parse_metrics(path: Path):
    text = path.read_text(encoding="utf-8")
    starts = list(SAMPLE_RE.finditer(text))
    data = {}
    for idx, match in enumerate(starts):
        sample_id = int(match.group(1))
        start = match.start()
        end = starts[idx + 1].start() if idx + 1 < len(starts) else text.find("FINAL EVALUATION SUMMARY", start)
        if end == -1:
            end = len(text)
        block = text[start:end]

        fde_match = FDE_RE.search(block)
        if not fde_match:
            continue

        pred_yaw = []
        gt_yaw = []
        for line in block.splitlines():
            row_match = ROW_RE.match(line)
            if row_match:
                pred_yaw.append(float(row_match.group(4)))
                gt_yaw.append(float(row_match.group(7)))

        if not pred_yaw or not gt_yaw:
            continue

        pred_range = max(pred_yaw) - min(pred_yaw)
        gt_range = max(gt_yaw) - min(gt_yaw)
        ratio = pred_range / gt_range if gt_range >= 10.0 else None

        tail_pred_yaw = pred_yaw[16:] if len(pred_yaw) > 16 else pred_yaw
        tail_gt_yaw = gt_yaw[16:] if len(gt_yaw) > 16 else gt_yaw
        tail_err = sum(_ang_diff(a, b) for a, b in zip(tail_pred_yaw, tail_gt_yaw)) / len(tail_pred_yaw)

        data[sample_id] = {
            "fde": float(fde_match.group(1)),
            "pred_range": pred_range,
            "gt_range": gt_range,
            "ratio": ratio,
            "end_err": _ang_diff(pred_yaw[-1], gt_yaw[-1]),
            "last16_err": tail_err,
        }
    return data


def _mean(values):
    return sum(values) / len(values) if values else float("nan")


def _median(values):
    if not values:
        return float("nan")
    vals = sorted(values)
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def _turn_bin(gt_range: float) -> str:
    if gt_range < 10:
        return "small (0-10°)"
    if gt_range < 20:
        return "medium (10-20°)"
    if gt_range < 30:
        return "large (20-30°)"
    return "sharp (>30°)"


def _format_float(value: float, ndigits: int = 3) -> str:
    return f"{value:.{ndigits}f}"


def _summarize(items):
    ratios = [x["ratio"] for x in items if x["ratio"] is not None]
    pred_ranges = [x["pred_range"] for x in items]
    gt_ranges = [x["gt_range"] for x in items]
    end_errs = [x["end_err"] for x in items]
    last16_errs = [x["last16_err"] for x in items]
    severe = [x for x in items if x["ratio"] is not None and x["ratio"] < 0.5]
    return {
        "pred_range_mean": _mean(pred_ranges),
        "pred_range_median": _median(pred_ranges),
        "gt_range_mean": _mean(gt_ranges),
        "gt_range_median": _median(gt_ranges),
        "ratio_mean": _mean(ratios),
        "ratio_median": _median(ratios),
        "ratio_count": len(ratios),
        "severe_count": len(severe),
        "end_err_mean": _mean(end_errs),
        "end_err_median": _median(end_errs),
        "end_err_gt10": sum(1 for x in end_errs if x > 10),
        "last16_mean": _mean(last16_errs),
        "last16_median": _median(last16_errs),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare yaw-specific metrics from two eval_trained_data.py outputs.")
    parser.add_argument("--baseline", required=True, help="Baseline metrics file or directory")
    parser.add_argument("--new", required=True, help="New metrics file or directory")
    args = parser.parse_args()

    baseline_path = _resolve_metrics_path(args.baseline)
    new_path = _resolve_metrics_path(args.new)
    baseline = _parse_metrics(baseline_path)
    new = _parse_metrics(new_path)
    ids = sorted(set(baseline) & set(new))

    base_items = [baseline[sid] for sid in ids]
    new_items = [new[sid] for sid in ids]
    base_sum = _summarize(base_items)
    new_sum = _summarize(new_items)

    valid_ratio_ids = [sid for sid in ids if baseline[sid]["ratio"] is not None and new[sid]["ratio"] is not None]
    improved_ratio_ids = [sid for sid in valid_ratio_ids if new[sid]["ratio"] > baseline[sid]["ratio"]]
    worsened_ratio_ids = [sid for sid in valid_ratio_ids if new[sid]["ratio"] < baseline[sid]["ratio"]]

    def _diff_list(group_ids, key):
        return [new[sid][key] - baseline[sid][key] for sid in group_ids]

    dratio = _diff_list(valid_ratio_ids, "ratio")
    dfde = _diff_list(valid_ratio_ids, "fde")
    _diff_list(valid_ratio_ids, "last16_err")
    _diff_list(valid_ratio_ids, "end_err")

    mx = _mean(dratio)
    my = _mean(dfde)
    corr_num = sum((x - mx) * (y - my) for x, y in zip(dratio, dfde))
    corr_den = (sum((x - mx) ** 2 for x in dratio) * sum((y - my) ** 2 for y in dfde)) ** 0.5
    corr = corr_num / corr_den if corr_den > 0 else float("nan")

    print(f"Baseline: {baseline_path}")
    print(f"New:      {new_path}")
    print()

    print("## Aggregate")
    print()
    print("| Metric | Baseline | New |")
    print("|---|---:|---:|")
    print(f"| Pred yaw range (mean / median) | {_format_float(base_sum['pred_range_mean'],1)}° / {_format_float(base_sum['pred_range_median'],1)}° | {_format_float(new_sum['pred_range_mean'],1)}° / {_format_float(new_sum['pred_range_median'],1)}° |")
    print(f"| GT yaw range (mean / median) | {_format_float(base_sum['gt_range_mean'],1)}° / {_format_float(base_sum['gt_range_median'],1)}° | {_format_float(new_sum['gt_range_mean'],1)}° / {_format_float(new_sum['gt_range_median'],1)}° |")
    print(f"| Pred/GT yaw range ratio (mean / median) | {_format_float(base_sum['ratio_mean'])} / {_format_float(base_sum['ratio_median'])} | {_format_float(new_sum['ratio_mean'])} / {_format_float(new_sum['ratio_median'])} |")
    print(f"| Severe compression (<50%) | {base_sum['severe_count']}/{base_sum['ratio_count']} ({_format_float(base_sum['severe_count'] / base_sum['ratio_count'] * 100,1)}%) | {new_sum['severe_count']}/{new_sum['ratio_count']} ({_format_float(new_sum['severe_count'] / new_sum['ratio_count'] * 100,1)}%) |")
    print(f"| End yaw error (mean / median) | {_format_float(base_sum['end_err_mean'],1)}° / {_format_float(base_sum['end_err_median'],1)}° | {_format_float(new_sum['end_err_mean'],1)}° / {_format_float(new_sum['end_err_median'],1)}° |")
    print(f"| End yaw error >10° | {base_sum['end_err_gt10']}/{len(ids)} ({_format_float(base_sum['end_err_gt10'] / len(ids) * 100,1)}%) | {new_sum['end_err_gt10']}/{len(ids)} ({_format_float(new_sum['end_err_gt10'] / len(ids) * 100,1)}%) |")
    print(f"| Last-16 mean yaw error (mean / median) | {_format_float(base_sum['last16_mean'],1)}° / {_format_float(base_sum['last16_median'],1)}° | {_format_float(new_sum['last16_mean'],1)}° / {_format_float(new_sum['last16_median'],1)}° |")
    print()

    print("## By GT Turn Bin")
    print()
    print("| GT turn bin | N | Baseline ratio | New ratio | Baseline FDE | New FDE |")
    print("|---|---:|---:|---:|---:|---:|")
    for label in ["small (0-10°)", "medium (10-20°)", "large (20-30°)", "sharp (>30°)"]:
        subset = [sid for sid in ids if _turn_bin(baseline[sid]["gt_range"]) == label]
        base_ratios = [baseline[sid]["ratio"] for sid in subset if baseline[sid]["ratio"] is not None]
        new_ratios = [new[sid]["ratio"] for sid in subset if new[sid]["ratio"] is not None]
        print(
            f"| {label} | {len(subset)} | "
            f"{(_format_float(_mean(base_ratios)) if base_ratios else '—')} | "
            f"{(_format_float(_mean(new_ratios)) if new_ratios else '—')} | "
            f"{_format_float(_mean([baseline[sid]['fde'] for sid in subset]))} | "
            f"{_format_float(_mean([new[sid]['fde'] for sid in subset]))} |"
        )
    print()

    print("## Joint Change Analysis")
    print()
    print("| Slice | N | Avg Δratio | Avg ΔFDE | Avg Δend yaw err | Avg Δlast16 yaw err | Better FDE | Worse FDE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, group_ids in [
        ("ratio improved", improved_ratio_ids),
        ("ratio worsened", worsened_ratio_ids),
    ]:
        dfde_group = _diff_list(group_ids, "fde")
        dend_group = _diff_list(group_ids, "end_err")
        dlast_group = _diff_list(group_ids, "last16_err")
        dratio_group = _diff_list(group_ids, "ratio")
        better_fde = sum(1 for x in dfde_group if x < 0)
        worse_fde = sum(1 for x in dfde_group if x > 0)
        print(
            f"| {label} | {len(group_ids)} | {_format_float(_mean(dratio_group))} | {_format_float(_mean(dfde_group),4)} | "
            f"{_format_float(_mean(dend_group),1)}° | {_format_float(_mean(dlast_group),1)}° | {better_fde} | {worse_fde} |"
        )
    print()
    print(f"- Corr(Δratio, ΔFDE) = {_format_float(corr)}")
    both_worse = [sid for sid in valid_ratio_ids if new[sid]['ratio'] < baseline[sid]['ratio'] and new[sid]['fde'] > baseline[sid]['fde']]
    print(f"- ratio worsened & FDE worsened: {len(both_worse)}/{len(valid_ratio_ids)} ({_format_float(len(both_worse) / len(valid_ratio_ids) * 100,1)}%)")


if __name__ == "__main__":
    main()
