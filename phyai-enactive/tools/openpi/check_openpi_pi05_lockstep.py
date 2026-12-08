#!/usr/bin/env python3
"""Compare 100-step authoritative JAX and Enactive FSDP lockstep artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.openpi.check_openpi_pi05_train_step_parity import _comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", required=True)
    parser.add_argument("--enactive-dir", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 100))
    parser.add_argument("--loss-rtol", type=float, default=2e-3)
    parser.add_argument("--loss-atol", type=float, default=2e-5)
    parser.add_argument("--grad-norm-rtol", type=float, default=2e-3)
    parser.add_argument("--grad-norm-atol", type=float, default=2e-5)
    parser.add_argument("--parameter-rtol", type=float, default=2e-5)
    parser.add_argument("--parameter-atol", type=float, default=2e-6)
    parser.add_argument("--gradient-rtol", type=float, default=2e-2)
    parser.add_argument("--gradient-atol", type=float, default=2e-5)
    parser.add_argument("--update-rtol", type=float, default=2e-2)
    parser.add_argument("--update-atol", type=float, default=2e-8)
    parser.add_argument("--ema-rtol", type=float, default=2e-5)
    parser.add_argument("--ema-atol", type=float, default=2e-6)
    parser.add_argument("--cross-loss-max-relative", type=float, default=5e-3)
    parser.add_argument("--cross-loss-final-relative", type=float, default=5e-3)
    parser.add_argument("--cross-grad-median-relative", type=float, default=3e-2)
    parser.add_argument("--cross-grad-p95-relative", type=float, default=5e-2)
    parser.add_argument("--cross-grad-max-relative", type=float, default=2.5e-1)
    parser.add_argument("--cross-grad-final-relative", type=float, default=5e-2)
    parser.add_argument("--cross-grad-outlier-relative", type=float, default=1e-1)
    parser.add_argument("--cross-grad-outlier-fraction", type=float, default=2.5e-2)
    parser.add_argument("--cross-parameter-relative-l2", type=float, default=1e-4)
    parser.add_argument("--cross-parameter-max-abs", type=float, default=3e-5)
    parser.add_argument("--cross-gradient-relative-l2", type=float, default=1.5e-1)
    parser.add_argument("--cross-update-relative-l2", type=float, default=3.5e-1)
    parser.add_argument("--cross-update-max-abs", type=float, default=1e-6)
    parser.add_argument("--cross-ema-relative-l2", type=float, default=5e-6)
    parser.add_argument("--cross-ema-max-abs", type=float, default=2e-6)
    return parser.parse_args()


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_metrics(path: Path, *, expected_steps: int) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != expected_steps:
        raise ValueError(f"Expected {expected_steps} metric records in {path}, got {len(records)}")
    actual_steps = [int(record["update_step"]) for record in records]
    expected = list(range(1, expected_steps + 1))
    if actual_steps != expected:
        raise ValueError(f"Non-contiguous lockstep metrics in {path}: {actual_steps[:5]}...{actual_steps[-5:]}")
    return records


def _scalar_series(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    *,
    key: str,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    expected_values = np.asarray([float(record[key]) for record in expected], dtype=np.float64)
    actual_values = np.asarray([float(record[key]) for record in actual], dtype=np.float64)
    differences = np.abs(actual_values - expected_values)
    tolerances = atol + rtol * np.abs(expected_values)
    passing = differences <= tolerances
    worst = int(np.argmax(differences))
    failed = np.flatnonzero(~passing)
    return {
        "passed": bool(np.all(passing)),
        "rtol": rtol,
        "atol": atol,
        "max_abs": float(differences[worst]),
        "max_abs_step": worst + 1,
        "mean_abs": float(np.mean(differences)),
        "rmse": float(np.sqrt(np.mean(np.square(actual_values - expected_values)))),
        "first_failed_step": int(failed[0] + 1) if failed.size else None,
        "official_at_max": float(expected_values[worst]),
        "enactive_at_max": float(actual_values[worst]),
        "final_official": float(expected_values[-1]),
        "final_enactive": float(actual_values[-1]),
        "final_abs": float(differences[-1]),
    }


def _relative_series_statistics(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    *,
    key: str,
) -> dict[str, Any]:
    expected_values = np.asarray([float(record[key]) for record in expected], dtype=np.float64)
    actual_values = np.asarray([float(record[key]) for record in actual], dtype=np.float64)
    denominator = np.maximum(np.abs(expected_values), np.finfo(np.float64).tiny)
    relative = np.abs(actual_values - expected_values) / denominator
    worst = int(np.argmax(relative))
    return {
        "mean": float(np.mean(relative)),
        "median": float(np.median(relative)),
        "p95": float(np.quantile(relative, 0.95)),
        "p99": float(np.quantile(relative, 0.99)),
        "max": float(relative[worst]),
        "max_step": worst + 1,
        "final": float(relative[-1]),
        "values": relative,
    }


def main() -> None:
    args = parse_args()
    official_dir = Path(args.official_dir).expanduser().resolve()
    enactive_dir = Path(args.enactive_dir).expanduser().resolve()
    official_complete = _read_json_object(official_dir / "complete.json")
    enactive_complete = _read_json_object(enactive_dir / "complete.json")
    if official_complete.get("contract") != "enactive.openpi.pi05.official-lockstep.v1":
        raise ValueError("Official lockstep completion contract is missing")
    if enactive_complete.get("contract") != "enactive.openpi.pi05.enactive-fsdp-lockstep.v1":
        raise ValueError("Enactive FSDP lockstep completion contract is missing")
    official_batch_size = int(official_complete.get("batch_size", -1))
    enactive_batch_size = int(enactive_complete.get("global_batch_size", -1))
    if official_batch_size != enactive_batch_size:
        raise ValueError(
            "Lockstep global batch mismatch: "
            f"official={official_batch_size}, enactive={enactive_batch_size}"
        )
    official_metrics = _read_metrics(official_dir / "metrics.jsonl", expected_steps=args.num_steps)
    enactive_metrics = _read_metrics(enactive_dir / "metrics.jsonl", expected_steps=args.num_steps)

    loss = _scalar_series(
        official_metrics,
        enactive_metrics,
        key="loss",
        rtol=args.loss_rtol,
        atol=args.loss_atol,
    )
    grad_norm = _scalar_series(
        official_metrics,
        enactive_metrics,
        key="grad_norm",
        rtol=args.grad_norm_rtol,
        atol=args.grad_norm_atol,
    )
    strict_passed = bool(loss["passed"] and grad_norm["passed"])
    loss_relative = _relative_series_statistics(official_metrics, enactive_metrics, key="loss")
    grad_relative = _relative_series_statistics(official_metrics, enactive_metrics, key="grad_norm")
    grad_outlier_fraction = float(
        np.mean(grad_relative["values"] > args.cross_grad_outlier_relative)
    )
    cross_series_checks = {
        "loss_max_relative": loss_relative["max"] <= args.cross_loss_max_relative,
        "loss_final_relative": loss_relative["final"] <= args.cross_loss_final_relative,
        "grad_median_relative": grad_relative["median"] <= args.cross_grad_median_relative,
        "grad_p95_relative": grad_relative["p95"] <= args.cross_grad_p95_relative,
        "grad_max_relative": grad_relative["max"] <= args.cross_grad_max_relative,
        "grad_final_relative": grad_relative["final"] <= args.cross_grad_final_relative,
        "grad_outlier_fraction": grad_outlier_fraction <= args.cross_grad_outlier_fraction,
    }
    cross_framework_passed = all(cross_series_checks.values())
    del loss_relative["values"], grad_relative["values"]
    cross_series = {
        "loss_relative": loss_relative,
        "grad_norm_relative": grad_relative,
        "grad_outlier_relative_threshold": args.cross_grad_outlier_relative,
        "grad_outlier_fraction": grad_outlier_fraction,
        "limits": {
            "loss_max_relative": args.cross_loss_max_relative,
            "loss_final_relative": args.cross_loss_final_relative,
            "grad_median_relative": args.cross_grad_median_relative,
            "grad_p95_relative": args.cross_grad_p95_relative,
            "grad_max_relative": args.cross_grad_max_relative,
            "grad_final_relative": args.cross_grad_final_relative,
            "grad_outlier_fraction": args.cross_grad_outlier_fraction,
        },
        "checks": cross_series_checks,
        "passed": cross_framework_passed,
    }

    milestone_reports: list[dict[str, Any]] = []
    for update_step in sorted(set(args.milestones)):
        with np.load(official_dir / f"step-{update_step:06d}.npz", allow_pickle=False) as expected, np.load(
            enactive_dir / f"step-{update_step:06d}.npz",
            allow_pickle=False,
        ) as actual:
            if str(expected["contract"].item()) != "enactive.openpi.pi05.official-lockstep-step.v1":
                raise ValueError(f"Invalid official milestone artifact at step {update_step}")
            if str(actual["contract"].item()) != "enactive.openpi.pi05.enactive-fsdp-lockstep-step.v1":
                raise ValueError(f"Invalid Enactive milestone artifact at step {update_step}")
            parameters: list[dict[str, Any]] = []
            strict_milestone_passed = True
            cross_milestone_passed = True
            for index in range(5):
                before = _comparison(
                    expected[f"param_before_{index}"],
                    actual[f"param_before_{index}"],
                    rtol=args.parameter_rtol,
                    atol=args.parameter_atol,
                )
                after = _comparison(
                    expected[f"param_after_{index}"],
                    actual[f"param_after_{index}"],
                    rtol=args.parameter_rtol,
                    atol=args.parameter_atol,
                )
                gradient = _comparison(
                    expected[f"grad_{index}"],
                    actual[f"grad_{index}"],
                    rtol=args.gradient_rtol,
                    atol=args.gradient_atol,
                )
                update = _comparison(
                    expected[f"optimizer_update_{index}"],
                    actual[f"optimizer_update_{index}"],
                    rtol=args.update_rtol,
                    atol=args.update_atol,
                )
                ema = _comparison(
                    expected[f"ema_{index}"],
                    actual[f"ema_{index}"],
                    rtol=args.ema_rtol,
                    atol=args.ema_atol,
                )
                strict_item_passed = all(
                    bool(value["passed"])
                    for value in (before, after, gradient, update, ema)
                )
                cross_checks = {
                    "param_before_relative_l2": (
                        float(before["relative_l2"]) <= args.cross_parameter_relative_l2
                    ),
                    "param_before_max_abs": float(before["max_abs"]) <= args.cross_parameter_max_abs,
                    "param_after_relative_l2": (
                        float(after["relative_l2"]) <= args.cross_parameter_relative_l2
                    ),
                    "param_after_max_abs": float(after["max_abs"]) <= args.cross_parameter_max_abs,
                    "gradient_relative_l2": (
                        float(gradient["relative_l2"]) <= args.cross_gradient_relative_l2
                    ),
                    "optimizer_update_relative_l2": (
                        float(update["relative_l2"]) <= args.cross_update_relative_l2
                    ),
                    "optimizer_update_max_abs": float(update["max_abs"]) <= args.cross_update_max_abs,
                    "ema_relative_l2": float(ema["relative_l2"]) <= args.cross_ema_relative_l2,
                    "ema_max_abs": float(ema["max_abs"]) <= args.cross_ema_max_abs,
                }
                cross_item_passed = all(cross_checks.values())
                parameters.append(
                    {
                        "index": index,
                        "param_before": before,
                        "param_after": after,
                        "gradient": gradient,
                        "optimizer_update": update,
                        "ema": ema,
                        "cross_framework": {
                            "checks": cross_checks,
                            "limits": {
                                "parameter_relative_l2": args.cross_parameter_relative_l2,
                                "parameter_max_abs": args.cross_parameter_max_abs,
                                "gradient_relative_l2": args.cross_gradient_relative_l2,
                                "optimizer_update_relative_l2": args.cross_update_relative_l2,
                                "optimizer_update_max_abs": args.cross_update_max_abs,
                                "ema_relative_l2": args.cross_ema_relative_l2,
                                "ema_max_abs": args.cross_ema_max_abs,
                            },
                        },
                        "strict_passed": strict_item_passed,
                        "cross_framework_passed": cross_item_passed,
                    }
                )
                strict_milestone_passed &= strict_item_passed
                cross_milestone_passed &= cross_item_passed
            milestone_reports.append(
                {
                    "update_step": update_step,
                    "parameters": parameters,
                    "strict_passed": strict_milestone_passed,
                    "cross_framework_passed": cross_milestone_passed,
                }
            )
            strict_passed &= strict_milestone_passed
            cross_framework_passed &= cross_milestone_passed

    report = {
        "contract": "enactive.openpi.pi05.fsdp-lockstep-parity.v2",
        "num_steps": args.num_steps,
        "milestones": sorted(set(args.milestones)),
        "global_batch_size": official_batch_size,
        "official_global_batch_contract": official_batch_size == 256,
        "official": official_complete,
        "enactive": enactive_complete,
        "series": {
            "loss": loss,
            "grad_norm": grad_norm,
        },
        "cross_framework_series": cross_series,
        "milestone_reports": milestone_reports,
        "strict_passed": bool(strict_passed),
        "cross_framework_passed": bool(cross_framework_passed),
        "passed": bool(cross_framework_passed),
    }
    report_path = Path(args.report_json).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not cross_framework_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
