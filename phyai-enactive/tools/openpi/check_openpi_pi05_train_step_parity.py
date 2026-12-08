#!/usr/bin/env python3
"""Compare authoritative OpenPI JAX and Enactive pi0.5 step artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-output", required=True)
    parser.add_argument("--enactive-output", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--loss-atol", type=float, default=2e-5)
    parser.add_argument("--loss-rtol", type=float, default=2e-3)
    parser.add_argument("--grad-norm-atol", type=float, default=2e-5)
    parser.add_argument("--grad-norm-rtol", type=float, default=2e-2)
    parser.add_argument("--grad-rtol", type=float, default=2e-3)
    parser.add_argument("--grad-atol", type=float, default=2e-5)
    parser.add_argument("--grad-relative-l2", type=float, default=7.5e-2)
    parser.add_argument("--update-rtol", type=float, default=2e-3)
    parser.add_argument("--update-atol", type=float, default=2e-9)
    parser.add_argument("--update-norm-rtol", type=float, default=5e-3)
    parser.add_argument("--update-max-abs", type=float, default=1.1e-8)
    parser.add_argument("--parameter-delta-atol", type=float, default=2e-8)
    parser.add_argument("--ema-rtol", type=float, default=2e-6)
    parser.add_argument("--ema-atol", type=float, default=2e-7)
    return parser.parse_args()


def _comparison(expected: np.ndarray, actual: np.ndarray, *, rtol: float, atol: float) -> dict[str, object]:
    if expected.shape != actual.shape:
        return {
            "passed": False,
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
        }
    expected_f64 = expected.astype(np.float64, copy=False)
    actual_f64 = actual.astype(np.float64, copy=False)
    difference = actual_f64 - expected_f64
    expected_norm = float(np.linalg.norm(expected_f64.reshape(-1)))
    actual_norm = float(np.linalg.norm(actual_f64.reshape(-1)))
    difference_norm = float(np.linalg.norm(difference.reshape(-1)))
    denominator = expected_norm if expected_norm > 0.0 else 1.0
    return {
        "passed": bool(np.allclose(expected_f64, actual_f64, rtol=rtol, atol=atol)),
        "max_abs": float(np.max(np.abs(difference), initial=0.0)),
        "mean_abs": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "relative_l2": difference_norm / denominator,
        "expected_l2": expected_norm,
        "actual_l2": actual_norm,
        "rtol": rtol,
        "atol": atol,
    }


def main() -> None:
    args = parse_args()
    report: dict[str, object] = {"contract": "enactive.openpi.pi05.training-parity.v3"}
    strict_passed = True
    cross_framework_passed = True
    with np.load(args.openpi_output, allow_pickle=False) as expected, np.load(
        args.enactive_output,
        allow_pickle=False,
    ) as actual:
        expected_contract = str(expected["contract"].item())
        actual_contract = str(actual["contract"].item())
        if expected_contract != "enactive.openpi.pi05.official-jax-output.v2":
            raise ValueError(f"Expected an authoritative official JAX v2 artifact, got {expected_contract}")
        if actual_contract != "enactive.openpi.pi05.enactive-ddp-output.v2":
            raise ValueError(f"Expected an Enactive DDP v2 artifact, got {actual_contract}")

        loss_abs = abs(float(expected["loss"]) - float(actual["loss"]))
        grad_norm_abs = abs(float(expected["grad_norm"]) - float(actual["grad_norm"]))
        strict_scalar_pass = loss_abs <= args.loss_atol and grad_norm_abs <= args.grad_norm_atol
        loss_tolerance = args.loss_atol + args.loss_rtol * abs(float(expected["loss"]))
        grad_norm_tolerance = args.grad_norm_atol + args.grad_norm_rtol * abs(float(expected["grad_norm"]))
        cross_framework_scalar_pass = loss_abs <= loss_tolerance and grad_norm_abs <= grad_norm_tolerance
        report["scalars"] = {
            "openpi_loss": float(expected["loss"]),
            "enactive_loss": float(actual["loss"]),
            "loss_abs": loss_abs,
            "loss_atol": args.loss_atol,
            "loss_rtol": args.loss_rtol,
            "loss_cross_framework_tolerance": loss_tolerance,
            "openpi_grad_norm": float(expected["grad_norm"]),
            "enactive_grad_norm": float(actual["grad_norm"]),
            "grad_norm_abs": grad_norm_abs,
            "grad_norm_atol": args.grad_norm_atol,
            "grad_norm_rtol": args.grad_norm_rtol,
            "grad_norm_cross_framework_tolerance": grad_norm_tolerance,
            "strict_passed": strict_scalar_pass,
            "cross_framework_passed": cross_framework_scalar_pass,
        }
        strict_passed &= strict_scalar_pass
        cross_framework_passed &= cross_framework_scalar_pass

        parameter_reports = []
        for index in range(5):
            before = _comparison(
                expected[f"param_before_{index}"],
                actual[f"param_before_{index}"],
                rtol=0.0,
                atol=0.0,
            )
            gradient = _comparison(
                expected[f"grad_{index}"],
                actual[f"grad_{index}"],
                rtol=args.grad_rtol,
                atol=args.grad_atol,
            )
            optimizer_update = _comparison(
                expected[f"optax_update_{index}"],
                actual[f"adamw_update_{index}"],
                rtol=args.update_rtol,
                atol=args.update_atol,
            )
            parameter_delta = _comparison(
                expected[f"param_delta_{index}"],
                actual[f"param_delta_{index}"],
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
                for value in (before, gradient, optimizer_update, parameter_delta, ema)
            )
            update_expected_l2 = float(optimizer_update["expected_l2"])
            update_norm_relative = (
                abs(float(optimizer_update["actual_l2"]) - update_expected_l2) / update_expected_l2
                if update_expected_l2 > 0.0
                else float(optimizer_update["actual_l2"])
            )
            cross_framework_checks = {
                "param_before_exact": bool(before["passed"]),
                "gradient_relative_l2": float(gradient["relative_l2"]) <= args.grad_relative_l2,
                "optimizer_update_norm": update_norm_relative <= args.update_norm_rtol,
                "optimizer_update_max_abs": float(optimizer_update["max_abs"]) <= args.update_max_abs,
                "parameter_delta_max_abs": float(parameter_delta["max_abs"]) <= args.parameter_delta_atol,
                "ema": bool(ema["passed"]),
            }
            cross_framework_item_passed = all(cross_framework_checks.values())
            parameter_reports.append(
                {
                    "index": index,
                    "param_before": before,
                    "gradient": gradient,
                    "optimizer_update": optimizer_update,
                    "parameter_delta": parameter_delta,
                    "ema": ema,
                    "cross_framework": {
                        "gradient_relative_l2_limit": args.grad_relative_l2,
                        "optimizer_update_norm_relative": update_norm_relative,
                        "optimizer_update_norm_rtol": args.update_norm_rtol,
                        "optimizer_update_max_abs_limit": args.update_max_abs,
                        "parameter_delta_max_abs_limit": args.parameter_delta_atol,
                        "checks": cross_framework_checks,
                    },
                    "strict_passed": strict_item_passed,
                    "cross_framework_passed": cross_framework_item_passed,
                }
            )
            strict_passed &= strict_item_passed
            cross_framework_passed &= cross_framework_item_passed
        report["parameters"] = parameter_reports

        diagnostic_reports = {}
        diagnostic_keys = sorted(
            set(key for key in expected.files if key.startswith("diagnostic_"))
            & set(key for key in actual.files if key.startswith("diagnostic_"))
        )
        for key in diagnostic_keys:
            expected_value = np.asarray(expected[key])
            actual_value = np.asarray(actual[key])
            compared_prefix = None
            if (
                expected_value.shape != actual_value.shape
                and expected_value.ndim > 0
                and actual_value.ndim == expected_value.ndim
                and expected_value.shape[1:] == actual_value.shape[1:]
            ):
                compared_prefix = min(int(expected_value.shape[0]), int(actual_value.shape[0]))
                expected_value = expected_value[:compared_prefix]
                actual_value = actual_value[:compared_prefix]
            comparison = _comparison(
                expected_value,
                actual_value,
                rtol=2e-2,
                atol=2e-3,
            )
            if compared_prefix is not None:
                comparison["compared_official_prefix"] = compared_prefix
            diagnostic_reports[key.removeprefix("diagnostic_")] = comparison
        report["diagnostics"] = diagnostic_reports

    report["strict_passed"] = bool(strict_passed)
    report["cross_framework_passed"] = bool(cross_framework_passed)
    report["passed"] = bool(cross_framework_passed)
    report_path = Path(args.report_json).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not cross_framework_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
