#!/usr/bin/env python3
"""Measure fixed MoT attention kernels on a self-hosted GPU.

The benchmark deliberately uses model-independent tensors.  It protects the
performance-sensitive attention dispatch used by Pi0.5 without downloading a
checkpoint or coupling CI to a particular dataset.  A runner-local approved
report can be supplied with ``--baseline`` to turn the measurement into a
blocking regression check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import torch

from enactive.modeling.models.common.mot_attention import mot_attention_bhsd
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


SCHEMA = "enactive.branch-core-performance.v1"
ATTENTION_OPERATORS = {
    "qk_softmax_fp32_torch_eager": ATTENTION_QK_SOFTMAX_FP32_EAGER,
    "sdpa": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    "flash_attention_2": ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
}
DEFAULT_OPERATORS = tuple(ATTENTION_OPERATORS)
BENCHMARK_SHAPE = {
    "query": (2, 8, 128, 256),
    "key_value": (2, 1, 128, 256),
    "num_key_value_groups": 8,
    "timed_repeats": 32,
}


def _parse_implementations(value: str) -> tuple[str, ...]:
    values = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    allowed = set(DEFAULT_OPERATORS)
    if not values or any(item not in allowed for item in values) or len(set(values)) != len(values):
        raise ValueError(
            "implementations must be a non-empty comma-separated subset of "
            f"{', '.join(DEFAULT_OPERATORS)}"
        )
    return values


def _device_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"type": device.type, "name": "cpu"}
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(index)
    return {
        "type": "cuda",
        "index": index,
        "name": str(props.name),
        "capability": list(torch.cuda.get_device_capability(index)),
        "total_memory_gb": round(float(props.total_memory) / (1024**3), 3),
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_inputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    generator = torch.Generator(device="cpu").manual_seed(20260903)
    query = torch.randn(BENCHMARK_SHAPE["query"], generator=generator, dtype=dtype).to(device)
    key = torch.randn(BENCHMARK_SHAPE["key_value"], generator=generator, dtype=dtype).to(device)
    value = torch.randn(BENCHMARK_SHAPE["key_value"], generator=generator, dtype=dtype).to(device)
    return query, key, value


def _attention_call(
    implementation: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    return mot_attention_bhsd(
        query,
        key,
        value,
        None,
        num_key_value_groups=BENCHMARK_SHAPE["num_key_value_groups"],
        mot_attention=ATTENTION_OPERATORS[implementation],
    )


def _measure_one(
    implementation: str,
    *,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    query, key, value = _build_inputs(device)
    with torch.inference_mode():
        for _ in range(warmup * BENCHMARK_SHAPE["timed_repeats"]):
            output = _attention_call(implementation, query, key, value)
        _synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        samples_ms: list[float] = []
        for _ in range(iterations):
            if device.type == "cuda":
                started_event = torch.cuda.Event(enable_timing=True)
                finished_event = torch.cuda.Event(enable_timing=True)
                started_event.record()
                for _ in range(BENCHMARK_SHAPE["timed_repeats"]):
                    output = _attention_call(implementation, query, key, value)
                finished_event.record()
                finished_event.synchronize()
                samples_ms.append(
                    float(started_event.elapsed_time(finished_event))
                    / BENCHMARK_SHAPE["timed_repeats"]
                )
            else:
                started = time.perf_counter()
                for _ in range(BENCHMARK_SHAPE["timed_repeats"]):
                    output = _attention_call(implementation, query, key, value)
                samples_ms.append(
                    (time.perf_counter() - started)
                    * 1000.0
                    / BENCHMARK_SHAPE["timed_repeats"]
                )
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"{implementation} produced non-finite attention output")
    result: dict[str, Any] = {
        "status": "ok",
        "median_ms": statistics.median(samples_ms),
        "p90_ms": sorted(samples_ms)[max(0, int(len(samples_ms) * 0.9) - 1)],
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "iterations": iterations,
        "warmup": warmup,
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype).removeprefix("torch."),
    }
    if device.type == "cuda":
        result["peak_memory_gb"] = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    return result


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _shape_signature(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _shape_signature(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_shape_signature(item) for item in value)
    return value


def compare_reports(
    report: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_regression: float,
) -> list[str]:
    if baseline.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported performance baseline schema: {baseline.get('schema')!r}")
    current_device = report.get("device", {}).get("name")
    baseline_device = baseline.get("device", {}).get("name")
    if current_device != baseline_device:
        raise ValueError(
            "Performance baseline was recorded on a different device: "
            f"current={current_device!r}, baseline={baseline_device!r}"
        )
    if report.get("benchmark_shape") is None or baseline.get("benchmark_shape") is None:
        raise ValueError("Performance reports must include benchmark_shape")
    if _shape_signature(report.get("benchmark_shape")) != _shape_signature(
        baseline.get("benchmark_shape")
    ):
        raise ValueError(
            "Performance baseline uses a different benchmark shape: "
            f"current={report.get('benchmark_shape')!r}, "
            f"baseline={baseline.get('benchmark_shape')!r}"
        )
    failures: list[str] = []
    current_benchmarks = report.get("benchmarks", {})
    baseline_benchmarks = baseline.get("benchmarks", {})
    for name, current in current_benchmarks.items():
        if not isinstance(current, dict) or current.get("status") != "ok":
            continue
        reference = baseline_benchmarks.get(name)
        if not isinstance(reference, dict) or reference.get("status") != "ok":
            failures.append(f"{name}: current result has no successful baseline")
            continue
        current_ms = float(current["median_ms"])
        baseline_ms = float(reference["median_ms"])
        if not math.isfinite(current_ms) or current_ms <= 0.0:
            raise ValueError(f"{name}: current median_ms must be finite and positive")
        if not math.isfinite(baseline_ms) or baseline_ms <= 0.0:
            raise ValueError(f"{name}: baseline median_ms must be finite and positive")
        limit_ms = baseline_ms * (1.0 + max_regression)
        if current_ms > limit_ms:
            failures.append(
                f"{name}: median {current_ms:.3f} ms exceeds baseline "
                f"{baseline_ms:.3f} ms by more than {max_regression:.1%}"
            )
        if current.get("output_shape") != reference.get("output_shape"):
            failures.append(
                f"{name}: output shape changed from {reference.get('output_shape')!r} "
                f"to {current.get('output_shape')!r}"
            )
        current_memory = current.get("peak_memory_gb")
        baseline_memory = reference.get("peak_memory_gb")
        if (current_memory is None) != (baseline_memory is None):
            failures.append(f"{name}: peak memory is missing from one performance report")
        elif current_memory is not None and baseline_memory is not None:
            if not math.isfinite(float(current_memory)) or float(current_memory) < 0.0:
                raise ValueError(f"{name}: current peak_memory_gb must be finite and non-negative")
            if not math.isfinite(float(baseline_memory)) or float(baseline_memory) < 0.0:
                raise ValueError(f"{name}: baseline peak_memory_gb must be finite and non-negative")
            memory_limit = float(baseline_memory) * (1.0 + max_regression)
            if float(current_memory) > memory_limit:
                failures.append(
                    f"{name}: peak memory {float(current_memory):.3f} GB exceeds baseline "
                    f"{float(baseline_memory):.3f} GB by more than {max_regression:.1%}"
                )
    for name, reference in baseline_benchmarks.items():
        if not isinstance(reference, dict) or reference.get("status") != "ok":
            continue
        current = current_benchmarks.get(name)
        if not isinstance(current, dict) or current.get("status") != "ok":
            failures.append(f"{name}: baseline backend is missing from the current run")
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--implementations", default=",".join(DEFAULT_OPERATORS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-regression", type=float, default=0.20)
    parser.add_argument("--require-flash-attention-2", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("warmup must be non-negative and iterations must be positive")
    if not 0.0 <= args.max_regression:
        raise ValueError("max-regression must be non-negative")
    implementations = _parse_implementations(args.implementations)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA performance measurement requires an available CUDA device")

    benchmarks: dict[str, dict[str, Any]] = {}
    for implementation in implementations:
        if implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
            if args.require_flash_attention_2:
                raise RuntimeError("flash_attention_2 was requested but the flash-attn package is not installed")
            benchmarks[implementation] = {
                "status": "skipped",
                "reason": "flash-attn package is not installed",
            }
            continue
        benchmarks[implementation] = _measure_one(
            implementation,
            device=device,
            warmup=args.warmup,
            iterations=args.iterations,
        )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "device": _device_info(device),
        "torch_version": torch.__version__,
        "benchmark_shape": BENCHMARK_SHAPE,
        "benchmarks": benchmarks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))

    if args.baseline is None:
        print("No baseline supplied; recorded measurements without a regression decision.")
        return 0
    failures = compare_reports(
        report,
        _load_json(args.baseline),
        max_regression=args.max_regression,
    )
    if failures:
        raise RuntimeError("Performance regression detected:\n" + "\n".join(failures))
    print(f"Performance baseline passed with max regression {args.max_regression:.1%}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
