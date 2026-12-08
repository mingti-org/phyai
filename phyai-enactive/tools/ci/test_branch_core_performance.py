from __future__ import annotations

import pytest

from tools.ci.measure_branch_core_performance import (
    BENCHMARK_SHAPE,
    SCHEMA,
    compare_reports,
)

CANONICAL_ATTENTION_BENCHMARK = "qk_softmax_fp32_torch_eager"


def _report(device: str, median_ms: float) -> dict:
    return {
        "schema": SCHEMA,
        "device": {"name": device},
        "benchmark_shape": BENCHMARK_SHAPE,
        "benchmarks": {
            CANONICAL_ATTENTION_BENCHMARK: {
                "status": "ok",
                "median_ms": median_ms,
                "output_shape": [2, 128, 8, 256],
            },
        },
    }


def test_attention_benchmark_shape_is_fixed_for_comparable_runs() -> None:
    assert BENCHMARK_SHAPE == {
        "query": (2, 8, 128, 256),
        "key_value": (2, 1, 128, 256),
        "num_key_value_groups": 8,
        "timed_repeats": 32,
    }


def test_performance_baseline_allows_configured_noise_budget() -> None:
    baseline = _report("NVIDIA H800", 10.0)
    baseline["benchmark_shape"] = {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in baseline["benchmark_shape"].items()
    }
    assert compare_reports(
        _report("NVIDIA H800", 11.9),
        baseline,
        max_regression=0.20,
    ) == []


def test_performance_baseline_rejects_a_real_regression() -> None:
    failures = compare_reports(
        _report("NVIDIA H800", 12.1),
        _report("NVIDIA H800", 10.0),
        max_regression=0.20,
    )
    assert failures and CANONICAL_ATTENTION_BENCHMARK in failures[0]


def test_performance_baseline_requires_the_same_gpu_family() -> None:
    with pytest.raises(ValueError, match="different device"):
        compare_reports(
            _report("NVIDIA H100", 10.0),
            _report("NVIDIA H800", 10.0),
            max_regression=0.20,
        )


def test_performance_baseline_requires_the_same_shape() -> None:
    current = _report("NVIDIA H800", 10.0)
    baseline = _report("NVIDIA H800", 10.0)
    baseline["benchmark_shape"] = {"query": (1, 8, 128, 256)}
    with pytest.raises(ValueError, match="different benchmark shape"):
        compare_reports(current, baseline, max_regression=0.20)


def test_performance_baseline_rejects_a_backend_that_was_skipped() -> None:
    current = _report("NVIDIA H800", 10.0)
    current["benchmarks"]["flash_attention_2"] = {"status": "skipped"}
    baseline = _report("NVIDIA H800", 10.0)
    baseline["benchmarks"]["flash_attention_2"] = {"status": "ok", "median_ms": 1.0}
    failures = compare_reports(current, baseline, max_regression=0.20)
    assert any("flash_attention_2" in failure and "missing" in failure for failure in failures)


def test_performance_baseline_rejects_peak_memory_growth() -> None:
    current = _report("NVIDIA H800", 10.0)
    baseline = _report("NVIDIA H800", 10.0)
    current["benchmarks"][CANONICAL_ATTENTION_BENCHMARK]["peak_memory_gb"] = 13.0
    baseline["benchmarks"][CANONICAL_ATTENTION_BENCHMARK]["peak_memory_gb"] = 10.0
    failures = compare_reports(current, baseline, max_regression=0.20)
    assert any("peak memory" in failure for failure in failures)


def test_performance_baseline_rejects_output_shape_drift() -> None:
    current = _report("NVIDIA H800", 10.0)
    baseline = _report("NVIDIA H800", 10.0)
    current["benchmarks"][CANONICAL_ATTENTION_BENCHMARK]["output_shape"] = [1, 128, 8, 256]
    failures = compare_reports(current, baseline, max_regression=0.20)
    assert any("output shape" in failure for failure in failures)


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_performance_baseline_rejects_invalid_latency(value: float) -> None:
    current = _report("NVIDIA H800", value)
    with pytest.raises(ValueError, match="median_ms must be finite and positive"):
        compare_reports(current, _report("NVIDIA H800", 10.0), max_regression=0.20)
