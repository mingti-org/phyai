"""aiter bf16 GEMM adapter: tuned-config initialization and numerics."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("aiter")
if torch.version.hip is None or not torch.cuda.is_available():
    pytest.skip("aiter GEMM needs a ROCm GPU", allow_module_level=True)

from aiter import tuned_gemm  # noqa: E402

from phyai_kernel.aiter import gemm  # noqa: E402

ENV = "AITER_CONFIG_GEMM_BF16"
SHAPE = (50, 1024, 2048, False, str(torch.bfloat16), str(torch.bfloat16))


class _CountingCacheClear:
    def __init__(self, wrapped, fail_first: bool = False):
        self._wrapped = wrapped
        self.calls = 0
        self._fail = fail_first

    def __call__(self, *args, **kwargs):
        return self._wrapped(*args, **kwargs)

    def cache_clear(self):
        self.calls += 1
        if self._fail:
            self._fail = False
            raise RuntimeError("injected")
        self._wrapped.cache_clear()


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(gemm, "_configured", False)
    monkeypatch.delenv(ENV, raising=False)
    return gemm


def _tuned_paths():
    return [
        p
        for p in os.environ.get(ENV, "").split(os.pathsep)
        if p.endswith("aiter_bf16_tuned_gemm.csv")
    ]


def test_tuned_shapes_apply_after_aiter_config_was_read(fresh):
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx

    if (get_gfx(), get_cu_num()) != ("gfx942", 304):
        pytest.skip("the shipped tuned shapes are for MI300X")
    tuned_gemm.get_GEMM_A16W16_config(*SHAPE)
    fresh.ensure_tuned_config()
    assert tuned_gemm.get_GEMM_A16W16_config(*SHAPE)["libtype"] != "torch"


def test_keeps_existing_config_and_runs_once(fresh, monkeypatch, tmp_path):
    from aiter.jit import core

    if not hasattr(core, "AITER_CONFIGS"):
        pytest.skip("aiter does not expose the CSV configuration API")
    user = str(tmp_path / "user.csv")
    monkeypatch.setenv(ENV, user)
    counter = _CountingCacheClear(tuned_gemm.get_GEMM_A16W16_config)
    monkeypatch.setattr(tuned_gemm, "get_GEMM_A16W16_config", counter)
    fresh.ensure_tuned_config()
    fresh.ensure_tuned_config()
    assert os.environ[ENV].split(os.pathsep)[0] == user
    assert len(_tuned_paths()) == 1
    assert counter.calls == 1


def test_failed_initialization_restores_and_retries(fresh, monkeypatch):
    from aiter.jit import core

    if not hasattr(core, "AITER_CONFIGS"):
        pytest.skip("aiter does not expose the CSV configuration API")
    counter = _CountingCacheClear(tuned_gemm.get_GEMM_A16W16_config, fail_first=True)
    monkeypatch.setattr(tuned_gemm, "get_GEMM_A16W16_config", counter)
    with pytest.raises(RuntimeError, match="injected"):
        fresh.ensure_tuned_config()
    assert ENV not in os.environ
    fresh.ensure_tuned_config()
    assert len(_tuned_paths()) == 1
    assert counter.calls == 2


def test_uses_library_defaults_without_csv_api(fresh, monkeypatch):
    from aiter.jit import core

    monkeypatch.delattr(core, "AITER_CONFIGS", raising=False)
    monkeypatch.setattr(torch.version, "hip", "0")
    fresh.ensure_tuned_config()
    assert ENV not in os.environ


def test_hygon_tuning_applies_after_cached_miss(fresh, monkeypatch):
    from importlib.metadata import version

    from aiter.jit import core

    tgemm = tuned_gemm.tgemm
    if (
        hasattr(core, "AITER_CONFIGS")
        or torch.version.hip != "6.3.26093"
        or (getattr(tgemm, "arch", None), getattr(tgemm, "cu_count", None))
        != ("gfx936", 80)
        or version("aiter") != "0.1.9"
    ):
        pytest.skip("the shipped Hygon table targets BW1000 on DTK 26.04")

    dtype = torch.bfloat16
    x = torch.randn(50, 32, device="cuda", dtype=dtype)
    weight = torch.randn(1024, 32, device="cuda", dtype=dtype) * 0.05
    bias = torch.randn(1024, device="cuda", dtype=dtype)
    tgemm.mm(x, weight, bias)

    key = (50, 1024, 32, True, str(dtype), str(dtype), False)
    existing_key = (50, 8192, 1024, False, str(dtype), str(dtype), False)
    solutions = tgemm.solids | {existing_key: (0, 0)}
    solutions.pop(key, None)
    monkeypatch.setattr(tgemm, "solids", solutions)
    tgemm.query_sol.cache_clear()
    try:
        assert tgemm.query_sol(50, 1024, 32, True, dtype, dtype) == (0, 0)
        fresh.ensure_tuned_config()
        assert tgemm.query_sol(50, 1024, 32, True, dtype, dtype) == (1, 4021)
        assert tgemm.solids[existing_key] == (0, 0)
        torch.testing.assert_close(
            fresh.mm(x, weight, bias), F.linear(x, weight, bias), atol=2e-2, rtol=2e-2
        )
    finally:
        tgemm.query_sol.cache_clear()


@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [(50, 1024, 2048, False), (768, 1152, 1152, True), (0, 1024, 2048, False)],
)
def test_mm_matches_torch(M, N, K, with_bias):
    torch.manual_seed(0)
    weight = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) if with_bias else None
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    gemm.ensure_tuned_config()
    actual = gemm.mm(x, weight, bias)
    expected = F.linear(x, weight, bias)
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
