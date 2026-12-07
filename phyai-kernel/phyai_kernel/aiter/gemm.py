"""aiter bf16 GEMM with tuned shapes shipped beside this module.

The tables target MI300X (gfx942, 304 CUs) with aiter ``285579b621``
and BW1000 (gfx936, 80 CUs) with Hygon aiter 0.1.9 on DTK 26.04.
Unmatched shapes use the library's default dispatch.
"""

from __future__ import annotations

import csv
import os
import threading
from importlib import metadata, resources

import torch

_ENV = "AITER_CONFIG_GEMM_BF16"
_lock = threading.Lock()
_configured = False


def _add_hygon_tuned_shapes(tgemm) -> None:
    # Solution indices depend on the device and the BLAS libraries in DTK.
    if torch.version.hip != "6.3.26093" or (
        getattr(tgemm, "arch", None),
        getattr(tgemm, "cu_count", None),
    ) != ("gfx936", 80):
        return
    try:
        if metadata.version("aiter") != "0.1.9":
            return
    except metadata.PackageNotFoundError:
        return

    from aiter import (
        getHipblasltKernelName,
        hipb_create_extension,
        rocb_create_extension,
    )

    table = resources.files(__package__) / "hygon_bf16_tuned_gemm.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    # Initialize Hygon's TunedGemm as its mm entry point does on first use.
    # Its query cache may already contain misses if another caller used aiter.
    if not tgemm.extensions_created:
        rocb_create_extension()
        hipb_create_extension()
        tgemm.load_best_sols()
        tgemm.create_ds()
        tgemm.extensions_created = True

    solutions = {}
    for row in rows:
        index = int(row["solidx"])
        if row["kernelName"] and getHipblasltKernelName(index) != row["kernelName"]:
            continue
        key = (
            int(row["M"]),
            int(row["N"]),
            int(row["K"]),
            row["bias"] == "True",
            row["dtype"],
            row["outdtype"],
            row["scaleAB"] == "True",
        )
        solutions[key] = (tgemm.solMap.index(row["libtype"]), index)

    tgemm.solids = solutions | tgemm.solids
    tgemm.query_sol.cache_clear()


def ensure_tuned_config() -> None:
    """Add the shipped BF16 GEMM solutions to aiter's dispatch once per process."""

    global _configured
    with _lock:
        if _configured:
            return
        import aiter.jit.core as aiter_core
        from aiter import tuned_gemm

        configs = getattr(aiter_core, "AITER_CONFIGS", None)
        if configs is None:
            _add_hygon_tuned_shapes(tuned_gemm.tgemm)
            _configured = True
            return

        # AMD aiter merges the CSVs in the environment and caches the result.
        # Preserve the user's paths and restore them if cache invalidation fails.
        tuned = str(resources.files(__package__) / "aiter_bf16_tuned_gemm.csv")
        previous = os.environ.get(_ENV)
        configured = aiter_core.AITER_CONFIG_GEMM_BF16 if previous is None else previous
        if tuned not in configured.split(os.pathsep):
            try:
                os.environ[_ENV] = os.pathsep.join((configured, tuned))
                type(configs).get_config_file.cache_clear()
                tuned_gemm.get_GEMM_A16W16_config_.cache_clear()
                tuned_gemm.get_GEMM_A16W16_config.cache_clear()
            except BaseException:
                if previous is None:
                    os.environ.pop(_ENV, None)
                else:
                    os.environ[_ENV] = previous
                raise
        _configured = True


def mm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Return ``x @ weight.T + bias`` for bf16 ``x`` and ``weight (N, K)``."""

    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]))
    from aiter import tuned_gemm

    return tuned_gemm.tgemm.mm(x, weight, bias)


__all__ = ["ensure_tuned_config", "mm"]
