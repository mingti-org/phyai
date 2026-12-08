"""Process-level arithmetic for the paired ManiSkill CI, independent of model dtype."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
from typing import Any


_DETERMINISTIC_WORKSPACES = {":4096:8", ":16:8"}


def compute_contract(
    float32_matmul_precision: str = "high",
    *,
    mha_fastpath: str = "preserve",
    deterministic_algorithms: bool | None = None,
) -> dict[str, Any]:
    """Match original Pi0 initialization, or select an explicit highest control."""
    if float32_matmul_precision not in {"high", "highest"}:
        raise ValueError("Matched float32_matmul_precision must be high or highest")
    if mha_fastpath not in {"preserve", "enabled", "disabled"}:
        raise ValueError("mha_fastpath must be preserve, enabled or disabled")
    result = {"autocast": False, "float32_matmul_precision": float32_matmul_precision, "cudnn_allow_tf32": True}
    if mha_fastpath != "preserve":
        result["mha_fastpath_enabled"] = mha_fastpath == "enabled"
    if deterministic_algorithms is not None:
        if not isinstance(deterministic_algorithms, bool):
            raise ValueError("deterministic_algorithms must be a boolean or None (preserve)")
        result["deterministic_algorithms"] = deterministic_algorithms
    return result


def _deterministic_workspace(contract: Mapping[str, Any]) -> str | None:
    binding = _workspace_binding(contract)
    if "deterministic_algorithms" not in contract:
        return None
    if not isinstance(contract["deterministic_algorithms"], bool):
        raise ValueError("deterministic_algorithms must be a boolean when explicitly selected")
    if not contract["deterministic_algorithms"]:
        return None
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace not in _DETERMINISTIC_WORKSPACES:
        raise RuntimeError(
            "Deterministic CI requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before CUDA initialization"
        )
    if binding is not None and workspace != binding:
        raise RuntimeError(
            f"Deterministic CI cublas_workspace_config differs from preflight: expected {binding}, actual {workspace}"
        )
    return workspace


def _workspace_binding(contract: Mapping[str, Any]) -> str | None:
    if "cublas_workspace_config" not in contract:
        return None
    binding = contract["cublas_workspace_config"]
    if not isinstance(binding, str) or binding not in _DETERMINISTIC_WORKSPACES:
        raise ValueError("cublas_workspace_config binding must be :4096:8 or :16:8")
    if contract.get("deterministic_algorithms") is not True:
        raise ValueError("cublas_workspace_config binding requires deterministic_algorithms=True")
    return binding


def prepare_compute_environment(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Entry-point preflight before Ray/CUDA; actors inherit env, not Python state."""
    import torch

    workspace = _deterministic_workspace(contract)
    if workspace is None:
        return {"required": False, "passed": True}
    if torch.cuda.is_initialized():
        raise RuntimeError("Deterministic CI environment must be admitted before CUDA initialization")
    return {"required": True, "passed": True, "cuda_initialized": False, "CUBLAS_WORKSPACE_CONFIG": workspace}


def compute_state() -> dict[str, Any]:
    """Observe arithmetic flags without initializing CUDA or changing tensors."""
    import torch

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "autocast": torch.is_autocast_enabled(),
        "mha_fastpath_enabled": torch.backends.mha.get_fastpath_enabled(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cuda_initialized": torch.cuda.is_initialized(),
        "environment": {
            name: os.environ.get(name)
            for name in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")
        },
    }


def verify_compute(contract: Mapping[str, Any], *, path: Path | None = None) -> dict[str, Any]:
    """Reject runtime drift; a forward check must never silently repair it."""
    actual = compute_state()
    workspace_binding = _workspace_binding(contract)
    expected = {name: contract[name] for name in ("autocast", "float32_matmul_precision", "cudnn_allow_tf32")}
    expected["matmul_allow_tf32"] = contract["float32_matmul_precision"] == "high"
    if "mha_fastpath_enabled" in contract:
        if not isinstance(contract["mha_fastpath_enabled"], bool):
            raise ValueError("mha_fastpath_enabled must be a boolean when explicitly selected")
        expected["mha_fastpath_enabled"] = contract["mha_fastpath_enabled"]
    if "deterministic_algorithms" in contract:
        enabled = contract["deterministic_algorithms"]
        if not isinstance(enabled, bool):
            raise ValueError("deterministic_algorithms must be a boolean when explicitly selected")
        expected.update(deterministic_algorithms=enabled, deterministic_warn_only=False)
        if enabled:
            workspace = actual["cublas_workspace_config"]
            expected["cublas_workspace_config"] = workspace_binding or (
                workspace if workspace in _DETERMINISTIC_WORKSPACES else ":4096:8 or :16:8"
            )
    mismatches = {
        name: {"expected": value, "actual": actual[name]} for name, value in expected.items() if actual[name] != value
    }
    report = {"requested": dict(contract), "actual": actual, "passed": not mismatches, "mismatches": mismatches}
    if path is not None:
        path.write_text(json.dumps(report, indent=2) + "\n")
    if mismatches:
        raise RuntimeError(f"Matched compute contract changed before execution: {mismatches}")
    return report


def configure_compute(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the CI recipe after model/worker initialization, without dtype casts."""
    import torch

    expected = compute_contract(contract["float32_matmul_precision"])
    if any(contract[name] != value for name, value in expected.items()):
        raise ValueError("Matched compute requires disabled autocast and enabled cuDNN TF32")
    if "mha_fastpath_enabled" in contract and not isinstance(contract["mha_fastpath_enabled"], bool):
        raise ValueError("mha_fastpath_enabled must be a boolean when explicitly selected")
    _deterministic_workspace(contract)
    before = compute_state()
    torch.set_float32_matmul_precision(expected["float32_matmul_precision"])
    torch.backends.cudnn.allow_tf32 = expected["cudnn_allow_tf32"]
    if "mha_fastpath_enabled" in contract:
        torch.backends.mha.set_fastpath_enabled(contract["mha_fastpath_enabled"])
    if "deterministic_algorithms" in contract:
        torch.use_deterministic_algorithms(contract["deterministic_algorithms"], warn_only=False)
    return {"before_configuration": before, **verify_compute(contract)}


def observe_first_forward(model: Any, contract: Mapping[str, Any], *, path: Path) -> None:
    """Record/check the first real module call after distributed setup completes."""
    contract = dict(contract)

    def check(_module: Any, _args: tuple) -> None:
        verify_compute(contract, path=path)
        handle.remove()

    handle = model.register_forward_pre_hook(check)
