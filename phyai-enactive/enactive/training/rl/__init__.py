"""Lightweight package exports for RLinf-backed navigation training."""

from __future__ import annotations

from typing import Any

_CONFIG_EXPORTS = {
    "load_rl_config",
    "validate_rl_config",
}

_RUN_EXPORTS = {
    "RLRunPlan",
    "check_backend_workers",
    "cleanup_ray_run",
    "ensure_backend_ready",
    "launch_rl_run",
    "load_plan",
    "plan_payload",
    "print_json",
    "stop_backend_workers",
}


def __getattr__(name: str) -> Any:
    if name in _CONFIG_EXPORTS:
        from . import config

        return getattr(config, name)
    if name in _RUN_EXPORTS:
        from . import run

        return getattr(run, name)
    raise AttributeError(name)

__all__ = [
    "RLRunPlan",
    "check_backend_workers",
    "cleanup_ray_run",
    "ensure_backend_ready",
    "launch_rl_run",
    "load_rl_config",
    "load_plan",
    "plan_payload",
    "print_json",
    "stop_backend_workers",
    "validate_rl_config",
]
