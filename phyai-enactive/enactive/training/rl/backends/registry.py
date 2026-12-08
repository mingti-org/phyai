"""Registry for Enactive RL environment backends."""

from __future__ import annotations

from typing import Any

from .base import RLEnvBackend

_BACKENDS: dict[str, RLEnvBackend] = {}
_BUILTINS_LOADED = False


def register_rl_env_backend(
    backend: RLEnvBackend,
    *,
    force: bool = False,
) -> RLEnvBackend:
    name = _normalize_name(backend.name)
    if name in _BACKENDS and not force:
        raise ValueError(f"RL env backend already registered: {name}")
    _BACKENDS[name] = backend
    return backend


def get_rl_env_backend(name: str) -> RLEnvBackend:
    _ensure_builtin_backends()
    normalized = _normalize_name(name)
    try:
        return _BACKENDS[normalized]
    except KeyError as exc:
        available = ", ".join(available_rl_env_backends()) or "<none>"
        raise ValueError(f"unknown RL env backend {normalized!r}; available: {available}") from exc


def get_backend_from_config(config: dict[str, Any]) -> RLEnvBackend:
    _ensure_builtin_backends()
    env = config.get("env") or {}
    name = str(env.get("backend", "")).strip()
    if name:
        return get_rl_env_backend(name)
    for candidate in _BACKENDS:
        if isinstance(env.get(candidate), dict):
            return get_rl_env_backend(candidate)
    if len(_BACKENDS) == 1:
        return next(iter(_BACKENDS.values()))
    available = ", ".join(available_rl_env_backends()) or "<none>"
    raise ValueError(f"env.backend is required; available RL env backends: {available}")


def available_rl_env_backends() -> list[str]:
    _ensure_builtin_backends()
    return sorted(_BACKENDS)


def _ensure_builtin_backends() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from .agx_cobot import AgxCobotBackend
    from .arx import ArxBackend
    from .habitat import HabitatBackend
    from .mujoco import MuJoCoBackend
    from .maniskill import ManiSkillBackend
    from .ue import UEBackend

    register_rl_env_backend(AgxCobotBackend())
    register_rl_env_backend(ArxBackend())
    register_rl_env_backend(HabitatBackend())
    register_rl_env_backend(MuJoCoBackend())
    register_rl_env_backend(ManiSkillBackend())
    register_rl_env_backend(UEBackend())


def _normalize_name(name: str) -> str:
    normalized = str(name).strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("RL env backend name must be non-empty")
    return normalized
