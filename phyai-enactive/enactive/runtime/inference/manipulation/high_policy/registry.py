"""Registry for built-in manipulation high-policy providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .contract import ManipulationHighPolicy

if TYPE_CHECKING:
    from .config import ManipulationHighPolicyConfig


Builder = Callable[["ManipulationHighPolicyConfig"], ManipulationHighPolicy]


def _build_codex_harness(config: ManipulationHighPolicyConfig) -> ManipulationHighPolicy:
    from .codex_harness import CodexHarnessHighPolicy

    return CodexHarnessHighPolicy(config.codex_harness, client_config=config.client)


_BUILDERS: dict[str, Builder] = {"codex_harness": _build_codex_harness}


def build_manipulation_high_policy(config: ManipulationHighPolicyConfig) -> ManipulationHighPolicy | None:
    mode = str(config.mode).strip().lower()
    if mode == "off":
        return None
    try:
        builder = _BUILDERS[mode]
    except KeyError as exc:
        available = ", ".join(sorted(_BUILDERS))
        raise ValueError(f"Unknown manipulation high-policy mode {mode!r}; available: {available}") from exc
    return builder(config)


def registered_manipulation_high_policy_modes() -> tuple[str, ...]:
    return tuple(sorted(_BUILDERS))


__all__ = ["build_manipulation_high_policy", "registered_manipulation_high_policy_modes"]
