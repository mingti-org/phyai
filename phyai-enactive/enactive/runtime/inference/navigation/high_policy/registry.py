"""Registry for built-in high-level navigation policy providers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from enactive.runtime.inference.navigation.high_policy.contract import HighPolicy

if TYPE_CHECKING:
    from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig


ProviderBuilder = Callable[["HighPolicyConfig"], HighPolicy]


def _build_mrr(config: HighPolicyConfig) -> HighPolicy:
    from enactive.runtime.inference.navigation.high_policy.mrr import MRRHighPolicy

    return MRRHighPolicy(config.mrr, codex_client_config=config.codex_client)


def _build_codex_agent(config: HighPolicyConfig) -> HighPolicy:
    from enactive.runtime.inference.navigation.high_policy.codex_agent import CodexAgentHighPolicy

    return CodexAgentHighPolicy(config.codex_agent, client_config=config.codex_client)


_PROVIDERS: dict[str, ProviderBuilder] = {
    "mrr": _build_mrr,
    "codex_agent": _build_codex_agent,
}


def resolve_high_policy_mode(value: str) -> str | None:
    requested = str(value).strip().lower()
    if requested == "off":
        return None
    if requested not in _PROVIDERS:
        raise ValueError(f"Unknown high-policy provider: {requested!r}")
    return requested


def high_policy_supports_segment_scheduler(value: str) -> bool:
    return resolve_high_policy_mode(value) == "codex_agent"


def build_high_policy(config: HighPolicyConfig) -> HighPolicy | None:
    requested = str(config.mode).strip().lower()
    resolved = resolve_high_policy_mode(requested)
    if resolved is None:
        return None
    try:
        builder = _PROVIDERS[resolved]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported high policy mode {requested!r}; available modes: off, {', '.join(sorted(_PROVIDERS))}"
        ) from exc
    return builder(config)


def registered_high_policy_modes() -> tuple[str, ...]:
    return tuple(sorted(_PROVIDERS))


__all__ = [
    "build_high_policy",
    "high_policy_supports_segment_scheduler",
    "registered_high_policy_modes",
    "resolve_high_policy_mode",
]
