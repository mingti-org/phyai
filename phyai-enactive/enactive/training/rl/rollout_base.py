"""RL-side action rollout adapters.

These adapters own stochastic rollout/replay behavior for online RL. Enactive
models stay regular supervised policy models and do not import this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import BatchFeature


@dataclass(frozen=True)
class ActionRollout:
    action_pred: torch.Tensor
    prev_logprobs: torch.Tensor
    chain_actions: torch.Tensor
    transition_times: torch.Tensor
    denoise_steps: torch.Tensor


class ActionRolloutAdapter(nn.Module):
    """Base contract for RL rollout sampling and replay."""

    @property
    def action_dim(self) -> int:
        raise NotImplementedError

    @property
    def action_horizon(self) -> int:
        raise NotImplementedError

    def sample(
        self,
        *,
        condition: BatchFeature,
        action_input: BatchFeature,
        num_inference_steps: int,
        joint_logprob: bool,
        cfg_scale: float | None = None,
        denoise_step: int | torch.Tensor | None = None,
    ) -> ActionRollout:
        raise NotImplementedError

    def replay(
        self,
        *,
        condition: BatchFeature,
        action_input: BatchFeature,
        chain_actions: torch.Tensor,
        transition_times: torch.Tensor,
        denoise_steps: torch.Tensor,
        joint_logprob: bool,
        cfg_scale: float | None = None,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError


RolloutAdapterFactory = Callable[[nn.Module, Mapping[str, Any]], ActionRolloutAdapter]

_ROLLOUT_ADAPTERS: dict[str, RolloutAdapterFactory] = {}
_BUILTINS_REGISTERED = False


def register_action_rollout_adapter(
    name: str,
    factory: RolloutAdapterFactory,
    *,
    force: bool = False,
) -> None:
    key = _normalize_name(name)
    if key in _ROLLOUT_ADAPTERS and not force:
        raise ValueError(f"action rollout adapter already registered: {key}")
    _ROLLOUT_ADAPTERS[key] = factory


def build_action_rollout_adapter(
    name: str,
    *,
    model: nn.Module,
    config: Mapping[str, Any],
) -> ActionRolloutAdapter:
    register_builtin_action_rollout_adapters()
    key = _normalize_name(name)
    try:
        factory = _ROLLOUT_ADAPTERS[key]
    except KeyError as exc:
        known = ", ".join(sorted(_ROLLOUT_ADAPTERS)) or "<none>"
        raise ValueError(f"unknown action rollout adapter {key!r}; registered: {known}") from exc
    return factory(model, config)


def register_builtin_action_rollout_adapters(*, force: bool = False) -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED and not force:
        return
    from enactive.training.rl.rollout_flow_matching import build_flow_matching_action_rollout

    register_action_rollout_adapter(
        "flow_matching",
        build_flow_matching_action_rollout,
        force=force,
    )
    _BUILTINS_REGISTERED = True


def _normalize_name(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if not key:
        raise ValueError("action rollout adapter name must be non-empty")
    return key


__all__ = [
    "ActionRollout",
    "ActionRolloutAdapter",
    "build_action_rollout_adapter",
    "register_action_rollout_adapter",
    "register_builtin_action_rollout_adapters",
]
