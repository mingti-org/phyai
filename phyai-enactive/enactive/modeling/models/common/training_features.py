from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class UnderstanderVisibility:
    """Shared visibility contract for understander tokens seen by generators.

    ``und_ar_mask`` values:
      0 = bidirectional, generator-visible prompt/image/history tokens
      1 = causal tokens whose generator visibility depends on ``gen_block_threshold``
      2 = causal tokens that are normally generator-blocked future/action targets
    """

    und_ar_mask: torch.Tensor | None = None
    gen_block_threshold: int | torch.Tensor = 1

    def condition_payload(self) -> dict[str, Any]:
        if self.und_ar_mask is None:
            return {}
        return {
            "und_ar_mask": self.und_ar_mask,
            "gen_block_threshold": self.gen_block_threshold,
        }


def detach_kv_cache(kv_cache):
    """Detach a nested KV cache without changing its container structure."""

    if kv_cache is None:
        return None
    if isinstance(kv_cache, torch.Tensor):
        return kv_cache.detach()
    if isinstance(kv_cache, tuple):
        return tuple(detach_kv_cache(item) for item in kv_cache)
    if isinstance(kv_cache, list):
        return [detach_kv_cache(item) for item in kv_cache]
    if isinstance(kv_cache, dict):
        return {key: detach_kv_cache(value) for key, value in kv_cache.items()}
    return kv_cache


def knowledge_insulation_enabled(config: Any) -> bool:
    return bool(getattr(config, "enable_knowledge_insulation", False))
