from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_DISCRETE_ACTION_CLASSIFIER_CONFIG = {"enabled": False}


def normalize_discrete_action_classifier_config(value: Any = None) -> dict[str, Any]:
    """Normalize the auxiliary next-action classifier config."""
    if value is None:
        cfg: dict[str, Any] = dict(DEFAULT_DISCRETE_ACTION_CLASSIFIER_CONFIG)
    elif isinstance(value, bool):
        cfg = {"enabled": value}
    elif isinstance(value, Mapping):
        cfg = dict(value)
    else:
        raise TypeError(
            "discrete_action_classifier must be None, a bool, or a mapping; "
            f"got {type(value).__name__}"
        )

    cfg["enabled"] = bool(cfg.get("enabled", False))
    cfg["num_classes"] = int(cfg.get("num_classes", 4))
    if cfg["num_classes"] <= 1:
        raise ValueError("discrete_action_classifier.num_classes must be greater than 1")
    cfg["loss_weight"] = float(cfg.get("loss_weight", 0.1))
    cfg["ignore_index"] = int(cfg.get("ignore_index", -100))
    return cfg


class DiscreteActionClassifier(nn.Module):
    """Auxiliary four-way classifier for the next Habitat navigation action."""

    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        self.config = dict(config)
        self.num_classes = int(self.config.get("num_classes", 4))
        self.loss_weight = float(self.config.get("loss_weight", 0.1))
        self.ignore_index = int(self.config.get("ignore_index", -100))
        self.proj = nn.Linear(int(input_dim), self.num_classes)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: ``(B, input_dim)`` -> logits ``(B, num_classes)``."""
        if hidden.dtype != self.proj.weight.dtype:
            hidden = hidden.to(dtype=self.proj.weight.dtype)
        return self.proj(hidden)

    def compute_loss(self, logits: torch.Tensor, target: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
        target = target.reshape(-1).to(device=logits.device, dtype=torch.long)
        if reduction == "mean" and not bool((target != self.ignore_index).any().item()):
            return logits.sum() * 0.0
        return F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction=reduction)

    @torch.no_grad()
    def predict(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(hidden)
        probs = torch.softmax(logits.float(), dim=-1)
        return logits, probs.argmax(dim=-1)


def build_discrete_action_classifier(config: dict | None, input_dim: int) -> DiscreteActionClassifier | None:
    """Build the classifier iff ``config['enabled']``; else return None."""
    if not config or not config.get("enabled", False):
        return None
    return DiscreteActionClassifier(input_dim=input_dim, config=config)
