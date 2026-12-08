"""Model-owned sufficient statistics for exact, sample-trimmable LM evaluation."""

import torch
from torch.nn import functional as F


LM_STATISTIC_KEYS = ("lm_loss_sum_per_sample", "lm_valid_tokens_per_sample")


@torch.no_grad()
def lm_statistics(logits: torch.Tensor, shifted_labels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Consume already aligned targets; never infer a model's shift/mask policy."""
    if logits.ndim != 3 or shifted_labels.ndim != 2 or logits.shape[:2] != shifted_labels.shape:
        raise ValueError("LM statistics require matching [batch, sequence, vocab] logits and [batch, sequence] labels")
    token_losses = F.cross_entropy(
        logits.detach().float().reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1), ignore_index=-100, reduction="none",
    ).reshape_as(shifted_labels)
    return {
        "lm_loss_sum_per_sample": token_losses.sum(dim=1, dtype=torch.float64),
        "lm_valid_tokens_per_sample": (shifted_labels != -100).sum(dim=1),
    }
