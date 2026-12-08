"""Streaming validation statistics; no backward or optimizer normalization."""

import torch

from enactive.modeling.models.common.lm_statistics import LM_STATISTIC_KEYS


class LMEvaluationAccumulator:
    """Gather per-sample statistics before dropping distributed padding duplicates."""

    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.totals = None

    def update(self, outputs, *, non_lm_loss, token_count, batch_size):
        values = [outputs.get(key) for key in LM_STATISTIC_KEYS]
        if any(not isinstance(value, torch.Tensor) for value in values):
            raise ValueError("LM evaluation requires per-sample loss sums and valid-token counts")
        sums, counts = values
        if sums.shape != (batch_size,) or counts.shape != (batch_size,):
            raise ValueError("LM evaluation statistics must have one entry per input sample")
        if counts.is_floating_point() or bool((counts < 0).any()) or int(counts.sum().item()) != int(token_count.item()):
            raise ValueError("LM evaluation per-sample token counts disagree with model batch count")
        # Keep the sample axis until native gather/trimming has removed tail duplicates.
        # In particular, never all-reduce batch scalars before this operation.
        sums, counts, non_lm = self.accelerator.gather_for_metrics((
            sums.detach().to(dtype=torch.float64),
            counts.detach().to(dtype=torch.int64),
            non_lm_loss.detach().to(dtype=torch.float64).expand(batch_size),
        ))
        totals = torch.stack((
            sums.sum(), counts.sum().to(dtype=torch.float64), non_lm.sum(),
            sums.new_tensor(sums.numel()),
        ))
        self.totals = totals if self.totals is None else self.totals + totals

    def metrics(self, *, prefix, language_weight):
        if self.totals is None:
            return {}
        lm_sum, token_count, non_lm_sum, sample_count = self.totals.tolist()
        lm_mean = lm_sum / token_count if token_count else 0.0
        return {
            f"{prefix}_lm_loss": lm_mean,
            f"{prefix}_lm_valid_tokens": int(token_count),
            f"{prefix}_loss": non_lm_sum / sample_count + language_weight * lm_mean,
        }
