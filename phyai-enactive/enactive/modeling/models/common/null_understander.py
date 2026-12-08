from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


class NullUnderstander(nn.Module):
    """
    Return empty features when a model has no understanding stream.

    The output has shape (batch_size, 1, 0) on the input device; inputs are not
    passed through as understanding features.
    """

    def set_trainable_parameters(self, **_: Any) -> None:
        return

    def forward(self, understander_input: BatchFeature) -> BatchFeature:
        first_value = next(iter(understander_input.values()))
        if not isinstance(first_value, torch.Tensor):
            first_value = torch.as_tensor(first_value)
        batch_size = first_value.shape[0]
        understander_features = torch.empty(
            batch_size,
            1,
            0,
            dtype=torch.float32,
            device=first_value.device,
        )
        return BatchFeature(data={"understander_features": understander_features})

    def prepare_input(self, batch: dict[str, Any]) -> BatchFeature:
        if "action" in batch:
            return BatchFeature(data={"action": batch["action"]})
        if "state" in batch:
            return BatchFeature(data={"state": batch["state"]})
        if "video" in batch:
            video = batch["video"]
            if not isinstance(video, torch.Tensor):
                video = torch.as_tensor(video)
            return BatchFeature(data={"video": video})
        return BatchFeature(data=batch)
