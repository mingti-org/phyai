from __future__ import annotations

from typing import Any

import torch

from enactive.training.sft.vla_collator import VLACoTrainDataCollator


def _has_action_target(sample: dict[str, Any]) -> bool:
    if sample.get("lm_only"):
        return False
    action_input = sample.get("action_input")
    if action_input is None or action_input.get("action") is None:
        return False
    mask = action_input.get("action_mask")
    return mask is None or bool(torch.as_tensor(mask).any())


class OpenLoopCollator(VLACoTrainDataCollator):
    """Carry scoring references across model collation and precision conversion."""

    def _cast_batch_to_dtype(self, batch: dict[str, Any]) -> dict[str, Any]:
        reference = batch["action_input"]["action"].float()
        reference_world_state = dict(batch["world_state_m"])
        batch = super()._cast_batch_to_dtype(batch)
        batch["eval_action_reference"] = reference
        batch["eval_world_state_m"] = reference_world_state
        return batch

    def prepare_on_device(self, features: list[dict[str, Any]], *, device: torch.device) -> dict[str, Any]:
        action_targets = tuple(_has_action_target(sample) for sample in features)
        batch = super().prepare_on_device(features, device=device)
        if len(batch["sample_meta"]) != len(action_targets):
            raise ValueError("Open-loop collation must preserve the selected sample rows")
        batch["eval_action_targets"] = action_targets
        return batch
