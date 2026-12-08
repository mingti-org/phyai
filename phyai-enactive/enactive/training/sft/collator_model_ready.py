from __future__ import annotations

from typing import Any

import numpy as np
import torch
from enactive.training.sft.collator_helpers import stack_or_cat


def should_collate_model_ready(
    features: list[dict[str, Any]],
    *,
    processor,
    model_ready_batch: bool,
) -> bool:
    if not features:
        return False
    first = features[0]
    if model_ready_batch and "understander_images" not in first:
        return True
    model_ready_keys = {
        "video_latents",
        "vision_latents",
        "images",
        "text",
        "input_ids",
        "actions",
        "action",
        "pixel_values",
        "image_grid_thw",
    }
    return processor is None and any(k in first for k in model_ready_keys)


def should_common_model_ready_collate(
    features: list[dict[str, Any]],
    *,
    model_ready_batch: bool,
    processor,
) -> bool:
    if not features:
        return False
    first = features[0]
    return (
        model_ready_batch
        and processor is None
        and "generator_images" in first
        and "understander_images" in first
        and "action_input" in first
    )


def collate_model_ready_features(
    features: list[dict[str, Any]],
    *,
    target_dtype: torch.dtype | None,
    preserve_float32: bool = False,
    batch_adapter=None,
) -> dict[str, Any]:
    """Collate samples that are already model-ready."""
    if not features:
        raise ValueError("VLACoTrainDataCollator received an empty feature list")

    if any(feature.get("visual_memory_states") is not None for feature in features):
        raise ValueError("Historical proprioception inputs are no longer supported")

    drop_keys = {"fps"}
    first = features[0]
    for key in ("visual_memory_pixel_values_videos", "visual_memory_video_grid_thw",
                "visual_memory_view_indices", "visual_memory_frame_gaps"):
        present = [feature.get(key) is not None for feature in features]
        if any(present) and not all(present):
            raise ValueError(f"Mixed visual-memory contracts in one batch: {key}")
    keys = [
        key
        for key, value in first.items()
        if key not in drop_keys and isinstance(value, (np.ndarray, torch.Tensor))
    ]
    batch: dict[str, Any] = {}
    for key in keys:
        vals = [feature[key] for feature in features]
        tensor = stack_or_cat(vals)
        if target_dtype is not None and torch.is_floating_point(tensor) and not preserve_float32:
            tensor = tensor.to(dtype=target_dtype)
        batch[key] = tensor

    metas = [feature.get("sample_meta") or feature.get("_sample_meta") for feature in features]
    if any(meta is not None for meta in metas):
        batch["sample_meta"] = metas
    if batch_adapter is not None:
        adapted = batch_adapter(batch)
        if not isinstance(adapted, dict):
            raise TypeError("training batch adapter must return a dict")
        batch = adapted
    return batch
