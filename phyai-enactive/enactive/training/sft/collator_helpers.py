from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor


def to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    return torch.as_tensor(value)


def stack_or_cat(values: list[Any]) -> torch.Tensor:
    tensors = [to_tensor(v) for v in values]
    if tensors[0].ndim >= 1 and tensors[0].shape[0] == 1:
        return torch.cat(tensors, dim=0)
    return torch.stack(tensors, dim=0)


def cat_image_tensors(values: list[torch.Tensor], target_dtype: torch.dtype | None) -> torch.Tensor:
    """Build the final image batch directly in worker-owned shared storage.

    Match PyTorch default_collate's native shared-output allocation. Fuse the
    image-only dtype conversion so the later recursive cast cannot undo sharing.
    Action tensors deliberately retain their original pre-tokenization precision.
    Each invocation owns new storage; no buffer survives for reuse by a worker.
    """
    if any(isinstance(value, DeferredImageTensor) for value in values):
        values = [
            value.materialize(device="cpu") if isinstance(value, DeferredImageTensor) else value
            for value in values
        ]
    dtype = values[0].dtype
    for value in values[1:]:
        dtype = torch.promote_types(dtype, value.dtype)
    promoted_dtype = dtype
    if dtype.is_floating_point and target_dtype is not None:
        dtype = target_dtype
    if torch.utils.data.get_worker_info() is None or values[0].device.type != "cpu":
        return torch.cat(values, dim=0).to(dtype=dtype)
    # Preserve native cat promotion before final casting for mixed source dtypes.
    # Homogeneous image inputs return the same tensors here without a copy.
    values = [value.to(dtype=promoted_dtype) for value in values]
    prototype = torch.empty(0, dtype=dtype, device=values[0].device)
    storage = prototype._typed_storage()._new_shared(sum(value.numel() for value in values), device=prototype.device)
    shape = (sum(value.shape[0] for value in values), *values[0].shape[1:])
    out = prototype.new(storage).resize_(shape)
    return torch.cat(values, dim=0, out=out)


def pad_and_stack_1d(values: list[Any]) -> torch.Tensor:
    """Stack 1-D tensors, padding shorter backend-specific state vectors."""
    tensors = [to_tensor(v) for v in values]
    if not tensors:
        raise ValueError("Cannot stack an empty tensor list")
    if any(tensor.ndim != 1 for tensor in tensors):
        return stack_or_cat(values)
    width = max(int(tensor.shape[0]) for tensor in tensors)
    padded = [
        F.pad(tensor, (0, width - int(tensor.shape[0]))) if int(tensor.shape[0]) < width else tensor
        for tensor in tensors
    ]
    return torch.stack(padded, dim=0)


def resize_video_tensor(value: Any, *, size: tuple[int, int]) -> torch.Tensor:
    """Resize [B,T,C,H,W] or [T,C,H,W] video tensors to a common frame size."""
    tensor = to_tensor(value)
    if tensor.ndim not in (4, 5):
        raise ValueError(f"Expected a 4-D or 5-D video tensor, got shape={tuple(tensor.shape)}")
    height = int(tensor.shape[-2])
    width = int(tensor.shape[-1])
    if (height, width) == (int(size[0]), int(size[1])):
        return tensor

    leading_shape = tensor.shape[:-3]
    channels = int(tensor.shape[-3])
    frames = tensor.reshape(-1, channels, height, width)
    if not frames.is_floating_point():
        frames = frames.float()
    resized = F.interpolate(
        frames,
        size=(int(size[0]), int(size[1])),
        mode="bilinear",
        align_corners=False,
    )
    return resized.reshape(*leading_shape, channels, int(size[0]), int(size[1]))


def sample_from_cumprobs(
    cumprobs: list[tuple[float, str]],
    *,
    value: float,
) -> str:
    if not cumprobs:
        raise ValueError("Cannot sample from an empty context mix")
    if not 0.0 <= float(value) < 1.0:
        raise ValueError(f"context mix sample must be in [0, 1), got {value!r}")
    for threshold, name in cumprobs:
        if value < threshold:
            return name
    return cumprobs[-1][1]


def batch_budget_cost(
    sample_records: list[dict[str, Any]],
    keep_indices: list[int] | None = None,
) -> int:
    selected = (
        sample_records
        if keep_indices is None
        else [sample_records[idx] for idx in keep_indices]
    )
    if not selected:
        return 0
    batch_size = len(selected)
    max_input = max(int(record.get("input_tokens") or 0) for record in selected)
    max_prompt = max(int(record.get("prompt_tokens") or 0) for record in selected)
    image_grid = sum(int(record.get("image_grid_tokens") or 0) for record in selected)
    visual_memory_grid = sum(
        int(record.get("visual_memory_grid_tokens") or 0) for record in selected
    )
    generator_frames = sum(int(record.get("generator_frames") or 0) for record in selected)
    return int(
        batch_size * max_input
        + batch_size * max_prompt
        + image_grid
        + visual_memory_grid
        + generator_frames * 64
    )


def select_batch_budget_keep_indices(
    sample_records: list[dict[str, Any]],
    *,
    max_cost: int,
    max_padded_input_tokens: int,
    min_samples: int,
    min_action_samples: int,
    allow_action_drop: bool,
) -> tuple[list[int], list[int], int]:
    keep = list(range(len(sample_records)))
    min_keep = max(1, min(int(min_samples), len(keep)))
    total_action = sum(bool(record.get("has_action_supervision")) for record in sample_records)
    if int(min_action_samples) > 0:
        min_action_keep = min(int(min_action_samples), total_action)
    elif allow_action_drop:
        min_action_keep = 0
    else:
        min_action_keep = total_action

    while len(keep) > min_keep:
        cost = batch_budget_cost(sample_records, keep)
        max_input = max(int(sample_records[idx].get("input_tokens") or 0) for idx in keep)
        cost_within_limit = max_cost <= 0 or cost <= max_cost
        input_within_limit = max_padded_input_tokens <= 0 or max_input <= max_padded_input_tokens
        if cost_within_limit and input_within_limit:
            dropped = [idx for idx in range(len(sample_records)) if idx not in keep]
            return keep, dropped, cost

        max_prompt = max(int(sample_records[idx].get("prompt_tokens") or 0) for idx in keep)
        action_count = sum(bool(sample_records[idx].get("has_action_supervision")) for idx in keep)
        candidates = [
            idx
            for idx in keep
            if (
                not bool(sample_records[idx].get("has_action_supervision"))
                or (allow_action_drop and action_count > min_action_keep)
            )
        ]
        if not input_within_limit:
            candidates = [
                idx
                for idx in candidates
                if int(sample_records[idx].get("input_tokens") or 0) == max_input
            ]
        if not candidates:
            break

        def drop_score(
            idx: int,
            _max_input=max_input,
            _max_prompt=max_prompt,
        ) -> tuple[int, int, int, int, int, int, int, int]:
            record = sample_records[idx]
            is_action = bool(record.get("has_action_supervision"))
            is_lm_only = bool(record.get("is_vqa_or_lm_only"))
            return (
                int(is_lm_only),
                int(not is_action),
                int(int(record.get("input_tokens") or 0) == _max_input),
                int(int(record.get("prompt_tokens") or 0) == _max_prompt),
                int(record.get("input_tokens") or 0),
                int(record.get("prompt_tokens") or 0),
                int(record.get("visual_memory_grid_tokens") or 0),
                int(record.get("image_grid_tokens") or 0),
            )

        keep.remove(max(candidates, key=drop_score))

    cost = batch_budget_cost(sample_records, keep)
    dropped = [idx for idx in range(len(sample_records)) if idx not in keep]
    return keep, dropped, cost


def normalize_past_actions(pa: torch.Tensor, action_min: list | None, action_max: list | None) -> torch.Tensor:
    """Normalize raw past actions [K, 4] to [-1, 1] using stored q01/q99 stats."""
    if action_min is not None and action_max is not None:
        min_t = torch.tensor(action_min, dtype=torch.float32)
        max_t = torch.tensor(action_max, dtype=torch.float32)
        safe_diff = (max_t - min_t).clamp(min=1e-6)
        dim = min(pa.shape[-1], len(action_min))
        result = pa.float().clone()
        result[..., :dim] = (pa.float()[..., :dim] - min_t[:dim]) / safe_diff[:dim] * 2.0 - 1.0
        return result.clamp(-1.0, 1.0)
    return pa.float().clamp(-1.0, 1.0)


def extract_text_instructions(
    features: list[dict[str, Any]],
    *,
    lang_key: str,
    include_goal_text_labels: bool,
    user_prompt_template: str,
) -> list[str]:
    texts = []
    for item in features:
        if lang_key in item:
            text = item[lang_key]
        elif "instruction" in item:
            text = item["instruction"]
        else:
            raise ValueError(f"Cannot find language instruction field: {lang_key!r} or 'instruction'.")

        if include_goal_text_labels:
            text = user_prompt_template.format(text)
        texts.append(text)
    return texts


def cast_batch_to_dtype(batch: dict[str, Any], target_dtype: torch.dtype | None) -> dict[str, Any]:
    def cast_to_dtype(data):
        if target_dtype is not None and isinstance(data, torch.Tensor) and data.is_floating_point():
            return data.to(dtype=target_dtype)
        if isinstance(data, (dict, BatchFeature)):
            for key, value in data.items():
                data[key] = cast_to_dtype(value)
            return data
        return data

    for key in batch:
        batch[key] = cast_to_dtype(batch[key])
    return batch
