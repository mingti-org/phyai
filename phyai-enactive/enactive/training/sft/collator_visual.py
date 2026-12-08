from __future__ import annotations

from typing import Any

import torch


def tensors_to_uint8_hwc_frames(tensor: torch.Tensor, *, device: torch.device | str | None = None):
    """Convert [..., C, H, W] in bounded groups with per-frame range semantics.

    Whole-batch where/multiply/round temporaries hurt the single-thread worker.
    Keep at most eight frames of floating scratch and mutate only that owned
    scratch, writing HWC directly into contiguous output on the input device.
    """
    channels, height, width = tensor.shape[-3:]
    frames = tensor.reshape(-1, channels, height, width)
    output = torch.empty((len(frames), height, width, channels), dtype=torch.uint8, device=device or tensor.device)
    for start in range(0, len(frames), 8):
        group = frames[start : start + 8]
        if torch.is_floating_point(group):
            group = group.float() if group.dtype in (torch.bfloat16, torch.float16) else group.clone()
            unit_range = (group.amin((-3, -2, -1)) >= 0.0) & (group.amax((-3, -2, -1)) <= 1.0)
            # These shortcuts preserve the individually computed frame mask.
            if bool(unit_range.all()):
                group.mul_(255.0).round_()
            elif bool(unit_range.any()):
                group[unit_range] = (group[unit_range] * 255.0).round()
            group.clamp_(0.0, 255.0)
        output[start : start + len(group)].copy_(group.to(torch.uint8).movedim(-3, -1))
    return output.reshape(*tensor.shape[:-3], height, width, channels)


def tensors_to_cpu_uint8_hwc_frames(tensor: torch.Tensor):
    """Explicit CPU conversion retained for offline callers and CPU oracles."""
    return tensors_to_uint8_hwc_frames(tensor, device="cpu")


def prepare_understander_frames(
    batch: dict[str, Any],
    batch_understander_current_view_images: list,
    *,
    current_view_names: tuple[str, ...],
):
    """Convert understander tensors to uint8 frames without leaving their device."""
    understander_images = batch["understander_images"]
    batch_size, time, _, _, _ = understander_images.shape
    understander_np_videos = None
    understander_np_images = None
    understander_np_video_seqs = None
    understander_np_current_view_images = None
    if current_view_names and any(value is not None for value in batch_understander_current_view_images):
        understander_np_current_view_images = []
        expected_views = len(current_view_names)
        for idx, current_views_tensor in enumerate(batch_understander_current_view_images):
            if current_views_tensor is None:
                understander_np_current_view_images.append(None)
                continue
            if current_views_tensor.shape[1] != expected_views:
                raise ValueError(
                    "understander_current_view_images view count does not match prompt CURRENT_VIEW_NAMES: "
                    f"sample={idx} images={current_views_tensor.shape[1]} names={expected_views}"
                )
            understander_np_current_view_images.append(
                list(tensors_to_uint8_hwc_frames(current_views_tensor[0]).unbind(0))
            )

    frames = tensors_to_uint8_hwc_frames(understander_images)
    if time >= 3:
        understander_np_video_seqs = [list(frames[idx, :-1].unbind(0)) for idx in range(batch_size)]
        understander_np_images = list(frames[:, -1].unbind(0))
    elif time > 1:
        understander_np_videos = [list(frames[idx].unbind(0)) for idx in range(batch_size)]
    else:
        understander_np_images = list(frames[:, 0].unbind(0))

    return (
        understander_np_images,
        understander_np_videos,
        understander_np_video_seqs,
        understander_np_current_view_images,
    )
