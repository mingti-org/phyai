from __future__ import annotations

from typing import Any

import numpy as np
import torch

from enactive.core.config.visual_memory import normalize_visual_memory_config, validate_visual_history_views


def align_video_processor_to_image_processor(
    processor: Any, *, num_frames: int | None = None, logger: Any = None
) -> None:
    """Align Qwen video preprocessing with image preprocessing for video_vit.

    video_vit current_only uses a memory video to compute the current-frame
    visual tokens, then places those tokens into current image placeholders. The
    image and video processors must therefore produce the same spatial grid.
    """

    image_processor = getattr(processor, "image_processor", None)
    video_processor = getattr(processor, "video_processor", None)
    if image_processor is None or video_processor is None:
        return

    frames = int(num_frames) if num_frames is not None and int(num_frames) > 0 else 1
    image_size = getattr(image_processor, "size", None)
    if isinstance(image_size, dict) and hasattr(video_processor, "size") and isinstance(video_processor.size, dict):
        for key in ("shortest_edge", "longest_edge"):
            if key in image_size:
                video_processor.size[key] = int(image_size[key]) * frames

    for attr in ("min_pixels", "max_pixels"):
        if hasattr(image_processor, attr) and hasattr(video_processor, attr):
            setattr(video_processor, attr, int(getattr(image_processor, attr)) * frames)

    if num_frames is not None and frames > 0:
        if hasattr(video_processor, "num_frames"):
            video_processor.num_frames = frames
        if hasattr(video_processor, "fps"):
            video_processor.fps = None
        if hasattr(video_processor, "max_frames"):
            video_processor.max_frames = frames
        if hasattr(video_processor, "min_frames"):
            video_processor.min_frames = frames

    if logger is not None:
        logger.info(
            "✓ video_vit processor aligned: video_size=%s, num_frames=%s, min_frames=%s, max_frames=%s, fps=%s",
            getattr(video_processor, "size", None),
            getattr(video_processor, "num_frames", None),
            getattr(video_processor, "min_frames", None),
            getattr(video_processor, "max_frames", None),
            getattr(video_processor, "fps", None),
        )


def validate_observation_history(feature: dict, visual_memory, *, current_views):
    """Validate sampled camera history before native image preprocessing."""
    if feature.get("visual_memory_states") is not None:
        raise ValueError("Historical proprio inputs have been removed; provide current state only")
    config = normalize_visual_memory_config(visual_memory)
    history = config.get("history") if config["type"] == "video_vit" else None
    frames = feature.get("visual_memory_frames")
    if frames is None:
        if history is not None:
            raise ValueError("Checkpoint visual_memory.history requires historical camera observations")
        return None
    if not isinstance(frames, dict) or not frames:
        raise ValueError("visual_memory_frames must map camera names to ordered frames")
    if history is None:
        raise ValueError("Historical observations require checkpoint visual_memory.history")
    views = validate_visual_history_views(config, current_views=current_views, history_views=current_views)
    if set(frames) != set(views):
        raise ValueError("Visual-memory camera names must match checkpoint history views")
    count = history["num_frames"]
    for view in views:
        if len(frames[view]) != count:
            raise ValueError("Visual-memory frame count must match checkpoint history num_frames")
        final_frame, current_frame = frames[view][-1], feature["rgb_views"][view]
        if isinstance(final_frame, torch.Tensor) or isinstance(current_frame, torch.Tensor):
            device = final_frame.device if isinstance(final_frame, torch.Tensor) else current_frame.device
            equal = torch.equal(
                torch.as_tensor(final_frame, device=device), torch.as_tensor(current_frame, device=device)
            )
        else:
            equal = np.array_equal(np.asarray(final_frame), np.asarray(current_frame))
        if not equal:
            raise ValueError(f"Visual-memory camera {view!r} must end at the current image")
    gaps = np.asarray(feature.get("visual_memory_frame_gaps"), dtype=np.float32)
    if (
        gaps.shape != (count,)
        or not np.isfinite(gaps).all()
        or gaps[-1] != 0
        or np.any(np.diff(gaps) < 0)
        or np.any(gaps > 0)
    ):
        raise ValueError("visual_memory_frame_gaps must be finite causal offsets ending at zero")
    return views, [frames[view] for view in views], gaps
