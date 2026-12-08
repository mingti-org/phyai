from __future__ import annotations

from typing import Optional

import torch

from enactive.modeling.components.visual_memory.base import VisualMemoryAdapter


class NativeVisualMemoryAdapter(VisualMemoryAdapter):
    """VLM-native visual path: use the host's image/video features unchanged."""

    memory_type = "native"

    def get_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        return self._require_host().native_image_features(model, pixel_values, image_grid_thw, **kwargs)

    def get_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        return self._require_host().native_video_features(model, pixel_values_videos, video_grid_thw, **kwargs)
