# -*- coding: utf-8 -*-
"""Video transforms operating on NumPy arrays."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from enactive.core.common.decoded_images import DeferredImageTensor

from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform


class NumpyResizeTransform(InvertibleModalityTransform):
    """针对 Numpy 格式的视频数据进行 Resize。"""

    height: int = Field(..., description="目标高度")
    width: int = Field(..., description="目标宽度")

    def apply(self, data: dict, **kwargs) -> dict:
        for key in self.apply_to:
            if key not in data:
                continue
            video = data[key]
            if isinstance(video, (np.ndarray, DeferredImageTensor)) and video.ndim == 4:
                data[key] = DeferredImageTensor.from_value(video).linear_resize_hwc((self.height, self.width))
        return data

    def unapply(self, data, **kwargs):
        return data
