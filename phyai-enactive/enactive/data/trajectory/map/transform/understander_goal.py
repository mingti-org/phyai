# -*- coding: utf-8 -*-
"""Transforms for extracting understander images and computing relative goals."""

from __future__ import annotations

import torch
from pydantic import Field

from enactive.core.common.decoded_images import DeferredImageTensor

from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform


class ExtractUnderstanderImagesTransform(InvertibleModalityTransform):
    generator_memory_size: int = Field(8, description="Generator memory size.")
    current_view_keys: dict[str, str] = Field(default_factory=dict, description="Current view name -> video key.")
    current_view_order: list[str] = Field(default_factory=list, description="Fixed prompt view order.")
    missing_view_strategy: str = Field("omit", description="front, zero, error, or omit for missing side views.")

    @staticmethod
    def _to_uint8_hwc(video: torch.Tensor) -> torch.Tensor:
        if video.ndim == 5 and video.shape[1] == 1:
            video = video.squeeze(1)
        if video.shape[-1] == 3:
            video = video.permute(0, 3, 1, 2)
        if isinstance(video, DeferredImageTensor):
            return video.uint8_from_unit(round_if_unit=True).permute(0, 2, 3, 1)
        if video.dtype in (torch.float16, torch.bfloat16):
            video = video.float()
        if torch.is_floating_point(video):
            if float(video.max().item()) <= 1.0 and float(video.min().item()) >= 0.0:
                video = (video * 255.0).round()
            video = video.clamp(0, 255).to(torch.uint8)
        else:
            video = video.to(torch.uint8)
        return video.permute(0, 2, 3, 1)

    def _current_view_tensor(self, data: dict, view_name: str, front_frame: torch.Tensor) -> torch.Tensor | None:
        if view_name == "front":
            return front_frame.clone()
        key = self.current_view_keys.get(view_name)
        raw = data.get(key) if key else None
        if isinstance(raw, (torch.Tensor, DeferredImageTensor)):
            return self._to_uint8_hwc(raw)[-1:]
        if self.missing_view_strategy == "error":
            raise KeyError(f"Missing current view {view_name!r} from video key {key!r}")
        if self.missing_view_strategy == "omit":
            return None
        if self.missing_view_strategy == "zero":
            return (
                front_frame.zeros_like()
                if isinstance(front_frame, DeferredImageTensor)
                else torch.zeros_like(front_frame)
            )
        return front_frame.clone()

    def apply(self, data: dict, **kwargs) -> dict:
        video_key = self.apply_to[0]
        understander_part = data[video_key][: -self.generator_memory_size].clone()
        understander_numpy = self._to_uint8_hwc(understander_part)
        if not isinstance(understander_numpy, DeferredImageTensor):
            understander_numpy = understander_numpy.cpu().numpy()
        data["understander_images"] = understander_numpy
        if self.current_view_order:
            front_key = self.current_view_keys.get("front", video_key)
            front_video = data.get(front_key)
            if not isinstance(front_video, (torch.Tensor, DeferredImageTensor)):
                front_video = data[video_key]
            front_frame = self._to_uint8_hwc(front_video)[-1:]
            views = []
            for view_name in self.current_view_order:
                frame = self._current_view_tensor(data, view_name, front_frame)
                if frame is None:
                    views = []
                    break
                views.append(frame)
            if views:
                data["understander_current_view_images"] = (
                    DeferredImageTensor.concatenate(views, dim=0)
                    if any(isinstance(view, DeferredImageTensor) for view in views)
                    else torch.cat(views, dim=0).cpu().numpy()
                )
        return data

    def unapply(self, data, **kwargs):
        data.pop("understander_images", None)
        data.pop("understander_current_view_images", None)
        return data


class AddUnderstanderGoalTransform(InvertibleModalityTransform):
    understander_memory_size: int = Field(4, description="understander memory size (max frames).")

    def set_metadata(self, dataset_metadata):
        super().set_metadata(dataset_metadata)
        if hasattr(dataset_metadata, "understander_memory_size"):
            self.understander_memory_size = dataset_metadata.understander_memory_size

    def apply(self, data: dict, **kwargs) -> dict:
        state_key = self.apply_to[0]
        understander_state = data[state_key][1, :]
        if not isinstance(understander_state, torch.Tensor):
            understander_state = torch.as_tensor(understander_state)
        understander_goal = data[state_key][2, :]
        if not isinstance(understander_goal, torch.Tensor):
            understander_goal = torch.as_tensor(understander_goal)

        src = understander_state
        tgt = understander_goal

        dx = tgt[0] - src[0]
        dy = tgt[1] - src[1]
        dz = tgt[2] - src[2]

        yaw_s_deg = src[3]
        yaw_s_rad = torch.deg2rad(yaw_s_deg)

        cos_a = torch.cos(-yaw_s_rad)
        sin_a = torch.sin(-yaw_s_rad)

        local_x = dx * cos_a - dy * sin_a
        local_y = dx * sin_a + dy * cos_a
        local_z = dz

        yaw_t_deg = tgt[3]
        local_yaw_deg = yaw_t_deg - yaw_s_deg
        local_yaw_deg = (local_yaw_deg + 180.0) % 360.0 - 180.0

        relative_goals = torch.stack([local_x, local_y, local_z, local_yaw_deg])
        data["generator_state"] = data[state_key][0, :]
        data["understander_state"] = understander_state
        data["understander_goal_re"] = relative_goals
        return data

    def unapply(self, data, **kwargs):
        data.pop("understander_goal_re", None)
        return data
