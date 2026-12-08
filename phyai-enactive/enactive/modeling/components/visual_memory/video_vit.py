from __future__ import annotations

from typing import Optional

import torch

from enactive.modeling.components.visual_memory.base import VisualMemoryAdapter


class VideoVitVisualMemoryAdapter(VisualMemoryAdapter):
    """Temporal ViT visual-memory strategy.

    The adapter owns policy-level behavior: supported output modes and when to
    use a memory video versus native image/video features. VLM-specific ViT
    traversal, feature projection, and temporal block calls live in the host.
    """

    memory_type = "video_vit"

    def __init__(self, config: dict | None = None, *, host=None):
        super().__init__(config, host=host)
        self.output_mode = str(self.config.get("output_mode", "current_only"))

    def _ensure_supported_mode(self) -> None:
        if self.output_mode not in {"current_only", "full_tokens"}:
            raise ValueError(
                "visual_memory.type='video_vit' supports output_mode='current_only' "
                f"or 'full_tokens', got {self.output_mode!r}"
            )

    def _ensure_full_tokens_mode(self) -> None:
        if self.output_mode != "full_tokens":
            raise ValueError(
                "video placeholder features require video_vit output_mode='full_tokens'; "
                "current_only mode should pass the video through "
                "`visual_memory_pixel_values_videos` and keep only current image placeholders. "
                f"got {self.output_mode!r}"
            )

    def get_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        self._ensure_supported_mode()
        memory_pixels = kwargs.get("visual_memory_pixel_values_videos")
        memory_grid = kwargs.get("visual_memory_video_grid_thw")
        # Run 27: per-frame pose deltas and Ebbinghaus frame gaps. Both optional;
        # when absent the temporal attention falls back to the sinusoidal
        # behavior used in Run 25/26. Shape contracts:
        #   visual_memory_pose_delta:   [B, num_frames, pose_dim]
        #   visual_memory_frame_gaps:   [B, num_frames] int64 (frame index minus current_index, <=0)
        pose_delta = kwargs.get("visual_memory_pose_delta")
        frame_gaps = kwargs.get("visual_memory_frame_gaps")
        global_step = kwargs.get("visual_memory_global_step")
        host = self._require_host()
        if self.output_mode == "current_only" and memory_pixels is not None:
            if memory_grid is None:
                raise ValueError("video_vit current_only requires visual_memory_video_grid_thw")
            return host.video_vit_image_features(
                model,
                pixel_values,
                image_grid_thw,
                output_mode=self.output_mode,
                memory_pixels=memory_pixels,
                memory_grid=memory_grid,
                pose_delta=pose_delta,
                frame_gaps=frame_gaps,
                global_step=global_step,
                image_counts_per_sample=kwargs.get("visual_memory_image_counts_per_sample"),
                sample_indices=kwargs.get("visual_memory_sample_indices"),
                view_indices=kwargs.get("visual_memory_view_indices"),
            )

        # No separate memory video: fall back to native image features. This keeps
        # K=1/smoke cases working and preserves the host's native image path.
        return host.native_image_features(model, pixel_values, image_grid_thw, **kwargs)

    def get_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        *,
        video_metadata_rows: tuple[tuple[int, bool], ...] | None = None,
        **kwargs,
    ):
        """Encode video with optional (sample index, separate current image) metadata routing."""
        self._ensure_supported_mode()
        self._ensure_full_tokens_mode()
        if video_grid_thw is None:
            raise ValueError("video_vit requires video_grid_thw to group temporal patches")
        pose_delta = kwargs.get("visual_memory_pose_delta")
        frame_gaps = kwargs.get("visual_memory_frame_gaps")
        # The prompt separates the current image from its history
        # video. Metadata describes the complete sampled window; remove that
        # image's entry before the host groups raw frames into temporal patches.
        # A video-only prompt retains the complete window.
        if video_metadata_rows is not None:
            if len(video_metadata_rows) != len(video_grid_thw):
                raise ValueError("Visual memory metadata requires one history video per sample")
            if pose_delta is not None:
                pose_delta = tuple(pose_delta[index, :-1] if current else pose_delta[index]
                                   for index, current in video_metadata_rows)
            if frame_gaps is not None:
                frame_gaps = tuple(frame_gaps[index, :-1] if current else frame_gaps[index]
                                   for index, current in video_metadata_rows)
        return self._require_host().video_vit_video_features(
            model,
            pixel_values_videos,
            video_grid_thw,
            output_mode=self.output_mode,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=kwargs.get("visual_memory_global_step"),
        )

    def prepare_model(self, model) -> None:
        self._require_host().prepare_video_vit_model(model, self.config)
