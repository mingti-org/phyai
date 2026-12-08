from __future__ import annotations

from typing import Optional, Sequence

import torch


class VisualMemoryHost:
    """VLM-specific services used by visual-memory adapters.

    ``VisualMemoryAdapter`` implementations should own the memory strategy
    (native, video_vit, future memory-bank variants). ``VisualMemoryHost``
    owns the VLM-specific mechanics: how to call native vision features, how
    to prepare a processor, and how to iterate a concrete vision tower.

    This keeps the extension matrix linear:
      * new visual_memory_type -> add one adapter;
      * new VLM -> add one host/backend.
    """

    name = "base"

    def native_feature_output(
        self, features: Sequence[torch.Tensor], deepstack: Sequence[torch.Tensor] | None,
    ) -> torch.Tensor | tuple[Sequence[torch.Tensor], Sequence[torch.Tensor] | None]:
        """Restore native vision output without detaching adapter features.

        Sequence hosts return [images, patches, width]; packed hosts return
        per-image [tokens, width] tensors and per-layer DeepStack visual tensors.
        """
        raise NotImplementedError(f"{self.name} host does not expose native feature injection")

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        del processor, visual_memory, num_frames, logger

    def trainable_markers(self, visual_memory: dict | None = None) -> dict[str, str]:
        del visual_memory
        return {}

    def freeze_replaced_spatial_attention(self, model: torch.nn.Module) -> None:
        """Exclude the native attention branch replaced by independent temporal attention."""
        config = self.temporal_config
        if not config.replaces_spatial_attention or config.shares_spatial_parameters:
            return
        for block in model.modules():
            if hasattr(block, "temporal_attn"):
                self.temporal_ops.attention_module(block).requires_grad_(False)
                self.temporal_ops.norm_module(block).requires_grad_(False)

    def runtime_diagnostics(
        self,
        model,
        visual_memory: dict | None = None,
        *,
        global_step: int | None = None,
    ) -> dict[str, float]:
        del model, visual_memory, global_step
        return {}

    def native_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError(f"{self.name} host does not implement native_image_features")

    def native_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError(f"{self.name} host does not implement native_video_features")

    def pooled_history_features(self, model, pixel_values_videos, video_grid_thw=None) -> list[torch.Tensor]:
        """Return one [temporal steps, VLM width] tensor per history view."""
        raise NotImplementedError(f"{self.name} host does not expose per-frame history features")

    def prepare_video_vit_model(self, model, config: dict) -> None:
        del model, config

    def video_vit_image_features(
        self,
        model,
        pixel_values: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError(f"{self.name} host does not implement video_vit_image_features")

    def video_vit_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError(f"{self.name} host does not implement video_vit_video_features")


class VisualMemoryAdapter:
    """Interface for the visual feature path consumed by layerwise action-flow und context."""

    memory_type = "base"

    def __init__(self, config: dict | None = None, *, host: VisualMemoryHost | None = None):
        self.config = dict(config or {})
        self.host = host

    def _require_host(self) -> VisualMemoryHost:
        if self.host is None:
            raise ValueError(
                f"{type(self).__name__} requires a VisualMemoryHost. "
                "Construct it through build_visual_memory_adapter(config, host=...)."
            )
        return self.host

    def prepare_model(self, model) -> None:
        """Register any model-side modules required before checkpoint loading."""
        del model

    def get_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError

    def get_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        raise NotImplementedError
