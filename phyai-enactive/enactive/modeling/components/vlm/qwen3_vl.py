from __future__ import annotations

from copy import deepcopy
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor, BatchFeature
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.components.vlm.context import UnderstanderContextBuilder
from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter
from enactive.core.config.visual_memory import resolve_visual_memory_type
from enactive.modeling.components.visual_memory.processor import align_video_processor_to_image_processor
from enactive.modeling.components.visual_memory.sequence_video_vit import memory_image_indices
from enactive.modeling.components.visual_memory import normalize_visual_memory_config
from enactive.modeling.components.visual_memory.base import VisualMemoryHost
from enactive.modeling.components.visual_memory.temporal_vit import (
    DEFAULT_TEMPORAL_ATTN_MODE,
    QwenTemporalAttentionOps,
    TemporalVitConfig,
    apply_temporal_attention,
    apply_temporal_replace_block,
    ensure_temporal_modules,
)
from enactive.modeling.components.vlm.qwen3_vision import VisionLayout, prepare_qwen3_vision, vision_embeddings
from enactive.modeling.components.vlm.utils import unwrap_vlm_model

try:
    from transformers import Qwen3VLForConditionalGeneration

    Qwen3VLModelClass = Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLModelClass = AutoModel


def encode_qwen3vl_image_features(
    vision_encoder,
    pixel_values: torch.FloatTensor,
    image_grid_thw: Optional[torch.LongTensor] = None,
) -> torch.Tensor:
    """Run a Qwen3-VL vision encoder and return merged image-token features."""

    vision_dtype = next(vision_encoder.parameters()).dtype
    output = vision_encoder(pixel_values.to(vision_dtype), grid_thw=image_grid_thw)
    return output[0] if isinstance(output, (tuple, list)) else output


def scatter_qwen3vl_image_features(
    *,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    image_features: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Scatter Qwen3-VL image features into image placeholder token positions."""

    image_mask = input_ids == int(image_token_id)
    image_token_count = int(image_mask.sum().item())
    if image_token_count == 0:
        return inputs_embeds
    if int(image_features.shape[0]) != image_token_count:
        raise ValueError(
            "Qwen3-VL image feature count must match placeholder count: "
            f"features={int(image_features.shape[0])}, placeholders={image_token_count}."
        )
    output = inputs_embeds.clone()
    output[image_mask] = image_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    return output


def build_qwen3vl_vision_modules(
    vision_encoder_cfg: dict | None,
    *,
    hidden_size: int,
) -> tuple[nn.Module | None, nn.Linear | None]:
    """Build Qwen3-VL ViT modules for Enactive-owned understander wrappers."""

    if vision_encoder_cfg is None:
        return None, None
    vit_config = Qwen3VLVisionConfig(**vision_encoder_cfg)
    vision_encoder = prepare_qwen3_vision(Qwen3VLVisionModel(vit_config))
    vit_out_dim = int(vit_config.out_hidden_size)
    projection = None
    if vit_out_dim != int(hidden_size):
        projection = nn.Linear(vit_out_dim, int(hidden_size), bias=True)
    return vision_encoder, projection


def qwen3vl_transformer_config_from_hf_config(config_data: dict) -> dict:
    """Preserve the source dense Qwen3-VL architecture for native MoT export."""

    model_type = config_data.get("model_type")
    architectures = config_data.get("architectures") or []
    if model_type != "qwen3_vl" and not (
        model_type is None and "Qwen3VLForConditionalGeneration" in architectures
    ):
        raise ValueError(f"Expected a dense Qwen3-VL config, got model_type={model_type!r}")
    text_data = config_data.get("text_config")
    vision_data = config_data.get("vision_config")
    if not isinstance(text_data, dict) or not text_data or not isinstance(vision_data, dict) or not vision_data:
        raise ValueError("Qwen3-VL config must contain text_config and vision_config mappings")
    text_config = Qwen3VLTextConfig(**deepcopy(text_data))
    transformer_cfg = {
        name: deepcopy(getattr(text_config, name))
        for name in (
            "attention_bias", "attention_dropout", "head_dim", "hidden_size",
            "intermediate_size", "num_attention_heads", "num_hidden_layers",
            "num_key_value_heads", "rms_norm_eps", "rope_scaling", "rope_theta", "vocab_size",
        )
    }
    vision_config = deepcopy(vision_data)
    for name in ("model_type", "_name_or_path", "architectures"):
        vision_config.pop(name, None)
    transformer_cfg["vision_encoder_cfg"] = vision_config
    return transformer_cfg


def qwen3vl_text_key_to_understander(key: str, *, prefix: str = "") -> str | None:
    """Map HF Qwen3-VL language keys to an Enactive understander namespace."""

    source_bases = ("model.language_model.", "model.")
    for source_base in source_bases:
        if not key.startswith(source_base):
            continue
        tail = key[len(source_base) :]
        if tail == "embed_tokens.weight":
            return f"{prefix}embed_tokens.weight"
        if tail == "norm.weight":
            return f"{prefix}norm.weight"
        if tail.startswith("layers."):
            return f"{prefix}{tail}"
        return None
    return None


def qwen3vl_visual_key_to_understander(key: str, *, prefix: str = "") -> str | None:
    """Map HF Qwen3-VL visual keys to an Enactive understander namespace."""

    source_bases = ("model.visual.", "visual.")
    for source_base in source_bases:
        if key.startswith(source_base):
            return f"{prefix}vision_encoder.{key[len(source_base) :]}"
    return None


def qwen3vl_lm_head_key_to_understander(key: str, *, prefix: str = "") -> str | None:
    if key == "lm_head.weight":
        return f"{prefix}lm_head.weight"
    return None


def qwen3vl_key_to_understander(key: str, *, prefix: str = "") -> str | None:
    """Map HF Qwen3-VL text/vision/lm-head keys to an Enactive understander."""

    return (
        qwen3vl_text_key_to_understander(key, prefix=prefix)
        or qwen3vl_visual_key_to_understander(key, prefix=prefix)
        or qwen3vl_lm_head_key_to_understander(key, prefix=prefix)
    )


class Qwen3VLUnderstanderProvider:
    """Shared Qwen3-VL services for Enactive-owned understander modules.

    The action-flow core consumes the full HF module through ``Qwen3VLBackend``. The video/action flow core owns a
    native MoT understander wrapper but should still use the same Qwen3-VL ViT,
    visual-memory, scatter, and key-mapping rules. This provider is that shared
    boundary; it does not define any generator coupling.
    """

    def __init__(self, owner: nn.Module) -> None:
        self.owner = owner

    def init_vision_modules(
        self,
        vision_encoder_cfg: dict | None,
        *,
        hidden_size: int,
        encoder_attr: str = "vision_encoder",
        projection_attr: str = "vision_encoder_proj",
    ) -> None:
        vision_encoder, projection = build_qwen3vl_vision_modules(
            vision_encoder_cfg,
            hidden_size=hidden_size,
        )
        setattr(self.owner, encoder_attr, vision_encoder)
        setattr(self.owner, projection_attr, projection)

    def create_visual_memory_host(self, visual_memory=None):
        return Qwen3VLVisualMemoryHost(visual_memory)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        *,
        encoder_attr: str = "vision_encoder",
        projection_attr: str = "vision_encoder_proj",
    ):
        visual = getattr(self.owner, encoder_attr, None)
        if visual is None:
            raise ValueError("Qwen3-VL image features require a vision encoder.")
        image_embeds = encode_qwen3vl_image_features(visual, pixel_values, image_grid_thw)
        projection = getattr(self.owner, projection_attr, None)
        if projection is not None:
            image_embeds = projection(image_embeds)
        split_sizes = (image_grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist()
        return torch.split(image_embeds, split_sizes), []

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
    ):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    @staticmethod
    def scatter_image_features(
        *,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
        image_token_id: int,
    ) -> torch.Tensor:
        return scatter_qwen3vl_image_features(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_features,
            image_token_id=image_token_id,
        )

    @staticmethod
    def key_to_understander(key: str, *, prefix: str = "") -> str | None:
        return qwen3vl_key_to_understander(key, prefix=prefix)


class Qwen3VLVisualMemoryHost(VisualMemoryHost):
    """Qwen3-VL services consumed by generic visual-memory adapters."""

    name = "qwen3_vl"

    def native_feature_output(
        self, features: tuple[torch.Tensor, ...] | list[torch.Tensor], deepstack: list[torch.Tensor] | None,
    ) -> tuple[tuple[torch.Tensor, ...] | list[torch.Tensor], list[torch.Tensor] | None]:
        return features, deepstack

    def pooled_history_features(self, model, pixel_values_videos, video_grid_thw=None) -> list[torch.Tensor]:
        if video_grid_thw is None:
            raise ValueError("Packed visual history requires video_grid_thw")
        grid = video_grid_thw.reshape(-1, 3)
        if pixel_values_videos.ndim != 2 or not bool((grid > 0).all()):
            raise ValueError("Packed visual history requires positive [streams,3] grids and [patches,features] pixels")
        if int(grid.prod(dim=-1).sum()) != int(pixel_values_videos.shape[0]):
            raise ValueError("History grids must describe every packed visual patch exactly once")
        visual = self._get_visual_module(model)
        parameter = next(visual.parameters())
        features, _ = self.native_video_features(
            model, pixel_values_videos.to(parameter), grid.to(parameter.device),
        )
        if len(features) != grid.shape[0]:
            raise ValueError("Native video features must retain one sequence per history view")
        pooled = []
        for feature, shape in zip(features, grid.tolist(), strict=True):
            steps = int(shape[0])
            if feature.ndim != 2 or feature.shape[0] % steps:
                raise ValueError("Native video features must retain the history temporal grid")
            pooled.append(feature.reshape(steps, -1, feature.shape[-1]).mean(dim=1))
        return pooled

    def __init__(self, visual_memory=None):
        self.set_visual_memory_config(visual_memory)

    def set_visual_memory_config(self, visual_memory=None) -> None:
        self.visual_memory_config = normalize_visual_memory_config(visual_memory)
        self.temporal_config = TemporalVitConfig(
            temporal_attention_every=max(1, int(self.visual_memory_config.get("temporal_attention_every", 4))),
            temporal_causal=bool(self.visual_memory_config.get("temporal_causal", True)),
            temporal_pos_embed=str(
                self.visual_memory_config.get("temporal_pos_embed", "fixed_sinusoidal_zero_current")
            ),
            pose_dim=int(self.visual_memory_config.get("pose_dim", 4)),
            temporal_norm_attr="temporal_norm1",
            temporal_attn_mode=str(self.visual_memory_config.get("temporal_attn_mode", DEFAULT_TEMPORAL_ATTN_MODE)),
            temporal_weight_sharing=str(self.visual_memory_config.get("temporal_weight_sharing", "independent")),
            temporal_placement=str(self.visual_memory_config.get("temporal_placement", "after_spatial")),
            cross_frame_bias_start=float(self.visual_memory_config.get("cross_frame_bias_start", -10.0)),
            cross_frame_bias_hold_steps=int(self.visual_memory_config.get("cross_frame_bias_hold_steps", 1500)),
            cross_frame_bias_warmup_steps=int(self.visual_memory_config.get("cross_frame_bias_warmup_steps", 2500)),
        )
        self.temporal_ops = QwenTemporalAttentionOps()

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        if resolve_visual_memory_type(visual_memory) == "video_vit":
            align_video_processor_to_image_processor(processor, num_frames=num_frames, logger=logger)

    def trainable_markers(self, visual_memory: dict | None = None) -> dict[str, str]:
        if resolve_visual_memory_type(visual_memory) != "video_vit":
            return {}
        markers = {}
        if not self.temporal_config.shares_spatial_parameters:
            markers.update({"temporal_attn": ".temporal_attn.", "temporal_norm1": ".temporal_norm1."})
        if self.temporal_config.pose_dim > 0:
            markers["temporal_pose_proj"] = ".temporal_pose_proj."
        return markers

    def runtime_diagnostics(
        self,
        model,
        visual_memory: dict | None = None,
        *,
        global_step: int | None = None,
    ) -> dict[str, float]:
        if resolve_visual_memory_type(visual_memory) != "video_vit":
            return {}
        metrics: dict[str, float] = {}
        if self.temporal_config.temporal_attn_mode != "joint_causal_replace":
            return metrics
        if global_step is None or int(global_step) % 1000 != 0:
            return metrics

        visual = self._get_visual_module(model)
        cosines = []
        pose_norms = []
        for layer_idx, block in enumerate(getattr(visual, "blocks", [])):
            if not self.temporal_config.uses_temporal_attention(layer_idx):
                continue
            if not hasattr(block, "temporal_attn") or not hasattr(block.temporal_attn, "qkv"):
                continue
            spatial_w = block.attn.qkv.weight.detach().float().flatten()
            temporal_w = block.temporal_attn.qkv.weight.detach().float().flatten()
            cosines.append(torch.nn.functional.cosine_similarity(spatial_w, temporal_w, dim=0))
            if hasattr(block, "temporal_pose_proj"):
                pose_norms.append(block.temporal_pose_proj.weight.detach().float().norm())
        if cosines:
            metrics["video_vit_temporal_qkv_cos"] = torch.stack(cosines).mean().item()
        if pose_norms:
            metrics["video_vit_pose_proj_l2"] = torch.stack(pose_norms).mean().item()
        return metrics

    def native_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        del kwargs
        self._get_visual_module(model)
        return model.get_image_features(pixel_values, image_grid_thw)

    def native_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        del kwargs
        self._get_visual_module(model)
        return model.get_video_features(pixel_values_videos, video_grid_thw)

    @staticmethod
    def _get_visual_module(model):
        core = getattr(model, "model", model)
        visual = getattr(core, "visual", None)
        if visual is None:
            visual = getattr(model, "visual", None)
        if visual is None:
            visual = getattr(model, "vision_encoder", None)
        if visual is None:
            raise AttributeError("Qwen3-VL visual module not found on model/model.model/vision_encoder")
        return prepare_qwen3_vision(visual)

    def prepare_video_vit_model(self, model, config: dict) -> None:
        self.set_visual_memory_config(config)
        visual = self._get_visual_module(model)
        for layer_idx, block in enumerate(visual.blocks):
            ensure_temporal_modules(
                block, ops=self.temporal_ops, config=self.temporal_config,
                enabled=self.temporal_config.uses_temporal_attention(layer_idx),
            )

    def video_vit_image_features(
        self,
        model,
        pixel_values: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor] = None,
        *,
        output_mode: str,
        memory_pixels: torch.Tensor,
        memory_grid: torch.LongTensor,
        pose_delta: Optional[torch.Tensor] = None,
        frame_gaps: Optional[torch.Tensor] = None,
        global_step: Optional[int] = None,
        image_counts_per_sample: Optional[torch.Tensor] = None,
        sample_indices: Optional[torch.Tensor] = None,
        view_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del output_mode, kwargs
        if view_indices is not None and (pixel_values is None or image_grid_thw is None):
            raise ValueError("Explicit memory image mapping requires current pixel_values and image_grid_thw")
        memory_grid = memory_grid.detach().to(device="cpu")
        visual = self._get_visual_module(model)
        if memory_pixels.ndim in {5, 6}:
            # Raw history keeps one temporal slot per sampled timestamp. Repeat
            # within each native temporal patch instead of merging timestamps.
            if memory_pixels.ndim == 6:
                memory_pixels = memory_pixels.flatten(0, 1)
            count, frames, channels, height, width = memory_pixels.shape
            patch = int(visual.patch_embed.patch_size)
            temporal_patch = int(visual.patch_embed.temporal_patch_size)
            merge = int(visual.spatial_merge_size)
            grid_h, grid_w = height // patch, width // patch
            if height % (patch * merge) or width % (patch * merge):
                raise ValueError("Physical history image size must align with the native merged patch grid")
            expected_grid = torch.tensor([frames, grid_h, grid_w]).expand(count, 3)
            if not torch.equal(memory_grid.reshape(-1, 3), expected_grid):
                raise ValueError("Physical history video grid must match its raw image and timestamp dimensions")
            patches = memory_pixels.reshape(count, frames, channels, grid_h // merge, merge,
                                            patch, grid_w // merge, merge, patch)
            patches = patches.unsqueeze(3).expand(-1, -1, -1, temporal_patch, -1, -1, -1, -1, -1, -1)
            memory_pixels = patches.permute(0, 1, 4, 7, 5, 8, 2, 3, 6, 9).reshape(
                count * frames * grid_h * grid_w, channels * temporal_patch * patch * patch)
            memory_grid = expected_grid
        else:
            memory_grid = memory_grid.reshape(-1, 3)

        def align_metadata(value, view_rank):
            if value is None:
                return None
            if value.ndim == view_rank:
                value = value.flatten(0, 1)
            if value.shape[0] == memory_grid.shape[0]:
                return value
            if memory_grid.shape[0] % value.shape[0]:
                raise ValueError("Visual-history metadata must align with sampled camera sequences")
            return value.repeat_interleave(memory_grid.shape[0] // value.shape[0], dim=0)

        pose_delta = align_metadata(pose_delta, 4)
        frame_gaps = align_metadata(frame_gaps, 3)
        memory_pixels = memory_pixels.to(dtype=self._visual_input_dtype(visual))
        video_embeds, deepstack_video_embeds = self._forward_visual_with_temporal(
            visual,
            memory_pixels,
            memory_grid,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=global_step,
        )
        current_embeds = self._select_current_frame_tokens(video_embeds, memory_grid, visual.spatial_merge_size)
        current_deepstack = [
            torch.cat(
                self._select_current_frame_tokens(deepstack_embed, memory_grid, visual.spatial_merge_size),
                dim=0,
            )
            for deepstack_embed in deepstack_video_embeds
        ]

        if image_grid_thw is not None:
            if pixel_values is not None and (
                int(image_grid_thw.shape[0]) > len(current_embeds)
                or view_indices is not None or sample_indices is not None
            ):
                return self._mix_current_with_native_views(
                    model,
                    pixel_values,
                    image_grid_thw,
                    current_embeds=current_embeds,
                    current_deepstack=current_deepstack,
                    visual=visual,
                    image_counts_per_sample=image_counts_per_sample,
                    sample_indices=sample_indices,
                    view_indices=view_indices,
                )
            expected_sizes = (image_grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist()
            actual_sizes = [int(t.shape[0]) for t in current_embeds]
            if expected_sizes != actual_sizes:
                raise ValueError(
                    "video_vit current-only token count does not match current image placeholders: "
                    f"image_grid_thw sizes={expected_sizes}, memory-video current sizes={actual_sizes}. "
                    "The current frame image processor and memory video processor must use the same spatial grid."
                )

        return current_embeds, current_deepstack

    def _mix_current_with_native_views(
        self,
        model,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor,
        *,
        current_embeds: list[torch.Tensor],
        current_deepstack: list[torch.Tensor],
        visual,
        image_counts_per_sample: Optional[torch.Tensor] = None,
        sample_indices: Optional[torch.Tensor] = None,
        view_indices: Optional[torch.Tensor] = None,
    ):
        """Replace mapped current images, retaining the other native views."""

        image_indices = memory_image_indices(
            image_count=int(image_grid_thw.shape[0]),
            memory_count=len(current_embeds),
            memory_views=int(view_indices.shape[-1]) if view_indices is not None and view_indices.ndim else 1,
            image_counts_per_sample=image_counts_per_sample,
            sample_indices=sample_indices,
            view_indices=view_indices,
        )

        if len(image_indices) == int(image_grid_thw.shape[0]):
            # Every view already has memory features; avoid a second native ViT
            # pass just to permute them into placeholder order.
            native_sizes = (image_grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist()
            native_embeds = [None] * len(image_indices)
            native_deepstack = [torch.empty_like(layer) for layer in current_deepstack]
        else:
            native_embeds, native_deepstack = self.native_image_features(model, pixel_values, image_grid_thw)
            native_embeds = list(native_embeds)
            native_sizes = [int(t.shape[0]) for t in native_embeds]
        expected_sizes = [native_sizes[idx] for idx in image_indices]
        actual_sizes = [int(t.shape[0]) for t in current_embeds]
        if expected_sizes != actual_sizes:
            raise ValueError(
                "video_vit current token count does not match selected image placeholders: "
                f"image sizes={expected_sizes}, video_vit sizes={actual_sizes}. "
                "The current image processor and memory video processor must share a spatial grid."
            )

        for sample_idx, image_idx in enumerate(image_indices):
            native_embeds[image_idx] = current_embeds[sample_idx]

        if not native_deepstack or not current_deepstack:
            return native_embeds, native_deepstack

        image_offsets = [0]
        for size in native_sizes:
            image_offsets.append(image_offsets[-1] + int(size))
        current_offsets = [0]
        for size in actual_sizes:
            current_offsets.append(current_offsets[-1] + int(size))

        mixed_deepstack = []
        for native_layer, current_layer in zip(native_deepstack, current_deepstack, strict=True):
            mixed_layer = native_layer.clone()
            for sample_idx, image_idx in enumerate(image_indices):
                dst_start, dst_end = image_offsets[image_idx], image_offsets[image_idx + 1]
                src_start, src_end = current_offsets[sample_idx], current_offsets[sample_idx + 1]
                mixed_layer[dst_start:dst_end] = current_layer[src_start:src_end]
            mixed_deepstack.append(mixed_layer)
        return native_embeds, mixed_deepstack

    def video_vit_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: Optional[torch.LongTensor] = None,
        *,
        output_mode: str,
        pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        global_step: Optional[int] = None,
        **kwargs,
    ):
        del output_mode, kwargs
        if video_grid_thw is None:
            raise ValueError("video_vit requires video_grid_thw to group temporal patches")
        if self.temporal_config.pose_dim == 0 and pose_delta is not None:
            raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")
        video_grid_thw = video_grid_thw.detach().to(device="cpu")
        if int(video_grid_thw[:, 0].max().item()) <= 1:
            return self.native_video_features(model, pixel_values_videos, video_grid_thw)

        visual = self._get_visual_module(model)
        pixel_values_videos = pixel_values_videos.to(dtype=self._visual_input_dtype(visual))
        video_embeds, deepstack_video_embeds = self._forward_visual_with_temporal(
            visual,
            pixel_values_videos,
            video_grid_thw,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=global_step,
        )
        split_sizes = (video_grid_thw.prod(-1) // visual.spatial_merge_size**2).tolist()
        video_embeds = torch.split(video_embeds, split_sizes)
        return video_embeds, deepstack_video_embeds

    @staticmethod
    def _select_current_frame_tokens(
        embeds: torch.Tensor,
        grid_thw: torch.LongTensor,
        spatial_merge_size: int,
    ) -> list[torch.Tensor]:
        selected = []
        offset = 0
        merge_unit = int(spatial_merge_size) ** 2
        for num_frames_t, height_t, width_t in grid_thw.tolist():
            num_frames = int(num_frames_t)
            height = int(height_t)
            width = int(width_t)
            tokens_per_frame = height * width // merge_unit
            sample_len = num_frames * tokens_per_frame
            start = offset + max(num_frames - 1, 0) * tokens_per_frame
            selected.append(embeds[start : start + tokens_per_frame])
            offset += sample_len
        return selected

    def _forward_visual_with_temporal(
        self,
        visual,
        pixel_values: torch.Tensor,
        grid_thw: torch.LongTensor,
        pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        global_step: Optional[int] = None,
    ):
        if self.temporal_config.pose_dim == 0 and pose_delta is not None:
            raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")
        layout = VisionLayout.prepare(grid_thw, pixel_values.device)
        hidden_states, position_embeddings = vision_embeddings(visual, pixel_values, layout)
        # Constants belong to this forward and its checkpoint replay only.
        temporal_masks = {}
        grid_thw = layout.grid
        cu_seqlens = layout.cu_seqlens

        has_temporal_history = int(grid_thw[:, 0].max()) > 1
        deepstack_feature_lists = []
        deepstack_indexes = list(getattr(visual, "deepstack_visual_indexes", []))
        for layer_idx, block in enumerate(visual.blocks):
            temporal = self.temporal_config.uses_temporal_attention(layer_idx)
            replaces_spatial = temporal and self.temporal_config.replaces_spatial_attention and has_temporal_history
            before_spatial = self.temporal_config.temporal_placement == "before_spatial"
            if temporal:
                # Bind this layer's inputs so checkpoint backward cannot capture
                # a later block; both residual topologies use the same primitive.
                temporal_forward = partial(
                    apply_temporal_replace_block if replaces_spatial else apply_temporal_attention,
                    block,
                    grid_thw=grid_thw,
                    ops=self.temporal_ops,
                    config=self.temporal_config,
                    pose_delta=pose_delta,
                    frame_gaps=frame_gaps,
                    global_step=global_step,
                    position_embeddings=position_embeddings,
                    mask_cache=temporal_masks,
                )
            if replaces_spatial:
                # Replacement bypasses GradientCheckpointingLayer.__call__.
                if block.training and block.gradient_checkpointing:
                    hidden_states = block._gradient_checkpointing_func(temporal_forward, hidden_states)
                else:
                    hidden_states = temporal_forward(hidden_states)
            else:
                if temporal and before_spatial:
                    hidden_states = temporal_forward(hidden_states)
                hidden_states = block(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                    sequence_lengths=layout.lengths,
                    max_seqlen=layout.max_seqlen,
                )
                if temporal and not before_spatial:
                    hidden_states = temporal_forward(hidden_states)
            if layer_idx in deepstack_indexes:
                merger_idx = deepstack_indexes.index(layer_idx)
                deepstack_feature = visual.deepstack_merger_list[merger_idx](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = visual.merger(hidden_states)
        return hidden_states, deepstack_feature_lists

    @staticmethod
    def _visual_input_dtype(visual) -> torch.dtype:
        patch_embed = getattr(visual, "patch_embed", None)
        projection = getattr(patch_embed, "proj", None)
        weight = getattr(projection, "weight", None)
        if isinstance(weight, torch.Tensor):
            return weight.dtype
        base_layer = getattr(projection, "base_layer", None)
        base_weight = getattr(base_layer, "weight", None)
        if isinstance(base_weight, torch.Tensor):
            return base_weight.dtype
        dtype = getattr(visual, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return torch.float32


def checked_visual_placeholder_mask(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    features: torch.Tensor,
    *,
    token_id: int,
    modality: str,
) -> torch.Tensor:
    """Check element counts without gathering the embedding values being counted."""
    token_mask = input_ids == token_id
    token_count = int(token_mask.sum().item())
    if token_count * inputs_embeds.shape[-1] != features.numel():
        raise ValueError(
            f"{modality} features and {modality.lower()} tokens do not match: "
            f"tokens: {token_count}, features {features.shape[0]}"
        )
    return token_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)



class Qwen3VLUndContextBuilder(UnderstanderContextBuilder):
    """Build Qwen3-VL understanding inputs without running the text stack."""

    def video_metadata_rows(self, input_ids: torch.Tensor) -> tuple[tuple[int, bool], ...]:
        """Map each prompt video to its sample and separate current-image presence."""
        config = unwrap_vlm_model(self._vlm_model).config
        has_image = input_ids.eq(config.image_token_id).any(dim=-1).tolist()
        has_video = input_ids.eq(config.video_token_id).any(dim=-1).tolist()
        return tuple((index, has_image[index]) for index, video in enumerate(has_video) if video)

    def build(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        visual_memory_pixel_values_videos: Optional[torch.Tensor] = None,
        visual_memory_video_grid_thw: Optional[torch.LongTensor] = None,
        visual_memory_pose_delta: Optional[torch.Tensor] = None,
        visual_memory_frame_gaps: Optional[torch.Tensor] = None,
        visual_memory_global_step: Optional[int] = None,
        visual_memory_image_counts_per_sample: Optional[torch.Tensor] = None,
        visual_memory_sample_indices: Optional[torch.Tensor] = None,
        visual_memory_view_indices: Optional[torch.Tensor] = None,
        geometry_inputs_embeds: Optional[torch.Tensor] = None,
        geometry_attention_mask: Optional[torch.Tensor] = None,
        geometry_token_type_ids: Optional[torch.Tensor] = None,
        geometry_token_spans: Optional[torch.Tensor] = None,
        geometry_mark_as_visual: bool = False,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> BatchFeature:
        del geometry_token_type_ids
        model = unwrap_vlm_model(self._vlm_model)
        core_model = getattr(model, "model", model)

        inputs_embeds = model.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None
        deepstack_image_embeds = None
        deepstack_video_embeds = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.visual_memory.get_image_features(
                model,
                pixel_values,
                image_grid_thw,
                visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
                visual_memory_video_grid_thw=visual_memory_video_grid_thw,
                visual_memory_pose_delta=visual_memory_pose_delta,
                visual_memory_frame_gaps=visual_memory_frame_gaps,
                visual_memory_global_step=visual_memory_global_step,
                visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
                visual_memory_sample_indices=visual_memory_sample_indices,
                visual_memory_view_indices=visual_memory_view_indices,
            )
            # Run33c: per-sample modality dropout on video_vit current-image
            # features. Both the placeholder-level image tokens and the
            # per-layer DeepStack injection are masked, so dropped samples
            # carry no video_vit signal into Qwen3-VL. Forces action-flow generation to ground
            # on VGGT registers + text + hist_action when dropped.
            drop_prob = float(self.visual_memory_config.get("current_dropout_prob", 0.0))
            if drop_prob > 0.0 and model.training and isinstance(image_embeds, (list, tuple)) and len(image_embeds) > 0:
                drop_device = image_embeds[0].device
                front_image_indices = list(range(len(image_embeds)))
                mapped_views = 1
                if visual_memory_view_indices is not None:
                    mapped_views = int(visual_memory_view_indices.shape[-1])
                    front_image_indices = memory_image_indices(
                        image_count=len(image_embeds),
                        memory_count=int(visual_memory_video_grid_thw.shape[0]),
                        memory_views=mapped_views,
                        image_counts_per_sample=visual_memory_image_counts_per_sample,
                        sample_indices=visual_memory_sample_indices,
                        view_indices=visual_memory_view_indices,
                    )
                elif visual_memory_image_counts_per_sample is not None:
                    counts = [int(v) for v in visual_memory_image_counts_per_sample.detach().cpu().tolist()]
                    if len(counts) > 0 and sum(counts) == len(image_embeds):
                        front_image_indices = []
                        offsets = [0]
                        for count in counts:
                            offsets.append(offsets[-1] + count)
                        if visual_memory_sample_indices is None:
                            selected_indices = list(range(len(counts)))
                        else:
                            selected_indices = [int(v) for v in visual_memory_sample_indices.detach().cpu().tolist()]
                        for sample_idx in selected_indices:
                            if 0 <= sample_idx < len(counts) and counts[sample_idx] > 0:
                                front_image_indices.append(offsets[sample_idx])
                elif visual_memory_video_grid_thw is not None:
                    memory_samples = int(visual_memory_video_grid_thw.shape[0])
                    if memory_samples > 0 and len(image_embeds) % memory_samples == 0:
                        views_per_sample = len(image_embeds) // memory_samples
                        front_image_indices = [i * views_per_sample for i in range(memory_samples)]
                drop_mask = torch.zeros(len(image_embeds), device=drop_device, dtype=torch.bool)
                front_drop_mask = (
                    torch.rand(len(front_image_indices) // mapped_views, device=drop_device) < drop_prob
                ).repeat_interleave(mapped_views)
                for image_idx, should_drop in zip(front_image_indices, front_drop_mask, strict=True):
                    drop_mask[image_idx] = should_drop
                if bool(drop_mask.any()):
                    if getattr(self, "_run33c_drop_logged", 0) < 10:
                        rank0_print(
                            f"[run33c-videovit-drop] dropped_front={int(front_drop_mask.sum().item())}/{len(front_image_indices)} prob={drop_prob}"
                        )
                        self._run33c_drop_logged = getattr(self, "_run33c_drop_logged", 0) + 1
                    sample_sizes = [int(e.shape[0]) for e in image_embeds]
                    offsets = [0]
                    for sz in sample_sizes:
                        offsets.append(offsets[-1] + sz)
                    total_tokens = offsets[-1]
                    image_embeds = [
                        torch.zeros_like(e) if bool(drop_mask[i]) else e for i, e in enumerate(image_embeds)
                    ]
                    if isinstance(deepstack_image_embeds, (list, tuple)) and len(deepstack_image_embeds) > 0:
                        first_layer = deepstack_image_embeds[0]
                        if isinstance(first_layer, torch.Tensor) and int(first_layer.shape[0]) == total_tokens:
                            keep_mask = torch.ones(total_tokens, 1, device=first_layer.device, dtype=first_layer.dtype)
                            for i, dropped in enumerate(drop_mask.tolist()):
                                if dropped:
                                    keep_mask[offsets[i] : offsets[i + 1]] = 0
                            deepstack_image_embeds = [
                                layer_t * keep_mask if isinstance(layer_t, torch.Tensor) else layer_t
                                for layer_t in deepstack_image_embeds
                            ]
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask = checked_visual_placeholder_mask(
                input_ids, inputs_embeds, image_embeds,
                token_id=core_model.config.image_token_id, modality="Image",
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.visual_memory.get_video_features(
                model,
                pixel_values_videos,
                video_grid_thw,
                video_metadata_rows=(self.video_metadata_rows(input_ids)
                    if visual_memory_pose_delta is not None or visual_memory_frame_gaps is not None else None),
                visual_memory_pose_delta=visual_memory_pose_delta,
                visual_memory_frame_gaps=visual_memory_frame_gaps,
                visual_memory_global_step=visual_memory_global_step,
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            video_mask = checked_visual_placeholder_mask(
                input_ids, inputs_embeds, video_embeds,
                token_id=core_model.config.video_token_id, modality="Video",
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None

        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds, strict=True):
                embed_joint = img_embed.new_zeros((int(visual_pos_masks.sum().item()), img_embed.shape[-1]))
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            visual_pos_masks = image_mask[..., 0]
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            visual_pos_masks = video_mask[..., 0]
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            rope_attention_mask = attention_mask
            if rope_attention_mask is None:
                rope_attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
            position_ids, _ = core_model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=rope_attention_mask,
            )

        if attention_mask is None:
            und_pad_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        else:
            und_pad_mask = attention_mask.to(dtype=torch.bool, device=input_ids.device)
        deepstack_visual_pos_masks = visual_pos_masks
        geometry_token_count = int(geometry_inputs_embeds.shape[1]) if geometry_inputs_embeds is not None else 0
        inputs_embeds, position_ids, und_pad_mask, visual_pos_masks = self.append_geometry_tokens(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            und_pad_mask=und_pad_mask,
            visual_pos_masks=visual_pos_masks,
            geometry_inputs_embeds=geometry_inputs_embeds,
            geometry_attention_mask=geometry_attention_mask,
            geometry_token_spans=geometry_token_spans,
            geometry_mark_as_visual=geometry_mark_as_visual,
        )
        if bool(geometry_mark_as_visual) and deepstack_visual_pos_masks is not None and geometry_token_count > 0:
            deepstack_visual_pos_masks = self.align_mask_for_geometry_tokens(
                sequence_mask=deepstack_visual_pos_masks,
                geometry_token_spans=geometry_token_spans,
                geometry_token_count=geometry_token_count,
                fill_value=False,
            )
        else:
            deepstack_visual_pos_masks = visual_pos_masks

        return BatchFeature(
            {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "und_pad_mask": und_pad_mask,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_pos_masks": deepstack_visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
            }
        )


class Qwen3VLDecoderAdapter(LayerAlignedDecoderAdapter):
    """Qwen3-VL layer-aligned decoder contract."""

    name = "qwen3_vl"
    q_norm_path = "self_attn.q_norm"
    k_norm_path = "self_attn.k_norm"
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)
    # Route und/gen through layer.__call__ so FSDP unshard hooks fire.
    supports_fsdp_layer_forward = True


class Qwen3VLBackend(VLMBackend):
    name = "qwen3_vl"
    attention_projection_size_may_differ = True
    cpu_input_names = frozenset({
        "image_grid_thw", "video_grid_thw", "visual_memory_video_grid_thw",
        "visual_memory_image_counts_per_sample", "visual_memory_sample_indices",
        "visual_memory_view_indices",
    })
    model_cls = Qwen3VLModelClass
    processor_cls = AutoProcessor
    und_context_builder_cls = Qwen3VLUndContextBuilder
    layer_aligned_decoder_adapter_cls = Qwen3VLDecoderAdapter
    visual_memory_host_cls = Qwen3VLVisualMemoryHost
    default_attn_implementation = "flash_attention_2"
    default_hidden_size = 2048
    default_num_layers = 28
    default_num_heads = 16

    def prepare_cpu_training_layout(self, model, inputs: dict) -> dict:
        if inputs.get("position_ids") is not None or inputs.get("input_ids") is None:
            return {}
        names = ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw")
        layout = {name: inputs.get(name) for name in names}
        # Already-prepared device inputs retain the context builder's own path.
        if any(value is not None and value.device.type != "cpu" for value in layout.values()):
            return {}
        if layout["attention_mask"] is None:
            layout["attention_mask"] = torch.ones_like(layout["input_ids"], dtype=torch.long)
        model = unwrap_vlm_model(model)
        core_model = getattr(model, "model", model)
        position_ids, _ = core_model.get_rope_index(**layout)
        return {"position_ids": position_ids}


    def load_model(self, *args, **kwargs):
        model = super().load_model(*args, **kwargs)
        Qwen3VLVisualMemoryHost._get_visual_module(model)
        return model


    def load_model_from_config(self, config):
        model, dtype = super().load_model_from_config(config)
        Qwen3VLVisualMemoryHost._get_visual_module(model)
        return model, dtype


    def generation_kwargs(self, **kwargs) -> dict:
        allowed = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "video_grid_thw",
            "pixel_values_videos",
        )
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}
