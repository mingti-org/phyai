from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Optional

import torch
import torch.nn as nn

from enactive.core.config.visual_memory import resolve_visual_memory_type
from enactive.modeling.components.visual_memory.temporal_vit import (
    DEFAULT_TEMPORAL_ATTN_MODE,
    TemporalVitConfig,
    apply_temporal_attention,
    apply_temporal_replace_block,
    build_block_causal_additive_mask,
    TemporalMaskCache,
    ensure_temporal_modules,
)


def memory_image_indices(
    *,
    image_count: int,
    memory_count: int,
    memory_views: int = 1,
    image_counts_per_sample: torch.Tensor | None = None,
    sample_indices: torch.Tensor | None = None,
    view_indices: torch.Tensor | None = None,
) -> list[int]:
    """Map sample-major memory streams to current-image placeholder indices.

    View indices are relative to each sample, either shared ``[V]`` or
    explicit ``[M,V]``; sample indices optionally select M from a larger batch.
    Without a map, the existing first-view and ordered all-view paths remain.
    """
    if view_indices is not None:
        if view_indices.ndim not in {1, 2} or view_indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("visual_memory_view_indices must be integer [V] or [M,V]")
        if int(view_indices.shape[-1]) != memory_views:
            raise ValueError("visual_memory_view_indices must match the memory tensor view count")
    if memory_views <= 0 or memory_count <= 0 or memory_count % memory_views:
        raise ValueError("Memory image count must be a positive multiple of the selected view count")
    memory_samples = memory_count // memory_views
    if sample_indices is None:
        samples = list(range(memory_samples))
    else:
        if sample_indices.ndim != 1 or sample_indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("visual_memory_sample_indices must be integer [M]")
        samples = sample_indices.detach().cpu().tolist()
        if len(samples) != memory_samples:
            raise ValueError("visual_memory_sample_indices must match memory batch size")
    if image_counts_per_sample is not None:
        if image_counts_per_sample.ndim != 1:
            raise ValueError("visual_memory_image_counts_per_sample must be [B]")
        counts = [int(value) for value in image_counts_per_sample.detach().cpu().tolist()]
        if any(count < 1 for count in counts) or sum(counts) != image_count:
            raise ValueError("visual_memory_image_counts_per_sample must match current image placeholders")
        if sample_indices is None and len(counts) != memory_samples:
            raise ValueError("A partial memory batch requires visual_memory_sample_indices")
    else:
        if sample_indices is not None:
            raise ValueError("visual_memory_sample_indices requires image_counts_per_sample")
        if image_count % memory_samples:
            raise ValueError("Current image count must be a multiple of memory batch size")
        counts = [image_count // memory_samples] * memory_samples
    if any(sample < 0 or sample >= len(counts) for sample in samples):
        raise ValueError("visual_memory_sample_indices are outside the current image batch")
    if view_indices is None:
        views = [list(range(memory_views)) for _ in samples]
    else:
        views = view_indices.detach().cpu().tolist()
        if view_indices.ndim == 1:
            views = [views for _ in samples]
        if len(views) != memory_samples:
            raise ValueError("visual_memory_view_indices must match memory batch size")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    indices = []
    for sample, selected_views in zip(samples, views, strict=True):
        if any(view < 0 or view >= counts[sample] for view in selected_views):
            raise ValueError("visual_memory_view_indices are outside the current sample image views")
        indices.extend(offsets[sample] + view for view in selected_views)
    if len(set(indices)) != len(indices):
        raise ValueError("Memory views must map to distinct current image placeholders")
    return indices


def _sequence_block_forward(block, *args, sequence_temporal=None, temporal_position=None, **kwargs):
    spatial = block._enactive_sequence_spatial_forward
    if sequence_temporal is None:
        return spatial(*args, **kwargs)
    hidden, = args
    if temporal_position == "replace":
        return sequence_temporal(block, hidden)
    if temporal_position == "before_spatial":
        hidden = sequence_temporal(block, hidden)
    output = spatial(hidden, **kwargs)
    if temporal_position == "before_spatial":
        return output
    if isinstance(output, tuple):
        return (sequence_temporal(block, output[0]), *output[1:])
    return sequence_temporal(block, output)


def _prepare_sequence_block_forward(block):
    if hasattr(block, "_enactive_sequence_spatial_forward"):
        return
    target = "_old_forward" if hasattr(block, "_hf_hook") else "forward"
    block._enactive_sequence_spatial_forward = getattr(block, target)
    setattr(block, target, MethodType(_sequence_block_forward, block))


class SequenceVideoAttentionOps:
    """Temporal op adapter for sequence-shaped ViTs.

    This covers SigLIP/CLIP-style vision towers whose per-image hidden states
    are shaped ``[B, patches, dim]`` and whose attention modules accept a
    standard sequence tensor. It is not used by Qwen3-VL's packed grid_thw
    visual stream.
    """

    def attention_module(self, block: nn.Module) -> nn.Module:
        for attr in ("self_attn", "attention"):
            module = getattr(block, attr, None)
            if module is not None:
                return module
        raise AttributeError("sequence video_vit block does not expose self_attn/attention")

    def norm_module(self, block: nn.Module) -> nn.Module:
        for attr in ("layer_norm1", "input_layernorm", "layernorm_before"):
            module = getattr(block, attr, None)
            if module is not None:
                return module
        raise AttributeError("sequence video_vit block does not expose a supported pre-attention norm")

    def hidden_dim(self, block: nn.Module) -> int:
        attn = self.attention_module(block)
        for attr in ("out_proj", "o_proj"):
            proj = getattr(attn, attr, None)
            if proj is not None and hasattr(proj, "out_features"):
                return int(proj.out_features)
        return int(self.norm_module(block).weight.shape[-1])

    def feed_forward(self, block: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return block.mlp(block.layer_norm2(hidden_states))

    def reference_tensor(self, block: nn.Module) -> torch.Tensor:
        return next(self.attention_module(block).parameters())

    @staticmethod
    def _call_attention(attn: nn.Module, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]):
        attn_config = getattr(attn, "config", None)
        if attn_config is not None and getattr(attn_config, "_attn_implementation", None) is None:
            # Some smoke/minimal SigLIP configs leave this private HF field
            # unset. Loaded checkpoints normally populate it, but temporal_attn
            # is a deepcopy, so default the temporal copy to the safest path.
            attn_config._attn_implementation = "eager"
        try:
            out = attn(hidden_states, attention_mask=attention_mask, output_attentions=False)
        except TypeError:
            try:
                out = attn(hidden_states, attention_mask=attention_mask)
            except TypeError:
                if attention_mask is not None:
                    raise ValueError("sequence video_vit attention must support the configured causal mask")
                out = attn(hidden_states)
        if isinstance(out, tuple):
            return out[0]
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out

    def forward(
        self,
        attn: nn.Module,
        normed_states: torch.Tensor,
        *,
        num_frames: int,
        spatial_tokens: int,
        causal: bool,
    ) -> torch.Tensor:
        dim = normed_states.shape[-1]
        temporal_input = normed_states.reshape(num_frames, spatial_tokens, dim).permute(1, 0, 2)

        attention_mask = None
        if causal:
            blocked = torch.ones((num_frames, num_frames), device=normed_states.device, dtype=torch.bool).triu(1)
            attention_mask = torch.zeros(
                (spatial_tokens, 1, num_frames, num_frames),
                device=normed_states.device,
                dtype=normed_states.dtype,
            )
            attention_mask = attention_mask.masked_fill(
                blocked[None, None, :, :],
                torch.finfo(normed_states.dtype).min,
            )
            num_heads = int(getattr(attn, "num_heads", getattr(attn, "num_attention_heads", 1)))
            attention_mask = attention_mask.repeat(1, num_heads, 1, 1)

        temporal_out = self._call_attention(attn, temporal_input, attention_mask)
        return temporal_out.permute(1, 0, 2).reshape(num_frames * spatial_tokens, dim)

    def joint_forward(
        self,
        attn: nn.Module,
        normed_states: torch.Tensor,
        *,
        num_frames: int,
        spatial_tokens: int,
        causal: bool,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cross_frame_bias: float = 0.0,
        mask_cache: TemporalMaskCache | None = None,
    ) -> torch.Tensor:
        if position_embeddings is not None:
            raise ValueError("Sequence temporal attention does not consume packed vision rotary embeddings")
        key = (num_frames, spatial_tokens, normed_states.device, normed_states.dtype, causal, cross_frame_bias)
        attention_mask = mask_cache.get(key) if mask_cache is not None else None
        if attention_mask is None:
            attention_mask = build_block_causal_additive_mask(
                num_frames=num_frames,
                spatial_tokens=spatial_tokens,
                device=normed_states.device,
                dtype=normed_states.dtype,
                causal=causal,
                cross_frame_bias=cross_frame_bias,
            )[None, None]
            if mask_cache is not None:
                mask_cache[key] = attention_mask
        num_heads = int(getattr(attn, "num_heads", getattr(attn, "num_attention_heads", 1)))
        attention_mask = attention_mask.expand(1, num_heads, -1, -1)
        return self._call_attention(attn, normed_states.unsqueeze(0), attention_mask).squeeze(0)


class SequenceVideoVitMixin:
    """Reusable video_vit flow for sequence-shaped ViTs.

    This covers SigLIP/CLIP/PaliGemma-style towers whose hidden states are
    shaped ``[B*T, patches, dim]``. A backend only needs to implement:

    - ``get_sequence_vision_tower(model)``
    - ``project_sequence_vision_features(model, current_hidden)``

    Override ``sequence_vision_layer_paths`` or ``forward_sequence_vision_tower``
    only when the HF vision tower has a non-standard layout.
    """

    def native_feature_output(self, features: list[torch.Tensor], deepstack: list[torch.Tensor] | None) -> torch.Tensor:
        if deepstack is not None:
            raise ValueError("Sequence vision encoders do not consume DeepStack features")
        return torch.cat(features, dim=0)

    def pooled_history_features(self, model, pixel_values_videos, video_grid_thw=None) -> list[torch.Tensor]:
        pixels = pixel_values_videos
        if pixels.ndim == 6:
            pixels = pixels.flatten(0, 1)
        if pixels.ndim == 5:
            lengths = [int(pixels.shape[1])] * int(pixels.shape[0])
            pixels = pixels.flatten(0, 1)
        elif pixels.ndim == 4:
            lengths = (
                [int(row[0]) for row in video_grid_thw.reshape(-1, 3).tolist()]
                if video_grid_thw is not None else [int(pixels.shape[0])]
            )
        else:
            raise ValueError("History images must be [T,C,H,W], [B,T,C,H,W], or [B,V,T,C,H,W]")
        if any(length <= 0 for length in lengths) or sum(lengths) != int(pixels.shape[0]):
            raise ValueError("History temporal lengths must match the actual image frames")
        if video_grid_thw is not None and [int(row[0]) for row in video_grid_thw.reshape(-1, 3).tolist()] != lengths:
            raise ValueError("History grids must retain the sample/view/frame axes of the image tensor")
        tower = self.get_sequence_vision_tower(model)
        parameter = next(tower.parameters())
        features, _ = self.native_image_features(model, pixels.to(parameter))
        features = torch.cat(list(features), dim=0)
        if features.ndim != 3 or features.shape[0] != pixels.shape[0]:
            raise ValueError("Native image features must retain one patch sequence per history frame")
        return list(features.mean(dim=1).split(lengths))

    temporal_norm_attr = "temporal_norm"
    supports_prompt_video_placeholders = False
    sequence_vision_layer_paths = (
        "vision_model.encoder.layers",
        "encoder.layers",
        "layers",
    )

    def _build_sequence_temporal_config(self, visual_memory_config: dict) -> TemporalVitConfig:
        return TemporalVitConfig(
            temporal_attention_every=max(1, int(visual_memory_config.get("temporal_attention_every", 4))),
            temporal_causal=bool(visual_memory_config.get("temporal_causal", True)),
            temporal_pos_embed=str(visual_memory_config.get("temporal_pos_embed", "fixed_sinusoidal_zero_current")),
            pose_dim=int(visual_memory_config.get("pose_dim", 4)),
            temporal_norm_attr=str(self.temporal_norm_attr),
            temporal_attn_mode=str(visual_memory_config.get("temporal_attn_mode", DEFAULT_TEMPORAL_ATTN_MODE)),
            temporal_weight_sharing=str(visual_memory_config.get("temporal_weight_sharing", "independent")),
            temporal_placement=str(visual_memory_config.get("temporal_placement", "after_spatial")),
            cross_frame_bias_start=float(visual_memory_config.get("cross_frame_bias_start", -10.0)),
            cross_frame_bias_hold_steps=int(visual_memory_config.get("cross_frame_bias_hold_steps", 1500)),
            cross_frame_bias_warmup_steps=int(visual_memory_config.get("cross_frame_bias_warmup_steps", 2500)),
        )

    def configure_sequence_temporal_vit(self, visual_memory_config: dict) -> None:
        self.temporal_config = self._build_sequence_temporal_config(visual_memory_config)
        self.temporal_ops = SequenceVideoAttentionOps()

    def trainable_markers(self, visual_memory: dict | None = None) -> dict[str, str]:
        if resolve_visual_memory_type(visual_memory) != "video_vit":
            return {}
        markers = {}
        if not self.temporal_config.shares_spatial_parameters:
            markers.update({
                "temporal_attn": ".temporal_attn.",
                self.temporal_norm_attr: f".{self.temporal_norm_attr}.",
            })
        if self.temporal_config.pose_dim > 0:
            markers["temporal_pose_proj"] = ".temporal_pose_proj."
        return markers

    def prepare_video_vit_model(self, model, config: dict) -> None:
        self.set_visual_memory_config(config)
        if resolve_visual_memory_type(self.visual_memory_config) != "video_vit":
            return
        self.prepare_sequence_video_vit_model(model)

    def get_sequence_vision_tower(self, model):  # pragma: no cover - backend hook
        raise NotImplementedError

    def project_sequence_vision_features(self, model, current_hidden: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def sequence_vision_layers(self, vision_tower) -> list[nn.Module]:
        for path in self.sequence_vision_layer_paths:
            obj = vision_tower
            ok = True
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok:
                return list(obj)
        raise AttributeError("Could not find sequence vision transformer layers.")

    def prepare_sequence_video_vit_model(self, model) -> None:
        vision_tower = self.get_sequence_vision_tower(model)
        for layer_idx, block in enumerate(self.sequence_vision_layers(vision_tower)):
            enabled = self.temporal_config.uses_temporal_attention(layer_idx)
            ensure_temporal_modules(
                block, ops=self.temporal_ops, config=self.temporal_config,
                enabled=enabled,
            )
            if enabled:
                _prepare_sequence_block_forward(block)

    def apply_sequence_temporal_attention(
        self,
        block,
        hidden: torch.Tensor,
        *,
        batch_size: int,
        num_frames: int,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        global_step: int | None = None,
    ) -> torch.Tensor:
        if self.temporal_config.pose_dim == 0 and pose_delta is not None:
            raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")
        if num_frames <= 1:
            return hidden
        if hidden.ndim != 3:
            raise ValueError(f"sequence video_vit expects [B*T, P, D], got {tuple(hidden.shape)}")
        if hidden.shape[0] != batch_size * num_frames:
            raise ValueError(
                "sequence video_vit batch/time mismatch: "
                f"hidden.shape[0]={hidden.shape[0]}, batch_size={batch_size}, num_frames={num_frames}"
            )

        patches = int(hidden.shape[1])
        dim = int(hidden.shape[2])
        grid_thw = torch.empty((int(batch_size), 3), device=hidden.device, dtype=torch.long)
        grid_thw[:, 0] = int(num_frames)
        grid_thw[:, 1] = 1
        grid_thw[:, 2] = patches

        if pose_delta is not None and pose_delta.ndim == 2:
            pose_delta = pose_delta.unsqueeze(0)
        if frame_gaps is not None and frame_gaps.ndim == 1:
            frame_gaps = frame_gaps.unsqueeze(0)

        flat = hidden.reshape(batch_size * num_frames * patches, dim)
        apply_temporal = (
            apply_temporal_replace_block if self.temporal_config.replaces_spatial_attention
            else apply_temporal_attention
        )
        flat = apply_temporal(
            block,
            flat,
            grid_thw,
            ops=self.temporal_ops,
            config=self.temporal_config,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=global_step,
        )
        return flat.reshape(batch_size * num_frames, patches, dim)

    def forward_sequence_vision_tower(
        self,
        vision_tower,
        pixel_values: torch.Tensor,
        *,
        batch_size: int,
        num_frames: int,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        global_step: int | None = None,
    ) -> torch.Tensor:
        if self.temporal_config.pose_dim == 0 and pose_delta is not None:
            raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")
        vision_model = getattr(vision_tower, "vision_model", None)
        temporal_forward = partial(
            self.apply_sequence_temporal_attention, batch_size=batch_size, num_frames=num_frames,
            pose_delta=pose_delta, frame_gaps=frame_gaps, global_step=global_step,
        )
        if vision_model is None:
            if (self.temporal_config.temporal_placement == "before_spatial"
                    or self.temporal_config.replaces_spatial_attention):
                raise ValueError("Temporal replacement or before_spatial requires an interleaved vision tower implementation")
            image_outputs = vision_tower(pixel_values)
            hidden = image_outputs.last_hidden_state
            for layer_idx, block in enumerate(self.sequence_vision_layers(vision_tower)):
                if num_frames > 1 and self.temporal_config.uses_temporal_attention(layer_idx):
                    hidden = block(hidden, sequence_temporal=temporal_forward, temporal_position="replace")
            return hidden

        hidden = vision_model.embeddings(pixel_values)
        for layer_idx, block in enumerate(self.sequence_vision_layers(vision_tower)):
            options = {}
            if num_frames > 1 and self.temporal_config.uses_temporal_attention(layer_idx):
                position = "replace" if self.temporal_config.replaces_spatial_attention else self.temporal_config.temporal_placement
                options.update(sequence_temporal=temporal_forward, temporal_position=position)
            try:
                hidden = block(hidden, attention_mask=None, **options)
            except TypeError:
                hidden = block(hidden, **options)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
        if hasattr(vision_model, "post_layernorm"):
            hidden = vision_model.post_layernorm(hidden)
        return hidden

    def current_sequence_video_features(
        self,
        model,
        pixel_values_videos: torch.Tensor,
        *,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        global_step: int | None = None,
    ) -> torch.Tensor:
        if pixel_values_videos.ndim == 4:
            pixel_values_videos = pixel_values_videos.unsqueeze(0)
        if pixel_values_videos.ndim not in {5, 6}:
            raise ValueError(
                "sequence video_vit expects visual_memory_pixel_values_videos shaped "
                "[B, V, T, C, H, W], [B, T, C, H, W] or [T, C, H, W], "
                f"got {tuple(pixel_values_videos.shape)}"
            )

        if pixel_values_videos.ndim == 6:
            batch_size, num_views, num_frames = pixel_values_videos.shape[:3]
            pixel_values_videos = pixel_values_videos.flatten(0, 1)
            # Cameras use the same sampled timestamps; camera-specific metadata
            # may instead supply an explicit [B,V,T,...] view axis.
            if pose_delta is not None:
                if pose_delta.ndim == 3:
                    pose_delta = pose_delta.repeat_interleave(num_views, dim=0)
                elif pose_delta.ndim == 4:
                    pose_delta = pose_delta.flatten(0, 1)
            if frame_gaps is not None:
                if frame_gaps.ndim == 2:
                    frame_gaps = frame_gaps.repeat_interleave(num_views, dim=0)
                elif frame_gaps.ndim == 3:
                    frame_gaps = frame_gaps.flatten(0, 1)

        batch_size, num_frames = pixel_values_videos.shape[:2]
        flat_pixels = pixel_values_videos.reshape(batch_size * num_frames, *pixel_values_videos.shape[2:])
        hidden = self.forward_sequence_vision_tower(
            self.get_sequence_vision_tower(model),
            flat_pixels,
            batch_size=batch_size,
            num_frames=num_frames,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=global_step,
        )
        if hidden.shape[0] != batch_size * num_frames:
            raise ValueError(
                "Unexpected sequence vision output batch shape: "
                f"{tuple(hidden.shape)}, expected first dim {batch_size * num_frames}"
            )
        hidden = hidden.reshape(batch_size, num_frames, hidden.shape[1], hidden.shape[2])
        return self.project_sequence_vision_features(model, hidden[:, -1, :, :])

    def video_vit_image_features(
        self,
        model,
        pixel_values: torch.FloatTensor | None,
        image_grid_thw: torch.LongTensor | None = None,
        *,
        output_mode: str,
        memory_pixels: torch.Tensor,
        memory_grid: torch.LongTensor | None = None,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        global_step: int | None = None,
        image_counts_per_sample: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
        view_indices: torch.Tensor | None = None,
        **kwargs,
    ):
        del image_grid_thw, memory_grid, kwargs
        if output_mode != "current_only":
            raise ValueError("sequence video_vit currently supports output_mode='current_only' only.")
        current_features = self.current_sequence_video_features(
            model,
            memory_pixels,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
            global_step=global_step,
        )
        if pixel_values is None:
            if view_indices is not None or sample_indices is not None:
                raise ValueError("Explicit memory image mapping requires current pixel_values")
            return [current_features], None
        if pixel_values.ndim != 4:
            raise ValueError("sequence video_vit current images must be [B*V,C,H,W]")
        indices = memory_image_indices(
            image_count=int(pixel_values.shape[0]),
            memory_count=int(current_features.shape[0]),
            memory_views=int(memory_pixels.shape[1]) if memory_pixels.ndim == 6 else 1,
            image_counts_per_sample=image_counts_per_sample,
            sample_indices=sample_indices,
            view_indices=view_indices,
        )
        if indices == list(range(int(pixel_values.shape[0]))):
            return [current_features], None
        if len(indices) == int(pixel_values.shape[0]):
            order = torch.tensor(indices, device=current_features.device).argsort()
            return [current_features[order]], None
        native_features, native_deepstack = self.native_image_features(model, pixel_values)
        native = torch.cat(list(native_features), dim=0)
        if native.ndim != 3 or native.shape[1:] != current_features.shape[1:]:
            raise ValueError("sequence video_vit current and memory images must share patch shapes")
        mixed = native.clone()
        mixed[indices] = current_features.to(device=native.device, dtype=native.dtype)
        return [mixed], native_deepstack

    def video_vit_video_features(
        self,
        model,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        *,
        output_mode: str,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        **kwargs,
    ):
        del model, pixel_values_videos, video_grid_thw, output_mode, pose_delta, frame_gaps, kwargs
        if not self.supports_prompt_video_placeholders:
            raise ValueError("This backend does not expose prompt video placeholders; use memory-video images.")
        raise NotImplementedError
