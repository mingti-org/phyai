from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from types import MethodType
from typing import TYPE_CHECKING, Any, Iterator

import torch
import torch.nn as nn
from transformers import BatchFeature

from enactive.modeling.components.geometry_memory import normalize_geometry_memory_config
from enactive.modeling.components.visual_memory import build_visual_memory_adapter, normalize_visual_memory_config
from enactive.modeling.components.vlm.utils import unwrap_vlm_model

if TYPE_CHECKING:
    from enactive.modeling.components.vlm.base import VLMBackend


_NATIVE_VISUAL_FEATURES: ContextVar[dict] = ContextVar("enactive_native_visual_features", default={})


def _placeholder_mask_from_token_id(
    core_model,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    image_features: torch.Tensor,
) -> torch.Tensor:
    """Build the PaliGemma image mask when the installed HF model lacks the helper.

    Recent Transformers releases expose ``get_placeholder_mask`` on some
    multimodal model classes, while the PaliGemma class shipped with the
    runtime used by the ManiSkill job does not.  The native contract is only
    a count check followed by an expanded token mask; keeping that logic here
    avoids changing checkpoint keys or monkey-patching the third-party model.
    """
    config = getattr(core_model, "config", None)
    image_token_id = getattr(config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(config, "image_token_index", None)
    if image_token_id is None:
        raise AttributeError(f"{type(core_model).__name__} has no get_placeholder_mask and no image token id in config")

    token_mask = input_ids == int(image_token_id)
    token_count = int(token_mask.sum().item())
    expected_values = token_count * int(inputs_embeds.shape[-1])
    if int(image_features.numel()) != expected_values:
        raise ValueError(
            "Image features and image tokens do not match: "
            f"tokens: {token_count}, features: {tuple(image_features.shape)}, "
            f"expected values: {expected_values}"
        )
    return token_mask.unsqueeze(-1).expand_as(inputs_embeds).to(device=inputs_embeds.device)


def _install_native_visual_feature_bridge(owner, name):
    original = getattr(owner, name, None)
    if original is None or getattr(original, "_enactive_visual_feature_bridge", False):
        return
    function = original.__func__

    @wraps(function)
    def feature_method(module, *args, **kwargs):
        supplied = _NATIVE_VISUAL_FEATURES.get().get(id(module), {})
        if name in supplied:
            return supplied[name]
        return function(module, *args, **kwargs)

    feature_method._enactive_visual_feature_bridge = True
    setattr(owner, name, MethodType(feature_method, owner))


@dataclass(frozen=True)
class LayerAlignedDecoderSpec:
    """Shape contract exposed to layer-aligned generator consumers."""

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int | None = None


class UnderstanderRuntime:
    """Runtime services owned by a VLM understander.

    This object is deliberately not an ``nn.Module``: it carries processor
    alignment, visual-memory adapter state, and und-context construction
    without changing checkpoint parameter keys under ``understander.*``.
    """

    def __init__(self, vlm_model: nn.Module, backend: "VLMBackend", *, visual_memory=None, geometry_memory=None):
        self.model = vlm_model
        self.backend = backend
        self.context_builder = backend.create_und_context_builder(
            vlm_model,
            visual_memory=visual_memory,
            geometry_memory=geometry_memory,
        )

    @property
    def visual_memory_config(self) -> dict:
        return self.context_builder.visual_memory_config

    @property
    def geometry_memory_config(self) -> dict:
        return self.context_builder.geometry_memory_config

    @property
    def visual_memory_host(self):
        return self.context_builder.visual_memory_host

    def set_model(self, vlm_model: nn.Module) -> None:
        self.model = vlm_model
        self.context_builder._vlm_model = vlm_model

    def set_visual_memory_config(self, visual_memory=None, *, prepare_model: bool = True) -> None:
        self.context_builder.set_visual_memory_config(visual_memory)
        if prepare_model:
            self.prepare_model()

    def set_geometry_memory_config(self, geometry_memory=None) -> None:
        self.context_builder.set_geometry_memory_config(geometry_memory)

    def prepare_model(self) -> None:
        self.context_builder.prepare_model(self.model)

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        cfg = self.visual_memory_config if visual_memory is None else visual_memory
        self.visual_memory_host.prepare_processor_for_visual_memory(
            processor,
            cfg,
            num_frames=num_frames,
            logger=logger,
        )

    def visual_memory_trainable_markers(self, visual_memory: dict | None = None) -> dict[str, str]:
        cfg = self.visual_memory_config if visual_memory is None else visual_memory
        return self.visual_memory_host.trainable_markers(cfg)

    def runtime_diagnostics(self, *, global_step: int | None = None) -> dict[str, float]:
        return self.context_builder.runtime_diagnostics(global_step=global_step)

    def build_context(self, *args, **kwargs) -> BatchFeature:
        return self.context_builder.build(*args, **kwargs)

    def _native_visual_owner(self):
        model = unwrap_vlm_model(self.model)
        core = getattr(model, "model", model)
        return core if hasattr(core, "get_image_features") else model

    def enable_native_visual_memory(self) -> None:
        """Install a fixed feature bridge; requests never replace module methods."""
        owner = self._native_visual_owner()
        for name in ("get_image_features", "get_video_features"):
            _install_native_visual_feature_bridge(owner, name)

    @contextmanager
    def native_visual_memory(self, **inputs: Any) -> Iterator[None]:
        """Feed adapter features to native forward/generate with call-local scope.

        Native models retain token placement, DeepStack, masks and generation
        caches. ContextVar isolates concurrent requests and restores nested or
        failed calls without registering tensors or state on the model.
        History uses the host's existing contract: sequence images [N,T,C,H,W]
        or packed patches [sum(T*H*W),D] with [N,3] grids. Features retain their
        live gradients and the host's native image/DeepStack return structure.
        """
        if self.visual_memory_config["type"] != "video_vit":
            yield
            return
        owner = self._native_visual_owner()
        previous = _NATIVE_VISUAL_FEATURES.get()
        token = _NATIVE_VISUAL_FEATURES.set({**previous, id(owner): {}})
        try:
            model = unwrap_vlm_model(self.model)
            builder = self.context_builder
            visual_inputs = {key: value for key, value in inputs.items() if key.startswith("visual_memory_")}
            pixels = inputs.get("pixel_values")
            memory_pixels = visual_inputs.get("visual_memory_pixel_values_videos")
            normalize = getattr(builder, "normalize_memory_pixels", None)
            if normalize is not None:
                memory_pixels = normalize(pixel_values=pixels, memory_pixels=memory_pixels)
                visual_inputs["visual_memory_pixel_values_videos"] = memory_pixels
            supplied = {}
            if memory_pixels is not None:
                if pixels is None:
                    raise ValueError("Native video_vit calls require current pixel_values with history frames")
                features = builder.visual_memory.get_image_features(
                    model,
                    pixels,
                    inputs.get("image_grid_thw"),
                    **visual_inputs,
                )
                supplied["get_image_features"] = self.visual_memory_host.native_feature_output(*features)
            if inputs.get("pixel_values_videos") is not None:
                features = builder.visual_memory.get_video_features(
                    model,
                    inputs["pixel_values_videos"],
                    inputs.get("video_grid_thw"),
                    video_metadata_rows=(
                        builder.video_metadata_rows(inputs["input_ids"])
                        if visual_inputs.get("visual_memory_pose_delta") is not None
                        or visual_inputs.get("visual_memory_frame_gaps") is not None
                        else None
                    ),
                    **visual_inputs,
                )
                supplied["get_video_features"] = self.visual_memory_host.native_feature_output(*features)
            _NATIVE_VISUAL_FEATURES.set({**previous, id(owner): supplied})
            yield
        finally:
            _NATIVE_VISUAL_FEATURES.reset(token)

    def refresh_context(self, context: BatchFeature) -> BatchFeature:
        return self.context_builder.refresh_context(context)


class UnderstanderContextBuilder:
    """Template for understanding-stream builders that delegate visual-memory work to a host.

    Concrete VLM backends produce packed und-stream embeddings, position ids,
    visual masks, and optional per-layer visual features for downstream model streams.
    """

    visual_memory_host_cls = None

    def __init__(self, vlm_model, visual_memory=None, *, geometry_memory=None, visual_memory_host_cls=None):
        self._vlm_model = vlm_model
        self._visual_memory_host_cls = visual_memory_host_cls
        self.visual_memory_host = self.create_visual_memory_host(visual_memory)
        self.set_visual_memory_config(visual_memory)
        self.set_geometry_memory_config(geometry_memory)

    def create_visual_memory_host(self, visual_memory=None):
        visual_memory_host_cls = self._visual_memory_host_cls or self.visual_memory_host_cls
        if visual_memory_host_cls is None:
            raise NotImplementedError(f"{type(self).__name__}.visual_memory_host_cls is not set")
        return visual_memory_host_cls(visual_memory)

    def set_visual_memory_config(self, visual_memory=None) -> None:
        self.visual_memory_config = normalize_visual_memory_config(visual_memory)
        self.visual_memory_host.set_visual_memory_config(self.visual_memory_config)
        self.visual_memory = build_visual_memory_adapter(self.visual_memory_config, host=self.visual_memory_host)

    def set_geometry_memory_config(self, geometry_memory=None) -> None:
        self.geometry_memory_config = normalize_geometry_memory_config(geometry_memory)

    def prepare_model(self, model) -> None:
        self.visual_memory.prepare_model(model)

    def runtime_diagnostics(self, *, global_step: int | None = None) -> dict[str, float]:
        model = unwrap_vlm_model(self._vlm_model)
        return self.visual_memory_host.runtime_diagnostics(
            model,
            self.visual_memory_config,
            global_step=global_step,
        )

    def build(self, *args, **kwargs) -> BatchFeature:  # pragma: no cover - abstract template
        raise NotImplementedError

    def refresh_context(self, context: BatchFeature) -> BatchFeature:
        """Refresh backend-owned derived fields after another component edits tokens."""

        return context

    def append_geometry_tokens(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        und_pad_mask: torch.Tensor,
        visual_pos_masks: torch.Tensor | None,
        geometry_inputs_embeds: torch.Tensor | None,
        geometry_attention_mask: torch.Tensor | None,
        geometry_token_spans: torch.Tensor | None = None,
        geometry_mark_as_visual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if geometry_inputs_embeds is None:
            return inputs_embeds, position_ids, und_pad_mask, visual_pos_masks

        geometry_inputs_embeds = geometry_inputs_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        batch, num_tokens, _ = geometry_inputs_embeds.shape
        if geometry_token_spans is not None:
            geometry_token_spans = geometry_token_spans.to(device=inputs_embeds.device, dtype=torch.long)
            if geometry_token_spans.shape != (batch, 2):
                raise ValueError(
                    "geometry_token_spans must have shape [B, 2], "
                    f"got {tuple(geometry_token_spans.shape)} for batch={batch}"
                )
        if geometry_attention_mask is None:
            geometry_attention_mask = torch.ones((batch, num_tokens), dtype=torch.bool, device=inputs_embeds.device)
        else:
            geometry_attention_mask = geometry_attention_mask.to(device=inputs_embeds.device, dtype=torch.bool)

        if geometry_token_spans is not None:
            return self._replace_geometry_marker_tokens(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                und_pad_mask=und_pad_mask,
                visual_pos_masks=visual_pos_masks,
                geometry_inputs_embeds=geometry_inputs_embeds,
                geometry_attention_mask=geometry_attention_mask,
                geometry_token_spans=geometry_token_spans,
                geometry_mark_as_visual=geometry_mark_as_visual,
            )

        inputs_embeds = torch.cat([inputs_embeds, geometry_inputs_embeds], dim=1)
        und_pad_mask = torch.cat([und_pad_mask, geometry_attention_mask], dim=1)
        if visual_pos_masks is not None:
            visual_pos_masks = torch.cat(
                [
                    visual_pos_masks.to(device=inputs_embeds.device, dtype=torch.bool),
                    torch.full(
                        (batch, num_tokens),
                        bool(geometry_mark_as_visual),
                        dtype=torch.bool,
                        device=inputs_embeds.device,
                    ),
                ],
                dim=1,
            )

        if position_ids.ndim == 3:
            last_pos = position_ids.amax(dim=2, keepdim=True)
            increments = torch.arange(1, num_tokens + 1, device=position_ids.device, dtype=position_ids.dtype)
            increments = increments.view(1, 1, -1)
            geom_pos = last_pos + increments
            position_ids = torch.cat([position_ids, geom_pos.expand(position_ids.shape[0], batch, -1)], dim=2)
        elif position_ids.ndim == 2:
            last_pos = position_ids.amax(dim=1, keepdim=True)
            increments = torch.arange(1, num_tokens + 1, device=position_ids.device, dtype=position_ids.dtype)
            position_ids = torch.cat([position_ids, last_pos + increments.view(1, -1)], dim=1)
        else:
            raise ValueError(f"Unsupported position_ids shape: {tuple(position_ids.shape)}")

        return inputs_embeds, position_ids, und_pad_mask, visual_pos_masks

    def align_mask_for_geometry_tokens(
        self,
        *,
        sequence_mask: torch.Tensor,
        geometry_token_spans: torch.Tensor | None,
        geometry_token_count: int,
        fill_value: bool = False,
    ) -> torch.Tensor:
        """Align a per-token bool mask after geometry marker replacement.

        This is used for Qwen deepstack visual masks: geometry tokens can be
        marked visual-like in the final mask, but they do not have native Qwen
        deepstack activations. We therefore need the old visual-token mask
        aligned to the expanded und stream with False at inserted geometry slots.
        """
        if geometry_token_spans is None:
            pad = torch.full(
                (sequence_mask.shape[0], int(geometry_token_count)),
                bool(fill_value),
                dtype=torch.bool,
                device=sequence_mask.device,
            )
            return torch.cat([sequence_mask.to(dtype=torch.bool), pad], dim=1)

        spans = geometry_token_spans.to(device=sequence_mask.device, dtype=torch.long)
        rows = []
        for b in range(sequence_mask.shape[0]):
            start = int(spans[b, 0].item())
            end = int(spans[b, 1].item())
            fill = torch.full(
                (int(geometry_token_count),),
                bool(fill_value),
                dtype=torch.bool,
                device=sequence_mask.device,
            )
            rows.append(torch.cat([sequence_mask[b, :start].bool(), fill, sequence_mask[b, end:].bool()], dim=0))
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=False)

    def _replace_geometry_marker_tokens(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        und_pad_mask: torch.Tensor,
        visual_pos_masks: torch.Tensor | None,
        geometry_inputs_embeds: torch.Tensor,
        geometry_attention_mask: torch.Tensor,
        geometry_token_spans: torch.Tensor,
        geometry_mark_as_visual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        new_embeds = []
        new_masks = []
        new_visual_masks = [] if visual_pos_masks is not None else None
        if position_ids.ndim == 2:
            new_positions = []
        elif position_ids.ndim == 3:
            new_positions = [[] for _ in range(position_ids.shape[0])]
        else:
            raise ValueError(f"Unsupported position_ids shape: {tuple(position_ids.shape)}")

        for b in range(inputs_embeds.shape[0]):
            start = int(geometry_token_spans[b, 0].item())
            end = int(geometry_token_spans[b, 1].item())
            if start < 0 or end < start or end > inputs_embeds.shape[1]:
                raise ValueError(
                    f"Invalid geometry token span for sample {b}: ({start}, {end}) "
                    f"with sequence length {inputs_embeds.shape[1]}"
                )

            new_embeds.append(
                torch.cat(
                    [
                        inputs_embeds[b, :start],
                        geometry_inputs_embeds[b],
                        inputs_embeds[b, end:],
                    ],
                    dim=0,
                )
            )
            new_masks.append(
                torch.cat(
                    [
                        und_pad_mask[b, :start],
                        geometry_attention_mask[b],
                        und_pad_mask[b, end:],
                    ],
                    dim=0,
                )
            )
            if new_visual_masks is not None:
                new_visual_masks.append(
                    torch.cat(
                        [
                            visual_pos_masks[b, :start].to(dtype=torch.bool, device=inputs_embeds.device),
                            torch.full(
                                (geometry_inputs_embeds.shape[1],),
                                bool(geometry_mark_as_visual),
                                dtype=torch.bool,
                                device=inputs_embeds.device,
                            ),
                            visual_pos_masks[b, end:].to(dtype=torch.bool, device=inputs_embeds.device),
                        ],
                        dim=0,
                    )
                )

            if position_ids.ndim == 2:
                before = position_ids[b, :start]
                after = position_ids[b, end:]
                base = before[-1] if before.numel() else position_ids[b, 0] - 1
                geom_pos = base + torch.arange(
                    1,
                    geometry_inputs_embeds.shape[1] + 1,
                    dtype=position_ids.dtype,
                    device=position_ids.device,
                )
                shift = geometry_inputs_embeds.shape[1] - (end - start)
                new_positions.append(torch.cat([before, geom_pos, after + shift], dim=0))
            else:
                before = position_ids[:, b, :start]
                after = position_ids[:, b, end:]
                base = before[:, -1:] if before.shape[-1] else position_ids[:, b, :1] - 1
                increments = torch.arange(
                    1,
                    geometry_inputs_embeds.shape[1] + 1,
                    dtype=position_ids.dtype,
                    device=position_ids.device,
                ).view(1, -1)
                geom_pos = base + increments
                shift = geometry_inputs_embeds.shape[1] - (end - start)
                for axis in range(position_ids.shape[0]):
                    new_positions[axis].append(torch.cat([before[axis], geom_pos[axis], after[axis] + shift], dim=0))

        inputs_embeds = torch.nn.utils.rnn.pad_sequence(new_embeds, batch_first=True, padding_value=0.0)
        und_pad_mask = torch.nn.utils.rnn.pad_sequence(new_masks, batch_first=True, padding_value=False)
        if new_visual_masks is not None:
            visual_pos_masks = torch.nn.utils.rnn.pad_sequence(new_visual_masks, batch_first=True, padding_value=False)
        if position_ids.ndim == 2:
            position_ids = torch.nn.utils.rnn.pad_sequence(new_positions, batch_first=True, padding_value=0)
        else:
            position_ids = torch.stack(
                [
                    torch.nn.utils.rnn.pad_sequence(axis_positions, batch_first=True, padding_value=0)
                    for axis_positions in new_positions
                ],
                dim=0,
            )
        return inputs_embeds, position_ids, und_pad_mask, visual_pos_masks


class ImagePlaceholderUndContextBuilder(UnderstanderContextBuilder):
    """Und-stream builder for VLMs that use one image placeholder stream.

    This is the common path for PaliGemma/Gemma-style VLMs. Subclasses usually
    override only ``embedding_input_ids`` when the image token id is outside the
    text vocab, or ``position_ids`` when the language model uses a custom RoPE
    index scheme.
    """

    supports_prompt_video = False
    position_start = 1

    def core_model(self, model):
        return getattr(model, "model", model)

    def embedding_input_ids(self, core_model, input_ids: torch.LongTensor) -> torch.LongTensor:
        del core_model
        return input_ids

    def prepare_text_embeddings(self, core_model, inputs_embeds: torch.Tensor) -> torch.Tensor:
        del core_model
        return inputs_embeds

    def position_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        seq_len = input_ids.shape[1]
        return (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0) + int(self.position_start)
        ).expand(input_ids.shape[0], -1)

    def normalize_memory_pixels(
        self,
        *,
        pixel_values: torch.Tensor | None,
        memory_pixels: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if (
            self.visual_memory_config["type"] == "video_vit"
            and memory_pixels is not None
            and memory_pixels.ndim == 4
            and pixel_values is not None
            and pixel_values.ndim == 4
            and pixel_values.shape[0] > 0
            and memory_pixels.shape[0] % pixel_values.shape[0] == 0
        ):
            frames = memory_pixels.shape[0] // pixel_values.shape[0]
            return memory_pixels.reshape(pixel_values.shape[0], frames, *memory_pixels.shape[1:])
        return memory_pixels

    def scatter_image_features(
        self,
        *,
        core_model,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        get_placeholder_mask = getattr(core_model, "get_placeholder_mask", None)
        if get_placeholder_mask is not None:
            image_mask = get_placeholder_mask(
                input_ids,
                inputs_embeds=inputs_embeds,
                image_features=image_features,
            )
        else:
            image_mask = _placeholder_mask_from_token_id(
                core_model,
                input_ids,
                inputs_embeds,
                image_features,
            )
        return inputs_embeds.masked_scatter(image_mask, image_features), image_mask[..., 0]

    def build(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        visual_memory_pixel_values_videos: torch.Tensor | None = None,
        visual_memory_video_grid_thw: torch.LongTensor | None = None,
        visual_memory_pose_delta: torch.Tensor | None = None,
        visual_memory_frame_gaps: torch.Tensor | None = None,
        visual_memory_global_step: int | None = None,
        visual_memory_image_counts_per_sample: torch.Tensor | None = None,
        visual_memory_sample_indices: torch.Tensor | None = None,
        visual_memory_view_indices: torch.Tensor | None = None,
        geometry_inputs_embeds: torch.Tensor | None = None,
        geometry_attention_mask: torch.Tensor | None = None,
        geometry_token_type_ids: torch.Tensor | None = None,
        geometry_token_spans: torch.Tensor | None = None,
        geometry_mark_as_visual: bool = False,
        position_ids: torch.LongTensor | None = None,
    ) -> BatchFeature:
        del video_grid_thw
        del geometry_token_type_ids
        if pixel_values_videos is not None and not self.supports_prompt_video:
            raise ValueError(f"{type(self).__name__} does not support prompt video placeholders.")

        model = unwrap_vlm_model(self._vlm_model)
        core_model = self.core_model(model)
        inputs_embeds = core_model.get_input_embeddings()(self.embedding_input_ids(core_model, input_ids))
        inputs_embeds = self.prepare_text_embeddings(core_model, inputs_embeds)

        memory_pixels = self.normalize_memory_pixels(
            pixel_values=pixel_values,
            memory_pixels=visual_memory_pixel_values_videos,
        )
        image_features = None
        if pixel_values is not None or memory_pixels is not None:
            image_embeds, _ = self.visual_memory.get_image_features(
                model,
                pixel_values,
                image_grid_thw,
                visual_memory_pixel_values_videos=memory_pixels,
                visual_memory_video_grid_thw=visual_memory_video_grid_thw,
                visual_memory_pose_delta=visual_memory_pose_delta,
                visual_memory_frame_gaps=visual_memory_frame_gaps,
                visual_memory_global_step=visual_memory_global_step,
                visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
                visual_memory_sample_indices=visual_memory_sample_indices,
                visual_memory_view_indices=visual_memory_view_indices,
            )
            if image_embeds is not None:
                image_features = torch.cat(image_embeds, dim=0)

        visual_pos_masks = None
        if image_features is not None:
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds, visual_pos_masks = self.scatter_image_features(
                core_model=core_model,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                image_features=image_features,
            )

        if position_ids is None:
            position_ids = self.position_ids(input_ids)
        if attention_mask is None:
            und_pad_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        else:
            und_pad_mask = attention_mask.to(dtype=torch.bool, device=input_ids.device)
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

        return BatchFeature(
            {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "und_pad_mask": und_pad_mask,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": None,
            }
        )
