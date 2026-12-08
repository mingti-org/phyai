"""Shared runtime for Video/action flow MoT WAM models."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.models.layerwise.video_action_flow.sequence_packer import pack_single_sample
from enactive.modeling.models.common.training_features import knowledge_insulation_enabled
from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState


def _memory_context(model, inputs, *, index: int | None = None, create_graph: bool):
    memory = model.generator.generator_memory
    if memory is None:
        return None
    state = inputs.get("memory_state")
    if state is not None and not isinstance(state, GeneratorMemoryState):
        raise TypeError("memory_state must be GeneratorMemoryState or None for a new episode")
    active = inputs["memory_active_mask"]
    temporal = inputs["memory_temporal_position"]
    if index is not None:
        if state is not None:
            state = state.select_batch(slice(index, index + 1))
        active, temporal = active[index:index + 1], temporal[index:index + 1]
    return memory.new_context(
        state=state, active_mask=active, temporal_position=temporal,
        create_graph=create_graph, bypass=inputs.get("memory_bypass", False),
    )


def _text_only_understander_inputs(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Remove disabled visual prompt slots and realign their sequence metadata."""
    native_vlm = getattr(getattr(model, "understander", None), "vlm_model", None)
    if native_vlm is None or bool(getattr(model, "understander_vit_enabled", True)):
        return inputs
    config = native_vlm.config
    visual_ids = {
        int(value) for name in (
            "image_token_id", "image_token_index", "video_token_id", "image_pad_token_id",
            "vision_start_token_id", "vision_end_token_id", "boi_token_index", "eoi_token_index",
        ) if (value := getattr(config, name, None)) is not None
    }
    original_ids = inputs["input_ids"]
    ids = original_ids.unsqueeze(0) if original_ids.ndim == 1 else original_ids
    keep = torch.ones_like(ids, dtype=torch.bool)
    for token_id in visual_ids:
        keep &= ids != token_id
    if bool(keep.all()):
        return inputs
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        keep &= attention_mask.reshape_as(ids).bool()
    if not bool(keep.any(dim=-1).all()):
        raise ValueError("understander_vit_enabled=false requires at least one text token per prompt")
    normalized = dict(inputs)
    fields = {
        "input_ids": int(getattr(config, "pad_token_id", None) or 0),
        "attention_mask": 0, "labels": -100, "und_ar_mask": 0, "token_type_ids": 0,
    }
    for name, pad_value in fields.items():
        value = inputs.get(name)
        if value is None:
            if name != "attention_mask":
                continue
            value = torch.ones_like(ids)
        rows = value.reshape_as(ids)
        filtered = [row[mask] for row, mask in zip(rows, keep, strict=True)]
        padded = torch.nn.utils.rnn.pad_sequence(filtered, batch_first=True, padding_value=pad_value)
        normalized[name] = padded[0] if original_ids.ndim == 1 else padded
    for name in ("geometry_token_spans", "cognitive_map_token_spans"):
        spans = inputs.get(name)
        if spans is None:
            continue
        remapped = []
        for index, mask in enumerate(keep):
            row = _sequence_row(spans, index, ids.shape[0])
            offsets = torch.cat([mask.new_zeros(1, dtype=torch.long), mask.long().cumsum(0)])
            remapped.append(offsets[row.long()].to(device=spans.device, dtype=spans.dtype))
        normalized[name] = remapped[0] if original_ids.ndim == 1 else torch.stack(remapped)
    # Position encodings must describe the retained text sequence, not the
    # original visual grid. The backend owns rebuilding its native positions.
    normalized.pop("position_ids", None)
    return normalized


def _reject_historical_proprio(inputs):
    if any(inputs.get(key) is not None for key in ("visual_memory_states", "visual_memory_state_embeds")):
        raise ValueError("Historical proprio inputs have been removed; provide current state only")
    return inputs


def _batch_tensor_row(tensor: torch.Tensor | None, batch_index: int, batch_size: int) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim >= 1 and tensor.shape[0] == batch_size:
        return tensor[batch_index : batch_index + 1]
    return tensor


def _optional_sample_tensor(
    tensor: torch.Tensor | None,
    batch_index: int,
    batch_size: int,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim >= 3 and tensor.shape[0] == batch_size:
        return tensor[batch_index]
    if batch_size == 1:
        return tensor
    return tensor[batch_index]


def _replace_span_1d(
    sequence: torch.Tensor | None,
    *,
    span: torch.Tensor | None,
    replacement: torch.Tensor,
) -> torch.Tensor | None:
    if sequence is None:
        return None
    if span is None:
        raise ValueError("geometry token replacement requires geometry_token_spans")
    if span.ndim == 2:
        if span.shape[0] != 1:
            raise ValueError("Video/action flow geometry replacement operates on one sample at a time")
        span = span[0]
    start = int(span[0].item())
    end = int(span[1].item())
    if start < 0 or end <= start or end > int(sequence.shape[0]):
        raise ValueError(f"Invalid geometry token span ({start}, {end}) for sequence length {sequence.shape[0]}")
    return torch.cat([sequence[:start], replacement.to(device=sequence.device, dtype=sequence.dtype), sequence[end:]], dim=0)


def _replace_lm_labels_for_geometry(
    labels: torch.Tensor | None,
    *,
    span: torch.Tensor | None,
    geometry_token_count: int,
) -> torch.Tensor | None:
    if labels is None:
        return None
    if labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError(f"Video/action flow LM labels must be [1, L], got {tuple(labels.shape)}")
    if span is None:
        raise ValueError("geometry token replacement requires geometry_token_spans")
    span_1d = span[0] if span.ndim == 2 else span
    start = int(span_1d[0].item())
    end = int(span_1d[1].item())
    row = labels[0]
    if start < 0 or end <= start or end > row.numel():
        raise ValueError(f"Invalid memory token span ({start}, {end}) for sequence length {row.numel()}")
    before = row[:start]
    if before.numel() > 0:
        before = before.clone()
        before[-1] = -100
    fill = torch.full((int(geometry_token_count),), -100, dtype=row.dtype, device=row.device)
    return torch.cat([before, fill, row[end:]], dim=0).unsqueeze(0)


def _sequence_row(tensor: torch.Tensor | None, index: int, batch_size: int) -> torch.Tensor | None:
    """Select a sequence or marker span without confusing its length with B."""
    if tensor is None or tensor.ndim == 1:
        return tensor
    if tensor.ndim == 2 and tensor.shape[0] in (1, batch_size):
        return tensor[0 if tensor.shape[0] == 1 else index]
    raise ValueError(f"Expected [L], [1, L] or [{batch_size}, L], got {tuple(tensor.shape)}")


def _training_memory_replacements(model: Any, inputs: dict[str, Any]) -> tuple[bool, bool]:
    """Input-level activation shared by LM counting and actual replacement."""
    geometry_cfg = getattr(model.config, "geometry_memory", {}) or {}
    projector = getattr(model.understander, "geometry_projector", None)
    geometry = (
        bool(geometry_cfg.get("enabled", False))
        and inputs.get("geometry_memory_pixel_values") is not None
        and getattr(model.understander, "geometry_memory", None) is not None
        and projector is not None
        and bool(projector._enabled)
    )
    cognitive_cfg = getattr(model.config, "cognitive_map", {}) or {}
    cognitive = (
        bool(cognitive_cfg.get("enabled", False))
        and inputs.get("visual_memory_pose_delta") is not None
        and getattr(model, "cognitive_map", None) is not None
    )
    return geometry, cognitive


def prepare_mot_lm_labels(model: Any, inputs: dict[str, Any]) -> list[torch.Tensor]:
    """Prepare exact final targets without running VAE, memory encoders or MoT."""
    inputs = _reject_historical_proprio(_text_only_understander_inputs(model, inputs))
    batch_size = int(_get_batch_action_tensor(inputs).shape[0])
    geometry, cognitive = _training_memory_replacements(model, inputs)
    prepared = []
    for index in range(batch_size):
        ids = _sequence_row(inputs["input_ids"], index, batch_size).unsqueeze(0)
        mask = _sequence_row(inputs.get("attention_mask"), index, batch_size)
        labels = _sequence_row(inputs.get("labels"), index, batch_size)
        mask = torch.ones_like(ids) if mask is None else mask.unsqueeze(0)
        labels = None if labels is None else labels.unsqueeze(0)
        if mask.shape != ids.shape or (labels is not None and labels.shape != ids.shape):
            raise ValueError("Video/action flow input_ids, attention_mask and labels must have matching sequence lengths")
        labels = model._shift_lm_labels_for_und(input_ids=ids, labels=labels, attention_mask=mask)
        geometry_span = _sequence_row(inputs.get("geometry_token_spans"), index, batch_size) if geometry else None
        cognitive_span = _sequence_row(inputs.get("cognitive_map_token_spans"), index, batch_size) if cognitive else None
        for active, span in ((geometry, geometry_span), (cognitive, cognitive_span)):
            if not active:
                continue
            if span is None or span.numel() != 2:
                raise ValueError("Active Video/action flow memory replacement requires a two-element token span")
            labels = _replace_lm_labels_for_geometry(
                labels, span=span, geometry_token_count=int((span[1] - span[0]).item()),
            )
        if geometry and cognitive:
            _shift_span_after_replacement(
                cognitive_span, replaced_span=geometry_span,
                replacement_count=int((geometry_span[1] - geometry_span[0]).item()),
            )
        prepared.append(labels)
    return prepared


def _shift_span_after_replacement(
    span: torch.Tensor | None,
    *,
    replaced_span: torch.Tensor | None,
    replacement_count: int | None,
) -> torch.Tensor | None:
    if span is None or replaced_span is None or replacement_count is None:
        return span
    shifted = span.clone()
    span_1d = shifted[0] if shifted.ndim == 2 else shifted
    replaced_1d = replaced_span[0] if replaced_span.ndim == 2 else replaced_span
    delta = int(replacement_count) - (int(replaced_1d[1].item()) - int(replaced_1d[0].item()))
    if int(span_1d[0].item()) >= int(replaced_1d[1].item()):
        span_1d = span_1d + delta
    elif int(span_1d[1].item()) > int(replaced_1d[0].item()):
        raise ValueError("cognitive_map marker span overlaps geometry marker span")
    if shifted.ndim == 2:
        shifted[0] = span_1d
    else:
        shifted = span_1d
    return shifted


def _cognitive_map_inputs_for_sample(
    model: Any,
    *,
    visual_memory_pose_delta: torch.Tensor | None,
    visual_memory_frame_gaps: torch.Tensor | None,
    target_device: torch.device,
    visual_features: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    cfg = getattr(getattr(model, "config", None), "cognitive_map", {}) or {}
    if not bool(cfg.get("enabled", False)):
        return {}
    encoder = getattr(model, "cognitive_map", None)
    if encoder is None or visual_memory_pose_delta is None:
        return {}
    output = encoder(
        pose_delta=visual_memory_pose_delta.unsqueeze(0)
        if visual_memory_pose_delta.ndim == 2
        else visual_memory_pose_delta,
        frame_gaps=(
            visual_memory_frame_gaps.unsqueeze(0)
            if visual_memory_frame_gaps is not None and visual_memory_frame_gaps.ndim == 1
            else visual_memory_frame_gaps
        ),
        visual_features=visual_features,
    )
    if output.tokens is None:
        return {}
    return {
        "geometry_inputs_embeds": output.tokens.to(device=target_device),
        "geometry_attention_mask": (
            output.token_mask.to(device=target_device)
            if output.token_mask is not None
            else torch.ones(output.tokens.shape[:2], dtype=torch.bool, device=target_device)
        ),
    }


def _pool_cognitive_map_visual_features(model: Any, inputs: dict[str, Any], batch_size: int):
    cfg = getattr(model.config, "cognitive_map", {}) or {}
    pixels = inputs.get("visual_memory_pixel_values_videos")
    if not cfg.get("enabled", False) or not cfg.get("use_visual", True):
        return None
    if not bool(getattr(model, "understander_vit_enabled", True)):
        raise ValueError("cognitive_map.use_visual=true requires understander_vit_enabled=true to encode visual history")
    if pixels is None:
        return None
    from enactive.modeling.components.cognitive_map import pool_cognitive_map_visual_features

    understander = model.understander
    device = understander.embed_tokens.weight.device
    grid = inputs.get("visual_memory_video_grid_thw")
    return pool_cognitive_map_visual_features(
        cfg,
        model=getattr(understander, "vlm_model", understander),
        visual_memory_host=understander.visual_memory_host,
        pixel_values_videos=pixels.to(device=device),
        video_grid_thw=grid.to(device=device) if grid is not None else None,
        batch_size=batch_size,
        sample_indices=inputs.get("visual_memory_sample_indices"),
        view_indices=inputs.get("visual_memory_view_indices"),
    )


def _prepare_memory_conditioning(
    model: Any,
    inputs: dict[str, Any],
    *,
    batch_index: int,
    batch_size: int,
    pad_mask: torch.Tensor | None,
    ar_mask: torch.Tensor | None,
    target_device: torch.device,
    cognitive_visual_features: torch.Tensor | None = None,
):
    """Project memory slots and align their masks for training and inference."""
    replace_geometry, replace_cognitive = _training_memory_replacements(model, inputs)
    geometry_span = _sequence_row(inputs.get("geometry_token_spans"), batch_index, batch_size)
    cognitive_span = _sequence_row(inputs.get("cognitive_map_token_spans"), batch_index, batch_size)
    geometry_inputs = {}
    if replace_geometry:
        geometry_inputs = model._project_geometry_memory(
            **{
                name: _optional_sample_tensor(inputs.get(name), batch_index, batch_size)
                for name in (
                    "geometry_memory_pixel_values", "geometry_memory_pose_delta", "geometry_memory_frame_gaps",
                    "geometry_memory_arc_gap_m", "geometry_memory_intrinsics",
                )
            },
            target_device=target_device,
        )
    cognitive_inputs = _cognitive_map_inputs_for_sample(
        model,
        visual_memory_pose_delta=_optional_sample_tensor(inputs.get("visual_memory_pose_delta"), batch_index, batch_size),
        visual_memory_frame_gaps=_optional_sample_tensor(inputs.get("visual_memory_frame_gaps"), batch_index, batch_size),
        target_device=target_device,
        visual_features=_batch_tensor_row(cognitive_visual_features, batch_index, batch_size),
    ) if replace_cognitive else {}

    def align_tokens(name, projected, span, active):
        nonlocal pad_mask, ar_mask
        embeds = projected.get("geometry_inputs_embeds")
        if embeds is None:
            if active:
                raise RuntimeError(f"Active {name} replacement returned no tokens")
            return None
        token_count = int(embeds.shape[-2])
        if span is None:
            raise ValueError(f"{name} requires {name}_token_spans")
        span_1d = span[0] if span.ndim == 2 else span
        span_len = int(span_1d[1].item()) - int(span_1d[0].item())
        if span_len != token_count:
            raise ValueError(f"{name} prompt marker span length must match token count: span_len={span_len}, token_count={token_count}")
        if pad_mask is None:
            pad_mask = torch.ones(inputs["input_ids"].shape[-1], dtype=torch.long, device=target_device)
        if pad_mask is not None:
            memory_mask = projected.get("geometry_attention_mask")
            replacement = (
                memory_mask.reshape(-1).to(device=pad_mask.device, dtype=pad_mask.dtype)
                if memory_mask is not None else pad_mask.new_ones(token_count)
            )
            pad_mask = _replace_span_1d(pad_mask.reshape(-1), span=span, replacement=replacement).reshape_as(pad_mask)
        if ar_mask is not None:
            ar_mask = _replace_span_1d(ar_mask.reshape(-1), span=span, replacement=ar_mask.new_zeros(token_count)).reshape_as(ar_mask)
        return token_count

    geometry_count = align_tokens("geometry", geometry_inputs, geometry_span, replace_geometry)
    cognitive_span = _shift_span_after_replacement(cognitive_span, replaced_span=geometry_span, replacement_count=geometry_count)
    align_tokens("cognitive_map", cognitive_inputs, cognitive_span, replace_cognitive)
    return geometry_inputs, geometry_span, cognitive_inputs, cognitive_span, pad_mask, ar_mask


def _grid_slice(
    grid: torch.Tensor | None,
    *,
    counts: torch.Tensor | None,
    batch_index: int,
    batch_size: int,
) -> tuple[torch.Tensor | None, int, int]:
    if grid is None:
        if counts is None:
            return None, 0, 0
        start = int(counts[:batch_index].sum())
        return None, start, start + int(counts[batch_index])
    if grid.ndim == 3 and grid.shape[0] == batch_size:
        count = int(grid.shape[1])
        return grid[batch_index], batch_index * count, (batch_index + 1) * count
    if counts is not None:
        count_values = [int(v) for v in counts.detach().cpu().view(-1).tolist()]
        if len(count_values) == batch_size and sum(count_values) == int(grid.shape[0]):
            start = sum(count_values[:batch_index])
            end = start + count_values[batch_index]
            return grid[start:end], start, end
    if int(grid.shape[0]) == batch_size:
        return grid[batch_index : batch_index + 1], batch_index, batch_index + 1
    if batch_size == 1:
        return grid, 0, int(grid.shape[0])
    if int(grid.shape[0]) % batch_size == 0:
        per_sample = int(grid.shape[0]) // batch_size
        start = batch_index * per_sample
        end = start + per_sample
        return grid[start:end], start, end
    raise ValueError(f"Cannot split grid rows shape={tuple(grid.shape)} over batch_size={batch_size}")


def _visual_values_slice(
    values: torch.Tensor | None,
    *,
    full_grid: torch.Tensor | None,
    grid_start: int,
    grid_end: int,
    batch_index: int,
    batch_size: int,
    preserve_batch: bool = False,
) -> torch.Tensor | None:
    if values is None:
        return None
    if full_grid is not None:
        full_grid = full_grid.reshape(-1, 3)
        token_counts = full_grid.prod(-1).to(device="cpu", dtype=torch.long)
        token_start = int(token_counts[:grid_start].sum().item())
        token_end = int(token_counts[:grid_end].sum().item())
        if int(values.shape[0]) == int(token_counts.sum().item()):
            return values[token_start:token_end]
    if full_grid is None and values.ndim == 4 and grid_end > grid_start:
        return values[grid_start:grid_end]
    if values.ndim >= 3 and values.shape[0] == batch_size:
        return values[batch_index : batch_index + 1] if preserve_batch or values.ndim == 4 else values[batch_index]
    if batch_size == 1:
        return values
    return values[batch_index]


def generator_state_for_batch(model: Any, inputs: dict[str, Any], *, batch_size: int) -> torch.Tensor | None:
    """Return current normalized state [B,D] for the configured numeric route."""
    if not uses_gen_state(model.config.state_input_mode):
        return None
    state = inputs.get("state")
    if state is None:
        action_input = inputs.get("action_input")
        state = action_input.get("state") if isinstance(action_input, dict) else getattr(action_input, "state", None)
    if not isinstance(state, torch.Tensor):
        raise ValueError("Numeric generator state requires state or action_input.state as a tensor")
    if state.ndim == 3 and state.shape[1] > 0:
        state = state[:, -1]
    expected = (batch_size, model.config.max_state_dim)
    if state.ndim != 2 or tuple(state.shape) != expected:
        raise ValueError(f"Numeric generator state must be [B,D] or [B,T,D], with B,D={expected}")
    return state


def _get_batch_action_tensor(inputs: dict[str, Any]) -> torch.Tensor:
    actions = inputs.get("actions")
    if actions is not None:
        return actions
    action_input = inputs.get("action_input")
    if isinstance(action_input, dict):
        actions = action_input.get("action")
    else:
        actions = getattr(action_input, "action", None)
    if actions is None:
        raise KeyError("Video/action flow training batch requires 'actions' or action_input['action']")
    return actions


def _get_batch_action_mask(inputs: dict[str, Any]) -> torch.Tensor | None:
    mask = inputs.get("action_mask")
    if mask is not None:
        return mask
    action_input = inputs.get("action_input")
    if isinstance(action_input, dict):
        return action_input.get("action_mask")
    return getattr(action_input, "action_mask", None)


def _get_discrete_action_target(inputs: dict[str, Any]) -> torch.Tensor | None:
    target = inputs.get("discrete_action_target")
    if target is not None:
        return target
    action_input = inputs.get("action_input")
    if isinstance(action_input, dict):
        return action_input.get("discrete_action_target")
    return getattr(action_input, "discrete_action_target", None)


def _vae_norm_stats(model: Any, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    mean = getattr(model, "_vae_latents_mean", None)
    inv_std = getattr(model, "_vae_latents_inv_std", None)
    if mean is not None:
        mean = mean.to(device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    if inv_std is not None:
        inv_std = inv_std.to(device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    return mean, inv_std


def _packer_attention_mask_kwargs(model: Any) -> dict[str, Any]:
    config = getattr(model, "config", None)
    return {
        "generator_visibility_mode": str(getattr(config, "generator_visibility_mode", "all_visible")),
        "vision_frames_per_block": int(getattr(config, "generator_vision_frames_per_block", 1)),
        "action_tokens_per_block": getattr(config, "generator_action_tokens_per_block", None),
    }


def _domain_ids(model: Any, device: torch.device, *, enabled: bool = True) -> list[torch.Tensor] | None:
    return [torch.tensor(model.domain_id, device=device)] if enabled else None


def _filled_steps(count: int, value: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if int(count) <= 0:
        return None
    return torch.full((int(count),), value, device=device, dtype=dtype)


@dataclass(frozen=True)
class _ActionStreamSpec:
    name: str
    domain_aware: bool = False
    limit_to_raw_action_dim: bool = False


_ACTION_STREAMS = (
    _ActionStreamSpec("action", domain_aware=True, limit_to_raw_action_dim=True),
    _ActionStreamSpec("latent_action"),
    _ActionStreamSpec("mobility_action", domain_aware=True),
    _ActionStreamSpec("manipulation_action", domain_aware=True),
)


def _action_stream_timesteps(
    packed: dict[str, Any],
    value: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    enabled: set[str] | None = None,
) -> dict[str, torch.Tensor | None]:
    active = enabled if enabled is not None else {spec.name for spec in _ACTION_STREAMS}
    return {
        spec.name: (
            _filled_steps(
                int(packed[f"num_noisy_{spec.name}_tokens"]),
                value,
                device=device,
                dtype=dtype,
            )
            if spec.name in active
            else None
        )
        for spec in _ACTION_STREAMS
    }


def _action_stream_forward_kwargs(
    model: Any,
    packed: dict[str, Any],
    *,
    device: torch.device,
    timesteps: dict[str, torch.Tensor | None],
    token_overrides: dict[str, torch.Tensor | None] | None = None,
    domain_enabled: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Map every action stream through the same forward_tokens contract."""

    kwargs: dict[str, Any] = {
        "state_tokens": packed.get("state_tokens"),
        "state_sequence_indexes": packed.get("state_sequence_indexes"),
    }
    domain_enabled = domain_enabled or {}
    for spec in _ACTION_STREAMS:
        if token_overrides is None:
            tokens = packed[f"{spec.name}_tokens"]
            include_metadata = True
        else:
            latent = token_overrides.get(spec.name)
            tokens = [latent] if latent is not None else None
            include_metadata = latent is not None
        kwargs[f"{spec.name}_tokens"] = tokens
        for suffix in (
            "token_shapes",
            "sequence_indexes",
            "mse_loss_indexes",
            "noisy_frame_indexes",
        ):
            kwargs[f"{spec.name}_{suffix}"] = (
                packed[f"{spec.name}_{suffix}"] if include_metadata else None
            )
        kwargs[f"{spec.name}_timesteps"] = timesteps.get(spec.name)
        if spec.domain_aware:
            kwargs[f"{spec.name}_domain_ids"] = _domain_ids(
                model,
                device,
                enabled=bool(domain_enabled.get(spec.name, include_metadata)),
            )
    return kwargs


def _action_stream_flow_loss(
    predictions: list[torch.Tensor] | None,
    target: torch.Tensor | None,
    packed: dict[str, Any],
    spec: _ActionStreamSpec,
    *,
    mask: torch.Tensor | None = None,
    raw_action_dim: int | None = None,
) -> torch.Tensor | None:
    if predictions is None or target is None:
        return None
    noisy_indexes = packed[f"{spec.name}_noisy_frame_indexes"][0]
    if noisy_indexes.numel() == 0:
        return None
    pred = predictions[0][noisy_indexes]
    expected = target[noisy_indexes]
    if spec.limit_to_raw_action_dim and raw_action_dim is not None:
        pred = pred[..., :raw_action_dim]
        expected = expected[..., :raw_action_dim]
        if mask is not None:
            mask = mask[..., :raw_action_dim]
    if mask is None:
        return F.mse_loss(pred.float(), expected.float())
    selected_mask = mask[noisy_indexes].float()
    denominator = selected_mask.sum().clamp_min(1.0)
    return (((pred.float() - expected.float()) ** 2) * selected_mask).sum() / denominator


def _latent_action_enabled(model: Any) -> bool:
    return model.config.latent_action["enabled"]


def _action_factorization_enabled(model: Any) -> bool:
    return model.config.action_factorization["enabled"]


def _dream_forcing_enabled(model: Any) -> bool:
    return model.config.latent_action["dream_forcing"]


def _action_dims(model: Any) -> tuple[int, int, int]:
    return (
        model.config.latent_action["dim"],
        model.config.action_factorization["mobility_dim"],
        model.config.action_factorization["manipulation_dim"],
    )


def _split_factorized_actions(actions: torch.Tensor, model: Any) -> tuple[torch.Tensor, torch.Tensor]:
    _, mobility_dim, manipulation_dim = _action_dims(model)
    if actions.shape[-1] < mobility_dim:
        pad = actions.new_zeros(*actions.shape[:-1], mobility_dim - actions.shape[-1])
        mobility = torch.cat([actions, pad], dim=-1)
    else:
        mobility = actions[..., :mobility_dim]
    manip_end = mobility_dim + manipulation_dim
    if actions.shape[-1] >= manip_end:
        manipulation = actions[..., mobility_dim:manip_end]
    else:
        available = actions[..., mobility_dim:]
        pad = actions.new_zeros(*actions.shape[:-1], manipulation_dim - available.shape[-1])
        manipulation = torch.cat([available, pad], dim=-1)
    return mobility, manipulation


def _split_factorized_action_mask(mask: torch.Tensor | None, model: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if mask is None:
        return None, None
    _, mobility_dim, manipulation_dim = _action_dims(model)
    if mask.shape[-1] < mobility_dim:
        pad = mask.new_zeros(*mask.shape[:-1], mobility_dim - mask.shape[-1])
        mobility = torch.cat([mask, pad], dim=-1)
    else:
        mobility = mask[..., :mobility_dim]
    manip_end = mobility_dim + manipulation_dim
    if mask.shape[-1] >= manip_end:
        manipulation = mask[..., mobility_dim:manip_end]
    else:
        available = mask[..., mobility_dim:]
        pad = mask.new_zeros(*mask.shape[:-1], manipulation_dim - available.shape[-1])
        manipulation = torch.cat([available, pad], dim=-1)
    return mobility, manipulation


def _default_factorized_action_mask(actions: torch.Tensor, model: Any) -> torch.Tensor:
    _, mobility_dim, manipulation_dim = _action_dims(model)
    total_dim = mobility_dim + manipulation_dim
    mask = actions.new_zeros(*actions.shape[:-1], total_dim)
    valid_dim = min(int(actions.shape[-1]), total_dim)
    if valid_dim > 0:
        mask[..., :valid_dim] = 1.0
    return mask


def _visual_transition_latent_actions(
    video_latents: torch.Tensor,
    *,
    action_horizon: int,
    latent_dim: int,
) -> torch.Tensor:
    frame_features = video_latents.mean(dim=(-1, -2)).transpose(1, 2)
    if frame_features.shape[1] > 1:
        delta_features = frame_features[:, 1:] - frame_features[:, :-1]
    else:
        delta_features = frame_features
    absolute_features = frame_features
    if delta_features.shape[1] != action_horizon:
        delta_features = F.interpolate(
            delta_features.transpose(1, 2),
            size=action_horizon,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
    if absolute_features.shape[1] != action_horizon:
        absolute_features = F.interpolate(
            absolute_features.transpose(1, 2),
            size=action_horizon,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
    latent_actions = torch.cat([delta_features, absolute_features], dim=-1)
    if latent_actions.shape[-1] < latent_dim:
        pad = latent_actions.new_zeros(*latent_actions.shape[:-1], latent_dim - latent_actions.shape[-1])
        latent_actions = torch.cat([latent_actions, pad], dim=-1)
    return latent_actions[..., :latent_dim]


def _latent_actions_for_batch(
    inputs: dict[str, Any],
    *,
    model: Any,
    actions: torch.Tensor,
    video_latents: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    latent = inputs.get("latent_actions")
    latent_dim, _, _ = _action_dims(model)
    if latent is None:
        return _visual_transition_latent_actions(
            video_latents.to(device=device, dtype=dtype),
            action_horizon=actions.shape[1],
            latent_dim=latent_dim,
        )
    return latent.to(device=device, dtype=dtype)


def _unpack_forward_tokens_result(result: tuple, *, need_und_output: bool = False, return_kv: bool = False):
    preds_vision = result[0]
    preds_action = result[2]
    idx = 3
    und_kv_cache = None
    und_output = None
    if return_kv:
        und_kv_cache = result[idx]
        idx += 1
    if need_und_output:
        und_output = result[idx]
        idx += 1
    extra_preds = result[idx] if len(result) > idx and isinstance(result[idx], dict) else {}
    return preds_vision, preds_action, und_kv_cache, und_output, extra_preds


def _clean_from_flow(noisy: torch.Tensor, velocity: torch.Tensor, beta: torch.Tensor | float) -> torch.Tensor:
    return noisy - beta * velocity.to(dtype=noisy.dtype)


def _dreamed_vision_latents(
    *,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    noisy_frame_indexes: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    dreamed = clean.clone()
    if noisy_frame_indexes.numel() > 0:
        dreamed[:, :, noisy_frame_indexes, :, :] = _clean_from_flow(
            noisy[:, :, noisy_frame_indexes, :, :],
            velocity[:, :, noisy_frame_indexes, :, :],
            beta,
        )
    return dreamed.detach()


def _dreamed_sequence_tokens(
    *,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    noisy_frame_indexes: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    dreamed = clean.clone()
    if noisy_frame_indexes.numel() > 0:
        dreamed[noisy_frame_indexes] = _clean_from_flow(
            noisy[noisy_frame_indexes],
            velocity[noisy_frame_indexes],
            beta,
        )
    return dreamed.detach()


def _forward_training_tokens(
    model: Any,
    forward_kwargs: dict[str, Any],
    *,
    need_und_output: bool,
    enable_ki: bool,
    und_kv_cache: Any | None = None,
):
    if und_kv_cache is not None:
        run_kwargs = dict(forward_kwargs)
        run_kwargs["return_und_output"] = False
        preds_vision, preds_action, _, _, extra_preds = _unpack_forward_tokens_result(
            model.generator.forward_tokens(
                **run_kwargs,
                und_kv_cache=und_kv_cache,
            ),
            need_und_output=False,
            return_kv=False,
        )
        return preds_vision, preds_action, None, extra_preds, und_kv_cache

    if enable_ki:
        # This pass builds the same detached understander cache. Its generator
        # result is discarded, so it must not consume a memory candidate.
        cache_kwargs = dict(forward_kwargs, memory_context=None)
        ki_result = model.generator.forward_tokens(
            **cache_kwargs,
            return_und_kv_cache=True,
            insulate_action_gradients=True,
        )
        _, _, raw_und_kv_cache, und_output, _ = _unpack_forward_tokens_result(
            ki_result,
            need_und_output=need_und_output,
            return_kv=True,
        )
        run_kwargs = dict(forward_kwargs)
        run_kwargs["return_und_output"] = False
        preds_vision, preds_action, _, _, extra_preds = _unpack_forward_tokens_result(
            model.generator.forward_tokens(
                **run_kwargs,
                und_kv_cache=raw_und_kv_cache,
            ),
            need_und_output=False,
            return_kv=False,
        )
        return preds_vision, preds_action, und_output, extra_preds, raw_und_kv_cache

    result = model.generator.forward_tokens(**forward_kwargs)
    preds_vision, preds_action, _, und_output, extra_preds = _unpack_forward_tokens_result(
        result,
        need_und_output=need_und_output,
        return_kv=False,
    )
    return preds_vision, preds_action, und_output, extra_preds, None


def _encode_generator_images(model: Any, images: torch.Tensor, *, dtype: torch.dtype, deterministic: bool = False) -> torch.Tensor:
    """Encode shared-collator generator frames into normalized Wan VAE latents."""

    vae = getattr(model, "vae", None)
    if vae is None:
        raise KeyError(
            "Video/action flow batch has no 'video_latents'. Provide precomputed latents "
            "or use a versioned checkpoint that contains vae.* weights."
        )
    device = next(model.understander.parameters()).device
    x = images.to(device=device)
    if x.ndim != 5:
        raise ValueError(f"generator_images must be [B,T,C,H,W], got {tuple(x.shape)}")
    integer_pixels = not x.is_floating_point()
    x = x.to(dtype=torch.float32)
    if integer_pixels or float(x.detach().amax().item()) > 2.0:
        x = x / 127.5 - 1.0
    elif float(x.detach().amin().item()) >= 0.0:
        x = x * 2.0 - 1.0
    x = x.permute(0, 2, 1, 3, 4).contiguous()

    vae = vae.to(device=device)
    vae.eval()
    with torch.no_grad():
        encoded = vae.encode(x)
        if hasattr(encoded, "latent_dist"):
            latents = encoded.latent_dist.mode() if deterministic else encoded.latent_dist.sample()
        elif hasattr(encoded, "latents"):
            latents = encoded.latents
        elif isinstance(encoded, tuple):
            latents = encoded[0]
        else:
            latents = encoded
    latents = latents.to(dtype=dtype)
    mean, inv_std = _vae_norm_stats(model, device, dtype)
    if mean is not None and inv_std is not None:
        latents = (latents - mean) * inv_std
    return latents


def _get_video_latents(model: Any, inputs: dict[str, Any], *, dtype: torch.dtype) -> torch.Tensor:
    video_latents = inputs.get("video_latents")
    if video_latents is not None:
        return video_latents
    generator_images = inputs.get("generator_images")
    if generator_images is None:
        raise KeyError("Video/action flow training batch requires 'video_latents' or 'generator_images'")
    return _encode_generator_images(model, generator_images, dtype=dtype)


def run_mot_forward(
    model: Any,
    **inputs: Any,
) -> dict[str, Any]:
    """Execute the Video/action flow training forward pass."""
    inputs = _reject_historical_proprio(_text_only_understander_inputs(model, inputs))
    input_ids: torch.Tensor = inputs["input_ids"]
    attention_mask: torch.Tensor | None = inputs.get("attention_mask")
    token_type_ids: torch.Tensor | None = inputs.get("token_type_ids")
    native_position_ids: torch.Tensor | None = inputs.get("position_ids")
    pixel_values_videos: torch.Tensor | None = inputs.get("pixel_values_videos")
    video_grid_thw: torch.Tensor | None = inputs.get("video_grid_thw")
    und_ar_mask: torch.Tensor | None = inputs.get("und_ar_mask")
    pixel_values: torch.Tensor | None = inputs.get("pixel_values")
    image_grid_thw: torch.Tensor | None = inputs.get("image_grid_thw")
    visual_memory_pixel_values_videos: torch.Tensor | None = inputs.get("visual_memory_pixel_values_videos")
    visual_memory_video_grid_thw: torch.Tensor | None = inputs.get("visual_memory_video_grid_thw")
    visual_memory_pose_delta: torch.Tensor | None = inputs.get("visual_memory_pose_delta")
    visual_memory_frame_gaps: torch.Tensor | None = inputs.get("visual_memory_frame_gaps")
    visual_memory_global_step: int | None = inputs.get("visual_memory_global_step")
    visual_memory_image_counts_per_sample: torch.Tensor | None = inputs.get("visual_memory_image_counts_per_sample")
    condition_frame_mask: torch.Tensor | None = inputs.get("condition_frame_mask")
    visual_memory_image_counts_per_sample = (
        visual_memory_image_counts_per_sample.to(dtype=torch.long)
        if visual_memory_image_counts_per_sample is not None
        else None
    )
    compute_lm_loss = bool(inputs.get("compute_lm_loss", True))
    return_lm_logits = bool(inputs.get("return_lm_logits", False))
    return_lm_statistics = compute_lm_loss and bool(inputs.get("return_lm_statistics", False))
    prepared_lm_labels = prepare_mot_lm_labels(model, inputs) if compute_lm_loss else None

    dtype = next(model.understander.parameters()).dtype
    video_latents = _get_video_latents(model, inputs, dtype=dtype)
    actions = _get_batch_action_tensor(inputs)
    action_mask = _get_batch_action_mask(inputs)
    batch_size = video_latents.shape[0]
    state = generator_state_for_batch(model, inputs, batch_size=batch_size)
    device = video_latents.device
    supplied_noise, supplied_video_noise, supplied_time = inputs.get("noise"), inputs.get("video_noise"), inputs.get("time")
    for name, value, expected in (("noise", supplied_noise, actions.shape),
                                  ("video_noise", supplied_video_noise, video_latents.shape),
                                  ("time", supplied_time, (batch_size,))):
        if value is not None and (not isinstance(value, torch.Tensor) or value.shape != expected or not torch.isfinite(value).all()):
            raise ValueError(f"Video/action {name} must be a finite tensor with shape {tuple(expected)}")
    if supplied_time is not None and ((supplied_time < 0).any() or (supplied_time > 1).any()):
        raise ValueError("Video/action time must be in [0, 1]")

    video_latents = video_latents.to(dtype)
    actions = actions.to(device=device, dtype=dtype)
    if action_mask is not None:
        action_mask = action_mask.to(device=device, dtype=dtype)
    use_latent_action = _latent_action_enabled(model)
    use_action_factorization = _action_factorization_enabled(model)
    use_dream_forcing = _dream_forcing_enabled(model)
    if use_dream_forcing and not use_latent_action:
        raise RuntimeError("Video/action flow Dream Forcing requires latent-action to be enabled.")
    if use_action_factorization and action_mask is None:
        action_mask = _default_factorized_action_mask(actions, model)
    latent_actions = (
        _latent_actions_for_batch(
            inputs,
            model=model,
            actions=actions,
            video_latents=video_latents,
            dtype=dtype,
            device=device,
        )
        if use_latent_action
        else None
    )
    mobility_actions, manipulation_actions = (
        _split_factorized_actions(actions, model) if use_action_factorization else (None, None)
    )
    mobility_action_mask, manipulation_action_mask = (
        _split_factorized_action_mask(action_mask, model) if use_action_factorization else (None, None)
    )

    total_vision_loss = video_latents.new_zeros(())
    stream_loss_totals = {
        spec.name: video_latents.new_zeros(())
        for spec in _ACTION_STREAMS
    }
    total_lm_sum = video_latents.new_zeros((), dtype=torch.float32)
    total_lm_count = video_latents.new_zeros((), dtype=torch.long)
    total_discrete_action_raw_loss = video_latents.new_zeros(())
    total_discrete_action_loss = video_latents.new_zeros(())
    discrete_action_loss_count = 0
    enable_ki = knowledge_insulation_enabled(getattr(model, "config", None))
    discrete_classifier = model._discrete_action_classifier()
    discrete_action_target = _get_discrete_action_target(inputs)
    lm_logits_out = None
    lm_labels_out = None
    lm_sample_sums = video_latents.new_zeros(batch_size, dtype=torch.float64) if return_lm_statistics else None
    lm_sample_counts = video_latents.new_zeros(batch_size, dtype=torch.long) if return_lm_statistics else None

    cognitive_visual_features = _pool_cognitive_map_visual_features(model, inputs, batch_size)
    sample_action_losses, sample_total_losses, memory_candidates = [], [], []

    from enactive.modeling.models.layerwise.video_action_flow.mot_forward_loop import run_mot_batch_loop
    _loop_out = run_mot_batch_loop({
        "action_mask": action_mask,
        "actions": actions,
        "attention_mask": attention_mask,
        "batch_size": batch_size,
        "cognitive_visual_features": cognitive_visual_features,
        "compute_lm_loss": compute_lm_loss,
        "condition_frame_mask": condition_frame_mask,
        "device": device,
        "discrete_action_loss_count": discrete_action_loss_count,
        "discrete_action_target": discrete_action_target,
        "discrete_classifier": discrete_classifier,
        "dtype": dtype,
        "enable_ki": enable_ki,
        "image_grid_thw": image_grid_thw,
        "input_ids": input_ids,
        "inputs": inputs,
        "latent_actions": latent_actions,
        "lm_labels_out": lm_labels_out,
        "lm_logits_out": lm_logits_out,
        "lm_sample_counts": lm_sample_counts,
        "lm_sample_sums": lm_sample_sums,
        "manipulation_action_mask": manipulation_action_mask,
        "manipulation_actions": manipulation_actions,
        "memory_candidates": memory_candidates,
        "mobility_action_mask": mobility_action_mask,
        "mobility_actions": mobility_actions,
        "model": model,
        "native_position_ids": native_position_ids,
        "pixel_values": pixel_values,
        "pixel_values_videos": pixel_values_videos,
        "prepared_lm_labels": prepared_lm_labels,
        "return_lm_logits": return_lm_logits,
        "return_lm_statistics": return_lm_statistics,
        "sample_action_losses": sample_action_losses,
        "sample_total_losses": sample_total_losses,
        "state": state,
        "stream_loss_totals": stream_loss_totals,
        "supplied_noise": supplied_noise,
        "supplied_time": supplied_time,
        "supplied_video_noise": supplied_video_noise,
        "token_type_ids": token_type_ids,
        "total_discrete_action_loss": total_discrete_action_loss,
        "total_discrete_action_raw_loss": total_discrete_action_raw_loss,
        "total_lm_count": total_lm_count,
        "total_lm_sum": total_lm_sum,
        "total_vision_loss": total_vision_loss,
        "und_ar_mask": und_ar_mask,
        "use_action_factorization": use_action_factorization,
        "use_dream_forcing": use_dream_forcing,
        "use_latent_action": use_latent_action,
        "video_grid_thw": video_grid_thw,
        "video_latents": video_latents,
        "visual_memory_frame_gaps": visual_memory_frame_gaps,
        "visual_memory_global_step": visual_memory_global_step,
        "visual_memory_image_counts_per_sample": visual_memory_image_counts_per_sample,
        "visual_memory_pixel_values_videos": visual_memory_pixel_values_videos,
        "visual_memory_pose_delta": visual_memory_pose_delta,
        "visual_memory_video_grid_thw": visual_memory_video_grid_thw,
    })
    discrete_action_loss_count = _loop_out["discrete_action_loss_count"]
    lm_labels_out = _loop_out["lm_labels_out"]
    lm_logits_out = _loop_out["lm_logits_out"]
    total_discrete_action_loss = _loop_out["total_discrete_action_loss"]
    total_discrete_action_raw_loss = _loop_out["total_discrete_action_raw_loss"]
    total_lm_count = _loop_out["total_lm_count"]
    total_lm_sum = _loop_out["total_lm_sum"]
    total_vision_loss = _loop_out["total_vision_loss"]

    vision_loss = total_vision_loss / batch_size
    stream_losses = {
        name: total / batch_size
        for name, total in stream_loss_totals.items()
    }
    action_loss = stream_losses["action"]
    latent_action_loss = stream_losses["latent_action"]
    mobility_action_loss = stream_losses["mobility_action"]
    manipulation_action_loss = stream_losses["manipulation_action"]
    loss_lm = total_lm_sum / total_lm_count.clamp_min(1)
    if discrete_action_loss_count > 0:
        loss_discrete_action = total_discrete_action_raw_loss / discrete_action_loss_count
        loss_discrete_action_weighted = total_discrete_action_loss / discrete_action_loss_count
    else:
        loss_discrete_action = video_latents.new_zeros(())
        loss_discrete_action_weighted = video_latents.new_zeros(())
    dream_forcing_loss = video_latents.new_zeros(())
    if use_latent_action or use_action_factorization:
        action_terms = []
        if not use_action_factorization:
            action_terms.append(action_loss)
            if use_dream_forcing:
                dream_forcing_loss = action_loss
        if use_latent_action:
            action_terms.append(latent_action_loss)
        if use_action_factorization:
            action_terms.extend([mobility_action_loss, manipulation_action_loss])
            if use_dream_forcing:
                dream_forcing_loss = mobility_action_loss + manipulation_action_loss
        action_loss = sum(action_terms, video_latents.new_zeros(()))
    loss = vision_loss + action_loss + loss_lm + loss_discrete_action_weighted
    output = {
        "loss": loss,
        "loss_action": action_loss,
        "vision_loss": vision_loss,
        "action_loss": action_loss,
    }
    if inputs.get("return_loss_per_sample", False) or memory_candidates:
        output["loss_action_per_sample"] = torch.stack(sample_action_losses)
        output["loss_per_sample"] = torch.stack(sample_total_losses)
    if memory_candidates:
        output["memory_state"] = GeneratorMemoryState.concatenate(memory_candidates)
    if compute_lm_loss:
        output.update(loss_lm=loss_lm, loss_lm_sum=total_lm_sum, lm_valid_token_count=total_lm_count)
    if use_latent_action:
        output["latent_action_loss"] = latent_action_loss
    if use_action_factorization:
        output["mobility_action_loss"] = mobility_action_loss
        output["manipulation_action_loss"] = manipulation_action_loss
    if use_dream_forcing:
        output["dream_forcing_loss"] = dream_forcing_loss
    if discrete_classifier is not None:
        output["loss_discrete_action"] = loss_discrete_action
        output["loss_discrete_action_weighted"] = loss_discrete_action_weighted
    if return_lm_logits and lm_logits_out is not None:
        output["lm_logits"] = lm_logits_out
        output["lm_labels"] = lm_labels_out
    if return_lm_statistics:
        output.update(
            lm_loss_sum_per_sample=lm_sample_sums,
            lm_valid_tokens_per_sample=lm_sample_counts,
        )
    return output


@torch.no_grad()
def build_mot_understander_condition(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Build the reusable Video/action flow MoT understander condition for action generation."""
    inputs = _reject_historical_proprio(_text_only_understander_inputs(model, inputs))

    from diffusers.schedulers import UniPCMultistepScheduler

    vision_latents: torch.Tensor | None = inputs.get("vision_latents")
    input_ids: torch.Tensor = inputs["input_ids"]
    attention_mask: torch.Tensor | None = inputs.get("attention_mask")
    token_type_ids: torch.Tensor | None = inputs.get("token_type_ids")
    native_position_ids: torch.Tensor | None = inputs.get("position_ids")
    pixel_values_videos: torch.Tensor | None = inputs.get("pixel_values_videos")
    video_grid_thw: torch.Tensor | None = inputs.get("video_grid_thw")
    pixel_values: torch.Tensor | None = inputs.get("pixel_values")
    image_grid_thw: torch.Tensor | None = inputs.get("image_grid_thw")
    visual_memory_pixel_values_videos: torch.Tensor | None = inputs.get("visual_memory_pixel_values_videos")
    visual_memory_video_grid_thw: torch.Tensor | None = inputs.get("visual_memory_video_grid_thw")
    visual_memory_pose_delta: torch.Tensor | None = inputs.get("visual_memory_pose_delta")
    visual_memory_frame_gaps: torch.Tensor | None = inputs.get("visual_memory_frame_gaps")
    visual_memory_image_counts_per_sample: torch.Tensor | None = inputs.get("visual_memory_image_counts_per_sample")
    und_ar_mask: torch.Tensor | None = inputs.get("und_ar_mask")
    num_steps = int(inputs.get("num_inference_steps", model.config.num_inference_steps))
    return_und_output = model._discrete_action_classifier() is not None

    device = next(model.understander.parameters()).device
    dtype = next(model.understander.parameters()).dtype

    if vision_latents is None:
        generator_images = inputs.get("generator_images")
        if generator_images is None:
            raise ValueError("Video/action inference requires vision_latents or generator_images; online checkpoints must declare policy_input.generator_image_view")
        vision_latents = _encode_generator_images(model, generator_images, dtype=dtype, deterministic=True)
    vision_latents = vision_latents.to(device=device, dtype=dtype)
    input_ids = input_ids.to(device=device)
    if input_ids.ndim == 2:
        if input_ids.shape[0] != 1:
            raise ValueError("Video/action inference expects one prompt per request")
        input_ids = input_ids[0]
    if attention_mask is not None:
        attention_mask = attention_mask.to(device=device)
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device=device)
    if native_position_ids is not None:
        native_position_ids = native_position_ids.to(device=device)
    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.to(device=device)
    if video_grid_thw is not None:
        video_grid_thw = video_grid_thw.to(device=device)
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=device)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw.to(device=device)
    if visual_memory_pixel_values_videos is not None:
        visual_memory_pixel_values_videos = visual_memory_pixel_values_videos.to(device=device)
    if visual_memory_video_grid_thw is not None:
        visual_memory_video_grid_thw = visual_memory_video_grid_thw.to(device=device)
    if visual_memory_pose_delta is not None:
        visual_memory_pose_delta = visual_memory_pose_delta.to(device=device)
    if visual_memory_frame_gaps is not None:
        visual_memory_frame_gaps = visual_memory_frame_gaps.to(device=device)
    if visual_memory_image_counts_per_sample is not None:
        visual_memory_image_counts_per_sample = visual_memory_image_counts_per_sample.to(device=device)
    if und_ar_mask is not None:
        und_ar_mask = und_ar_mask.to(device=device)

    cognitive_visual_features = _pool_cognitive_map_visual_features(model, inputs, 1)
    (
        geometry_inputs, geometry_span, cognitive_inputs, cognitive_span,
        attention_mask, und_ar_mask,
    ) = _prepare_memory_conditioning(
        model, inputs, batch_index=0, batch_size=1,
        pad_mask=attention_mask, ar_mask=und_ar_mask, target_device=device,
        cognitive_visual_features=cognitive_visual_features,
    )

    use_latent_action = _latent_action_enabled(model)
    use_action_factorization = _action_factorization_enabled(model)
    latent_dim, mobility_dim, manipulation_dim = _action_dims(model)
    initial_latent_action_latents = (
        torch.randn(model.action_horizon, latent_dim, device=device, dtype=dtype)
        if use_latent_action
        else None
    )
    if use_action_factorization:
        initial_action_latents = None
        initial_mobility_action_latents = torch.randn(
            model.action_horizon,
            mobility_dim,
            device=device,
            dtype=dtype,
        )
        initial_manipulation_action_latents = torch.randn(
            model.action_horizon,
            manipulation_dim,
            device=device,
            dtype=dtype,
        )
    else:
        initial_action_latents = torch.randn(
            model.action_horizon,
            model.action_dim,
            device=device,
            dtype=dtype,
        )
        initial_mobility_action_latents = None
        initial_manipulation_action_latents = None

    latent_t = vision_latents.shape[2]
    state = generator_state_for_batch(model, inputs, batch_size=1)
    packed = pack_single_sample(
        input_ids=input_ids,
        state_tokens=state,
        vision_latents=vision_latents,
        action_tokens=initial_action_latents,
        latent_action_tokens=initial_latent_action_latents,
        mobility_action_tokens=initial_mobility_action_latents,
        manipulation_action_tokens=initial_manipulation_action_latents,
        transformer_config=model.generator.config,
        condition_vision_frame_indexes=list(range(latent_t)),
        condition_action_frame_indexes=[],
        vae_scale_factor_temporal=model.config.vae_scale_factor_temporal,
        fps=model.config.fps if model.generator.config.enable_fps_modulation else None,
        **_packer_attention_mask_kwargs(model),
        device=device,
    )

    scheduler = UniPCMultistepScheduler()
    scheduler.set_timesteps(num_steps, device=device)

    action_stream_timesteps = _action_stream_timesteps(
        packed,
        0.0,
        device=device,
        dtype=dtype,
    )
    condition_result = model.generator.forward_tokens(
        understander=model.understander,
        input_ids=packed["input_ids"],
        text_indexes=packed["text_indexes"],
        position_ids=packed["position_ids"],
        und_len=packed["und_len"],
        sequence_length=packed["sequence_length"],
        gen_attn_mask=packed.get("gen_attn_mask"),
        vision_tokens=packed["vision_tokens"],
        vision_token_shapes=packed["vision_token_shapes"],
        vision_sequence_indexes=packed["vision_sequence_indexes"],
        vision_mse_loss_indexes=packed["vision_mse_loss_indexes"],
        vision_timesteps=torch.empty(0, device=device, dtype=dtype),
        vision_noisy_frame_indexes=packed["vision_noisy_frame_indexes"],
        **_action_stream_forward_kwargs(
            model,
            packed,
            device=device,
            timesteps=action_stream_timesteps,
            domain_enabled={
                "action": not use_action_factorization,
                "mobility_action": use_action_factorization,
                "manipulation_action": use_action_factorization,
            },
        ),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
        visual_memory_video_grid_thw=visual_memory_video_grid_thw,
        visual_memory_pose_delta=visual_memory_pose_delta,
        visual_memory_frame_gaps=visual_memory_frame_gaps,
        visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
        visual_memory_view_indices=inputs.get("visual_memory_view_indices"),
        visual_memory_sample_indices=inputs.get("visual_memory_sample_indices"),
        und_ar_mask=und_ar_mask,
        und_pad_mask=attention_mask,
        token_type_ids=token_type_ids,
        understander_position_ids=native_position_ids,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        geometry_inputs_embeds=geometry_inputs.get("geometry_inputs_embeds"),
        geometry_token_spans=geometry_span,
        cognitive_map_inputs_embeds=cognitive_inputs.get("geometry_inputs_embeds"),
        cognitive_map_token_spans=cognitive_span,
        return_und_kv_cache=True,
        return_und_output=return_und_output,
    )
    _, _, und_kv_cache, und_output, _ = _unpack_forward_tokens_result(
        condition_result,
        need_und_output=return_und_output,
        return_kv=True,
    )

    understander_condition = {
        "understander": model.understander,
        "packed": packed,
        "scheduler": scheduler,
        "initial_action_latents": initial_action_latents,
        "initial_latent_action_latents": initial_latent_action_latents,
        "initial_mobility_action_latents": initial_mobility_action_latents,
        "initial_manipulation_action_latents": initial_manipulation_action_latents,
        "num_noisy_action_tokens": packed["num_noisy_action_tokens"],
        "num_noisy_latent_action_tokens": packed["num_noisy_latent_action_tokens"],
        "num_noisy_mobility_action_tokens": packed["num_noisy_mobility_action_tokens"],
        "num_noisy_manipulation_action_tokens": packed["num_noisy_manipulation_action_tokens"],
        "und_kv_cache": und_kv_cache,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "visual_memory_pixel_values_videos": visual_memory_pixel_values_videos,
        "visual_memory_video_grid_thw": visual_memory_video_grid_thw,
        "visual_memory_pose_delta": visual_memory_pose_delta,
        "visual_memory_frame_gaps": visual_memory_frame_gaps,
        "visual_memory_image_counts_per_sample": visual_memory_image_counts_per_sample,
        "und_ar_mask": und_ar_mask,
        "und_pad_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "und_output": und_output,
        "use_latent_action": use_latent_action,
        "use_action_factorization": use_action_factorization,
        "memory_inputs": {key: inputs[key] for key in (
            "memory_state", "memory_active_mask", "memory_temporal_position", "memory_bypass",
        ) if key in inputs},
    }
    return {
        "understander_condition": understander_condition,
        "und_pad_mask": attention_mask,
        "valid": True,
    }


@torch.no_grad()
def generate_mot_policy_action(
    model: Any,
    understander_condition: dict[str, Any],
    *,
    action_dim: int | None = None,
    num_samples: int = 1,
    smooth_sigma: float = 0.0,
    chunk_ensemble: int = 1,
    act_lambda: float = 0.1,
    initial_noise: torch.Tensor | None = None,
    **_: Any,
) -> BatchFeature:
    """Denoise action tokens from a Video/action flow MoT understander condition."""

    sample_index = 0
    use_latent_action = bool(
        understander_condition.get("use_latent_action", _latent_action_enabled(model))
    )
    use_action_factorization = bool(
        understander_condition.get("use_action_factorization", _action_factorization_enabled(model))
    )
    denoise_streams = (
        (["latent_action"] if use_latent_action else [])
        + (["mobility_action", "manipulation_action"] if use_action_factorization else ["action"])
    )
    explicit_action_noise = None
    if initial_noise is not None:
        if (not isinstance(initial_noise, torch.Tensor) or initial_noise.ndim != 3
                or initial_noise.shape[:2] != (1, model.action_horizon)
                or initial_noise.shape[-1] not in {model.action_dim, model.raw_action_dim}
                or not torch.isfinite(initial_noise).all()):
            raise ValueError("initial_noise must be finite [1, action_horizon, action_dim]")
        explicit_action_noise = initial_noise[0]
        if explicit_action_noise.shape[-1] < model.action_dim:
            explicit_action_noise = F.pad(explicit_action_noise, (0, model.action_dim - explicit_action_noise.shape[-1]))

    def _run_once() -> BatchFeature:
        nonlocal sample_index
        final_memory_state = None
        packed = dict(understander_condition["packed"])
        scheduler = copy.deepcopy(understander_condition["scheduler"])
        understander = understander_condition["understander"]
        stream_latents: dict[str, torch.Tensor] = {}
        for name in denoise_streams:
            initial = understander_condition[f"initial_{name}_latents"]
            if initial is None:
                raise RuntimeError(f"Video/action flow action generation is missing initial {name} latents")
            stream_latents[name] = initial.clone() if sample_index == 0 else torch.randn_like(initial)
        if sample_index == 0 and explicit_action_noise is not None:
            if use_action_factorization:
                mobility_noise, manipulation_noise = _split_factorized_actions(explicit_action_noise, model)
                stream_latents["mobility_action"] = mobility_noise.to(stream_latents["mobility_action"])
                stream_latents["manipulation_action"] = manipulation_noise.to(stream_latents["manipulation_action"])
            else:
                stream_latents["action"] = explicit_action_noise.to(stream_latents["action"])
        sample_index += 1
        reference_latents = stream_latents["mobility_action" if use_action_factorization else "action"]
        if reference_latents is None:
            raise RuntimeError("Video/action flow action generation has no action latents to denoise.")
        device = reference_latents.device
        dtype = reference_latents.dtype

        for t in scheduler.timesteps:
            memory_context = _memory_context(model, understander_condition.get("memory_inputs", {}), create_graph=False)
            t_val = t.item()
            action_stream_timesteps = _action_stream_timesteps(
                packed,
                t_val,
                device=device,
                dtype=dtype,
                enabled=set(denoise_streams),
            )

            result = model.generator.forward_tokens(
                understander=understander,
                input_ids=packed["input_ids"],
                text_indexes=packed["text_indexes"],
                position_ids=packed["position_ids"],
                und_len=packed["und_len"],
                sequence_length=packed["sequence_length"],
                gen_attn_mask=packed.get("gen_attn_mask"),
                vision_tokens=packed["vision_tokens"],
                vision_token_shapes=packed["vision_token_shapes"],
                vision_sequence_indexes=packed["vision_sequence_indexes"],
                vision_mse_loss_indexes=packed["vision_mse_loss_indexes"],
                vision_timesteps=torch.empty(0, device=device, dtype=dtype),
                vision_noisy_frame_indexes=packed["vision_noisy_frame_indexes"],
                **_action_stream_forward_kwargs(
                    model,
                    packed,
                    device=device,
                    timesteps=action_stream_timesteps,
                    token_overrides=stream_latents,
                    domain_enabled={name: name in stream_latents for name in denoise_streams},
                ),
                und_ar_mask=understander_condition.get("und_ar_mask"),
                und_pad_mask=understander_condition.get("und_pad_mask"),
                und_kv_cache=understander_condition.get("und_kv_cache"),
                memory_context=memory_context,
            )
            if memory_context is not None:
                final_memory_state = memory_context.candidate_state()
            _, preds_action, _, _, extra_preds = _unpack_forward_tokens_result(result)

            stream_predictions = {"action": preds_action, **extra_preds}
            velocity_parts: list[torch.Tensor] = []
            for name in denoise_streams:
                predictions = stream_predictions.get(name)
                if predictions is None:
                    raise RuntimeError(f"Video/action flow generator did not return {name} predictions")
                velocity = predictions[0]
                if name == "action" and model.raw_action_dim < model.action_dim:
                    velocity = velocity.clone()
                    velocity[:, model.raw_action_dim :] = 0.0
                velocity_parts.append(velocity)

            velocity_joint = torch.cat(velocity_parts, dim=-1)
            latents_joint = torch.cat([stream_latents[name] for name in denoise_streams], dim=-1)
            latents_joint = scheduler.step(
                velocity_joint.unsqueeze(0),
                t,
                latents_joint.unsqueeze(0),
                return_dict=False,
            )[0].squeeze(0)
            offset = 0
            for name in denoise_streams:
                dim = int(stream_latents[name].shape[-1])
                stream_latents[name] = latents_joint[:, offset : offset + dim]
                offset += dim
                if name == "action" and model.raw_action_dim < model.action_dim:
                    stream_latents[name][:, model.raw_action_dim :] = 0.0

        if use_action_factorization:
            action_full = torch.cat(
                [stream_latents["mobility_action"], stream_latents["manipulation_action"]],
                dim=-1,
            ).unsqueeze(0)
        else:
            action_full = stream_latents["action"].unsqueeze(0)
        result = BatchFeature({"action_pred": action_full, "valid": True})
        if final_memory_state is not None:
            result["memory_state"] = final_memory_state
        return result

    outputs = model._apply_action_sampling_postprocess(
        _run_once,
        num_samples=num_samples,
        smooth_sigma=smooth_sigma,
        chunk_ensemble=chunk_ensemble,
        act_lambda=act_lambda,
    )
    action_full = outputs["action_pred"]
    resolved_dim = model.raw_action_dim if action_dim is None else int(action_dim)
    outputs["action_pred"] = action_full[:, :, :resolved_dim]
    outputs["action_pred_full"] = action_full
    if use_action_factorization:
        _, mobility_dim, manipulation_dim = _action_dims(model)
        outputs["mobility_action_pred_full"] = action_full[:, :, :mobility_dim]
        outputs["manipulation_action_pred_full"] = action_full[
            :,
            :,
            mobility_dim : mobility_dim + manipulation_dim,
        ]
    model._predict_discrete_action_from_hidden(
        outputs,
        und_output=(
            understander_condition["und_output"].unsqueeze(0)
            if understander_condition.get("und_output") is not None
            else None
        ),
        und_pad_mask=understander_condition.get("und_pad_mask"),
        und_ar_mask=understander_condition.get("und_ar_mask"),
    )
    outputs["valid"] = True
    return outputs

class TrainingBatchAdapter:
    """Expose shared VLA action fields to the Video/action flow forward contract."""

    def __init__(self, *, compute_lm_loss: bool) -> None:
        self.compute_lm_loss = bool(compute_lm_loss)

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        adapted = dict(batch)
        if "actions" not in adapted and "action" in adapted:
            adapted["actions"] = adapted["action"]
        action_input = adapted.get("action_input")
        if isinstance(action_input, (dict, BatchFeature)) and "action" in action_input:
            adapted.setdefault("actions", action_input["action"])
            if "action_mask" in action_input:
                adapted.setdefault("action_mask", action_input["action_mask"])
        elif hasattr(action_input, "action"):
            adapted.setdefault("actions", action_input.action)
            if hasattr(action_input, "action_mask"):
                adapted.setdefault("action_mask", action_input.action_mask)
        adapted["compute_lm_loss"] = self.compute_lm_loss
        return adapted
