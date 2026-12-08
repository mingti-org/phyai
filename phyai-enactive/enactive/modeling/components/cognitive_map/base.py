from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


def pool_cognitive_map_visual_features(
    config,
    *,
    model,
    visual_memory_host,
    pixel_values_videos: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None = None,
    batch_size: int,
    sample_indices: torch.Tensor | None = None,
    view_indices: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Pool only supplied history frames into sample-aligned visual slots.

    Each host owns its native temporal representation. Views of the same
    sample must share that timeline and are averaged at corresponding steps.
    Absent history remains absent; current-image inputs are never substituted.
    """
    if not config.get("enabled", False) or not config.get("use_visual", True) or pixel_values_videos is None:
        return None
    if batch_size <= 0:
        raise ValueError("Cognitive-map visual history requires a positive batch size")
    if sample_indices is not None and (
        sample_indices.ndim != 1 or sample_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Cognitive-map history sample indices must be integer [M]")
    if view_indices is not None and (
        view_indices.ndim not in (1, 2) or view_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Cognitive-map history view indices must be integer [V] or [M,V]")
    with torch.no_grad() if config.get("freeze_visual_vit", True) else nullcontext():
        streams = visual_memory_host.pooled_history_features(model, pixel_values_videos, video_grid_thw)
    samples = list(range(batch_size)) if sample_indices is None else sample_indices.reshape(-1).tolist()
    views = int(view_indices.shape[-1]) if view_indices is not None else (
        int(pixel_values_videos.shape[1]) if pixel_values_videos.ndim == 6 else 1
    )
    if len(streams) != len(samples) * views or not streams:
        raise ValueError("Cognitive-map history streams must match the explicit sample/view axes")
    if len(set(samples)) != len(samples) or any(index < 0 or index >= batch_size for index in samples):
        raise ValueError("Cognitive-map history sample indices must be distinct valid batch indices")
    rows = []
    for index in range(len(samples)):
        group = streams[index * views:(index + 1) * views]
        if any(item.shape != group[0].shape for item in group):
            raise ValueError("Cognitive-map history views must share temporal steps and feature width")
        rows.append(torch.stack(group).mean(dim=0))
    padded = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0.0)
    result = padded.new_zeros((batch_size, *padded.shape[1:]))
    return result.index_copy(0, torch.tensor(samples, device=result.device), padded)


@dataclass
class CognitiveMapOutput:
    tokens: torch.Tensor | None = None
    token_mask: torch.Tensor | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)


class NullCognitiveMapEncoder(nn.Module):
    def forward(self, *args, **kwargs) -> CognitiveMapOutput:
        del args, kwargs
        return CognitiveMapOutput()


def _sinusoidal_grid(pose_delta: torch.Tensor, grid_dim: int) -> torch.Tensor:
    """Encode normalized local dx/dy/dz/dyaw as a compact multi-scale grid code."""

    if grid_dim <= 0:
        return pose_delta.new_zeros((*pose_delta.shape[:-1], 0))
    pose = pose_delta[..., :4]
    num_freqs = max(1, math.ceil(grid_dim / (pose.shape[-1] * 2)))
    freqs = torch.pow(
        pose.new_tensor(2.0),
        torch.arange(num_freqs, device=pose.device, dtype=pose.dtype),
    )
    angles = pose.unsqueeze(-1) * freqs.view(*([1] * pose.ndim), num_freqs) * math.pi
    code = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)
    if code.shape[-1] >= grid_dim:
        return code[..., :grid_dim]
    return F.pad(code, (0, grid_dim - code.shape[-1]))


def _build_meta_features(
    pose_delta: torch.Tensor,
    frame_gaps: torch.Tensor | None,
    *,
    meta_dim: int,
) -> torch.Tensor:
    if meta_dim <= 0:
        return pose_delta.new_zeros((*pose_delta.shape[:2], 0))
    batch, slots = pose_delta.shape[:2]
    if frame_gaps is None:
        age = torch.linspace(1.0, 0.0, slots, device=pose_delta.device, dtype=pose_delta.dtype)
        age = age.view(1, slots).expand(batch, -1)
    else:
        age = frame_gaps.to(device=pose_delta.device, dtype=pose_delta.dtype).abs()
        denom = age.amax(dim=1, keepdim=True).clamp_min(1.0)
        age = (age / denom).clamp(0.0, 1.0)

    dist = pose_delta[..., :3].norm(dim=-1).clamp(0.0, 3.0) / 3.0
    yaw = pose_delta[..., 3].abs().clamp(0.0, 3.0) / 3.0
    valid = torch.ones_like(age)
    current = torch.zeros_like(age)
    current[:, -1] = 1.0
    feats = torch.stack([age, dist, yaw, valid, current], dim=-1)
    if feats.shape[-1] >= meta_dim:
        return feats[..., :meta_dim]
    return F.pad(feats, (0, meta_dim - feats.shape[-1]))


class SlotMLPCognitiveMapEncoder(nn.Module):
    """Minimal slot-aware CognitiveMap encoder.

    Input slots are ordered causal map slots from the existing understander
    window.  The module intentionally avoids free attention in v0 because the
    standalone probe found fixed slot MLPs more stable.
    """

    def __init__(
        self,
        *,
        und_hidden_size: int,
        num_slots: int = 8,
        num_tokens: int = 4,
        visual_input_dim: int | None = None,
        visual_dim: int = 256,
        grid_dim: int = 48,
        meta_dim: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        use_visual: bool = True,
        use_grid: bool = True,
        use_pose: bool = True,
        zero_current_visual: bool = True,
    ) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.num_tokens = int(num_tokens)
        self.visual_dim = int(visual_dim)
        self.grid_dim = int(grid_dim)
        self.meta_dim = int(meta_dim)
        self.hidden_dim = int(hidden_dim)
        self.und_hidden_size = int(und_hidden_size)
        self.use_visual = bool(use_visual)
        self.use_grid = bool(use_grid)
        self.use_pose = bool(use_pose)
        self.zero_current_visual = bool(zero_current_visual)

        self.visual_proj = None
        if visual_input_dim is not None:
            self.visual_proj = nn.Sequential(
                nn.Linear(int(visual_input_dim), self.visual_dim),
                nn.LayerNorm(self.visual_dim),
            )

        pose_dim = 4 if self.use_pose else 0
        grid_in_dim = self.grid_dim if self.use_grid else 0
        visual_in_dim = self.visual_dim if self.use_visual else 0
        slot_dim = pose_dim + grid_in_dim + visual_in_dim + self.meta_dim
        self.slot_embedding = nn.Parameter(torch.zeros(self.num_slots, slot_dim))
        nn.init.normal_(self.slot_embedding, mean=0.0, std=0.02)

        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(self.num_slots * self.hidden_dim),
            nn.Linear(self.num_slots * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.num_tokens * self.und_hidden_size),
        )
        self.out_norm = nn.LayerNorm(self.und_hidden_size)

    def _pad_or_trim_slots(self, value: torch.Tensor, *, fill: float = 0.0) -> torch.Tensor:
        slots = int(value.shape[1])
        if slots == self.num_slots:
            return value
        if slots > self.num_slots:
            return value[:, -self.num_slots :]
        pad_shape = (value.shape[0], self.num_slots - slots, *value.shape[2:])
        pad = value.new_full(pad_shape, fill)
        return torch.cat([pad, value], dim=1)

    def forward(
        self,
        *,
        pose_delta: torch.Tensor | None,
        frame_gaps: torch.Tensor | None = None,
        visual_features: torch.Tensor | None = None,
    ) -> CognitiveMapOutput:
        if pose_delta is None:
            return CognitiveMapOutput()
        target_dtype = self.slot_embedding.dtype
        target_device = self.slot_embedding.device
        pose = self._pad_or_trim_slots(pose_delta.to(device=target_device, dtype=target_dtype))
        gaps = None
        if frame_gaps is not None:
            gaps = self._pad_or_trim_slots(frame_gaps.to(device=target_device), fill=0.0)

        parts = []
        if self.use_pose:
            parts.append(pose[..., :4].clamp(-3.0, 3.0))
        if self.use_grid:
            parts.append(_sinusoidal_grid(pose, self.grid_dim))
        if self.use_visual:
            if visual_features is None:
                visual = pose.new_zeros((pose.shape[0], pose.shape[1], self.visual_dim))
            else:
                visual = self._pad_or_trim_slots(visual_features.to(device=target_device, dtype=target_dtype))
                if self.visual_proj is not None:
                    visual = self.visual_proj(visual)
                if self.zero_current_visual and visual.shape[1] > 0:
                    visual = visual.clone()
                    visual[:, -1, :] = 0.0
            parts.append(visual)
        parts.append(_build_meta_features(pose, gaps, meta_dim=self.meta_dim))

        slot_features = torch.cat(parts, dim=-1)
        slot_features = slot_features + self.slot_embedding.to(
            device=slot_features.device,
            dtype=slot_features.dtype,
        ).unsqueeze(0)
        hidden = self.slot_mlp(slot_features).flatten(1)
        tokens = self.out_mlp(hidden).view(pose.shape[0], self.num_tokens, self.und_hidden_size)
        tokens = self.out_norm(tokens)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return CognitiveMapOutput(tokens=tokens, token_mask=mask)
