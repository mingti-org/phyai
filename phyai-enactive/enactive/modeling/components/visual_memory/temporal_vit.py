from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from enactive.core.config.visual_memory import (
    SUPPORTED_TEMPORAL_ATTENTION_MODES,
    SUPPORTED_TEMPORAL_PLACEMENTS,
    SUPPORTED_TEMPORAL_WEIGHT_SHARING,
)


DEFAULT_TEMPORAL_ATTN_MODE = "joint_causal_replace"

# Constants scoped to one visual forward and its checkpoint replay.
TemporalMaskCache = dict[tuple[int, int, torch.device, torch.dtype, bool, float], torch.Tensor]


@dataclass(frozen=True)
class TemporalVitConfig:
    """Shared temporal-attention settings for video_vit backends.

    ``temporal_attn_mode`` controls how cross-frame information is mixed in
    each temporal sub-layer:

      * ``"same_patch"``: each spatial position
        ``(row, col)`` independently attends only to the same ``(row, col)``
        across frames. Computationally cheap but fails on ego-motion data
        (Run 25/27 yaw collapse). The ``causal`` flag in
        ``QwenTemporalAttentionOps.forward`` applies a triangular mask over
        time only.

      * ``"joint_causal"``: every token in frame ``t``
        attends to all tokens in frames ``t' <= t`` (block-causal in time,
        free across spatial positions). This breaks the same-patch geometric
        mismatch — under ego-motion the model can attend to whichever past
        spatial location actually contained the relevant scene content.
        Residual mode is kept only for ablation.

      * ``"joint_causal_replace"``: temporal attention replaces the original
        spatial attention on configured layers, while keeping the same FFN.
        This is the current compressed-memory path: the LLM still receives
        only current-frame tokens, but the ViT is forced to make the temporal
        layer useful instead of bypassing it through the preceding spatial
        block.

    ``temporal_weight_sharing`` independently selects original ViT attention/
    norm parameters or dedicated temporal copies. ``pose_dim`` independently
    controls the optional pose projection, with zero disabling it. ``temporal_placement``
    places a residual temporal pass before or after the original spatial block;
    replacement already owns the spatial slot and requires the default placement.
    """

    temporal_attention_every: int = 4
    temporal_causal: bool = True
    temporal_pos_embed: str = "fixed_sinusoidal_zero_current"
    pose_dim: int = 4
    temporal_norm_attr: str = "temporal_norm1"
    temporal_attn_mode: str = DEFAULT_TEMPORAL_ATTN_MODE
    temporal_weight_sharing: str = "independent"
    temporal_placement: str = "after_spatial"
    cross_frame_bias_start: float = -10.0
    cross_frame_bias_hold_steps: int = 1500
    cross_frame_bias_warmup_steps: int = 2500

    def __post_init__(self) -> None:
        mode = str(self.temporal_attn_mode).strip().lower()
        if mode not in SUPPORTED_TEMPORAL_ATTENTION_MODES:
            raise ValueError(f"Unsupported video_vit temporal_attn_mode={self.temporal_attn_mode!r}")
        object.__setattr__(self, "temporal_attn_mode", mode)
        for field, supported in (
            ("temporal_weight_sharing", SUPPORTED_TEMPORAL_WEIGHT_SHARING),
            ("temporal_placement", SUPPORTED_TEMPORAL_PLACEMENTS),
        ):
            value = str(getattr(self, field)).strip().lower()
            if value not in supported:
                raise ValueError(f"Unsupported video_vit {field}={value!r}")
            object.__setattr__(self, field, value)
        if self.replaces_spatial_attention and self.temporal_placement != "after_spatial":
            raise ValueError("joint_causal_replace owns the spatial slot and cannot use before_spatial placement")
        if isinstance(self.pose_dim, bool) or not isinstance(self.pose_dim, int) or self.pose_dim < 0:
            raise ValueError("video_vit pose_dim must be a nonnegative integer")
        if self.temporal_pos_embed not in {
            "none", "disabled", "fixed_sinusoidal_zero_current", "fixed_sinusoidal_slot_zero_current"
        }:
            raise ValueError(f"Unsupported video_vit temporal_pos_embed={self.temporal_pos_embed!r}")

    def uses_temporal_attention(self, layer_idx: int) -> bool:
        every = max(1, int(self.temporal_attention_every))
        return (int(layer_idx) + 1) % every == 0

    @property
    def replaces_spatial_attention(self) -> bool:
        return self.temporal_attn_mode == "joint_causal_replace"

    @property
    def shares_spatial_parameters(self) -> bool:
        return self.temporal_weight_sharing == "shared"


def temporal_cross_frame_bias_at_step(config: TemporalVitConfig | Mapping[str, Any], global_step: Optional[int]) -> float:
    """Scheduled additive logit bias for legal cross-frame attention links.

    ``None`` means inference/eval outside Trainer, where the trained model
    should run with the cross-frame path fully open.
    """

    if isinstance(config, Mapping):
        mode = str(config.get("temporal_attn_mode", DEFAULT_TEMPORAL_ATTN_MODE)).strip().lower()
        start = float(config.get("cross_frame_bias_start", -10.0))
        hold_steps = int(config.get("cross_frame_bias_hold_steps", 1500))
        warmup_steps = int(config.get("cross_frame_bias_warmup_steps", 2500))
    else:
        mode = str(config.temporal_attn_mode)
        start = float(config.cross_frame_bias_start)
        hold_steps = int(config.cross_frame_bias_hold_steps)
        warmup_steps = int(config.cross_frame_bias_warmup_steps)

    if mode not in {"joint_causal", "joint_causal_replace"}:
        return 0.0
    if global_step is None:
        return 0.0
    step = max(0, int(global_step))
    if step <= hold_steps:
        return float(start)
    if warmup_steps <= 0:
        return 0.0
    progress = min(1.0, max(0.0, float(step - hold_steps) / float(warmup_steps)))
    return float(start * (1.0 - progress))


class TemporalAttentionOps(Protocol):
    """Backend-specific accessors for a vision block's attention/norm modules."""

    def attention_module(self, block: nn.Module) -> nn.Module: ...

    def norm_module(self, block: nn.Module) -> nn.Module: ...

    def feed_forward(self, block: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor: ...

    def hidden_dim(self, block: nn.Module) -> int: ...

    def reference_tensor(self, block: nn.Module) -> torch.Tensor: ...

    def forward(
        self,
        attn: nn.Module,
        normed_states: torch.Tensor,
        *,
        num_frames: int,
        spatial_tokens: int,
        causal: bool,
    ) -> torch.Tensor: ...


class QwenTemporalAttentionOps:
    """Qwen3-VL ViT temporal attention using the block's qkv/proj contract."""

    def attention_module(self, block: nn.Module) -> nn.Module:
        if not hasattr(block, "attn"):
            raise AttributeError("Qwen video_vit block does not expose .attn")
        return block.attn

    def norm_module(self, block: nn.Module) -> nn.Module:
        if not hasattr(block, "norm1"):
            raise AttributeError("Qwen video_vit block does not expose .norm1")
        return block.norm1

    def feed_forward(self, block: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return block.mlp(block.norm2(hidden_states))

    def hidden_dim(self, block: nn.Module) -> int:
        attn = self.attention_module(block)
        try:
            return int(attn.proj.out_features)
        except AttributeError:
            return int(self.norm_module(block).weight.shape[-1])

    def reference_tensor(self, block: nn.Module) -> torch.Tensor:
        return next(self.attention_module(block).parameters())

    def forward(
        self,
        attn: nn.Module,
        normed_states: torch.Tensor,
        *,
        num_frames: int,
        spatial_tokens: int,
        causal: bool,
    ) -> torch.Tensor:
        """Same-patch temporal attention over the causal frame sequence.

        Each spatial position attends only to the same spatial position across
        time. ``causal=True`` applies a triangular mask along the time axis.
        """
        hidden_dim = normed_states.shape[-1]
        query_states, key_states, value_states = (
            attn.qkv(normed_states)
            .reshape(num_frames * spatial_tokens, 3, attn.num_heads, attn.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )

        query_states = query_states.reshape(num_frames, spatial_tokens, attn.num_heads, attn.head_dim)
        key_states = key_states.reshape(num_frames, spatial_tokens, attn.num_heads, attn.head_dim)
        value_states = value_states.reshape(num_frames, spatial_tokens, attn.num_heads, attn.head_dim)

        # [S, heads, T, head_dim]: attention is over time for the same spatial patch.
        query_states = query_states.permute(1, 2, 0, 3)
        key_states = key_states.permute(1, 2, 0, 3)
        value_states = value_states.permute(1, 2, 0, 3)

        dropout_p = 0.0 if not attn.training else float(getattr(attn, "attention_dropout", 0.0))
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            dropout_p=dropout_p,
            is_causal=bool(causal),
        )
        attn_output = attn_output.permute(2, 0, 1, 3).reshape(num_frames * spatial_tokens, hidden_dim)
        return attn.proj(attn_output)

    def joint_forward(
        self,
        attn: nn.Module,
        normed_states: torch.Tensor,
        *,
        num_frames: int,
        spatial_tokens: int,
        causal: bool,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cross_frame_bias: float = 0.0,
        mask_cache: Optional[TemporalMaskCache] = None,
    ) -> torch.Tensor:
        """Joint cross-time-cross-position attention with block-causal mask.

        Every token at time ``t`` attends to **all spatial positions** at every
        time ``t' <= t``. This breaks the same-patch geometric mismatch under
        ego-motion: a query at the current ``(row, col)`` can route to whichever
        past spatial location actually held the relevant scene content.

        The block-causal mask (size ``[T*S, T*S]``) allows mutual attention
        within a time block (all spatial tokens of the same frame see each
        other) and only past->present access across blocks.

        Memory note: the explicit boolean mask uses ``T*S`` x ``T*S`` entries
        (~1 MB at T=5,S=256). Per-layer SDPA workspace under
        mem-efficient backend is ``O(T*S * head_dim * heads)``, comparable to
        the same-patch path scaled by ``S``.
        """
        T, S = int(num_frames), int(spatial_tokens)
        hidden_dim = normed_states.shape[-1]

        query_states, key_states, value_states = (
            attn.qkv(normed_states)
            .reshape(T * S, 3, attn.num_heads, attn.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = _apply_qwen_vision_rotary(query_states, key_states, cos, sin)

        # SDPA expects [batch, heads, seq, head_dim].
        # Use batch=1 since we already iterate samples in apply_temporal_attention.
        q = query_states.permute(1, 0, 2).unsqueeze(0)  # [1, heads, T*S, head_dim]
        k = key_states.permute(1, 0, 2).unsqueeze(0)
        v = value_states.permute(1, 0, 2).unsqueeze(0)

        mask_key = (T, S, q.device, q.dtype, bool(causal), float(cross_frame_bias))
        attn_mask = mask_cache.get(mask_key) if mask_cache is not None else None
        if attn_mask is None:
            attn_mask = build_block_causal_additive_mask(
                num_frames=T,
                spatial_tokens=S,
                device=q.device,
                dtype=q.dtype,
                causal=bool(causal),
                cross_frame_bias=float(cross_frame_bias),
            ).unsqueeze(0).unsqueeze(0)
            if mask_cache is not None:
                mask_cache[mask_key] = attn_mask

        dropout_p = 0.0 if not attn.training else float(getattr(attn, "attention_dropout", 0.0))
        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,  # mask is block-causal, not strict-triangular
        )  # [1, heads, T*S, head_dim]
        attn_output = (
            attn_output.squeeze(0)  # [heads, T*S, head_dim]
            .permute(1, 0, 2)       # [T*S, heads, head_dim]
            .reshape(T * S, hidden_dim)
        )
        return attn.proj(attn_output)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_qwen_vision_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Qwen3-VL vision rotary embedding to ``[seq, heads, dim]`` q/k."""

    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q = q.float()
    k = k.float()
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def build_block_causal_additive_mask(
    *,
    num_frames: int,
    spatial_tokens: int,
    device,
    dtype,
    causal: bool,
    cross_frame_bias: float = 0.0,
) -> torch.Tensor:
    """Block-causal additive attention mask of shape ``[T*S, T*S]``.

    Allows attention from ``i`` (frame ``t = i // S``) to ``j``
    (frame ``t' = j // S``) iff ``t' <= t``. Same-frame tokens (``t == t'``)
    are mutually visible across all spatial positions. Legal cross-frame links
    receive ``cross_frame_bias`` during warmup; same-frame links stay at 0.
    """
    T = int(num_frames)
    S = int(spatial_tokens)
    frame_idx = torch.arange(T * S, device=device) // S  # [T*S]
    query_frame = frame_idx.unsqueeze(1)
    key_frame = frame_idx.unsqueeze(0)
    if causal:
        allowed = query_frame >= key_frame
    else:
        allowed = torch.ones((T * S, T * S), device=device, dtype=torch.bool)
    same_frame = query_frame == key_frame

    mask = torch.zeros((T * S, T * S), device=device, dtype=torch.float32)
    if causal:
        mask = mask.masked_fill(~allowed, torch.finfo(mask.dtype).min)
    cross_frame_allowed = allowed & ~same_frame
    if float(cross_frame_bias) != 0.0:
        mask = mask + cross_frame_allowed.to(mask.dtype) * float(cross_frame_bias)
    return mask.to(dtype=dtype)


def build_block_causal_mask(
    *,
    num_frames: int,
    spatial_tokens: int,
    device,
) -> torch.Tensor:
    """Block-causal boolean mask kept for compatibility with analysis tools."""
    T = int(num_frames)
    S = int(spatial_tokens)
    frame_idx = torch.arange(T * S, device=device) // S
    return frame_idx.unsqueeze(1) >= frame_idx.unsqueeze(0)


def ensure_temporal_modules(
    block: nn.Module,
    *,
    ops: TemporalAttentionOps,
    config: TemporalVitConfig,
    enabled: bool = True,
) -> None:
    """Keep only the temporal modules required by the selected topology."""

    projection = getattr(block, "temporal_pose_proj", None)
    if enabled and config.pose_dim > 0 and projection is not None:
        if (projection.in_features != config.pose_dim or projection.out_features != ops.hidden_dim(block)):
            raise ValueError("Existing temporal pose projection dimensions do not match the requested pose_dim; migrate the checkpoint explicitly")

    if config.shares_spatial_parameters:
        # A trainer can load an independent-attention checkpoint before applying
        # its explicit model override. Shared attention must not retain those
        # unused weights in the optimizer or the next checkpoint.
        for name in ("temporal_attn", "temporal_norm1", "temporal_norm"):
            if hasattr(block, name):
                delattr(block, name)
    elif enabled:
        if not hasattr(block, "temporal_attn") or block.temporal_attn is None:
            block.temporal_attn = copy.deepcopy(ops.attention_module(block))
            block.temporal_attn.requires_grad_(True)

        norm_attr = str(config.temporal_norm_attr)
        if not hasattr(block, norm_attr) or getattr(block, norm_attr) is None:
            temporal_norm = copy.deepcopy(ops.norm_module(block))
            temporal_norm.requires_grad_(True)
            setattr(block, norm_attr, temporal_norm)

    if config.pose_dim == 0 or (config.shares_spatial_parameters and not enabled):
        if hasattr(block, "temporal_pose_proj"):
            delattr(block, "temporal_pose_proj")
    elif enabled and (not hasattr(block, "temporal_pose_proj") or block.temporal_pose_proj is None):
        ref = ops.reference_tensor(block)
        proj = nn.Linear(int(config.pose_dim), int(ops.hidden_dim(block)), bias=True)
        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)
        block.temporal_pose_proj = proj.to(device=ref.device, dtype=ref.dtype)


def align_per_frame_to_temporal_steps(
    per_frame: torch.Tensor,
    num_input_frames: int,
    num_temporal_steps: int,
) -> torch.Tensor:
    """Align raw per-frame metadata to the ViT temporal-patch axis.

    Qwen's video processor can merge multiple raw frames into one temporal
    patch. PaliGemma's path usually keeps one raw frame per step. This helper
    preserves the "closest-to-current" raw frame when downsampling grouped
    frames, and falls back to uniform floor sampling for uneven cases.
    """

    if num_input_frames == num_temporal_steps:
        return per_frame
    if num_input_frames <= 0 or num_temporal_steps <= 0:
        return per_frame
    device = per_frame.device
    if num_input_frames % num_temporal_steps == 0:
        stride = num_input_frames // num_temporal_steps
        idx = torch.arange(num_temporal_steps, device=device, dtype=torch.long) * stride + (stride - 1)
    else:
        idx = (
            torch.linspace(0.0, float(num_input_frames - 1), steps=num_temporal_steps, device=device)
            .floor()
            .long()
        )
    return per_frame.index_select(0, idx.clamp(0, num_input_frames - 1))


def fixed_temporal_pos(
    *,
    num_frames: int,
    dim: int,
    device,
    dtype,
    mode: str = "fixed_sinusoidal_zero_current",
    frame_gaps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return [num_frames, dim] embeddings using frame gaps or explicit slot positions.

    ``fixed_sinusoidal_slot_zero_current`` always uses slots -(T-1)..0,
    independently of elapsed time or source-frame spacing.
    """

    if mode in ("none", "disabled"):
        return torch.zeros((num_frames, dim), device=device, dtype=dtype)
    if mode not in {"fixed_sinusoidal_zero_current", "fixed_sinusoidal_slot_zero_current"}:
        raise ValueError(f"Unsupported video_vit temporal_pos_embed={mode!r}")

    if frame_gaps is not None and mode == "fixed_sinusoidal_zero_current":
        positions = frame_gaps.to(device=device, dtype=torch.float32)
    else:
        current_index = num_frames - 1
        positions = torch.arange(num_frames, device=device, dtype=torch.float32) - float(current_index)
    pe = torch.zeros((num_frames, dim), device=device, dtype=torch.float32)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(dim, 1))
    )
    pe[:, 0::2] = torch.sin(positions[:, None] * div_term)
    if dim > 1:
        pe[:, 1::2] = torch.cos(positions[:, None] * div_term[: pe[:, 1::2].shape[1]]) - 1.0
    return pe.to(dtype=dtype)


def _normalize_pose_dim(pose: torch.Tensor, pose_dim: int) -> torch.Tensor:
    if pose.shape[-1] > pose_dim:
        return pose[..., :pose_dim]
    if pose.shape[-1] < pose_dim:
        return F.pad(pose, (0, pose_dim - pose.shape[-1]))
    return pose


def apply_same_patch_temporal_attention(
    block: nn.Module,
    hidden_states: torch.Tensor,
    grid_thw: torch.LongTensor,
    *,
    ops: TemporalAttentionOps,
    config: TemporalVitConfig,
    pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Apply shared same-patch temporal attention over a flattened ViT sequence.

    Args:
        hidden_states: flattened visual tokens shaped [sum(T * H * W), D].
        grid_thw: per-sample temporal/spatial grid shaped [B, 3].

    This is the single implementation used by both Qwen3-VL video_vit and
    PaliGemma2 video_vit. Backends only provide ``TemporalAttentionOps`` to
    describe how to call the concrete attention module.
    """

    return apply_temporal_attention(
        block,
        hidden_states,
        grid_thw,
        ops=ops,
        config=config,
        pose_delta=pose_delta,
        frame_gaps=frame_gaps,
        global_step=None,
        position_embeddings=None,
    )


def _slice_position_embeddings(
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
    start: int,
    end: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if position_embeddings is None:
        return None
    cos, sin = position_embeddings
    return cos[start:end], sin[start:end]


def _temporal_input_for_sample(
    block: nn.Module,
    sample: torch.Tensor,
    *,
    sample_idx: int,
    num_frames: int,
    spatial_tokens: int,
    config: TemporalVitConfig,
    pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None,
    frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None,
) -> torch.Tensor:
    sample = sample.reshape(num_frames, spatial_tokens, -1)
    sample_frame_gaps: Optional[torch.Tensor] = None
    if frame_gaps is not None:
        sample_frame_gaps = frame_gaps[sample_idx].to(sample.device)
        if sample_frame_gaps.shape[0] != num_frames:
            sample_frame_gaps = align_per_frame_to_temporal_steps(
                sample_frame_gaps,
                sample_frame_gaps.shape[0],
                num_frames,
            )
    temporal_pos = fixed_temporal_pos(
        num_frames=num_frames,
        dim=sample.shape[-1],
        device=sample.device,
        dtype=sample.dtype,
        mode=config.temporal_pos_embed,
        frame_gaps=sample_frame_gaps,
    )
    temporal_input = sample + temporal_pos[:, None, :]

    if pose_delta is not None:
        sample_pose = pose_delta[sample_idx].to(device=sample.device, dtype=sample.dtype)
        sample_pose = _normalize_pose_dim(sample_pose, int(config.pose_dim))
        if sample_pose.shape[0] != num_frames:
            sample_pose = align_per_frame_to_temporal_steps(
                sample_pose,
                sample_pose.shape[0],
                num_frames,
            )
        pose_emb = block.temporal_pose_proj(sample_pose)
        temporal_input = temporal_input + pose_emb[:, None, :]

    return temporal_input.reshape(num_frames * spatial_tokens, -1)


def apply_temporal_attention(
    block: nn.Module,
    hidden_states: torch.Tensor,
    grid_thw: torch.LongTensor,
    *,
    ops: TemporalAttentionOps,
    config: TemporalVitConfig,
    pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    global_step: Optional[int] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    mask_cache: Optional[TemporalMaskCache] = None,
) -> torch.Tensor:
    """Same-patch or joint temporal residual, with shared or independent weights."""

    shared_attention = config.shares_spatial_parameters
    if config.pose_dim == 0 and pose_delta is not None:
        raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")

    if int(grid_thw[:, 0].max().item()) <= 1:
        return hidden_states
    if config.temporal_attn_mode == "joint_causal_replace":
        raise ValueError("joint_causal_replace must use apply_temporal_replace_block")

    ensure_temporal_modules(block, ops=ops, config=config)

    outputs = hidden_states.clone()
    offset = 0
    norm_attr = str(config.temporal_norm_attr)
    cross_frame_bias = temporal_cross_frame_bias_at_step(config, global_step)
    for sample_idx, (num_frames_t, height_t, width_t) in enumerate(grid_thw.tolist()):
        num_frames = int(num_frames_t)
        height = int(height_t)
        width = int(width_t)
        spatial_tokens = height * width
        sample_len = num_frames * spatial_tokens
        if num_frames <= 1:
            offset += sample_len
            continue

        sample = hidden_states[offset : offset + sample_len]
        temporal_input = _temporal_input_for_sample(
            block,
            sample,
            sample_idx=sample_idx,
            num_frames=num_frames,
            spatial_tokens=spatial_tokens,
            config=config,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
        )
        temporal_norm = ops.norm_module(block) if shared_attention else getattr(block, norm_attr)
        normed = temporal_norm(temporal_input)
        temporal_attn = ops.attention_module(block) if shared_attention else block.temporal_attn

        if config.temporal_attn_mode == "joint_causal":
            temporal_out = ops.joint_forward(
                temporal_attn,
                normed,
                num_frames=num_frames,
                spatial_tokens=spatial_tokens,
                causal=bool(config.temporal_causal),
                position_embeddings=_slice_position_embeddings(position_embeddings, offset, offset + sample_len),
                cross_frame_bias=cross_frame_bias,
                mask_cache=mask_cache,
            )
        else:
            temporal_out = ops.forward(
                temporal_attn,
                normed,
                num_frames=num_frames,
                spatial_tokens=spatial_tokens,
                causal=bool(config.temporal_causal),
            )
        outputs[offset : offset + sample_len] = sample + temporal_out
        offset += sample_len

    return outputs


def apply_temporal_replace_block(
    block: nn.Module,
    hidden_states: torch.Tensor,
    grid_thw: torch.LongTensor,
    *,
    ops: TemporalAttentionOps,
    config: TemporalVitConfig,
    pose_delta: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    frame_gaps: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    global_step: Optional[int] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    mask_cache: Optional[TemporalMaskCache] = None,
) -> torch.Tensor:
    """Replace a ViT block's spatial attention with joint temporal attention.

    The replacement keeps the original token-wise normalized FFN.
    This avoids the dead residual branch observed in Run27 while preserving
    the block's non-attention capacity.
    """

    shared_attention = config.shares_spatial_parameters
    if config.pose_dim == 0 and pose_delta is not None:
        raise ValueError("pose_delta conditioning requires video_vit pose_dim > 0")
    if int(grid_thw[:, 0].max().item()) <= 1:
        return hidden_states
    if config.temporal_attn_mode != "joint_causal_replace":
        raise ValueError("apply_temporal_replace_block requires temporal_attn_mode='joint_causal_replace'")
    ensure_temporal_modules(block, ops=ops, config=config)

    outputs = hidden_states.clone()
    offset = 0
    norm_attr = str(config.temporal_norm_attr)
    cross_frame_bias = temporal_cross_frame_bias_at_step(config, global_step)
    for sample_idx, (num_frames_t, height_t, width_t) in enumerate(grid_thw.tolist()):
        num_frames = int(num_frames_t)
        height = int(height_t)
        width = int(width_t)
        spatial_tokens = height * width
        sample_len = num_frames * spatial_tokens
        sample = hidden_states[offset : offset + sample_len]
        if num_frames <= 1:
            # A mixed packed batch may contain a still image beside videos.
            # Its block must retain native spatial attention and the FFN,
            # exactly as an all-single-frame call does outside this operator.
            spatial = ops.joint_forward(
                ops.attention_module(block), ops.norm_module(block)(sample),
                num_frames=1, spatial_tokens=spatial_tokens, causal=False,
                position_embeddings=_slice_position_embeddings(position_embeddings, offset, offset + sample_len),
                mask_cache=mask_cache,
            )
            residual = sample + spatial
            outputs[offset : offset + sample_len] = residual + ops.feed_forward(block, residual)
            offset += sample_len
            continue

        temporal_input = _temporal_input_for_sample(
            block,
            sample,
            sample_idx=sample_idx,
            num_frames=num_frames,
            spatial_tokens=spatial_tokens,
            config=config,
            pose_delta=pose_delta,
            frame_gaps=frame_gaps,
        )
        temporal_norm = ops.norm_module(block) if shared_attention else getattr(block, norm_attr)
        normed = temporal_norm(temporal_input)
        temporal_out = ops.joint_forward(
            ops.attention_module(block) if shared_attention else block.temporal_attn,
            normed,
            num_frames=num_frames,
            spatial_tokens=spatial_tokens,
            causal=bool(config.temporal_causal),
            position_embeddings=_slice_position_embeddings(position_embeddings, offset, offset + sample_len),
            cross_frame_bias=cross_frame_bias,
            mask_cache=mask_cache,
        )
        replaced = sample + temporal_out
        outputs[offset : offset + sample_len] = replaced + ops.feed_forward(block, replaced)
        offset += sample_len

    return outputs
