"""Joint sequence packing for the layerwise video/action flow core.

Adapted from diffusers pipeline_cosmos3_omni.py _prepare_* methods.
Operates on single samples (batch=1) since the packed MoT runtime processes
one packed sample at a time. Callers loop over batch and average the loss.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from enactive.modeling.models.common.generator_attention import (
    GENERATOR_VISIBILITY_ALL_VISIBLE,
    GENERATOR_VISIBILITY_CONDITION_BLOCK_CAUSAL,
    GENERATOR_VISIBILITY_WORLD_ACTION_CASCADE,
    normalize_generator_visibility_mode,
)

def _condition_block_causal_gen_attn_mask(
    *,
    latent_t: int,
    frame_token_stride: int,
    condition_vision_frame_indexes: list[int],
    action_len: int,
    vision_frames_per_block: int,
    action_tokens_per_block: int | None,
    device: torch.device | str,
) -> torch.Tensor:
    """Build bool [1, G, G] condition-aware visibility for [vision][action].

    Condition vision tokens are global context for target vision/action queries.
    Non-condition vision frames and action tokens are aligned into temporal
    blocks, preserving "current action with current target
    image, no future block" visibility with the same packed order.
    """

    if latent_t <= 0:
        raise ValueError(f"latent_t must be positive, got {latent_t}")
    if frame_token_stride <= 0:
        raise ValueError(f"frame_token_stride must be positive, got {frame_token_stride}")
    if vision_frames_per_block <= 0:
        raise ValueError(f"vision_frames_per_block must be positive, got {vision_frames_per_block}")

    cond_frames = {idx for idx in condition_vision_frame_indexes if 0 <= idx < latent_t}
    target_frame_ids = [idx for idx in range(latent_t) if idx not in cond_frames]
    frame_to_target_block: dict[int, int] = {
        frame_idx: block_idx // int(vision_frames_per_block)
        for block_idx, frame_idx in enumerate(target_frame_ids)
    }
    if target_frame_ids:
        num_mask_blocks = math.ceil(len(target_frame_ids) / int(vision_frames_per_block))
    else:
        num_mask_blocks = math.ceil(latent_t / int(vision_frames_per_block))

    vision_is_condition = torch.tensor(
        [frame_idx in cond_frames for frame_idx in range(latent_t)],
        dtype=torch.bool,
        device=device,
    ).repeat_interleave(frame_token_stride)
    vision_is_target = ~vision_is_condition
    vision_block_ids = torch.tensor(
        [frame_to_target_block.get(frame_idx, -1) for frame_idx in range(latent_t)],
        dtype=torch.long,
        device=device,
    ).repeat_interleave(frame_token_stride)

    token_block_ids = [vision_block_ids]
    token_is_condition_vision = [vision_is_condition]
    token_is_target_vision = [vision_is_target]
    token_is_action = [torch.zeros_like(vision_is_condition, dtype=torch.bool)]
    if action_len > 0:
        action_ids = torch.arange(action_len, dtype=torch.long, device=device)
        if action_tokens_per_block is not None:
            if action_tokens_per_block <= 0:
                raise ValueError(
                    "action_tokens_per_block must be positive when set, "
                    f"got {action_tokens_per_block}"
                )
            action_block_ids = torch.div(
                action_ids,
                int(action_tokens_per_block),
                rounding_mode="floor",
            ).clamp_max(num_mask_blocks - 1)
        else:
            action_block_ids = torch.div(
                action_ids * num_mask_blocks,
                action_len,
                rounding_mode="floor",
            )
        token_block_ids.append(action_block_ids)
        token_is_condition_vision.append(torch.zeros_like(action_block_ids, dtype=torch.bool))
        token_is_target_vision.append(torch.zeros_like(action_block_ids, dtype=torch.bool))
        token_is_action.append(torch.ones_like(action_block_ids, dtype=torch.bool))

    token_block = torch.cat(token_block_ids, dim=0)
    is_condition_vision = torch.cat(token_is_condition_vision, dim=0)
    is_target_vision = torch.cat(token_is_target_vision, dim=0)
    is_action = torch.cat(token_is_action, dim=0)

    q_block = token_block[:, None]
    k_block = token_block[None, :]
    q_is_condition_vision = is_condition_vision[:, None]
    q_is_target_vision = is_target_vision[:, None]
    q_is_action = is_action[:, None]
    k_is_condition_vision = is_condition_vision[None, :]
    k_is_target_vision = is_target_vision[None, :]
    k_is_action = is_action[None, :]

    self_visible = torch.eye(token_block.numel(), dtype=torch.bool, device=device)
    condition_query_visible = q_is_condition_vision & k_is_condition_vision
    target_query_visible = q_is_target_vision & (
        k_is_condition_vision
        | (k_is_target_vision & (k_block <= q_block))
        | (k_is_action & (k_block == q_block))
    )
    action_query_visible = q_is_action & (
        k_is_condition_vision
        | (k_is_target_vision & (k_block <= q_block))
        | (k_is_action & (k_block == q_block))
    )
    return (
        self_visible
        | condition_query_visible
        | target_query_visible
        | action_query_visible
    ).unsqueeze(0)


def _world_action_cascade_gen_attn_mask(
    *,
    vision_len: int,
    latent_action_len: int,
    action_len: int,
    mobility_action_len: int,
    manipulation_action_len: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Build visibility for [vision][latent][action][mobility][manip].

    The mask keeps world-first visibility while allowing either a single action
    stream or factorized mobility/manipulation streams to read the optional
    latent-action bridge.
    """

    lengths = [
        int(vision_len),
        int(latent_action_len),
        int(action_len),
        int(mobility_action_len),
        int(manipulation_action_len),
    ]
    if any(length < 0 for length in lengths):
        raise ValueError(f"World-action cascade token lengths must be non-negative, got {lengths}")
    total = sum(lengths)
    if total <= 0:
        return torch.zeros((1, 0, 0), dtype=torch.bool, device=device)

    modality = torch.empty(total, dtype=torch.long, device=device)
    start = 0
    for idx, length in enumerate(lengths):
        if length > 0:
            modality[start : start + length] = idx
        start += length

    q = modality[:, None]
    k = modality[None, :]
    visible = torch.eye(total, dtype=torch.bool, device=device)
    vision = 0
    latent = 1
    action = 2
    mobility = 3
    manipulation = 4
    visible |= (q == vision) & (k == vision)
    visible |= (q == latent) & ((k == vision) | (k == latent))
    action_keys = (
        (k == vision)
        | (k == latent)
        | (k == action)
        | (k == mobility)
        | (k == manipulation)
    )
    visible |= ((q == action) | (q == mobility) | (q == manipulation)) & action_keys
    return visible.unsqueeze(0)


def get_3d_mrope_ids_text_tokens(
    num_tokens: int,
    temporal_offset: int | float,
    use_float_positions: bool = False,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for text tokens (all 3 axes share the same IDs)."""
    if use_float_positions:
        ids = torch.arange(num_tokens, dtype=torch.float32) + temporal_offset
    else:
        ids = torch.arange(num_tokens, dtype=torch.long) + int(temporal_offset)
    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()  # [3, num_tokens]
    return mrope_ids, temporal_offset + num_tokens


def get_3d_mrope_ids_vae_tokens(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    reset_spatial_indices: bool = True,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    start_frame_offset: int = 0,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for VAE vision/action tokens."""
    fps_modulation_enabled = fps is not None and grid_t > 1
    effective_base_tcf = (
        base_temporal_compression_factor
        if base_temporal_compression_factor is not None
        else temporal_compression_factor
    )

    if fps_modulation_enabled:
        tps = fps / temporal_compression_factor
        base_tps = base_fps / effective_base_tcf
        frame_indices = torch.arange(grid_t, dtype=torch.float32)
        scaled_t = (frame_indices + start_frame_offset) / tps * base_tps + temporal_offset
        t_index = scaled_t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
    else:
        t_index = (
            torch.arange(grid_t, dtype=torch.long).view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            + int(temporal_offset)
            + start_frame_offset
        )

    h_index = torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()

    if not reset_spatial_indices:
        spatial_offset = int(temporal_offset)
        h_index = h_index + spatial_offset
        w_index = w_index + spatial_offset

    if fps_modulation_enabled:
        mrope_ids = torch.stack([t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0)
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)

    max_position = mrope_ids.max().item()
    next_temporal_offset = math.ceil(max_position) + 1
    return mrope_ids, next_temporal_offset


def pack_single_sample(
    *,
    input_ids: torch.Tensor,
    vision_latents: torch.Tensor,
    action_tokens: torch.Tensor | None,
    state_tokens: torch.Tensor | None = None,
    latent_action_tokens: torch.Tensor | None = None,
    mobility_action_tokens: torch.Tensor | None = None,
    manipulation_action_tokens: torch.Tensor | None = None,
    transformer_config: Any,
    condition_vision_frame_indexes: list[int],
    condition_action_frame_indexes: list[int],
    vae_scale_factor_temporal: int = 4,
    fps: float | None = None,
    generator_visibility_mode: str = GENERATOR_VISIBILITY_ALL_VISIBLE,
    vision_frames_per_block: int = 1,
    action_tokens_per_block: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build all static (non-timestep) arguments for one MoT forward call.

    Args:
        input_ids:   ``[L]`` tokenized text prompt.
        vision_latents: ``[1, C, T, H, W]`` normalized VAE latents for the video clip.
        action_tokens:  ``[T_h, D]`` action vectors (raw, not latents).
        state_tokens: optional clean normalized state ``[1, D_state]`` in the generator prefix.
        latent_action_tokens: optional world-action latent-action stream ``[T_m, D_m]``.
        mobility_action_tokens: optional factorized mobility stream ``[T_move, D_move]``.
        manipulation_action_tokens: optional factorized manipulation stream ``[T_manip, D_manip]``.
        transformer_config: MoT config (for patch/rope params).
        condition_vision_frame_indexes: latent-T indices that are clean/conditioned.
        condition_action_frame_indexes: action-step indices that are conditioned.
        vae_scale_factor_temporal: temporal compression of the VAE (default 4).
        fps: frame rate for mRoPE FPS modulation; None disables modulation.
        generator_visibility_mode: "all_visible" makes all packed generator tokens visible;
            "condition_block_causal" treats condition vision as global context
            and restricts target vision/action by temporal block.
        vision_frames_per_block: number of latent video frames per mask block.
        action_tokens_per_block: optional fixed action-token stride per block.
            When omitted, actions are linearly binned over the vision blocks.
        device: target device for index tensors.

    Returns:
        dict containing all MoT forward kwargs except the per-step
        timestep tensors (vision_timesteps, action_timesteps). Also includes
        helper keys num_noisy_vision_tokens and num_noisy_action_tokens.
    """
    cfg = transformer_config
    enable_fps_mod = getattr(cfg, "enable_fps_modulation", True)
    effective_fps = fps if enable_fps_mod else None
    reset_spatial = getattr(cfg, "unified_3d_mrope_reset_spatial_ids", True)
    margin = getattr(cfg, "unified_3d_mrope_temporal_modality_margin", 15000)
    base_fps = float(getattr(cfg, "base_fps", 24))
    latent_patch_size = getattr(cfg, "latent_patch_size", 2)
    use_float_pos = enable_fps_mod

    # Vision shape
    _, latent_c, latent_t, latent_h, latent_w = vision_latents.shape
    patch_h = math.ceil(latent_h / latent_patch_size)
    patch_w = math.ceil(latent_w / latent_patch_size)
    num_vision_tokens = latent_t * patch_h * patch_w

    # Action shape (None = pure video generation, no action tokens in gen stream)
    has_action = action_tokens is not None
    action_len = action_tokens.shape[0] if has_action else 0
    has_latent_action = latent_action_tokens is not None
    latent_action_len = latent_action_tokens.shape[0] if has_latent_action else 0
    has_mobility_action = mobility_action_tokens is not None
    mobility_action_len = mobility_action_tokens.shape[0] if has_mobility_action else 0
    has_manipulation_action = manipulation_action_tokens is not None
    manipulation_action_len = manipulation_action_tokens.shape[0] if has_manipulation_action else 0
    if has_action and (has_mobility_action or has_manipulation_action):
        raise ValueError("single action_tokens cannot be combined with factorized mobility/manipulation streams")
    if has_mobility_action != has_manipulation_action:
        raise ValueError("factorized action packing requires both mobility_action_tokens and manipulation_action_tokens")

    # --- Text segment ---
    und_len = input_ids.shape[0]
    state_len = 0 if state_tokens is None else 1
    if state_tokens is not None and (state_tokens.ndim != 2 or state_tokens.shape[0] != 1):
        raise ValueError("Packed generator state must be [1, D_state]")
    text_mrope_ids, next_offset = get_3d_mrope_ids_text_tokens(
        num_tokens=und_len,
        temporal_offset=0,
        use_float_positions=use_float_pos,
    )
    vision_start_temporal_offset = next_offset + margin

    # --- Vision segment ---
    cond_v_set = {idx for idx in condition_vision_frame_indexes if 0 <= idx < latent_t}
    noisy_vision_frame_indexes = torch.tensor(
        [i for i in range(latent_t) if i not in cond_v_set],
        device=device,
        dtype=torch.long,
    )
    frame_token_stride = patch_h * patch_w
    vision_mse_loss_idx_list: list[int] = []
    curr = und_len + state_len
    for fi in noisy_vision_frame_indexes.tolist():
        start = curr + fi * frame_token_stride
        vision_mse_loss_idx_list.extend(range(start, start + frame_token_stride))
    vision_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
        grid_t=latent_t,
        grid_h=patch_h,
        grid_w=patch_w,
        temporal_offset=vision_start_temporal_offset,
        reset_spatial_indices=reset_spatial,
        fps=effective_fps,
        base_fps=base_fps,
        temporal_compression_factor=vae_scale_factor_temporal,
    )
    vision_sequence_indexes = torch.arange(curr, curr + num_vision_tokens, dtype=torch.long, device=device)

    # --- Latent-action segment (optional world-action bridge) ---
    curr_after_vision = und_len + state_len + num_vision_tokens
    if has_latent_action:
        latent_action_noisy_frame_indexes = torch.arange(
            latent_action_len,
            device=device,
            dtype=torch.long,
        )
        latent_action_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
            grid_t=latent_action_len,
            grid_h=1,
            grid_w=1,
            temporal_offset=vision_start_temporal_offset,
            reset_spatial_indices=reset_spatial,
            fps=effective_fps,
            base_fps=base_fps,
            temporal_compression_factor=1,
            base_temporal_compression_factor=vae_scale_factor_temporal,
            start_frame_offset=1,
        )
        latent_action_sequence_indexes = torch.arange(
            curr_after_vision,
            curr_after_vision + latent_action_len,
            dtype=torch.long,
            device=device,
        )
        latent_action_mse_loss_indexes = latent_action_sequence_indexes
    else:
        latent_action_noisy_frame_indexes = torch.zeros(0, dtype=torch.long, device=device)
        latent_action_mrope_ids = torch.zeros(3, 0, dtype=torch.long, device=device)
        latent_action_sequence_indexes = torch.zeros(0, dtype=torch.long, device=device)
        latent_action_mse_loss_indexes = torch.zeros(0, dtype=torch.long, device=device)

    # --- Action segment (legacy, optional) ---
    curr_after_latent_action = curr_after_vision + latent_action_len
    if has_action:
        cond_a_set = {idx for idx in condition_action_frame_indexes if 0 <= idx < action_len}
        noisy_action_frame_indexes = torch.tensor(
            [i for i in range(action_len) if i not in cond_a_set],
            device=device,
            dtype=torch.long,
        )
        action_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
            grid_t=action_len,
            grid_h=1,
            grid_w=1,
            temporal_offset=vision_start_temporal_offset,
            reset_spatial_indices=reset_spatial,
            fps=effective_fps,
            base_fps=base_fps,
            temporal_compression_factor=1,
            base_temporal_compression_factor=vae_scale_factor_temporal,
            start_frame_offset=1,
        )
        action_sequence_indexes = torch.arange(
            curr_after_latent_action,
            curr_after_latent_action + action_len,
            dtype=torch.long,
            device=device,
        )
        action_mse_loss_indexes = action_sequence_indexes[noisy_action_frame_indexes]
    else:
        noisy_action_frame_indexes = torch.zeros(0, dtype=torch.long, device=device)
        action_mrope_ids = torch.zeros(3, 0, dtype=torch.long, device=device)
        action_sequence_indexes = torch.zeros(0, dtype=torch.long, device=device)
        action_mse_loss_indexes = torch.zeros(0, dtype=torch.long, device=device)

    # --- Mobility action segment (optional action factorization) ---
    curr_after_action = curr_after_latent_action + action_len
    if has_mobility_action:
        mobility_action_noisy_frame_indexes = torch.arange(
            mobility_action_len,
            device=device,
            dtype=torch.long,
        )
        mobility_action_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
            grid_t=mobility_action_len,
            grid_h=1,
            grid_w=1,
            temporal_offset=vision_start_temporal_offset,
            reset_spatial_indices=reset_spatial,
            fps=effective_fps,
            base_fps=base_fps,
            temporal_compression_factor=1,
            base_temporal_compression_factor=vae_scale_factor_temporal,
            start_frame_offset=1,
        )
        mobility_action_sequence_indexes = torch.arange(
            curr_after_action,
            curr_after_action + mobility_action_len,
            dtype=torch.long,
            device=device,
        )
        mobility_action_mse_loss_indexes = mobility_action_sequence_indexes
    else:
        mobility_action_noisy_frame_indexes = torch.zeros(0, dtype=torch.long, device=device)
        mobility_action_mrope_ids = torch.zeros(3, 0, dtype=torch.long, device=device)
        mobility_action_sequence_indexes = torch.zeros(0, dtype=torch.long, device=device)
        mobility_action_mse_loss_indexes = torch.zeros(0, dtype=torch.long, device=device)

    # --- Manipulation action segment (optional action factorization) ---
    curr_after_mobility = curr_after_action + mobility_action_len
    if has_manipulation_action:
        manipulation_action_noisy_frame_indexes = torch.arange(
            manipulation_action_len,
            device=device,
            dtype=torch.long,
        )
        manipulation_action_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
            grid_t=manipulation_action_len,
            grid_h=1,
            grid_w=1,
            temporal_offset=vision_start_temporal_offset,
            reset_spatial_indices=reset_spatial,
            fps=effective_fps,
            base_fps=base_fps,
            temporal_compression_factor=1,
            base_temporal_compression_factor=vae_scale_factor_temporal,
            start_frame_offset=1,
        )
        manipulation_action_sequence_indexes = torch.arange(
            curr_after_mobility,
            curr_after_mobility + manipulation_action_len,
            dtype=torch.long,
            device=device,
        )
        manipulation_action_mse_loss_indexes = manipulation_action_sequence_indexes
    else:
        manipulation_action_noisy_frame_indexes = torch.zeros(0, dtype=torch.long, device=device)
        manipulation_action_mrope_ids = torch.zeros(3, 0, dtype=torch.long, device=device)
        manipulation_action_sequence_indexes = torch.zeros(0, dtype=torch.long, device=device)
        manipulation_action_mse_loss_indexes = torch.zeros(0, dtype=torch.long, device=device)

    # --- Joint position_ids: [3, sequence_length] ---
    mrope_parts = [text_mrope_ids.to(device)]
    if state_len:
        # The clean state is distinct from both text and the first vision frame.
        state_positions, _ = get_3d_mrope_ids_text_tokens(
            num_tokens=1, temporal_offset=vision_start_temporal_offset - 1,
            use_float_positions=use_float_pos,
        )
        mrope_parts.append(state_positions.to(device))
    mrope_parts.append(vision_mrope_ids.to(device))
    if has_latent_action:
        mrope_parts.append(latent_action_mrope_ids.to(device))
    if has_action:
        mrope_parts.append(action_mrope_ids.to(device))
    if has_mobility_action:
        mrope_parts.append(mobility_action_mrope_ids.to(device))
    if has_manipulation_action:
        mrope_parts.append(manipulation_action_mrope_ids.to(device))
    position_ids = torch.cat(mrope_parts, dim=1)
    sequence_length = (
        und_len
        + state_len
        + num_vision_tokens
        + latent_action_len
        + action_len
        + mobility_action_len
        + manipulation_action_len
    )
    gen_attn_mask = None
    normalized_mask_mode = normalize_generator_visibility_mode(generator_visibility_mode)
    if normalized_mask_mode == GENERATOR_VISIBILITY_CONDITION_BLOCK_CAUSAL:
        if has_latent_action or has_mobility_action or has_manipulation_action:
            raise ValueError(
                "condition_block_causal supports only [vision][single action] generator streams; "
                "use world_action_cascade or full for world-action streams."
            )
        gen_attn_mask = _condition_block_causal_gen_attn_mask(
            latent_t=latent_t,
            frame_token_stride=frame_token_stride,
            condition_vision_frame_indexes=condition_vision_frame_indexes,
            action_len=action_len,
            vision_frames_per_block=int(vision_frames_per_block),
            action_tokens_per_block=action_tokens_per_block,
            device=device,
        )
    elif normalized_mask_mode == GENERATOR_VISIBILITY_WORLD_ACTION_CASCADE:
        gen_attn_mask = _world_action_cascade_gen_attn_mask(
            vision_len=num_vision_tokens,
            latent_action_len=latent_action_len,
            action_len=action_len,
            mobility_action_len=mobility_action_len,
            manipulation_action_len=manipulation_action_len,
            device=device,
        )

    if state_len:
        gen_len = sequence_length - und_len
        with_state = torch.ones((1, gen_len, gen_len), device=device, dtype=torch.bool)
        if gen_attn_mask is not None:
            with_state[:, 1:, 1:] = gen_attn_mask
        # Every generator query can read clean state; state must not relay future
        # targets back into earlier blocks on subsequent attention layers.
        with_state[:, :1, 1:] = False
        gen_attn_mask = with_state

    return {
        # Transformer-facing fields
        "input_ids": input_ids.to(device),
        "text_indexes": torch.arange(und_len, dtype=torch.long, device=device),
        "und_len": und_len,
        "position_ids": position_ids,
        "sequence_length": sequence_length,
        "gen_attn_mask": gen_attn_mask,
        "state_tokens": state_tokens.to(device) if state_tokens is not None else None,
        "state_sequence_indexes": (
            torch.arange(und_len, und_len + state_len, device=device) if state_len else None
        ),
        # Vision
        "vision_tokens": [vision_latents.to(device)],
        "vision_token_shapes": [(latent_t, patch_h, patch_w)],
        "vision_sequence_indexes": vision_sequence_indexes,
        "vision_mse_loss_indexes": torch.tensor(
            vision_mse_loss_idx_list, dtype=torch.long, device=device
        ),
        "vision_noisy_frame_indexes": [noisy_vision_frame_indexes],
        # Action (None if no action segment)
        "action_tokens": [action_tokens.to(device)] if has_action else None,
        "action_token_shapes": [(action_len, 1, 1)] if has_action else None,
        "action_sequence_indexes": action_sequence_indexes if has_action else None,
        "action_mse_loss_indexes": action_mse_loss_indexes if has_action else None,
        "action_noisy_frame_indexes": [noisy_action_frame_indexes] if has_action else None,
        # Helpers for building per-step timestep tensors
        "num_noisy_vision_tokens": len(noisy_vision_frame_indexes) * frame_token_stride,
        "num_noisy_action_tokens": len(noisy_action_frame_indexes),
        # World-action latent/action streams.
        "latent_action_tokens": [latent_action_tokens.to(device)] if has_latent_action else None,
        "latent_action_token_shapes": [(latent_action_len, 1, 1)] if has_latent_action else None,
        "latent_action_sequence_indexes": latent_action_sequence_indexes if has_latent_action else None,
        "latent_action_mse_loss_indexes": (
            latent_action_mse_loss_indexes if has_latent_action else None
        ),
        "latent_action_noisy_frame_indexes": (
            [latent_action_noisy_frame_indexes] if has_latent_action else None
        ),
        "mobility_action_tokens": [mobility_action_tokens.to(device)] if has_mobility_action else None,
        "mobility_action_token_shapes": [(mobility_action_len, 1, 1)] if has_mobility_action else None,
        "mobility_action_sequence_indexes": (
            mobility_action_sequence_indexes if has_mobility_action else None
        ),
        "mobility_action_mse_loss_indexes": (
            mobility_action_mse_loss_indexes if has_mobility_action else None
        ),
        "mobility_action_noisy_frame_indexes": (
            [mobility_action_noisy_frame_indexes] if has_mobility_action else None
        ),
        "manipulation_action_tokens": (
            [manipulation_action_tokens.to(device)] if has_manipulation_action else None
        ),
        "manipulation_action_token_shapes": (
            [(manipulation_action_len, 1, 1)] if has_manipulation_action else None
        ),
        "manipulation_action_sequence_indexes": (
            manipulation_action_sequence_indexes if has_manipulation_action else None
        ),
        "manipulation_action_mse_loss_indexes": (
            manipulation_action_mse_loss_indexes if has_manipulation_action else None
        ),
        "manipulation_action_noisy_frame_indexes": (
            [manipulation_action_noisy_frame_indexes] if has_manipulation_action else None
        ),
        "num_noisy_latent_action_tokens": len(latent_action_noisy_frame_indexes),
        "num_noisy_mobility_action_tokens": len(mobility_action_noisy_frame_indexes),
        "num_noisy_manipulation_action_tokens": len(manipulation_action_noisy_frame_indexes),
    }
