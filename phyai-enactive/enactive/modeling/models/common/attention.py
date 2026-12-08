from __future__ import annotations

import torch

from enactive.modeling.ops.attention import ATTENTION, SDPAMask
from enactive.modeling.ops.attention import repeat_kv_heads as repeat_kv_heads
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)


GeneratorBlockThreshold = int | torch.Tensor


def _broadcast_gen_block_threshold(
    und_ar_mask: torch.Tensor,
    gen_block_threshold: GeneratorBlockThreshold,
) -> int | torch.Tensor:
    if not isinstance(gen_block_threshold, torch.Tensor):
        return int(gen_block_threshold)

    threshold = gen_block_threshold.to(device=und_ar_mask.device, dtype=und_ar_mask.dtype)
    if threshold.ndim == 0:
        return threshold
    if threshold.ndim != 1:
        raise ValueError(
            "gen_block_threshold must be a scalar or one value per sample, "
            f"got {tuple(threshold.shape)}"
        )
    if und_ar_mask.ndim == 1:
        if threshold.numel() != 1:
            raise ValueError(
                "A 1D und_ar_mask accepts only one gen_block_threshold value, "
                f"got {tuple(threshold.shape)}"
            )
        return threshold.reshape(())
    if threshold.shape[0] != und_ar_mask.shape[0]:
        raise ValueError(
            "gen_block_threshold batch must match und_ar_mask batch, "
            f"got threshold={tuple(threshold.shape)} mask={tuple(und_ar_mask.shape)}"
        )
    return threshold.reshape(threshold.shape[0], *([1] * (und_ar_mask.ndim - 1)))


def bool_mask_to_sdpa_bias(mask: torch.Tensor | None, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    """Convert bool [B, Q, K] mask into additive SDPA bias [B, 1, Q, K]."""

    if mask is None:
        return None
    bias = torch.zeros(
        mask.shape[0],
        1,
        mask.shape[1],
        mask.shape[2],
        dtype=dtype,
        device=device,
    )
    bias.masked_fill_(~mask[:, None, :, :], torch.finfo(dtype).min)
    return bias


def build_generator_visible_und_mask(
    und_ar_mask: torch.Tensor | None,
    *,
    und_pad_mask: torch.Tensor | None = None,
    gen_block_threshold: GeneratorBlockThreshold = 1,
) -> torch.Tensor | None:
    """Return the understander keys visible to generator queries."""

    if und_ar_mask is None:
        if und_pad_mask is None:
            return None
        return und_pad_mask.to(dtype=torch.bool)

    threshold = _broadcast_gen_block_threshold(und_ar_mask, gen_block_threshold)
    visible = und_ar_mask < threshold
    if und_pad_mask is not None:
        visible = visible & und_pad_mask.to(device=visible.device, dtype=torch.bool)
    return visible


def block_generator_to_understander_keys(
    attn_mask: torch.Tensor,
    *,
    und_ar_mask: torch.Tensor | None,
    gen_block_threshold: GeneratorBlockThreshold = 1,
    und_len: int | None = None,
) -> torch.Tensor:
    """Apply shared stream visibility to generator rows in a dense bool mask."""

    if und_ar_mask is None:
        return attn_mask
    if und_len is None:
        und_len = int(und_ar_mask.shape[-1])
    threshold = _broadcast_gen_block_threshold(und_ar_mask, gen_block_threshold)
    generator_block = und_ar_mask >= threshold
    attn_mask[:, und_len:, :und_len] &= ~generator_block[:, None, :]
    return attn_mask


def build_generator_to_understander_attention_mask(
    und_pad_mask: torch.Tensor,
    *,
    gen_len: int,
    und_ar_mask: torch.Tensor | None,
    gen_block_threshold: GeneratorBlockThreshold = 1,
) -> torch.Tensor:
    """Build bool [B, G, U] mask for generator queries attending to understander keys."""

    und_attn_mask = und_pad_mask[:, None, :].expand(-1, gen_len, -1).clone()
    if und_ar_mask is not None:
        threshold = _broadcast_gen_block_threshold(und_ar_mask, gen_block_threshold)
        generator_block = und_ar_mask >= threshold
        und_attn_mask = und_attn_mask & ~generator_block[:, None, :]
    return und_attn_mask


def build_self_attention_mask(input_mask: torch.Tensor, mask_ar: torch.Tensor) -> torch.Tensor:
    """Build bool [B, S, S] self-attention mask from padding and AR groups."""

    cumsum = torch.cumsum(mask_ar.to(dtype=torch.long), dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] & input_mask[:, :, None]
    return attn_mask & valid_mask


def _ensure_batched_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.ndim == 1:
        return mask.unsqueeze(0)
    return mask


def build_mot_generator_attention_mask(
    *,
    und_len: int,
    gen_len: int,
    und_ar_mask: torch.Tensor | None = None,
    und_pad_mask: torch.Tensor | None = None,
    gen_attn_mask: torch.Tensor | None = None,
    gen_block_threshold: GeneratorBlockThreshold = 1,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Build bool [B, G, U+G] mask for generator queries across both streams."""

    und_ar_mask = _ensure_batched_mask(und_ar_mask)
    und_pad_mask = _ensure_batched_mask(und_pad_mask)
    gen_attn_mask = _ensure_batched_mask(gen_attn_mask)

    visible_und = build_generator_visible_und_mask(
        und_ar_mask,
        und_pad_mask=und_pad_mask,
        gen_block_threshold=gen_block_threshold,
    )
    if visible_und is None and gen_attn_mask is None:
        return None

    if visible_und is not None:
        visible_und = visible_und.to(dtype=torch.bool)
        batch = int(visible_und.shape[0])
        mask_device = visible_und.device
    else:
        gen_attn_mask = gen_attn_mask.to(dtype=torch.bool)
        batch = int(gen_attn_mask.shape[0])
        mask_device = gen_attn_mask.device
        visible_und = torch.ones(batch, und_len, dtype=torch.bool, device=mask_device)

    if device is not None:
        mask_device = device
        visible_und = visible_und.to(device=device)

    if visible_und.shape[-1] != und_len:
        raise ValueError(f"visible understander mask length must match und_len={und_len}, got {tuple(visible_und.shape)}")
    und_visible = visible_und[:, None, :].expand(-1, gen_len, -1)

    if gen_attn_mask is None:
        gen_visible = torch.ones(batch, gen_len, gen_len, dtype=torch.bool, device=mask_device)
    else:
        gen_visible = gen_attn_mask.to(device=mask_device, dtype=torch.bool)
        if gen_visible.shape[-2:] != (gen_len, gen_len):
            raise ValueError(f"gen_attn_mask must be [B,{gen_len},{gen_len}], got {tuple(gen_visible.shape)}")
    return torch.cat([und_visible, gen_visible], dim=-1)


def sdpa_attention_with_bool_mask(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> torch.Tensor:
    """Apply the shared SDPA operator to model BHSD inputs and return BSHD."""

    return ATTENTION.resolve(ATTENTION_SCALED_DOT_PRODUCT_SDPA)(
        query_states,
        key_states,
        value_states,
        mask,
        num_key_value_groups=num_key_value_groups,
        query_scale=query_scale,
    ).output


def flash_attention2_bhsd(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> torch.Tensor:
    """Apply native-GQA FlashAttention2 to unmasked model BHSD inputs."""

    return ATTENTION.resolve(ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2)(
        query_states,
        key_states,
        value_states,
        None,
        num_key_value_groups=num_key_value_groups,
        query_scale=query_scale,
    ).output
