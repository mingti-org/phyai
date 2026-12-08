from __future__ import annotations

from dataclasses import dataclass

import torch

from enactive.modeling.models.common.attention import (
    SDPAMask,
    build_generator_visible_und_mask,
    build_mot_generator_attention_mask,
)
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.attention import ATTENTION, AttentionResult
from enactive.modeling.ops.attention.flash_attention_2 import flash_attention_2_varlen
from enactive.modeling.ops.selection_spec import OperatorSelection
from enactive.modeling.ops.attention_spec import (
    ATTENTION_POSTSCALED_FP32_EAGER,
)
from enactive.modeling.models.common.attention import _ensure_batched_mask


@dataclass(frozen=True)
class MoTAttentionPlan:
    """Execution plan selected for a MoT cross-path attention call."""

    kind: str
    visible_und_len: int | None = None
    requested_implementation: OperatorSelection | None = None
    executed_implementation: OperatorSelection | None = None
    fallback_reason: str | None = None


@dataclass(frozen=True)
class MoTPrefixFlashPlan:
    """Reusable packing indices for bidirectional prefix + generator attention."""

    und_mask: torch.Tensor
    und_cu_seqlens: torch.Tensor
    gen_cu_seqlens: torch.Tensor
    key_cu_seqlens: torch.Tensor
    und_source_batch_positions: torch.Tensor
    und_source_token_positions: torch.Tensor
    und_key_destinations: torch.Tensor
    gen_key_destinations: torch.Tensor
    total_key_tokens: int
    und_len: int
    gen_len: int


def build_mot_prefix_flash_plan(
    und_pad_mask: torch.Tensor,
    *,
    gen_len: int,
) -> MoTPrefixFlashPlan:
    """Build one per-forward varlen packing plan shared by every MoT layer."""

    if und_pad_mask.ndim != 2:
        raise ValueError(f"und_pad_mask must be [B,U], got {tuple(und_pad_mask.shape)}")
    if gen_len < 1:
        raise ValueError("gen_len must be positive")
    und_mask = und_pad_mask.to(dtype=torch.bool)
    batch, und_len = und_mask.shape
    und_lengths = und_mask.sum(dim=1, dtype=torch.int32)
    if bool((und_lengths == 0).any().item()):
        raise ValueError("FlashAttention prefix path requires at least one valid understander token per sample")

    und_cu = torch.zeros(batch + 1, dtype=torch.int32, device=und_mask.device)
    und_cu[1:] = torch.cumsum(und_lengths, dim=0)
    gen_cu = torch.arange(
        0,
        (batch + 1) * gen_len,
        gen_len,
        dtype=torch.int32,
        device=und_mask.device,
    )
    key_lengths = und_lengths + int(gen_len)
    key_cu = torch.zeros_like(und_cu)
    key_cu[1:] = torch.cumsum(key_lengths, dim=0)

    und_source_positions = torch.nonzero(und_mask, as_tuple=False)
    und_source_batch_positions = und_source_positions[:, 0]
    und_source_token_positions = und_source_positions[:, 1]
    und_local_positions = torch.cumsum(und_mask.to(dtype=torch.int32), dim=1) - 1
    und_destinations = (
        key_cu[und_source_batch_positions]
        + und_local_positions[und_source_batch_positions, und_source_token_positions]
    ).long()
    gen_positions = torch.arange(gen_len, device=und_mask.device)
    gen_destinations = (
        key_cu[:-1, None] + und_lengths[:, None] + gen_positions[None, :]
    ).reshape(-1).long()
    return MoTPrefixFlashPlan(
        und_mask=und_mask,
        und_cu_seqlens=und_cu,
        gen_cu_seqlens=gen_cu,
        key_cu_seqlens=key_cu,
        und_source_batch_positions=und_source_batch_positions,
        und_source_token_positions=und_source_token_positions,
        und_key_destinations=und_destinations,
        gen_key_destinations=gen_destinations,
        total_key_tokens=int(key_cu[-1].item()),
        und_len=int(und_len),
        gen_len=int(gen_len),
    )


def mot_prefix_flash_attention_bhsd(
    und_query: torch.Tensor,
    gen_query: torch.Tensor,
    und_key: torch.Tensor,
    und_value: torch.Tensor,
    gen_key: torch.Tensor,
    gen_value: torch.Tensor,
    *,
    plan: MoTPrefixFlashPlan,
    query_scale: float | None = None,
) -> torch.Tensor:
    """Run exact prefix visibility with two native-GQA varlen FA2 calls."""

    if und_query.device.type != "cuda" or und_query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("FlashAttention prefix path requires CUDA FP16/BF16 tensors")
    batch, query_heads, und_len, head_dim = und_query.shape
    if (batch, und_len) != tuple(plan.und_mask.shape):
        raise ValueError(
            "FlashAttention prefix plan does not match understander query shape: "
            f"plan={tuple(plan.und_mask.shape)}, query={(batch, und_len)}"
        )
    if gen_query.shape[:3] != (batch, query_heads, plan.gen_len):
        raise ValueError(
            "FlashAttention prefix plan does not match generator query shape: "
            f"query={tuple(gen_query.shape)}, expected={(batch, query_heads, plan.gen_len, head_dim)}"
        )

    source = (plan.und_source_batch_positions, plan.und_source_token_positions)
    und_query_packed = und_query.transpose(1, 2)[source]
    und_key_packed = und_key.transpose(1, 2)[source]
    und_value_packed = und_value.transpose(1, 2)[source]
    und_output_packed = flash_attention_2_varlen(
        und_query_packed,
        und_key_packed,
        und_value_packed,
        query_cu_seqlens=plan.und_cu_seqlens,
        key_cu_seqlens=plan.und_cu_seqlens,
        max_query_length=plan.und_len,
        max_key_length=plan.und_len,
        query_scale=query_scale,
    )
    und_output = und_query.new_zeros(batch, plan.und_len, query_heads, head_dim)
    und_output[source] = und_output_packed

    key_value_heads = und_key.shape[1]
    combined_key = und_key.new_empty(plan.total_key_tokens, key_value_heads, head_dim)
    combined_value = und_value.new_empty(plan.total_key_tokens, key_value_heads, head_dim)
    combined_key.index_copy_(0, plan.und_key_destinations, und_key_packed)
    combined_value.index_copy_(0, plan.und_key_destinations, und_value_packed)
    combined_key.index_copy_(
        0,
        plan.gen_key_destinations,
        gen_key.transpose(1, 2).reshape(-1, key_value_heads, head_dim),
    )
    combined_value.index_copy_(
        0,
        plan.gen_key_destinations,
        gen_value.transpose(1, 2).reshape(-1, key_value_heads, head_dim),
    )
    gen_output = flash_attention_2_varlen(
        gen_query.transpose(1, 2).reshape(-1, query_heads, head_dim),
        combined_key,
        combined_value,
        query_cu_seqlens=plan.gen_cu_seqlens,
        key_cu_seqlens=plan.key_cu_seqlens,
        max_query_length=plan.gen_len,
        max_key_length=plan.und_len + plan.gen_len,
        query_scale=query_scale,
    ).reshape(batch, plan.gen_len, query_heads, head_dim)
    return torch.cat((und_output, gen_output), dim=1)



def mot_attention_bhsd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
    mot_attention: OperatorSelection | tuple[str, str] | dict[str, str],
) -> torch.Tensor:
    """Run the selected MoT operator for ``[B, H, S, D]`` tensors."""

    selection = normalize_optional_operator_selection("mot_attention", mot_attention)
    return ATTENTION.resolve(selection)(
        query,
        key,
        value,
        attention_mask,
        num_key_value_groups=num_key_value_groups,
        query_scale=query_scale,
    ).output


def eager_attention_bhsd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | SDPAMask | None,
    *,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
) -> torch.Tensor:
    """Run the Transformers eager attention formula for ``[B,H,S,D]`` tensors.

    A Pi prefix may use this eager primitive while the action suffix uses its
    configured MoT backend. The two choices remain source- and
    model-family-neutral and are supplied by their respective owners.
    """

    return ATTENTION.resolve(ATTENTION_POSTSCALED_FP32_EAGER)(
        query,
        key,
        value,
        attention_mask,
        num_key_value_groups=num_key_value_groups,
        query_scale=query_scale,
    ).output


def _mot_attention_plan(
    result: AttentionResult,
    *,
    layout: str,
    masked: bool,
    visible_und_len: int,
) -> MoTAttentionPlan:
    """Attach model visibility/layout to the executed operator's metadata."""

    executed = result.executed_implementation
    if result.fallback_reason is not None:
        executed = f"{result.requested_implementation}_{executed}_fallback"
    mask_kind = "masked" if masked else "unmasked"
    return MoTAttentionPlan(
        kind=f"{layout}_{executed}_{mask_kind}",
        visible_und_len=visible_und_len,
        requested_implementation=result.requested_implementation,
        executed_implementation=result.executed_implementation,
        fallback_reason=result.fallback_reason,
    )


def mot_cross_path_attention(
    query: torch.Tensor,
    und_key: torch.Tensor,
    und_value: torch.Tensor,
    gen_key: torch.Tensor,
    gen_value: torch.Tensor,
    *,
    und_ar_mask: torch.Tensor | None = None,
    und_pad_mask: torch.Tensor | None = None,
    gen_attn_mask: torch.Tensor | None = None,
    gen_block_threshold: int | torch.Tensor = 1,
    understander_query: torch.Tensor | None = None,
    attention_mask: torch.Tensor | SDPAMask | None = None,
    sequence_dim: int = 1,
    num_key_value_groups: int = 1,
    query_scale: float | None = None,
    mot_attention: OperatorSelection | tuple[str, str] | dict[str, str],
) -> tuple[torch.Tensor, MoTAttentionPlan]:
    """Shared MoT generator-to-understander cross-path attention.

    The default tensor layout is ``[B, S, H, D]`` for diffusers. Pi supplies
    ``sequence_dim=2`` for ``[B, H, S, D]`` tensors. ``understander_query``
    enables the full two-tower training pass; omitting it runs generator
    queries only against both towers.
    """

    if sequence_dim < 0:
        sequence_dim += query.ndim
    if sequence_dim < 0 or sequence_dim >= query.ndim:
        raise ValueError(f"Invalid MoT sequence_dim={sequence_dim} for query shape {tuple(query.shape)}")
    selection = normalize_optional_operator_selection("mot_attention", mot_attention)

    if sequence_dim == 2:
        all_query = (
            torch.cat([understander_query, query], dim=sequence_dim)
            if understander_query is not None
            else query
        )
        all_key = torch.cat([und_key, gen_key], dim=sequence_dim)
        all_value = torch.cat([und_value, gen_value], dim=sequence_dim)
        result = ATTENTION.resolve(selection)(
            all_query,
            all_key,
            all_value,
            attention_mask,
            num_key_value_groups=num_key_value_groups,
            query_scale=query_scale,
        )
        return result.output, _mot_attention_plan(
            result,
            layout="bhsd",
            masked=attention_mask is not None,
            visible_und_len=und_key.shape[sequence_dim],
        )

    if understander_query is not None:
        raise ValueError("understander_query requires sequence_dim=2")
    if sequence_dim != 1:
        raise ValueError("MoT attention supports sequence_dim=1 or sequence_dim=2")
    gen_len = query.shape[1]
    und_len = und_key.shape[1]
    full_mask = attention_mask
    if full_mask is None:
        visible_und = build_generator_visible_und_mask(
            _ensure_batched_mask(und_ar_mask),
            und_pad_mask=_ensure_batched_mask(und_pad_mask),
            gen_block_threshold=gen_block_threshold,
        )
        if visible_und is not None:
            visible_und = visible_und.to(device=query.device, dtype=torch.bool)
        if not (
            (visible_und is None and gen_attn_mask is None)
            or (visible_und is not None and bool(visible_und.all().item()) and gen_attn_mask is None)
        ):
            full_mask = build_mot_generator_attention_mask(
                und_len=und_len,
                gen_len=gen_len,
                und_ar_mask=und_ar_mask,
                und_pad_mask=und_pad_mask,
                gen_attn_mask=gen_attn_mask,
                gen_block_threshold=gen_block_threshold,
                device=query.device,
            )

    key = torch.cat([und_key, gen_key], dim=1)
    value = torch.cat([und_value, gen_value], dim=1)
    result = ATTENTION.resolve(selection)(
        query.permute(0, 2, 1, 3),
        key.permute(0, 2, 1, 3),
        value.permute(0, 2, 1, 3),
        full_mask,
        num_key_value_groups=num_key_value_groups,
        query_scale=query_scale,
    )
    return result.output, _mot_attention_plan(
        result,
        layout="bshd",
        masked=full_mask is not None,
        visible_und_len=und_len,
    )
