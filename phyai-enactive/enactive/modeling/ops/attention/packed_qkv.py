"""Fused self-attention with packed input and output projections."""

import torch


def torch_packed_qkv_self_attention(
    hidden_states: torch.Tensor,
    in_proj_weight: torch.Tensor,
    in_proj_bias: torch.Tensor,
    out_proj_weight: torch.Tensor,
    out_proj_bias: torch.Tensor,
    *,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume BSH activations and packed QKV weights, returning output and weights."""
    return torch._native_multi_head_attention(
        hidden_states,
        hidden_states,
        hidden_states,
        hidden_states.shape[-1],
        num_heads,
        in_proj_weight,
        in_proj_bias,
        out_proj_weight,
        out_proj_bias,
        None,
        True,
        False,
        None,
    )
