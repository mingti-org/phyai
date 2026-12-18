"""Iluvatar fused SwiGLU MoE backed by ``ixmm`` grouped GEMM.

Implements the PHYAI ``moe`` operator contract on Iluvatar GPUs using
``ixmm.gemm.f16.gemm_f16_groupgemm_nt_v1``. Token sorting, expert layout
construction, and FC2 row unpermutation stay entirely on device with no
host-device synchronization, so the path is safe under CUDA Graph capture
and dynamic-routing replay.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def fused_moe(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    fc1_expert_weights: torch.Tensor,
    fc2_expert_weights: torch.Tensor,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> torch.Tensor:
    """Compute and combine selected SwiGLU experts via ixmm NT group GEMM.

    Args:
        hidden_states: Contiguous ``[T, H]`` FP16/BF16 CUDA tensor.
        selected_experts: ``[T, K]`` integer expert indices in ``[0, E)``.
        routing_weights: ``[T, K]`` routing weights.
        fc1_expert_weights: ``[E, 2 * I, H]`` weights in ``[up, gate]`` order.
        fc2_expert_weights: ``[E, H, I]`` weights.
        tp_size: Tensor-parallel world size (reduction belongs to the caller).
        tp_rank: Tensor-parallel rank (unused; weights are pre-sharded).
    """
    del tp_size, tp_rank
    import ixmm

    if hidden_states.ndim != 2:
        raise ValueError(
            f"iluvatar fused_moe expects 2D hidden_states [T, H], got {tuple(hidden_states.shape)}."
        )
    num_tokens, hidden_size = hidden_states.shape
    if selected_experts.ndim != 2 or selected_experts.shape[0] != num_tokens:
        raise ValueError(
            f"selected_experts must have shape [{num_tokens}, K], got {tuple(selected_experts.shape)}."
        )
    top_k = selected_experts.shape[1]
    if tuple(routing_weights.shape) != (num_tokens, top_k):
        raise ValueError(
            f"routing_weights must have shape [{num_tokens}, {top_k}], "
            f"got {tuple(routing_weights.shape)}."
        )
    if fc1_expert_weights.ndim != 3:
        raise ValueError(
            f"fc1_expert_weights must be 3D [E, 2 * I, H], got {tuple(fc1_expert_weights.shape)}."
        )
    num_experts, two_intermediate, fc1_hidden = fc1_expert_weights.shape
    if two_intermediate % 2 != 0:
        raise ValueError(
            f"fc1_expert_weights dim 1 must be even (2 * I), got {two_intermediate}."
        )
    if fc1_hidden != hidden_size:
        raise ValueError(
            f"fc1_expert_weights hidden dim {fc1_hidden} != hidden_states dim {hidden_size}."
        )
    intermediate_size = two_intermediate // 2
    expected_fc2 = (num_experts, hidden_size, intermediate_size)
    if tuple(fc2_expert_weights.shape) != expected_fc2:
        raise ValueError(
            f"fc2_expert_weights must have shape {expected_fc2}, "
            f"got {tuple(fc2_expert_weights.shape)}."
        )
    if num_tokens == 0 or top_k == 0:
        return torch.zeros_like(hidden_states)

    x = hidden_states.contiguous()
    fc1_w = fc1_expert_weights.contiguous()
    fc2_w = fc2_expert_weights.contiguous()
    device = x.device
    dtype = x.dtype

    # Pure-GPU routing permutation and [E, 2] [start, end) layout (CUDA-Graph safe).
    flat_ids = selected_experts.reshape(-1).to(torch.int64)
    total_assignments = num_tokens * top_k
    order = torch.argsort(flat_ids, stable=True)

    counts = torch.zeros(num_experts, device=device, dtype=torch.int32)
    counts.scatter_add_(
        0,
        flat_ids,
        torch.ones(total_assignments, device=device, dtype=torch.int32),
    )
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    group_layout = torch.stack((ends - counts, ends), dim=-1).contiguous()

    token_indices = order // top_k
    x_sorted = x.index_select(0, token_indices).contiguous()

    # FC1: [T * K, H] @ [E, 2 * I, H]^T -> [T * K, 2 * I] in [up, gate] order.
    fc1_out = torch.empty(
        (total_assignments, two_intermediate), device=device, dtype=dtype
    )
    ixmm.gemm.f16.gemm_f16_groupgemm_nt_v1(x_sorted, fc1_w, group_layout, fc1_out)

    # SwiGLU: silu(gate) * up.
    up, gate = fc1_out.chunk(2, dim=-1)
    act = (F.silu(gate) * up).contiguous()

    # FC2 with row_mapping writes directly into original [T, K, H] layout,
    # avoiding atomic index_add_ contention.
    fc2_out = torch.empty((total_assignments, hidden_size), device=device, dtype=dtype)
    row_mapping = order.to(torch.int32).contiguous()
    ixmm.gemm.f16.gemm_f16_groupgemm_nt_v1(
        act, fc2_w, group_layout, fc2_out, row_mapping=row_mapping
    )

    weights = routing_weights.to(torch.float32).unsqueeze(-1)
    combined = (fc2_out.view(num_tokens, top_k, hidden_size).float() * weights).sum(
        dim=1
    )
    return combined.to(dtype)


__all__ = ["fused_moe"]
