from __future__ import annotations

import torch


def repeat_kv_heads(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat grouped-query K/V heads in a ``[B, H_kv, S, D]`` tensor."""

    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states.unsqueeze(2).expand(batch, num_key_value_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


class SDPAMask:
    """One forward call's immutable bool mask and bounded SDPA preparation.

    Layer loops may share this object while the source mask stays unchanged.
    The bool visibility mask stays bool; no quadratic additive bias is allocated.
    Uniform fallback probabilities use the actual query dtype, including autocast.
    Only one dtype/device/key-length preparation is retained; no Q/K/V or graph
    is held. ``mask`` has shape ``[B, Q, K]`` with true entries visible.
    """

    def __init__(self, mask: torch.Tensor) -> None:
        self.mask = mask
        self._prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def prepare(
        self, *, dtype: torch.dtype, device: torch.device, key_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prepared = self._prepared
        if (
            prepared is None
            or prepared[2].dtype != dtype
            or prepared[0].device != device
            or prepared[2].shape[0] != key_length
        ):
            bias = self.mask.to(device=device).unsqueeze(1)
            fully_masked_queries = ~self.mask.to(device=device).any(dim=-1)
            uniform_probabilities = torch.softmax(
                torch.zeros(key_length, dtype=torch.float32, device=device), dim=-1,
            ).to(dtype=dtype)
            prepared = (bias, fully_masked_queries, uniform_probabilities)
            self._prepared = prepared
        return prepared
