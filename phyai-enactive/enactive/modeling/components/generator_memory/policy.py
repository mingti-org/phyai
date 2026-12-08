from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState


@dataclass(frozen=True)
class GeneratorPolicyState:
    """Explicit per-trajectory state for online recurrent policy inference."""

    memory_state: GeneratorMemoryState
    temporal_position: torch.Tensor
    observation_sequence: int


def initial_policy_state(
    model: Any,
    batch_size: int,
    *,
    device: torch.device | str | None = None,
) -> GeneratorPolicyState:
    fast_state = model.initial_fast_state(
        batch_size,
        device=device,
    ).detached()
    if not fast_state.layers:
        raise RuntimeError("recurrent policy state requires at least one TTT layer")
    resolved_device = fast_state.layers[0].fc1_weight.device
    state = GeneratorPolicyState(
        memory_state=fast_state,
        temporal_position=torch.zeros(
            batch_size,
            dtype=torch.int64,
            device=resolved_device,
        ),
        observation_sequence=0,
    )
    validate_policy_state(model, state)
    return state


def validate_policy_state(model: Any, state: GeneratorPolicyState) -> int:
    if not isinstance(state, GeneratorPolicyState):
        raise TypeError("policy_state must be GeneratorPolicyState")
    if not isinstance(state.memory_state, GeneratorMemoryState):
        raise TypeError("policy_state.memory_state must be GeneratorMemoryState")
    if not isinstance(state.temporal_position, torch.Tensor):
        raise TypeError("policy_state.temporal_position must be a tensor")
    if state.temporal_position.ndim != 1:
        raise ValueError("policy_state.temporal_position must have shape [B]")
    if state.temporal_position.dtype != torch.int64:
        raise TypeError("policy_state.temporal_position must use torch.int64")
    if torch.any(state.temporal_position < 0).item():
        raise ValueError("policy_state.temporal_position must be non-negative")
    if (
        isinstance(state.observation_sequence, bool)
        or not isinstance(state.observation_sequence, int)
        or state.observation_sequence < 0
    ):
        raise TypeError("policy_state.observation_sequence must be a non-negative integer")

    batch_size = int(state.temporal_position.shape[0])
    if batch_size <= 0:
        raise ValueError("policy_state batch size must be positive")
    for layer_index, layer_state in enumerate(state.memory_state.layers):
        for tensor in (
            layer_state.fc1_weight,
            layer_state.fc1_bias,
            layer_state.fc2_weight,
            layer_state.fc2_bias,
        ):
            if tensor.requires_grad or tensor.grad_fn is not None:
                raise ValueError(f"policy_state fast tensors must be detached for deployment: layer={layer_index}")
    model.generator_memory_module().new_context(
        state=state.memory_state,
        active_mask=torch.ones(
            batch_size,
            dtype=torch.bool,
            device=state.temporal_position.device,
        ),
        temporal_position=state.temporal_position,
        create_graph=False,
        bypass=True,
    )
    return batch_size


def advance_policy_state(
    model: Any,
    old_state: GeneratorPolicyState,
    candidate: GeneratorMemoryState,
) -> GeneratorPolicyState:
    validate_policy_state(model, old_state)
    next_state = GeneratorPolicyState(
        memory_state=candidate.detached(),
        temporal_position=old_state.temporal_position + 1,
        observation_sequence=old_state.observation_sequence + 1,
    )
    validate_policy_state(model, next_state)
    return next_state
