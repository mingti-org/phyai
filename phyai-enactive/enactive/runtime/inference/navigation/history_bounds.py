"""Restore history-token action bounds for policy execution."""

from __future__ import annotations

import torch


def history_action_bounds_from_normalizer(normalizer, action_dim: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse possible per-step q01/q99 stats to 1D bounds for history tokenization."""
    q01 = normalizer.action_q01.detach().to(dtype=torch.float32)
    q99 = normalizer.action_q99.detach().to(dtype=torch.float32)
    if q01.ndim > 1:
        q01 = q01.amin(dim=0)
    if q99.ndim > 1:
        q99 = q99.abs().amax(dim=0)
    dim = max(1, int(action_dim))
    return q01[:dim], q99[:dim]


def restore_history_action_bounds(model, normalizer, *, action_dim: int = 4, logger=None) -> tuple[list, list]:
    action_min, action_max = history_action_bounds_from_normalizer(normalizer, action_dim)
    generator_container = getattr(model, "generator", None)
    generator = getattr(generator_container, "flow_model", None)
    if generator is None:
        generator = getattr(generator_container, "generator", None)
    if generator is not None:
        try:
            param = next(generator.parameters())
            target_device = param.device
        except StopIteration:
            target_device = action_min.device
        action_min = action_min.to(device=target_device)
        action_max = action_max.to(device=target_device)

        def _set_tensor_attr(name: str, value: torch.Tensor) -> None:
            buffers = getattr(generator, "_buffers", {})
            if name in buffers:
                buffers[name] = value
            elif hasattr(generator, name):
                setattr(generator, name, value)
            else:
                generator.register_buffer(name, value)

        _set_tensor_attr("action_min", action_min)
        _set_tensor_attr("action_max", action_max)
        if logger is not None:
            logger.info("✓ history action_min/max restored from normalizer for tokenization")
            logger.info("  history action_min=%s", action_min.detach().cpu().tolist())
            logger.info("  history action_max=%s", action_max.detach().cpu().tolist())
    return action_min.detach().cpu().tolist(), action_max.detach().cpu().tolist()
