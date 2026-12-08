"""Discounted targets for partially executed action chunks."""

from collections.abc import Sequence
import math

import torch


def discounted_target(rewards, valid_mask, bootstrap, next_q, gamma):
    if rewards.shape != valid_mask.shape or rewards.ndim != 2:
        raise ValueError("Rewards and valid mask must be matching [batch, chunk] tensors")
    lengths = valid_mask.long().sum(-1)
    expected = torch.arange(rewards.shape[1], device=rewards.device)[None] < lengths[:, None]
    if (lengths <= 0).any() or not torch.equal(valid_mask.bool(), expected):
        raise ValueError("Valid steps must form a non-empty contiguous chunk prefix")
    discounts = gamma ** torch.arange(rewards.shape[1], device=rewards.device)
    return (rewards * valid_mask * discounts).sum(-1, keepdim=True) + (
        bootstrap.reshape(-1, 1) * gamma ** lengths[:, None] * next_q
    )


def complete_demonstration_returns(
    rewards: torch.Tensor,
    valid_mask: torch.Tensor,
    terminal: torch.Tensor,
    episode_ids: Sequence[str],
    frame_starts: Sequence[int],
    gamma: float,
) -> torch.Tensor:
    """Return a discounted target per chunk of a complete, contiguous demonstration."""
    if not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Demonstration gamma must be in (0, 1]")
    if (
        rewards.ndim != 2
        or rewards.shape != valid_mask.shape
        or not rewards.is_floating_point()
        or not torch.isfinite(rewards).all()
        or valid_mask.dtype != torch.bool
        or (rewards[~valid_mask] != 0).any()
    ):
        raise ValueError("Demonstration rewards must be finite with zero padding and a matching boolean mask")
    count = len(rewards)
    if not count or len(episode_ids) != count or len(frame_starts) != count:
        raise ValueError("Demonstration metadata must identify every chunk")
    if terminal.shape != (count,) or terminal.dtype != torch.bool:
        raise ValueError("Demonstration terminal flags must be a boolean vector")

    chunks = discounted_target(
        rewards, valid_mask, terminal.new_zeros(count), rewards.new_zeros(count, 1), gamma
    ).detach()
    lengths = valid_mask.sum(-1).tolist()
    ends = terminal.tolist()
    episodes: dict[str, list[int]] = {}
    for index, (episode_id, start) in enumerate(zip(episode_ids, frame_starts, strict=True)):
        if not isinstance(episode_id, str) or not episode_id or type(start) is not int or start < 0:
            raise ValueError("Demonstration episode IDs and frame starts must be valid")
        episodes.setdefault(episode_id, []).append(index)
    result = torch.empty_like(chunks)
    for indices in episodes.values():
        indices.sort(key=frame_starts.__getitem__)
        if not ends[indices[-1]] or any(ends[index] for index in indices[:-1]):
            raise ValueError("Each demonstration must terminate at its last chunk only")
        for previous, current in zip(indices, indices[1:]):
            if frame_starts[previous] + lengths[previous] != frame_starts[current]:
                raise ValueError("Demonstration chunks must not overlap or have gaps")
        future = rewards.new_zeros(())
        for index in reversed(indices):
            future = chunks[index, 0] + gamma ** lengths[index] * future
            result[index, 0] = future
    return result
