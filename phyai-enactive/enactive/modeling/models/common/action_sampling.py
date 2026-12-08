from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from transformers import BatchFeature


def validate_flow_training_noise(
    actions: torch.Tensor, *, noise: torch.Tensor | None, sigmas: torch.Tensor | None
) -> None:
    """Require action-shaped noise and one sigma per sample, without broadcasting."""
    for name, value, expected in (
        ("noise", noise, actions.shape),
        ("sigmas", sigmas, actions.shape[:1]),
    ):
        if value is not None and value.shape != expected:
            raise ValueError(f"{name} must have shape {tuple(expected)}, got {tuple(value.shape)}")


def gaussian_smooth_actions(actions: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Apply 1D Gaussian smoothing along the action horizon axis."""

    if sigma <= 0:
        return actions
    kernel_size = int(6 * sigma + 1) | 1
    half = kernel_size // 2
    t = torch.arange(-half, half + 1, dtype=actions.dtype, device=actions.device)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()

    batch_size, horizon, action_dim = actions.shape
    flat = actions.permute(0, 2, 1).reshape(batch_size * action_dim, 1, horizon)
    padded = torch.nn.functional.pad(flat, (half, half), mode="replicate")
    smoothed = torch.nn.functional.conv1d(padded, kernel.view(1, 1, -1))
    return smoothed.reshape(batch_size, action_dim, horizon).permute(0, 2, 1)


def apply_action_sampling_postprocess(
    run_once: Callable[[], BatchFeature | dict[str, Any]],
    *,
    num_samples: int = 1,
    smooth_sigma: float = 0.0,
    chunk_ensemble: int = 1,
    act_lambda: float = 0.1,
    reduce_auxiliary: Callable[[list[dict], list[float]], dict] | None = None,
) -> BatchFeature:
    """Run an action sampler with optional averaging, chunk ensemble, and smoothing.

    The callable must return an ``action_pred`` tensor. Extra outputs from the
    first sample are preserved, except ``action_pred`` / ``action_pred_full``
    are replaced after post-processing.
    """

    num_samples = max(int(num_samples), 1)
    chunk_ensemble = max(int(chunk_ensemble), 1)
    smooth_sigma = float(smooth_sigma)
    act_lambda = float(act_lambda)

    samples = []

    def sample():
        outputs = BatchFeature(data=dict(run_once()))
        if reduce_auxiliary is not None:
            samples.append(outputs)
        return outputs

    first_outputs = sample()
    action_pred = first_outputs["action_pred"]
    action_accum = action_pred.clone()

    for _ in range(num_samples - 1):
        sampled = sample()
        action_accum = action_accum + sampled["action_pred"]
    action_pred_full = action_accum / num_samples
    sampled_outputs = first_outputs

    if chunk_ensemble > 1:
        horizon = int(action_pred_full.shape[1])
        t_idx = torch.arange(horizon, device=action_pred_full.device, dtype=action_pred_full.dtype)
        weights = torch.exp(-act_lambda * t_idx)
        weighted_sum = weights[None, :, None] * action_pred_full
        weight_sum = weights.clone().unsqueeze(0).expand(action_pred_full.shape[0], -1)
        for _ in range(chunk_ensemble - 1):
            sampled = sample()
            weighted_sum = weighted_sum + weights[None, :, None] * sampled["action_pred"]
            weight_sum = weight_sum + weights[None, :]
        action_pred_full = weighted_sum / weight_sum[:, :, None]

    if smooth_sigma > 0:
        action_pred_full = gaussian_smooth_actions(action_pred_full, sigma=smooth_sigma)

    sampled_outputs["action_pred"] = action_pred_full
    sampled_outputs["action_pred_full"] = action_pred_full
    if reduce_auxiliary is not None and len(samples) > 1:
        # The initial Monte Carlo mean contributes one chunk to the ensemble.
        # Its samples therefore carry 1/(num_samples*chunk_ensemble) each.
        sample_weights = ([1.0 / (num_samples * chunk_ensemble)] * num_samples
                          + [1.0 / chunk_ensemble] * (chunk_ensemble - 1))
        sampled_outputs.update(reduce_auxiliary(samples, sample_weights))
    return sampled_outputs
