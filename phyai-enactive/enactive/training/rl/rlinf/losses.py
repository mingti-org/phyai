"""PPO/GRPO loss, advantage, metric, and audit helpers for Enactive RLinf runtime."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from rlinf.algorithms.losses import compute_ppo_actor_loss
from rlinf.algorithms.registry import policy_loss
from rlinf.algorithms.utils import huber_loss, postprocess_loss_metric, preprocess_loss_inputs
from rlinf.utils.utils import (
    masked_mean,
    masked_mean_ratio,
)
from enactive.training.rl.common.audit import RLAuditLogger, summarize_tensor


ENACTIVE_ROLLOUT_CONTROL_KEY = "__enactive_rollout_control__"


def _expand_loss_mask_for_tensor(
    loss_mask: torch.Tensor | None,
    tensor: torch.Tensor,
) -> torch.Tensor | None:
    if loss_mask is None:
        return None
    mask = loss_mask.to(device=tensor.device, dtype=torch.bool)
    while mask.ndim > tensor.ndim and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    while mask.ndim < tensor.ndim:
        mask = mask.unsqueeze(-1)
    if tuple(mask.shape) == tuple(tensor.shape):
        return mask
    try:
        return torch.broadcast_to(mask, tensor.shape)
    except RuntimeError:
        return None


def _safe_masked_normalize(
    tensor: torch.Tensor,
    loss_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    mask = _expand_loss_mask_for_tensor(loss_mask, tensor)
    valid = tensor[mask] if mask is not None else tensor.reshape(-1)
    finite = valid[torch.isfinite(valid.detach().float())]
    info: dict[str, Any] = {
        "valid_count": int(valid.numel()),
        "finite_count": int(finite.numel()),
        "std_defined": bool(finite.numel() > 1),
        "mask_shape": list(mask.shape) if mask is not None else None,
        "tensor_shape": list(tensor.shape),
    }
    if finite.numel() == 0:
        info["mode"] = "identity_no_valid_values"
        return tensor, info
    mean = finite.mean()
    info["mean"] = float(mean.detach().float().cpu().item())
    if finite.numel() == 1:
        info["mode"] = "center_only_single_value"
        return tensor - mean, info
    std = finite.std()
    info["std"] = float(std.detach().float().cpu().item())
    info["mode"] = "standardize"
    return (tensor - mean) / (std + 1.0e-5), info


def _safe_explained_variance(
    *,
    returns: torch.Tensor,
    values: torch.Tensor,
    loss_mask: torch.Tensor | None,
) -> torch.Tensor:
    mask = _expand_loss_mask_for_tensor(loss_mask, returns)
    if mask is not None and tuple(mask.shape) == tuple(returns.shape):
        masked_returns = returns[mask]
        masked_values = values[mask]
    else:
        masked_returns = returns.reshape(-1)
        masked_values = values.reshape(-1)
    if masked_returns.numel() <= 1:
        return torch.tensor(float("nan"), device=returns.device)
    var_returns = torch.var(masked_returns)
    if torch.isnan(var_returns) or var_returns == 0:
        return torch.tensor(float("nan"), device=returns.device)
    var_diff = torch.var(masked_returns - masked_values)
    if torch.isnan(var_diff):
        return torch.tensor(float("nan"), device=returns.device)
    return 1 - var_diff / var_returns


def _metric_to_cpu_scalar(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        scalar = float(value.detach().float().cpu().item())
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        scalar = float(value.reshape(-1)[0])
    elif isinstance(value, (int, float, np.number)):
        scalar = float(value)
    else:
        return None
    return scalar if np.isfinite(scalar) else None


def _mean_metric_values(metrics: dict[str, list[Any]]) -> dict[str, float]:
    reduced: dict[str, float] = {}
    for key, values in metrics.items():
        scalars = [
            scalar
            for scalar in (_metric_to_cpu_scalar(value) for value in values)
            if scalar is not None
        ]
        if scalars:
            reduced[key] = float(np.mean(scalars))
    return reduced


def _compute_ppo_critic_loss_safe(
    values: torch.Tensor,
    returns: torch.Tensor,
    prev_values: torch.Tensor,
    value_clip: float,
    huber_delta: float,
    loss_mask: torch.Tensor | None = None,
    max_episode_steps: int | None = None,
    loss_mask_sum: torch.Tensor | None = None,
    **_: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    loss_mask_ratio = None
    loss_agg_func = masked_mean
    if (
        max_episode_steps is not None
        and loss_mask_sum is not None
        and loss_mask is not None
    ):
        loss_mask_ratio = (loss_mask_sum * 1.0) / max_episode_steps
        loss_agg_func = masked_mean_ratio

    value_pred_clipped = prev_values + (values - prev_values).clamp(
        -value_clip,
        value_clip,
    )
    value_loss_original = huber_loss(returns - values, huber_delta)
    value_loss_clipped = huber_loss(returns - value_pred_clipped, huber_delta)
    value_loss = torch.max(value_loss_original, value_loss_clipped)
    value_loss = loss_agg_func(value_loss, loss_mask, loss_mask_ratio)

    value_clip_indicator = (value_pred_clipped - prev_values).abs() > value_clip
    value_clip_ratio = value_clip_indicator.float().mean()
    explained_variance = _safe_explained_variance(
        returns=returns,
        values=values,
        loss_mask=loss_mask,
    )
    return value_loss, {
        "critic/value_loss": value_loss.detach(),
        "critic/value_clip_ratio": value_clip_ratio.detach(),
        "critic/explained_variance": explained_variance.detach(),
    }


def _policy_loss(**kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    if kwargs.get("task_type") != "embodied" or kwargs.get("loss_type") != "actor_critic":
        return policy_loss(**kwargs)
    processed = preprocess_loss_inputs(**kwargs)
    actor_loss, actor_metrics = compute_ppo_actor_loss(**processed)
    critic_loss, critic_metrics = _compute_ppo_critic_loss_safe(**processed)
    metrics_data = {**actor_metrics, **critic_metrics}
    return actor_loss + critic_loss, postprocess_loss_metric(metrics_data)


def _masked_grpo_embodied_advantages(
    *,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    reward_type: str,
    valid_rollout_mask: torch.Tensor | None,
) -> torch.Tensor:
    if reward_type == "chunk_level":
        rewards = rewards.sum(dim=-1, keepdim=True)
        dones = dones.max(dim=-1, keepdim=True)[0]
        loss_mask = loss_mask.max(dim=-1, keepdim=True)[0]
    num_chunk, batch_size, chunk_size = rewards.shape
    n_steps = num_chunk * chunk_size
    flat_rewards = rewards.transpose(1, 2).reshape(n_steps, batch_size)
    flat_loss_mask = loss_mask.transpose(1, 2).reshape(n_steps, batch_size).bool()
    flat_dones = dones.transpose(1, 2).reshape((num_chunk + 1) * chunk_size, batch_size)
    flat_dones = flat_dones[-(n_steps + 1) :]

    scores = torch.zeros(batch_size, device=rewards.device, dtype=rewards.dtype)
    for step in reversed(range(n_steps)):
        valid_step = flat_loss_mask[step]
        scores = scores.masked_fill(valid_step & flat_dones[step + 1].bool(), 0.0)
        scores = scores + flat_rewards[step].masked_fill(~valid_step, 0.0)

    if valid_rollout_mask is None:
        valid = flat_loss_mask.any(dim=0)
    else:
        valid = valid_rollout_mask.to(device=rewards.device, dtype=torch.bool) & flat_loss_mask.any(dim=0)
    if batch_size % group_size:
        raise ValueError(f"batch size {batch_size} must be divisible by group_size {group_size}")
    grouped_scores = scores.view(-1, group_size)
    grouped_valid = valid.view(-1, group_size)
    valid_count = grouped_valid.sum(dim=-1, keepdim=True)
    valid_float = grouped_valid.to(dtype=grouped_scores.dtype)
    mean = (grouped_scores * valid_float).sum(dim=-1, keepdim=True) / valid_count.clamp_min(1).to(grouped_scores.dtype)
    centered = grouped_scores - mean
    var = (centered.pow(2) * valid_float).sum(dim=-1, keepdim=True) / (valid_count - 1).clamp_min(1).to(grouped_scores.dtype)
    std = torch.sqrt(var)
    grouped_advantages = centered / (std + 1e-6)
    grouped_advantages = torch.where(
        (grouped_valid & (valid_count >= 2)),
        grouped_advantages,
        torch.zeros_like(grouped_advantages),
    )
    flat_advantages = (torch.zeros_like(flat_loss_mask, dtype=torch.float32) + grouped_advantages.reshape(1, -1).float())
    flat_advantages = flat_advantages * flat_loss_mask.to(dtype=torch.float32)
    return flat_advantages.reshape(num_chunk, chunk_size, batch_size).transpose(1, 2)


def _episode_metadata(batch: dict[str, Any]) -> dict[str, Any]:
    final_info = batch.get("final_info") or batch.get("_final_info")
    if isinstance(final_info, dict):
        episode = final_info.get("episode")
        if isinstance(episode, dict):
            return episode
    return {
        key: batch[key]
        for key in ("group_id", "reset_state_id")
        if key in batch
    }


def _cfg_value(root: Any, path: tuple[str, ...], default: Any = None) -> Any:
    current = root
    for key in path:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(key, default)
        elif hasattr(current, "get"):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


def filter_policy_advantages_for_loss(
    advantages: torch.Tensor,
    loss_mask: torch.Tensor | None,
    *,
    mode: str,
    min_advantage: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    normalized_mode = str(mode or "none").strip().lower()
    if normalized_mode in {"", "none", "off", "false"}:
        return advantages, {
            "applied": False,
            "mode": "none",
            "min_advantage": float(min_advantage),
        }
    if normalized_mode not in {"positive", "positive_absolute"}:
        raise ValueError(
            "algorithm.policy_advantage_filter must be none, positive, or positive_absolute"
        )
    threshold = float(min_advantage)
    active = advantages > threshold
    mask = None
    if isinstance(loss_mask, torch.Tensor):
        mask = loss_mask.to(device=advantages.device, dtype=torch.bool)
        while mask.ndim < active.ndim:
            mask = mask.unsqueeze(-1)
        try:
            mask = torch.broadcast_to(mask, active.shape)
        except RuntimeError:
            mask = None
    counted_active = active if mask is None else active & mask
    valid_count = int(mask.sum().item()) if mask is not None else int(active.numel())
    active_count = int(counted_active.sum().item())
    filtered = torch.where(active, advantages, torch.zeros_like(advantages))
    return filtered, {
        "applied": True,
        "mode": normalized_mode,
        "min_advantage": threshold,
        "valid_count": valid_count,
        "active_count": active_count,
        "active_fraction": active_count / max(valid_count, 1),
    }


def _clip_advantages_for_loss(
    advantages: torch.Tensor,
    *,
    clip: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    threshold = float(clip)
    if threshold <= 0.0:
        return advantages, {
            "applied": False,
            "clip": threshold,
        }
    clipped = torch.clamp(advantages, min=-threshold, max=threshold)
    changed = clipped.ne(advantages)
    return clipped, {
        "applied": bool(changed.any().item()),
        "clip": threshold,
        "clipped_count": int(changed.sum().item()),
        "total_count": int(changed.numel()),
        "clipped_fraction": int(changed.sum().item()) / max(int(changed.numel()), 1),
    }


def _safe_worker_log_info(worker: Any, message: str) -> None:
    try:
        worker.log_info(message)
    except Exception:
        logging.getLogger(__name__).info(message)


def _get_worker_audit_logger(worker: Any, component: str) -> RLAuditLogger | None:
    cached = getattr(worker, "_enactive_audit_logger", None)
    if cached is not None:
        return cached
    run_metadata = _cfg_value(worker.cfg, ("env", "train", "run_metadata"), None)
    audit_logger = RLAuditLogger.from_run_metadata(
        run_metadata,
        component=component,
        rank=int(getattr(worker, "_rank", 0)),
    )
    worker._enactive_audit_logger = audit_logger
    return audit_logger


def _record_worker_audit(worker: Any, component: str, event: str, payload: dict[str, Any]) -> None:
    audit_logger = _get_worker_audit_logger(worker, component)
    if audit_logger is None:
        return
    try:
        audit_logger.record(event, **payload)
    except Exception:
        logging.getLogger(__name__).exception(
            "failed to write Enactive %s audit event %s",
            component,
            event,
        )


def _summarize_episode_value(value: Any) -> dict[str, Any]:
    summary = summarize_tensor(value)
    if isinstance(value, torch.Tensor):
        flat = value.detach().reshape(-1).cpu()
        if flat.numel() <= 64:
            unique = torch.unique(flat.to(dtype=torch.long) if not flat.dtype.is_floating_point else flat)
            summary["unique_values"] = [
                int(item) if float(item).is_integer() else float(item)
                for item in unique.tolist()
            ]
    return summary


