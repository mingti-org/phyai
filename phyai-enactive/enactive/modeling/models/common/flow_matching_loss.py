from __future__ import annotations

from typing import Any
from copy import copy

import torch
import torch.nn.functional as F

from enactive.core.common.trajectory_ops import torch_relative_deltas_to_absolute
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    normalize_flow_matching_padding_mode,
    normalize_flow_matching_loss_reduction,
)


def denorm_minmax(x: torch.Tensor, min_v: torch.Tensor, max_v: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, -1, 1)
    return (x + 1) / 2 * (max_v - min_v) + min_v


def norm_minmax(x: torch.Tensor, min_v: torch.Tensor, max_v: torch.Tensor) -> torch.Tensor:
    diff = max_v - min_v
    mask = diff > 1e-6
    safe_diff = torch.where(mask, diff, torch.ones_like(diff))
    normed = (x - min_v) / safe_diff * 2 - 1
    normed = torch.where(mask, normed, torch.zeros_like(normed))
    return torch.clamp(normed, -1, 1)


def align_horizon_stats(stats: torch.Tensor, horizon: int) -> torch.Tensor:
    """Align per-step trajectory stats to the runtime action horizon."""
    if stats.ndim != 2 or stats.shape[0] == horizon:
        return stats
    stats_t = stats.float().transpose(0, 1).unsqueeze(0)
    aligned = F.interpolate(stats_t, size=horizon, mode="linear", align_corners=True)
    return aligned.squeeze(0).transpose(0, 1).to(dtype=stats.dtype)


def wrapped_angle_diff_deg(pred_deg: torch.Tensor, target_deg: torch.Tensor) -> torch.Tensor:
    diff = pred_deg.float() - target_deg.float()
    wrapped = torch.remainder(diff + 180.0, 360.0) - 180.0
    return wrapped.to(dtype=pred_deg.dtype)


def trajectory_mode_from_config(config: Any) -> str:
    if getattr(config, "use_absolute_trajectory", False):
        return "absolute"
    return "relative"


def load_flow_matching_norm_tensors(
    stats: dict | None,
    *,
    require_trajectory: bool,
) -> dict[str, torch.Tensor]:
    if not stats:
        raise ValueError("norm stats are empty")

    def _to_tensor(values):
        return torch.tensor(values, dtype=torch.float32)

    action_stats = stats.get("action", {})
    action_q01 = _to_tensor(action_stats.get("q01", []))
    action_q99 = _to_tensor(action_stats.get("q99", []))

    if action_q01.ndim != 1 or action_q01.numel() < 4:
        raise ValueError("action.q01 must be a 1-D statistic with at least 4 dims")
    if action_q99.ndim != 1 or action_q99.numel() < 4:
        raise ValueError("action.q99 must be a 1-D statistic with at least 4 dims")

    action_q01 = action_q01[:4]
    action_q99 = action_q99[:4]
    for name, value in (
        ("action.q01", action_q01),
        ("action.q99", action_q99),
    ):
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains NaN or Inf")
    if torch.any(action_q01 > action_q99):
        raise ValueError("action.q01 exceeds action.q99")

    tensors = {
        "action_min": action_q01,
        "action_max": action_q99,
    }
    if not require_trajectory:
        return tensors

    traj_stats = stats.get("traj", {})
    traj_q01 = _to_tensor(traj_stats.get("q01", []))
    traj_q99 = _to_tensor(traj_stats.get("q99", []))
    if traj_q01.ndim != 2 or traj_q01.shape[1] < 4:
        raise ValueError("traj.q01 must have shape [action_horizon, >=4]")
    if traj_q99.ndim != 2 or traj_q99.shape[1] < 4:
        raise ValueError("traj.q99 must have shape [action_horizon, >=4]")
    traj_q01 = traj_q01[:, :4]
    traj_q99 = traj_q99[:, :4]
    for name, value in (("traj.q01", traj_q01), ("traj.q99", traj_q99)):
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} contains NaN or Inf")
    if torch.any(traj_q01 > traj_q99):
        raise ValueError("traj.q01 exceeds traj.q99")

    tensors.update({"traj_min": traj_q01, "traj_max": traj_q99})
    return tensors


def _compute_relative_aux_shape_losses(
    *,
    config: Any,
    pred_traj_phys: torch.Tensor,
    gt_traj_phys: torch.Tensor,
    pred_traj_norm: torch.Tensor,
    gt_traj_norm: torch.Tensor,
    abs_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    sample_weight = abs_mask[..., :1].amax(dim=1)

    endpoint_w = float(getattr(config, "relative_aux_endpoint_loss_weight", 0.0))
    if endpoint_w > 0:
        endpoint_terms = F.mse_loss(pred_traj_norm[:, -1, :3], gt_traj_norm[:, -1, :3], reduction="none")
        endpoint_mask = sample_weight.expand_as(endpoint_terms)
        losses["loss_endpoint"] = (endpoint_terms * endpoint_mask).sum() / endpoint_mask.sum().clamp(min=1)

    heading_w = float(getattr(config, "relative_aux_heading_loss_weight", 0.0))
    if heading_w > 0:
        final_yaw_diff = wrapped_angle_diff_deg(pred_traj_phys[:, -1, 3], gt_traj_phys[:, -1, 3])
        heading_terms = (final_yaw_diff / 180.0).pow(2).unsqueeze(-1)
        losses["loss_heading"] = (heading_terms * sample_weight).sum() / sample_weight.sum().clamp(min=1)

    yaw_range_w = float(getattr(config, "relative_aux_yaw_range_loss_weight", 0.0))
    if yaw_range_w > 0:
        pred_yaw_range = pred_traj_phys[..., 3].amax(dim=1) - pred_traj_phys[..., 3].amin(dim=1)
        gt_yaw_range = gt_traj_phys[..., 3].amax(dim=1) - gt_traj_phys[..., 3].amin(dim=1)
        yaw_range_terms = ((pred_yaw_range - gt_yaw_range) / 180.0).pow(2).unsqueeze(-1)
        turn_gate = (gt_yaw_range.abs() >= 5.0).to(dtype=sample_weight.dtype).unsqueeze(-1)
        yaw_range_mask = sample_weight * turn_gate
        losses["loss_yaw_range"] = (yaw_range_terms * yaw_range_mask).sum() / yaw_range_mask.sum().clamp(min=1)

    return losses


def _reconstruct_clean_action_norm(
    *,
    noisy_trajectory: torch.Tensor,
    t: torch.Tensor,
    pred_velocity: torch.Tensor,
) -> torch.Tensor:
    # Unified Enactive parameterization: x_t = t * noise + (1 - t) * action,
    # v = noise - action, therefore action = x_t - t * v.
    return noisy_trajectory - t * pred_velocity


def compute_flow_matching_action_losses(
    *,
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    action_mask: torch.Tensor,
    config: Any,
    trajectory_mode: str,
    use_aux_abs_loss: bool,
    noisy_trajectory: torch.Tensor,
    clean_actions: torch.Tensor,
    t: torch.Tensor,
    action_min: torch.Tensor | None = None,
    action_max: torch.Tensor | None = None,
    traj_min: torch.Tensor | None = None,
    traj_max: torch.Tensor | None = None,
    abs_loss_scale: float | torch.Tensor = 1.0,
    abs_scale_step: int = 0,
    training: bool = False,
    supervision_step_mask: torch.Tensor | None = None,
    sample_t: torch.Tensor | None = None,
    supervision_sample_mask: torch.Tensor | None = None,
    return_loss_per_sample: bool = False,
) -> tuple[dict[str, torch.Tensor], float | torch.Tensor, int]:
    """Shared layerwise/conditioned flow-matching action loss.

    The caller owns model-specific forward computation. This function owns the
    loss policy so Pi, conditioned, and future models keep the same training objective.
    """
    pred_velocity_f = pred_velocity.float()
    target_velocity_f = target_velocity.float()
    valid_dim_mask = action_mask.to(device=pred_velocity.device, dtype=torch.float32)
    step_mask = (valid_dim_mask.detach().sum(dim=-1, keepdim=True) > 0).to(dtype=torch.float32)
    if supervision_step_mask is not None:
        supervision_step_mask = supervision_step_mask.to(
            device=pred_velocity.device,
            dtype=torch.float32,
        )
        if supervision_step_mask.ndim == 2:
            supervision_step_mask = supervision_step_mask.unsqueeze(-1)
        if supervision_step_mask.shape != step_mask.shape:
            raise ValueError(
                "supervision_step_mask must have shape "
                f"{tuple(step_mask.shape)} or {tuple(step_mask.shape[:2])}, got "
                f"{tuple(supervision_step_mask.shape)}"
            )
        step_mask = step_mask * supervision_step_mask
        valid_dim_mask = valid_dim_mask * supervision_step_mask
    if supervision_sample_mask is not None:
        supervision_sample_mask = supervision_sample_mask.to(
            device=pred_velocity.device,
            dtype=torch.float32,
        )
        if supervision_sample_mask.ndim != 1 or supervision_sample_mask.shape[0] != step_mask.shape[0]:
            raise ValueError(
                "supervision_sample_mask must have shape "
                f"({step_mask.shape[0]},), got {tuple(supervision_sample_mask.shape)}"
            )
        sample_mask = supervision_sample_mask[:, None, None]
        step_mask = step_mask * sample_mask
        valid_dim_mask = valid_dim_mask * sample_mask
    padding_mode = normalize_flow_matching_padding_mode(getattr(config, "flow_matching_padding_mode", None))
    loss_mask = (
        valid_dim_mask if padding_mode == FLOW_MATCHING_PADDING_MODE_VALID_ONLY else step_mask.expand_as(pred_velocity)
    )

    loss_rel_terms = F.mse_loss(pred_velocity_f, target_velocity_f, reduction="none") * loss_mask

    yaw_weight = float(getattr(config, "loss_yaw_weight", getattr(config, "relative_loss_yaw_weight", 1.0)))
    if yaw_weight != 1.0 and loss_rel_terms.shape[-1] >= 4:
        dim_w = loss_rel_terms.new_ones(loss_rel_terms.shape[-1])
        dim_w[3] = yaw_weight
        loss_rel_terms = loss_rel_terms * dim_w

    if bool(
        getattr(config, "loss_use_timestep_reweight", getattr(config, "relative_loss_use_timestep_reweight", False))
    ):
        horizon = loss_rel_terms.shape[1]
        step_idx = torch.arange(horizon, device=loss_rel_terms.device, dtype=loss_rel_terms.dtype)
        rel_step_weight = 0.5 + step_idx / (horizon - 1)
        rel_step_weight = rel_step_weight / rel_step_weight.mean()
        loss_rel_terms = loss_rel_terms * rel_step_weight.view(1, horizon, 1)

    if trajectory_mode != "absolute":
        small_action_boost = float(getattr(config, "relative_loss_small_action_boost", 0.0))
        if small_action_boost > 0:
            gt_vel_mag = target_velocity[..., :3].detach().norm(dim=-1, keepdim=True)
            small_action_indicator = torch.exp(-gt_vel_mag / 0.05)
            boost_weight = 1.0 + small_action_boost * small_action_indicator * valid_dim_mask
            loss_rel_terms = loss_rel_terms * boost_weight

    valid_dim_mask_f = valid_dim_mask.detach().float()
    loss_mask_f = loss_mask.detach().float()
    pad_dim_mask_f = (loss_mask_f - valid_dim_mask_f).clamp(min=0.0)
    loss_rel_terms_detached = loss_rel_terms.detach().float()
    sample_den_raw = loss_mask_f.sum(dim=(1, 2))
    sample_den = sample_den_raw.clamp(min=1.0)
    horizon_den = loss_mask_f.sum(dim=(0, 2)).clamp(min=1.0)
    dim_den = loss_mask_f.sum(dim=(0, 1)).clamp(min=1.0)
    fm_loss_per_sample = loss_rel_terms_detached.sum(dim=(1, 2)) / sample_den
    zero_per_sample = fm_loss_per_sample.new_zeros(fm_loss_per_sample.shape)

    valid_den = valid_dim_mask_f.sum().clamp(min=1.0)
    pad_den = pad_dim_mask_f.sum().clamp(min=1.0)
    loss_rel_valid = (loss_rel_terms_detached * valid_dim_mask_f).sum() / valid_den
    loss_rel_pad = (loss_rel_terms_detached * pad_dim_mask_f).sum() / pad_den

    reduction = normalize_flow_matching_loss_reduction(getattr(config, "flow_matching_loss_reduction", None))
    if reduction == "dense_mean":
        mask_error = "dense_mean requires a nonempty, fully supervised effective loss mask"
        if loss_mask.numel() == 0:
            raise ValueError(mask_error)
        fully_supervised = torch.all(loss_mask == 1)
        if loss_mask.is_cuda and torch.cuda.is_current_stream_capturing():
            torch._assert_async(fully_supervised, mask_error)
        elif not bool(fully_supervised):
            raise ValueError(mask_error)
        loss_rel = loss_rel_terms.mean()
    elif padding_mode == FLOW_MATCHING_PADDING_MODE_VALID_ONLY:
        active_samples = (sample_den_raw > 0).to(dtype=loss_rel_terms.dtype)
        loss_rel = ((loss_rel_terms.sum(dim=(1, 2)) / sample_den) * active_samples).sum() / active_samples.sum().clamp(
            min=1
        )
    else:
        loss_rel = loss_rel_terms.sum() / loss_mask.sum().clamp(min=1)
    loss = loss_rel
    zero_scalar = loss_rel.detach().new_zeros(())
    use_adaptive_scale = use_aux_abs_loss and trajectory_mode != "absolute"
    if use_adaptive_scale and isinstance(abs_loss_scale, torch.Tensor):
        raise TypeError("aux abs loss requires a Python scale")
    reported_abs_scale = (
        abs_loss_scale.detach().to(device=loss_rel.device, dtype=loss_rel.dtype, copy=True)
        if isinstance(abs_loss_scale, torch.Tensor)
        else loss_rel.new_full((), abs_loss_scale)
    )
    data: dict[str, torch.Tensor] = {
        "loss": loss,
        "loss_rel": loss_rel.detach(),
        "loss_rel_valid": loss_rel_valid.detach(),
        "loss_rel_pad": loss_rel_pad.detach(),
        "loss_abs": zero_scalar,
        "loss_abs_scaled": zero_scalar,
        "abs_loss_scale": reported_abs_scale,
        "abs_loss_effective_scale": zero_scalar,
        "abs_loss_warmup_mult": zero_scalar,
        "abs_loss_valid_ratio": zero_scalar,
        "abs_loss_t_ge_min_ratio": zero_scalar,
        "fm_loss_per_sample": fm_loss_per_sample,
        "fm_loss_abs_per_sample": zero_per_sample,
        "fm_loss_abs_scaled_per_sample": zero_per_sample,
        "fm_loss_per_horizon": loss_rel_terms_detached.sum(dim=(0, 2)) / horizon_den,
        "fm_loss_per_dim": loss_rel_terms_detached.sum(dim=(0, 1)) / dim_den,
        "fm_t": (sample_t if sample_t is not None else t).detach().float().reshape(t.shape[0], -1)[:, 0],
        "fm_target_velocity_norm_per_sample": (
            (target_velocity.detach().float() * loss_mask_f).pow(2).sum(dim=(1, 2)).sqrt()
        ),
        "fm_pred_velocity_norm_per_sample": (
            (pred_velocity.detach().float() * loss_mask_f).pow(2).sum(dim=(1, 2)).sqrt()
        ),
    }

    vel_smooth_w = float(
        getattr(config, "velocity_smooth_weight", getattr(config, "relative_velocity_smooth_weight", 0.0))
    )
    if vel_smooth_w > 0:
        pred_accel = pred_velocity[:, 1:, :] - pred_velocity[:, :-1, :]
        gt_accel = target_velocity[:, 1:, :] - target_velocity[:, :-1, :]
        accel_mask = valid_dim_mask[:, 1:, :] * valid_dim_mask[:, :-1, :]
        loss_vel_smooth = (
            F.mse_loss(pred_accel, gt_accel, reduction="none") * accel_mask
        ).sum() / accel_mask.sum().clamp(min=1)
        loss = loss + vel_smooth_w * loss_vel_smooth
        data["loss_vel_smooth"] = loss_vel_smooth

    if use_adaptive_scale:
        if action_min is None or action_max is None or traj_min is None or traj_max is None:
            raise ValueError("aux abs loss requires action_min/action_max/traj_min/traj_max")

        pred_action_norm = _reconstruct_clean_action_norm(
            noisy_trajectory=noisy_trajectory,
            t=t,
            pred_velocity=pred_velocity,
        )
        gt_action_norm = clean_actions

        action_min = action_min.to(device=pred_action_norm.device)
        action_max = action_max.to(device=pred_action_norm.device)
        pred_action_phys = denorm_minmax(pred_action_norm[..., :4], action_min, action_max)
        gt_action_phys = denorm_minmax(gt_action_norm[..., :4], action_min, action_max)

        pred_traj_phys = torch_relative_deltas_to_absolute(pred_action_phys)
        gt_traj_phys = torch_relative_deltas_to_absolute(gt_action_phys)

        traj_min = align_horizon_stats(
            traj_min.to(device=pred_traj_phys.device, dtype=pred_traj_phys.dtype),
            pred_traj_phys.shape[1],
        )
        traj_max = align_horizon_stats(
            traj_max.to(device=pred_traj_phys.device, dtype=pred_traj_phys.dtype),
            pred_traj_phys.shape[1],
        )

        pred_traj_norm = norm_minmax(pred_traj_phys, traj_min, traj_max)
        gt_traj_norm = norm_minmax(gt_traj_phys, traj_min, traj_max)

        loss_abs_xyz = F.mse_loss(pred_traj_norm[..., :3], gt_traj_norm[..., :3], reduction="none")
        if bool(getattr(config, "relative_aux_abs_loss_use_circular_yaw", False)):
            yaw_diff_deg = wrapped_angle_diff_deg(pred_traj_phys[..., 3], gt_traj_phys[..., 3])
            loss_abs_yaw = (yaw_diff_deg / 180.0).pow(2).unsqueeze(-1)
        else:
            loss_abs_yaw = F.mse_loss(pred_traj_norm[..., 3:4], gt_traj_norm[..., 3:4], reduction="none")

        loss_abs_terms = torch.cat([loss_abs_xyz, loss_abs_yaw], dim=-1)
        if yaw_weight != 1.0:
            abs_dim_w = loss_abs_terms.new_ones(loss_abs_terms.shape[-1])
            abs_dim_w[3] = yaw_weight
            loss_abs_terms = loss_abs_terms * abs_dim_w

        if bool(getattr(config, "relative_aux_abs_loss_use_timestep_reweight", False)):
            horizon = loss_abs_terms.shape[1]
            step_index = torch.arange(horizon, device=loss_abs_terms.device, dtype=loss_abs_terms.dtype)
            remaining = torch.clamp(horizon - step_index, min=1.0)
            step_weight = 1.0 / remaining
            step_weight = step_weight / step_weight.mean()
            loss_abs_terms = loss_abs_terms * step_weight.view(1, horizon, 1)

        abs_mask = valid_dim_mask[..., :4].to(dtype=action_mask.dtype)
        if bool(getattr(config, "relative_aux_abs_loss_apply_above_t_min", False)):
            t_min = float(getattr(config, "relative_aux_abs_loss_t_min", 0.6))
            gate_t = sample_t if sample_t is not None else t
            sample_gate = (gate_t.reshape(gate_t.shape[0], -1)[:, 0] >= t_min).to(dtype=abs_mask.dtype).view(-1, 1, 1)
            abs_mask = abs_mask * sample_gate
            data["abs_loss_t_ge_min_ratio"] = sample_gate.detach().float().mean()
        else:
            data["abs_loss_t_ge_min_ratio"] = loss_rel.detach().new_tensor(1.0)

        loss_abs = (loss_abs_terms * abs_mask).sum() / abs_mask.sum().clamp(min=1)
        data["abs_loss_valid_ratio"] = (abs_mask.detach().float() > 0).float().mean()
        shape_losses = _compute_relative_aux_shape_losses(
            config=config,
            pred_traj_phys=pred_traj_phys,
            gt_traj_phys=gt_traj_phys,
            pred_traj_norm=pred_traj_norm,
            gt_traj_norm=gt_traj_norm,
            abs_mask=abs_mask,
        )

        if training:
            update_interval = int(getattr(config, "abs_loss_update_interval", 10))
            if update_interval > 0:
                should_update_scale = (abs_scale_step % update_interval) == 0
                rel_value = float(loss_rel.detach()) if should_update_scale else 0.0
                abs_value = float(loss_abs.detach()) if should_update_scale else 0.0
                valid_scale = should_update_scale and abs_value > 1e-8
                new_scale = rel_value / abs_value if valid_scale else 0.0
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    # All ranks must enter the same collective on every training
                    # forward. The update gate is encoded in the payload so a
                    # per-rank abs_scale_step drift cannot desynchronize NCCL.
                    gate = 1.0 if should_update_scale else 0.0
                    valid_gate = 1.0 if (should_update_scale and valid_scale) else 0.0
                    scale_tensor = torch.tensor(
                        [gate, new_scale * valid_gate, valid_gate],
                        device=loss_rel.device,
                        dtype=torch.float32,
                    )
                    torch.distributed.all_reduce(scale_tensor, op=torch.distributed.ReduceOp.SUM)
                    gate_count = float(scale_tensor[0].item())
                    valid_count = float(scale_tensor[2].item())
                    if valid_count > 0.0:
                        new_scale = float((scale_tensor[1] / scale_tensor[2].clamp(min=1.0)).item())
                        valid_scale = True
                    else:
                        valid_scale = False
                    should_update_scale = gate_count > 0.0
                if should_update_scale and valid_scale:
                    beta = float(getattr(config, "abs_loss_scale_beta", 0.3))
                    max_abs_scale = float(getattr(config, "abs_loss_scale_max", 10.0))
                    abs_loss_scale = beta * abs_loss_scale + (1.0 - beta) * new_scale
                    abs_loss_scale = min(abs_loss_scale, max_abs_scale)
            abs_scale_step += 1

        max_abs_scale = max(0.0, float(getattr(config, "abs_loss_scale_max", 10.0)))
        abs_loss_scale = min(max(float(abs_loss_scale), 0.0), max_abs_scale)
        warmup_steps = int(getattr(config, "abs_loss_scale_warmup_steps", 0))
        if training and warmup_steps > 0:
            warmup_mult = min(1.0, max(0.0, float(abs_scale_step) / float(warmup_steps)))
        else:
            warmup_mult = 1.0
        effective_abs_loss_scale = float(abs_loss_scale) * warmup_mult

        loss_abs_scaled = loss_abs * loss_abs.new_tensor(effective_abs_loss_scale)
        loss = loss + loss_abs_scaled
        abs_mask_f = abs_mask.detach().float()
        loss_abs_terms_detached = loss_abs_terms.detach().float()
        abs_sample_den = abs_mask_f.sum(dim=(1, 2)).clamp(min=1.0)
        loss_abs_per_sample = (loss_abs_terms_detached * abs_mask_f).sum(dim=(1, 2)) / abs_sample_den
        data["loss_abs"] = loss_abs
        data["loss_abs_scaled"] = loss_abs_scaled
        data["abs_loss_scale"] = loss_abs.detach().new_tensor(float(abs_loss_scale))
        data["abs_loss_effective_scale"] = loss_abs.detach().new_tensor(float(effective_abs_loss_scale))
        data["abs_loss_warmup_mult"] = loss_abs.detach().new_tensor(float(warmup_mult))
        data["fm_loss_abs_per_sample"] = loss_abs_per_sample
        data["fm_loss_abs_scaled_per_sample"] = loss_abs_per_sample * float(effective_abs_loss_scale)

        for key, value in shape_losses.items():
            loss_name = key.removeprefix("loss_")
            weight = float(getattr(config, f"relative_aux_{loss_name}_loss_weight", 0.0))
            loss = loss + value.new_tensor(weight) * value
            data[key] = value

    data["loss_generator_total"] = loss.detach()
    data["loss"] = loss
    if return_loss_per_sample:
        # Sequence training averages each decision over its valid action elements
        # before summing decisions. Reuse the loss policy for all auxiliary terms,
        # but never update adaptive scales or run collectives once per row.
        effective_scale = float(data["abs_loss_effective_scale"]) if use_adaptive_scale else 0.0
        row_config = copy(config)
        row_config.flow_matching_padding_mode = FLOW_MATCHING_PADDING_MODE_VALID_ONLY
        rows = []
        for index in range(pred_velocity.shape[0]):

            def row(value, index=index):
                return None if value is None else value[index : index + 1]

            row_data, _, _ = compute_flow_matching_action_losses(
                pred_velocity=row(pred_velocity),
                target_velocity=row(target_velocity),
                action_mask=row(action_mask),
                config=row_config,
                trajectory_mode=trajectory_mode,
                use_aux_abs_loss=use_aux_abs_loss,
                noisy_trajectory=row(noisy_trajectory),
                clean_actions=row(clean_actions),
                t=row(t),
                action_min=action_min,
                action_max=action_max,
                traj_min=traj_min,
                traj_max=traj_max,
                abs_loss_scale=effective_scale,
                abs_scale_step=abs_scale_step,
                training=False,
                supervision_step_mask=row(supervision_step_mask),
                supervision_sample_mask=row(supervision_sample_mask),
                sample_t=row(sample_t),
            )
            rows.append(row_data["loss"])
        data["loss_action_per_sample"] = torch.stack(rows)
    return data, abs_loss_scale, abs_scale_step
