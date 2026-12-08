"""Persistent training state shared by action-flow and conditioned losses."""

from __future__ import annotations

import torch
from torch import nn

from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.models.common.flow_matching_loss import load_flow_matching_norm_tensors


FLOW_STAT_BUFFER_NAMES = (
    "action_min",
    "action_max",
    "traj_min",
    "traj_max",
)
FLOW_TRAINING_BUFFER_NAMES = (
    *FLOW_STAT_BUFFER_NAMES,
    "_abs_loss_scale_buf",
    "_abs_scale_step_buf",
)


def initialize_flow_matching_state(module: nn.Module) -> None:
    horizon = int(getattr(module.config, "action_horizon", 0))
    if horizon <= 0:
        raise ValueError(f"flow-matching action_horizon must be positive, got {horizon}")
    module.use_abs_loss = False
    module.register_buffer(
        "action_min",
        torch.zeros(4, dtype=torch.float32),
        persistent=True,
    )
    module.register_buffer(
        "action_max",
        torch.zeros(4, dtype=torch.float32),
        persistent=True,
    )
    module.register_buffer(
        "traj_min",
        torch.zeros(horizon, 4, dtype=torch.float32),
        persistent=True,
    )
    module.register_buffer(
        "traj_max",
        torch.zeros(horizon, 4, dtype=torch.float32),
        persistent=True,
    )
    module.register_buffer(
        "_abs_loss_scale_buf",
        torch.tensor(1.0, dtype=torch.float32),
        persistent=True,
    )
    module.register_buffer(
        "_abs_scale_step_buf",
        torch.tensor(0, dtype=torch.long),
        persistent=True,
    )


def get_abs_loss_state(module: nn.Module) -> tuple[float, int]:
    scale = module._abs_loss_scale_buf
    step = module._abs_scale_step_buf
    return float(scale.detach().float().item()), int(step.detach().long().item())


def set_abs_loss_state(module: nn.Module, scale: float, step: int) -> None:
    with torch.no_grad():
        module._abs_loss_scale_buf.fill_(float(scale))
        module._abs_scale_step_buf.fill_(int(step))


def flow_matching_action_bounds(module: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    if getattr(module, "navigation_normalization", None) is not None:
        raise ValueError("Task normalization requires explicit history_action_bounds")
    return module.action_min, module.action_max


def configure_flow_matching_norm_stats(
    module: nn.Module,
    stats: dict | None,
    *,
    component: str,
) -> None:
    use_aux_abs_loss = bool(getattr(module.config, "enable_relative_aux_abs_loss", False))
    if isinstance(stats, dict) and stats.get("schema") == "navigation_normalization_v1":
        from enactive.core.common.navigation_normalization import NavigationNormalization

        if use_aux_abs_loss:
            raise ValueError("Task normalization does not support relative auxiliary absolute loss")
        module.navigation_normalization = NavigationNormalization.from_dict(stats)
        module.use_abs_loss = False
        return
    module.navigation_normalization = None
    tensors = load_flow_matching_norm_tensors(
        stats,
        require_trajectory=use_aux_abs_loss,
    )
    names = FLOW_STAT_BUFFER_NAMES if use_aux_abs_loss else ("action_min", "action_max")
    for name in names:
        value = tensors[name]
        existing = module._buffers[name]
        if tuple(existing.shape) != tuple(value.shape):
            raise ValueError(
                f"flow-matching statistic shape mismatch for {name}: "
                f"model={tuple(existing.shape)}, stats={tuple(value.shape)}"
            )
        module._buffers[name] = value.to(device=existing.device, dtype=existing.dtype)

    if not use_aux_abs_loss:
        module.use_abs_loss = False
        return

    # Model-weight initialization is not Trainer resume. Start every fresh run
    # with a fresh adaptive scale; a later Trainer checkpoint load restores the
    # saved scale/step for watchdog resume.
    set_abs_loss_state(module, 1.0, 0)
    module.use_abs_loss = True
    rank0_print(
        f"[{component}] Relative-mode auxiliary absolute-trajectory loss "
        "enabled with run-local trajectory q01/q99"
    )


__all__ = [
    "FLOW_STAT_BUFFER_NAMES",
    "FLOW_TRAINING_BUFFER_NAMES",
    "configure_flow_matching_norm_stats",
    "flow_matching_action_bounds",
    "get_abs_loss_state",
    "initialize_flow_matching_state",
    "set_abs_loss_state",
]
