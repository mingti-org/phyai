"""DeepSpeed execution precision that its native checkpoint state can resume."""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch


def configure_deepspeed_engine_precision(
    engine: Any, *, restored: bool = False, accelerator: Any = None,
) -> None:
    """Use ZeRO's serialized scaler for FP16 AMP and update it once per step.

    DeepSpeed 0.18's torch GradScaler is neither serialized by ZeRO nor used
    by its global overflow/norm logic. Its per-group update also changes scale
    within a logical step. Reuse the native scaler, clipping, global overflow
    reduction and shard serialization; only adapt their lifecycle here.
    """

    autocast_fp16 = engine.torch_autocast_enabled() and engine.torch_autocast_dtype() is torch.float16
    if not autocast_fp16 and not engine.fp16_enabled():
        return
    optimizer = engine.optimizer
    if getattr(optimizer, "_enactive_precision_configured", False):
        return
    zero_stage = engine.zero_optimization_stage()
    if zero_stage == 0:
        if autocast_fp16:
            scaler = engine.torch_autocast_z0_gradscaler
            unscale = scaler._unscale_grads_

            @wraps(unscale)
            def unscale_with_global_overflow(*args, **kwargs):
                from deepspeed import comm

                found = unscale(*args, **kwargs)
                flag = torch.zeros((), device=engine.device)
                for value in found.values():
                    flag.copy_(torch.maximum(flag, value.to(engine.device)))
                comm.all_reduce(flag, op=comm.ReduceOp.MAX, group=engine.data_parallel_group)
                for value in found.values():
                    value.copy_(flag.to(value.device))
                optimizer.overflow = bool(flag.item())
                return found

            optimizer.overflow = False
            scaler._unscale_grads_ = unscale_with_global_overflow
            if accelerator is not None:
                # Trainer's existing scaler.pt lifecycle now owns this same
                # object; DeepSpeed still owns backward/unscale/step.
                accelerator.scaler = scaler
                for wrapper in accelerator._optimizers:
                    if getattr(wrapper, "optimizer", None) is optimizer:
                        wrapper.__has_overflow__ = True
        optimizer._enactive_precision_configured = True
        return
    if zero_stage not in (1, 2, 3):
        raise ValueError(f"Unsupported DeepSpeed optimizer stage: {zero_stage}")

    from deepspeed.runtime.fp16.loss_scaler import CreateLossScaler, DynamicLossScaler

    if autocast_fp16:
        if restored:
            if engine.dynamic_loss_scale() and not isinstance(optimizer.loss_scaler, DynamicLossScaler):
                raise ValueError("FP16 autocast checkpoint is missing resumable dynamic loss-scaler state")
        else:
            optimizer.loss_scaler = CreateLossScaler(
                dtype=torch.float16,
                static_loss_scale=engine.loss_scale(),
                dynamic_scaling=engine.dynamic_loss_scale(),
                dynamic_loss_args=engine.dynamic_loss_scale_args(),
            )
        optimizer.dynamic_loss_scale = optimizer.loss_scaler.dynamic
        optimizer.torch_autocast_gradscaler = None
        if zero_stage in (1, 2):
            optimizer.check_grad_overflow = True

    update_scale = optimizer._update_scale
    step = optimizer.step

    def update_on_overflow(has_overflow=False):
        # Overflow skips the update and may lower the scale immediately. A
        # finite step must unscale every group using the scale from backward.
        if has_overflow:
            update_scale(True)

    @wraps(step)
    def step_with_committed_scale(*args, **kwargs):
        # ZeRO-3 gates this check on parameter dtype, while AMP keeps FP32
        # parameters. Its check already reduces the flag across DP/MP ranks.
        if autocast_fp16 and zero_stage == 3:
            optimizer.check_overflow()
        result = step(*args, **kwargs)
        if not optimizer.overflow:
            update_scale(False)
        return result

    optimizer._update_scale = update_on_overflow
    optimizer.step = step_with_committed_scale
    optimizer._enactive_precision_configured = True
