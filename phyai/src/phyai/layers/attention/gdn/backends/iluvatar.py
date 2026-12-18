"""Iluvatar Gated Delta Net backend (Triton prefill + native CUDA decode)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from phyai.layers.attention.enums import AttnMode
from phyai.layers.attention.gdn.base import (
    GatedDeltaNetBackend,
    GatedDeltaNetCtx,
    GatedDeltaNetLayerProto,
    GatedDeltaNetMetadata,
    GatedDeltaNetPlanHandle,
)


def _load_chunk_op():
    from phyai_kernel.iluvatar.gdn import chunk_gated_delta_rule

    return chunk_gated_delta_rule


def _load_recurrent_op():
    from phyai_kernel.iluvatar.gdn import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule


def _check_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> None:
    if q.device.type != "cuda":
        raise RuntimeError("Iluvatar GDN requires CUDA tensors.")
    activation_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    for name, tensor in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b)):
        if tensor.dtype not in activation_dtypes:
            raise ValueError(
                f"Iluvatar GDN {name} must be float16, bfloat16, or float32, "
                f"got {tensor.dtype}."
            )
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("Iluvatar GDN q, k, and v must have the same dtype.")
    if a_log.dtype != torch.float32:
        raise ValueError(f"Iluvatar GDN a_log must be float32, got {a_log.dtype}.")
    if dt_bias.dtype not in activation_dtypes:
        raise ValueError(
            "Iluvatar GDN dt_bias must be float16, bfloat16, or float32, "
            f"got {dt_bias.dtype}."
        )


def _check_state(name: str, state: torch.Tensor | None, device: torch.device) -> None:
    if state is None:
        return
    if state.dtype != torch.float32:
        raise ValueError(f"Iluvatar GDN {name} must be float32, got {state.dtype}.")
    if state.device != device:
        raise ValueError(
            f"Iluvatar GDN {name} must be on {device}, got {state.device}."
        )


@dataclass(frozen=True)
class IluvatarGatedDeltaNetPlan(GatedDeltaNetPlanHandle):
    """Iluvatar GDN needs no separate planning object."""


class IluvatarGatedDeltaNetBackend(GatedDeltaNetBackend):
    """Route GDN prefill (Triton) and decode (native CUDA) through Iluvatar kernels."""

    name = "iluvatar"

    def __init__(self, runner=None) -> None:
        del runner

    def supports_capture(self) -> bool:
        return True

    def init_forward_metadata(
        self, meta: GatedDeltaNetMetadata
    ) -> GatedDeltaNetPlanHandle:
        return IluvatarGatedDeltaNetPlan()

    def forward(
        self,
        layer: GatedDeltaNetLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ctx: GatedDeltaNetCtx,
    ) -> torch.Tensor:
        if ctx.mode == AttnMode.IDLE:
            shape = (*q.shape[:-2], layer.num_state_heads, layer.head_dim)
            return q.new_zeros(shape)
        _check_inputs(q, k, v, a, b, a_log, dt_bias)
        _check_state("state", ctx.state, q.device)
        _check_state("output_state", ctx.output_state, q.device)
        if ctx.mode == AttnMode.PREFILL:
            return self._forward_prefill(layer, q, k, v, a, b, a_log, dt_bias, ctx)
        if ctx.mode == AttnMode.DECODE:
            return self._forward_decode(layer, q, k, v, a, b, a_log, dt_bias, ctx)
        raise NotImplementedError(
            f"Iluvatar GDN does not support mode={ctx.mode.name}."
        )

    def _forward_prefill(
        self,
        layer: GatedDeltaNetLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ctx: GatedDeltaNetCtx,
    ) -> torch.Tensor:
        if ctx.state_indices is not None or ctx.output_state_indices is not None:
            raise ValueError(
                "Iluvatar GDN prefill does not accept state-pool indices; "
                "pass per-batch state/output_state tensors."
            )
        cu_seqlens = None
        if ctx.layout.is_ragged():
            if ctx.cu_seqlens is None:
                raise ValueError("Iluvatar GDN ragged prefill requires ctx.cu_seqlens.")
            cu_seqlens = ctx.cu_seqlens
        out, _ = _load_chunk_op()(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=layer.scale,
            initial_state=ctx.state,
            output_state=ctx.output_state,
            output=ctx.output,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm=layer.use_qk_l2norm,
        )
        return out

    def _forward_decode(
        self,
        layer: GatedDeltaNetLayerProto,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ctx: GatedDeltaNetCtx,
    ) -> torch.Tensor:
        if ctx.state is None:
            raise ValueError("Iluvatar GDN decode requires ctx.state.")
        if ctx.output_state is not None:
            raise ValueError(
                "Iluvatar GDN decode updates ctx.state in place; "
                "ctx.output_state must be None."
            )
        out, _ = _load_recurrent_op()(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=layer.scale,
            initial_state=ctx.state,
            output_state=ctx.state,
            output=ctx.output,
            state_indices=ctx.state_indices,
            output_state_indices=ctx.output_state_indices,
            use_qk_l2norm=layer.use_qk_l2norm,
        )
        return out


__all__ = ["IluvatarGatedDeltaNetBackend", "IluvatarGatedDeltaNetPlan"]
