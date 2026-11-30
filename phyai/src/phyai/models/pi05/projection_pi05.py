"""Optional SigLIP and PaliGemma MLP projections for Jetson Thor."""

from __future__ import annotations

import torch

from phyai.kernel.bootstrap import get_kernel_selector
from phyai.kernel.call import select, token_shape
from phyai.kernel.ops.dense_mlp import THOR_PROJECTION
from phyai.kernel.sm110 import policy_requests_sm110, supports_sm110_stream
from phyai.layers.mlp.dense_mlp import DenseMLP


def projection_mlp_type() -> type[DenseMLP]:
    if policy_requests_sm110(THOR_PROJECTION) and supports_sm110_stream(
        get_kernel_selector().device.index
    ):
        return ThorProjectionMLP
    return DenseMLP


class ThorProjectionMLP(DenseMLP):
    """Select the fused first projection or run the existing DenseMLP composition."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = self.gate_up_proj if self.gated else self.fc1
        weight = projection.weight
        bias = projection.bias
        compatible = (
            supports_sm110_stream(x.device)
            and projection.tp_size == 1
            and not projection.sequence_parallel
            and not projection.gather_output
            and not projection.skip_bias_add
            and not self.cast_before_multiply
            and projection.spec.physical_signature.format == "bf16"
            and weight.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and weight.device == x.device
            and (
                bias is None
                or (
                    bias.is_contiguous()
                    and bias.device == x.device
                    and bias.data_ptr() % 16 == 0
                )
            )
            and not (
                torch.is_grad_enabled()
                and (
                    x.requires_grad
                    or weight.requires_grad
                    or (bias is not None and bias.requires_grad)
                )
            )
        )
        handle = select(
            "dense_mlp",
            role="mlp",
            device=x.device,
            prefer=("torch.dense_mlp",),
            dtype={
                "input": x.dtype,
                "weight": weight.dtype,
                "bias": bias.dtype if bias is not None else None,
            },
            shape=token_shape(
                x, hidden=self.hidden_size, intermediate=self.intermediate_size
            ),
            attrs={
                "gated": self.gated,
                "activation": self.activation,
                "bias": bias is not None,
                "compatible": compatible,
            },
        )
        return handle.execute(self, x)

    def post_load(self) -> None:
        from phyai_kernel.cuda.sm110.fusion import refresh_packed_mlp_weights

        refresh_packed_mlp_weights(self)
