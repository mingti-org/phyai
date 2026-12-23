"""Cosmos3 action/policy runner"""

from __future__ import annotations

import torch

from phyai.device import resolve_device
from phyai.models.cosmos3.modeling_cosmos3 import Cosmos3Transformer
from phyai.models.cosmos3.model_runner_cosmos3 import Cosmos3T2VRunner
from phyai.models.cosmos3.model_runner_graph_cosmos3 import Cosmos3CudaGraphRunner


class Cosmos3ActionRunner(Cosmos3T2VRunner):
    """Action runner with optional capture of each complete Generator step."""

    def __init__(
        self,
        transformer: Cosmos3Transformer,
        *,
        device: torch.device | str | None = None,
        use_cuda_graph: bool = True,
        use_fused_rope: bool = True,
        torch_compile: bool = False,
        compile_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            transformer,
            device=device,
            use_cuda_graph=use_cuda_graph,
            use_fused_rope=use_fused_rope,
            torch_compile=torch_compile,
            compile_kwargs=compile_kwargs,
        )
        self.staged_backbone = False
        self._vlm_stage = None
        self._gen_stage = None

    def enable_staged_backbone(self) -> None:
        """Keep frozen UND weights on CPU between conditioning passes."""
        from phyai.models.cosmos3.model_runner_staged_cosmos3 import (
            Cosmos3DiTRunner,
            Cosmos3VLMRunner,
        )

        self.device = resolve_device(self.device)
        self._vlm_stage = Cosmos3VLMRunner(self.transformer, device=self.device)
        self._gen_stage = Cosmos3DiTRunner(self.transformer, device=self.device)
        self.staged_backbone = True

    def condition(self, branch, text_ids, text_mask, video_shape, fps=None, **kwargs):
        """Prepare UND conditioning with only one tower resident on the device."""
        if not self.staged_backbone:
            return super().condition(
                branch, text_ids, text_mask, video_shape, fps, **kwargs
            )
        spec = (
            video_shape,
            fps,
            kwargs.get("action_len", 0),
            kwargs.get("sound_len", 0),
            kwargs.get("sound_fps"),
            Cosmos3CudaGraphRunner.tensor_signature(
                {"text_ids": text_ids, "text_mask": text_mask}
            ),
        )
        condition = self._conditions.get(branch)
        if (
            condition is not None
            and self._condition_specs.get(branch) == spec
            and self.transformer.proj_in.weight.device == self.device
        ):
            return condition
        self._gen_stage.offload()
        self._vlm_stage.stage(self.device)
        try:
            with torch.no_grad():
                condition = super().condition(
                    branch, text_ids, text_mask, video_shape, fps, **kwargs
                )
        finally:
            self._vlm_stage.offload()
        self._gen_stage.stage(self.device)
        return condition

    def offload_rollout(self) -> None:
        """Release both backbone stages and all cached device tensors."""
        if not self.staged_backbone:
            raise RuntimeError("Rollout offload requires a staged Cosmos3 backbone")
        self.invalidate_cache()
        self._gen_stage.offload()
        self._vlm_stage.offload()


__all__ = ["Cosmos3ActionRunner"]
