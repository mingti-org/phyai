"""ModelRunner with condition caching and rollout CUDA graphs for Wan2.2 WM."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

import torch

from phyai.device import supports_graph
from phyai.parallel.state import graph_capture
from phyai.layers.attention import AttnCtx, AttnLayout
from phyai.runtime.model_runner import ModelRunner
from phyai.runtime.cuda_graph_manager import CudaGraph
from phyai.models.wan22_wm.modeling_wan22_wm import Wan22WMDiT, Wan22WMCondition

StepForward = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
RolloutFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, StepForward],
    torch.Tensor,
]


@dataclass
class Wan22WMForwardBatch:
    """Single denoising step payload."""

    latents: torch.Tensor
    timestep: torch.Tensor
    action: torch.Tensor | None = None


class Wan22WMRunner(ModelRunner):
    """Owns :class:`Wan22WMDiT`, per-rollout condition state, and CUDA graphs."""

    def __init__(
        self,
        model: Wan22WMDiT,
        *,
        torch_compile: bool = False,
        use_cuda_graph: bool = False,
        max_cached_graphs: int = 4,
    ) -> None:
        if max_cached_graphs < 1:
            raise ValueError("max_cached_graphs must be positive")
        self.model = model
        self.config = model.config
        self._target_device = model.patch_embedding.weight.device
        self.torch_compile = torch_compile
        self.use_cuda_graph = use_cuda_graph
        self.max_cached_graphs = max_cached_graphs
        self.condition: Wan22WMCondition | None = None
        self.graphs: dict[tuple[object, ...], CudaGraph] = {}
        self.graph_contexts: dict[
            tuple[object, ...], tuple[tuple[AttnCtx, AttnCtx], ...]
        ] = {}
        self.graph_capture_count = 0
        self.graph_replay_count = 0
        self._forward_fn = model.forward
        self.ready = False

    @property
    def device(self) -> torch.device:
        return self.model.patch_embedding.weight.device

    @property
    def params_dtype(self) -> torch.dtype:
        return self.model.patch_embedding.weight.dtype

    def setup(self) -> None:
        if self.ready:
            return
        if self.torch_compile:
            options = {"emulate_precision_casts": True, "triton.cudagraphs": False}
            self._forward_fn = torch.compile(
                self.model.forward, dynamic=False, options=options
            )
        self.ready = True

    def reset(self) -> None:
        self.condition = None

    def clear_cuda_graphs(self) -> None:
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.graph_contexts.clear()

    def latent_grid(self, latents: torch.Tensor) -> tuple[int, int, int]:
        if latents.ndim != 5 or latents.shape[1] != self.config.in_dim:
            raise ValueError(
                f"latents must have shape [B, {self.config.in_dim}, T, H, W]"
            )
        if any(
            size % patch
            for size, patch in zip(latents.shape[2:], self.config.patch_size)
        ):
            raise ValueError("latent dimensions must be divisible by patch_size")
        return tuple(
            size // patch
            for size, patch in zip(latents.shape[2:], self.config.patch_size)
        )

    @torch.no_grad()
    def prepare_condition(
        self, action: torch.Tensor, grid: tuple[int, int, int]
    ) -> Wan22WMCondition:
        if not self.ready:
            raise RuntimeError("Call Wan22WMRunner.setup() before inference.")
        action = action.to(device=self.device, dtype=self.params_dtype)
        self.condition = self.model.prepare_condition(action, grid)
        return self.condition

    def _capture_attention_contexts(
        self,
        batch_size: int,
        video_tokens: int,
        action_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[tuple[AttnCtx, AttnCtx], ...]:
        block = self.model.blocks[0]
        heads = block.self_attn.num_local_heads
        head_dim = block.self_attn.head_dim
        query = torch.empty(
            (batch_size, video_tokens, heads, head_dim), device=device, dtype=dtype
        )
        cross_kv = torch.empty(
            (batch_size, action_tokens, heads, head_dim), device=device, dtype=dtype
        )
        self_ctx = block.self_attn.attn._build_default_ctx(
            query, query, query, AttnLayout.PADDED_4D, None, None, mode="capture"
        )
        cross_ctx = block.cross_attn.attn._build_default_ctx(
            query, cross_kv, cross_kv, AttnLayout.PADDED_4D, None, None, mode="capture"
        )
        return ((self_ctx, cross_ctx),) * len(self.model.blocks)

    @staticmethod
    def _tensor_metadata(inputs: dict[str, torch.Tensor]) -> tuple[object, ...]:
        return tuple(
            (name, tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
            for name, value in inputs.items()
        )

    @torch.no_grad()
    def execute_rollout(
        self,
        rollout: RolloutFn,
        initial_latents: torch.Tensor,
        condition_latents: torch.Tensor,
        action: torch.Tensor,
        timesteps: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        if not self.ready:
            raise RuntimeError("Call Wan22WMRunner.setup() before inference.")
        grid = self.latent_grid(initial_latents)
        use_graph = self.use_cuda_graph and supports_graph(initial_latents.device)
        if not use_graph:
            condition = self.prepare_condition(action, grid)

            def step_fn(sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
                return self._forward_fn(sample, timestep, condition=condition)

            return rollout(
                initial_latents, condition_latents, timesteps, deltas, step_fn
            )

        inputs = {
            "initial_latents": initial_latents.contiguous(),
            "condition_latents": condition_latents.contiguous(),
            "action": action.to(
                device=self.device, dtype=self.params_dtype
            ).contiguous(),
            "timesteps": timesteps.contiguous(),
            "deltas": deltas.contiguous(),
        }
        graph_key = (
            getattr(rollout, "__func__", rollout),
            int(timesteps.shape[0]),
            grid,
            self._tensor_metadata(inputs),
        )
        graph = self.graphs.get(graph_key)
        if graph is None:
            if len(self.graphs) >= self.max_cached_graphs:
                oldest = next(iter(self.graphs))
                self.graphs.pop(oldest).reset()
                self.graph_contexts.pop(oldest, None)
            video_tokens = grid[0] * grid[1] * grid[2]
            contexts = self._capture_attention_contexts(
                batch_size=initial_latents.shape[0],
                video_tokens=video_tokens,
                action_tokens=action.shape[1],
                device=initial_latents.device,
                dtype=initial_latents.dtype,
            )

            def graph_forward(**buffers: torch.Tensor) -> torch.Tensor:
                local_condition = self.model.prepare_condition(buffers["action"], grid)

                def step_fn(
                    sample: torch.Tensor, timestep: torch.Tensor
                ) -> torch.Tensor:
                    return self.model(
                        sample,
                        timestep,
                        condition=local_condition,
                        attention_contexts=contexts,
                    )

                return rollout(
                    buffers["initial_latents"],
                    buffers["condition_latents"],
                    buffers["timesteps"],
                    buffers["deltas"],
                    step_fn,
                )

            with graph_capture():
                graph_forward(**inputs)
            graph = CudaGraph(num_warmup_iters=1)
            graph.capture(graph_forward, inputs)
            self.graph_contexts[graph_key] = contexts
            self.graphs[graph_key] = graph
            self.graph_capture_count += 1
            torch.cuda.empty_cache()

        self.graph_replay_count += 1
        return graph.replay(inputs).clone()

    @torch.no_grad()
    def forward(self, batch: Wan22WMForwardBatch) -> torch.Tensor:
        if not self.ready:
            raise RuntimeError("Call Wan22WMRunner.setup() before inference.")
        if batch.action is not None:
            return self._forward_fn(batch.latents, batch.timestep, batch.action)
        if self.condition is None:
            raise ValueError("Either batch.action or prepare_condition() is required.")
        return self._forward_fn(batch.latents, batch.timestep, condition=self.condition)

    def offload(self) -> None:
        self.reset()
        self.clear_cuda_graphs()
        self.model.to("cpu")

    def onload(self) -> None:
        self.model.to(self._target_device)

    def close(self) -> None:
        self.reset()
        self.clear_cuda_graphs()
        self.ready = False


__all__ = ["RolloutFn", "StepForward", "Wan22WMForwardBatch", "Wan22WMRunner"]
