from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.ttt_layer import TTTFastState, TTTKVBLayer


@dataclass(frozen=True)
class GeneratorMemoryState:
    layers: tuple[TTTFastState, ...]

    @classmethod
    def weighted_sum(cls, states: list[GeneratorMemoryState], weights: list[float]) -> GeneratorMemoryState:
        """Fuse candidates with normalized weights; identical rows stay exact."""
        return cls(tuple(
            TTTFastState(**{
                field.name: getattr(layers[0], field.name) + sum(
                    weight * (getattr(layer, field.name) - getattr(layers[0], field.name))
                    for layer, weight in zip(layers, weights, strict=True)
                )
                for field in fields(TTTFastState)
            })
            for layers in zip(*(state.layers for state in states), strict=True)
        ))

    def detached(self) -> GeneratorMemoryState:
        return GeneratorMemoryState(tuple(state.detached() for state in self.layers))

    def select_batch(self, index: int | slice | torch.Tensor) -> GeneratorMemoryState:
        """Select rows without detaching the episode recurrence graph."""
        if isinstance(index, int):
            index = [index]
        return GeneratorMemoryState(tuple(
            TTTFastState(**{field.name: getattr(layer, field.name)[index] for field in fields(TTTFastState)})
            for layer in self.layers
        ))

    @classmethod
    def concatenate(cls, states: list[GeneratorMemoryState]) -> GeneratorMemoryState:
        """Reassemble independently executed rows while retaining their gradients."""
        if not states:
            raise ValueError("Cannot concatenate an empty generator memory batch")
        return cls(tuple(
            TTTFastState(**{
                field.name: torch.cat([getattr(layer, field.name) for layer in layers], dim=0)
                for field in fields(TTTFastState)
            })
            for layers in zip(*(state.layers for state in states), strict=True)
        ))



@dataclass
class GeneratorMemoryContext:
    base_state: GeneratorMemoryState
    active_mask: torch.Tensor
    temporal_position: torch.Tensor
    create_graph: bool
    memory_bypass: bool
    action_dimension_mask: torch.Tensor
    action_token_mask: torch.Tensor
    candidates: list[TTTFastState | None]
    inner_losses: list[torch.Tensor | None]

    def record_layer(self, layer_idx: int, state: TTTFastState, loss: torch.Tensor) -> None:
        if self.candidates[layer_idx] is not None:
            raise RuntimeError(f"generator memory layer {layer_idx} ran twice in one candidate")
        self.candidates[layer_idx] = state
        self.inner_losses[layer_idx] = loss

    def checkpoint_layer(self, function, *inputs, layer_idx: int):
        """Replay a pure layer call; publish its candidate once outside replay."""
        def run(*values):
            local = replace(self, candidates=[None] * len(self.candidates), inner_losses=[None] * len(self.inner_losses))
            output = function(local, *values)
            return output, local.candidates[layer_idx], local.inner_losses[layer_idx]

        output, state, loss = checkpoint(run, *inputs, use_reentrant=False)
        if not self.memory_bypass:
            self.record_layer(layer_idx, state, loss)
        return output

    def candidate_state(self) -> GeneratorMemoryState:
        if self.memory_bypass:
            return self.base_state
        missing = [index for index, value in enumerate(self.candidates) if value is None]
        if missing:
            raise RuntimeError(f"generator memory did not execute all configured layers: missing={missing}")
        return GeneratorMemoryState(tuple(self.candidates))  # type: ignore[arg-type]

    def inner_loss(self) -> torch.Tensor:
        if self.memory_bypass:
            return torch.zeros(
                self.active_mask.shape[0],
                dtype=torch.float32,
                device=self.active_mask.device,
            )
        missing = [index for index, value in enumerate(self.inner_losses) if value is None]
        if missing:
            raise RuntimeError(f"generator memory did not produce all inner losses: missing={missing}")
        return torch.stack(self.inner_losses).mean(dim=0)  # type: ignore[arg-type]


class TTTGeneratorMemory(nn.Module):
    """Per-layer TTT adaptation with call-scoped candidate state.

    Fast weights stay FP32 and each decoder layer owns one learned inner rate.
    Neither convention is a checkpoint configuration choice.
    """

    def __init__(
        self,
        config: dict,
        *,
        num_layers: int,
        hidden_size: int,
        initializer_std: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.config = normalize_generator_memory_config(config)
        if self.config["type"] != "ttt":
            raise ValueError("TTTGeneratorMemory requires generator_memory.type='ttt'")
        self.register_tokens = nn.Parameter(torch.empty(
            self.config["num_register_tokens"], hidden_size, device=device, dtype=dtype,
        ))
        nn.init.normal_(self.register_tokens, mean=0.0, std=initializer_std)
        self.layers = nn.ModuleList([
            TTTKVBLayer(
                hidden_size,
                self.config["fast_hidden_size"],
                inner_base_lr=self.config["inner_base_lr"],
                rope_theta=self.config["rope_theta"],
                gate_init=self.config["gate_init"],
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ])

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> GeneratorMemoryState:
        expected_device = self.register_tokens.device
        requested_device = expected_device if device is None else torch.device(device)
        requested_default_cuda = (
            requested_device.type == "cuda" and requested_device.index is None
        )
        if expected_device.type == "cuda" and requested_default_cuda:
            requested_device = torch.device("cuda", torch.cuda.current_device())
        if requested_device != expected_device:
            raise ValueError(
                "device must resolve to the generator memory device: "
                f"expected {expected_device}, got {requested_device}"
            )
        layer_states = tuple(layer.initial_fast_state(batch_size) for layer in self.layers)
        return GeneratorMemoryState(layer_states)

    def new_context(
        self,
        *,
        state: GeneratorMemoryState | None,
        active_mask: torch.Tensor,
        temporal_position: torch.Tensor,
        create_graph: bool,
        bypass: bool = False,
        action_dimension_mask: torch.Tensor | None = None,
    ) -> GeneratorMemoryContext:
        if not isinstance(active_mask, torch.Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("memory_active_mask must be a bool tensor")
        if active_mask.ndim != 1:
            raise ValueError("memory_active_mask must have shape [B]")
        if not isinstance(temporal_position, torch.Tensor):
            raise TypeError("memory_temporal_position must be a tensor")
        if temporal_position.shape != active_mask.shape:
            raise ValueError("memory_temporal_position must have shape [B]")
        if type(create_graph) is not bool:
            raise TypeError("memory_create_graph must be bool")
        if type(bypass) is not bool:
            raise TypeError("memory_bypass must be bool")
        batch_size = active_mask.shape[0]
        expected_device = self.register_tokens.device
        if active_mask.device != expected_device or temporal_position.device != expected_device:
            raise ValueError(
                "generator memory masks and temporal positions must use the generator device: "
                f"expected={expected_device}, active={active_mask.device}, "
                f"temporal={temporal_position.device}"
            )
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if temporal_position.dtype not in integer_dtypes:
            raise TypeError("memory_temporal_position must have an integer dtype")
        if torch.any(temporal_position < 0).item():
            raise ValueError("memory_temporal_position must contain only non-negative values")
        if state is None:
            if torch.any(temporal_position != 0).item():
                raise ValueError("An uninitialized memory state requires temporal position zero")
            # Initialize inside the model forward, where FSDP owns full learned
            # parameters and can track their contribution to the episode graph.
            state = self.initial_state(batch_size)
        if not isinstance(state, GeneratorMemoryState):
            raise TypeError("memory_state must be GeneratorMemoryState or None for a new episode")
        if len(state.layers) != len(self.layers):
            raise ValueError(
                "memory_state layer count does not match the generator: "
                f"{len(state.layers)} != {len(self.layers)}"
            )
        if action_dimension_mask is None:
            # State-only validation (for example deployment reset/commit) has no
            # action query. The flow owner supplies a mask before execution.
            action_dimension_mask = torch.empty(
                (batch_size, 0, 0),
                dtype=torch.bool,
                device=expected_device,
            )
        else:
            if not isinstance(action_dimension_mask, torch.Tensor):
                raise TypeError("action_dimension_mask must be a bool tensor")
            if action_dimension_mask.dtype != torch.bool:
                raise TypeError("action_dimension_mask must be a bool tensor")
            if (
                action_dimension_mask.ndim != 3
                or action_dimension_mask.shape[0] != batch_size
                or min(action_dimension_mask.shape[1:]) <= 0
            ):
                raise ValueError(
                    "action_dimension_mask must have shape [B, action_horizon, action_dim] "
                    f"with batch={batch_size} and positive action dimensions"
                )
            if action_dimension_mask.device != expected_device:
                raise ValueError(
                    "action_dimension_mask must use the generator device "
                    f"{expected_device}"
                )
        action_dimension_mask = action_dimension_mask & active_mask[:, None, None]
        action_token_mask = active_mask[:, None] & action_dimension_mask.any(dim=-1)
        for layer_idx, (layer, layer_state) in enumerate(
            zip(self.layers, state.layers, strict=True)
        ):
            if not isinstance(layer_state, TTTFastState):
                raise TypeError(f"memory_state.layers[{layer_idx}] must be TTTFastState")
            expected_shapes = (
                (batch_size, layer.fast_hidden_size, layer.hidden_size),
                (batch_size, layer.fast_hidden_size),
                (batch_size, layer.hidden_size, layer.fast_hidden_size),
                (batch_size, layer.hidden_size),
            )
            for tensor, expected_shape in zip(
                TTTKVBLayer._state_tensors(layer_state),
                expected_shapes,
                strict=True,
            ):
                if tensor.shape != expected_shape:
                    raise ValueError(
                        f"memory_state layer {layer_idx} has invalid shape "
                        f"{tuple(tensor.shape)}; expected {expected_shape}"
                    )
                if tensor.device != expected_device or tensor.dtype != torch.float32:
                    raise TypeError(
                        f"memory_state layer {layer_idx} tensors must be FP32 on "
                        f"{expected_device}"
                    )
        return GeneratorMemoryContext(
            base_state=state,
            active_mask=active_mask,
            temporal_position=temporal_position,
            create_graph=create_graph,
            memory_bypass=bypass,
            action_dimension_mask=action_dimension_mask,
            action_token_mask=action_token_mask,
            candidates=[None] * len(self.layers),
            inner_losses=[None] * len(self.layers),
        )

    def prefix_tokens(
        self, action_features: torch.Tensor, context: GeneratorMemoryContext,
    ) -> torch.Tensor:
        if context.active_mask.shape[0] != action_features.shape[0]:
            raise ValueError("generator memory batch does not match action_features")
        if context.memory_bypass:
            return action_features.new_empty(
                (action_features.shape[0], 0, action_features.shape[-1])
            )
        return self.register_tokens.unsqueeze(0).expand(action_features.shape[0], -1, -1)

    def prepare_action_input(
        self, noisy_actions: torch.Tensor, context: GeneratorMemoryContext,
    ) -> torch.Tensor:
        if context.memory_bypass:
            return noisy_actions
        if noisy_actions.shape != context.action_dimension_mask.shape:
            raise ValueError(
                "generator memory action input does not match action_dimension_mask: "
                f"input={tuple(noisy_actions.shape)}, "
                f"mask={tuple(context.action_dimension_mask.shape)}"
            )
        return noisy_actions * context.action_dimension_mask.to(dtype=noisy_actions.dtype)

    def mask_tokens(
        self,
        token_mask: torch.Tensor,
        *,
        state_token_count: int,
        context: GeneratorMemoryContext,
    ) -> None:
        if context.memory_bypass:
            return
        prefix_length = self.register_tokens.shape[0]
        expected = prefix_length + state_token_count + context.action_token_mask.shape[1]
        if token_mask.shape != (context.active_mask.shape[0], expected):
            raise RuntimeError("generator memory token layout does not match the action mask")
        token_mask[:, :prefix_length] = context.active_mask[:, None]
        offset = prefix_length
        if state_token_count:
            token_mask[:, offset] = context.active_mask
            offset += 1
        token_mask[:, offset:] = context.action_token_mask

    def after_attention(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        *,
        token_mask: torch.Tensor,
        context: GeneratorMemoryContext,
        update_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if context.memory_bypass:
            return hidden_states
        result = self.layers[layer_idx](
            hidden_states,
            context.base_state.layers[layer_idx],
            token_mask=token_mask,
            active_mask=context.active_mask,
            temporal_position=context.temporal_position,
            create_graph=context.create_graph,
            update_token_mask=update_token_mask,
        )
        context.record_layer(layer_idx, result.fast_state, result.inner_loss)
        return result.hidden_states
