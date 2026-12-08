from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TTTFastState:
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor

    def detached(self) -> TTTFastState:
        return TTTFastState(
            fc1_weight=self.fc1_weight.detach(),
            fc1_bias=self.fc1_bias.detach(),
            fc2_weight=self.fc2_weight.detach(),
            fc2_bias=self.fc2_bias.detach(),
        )



@dataclass(frozen=True)
class TTTStepOutput:
    hidden_states: torch.Tensor
    fast_state: TTTFastState
    inner_loss: torch.Tensor


class TTTKVBLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        fast_hidden_size: int,
        inner_base_lr: float = 0.1,
        rope_theta: float = 10000.0,
        gate_init: float = 0.001,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError(f"hidden_size must be an integer, got {type(hidden_size).__name__}")
        if hidden_size <= 0 or hidden_size % 2 != 0:
            raise ValueError(f"hidden_size must be a positive even integer, got {hidden_size}")
        if not isinstance(fast_hidden_size, int) or isinstance(fast_hidden_size, bool):
            raise TypeError(
                f"fast_hidden_size must be an integer, got {type(fast_hidden_size).__name__}"
            )
        if fast_hidden_size <= 0:
            raise ValueError(f"fast_hidden_size must be positive, got {fast_hidden_size}")
        if not isinstance(inner_base_lr, (int, float)) or isinstance(inner_base_lr, bool):
            raise TypeError(f"inner_base_lr must be a real number, got {type(inner_base_lr).__name__}")
        if not math.isfinite(float(inner_base_lr)) or float(inner_base_lr) <= 0.0:
            raise ValueError(f"inner_base_lr must be finite and positive, got {inner_base_lr}")
        if not isinstance(rope_theta, (int, float)) or isinstance(rope_theta, bool):
            raise TypeError(f"rope_theta must be a real number, got {type(rope_theta).__name__}")
        if not math.isfinite(float(rope_theta)) or float(rope_theta) <= 0.0:
            raise ValueError(f"rope_theta must be finite and positive, got {rope_theta}")
        if not isinstance(gate_init, (int, float)) or isinstance(gate_init, bool):
            raise TypeError(f"gate_init must be a real number, got {type(gate_init).__name__}")
        if not math.isfinite(float(gate_init)):
            raise ValueError(f"gate_init must be finite, got {gate_init}")

        self.hidden_size = hidden_size
        self.fast_hidden_size = fast_hidden_size
        self.inner_base_lr = float(inner_base_lr)
        self.rope_theta = float(rope_theta)

        self.query = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)

        self.w0_fc1_weight = nn.Parameter(
            torch.empty(
                fast_hidden_size,
                hidden_size,
                device=device,
                dtype=dtype,
            )
        )
        self.w0_fc1_bias = nn.Parameter(
            torch.empty(fast_hidden_size, device=device, dtype=dtype)
        )
        self.w0_fc2_weight = nn.Parameter(
            torch.empty(
                hidden_size,
                fast_hidden_size,
                device=device,
                dtype=dtype,
            )
        )
        self.w0_fc2_bias = nn.Parameter(
            torch.empty(hidden_size, device=device, dtype=dtype)
        )
        self.log_inner_lr = nn.Parameter(torch.zeros(1, device=device, dtype=dtype))
        self.gate = nn.Parameter(
            torch.full((hidden_size,), float(gate_init), device=device, dtype=dtype)
        )

        self._reset_fast_parameters()

    def _reset_fast_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.w0_fc1_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w0_fc2_weight, a=math.sqrt(5))
        with torch.no_grad():
            fc1_bound = 1.0 / math.sqrt(self.hidden_size)
            self.w0_fc1_bias.uniform_(-fc1_bound, fc1_bound)
            fc2_bound = 1.0 / math.sqrt(self.fast_hidden_size)
            self.w0_fc2_bias.uniform_(-fc2_bound, fc2_bound)

    def initial_fast_state(self, batch_size: int) -> TTTFastState:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError(f"batch_size must be an integer, got {type(batch_size).__name__}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        return TTTFastState(
            fc1_weight=self.w0_fc1_weight.float().unsqueeze(0).repeat(batch_size, 1, 1),
            fc1_bias=self.w0_fc1_bias.float().unsqueeze(0).repeat(batch_size, 1),
            fc2_weight=self.w0_fc2_weight.float().unsqueeze(0).repeat(batch_size, 1, 1),
            fc2_bias=self.w0_fc2_bias.float().unsqueeze(0).repeat(batch_size, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fast_state: TTTFastState,
        *,
        token_mask: torch.Tensor,
        active_mask: torch.Tensor,
        temporal_position: torch.Tensor,
        create_graph: bool,
        update_token_mask: torch.Tensor | None = None,
    ) -> TTTStepOutput:
        self._validate_inputs(
            hidden_states,
            fast_state,
            token_mask=token_mask,
            active_mask=active_mask,
            temporal_position=temporal_position,
            create_graph=create_graph,
        )
        if update_token_mask is None:
            update_token_mask = token_mask
        elif update_token_mask.shape != token_mask.shape or update_token_mask.dtype != torch.bool:
            raise ValueError("update_token_mask must be a bool tensor matching token_mask")
        update_token_mask = update_token_mask & token_mask

        if create_graph:
            query = self.query(hidden_states)
            key = self.key(hidden_states)
            value = self.value(hidden_states)
        else:
            with torch.no_grad():
                query = self.query(hidden_states)
                key = self.key(hidden_states)
                value = self.value(hidden_states)

        # The memory algorithm owns FP32 compute independently of outer AMP.
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            query = self._apply_temporal_rope(query.float(), temporal_position)
            key = self._apply_temporal_rope(key.float(), temporal_position)
            value = value.float()
        if not create_graph:
            query = query.detach()
            key = key.detach()
            value = value.detach()

        with torch.set_grad_enabled(create_graph), torch.autocast(device_type=hidden_states.device.type, enabled=False):
            inner_state = fast_state if create_graph else fast_state.detached()
            inner_loss, gradients = self._inner_loss_and_gradients(
                key, value, inner_state, update_token_mask, active_mask,
            )
            log_inner_lr = self.log_inner_lr if create_graph else self.log_inner_lr.detach()
            inner_lr = self.inner_base_lr * torch.exp(log_inner_lr.float())
            updated_state = self._updated_state(
                inner_state,
                gradients,
                inner_lr=inner_lr,
                active_mask=active_mask,
            )
            memory = self._functional_mlp(query, updated_state)

        if create_graph:
            gate = torch.tanh(self.gate).to(dtype=hidden_states.dtype)
            candidate = hidden_states + gate.view(1, 1, -1) * memory.to(dtype=hidden_states.dtype)
            apply_mask = active_mask.unsqueeze(1) & token_mask
            output_hidden = torch.where(apply_mask.unsqueeze(-1), candidate, hidden_states)
        else:
            with torch.no_grad():
                gate = torch.tanh(self.gate).to(dtype=hidden_states.dtype)
                candidate = hidden_states + gate.view(1, 1, -1) * memory.to(dtype=hidden_states.dtype)
                apply_mask = active_mask.unsqueeze(1) & token_mask
                output_hidden = torch.where(apply_mask.unsqueeze(-1), candidate, hidden_states)
            updated_state = updated_state.detached()
            inner_loss = inner_loss.detach()

        return TTTStepOutput(
            hidden_states=output_hidden,
            fast_state=updated_state,
            inner_loss=inner_loss,
        )

    def _validate_inputs(
        self,
        hidden_states: torch.Tensor,
        fast_state: TTTFastState,
        *,
        token_mask: torch.Tensor,
        active_mask: torch.Tensor,
        temporal_position: torch.Tensor,
        create_graph: bool,
    ) -> None:
        self._require_tensor("hidden_states", hidden_states)
        if hidden_states.ndim != 3:
            raise ValueError(
                f"hidden_states must have shape [B, N, {self.hidden_size}], got {tuple(hidden_states.shape)}"
            )
        if not hidden_states.is_floating_point():
            raise TypeError(f"hidden_states must be floating point, got {hidden_states.dtype}")
        batch_size, token_count, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"hidden_states last dimension must be {self.hidden_size}, got {hidden_size}"
            )
        if token_count <= 0:
            raise ValueError("hidden_states token dimension N must be positive")

        projection_parameters = (
            ("query.weight", self.query.weight),
            ("key.weight", self.key.weight),
            ("value.weight", self.value.weight),
            ("gate", self.gate),
        )
        for name, parameter in projection_parameters:
            if parameter.device != hidden_states.device:
                raise ValueError(
                    f"{name} device must match hidden_states.device={hidden_states.device}, got {parameter.device}"
                )
            if parameter.dtype != hidden_states.dtype and not (
                torch.is_autocast_enabled(hidden_states.device.type)
                and parameter.dtype == torch.float32
                and hidden_states.dtype == torch.get_autocast_dtype(hidden_states.device.type)
            ):
                raise TypeError(
                    f"{name} dtype must match hidden_states.dtype={hidden_states.dtype}, got {parameter.dtype}"
                )

        self._validate_mask(
            "token_mask",
            token_mask,
            expected_shape=(batch_size, token_count),
            device=hidden_states.device,
        )
        self._validate_mask(
            "active_mask",
            active_mask,
            expected_shape=(batch_size,),
            device=hidden_states.device,
        )
        self._require_tensor("temporal_position", temporal_position)
        if temporal_position.shape != (batch_size,):
            raise ValueError(
                f"temporal_position must have shape [{batch_size}], got {tuple(temporal_position.shape)}"
            )
        if temporal_position.device != hidden_states.device:
            raise ValueError(
                "temporal_position device must match hidden_states.device="
                f"{hidden_states.device}, got {temporal_position.device}"
            )
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if temporal_position.dtype not in integer_dtypes:
            raise TypeError(f"temporal_position must have an integer dtype, got {temporal_position.dtype}")
        if torch.any(temporal_position < 0).item():
            raise ValueError("temporal_position must contain only non-negative values")
        if type(create_graph) is not bool:
            raise TypeError(f"create_graph must be bool, got {type(create_graph).__name__}")
        if torch.any(active_mask & ~token_mask.any(dim=1)).item():
            raise ValueError("every active trajectory must contain at least one valid token in token_mask")

        if not isinstance(fast_state, TTTFastState):
            raise TypeError(f"fast_state must be TTTFastState, got {type(fast_state).__name__}")
        expected_shapes = {
            "fc1_weight": (batch_size, self.fast_hidden_size, self.hidden_size),
            "fc1_bias": (batch_size, self.fast_hidden_size),
            "fc2_weight": (batch_size, self.hidden_size, self.fast_hidden_size),
            "fc2_bias": (batch_size, self.hidden_size),
        }
        for name, expected_shape in expected_shapes.items():
            tensor = getattr(fast_state, name)
            self._require_tensor(f"fast_state.{name}", tensor)
            if tensor.shape != expected_shape:
                raise ValueError(
                    f"fast_state.{name} must have shape {list(expected_shape)}, got {list(tensor.shape)}"
                )
            if tensor.device != hidden_states.device:
                raise ValueError(
                    f"fast_state.{name} device must match hidden_states.device="
                    f"{hidden_states.device}, got {tensor.device}"
                )
            if tensor.dtype != torch.float32:
                raise TypeError(f"fast_state.{name} must be torch.float32, got {tensor.dtype}")

    @staticmethod
    def _require_tensor(name: str, value: object) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")

    @classmethod
    def _validate_mask(
        cls,
        name: str,
        mask: torch.Tensor,
        *,
        expected_shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        cls._require_tensor(name, mask)
        if mask.shape != expected_shape:
            raise ValueError(f"{name} must have shape {list(expected_shape)}, got {list(mask.shape)}")
        if mask.device != device:
            raise ValueError(f"{name} device must match hidden_states.device={device}, got {mask.device}")
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must be torch.bool, got {mask.dtype}")

    def _apply_temporal_rope(
        self,
        hidden_states: torch.Tensor,
        temporal_position: torch.Tensor,
    ) -> torch.Tensor:
        frequency_index = torch.arange(
            0,
            self.hidden_size,
            2,
            device=hidden_states.device,
            dtype=torch.float32,
        )
        inverse_frequency = self.rope_theta ** (-frequency_index / self.hidden_size)
        angle = temporal_position.float().unsqueeze(1) * inverse_frequency.unsqueeze(0)
        cosine = angle.cos().unsqueeze(1)
        sine = angle.sin().unsqueeze(1)
        even = hidden_states[..., 0::2]
        odd = hidden_states[..., 1::2]
        return torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        ).flatten(start_dim=-2)

    @staticmethod
    def _functional_mlp(hidden_states: torch.Tensor, state: TTTFastState) -> torch.Tensor:
        hidden = torch.bmm(hidden_states, state.fc1_weight.transpose(1, 2))
        hidden = F.gelu(hidden + state.fc1_bias.unsqueeze(1))
        output = torch.bmm(hidden, state.fc2_weight.transpose(1, 2))
        return output + state.fc2_bias.unsqueeze(1)

    @staticmethod
    def _inner_loss_and_gradients(key, value, state, update_mask, active_mask):
        """Differentiate the GELU MLP in tensor operations, retaining meta-gradients.

        A nested autograd backward would fire FSDP hooks on recurrent states
        while the next model forward still owns unsharded parameters.
        """
        preactivation = torch.bmm(key, state.fc1_weight.transpose(1, 2)) + state.fc1_bias[:, None]
        hidden = F.gelu(preactivation)
        error = torch.bmm(hidden, state.fc2_weight.transpose(1, 2)) + state.fc2_bias[:, None] - value
        valid = (update_mask & active_mask[:, None]).unsqueeze(-1).to(error.dtype)
        denominator = update_mask.sum(dim=1).clamp_min(1).to(error.dtype) * key.shape[-1]
        loss = (error.square() * valid).sum(dim=(1, 2)) / denominator
        loss = torch.where(active_mask, loss, torch.zeros_like(loss))
        output_gradient = 2 * error * valid / denominator[:, None, None]
        gelu_derivative = (
            .5 * (1 + torch.erf(preactivation / math.sqrt(2)))
            + preactivation * torch.exp(-.5 * preactivation.square()) / math.sqrt(2 * math.pi)
        )
        hidden_gradient = torch.bmm(output_gradient, state.fc2_weight) * gelu_derivative
        return loss, (
            torch.bmm(hidden_gradient.transpose(1, 2), key),
            hidden_gradient.sum(dim=1),
            torch.bmm(output_gradient.transpose(1, 2), hidden),
            output_gradient.sum(dim=1),
        )

    @staticmethod
    def _updated_state(
        state: TTTFastState,
        gradients: tuple[torch.Tensor, ...],
        *,
        inner_lr: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> TTTFastState:
        updated = []
        for tensor, gradient in zip(TTTKVBLayer._state_tensors(state), gradients, strict=True):
            candidate = tensor - inner_lr * gradient
            row_mask = active_mask.reshape((active_mask.shape[0],) + (1,) * (tensor.ndim - 1))
            updated.append(torch.where(row_mask, candidate, tensor))
        return TTTFastState(*updated)

    @staticmethod
    def _state_tensors(state: TTTFastState) -> tuple[torch.Tensor, ...]:
        return (
            state.fc1_weight,
            state.fc1_bias,
            state.fc2_weight,
            state.fc2_bias,
        )

    def _w0_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        return (
            ("w0_fc1_weight", self.w0_fc1_weight),
            ("w0_fc1_bias", self.w0_fc1_bias),
            ("w0_fc2_weight", self.w0_fc2_weight),
            ("w0_fc2_bias", self.w0_fc2_bias),
        )
