from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.models.common.null_understander import NullUnderstander
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.tiny.component_spec import CAPABILITIES
from enactive.modeling.models.tiny.config import EnactiveTinyConfig


class TinyWaypointGenerator(nn.Module):
    """One-parameter linear waypoint policy with a real checkpoint tensor."""

    def __init__(self, action_horizon: int, action_dim: int):
        super().__init__()
        self.action_horizon = int(action_horizon)
        self.action_dim = int(action_dim)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        delta = (goal[..., : self.action_dim] - state[..., : self.action_dim]) * self.gain
        fractions = torch.linspace(
            1.0 / self.action_horizon,
            1.0,
            self.action_horizon,
            dtype=delta.dtype,
            device=delta.device,
        )
        return delta.unsqueeze(1) * fractions.view(1, -1, 1)


class EnactiveTiny(EnactiveBase):
    """Deterministic model for installation and API smoke tests."""

    config_class = EnactiveTinyConfig
    base_model_prefix = ""
    stream_capabilities = CAPABILITIES

    def __init__(self, config: EnactiveTinyConfig):
        super().__init__(config)
        self.understander = NullUnderstander()
        self.generator = TinyWaypointGenerator(config.action_horizon, config.action_dim)

    def _configure_action_modules(self, policy) -> None:
        self.generator.requires_grad_(bool(policy.tune_generator))

    @classmethod
    def export_init_checkpoint(cls, output_dir: str | None = None, **kwargs: Any) -> str:
        target = Path(output_dir or "output/policy-init-tiny")
        begin_policy_export(target)
        config = EnactiveTinyConfig(
            action_dim=int(kwargs.get("action_dim", 4)),
            action_horizon=int(kwargs.get("action_horizon", 4)),
        )
        cls(config).save_pretrained(target)
        write_policy_export_contract(
            target,
            artifact_stage="initialization",
            action_horizon=int(config.action_horizon),
            runtime={
                "online_policy_contract": kwargs.get("online_policy_contract", "navigation")
            },
        )
        finalize_policy_checkpoint(target, purpose="load")
        return str(target)

    def _tensor(self, value: Any) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=self.generator.gain.dtype, device=self.generator.gain.device)
        return tensor.unsqueeze(0) if tensor.ndim == 1 else tensor

    def _predict(self, state: Any, goal: Any) -> torch.Tensor:
        return self.generator(self._tensor(state), self._tensor(goal))

    @torch.no_grad()
    def get_action(self, inputs=None, **kwargs):
        payload = dict(inputs or {})
        payload.update(kwargs)
        return {"action_pred": self._predict(payload["state"], payload["goal"])}

    def forward(self, state, goal, action=None, actions=None, **_):
        target = action if action is not None else actions
        if target is None:
            raise ValueError("training batch requires action or actions")
        prediction = self._predict(state, goal)
        target_tensor = torch.as_tensor(target, dtype=prediction.dtype, device=prediction.device)
        loss = torch.nn.functional.mse_loss(prediction, target_tensor)
        return {"loss": loss, "action_pred": prediction}
