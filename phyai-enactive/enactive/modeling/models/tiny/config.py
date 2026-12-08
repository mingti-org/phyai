from __future__ import annotations

from enactive.modeling.models.common.enactive_config import EnactiveConfig


class EnactiveTinyConfig(EnactiveConfig):
    """Small, deterministic config used only by installation and CI smoke tests."""

    model_type = "tiny"
    checkpoint_family = "tiny"

    def __init__(
        self,
        action_dim: int = 4,
        action_horizon: int = 4,
        state_dim: int = 4,
        goal_dim: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
