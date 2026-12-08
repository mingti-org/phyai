"""Single registry for RL algorithm validation, launch translation and execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm


@dataclass(frozen=True)
class OnPolicyAlgorithm:
    name: str
    adv_type: str
    loss_type: str
    reward_type: str

    def validate(self, config: dict[str, Any]) -> dict[str, Any]:
        from enactive.training.rl.config import _validate_on_policy_config

        return _validate_on_policy_config(config, self)

    def build_config(self, config, **kwargs):
        from enactive.training.rl.launcher import _build_on_policy_config

        return _build_on_policy_config(config, **kwargs)

    def run(self, cfg):
        from enactive.training.rl.entrypoint import _run_on_policy

        return _run_on_policy(cfg)


_ON_POLICY = {
    "ppo": OnPolicyAlgorithm("ppo", "gae", "actor_critic", "chunk_level"),
    "grpo": OnPolicyAlgorithm("grpo", "grpo", "actor", "action_level"),
}


def get_rl_algorithm(name: str) -> OnPolicyAlgorithm | RLTAlgorithm:
    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm

    key = str(name).strip().lower()
    if key == "rlt_ac":
        return RLTAlgorithm()
    try:
        return _ON_POLICY[key]
    except KeyError as error:
        raise ValueError(f"Unknown RL algorithm {name!r}; expected {sorted([*_ON_POLICY, 'rlt_ac'])}") from error
