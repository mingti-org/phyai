"""Synchronize the explicit flow-action component config and its checkpoint snapshot."""
from __future__ import annotations

from typing import Any, Mapping


def update_flow_action_config(policy_config, generator_config, flow_config, values: Mapping[str, Any]) -> None:
    snapshot = policy_config.dit_config["generator_cfg"]
    for name, value in values.items():
        snapshot[name] = value
        setattr(generator_config.generator_cfg, name, value)
        setattr(flow_config, name, value)
        if name in {"trajectory_representation", "use_absolute_trajectory"}:
            policy_config.dit_config[name] = value
            setattr(generator_config, name, value)
        if name in {
            "state_input_mode", "enable_knowledge_insulation",
            "generator_attention_layout",
        }:
            setattr(policy_config, name, value)


def validate_flow_action_dim(policy_config, generator_config, flow_config, requested: int) -> None:
    dimensions = {
        "checkpoint": policy_config.dit_config["generator_cfg"]["action_dim"],
        "generator": generator_config.generator_cfg.action_dim,
        "flow": flow_config.action_dim,
    }
    for source, value in dimensions.items():
        if int(value) != int(requested):
            raise ValueError(
                f"{source} action_dim={value} does not match configured action_dim={requested}; "
                "use a checkpoint with matching generator dimensions"
            )
