"""Resolve complete RLT Models before binding environment input coordinates."""

from collections.abc import Mapping
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from enactive.core.config.presets import PresetResolver
from enactive.core.config.yaml_io import read_yaml_mapping


def read_rlt_model_selection(
    selected: str | Mapping[str, Any], *, config_path: str | Path | None = None, repo: str | Path | None = None,
) -> dict[str, Any]:
    if isinstance(selected, str):
        reference = Path(selected).expanduser()
        if config_path is not None and not reference.is_absolute():
            local = Path(config_path).expanduser().resolve().parent / reference
            if local.is_file():
                selected = str(local)
        resolver = PresetResolver(repo or Path(__file__).resolve().parents[4])
        return read_yaml_mapping(resolver.resolve("models", selected).path)
    if isinstance(selected, Mapping):
        from omegaconf import OmegaConf

        return OmegaConf.to_container(selected, resolve=True) if OmegaConf.is_config(selected) else deepcopy(dict(selected))
    raise ValueError("model.config requires a complete Model YAML, preset or model mapping")


def resolve_episode_model(model: Mapping[str, Any], *, config_path: str | Path | None = None) -> dict[str, Any]:
    from enactive.core.checkpoint.training_init import validate_frozen_training_model
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model

    root = Path(model["model_path"]).expanduser()
    checkpoint = json.loads((root / "config.json").read_text())
    selected = read_rlt_model_selection(model.get("config"), config_path=config_path)
    resolved = normalize_rlt_policy_model(selected, checkpoint_rlt=checkpoint.get("rlt"))
    validate_frozen_training_model(root, resolved, trainable_components=("rlt_head",))
    return resolved


def bind_episode_model(model: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    from enactive.modeling.components.rlt.config import bind_rlt_actor_critic_inputs

    supported = inputs.get("actor_output_activations")
    if supported is not None and model["rlt_head"]["actor"]["output_activation"] not in supported:
        raise ValueError(f"Model rlt_head.actor.output_activation must satisfy backend action bounds: {supported}")
    coordinates = {key: inputs.get(key) for key in ("z_dim", "proprio_dim", "action_dim", "chunk_size")}
    coordinates["action_encoding"] = {
        key: value for key, value in inputs["action_encoding"].items() if key != "output_activation"
    }
    return bind_rlt_actor_critic_inputs(model["rlt_head"], coordinates, strict_inputs=True)
