"""Versioned RLT network structure, independent of the frozen feature coordinates."""

from collections.abc import Mapping
from copy import deepcopy
import math

from enactive.modeling.models.common.component_factory import normalize_component_model_config, validate_component_spec


RLT_ACTOR_CRITIC = "rlt_actor_critic"
DEFAULT_HIDDEN_DIMS = (256, 256, 256)
_DEFAULT_PROJECTION = {"z_dim": 128, "action_dim": 128, "proprio_dim": 32}
_INPUT_DIMS = ("z_dim", "proprio_dim", "action_dim", "chunk_size")
_ENCODING_FIELDS = {"version", "scale", "center", "source_to_robot_scale", "source_to_robot_offset", "delta_mask", "gripper_unit"}


def _fields(value, field: str, allowed) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{field} has unknown fields: {sorted(map(str, unknown))}")
    return value


def validate_component_version(version) -> None:
    if type(version) is not int or version != 1:
        raise ValueError("rlt_actor_critic requires component_version: 1")


def positive_width(value, field: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def normalize_hidden_dims(value, field: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} must be a nonempty list of positive integers")
    return [positive_width(width, field) for width in value]


def normalize_critic_input_projection(value) -> dict | None:
    if value is None:
        return None
    field = "critic.input_projection"
    projection = _fields(value, field, _DEFAULT_PROJECTION)
    return {key: positive_width(projection.get(key), f"{field}.{key}") for key in _DEFAULT_PROJECTION}


def _action_std(value):
    scalar = type(value) in (float, int)
    values = [value] if scalar else value
    if (not isinstance(values, list) or not values
            or any(type(item) not in (float, int) or not math.isfinite(item) or item <= 0 for item in values)):
        raise ValueError("model.actor.action_std must be a positive finite scalar or list of deviations")
    return float(value) if scalar else list(map(float, values))


def action_std_buffer(values, width: int):
    import torch

    std = torch.tensor(values if values is not None else [0.002] * width, dtype=torch.float32)
    if std.shape != (width,) or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("action_std must be positive, finite in float32 and match action_dim")
    return std


def normalize_rlt_actor_critic_model(config: Mapping) -> dict:
    """Normalize the registered Actor–Critic component, including its legacy v1 artifact form."""
    from enactive.modeling.models.common.rlt_action import validate_actor_output_activation

    root = _fields(config, "RLT component artifact envelope", ("model",))
    model = _fields(root.get("model"), "model", ("component_type", "component_version", "actor", "critic"))
    if model.get("component_type") != RLT_ACTOR_CRITIC:
        raise ValueError(f"model.component_type must be {RLT_ACTOR_CRITIC}")
    validate_component_version(model.get("component_version"))
    actor = _fields(model.get("actor", {}), "model.actor", ("hidden_dims", "output_activation", "action_std"))
    critic = _fields(model.get("critic", {}), "model.critic", ("hidden_dims", "num_q_heads", "input_projection"))
    activation = validate_actor_output_activation({"output_activation": actor.get("output_activation", "identity")})
    return {
        "component_type": RLT_ACTOR_CRITIC, "component_version": 1,
        "actor": {
            "hidden_dims": normalize_hidden_dims(actor.get("hidden_dims", DEFAULT_HIDDEN_DIMS), "model.actor.hidden_dims"),
            "output_activation": activation,
            "action_std": _action_std(actor.get("action_std", 0.002)),
        },
        "critic": {
            "hidden_dims": normalize_hidden_dims(critic.get("hidden_dims", DEFAULT_HIDDEN_DIMS), "model.critic.hidden_dims"),
            "num_q_heads": positive_width(critic.get("num_q_heads", 2), "model.critic.num_q_heads"),
            "input_projection": normalize_critic_input_projection(critic.get("input_projection", _DEFAULT_PROJECTION)),
        },
    }


def normalize_rlt_head(value, *, rlt) -> dict | None:
    """Validate a deferred head declaration without loading its network or attaching an actor."""
    if value is None:
        return None
    if rlt is None:
        raise ValueError("model.rlt_head requires model.rlt representation tokens")
    if not isinstance(value, Mapping) or value.get("component_type") != RLT_ACTOR_CRITIC:
        raise ValueError(f"model.rlt_head must declare component_type: {RLT_ACTOR_CRITIC}")
    try:
        return normalize_component_model_config({"model": value})
    except ValueError as exc:
        raise ValueError(f"Invalid model.rlt_head: {exc}") from exc


def normalize_rlt_policy_model(full_yaml: Mapping, *, checkpoint_rlt: Mapping | None = None) -> dict:
    """Normalize the full Model, inheriting an omitted representation backend from the feature checkpoint."""
    from enactive.core.config.composition import resolved_model_type, validate_policy_model_yaml
    from enactive.modeling.components.representation_tokens import normalize_rlt_config
    from enactive.modeling.ops.config import normalize_operators, operators_to_dicts

    root = _fields(full_yaml, "RLT policy Model YAML", ("model",))
    if not isinstance(root.get("model"), Mapping):
        raise ValueError("RLT policy Model YAML requires a model mapping")
    model = deepcopy(dict(root["model"]))
    model["model_type"] = resolved_model_type(model)
    if not isinstance(model.get("rlt"), Mapping) or model.get("rlt_head") is None:
        raise ValueError("RLT policy Model requires both model.rlt and model.rlt_head")
    validate_policy_model_yaml({"model": model})
    representation = model["rlt"]
    if checkpoint_rlt is not None and "sdpa_backend" in checkpoint_rlt:
        representation = {"sdpa_backend": checkpoint_rlt["sdpa_backend"], **representation}
    model["rlt"] = normalize_rlt_config(representation)
    model["rlt_head"] = normalize_rlt_head(model["rlt_head"], rlt=model["rlt"])
    if model.get("operators") is not None:
        model["operators"] = operators_to_dicts(normalize_operators(model["operators"]))
    return model


def bind_rlt_actor_critic_inputs(model_spec: Mapping, actor_inputs: Mapping, *, strict_inputs: bool = False) -> dict:
    """Bind cache coordinates. Persisted input_contracts must use strict_inputs, with no legacy Actor settings."""
    from enactive.modeling.models.common.rlt_action import RLTActionEncoding

    model = normalize_rlt_actor_critic_model({"model": model_spec})
    actor, critic = model["actor"], model["critic"]
    allowed = {*_INPUT_DIMS, "action_encoding"}
    if not strict_inputs:
        allowed.update(("action_std", "hidden_dim", "hidden_dims", "input_normalization"))
    inputs = _fields(actor_inputs, "RLT input_contract", allowed)
    if inputs.get("hidden_dim") is not None and inputs.get("hidden_dims") is not None:
        raise ValueError("Specify only one of hidden_dim and hidden_dims for the RLT actor")
    dimensions = {key: positive_width(inputs.get(key), f"input_contract.{key}") for key in _INPUT_DIMS}
    encoding = _fields(inputs.get("action_encoding"), "input_contract.action_encoding",
                       _ENCODING_FIELDS if strict_inputs else _ENCODING_FIELDS | {"output_activation"})
    encoding = {**deepcopy(dict(encoding)), "output_activation": actor["output_activation"]}
    if "gripper_unit" in encoding and encoding["gripper_unit"] not in ("rad", "m", "normalized"):
        raise ValueError("Unknown action_encoding.gripper_unit")
    try:
        coordinates = RLTActionEncoding(dimensions["action_dim"], encoding)
    except (KeyError, TypeError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"Invalid input_contract.action_encoding: {exc}") from exc
    if coordinates.uses_proprio_anchor and dimensions["proprio_dim"] != dimensions["action_dim"]:
        raise ValueError("Chunk-anchor actor requires matching joint proprio and action dimensions")
    std = actor["action_std"]
    if isinstance(std, float):
        std = [std] * dimensions["action_dim"]
    action_std_buffer(std, dimensions["action_dim"])
    spec = {
        "component_type": model["component_type"], "component_version": model["component_version"],
        "actor_config": {
            **dimensions, "action_encoding": encoding, "action_std": std, "hidden_dims": actor["hidden_dims"],
        },
        "critic_hidden_dims": critic["hidden_dims"], "num_q_heads": critic["num_q_heads"],
        "critic_input_projection": critic["input_projection"],
    }
    validate_component_spec(spec)
    return spec
