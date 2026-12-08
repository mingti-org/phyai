from __future__ import annotations

from collections.abc import Mapping
import json
import math
from numbers import Integral, Real
from typing import Any

from enactive.core.common.understander_sampling import (
    ARC_EBBINGHAUS,
    ARC_EQFAR,
    TIMESTAMP_UNIFORM,
    WEIGHTED_MIXED,
    normalize_understander_sampling_config,
)


SUPPORTED_VISUAL_MEMORY_TYPES = {"native", "video_vit"}
DEFAULT_VISUAL_MEMORY_TYPE = "native"
SUPPORTED_TEMPORAL_ATTENTION_MODES = frozenset({"same_patch", "joint_causal", "joint_causal_replace"})
SUPPORTED_TEMPORAL_WEIGHT_SHARING = frozenset({"independent", "shared"})
SUPPORTED_TEMPORAL_PLACEMENTS = frozenset({"after_spatial", "before_spatial"})

VIDEO_VIT_MODEL_DEFAULTS = {
    "temporal_attention_every": 4,
    "temporal_causal": True,
    "temporal_attn_mode": "joint_causal_replace",
    "cross_frame_bias_start": -10.0,
    "cross_frame_bias_hold_steps": 1500,
    "cross_frame_bias_warmup_steps": 2500,
    "output_mode": "current_only",
    "current_dropout_prob": 0.0,
    "temporal_weight_sharing": "independent",
    "temporal_placement": "after_spatial",
    "pose_dim": 4,
}
VISUAL_MEMORY_MODEL_ALIASES = frozenset({"visual_memory_type", *(f"video_vit_{key}" for key in VIDEO_VIT_MODEL_DEFAULTS)})
_LEGACY_FLAT_OVERRIDES = frozenset({"temporal_weight_sharing", "temporal_placement", "pose_dim"})
_HISTORY_SAMPLING_INVARIANTS = frozenset({"include_current", "pad_mode", "distance_metric", "debug"})


def visual_memory_config_from_model(
    model: Mapping[str, Any], *, selected_type: str | None = None,
) -> dict[str, Any]:
    """Resolve the canonical mapping and legacy aliases with historical precedence."""
    if "visual_memory_include_proprio" in model:
        raise ValueError("visual_memory_include_proprio has been removed; omit the field")
    grouped = _visual_memory_mapping(model.get("visual_memory"))
    config = dict(grouped or {})
    config.setdefault("type", model.get("visual_memory_type", "native"))
    if selected_type is not None:
        config["type"] = selected_type
    for name, default in VIDEO_VIT_MODEL_DEFAULTS.items():
        alias = f"video_vit_{name}"
        if alias not in model:
            continue
        if name in _LEGACY_FLAT_OVERRIDES:
            if model[alias] != default:
                config[name] = model[alias]
        else:
            config.setdefault(name, model[alias])
    return normalize_visual_memory_config(config)


def _visual_memory_mapping(grouped: Any) -> Mapping[str, Any] | None:
    if isinstance(grouped, str):
        grouped = {"type": grouped} if grouped in SUPPORTED_VISUAL_MEMORY_TYPES else json.loads(grouped)
    if grouped is True:
        grouped = {}
    if grouped is not None and not isinstance(grouped, Mapping):
        raise ValueError("visual_memory must be a mapping")
    return grouped


def requested_visual_memory_type(model: Mapping[str, Any]) -> str | None:
    """Only an explicit selector constrains the visual path of a checkpoint."""
    grouped = _visual_memory_mapping(model.get("visual_memory")) or {}
    value = grouped.get("type", model.get("visual_memory_type"))
    return None if value is None else resolve_visual_memory_type(value)


def validate_model_history_source(config: Mapping[str, Any]) -> None:
    """Keep sampler invariants and unused input debug out of Model YAML."""
    def check_sampling(value: Any, path: str) -> None:
        if not isinstance(value, Mapping):
            return
        retired = _HISTORY_SAMPLING_INVARIANTS.intersection(value)
        if retired:
            raise ValueError(f"{path} does not configure {sorted(retired)}; remove these fields")
        for index, choice in enumerate(value.get("choices") or []):
            check_sampling(choice, f"{path}.choices[{index}]")

    history = config.get("history") or {}
    check_sampling(history.get("sampling"), "model.visual_memory.history.sampling")


def validate_visual_history_generation(
    config: Any, *, infer_generate: bool, physical_history: bool = False,
) -> None:
    """Reject generation that would silently omit the physical history prefix."""
    config = normalize_visual_memory_config(config)
    history = config.get("history") or {}
    uses_raw_history = physical_history or str((history.get("sampling") or {}).get("mode", TIMESTAMP_UNIFORM)).strip().lower() == TIMESTAMP_UNIFORM
    if (infer_generate and config["type"] == "video_vit" and uses_raw_history
            and history.get("num_frames", 1) > 1):
        raise ValueError("Physical observation history currently supports direct action inference; generated-label inference would omit history")


def normalize_visual_memory_history_config(value: Any) -> dict[str, Any]:
    """Validate the model-owned observation history contract, independent of its source."""
    if not isinstance(value, Mapping):
        raise ValueError("visual_memory.history must be a mapping")
    if "include_proprio" in value:
        raise ValueError(
            "visual_memory.history.include_proprio has been removed; omit the field. "
            "Historical state tokens are unsupported; checkpoints trained with them are incompatible."
        )
    cfg = {
        "num_frames": 1,
        "interval_seconds": 1.0,
        "views": ["base"],
        "sampling": {"mode": TIMESTAMP_UNIFORM},
    }
    unknown = set(value) - set(cfg)
    if unknown:
        raise ValueError(f"visual_memory.history contains unsupported field(s): {sorted(unknown)}")
    cfg.update(value)
    explicit_sampling = "sampling" in value
    if explicit_sampling:
        sampling = cfg["sampling"]
        if sampling is None:
            sampling = {"mode": TIMESTAMP_UNIFORM}
        if isinstance(sampling, str):
            sampling = {"mode": sampling}
        if not isinstance(sampling, Mapping):
            raise ValueError("visual_memory.history.sampling must be a mapping or mode string")
        sampling = dict(sampling)
        misplaced = {"num_frames", "interval_seconds"}.intersection(sampling)
        if misplaced:
            raise ValueError(
                f"visual_memory.history.sampling must not repeat history fields: {sorted(misplaced)}"
            )
        sampling_payload = dict(sampling)
        sampling["interval_seconds"] = cfg["interval_seconds"]
        try:
            sampling = normalize_understander_sampling_config(sampling, num_frames=cfg["num_frames"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"visual_memory.history.sampling: {exc}") from exc
        # Keep the persisted selector compact while retaining non-default
        # navigation strategy parameters. The outer history fields remain the
        # canonical frame count and timestamp cadence.
        raw_sampling = dict(sampling_payload)
        raw_sampling["mode"] = str(sampling.mode).strip().lower()
        cfg["sampling"] = raw_sampling
        cfg["interval_seconds"] = float(sampling.interval_seconds)
    count = cfg["num_frames"]
    if isinstance(count, bool) or not isinstance(count, Integral) or count <= 0:
        raise ValueError("visual_memory.history.num_frames must be a positive integer")
    interval = cfg["interval_seconds"]
    if (
        isinstance(interval, bool)
        or not isinstance(interval, Real)
        or not math.isfinite(interval)
        or interval <= 0
    ):
        raise ValueError("visual_memory.history.interval_seconds must be a positive finite number")
    views = cfg["views"]
    if views != "all":
        if (
            not isinstance(views, list)
            or not views
            or any(not isinstance(view, str) or not view.strip() for view in views)
            or len(set(views)) != len(views)
        ):
            raise ValueError(
                "visual_memory.history.views must be 'all' or a nonempty unique list "
                "of nonempty camera names; names must match the input camera mapping"
            )
        cfg["views"] = list(views)
    cfg["num_frames"] = int(count)
    if not explicit_sampling:
        cfg.pop("sampling", None)
    return cfg


def resolve_visual_history_num_frames(config: Any, *, default: int | None = None) -> int:
    """Read model history; explicit defaults describe non-temporal image slots."""
    history = normalize_visual_memory_config(config).get("history")
    if history is None and default is None:
        raise ValueError("Temporal inputs require explicit model.visual_memory.history")
    count = history["num_frames"] if history is not None else default
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError("visual history frame count must be a positive integer")
    return int(count)


def validate_physical_history_config(config: Any) -> None:
    """Validate selectors for camera/proprio records without a Cartesian trajectory.

    Frame selectors count episode records; timestamp selection uses elapsed
    seconds. Both use the selected records' timestamps for temporal features.
    Joint positions cannot supply the XY path required by arc selectors.
    """
    config = normalize_visual_memory_config(config)
    history = config.get("history")
    if history is None:
        return
    if history["num_frames"] > 1 and config["type"] != "video_vit":
        raise ValueError("Physical observation history requires visual_memory.type=video_vit")
    if config["type"] == "video_vit" and config.get("output_mode", "current_only") != "current_only":
        raise ValueError("Physical observation history requires visual_memory.output_mode=current_only")
    pending = [history.get("sampling") or {"mode": TIMESTAMP_UNIFORM}]
    while pending:
        sampling = normalize_understander_sampling_config(
            pending.pop(), num_frames=history["num_frames"],
        )
        mode = sampling.mode.strip().lower()
        if mode in {ARC_EBBINGHAUS, ARC_EQFAR}:
            raise ValueError(
                f"Physical observation history sampling {mode!r} requires an aligned "
                "Cartesian XY trajectory; joint positions do not provide it"
            )
        if mode == WEIGHTED_MIXED:
            pending.extend(
                {key: value for key, value in choice.items() if key != "weight"}
                for choice in sampling.choices
            )


def validate_visual_history_views(config: Any, *, current_views, history_views=None) -> list[str]:
    """Resolve history names against current slots and the consumer's temporal streams."""
    history = normalize_visual_memory_config(config).get("history")
    if history is None:
        return []
    current = list(current_views)
    if (not current or len(set(current)) != len(current)
            or any(not isinstance(view, str) or not view.strip() for view in current)):
        raise ValueError("current camera views must be nonempty unique names")
    selected = list(current if history["views"] == "all" else history["views"])
    missing = set(selected).difference(current)
    if missing:
        raise ValueError(
            f"visual_memory.history.views {sorted(missing)} have no current image slot; "
            f"available views: {current}"
        )
    if history_views is not None:
        supported = list(history_views)
        unsupported = set(selected).difference(supported)
        if unsupported:
            raise ValueError(
                f"visual_memory.history.views {sorted(unsupported)} have no temporal input stream; "
                f"supported history views: {supported}"
            )
    return selected


def resolve_visual_memory_type(value: Any, *, default: str = DEFAULT_VISUAL_MEMORY_TYPE) -> str:
    if value is None:
        value = default
    if isinstance(value, Mapping):
        value = value.get("type", default)
    resolved = str(value).strip().lower()
    if resolved not in SUPPORTED_VISUAL_MEMORY_TYPES:
        raise ValueError(
            "visual_memory.type must be one of "
            f"{sorted(SUPPORTED_VISUAL_MEMORY_TYPES)}, "
            f"got {value!r}"
        )
    return resolved


def normalize_visual_memory_config(value: Any = None) -> dict[str, Any]:
    if value is None:
        cfg: dict[str, Any] = {"type": DEFAULT_VISUAL_MEMORY_TYPE}
    elif isinstance(value, str):
        cfg = {"type": value}
    elif isinstance(value, Mapping):
        cfg = dict(value)
    else:
        raise TypeError(
            "visual_memory must be None, a type string, or a mapping with a 'type' field; "
            f"got {type(value).__name__}"
        )

    cfg["type"] = resolve_visual_memory_type(cfg.get("type"))
    if "temporal_pos_embed" in cfg:
        position_mode = cfg["temporal_pos_embed"]
        if not isinstance(position_mode, str) or position_mode not in {
            "none", "disabled", "fixed_sinusoidal_zero_current", "fixed_sinusoidal_slot_zero_current"
        }:
            raise ValueError(f"Unsupported visual_memory.temporal_pos_embed={position_mode!r}")
    retired = {"include_proprio", "proprio_token_layout"}.intersection(cfg)
    if retired:
        raise ValueError(
            f"Historical proprioception is no longer supported; remove retired visual_memory fields: {sorted(retired)}. "
            "Checkpoints trained with historical state tokens are incompatible."
        )
    if "temporal_attn_mode" in cfg:
        mode = str(cfg["temporal_attn_mode"]).strip().lower()
        if mode not in SUPPORTED_TEMPORAL_ATTENTION_MODES:
            raise ValueError(f"Unsupported visual_memory.temporal_attn_mode={cfg['temporal_attn_mode']!r}")
        cfg["temporal_attn_mode"] = mode
    if "pose_dim" in cfg:
        pose_dim = cfg["pose_dim"]
        if isinstance(pose_dim, bool) or not isinstance(pose_dim, Integral) or pose_dim < 0:
            raise ValueError("visual_memory.pose_dim must be a non-negative integer")
        cfg["pose_dim"] = int(pose_dim)
    for field, allowed in (("temporal_weight_sharing", SUPPORTED_TEMPORAL_WEIGHT_SHARING),
                           ("temporal_placement", SUPPORTED_TEMPORAL_PLACEMENTS)):
        if field in cfg:
            value = str(cfg[field]).strip().lower()
            if value not in allowed:
                raise ValueError(f"Unsupported visual_memory.{field}={cfg[field]!r}")
            cfg[field] = value
    if (cfg.get("temporal_attn_mode", "joint_causal_replace") == "joint_causal_replace"
            and cfg.get("temporal_placement", "after_spatial") == "before_spatial"):
        raise ValueError("Replacement attention cannot also run before spatial attention")
    if "history" in cfg:
        history = normalize_visual_memory_history_config(cfg["history"])
        raw_history = str((history.get("sampling") or {}).get("mode", TIMESTAMP_UNIFORM)).strip().lower() == TIMESTAMP_UNIFORM
        if cfg["type"] != "video_vit" and raw_history and (
            history["num_frames"] > 1
        ):
            raise ValueError("Nontrivial visual_memory.history requires visual_memory.type=video_vit")
        cfg["history"] = history
    return cfg
