"""Explicit configuration for high-level navigation policy providers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from enactive.core.common.config_loading import (
    dataclass_from_mapping,
    pop_mapping,
)
from enactive.runtime.inference.common.high_policy_config import (
    read_high_policy_yaml,
    validate_high_policy_keys,
    validate_responses_endpoint,
)
from enactive.runtime.inference.common.openai_responses import ResponsesClientConfig as CodexClientConfig
from enactive.runtime.inference.navigation.high_policy.registry import (
    high_policy_supports_segment_scheduler,
    registered_high_policy_modes,
)


def _environment_mapping(config_type: type, prefix: str) -> dict[str, Any]:
    """Translate canonical field names; validation belongs to the dataclasses."""
    payload: dict[str, Any] = {}
    annotations = get_type_hints(config_type)
    for item in fields(config_type):
        annotation = annotations[item.name]
        key = f"{prefix}{item.name.upper()}"
        if is_dataclass(annotation):
            nested = _environment_mapping(annotation, key + "_")
            if nested:
                payload[item.name] = nested
        elif key in os.environ:
            value = os.environ[key]
            payload[item.name] = value if annotation is str else yaml.safe_load(value)
    return payload


def _positive(config: Any, *names: str) -> None:
    for name in names:
        if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError(f"{name} must be positive")


def _nonnegative(config: Any, *names: str) -> None:
    for name in names:
        if not math.isfinite(getattr(config, name)) or getattr(config, name) < 0:
            raise ValueError(f"{name} must be non-negative")


def _choice(value: str, field: str, allowed: set[str]) -> str:
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise ValueError(f"{field} must be one of: {', '.join(sorted(allowed))}")
    return normalized


_INSTRUCTION_STYLES = {"mrr_instruction", "instruction", "vlm_instruction"}
_SUBGOAL_STYLES = {"mrr_subgoal", "subgoal", "route"}


@dataclass(frozen=True)
class CodexAgentConfig:
    max_images: int = 13
    timeout_s: float = 180.0
    model: str = ""
    reasoning_effort: str = "medium"
    max_output_tokens: int = 1536
    max_tool_rounds: int = 4
    max_retries: int = 2
    retry_backoff_s: float = 1.0
    stop_min_confidence: float = 0.85
    response_path: str = ""
    strict: bool = False
    failure_cooldown_calls: int = 2
    fallback_ttl_calls: int = 2
    persistent_notebook: str = ""

    def __post_init__(self) -> None:
        _positive(self, "max_images", "timeout_s", "max_output_tokens", "max_tool_rounds")
        _nonnegative(self, "max_retries", "retry_backoff_s", "failure_cooldown_calls", "fallback_ttl_calls")
        if not 0 <= self.stop_min_confidence <= 1:
            raise ValueError("stop_min_confidence must be between 0 and 1")


@dataclass(frozen=True)
class LingBotMapConfig:
    enabled: bool = True
    model_path: str = ""
    global_max_frames: int = 256
    persistent_kv: bool = True
    image_size: int = 518
    patch_size: int | None = None
    model_max_frame_num: int = 1024
    num_scale_frames: int = 4
    keyframe_interval: int = 1
    use_sdpa: bool = True
    unproject_world_points: bool = True
    debug_max_points: int = 200000

    def __post_init__(self) -> None:
        _positive(
            self,
            "global_max_frames",
            "image_size",
            "model_max_frame_num",
            "num_scale_frames",
            "keyframe_interval",
            "debug_max_points",
        )
        if self.patch_size is not None:
            _positive(self, "patch_size")
            if self.image_size % self.patch_size:
                raise ValueError("image_size must be divisible by patch_size")

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], *, source: str) -> LingBotMapConfig:
        data = dict(payload)
        if "map_scope" in data:
            raise ValueError(f"{source}.map_scope is derived from reconstruction; remove it")
        if "max_frames" in data:
            legacy_capacity = data.pop("max_frames")
            if type(legacy_capacity) is not int or legacy_capacity <= 0 or "model_max_frame_num" in data:
                raise ValueError(f"{source}.max_frames must be replaced by model_max_frame_num")
            data["model_max_frame_num"] = max(1024, legacy_capacity + 16)
        return dataclass_from_mapping(cls, data, source=source)


@dataclass(frozen=True)
class MRRConfig:
    blacklist_enabled: bool = False
    blacklist_gt_delta_m: float = 0.20
    blacklist_radius_m: float = 0.8
    lingbot_to_enactive_mode: str = "identity"
    require_lingbot: bool = True
    render_spacing_m: float = 0.5
    render_max_poses: int = 6
    render_max_points: int = 250000
    render_min_valid_ratio: float = 0.08
    render_min_confidence: float = 0.0
    render_point_radius_px: int = 3
    render_prune_similarity_threshold: float = 0.96
    render_prune_backend: str = "auto"
    render_prune_model: str = ""
    render_prune_device: str = "cpu"
    path_evidence_mode: str = "real_rgb"
    real_rgb_evidence_frames: int = 3
    render_up_mode: str = "height_axis"
    max_candidates: int = 5
    allow_directional_fallback: bool = False
    align_lingbot_to_enactive: bool = True
    align_min_motion_m: float = 0.20
    align_max_rmse_m: float = 0.75
    scale_lingbot_to_depth: bool = False
    scale_depth_percentile: float = 80.0
    scale_min: float = 0.5
    scale_max: float = 6.0
    lingbot_ground_axes: tuple[int, int] = (0, 2)
    lingbot_height_axis: int = 1
    force_candidate: str = ""
    mllm_provider: str = "codex"
    codex_response_path: str = ""
    codex_strict: bool = True
    codex_responses_enabled: bool = True
    codex_exec_enabled: bool = False
    codex_timeout_s: float = 180.0
    codex_model: str = ""
    codex_reasoning_effort: str = "low"
    codex_max_images: int = 16
    codex_images_per_path: int = 0
    codex_max_output_tokens: int = 768
    lingbot: LingBotMapConfig = field(default_factory=LingBotMapConfig)

    def __post_init__(self) -> None:
        axes = (*self.lingbot_ground_axes, self.lingbot_height_axis)
        if len(axes) != 3 or any(type(axis) is not int for axis in axes) or set(axes) != {0, 1, 2}:
            raise ValueError("lingbot_ground_axes and lingbot_height_axis must form a permutation of (0, 1, 2)")
        choices = {
            "lingbot_to_enactive_mode": {"identity", "identity_flip_y", "swap_xy", "swap_xy_negate_y"},
            "render_prune_backend": {"auto", "clip", "siglip", "transformers", "lowres", "fallback_lowres"},
            "path_evidence_mode": {"real_rgb", "rgb", "observed_rgb", "observed", "virtual_camera", "synthetic", "rendered"},
            "render_up_mode": {"height_axis", "extrinsic", "lingbot", "pose"},
            "mllm_provider": {"", "heuristic", "rule", "rules", "codex", "online_codex"},
        }
        for name, allowed in choices.items():
            object.__setattr__(self, name, _choice(getattr(self, name), name, allowed))
        _positive(
            self, "render_spacing_m", "render_max_poses", "render_max_points", "max_candidates",
            "real_rgb_evidence_frames", "codex_timeout_s", "codex_max_images", "codex_max_output_tokens",
            "scale_min", "scale_max",
        )
        _nonnegative(
            self, "blacklist_gt_delta_m", "blacklist_radius_m", "render_point_radius_px", "render_min_confidence",
            "align_min_motion_m", "align_max_rmse_m", "codex_images_per_path",
        )
        for name in ("render_min_valid_ratio", "render_prune_similarity_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= self.scale_depth_percentile <= 100 or self.scale_min > self.scale_max:
            raise ValueError("scale_depth_percentile must be in [0, 100] and scale_min must not exceed scale_max")


@dataclass(frozen=True)
class HighPolicyConfig:
    mode: str = "off"
    strict: bool = True
    scheduler: str = "env_steps"
    every_n_env_steps: int = 20
    every_n_act_calls: int = 1
    segment_max_action_calls: int = 20
    segment_stagnation_action_calls: int = 3
    min_recent_frames: int = 1
    instruction_mode: str = "replace"
    prompt_target_mode: str | None = None
    prompt_style: str = "mrr_instruction"
    codex_client: CodexClientConfig = field(default_factory=CodexClientConfig)
    codex_agent: CodexAgentConfig = field(default_factory=CodexAgentConfig)
    mrr: MRRConfig = field(default_factory=MRRConfig)

    def __post_init__(self) -> None:
        if self.mode not in {"off", *registered_high_policy_modes()}:
            raise ValueError(f"Unknown high-policy provider: {self.mode!r}")
        if self.scheduler not in {"env_steps", "act_calls", "segment"}:
            raise ValueError("scheduler must be one of: env_steps, act_calls, segment")
        if self.scheduler == "segment" and not high_policy_supports_segment_scheduler(self.mode):
            raise ValueError("scheduler=segment requires a provider with segment capability")
        validate_responses_endpoint(self.codex_client, field="codex_client")
        instruction = _choice(
            self.instruction_mode, "instruction_mode",
            {"replace", "vlm_instruction", "append", "concat", "summary", "context", "hint"},
        )
        style = _choice(self.prompt_style, "prompt_style", _INSTRUCTION_STYLES | _SUBGOAL_STYLES | {"planner_hint", "hint"})
        instruction_only = style in _INSTRUCTION_STYLES
        allowed_targets = {"hint_only", "text_only"} if instruction_only else {"full", "no_target", "hint_only", "text_only"}
        target = self.prompt_target_mode
        if target is None:
            target = "hint_only" if instruction_only else "full"
        target = _choice(target, f"prompt_target_mode for {style}", allowed_targets)
        object.__setattr__(self, "instruction_mode", instruction)
        object.__setattr__(self, "prompt_style", style)
        object.__setattr__(self, "prompt_target_mode", target)
        _positive(
            self,
            "every_n_env_steps",
            "every_n_act_calls",
            "segment_max_action_calls",
            "min_recent_frames",
        )
        _nonnegative(self, "segment_stagnation_action_calls")

    @classmethod
    def from_mapping(
        cls,
        payload: dict[str, Any],
        *,
        source: str = "navigation high-policy config",
        provider_override: str | None = None,
    ) -> "HighPolicyConfig":
        validate_high_policy_keys(payload, source=source)
        data = dict(payload)
        configured_provider = str(data.pop("provider", "")).strip().lower()
        if not configured_provider:
            raise ValueError(f"{source}.provider is required")
        if "mode" in data:
            raise ValueError(f"{source}.mode is not supported; use the top-level provider field")
        provider_sections = set(registered_high_policy_modes())
        providers = {"off", *provider_sections}
        if configured_provider not in providers:
            raise ValueError(f"{source}.provider must be one of: {', '.join(sorted(providers))}")
        override = str(provider_override or "").strip().lower()
        if override and override not in {"off", configured_provider}:
            raise ValueError(
                f"High-policy override {override!r} does not match configured provider "
                f"{configured_provider!r}; only the same provider or 'off' is allowed"
            )

        present_sections = provider_sections.intersection(data)
        inactive_sections = present_sections - {configured_provider}
        if configured_provider == "off" and "codex_client" in data:
            inactive_sections.add("codex_client")
        if inactive_sections:
            raise ValueError(
                f"{source} contains sections for inactive providers: {', '.join(sorted(inactive_sections))}"
            )

        client_payload = pop_mapping(data, "codex_client", source=source)
        if "api_key" in client_payload:
            raise ValueError(f"{source}.codex_client.api_key must come from auth or the environment, not YAML")
        agent_payload = pop_mapping(data, "codex_agent", source=source)
        mrr_payload = pop_mapping(data, "mrr", source=source)
        lingbot_payload = pop_mapping(mrr_payload, "lingbot", source=f"{source}.mrr")
        if "lingbot_ground_axes" in mrr_payload:
            axes = mrr_payload["lingbot_ground_axes"]
            if not isinstance(axes, (list, tuple)):
                raise ValueError(f"{source}.mrr.lingbot_ground_axes must be a pair of integers")
            mrr_payload["lingbot_ground_axes"] = tuple(axes)

        data["mode"] = configured_provider
        data.setdefault(
            "scheduler",
            "segment" if high_policy_supports_segment_scheduler(configured_provider) else "env_steps",
        )
        data["codex_client"] = dataclass_from_mapping(
            CodexClientConfig,
            client_payload,
            source=f"{source}.codex_client",
        )
        data["codex_agent"] = dataclass_from_mapping(
            CodexAgentConfig,
            agent_payload,
            source=f"{source}.codex_agent",
        )
        mrr_payload["lingbot"] = LingBotMapConfig.from_mapping(
            lingbot_payload,
            source=f"{source}.mrr.lingbot",
        )
        data["mrr"] = dataclass_from_mapping(
            MRRConfig,
            mrr_payload,
            source=f"{source}.mrr",
        )
        config = dataclass_from_mapping(cls, data, source=source)
        if override == "off" or configured_provider == "off":
            return replace(config, mode="off", scheduler="env_steps")
        return config

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        provider_override: str | None = None,
    ) -> "HighPolicyConfig":
        source = str(Path(path).expanduser())
        return cls.from_mapping(
            read_high_policy_yaml(path, label="navigation high-policy"),
            source=source,
            provider_override=provider_override,
        )

    @classmethod
    def from_env(cls) -> "HighPolicyConfig":
        config_path = os.getenv("ENACTIVE_SIM_HIGH_POLICY_CONFIG", "").strip()
        payload = read_high_policy_yaml(config_path, label="navigation high-policy") if config_path else {"provider": "off"}
        overrides = _environment_mapping(cls, "ENACTIVE_SIM_HIGH_POLICY_")
        if "mode" in overrides:
            raise ValueError("Use ENACTIVE_SIM_HIGH_POLICY to select the provider")
        for legacy in ("max_frames", "map_scope"):
            key = f"ENACTIVE_SIM_HIGH_POLICY_MRR_LINGBOT_{legacy.upper()}"
            if key in os.environ:
                overrides.setdefault("mrr", {}).setdefault("lingbot", {})[legacy] = yaml.safe_load(os.environ[key])

        def merge(target, updates):
            for name, value in updates.items():
                if isinstance(value, dict):
                    merge(target.setdefault(name, {}), value)
                else:
                    target[name] = value

        merge(payload, overrides)
        provider = os.getenv("ENACTIVE_SIM_HIGH_POLICY", "").strip()
        if not config_path and provider:
            payload["provider"] = provider
        config = cls.from_mapping(
            payload,
            source=config_path or "navigation high-policy environment",
            provider_override=provider if config_path else None,
        )
        api_key = os.getenv("ENACTIVE_SIM_HIGH_POLICY_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
        return replace(config, codex_client=replace(config.codex_client, api_key=api_key)) if api_key else config


__all__ = [
    "CodexAgentConfig",
    "CodexClientConfig",
    "HighPolicyConfig",
    "LingBotMapConfig",
    "MRRConfig",
]
