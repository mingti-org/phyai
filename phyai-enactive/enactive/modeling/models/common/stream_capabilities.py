from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EnactiveStreamCapabilities:
    """Runtime capabilities exposed by an Enactive model's two streams."""

    uses_generator_images: bool = True
    understanding_prompt_sync_required: bool = False
    generator_sampling_keys: frozenset[str] = field(default_factory=frozenset)
    supports_understander_visibility_mask: bool = False
    supports_generator_label_context: bool = False
    supports_knowledge_insulation: bool = False
    supports_action_context_tokens: bool = False
    supports_lm_loss: bool = True
    supports_visual_memory: bool = False
    supports_observation_history: bool = False
    supports_geometry_memory: bool = False
    supports_cognitive_map: bool = False
    supports_history_action_tokens: bool = False
    supports_discrete_action_classifier: bool = False
    supports_action_sampling_postprocess: bool = False
    supports_action_prefix_conditioning: bool = False
    supports_action_prefix_guidance: bool = False
    supports_stateful_policy: bool = False
    rlt_features: bool = False

    def enabled_names(self) -> frozenset[str]:
        """Return the public capability names enabled by this model family."""

        enabled = {
            name
            for name, value in vars(self).items()
            if isinstance(value, bool) and value
        }
        enabled.update(f"generator_sampling:{key}" for key in self.generator_sampling_keys)
        return frozenset(enabled)

    def to_properties(self) -> tuple[tuple[str, Any], ...]:
        """Return deterministic, JSON-friendly capability metadata."""

        properties = []
        for name, value in vars(self).items():
            if isinstance(value, frozenset):
                value = tuple(sorted(value))
            properties.append((name, value))
        return tuple(properties)

    def filter_generator_sampling_kwargs(self, kwargs: dict[str, object] | None = None, **overrides) -> dict[str, object]:
        merged = dict(kwargs or {})
        merged.update(overrides)
        return {
            key: value
            for key, value in merged.items()
            if key in self.generator_sampling_keys and value is not None
        }


DEFAULT_STREAM_CAPABILITIES = EnactiveStreamCapabilities()
