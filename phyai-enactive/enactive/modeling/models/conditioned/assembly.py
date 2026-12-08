from __future__ import annotations

from dataclasses import dataclass
import math


CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT = "cross_attention_dit"
CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT = "joint_attention_dit"

CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS = "latent_tokens"
CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES = "understander_hidden_states"

CONDITIONED_CONDITION_PROJECTOR_IDENTITY = "identity"
CONDITIONED_CONDITION_PROJECTOR_MLP = "mlp"
CONDITIONED_CONDITION_PROJECTOR_QFORMER = "qformer"

CONDITIONED_ACTION_CORES = frozenset(
    {
        CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
        CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    }
)
_CONDITION_SOURCES = frozenset(
    {
        CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
        CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    }
)
_CONDITION_PROJECTORS = frozenset(
    {
        CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
        CONDITIONED_CONDITION_PROJECTOR_MLP,
        CONDITIONED_CONDITION_PROJECTOR_QFORMER,
    }
)


def _normalize_axis(value: str | None, *, default: str, choices: frozenset[str], field: str) -> str:
    normalized = str(value or default).strip().lower()
    if normalized not in choices:
        raise ValueError(f"{field} must be one of {sorted(choices)}, got {value!r}")
    return normalized


def normalize_conditioned_action_core(value: str | None) -> str:
    return _normalize_axis(
        value,
        default=CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
        choices=CONDITIONED_ACTION_CORES,
        field="conditioned_action_core",
    )


def normalize_conditioned_condition_source(value: str | None) -> str:
    return _normalize_axis(
        value,
        default=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        choices=_CONDITION_SOURCES,
        field="conditioned_condition_source",
    )


def normalize_conditioned_condition_projector(value: str | None) -> str:
    return _normalize_axis(
        value,
        default=CONDITIONED_CONDITION_PROJECTOR_QFORMER,
        choices=_CONDITION_PROJECTORS,
        field="conditioned_condition_projector",
    )


def validate_conditioned_guidance_scale(action_core: str, cfg_scale: float | None) -> None:
    """Reject guidance overrides for cores that do not compute an unconditional branch."""
    if cfg_scale is None:
        return
    try:
        scale = float(cfg_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("cfg_scale must be a finite number") from exc
    if not math.isfinite(scale):
        raise ValueError("cfg_scale must be a finite number")
    if (
        action_core == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT
        and scale != 1.0
    ):
        raise ValueError("joint_attention_dit does not support classifier-free guidance; cfg_scale must be 1")


@dataclass(frozen=True)
class ConditionedAssembly:
    action_core: str
    condition_source: str
    condition_projector: str

    @property
    def uses_condition_bridge(self) -> bool:
        return self.condition_projector != CONDITIONED_CONDITION_PROJECTOR_IDENTITY

    @property
    def consumes_generator_images(self) -> bool:
        return self.action_core == CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT

    @property
    def default_relative_pose_input(self) -> bool:
        return self.consumes_generator_images

    @property
    def requires_latent_tokens(self) -> bool:
        return self.condition_source == CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS

    @property
    def supports_action_prefix_conditioning(self) -> bool:
        return self.action_core == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT

    @property
    def has_fixed_action_horizon(self) -> bool:
        return self.action_core == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT

    def to_config_dict(self) -> dict[str, str]:
        return {
            "conditioned_action_core": self.action_core,
            "conditioned_condition_source": self.condition_source,
            "conditioned_condition_projector": self.condition_projector,
        }


def resolve_conditioned_assembly(
    *,
    action_core: str | None = None,
    condition_source: str | None = None,
    condition_projector: str | None = None,
) -> ConditionedAssembly:
    return ConditionedAssembly(
        action_core=normalize_conditioned_action_core(action_core),
        condition_source=normalize_conditioned_condition_source(condition_source),
        condition_projector=normalize_conditioned_condition_projector(condition_projector),
    )


__all__ = [
    "CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT",
    "CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT",
    "CONDITIONED_ACTION_CORES",
    "CONDITIONED_CONDITION_PROJECTOR_IDENTITY",
    "CONDITIONED_CONDITION_PROJECTOR_MLP",
    "CONDITIONED_CONDITION_PROJECTOR_QFORMER",
    "CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS",
    "CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES",
    "ConditionedAssembly",
    "normalize_conditioned_action_core",
    "normalize_conditioned_condition_projector",
    "normalize_conditioned_condition_source",
    "validate_conditioned_guidance_scale",
    "resolve_conditioned_assembly",
]
