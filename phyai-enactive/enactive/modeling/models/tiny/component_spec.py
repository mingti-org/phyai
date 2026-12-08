from __future__ import annotations

from enactive.modeling.components.spec import ComponentSpec
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities


CAPABILITIES = EnactiveStreamCapabilities(
    uses_generator_images=False,
    supports_lm_loss=False,
)

COMPONENT_SPEC = ComponentSpec(
    kind="model",
    name="tiny",
    summary="Deterministic CPU policy for installation and CI smoke tests.",
    status="demo",
    compatible_model_modes=frozenset({"tiny"}),
    provides=CAPABILITIES.enabled_names(),
    config_key="model.model_type",
    config_value="tiny",
    properties=CAPABILITIES.to_properties(),
    source="enactive.modeling.models.tiny.model:EnactiveTiny",
)
