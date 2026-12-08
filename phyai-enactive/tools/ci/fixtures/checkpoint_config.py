"""Minimal portable layerwise action-flow configuration for checkpoint tests."""

from enactive.modeling.models.common.model_catalog import model_operator_spec


def action_flow_checkpoint_config() -> dict:
    return {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "operators": model_operator_spec("layerwise", "action_flow").default_selections(),
    }
