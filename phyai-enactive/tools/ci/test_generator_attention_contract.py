from __future__ import annotations

from types import SimpleNamespace

import pytest

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.generator_attention import (
    GeneratorAttentionContract,
    normalize_generator_visibility_mode,
)
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from enactive.modeling.models.common.model_catalog import (
    model_component_specs,
    model_generator_attention_capabilities,
)
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.tiny import EnactiveTinyConfig
from enactive.training.sft.model_wiring import validate_requested_generator_attention_contract


def test_pi_layout_roundtrips_canonical_checkpoint_fields() -> None:
    config = ActionFlowConfig(
        dit_config={
            "generator_cfg": {
                "generator_attention_layout": "match_understander",
            }
        }
    )

    serialized = config.to_dict()
    generator_cfg = serialized["dit_config"]["generator_cfg"]
    assert serialized["generator_attention_layout"] == "match_understander"
    assert generator_cfg["generator_attention_layout"] == "match_understander"
    assert "generator_attention_mode" not in generator_cfg


def test_flow_generator_has_only_canonical_layout() -> None:
    config = FlowmatchingGeneratorConfig(generator_attention_layout="full")

    assert config.generator_attention_layout == "full"
    assert not hasattr(config, "generator_attention_mode")
    assert "generator_attention_mode" not in config.to_dict()


def test_video_action_flow_visibility_roundtrip() -> None:
    config = VideoActionFlowConfig(
        generator_visibility_mode="condition_block_causal",
        generator_vision_frames_per_block=2,
        generator_action_tokens_per_block=3,
    )
    restored = VideoActionFlowConfig.from_dict(config.to_dict())
    assert restored.generator_attention_layout == "full"
    assert restored.generator_visibility_mode == "condition_block_causal"
    assert restored.generator_vision_frames_per_block == 2
    assert restored.generator_action_tokens_per_block == 3


def test_video_action_flow_rejects_unimplemented_matching_layout() -> None:
    with pytest.raises(ValueError, match="currently supports only"):
        VideoActionFlowConfig(generator_attention_layout="match_understander")


def test_config_rejects_attention_contract_for_unsupported_model() -> None:
    with pytest.raises(ValueError, match="generator_attention_layout.*unsupported"):
        EnactiveTinyConfig(generator_attention_layout="full")


def test_attention_config_mirrors_must_agree() -> None:
    with pytest.raises(ValueError, match="Conflicting top-level and generator attention layout"):
        ActionFlowConfig(generator_attention_layout="full", dit_config={
            "generator_cfg": {"generator_attention_layout": "match_understander"},
        })


@pytest.mark.parametrize("config_class", [ActionFlowConfig, FlowmatchingGeneratorConfig, VideoActionFlowConfig])
def test_old_attention_name_is_rejected(config_class) -> None:
    with pytest.raises(ValueError, match="generator_attention_mode"):
        config_class(generator_attention_mode="full")


def test_visibility_accepts_only_canonical_names() -> None:
    assert normalize_generator_visibility_mode("all_visible") == "all_visible"
    with pytest.raises(ValueError, match="generator_visibility_mode"):
        normalize_generator_visibility_mode("full")
    assert GeneratorAttentionContract("full", "all_visible").visibility_mode == "all_visible"


def test_model_owned_attention_capabilities_reject_unsupported_fields() -> None:
    with pytest.raises(ValueError, match="does not support generator_visibility_mode"):
        validate_requested_generator_attention_contract(
            SimpleNamespace(
                generator_core="action_flow",
                generator_attention_layout=None,
                generator_visibility_mode="all_visible",
            ),
            model_type="layerwise",
        )
    with pytest.raises(ValueError, match="does not support generator_attention_layout"):
        validate_requested_generator_attention_contract(
            SimpleNamespace(
                generator_attention_layout="full",
                generator_visibility_mode=None,
            ),
            model_type="conditioned",
        )


def test_video_action_flow_accepts_canonical_attention_contract() -> None:
    validate_requested_generator_attention_contract(
        SimpleNamespace(
            generator_core="video_action_flow",
            generator_attention_layout="full",
            generator_visibility_mode="world_action_cascade",
        ),
        model_type="layerwise",
    )


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_model_attention_capabilities_have_one_catalog_source(core) -> None:
    from enactive.modeling.models.layerwise.components import generator_core_spec
    model = {"model_type": "layerwise", "generator_core": core}
    capabilities = model_generator_attention_capabilities("layerwise", config=model)
    spec = next(item for item in model_component_specs(model) if item.name == "layerwise")
    properties = spec.property_dict()
    assert generator_core_spec(core).generator_attention == capabilities
    assert set(properties["supported_generator_attention_layouts"]) == capabilities.layouts
    assert set(properties["supported_generator_visibility_modes"]) == capabilities.visibility_modes


@pytest.mark.parametrize("config_class", [FlowmatchingGeneratorConfig, VideoActionFlowConfig])
@pytest.mark.parametrize("field,value", [
    ("mot_attn_implementation", "sdpa"), ("pi05_numerical_contract", "native"),
    ("openpi_pi05_dtype_contract", False), ("openpi_pi05_compute_dtype", "float32"),
])
def test_generator_configs_reject_retired_numerical_fields(config_class, field, value):
    with pytest.raises(ValueError, match=field):
        config_class(**{field: value})
    payload = {**config_class().to_dict(), field: value} if config_class is VideoActionFlowConfig else {field: value}
    with pytest.raises(ValueError, match=field):
        config_class.from_dict(payload)


def test_checkpoint_visibility_rejects_retired_full_alias():
    with pytest.raises(ValueError, match="generator_visibility_mode"):
        VideoActionFlowConfig.from_dict({**VideoActionFlowConfig().to_dict(), "generator_visibility_mode": "full"})
