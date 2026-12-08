"""The Generator exposes consumed settings and rejects inert configuration."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from enactive.modeling.models.generator.backbone_config import CausalVideoActionGeneratorConfig
from enactive.modeling.models.generator.init_export import retarget_generator_init_config


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name",
    [
        "qformer_cfg", "vl_self_attention_cfg", "use_vlln", "add_pos_embed",
        "model_dtype", "input_embedding_dim", "und_embedding_dim", "hidden_size",
        "max_seq_len", "num_timestep_buckets", "load_pretrained_det_decode_layer_path",
        "detection_coeff", "freeze_decode_layer", "expand_batch", "repa_coeff", "repa_layer",
        "action_loss_embodiment_ids", "understander_features_projector_cfg", "max_action_dim",
        "max_state_dim", "num_inference_timestep",
    ],
)
def test_unused_or_misspelled_native_settings_fail_at_config_boundary(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        CausalVideoActionGeneratorConfig(**{name: None})


@pytest.mark.parametrize(
    "path", sorted((ROOT / "scripts/configs/models").glob("enactive_generator__*.yaml")),
    ids=lambda path: path.stem,
)
def test_generator_presets_use_declared_settings_and_roundtrip(path: Path, tmp_path: Path) -> None:
    model = yaml.safe_load(path.read_text())["model"]
    spec = retarget_generator_init_config(model["generator_init_config"], action_dim=model["action_dim"], action_horizon=24)
    config = spec["generator_cfg"]["config"]
    config.pop("component_type")
    original = CausalVideoActionGeneratorConfig(**config)
    original.save_pretrained(tmp_path)
    restored = CausalVideoActionGeneratorConfig.from_pretrained(tmp_path)
    for name, value in config.items():
        assert getattr(restored, name) == value


def test_external_import_discards_inert_source_subgraphs_before_target_resolution() -> None:
    from enactive.modeling.models.common.component_factory import build_component
    from enactive.modeling.models.generator.component_registry import register_generator_component_types
    from tools.dreamzero.checkpoint_import import _convert_source_component_specs

    source = {
        "_target_": "upstream.WANPolicyHeadConfig",
        "qformer_cfg": {"_target_": "unused.QFormer"},
        "vl_self_attention_cfg": {"_target_": "unused.SelfAttentionTransformer"},
        "max_state_dim": 64,
        "action_dim": 8,
        "num_frames": 9,
        "diffusion_model_cfg": {"_target_": "upstream.CausalWanModel", "max_state_dim": 10},
    }
    register_generator_component_types()
    converted = _convert_source_component_specs(source)
    config = build_component(converted)
    assert config.action_dim == 8
    assert config.num_frames == 9
    assert config.diffusion_model_cfg["max_state_dim"] == 10
    assert not {"qformer_cfg", "vl_self_attention_cfg", "max_state_dim"} & config.to_dict().keys()


def test_generator_configuration_preserves_conditioned_attention_options() -> None:
    from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig

    config = FlowmatchingGeneratorConfig(vl_self_attention_cfg={"num_layers": 2}, use_vlln=True)
    assert config.vl_self_attention_cfg["num_layers"] == 2
    assert config.use_vlln is True
