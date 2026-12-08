from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import PreTrainedModel, PretrainedConfig

from enactive.modeling.models.common.registry import (
    infer_model_type_from_config_data,
    infer_model_type_from_path,
    load_enactive_model,
)
from enactive.modeling.models.common import registry as registry_module
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from enactive.modeling.models.layerwise.video_action_flow.model import _checkpoint_parameter_dtype
from enactive.modeling.models.generator.config import CausalVideoActionGeneratorConfig, GeneratorConfig
from enactive.modeling.models.conditioned.config import ConditionedConfig
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.generator_config import ActionFlowGeneratorConfig
from enactive.modeling.models.tiny import EnactiveTiny, EnactiveTinyConfig
from enactive.modeling.components.catalog import component_specs
from enactive.modeling.components.fast_tokenizer import (
    SUPPORTED_ACTION_TOKENIZER_TYPES,
    create_action_tokenizer,
)
from enactive.modeling.components.vlm import implemented_understander_backend_names
from enactive.core.config.composition import compose_model_config
from enactive.modeling.models.common.model_catalog import model_component_specs
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA
from enactive.training.sft.model_wiring import resolve_model_type


def _family_config(model_type: str, **overrides) -> dict:
    config = {"model_type": model_type}
    config.update(overrides)
    return config


def test_model_type_inference_requires_checkpoint_config(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="config.json"):
        infer_model_type_from_path(str(tmp_path))


def test_model_type_inference_rejects_unidentified_config() -> None:
    with pytest.raises(ValueError, match="does not identify"):
        infer_model_type_from_config_data({})


def test_model_type_inference_dispatches_directly_from_family_model_type() -> None:
    assert infer_model_type_from_config_data(_family_config("LAYERWISE", generator_core="action_flow")) == "layerwise"


@pytest.mark.parametrize(
    "config_data",
    [
        {"model_mode": "PI"},
        {"architectures": ["LayerwiseModel"]},
        {"model_family": "layerwise"},
        _family_config("enactive"),
        _family_config("unknown"),
        _family_config(""),
    ],
)
def test_model_type_inference_rejects_non_model_type_dispatch_hints(
    config_data: dict,
) -> None:
    with pytest.raises(ValueError):
        infer_model_type_from_config_data(config_data)


@pytest.mark.parametrize(
    "retired_type",
    ["pi", "cosmos3", "dual", "dreamzero", "layer_conditioned", "conditioned_action", "generator_owned"],
)
def test_retired_model_types_are_not_registered_or_loaded(retired_type: str) -> None:
    assert retired_type not in registry_module.registered_model_types()
    with pytest.raises(ValueError, match="migrate-model-type"):
        registry_module.resolve_enactive_model_class(retired_type)
    with pytest.raises(ValueError, match="migrate-model-type"):
        infer_model_type_from_config_data(_family_config(retired_type))
    from cli.core.model_scaffold import normalize_model_name

    with pytest.raises(ValueError, match="retired architecture identity"):
        normalize_model_name(retired_type)


def test_family_config_rejects_cross_family_identity() -> None:
    with pytest.raises(ValueError, match="requires model_type='tiny'"):
        EnactiveTinyConfig(model_type="conditioned")
    with pytest.raises(ValueError, match="requires model_type='tiny'"):
        EnactiveTinyConfig.from_dict(_family_config("conditioned"))


def test_family_config_from_dict_rejects_legacy_dispatch_hints() -> None:
    with pytest.raises(ValueError, match="does not identify"):
        EnactiveTinyConfig.from_dict({"architectures": ["EnactiveTiny"]})


@pytest.mark.parametrize(
    ("config_class", "model_family"),
    [
        (ActionFlowConfig, "layerwise"),
        (ConditionedConfig, "conditioned"),
        (GeneratorConfig, "generator"),
        (VideoActionFlowConfig, "layerwise"),
        (EnactiveTinyConfig, "tiny"),
    ],
)
def test_every_family_serializes_the_same_neutral_identity(config_class, model_family: str) -> None:
    raw = config_class().to_dict()
    serialized = json.dumps(raw).lower()
    assert raw["model_type"] == model_family
    assert "checkpoint_format" not in raw
    assert "checkpoint_version" not in raw
    assert "model_family" not in raw
    assert "architectures" not in raw
    assert "".join(("x", "nav")) not in serialized
    assert "enactive" not in serialized


def test_config_serialization_rejects_retired_product_branding() -> None:
    old_brand = "".join(("x", "nav"))
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        EnactiveTinyConfig(vlm_config={"description": old_brand}).to_dict()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dual_condition_source": "latent_tokens"},
        {"dreamzero_init_config": {}},
        {"cosmos3_vision_frames_per_block": 3},
        {"dit_config": {"generator_cfg": {"dual_action_core": "cross_attention_dit"}}},
        {"dit_config": {"generator_cfg": {"component_type": "dreamzero_generator"}}},
        {"policy_input": {"components": [{"component_type": "Cosmos3SequencePacker"}]}},
    ],
)
def test_config_construction_rejects_retired_fields_before_hf_kwargs_storage(kwargs) -> None:
    with pytest.raises(ValueError, match="Retired internal model"):
        EnactiveTinyConfig(**kwargs)


def test_conditioned_bridge_rejects_retired_stream_control_instead_of_defaulting() -> None:
    with pytest.raises(ValueError, match="Retired internal model field.*bridge_use_dual_stream"):
        ConditionedConfig(bridge_use_dual_stream=True)
    config = ConditionedConfig(bridge_use_two_stream=True)
    restored = ConditionedConfig.from_dict(config.to_dict())
    assert restored.bridge_use_two_stream is True


def test_config_loading_and_serialization_reject_nested_retired_structure() -> None:
    with pytest.raises(ValueError, match="Retired internal model identity"):
        GeneratorConfig.from_dict({
            "model_type": "generator",
            "generator_cfg": {"component_type": "dreamzero_generator"},
        })
    config = EnactiveTinyConfig()
    config.dit_config["generator_cfg"] = {"cosmos3_action_tokens_per_block": 4}
    with pytest.raises(ValueError, match="Retired internal model field"):
        config.to_dict()


def test_current_config_roundtrip_preserves_structure_and_physical_meaning() -> None:
    config = ActionFlowConfig(
        action_horizon=12,
        generator_attention_layout="full",
        operators={"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA},
        dit_config={"generator_cfg": {"residual_dropout": 0.125}},
        policy_input={"robot_type": "dual_arm", "dual_arm_joint_count": 14},
        source={"url": "https://huggingface.co/nvidia/Cosmos3-Nano"},
    )
    restored = ActionFlowConfig.from_dict(config.to_dict())
    assert restored.action_horizon == 12
    assert restored.dit_config["generator_cfg"]["action_horizon"] == 12
    assert restored.dit_config["generator_cfg"]["residual_dropout"] == 0.125
    assert restored.generator_attention_layout == "full"
    assert restored.operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    assert restored.policy_input == {"robot_type": "dual_arm", "dual_arm_joint_count": 14}
    assert restored.source == {"url": "https://huggingface.co/nvidia/Cosmos3-Nano"}
    assert restored.to_dict()["generator_core"] == "action_flow"


def test_action_generator_config_save_reload_preserves_nested_identity_and_values(tmp_path) -> None:
    config = ActionFlowGeneratorConfig(
        generator_cfg={"action_dim": 3, "action_horizon": 5, "residual_dropout": 0.125},
    )
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_type"] == "action_flow_generator"
    restored = ActionFlowGeneratorConfig.from_pretrained(tmp_path)
    assert restored.model_type == saved["model_type"]
    assert restored.generator_cfg.action_dim == 3
    assert restored.generator_cfg.action_horizon == 5
    assert restored.generator_cfg.residual_dropout == 0.125
    assert ActionFlowGeneratorConfig.from_dict(restored.to_dict()).to_dict() == restored.to_dict()

    saved["model_type"] = "generator"
    (tmp_path / "config.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="requires model_type='action_flow_generator'"):
        ActionFlowGeneratorConfig.from_pretrained(tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"understander_cfg": {"component_type": "DreamZeroUnderstander"}},
        {"generator_cfg": {"component_type": "dreamzero_generator"}},
        {"generator_cfg": {
            "component_type": "causal_video_action_generator",
            "config": {"dreamzero_init_config": {}},
        }},
    ],
)
def test_generator_construction_checks_explicit_component_mappings(kwargs) -> None:
    with pytest.raises(ValueError, match="Retired internal model"):
        GeneratorConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dreamzero_skip_weights": True},
        {"diffusion_model_cfg": {"cosmos3_vision_frames_per_block": 2}},
        {"text_encoder_cfg": {"component_type": "DreamZeroTextEncoder"}},
    ],
)
def test_generator_component_construction_checks_nested_structure(kwargs) -> None:
    with pytest.raises(ValueError, match="Retired internal model"):
        CausalVideoActionGeneratorConfig(**kwargs)


def test_generator_component_roundtrip_preserves_causal_structure() -> None:
    component = CausalVideoActionGeneratorConfig(
        action_horizon=24,
        action_dim=14,
        diffusion_model_cfg={
            "component_type": "causal_wan_model",
            "model_type": "ti2v",
            "concat_first_frame_latent": False,
            "frame_seqlen": 4,
            "num_action_per_block": 12,
            "eps": 0.125,
        },
        text_encoder_cfg={"component_type": "wan_text_encoder", "dim": 1024},
        image_encoder_cfg={"component_type": "wan_image_encoder", "clip_arch": "vit_l_14"},
        vae_cfg={"component_type": "wan_video_vae_38"},
    )
    restored_component = CausalVideoActionGeneratorConfig.from_dict(component.to_dict())
    assert restored_component.action_horizon == 24
    assert restored_component.action_dim == 14
    assert restored_component.diffusion_model_cfg == component.diffusion_model_cfg

    config = GeneratorConfig(
        action_horizon=24,
        action_dim=14,
        embodiment_tag="dual_arm",
        generator_cfg={
            "component_type": "causal_video_action_generator",
            "config": {
                "component_type": "causal_video_action_generator_config",
                **component.to_dict(),
            },
        },
    )
    restored = GeneratorConfig.from_dict(config.to_dict())
    assert restored.action_horizon == 24
    assert restored.action_dim == 14
    assert restored.embodiment_tag == "dual_arm"
    assert restored.generator_cfg["component_type"] == "causal_video_action_generator"
    assert restored.generator_cfg["config"]["component_type"] == "causal_video_action_generator_config"
    assert restored.generator_cfg["config"]["action_horizon"] == 24
    assert restored.generator_cfg["config"]["action_dim"] == 14
    assert restored.generator_cfg["config"]["diffusion_model_cfg"] == {
        **component.diffusion_model_cfg,
        "text_dim": 1024, "clip_dim": 1024, "in_dim": 48, "out_dim": 48,
        "num_frame_per_block": 1, "action_dim": 14,
    }
    assert restored.to_dict()["generator_cfg"] == config.to_dict()["generator_cfg"]

    component.diffusion_model_cfg["dreamzero_init_config"] = {}
    with pytest.raises(ValueError, match="Retired internal model field"):
        component.to_dict()


def test_config_serialization_drops_python_auto_mapping() -> None:
    raw = EnactiveTinyConfig(
        auto_map={"AutoConfig": "private.module.Config"},
        vlm_config={
            "model_class": "private.module.Model",
            "processor_class": "private.module.Processor",
            "source": "/private/source-vlm",
        },
    ).to_dict()
    assert "auto_map" not in raw
    assert "model_class" not in raw["vlm_config"]
    assert "processor_class" not in raw["vlm_config"]
    assert raw["vlm_config"]["source"] is None


def test_saved_checkpoint_config_is_neutral_portable_and_loadable(tmp_path) -> None:
    config = EnactiveTinyConfig(
        prompt_path=r"C:\private\repo\scripts\configs\prompts\policy.py",
        _name_or_path=r"C:\private\source-model",
        vlm_config={
            "model_path": r"C:\private\source-vlm",
            "vl_config": {"_name_or_path": "/private/source-vlm"},
        },
    )
    assert config.to_dict()["prompt_path"] == "policy.py"
    recipe = tmp_path / "source" / "policy.py"
    recipe.parent.mkdir()
    recipe.write_text(Path("scripts/configs/prompts/images_then_instruction.py").read_text())
    config.prompt_path = str(recipe)
    EnactiveTiny(config).save_pretrained(tmp_path)
    assert (tmp_path / "policy.py").read_bytes() == recipe.read_bytes()

    raw = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert infer_model_type_from_path(str(tmp_path)) == "tiny"
    assert raw["model_type"] == "tiny"
    assert "checkpoint_format" not in raw
    assert "checkpoint_version" not in raw
    assert "model_family" not in raw
    assert "architectures" not in raw
    assert raw["prompt_path"] == "policy.py"
    assert "model_path" not in raw["vlm_config"]
    assert "_name_or_path" not in json.dumps(raw)
    assert "enactive" not in json.dumps(raw).lower()

    loaded = load_enactive_model(str(tmp_path))
    assert isinstance(loaded, EnactiveTiny)
    loaded_with_info, loading_info = load_enactive_model(
        str(tmp_path),
        output_loading_info=True,
    )
    assert isinstance(loaded_with_info, EnactiveTiny)
    assert loading_info["missing_keys"] == []
    assert loading_info["unexpected_keys"] == []


def test_plain_model_save_does_not_import_optional_deepspeed(tmp_path, monkeypatch) -> None:
    import accelerate.utils.other as accelerate_other

    def fail_if_probed():
        raise AssertionError("plain model save must not probe optional DeepSpeed")

    original = accelerate_other.is_deepspeed_available
    monkeypatch.setattr(accelerate_other, "is_deepspeed_available", fail_if_probed)

    EnactiveTiny(EnactiveTinyConfig()).save_pretrained(tmp_path)

    assert accelerate_other.is_deepspeed_available is fail_if_probed
    monkeypatch.setattr(accelerate_other, "is_deepspeed_available", original)


def test_full_policy_loader_rejects_partial_or_unknown_model_weights(tmp_path) -> None:
    model = EnactiveTiny(EnactiveTinyConfig())
    model.save_pretrained(tmp_path)
    save_file({"obsolete.weight": torch.ones(1)}, tmp_path / "model.safetensors")

    with pytest.raises(RuntimeError, match=r"missing=.*generator\.gain"):
        load_enactive_model(str(tmp_path))


def test_full_policy_loader_cannot_opt_out_of_exact_tensor_restore(tmp_path) -> None:
    EnactiveTiny(EnactiveTinyConfig()).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="ignore_mismatched_sizes=True"):
        load_enactive_model(str(tmp_path), ignore_mismatched_sizes=True)


def test_video_action_flow_custom_loader_uses_shared_post_load_integrity_check() -> None:
    source = Path("enactive/modeling/models/layerwise/video_action_flow/model.py").read_text(encoding="utf-8")
    method = source[source.index("    def load_checkpoint(") : source.index("    def _load_vlm_weights(")]
    assert "validate_checkpoint_loading_info(" in method
    assert "vae_missing" not in method
    assert "requested_loading_info" in method
    assert "return model, loading_info" in method
    assert "ignore_mismatched_sizes=True is not supported" in method


def test_video_action_flow_auto_dtype_comes_from_checkpoint_not_compute_config() -> None:
    config = SimpleNamespace(dtype=None)
    state = {"generator.weight": torch.ones(2, dtype=torch.float32)}
    assert _checkpoint_parameter_dtype(config, state, fallback=torch.bfloat16) is torch.float32

    config.dtype = "bfloat16"
    state = {}
    assert _checkpoint_parameter_dtype(config, state, fallback=torch.float16) is torch.bfloat16


def test_training_wiring_requires_explicit_model_type_when_checkpoint_is_missing(tmp_path) -> None:
    args = SimpleNamespace(model_type=None, model_name_or_path=str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="model_type is required"):
        resolve_model_type(args)


def test_dynamic_model_package_cannot_bypass_common_policy_loader(monkeypatch) -> None:
    class BareTransformersModel(PreTrainedModel):
        config_class = PretrainedConfig

    monkeypatch.setattr(registry_module, "model_target", lambda _mode: None)
    monkeypatch.setattr(
        registry_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(MODEL_CLASS=BareTransformersModel),
    )

    with pytest.raises(ValueError, match="EnactiveBase subclass"):
        registry_module.resolve_enactive_model_class("custom_policy")


def test_component_catalog_ids_are_unique_and_scopes_match_config_keys() -> None:
    specs = component_specs()
    assert len({component.id for component in specs}) == len(specs)
    for component in specs:
        if component.config_key is not None:
            assert component.config_key.startswith(f"{component.config_scope}.")


def test_action_tokenizer_catalog_matches_runtime_factory() -> None:
    specs = component_specs(kind="action_tokenizer", config_scope="runtime")
    assert {component.name for component in specs} == set(SUPPORTED_ACTION_TOKENIZER_TYPES)
    for component in specs:
        tokenizer = create_action_tokenizer(
            component.name,
            action_dim=4,
            K_hist=2,
            H_fut=2,
        )
        assert tokenizer.tokenizer_type() == component.name


def test_vlm_backend_catalog_uses_backend_kind_not_stream_role() -> None:
    specs = component_specs(kind="vlm_backend", config_scope="model")
    assert {component.name for component in specs} == set(implemented_understander_backend_names())
    assert "understander" not in {component.kind for component in component_specs()}


def test_runtime_component_cannot_be_written_into_model_yaml() -> None:
    with pytest.raises(ValueError, match="config_scope='runtime'"):
        compose_model_config(
            {"model": {"model_type": "layerwise", "generator_core": "action_flow"}},
            selections={"action_tokenizer": "pi_fast"},
        )


def test_every_declared_model_component_composes_without_name_routing() -> None:
    checked: set[tuple[str, str]] = set()
    for model in model_component_specs():
        for component in component_specs():
            if component.kind == "model":
                continue
            if component.config_scope not in {"family", "model"}:
                continue
            if component.compatible_model_modes and model.name not in component.compatible_model_modes:
                continue
            if component.requires - model.provides:
                continue
            base = {"model_type": model.name}
            if model.name == "layerwise":
                base["generator_core"] = "action_flow"
            compose_model_config(
                {"model": base}, selections={component.kind: component.name},
            )
            checked.add((model.name, component.id))

    assert {name for name, _component in checked} == {
        model.name for model in model_component_specs()
    }
