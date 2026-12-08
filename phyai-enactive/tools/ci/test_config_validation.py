from __future__ import annotations

import json

import re
from itertools import product
from pathlib import Path

import pytest
import yaml

from cli.app import run as run_cli
from cli.core.validation import checks_payload, data_config_checks
from enactive.core.config.accelerate_materialization import (
    materialize_accelerate_config_for_model,
    model_fsdp_wrap_classes,
    preferred_accelerate_backend_for_training,
)
from enactive.core.config.naming import model_config_filename_errors
from enactive.core.config.composition import model_composition_errors, model_source_composition_errors, resolved_model_type, validate_model_composition
from enactive.core.config.validation import (
    MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS,
    validate_config_bundle,
    validate_data_config,
)
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
)
from enactive.data.vla import (
    normalize_dataset_config,
    resolve_trajectory_representation_from_config,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "scripts/configs/models").glob("*.yaml")), ids=lambda path: path.name)
def test_repository_model_templates_have_supported_compositions(path):
    config = yaml.safe_load(path.read_text())
    errors = model_source_composition_errors(config)
    assert not errors, f"{path.relative_to(REPO_ROOT)}: {'; '.join(errors)}"


@pytest.mark.parametrize("model,field", [
    ({"model_type": "layerwise", "generator_core": "action_flow", "rlt": {"input_dim": 32}}, "rlt.input_dim"),
    ({"model_type": "conditioned", "bridge_config": {"vlm_hidden_dim": 32}}, "bridge_config.vlm_hidden_dim"),
    ({"model_type": "conditioned", "inject_rel_pose_generator": False}, "inject_rel_pose_generator"),
    ({"model_type": "layerwise", "generator_core": "video_action_flow", "inject_rel_pose_generator": False}, "inject_rel_pose_generator"),
    ({"model_type": "layerwise", "generator_core": "action_flow", "compute_dtype": "bfloat16"}, "compute_dtype"),
    ({"model_type": "generator", "compute_dtype": "bfloat16"}, "compute_dtype"),
    ({"model_type": "layerwise", "generator_core": "action_flow", "vlm_config": {"backend": "qwen3_vl"}}, "vlm_config.backend"),
    ({"model_type": "layerwise", "generator_core": "action_flow", "vlm_config": '{"backend": "qwen3_vl"}'}, "vlm_config.backend"),
    ({"model_type": "layerwise", "generator_core": "action_flow", "visual_memory": {"history": {
        "sampling": {"mode": "weighted_mixed", "choices": [{"mode": "latest", "weight": 1, "debug": {}}]},
    }}}, "debug"),
])
def test_checkpoint_fields_are_rejected_by_model_yaml_gates_only(model, field):
    from enactive.training.sft.cli_config import flatten_config_mapping

    assert not model_composition_errors(model)
    assert any(field in issue.message for issue in validate_config_bundle(model_config={"model": model}).errors)
    with pytest.raises(ValueError, match=re.escape(field)):
        flatten_config_mapping(model, scope="model")


@pytest.mark.parametrize("core,field,value", [
    ("action_flow", "inject_rel_pose_generator", True),
    ("video_action_flow", "compute_dtype", "bfloat16"),
])
def test_model_yaml_keeps_fields_on_their_layerwise_core(core, field, value):
    from enactive.training.sft.cli_config import flatten_config_mapping, model_yaml_fields

    model = {"model_type": "layerwise", "generator_core": core, field: value}
    assert validate_config_bundle(model_config={"model": model}).ok
    assert flatten_config_mapping({"model": model}, scope="model")[field] == value
    assert field in model_yaml_fields("layerwise", core)


@pytest.mark.parametrize("field,value", [("compute_dtype", "bfloat16"), ("embodiment_tag", "oxe_droid")])
def test_generator_model_source_rejects_nested_compute_and_embodiment_overrides(field, value, capsys):
    preset = "generator-wan2-2-ti2v-5b-umt5-large-clip-vit-l-14-droid"
    assert run_cli([
        "--repo", str(REPO_ROOT), "model", "compose", preset, "--json",
        "--set", f"model.generator_init_config.{field}={value}",
    ]) == 2
    assert f"generator_init_config.{field}" in capsys.readouterr().out


@pytest.mark.parametrize("action_core,pose_enabled", [("cross_attention_dit", True), ("joint_attention_dit", False)])
def test_conditioned_navigation_source_checks_the_assembly_pose_default(action_core, pose_enabled):
    model = {
        "model_type": "conditioned", "conditioned_action_core": action_core,
        "visual_memory": {"history": {"num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}}},
    }
    data = {"action_horizon": 16, "datasets": [
        {"adapter": "habitat_discrete_pose", "path": "datasets/vln", "navigation_task": "vln"},
    ]}
    report = validate_config_bundle(model_config=model, data_config=data, repo=REPO_ROOT)
    assert bool(report.errors) is pose_enabled
    assert all(issue.location == "model.inject_rel_pose_generator" for issue in report.errors)


@pytest.mark.parametrize("options,legacy,canonical", [
    ({"visual_memory_type": "video_vit"}, "visual_memory_type", "visual_memory.type"),
    ({"visual_memory": {"type": "video_vit", "pose_dim": 4}, "video_vit_pose_dim": 0},
     "video_vit_pose_dim", "visual_memory.pose_dim"),
    ({"cognitive_map_enabled": True}, "cognitive_map_enabled", "cognitive_map.enabled"),
    ({"cognitive_map": {"type": "slot_mlp", "num_slots": 8}, "cognitive_map_num_slots": 4},
     "cognitive_map_num_slots", "cognitive_map.num_slots"),
    ({"cognitive_map": '{"type": "slot_mlp", "freeze_landmark_vit": false}'},
     "cognitive_map.freeze_landmark_vit", "cognitive_map.freeze_visual_vit"),
])
def test_model_memory_aliases_are_rejected_only_at_source_gates(options, legacy, canonical):
    from enactive.training.sft.cli_config import flatten_config_mapping

    model = {"model_type": "layerwise", "generator_core": "action_flow", **options}
    assert not model_composition_errors(model)
    for source in (model, {"model": model}):
        report = validate_config_bundle(repo=REPO_ROOT, model_config=source)
        assert any(
            issue.code == "model.source_field"
            and f"model.{legacy}" in issue.message
            and f"model.{canonical}" in issue.message
            for issue in report.errors
        )
        with pytest.raises(ValueError, match=re.escape(f"model.{canonical}")):
            flatten_config_mapping(source, scope="model")


@pytest.mark.parametrize("setting,canonical", [
    ("visual_memory_type=native", "model.visual_memory.type"),
    ("video-vit-pose-dim=0", "model.visual_memory.pose_dim"),
    ("cognitive_map_num_slots=4", "model.cognitive_map.num_slots"),
    ("model.cognitive_map.freeze_landmark_vit=false", "model.cognitive_map.freeze_visual_vit"),
])
def test_model_compose_requires_canonical_memory_overrides(setting, canonical, capsys):
    command = ["--repo", str(REPO_ROOT), "model", "compose", "default", "--cognitive-map", "slot_mlp", "--json"]
    assert run_cli([*command, "--set", setting]) == 2
    assert canonical in capsys.readouterr().out
    _, value = setting.split("=", 1)
    assert run_cli([*command, "--set", f"{canonical}={value}"]) == 0
    payload = json.loads(capsys.readouterr().out)
    _, owner, field = canonical.split(".")
    assert payload["config"]["model"][owner][field] == yaml.safe_load(value)


def test_model_compose_cannot_hide_flat_aliases_with_component_selection(tmp_path, capsys):
    source = tmp_path / "legacy.yaml"
    source.write_text(yaml.safe_dump({"model": {
        "model_type": "layerwise", "generator_core": "action_flow",
        "visual_memory_type": "video_vit", "cognitive_map_enabled": True,
    }}))
    assert run_cli([
        "--repo", str(REPO_ROOT), "model", "compose", str(source),
        "--visual-memory", "native", "--cognitive-map", "slot_mlp", "--json",
    ]) == 2
    message = capsys.readouterr().out
    assert "model.visual_memory.type" in message and "model.cognitive_map.enabled" in message


def test_saved_cognitive_map_keeps_legacy_aliases_readable(tmp_path):
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    config_path = tmp_path / "config.json"
    payload = ActionFlowConfig().to_dict()
    payload.pop("cognitive_map")
    payload["cognitive_map_enabled"] = True
    config_path.write_text(json.dumps(payload))
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    assert restored.cognitive_map["type"] == "slot_mlp"

    payload["cognitive_map"] = {"type": "slot_mlp", "freeze_landmark_vit": False}
    config_path.write_text(json.dumps(payload))
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    assert restored.cognitive_map["freeze_visual_vit"] is False


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("temporal_mode", ["joint_causal", "joint_causal_replace"])
def test_layerwise_component_product_accepts_memory_on_each_core_and_backend(core, backend, temporal_mode):
    for visual, state, memory, geometry, cognitive, classifier in product(
        ["native", "video_vit"], ["gen", "und", "both"], ["none", "ttt"],
        ["none", "vggt_omega"], ["none", "slot_mlp"], [False, True],
    ):
        model = {
            "model_type": "layerwise", "generator_core": core, "understander_backend": backend,
            "visual_memory": {"type": visual, "temporal_attn_mode": temporal_mode},
            "state_input_mode": state, "generator_memory": {"type": memory},
            "geometry_memory": {"type": geometry}, "cognitive_map": {"type": cognitive},
            "discrete_action_classifier_enabled": classifier,
        }
        assert not model_composition_errors(model), model


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def test_memory_compositions_have_canonical_repository_filenames(core, backend):
    model = {
        "model_type": "layerwise", "generator_core": core, "understander_backend": backend,
        "understander_vit_enabled": True, "visual_memory": {"type": "native"},
        "state_input_mode": "both", "generator_memory": {"type": "ttt"},
    }
    variant = "action_native_both_state" if core == "action_flow" else "video_action_omni_2p2"
    filename = f"enactive_layerwise__{backend}_{variant}_memory_ttt.yaml"
    assert not model_config_filename_errors(filename, model)
    assert "generator-memory slot mismatches YAML" in model_config_filename_errors(
        filename.replace("_memory_ttt", ""), model,
    )


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def test_physical_history_composes_with_each_layerwise_core_and_backend(core, backend):
    for frames in [1, 3]:
        model = {
            "model_type": "layerwise", "generator_core": core, "understander_backend": backend,
            "visual_memory": {"type": "video_vit", "output_mode": "current_only", "history": {
                "num_frames": frames, "sampling": {"mode": "timestamp"},
                "views": "all",
            }},
        }
        assert not model_composition_errors(model), model


@pytest.mark.parametrize("sampling,memory_type,output_mode,error", [
    ({"mode": "frame_ebbinghaus", "k": 0}, "video_vit", "current_only", None),
    ({"mode": "frame_ebbinghaus", "k": 3}, "video_vit", "current_only", None),
    ({"mode": "replan_sparse", "stride": 2}, "video_vit", "current_only", None),
    ({"mode": "arc_eqfar"}, "video_vit", "current_only", "Cartesian XY"),
    ({"mode": "arc_ebbinghaus"}, "video_vit", "current_only", "Cartesian XY"),
    ({"mode": "latest"}, "native", "current_only", "type=video_vit"),
    ({"mode": "latest"}, "video_vit", "full_tokens", "output_mode=current_only"),
], ids=["uniform", "ebbinghaus", "stride", "arc-distance", "arc-ebbinghaus", "native", "full-tokens"])
def test_joint_position_bundle_validates_the_physical_history_consumer(tmp_path, sampling, memory_type, output_mode, error):
    model = _load("scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml")
    model["model"]["visual_memory"] = {
        "type": memory_type, "output_mode": output_mode,
        "history": {"num_frames": 4, "views": "all", "sampling": sampling},
    }
    # These are valid model configurations; physical data supplies the narrower contract.
    model_report = validate_config_bundle(model_config=model, repo=REPO_ROOT)
    assert model_report.ok, model_report.errors
    report = validate_config_bundle(
        model_config=model,
        data_config=_load("scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml"),
        repo=REPO_ROOT,
    )
    if error is None:
        assert report.ok, report.errors
    else:
        assert not report.ok
        assert any(
            issue.code == "model.visual_memory"
            and issue.location == "model.visual_memory.history"
            and error in issue.message
            for issue in report.errors
        ), report.errors


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("visual", ["native", "video_vit"])
@pytest.mark.parametrize("state", ["gen", "und", "both"])
def test_understander_visual_and_state_product_requires_a_real_state_destination(backend, visual, state):
    errors = model_composition_errors({
        "model_type": "understander", "understander_backend": backend,
        "visual_memory": {"type": visual}, "state_input_mode": state,
    })
    if state == "und":
        assert not errors
    else:
        assert any(f"state_input:{state}" in error for error in errors)


def test_compose_applies_explicit_temporal_override_before_validating(tmp_path, capsys):
    output = tmp_path / "gemma-memory.yaml"
    command = [
        "--repo", str(REPO_ROOT), "model", "compose", "default",
        "--vlm-backend", "gemma3", "--generator-memory", "ttt",
        "--visual-memory", "video_vit", "--output", str(output),
        "--set", "model.visual_memory.temporal_placement=before_spatial",
    ]
    assert run_cli(command) == 2
    assert not output.exists()
    capsys.readouterr()
    assert run_cli(command + ["--set", "model.visual_memory.temporal_attn_mode=joint_causal"]) == 0
    model = yaml.safe_load(output.read_text())["model"]
    assert model["understander_backend"] == "gemma3"
    assert model["generator_memory"]["type"] == "ttt"
    assert model["visual_memory"]["temporal_attn_mode"] == "joint_causal"
    assert not model_composition_errors(model)


@pytest.mark.parametrize("family,core,options", [
    (family, None, {field: value})
    for family in ("conditioned", "generator", "understander")
    for field, value in (
        ("geometry_memory", {"type": "vggt_omega"}),
        ("cognitive_map", {"type": "slot_mlp"}),
        ("visual_memory", {"type": "video_vit"}),
        ("discrete_action_classifier_enabled", True),
        ("discrete_action_classifier", True),
        ("rlt", {}), ("latent_action", {"enabled": True}),
        ("action_factorization", {"enabled": True}),
    )
    if not (family == "understander" and field == "visual_memory")
] + [
    ("layerwise", "action_flow", {"latent_action": {"enabled": True}}),
    ("layerwise", "action_flow", {"action_factorization": {"enabled": True}}),
    ("layerwise", "video_action_flow", {"rlt": {}}),
    ("layerwise", "action_flow", {"generator_attention_layout": "causal", "generator_memory": {"type": "ttt"}}),
    ("layerwise", "action_flow", {"visual_memory": {"type": "video_vit", "temporal_attn_mode": "joint_causal_replace", "temporal_placement": "before_spatial"}}),
    ("layerwise", "action_flow", {"understander_backend": "paligemma", "visual_memory": {"type": "video_vit", "temporal_attn_mode": "joint_causal", "output_mode": "full_tokens", "history": {"num_frames": 3}}}),
])
def test_unsupported_compositions_fail_in_validator_and_config(family, core, options):
    from enactive.modeling.models.common.model_catalog import model_config_target
    from importlib import import_module

    model = {"model_type": family, **options}
    if core is not None:
        model["generator_core"] = core
    assert model_composition_errors(model)
    with pytest.raises(ValueError):
        validate_model_composition(model)
    assert not validate_config_bundle(model_config={"model": {**model, "model_name_or_path": "unused"}}).ok
    module, name = model_config_target(family).split(":")
    with pytest.raises(ValueError):
        getattr(import_module(module), name)(**model)


@pytest.mark.parametrize("backend", ["paligemma", "paligemma2", "gemma3"])
def test_composer_selects_supported_sequence_attention_and_merges_history(backend):
    from enactive.core.config.composition import compose_model_config
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.model_wiring import build_visual_memory_config
    from enactive.core.config.visual_memory import visual_memory_config_from_model

    model = {"model_type": "layerwise", "generator_core": "action_flow", "understander_backend": backend,
             "visual_memory": {"history": {"num_frames": 3}}}
    composed = compose_model_config({"model": model}, selections={"visual_memory": "video_vit"})["model"]
    validate_model_composition(composed)
    resolved = visual_memory_config_from_model(composed)
    assert resolved["type"] == "video_vit" and resolved["temporal_attn_mode"] == "joint_causal_replace"
    args = ModelArguments(**composed)
    actual = build_visual_memory_config(args)
    assert actual["history"] == resolved["history"]
    assert actual["temporal_attn_mode"] == resolved["temporal_attn_mode"]


def test_changed_checkpoint_and_runtime_memory_are_checked_before_allocation():
    import torch
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.conditioned.model import ConditionedModel

    config = ConditionedConfig()
    config.cognitive_map = {"type": "slot_mlp"}
    with pytest.raises(ValueError, match="cognitive_map"):
        ConditionedModel(config)
    config.cognitive_map = {"type": "none", "enabled": False}
    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.config = config
    with pytest.raises(ValueError, match="cognitive_map"):
        model.set_cognitive_map_config({"type": "slot_mlp"})
    assert config.cognitive_map == {"type": "none", "enabled": False}
    assert not hasattr(model, "cognitive_map")


@pytest.mark.parametrize("options,field", [
    ({"dit_config": {"generator_cfg": "invalid"}}, "generator_cfg"),
    ({"conditioned_action_core": "joint_attention_dit", "dit_config": {"generator_cfg": {"cfg_scale": []}}}, "cfg_scale"),
])
def test_conditioned_malformed_nested_contract_is_a_structural_error(options, field):
    from enactive.modeling.models.conditioned.config import ConditionedConfig

    errors = model_composition_errors({"model_type": "conditioned", **options})
    assert any(field in error for error in errors)
    with pytest.raises(ValueError, match=field):
        ConditionedConfig(**options)


def test_composition_accepts_registered_extension_without_builtin_family_list(tmp_path, monkeypatch):
    import enactive.modeling.models
    from cli.core.model_scaffold import create_model_scaffold
    from enactive.core.config.composition import selected_components

    create_model_scaffold(tmp_path, "composition_probe")
    monkeypatch.setattr(enactive.modeling.models, "__path__", [*enactive.modeling.models.__path__, str(tmp_path / "enactive/modeling/models")])
    validate_model_composition({"model_type": "composition_probe"})
    assert selected_components({"model_type": "composition_probe"})["action_head"] == ["custom"]


@pytest.mark.parametrize("model", [
    {"gr00t_checkpoint": "source/gr00t", "depth_anything_checkpoint": "source/depth"},
    {"component_type": "goal_conditioned_flow_generator"},
])
def test_model_configs_do_not_infer_policy_identity_from_component_assets(model):
    with pytest.raises(ValueError, match="model_type"):
        resolved_model_type({"model": model})
    report = validate_config_bundle(model_config={"model": model}, repo=REPO_ROOT)
    assert any(issue.code == "model.structure" for issue in report.errors)


def test_retired_generator_component_has_no_model_preset():
    from cli.core.presets import PresetResolver

    name = "enactive_conditioned__gr00t_depth_anything_dinov2_generator.yaml"
    assert not (REPO_ROOT / "scripts/configs/models" / name).exists()
    presets = yaml.safe_load((REPO_ROOT / "cli/presets/models.yaml").read_text())
    retired = {"dual-generator", "dual-gr00t-depth-anything-dinov2-generator", "conditioned-gr00t-depth-anything-dinov2-generator"}
    assert not retired.intersection(presets.get("aliases", {}))
    assert not retired.intersection(presets.get("entries", {}))
    full = PresetResolver(REPO_ROOT).resolve("models", "conditioned-qwen3-vl-cross-attention-dit")
    config = yaml.safe_load(full.path.read_text())
    assert resolved_model_type(config) == "conditioned"
    assert not validate_config_bundle(model_config=config, repo=REPO_ROOT).errors


def test_joint_preset_guidance_validation_and_config_round_trip(tmp_path):
    from cli.core.presets import PresetResolver
    from enactive.modeling.models.conditioned.config import ConditionedConfig

    preset = PresetResolver(REPO_ROOT).resolve("models", "conditioned-qwen3-vl-joint-attention-dit")
    payload = yaml.safe_load(preset.path.read_text())
    assert not validate_config_bundle(model_config=payload, repo=REPO_ROOT).errors
    config = ConditionedConfig(**payload["model"])
    assert config.dit_config["generator_cfg"]["cfg_scale"] == 1.0
    config.save_pretrained(tmp_path)
    restored = ConditionedConfig.from_pretrained(tmp_path)
    assert restored.dit_config["generator_cfg"]["cfg_scale"] == 1.0
    for value in (None, 1, 2, 9):
        payload["model"]["dit_config"] = {"generator_cfg": {"cfg_scale": value}}
        report = validate_config_bundle(model_config=payload, repo=REPO_ROOT)
        if value is None or value == 1:
            assert not report.errors
            assert ConditionedConfig(**payload["model"]).dit_config["generator_cfg"]["cfg_scale"] == 1.0
        else:
            assert any("does not support classifier-free guidance" in issue.message for issue in report.errors)
            with pytest.raises(ValueError, match="does not support classifier-free guidance"):
                ConditionedConfig(**payload["model"])


@pytest.mark.parametrize("field", ["generator_attention_mode", "visual_memory_history"])
def test_model_config_rejects_removed_aliases(field):
    from enactive.training.sft.args import ModelArguments
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    with pytest.raises(TypeError):
        ModelArguments(**{field: "unused"})
    with pytest.raises(ValueError, match=field):
        ActionFlowConfig(**{field: "unused"})
    report = validate_config_bundle(repo=REPO_ROOT, model_config={"model": {
        "model_type": "layerwise", "generator_core": "action_flow", field: "unused",
    }})
    assert any(field in issue.message for issue in report.errors)


def test_observation_history_cli_group_uses_one_checkpoint_contract():
    import json

    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.model_wiring import build_visual_memory_config

    assert "history" not in build_visual_memory_config(ModelArguments())
    history = {"num_frames": 6, "interval_seconds": 1.0, "views": ["left_wrist", "base"]}
    memory = build_visual_memory_config(ModelArguments(
        visual_memory_type="video_vit", video_vit_temporal_attn_mode="same_patch",
        video_vit_temporal_weight_sharing="shared", video_vit_temporal_placement="before_spatial",
        video_vit_pose_dim=0,
        visual_memory=json.dumps({"type": "video_vit", "history": history}),
    ))
    assert memory["history"] == history
    assert memory["temporal_weight_sharing"] == "shared"
    assert memory["temporal_placement"] == "before_spatial"
    assert memory["pose_dim"] == 0
    config = ActionFlowConfig(visual_memory=memory)
    restored = ActionFlowConfig.from_dict(config.to_dict())
    assert restored.visual_memory == memory
    with pytest.raises(ValueError, match="mapping"):
        build_visual_memory_config(ModelArguments(visual_memory='{"type": "video_vit", "history": true}'))


@pytest.mark.parametrize("history,mode,memory_type,generator_core,valid", [
    ({"num_frames": 3}, "same_patch", "video_vit", "action_flow", True),
    ({"num_frames": 3}, "same_patch", "native", "action_flow", False),
    ({"num_frames": 3}, "same_patch", "video_vit", "video_action_flow", True),
    ({"num_frames": 3}, "pi_mem", "video_vit", "action_flow", False),
    ({"num_frames": 3}, "separable", "video_vit", "action_flow", False),
    ({"num_frames": 3, "interval_seconds": 0}, "same_patch", "video_vit", "action_flow", False),
    (True, "same_patch", "video_vit", "action_flow", False),
])
def test_history_bundle_validation_rejects_unsupported_contracts(history, mode, memory_type, generator_core, valid):
    report = validate_config_bundle(repo=REPO_ROOT, model_config={"model": {
        "model_type": "layerwise", "generator_core": generator_core,
        "visual_memory": {"type": memory_type, "temporal_attn_mode": mode, "history": history},
    }})
    errors = [issue for issue in report.errors if issue.code == "model.visual_memory"]
    assert bool(errors) is not valid
    assert report.ok is valid, report.errors

CONFIG_ROOT = REPO_ROOT / "scripts/configs"
RLT_POLICY = CONFIG_ROOT / "models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
CONFIG_SCOPE_SUFFIXES = {
    Path("models"): ".yaml",
    Path("data"): ".yaml",
    Path("runtime"): ".yaml",
    Path("runtime/accelerate"): ".yaml",
    Path("high_policy"): ".yaml",
    Path("robots"): ".yaml",
    Path("simulators"): ".yaml",
    Path("prompts"): ".py",
    Path("dagger"): ".yaml",
    Path("rl"): ".yaml",
}
LOWER_SNAKE_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
SCOPED_SNAKE_RE = re.compile(
    r"^[a-z0-9]+(?:_[a-z0-9]+)*__[a-z0-9]+(?:_[a-z0-9]+)*$"
)
DATA_CONFIG_NAME_RE = re.compile(
    r"^[a-z0-9]+(?:_[a-z0-9]+)*__"
    r"[a-z0-9]+(?:(?:_|\+)[a-z0-9]+)*__h(?P<horizon>[1-9]\d*)$"
)
DAGGER_CONFIG_NAME_RE = re.compile(
    r"^[a-z0-9]+(?:_[a-z0-9]+)+$"
)
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
HORIZON_TOKEN_RE = re.compile(r"(?:^|[_-])h\d+(?:[_-]|$)")
TOPOLOGY_TOKEN_RE = re.compile(r"(?:^|[_-])g\d+(?:[_-]|$)")
DISTRIBUTED_TOPOLOGY_TOKEN_RE = re.compile(
    r"(?:^|[_-])g(?:[2-9]|[1-9]\d+)(?:[_-]|$)"
)
TEMPORARY_RUN_TOKEN_RE = re.compile(
    r"(?:^|[_-])(?:run\d+|\d+epochs?|b\d+|ga\d+)(?:[_-]|$)"
)
NON_SEMANTIC_IDENTITY_TOKEN_RE = re.compile(
    r"(?:^|[_-])(?:glx|gzq|yrj|xnav)(?:[_-]|$)", re.IGNORECASE
)


def _load(relative_path: str) -> dict:
    return yaml.safe_load((REPO_ROOT / relative_path).read_text(encoding="utf-8"))


def _canonical_model_preset_name(model_stem: str) -> str:
    name = model_stem.removeprefix("enactive_").replace("__", "-").replace("_", "-")
    return name.replace("-gen-state", "-gen").replace("-und-state", "-und")


def test_repository_config_tree_has_only_documented_scopes_and_extensions() -> None:
    offenders = []
    for relative_directory, suffix in CONFIG_SCOPE_SUFFIXES.items():
        directory = CONFIG_ROOT / relative_directory
        if not directory.is_dir():
            offenders.append((str(relative_directory), "documented scope is missing"))
            continue
        if not any(directory.glob(f"*{suffix}")):
            offenders.append((str(relative_directory), f"contains no {suffix} configs"))

    allowed_directories = set(CONFIG_SCOPE_SUFFIXES)
    for path in sorted(CONFIG_ROOT.rglob("*")):
        relative_path = path.relative_to(CONFIG_ROOT)
        if "__pycache__" in relative_path.parts:
            continue
        if path.is_symlink():
            offenders.append((str(relative_path), "config assets cannot be symlinks"))
            continue
        if path.is_dir():
            if relative_path not in allowed_directories:
                offenders.append((str(relative_path), "undocumented config directory"))
            continue

        expected_suffix = CONFIG_SCOPE_SUFFIXES.get(relative_path.parent)
        if expected_suffix is None:
            offenders.append((str(relative_path), "file is outside a documented scope"))
        elif path.suffix != expected_suffix:
            offenders.append(
                (
                    str(relative_path),
                    f"expected {expected_suffix} in {relative_path.parent}",
                )
            )
        if NON_SEMANTIC_IDENTITY_TOKEN_RE.search(path.stem):
            offenders.append(
                (str(relative_path), "filename contains a person/branch/repository label")
            )

    assert not offenders, offenders


def test_smoke_data_config_has_one_validation_result() -> None:
    relative_path = "scripts/configs/data/smoke__tiny_navigation__h4.yaml"
    config = _load(relative_path)

    report = validate_data_config(config, repo=REPO_ROOT, strict_paths=True)
    checks = data_config_checks(REPO_ROOT / relative_path, REPO_ROOT, strict_paths=True)

    assert report.ok
    assert checks_payload(checks)["ok"]


def test_navigation_pi_accepts_the_task_neutral_rtc_runtime_field() -> None:
    model = _load("scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml")
    data = _load("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml")
    runtime = _load(
        "scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml"
    )
    runtime["runtime"]["rtc_training_max_delay_steps"] = 4

    report = validate_config_bundle(
        model_config=model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )

    assert not report.errors, report.errors


@pytest.mark.parametrize(
    "field",
    (
        "pi0_use_training_rtc",
        "rtc_train_max_delay",
        "rtc_train_delay_sampling",
        "rtc_training_delay_sampling",
    ),
)
def test_runtime_rejects_retired_rtc_fields(field: str) -> None:
    model = _load("scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml")
    data = _load("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml")
    runtime = _load(
        "scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml"
    )
    runtime["runtime"][field] = "uniform"

    report = validate_config_bundle(
        model_config=model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )

    assert any(
        issue.code == "runtime.retired_field"
        and issue.location == f"runtime.{field}"
        for issue in report.errors
    )


def test_conditioned_model_rejects_retired_rtc_sampling_field() -> None:
    model = _load(
        "scripts/configs/models/enactive_conditioned__qwen3_vl_joint_attention_dit.yaml"
    )
    model["model"]["rtc_training_delay_sampling"] = "uniform"
    data = _load("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml")
    runtime = _load("scripts/configs/runtime/vla__joint_attention_dit_posttrain.yaml")

    report = validate_config_bundle(
        model_config=model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )

    assert any(
        issue.code == "model.retired_field"
        and issue.location == "model.rtc_training_delay_sampling"
        for issue in report.errors
    )


def test_conditioned_rtc_requires_the_structurally_compatible_generator() -> None:
    data = _load("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml")
    runtime = _load("scripts/configs/runtime/vla__joint_attention_dit_posttrain.yaml")
    joint_model = _load(
        "scripts/configs/models/enactive_conditioned__qwen3_vl_joint_attention_dit.yaml"
    )
    joint_model["model"]["visual_memory"] = {"history": {
        "num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"},
    }}
    compatible = validate_config_bundle(
        model_config=joint_model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )
    assert not compatible.errors, compatible.errors

    cross_attention_model = _load(
        "scripts/configs/models/enactive_conditioned__qwen3_vl_cross_attention_dit.yaml"
    )
    incompatible = validate_config_bundle(
        model_config=cross_attention_model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )
    assert any(
        issue.code == "runtime.missing_capability"
        and "action-prefix conditioning" in issue.message
        for issue in incompatible.errors
    )


def test_production_data_config_rejects_retired_top_level_sample_kind() -> None:
    config = {
        "sample_kind": "trajectory",
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
            }
        ],
    }

    report = validate_data_config(config, repo=REPO_ROOT)

    assert not report.ok
    assert any(issue.code == "data.retired_sample_kind" for issue in report.errors)


def test_production_data_config_requires_entry_adapter() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [{"path": "datasets/example"}],
    }

    report = validate_data_config(config, repo=REPO_ROOT)

    assert not report.ok
    assert any(issue.code == "data.source" for issue in report.errors)


@pytest.mark.parametrize(
    ("location", "field"),
    [
        ("top", "shufle"),
        ("source", "sample_fracton"),
    ],
)
def test_data_config_rejects_unknown_fields(location: str, field: str) -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
            }
        ],
    }
    target = config if location == "top" else config["datasets"][0]
    target[field] = True

    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(field in issue.message for issue in report.errors)
    with pytest.raises(ValueError, match=field):
        normalize_dataset_config(config)


def test_data_max_steps_is_owned_by_runtime() -> None:
    config = {
        "action_horizon": 16,
        "max_steps": 100,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
            }
        ],
    }

    report = validate_data_config(config, repo=REPO_ROOT)

    assert any(
        issue.code == "data.responsibility_boundary"
        and issue.location == "data.max_steps"
        for issue in report.errors
    )


def test_data_batch_memory_budget_is_not_a_data_contract() -> None:
    config = {
        "action_horizon": 16,
        "batch_memory_budget": {"vqa": 1},
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
            }
        ],
    }

    report = validate_data_config(config, repo=REPO_ROOT)

    assert any(
        issue.code == "data.responsibility_boundary"
        and issue.location == "data.batch_memory_budget"
        for issue in report.errors
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("understander_image_resolution", "garbage"),
        ("understander_multiview", {"view_order": ["front", "typo"]}),
        ("understander_multiview", {"view_order": ["front", "front"]}),
        ("vqa", {"max_imags": 0}),
        ("fixture", "smoke"),
    ],
)
def test_data_config_rejects_invalid_nested_semantic_options(field: str, value) -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "smoke_navigation",
                "path": "enactive/evaluation/diagnostics/fixtures/smoke",
            }
        ],
        field: value,
    }

    report = validate_data_config(config, repo=REPO_ROOT, strict_paths=True)

    assert not report.ok
    assert any(issue.location.startswith(f"data.{field}") for issue in report.errors)


def test_sampling_mode_defaults_to_exhaustive_and_rejects_retired_weighted() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/r2r",
            },
        ],
    }

    assert validate_data_config(config, repo=REPO_ROOT).ok
    config["sampling"] = {"mode": "exhaustive"}
    assert validate_data_config(config, repo=REPO_ROOT).ok

    config["sampling"] = {"mode": "weighted"}
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.sampling" for issue in report.errors)


def test_exhaustive_sampling_rejects_source_weight_and_legacy_aliases() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/r2r",
                "sampling_weight": 1.0,
            }
        ],
    }

    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.source" for issue in report.errors)

    config["datasets"][0].pop("sampling_weight")
    config["datasets"][0]["weight"] = 1.0
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.source" for issue in report.errors)


def test_sample_fraction_accepts_fixed_subsets_and_rejects_invalid_values() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "continuous_pose",
                "path": "datasets/m7",
                "sample_fraction": 0.5,
            }
        ],
    }

    assert validate_data_config(config, repo=REPO_ROOT).ok

    for invalid in (0, -0.1, 1.1, float("inf"), True, "0.5"):
        config["datasets"][0]["sample_fraction"] = invalid
        report = validate_data_config(config, repo=REPO_ROOT)
        assert any(issue.code == "data.sample_fraction" for issue in report.errors)


def test_runtime_rejects_data_owned_action_horizon() -> None:
    report = validate_config_bundle(
        runtime_config={"runtime": {"action_horizon": 50}},
        repo=REPO_ROOT,
    )

    assert any(
        issue.code == "runtime.responsibility_boundary"
        and issue.location == "runtime.action_horizon"
        and "data config" in issue.message
        for issue in report.errors
    )


def test_model_rejects_action_horizon_at_every_nesting_level() -> None:
    for payload, location in (
        ({"action_horizon": 16}, "model.action_horizon"),
        (
            {"generator_init_config": {"generator_cfg": {"action_horizon": 16}}},
            "model.generator_init_config.generator_cfg.action_horizon",
        ),
    ):
        report = validate_config_bundle(
            model_config={
                "model": {
                    "model_type": "layerwise", "generator_core": "action_flow",

                    **payload,
                }
            },
            repo=REPO_ROOT,
        )
        assert any(
            issue.code == "model.responsibility_boundary"
            and issue.location == location
            for issue in report.errors
        )


def test_model_rejects_training_runtime_loss_fields() -> None:
    report = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise",
                "generator_core": "action_flow",

                "enable_relative_aux_abs_loss": False,
            }
        },
        repo=REPO_ROOT,
    )

    assert any(
        issue.code == "model.responsibility_boundary"
        and issue.location == "model.enable_relative_aux_abs_loss"
        and "runtime config" in issue.message
        for issue in report.errors
    )


def test_repository_model_configs_do_not_own_training_runtime_fields() -> None:
    offenders = []
    for path in sorted((REPO_ROOT / "scripts/configs/models").glob("*.yaml")):
        model = (yaml.safe_load(path.read_text()) or {}).get("model") or {}
        forbidden = sorted(MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS.intersection(model))
        if forbidden:
            offenders.append((path.name, forbidden))

    assert not offenders, offenders


def test_repository_model_configs_do_not_own_action_horizon() -> None:
    def contains_action_horizon(value) -> bool:
        if isinstance(value, dict):
            return "action_horizon" in value or any(
                contains_action_horizon(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(contains_action_horizon(child) for child in value)
        return False

    field_offenders = []
    name_offenders = []
    for path in sorted((REPO_ROOT / "scripts/configs/models").glob("*.yaml")):
        if contains_action_horizon(_load(str(path.relative_to(REPO_ROOT)))):
            field_offenders.append(path.name)
        if not SCOPED_SNAKE_RE.fullmatch(path.stem):
            name_offenders.append(path.name)
        elif (
            HORIZON_TOKEN_RE.search(path.stem)
            or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(path.stem)
            or TEMPORARY_RUN_TOKEN_RE.search(path.stem)
        ):
            name_offenders.append(path.name)

    model_presets = _load("cli/presets/models.yaml")
    preset_names = set(model_presets.get("aliases", {})) | set(
        model_presets.get("entries", {})
    )
    preset_offenders = [
        name
        for name in sorted(preset_names)
        if HORIZON_TOKEN_RE.search(name)
        or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(name)
        or TEMPORARY_RUN_TOKEN_RE.search(name)
    ]
    assert not field_offenders, field_offenders
    assert not name_offenders, name_offenders
    assert not preset_offenders, preset_offenders


def test_repository_model_config_names_encode_owned_components_in_fixed_order() -> None:
    offenders = []
    for path in sorted((REPO_ROOT / "scripts/configs/models").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
            continue
        payload = _load(str(path.relative_to(REPO_ROOT)))
        offenders.extend(
            (path.name, message)
            for message in model_config_filename_errors(path.name, payload)
        )

    assert not offenders, offenders


@pytest.mark.parametrize(
    "gelu",
    [None, GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH],
)
def test_action_flow_filename_checks_explicit_gelu_numerics(gelu) -> None:
    filename = "enactive_layerwise__paligemma_action_native_und_state_gelu_tanh_prefix_attention_scaled_dot_product.yaml"
    config = _load(f"scripts/configs/models/{filename}")
    if gelu is None:
        config["model"]["operators"].pop("gelu")
    else:
        config["model"]["operators"].update(operators_to_dicts({"gelu": gelu}))

    errors = model_config_filename_errors(filename, config)
    if gelu == GELU_TANH_TORCH:
        assert not errors, errors
    else:
        assert "operator suffix mismatches model.operators" in errors


def test_structural_filename_is_independent_of_glu_backend() -> None:
    filename = "enactive_layerwise__paligemma_action_video_vit_und_state.yaml"
    config = _load(f"scripts/configs/models/{filename}")
    config["model"]["operators"].update(operators_to_dicts({"glu": GLU_PRODUCT_COMPILE}))

    assert not model_config_filename_errors(filename, config)


def test_packed_qkv_filename_requires_the_layout_in_both_directions() -> None:
    native = "enactive_layerwise__paligemma_action_native_und_state.yaml"
    packed = native.replace(".yaml", "_vision_packed_qkv.yaml")
    baseline = _load(f"scripts/configs/models/{native}")
    comparison = _load(f"scripts/configs/models/{packed}")
    mismatch = "vision_packed_qkv slot mismatches model.vision_qkv_layout"
    assert mismatch in model_config_filename_errors(packed, baseline)
    assert mismatch in model_config_filename_errors(native, comparison)
    ordered = packed.replace(".yaml", "_gelu_erf_mot_attention_qk_softmax_fp32.yaml")
    reversed_order = packed.replace(".yaml", "_mot_attention_qk_softmax_fp32_gelu_erf.yaml")
    assert not model_config_filename_errors(ordered, comparison)
    assert "operator suffix mismatches model.operators" in model_config_filename_errors(reversed_order, comparison)


@pytest.mark.parametrize(
    "filename_core,configured_core",
    [
        ("joint_attention_dit", "cross_attention_dit"),
        ("cross_attention_dit", "joint_attention_dit"),
    ],
)
def test_conditioned_model_filename_checks_action_core(
    filename_core: str, configured_core: str,
) -> None:
    filename = f"enactive_conditioned__qwen3_vl_{filename_core}.yaml"
    config = _load(f"scripts/configs/models/{filename}")
    config["model"]["conditioned_action_core"] = configured_core

    assert "action-core slot mismatches YAML" in model_config_filename_errors(filename, config)


@pytest.mark.parametrize("suffix", ["pi", "PI05", "pi0_fast", "openpi", "pi05_rlinf", "rlinf", "gelu_tanh_torch_gelu", "jax", "deepspeed"])
@pytest.mark.parametrize("family", ["layerwise__paligemma_action", "understander__paligemma"])
def test_model_filenames_reject_external_policy_and_framework_labels(family, suffix) -> None:
    stem = f"enactive_{family}_native_und_state"
    config = _load(f"scripts/configs/models/{stem}.yaml")
    errors = model_config_filename_errors(f"{stem}_{suffix}.yaml", config)
    assert any("external policy and framework labels" in error for error in errors)


@pytest.mark.parametrize(
    "variant,component,field,value,error",
    [
        ("wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14", "diffusion_model_cfg", "model_type", "ti2v", "WAN"),
        ("wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14", "diffusion_model_cfg", "dim", 3072, "WAN"),
        ("wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14", "diffusion_model_cfg", "num_layers", 40, "WAN"),
        ("wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14", "vae_cfg", "component_type", "wan_video_vae", "WAN"),
        ("wan2_2_ti2v_5b_umt5_large_clip_vit_l_14", "text_encoder_cfg", "dim", 4096, "text-encoder"),
        ("wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14", "text_encoder_cfg", "dim", 1024, "text-encoder"),
        ("wan2_2_ti2v_5b_umt5_large_clip_vit_l_14", "image_encoder_cfg", "clip_arch", "vit_h_14", "image-encoder"),
        ("wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14", "image_encoder_cfg", "clip_arch", "vit_l_14", "image-encoder"),
        ("wan2_2_ti2v_5b_umt5_large_clip_vit_l_14", None, "embodiment_tag", "other_robot", "embodiment"),
    ],
)
def test_generator_model_filename_checks_declared_components(
    variant: str, component: str | None, field: str, value: object, error: str,
) -> None:
    filename = f"enactive_generator__{variant}_droid.yaml"
    config = _load(f"scripts/configs/models/{filename}")
    model = config["model"]
    target = model if component is None else (
        model["generator_init_config"]["generator_cfg"]["config"][component]
    )
    target[field] = value

    assert f"{error} slot mismatches YAML" in model_config_filename_errors(filename, config)


def test_model_compose_rejects_noncanonical_repository_filename(capsys) -> None:
    invalid_status = run_cli(
        [
            "--repo",
            str(REPO_ROOT),
            "--dry-run",
            "model",
            "compose",
            "layerwise-qwen3-vl-action-native-gen",
            "--output",
            "scripts/configs/models/enactive_layerwise__my_stack.yaml",
            "--force",
        ]
    )
    invalid_output = capsys.readouterr()

    assert invalid_status == 2
    assert "输出文件名不符合 model 配置命名合同" in invalid_output.err

    invalid_extension_status = run_cli(
        [
            "--repo",
            str(REPO_ROOT),
            "--dry-run",
            "model",
            "compose",
            "layerwise-qwen3-vl-action-native-gen",
            "--output",
            "scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yml",
            "--force",
        ]
    )
    invalid_extension_output = capsys.readouterr()

    assert invalid_extension_status == 2
    assert "must end with .yaml" in invalid_extension_output.err

    valid_status = run_cli(
        [
            "--repo",
            str(REPO_ROOT),
            "--dry-run",
            "model",
            "compose",
            "layerwise-qwen3-vl-action-native-gen",
            "--visual-memory",
            "video-vit",
            "--cognitive-map",
            "slot-mlp",
            "--state-input",
            "gen",
            "--action-head",
            "discrete-classifier",
            "--output",
            "scripts/configs/models/"
            "enactive_layerwise__qwen3_vl_action_video_vit_gen_state_"
            "slot_mlp_cognitive_map_discrete_action_classifier.yaml",
            "--force",
        ]
    )

    assert valid_status == 0

def test_repository_data_config_names_match_their_horizon() -> None:
    offenders = []
    for path in sorted((REPO_ROOT / "scripts/configs/data").glob("*.yaml")):
        match = DATA_CONFIG_NAME_RE.fullmatch(path.stem)
        payload = _load(str(path.relative_to(REPO_ROOT)))
        if match is None:
            offenders.append((path.name, "expected <source>__<variant>__hN.yaml"))
            continue
        filename_horizon = int(match.group("horizon"))
        if payload.get("action_horizon") != filename_horizon:
            offenders.append(
                (
                    path.name,
                    f"filename H{filename_horizon} != data.action_horizon={payload.get('action_horizon')!r}",
                )
            )
        if DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(path.stem):
            offenders.append((path.name, "Data cannot own distributed GPU topology"))
        if TEMPORARY_RUN_TOKEN_RE.search(path.stem):
            offenders.append((path.name, "contains temporary run/batch/epoch token"))
    assert not offenders, offenders


def test_repository_auxiliary_config_names_follow_scope_contracts() -> None:
    scoped_categories = ("high_policy", "robots", "simulators")
    offenders = []

    for category in scoped_categories:
        for path in sorted((REPO_ROOT / "scripts/configs" / category).glob("*.yaml")):
            if not SCOPED_SNAKE_RE.fullmatch(path.stem):
                offenders.append((str(path.relative_to(REPO_ROOT)), "expected <owner>__<variant>"))
            if (
                HORIZON_TOKEN_RE.search(path.stem)
                or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(path.stem)
                or TEMPORARY_RUN_TOKEN_RE.search(path.stem)
            ):
                offenders.append(
                    (str(path.relative_to(REPO_ROOT)), "contains foreign scalar token")
                )

    for path in sorted((REPO_ROOT / "scripts/configs/dagger").glob("*.yaml")):
        if not DAGGER_CONFIG_NAME_RE.fullmatch(path.stem):
            offenders.append(
                (str(path.relative_to(REPO_ROOT)), "expected <owner>_<stage>")
            )
        if (
            HORIZON_TOKEN_RE.search(path.stem)
            or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(path.stem)
            or TEMPORARY_RUN_TOKEN_RE.search(path.stem)
        ):
            offenders.append(
                (str(path.relative_to(REPO_ROOT)), "contains foreign scalar token")
            )

    for path in sorted((REPO_ROOT / "scripts/configs/rl").glob("*.yaml")):
        payload = _load(str(path.relative_to(REPO_ROOT)))
        algorithm = (payload.get("algorithm") or {}).get("name")
        environment = (payload.get("env") or {}).get("backend")
        # Public owner IDs can contain underscores, e.g. agx_cobot and rlt_ac.
        # Match their declared boundaries instead of splitting those IDs apart.
        pattern = (
            rf"{re.escape(str(environment))}_[a-z0-9]+(?:_[a-z0-9]+)*_"
            rf"{re.escape(str(algorithm))}_[1-9]\d*{re.escape(str(environment))}_[1-9]\d*slot"
        )
        if re.fullmatch(pattern, path.stem) is None:
            offenders.append(
                (str(path.relative_to(REPO_ROOT)),
                 "expected <environment>_<purpose>_<algorithm>_<workers>_<slots> matching YAML")
            )
        if HORIZON_TOKEN_RE.search(path.stem) or TEMPORARY_RUN_TOKEN_RE.search(
            path.stem
        ):
            offenders.append(
                (str(path.relative_to(REPO_ROOT)), "contains foreign scalar token")
            )

    for path in sorted((REPO_ROOT / "scripts/configs/prompts").glob("*.py")):
        if not LOWER_SNAKE_RE.fullmatch(path.stem):
            offenders.append((str(path.relative_to(REPO_ROOT)), "expected lowercase_snake_case"))
        if (
            HORIZON_TOKEN_RE.search(path.stem)
            or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(path.stem)
            or TEMPORARY_RUN_TOKEN_RE.search(path.stem)
        ):
            offenders.append(
                (str(path.relative_to(REPO_ROOT)), "contains foreign scalar token")
            )

    assert not offenders, offenders


def test_cli_preset_names_and_targets_follow_config_scope() -> None:
    expected_roots = {
        "models": REPO_ROOT / "scripts/configs/models",
        "data": REPO_ROOT / "scripts/configs/data",
        "runtime": REPO_ROOT / "scripts/configs/runtime",
        "accelerate": REPO_ROOT / "scripts/configs/runtime/accelerate",
    }
    offenders = []
    for kind, expected_root in expected_roots.items():
        payload = _load(f"cli/presets/{kind}.yaml")
        entries = payload.get("entries") or {}
        aliases = payload.get("aliases") or {}
        for alias, target in aliases.items():
            if not KEBAB_RE.fullmatch(alias):
                offenders.append((kind, alias, "alias must use lowercase-kebab-case"))
            if target not in entries:
                offenders.append((kind, alias, f"alias target does not exist: {target}"))
        for name, entry in entries.items():
            if not KEBAB_RE.fullmatch(name):
                offenders.append((kind, name, "entry must use lowercase-kebab-case"))
            path = (REPO_ROOT / entry["path"]).resolve()
            if not path.is_file() or path.parent != expected_root.resolve():
                offenders.append((kind, name, f"target outside {expected_root}: {path}"))
            if kind == "models" and (
                HORIZON_TOKEN_RE.search(name)
                or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(name)
                or TEMPORARY_RUN_TOKEN_RE.search(name)
            ):
                offenders.append((kind, name, "Model preset contains foreign scalar token"))
            if kind == "models":
                expected_name = _canonical_model_preset_name(path.stem)
                if name != expected_name:
                    offenders.append(
                        (
                            kind,
                            name,
                            f"canonical entry must mirror model components: {expected_name}",
                        )
                    )
            if kind == "data":
                match = DATA_CONFIG_NAME_RE.fullmatch(path.stem)
                expected_suffix = f"-h{match.group('horizon')}" if match else None
                if expected_suffix is None or not name.endswith(expected_suffix):
                    offenders.append((kind, name, f"entry must end with {expected_suffix}"))
                if DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(
                    name
                ) or TEMPORARY_RUN_TOKEN_RE.search(name):
                    offenders.append((kind, name, "Data preset contains foreign scalar token"))
            if kind == "runtime" and (
                HORIZON_TOKEN_RE.search(name)
                or DISTRIBUTED_TOPOLOGY_TOKEN_RE.search(name)
                or TEMPORARY_RUN_TOKEN_RE.search(name)
            ):
                offenders.append((kind, name, "Runtime preset contains foreign scalar token"))
            if kind == "accelerate":
                if not TOPOLOGY_TOKEN_RE.search(name):
                    offenders.append((kind, name, "Accelerate preset must declare gN topology"))
                if HORIZON_TOKEN_RE.search(name) or TEMPORARY_RUN_TOKEN_RE.search(name):
                    offenders.append(
                        (kind, name, "Accelerate preset contains training scalar token")
                    )
    assert not offenders, offenders


@pytest.mark.parametrize(
    "old_prefix,new_prefix,source_aliases",
    [
        ("pi", "layerwise", {}),
        ("cosmos3", "layerwise", {"cosmos3-nano-video": "layerwise-native-video-action-nano"}),
        ("dual", "conditioned", {}),
        ("dreamzero", "generator", {
            "dreamzero-droid": "generator-wan2-1-i2v-14b-umt5-xxl-clip-vit-h-14-droid",
            "dreamzero-5b-train": "generator-wan2-2-ti2v-5b-umt5-xxl-clip-vit-h-14-droid",
        }),
    ],
)
def test_model_presets_require_current_architecture_names(
    old_prefix: str, new_prefix: str, source_aliases: dict[str, str],
) -> None:
    from cli.core.presets import PresetResolver

    resolver = PresetResolver(REPO_ROOT)
    payload = resolver.load("models")
    entries = payload["entries"]
    matching = [name for name in entries if name.startswith(f"{new_prefix}-")]
    assert matching
    assert not any(name.startswith(f"{old_prefix}-") for name in entries)
    aliases_with_old_prefix = {
        name: target
        for name, target in payload["aliases"].items()
        if name == old_prefix or name.startswith(f"{old_prefix}-")
    }
    assert aliases_with_old_prefix == source_aliases
    for name in matching:
        previous_name = f"{old_prefix}-{name.removeprefix(f'{new_prefix}-')}"
        canonical = resolver.resolve("models", name)
        assert previous_name not in payload["aliases"]
        assert canonical.path.name.startswith(f"enactive_{new_prefix}__")


def test_data_kind_is_not_a_top_level_selector() -> None:
    config = {
        "kind": "trajectory",
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
            }
        ],
    }

    report = validate_data_config(config, repo=REPO_ROOT)

    assert any(issue.code == "data.top_level_kind" for issue in report.errors)


def test_joint_position_requires_explicit_action_representation() -> None:
    config = {
        "action_horizon": 10,
        "datasets": [
            {
                "adapter": "joint_position",
                "path": "datasets/example",
                "image_views": {
                    "base": "observation.images.front",
                    "left_wrist": "observation.images.left",
                },
            }
        ],
    }
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(
        issue.code == "data.joint_position_representation" for issue in report.errors
    )

    config["trajectory_representation"] = "chunk_anchor"
    assert not [
        issue
        for issue in validate_data_config(config, repo=REPO_ROOT).errors
        if issue.code == "data.joint_position_representation"
    ]

    config["trajectory_representation"] = "relative"
    assert any(
        issue.code == "data.trajectory_representation"
        for issue in validate_data_config(config, repo=REPO_ROOT).errors
    )


def test_adapter_rejects_an_incompatible_reference_frame() -> None:
    config = {
        "action_horizon": 16,
        "trajectory_representation": "absolute_target",
        "datasets": [
            {"adapter": "habitat_discrete_pose", "path": "datasets/example"}
        ],
    }
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.trajectory_representation" for issue in report.errors)


def test_action_reference_names_are_task_independent() -> None:
    navigation = {
        "trajectory_representation": "chunk_anchor",
        "datasets": [{"adapter": "habitat_discrete_pose"}],
    }
    joint = {
        "trajectory_representation": "chunk_anchor",
        "datasets": [{"adapter": "joint_position"}],
    }
    absolute_joint = {
        "trajectory_representation": "absolute_target",
        "datasets": [{"adapter": "joint_position"}],
    }
    libero = {
        "trajectory_representation": "step_delta",
        "datasets": [{"adapter": "libero_joint_action"}],
    }

    assert resolve_trajectory_representation_from_config(navigation) == "chunk_anchor"
    assert resolve_trajectory_representation_from_config(joint) == "chunk_anchor"
    assert (
        resolve_trajectory_representation_from_config(absolute_joint)
        == "absolute_target"
    )
    assert resolve_trajectory_representation_from_config(libero) == "step_delta"


def test_stop_step_selection_requires_canonical_sharded_adapter() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
                "step_selection": "stop",
            }
        ],
    }

    assert validate_data_config(config, repo=REPO_ROOT).ok

    config["datasets"][0]["adapter"] = "enactive_ce"
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.step_selection" for issue in report.errors)

    config["datasets"][0]["adapter"] = "habitat_discrete_pose"
    config["datasets"][0]["step_selection"] = "last"
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.step_selection" for issue in report.errors)


@pytest.mark.parametrize(("field", "value"), [
    ("shard_size", None),
    ("shard_size", 0),
    ("shard_size", True),
    ("group_by_length", "false"),
    ("length_group_bucket_count", 0),
    ("length_group_bucket_count", 64),
])
def test_sharded_sampler_options_check_values_across_all_loaders(field, value):
    from enactive.data.trajectory.sharded.factory import load_config

    config = {"action_horizon": 16, "datasets": [{"adapter": "habitat_discrete_pose", "path": "unused"}]}
    assert validate_data_config(config).ok
    assert load_config(config).shard_size == 2048

    config[field] = value
    assert any(issue.location == f"data.{field}" for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match=field):
        normalize_dataset_config(config)
    with pytest.raises(ValueError, match=field):
        load_config(config)


def test_sharded_sampler_options_require_a_sharded_source():
    config = {
        "action_horizon": 16,
        "datasets": [{"adapter": "enactive_ce", "path": "unused"}],
        "shard_size": 128,
        "batch_mixing": True,
        "group_by_length": True,
        "length_group_bucket_count": 16,
    }
    assert {issue.location for issue in validate_data_config(config).errors} == {
        "data.shard_size", "data.batch_mixing", "data.group_by_length", "data.length_group_bucket_count",
    }
    with pytest.raises(ValueError, match="shard_size requires a canonical sharded trajectory source"):
        normalize_dataset_config(config)

    config["datasets"][0]["adapter"] = "habitat_discrete_pose"
    config["datasets"].append({"adapter": "vqa_jsonl", "path": "unused.jsonl"})
    assert validate_data_config(config).ok
    normalized, kind = normalize_dataset_config(config)
    assert kind == "mixed"
    assert normalized["shard_size"] == 128


def test_direct_sharded_reader_rejects_duplicate_yaml_fields(tmp_path):
    from enactive.data.trajectory.sharded.factory import load_config

    config = tmp_path / "data.yaml"
    config.write_text(
        "datasets:\n- {adapter: habitat_discrete_pose, path: unused}\nshard_size: 128\nshard_size: 256\n",
        encoding="utf-8",
    )
    with pytest.raises(yaml.YAMLError, match="duplicate key 'shard_size'"):
        load_config(config)


def test_yaml_config_preserves_shared_aliases_and_rejects_recursive_ones() -> None:
    from enactive.core.config.yaml_io import parse_config_yaml

    resolved = parse_config_yaml("first: &base {action: 1}\nsecond: {<<: *base, language: 0}\n")
    assert resolved["second"] == {"action": 1, "language": 0}
    with pytest.raises(yaml.YAMLError, match="recursive YAML alias 'source'"):
        parse_config_yaml("datasets: &source [*source]\n")


def _dagger_mix_config(base_adapter: str) -> dict:
    return {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": base_adapter,
                "path": "datasets/r2r",
            },
            {
                "adapter": "dagger_replay",
                "path": "datasets/dagger.jsonl",
            },
        ],
    }


def test_action_objective_accepts_dagger_replay() -> None:
    report = validate_config_bundle(
        data_config=_dagger_mix_config("habitat_discrete_pose"),
        runtime_config={
            "runtime": {
                "objectives": {"action": 1.0, "language": 0.0},
            }
        },
        repo=REPO_ROOT,
    )
    assert not report.errors


def test_navigation_accepts_objectnav_and_vln_task_normalization() -> None:
    model = _load("scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml")
    config = {
        "action_horizon": 16,
        "trajectory_representation": "step_delta",
        "navigation_normalization": {
            "stats_paths": {
                "objectnav": "datasets/objectnav-normalization.json",
                "vln": "datasets/vln-normalization.json",
            }
        },
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/ovon",
                "navigation_task": "objectnav",
            },
            {
                "adapter": "dagger_replay",
                "path": "datasets/dagger.jsonl",
                "navigation_task": "vln",
            },
        ],
    }

    report = validate_config_bundle(model_config=model, data_config=config, repo=REPO_ROOT)

    assert not [issue for issue in report.errors if issue.code.startswith("data.navigation_")]


@pytest.mark.parametrize("scope,field", [("runtime", "enable_relative_aux_abs_loss"), ("model", "inject_rel_pose_generator")])
def test_task_navigation_rejects_global_relative_pose_loss_contracts(scope, field):
    config = {"action_horizon": 16, "datasets": [
        {"adapter": "habitat_discrete_pose", "path": "datasets/vln", "navigation_task": "vln"},
    ]}
    report = validate_config_bundle(**{f"{scope}_config": {scope: {field: True}}}, data_config=config, repo=REPO_ROOT)
    assert any(
        issue.code == "data.navigation_normalization" and issue.location == f"{scope}.{field}"
        for issue in report.errors
    )


def test_task_navigation_rejects_incompatible_action_dimensions():
    report = validate_data_config({"action_horizon": 16, "datasets": [
        {"adapter": "joint_position_15d", "path": "datasets/vln", "navigation_task": "vln"},
    ]}, repo=REPO_ROOT)
    assert any(issue.code == "data.navigation_normalization" and "4D" in issue.message for issue in report.errors)


def test_data_validator_rejects_user_selected_action_width():
    report = validate_data_config({"action_horizon": 16, "valid_action_dim": 4, "datasets": [
        {"adapter": "habitat_discrete_pose", "path": "datasets/vln", "effective_action_dim": 4},
    ]}, repo=REPO_ROOT)
    assert any(issue.code == "data.action_width_source" and issue.location == "data.valid_action_dim"
               for issue in report.errors)
    assert any(issue.code == "data.source" and "effective_action_dim" in issue.message for issue in report.errors)


def test_high_policy_objective_rejects_action_only_dagger_replay() -> None:
    report = validate_config_bundle(
        data_config=_dagger_mix_config("habitat_discrete_pose"),
        runtime_config={
            "runtime": {
                "objectives": {
                    "action": 0.0,
                    "language": {"weight": 1.0, "target": "high_policy_text"},
                },
            }
        },
        repo=REPO_ROOT,
    )
    assert any(issue.code == "runtime.objective_target" for issue in report.errors)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "scripts/configs/data").glob("mixed__*.yaml")),
                         ids=lambda path: path.name)
def test_mixed_training_presets_allow_lm_only_sources_with_action_supervision(path):
    report = validate_config_bundle(
        data_config=yaml.safe_load(path.read_text()),
        runtime_config=_load("scripts/configs/runtime/vla__summary_context.yaml"),
        repo=REPO_ROOT,
    )
    assert report.ok, report.errors


@pytest.mark.parametrize("objective", ["action", "representation"])
def test_action_targets_must_exist_somewhere_in_the_data_mixture(objective):
    report = validate_config_bundle(
        data_config=_load("scripts/configs/data/vqa__processed__h16.yaml"),
        runtime_config={"runtime": {"objectives": {objective: 1.0}}},
        repo=REPO_ROOT,
    )
    assert any(issue.code == "runtime.objective_target" and "action is unavailable" in issue.message
               for issue in report.errors)


def test_data_config_rejects_retired_source_routing_fields() -> None:
    config = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/example",
                "execution": "map",
            }
        ],
    }
    report = validate_data_config(config, repo=REPO_ROOT)
    assert any(issue.code == "data.source" for issue in report.errors)


def test_model_attention_contract_rejects_unsupported_visibility() -> None:
    report = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise", "generator_core": "action_flow",

                "generator_visibility_mode": "all_visible",
            }
        },
        repo=REPO_ROOT,
    )

    assert any(issue.code == "model.generator_visibility_mode" for issue in report.errors)


def test_model_attention_contract_accepts_cosmos_visibility() -> None:
    report = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise", "generator_core": "video_action_flow",

                "generator_attention_layout": "full",
                "generator_visibility_mode": "world_action_cascade",
            }
        },
        repo=REPO_ROOT,
    )

    assert not [
        issue
        for issue in report.errors
        if issue.code in {"model.generator_attention_layout", "model.generator_visibility_mode"}
    ]


def test_context_mix_generator_visible_modes_require_end_to_end_model_capability() -> None:
    pi_report = validate_config_bundle(
        model_config={"model": {"model_type": "layerwise", "generator_core": "action_flow"}},
        runtime_config={"runtime": {"context_mix": {"cot_fut_gen": 1.0}}},
        repo=REPO_ROOT,
    )
    cosmos_report = validate_config_bundle(
        model_config={"model": {"model_type": "layerwise", "generator_core": "video_action_flow"}},
        runtime_config={"runtime": {"context_mix": {"cot_fut_gen": 1.0}}},
        repo=REPO_ROOT,
    )

    assert not [issue for issue in pi_report.errors if issue.code == "runtime.missing_capability"]
    assert any(issue.code == "runtime.missing_capability" for issue in cosmos_report.errors)


def test_pi_rejects_legacy_numerical_profile() -> None:
    report = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise", "generator_core": "action_flow",

                "pi05_numerical_contract": "openpi_strict",
            }
        },
        repo=REPO_ROOT,
    )

    assert any(issue.code == "model.legacy_numerical_profile" for issue in report.errors)


@pytest.mark.parametrize("operator,numerics,backend", [
    ("mot_attention", "qk_softmax_fp32", "torch_eager"),
    ("mot_attention", "scaled_dot_product", "torch_sdpa"),
    ("mot_attention", "scaled_dot_product", "flash_attention_2"),
    ("gelu", "flax_tanh", "torch_eager"),
    ("gelu", "erf", "torch_gelu"),
])
def test_pi_validates_compatible_operator_pairs(operator, numerics, backend) -> None:
    model = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "understander_backend": "paligemma",
        "operators": {operator: {"numerics": numerics, "backend": backend}},
    }
    report = validate_config_bundle(model_config={"model": model}, repo=REPO_ROOT)
    assert report.ok, report.errors

    other_backend = "torch_sdpa" if operator == "gelu" else "torch_gelu"
    model["operators"][operator]["backend"] = other_backend
    invalid = validate_config_bundle(model_config={"model": model}, repo=REPO_ROOT)
    assert any(f"Unsupported operators.{operator} pair" in issue.message for issue in invalid.errors)


def test_training_yaml_delivers_operator_selections_to_model_arguments(tmp_path) -> None:
    from transformers import HfArgumentParser

    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.cli_config import load_cli_args_from_yaml

    path = tmp_path / "model.yaml"
    operators = {"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}}
    path.write_text(yaml.safe_dump({"model": {"operators": operators}}))
    parser = HfArgumentParser(ModelArguments)
    (model_args,) = parser.parse_args_into_dataclasses(load_cli_args_from_yaml(str(path)))
    assert model_args.operators == operators
    assert not hasattr(model_args, "mot_attention_implementation")
    assert "--mot-attention-implementation" not in parser.format_help()

    path.write_text(yaml.safe_dump({"model": {"mot_attention_implementation": "grouped_fp32"}}))
    with pytest.raises(ValueError, match="Retired operator selectors"):
        load_cli_args_from_yaml(str(path))

    path.write_text(yaml.safe_dump({"runtime": {"operators": operators}}))
    with pytest.raises(ValueError, match="runtime.operators belongs at model scope"):
        load_cli_args_from_yaml(str(path))


def test_cli_validation_preserves_bundle_issues_and_reports_training_parser_error(tmp_path, capsys) -> None:
    from enactive.training.sft.cli_config import expand_yaml_config_args

    model_path = tmp_path / "model.yaml"
    model_path.write_text(
        "model: {model_type: layerwise, generator_core: action_flow, action_dim: -1, typo: true}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Unknown model configuration field model\.typo") as parser_error:
        expand_yaml_config_args(["--model-config-path", str(model_path)])

    assert run_cli(["--repo", str(REPO_ROOT), "--json", "config", "validate", "--model", str(model_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["configs"] == {"models": str(model_path)}
    base_report = validate_config_bundle(model_config=yaml.safe_load(model_path.read_text()), repo=REPO_ROOT).to_dict()
    assert not report["ok"]
    assert report["error_count"] == base_report["error_count"] + 1
    assert report["warning_count"] == base_report["warning_count"]
    assert report["issues"] == [
        *base_report["issues"],
        {"severity": "error", "code": "training.arguments", "location": "training", "message": str(parser_error.value)},
    ]


def test_offline_runtime_preset_validates_and_inspects_without_sft_inputs(capsys):
    path = CONFIG_ROOT / "runtime/rlt__offline_actor_critic.yaml"
    selection = ["--runtime", "rlt-offline-actor-critic", "--json"]
    assert run_cli(["config", "validate", *selection]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["configs"] == {"runtime": str(path)}

    assert run_cli(["config", "inspect", *selection]) == 0
    summary, = json.loads(capsys.readouterr().out)["configs"]
    assert summary["recipe"] == "offline_actor_critic"
    assert set(summary["runtime"]["objectives"]) == {"behavior_cloning", "monte_carlo_return"}
    assert "image_training_augmentation" not in summary


@pytest.mark.parametrize("suffix", ["", "-eager"], ids=["optimized", "eager"])
def test_rlt_stage_presets_resolve_validate_and_inspect(capsys, suffix):
    feature = f"pi05-rlt{suffix}"
    complete = f"pi05-rlt-actor-critic{suffix}"
    offline = ["--runtime", "rlt-offline-actor-critic"]
    for selection, runtime_args in (
        (feature, ["--runtime", "vla__representation_action.yaml", "--data", "joint_position__arx_x5_bimanual__h50.yaml"]),
        (complete, offline),
    ):
        assert run_cli(["config", "resolve", "model", selection]) == 0
        path = Path(capsys.readouterr().out.strip())
        assert run_cli(["config", "validate", "--model", selection, *runtime_args, "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] and report["configs"]["models"] == str(path)
        assert run_cli(["config", "inspect", "--model", str(path), "--json"]) == 0
        summary, = json.loads(capsys.readouterr().out)["configs"]
        assert summary["model_type"] == "layerwise" and summary["generator_core"] == "action_flow" and summary["rlt"]
        if selection == complete:
            assert summary["rlt_head"] == yaml.safe_load(path.read_text())["model"]["rlt_head"]
            assert summary["rlt_head"]["component_type"] == "rlt_actor_critic"
        else:
            assert "rlt_head" not in summary
    assert run_cli(["config", "validate", "--model", feature, *offline, "--json"]) == 1
    assert any("rlt_head" in issue["message"] for issue in json.loads(capsys.readouterr().out)["issues"])


def test_model_explain_reports_rlt_head_as_part_of_the_full_policy(capsys):
    assert run_cli(["model", "components", "--kind", "action_head", "--json"]) == 0
    specs = json.loads(capsys.readouterr().out)["components"]
    spec, = [item for item in specs if item["name"] == "rlt_actor_critic"]
    assert spec["config_key"] == "model.rlt_head"

    assert run_cli(["model", "explain", "pi05-rlt", "--json"]) == 0
    feature = json.loads(capsys.readouterr().out)["explanation"]
    assert spec["name"] not in feature["components"][spec["kind"]] and "rlt_head" not in feature["model"]
    assert run_cli(["model", "explain", "pi05-rlt-actor-critic", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    explanation = payload["explanation"]
    assert payload["validation"]["ok"] and explanation["model_type"] == "layerwise"
    assert explanation["components"]["generator"] == ["action_flow"]
    assert spec["name"] in explanation["components"][spec["kind"]]
    assert explanation["model"]["rlt_head"]["component_type"] == spec["name"]
    assert run_cli(["config", "resolve", "model", "rlt-actor-critic", "--json"]) == 2
    assert "rlt-actor-critic" in json.loads(capsys.readouterr().out)["error"]
    assert not (CONFIG_ROOT / "models/enactive_component__rlt_actor_critic.yaml").exists()


@pytest.mark.parametrize("extra", [{}, {"model_type": "layerwise", "generator_core": "action_flow"}],
                         ids=["component-asset", "mixed-identity"])
def test_component_assets_are_not_public_model_yaml(tmp_path, capsys, extra):
    head = yaml.safe_load(RLT_POLICY.read_text())["model"]["rlt_head"]
    source = {"model": {**head, **extra}}
    path = tmp_path / "enactive_component__rlt_actor_critic.yaml"
    path.write_text(yaml.safe_dump(source))
    with pytest.raises(ValueError, match="component_type") as rejected:
        resolved_model_type(source)
    assert model_config_filename_errors(path, source) == (str(rejected.value),)
    assert run_cli(["config", "validate", "--model", str(path), "--json"]) == 1
    assert any(issue["message"] == str(rejected.value) for issue in json.loads(capsys.readouterr().out)["issues"])
    for command in (["config", "inspect", "--model"], ["model", "explain"]):
        assert run_cli([*command, str(path), "--json"]) == 2
        assert str(rejected.value) in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("invalid", ["missing-head", "head-only", "unknown-head-field", "foreign-yaml-scope"])
def test_offline_fit_validates_the_full_source_with_the_recipe_before_cache_io(tmp_path, capsys, invalid):
    from enactive.training.rl.rlt_bc_mc_config import validate_offline_actor_critic_model

    config = yaml.safe_load(RLT_POLICY.read_text())
    if invalid == "missing-head":
        del config["model"]["rlt_head"]
    elif invalid == "head-only":
        config = {"model": config["model"]["rlt_head"]}
    elif invalid == "unknown-head-field":
        config["model"]["rlt_head"]["actor"]["bc_weight"] = 12.25
    else:
        config["runtime"] = {"objectives": {"action": 1.0}}
    path = tmp_path / "renamed.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError) as rejected:
        validate_offline_actor_critic_model(config)
    if invalid == "unknown-head-field":
        assert run_cli(["config", "validate", "--model", str(path), "--json"]) == 1
        assert any("bc_weight" in issue["message"] for issue in json.loads(capsys.readouterr().out)["issues"])
    for command in (
        ["config", "validate", "--runtime", "rlt-offline-actor-critic"],
        ["train", "--runtime", "rlt-offline-actor-critic", "--dry-run"],
    ):
        assert run_cli([*command, "--model", str(path)]) != 0
        captured = capsys.readouterr()
        assert str(rejected.value) in captured.out + captured.err


def test_non_rlt_policy_cannot_be_used_for_offline_fit(capsys):
    assert run_cli(["config", "validate", "--model", "smoke-tiny", "--runtime", "rlt-offline-actor-critic", "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_legacy_offline_runtime_cannot_consume_an_explicit_model(tmp_path, capsys):
    path = tmp_path / "legacy.yaml"
    path.write_text("runtime: {bc_mc: {action_std: 0.002, output_activation: identity}}\n")
    argv = ["config", "validate", "--runtime", str(path)]
    assert run_cli(argv) == 0
    assert run_cli([*argv, "--model", "pi05-rlt-actor-critic"]) == 1
    assert "does not accept --model" in capsys.readouterr().out


@pytest.mark.parametrize("retired_field", [None, "actor", "critic"])
def test_offline_runtime_validation_uses_the_same_owner_as_fit_and_prepare(tmp_path, capsys, retired_field):
    from enactive.training.rl.rlt_bc_mc_config import validate_offline_actor_critic_config

    config = yaml.safe_load((CONFIG_ROOT / "runtime/rlt__offline_actor_critic.yaml").read_text())
    if retired_field:
        config["runtime"][retired_field] = {}
        field = f"runtime.{retired_field}"
    else:
        config["runtime"]["objectives"]["monte_carlo_return"]["weight"] = -1
        field = "runtime.objectives.monte_carlo_return.weight"
    path = tmp_path / "renamed.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=re.escape(field)) as invalid:
        validate_offline_actor_critic_config(config, source_path=path)
    for command in (["config", "validate"], ["train", "--model", "pi05-rlt-actor-critic", "--dry-run"],
                    ["train", "prepare", "--dry-run"]):
        assert run_cli([*command, "--runtime", str(path)]) != 0
        captured = capsys.readouterr()
        assert str(invalid.value) in captured.out + captured.err


@pytest.mark.parametrize(("option", "preset"), [
    ("--data", "smoke-tiny"), ("--accelerate", "ddp-g2"),
])
def test_offline_runtime_validation_rejects_sft_companions(capsys, option, preset):
    assert run_cli(["config", "validate", "--model", "pi05-rlt-actor-critic", "--runtime", "rlt-offline-actor-critic",
                    option, preset, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and any(option in issue["message"] for issue in report["issues"])


def test_offline_runtime_does_not_swallow_unsupported_overrides(capsys):
    for command in (["config", "validate"], ["train", "--model", "pi05-rlt-actor-critic"], ["train", "prepare"]):
        with pytest.raises(SystemExit) as invalid:
            run_cli([*command, "--runtime", "rlt-offline-actor-critic",
                     "--set", "runtime.objectives.monte_carlo_return.gamma=0.5", "--dry-run"])
        assert invalid.value.code != 0 and "--set" in capsys.readouterr().err


def test_training_yaml_preserves_model_and_runtime_ownership(tmp_path) -> None:
    from transformers import HfArgumentParser

    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments
    from enactive.training.sft.cli_config import expand_yaml_config_args

    model_path = tmp_path / "model.yaml"
    runtime_path = tmp_path / "runtime.yaml"
    model_path.write_text("model: {discrete_action_classifier_enabled: true}\n")
    runtime_path.write_text(
        'runtime: {enable_relative_aux_abs_loss: true, discrete_action_classifier_loss_weight: 0.7, '
        'image_training_augmentation: "none"}\n'
    )
    model = ["--model-config-path", str(model_path)]
    runtime = ["--train-runtime-config-path", str(runtime_path)]
    parser = HfArgumentParser((ModelArguments, TrainingRuntimeArguments))
    for argv in (model + runtime, runtime + model):
        model_args, runtime_args = parser.parse_args_into_dataclasses(expand_yaml_config_args(argv))
        assert not hasattr(model_args, "model_name_or_path")
        assert model_args.discrete_action_classifier_enabled is True
        assert not hasattr(model_args, "enable_relative_aux_abs_loss")
        assert not hasattr(model_args, "image_training_augmentation")
        assert runtime_args.image_training_augmentation == "none"
        assert runtime_args.discrete_action_classifier_loss_weight == 0.7
        assert runtime_args.enable_relative_aux_abs_loss is True
    _, overridden = parser.parse_args_into_dataclasses(expand_yaml_config_args(
        model + runtime + ["--enable-relative-aux-abs-loss", "false"],
    ))
    assert overridden.enable_relative_aux_abs_loss is False

    model_path.write_text("model: {enable_relative_aux_abs_loss: false}\n")
    with pytest.raises(ValueError, match=r"model\.enable_relative_aux_abs_loss.*Runtime config"):
        expand_yaml_config_args(runtime + model)
    model_path.write_text("model: {dit_config: {generator_cfg: {enable_relative_aux_abs_loss: false}}}\n")
    with pytest.raises(ValueError, match=r"model\.dit_config\.generator_cfg\.enable_relative_aux_abs_loss"):
        expand_yaml_config_args(model)
    for model_fields in (
        'image_training_augmentation: "none"',
        "discrete_action_classifier_loss_weight: 0.7",
        "discrete_action_classifier: {loss_weight: 0.7}",
    ):
        model_path.write_text(f"model: {{{model_fields}}}\n")
        with pytest.raises(ValueError, match="belongs in the Runtime config"):
            expand_yaml_config_args(model)
    runtime_path.write_text("training: {model_name_or_path: another-checkpoint}\n")
    with pytest.raises(ValueError, match=r"training\.model_name_or_path.*--init"):
        expand_yaml_config_args(runtime)
    runtime_path.write_text(
        "runtime: {use_gradient_checkpointing: true}\ntraining: {use_gradient_checkpointing: false}\n",
    )
    with pytest.raises(ValueError, match=r"Duplicate field.*runtime\.use_gradient_checkpointing.*training\."):
        expand_yaml_config_args(runtime)


def test_artifact_field_has_one_owner_and_initialization_sections_are_retired() -> None:
    model_config = {
        "model": {
            "model_type": "layerwise", "generator_core": "action_flow",

        },
    }
    runtime_config = {
        "runtime": {},
        "artifact": {"online_policy_contract": "manipulation"},
        "training": {},
    }

    report = validate_config_bundle(
        model_config=model_config,
        runtime_config=runtime_config,
        repo=REPO_ROOT,
    )

    assert not [
        issue
        for issue in report.errors
        if issue.location.startswith("artifact.")
    ]

    misplaced = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise", "generator_core": "action_flow",

                "online_policy_contract": "manipulation",
            },
            "initialization": {"source": "tokenizer.model"},
        },
        runtime_config={
            "runtime": {"online_policy_contract": "manipulation"},
            "artifact": {"online_policy_contract": "invalid"},
        },
        repo=REPO_ROOT,
    )
    error_locations = {issue.location for issue in misplaced.errors}
    assert "model.online_policy_contract" in error_locations
    assert "initialization" in error_locations
    assert "runtime.online_policy_contract" in error_locations
    assert "artifact.online_policy_contract" in error_locations


@pytest.mark.parametrize("field", [
    "gradient_accumulation_steps", "gradient_clipping",
    "train_batch_size", "train_micro_batch_size_per_gpu",
])
@pytest.mark.parametrize("distributed_type", ["DEEPSPEED", "deepspeed"])
def test_deepspeed_runtime_overrides_have_one_schema_error(field, distributed_type):
    config = yaml.safe_load(
        (REPO_ROOT / "scripts/configs/runtime/accelerate/ds_zero2_g4.yaml").read_text()
    )
    config["distributed_type"] = distributed_type
    assert not validate_config_bundle(accelerate_config=config, repo=REPO_ROOT).errors
    config["deepspeed_config"][field] = 2
    errors = validate_config_bundle(accelerate_config=config, repo=REPO_ROOT).errors
    assert len(errors) == 1
    assert errors[0].code == "accelerate.deepspeed_schema"
    assert f"training runtime owns {field}" in errors[0].message


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("last_n,action_weight,tune_vlm,rejected", [
    (None, 1.0, True, False),
    (-1, 1.0, True, False),
    (0, 1.0, True, True),
    (2, 1.0, True, True),
    (0, 0.0, True, False),
    (0, 1.0, False, True),
], ids=["default", "ordinary-backward", "embeddings", "last-layers", "language-only", "frozen-understander"])
def test_deepspeed_rejects_only_requested_action_gradient_routing(tmp_path, stage, last_n, action_weight, tune_vlm, rejected):
    accelerate = _load("scripts/configs/runtime/accelerate/ds_zero2_g2.yaml")
    accelerate["deepspeed_config"]["zero_stage"] = stage
    model = _load("scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml")
    runtime = {"compute_precision": "fp32", "parameter_precision": "fp32", "optimizer_precision": "fp32",
               "objectives": {"action": action_weight, "language": 1.0 if action_weight == 0 else 0.0}, "tune_vlm": tune_vlm}
    if last_n is not None:
        runtime["understander_action_grad_last_n_layers"] = last_n
    report = validate_config_bundle(
        model_config=model, runtime_config={"runtime": runtime}, accelerate_config=accelerate, repo=REPO_ROOT,
    )
    assert report.ok is not rejected, report.errors
    if rejected:
        assert len(report.errors) == 1
        assert report.errors[0].code == "accelerate.gradient_routing"
        assert report.errors[0].location == "runtime.understander_action_grad_last_n_layers"
        assert "Enactive's DeepSpeed integration" in report.errors[0].message


@pytest.mark.parametrize("backend,core,rejected", [("ddp_g2", "action_flow", False),
                                                   ("fsdp_full_shard_g2_limit_all_gathers", "action_flow", False),
                                                   ("ds_zero2_g2", "video_action_flow", True)])
def test_gradient_routing_backend_check_does_not_silently_drop_the_requested_policy(tmp_path, backend, core, rejected):
    model = {"model": {"model_type": "layerwise", "generator_core": core, "understander_backend": "qwen3_vl"}}
    report = validate_config_bundle(
        model_config=model, runtime_config={"runtime": {
            "compute_precision": "fp32", "parameter_precision": "fp32", "optimizer_precision": "fp32",
            "understander_action_grad_last_n_layers": 0, "objectives": {"action": 1.0, "language": 0.0},
        }}, accelerate_config=_load(f"scripts/configs/runtime/accelerate/{backend}.yaml"), repo=REPO_ROOT,
    )
    assert report.ok is not rejected, report.errors
    if rejected:
        assert len(report.errors) == 1
        assert report.errors[0].code == "accelerate.gradient_routing"


def test_accelerate_rejects_deepspeed_when_runtime_owns_parameter_ema() -> None:
    report = validate_config_bundle(
        runtime_config={"runtime": {"parameter_ema_decay": 0.999}},
        accelerate_config={
            "distributed_type": "DEEPSPEED",
            "num_processes": 16,
            "num_machines": 2,
        },
        repo=REPO_ROOT,
    )

    assert any(issue.code == "accelerate.parameter_ema_backend" for issue in report.errors)


def test_paligemma_fsdp_wrap_classes_are_materialized_from_model_source() -> None:
    model = {
        "model": {
            "model_type": "layerwise", "generator_core": "action_flow",

            "understander_backend": "paligemma",
        }
    }
    source_accelerate = {
        "distributed_type": "FSDP",
        "num_processes": 16,
        "num_machines": 2,
        "fsdp_config": {"fsdp_use_orig_params": True},
    }
    materialized = materialize_accelerate_config_for_model(source_accelerate, model)
    leaked = validate_config_bundle(
        model_config=model,
        accelerate_config={
            "distributed_type": "FSDP",
            "num_processes": 16,
            "num_machines": 2,
            "fsdp_config": {
                "fsdp_transformer_layer_cls_to_wrap": "Qwen3VLTextDecoderLayer"
            },
        },
        repo=REPO_ROOT,
    )
    source = validate_config_bundle(
        model_config=model,
        accelerate_config=source_accelerate,
        repo=REPO_ROOT,
    )

    assert not source.errors
    assert materialized["fsdp_config"]["fsdp_auto_wrap_policy"] == "TRANSFORMER_BASED_WRAP"
    assert set(materialized["fsdp_config"]["fsdp_transformer_layer_cls_to_wrap"].split(",")) == {
        "GemmaDecoderLayer",
        "SiglipEncoderLayer",
    }
    assert any(issue.code == "accelerate.fsdp_model_wrap_source" for issue in leaked.errors)


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("qwen3_vl", ("Qwen3VLTextDecoderLayer",)),
        ("qwen3_5", ("Qwen35DecoderLayer",)),
        ("paligemma2", ("Gemma2DecoderLayer", "SiglipEncoderLayer")),
        ("gemma3", ("Gemma3DecoderLayer", "SiglipEncoderLayer")),
    ],
)
def test_fsdp_wrap_classes_use_canonical_backend(backend: str, expected: tuple[str, ...]) -> None:
    model = {"model": {"model_type": "layerwise", "generator_core": "action_flow", "understander_backend": backend}}
    assert model_fsdp_wrap_classes(model) == expected


def test_fsdp_wrap_classes_auto_uses_nested_vlm_backend() -> None:
    model = {
        "model": {
            "model_type": "layerwise", "generator_core": "action_flow",
            "understander_backend": "auto",
            "vlm_config": {"backend": "gemma3"},
        }
    }
    assert model_fsdp_wrap_classes(model) == ("Gemma3DecoderLayer", "SiglipEncoderLayer")


def test_parameter_ema_runtime_prefers_generic_limit_all_gathers_fsdp() -> None:
    assert (
        preferred_accelerate_backend_for_training(
            {"runtime": {"parameter_ema_decay": 0.999}}
        )
        == "fsdp-limit-all-gathers"
    )
    assert preferred_accelerate_backend_for_training({"runtime": {}}) == "ds-zero2"


def test_fsdp_parameter_ema_requires_original_parameters() -> None:
    report = validate_config_bundle(
        runtime_config={"runtime": {"parameter_ema_decay": 0.999}},
        accelerate_config={
            "distributed_type": "FSDP",
            "num_processes": 16,
            "num_machines": 2,
            "fsdp_config": {"fsdp_use_orig_params": False},
        },
        repo=REPO_ROOT,
    )

    assert any(issue.code == "accelerate.parameter_ema_fsdp" for issue in report.errors)


@pytest.mark.parametrize("views,valid", [(["front"], True), (["left"], False), (["missing_camera"], False), ("all", False)])
def test_config_validate_checks_history_views_against_current_and_temporal_slots(views, valid):
    report = validate_config_bundle(
        repo=REPO_ROOT,
        model_config={"model": {
            "model_type": "layerwise", "generator_core": "action_flow",
            "visual_memory": {"type": "video_vit", "history": {
                "num_frames": 6, "sampling": {"mode": "frame_ebbinghaus"}, "views": views,
            }},
        }},
        data_config={
            "action_horizon": 16,
            "understander_multiview": {"view_order": ["front", "left", "right", "rear"]},
            "datasets": [{"adapter": "continuous_pose", "path": "datasets/example"}],
        },
    )
    issues = [issue for issue in report.errors if issue.code == "model.visual_memory"]
    assert bool(issues) is not valid


@pytest.mark.parametrize(
    "retired_type",
    ["pi", "cosmos3", "dual", "dreamzero", "layer_conditioned", "conditioned_action", "generator_owned"],
)
def test_retired_runtime_architectures_are_rejected(retired_type):
    report = validate_config_bundle(
        model_config={"model": {"model_type": retired_type}},
        repo=REPO_ROOT,
    )
    assert any(
        issue.code == "model.structure" and "retired" in issue.message.lower()
        for issue in report.errors
    )


@pytest.mark.parametrize("generator_core", [None, "unknown"])
def test_layerwise_requires_registered_generator_component(generator_core):
    model = {"model_type": "layerwise"}
    if generator_core is not None:
        model["generator_core"] = generator_core
    report = validate_config_bundle(model_config={"model": model}, repo=REPO_ROOT)
    assert any(
        issue.code == "model.structure" and "generator_core" in issue.message
        for issue in report.errors
    )


@pytest.mark.parametrize("memory", ["none", "ttt"])
@pytest.mark.parametrize("generator_core,rtc_supported", [("action_flow", True), ("video_action_flow", False)])
def test_generator_capabilities_control_rtc_with_the_same_runtime_architecture(generator_core, rtc_supported, memory):
    from enactive.core.config.composition import explain_model_config

    model_config = {"model": {
        "model_type": "layerwise",
        "generator_core": generator_core,
        "generator_memory": {"type": memory},

    }}
    explained = explain_model_config(model_config)
    assert explained["model_type"] == "layerwise"
    assert explained["components"]["generator"] == [generator_core]
    assert ("supports_action_prefix_conditioning" in explained["capabilities"]) is rtc_supported
    report = validate_config_bundle(
        model_config=model_config,
        runtime_config={"runtime": {"rtc_training_max_delay_steps": 2}},
        data_config={"action_horizon": 4, "datasets": []},
        repo=REPO_ROOT,
    )
    capability_errors = [issue for issue in report.errors if issue.code == "runtime.missing_capability"]
    assert bool(capability_errors) is not rtc_supported


def test_generator_composition_changes_component_without_changing_architecture():
    from enactive.modeling.components.catalog import component_specs
    from enactive.core.config.composition import compose_model_config, selected_components

    generator_names = {
        spec.name for spec in component_specs(kind="generator", model_type="layerwise")
    }
    assert generator_names == {"action_flow", "video_action_flow"}
    base = {"model": {"model_type": "layerwise", "generator_core": "action_flow"}}
    result = compose_model_config(base, selections={"generator": "video_action_flow"})
    assert result["model"]["model_type"] == "layerwise"
    assert result["model"]["generator_core"] == "video_action_flow"
    assert base["model"]["generator_core"] == "action_flow"
    assert selected_components(result)["generator"] == ["video_action_flow"]


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("model_type,core", [
    ("layerwise", "action_flow"), ("layerwise", "video_action_flow"),
    ("conditioned", None), ("understander", None),
])
def test_vlm_backend_selection_is_independent_of_model_template(backend, model_type, core):
    model = {"model_type": model_type, "understander_backend": backend}
    if core:
        model["generator_core"] = core
    if model_type == "understander":
        model["state_input_mode"] = "und"
    report = validate_config_bundle(model_config={"model": model}, repo=REPO_ROOT)
    assert report.ok, report.to_dict()


@pytest.mark.parametrize("vision,use_visual,enabled,valid", [
    (True, True, True, True), (False, True, True, False),
    (False, False, True, True), (False, True, False, True),
])
def test_visual_memory_dependency_checks_components_not_vlm_name(vision, use_visual, enabled, valid):
    report = validate_config_bundle(model_config={"model": {
        "model_type": "layerwise", "generator_core": "video_action_flow",
        "understander_backend": "paligemma2",
        "understander_vit_enabled": vision,
        "cognitive_map": {"type": "slot_mlp", "enabled": enabled, "use_visual": use_visual},
    }}, repo=REPO_ROOT)
    assert report.ok is valid, report.to_dict()


@pytest.mark.parametrize("retired_selector", ["model_mode", "architecture_family", "model_family"])
def test_model_yaml_has_only_one_architecture_selector(retired_selector):
    report = validate_config_bundle(
        model_config={"model": {
            "model_type": "layerwise",
            "generator_core": "action_flow",
            retired_selector: "layerwise",
        }},
        repo=REPO_ROOT,
    )
    assert any(
        issue.code == "model.structure" and retired_selector in issue.message
        for issue in report.errors
    )


def test_config_inspection_exposes_generator_component():
    from cli.commands.config import _summarize_yaml

    summary = _summarize_yaml("models", CONFIG_ROOT / "models/enactive_layerwise__native_video_action_nano.yaml")
    assert summary["model_type"] == "layerwise"
    assert summary["generator_core"] == "video_action_flow"


@pytest.mark.parametrize("runtime", [
    {"compute_precision": "bf16", "parameter_precision": "fp32", "optimizer_precision": "fp32",
     "parameter_precision_overrides": {"generator": "bf16"}},
    {},
    {"precision": "bf16"},
])
def test_config_inspect_reports_declared_precision_axes(tmp_path, capsys, runtime):
    from cli.app import run

    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump({"runtime": runtime, "training": {"bf16": True}}))
    assert run(["config", "inspect", "--runtime", str(path), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)["configs"][0]
    assert "precision" not in summary
    for key in ("compute_precision", "parameter_precision", "parameter_precision_overrides", "optimizer_precision"):
        assert summary[key] == runtime.get(key)


def test_config_inspection_uses_component_resolution(tmp_path):
    from cli.commands.config import _summarize_yaml

    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"model": {
        "model_type": "layerwise", "generator_core": "action_flow",
        "understander_backend": "auto", "vlm_config": {"backend": "qwen3_vl"},
        "visual_memory": {"type": "video_vit", "temporal_attn_mode": "joint_causal"},
    }}))
    summary = _summarize_yaml("models", path)
    assert summary["understander_backend"] == "qwen3_vl"
    assert summary["visual_memory"]["temporal_attn_mode"] == "joint_causal"


def test_training_overrides_accept_only_canonical_data_scope():
    from cli.core.config import _parse_override
    from cli.core.errors import CliError

    assert _parse_override("data.action_horizon=16") == ("data", "action_horizon", 16)
    with pytest.raises(CliError, match="dataset"):
        _parse_override("dataset.action_horizon=16")


@pytest.mark.parametrize("prompt", ["openpi_pi05_state_instruction.py", "action_token_state_instruction.py"])
def test_understander_bundle_uses_action_ce_without_a_generator(prompt) -> None:
    from enactive.core.config.composition import explain_model_config

    model = _load("scripts/configs/models/enactive_understander__paligemma_native_und_state.yaml")
    runtime = _load("scripts/configs/runtime/vla__autoregressive_action_fast.yaml")
    runtime["runtime"]["prompt_path"] = f"scripts/configs/prompts/{prompt}"
    report = validate_config_bundle(model_config=model, runtime_config=runtime, repo=REPO_ROOT)
    assert report.ok, report.to_dict()
    explained = explain_model_config(model)
    assert "generator" not in explained["components"]
    assert explained["components"]["action_head"] == ["autoregressive_tokens"]
    assert explained["components"]["state_input"] == ["und"]
    assert runtime["runtime"]["objectives"]["action"] == 1.0
    assert runtime["runtime"]["objectives"]["language"]["weight"] == 0.0


@pytest.mark.parametrize(
    ("scope", "key", "value"),
    [
        ("model", "state_input_mode", "gen"),
        ("model", "geometry_memory", {"type": "vggt_omega", "enabled": True}),
        ("model", "generator_hidden_size", 1024),
        ("model", "action_token_max_length", 0),
        ("runtime", "context_mix", {"fut_only": 1.0}),
        ("runtime", "context_mix", {"cot": 1.0}),
        ("runtime", "action_token_max_length", 512),
        ("runtime", "rtc_training_max_delay_steps", 1),
        ("runtime", "enable_knowledge_insulation", True),
        ("runtime", "tune_dit", True),
    ],
)
def test_understander_bundle_rejects_unimplemented_components(scope, key, value) -> None:
    model = _load("scripts/configs/models/enactive_understander__paligemma_native_und_state.yaml")
    runtime = _load("scripts/configs/runtime/vla__autoregressive_action_fast.yaml")
    (model if scope == "model" else runtime)[scope][key] = value
    report = validate_config_bundle(model_config=model, runtime_config=runtime, repo=REPO_ROOT)
    assert not report.ok
    assert any(issue.location.startswith(f"{scope}.") for issue in report.errors)


@pytest.mark.parametrize("backend", ["paligemma", "paligemma2", "qwen3_vl", "qwen3_5", "gemma3"])
@pytest.mark.parametrize("visual", ["native", "video_vit"])
def test_understander_declared_backends_compose(backend, visual) -> None:
    from enactive.core.config.composition import compose_model_config

    model = _load("scripts/configs/models/enactive_understander__paligemma_native_und_state.yaml")
    composed = compose_model_config(model, selections={"vlm_backend": backend, "state_input": "und", "visual_memory": visual})
    report = validate_config_bundle(model_config=composed, repo=REPO_ROOT)
    assert report.ok, report.to_dict()
    filename = f"enactive_understander__{backend}_{visual}_und_state.yaml"
    assert not model_config_filename_errors(filename, composed["model"])
    wrong_visual = "native" if visual == "video_vit" else "video_vit"
    assert "visual-memory slot mismatches YAML" in model_config_filename_errors(
        filename.replace(f"_{visual}_und_state", f"_{wrong_visual}_und_state"), composed["model"],
    )


@pytest.mark.parametrize("field,value", [
    ("dual_action_core", "joint_attention_dit"),
    ("dreamzero_init_config", {"action_dim": 7}),
    ("cosmos3_gen_attn_mask_mode", "condition_block_causal"),
    ("generator_init_config", {"generator_cfg": {"component_type": "dreamzero_generator"}}),
])
def test_model_bundle_rejects_retired_internal_configuration(field, value):
    report = validate_config_bundle(
        model_config={"model": {"model_type": "generator", field: value}},
        repo=REPO_ROOT,
    )
    assert any(
        issue.code == "model.structure" and "Retired internal model" in issue.message
        for issue in report.errors
    )


def test_training_rejects_user_supplied_state_prompt_width():
    from enactive.training.sft.cli_config import flatten_config_mapping

    config = {"model": {"model_type": "understander", "understander_state_prompt_dims": 13}}
    report = validate_config_bundle(model_config=config, repo=REPO_ROOT)
    assert any(issue.location == "model.understander_state_prompt_dims" for issue in report.errors)
    with pytest.raises(ValueError, match="Training derives the state prompt width from Data"):
        flatten_config_mapping(config, scope="model")


@pytest.mark.parametrize("backend", ["gemma3", "paligemma2", "qwen3_5"])
def test_backend_selection_agrees_in_model_inspection_and_fsdp(backend):
    from enactive.core.config.composition import selected_components
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    model = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "understander_backend": "auto", "vlm_config": {"backend": backend},
    }
    config = ActionFlowConfig(understander_backend="auto", vlm_config={"backend": backend})
    assert config.understander_backend == backend
    assert selected_components({"model": model})["vlm_backend"] == [backend]
    assert model_fsdp_wrap_classes(model) == model_fsdp_wrap_classes({"understander_backend": backend})


def test_backend_selection_rejects_conflicting_declarations():
    from enactive.core.config.composition import selected_components
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    model = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "understander_backend": "paligemma", "vlm_config": {"backend": "gemma3"},
    }
    for resolve in (selected_components, model_fsdp_wrap_classes):
        with pytest.raises(ValueError, match="conflicts"):
            resolve(model)
    with pytest.raises(ValueError, match="conflicts"):
        ActionFlowConfig(understander_backend="paligemma", vlm_config={"backend": "gemma3"})


@pytest.mark.parametrize("backend", [
    "qwen", "qwen3", "qwen3vl", "qwen3_vl_2b", "qwen3.5", "qwen35",
    "pali_gemma", "pali_gemma2", "gemma_3", "qwen3-vl", "QWEN3_VL", " qwen3_vl ", "",
])
def test_retired_vlm_names_are_rejected_across_public_selection_boundaries(backend):
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.core.config.composition import compose_model_config, selected_components
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from enactive.modeling.models.understander.config import UnderstanderConfig

    model = {"model_type": "layerwise", "generator_core": "action_flow"}
    with pytest.raises(ValueError, match="Unsupported VLM backend"):
        build_understander_backend(backend)
    with pytest.raises(ValueError, match="Unsupported VLM backend"):
        compose_model_config(model, selections={"vlm_backend": backend})
    for selection in ({"understander_backend": backend}, {"vlm_config": {"backend": backend}}):
        for config_type in (ActionFlowConfig, VideoActionFlowConfig, ConditionedConfig, UnderstanderConfig):
            with pytest.raises(ValueError, match="Unsupported VLM backend"):
                config_type(**selection)
        configured = {**model, **selection}
        for resolve in (selected_components, model_fsdp_wrap_classes):
            with pytest.raises(ValueError, match="Unsupported VLM backend"):
                resolve(configured)
        report = validate_config_bundle(model_config={"model": configured}, repo=REPO_ROOT)
        assert any("Unsupported VLM backend" in issue.message for issue in report.errors)


@pytest.mark.parametrize("source,expected", [
    ({"model_type": "qwen3vl"}, "qwen3_vl"),
    ({"model_type": "qwen3.5"}, "qwen3_5"),
    ({"model_type": "pali_gemma"}, "paligemma"),
    ({"model_type": "paligemma", "text_config": {"model_type": "gemma2"}}, "paligemma2"),
    ({"architectures": ["Gemma3ForConditionalGeneration"]}, "gemma3"),
])
def test_external_hf_config_markers_resolve_to_buildable_canonical_backend(source, expected):
    from enactive.modeling.components.vlm import build_understander_backend, infer_understander_backend_name_from_hf_config

    resolved = infer_understander_backend_name_from_hf_config(source)
    assert resolved == expected
    assert build_understander_backend(resolved).name == expected
