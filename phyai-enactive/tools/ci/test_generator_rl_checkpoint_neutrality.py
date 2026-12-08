from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import yaml

from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload
from enactive.modeling.models.common.component_factory import (
    build_component,
    register_component_type,
)
from enactive.modeling.models.generator.init_export import (
    _load_action_horizon_from_data_yaml,
    retarget_generator_init_config,
)


ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_DIR = ROOT / "scripts/configs/models"
RL_CONFIG_DIR = ROOT / "scripts/configs/rl"


def _contains_hydra_directive(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key in {"_target_", "_convert_", "_recursive_"}
            or _contains_hydra_directive(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_hydra_directive(item) for item in value)
    return False


def test_generator_init_configs_use_neutral_component_specs() -> None:
    from enactive.modeling.components.catalog import get_component_spec
    from enactive.core.config.composition import selected_components
    from enactive.modeling.models.generator.composition import generator_template_structure

    paths = sorted(MODEL_CONFIG_DIR.glob("enactive_generator__*.yaml"))
    assert len(paths) == 3

    for path in paths:
        model = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
        init_config = model["generator_init_config"]
        assert not _contains_hydra_directive(init_config)
        assert init_config["understander_cfg"]["component_type"] == "null_understander"
        structure = generator_template_structure(init_config)
        assert structure["generator_cfg"]["component_type"] == "causal_video_action_generator"
        assert structure["generator_cfg"]["config"]["component_type"] == "causal_video_action_generator_config"
        assert "model_name_or_path" not in model
        assert_brand_neutral_checkpoint_payload(init_config, artifact_name=path.name)
        selected = selected_components(model)["generator"]
        assert selected == ["wan_video_action"]
        assert get_component_spec("generator", selected[0]).source == "enactive.modeling.models.generator"


def test_null_understander_checkpoint_roundtrip(tmp_path: Path) -> None:
    import torch

    from enactive.modeling.models.generator.component_registry import register_generator_component_types
    from enactive.modeling.models.generator.config import GeneratorConfig

    register_generator_component_types()
    GeneratorConfig().save_pretrained(tmp_path)
    restored = GeneratorConfig.from_pretrained(tmp_path)
    component = build_component(restored.understander_cfg)
    inputs = component.prepare_input({"action": torch.ones(2, 4)})

    assert restored.understander_cfg == {"component_type": "null_understander"}
    assert component(inputs)["understander_features"].shape == (2, 1, 0)
    assert not component.state_dict()
    with pytest.raises(ValueError, match="unknown component_type"):
        build_component({"component_type": "identity_understander"})


@pytest.fixture
def wan_export_template():
    preset = MODEL_CONFIG_DIR / "enactive_generator__wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14_droid.yaml"
    return yaml.safe_load(preset.read_text(encoding="utf-8"))["model"]["generator_init_config"]


def test_generator_export_template_receives_data_owned_horizon(tmp_path: Path, wan_export_template) -> None:
    data_path = tmp_path / "data.yaml"
    data_path.write_text("action_horizon: 48\ndatasets: []\n", encoding="utf-8")
    resolved = retarget_generator_init_config(
        wan_export_template,
        action_dim=32,
        action_horizon=_load_action_horizon_from_data_yaml(str(data_path)),
    )

    assert resolved["action_horizon"] == 48
    assert resolved["generator_cfg"]["config"]["action_horizon"] == 48
    assert "action_horizon" not in wan_export_template


def test_generator_export_rejects_horizon_incompatible_with_model_blocks(wan_export_template) -> None:
    with pytest.raises(ValueError, match="num_action_per_block=24"):
        retarget_generator_init_config(
            wan_export_template,
            action_dim=32,
            action_horizon=50,
        )


def test_component_factory_keeps_runtime_targets_out_of_specs() -> None:
    register_component_type(
        "neutral_test_leaf",
        lambda value: {"value": value},
        recursive=False,
        force=True,
    )
    register_component_type(
        "neutral_test_pair",
        lambda left, right: (left, right),
        force=True,
    )
    spec = {
        "component_type": "neutral_test_pair",
        "left": 1,
        "right": {"component_type": "neutral_test_leaf", "value": 2},
    }

    assert build_component(spec) == (1, {"value": 2})
    assert_brand_neutral_checkpoint_payload(spec, artifact_name="component_spec")


def test_rl_configs_use_neutral_flow_adapter() -> None:
    paths = sorted(RL_CONFIG_DIR.glob("*.yaml"))
    assert paths
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        rollout = config.get("rollout") or {}
        if "action_rollout_adapter" in rollout:
            assert rollout["action_rollout_adapter"] == "flow_matching"


@pytest.mark.parametrize("adapter", ["flow_matching", "pi_flow"])
def test_rl_flow_adapter_parser_accepts_only_canonical_name(adapter) -> None:
    from enactive.training.rl.config import _resolve_rollout_contract

    rollout = {"action_rollout_adapter": adapter}
    policy = {"action_rollout_adapter": "flow_matching", "valid_action_dim": 4, "checkpoint_num_inference_steps": 5}
    if adapter == "flow_matching":
        assert _resolve_rollout_contract(rollout, policy)["action_rollout_adapter"] == adapter
    else:
        with pytest.raises(ValueError, match="action_rollout_adapter is derived from the checkpoint as 'flow_matching'"):
            _resolve_rollout_contract(rollout, policy)


def test_rl_configs_use_only_the_shared_history_override() -> None:
    from enactive.training.rl.config import resolve_rl_visual_memory_history_override

    for path in sorted(RL_CONFIG_DIR.glob("*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        override = resolve_rl_visual_memory_history_override(config.get("model") or {})
        if override is not None:
            assert override["views"] == ["front"]
            assert "sampling" in override


def test_rl_wrapper_attribute_defines_checkpoint_prefix() -> None:
    source_path = ROOT / "enactive/training/rl/policies/enactive.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    attributes = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"
    }
    assert "policy_model" in attributes
    assert "".join(("en", "active_model")) not in attributes


def test_rl_state_extractor_accepts_only_policy_model_prefix() -> None:
    torch = pytest.importorskip("torch")
    from enactive.training.rl.checkpoint import extract_policy_model_state_dict

    tensor = torch.ones(1)
    extracted = extract_policy_model_state_dict(
        {
            "policy_model.generator.weight": tensor,
            "value_head.weight": tensor,
        }
    )
    assert extracted == {"generator.weight": tensor}

    non_policy_prefix = "".join(("en", "active_model."))
    with pytest.raises(ValueError, match="does not contain policy_model wrapper weights"):
        extract_policy_model_state_dict({f"{non_policy_prefix}generator.weight": tensor})


def test_checkpoint_cli_uses_neutral_default_output() -> None:
    source = (ROOT / "cli/commands/rl.py").read_text(encoding="utf-8")
    assert 'default=Path("output/policy-rl-export")' in source


def test_rl_export_runs_final_directory_neutrality_check() -> None:
    source_path = ROOT / "enactive/training/rl/checkpoint.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assert_brand_neutral_checkpoint_directory"
    ]
    assert calls


def test_rl_runner_finalizes_source_with_the_real_global_step() -> None:
    source_path = ROOT / "enactive/training/rl/rlinf/runners.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "export_policy_checkpoint"
    ]
    assert len(calls) == 1
    keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    assert isinstance(keywords["global_step"], ast.Call)
    assert isinstance(keywords["finalize_source"], ast.Constant)
    assert keywords["finalize_source"].value is True
