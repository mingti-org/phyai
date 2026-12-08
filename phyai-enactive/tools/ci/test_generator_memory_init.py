"""Shared action-flow initialization preserves the source policy and its contracts."""
import json

import pytest
import torch

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.schema import CHECKPOINT_MANIFEST_FILENAME, NORMALIZATION_FILENAME
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.layerwise.action_flow import init_export
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory


@pytest.fixture
def source_policy(tmp_path, monkeypatch):
    config = _tiny_action_flow_generator_memory().to_dict()
    config["generator_memory"] = {"type": "none"}
    config["prompt_path"] = "cot_10img_current4view.py"
    config["inference_context_mix"] = "none=1.0"
    config["visual_memory"] = {"type": "native", "history": {
        "num_frames": 10, "views": ["front"], "sampling": {
            "mode": "latest", "include_current": True, "distance_metric": "xy_arc",
            "pad_mode": "boundary", "debug": {"legacy": True},
        },
    }}
    model = LayerwiseModel(ActionFlowConfig(**config))
    path = tmp_path / "source"
    model.save_pretrained(path)
    stats = {"schema": "navigation_normalization_v1", "tasks": {"vln": {
        "state": {"min": [-1] * 4, "max": [1] * 4},
        "action": {"q01": [-1] * 4, "q99": [1] * 4},
    }}}
    write_policy_export_contract(
        path, artifact_stage="converted_policy", action_horizon=3,
        runtime={"online_policy_contract": "navigation", "visual_memory": config["visual_memory"],
                 "understander_memory_size": 10}, normalization_payload=stats,
    )

    class Processor:
        def save_pretrained(self, destination):
            (init_export.Path(destination) / "preprocessor_config.json").write_text("{}")

    monkeypatch.setattr(init_export.AutoProcessor, "from_pretrained", lambda *a, **k: Processor())
    return path, model, stats


def _snapshot(path):
    return {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}


@pytest.mark.parametrize("memory_type", ["none", "ttt"])
def test_shared_source_initialization_preserves_weights_defaults_and_strict_reload(source_policy, tmp_path, memory_type):
    source, model, stats = source_policy
    before = _snapshot(source)
    output = tmp_path / "output"
    memory = {"type": memory_type, "fast_hidden_size": 4} if memory_type == "ttt" else {"type": "none"}
    init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(output),
                               generator_memory=memory, verify=True, device="cpu")
    loaded, info = load_enactive_model(str(output), output_loading_info=True, torch_dtype=torch.bfloat16)
    assert info["missing_keys"] == [] and info["unexpected_keys"] == []
    assert loaded.config.generator_core == "action_flow"
    assert loaded.config.generator_memory["type"] == memory_type
    assert loaded.config.prompt_path == model.config.prompt_path
    assert loaded.config.visual_memory == model.config.visual_memory
    assert loaded.config.inference_context_mix == model.config.inference_context_mix
    assert loaded.config.dit_config["generator_cfg"]["flow_matching_padding_mode"] == model.config.dit_config["generator_cfg"]["flow_matching_padding_mode"]
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    added = set(loaded.state_dict()) - set(model.state_dict())
    assert bool(added) is (memory_type == "ttt")
    assert all(name.startswith("generator.flow_model.generator_memory.") for name in added)
    assert not any("fast_state" in name for name in loaded.state_dict())
    assert json.loads((output / NORMALIZATION_FILENAME).read_text()) == stats
    assert _snapshot(source) == before
    assert not (output / "optimizer.pt").exists()


def test_source_initialization_applies_only_explicit_input_recipe_overrides(source_policy, tmp_path):
    source, model, _ = source_policy
    before = _snapshot(source)
    visual = {"history": {"num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}}}
    output = tmp_path / "output"
    init_export.export_action_flow_init(
        source_checkpoint=str(source), output_dir=str(output), generator_memory={"type": "ttt"},
        prompt_path="cot_current4view_only.py", visual_memory=visual, inference_context_mix="none=1.0",
        action_horizon=5, device="cpu", verify=True,
    )
    loaded = load_enactive_model(str(output), torch_dtype=torch.bfloat16)
    assert loaded.config.prompt_path == "cot_current4view_only.py"
    assert loaded.config.visual_memory["history"]["num_frames"] == 1
    loaded.validate_training_action_horizon(5)
    for name, tensor in model.named_parameters():
        torch.testing.assert_close(dict(loaded.named_parameters())[name], tensor, rtol=0, atol=0)
    assert loaded.generator.flow_model.traj_max.shape == (5, 4)
    runtime = json.loads((output / CHECKPOINT_MANIFEST_FILENAME).read_text())["runtime"]
    assert runtime["action_horizon"] == 5 and runtime["understander_memory_size"] == 1
    assert _snapshot(source) == before


def test_shared_reexport_replaces_sidecar_symlinks_and_removes_absent_sidecars(source_policy, tmp_path):
    source, _, _ = source_policy
    tokenizer = source / "action_tokenizer_config.json"
    tokenizer.write_text('{"version":"A"}')
    output = tmp_path / "output"
    kwargs = dict(source_checkpoint=str(source), output_dir=str(output), device="cpu")
    init_export.export_action_flow_init(**kwargs)
    target = output / tokenizer.name
    external = tmp_path / "external.json"
    external.write_text('{"version":"external"}')
    target.unlink()
    target.symlink_to(external)
    tokenizer.write_text('{"version":"B"}')
    init_export.export_action_flow_init(**kwargs)
    assert not target.is_symlink()
    assert json.loads(target.read_text())["version"] == "B"
    assert json.loads(external.read_text())["version"] == "external"
    tokenizer.unlink()
    init_export.export_action_flow_init(**kwargs)
    assert not target.exists()


def test_failed_reexport_revokes_completion_and_preserves_source(source_policy, tmp_path):
    source, _, _ = source_policy
    before = _snapshot(source)
    output = tmp_path / "output"
    init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(output), device="cpu")
    (output / "action_tokenizer_config.json").mkdir()
    with pytest.raises(OSError):
        init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(output), device="cpu")
    assert not (output / CHECKPOINT_MANIFEST_FILENAME).exists()
    assert _snapshot(source) == before


def test_initialization_stage_remains_eligible_for_data_statistics(source_policy, tmp_path, monkeypatch):
    from enactive.core.common.navigation_normalization import NavigationStats
    from enactive.data.trajectory.sharded import navigation_stats
    from enactive.training.sft.navigation_normalization import prepare_navigation_training_config

    source, _, _ = source_policy
    write_policy_export_contract(source, artifact_stage="initialization", action_horizon=3,
                                 runtime={"online_policy_contract": "navigation"})
    output = tmp_path / "output"
    init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(output),
                               generator_memory={"type": "ttt"}, device="cpu")
    manifest = json.loads((output / CHECKPOINT_MANIFEST_FILENAME).read_text())
    assert manifest["runtime"]["artifact_stage"] == "initialization"
    assert not manifest.get("normalization_file")
    stats = NavigationStats((-1,) * 4, (1,) * 4, (-2,) * 4, (2,) * 4)
    monkeypatch.setattr(navigation_stats, "prepare_task_statistics", lambda *a, **kw: (stats, {}))
    config = {"action_horizon": 16, "datasets": [
        {"adapter": "habitat_discrete_pose", "navigation_task": "vln", "path": "synthetic"},
    ]}
    resolved = prepare_navigation_training_config(config, checkpoint=output, resume=False, output_dir=tmp_path / "run")
    assert resolved["_navigation_normalization_sources"]["vln"]["source"] == "data"
    assert resolved["_navigation_normalization"]["tasks"]["vln"] == stats.to_dict()


def test_initialization_rejects_in_place_source_and_conflicting_sources(source_policy, tmp_path):
    source, _, _ = source_policy
    with pytest.raises(ValueError, match="must differ"):
        init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(source), device="cpu")
    with pytest.raises(ValueError, match="Choose"):
        init_export.export_action_flow_init(source_checkpoint=str(source), vlm_path="vlm", output_dir=str(tmp_path / "out"))


@pytest.mark.parametrize("name", ["num_layers", "hidden_size", "inner_lr_granularity", "fast_state_dtype"])
def test_memory_dimensions_and_algorithm_invariants_are_not_user_configuration(name):
    with pytest.raises(ValueError, match=name):
        ActionFlowConfig(generator_memory={"type": "ttt", name: 2})


@pytest.mark.parametrize("name", ["generator_hidden_size", "generator_intermediate_size"])
def test_source_initialization_rejects_explicit_width_change(source_policy, tmp_path, name):
    source, _, _ = source_policy
    with pytest.raises(ValueError, match=name):
        init_export.export_action_flow_init(source_checkpoint=str(source), output_dir=str(tmp_path / "output"),
                                   device="cpu", **{name: 4096})


def test_source_initialization_rejects_proprio_projection_change_before_writing(source_policy, tmp_path):
    source, model, stats = source_policy
    config = model.config.to_dict()
    config["visual_memory"]["type"] = "video_vit"
    model = LayerwiseModel(ActionFlowConfig.from_dict(config))
    model.save_pretrained(source)
    write_policy_export_contract(
        source, artifact_stage="converted_policy", action_horizon=3,
        runtime={"online_policy_contract": "navigation", "visual_memory": model.config.visual_memory},
        normalization_payload=stats,
    )
    before = _snapshot(source)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="history.include_proprio"):
        init_export.export_action_flow_init(
            source_checkpoint=str(source), output_dir=str(output), device="cpu",
            visual_memory={"history": {**model.config.visual_memory["history"], "include_proprio": True}},
        )
    assert not output.exists()
    assert _snapshot(source) == before


def test_memory_reexport_preserves_trained_memory_and_rejects_architecture_changes(source_policy, tmp_path):
    source, _, _ = source_policy
    memory_path = tmp_path / "memory"
    memory_config = {"type": "ttt", "fast_hidden_size": 4}
    init_export.export_action_flow_init(
        source_checkpoint=str(source), output_dir=str(memory_path),
        generator_memory=memory_config, device="cpu",
    )
    model = load_enactive_model(str(memory_path), torch_dtype=torch.bfloat16)
    with torch.no_grad():
        model.generator_memory_module().register_tokens.add_(0.5)
    model.save_pretrained(memory_path)
    output = tmp_path / "reexport"
    init_export.export_action_flow_init(
        source_checkpoint=str(memory_path), output_dir=str(output),
        generator_memory=memory_config, device="cpu", verify=True,
    )
    loaded = load_enactive_model(str(output), torch_dtype=torch.bfloat16)
    assert set(model.state_dict()) == set(loaded.state_dict())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name], rtol=0, atol=0)

    rejected = tmp_path / "rejected"
    for requested in ({"type": "none"}, {"type": "ttt", "fast_hidden_size": 8}):
        with pytest.raises(ValueError, match="preserve existing generator_memory"):
            init_export.export_action_flow_init(
                source_checkpoint=str(memory_path), output_dir=str(rejected),
                generator_memory=requested, device="cpu",
            )
        assert not rejected.exists()


def test_memory_source_export_never_repairs_missing_checkpoint_weights(source_policy, tmp_path):
    from safetensors.torch import load_file, save_file

    source, _, _ = source_policy
    memory_path = tmp_path / "memory"
    init_export.export_action_flow_init(
        source_checkpoint=str(source), output_dir=str(memory_path),
        generator_memory={"type": "ttt"}, device="cpu",
    )
    weights_path = memory_path / "model.safetensors"
    weights = load_file(weights_path)
    missing_key = "generator.flow_model.generator_memory.register_tokens"
    weights.pop(missing_key)
    save_file(weights, weights_path, metadata={"format": "pt"})
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="generator_memory.register_tokens"):
        init_export.export_action_flow_init(
            source_checkpoint=str(memory_path), output_dir=str(output),
            generator_memory={"type": "ttt"}, device="cpu",
        )
    assert not output.exists()
