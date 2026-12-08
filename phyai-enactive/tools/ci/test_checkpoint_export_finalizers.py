from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    assert_brand_neutral_checkpoint_directory,
)


ROOT = Path(__file__).resolve().parents[2]
POLICY_EXPORTERS = (
    ("enactive/modeling/models/layerwise/action_flow/init_export.py", "export_action_flow_init", "initialization"),
    ("enactive/modeling/models/layerwise/init_export.py", "export_layerwise_source_init", {"initialization", "converted_policy"}),
    ("enactive/modeling/models/conditioned/init_export.py", "export_conditioned_init", {"initialization", "converted_policy"}),
    ("enactive/modeling/models/generator/init_export.py", "export_generator_init", "initialization"),
    ("enactive/modeling/models/layerwise/video_action_flow/init_export.py", "_export_omni_init", "initialization"),
    ("enactive/modeling/models/layerwise/video_action_flow/init_export.py", "_export_video_init", "initialization"),
    ("enactive/modeling/models/tiny/model.py", "export_init_checkpoint", "initialization"),
    ("tools/dreamzero/convert_checkpoint.py", "main", "converted_policy"),
    ("tools/openpi/convert_openpi_pi05_to_policy.py", "main", "converted_policy"),
    ("tools/opendm/convert_dm05_to_pi.py", "main", "initialization"),
)
COMPONENT_EXPORTERS = (("enactive/modeling/models/conditioned/generator_init_export.py", "export_conditioned_generator_init"),)
ARTIFACT_WRITERS = {
    "_copy_sidecars",
    "_save_sharded_safetensors",
    "copy",
    "copy2",
    "copyfile",
    "dump",
    "save_pretrained",
    "write_bytes",
    "write_text",
}


def _call_name(call: ast.Call) -> str | None:
    function = call.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return None


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(matches) == 1, f"expected exactly one {name} definition"
    return matches[0]


def _calls(function: ast.FunctionDef, name: str) -> list[ast.Call]:
    return [node for node in ast.walk(function) if isinstance(node, ast.Call) and _call_name(node) == name]


def _literal_keyword(call: ast.Call, name: str):
    keyword = next((item for item in call.keywords if item.arg == name), None)
    assert keyword is not None, f"missing required {name}= keyword"
    return ast.literal_eval(keyword.value)


@pytest.mark.parametrize(
    ("relative_path", "function_name", "artifact_stage"),
    POLICY_EXPORTERS,
)
def test_policy_exporter_publishes_manifest_then_finalizes(
    relative_path: str,
    function_name: str,
    artifact_stage: str,
) -> None:
    source_path = ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, function_name)

    beginners = _calls(function, "begin_policy_export")
    writers = _calls(function, "write_policy_export_contract")
    finalizers = _calls(function, "finalize_policy_checkpoint")
    assert len(beginners) == 1, f"{relative_path}:{function_name} must revoke an older completion record once"
    assert len(writers) == 1, f"{relative_path}:{function_name} must publish one complete policy manifest"
    assert len(finalizers) == 1, f"{relative_path}:{function_name} must call the strict policy finalizer once"
    writer = writers[0]
    finalizer = finalizers[0]
    stage_value = next(item.value for item in writer.keywords if item.arg == "artifact_stage")
    if isinstance(stage_value, ast.Name):
        assigned = [node.value for node in ast.walk(function) if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == stage_value.id for target in node.targets)]
        literals = [value for node in assigned for value in
                    ((node.body, node.orelse) if isinstance(node, ast.IfExp) else (node,))]
        assert {ast.literal_eval(value) for value in literals} == artifact_stage
    elif isinstance(stage_value, ast.IfExp):
        assert {ast.literal_eval(stage_value.body), ast.literal_eval(stage_value.orelse)} == artifact_stage
    else:
        assert ast.literal_eval(stage_value) == artifact_stage
    assert next((item for item in writer.keywords if item.arg == "action_horizon"), None), (
        f"{relative_path}:{function_name} must record its known action_horizon"
    )

    artifact_writes = [
        node for node in ast.walk(function) if isinstance(node, ast.Call) and _call_name(node) in ARTIFACT_WRITERS
    ]
    assert artifact_writes, f"{relative_path}:{function_name} has no recognized artifact writer"
    assert beginners[0].lineno < min(node.lineno for node in artifact_writes), (
        f"{relative_path}:{function_name} must revoke the old manifest before rewriting artifacts"
    )
    assert writer.lineno > max(node.lineno for node in artifact_writes), (
        f"{relative_path}:{function_name} must publish the manifest after every artifact"
    )
    assert finalizer.lineno > writer.lineno, (
        f"{relative_path}:{function_name} must run the read-only finalizer after manifest publication"
    )
    assert _literal_keyword(finalizer, "purpose") == "load", (
        f"{relative_path}:{function_name} must verify that the exported policy is loadable"
    )


@pytest.mark.parametrize(("relative_path", "function_name"), COMPONENT_EXPORTERS)
def test_component_exporter_keeps_the_component_contract(
    relative_path: str,
    function_name: str,
) -> None:
    source_path = ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, function_name)

    writers = _calls(function, "write_conditioned_generator_component_manifest")
    finalizers = _calls(function, "finalize_conditioned_generator_component_checkpoint")
    beginners = _calls(function, "begin_conditioned_generator_component_export")
    assert len(beginners) == 1
    assert len(writers) == len(finalizers) == 1
    artifact_writes = [
        node for node in ast.walk(function) if isinstance(node, ast.Call) and _call_name(node) in ARTIFACT_WRITERS
    ]
    assert artifact_writes
    assert beginners[0].lineno < min(node.lineno for node in artifact_writes)
    assert beginners[0].lineno < writers[0].lineno
    assert finalizers[0].lineno > writers[0].lineno
    assert not _calls(function, "write_policy_export_contract")
    assert not _calls(function, "finalize_policy_checkpoint")


def test_begin_policy_export_revokes_a_previously_loadable_policy(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    from enactive.core.checkpoint.export import begin_policy_export
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.tiny.model import EnactiveTiny

    checkpoint_dir = tmp_path / "tiny-init"
    EnactiveTiny.export_init_checkpoint(checkpoint_dir)
    assert finalize_policy_checkpoint(checkpoint_dir, purpose="load")

    begin_policy_export(checkpoint_dir)

    assert not (checkpoint_dir / "checkpoint_manifest.json").exists()
    with pytest.raises(FileNotFoundError, match="checkpoint_manifest.json"):
        finalize_policy_checkpoint(checkpoint_dir, purpose="load")


def test_policy_export_refuses_to_overwrite_a_component_identity(tmp_path: Path) -> None:
    from enactive.core.checkpoint.export import begin_policy_export

    checkpoint_dir = tmp_path / "component"
    checkpoint_dir.mkdir()
    component_manifest = checkpoint_dir / "component_manifest.json"
    component_manifest.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Component artifact"):
        begin_policy_export(checkpoint_dir)

    assert component_manifest.is_file()
    assert not (checkpoint_dir / "checkpoint_manifest.json").exists()


def test_policy_export_contract_writes_local_manifest_without_fake_normalization(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    pytest.importorskip("transformers")
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint

    checkpoint_dir = tmp_path / "policy-init"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny"}),
        encoding="utf-8",
    )
    safetensors_torch.save_file(
        {"model.weight": torch.zeros(1)},
        str(checkpoint_dir / "model.safetensors"),
    )
    (checkpoint_dir / "normalization.json").write_text("{}", encoding="utf-8")

    write_policy_export_contract(
        checkpoint_dir,
        artifact_stage="initialization",
        action_horizon=4,
    )

    manifest = json.loads((checkpoint_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": "tiny",
        "metadata_file": "vla_metadata.json",
        "runtime": {
            "artifact_stage": "initialization",
            "action_horizon": 4,
            "online_policy_contract": "navigation",
        },
    }
    assert json.loads((checkpoint_dir / "vla_metadata.json").read_text(encoding="utf-8")) == {}
    assert not (checkpoint_dir / "normalization.json").exists()
    assert not (checkpoint_dir / "component_manifest.json").exists()
    assert finalize_policy_checkpoint(checkpoint_dir, purpose="load") == manifest


def test_policy_export_contract_publishes_real_policy_input_sidecars(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    pytest.importorskip("transformers")
    from enactive.core.checkpoint.export import write_policy_export_contract

    checkpoint_dir = tmp_path / "policy-converted"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny"}),
        encoding="utf-8",
    )
    safetensors_torch.save_file(
        {"model.weight": torch.zeros(1)},
        str(checkpoint_dir / "model.safetensors"),
    )
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"tokenizer")

    manifest = write_policy_export_contract(
        checkpoint_dir,
        artifact_stage="converted_policy",
        action_horizon=10,
        normalization_payload={
            "state": {"q01": [0.0], "q99": [1.0]},
            "actions": {"q01": [0.0], "q99": [1.0]},
        },
        policy_tokenizer_path=tokenizer,
    )

    assert manifest["normalization_file"] == "normalization.json"
    assert manifest["runtime"]["policy_tokenizer_file"] == "policy_tokenizer.model"
    assert (checkpoint_dir / "policy_tokenizer.model").read_bytes() == b"tokenizer"
    assert json.loads((checkpoint_dir / "normalization.json").read_text())["actions"]["q99"] == [1.0]


def test_reference_libero_sidecars_are_normalized_for_policy_runtime(tmp_path: Path) -> None:
    from tools.openpi.convert_openpi_pi05_to_policy import (
        _load_policy_normalization,
        _resolve_policy_sidecars,
    )

    source = tmp_path / "reference"
    stats = source / "physical-intelligence" / "libero" / "norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {"q01": [0.0], "q99": [1.0]},
                    "actions": {"q01": [-1.0], "q99": [1.0]},
                }
            }
        ),
        encoding="utf-8",
    )
    tokenizer = source / "paligemma_tokenizer.model"
    tokenizer.write_bytes(b"tokenizer")

    normalization_path, tokenizer_path = _resolve_policy_sidecars(
        source_dir=source,
        normalization_json=None,
        policy_tokenizer=None,
        discrete_state_input=False,
    )

    assert normalization_path == stats
    assert tokenizer_path == tokenizer
    assert _load_policy_normalization(stats) == {
        "state": {"q01": [0.0], "q99": [1.0]},
        "actions": {"q01": [-1.0], "q99": [1.0]},
    }


def test_continuous_openpi_conversion_never_uses_repository_global_sidecars(
    tmp_path: Path,
) -> None:
    from tools.openpi.convert_openpi_pi05_to_policy import _resolve_policy_sidecars

    with pytest.raises(FileNotFoundError, match="--normalization-json.*--policy-tokenizer"):
        _resolve_policy_sidecars(
            source_dir=tmp_path / "unrelated-checkpoint",
            normalization_json=None,
            policy_tokenizer=None,
            discrete_state_input=False,
        )


def test_discrete_openpi_conversion_derives_prompt_width_from_sidecar(tmp_path: Path) -> None:
    from tools.openpi.convert_openpi_pi05_to_policy import _load_policy_normalization, build_policy_pi05_config

    stats = tmp_path / "norm_stats.json"
    stats.write_text(json.dumps({"norm_stats": {
        "state": {"q01": [0.0] * 32, "q99": [1.0] * 13 + [0.0] * 19},
        "actions": {"q01": [-1.0], "q99": [1.0]},
    }}))
    config = build_policy_pi05_config(normalization_payload=_load_policy_normalization(stats))
    assert config.to_dict()["understander_state_prompt_dims"] == 13


def test_tiny_init_export_publishes_a_loadable_policy(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.tiny.model import EnactiveTiny

    checkpoint_dir = tmp_path / "tiny-init"
    EnactiveTiny.export_init_checkpoint(checkpoint_dir, action_horizon=6)

    manifest = json.loads((checkpoint_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest["runtime"] == {
        "artifact_stage": "initialization",
        "action_horizon": 6,
        "online_policy_contract": "navigation",
    }
    assert (checkpoint_dir / "model.safetensors").is_file()
    assert (checkpoint_dir / "vla_metadata.json").is_file()
    assert not (checkpoint_dir / "component_manifest.json").exists()
    assert not (checkpoint_dir / "normalization.json").exists()
    assert finalize_policy_checkpoint(checkpoint_dir, purpose="load") == manifest


def test_directory_finalizer_rejects_a_late_copied_tokenizer_file(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "policy-init"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny"}),
        encoding="utf-8",
    )
    assert_brand_neutral_checkpoint_directory(checkpoint_dir)

    retired_name = "".join(("x", "nav"))
    (checkpoint_dir / "tokenizer_config.json").write_text(
        json.dumps({"source": f"/models/{retired_name}/tokenizer"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="forbidden fragments"):
        assert_brand_neutral_checkpoint_directory(checkpoint_dir)


def test_generic_periodic_manifest_callback_runs_after_ddp_marker_writer() -> None:
    source_path = ROOT / "enactive/training/sft/train_builder.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, "_create_vla_trainer")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

    def unique_line(name: str) -> int:
        matches = [node.lineno for node in calls if _call_name(node) == name]
        assert len(matches) == 1, f"expected exactly one {name} call"
        return matches[0]

    assert (
        unique_line("DDPCheckpointConsistencyCallback")
        < unique_line("VLACheckpointMetadataCallback")
        < unique_line("append_checkpoint_artifact_finalizer")
    )


@pytest.mark.parametrize(
    "builder_name",
    ["_build_conditioned_vla_session", "_build_model_ready_session"],
)
def test_every_generic_model_builder_uses_the_shared_checkpoint_callbacks(
    builder_name: str,
) -> None:
    source_path = ROOT / "enactive/training/sft/train_builder.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, builder_name)
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
    assert sum(_call_name(node) == "_create_vla_trainer" for node in calls) == 1


def test_video_vit_distill_checkpoint_publishes_manifest_after_model_and_tokenizer() -> None:
    source_path = ROOT / "scripts/entrypoints/train/train_video_vit_distill.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, "_save_checkpoint")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

    def lines(name: str) -> list[int]:
        return [node.lineno for node in calls if _call_name(node) == name]

    model_writes = lines("save_pretrained")
    beginners = lines("begin_policy_export")
    tokenizer_writes = lines("persist_action_tokenizer_config_once")
    manifests = lines("save_vla_checkpoint_metadata")
    finalizers = lines("finalize_policy_checkpoint")
    assert len(beginners) == 1
    assert len(model_writes) == 2
    assert len(tokenizer_writes) == len(manifests) == len(finalizers) == 1
    assert beginners[0] < min(model_writes)
    assert max(model_writes) < tokenizer_writes[0] < manifests[0] < finalizers[0]
    assert (
        _literal_keyword(
            next(node for node in calls if _call_name(node) == "finalize_policy_checkpoint"),
            "purpose",
        )
        == "load"
    )


def test_training_preflight_does_not_publish_a_policy_completion_manifest() -> None:
    source_path = ROOT / "enactive/training/sft/train_builder.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = _function(tree, "_prepare_checkpoint_metadata")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

    assert all(_call_name(node) != "save_vla_checkpoint_metadata" for node in calls)
