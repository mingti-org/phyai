from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cli.app import build_parser, run
from enactive.core.checkpoint.migrate import migrate_checkpoint_model_type
from enactive.core.checkpoint.schema import checkpoint_model_family
from enactive.core.config.composition import resolved_model_type


def _write_config(path: Path, payload: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_config(path: Path) -> dict:
    return json.loads((path / "config.json").read_text(encoding="utf-8"))


def test_old_checkpoint_identity_is_rejected_until_migrated(tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    _write_config(checkpoint, {"model_mode": "PI", "nested": {"model_type": "component"}})

    with pytest.raises(ValueError, match="migrate-model-type"):
        checkpoint_model_family(_read_config(checkpoint))

    result = migrate_checkpoint_model_type(checkpoint)

    assert result[0].changed is True
    assert _read_config(checkpoint) == {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "nested": {"model_type": "component"},
    }
    assert checkpoint_model_family(_read_config(checkpoint)) == "layerwise"


def test_model_yaml_has_one_identity_field_and_rejects_the_retired_one() -> None:
    model_dir = Path(__file__).resolve().parents[2] / "scripts/configs/models"
    model_files = sorted(model_dir.glob("*.yaml"))
    assert model_files
    for path in model_files:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        model = payload.get("model", payload)
        assert "model_mode" not in model, path
        if not {
            "gr00t_checkpoint",
            "depth_anything_checkpoint",
        }.issubset(model):
            assert "model_type" in model, path
            assert resolved_model_type(payload) == model["model_type"], path

    with pytest.raises(ValueError, match=r"model\.model_mode is retired"):
        resolved_model_type({"model": {"model_mode": "pi"}})


def test_migration_dry_run_does_not_touch_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    original = {"model_mode": "tiny", "custom": [1, 2, 3]}
    _write_config(checkpoint, original)

    result = migrate_checkpoint_model_type(checkpoint, dry_run=True)

    assert result[0].changed is True
    assert _read_config(checkpoint) == original


def test_migration_removes_redundant_legacy_key_when_identity_matches(tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    _write_config(checkpoint, {"model_type": "conditioned_action", "model_mode": "CONDITIONED_ACTION"})

    migrate_checkpoint_model_type(checkpoint)

    assert _read_config(checkpoint) == {"model_type": "conditioned"}


@pytest.mark.parametrize("field", ["model_type", "model_mode", "model_family"])
def test_migration_rejects_removed_architecture_without_writing(tmp_path: Path, field: str) -> None:
    checkpoint = tmp_path / "old-policy"
    original = {field: "dual"}
    _write_config(checkpoint, original)

    with pytest.raises(ValueError, match=f"unsupported retired {field}"):
        migrate_checkpoint_model_type(checkpoint)

    assert _read_config(checkpoint) == original


def test_checkpoint_serialization_never_writes_the_retired_identity_key() -> None:
    from enactive.modeling.models.tiny import EnactiveTinyConfig

    config = EnactiveTinyConfig()
    config.model_mode = "tiny"

    serialized = config.to_dict()

    assert serialized["model_type"] == "tiny"
    assert "model_mode" not in serialized


@pytest.mark.parametrize(
    "identity",
    [
        {"model_mode": "tiny"},
        {"model_type": "pi"},
        {"model_type": "cosmos3"},
        {"model_type": "dual"},
        {"model_type": "dreamzero"},
        {"model_type": "layer_conditioned", "generator_core": "action_flow"},
        {"model_type": "conditioned_action"},
        {"model_type": "generator_owned"},
    ],
)
def test_policy_loader_requires_migration_before_loading_old_identity(tmp_path: Path, identity: dict) -> None:
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive.modeling.models.tiny import EnactiveTiny, EnactiveTinyConfig

    checkpoint = tmp_path / "old-policy"
    EnactiveTiny(EnactiveTinyConfig()).save_pretrained(checkpoint)
    config = _read_config(checkpoint)
    config.update(identity)
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="migrate-model-type"):
        load_enactive_model(str(checkpoint))


def test_recursive_migration_plans_all_files_before_writing(tmp_path: Path) -> None:
    first = tmp_path / "checkpoint-1"
    second = tmp_path / "checkpoint-2"
    _write_config(first, {"model_mode": "pi"})
    _write_config(second, {"model_type": "pi", "model_mode": "conditioned_action"})

    with pytest.raises(ValueError, match="identity fields disagree"):
        migrate_checkpoint_model_type(tmp_path, recursive=True)

    assert _read_config(first) == {"model_mode": "pi"}
    assert _read_config(second) == {"model_type": "pi", "model_mode": "conditioned_action"}


def test_cli_registers_explicit_model_type_migration_command(tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    _write_config(checkpoint, {"model_mode": "tiny"})

    args = build_parser().parse_args(
        ["ckpt", "migrate-model-type", str(checkpoint)]
    )

    assert args.ckpt_command == "migrate-model-type"
    assert args.recursive is False
    assert _read_config(checkpoint) == {"model_mode": "tiny"}


def test_cli_dry_run_does_not_write_the_checkpoint(capsys, tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    _write_config(checkpoint, {"model_mode": "tiny"})

    assert run(["--dry-run", "ckpt", "migrate-model-type", str(checkpoint)]) == 0
    assert _read_config(checkpoint) == {"model_mode": "tiny"}
    assert "changed" in capsys.readouterr().out


def test_cli_applies_the_one_time_checkpoint_migration(capsys, tmp_path: Path) -> None:
    checkpoint = tmp_path / "old-policy"
    _write_config(checkpoint, {"model_mode": "tiny"})

    assert run(["ckpt", "migrate-model-type", str(checkpoint)]) == 0
    assert _read_config(checkpoint) == {"model_type": "tiny"}
    assert "True" in capsys.readouterr().out


@pytest.mark.parametrize(
    "old_type,new_type,core",
    [
        ("pi", "layerwise", "action_flow"),
        ("cosmos3", "layerwise", "video_action_flow"),
        ("dreamzero", "generator", None),
        ("layer_conditioned", "layerwise", "action_flow"),
        ("layer_conditioned", "layerwise", "video_action_flow"),
        ("conditioned_action", "conditioned", None),
        ("generator_owned", "generator", None),
    ],
)
@pytest.mark.parametrize("manifest_repeats_identity", [False, True])
def test_migrates_family_manifest_and_preserves_tensors_and_nested_configs(
    tmp_path: Path, old_type: str, new_type: str, core: str | None,
    manifest_repeats_identity: bool,
) -> None:
    checkpoint = tmp_path / "policy"
    nested = {"model_type": "pi", "text_config": {"model_type": "qwen3_vl"}}
    config = {"model_type": old_type, "vlm_config": nested}
    if old_type == "layer_conditioned":
        config["generator_core"] = core
    _write_config(checkpoint, config)
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = {
        "model_family": old_type,
        "runtime": {"num_inference_steps": 4, "online_policy_contract": "navigation"},
        "external": {"model_type": old_type},
    }
    if manifest_repeats_identity:
        manifest.update(model_type=old_type, model_mode=old_type)
        if core is not None:
            manifest["generator_core"] = core
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"\0opaque tensor bytes\xff")
    original_weights = weights.read_bytes()
    original_weight_stat = weights.stat()
    config_before = (checkpoint / "config.json").read_bytes()
    manifest_before = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="migrate-model-type"):
        checkpoint_model_family(_read_config(checkpoint))
    dry_result = migrate_checkpoint_model_type(checkpoint, dry_run=True)[0]
    assert dry_result.model_type == new_type
    assert dry_result.generator_core == core
    assert dry_result.updated_files == (checkpoint / "config.json", manifest_path)
    assert (checkpoint / "config.json").read_bytes() == config_before
    assert manifest_path.read_bytes() == manifest_before

    result = migrate_checkpoint_model_type(checkpoint)[0]
    expected = {"model_type": new_type, "vlm_config": nested}
    if core is not None:
        expected["generator_core"] = core
    assert _read_config(checkpoint) == expected
    assert checkpoint_model_family(expected) == new_type
    expected_manifest = {**manifest, "model_family": new_type}
    expected_manifest.pop("model_type", None)
    expected_manifest.pop("model_mode", None)
    assert json.loads(manifest_path.read_text()) == expected_manifest
    assert result.changed
    assert weights.read_bytes() == original_weights
    assert weights.stat().st_mtime_ns == original_weight_stat.st_mtime_ns
    assert weights.stat().st_ino == original_weight_stat.st_ino
    assert not migrate_checkpoint_model_type(checkpoint)[0].changed


@pytest.mark.parametrize(
    "payload",
    [
        {"model_type": "pi", "generator_core": "video_action_flow"},
        {"model_type": "cosmos3", "generator_core": "action_flow"},
        {"model_type": "layerwise", "generator_core": "unknown"},
        {"model_type": "layerwise"},
        {"model_type": "conditioned", "generator_core": "action_flow"},
        {"model_type": "generator", "generator_core": "video_action_flow"},
        {"model_type": "layer_conditioned"},
        {"model_type": "layer_conditioned", "model_name_or_path": "pi"},
        {"model_type": "layer_conditioned", "generator_core": "unknown"},
        {"model_type": "conditioned_action", "generator_core": "action_flow"},
        {"model_type": "generator_owned", "generator_core": "video_action_flow"},
    ],
)
def test_invalid_or_conflicting_generator_selector_cannot_migrate(
    tmp_path: Path, payload: dict,
) -> None:
    _write_config(tmp_path, payload)
    before = (tmp_path / "config.json").read_bytes()
    with pytest.raises(ValueError, match="generator_core"):
        migrate_checkpoint_model_type(tmp_path)
    assert (tmp_path / "config.json").read_bytes() == before


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    "config_payload,manifest_payload",
    [
        ({"model_type": "cosmos3"}, {"model_family": "pi"}),
        ({"model_type": "conditioned_action"}, {"model_family": "generator_owned"}),
        (
            {"model_type": "layer_conditioned", "generator_core": "video_action_flow"},
            {"model_family": "layer_conditioned", "generator_core": "action_flow"},
        ),
    ],
)
def test_recursive_manifest_conflict_is_detected_before_any_write(
    tmp_path: Path, dry_run: bool, config_payload: dict, manifest_payload: dict,
) -> None:
    first = tmp_path / "checkpoint-1"
    second = tmp_path / "checkpoint-2"
    _write_config(first, {"model_type": "pi"})
    _write_config(second, config_payload)
    manifest = second / "checkpoint_manifest.json"
    manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError, match="manifest/config identity fields disagree"):
        migrate_checkpoint_model_type(tmp_path, recursive=True, dry_run=dry_run)
    assert {path: path.read_bytes() for path in before} == before


def test_recursive_migration_preserves_external_component_config(tmp_path: Path) -> None:
    _write_config(tmp_path / "checkpoint", {"model_type": "cosmos3"})
    external = tmp_path / "checkpoint" / "understander"
    _write_config(external, {"model_type": "qwen3_vl", "vision_config": {"model_type": "pi"}})
    before = (external / "config.json").read_bytes()
    results = migrate_checkpoint_model_type(tmp_path, recursive=True)
    assert sum(result.changed for result in results) == 1
    assert (external / "config.json").read_bytes() == before


@pytest.mark.parametrize("legacy", ["pi", "cosmos3"])
def test_partial_migration_can_resolve_core_from_legacy_key(tmp_path: Path, legacy: str) -> None:
    _write_config(tmp_path, {"model_type": "layerwise", "model_mode": legacy})
    migrate_checkpoint_model_type(tmp_path)
    expected_core = {"pi": "action_flow", "cosmos3": "video_action_flow"}[legacy]
    assert _read_config(tmp_path) == {
        "model_type": "layerwise", "generator_core": expected_core,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"model_type": "layerwise"},
        {"model_type": "layerwise", "generator_core": "misspelled"},
        {"model_type": "conditioned", "generator_core": "action_flow"},
    ],
)
def test_runtime_checkpoint_identity_rejects_invalid_core(payload: dict) -> None:
    with pytest.raises(ValueError, match="generator_core"):
        checkpoint_model_family(payload)


@pytest.mark.parametrize(
    "module_name,class_name,model_type,retired_type",
    [
        ("enactive.modeling.models.conditioned.config", "ConditionedConfig", "conditioned", "dual"),
        ("enactive.modeling.models.generator.config", "GeneratorConfig", "generator", "dreamzero"),
        ("enactive.modeling.models.conditioned.config", "ConditionedConfig", "conditioned", "conditioned_action"),
        ("enactive.modeling.models.generator.config", "GeneratorConfig", "generator", "generator_owned"),
    ],
)
def test_model_codecs_save_and_reload_architecture_identity(
    tmp_path: Path, module_name: str, class_name: str, model_type: str, retired_type: str,
) -> None:
    from importlib import import_module

    config_type = getattr(import_module(module_name), class_name)
    config = config_type()
    config.save_pretrained(tmp_path)
    payload = _read_config(tmp_path)
    assert payload["model_type"] == model_type
    assert "generator_core" not in payload
    assert "model_family" not in payload
    restored = config_type.from_pretrained(tmp_path)
    assert restored.model_family == model_type
    assert restored.to_dict()["model_type"] == model_type
    with pytest.raises(ValueError, match="migrate-model-type"):
        config_type.from_dict({**payload, "model_type": retired_type})


@pytest.mark.parametrize(
    "old_type,new_type,core",
    [
        ("pi", "layerwise", None),
        ("layer_conditioned", "layerwise", "action_flow"),
        ("layer_conditioned", "layerwise", "video_action_flow"),
        ("conditioned_action", "conditioned", None),
        ("generator_owned", "generator", None),
    ],
)
def test_migrated_manifest_validates_against_canonical_config(
    tmp_path: Path, old_type: str, new_type: str, core: str | None,
) -> None:
    from enactive.core.checkpoint.schema import validate_checkpoint_manifest

    config = {"model_type": old_type}
    if new_type == "layerwise":
        from enactive.modeling.models.common.model_catalog import model_operator_spec
        config["operators"] = model_operator_spec(new_type, core or "action_flow").default_selections()
    if core is not None:
        config["generator_core"] = core
    _write_config(tmp_path, config)
    manifest_path = tmp_path / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema": "checkpoint_manifest",
        "version": 1,
        "model_family": old_type,
        "metadata_file": "vla_metadata.json",
        "runtime": {"artifact_stage": "initialization"},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="migrate-model-type"):
        validate_checkpoint_manifest(json.loads(manifest_path.read_text()))
    migrate_checkpoint_model_type(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    assert validate_checkpoint_manifest(
        manifest, config_payload=_read_config(tmp_path),
    ) == new_type


def test_checkpoint_identity_never_infers_core_from_another_checkpoint(tmp_path: Path) -> None:
    _write_config(tmp_path, {"model_type": "layerwise", "generator_core": "action_flow"})
    with pytest.raises(ValueError, match="generator_core"):
        checkpoint_model_family({
            "model_type": "layerwise", "model_name_or_path": str(tmp_path),
        })


@pytest.mark.parametrize("foreign_config", [
    {"model_type": "layerwise", "generator_core": "action_flow", "generator_memory": {"type": "ttt"}},
    "not valid JSON",
])
def test_checkpoint_identity_uses_only_local_components(tmp_path: Path, foreign_config) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(foreign_config) if isinstance(foreign_config, dict) else foreign_config,
        encoding="utf-8",
    )
    # The referenced file is irrelevant even when it contains incompatible
    # memory or cannot be decoded; this checkpoint declares its own core.
    assert checkpoint_model_family({
        "model_type": "layerwise", "generator_core": "video_action_flow",
        "model_name_or_path": str(tmp_path),
    }) == "layerwise"


def test_launch_execution_requires_model_component_selection(tmp_path: Path) -> None:
    from enactive.modeling.models.common.model_catalog import model_execution_spec

    _write_config(tmp_path, {
        "model_type": "layerwise", "generator_core": "action_flow", "generator_memory": {"type": "ttt"},
    })
    with pytest.raises(ValueError, match="generator_core"):
        model_execution_spec("layerwise", {"model_name_or_path": str(tmp_path)})
    execution = model_execution_spec("layerwise", _read_config(tmp_path))
    assert execution.name == "action_flow"
    assert execution.capabilities.supports_stateful_policy
