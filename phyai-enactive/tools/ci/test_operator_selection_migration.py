"""Offline operator migration preserves the loadable policy and its arithmetic choices."""

from __future__ import annotations

import json

import pytest

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from tools.checkpoint.migrate_artifact_schema import _migrate_config, migrate_checkpoint
from tools.ci.test_policy_loader_contract import _write_policy


def _legacy_policy(source, **overrides):
    _write_policy(source, config={
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "understander_backend": "paligemma",
        "gelu_implementation": "torch_erf",
        "glu_implementation": "compiled",
        "mlp_operator_contract_version": 1,
        "mot_attention_implementation": "grouped_fp32",
        "dit_config": {"generator_cfg": {"prefix_attention_implementation": "eager"}},
        "vlm_config": {
            "attn_implementation": {"": "sdpa", "text_config": "eager", "vision_config": "eager_input_dtype"},
            "vision_attention_contract_version": 1,
        },
        **overrides,
    })
    (source / "vla_metadata.json").write_text("{}")


def test_migrate_operator_selection_preserves_weights_and_manifest_runtime(tmp_path):
    source, output = tmp_path / "source", tmp_path / "converted"
    _legacy_policy(source)
    runtime = {
        "artifact_stage": "converted_policy",
        "canonical_history_target_path_length_m": None,
        "num_inference_steps": 7,
        "parameter_precision": "bf16",
        "parameter_precision_overrides": {"understander": "fp32"},
    }
    (source / "checkpoint_manifest.json").write_text(json.dumps({
        "schema": "checkpoint_manifest",
        "version": 1,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "global_step": 23,
        "runtime": runtime,
    }))
    source_files = {path.name: path.read_bytes() for path in source.iterdir()}

    report = migrate_checkpoint(
        source, output, model_family="layerwise", external_data_config=None,
        link_large=False, split_operator_selection=True,
    )

    config = json.loads((output / "config.json").read_text())
    assert config["operators"]["mot_attention"] == {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}
    assert config["operators"]["gelu"] == {"numerics": "erf", "backend": "torch_gelu"}
    assert config["operators"]["glu"] == {"numerics": "activation_product", "backend": "torch_compile"}
    assert config["operators"]["vision_attention"] == {"numerics": "input_dtype_softmax", "backend": "torch_eager"}
    assert config["vlm_config"]["attn_implementation"] == {"": "sdpa", "text_config": "eager"}
    assert "mlp_operator_contract_version" not in config
    assert "prefix_attention_implementation" not in config["dit_config"]["generator_cfg"]
    assert report["operator_selection_split"]["operators"] == config["operators"]
    assert (output / "model.safetensors").read_bytes() == source_files["model.safetensors"]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == source_files

    restored = validate_loadable_policy_checkpoint(output)
    assert restored["global_step"] == 23
    for key, value in runtime.items():
        assert restored["runtime"][key] == value
    assert _migrate_config(output, model_family="layerwise", split_operator_selection=True) == config
    assert _migrate_config(
        output, model_family="layerwise", split_operator_selection=True, migrate_vision_attention=True,
    ) == config


@pytest.mark.parametrize("version_field", ["mlp_operator_contract_version", "vision_attention_contract_version"])
def test_operator_selection_migration_requires_legacy_numerical_provenance(tmp_path, version_field):
    source, output = tmp_path / "source", tmp_path / "converted"
    _legacy_policy(source)
    path = source / "config.json"
    config = json.loads(path.read_text())
    scope = config["vlm_config"] if version_field == "vision_attention_contract_version" else config
    scope.pop(version_field)
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=version_field):
        migrate_checkpoint(
            source, output, model_family="layerwise", external_data_config=None,
            link_large=False, split_operator_selection=True,
        )

    assert not output.exists()
    assert json.loads(path.read_text()) == config
