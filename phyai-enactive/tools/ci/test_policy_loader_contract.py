from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import pytest
import torch

from enactive.core.checkpoint.loading import restore_checkpoint_buffer_storage
from enactive.core.checkpoint.policy_loader import (
    checkpoint_requires_understander_vocab_repair,
    repair_understander_vocab_for_load,
    validate_loadable_policy_checkpoint,
)
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_canonical_history_target_path_length_m,
)
from tools.ci.test_checkpoint_schema import _checkpoint_config


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {
            "gain": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [0, 4],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def _write_understander_embedding(path: Path, *, vocab_size: int = 17) -> str:
    key = "understander.model.language_model.embed_tokens.weight"
    shape = [vocab_size, 4]
    byte_count = vocab_size * 4 * 4
    header = json.dumps(
        {
            key: {
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [0, byte_count],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00" * byte_count
    )
    return key


def _write_policy(
    path: Path,
    *,
    config: dict | None = None,
    runtime_sidecar: dict | None = None,
    trainer_step: int | None = None,
) -> None:
    path.mkdir(parents=True)
    _write_json(
        path / "config.json",
        {
            "model_type": "tiny",
            **(config or {}),
        },
    )
    if runtime_sidecar is not None:
        _write_json(path / "vla_metadata_manifest.json", runtime_sidecar)
    if trainer_step is not None:
        _write_json(path / "trainer_state.json", {"global_step": trainer_step})
    _write_minimal_safetensors(path / "model.safetensors")


def test_buffer_restore_rejects_nonlocal_index_shard(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-tiny"
    checkpoint.mkdir()
    _write_json(
        checkpoint / "model.safetensors.index.json",
        {"weight_map": {"running": "../outside.safetensors"}},
    )
    model = torch.nn.Module()
    model.register_buffer("running", torch.ones(1))

    with pytest.raises(ValueError, match="checkpoint-local safetensors shards"):
        restore_checkpoint_buffer_storage(model, checkpoint)


def test_config_and_weights_are_a_loadable_policy_without_manifest(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(checkpoint)

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract["model_family"] == "tiny"
    assert contract["runtime"]["artifact_stage"] == "converted_policy"
    assert contract["runtime"]["num_inference_steps"] == 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("valid_action_dim", "banana"),
        ("num_inference_steps", 0),
        ("understander_image_resolution", "broken"),
        ("understander_sampling", {"mode": "bogus"}),
        ("reduce_action_horizon_stats", "true"),
    ],
)
def test_manifest_free_policy_rejects_invalid_runtime_abi(
    tmp_path: Path, field: str, value: object
) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(checkpoint, runtime_sidecar={field: value})

    with pytest.raises(ValueError, match=field):
        validate_loadable_policy_checkpoint(checkpoint)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("parameter_precision", "banana"),
        ("training_compute_precision", "banana"),
        ("optimizer_precision", "banana"),
        ("state_input_mode", "banana"),
    ],
)
def test_manifest_free_policy_rejects_invalid_precision_and_state_runtime(
    tmp_path: Path, field: str, value: object
) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(checkpoint, runtime_sidecar={field: value})

    with pytest.raises(ValueError, match=field):
        validate_loadable_policy_checkpoint(checkpoint)


def test_manifest_free_policy_preserves_precision_runtime_fields(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(
        checkpoint,
        runtime_sidecar={
            "parameter_precision": "fp32",
            "training_compute_precision": "bf16",
            "optimizer_precision": "fp32",
        },
    )

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract["runtime"]["parameter_precision"] == "fp32"
    assert contract["runtime"]["training_compute_precision"] == "bf16"
    assert contract["runtime"]["optimizer_precision"] == "fp32"


@pytest.mark.parametrize("filename", [
    "vla_metadata_manifest.json",
    "action_tokenizer_config.json",
    "vla_metadata.json",
    "normalization.json",
])
def test_manifest_free_policy_rejects_malformed_present_sidecars(
    tmp_path: Path, filename: str
) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(checkpoint)
    (checkpoint / filename).write_text("{malformed", encoding="utf-8")

    with pytest.raises(ValueError, match="valid JSON"):
        validate_loadable_policy_checkpoint(checkpoint)


def test_zero_understander_vocab_is_repaired_from_sharded_tensor_metadata(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "policy-pi"
    checkpoint.mkdir()
    _write_json(
        checkpoint / "config.json",
        {
            **_checkpoint_config(),
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 0}}
            },
        },
    )
    shard = checkpoint / "model-00001-of-00001.safetensors"
    key = _write_understander_embedding(shard, vocab_size=17)
    _write_json(
        checkpoint / "model.safetensors.index.json",
        {"metadata": {}, "weight_map": {key: shard.name}},
    )
    config = type("Config", (), {})()
    config.vlm_config = {"vl_config": {"text_config": {"vocab_size": 0}}}

    assert checkpoint_requires_understander_vocab_repair(checkpoint)
    assert repair_understander_vocab_for_load(config, checkpoint) == 17
    assert config.vlm_config["vl_config"]["text_config"]["vocab_size"] == 17
    assert json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))[
        "vlm_config"
    ]["vl_config"]["text_config"]["vocab_size"] == 0


def test_positive_but_incorrect_understander_vocab_is_repaired_from_weights(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "policy-pi"
    checkpoint.mkdir()
    _write_json(
        checkpoint / "config.json",
        {
            **_checkpoint_config(),
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 321025104}}
            },
        },
    )
    shard = checkpoint / "model-00001-of-00001.safetensors"
    key = _write_understander_embedding(shard, vocab_size=17)
    _write_json(
        checkpoint / "model.safetensors.index.json",
        {"metadata": {}, "weight_map": {key: shard.name}},
    )
    config = type("Config", (), {})()
    config.vlm_config = {"vl_config": {"text_config": {"vocab_size": 321025104}}}

    assert checkpoint_requires_understander_vocab_repair(checkpoint)
    assert repair_understander_vocab_for_load(config, checkpoint) == 17
    assert config.vlm_config["vl_config"]["text_config"]["vocab_size"] == 17


def test_runtime_sidecars_override_config_and_are_reported(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(
        checkpoint,
        config={"action_horizon": 4, "num_inference_steps": 6},
        runtime_sidecar={"action_horizon": 8, "num_inference_steps": 9},
    )
    _write_json(checkpoint / "vla_metadata.json", {})
    _write_json(checkpoint / "normalization.json", {})

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract["runtime"]["action_horizon"] == 8
    assert contract["runtime"]["num_inference_steps"] == 9
    assert contract["metadata_file"] == "vla_metadata.json"
    assert contract["normalization_file"] == "normalization.json"


def test_legacy_navigation_representation_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-navigation"
    _write_policy(
        checkpoint,
        runtime_sidecar={
            "online_policy_contract": "navigation",
            "trajectory_representation": "absolute",
        },
    )

    with pytest.raises(ValueError, match="Action representation"):
        validate_loadable_policy_checkpoint(checkpoint)


def test_legacy_joint_representation_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-joint"
    _write_policy(
        checkpoint,
        runtime_sidecar={
            "online_policy_contract": "manipulation",
            "trajectory_representation": "relative",
        },
    )
    _write_json(
        checkpoint / "vla_metadata.json",
        {
            "joint_position": {
                "modalities": {
                    "action": {
                        "joint_position": {
                            "absolute": False,
                            "representation": "relative",
                            "shape": [2],
                            "delta_mask": [True, False],
                        }
                    }
                }
            }
        },
    )

    with pytest.raises(ValueError, match="Action representation"):
        validate_loadable_policy_checkpoint(checkpoint)


def test_checkpoint_manifest_runtime_overrides_legacy_defaults(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-pi05-libero"
    _write_policy(
        checkpoint,
        config={
            **_checkpoint_config(),
            "action_horizon": 10, "num_inference_steps": 6,
        },
        runtime_sidecar={
            "global_step": 99, "memory_step": 8,
            "understander_memory_size": 9, "state_input_mode": "gen",
        },
    )
    _write_json(checkpoint / "vla_metadata.json", {})
    _write_json(checkpoint / "normalization.json", {"stray": True})
    _write_json(
        checkpoint / "action_tokenizer_config.json",
        {"understander_memory_size": 7, "state_input_mode": "both", "H_fut": 50},
    )
    manifest = {
        "schema": "checkpoint_manifest",
        "version": 1,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "global_step": 7,
        "runtime": {
            "artifact_stage": "initialization",
            "action_horizon": 10,
            "valid_action_dim": 7,
            "understander_memory_size": 3,
            "state_input_mode": "und",
        },
    }
    _write_json(
        checkpoint / "checkpoint_manifest.json",
        manifest,
    )

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract == manifest


def test_checkpoint_manifest_explicit_null_disables_legacy_canonical_history(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "policy-navigation"
    _write_policy(
        checkpoint,
        config={
            **_checkpoint_config(), "action_horizon": 16,
        },
        runtime_sidecar={"canonical_history_target_path_length_m": 1.5},
    )
    _write_json(checkpoint / "vla_metadata.json", {})
    _write_json(
        checkpoint / "checkpoint_manifest.json",
        {
            "schema": "checkpoint_manifest",
            "version": 1,
            "model_family": "layerwise",
            "metadata_file": "vla_metadata.json",
            "runtime": {
                "artifact_stage": "initialization",
                "online_policy_contract": "navigation",
                "action_horizon": 16,
                "canonical_history_target_path_length_m": None,
            },
        },
    )

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert "canonical_history_target_path_length_m" in contract["runtime"]
    assert contract["runtime"]["canonical_history_target_path_length_m"] is None
    assert (
        resolve_canonical_history_target_path_length_m(checkpoint, default=2.0)
        is None
    )


def test_checkpoint_manifest_preserves_declared_normalization_sidecar(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy-pi05-libero"
    _write_policy(checkpoint, config={
        **_checkpoint_config(), "action_horizon": 10,
    })
    _write_json(checkpoint / "vla_metadata.json", {})
    _write_json(checkpoint / "normalization.json", {})
    _write_json(
        checkpoint / "checkpoint_manifest.json",
        {
            "schema": "checkpoint_manifest",
            "version": 1,
            "model_family": "layerwise",
            "metadata_file": "vla_metadata.json",
            "normalization_file": "normalization.json",
            "runtime": {
                "artifact_stage": "initialization",
                "action_horizon": 10,
            },
        },
    )

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract["normalization_file"] == "normalization.json"


def test_loadable_policy_requires_config(tmp_path: Path) -> None:
    _write_minimal_safetensors(tmp_path / "model.safetensors")

    with pytest.raises(FileNotFoundError, match="missing config.json"):
        validate_loadable_policy_checkpoint(tmp_path)


def test_loadable_policy_requires_weights(tmp_path: Path) -> None:
    _write_json(tmp_path / "config.json", {"model_type": "tiny"})

    with pytest.raises(ValueError, match="requires model.safetensors"):
        validate_loadable_policy_checkpoint(tmp_path)


def test_periodic_checkpoint_derives_step_without_manifest(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-7"
    _write_policy(checkpoint, trainer_step=7)

    contract = validate_loadable_policy_checkpoint(checkpoint)

    assert contract["global_step"] == 7
    assert contract["runtime"]["artifact_stage"] == "training"


def test_periodic_checkpoint_step_must_match_trainer_state(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-7"
    _write_policy(checkpoint, trainer_step=8)

    with pytest.raises(ValueError, match="contradictory global_step"):
        validate_loadable_policy_checkpoint(checkpoint)


def test_runtime_sidecar_step_must_match_other_step_sources(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-7"
    _write_policy(
        checkpoint,
        runtime_sidecar={"global_step": 8},
        trainer_step=7,
    )

    with pytest.raises(ValueError, match="contradictory global_step"):
        validate_loadable_policy_checkpoint(checkpoint)

    _write_json(checkpoint / "vla_metadata_manifest.json", {"global_step": 7})
    assert validate_loadable_policy_checkpoint(checkpoint)["global_step"] == 7


@pytest.mark.parametrize(
    ("has_policy_assets", "has_policy_manifest"),
    [(False, False), (True, False), (True, True)],
)
def test_component_contract_cannot_substitute_for_policy_config_and_weights(
    tmp_path: Path, has_policy_assets: bool, has_policy_manifest: bool,
) -> None:
    checkpoint = tmp_path / "generator-component"
    if has_policy_assets:
        _write_policy(checkpoint)
    else:
        checkpoint.mkdir()
    if has_policy_manifest:
        _write_json(checkpoint / "vla_metadata.json", {})
        _write_json(checkpoint / "checkpoint_manifest.json", {
            "schema": "checkpoint_manifest", "version": 1, "model_family": "tiny",
            "metadata_file": "vla_metadata.json", "runtime": {"artifact_stage": "converted_policy"},
        })
    _write_json(checkpoint / "component_manifest.json", {"schema": "component"})

    with pytest.raises(ValueError, match="Component artifact"):
        validate_loadable_policy_checkpoint(checkpoint)


@pytest.mark.parametrize("filename", ["component_manifest.json", "checkpoint_manifest.json"])
def test_broken_manifest_link_cannot_select_manifest_free_compatibility(
    tmp_path: Path, filename: str,
) -> None:
    checkpoint = tmp_path / "policy-tiny"
    _write_policy(checkpoint)
    (checkpoint / filename).symlink_to("missing.json")

    with pytest.raises((ValueError, FileNotFoundError), match="Component artifact|completion record"):
        validate_loadable_policy_checkpoint(checkpoint)


@pytest.mark.parametrize(
    ("relative_path", "function_name", "next_reader"),
    [
        (
            "tools/model_interpretability/trajectory_visual_pca.py",
            "load_qwen3_vl_vision",
            "vision_config_from_model_dir",
        ),
        (
            "tools/model_interpretability/enactive_visual_domain_gap.py",
            "load_qwen3_vl_vision",
            "open",
        ),
        (
            "tools/training_eval_diagnostics/analyze_temporal_vit_weights.py",
            "main",
            "load_index",
        ),
    ],
)
def test_direct_policy_weight_readers_validate_before_access(
    relative_path: str,
    function_name: str,
    next_reader: str,
) -> None:
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / relative_path).read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

    def call_name(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None

    validator = next(
        node for node in calls if call_name(node) == "validate_loadable_policy_checkpoint"
    )
    reader = next(node for node in calls if call_name(node) == next_reader)
    assert validator.lineno < reader.lineno


def test_conditioned_generator_loader_uses_only_the_component_contract() -> None:
    root = Path(__file__).resolve().parents[2]
    source = (root / "enactive/modeling/models/conditioned/generator_model.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    wrapper = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == "ConditionedGeneratorForGoalConditioning"
    )
    loader = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name == "from_pretrained"
    )
    names = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(loader)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
    }
    assert "finalize_conditioned_generator_component_checkpoint" in names
    assert "validate_loadable_policy_checkpoint" not in names
