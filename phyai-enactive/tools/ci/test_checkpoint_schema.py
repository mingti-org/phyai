from __future__ import annotations

import json
import os
import pickle
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from cli.core.model_scaffold import _config_source, _init_export_source
from cli.core.validation import checkpoint_checks
from enactive.core.checkpoint.action_tokenizer_assets import (
    bpe_asset_from_directory,
    resolve_bpe_asset_directory,
    validate_bpe_asset,
)
from enactive.core.checkpoint import schema as schema_module
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.schema import (
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
    CHECKPOINT_CONSISTENCY_MARKER_VERSION,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    COMPONENT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    TRAINER_STATE_FILENAME,
    TRAINING_ARGUMENTS_FILENAME,
    VLA_METADATA_FILENAME,
    assert_brand_neutral_checkpoint_directory,
    assert_brand_neutral_checkpoint_payload,
    checkpoint_manifest_for_sidecars,
    ensure_deepspeed_latest_record,
    finalize_policy_checkpoint,
    load_checkpoint_manifest,
    publish_path_no_replace,
    remove_nonportable_checkpoint_artifacts,
    validate_checkpoint_manifest,
    validate_checkpoint_consistency_marker,
    validate_policy_checkpoint_directory,
    validate_policy_checkpoint_node_local_save_candidate,
    validate_policy_checkpoint_sync_candidate,
)
from tools.ci.fixtures.checkpoint_config import action_flow_checkpoint_config


def _checkpoint_config(model_type: str = "layerwise") -> dict:
    if model_type == "layerwise":
        return action_flow_checkpoint_config()
    return {"model_type": model_type}


def _checkpoint_manifest(model_family: str = "layerwise", **overrides) -> dict:
    payload = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": model_family,
        "metadata_file": VLA_METADATA_FILENAME,
        "runtime": {
            "artifact_stage": "training", "num_inference_steps": 4,
            "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32", "parameter_precision": "fp32", "optimizer_precision": "fp32",
        },
    }
    payload.update(overrides)
    return payload


def _write_minimal_pytorch_zip(
    path: Path,
    *,
    pickle_payload: bytes = b"portable optimizer metadata",
    storage_payload: bytes = b"tensor storage is intentionally opaque",
    extra_entries: dict[str, bytes] | None = None,
) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", pickle_payload)
        archive.writestr("archive/.format_version", b"1")
        archive.writestr("archive/.storage_alignment", b"64")
        archive.writestr("archive/byteorder", b"little")
        archive.writestr("archive/data/0", storage_payload)
        archive.writestr("archive/version", b"3\n")
        archive.writestr("archive/.data/serialization_id", b"0123456789")
        for name, payload in (extra_entries or {}).items():
            archive.writestr(name, payload)


def _write_safetensors_header(path: Path, payload: dict) -> None:
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    data_size = max(
        (
            descriptor["data_offsets"][1]
            for name, descriptor in payload.items()
            if name != "__metadata__"
        ),
        default=0,
    )
    path.write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00" * data_size
    )


def _write_dcp_metadata(path: Path, *shard_names: str) -> None:
    path.write_bytes(
        pickle.dumps(
            {"storage_data": [{"relative_path": name} for name in shard_names]},
            protocol=4,
        )
    )


def _write_consistency_marker(path: Path, *, step: int, world_size: int = 2) -> None:
    (path / CHECKPOINT_CONSISTENCY_MARKER_FILENAME).write_text(
        json.dumps(
            {
                "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
                "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
                "global_step": step,
                "world_size": world_size,
            }
        ),
        encoding="utf-8",
    )


def _write_hf_resume_state(
    path: Path,
    *,
    global_step: int,
    ranked_rng: tuple[int, ...] | None = None,
) -> None:
    _write_minimal_pytorch_zip(
        path / "optimizer.pt",
        pickle_payload=pickle.dumps({"state": {}, "param_groups": []}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        path / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": global_step}, protocol=4),
    )
    if ranked_rng is None:
        _write_minimal_pytorch_zip(
            path / "rng_state.pth",
            pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
        )
    else:
        for rank in ranked_rng:
            _write_minimal_pytorch_zip(
                path / f"rng_state_{rank}.pth",
                pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
            )


def test_neutral_checkpoint_payload_is_accepted():
    config = _checkpoint_config()
    assert_brand_neutral_checkpoint_payload(config, artifact_name="config.json")
    assert not {
        "checkpoint_format",
        "checkpoint_version",
        "model_family",
        "architectures",
    }.intersection(config)


@pytest.mark.parametrize(
    "payload",
    [
        {"dual_action_core": "cross_attention_dit"},
        {"generator_cfg": {"dreamzero_init_config": {}}},
        {"runtime": [{"cosmos3_vision_frames_per_block": 2}]},
        {"runtime": {"enable_dual_branch_training": True}},
        {"bridge_use_dual_stream": True},
        {"weight_map": {"generator.dual_action_head.weight": "model.safetensors"}},
        {"component_type": "dreamzero_generator"},
        {"generator_cfg": {"model_type": "dual_flow_matching_generator"}},
        {"components": [{"component_type": "Cosmos3MoTGenerator"}]},
        {"architectures": ["EnactiveDreamZero"]},
        {"datasets": [{"adapter": "enactive_dreamzero_droid"}]},
        {"model": {"vocab": {"dual": 57375}}},
    ],
)
def test_checkpoint_payload_rejects_retired_internal_structure_names(payload):
    with pytest.raises(ValueError, match="Retired internal model"):
        assert_brand_neutral_checkpoint_payload(payload, artifact_name="config.json")


def test_checkpoint_payload_preserves_physical_terms_and_external_sources():
    payload = {
        "model_type": "layerwise",
        "generator_core": "video_action_flow",
        "residual_dropout": 0.1,
        "dual_arm": {"enabled": True},
        "dual_arm_joint_count": 14,
        "residual_stream_scale": 1.0,
        "robot": {"component_type": "dual_arm_kinematics", "layout": "dual-arm"},
        "source": {
            "url": "https://huggingface.co/nvidia/Cosmos3-Nano",
            "repo_id": "GEAR-Dreams/DreamZero",
            "description": "External DreamZero and Cosmos3 weight provenance",
        },
    }
    assert_brand_neutral_checkpoint_payload(payload, artifact_name="config.json")


@pytest.mark.parametrize("artifact_name", ["tokenizer.json", "processor/tokenizer.json"])
def test_checkpoint_tokenizer_vocabulary_is_not_model_configuration(tmp_path, artifact_name):
    payload = {
        "model": {
            "type": "BPE",
            "vocab": {"dual": 57375, "dreamzero": 57376, "cosmos3": 57377},
            "merges": [],
        },
    }
    tokenizer_path = tmp_path / artifact_name
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path.write_text(json.dumps(payload), encoding="utf-8")

    assert_brand_neutral_checkpoint_directory(tmp_path)

    payload["model"]["dual_action_core"] = "cross_attention_dit"
    tokenizer_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Retired internal model field 'model.dual_action_core'"):
        assert_brand_neutral_checkpoint_directory(tmp_path)


@pytest.mark.parametrize("artifact_name", ["vocab.json", "processor/added_tokens.json"])
def test_checkpoint_token_id_sidecars_are_not_model_configuration(tmp_path, artifact_name):
    payload = {"Dual": 57375, "dreamzero": 57376, "cosmos3": 57377}
    artifact_path = tmp_path / artifact_name
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")

    assert_brand_neutral_checkpoint_directory(tmp_path)
    with pytest.raises(ValueError, match="Retired internal model field"):
        assert_brand_neutral_checkpoint_payload(payload, artifact_name="config.json")
    with pytest.raises(ValueError, match="Retired internal model field"):
        assert_brand_neutral_checkpoint_payload(
            {"dual_action_core": {"enabled": True}}, artifact_name=artifact_name,
        )


@pytest.mark.parametrize("model_type", ["layerwise", "conditioned", "generator", "tiny"])
def test_config_dispatches_directly_from_model_type(model_type: str):
    assert schema_module.checkpoint_model_family(_checkpoint_config(model_type)) == model_type


def test_manifest_validates_identity_config_and_declared_sidecars(tmp_path):
    config = _checkpoint_config()
    manifest = _checkpoint_manifest(normalization_file=NORMALIZATION_FILENAME)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    (tmp_path / NORMALIZATION_FILENAME).write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert validate_checkpoint_manifest(
        manifest,
        config_payload=config,
        checkpoint_dir=tmp_path,
    ) == "layerwise"
    assert load_checkpoint_manifest(manifest_path) == manifest


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"schema": "other"}, "schema"),
        ({"version": 2}, "version"),
        ({"version": True}, "version"),
        ({"model_family": "LAYERWISE"}, "canonical lowercase"),
        ({"runtime": []}, "runtime"),
        ({"runtime": {"artifact_stage": "component"}}, "artifact_stage"),
        ({"metadata_file": "../vla_metadata.json"}, "checkpoint-local"),
        ({"metadata_file": "other.json"}, "metadata_file"),
        ({"normalization_file": "other.json"}, "normalization_file"),
        ({"unknown_file": "payload.json"}, "unsupported sidecar"),
        ({"global_step": -1}, "non-negative"),
    ],
)
def test_manifest_rejects_invalid_schema_and_references(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_checkpoint_manifest(_checkpoint_manifest(**overrides))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("valid_action_dim", "banana"),
        ("valid_action_dim", 0),
        ("memory_size", "10"),
        ("understander_memory_size", True),
        ("memory_step", 0),
        ("goal_step", 1.5),
        ("embodiment_id", -1),
        ("num_inference_steps", 0),
        ("num_inference_steps", True),
        ("understander_image_resolution", "broken"),
        ("understander_sampling", {"mode": "bogus"}),
        ("reduce_action_horizon_stats", "true"),
    ],
)
def test_manifest_rejects_invalid_runtime_abi(field, value):
    manifest = _checkpoint_manifest()
    manifest["runtime"][field] = value

    with pytest.raises(ValueError, match=field):
        validate_checkpoint_manifest(manifest)


def test_manifest_rejects_unknown_runtime_abi_fields() -> None:
    manifest = _checkpoint_manifest()
    manifest["runtime"]["inference_steps"] = 4

    with pytest.raises(ValueError, match="unsupported field.*inference_steps"):
        validate_checkpoint_manifest(manifest)


@pytest.mark.parametrize(
    "value",
    [
        True,
        480.0,
        {"width": 480, "widht": 480},
        {"width": 480, "resolution": 480},
        [270.0, 480],
    ],
)
def test_manifest_rejects_ambiguous_image_resolution(value) -> None:
    manifest = _checkpoint_manifest()
    manifest["runtime"]["understander_image_resolution"] = value

    with pytest.raises(ValueError, match="understander_image_resolution"):
        validate_checkpoint_manifest(manifest)


def test_manifest_rejects_config_family_mismatch():
    with pytest.raises(ValueError, match="model_family mismatch"):
        validate_checkpoint_manifest(
            _checkpoint_manifest("layerwise"),
            config_payload=_checkpoint_config("conditioned"),
        )


def test_navigation_training_manifest_requires_canonical_history_contract():
    manifest = _checkpoint_manifest()
    manifest["runtime"]["online_policy_contract"] = "navigation"

    with pytest.raises(
        ValueError,
        match="canonical_history_target_path_length_m",
    ):
        validate_checkpoint_manifest(manifest)

    manifest["runtime"]["canonical_history_target_path_length_m"] = None
    assert validate_checkpoint_manifest(manifest) == "layerwise"


@pytest.mark.parametrize("value", [True, 0, -1, float("inf"), float("nan"), "bad"])
def test_manifest_rejects_invalid_canonical_history_target(value):
    manifest = _checkpoint_manifest()
    manifest["runtime"]["canonical_history_target_path_length_m"] = value

    with pytest.raises(ValueError, match="positive finite number|positive and finite"):
        validate_checkpoint_manifest(manifest)


def test_manifest_rejects_missing_or_branded_declared_sidecar(tmp_path):
    manifest = _checkpoint_manifest()
    with pytest.raises(ValueError, match="declares missing metadata_file"):
        validate_checkpoint_manifest(manifest, checkpoint_dir=tmp_path)

    retired = "".join(("x", "nav"))
    (tmp_path / VLA_METADATA_FILENAME).write_text(
        json.dumps({"producer": retired}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        validate_checkpoint_manifest(manifest, checkpoint_dir=tmp_path)


def test_manifest_declares_normalization_only_when_the_writer_has_a_payload():
    requested = _checkpoint_manifest(normalization_file=NORMALIZATION_FILENAME)

    without_normalization = checkpoint_manifest_for_sidecars(
        requested,
        normalization_present=False,
    )
    with_normalization = checkpoint_manifest_for_sidecars(
        requested,
        normalization_present=True,
    )

    assert "normalization_file" not in without_normalization
    assert with_normalization["normalization_file"] == NORMALIZATION_FILENAME


def _write_complete_policy_checkpoint(
    output: Path,
    *,
    manifest_step: int | None,
    trainer_step: int | None,
    artifact_stage: str = "training",
) -> None:
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(_checkpoint_config()),
        encoding="utf-8",
    )
    (output / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    manifest = _checkpoint_manifest()
    manifest["runtime"]["artifact_stage"] = artifact_stage
    if manifest_step is not None:
        manifest["global_step"] = manifest_step
    (output / "checkpoint_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    if trainer_step is not None:
        (output / TRAINER_STATE_FILENAME).write_text(
            json.dumps({"global_step": trainer_step}),
            encoding="utf-8",
        )
    _write_safetensors_header(
        output / "model.safetensors",
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )


def test_complete_policy_finalizer_requires_manifest_and_rejects_component(tmp_path):
    missing_manifest = tmp_path / "checkpoint-3"
    missing_manifest.mkdir()
    (missing_manifest / "config.json").write_text(
        json.dumps(_checkpoint_config()),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="completion record"):
        validate_policy_checkpoint_directory(missing_manifest)

    component = tmp_path / "generator-component"
    component.mkdir()
    (component / COMPONENT_MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Component artifact"):
        finalize_policy_checkpoint(component)


@pytest.mark.parametrize("model_type", ["layerwise", "conditioned", "generator", "tiny"])
def test_loadable_hf_checkpoint_does_not_require_completion_manifest(
    tmp_path,
    model_type: str,
):
    output = tmp_path / f"portable-{model_type}"
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(_checkpoint_config(model_type)),
        encoding="utf-8",
    )
    (output / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    _write_safetensors_header(
        output / "model.safetensors",
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )

    loaded = validate_loadable_policy_checkpoint(output)

    assert loaded["model_family"] == model_type
    assert loaded["metadata_file"] == VLA_METADATA_FILENAME
    assert loaded["runtime"]["artifact_stage"] == "converted_policy"
    assert not (output / "checkpoint_manifest.json").exists()


def test_load_and_finalizer_reject_early_v1_missing_stage(tmp_path):
    legacy = tmp_path / "legacy-policy"
    _write_complete_policy_checkpoint(
        legacy,
        manifest_step=None,
        trainer_step=None,
    )
    manifest_path = legacy / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["runtime"].pop("artifact_stage")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for purpose in ("any", "load"):
        with pytest.raises(ValueError, match="stage-less legacy artifacts must be migrated"):
            validate_policy_checkpoint_directory(legacy, purpose=purpose)
    with pytest.raises(ValueError, match="stage-less legacy artifacts must be migrated"):
        finalize_policy_checkpoint(legacy, purpose="load")

    initialization = tmp_path / "policy-init-pi"
    _write_complete_policy_checkpoint(
        initialization,
        manifest_step=None,
        trainer_step=None,
        artifact_stage="initialization",
    )
    assert (
        validate_policy_checkpoint_directory(initialization, purpose="load")["runtime"]
        ["artifact_stage"]
        == "initialization"
    )


def test_complete_periodic_policy_requires_and_cross_checks_every_step_source(tmp_path):
    output = tmp_path / "checkpoint-7"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=7,
        trainer_step=7,
    )

    manifest = finalize_policy_checkpoint(output, expected_global_step=7)

    assert manifest["global_step"] == 7


def test_finalizer_rejects_non_positive_understander_vocab_but_loader_can_migrate(
    tmp_path,
):
    output = tmp_path / "checkpoint-7"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=7,
        trainer_step=7,
    )
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["vlm_config"] = {
        "vl_config": {"text_config": {"vocab_size": 0}}
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    assert validate_policy_checkpoint_directory(output, purpose="load")
    with pytest.raises(ValueError, match="positive understander vocab_size"):
        finalize_policy_checkpoint(output, expected_global_step=7)


@pytest.mark.parametrize(
    ("directory_name", "manifest_step", "trainer_step", "expected_step", "message"),
    [
        ("checkpoint-7", None, 7, 7, "must declare global_step"),
        ("checkpoint-7", 8, 7, 7, "contradictory global_step"),
        ("checkpoint-7", 7, 8, 7, "contradictory global_step"),
        ("checkpoint-7", 7, 7, 8, "contradictory global_step"),
    ],
)
def test_complete_policy_rejects_step_disagreement(
    tmp_path,
    directory_name,
    manifest_step,
    trainer_step,
    expected_step,
    message,
):
    output = tmp_path / directory_name
    _write_complete_policy_checkpoint(
        output,
        manifest_step=manifest_step,
        trainer_step=trainer_step,
    )

    with pytest.raises(ValueError, match=message):
        validate_policy_checkpoint_directory(
            output,
            expected_global_step=expected_step,
        )


def test_periodic_policy_requires_trainer_state_but_exported_policy_does_not(tmp_path):
    periodic = tmp_path / "checkpoint-9"
    _write_complete_policy_checkpoint(
        periodic,
        manifest_step=9,
        trainer_step=None,
    )
    with pytest.raises(FileNotFoundError, match="trainer_state.json"):
        validate_policy_checkpoint_directory(periodic)

    exported = tmp_path / "portable-policy"
    _write_complete_policy_checkpoint(
        exported,
        manifest_step=None,
        trainer_step=None,
    )
    assert validate_policy_checkpoint_directory(exported)["model_family"] == "layerwise"


def test_loadable_policy_rejects_empty_or_dcp_only_weight_layout(tmp_path):
    empty = tmp_path / "empty-policy"
    _write_complete_policy_checkpoint(
        empty,
        manifest_step=None,
        trainer_step=None,
    )
    (empty / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="no model weights"):
        validate_policy_checkpoint_directory(empty)

    dcp = tmp_path / "checkpoint-11"
    _write_complete_policy_checkpoint(
        dcp,
        manifest_step=11,
        trainer_step=11,
    )
    (dcp / "model.safetensors").unlink()
    dcp_weights = dcp / "pytorch_model_fsdp_0"
    dcp_weights.mkdir()
    _write_dcp_metadata(dcp_weights / ".metadata", "__0_0.distcp")
    _write_minimal_pytorch_zip(dcp_weights / "__0_0.distcp")
    optimizer = dcp / "optimizer_0"
    optimizer.mkdir()
    _write_dcp_metadata(optimizer / ".metadata", "__0_0.distcp")
    _write_minimal_pytorch_zip(optimizer / "__0_0.distcp")
    _write_minimal_pytorch_zip(
        dcp / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": 11}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        dcp / "rng_state.pth",
        pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
    )
    assert validate_policy_checkpoint_directory(dcp, purpose="resume")["global_step"] == 11
    with pytest.raises(ValueError, match="Loadable policy checkpoint requires"):
        validate_policy_checkpoint_directory(dcp, purpose="load")


def test_periodic_policy_supports_portable_load_and_dcp_resume_together(tmp_path):
    output = tmp_path / "checkpoint-12"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=12,
        trainer_step=12,
    )
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        _write_dcp_metadata(dcp_dir / ".metadata", "__0_0.distcp")
        _write_minimal_pytorch_zip(dcp_dir / "__0_0.distcp")
    _write_minimal_pytorch_zip(
        output / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": 12}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        output / "rng_state.pth",
        pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
    )

    assert validate_policy_checkpoint_directory(output, purpose="load")["global_step"] == 12
    assert validate_policy_checkpoint_directory(output, purpose="resume")["global_step"] == 12

    (output / "optimizer_0" / "__0_0.distcp").unlink()
    validate_policy_checkpoint_directory(output, purpose="load")
    with pytest.raises(ValueError, match="no local DCP shards|do not exactly match"):
        validate_policy_checkpoint_directory(output, purpose="resume")

    _write_minimal_pytorch_zip(output / "optimizer_0" / "__0_0.distcp")
    (output / "pytorch_model_fsdp_0" / "__0_0.distcp").unlink()
    validate_policy_checkpoint_directory(output, purpose="load")
    with pytest.raises(ValueError, match="no local DCP shards|do not exactly match"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_manifest_cross_checks_repeated_runtime_abi_fields():
    config = {
        **_checkpoint_config(),
        "action_horizon": None,
        "dit_config": {
            "action_horizon": 16,
            "generator_cfg": {
                "action_horizon": 16,
                "use_absolute_trajectory": False,
            },
        },
        "use_absolute_trajectory": False,
    }
    manifest = _checkpoint_manifest()
    manifest["runtime"].update(
        {"action_horizon": 16, "trajectory_representation": "step_delta"}
    )
    validate_checkpoint_manifest(manifest, config_payload=config)

    manifest["runtime"]["action_horizon"] = 8
    with pytest.raises(ValueError, match="action_horizon mismatch"):
        validate_checkpoint_manifest(manifest, config_payload=config)

    manifest["runtime"].update(
        {"action_horizon": 16, "trajectory_representation": "chunk_anchor"}
    )
    with pytest.raises(ValueError, match="trajectory_representation mismatch"):
        validate_checkpoint_manifest(manifest, config_payload=config)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"weight": {"dtype": "UNKNOWN", "shape": [1], "data_offsets": [0, 4]}},
            "invalid dtype",
        ),
        (
            {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
            "byte length",
        ),
        (
            {
                "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
            },
            "overlap",
        ),
        (
            {
                "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
            },
            "gap",
        ),
        (
            {"weight": {"dtype": "F4", "shape": [1], "data_offsets": [0, 0]}},
            "not byte-aligned",
        ),
    ],
)
def test_safetensors_rejects_invalid_tensor_layout(tmp_path, payload, message):
    output = tmp_path / "portable-policy"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=None,
        trainer_step=None,
        artifact_stage="converted_policy",
    )
    _write_safetensors_header(output / "model.safetensors", payload)

    with pytest.raises(ValueError, match=message):
        validate_policy_checkpoint_directory(output, purpose="load")


def test_safetensors_rejects_truncation_trailing_data_and_misaligned_header(tmp_path):
    output = tmp_path / "portable-policy"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=None,
        trainer_step=None,
        artifact_stage="converted_policy",
    )
    weights = output / "model.safetensors"
    valid = weights.read_bytes()

    weights.write_bytes(valid[:-1])
    with pytest.raises(ValueError, match="outside the file data section"):
        validate_policy_checkpoint_directory(output, purpose="load")

    weights.write_bytes(valid + b"\x00")
    with pytest.raises(ValueError, match="complete file data section"):
        validate_policy_checkpoint_directory(output, purpose="load")

    raw_header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    assert len(raw_header) % 8 != 0
    weights.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + b"\x00" * 4)
    with pytest.raises(ValueError, match="invalid header length"):
        validate_policy_checkpoint_directory(output, purpose="load")


def test_safetensors_accepts_scalar_and_zero_dimension_tensor(tmp_path):
    output = tmp_path / "portable-policy"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=None,
        trainer_step=None,
        artifact_stage="converted_policy",
    )
    _write_safetensors_header(
        output / "model.safetensors",
        {
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "empty": {"dtype": "BF16", "shape": [2, 0, 3], "data_offsets": [4, 4]},
        },
    )
    validate_policy_checkpoint_directory(output, purpose="load")


def test_indexed_safetensors_requires_exact_tensor_to_shard_mapping(tmp_path):
    output = tmp_path / "portable-policy"
    _write_complete_policy_checkpoint(
        output,
        manifest_step=None,
        trainer_step=None,
        artifact_stage="converted_policy",
    )
    (output / "model.safetensors").unlink()
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    _write_safetensors_header(
        output / first,
        {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )
    _write_safetensors_header(
        output / second,
        {"b": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}},
    )
    index_path = output / "model.safetensors.index.json"
    index = {
        "metadata": {"total_size": 8},
        "weight_map": {"a": first, "b": second},
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")
    validate_policy_checkpoint_directory(output, purpose="load")

    index["weight_map"] = {"a": second, "b": first}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="do not contain"):
        validate_policy_checkpoint_directory(output, purpose="load")

    index["weight_map"] = {"a": first, "c": second}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly match shard headers"):
        validate_policy_checkpoint_directory(output, purpose="load")


def test_dcp_metadata_requires_exact_declared_shard_set(tmp_path):
    output = tmp_path / "checkpoint-13"
    _write_complete_policy_checkpoint(output, manifest_step=13, trainer_step=13)
    (output / "model.safetensors").unlink()
    weights = output / "pytorch_model_fsdp_0"
    weights.mkdir()
    _write_dcp_metadata(weights / ".metadata", "__0_0.distcp", "__1_0.distcp")
    _write_minimal_pytorch_zip(weights / "__0_0.distcp")

    with pytest.raises(ValueError, match="do not exactly match"):
        validate_policy_checkpoint_directory(output)

    (weights / ".metadata").write_bytes(b"not-a-pickle")
    with pytest.raises(ValueError, match="safely parseable"):
        validate_policy_checkpoint_directory(output)


@pytest.fixture
def real_dcp_checkpoint(tmp_path):
    import torch
    import torch.distributed.checkpoint as dcp

    root = tmp_path / "dcp"
    state = {
        "weight": torch.arange(24, dtype=torch.float32).reshape(6, 4),
        "optimizer": {"exp_avg": torch.ones(6, 4), "step": 3, "learning_rate": 0.003},
        "opaque_storage": torch.tensor(list("".join(("x", "nav")).encode()), dtype=torch.uint8),
    }
    dcp.save(state, checkpoint_id=root)
    return root, state


def test_real_dcp_concatenated_records_pass_without_deserialization(real_dcp_checkpoint, monkeypatch):
    import torch
    import torch.distributed.checkpoint as dcp

    root, state = real_dcp_checkpoint
    restored = {"weight": torch.zeros_like(state["weight"])}
    dcp.load(restored, checkpoint_id=root)
    torch.testing.assert_close(restored["weight"], state["weight"])

    def forbidden(*args, **kwargs):
        pytest.fail("Checkpoint inspection must not deserialize DCP payloads")

    monkeypatch.setattr(pickle, "load", forbidden)
    monkeypatch.setattr(pickle, "loads", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    schema_module._validate_dcp_layout(root, artifact_name="model and optimizer")
    assert_brand_neutral_checkpoint_directory(root)


def test_real_dcp_node_local_scan_does_not_require_leader_metadata(real_dcp_checkpoint):
    root, _ = real_dcp_checkpoint
    (root / ".metadata").unlink()
    schema_module._validate_dcp_layout(root, artifact_name="local model", allow_missing_metadata=True)
    assert_brand_neutral_checkpoint_directory(root)
    with pytest.raises(ValueError, match="completion record"):
        schema_module._validate_dcp_layout(root, artifact_name="complete model")


def test_real_dcp_scans_metadata_in_early_non_tensor_records(tmp_path):
    import torch
    import torch.distributed.checkpoint as dcp

    root = tmp_path / "dcp"
    dcp.save({"label": "".join(("x", "nav")), "later_tensor": torch.ones(3)}, checkpoint_id=root)
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(root)


@pytest.mark.parametrize("corruption", ["truncated", "trailing", "prefix", "zip64_offset"])
def test_real_dcp_rejects_invalid_record_boundaries(real_dcp_checkpoint, corruption):
    root, _ = real_dcp_checkpoint
    shard = next(root.glob("*.distcp"))
    payload = shard.read_bytes()
    if corruption == "truncated":
        payload = payload[:-1]
    elif corruption == "trailing":
        payload += b"uncommitted"
    elif corruption == "prefix":
        payload = b"unknown" + payload
    else:
        locator = payload.rfind(zipfile.stringEndArchive64Locator)
        assert locator >= 0
        payload = bytearray(payload)
        struct.pack_into("<Q", payload, locator + 8, 1 << 63)
    shard.write_bytes(payload)
    with pytest.raises(ValueError, match="DCP shard"):
        assert_brand_neutral_checkpoint_directory(root)


@pytest.mark.parametrize("corruption", ["shard_name", "pickle_stream"])
def test_real_dcp_rejects_bad_metadata_without_unpickling(real_dcp_checkpoint, corruption):
    root, _ = real_dcp_checkpoint
    metadata = root / ".metadata"
    payload = metadata.read_bytes()
    if corruption == "shard_name":
        assert b"__0_0.distcp" in payload
        metadata.write_bytes(payload.replace(b"__0_0.distcp", b"__9_9.distcp"))
    else:
        metadata.write_bytes(payload[:-1])
    with pytest.raises(ValueError, match="DCP metadata|do not exactly match"):
        schema_module._validate_dcp_layout(root, artifact_name="model")


def test_coordinated_sync_candidate_allows_only_partial_local_dcp_shards(
    tmp_path,
):
    output = tmp_path / "checkpoint-15"
    _write_complete_policy_checkpoint(output, manifest_step=15, trainer_step=15)
    _write_consistency_marker(output, step=15)
    (output / "model.safetensors").unlink()
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        _write_dcp_metadata(
            dcp_dir / ".metadata",
            "__0_0.distcp",
            "__1_0.distcp",
        )
        _write_minimal_pytorch_zip(dcp_dir / "__0_0.distcp")
    _write_minimal_pytorch_zip(
        output / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": 15}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        output / "rng_state_0.pth",
        pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
    )

    with pytest.raises(ValueError, match="DCP .metadata|do not exactly match"):
        validate_policy_checkpoint_directory(output, purpose="any")
    with pytest.raises(ValueError, match="DCP .metadata|do not exactly match"):
        validate_policy_checkpoint_directory(output, purpose="resume")

    manifest = validate_policy_checkpoint_sync_candidate(
        output,
        expected_global_step=15,
    )
    assert manifest["global_step"] == 15

    config_path = output / "config.json"
    config_text = config_path.read_text(encoding="utf-8")
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=15)
    config_path.write_text(config_text, encoding="utf-8")

    with pytest.raises(ValueError, match="step mismatch|global_step"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=14)

    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        _write_minimal_pytorch_zip(dcp_dir / "__1_0.distcp")
    with pytest.raises(ValueError, match="RNG rank set"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    (output / "rng_state_1.pth").write_bytes((output / "rng_state_0.pth").read_bytes())
    validate_policy_checkpoint_directory(output, purpose="resume")
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        validate_policy_checkpoint_directory(output, purpose="load")


def test_coordinated_sync_leader_requires_dcp_metadata(tmp_path):
    output = tmp_path / "checkpoint-15"
    _write_complete_policy_checkpoint(output, manifest_step=15, trainer_step=15)
    _write_consistency_marker(output, step=15)
    (output / "model.safetensors").unlink()
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        _write_minimal_pytorch_zip(dcp_dir / "__0_0.distcp")
    _write_minimal_pytorch_zip(
        output / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": 15}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        output / "rng_state.pth",
        pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
    )

    with pytest.raises(ValueError, match="no DCP .metadata"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=15)


def test_coordinated_sync_candidate_rejects_unexpected_or_unsafe_dcp_entries(tmp_path):
    output = tmp_path / "checkpoint-16"
    _write_complete_policy_checkpoint(output, manifest_step=16, trainer_step=16)
    _write_consistency_marker(output, step=16)
    (output / "model.safetensors").unlink()
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        _write_dcp_metadata(dcp_dir / ".metadata", "__0_0.distcp")
        _write_minimal_pytorch_zip(dcp_dir / "__0_0.distcp")
    _write_minimal_pytorch_zip(
        output / "scheduler.pt",
        pickle_payload=pickle.dumps({"last_epoch": 16}, protocol=4),
    )
    _write_minimal_pytorch_zip(
        output / "rng_state.pth",
        pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
    )

    extra = output / "pytorch_model_fsdp_0" / "unexpected.distcp"
    _write_minimal_pytorch_zip(extra)
    with pytest.raises(ValueError, match="unexpected"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=16)
    extra.unlink()

    junk = output / "pytorch_model_fsdp_0" / "partial.tmp"
    junk.write_bytes(b"partial")
    with pytest.raises(ValueError, match="unsupported or linked"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=16)


def test_resume_requires_training_state_for_a_converted_policy_component(tmp_path):
    import torch
    from enactive.core.checkpoint.training_model_state import save_training_model_state

    output = tmp_path / "checkpoint-17"
    _write_complete_policy_checkpoint(output, manifest_step=17, trainer_step=17)
    _write_hf_resume_state(output, global_step=17)
    manifest_path = output / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runtime"]["parameter_precision_overrides"] = {"generator": "bf16"}
    manifest["runtime"]["training_model_state_required"] = True
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Exact training resume requires"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    model = torch.nn.Module()
    model.generator = torch.nn.Linear(1, 1, bias=False)
    save_training_model_state(model, output, runtime=manifest["runtime"], global_step=17)
    validate_policy_checkpoint_directory(output, purpose="resume")


@pytest.mark.parametrize("field", ["training_compute_precision", "training_parameter_precision", "optimizer_precision", "reduction_precision"])
def test_policy_load_accepts_but_resume_rejects_missing_training_precision(tmp_path, field):
    output = tmp_path / "checkpoint-17"
    _write_complete_policy_checkpoint(output, manifest_step=17, trainer_step=17)
    _write_hf_resume_state(output, global_step=17)
    manifest_path = output / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["runtime"][field]
    manifest_path.write_text(json.dumps(manifest))
    validate_policy_checkpoint_directory(output, purpose="load")
    with pytest.raises(ValueError, match="missing precision fields"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_resume_requires_hf_optimizer_scheduler_and_rng_state(tmp_path):
    output = tmp_path / "checkpoint-17"
    _write_complete_policy_checkpoint(output, manifest_step=17, trainer_step=17)
    _write_hf_resume_state(output, global_step=17)
    validate_policy_checkpoint_directory(output, purpose="resume")

    for filename, message in (
        ("optimizer.pt", "optimizer archive"),
        ("scheduler.pt", "scheduler.pt"),
        ("rng_state.pth", "rng_state.pth"),
    ):
        artifact = output / filename
        payload = artifact.read_bytes()
        artifact.unlink()
        with pytest.raises(ValueError, match=message):
            validate_policy_checkpoint_directory(output, purpose="resume")
        artifact.write_bytes(payload)

    optimizer = output / "optimizer.pt"
    optimizer_payload = optimizer.read_bytes()
    _write_minimal_pytorch_zip(optimizer, pickle_payload=b"not-a-pickle")
    with pytest.raises(ValueError, match="not safely parseable"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    optimizer.write_bytes(optimizer_payload)

    scheduler = output / "scheduler.pt"
    scheduler_payload = scheduler.read_bytes()
    _write_minimal_pytorch_zip(
        scheduler,
        pickle_payload=pickle.dumps({"last_epoch": 16}, protocol=4),
    )
    with pytest.raises(ValueError, match="last_epoch/global_step mismatch"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    scheduler.write_bytes(scheduler_payload)

    rng = output / "rng_state.pth"
    rng_payload = rng.read_bytes()
    _write_minimal_pytorch_zip(rng, pickle_payload=b"not-a-pickle")
    with pytest.raises(ValueError, match="not safely parseable"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    rng.write_bytes(rng_payload)

    scaler = output / "scaler.pt"
    _write_minimal_pytorch_zip(scaler, pickle_payload=b"not-a-pickle")
    with pytest.raises(ValueError, match="not safely parseable"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    scaler.unlink()

    (output / "rng_state.pth").unlink()
    _write_minimal_pytorch_zip(output / "rng_state_0.pth")
    _write_minimal_pytorch_zip(output / "rng_state_2.pth")
    with pytest.raises(ValueError, match="training world size"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    with pytest.raises(ValueError, match="RNG rank set"):
        validate_policy_checkpoint_directory(output, purpose="resume", expected_world_size=3)


def _distributed_rng_resume_worker(rank, root):
    from datetime import timedelta
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    from transformers import Trainer
    from transformers.training_args import ParallelMode

    from enactive.core.checkpoint.training_lifecycle import resolve_policy_resume_checkpoint

    checkpoint = root / "checkpoint-1"
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        args = SimpleNamespace(world_size=2, process_index=rank, parallel_mode=ParallelMode.DISTRIBUTED)
        trainer = SimpleNamespace(args=args)
        torch.manual_seed(100 + rank)
        Trainer._save_rng_state(trainer, checkpoint)
        expected = torch.rand(4)
        dist.barrier()
        assert resolve_policy_resume_checkpoint(checkpoint, output_dir=root) == str(checkpoint)
        Trainer._load_rng_state(trainer, checkpoint)
        torch.testing.assert_close(torch.rand(4), expected, rtol=0, atol=0)
        dist.barrier()
        if rank == 1:
            (checkpoint / "rng_state_1.pth").unlink()
        dist.barrier()
        with pytest.raises(ValueError, match="RNG rank set"):
            validate_policy_checkpoint_directory(checkpoint, purpose="resume")
        with pytest.raises(ValueError, match="RNG rank set"):
            resolve_policy_resume_checkpoint(checkpoint, output_dir=root)
    finally:
        dist.destroy_process_group()


def test_distributed_resume_requires_every_saved_rng_rank(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    checkpoint = tmp_path / "checkpoint-1"
    _write_complete_policy_checkpoint(checkpoint, manifest_step=1, trainer_step=1)
    _write_hf_resume_state(checkpoint, global_step=1, ranked_rng=())
    _write_consistency_marker(checkpoint, step=1, world_size=2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    mp.spawn(_distributed_rng_resume_worker, args=(tmp_path,), nprocs=2)
    with pytest.raises(ValueError, match="RNG rank set"):
        validate_policy_checkpoint_directory(checkpoint, purpose="resume")
    (checkpoint / "rng_state_0.pth").rename(checkpoint / "rng_state.pth")
    with pytest.raises(ValueError, match="world size 2 requires ranked RNG state"):
        validate_policy_checkpoint_directory(checkpoint, purpose="resume")


def _write_deepspeed_checkpoint(
    path: Path,
    *,
    step: int,
    dp_world_size: int = 2,
    mp_world_size: int = 1,
    embedded_scheduler: bool = True,
    optimizer_dp_ranks: tuple[int, ...] | None = None,
    ranked_rng: tuple[int, ...] | None = None,
    write_latest: bool = True,
) -> None:
    tag = path / f"global_step{step}"
    tag.mkdir()
    if write_latest:
        (path / "latest").write_text(f"global_step{step}\n", encoding="utf-8")
    for mp_rank in range(mp_world_size):
        _write_minimal_pytorch_zip(
            tag / f"mp_rank_{mp_rank:02d}_model_states.pt",
            pickle_payload=pickle.dumps(
                {
                    "global_steps": step,
                    "dp_world_size": dp_world_size,
                    "mp_world_size": mp_world_size,
                    "lr_scheduler": (
                        {"last_epoch": step} if embedded_scheduler else None
                    ),
                },
                protocol=4,
            ),
        )
    optimizer_ranks = tuple(range(dp_world_size)) if optimizer_dp_ranks is None else optimizer_dp_ranks
    for dp_rank in optimizer_ranks:
        for mp_rank in range(mp_world_size):
            _write_minimal_pytorch_zip(
                tag
                / (
                    f"bf16_zero_pp_rank_{dp_rank}_mp_rank_{mp_rank:02d}"
                    "_optim_states.pt"
                ),
                pickle_payload=pickle.dumps(
                    {
                        "optimizer_state_dict": {},
                        "ds_config": {},
                        "ds_version": "0.18.3",
                    },
                    protocol=4,
                ),
            )
    if not embedded_scheduler:
        _write_minimal_pytorch_zip(
            path / "scheduler.pt",
            pickle_payload=pickle.dumps(
                {"last_epoch": step, "_step_count": step + 1},
                protocol=4,
            ),
        )
    if ranked_rng is None and dp_world_size * mp_world_size == 1:
        _write_minimal_pytorch_zip(
            path / "rng_state.pth",
            pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
        )
    else:
        for rank in range(dp_world_size * mp_world_size) if ranked_rng is None else ranked_rng:
            _write_minimal_pytorch_zip(
                path / f"rng_state_{rank}.pth",
                pickle_payload=pickle.dumps({"cpu": b"state"}, protocol=4),
            )


def test_deepspeed_resume_requires_exact_tag_step_and_rank_shards(tmp_path):
    output = tmp_path / "checkpoint-21"
    _write_complete_policy_checkpoint(output, manifest_step=21, trainer_step=21)
    _write_deepspeed_checkpoint(output, step=21)
    validate_policy_checkpoint_directory(output, purpose="resume")

    missing = output / "global_step21/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt"
    payload = missing.read_bytes()
    missing.unlink()
    with pytest.raises(ValueError, match="declared topology"):
        validate_policy_checkpoint_directory(output, purpose="resume")
    missing.write_bytes(payload)

    (output / "latest").write_text("global_step20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="latest/tag mismatch"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_deepspeed_validates_every_model_shard_step(tmp_path):
    output = tmp_path / "checkpoint-22"
    _write_complete_policy_checkpoint(output, manifest_step=22, trainer_step=22)
    _write_deepspeed_checkpoint(output, step=22, dp_world_size=1, mp_world_size=2)
    stale_model = output / "global_step22/mp_rank_01_model_states.pt"
    _write_minimal_pytorch_zip(
        stale_model,
        pickle_payload=pickle.dumps(
            {
                "global_steps": 21,
                "dp_world_size": 1,
                "mp_world_size": 2,
                "lr_scheduler": {"last_epoch": 21},
            },
            protocol=4,
        ),
    )

    with pytest.raises(ValueError, match="step/topology metadata is invalid"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_deepspeed_cross_checks_embedded_scheduler_step(tmp_path):
    output = tmp_path / "checkpoint-22"
    _write_complete_policy_checkpoint(output, manifest_step=22, trainer_step=22)
    _write_deepspeed_checkpoint(output, step=22, dp_world_size=1)
    model_state = output / "global_step22/mp_rank_00_model_states.pt"
    _write_minimal_pytorch_zip(
        model_state,
        pickle_payload=pickle.dumps(
            {
                "global_steps": 22,
                "dp_world_size": 1,
                "mp_world_size": 1,
                "lr_scheduler": {"last_epoch": 21},
            },
            protocol=4,
        ),
    )

    with pytest.raises(ValueError, match="embedded scheduler last_epoch"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_coordinated_sync_candidate_rejects_partial_deepspeed(tmp_path):
    output = tmp_path / "checkpoint-23"
    _write_complete_policy_checkpoint(output, manifest_step=23, trainer_step=23)
    _write_consistency_marker(output, step=23)
    _write_deepspeed_checkpoint(output, step=23)
    validate_policy_checkpoint_sync_candidate(output, expected_global_step=23)

    missing = output / "global_step23/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt"
    missing.unlink()
    with pytest.raises(ValueError, match="declared topology"):
        validate_policy_checkpoint_sync_candidate(output, expected_global_step=23)


def test_node_local_deepspeed_save_accepts_rank_subset_without_latest(tmp_path):
    output = tmp_path / "checkpoint-24"
    _write_complete_policy_checkpoint(output, manifest_step=24, trainer_step=24)
    _write_deepspeed_checkpoint(
        output,
        step=24,
        dp_world_size=16,
        optimizer_dp_ranks=tuple(range(8, 16)),
        ranked_rng=tuple(range(8, 16)),
        write_latest=False,
    )

    with pytest.raises(ValueError, match="readable latest"):
        validate_policy_checkpoint_directory(output, purpose="resume")

    manifest = validate_policy_checkpoint_node_local_save_candidate(
        output,
        expected_global_step=24,
        expected_world_size=16,
        expected_local_world_size=8,
    )
    assert manifest["global_step"] == 24
    assert not (output / "latest").exists()
    assert ensure_deepspeed_latest_record(output, expected_global_step=24)
    assert (output / "latest").read_text(encoding="utf-8").strip() == "global_step24"

    with pytest.raises(ValueError, match="declared topology"):
        validate_policy_checkpoint_directory(output, purpose="resume")

    (output / "global_step24/bf16_zero_pp_rank_15_mp_rank_00_optim_states.pt").unlink()
    with pytest.raises(ValueError, match="local world size"):
        validate_policy_checkpoint_node_local_save_candidate(
            output,
            expected_global_step=24,
            expected_world_size=16,
            expected_local_world_size=8,
        )


def test_parallel_node_local_resumes_can_repair_missing_deepspeed_latest(tmp_path, monkeypatch):
    (tmp_path / "global_step24").mkdir()
    latest = tmp_path / "latest"
    both_staged = Barrier(2)
    original_replace = os.replace

    def delayed_replace(source, target):
        if Path(target) == latest:
            both_staged.wait(timeout=10)
        original_replace(source, target)

    monkeypatch.setattr(os, "replace", delayed_replace)

    with ThreadPoolExecutor(max_workers=2) as executor:
        resumes = [
            executor.submit(ensure_deepspeed_latest_record, tmp_path, expected_global_step=24)
            for _ in range(2)
        ]
        for resume in resumes:
            assert resume.result(timeout=15)

    assert latest.read_text(encoding="utf-8") == "global_step24\n"
    assert {path.name for path in tmp_path.iterdir()} == {"global_step24", "latest"}


@pytest.mark.parametrize("local_ranks", [(0, 1), (2, 3)])
def test_node_local_deepspeed_save_checks_exact_global_rank_set(tmp_path, local_ranks):
    output = tmp_path / "checkpoint-25"
    _write_complete_policy_checkpoint(output, manifest_step=25, trainer_step=25)
    _write_deepspeed_checkpoint(
        output,
        step=25,
        dp_world_size=4,
        optimizer_dp_ranks=local_ranks,
        ranked_rng=local_ranks,
        write_latest=0 in local_ranks,
    )

    validate_policy_checkpoint_node_local_save_candidate(
        output,
        expected_global_step=25,
        expected_world_size=4,
        expected_local_world_size=2,
        deepspeed_local_ranks=local_ranks,
    )
    wrong_ranks = (0, 1) if local_ranks == (2, 3) else (2, 3)
    with pytest.raises(ValueError, match="declared topology"):
        validate_policy_checkpoint_node_local_save_candidate(
            output,
            expected_global_step=25,
            expected_world_size=4,
            expected_local_world_size=2,
            deepspeed_local_ranks=wrong_ranks,
        )
    (output / f"rng_state_{local_ranks[-1]}.pth").rename(output / f"rng_state_{wrong_ranks[0]}.pth")
    with pytest.raises(ValueError, match="RNG rank set"):
        validate_policy_checkpoint_node_local_save_candidate(
            output, expected_global_step=25, expected_world_size=4, expected_local_world_size=2,
        )


def test_coordinated_consistency_marker_is_versioned_and_step_bound(tmp_path):
    output = tmp_path / "checkpoint-30"
    output.mkdir()
    _write_consistency_marker(output, step=30, world_size=16)
    assert validate_checkpoint_consistency_marker(
        output,
        expected_global_step=30,
        expected_world_size=16,
    )["world_size"] == 16

    marker = output / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    marker.write_text("ok\n", encoding="utf-8")
    with pytest.raises(ValueError, match="valid JSON"):
        validate_checkpoint_consistency_marker(
            output,
            expected_global_step=30,
            expected_world_size=16,
        )

    _write_consistency_marker(output, step=30, world_size=8)
    with pytest.raises(ValueError, match="world_size mismatch"):
        validate_checkpoint_consistency_marker(
            output,
            expected_global_step=30,
            expected_world_size=16,
        )


def test_deepspeed_accepts_and_cross_checks_root_scheduler_state(tmp_path):
    output = tmp_path / "checkpoint-25"
    _write_complete_policy_checkpoint(output, manifest_step=25, trainer_step=25)
    _write_deepspeed_checkpoint(output, step=25, embedded_scheduler=False)
    validate_policy_checkpoint_directory(output, purpose="resume")

    scheduler = output / "scheduler.pt"
    _write_minimal_pytorch_zip(
        scheduler,
        pickle_payload=pickle.dumps(
            {"last_epoch": 24, "_step_count": 26},
            protocol=4,
        ),
    )
    with pytest.raises(ValueError, match="last_epoch/global_step mismatch"):
        validate_policy_checkpoint_directory(output, purpose="resume")

    _write_minimal_pytorch_zip(
        scheduler,
        pickle_payload=pickle.dumps(
            {"last_epoch": 25, "_step_count": 25},
            protocol=4,
        ),
    )
    with pytest.raises(ValueError, match="_step_count/global_step mismatch"):
        validate_policy_checkpoint_directory(output, purpose="resume")


def test_final_directory_scan_checks_text_json_and_safetensors_headers(tmp_path):
    output = tmp_path / "policy-step-1"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(_checkpoint_config()), encoding="utf-8")
    (output / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (output / "notes.txt").write_text("portable policy", encoding="utf-8")
    _write_safetensors_header(
        output / "model.safetensors",
        {
            "generator.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "__metadata__": {"format": "pt"},
        },
    )

    assert_brand_neutral_checkpoint_directory(output)

    retired = "".join(("x", "nav"))
    (output / "notes.txt").write_text(f"producer={retired}", encoding="utf-8")
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)

    (output / "notes.txt").write_text("portable policy", encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps({"producer": retired}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="config.json"):
        assert_brand_neutral_checkpoint_directory(output)


def test_final_directory_scan_rejects_branded_tensor_keys_and_output_name(tmp_path):
    output = tmp_path / "policy-step-2"
    output.mkdir()
    retired = "".join(("x", "nav"))
    _write_safetensors_header(
        output / "model.safetensors",
        {
            f"{retired}.generator.weight": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [0, 4],
            }
        },
    )
    with pytest.raises(ValueError, match="header"):
        assert_brand_neutral_checkpoint_directory(output)

    branded_output = tmp_path / f"{retired}-step-2"
    branded_output.mkdir()
    with pytest.raises(ValueError, match="directory name"):
        assert_brand_neutral_checkpoint_directory(branded_output)


@pytest.mark.parametrize(
    "filename",
    ["optimizer.pt", "scheduler.pth", "rng_state.bin", "__0_0.distcp"],
)
def test_final_directory_scan_checks_pytorch_zip_metadata_without_tensor_bytes(
    tmp_path,
    filename: str,
):
    output = tmp_path / "policy-step-opaque"
    output.mkdir()
    current_brand_storage = "".join(("en", "active", " tensor bytes")).encode("ascii")
    artifact = output / filename
    _write_minimal_pytorch_zip(
        artifact,
        pickle_payload=b"portable optimizer metadata",
        storage_payload=current_brand_storage,
    )

    # Tensor storage bytes are intentionally opaque and must not be loaded or
    # scanned, while the surrounding archive contract remains verifiable.
    assert_brand_neutral_checkpoint_directory(output)

    branded_metadata = "".join(("output_dir=/srv/", "x", "nav")).encode("ascii")
    _write_minimal_pytorch_zip(
        artifact,
        pickle_payload=branded_metadata,
        storage_payload=b"opaque",
    )
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)


def test_final_directory_scan_rejects_branded_or_unknown_zip_entries(tmp_path):
    output = tmp_path / "policy-step-zip-entry"
    output.mkdir()
    artifact = output / "optimizer.pt"
    branded_entry = "".join(("archive/", "x", "nav", ".json"))
    _write_minimal_pytorch_zip(
        artifact,
        extra_entries={branded_entry: b"{}"},
    )
    with pytest.raises(ValueError, match="archive entry name"):
        assert_brand_neutral_checkpoint_directory(output)

    _write_minimal_pytorch_zip(
        artifact,
        extra_entries={"archive/unclassified.blob": b"opaque metadata"},
    )
    with pytest.raises(ValueError, match="unsupported opaque entry"):
        assert_brand_neutral_checkpoint_directory(output)


def test_final_directory_scan_fails_closed_for_legacy_pickle_and_pickle_weights(tmp_path):
    output = tmp_path / "policy-step-legacy"
    output.mkdir()
    (output / "optimizer.pt").write_bytes(b"not a ZIP pickle stream")
    with pytest.raises(ValueError, match="not a supported PyTorch ZIP"):
        assert_brand_neutral_checkpoint_directory(output)

    (output / "optimizer.pt").unlink()
    _write_minimal_pytorch_zip(output / "pytorch_model.bin")
    with pytest.raises(ValueError, match="pickle model weights are not accepted"):
        assert_brand_neutral_checkpoint_directory(output)


def test_final_directory_scan_checks_small_binary_metadata(tmp_path):
    output = tmp_path / "policy-step-tokenizer"
    output.mkdir()
    model_file = output / "spiece.model"
    model_file.write_bytes(b"portable sentencepiece metadata")
    assert_brand_neutral_checkpoint_directory(output)

    model_file.write_bytes("".join(("producer=", "x", "nav")).encode("ascii"))
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)


def test_finalizer_removes_nonportable_training_arguments(tmp_path):
    output = tmp_path / "policy-step-training-args"
    output.mkdir()
    training_args = output / TRAINING_ARGUMENTS_FILENAME
    training_args.write_bytes(
        "".join(("output_dir=/srv/", "en", "active", "/run")).encode("ascii")
    )

    assert remove_nonportable_checkpoint_artifacts(output) == (
        TRAINING_ARGUMENTS_FILENAME,
    )
    assert not training_args.exists()
    assert remove_nonportable_checkpoint_artifacts(output) == ()

    training_args.write_bytes(b"non-portable")
    with pytest.raises(ValueError, match="must be removed by the checkpoint writer"):
        assert_brand_neutral_checkpoint_directory(output)
    assert training_args.exists()

    checks = checkpoint_checks(output)
    artifact_check = next(
        check for check in checks if check.name == "checkpoint artifact contract"
    )
    assert not artifact_check.ok
    assert training_args.exists()


def test_real_torch_save_metadata_is_scanned_without_loading_storage(tmp_path):
    torch = pytest.importorskip("torch")
    output = tmp_path / "policy-step-real-torch"
    output.mkdir()
    artifact = output / "optimizer.pt"
    torch.save({"state": torch.arange(8), "param_groups": []}, artifact)
    assert_brand_neutral_checkpoint_directory(output)

    branded_path = "".join(("/srv/", "x", "nav", "/run"))
    torch.save({"state": torch.arange(8), "output_dir": branded_path}, artifact)
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)


def test_final_directory_scan_rejects_branded_symbolic_link_target(tmp_path):
    output = tmp_path / "policy-step-3"
    output.mkdir()
    retired = "".join(("x", "nav"))
    link = output / "model.safetensors"
    try:
        os.symlink(f"../{retired}-source/model.safetensors", link)
    except OSError as exc:
        pytest.skip(f"symbolic links are not available: {exc}")

    with pytest.raises(ValueError, match="symbolic-link target"):
        assert_brand_neutral_checkpoint_directory(output)


def test_policy_safetensors_layout_rejects_linked_weight_files(tmp_path):
    output = tmp_path / "policy-step-linked"
    output.mkdir()
    source = tmp_path / "source.safetensors"
    source.write_bytes(b"linked payload")
    try:
        (output / "model.safetensors").symlink_to(source)
    except OSError as exc:
        pytest.skip(f"symbolic links are not available: {exc}")

    with pytest.raises(ValueError, match="self-contained"):
        schema_module.validate_policy_safetensors_layout(output)


def test_final_directory_scan_strictly_validates_existing_manifest(tmp_path):
    output = tmp_path / "policy-step-4"
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(_checkpoint_config()),
        encoding="utf-8",
    )
    (output / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    (output / "checkpoint_manifest.json").write_text(
        json.dumps(_checkpoint_manifest(metadata_file="missing.json")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metadata_file"):
        assert_brand_neutral_checkpoint_directory(output)


def test_nonrecursive_scan_ignores_non_checkpoint_diagnostic_contents(tmp_path):
    output = tmp_path / "policy-run"
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(_checkpoint_config()),
        encoding="utf-8",
    )
    retired = "".join(("x", "nav"))
    diagnostics = output / f"{retired}_training_diagnostics"
    diagnostics.mkdir()
    (diagnostics / "report.json").write_text(
        json.dumps({"application": retired}),
        encoding="utf-8",
    )

    assert_brand_neutral_checkpoint_directory(output, recursive=False)
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)


def test_dcp_metadata_is_scanned_as_opaque_bytes_without_deserialization(tmp_path):
    output = tmp_path / "policy-step-dcp"
    output.mkdir()
    metadata = output / ".metadata"
    metadata.write_bytes(b"opaque-dcp-metadata")
    assert_brand_neutral_checkpoint_directory(output)

    metadata.write_bytes("".join(("/srv/", "x", "nav", "/run")).encode("ascii"))
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_directory(output)


def test_publish_path_no_replace_moves_complete_staging_directory(tmp_path):
    staging = tmp_path / ".policy-step-7.staging"
    staging.mkdir()
    (staging / "complete.txt").write_text("complete", encoding="utf-8")
    destination = tmp_path / "policy-step-7"

    publish_path_no_replace(staging, destination)

    assert not staging.exists()
    assert (destination / "complete.txt").read_text(encoding="utf-8") == "complete"
    assert not (tmp_path / ".policy-step-7.publish.lock").exists()


def test_publish_path_no_replace_never_clobbers_existing_target(tmp_path):
    staging = tmp_path / ".policy-step-8.staging"
    staging.mkdir()
    (staging / "candidate.txt").write_text("candidate", encoding="utf-8")
    destination = tmp_path / "policy-step-8"
    destination.mkdir()
    (destination / "sentinel.txt").write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        publish_path_no_replace(staging, destination)

    assert staging.is_dir()
    assert (destination / "sentinel.txt").read_text(encoding="utf-8") == "original"
    assert not (tmp_path / ".policy-step-8.publish.lock").exists()


def test_publish_path_no_replace_respects_existing_publisher_reservation(tmp_path):
    staging = tmp_path / ".policy-step-9.staging"
    staging.mkdir()
    destination = tmp_path / "policy-step-9"
    reservation = tmp_path / ".policy-step-9.publish.lock"
    reservation.write_text("reserved", encoding="utf-8")

    with pytest.raises(FileExistsError, match="reserved target"):
        publish_path_no_replace(staging, destination)

    assert staging.is_dir()
    assert not destination.exists()
    assert reservation.read_text(encoding="utf-8") == "reserved"


def test_publish_path_no_replace_uses_windows_rename_fallback(tmp_path, monkeypatch):
    staging = tmp_path / ".policy-step-win.staging"
    staging.mkdir()
    destination = tmp_path / "policy-step-win"
    calls: list[tuple[Path, Path]] = []
    original_rename = os.rename

    def recording_rename(source, target):
        calls.append((Path(source), Path(target)))
        original_rename(source, target)

    from enactive.core.checkpoint import hygiene as hygiene_module

    monkeypatch.setattr(hygiene_module.sys, "platform", "win32")
    monkeypatch.setattr(hygiene_module.os, "rename", recording_rename)

    publish_path_no_replace(staging, destination)

    assert calls == [(staging, destination)]
    assert destination.is_dir()


def test_publish_path_no_replace_uses_linux_kernel_no_replace_path(tmp_path, monkeypatch):
    staging = tmp_path / ".policy-step-linux.staging"
    staging.mkdir()
    destination = tmp_path / "policy-step-linux"
    calls: list[tuple[Path, Path]] = []
    original_rename = os.rename

    def simulated_renameat2(source, target):
        calls.append((Path(source), Path(target)))
        original_rename(source, target)
        return True

    def unexpected_fallback(*_args):
        raise AssertionError("Linux publication unexpectedly used the os.rename fallback")

    from enactive.core.checkpoint import hygiene as hygiene_module

    monkeypatch.setattr(hygiene_module.sys, "platform", "linux")
    monkeypatch.setattr(hygiene_module, "_linux_rename_no_replace", simulated_renameat2)
    monkeypatch.setattr(hygiene_module.os, "rename", unexpected_fallback)

    publish_path_no_replace(staging, destination)

    assert calls == [(staging, destination)]
    assert destination.is_dir()


@pytest.mark.parametrize(
    "value",
    ["".join(("X", "Nav", "Pi"))],
)
def test_branded_checkpoint_payload_is_rejected(value: str):
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        assert_brand_neutral_checkpoint_payload(
            {"value": value},
            artifact_name="config.json",
        )


@pytest.mark.parametrize("value", ["LayerwiseModel", "/srv/Enactive/output/checkpoint"])
def test_current_project_identity_is_not_treated_as_a_retired_brand(value: str):
    assert_brand_neutral_checkpoint_payload(
        {"value": value},
        artifact_name="config.json",
    )


def test_smoke_fixture_uses_the_neutral_checkpoint_identity():
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "enactive/evaluation/diagnostics/fixtures/smoke/checkpoint/config.json").read_text(
            encoding="utf-8"
        )
    )
    assert config["model_type"] == "tiny"
    assert not {
        "checkpoint_format",
        "checkpoint_version",
        "model_family",
        "architectures",
    }.intersection(config)
    assert_brand_neutral_checkpoint_payload(config, artifact_name="config.json")


def test_model_scaffold_generates_neutral_checkpoint_identity_and_path():
    config_source = _config_source("probe")
    init_source = _init_export_source("probe")
    retired_config_base = "".join(("EmbodiedPolicy", "Config"))
    assert 'model_type = "probe"' in config_source
    assert 'model_type = "enactive_probe"' not in config_source
    assert retired_config_base not in config_source
    assert "target = Path(output_dir)" in init_source
    assert "EnactiveInit" not in init_source
    assert "begin_policy_export(target)" in init_source
    assert init_source.index("begin_policy_export(target)") < init_source.index(
        "save_pretrained(target)"
    )
    assert "write_policy_export_contract" in init_source
    assert 'artifact_stage="initialization"' in init_source
    assert 'finalize_policy_checkpoint(target, purpose="load")' in init_source


def test_checkpoint_inspection_reports_model_type_without_legacy_identity():
    root = Path(__file__).resolve().parents[2]
    source = (root / "cli/commands/ckpt.py").read_text(encoding="utf-8")
    assert '"model_type": config.get("model_type")' in source
    assert 'config.get("model_family")' not in source
    assert '"model_mode": config.get("model_mode")' not in source


def test_schema_source_does_not_restore_the_retired_checkpoint_abi_symbols():
    root = Path(__file__).resolve().parents[2]
    source = (root / "enactive/core/checkpoint/schema.py").read_text(encoding="utf-8")
    retired_symbols = (
        "".join(("CHECKPOINT_", "ARCHITECTURE")),
        "".join(("CHECKPOINT_", "FORMAT")),
        "".join(("CHECKPOINT_", "VERSION")),
    )
    assert all(symbol not in source for symbol in retired_symbols)


def test_checkpoint_documentation_uses_model_type_identity():
    root = Path(__file__).resolve().parents[2]
    add_model = (root / "docs/development/add_model.md").read_text(encoding="utf-8")
    dreamzero = (root / "docs/architecture/models/generator.md").read_text(
        encoding="utf-8"
    )
    ci_docs = (root / "docs/development/ci.md").read_text(encoding="utf-8")

    assert '"model_type": "foo"' in add_model
    assert '"architectures": ["EnactiveFoo"]' not in add_model
    assert "`architectures` 和 `model_mode`" not in add_model
    assert "`model_family=dreamzero`" not in dreamzero
    assert "checkpoint `model_mode`" not in ci_docs


def test_openpi_converter_has_a_neutral_tool_name_and_checkpoint_report():
    root = Path(__file__).resolve().parents[2]
    converter = root / "tools/openpi/convert_openpi_pi05_to_policy.py"
    retired_converter = root / "tools/openpi/convert_openpi_pi05_to_enactive.py"

    assert converter.is_file()
    assert not retired_converter.exists()
    source = converter.read_text(encoding="utf-8")
    assert 'CONVERSION_REPORT_FILENAME = "conversion_report.json"' in source
    assert '"source_checkpoint":' not in source
    assert '"enactive_config":' not in source
    assert 'finalize_policy_checkpoint(output_dir, purpose="load")' in source


def test_bpe_asset_mapping_is_portable_and_rejects_unknown_custom_assets(tmp_path):
    assert bpe_asset_from_directory(r"C:\assets\bpe_assets_pi_native") == "pi_native"
    assert bpe_asset_from_directory("/srv/assets/bpe_assets_vln_h16_v1") == "vln_h16_v1"
    assert validate_bpe_asset("PI_NATIVE") == "pi_native"
    assert resolve_bpe_asset_directory(
        "vln_h16_v1",
        package_dir=tmp_path,
    ) == str(tmp_path / "bpe_assets_vln_h16_v1")

    with pytest.raises(ValueError, match="unknown custom BPE asset"):
        bpe_asset_from_directory("/srv/assets/custom_navigation_bpe")
    with pytest.raises(ValueError, match="Unknown bpe_asset"):
        validate_bpe_asset("custom")


def test_resume_requires_declared_buffer_only_training_snapshot(tmp_path):
    output = tmp_path / "checkpoint-17"
    _write_complete_policy_checkpoint(output, manifest_step=17, trainer_step=17)
    _write_hf_resume_state(output, global_step=17)
    manifest_path = output / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["runtime"]["parameter_precision"] == manifest["runtime"]["optimizer_precision"] == "fp32"
    manifest["runtime"]["training_model_state_required"] = True
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Exact training resume requires training_model.safetensors"):
        validate_policy_checkpoint_directory(output, purpose="resume")
