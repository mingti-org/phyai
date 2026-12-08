from __future__ import annotations

import json
from pathlib import Path

import pytest

from enactive.core.checkpoint import training_lifecycle
from enactive.core.checkpoint.schema import (
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_MANIFEST_FILENAME,
    COMPONENT_MANIFEST_FILENAME,
)
from enactive.core.checkpoint.training_lifecycle import (
    prepare_training_checkpoint_save,
    validate_training_checkpoint_precision,
)


@pytest.mark.parametrize("manifest_name", [CHECKPOINT_MANIFEST_FILENAME, COMPONENT_MANIFEST_FILENAME])
def test_failed_overwrite_cannot_keep_previous_completion(tmp_path, manifest_name):
    manifest = tmp_path / manifest_name
    manifest.write_text("{}")
    marker = tmp_path / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    marker.write_text("{}")
    previous_weights = tmp_path / "model.safetensors"
    previous_weights.write_bytes(b"previous weights")

    # A persistence failure after preparation must leave the old checkpoint uncommitted.
    with pytest.raises(IsADirectoryError):
        prepare_training_checkpoint_save(tmp_path)
        tmp_path.write_bytes(b"replacement weights")

    assert not manifest.exists()
    assert not marker.exists()
    assert previous_weights.read_bytes() == b"previous weights"


def test_preparation_syncs_removed_records_and_leaves_missing_directory_absent(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(training_lifecycle, "fsync_checkpoint_directory", synced.append)
    missing = tmp_path / "checkpoint-1"
    prepare_training_checkpoint_save(missing)
    assert not missing.exists()
    assert not synced

    for filename in (
        CHECKPOINT_MANIFEST_FILENAME,
        COMPONENT_MANIFEST_FILENAME,
        CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    ):
        (tmp_path / filename).write_text("{}")
    prepare_training_checkpoint_save(tmp_path)
    assert synced == [tmp_path]
    assert not list(tmp_path.iterdir())


def test_preparation_propagates_failure_after_syncing_revocation(tmp_path, monkeypatch):
    (tmp_path / CHECKPOINT_MANIFEST_FILENAME).write_text("{}")
    (tmp_path / COMPONENT_MANIFEST_FILENAME).mkdir()
    synced = []
    monkeypatch.setattr(training_lifecycle, "fsync_checkpoint_directory", synced.append)
    with pytest.raises(IsADirectoryError):
        prepare_training_checkpoint_save(tmp_path)
    assert not (tmp_path / CHECKPOINT_MANIFEST_FILENAME).exists()
    assert synced == [tmp_path]


def _write_policy_precision(root: Path, runtime: dict) -> None:
    (root / CHECKPOINT_MANIFEST_FILENAME).write_text(
        json.dumps({"runtime": {"training_model_state_required": False, **runtime}})
    )


def test_policy_precision_accepts_normalized_manifest_axes(tmp_path):
    _write_policy_precision(
        tmp_path,
        {
            "training_compute_precision": "bfloat16",
            "training_parameter_precision": "float16",
            "optimizer_precision": "float32",
            "reduction_precision": "float32",
        },
    )
    validate_training_checkpoint_precision(
        tmp_path,
        compute_precision="bf16",
        parameter_precision="fp16",
        optimizer_precision="fp32",
        reduction_precision="fp32",
    )


@pytest.mark.parametrize("axis", ["compute", "parameter", "optimizer", "reduction"])
def test_policy_precision_rejects_each_resume_axis_mismatch(tmp_path, axis):
    _write_policy_precision(
        tmp_path,
        {
            "training_compute_precision": "bf16",
            "training_parameter_precision": "bf16",
            "optimizer_precision": "fp32",
            "reduction_precision": "fp32",
        },
    )
    current = dict(
        compute_precision="bf16", parameter_precision="bf16", optimizer_precision="fp32", reduction_precision="fp32"
    )
    current[f"{axis}_precision"] = "bf16" if axis in {"optimizer", "reduction"} else "fp32"
    with pytest.raises(ValueError, match=f"Checkpoint/runtime {axis} precision mismatch"):
        validate_training_checkpoint_precision(tmp_path, **current)


@pytest.mark.parametrize("manifest_name", [CHECKPOINT_MANIFEST_FILENAME, COMPONENT_MANIFEST_FILENAME])
@pytest.mark.parametrize(
    "missing",
    ["training_compute_precision", "training_parameter_precision", "optimizer_precision", "reduction_precision"],
)
def test_resume_rejects_missing_precision_facts(tmp_path, manifest_name, missing):
    runtime = {
        "training_compute_precision": "bf16",
        "training_parameter_precision": "bf16",
        "optimizer_precision": "fp32",
        "reduction_precision": "fp32",
    }
    del runtime[missing]
    (tmp_path / manifest_name).write_text(json.dumps({"runtime": {"training_model_state_required": False, **runtime}}))
    with pytest.raises(ValueError, match="missing precision fields"):
        validate_training_checkpoint_precision(
            tmp_path,
            compute_precision="bf16",
            parameter_precision="bf16",
            optimizer_precision="fp32",
            reduction_precision="fp32",
        )


@pytest.mark.parametrize("manifest_name", [CHECKPOINT_MANIFEST_FILENAME, COMPONENT_MANIFEST_FILENAME])
@pytest.mark.parametrize("axis", ["compute", "parameter", "optimizer", "reduction", "overrides"])
def test_policy_and_component_share_resume_precision_contract(tmp_path, manifest_name, axis):
    runtime = {
        "training_compute_precision": "bf16",
        "training_parameter_precision": "bf16",
        "optimizer_precision": "fp32",
        "reduction_precision": "fp32",
    }
    (tmp_path / manifest_name).write_text(json.dumps({"runtime": {"training_model_state_required": False, **runtime}}))
    current = dict(
        compute_precision="bf16", parameter_precision="bf16", optimizer_precision="fp32", reduction_precision="fp32"
    )
    validate_training_checkpoint_precision(tmp_path, **current)
    if axis == "overrides":
        current["parameter_precision_overrides"] = {"generator": "fp32"}
    else:
        current[f"{axis}_precision"] = "bf16" if axis in {"optimizer", "reduction"} else "fp32"
    with pytest.raises(ValueError, match="Checkpoint/runtime .* mismatch"):
        validate_training_checkpoint_precision(tmp_path, **current)


@pytest.mark.parametrize("manifests", [[], [CHECKPOINT_MANIFEST_FILENAME, COMPONENT_MANIFEST_FILENAME]])
def test_resume_rejects_absent_or_ambiguous_precision_owner(tmp_path, manifests):
    for name in manifests:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="exactly one"):
        validate_training_checkpoint_precision(
            tmp_path,
            compute_precision="bf16",
            parameter_precision="bf16",
            optimizer_precision="fp32",
            reduction_precision="fp32",
        )


def test_policy_precision_rejects_invalid_runtime(tmp_path):
    (tmp_path / CHECKPOINT_MANIFEST_FILENAME).write_text('{"runtime": ["bf16"]}')
    with pytest.raises(ValueError, match="Cannot validate checkpoint precision contract"):
        validate_training_checkpoint_precision(
            tmp_path,
            compute_precision="bf16",
            parameter_precision="bf16",
            optimizer_precision="fp32",
            reduction_precision="fp32",
        )


def test_checkpoint_metadata_commits_component_precision_overrides():
    from types import SimpleNamespace
    from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
    from enactive.core.checkpoint.schema import training_precision_contract

    payload = build_vla_checkpoint_metadata(
        metadata_payload={},
        reduce_action_horizon_stats=True,
        canonical_history_target_path_length_m=None,
        data_args=SimpleNamespace(action_horizon=4),
        model_family="conditioned",
        runtime_args=SimpleNamespace(
            compute_precision="bfloat16",
            parameter_precision="float32",
            optimizer_precision="float32",
            parameter_precision_overrides={"generator": "bfloat16"},
        ),
    )
    assert training_precision_contract(payload["manifest"]["runtime"]) == {
        "training_compute_precision": "bf16",
        "training_parameter_precision": "fp32",
        "optimizer_precision": "fp32",
        "reduction_precision": "fp32",
        "training_parameter_precision_overrides": {"generator": "bf16"},
    }


@pytest.mark.parametrize("export", [None, "fp32", "bf16", "fp16"])
def test_uniform_export_does_not_rewrite_component_training_precision(export):
    from types import SimpleNamespace
    from enactive.core.checkpoint.metadata import build_training_precision_metadata
    from enactive.core.checkpoint.schema import training_precision_contract, validate_checkpoint_runtime_abi

    args = SimpleNamespace(
        compute_precision="bf16",
        parameter_precision="fp32",
        optimizer_precision="fp32",
        reduction_precision="bf16",
        export_precision=export,
        parameter_precision_overrides={"generator": "bf16"},
    )
    runtime = build_training_precision_metadata(args)
    assert runtime["parameter_precision"] == (export or "fp32")
    assert runtime["parameter_precision_overrides"] == ({"generator": "bf16"} if export is None else {})
    assert training_precision_contract(runtime) == {
        "training_compute_precision": "bf16",
        "training_parameter_precision": "fp32",
        "optimizer_precision": "fp32",
        "reduction_precision": "bf16",
        "training_parameter_precision_overrides": {"generator": "bf16"},
    }
    assert args.parameter_precision_overrides == {"generator": "bf16"}
    validate_checkpoint_runtime_abi(runtime)


def test_export_dtype_is_not_used_to_validate_native_optimizer_dtype():
    from types import SimpleNamespace
    from enactive.core.checkpoint.metadata import build_training_precision_metadata
    from enactive.core.checkpoint.schema import validate_checkpoint_runtime_abi

    runtime = build_training_precision_metadata(
        SimpleNamespace(
            compute_precision="bf16",
            parameter_precision="bf16",
            optimizer_precision="bf16",
            export_precision="fp16",
        )
    )
    validate_checkpoint_runtime_abi(runtime)
    assert runtime["parameter_precision"] == "fp16"
    assert runtime["training_parameter_precision"] == runtime["optimizer_precision"] == "bf16"


def test_export_storage_metadata_describes_actual_component_parameters():
    import torch
    from enactive.core.checkpoint.metadata import build_parameter_storage_metadata

    parameters = {
        "understander.weight": torch.ones(2, dtype=torch.bfloat16),
        "generator.weight": torch.ones(2, dtype=torch.float16),
        "rlt_actor.weight": torch.ones(2),
    }
    assert build_parameter_storage_metadata(parameters.items()) == {
        "parameter_precision": "bf16",
        "parameter_precision_overrides": {"generator": "fp16", "rlt_actor": "fp32"},
    }
    parameters["generator.bias"] = torch.ones(2)
    assert build_parameter_storage_metadata(parameters.items()) == {
        "parameter_precision": "bf16",
        "parameter_precision_overrides": {
            "generator.bias": "fp32",
            "generator.weight": "fp16",
            "rlt_actor": "fp32",
        },
    }


@pytest.mark.parametrize("value", [None, "false", 0, 1])
def test_resume_requires_explicit_boolean_training_state_fact(tmp_path, value):
    _write_policy_precision(
        tmp_path,
        {
            "training_compute_precision": "fp32",
            "training_parameter_precision": "fp32",
            "optimizer_precision": "fp32",
            "reduction_precision": "fp32",
            "training_model_state_required": value,
        },
    )
    with pytest.raises(ValueError, match="requires boolean training_model_state_required"):
        validate_training_checkpoint_precision(
            tmp_path,
            compute_precision="fp32",
            parameter_precision="fp32",
            optimizer_precision="fp32",
            reduction_precision="fp32",
        )
