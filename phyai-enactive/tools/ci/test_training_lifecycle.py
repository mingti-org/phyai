from __future__ import annotations

import json
import pickle
import struct
import zipfile
from pathlib import Path

import pytest

from enactive.core.checkpoint.schema import (
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
    CHECKPOINT_CONSISTENCY_MARKER_VERSION,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
)
from enactive.core.checkpoint.training_lifecycle import (
    TRAINING_COMPLETE_FILENAME,
    finalize_training_output,
    resolve_policy_resume_checkpoint,
    trainer_state_resume_fingerprint,
    validate_coordinated_node_local_save,
    validate_coordinated_sync_candidate,
    validate_coordinated_checkpoint_marker,
    validate_resumable_policy_checkpoint,
    validate_training_complete,
)
from enactive.core.checkpoint import training_lifecycle as lifecycle_module
from enactive.core.checkpoint import publication as publication_module
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def _write_torch_zip(path: Path, payload: object | None = None) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(
            "archive/data.pkl",
            pickle.dumps({} if payload is None else payload, protocol=4),
        )
        archive.writestr("archive/data/0", b"opaque")
        archive.writestr("archive/version", b"3\n")


def _write_partial_dcp_state(path: Path) -> None:
    path.mkdir()
    (path / ".metadata").write_bytes(
        pickle.dumps(
            {
                "storage_data": [
                    {"relative_path": "__0_0.distcp"},
                    {"relative_path": "__1_0.distcp"},
                ]
            },
            protocol=4,
        )
    )
    _write_torch_zip(path / "__0_0.distcp")


def _write_policy_checkpoint(
    path: Path,
    *,
    manifest_step: int,
    trainer_step: int | None = None,
) -> Path:
    path.mkdir(parents=True)
    _write_json(
        path / "config.json",
        ActionFlowConfig(action_horizon=16).to_dict(),
    )
    _write_json(path / "vla_metadata.json", {"statistics": {}})
    _write_json(
        path / "checkpoint_manifest.json",
        {
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "version": CHECKPOINT_MANIFEST_VERSION,
            "model_family": "layerwise",
            "metadata_file": "vla_metadata.json",
            "runtime": {
                "action_horizon": 16,
                "artifact_stage": "training",
                "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32", "parameter_precision": "fp32", "optimizer_precision": "fp32",
            },
            "global_step": manifest_step,
        },
    )
    _write_json(
        path / "trainer_state.json",
        {"global_step": manifest_step if trainer_step is None else trainer_step},
    )
    _write_minimal_safetensors(path / "model.safetensors")
    if path.name.startswith("checkpoint-"):
        _write_torch_zip(path / "optimizer.pt", {"state": {}, "param_groups": []})
        _write_torch_zip(path / "scheduler.pt", {"last_epoch": manifest_step})
        _write_torch_zip(path / "rng_state.pth", {"cpu": b"state"})
    return path


def _write_node_local_deepspeed_checkpoint(
    checkpoint: Path,
    *,
    step: int,
    dp_world_size: int,
    optimizer_dp_ranks: tuple[int, ...],
) -> None:
    (checkpoint / "optimizer.pt").unlink(missing_ok=True)
    (checkpoint / "rng_state.pth").unlink(missing_ok=True)
    tag = checkpoint / f"global_step{step}"
    tag.mkdir()
    _write_torch_zip(
        tag / "mp_rank_00_model_states.pt",
        {
            "global_steps": step,
            "dp_world_size": dp_world_size,
            "mp_world_size": 1,
            "lr_scheduler": {"last_epoch": step},
        },
    )
    for rank in optimizer_dp_ranks:
        _write_torch_zip(
            tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
            {"optimizer_state_dict": {}, "ds_config": {}, "ds_version": "0.18.3"},
        )
        _write_torch_zip(checkpoint / f"rng_state_{rank}.pth", {"cpu": b"state"})


def test_explicit_resume_requires_full_policy_manifest(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-4"
    checkpoint.mkdir()
    _write_json(checkpoint / "trainer_state.json", {"global_step": 4})
    _write_json(checkpoint / "component_manifest.json", {"global_step": 4})

    with pytest.raises((FileNotFoundError, ValueError), match="checkpoint_manifest"):
        resolve_policy_resume_checkpoint(checkpoint, output_dir=tmp_path)


def test_trainer_state_fingerprint_ignores_only_node_local_diagnostics(
    tmp_path: Path,
) -> None:
    first = tmp_path / "checkpoint-5-a"
    second = tmp_path / "checkpoint-5-b"
    first.mkdir()
    second.mkdir()
    shared = {"global_step": 5, "max_steps": 100, "save_steps": 10}
    _write_json(
        first / "trainer_state.json",
        {
            **shared,
            "is_local_process_zero": True,
            "is_world_process_zero": True,
            "log_history": [{"loss": 1.0}],
        },
    )
    _write_json(
        second / "trainer_state.json",
        {
            **shared,
            "is_local_process_zero": True,
            "is_world_process_zero": False,
            "log_history": [{"loss": 2.0}],
        },
    )

    fingerprint = trainer_state_resume_fingerprint(
        first,
        expected_global_step=5,
    )
    assert fingerprint == trainer_state_resume_fingerprint(
        second,
        expected_global_step=5,
    )
    assert lifecycle_module._main(
        ["trainer-state-fingerprint", str(second), "5", fingerprint]
    ) == 0

    _write_json(second / "trainer_state.json", {**shared, "max_steps": 101})
    assert fingerprint != trainer_state_resume_fingerprint(
        second,
        expected_global_step=5,
    )
    assert lifecycle_module._main(
        ["trainer-state-fingerprint", str(second), "5", fingerprint]
    ) == 1


@pytest.mark.parametrize(
    ("manifest_step", "trainer_step"),
    [(8, 7), (9, 9)],
)
def test_resume_rejects_every_global_step_disagreement(
    tmp_path: Path,
    manifest_step: int,
    trainer_step: int,
) -> None:
    checkpoint = _write_policy_checkpoint(
        tmp_path / "checkpoint-8",
        manifest_step=manifest_step,
        trainer_step=trainer_step,
    )

    with pytest.raises(ValueError, match="global_step"):
        validate_resumable_policy_checkpoint(checkpoint)


def test_auto_resume_uses_latest_complete_policy_checkpoint(tmp_path: Path) -> None:
    complete = _write_policy_checkpoint(
        tmp_path / "checkpoint-10",
        manifest_step=10,
    )
    incomplete = tmp_path / "checkpoint-20"
    incomplete.mkdir()
    _write_json(incomplete / "trainer_state.json", {"global_step": 20})

    resolved = resolve_policy_resume_checkpoint(True, output_dir=tmp_path)

    assert resolved == str(complete)


def test_auto_resume_fails_when_only_half_written_checkpoints_exist(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-20"
    checkpoint.mkdir()
    _write_json(checkpoint / "trainer_state.json", {"global_step": 20})

    with pytest.raises(ValueError, match="No complete policy checkpoint"):
        resolve_policy_resume_checkpoint("True", output_dir=tmp_path)


def test_sync_candidate_cli_admits_partial_dcp_but_not_resume(tmp_path: Path) -> None:
    checkpoint = _write_policy_checkpoint(
        tmp_path / "checkpoint-24",
        manifest_step=24,
    )
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "optimizer.pt").unlink()
    (checkpoint / "rng_state.pth").rename(checkpoint / "rng_state_0.pth")
    _write_json(
        checkpoint / CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
        {
            "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
            "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
            "global_step": 24,
            "world_size": 2,
        },
    )
    _write_partial_dcp_state(checkpoint / "pytorch_model_fsdp_0")
    _write_partial_dcp_state(checkpoint / "optimizer_0")

    assert (
        validate_coordinated_sync_candidate(
            checkpoint,
            expected_global_step=24,
            expected_world_size=2,
        )["global_step"]
        == 24
    )
    assert lifecycle_module._main(
        ["sync-candidate", str(checkpoint), "24", "2"]
    ) == 0
    assert lifecycle_module._main(
        ["consistency-marker", str(checkpoint), "24", "2"]
    ) == 0
    assert validate_coordinated_checkpoint_marker(
        checkpoint,
        expected_global_step=24,
        expected_world_size=2,
    )["global_step"] == 24
    assert lifecycle_module._main(["sync-candidate", str(checkpoint), "23"]) == 1
    with pytest.raises(ValueError, match="do not exactly match"):
        validate_resumable_policy_checkpoint(checkpoint)

    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        _write_torch_zip(checkpoint / directory_name / "__1_0.distcp")
    _write_torch_zip(checkpoint / "rng_state_1.pth", {"cpu": b"state"})
    validate_resumable_policy_checkpoint(checkpoint)


def test_node_local_save_cli_accepts_remote_rank_subset_without_dcp_metadata(
    tmp_path: Path,
) -> None:
    checkpoint = _write_policy_checkpoint(
        tmp_path / "checkpoint-25",
        manifest_step=25,
    )
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "optimizer.pt").unlink()
    (checkpoint / "rng_state.pth").unlink()
    _write_json(
        checkpoint / CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
        {
            "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
            "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
            "global_step": 25,
            "world_size": 16,
        },
    )
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = checkpoint / directory_name
        dcp_dir.mkdir()
        _write_torch_zip(dcp_dir / "__8_0.distcp")
    _write_torch_zip(checkpoint / "rng_state_8.pth", {"cpu": b"state"})

    assert validate_coordinated_node_local_save(
        checkpoint,
        expected_global_step=25,
        expected_world_size=16,
    )["global_step"] == 25
    assert lifecycle_module._main(
        ["node-local-save", str(checkpoint), "25", "16"]
    ) == 0
    assert lifecycle_module._main(
        ["sync-candidate", str(checkpoint), "25", "16"]
    ) == 1

    (checkpoint / "rng_state_8.pth").rename(checkpoint / "rng_state_16.pth")
    assert lifecycle_module._main(
        ["node-local-save", str(checkpoint), "25", "16"]
    ) == 1


def test_distributed_resume_accepts_node_local_deepspeed_checkpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint = _write_policy_checkpoint(
        tmp_path / "checkpoint-26",
        manifest_step=26,
    )
    _write_node_local_deepspeed_checkpoint(
        checkpoint,
        step=26,
        dp_world_size=16,
        optimizer_dp_ranks=tuple(range(8, 16)),
    )

    for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK", "NUM_NODES", "NUM_GPUS_PER_NODE", "NUM_GPUS"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="world size mismatch"):
        resolve_policy_resume_checkpoint(checkpoint, output_dir=tmp_path)

    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(ValueError, match="optimizer shard ranks fall outside declared topology"):
        resolve_policy_resume_checkpoint(checkpoint, output_dir=tmp_path)

    monkeypatch.setenv("RANK", "8")
    assert resolve_policy_resume_checkpoint(checkpoint, output_dir=tmp_path) == str(checkpoint)
    assert (checkpoint / "latest").read_text(encoding="utf-8").strip() == "global_step26"


def test_training_completion_record_is_published_after_strict_finalization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = _write_policy_checkpoint(
        tmp_path / "policy-output",
        manifest_step=12,
    )

    fsynced_directories: list[Path] = []
    events: list[str] = []
    finalize_policy = lifecycle_module.finalize_policy_checkpoint
    fsync_directory = publication_module.fsync_checkpoint_directory

    def record_finalization(*args, **kwargs):
        assert not (output / TRAINING_COMPLETE_FILENAME).exists()
        result = finalize_policy(*args, **kwargs)
        events.append("finalized")
        return result

    def record_directory_fsync(path: Path) -> None:
        assert events == ["finalized"]
        assert (path / TRAINING_COMPLETE_FILENAME).is_file()
        fsync_directory(path)
        events.append("published")
        fsynced_directories.append(path)

    monkeypatch.setattr(lifecycle_module, "finalize_policy_checkpoint", record_finalization)
    monkeypatch.setattr(publication_module, "fsync_checkpoint_directory", record_directory_fsync)
    payload = finalize_training_output(output, global_step=12)

    assert payload["global_step"] == 12
    assert events == ["finalized", "published"]
    assert fsynced_directories == [output]
    assert validate_training_complete(output) == payload


def test_training_completion_record_is_not_published_on_step_mismatch(
    tmp_path: Path,
) -> None:
    output = _write_policy_checkpoint(
        tmp_path / "policy-output",
        manifest_step=12,
        trainer_step=11,
    )

    with pytest.raises(ValueError, match="global_step"):
        finalize_training_output(output, global_step=12)
    assert not (output / TRAINING_COMPLETE_FILENAME).exists()


def test_training_completion_record_step_is_cross_checked(tmp_path: Path) -> None:
    output = _write_policy_checkpoint(
        tmp_path / "policy-output",
        manifest_step=12,
    )
    finalize_training_output(output, global_step=12)
    marker = output / TRAINING_COMPLETE_FILENAME
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["global_step"] = 13
    _write_json(marker, payload)

    with pytest.raises(ValueError, match="global_step"):
        validate_training_complete(output)


def test_training_completion_record_rejects_boolean_version(tmp_path: Path) -> None:
    output = _write_policy_checkpoint(
        tmp_path / "policy-output",
        manifest_step=12,
    )
    finalize_training_output(output, global_step=12)
    marker = output / TRAINING_COMPLETE_FILENAME
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["version"] = True
    _write_json(marker, payload)

    with pytest.raises(ValueError, match="completion version"):
        validate_training_complete(output)
