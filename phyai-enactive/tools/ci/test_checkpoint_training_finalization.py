from __future__ import annotations

import json
from pathlib import Path
import pickle
import shutil
import struct
from types import SimpleNamespace

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from torch.distributed.checkpoint.metadata import Metadata, StorageMeta  # noqa: E402

from enactive.core.checkpoint.schema import (  # noqa: E402
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
    CHECKPOINT_CONSISTENCY_MARKER_VERSION,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
    TRAINING_ARGUMENTS_FILENAME,
    TRAINER_STATE_FILENAME,
    validate_checkpoint_consistency_marker,
)
from enactive.core.checkpoint.sidecars import (  # noqa: E402
    backfill_canonical_history_target_path_length_m,
    save_vla_checkpoint_metadata,
)
from enactive.core.checkpoint import sidecars as metadata_module  # noqa: E402
from enactive.core.checkpoint import publication as publication_module  # noqa: E402
from enactive.core.checkpoint.training_callbacks import (  # noqa: E402
    CheckpointArtifactFinalizerCallback,
    DDPCheckpointConsistencyCallback,
    VLACheckpointMetadataCallback,
    append_checkpoint_artifact_finalizer,
    ensure_checkpoint_config,
    make_dcp_metadata_portable,
)
from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata  # noqa: E402
from enactive.data.common.metadata import build_vla_metadata  # noqa: E402
from enactive.data.trajectory.sharded.builder import (  # noqa: E402
    _resolve_action_horizon_stats_reduction,
)
from enactive.data.trajectory.sharded.factory import (  # noqa: E402
    DatasetConfig,
    _resolve_dataset_type_config,
)
from enactive.data.trajectory.sharded.data_types.vln_ce import (  # noqa: E402
    make_vln_ce_dataset_type_config,
)
from enactive.runtime.inference.navigation.checkpoint_runtime import (  # noqa: E402
    resolve_canonical_history_target_path_length_m,
    resolve_reduce_action_horizon_stats,
)
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402
from enactive.modeling.models.common.enactive_base_save import (  # noqa: E402
    checkpoint_config_payload_for_save,
)
from enactive.modeling.models.common.flow_matching_config import (  # noqa: E402
    flow_matching_padding_mode_from_model_config,
)
from enactive.training.sft.vla_trainer import VLACoTrainer  # noqa: E402
from tools.ci.fixtures.checkpoint_config import action_flow_checkpoint_config  # noqa: E402


def _manifest() -> dict:
    return {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "runtime": {
            "artifact_stage": "training", "action_horizon": 16,
            "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32", "parameter_precision": "fp32", "optimizer_precision": "fp32",
        },
    }


def _pi_flow_config(mode: str | None) -> dict:
    generator_cfg = {}
    if mode is not None:
        generator_cfg["flow_matching_padding_mode"] = mode
    return {
        "model_type": "layerwise", "generator_core": "action_flow",
        "dit_config": {"generator_cfg": generator_cfg},
    }


class _ShapeInvariantFlowModel:
    def __init__(self, config: dict) -> None:
        self.config = config

    def shape_invariant_checkpoint_contract(self, config=None) -> dict:
        source = self.config if config is None else config
        return {
            "flow_matching_padding_mode": flow_matching_padding_mode_from_model_config(
                source
            )
        }


@pytest.mark.parametrize("mode", [None, "padded_denoise", "valid_only"])
def test_resume_accepts_matching_flow_matching_padding_mode(tmp_path, mode) -> None:
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(_pi_flow_config(mode)),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        model=_ShapeInvariantFlowModel(_pi_flow_config(mode)),
    )

    VLACoTrainer._validate_checkpoint_shape_invariant_contract(trainer, checkpoint)


def test_resume_rejects_shape_compatible_flow_matching_objective_change(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(_pi_flow_config("valid_only")),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        model=_ShapeInvariantFlowModel(_pi_flow_config(None)),
    )

    with pytest.raises(ValueError, match="shape-invariant model contract mismatch"):
        VLACoTrainer._validate_checkpoint_shape_invariant_contract(trainer, checkpoint)


@pytest.mark.parametrize("legacy_execution", [None, "split"])
def test_resume_preserves_legacy_split_attention(tmp_path, legacy_execution) -> None:
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    model = tiny_joint_model(mixed=False, layers=1)
    trainer = SimpleNamespace(model=model)
    saved = model.config.to_dict()
    saved.pop("training_attention_execution")
    if legacy_execution is not None:
        saved["dit_config"]["generator_cfg"]["training_attention_execution"] = legacy_execution
    (tmp_path / "config.json").write_text(json.dumps(saved), encoding="utf-8")

    VLACoTrainer._validate_checkpoint_shape_invariant_contract(trainer, tmp_path)
    model.config.apply_training_attention_override("joint")
    model._configure_pi_model_numerics()
    with pytest.raises(ValueError, match="shape-invariant model contract mismatch.*training_attention_execution"):
        VLACoTrainer._validate_checkpoint_shape_invariant_contract(trainer, tmp_path)


def _high_policy_dataset_type_config(*, action_horizon: int):
    return _resolve_dataset_type_config(
        DatasetConfig(
            path="unused",
            adapter="habitat_discrete_pose",
            dataset_type="HABITAT_POSE_ONLY",
        ),
        {
            "action_horizon": action_horizon,
            "understander_memory_size": 10,
        },
    )


def _write_safetensors_header(path, payload) -> None:
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    data_size = max(
        (value["data_offsets"][1] for key, value in payload.items() if key != "__metadata__"),
        default=0,
    )
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * data_size)


def _write_deepspeed_training_state(
    checkpoint_dir: Path,
    *,
    step: int,
    dp_world_size: int,
    optimizer_dp_ranks: tuple[int, ...],
    write_latest: bool = True,
) -> None:
    tag = checkpoint_dir / f"global_step{step}"
    tag.mkdir()
    if write_latest:
        (checkpoint_dir / "latest").write_text(
            f"global_step{step}\n",
            encoding="utf-8",
        )
    torch.save(
        {
            "global_steps": step,
            "dp_world_size": dp_world_size,
            "mp_world_size": 1,
            "lr_scheduler": {"last_epoch": step},
        },
        tag / "mp_rank_00_model_states.pt",
    )
    for rank in optimizer_dp_ranks:
        torch.save(
            {"optimizer_state_dict": {}, "ds_config": {}, "ds_version": "0.18.3"},
            tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
        )
    for rank in optimizer_dp_ranks:
        torch.save(
            {"cpu": torch.random.get_rng_state()},
            checkpoint_dir / f"rng_state_{rank}.pth",
        )


def test_checkpoint_runtime_uses_the_data_build_normalization_contract() -> None:
    vla_build = SimpleNamespace(
        train_dataset=object(),
        norm_stats=None,
        reduce_action_horizon_stats=True,
        canonical_history_target_path_length_m=1.5,
    )
    payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build, trajectory_representation="step_delta",
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        canonical_sampling_rule={"version": "arc_length_v1"},
        data_args=SimpleNamespace(traj_align_length_m=9.0),
    )

    assert payload["manifest"]["runtime"]["reduce_action_horizon_stats"] is True
    assert (
        payload["manifest"]["runtime"][
            "canonical_history_target_path_length_m"
        ]
        == 1.5
    )


def test_step_delta_run_trajectory_stats_do_not_replace_inference_abs_pose_stats() -> None:
    action_stats = {
        "min": [-2.0] * 4,
        "max": [2.0] * 4,
        "q01": [-1.0] * 4,
        "q99": [1.0] * 4,
    }
    trajectory_stats = {
        key: [[value] * 4 for _ in range(2)]
        for key, value in {
            "min": -200.0,
            "max": 200.0,
            "q01": -100.0,
            "q99": 100.0,
        }.items()
    }
    vla_build = SimpleNamespace(
        train_dataset=object(),
        norm_stats={"action": action_stats, "traj": trajectory_stats},
        reduce_action_horizon_stats=True,
        canonical_history_target_path_length_m=1.5,
    )

    payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build, trajectory_representation="step_delta",
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        canonical_sampling_rule={"version": "arc_length_v1"},
        data_args=SimpleNamespace(action_horizon=2, valid_action_dim=4),
        trajectory_representation="step_delta",
    )
    checkpoint_actions = payload["metadata"]["drone"]["statistics"]["action"]

    assert checkpoint_actions["delta_pose"]["q01"] == action_stats["q01"]
    assert checkpoint_actions["abs_pose"]["q01"] == action_stats["q01"]
    assert checkpoint_actions["abs_pose"]["q01"] != trajectory_stats["q01"]


def test_backfill_repairs_only_a_missing_navigation_training_contract(
    tmp_path,
) -> None:
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(action_flow_checkpoint_config()),
        encoding="utf-8",
    )
    (checkpoint / "vla_metadata.json").write_text("{}", encoding="utf-8")
    manifest = _manifest()
    manifest["runtime"]["online_policy_contract"] = "navigation"
    (checkpoint / "checkpoint_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    repaired = backfill_canonical_history_target_path_length_m(
        checkpoint,
        target_path_length_m=1.5,
        sampling_rule="arc_length_v1",
    )

    assert repaired["runtime"]["canonical_history_target_path_length_m"] == 1.5
    assert json.loads(
        (checkpoint / "checkpoint_manifest.json").read_text(encoding="utf-8")
    ) == repaired
    assert (
        backfill_canonical_history_target_path_length_m(
            checkpoint,
            target_path_length_m=1.5,
            sampling_rule="arc_length_v1",
        )["runtime"]["canonical_history_target_path_length_m"]
        == 1.5
    )
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        backfill_canonical_history_target_path_length_m(
            checkpoint,
            target_path_length_m=2.0,
            sampling_rule="arc_length_v1",
        )


def test_action_horizon_stats_reduction_is_derived_from_registered_transforms() -> None:
    high_policy = _high_policy_dataset_type_config(action_horizon=16)
    ordinary_vln = make_vln_ce_dataset_type_config(action_horizon=16)

    assert _resolve_action_horizon_stats_reduction(
        SimpleNamespace(datasets=[SimpleNamespace(transforms=high_policy.train_transforms)])
    ) is True
    assert _resolve_action_horizon_stats_reduction(
        SimpleNamespace(datasets=[SimpleNamespace(transforms=ordinary_vln.train_transforms)])
    ) is False
    with pytest.raises(ValueError, match="must use the same action horizon-stat reduction"):
        _resolve_action_horizon_stats_reduction(
            SimpleNamespace(
                datasets=[
                    SimpleNamespace(transforms=high_policy.train_transforms),
                    SimpleNamespace(transforms=ordinary_vln.train_transforms),
                ]
            )
        )


def test_high_policy_action_reduction_round_trips_checkpoint_runtime(tmp_path) -> None:
    high_policy = _high_policy_dataset_type_config(action_horizon=16)
    reduction = _resolve_action_horizon_stats_reduction(
        SimpleNamespace(datasets=[SimpleNamespace(transforms=high_policy.train_transforms)])
    )
    q01 = -np.arange(64, dtype=np.float32).reshape(16, 4) * 0.01
    q99 = np.arange(64, dtype=np.float32).reshape(16, 4) * 0.01 + 1.0
    state_stats = {
        "min": [-1.0] * 4,
        "max": [1.0] * 4,
        "q01": [-1.0] * 4,
        "q99": [1.0] * 4,
    }
    action_stats = {
        "min": q01.tolist(),
        "max": q99.tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
    }
    reduced_action_stats = {
        "min": q01.min(axis=0).tolist(),
        "max": q99.max(axis=0).tolist(),
        "q01": q01.min(axis=0).tolist(),
        "q99": q99.max(axis=0).tolist(),
    }
    vla_build = SimpleNamespace(
        train_dataset=object(),
        norm_stats={"action": reduced_action_stats, "state": state_stats},
        reduce_action_horizon_stats=reduction,
        canonical_history_target_path_length_m=1.5,
    )
    payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build, trajectory_representation="step_delta",
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        canonical_sampling_rule={"version": "arc_length_v1"},
        data_args=SimpleNamespace(action_horizon=16, valid_action_dim=4),
        model_family="layerwise",
    )

    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(action_flow_checkpoint_config()),
        encoding="utf-8",
    )
    _write_safetensors_header(
        checkpoint / "model.safetensors",
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )
    # A published periodic checkpoint has the same committed step in its
    # manifest and Trainer state, just as the training callbacks write it.
    (checkpoint / TRAINER_STATE_FILENAME).write_text(
        json.dumps({"global_step": 1}), encoding="utf-8",
    )
    save_vla_checkpoint_metadata(
        checkpoint,
        metadata_payload=payload["metadata"],
        manifest_payload={**payload["manifest"], "global_step": 1},
        normalization_payload={
            "DRONE": {"action": action_stats, "state": state_stats}
        },
    )

    runtime_reduction = resolve_reduce_action_horizon_stats(checkpoint)
    runtime_history_target = resolve_canonical_history_target_path_length_m(
        checkpoint
    )
    normalizer = MetadataNormalizer(
        checkpoint / "vla_metadata.json",
        reduce_action_horizon_stats=runtime_reduction,
    )

    assert runtime_reduction is True
    assert runtime_history_target == 1.5
    assert tuple(normalizer.action_q01.shape) == (4,)
    assert tuple(normalizer.action_q99.shape) == (4,)
    torch.testing.assert_close(
        normalizer.action_q01,
        torch.as_tensor(q01.min(axis=0), dtype=torch.float64),
    )
    torch.testing.assert_close(
        normalizer.action_q99,
        torch.as_tensor(q99.max(axis=0), dtype=torch.float64),
    )


def test_policy_text_tokenizer_only_resolves_checkpoint_local_asset(tmp_path) -> None:
    from enactive.core.checkpoint.policy_tokenizer import checkpoint_policy_text_tokenizer

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    assert checkpoint_policy_text_tokenizer(checkpoint) is None

    archived = checkpoint / POLICY_TOKENIZER_FILENAME
    archived.write_bytes(b"archived")
    assert checkpoint_policy_text_tokenizer(checkpoint) == archived


def test_metadata_writer_never_fabricates_or_leaves_stale_normalization(tmp_path):
    output = tmp_path / "checkpoint-4"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    (output / NORMALIZATION_FILENAME).write_text(
        json.dumps({"stale": True}),
        encoding="utf-8",
    )
    (output / TRAINING_ARGUMENTS_FILENAME).write_bytes(
        "".join(("/srv/", "en", "active", "/run")).encode("ascii")
    )

    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload={**_manifest(), "normalization_file": NORMALIZATION_FILENAME},
        normalization_payload=None,
    )

    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert "normalization_file" not in manifest
    assert not (output / NORMALIZATION_FILENAME).exists()
    assert not (output / TRAINING_ARGUMENTS_FILENAME).exists()


def test_metadata_writer_refuses_to_publish_manifest_before_config(tmp_path):
    output = tmp_path / "checkpoint-4"
    output.mkdir()

    with pytest.raises(FileNotFoundError, match="before the checkpoint config"):
        save_vla_checkpoint_metadata(
            output,
            metadata_payload={"drone": {"statistics": {}}},
            manifest_payload={**_manifest(), "global_step": 4},
                normalization_payload=None,
        )

    assert not (output / "checkpoint_manifest.json").exists()


def test_metadata_callback_publishes_fsdp_config_on_each_node_local_writer(tmp_path):
    class _Config:
        def to_dict(self):
            return action_flow_checkpoint_config()

    callback = VLACheckpointMetadataCallback(
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload=_manifest(),
        normalization_payload=None,
    )
    args = SimpleNamespace(output_dir=str(tmp_path), should_save=True)
    state = SimpleNamespace(global_step=12, is_world_process_zero=False)
    control = object()

    assert callback.on_save(
        args,
        state,
        control,
        model=SimpleNamespace(config=_Config()),
    ) is control
    checkpoint = tmp_path / "checkpoint-12"
    assert json.loads((checkpoint / "config.json").read_text(encoding="utf-8")) == action_flow_checkpoint_config()
    assert json.loads(
        (checkpoint / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )["global_step"] == 12


def test_ddp_consistency_marker_is_atomic_versioned_and_rank_identical(tmp_path):
    callback = DDPCheckpointConsistencyCallback()
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=9)

    callback._write_marker(args, state)

    checkpoint = tmp_path / "checkpoint-9"
    marker = checkpoint / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload == {
        "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
        "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
        "global_step": 9,
        "world_size": 1,
    }
    assert validate_checkpoint_consistency_marker(
        checkpoint,
        expected_global_step=9,
        expected_world_size=1,
    ) == payload
    assert not list(checkpoint.glob(f"{marker.name}.*.tmp"))


def test_metadata_writer_publishes_manifest_after_every_other_artifact(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "checkpoint-6"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    writes: list[str] = []
    original_write_json = metadata_module._write_json

    def recording_write(path, payload, **kwargs):
        writes.append(path.name)
        original_write_json(path, payload, **kwargs)

    monkeypatch.setattr(metadata_module, "_write_json", recording_write)
    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload=_manifest(),
        normalization_payload={"action": {"q01": [0.0], "q99": [1.0]}},
    )

    assert writes[-1] == "checkpoint_manifest.json"


def test_metadata_writer_batches_parent_directory_fsync(tmp_path, monkeypatch):
    output = tmp_path / "checkpoint-6"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    directory_syncs: list[object] = []

    for module in (metadata_module, publication_module):
        monkeypatch.setattr(module, "fsync_checkpoint_directory", lambda path: directory_syncs.append(path))
    kwargs = {
        "output_dir": output,
        "metadata_payload": {"drone": {"statistics": {}}},
        "manifest_payload": _manifest(),
        "normalization_payload": {"action": {"q01": [0.0], "q99": [1.0]}},
    }

    save_vla_checkpoint_metadata(**kwargs)
    assert directory_syncs == [output]

    directory_syncs.clear()
    save_vla_checkpoint_metadata(**kwargs)
    assert directory_syncs == [output, output]


def test_metadata_overwrite_revokes_stale_manifest_before_sidecar_writes(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "checkpoint-8"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    manifest_path = output / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps({**_manifest(), "global_step": 7}), encoding="utf-8")

    def fail_first_write(path, payload, **kwargs):
        raise RuntimeError(f"simulated crash writing {path.name}")

    monkeypatch.setattr(metadata_module, "_write_json", fail_first_write)
    with pytest.raises(RuntimeError, match="simulated crash"):
        save_vla_checkpoint_metadata(
            output,
            metadata_payload={"drone": {"statistics": {}}},
            manifest_payload={**_manifest(), "global_step": 8},
                normalization_payload=None,
        )

    assert not manifest_path.exists()


def test_metadata_writer_declares_and_preserves_real_normalization_exactly(tmp_path):
    output = tmp_path / "checkpoint-5"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    normalization = {
        "action": {
            "q01": [[-0.5, -0.25, -0.1, -10.0]],
            "q99": [[0.5, 0.25, 0.1, 10.0]],
        }
    }

    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload=_manifest(),
        normalization_payload=normalization,
    )

    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    persisted = json.loads((output / NORMALIZATION_FILENAME).read_text(encoding="utf-8"))
    assert manifest["normalization_file"] == NORMALIZATION_FILENAME
    assert persisted == normalization


def test_metadata_writer_leaves_manifest_unpublished_for_empty_tokenizer(tmp_path):
    from safetensors.torch import save_file
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

    output = tmp_path / "checkpoint-5"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    save_file({"weight": torch.zeros(1)}, output / "model.safetensors")
    tokenizer = tmp_path / "source.model"
    tokenizer.touch()

    with pytest.raises(ValueError, match="empty policy tokenizer"):
        save_vla_checkpoint_metadata(
            output,
            metadata_payload={},
            manifest_payload=_manifest(),
            policy_tokenizer_path=tokenizer,
        )

    assert not (output / "checkpoint_manifest.json").exists()
    with pytest.raises(ValueError, match="empty policy tokenizer"):
        validate_loadable_policy_checkpoint(output)


def test_metadata_writer_archives_policy_tokenizer_and_controls_manifest_declaration(tmp_path):
    output = tmp_path / "checkpoint-5"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    tokenizer = tmp_path / "source.model"
    tokenizer.write_bytes(b"checkpoint-local-tokenizer")

    save_vla_checkpoint_metadata(
        output,
        metadata_payload={},
        manifest_payload=_manifest(),
        policy_tokenizer_path=tokenizer,
    )

    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest["runtime"]["policy_tokenizer_file"] == POLICY_TOKENIZER_FILENAME
    assert (output / POLICY_TOKENIZER_FILENAME).read_bytes() == tokenizer.read_bytes()

    save_vla_checkpoint_metadata(
        output,
        metadata_payload={},
        manifest_payload=manifest,
        policy_tokenizer_path=None,
    )
    rewritten = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert "policy_tokenizer_file" not in rewritten["runtime"]
    assert not (output / POLICY_TOKENIZER_FILENAME).exists()


def test_periodic_metadata_callback_writes_checkpoint_local_model_config(tmp_path):
    class Config:
        def save_pretrained(self, path) -> None:
            destination = path / "config.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")

    callback = VLACheckpointMetadataCallback(
        metadata_payload={},
        manifest_payload=_manifest(),
    )
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=12, is_world_process_zero=True)
    control = object()

    assert callback.on_save(args, state, control, model=SimpleNamespace(config=Config())) is control
    assert (tmp_path / "checkpoint-12" / "config.json").is_file()


def test_distributed_config_fallback_publishes_actual_tokenizer_vocab(tmp_path):
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    class Config:
        def to_dict(self) -> dict:
            return {
                "model_type": "layerwise", "generator_core": "action_flow",
                "vlm_config": {
                    "vl_config": {"text_config": {"vocab_size": 0}}
                },
            }

    model = SimpleNamespace(
        config=Config(),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )

    ensure_checkpoint_config(tmp_path, model)

    payload = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 23


def test_checkpoint_config_prefers_embedding_shape_over_tokenizer_length():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    understander = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(
            weight=SimpleNamespace(shape=(31, 4))
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander=understander,
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )
    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 0}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 31


def test_checkpoint_config_rejects_fsdp_flat_parameter_as_vocab_size():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    understander = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(
            weight=SimpleNamespace(shape=(321025104,))
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander=understander,
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )

    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 321025104}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 23


def test_checkpoint_config_uses_embedding_metadata_for_fsdp_flat_parameter():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    understander = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(
            weight=SimpleNamespace(shape=(321025104,)),
            num_embeddings=31,
            embedding_dim=4,
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander=understander,
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )

    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 23}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 31


def test_checkpoint_config_prefers_live_embedding_tensor_over_stale_metadata():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    understander = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(
            weight=SimpleNamespace(shape=(31, 4)),
            num_embeddings=29,
            embedding_dim=4,
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander=understander,
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )
    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 23}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 31


def test_checkpoint_config_prefers_saved_state_dict_embedding_shape():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )
    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 23}}
            },
        },
        state_dict={
            "understander.model.language_model.embed_tokens.weight": torch.empty(31, 4)
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 31


def test_checkpoint_config_adapter_only_state_dict_keeps_tokenizer_fallback():
    class Tokenizer:
        def __len__(self) -> int:
            return 23

    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )
    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 0}}
            },
        },
        state_dict={"understander.adapter.weight": torch.empty(2, 4)},
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 23


def test_periodic_fsdp_config_uses_dcp_embedding_shape(tmp_path):
    dcp = pytest.importorskip("torch.distributed.checkpoint")
    dcp.save(
        {
            "model": {
                "understander": {
                    "model": {
                        "language_model": {
                            "embed_tokens": {"weight": torch.empty(31, 4)}
                        }
                    }
                }
            }
        },
        checkpoint_id=tmp_path / "pytorch_model_fsdp_0",
        no_dist=True,
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise", "generator_core": "action_flow",
                "vlm_config": {
                    "vl_config": {"text_config": {"vocab_size": 23}}
                },
            }
        ),
        encoding="utf-8",
    )

    class Tokenizer:
        def __len__(self) -> int:
            return 23

    class Config:
        def to_dict(self) -> dict:
            return {
                "model_type": "layerwise", "generator_core": "action_flow",
                "vlm_config": {
                    "vl_config": {"text_config": {"vocab_size": 23}}
                },
            }

    model = SimpleNamespace(
        config=Config(),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )
    ensure_checkpoint_config(tmp_path, model)

    payload = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 31


def test_existing_non_fsdp_checkpoint_config_is_not_rewritten(tmp_path):
    config_path = tmp_path / "config.json"
    original = '{"model_type":"pi","custom_format":true}\n'
    config_path.write_text(original, encoding="utf-8")

    ensure_checkpoint_config(tmp_path, SimpleNamespace(config=SimpleNamespace()))

    assert config_path.read_text(encoding="utf-8") == original


def test_periodic_fsdp_config_reports_corrupt_dcp_metadata(tmp_path):
    metadata_path = tmp_path / "pytorch_model_fsdp_0" / ".metadata"
    metadata_path.parent.mkdir()
    metadata_path.write_bytes(b"not-pickle")

    with pytest.raises(ValueError, match="Cannot read FSDP checkpoint metadata"):
        ensure_checkpoint_config(tmp_path, SimpleNamespace(config=SimpleNamespace()))


def test_checkpoint_config_ignores_paligemma_image_token_when_embedding_shape_unavailable():
    class Tokenizer:
        vocab_size = 23

        def __len__(self) -> int:
            return 24

        def get_added_vocab(self) -> dict[str, int]:
            return {"<image>": 23}

    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )

    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 24}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 23


def test_checkpoint_config_counts_non_image_added_tokens_when_embedding_shape_unavailable():
    class Tokenizer:
        vocab_size = 23

        def __len__(self) -> int:
            return 25

        def get_added_vocab(self) -> dict[str, int]:
            return {"<image>": 23, "<action_0>": 24}

    model = SimpleNamespace(
        config=SimpleNamespace(understander_backend=None),
        understander_processor=SimpleNamespace(tokenizer=Tokenizer()),
    )

    payload = checkpoint_config_payload_for_save(
        model,
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "vlm_config": {
                "vl_config": {"text_config": {"vocab_size": 25}}
            },
        },
    )

    assert payload["vlm_config"]["vl_config"]["text_config"]["vocab_size"] == 25


class _FakeTrainer:
    def __init__(self) -> None:
        self.callback_handler = SimpleNamespace(callbacks=[object(), object()])

    def add_callback(self, callback) -> None:
        self.callback_handler.callbacks.append(callback)


def test_periodic_checkpoint_finalizer_is_explicitly_last_and_unique():
    trainer = _FakeTrainer()
    finalizer = append_checkpoint_artifact_finalizer(trainer)

    assert isinstance(finalizer, CheckpointArtifactFinalizerCallback)
    assert trainer.callback_handler.callbacks[-1] is finalizer
    with pytest.raises(RuntimeError, match="already registered"):
        append_checkpoint_artifact_finalizer(trainer)


def test_dcp_metadata_portability_rewrite_removes_writer_path_and_preserves_load(tmp_path):
    dcp = pytest.importorskip("torch.distributed.checkpoint")
    branded_fragment = "".join(("x", "nav"))
    source = tmp_path / branded_fragment / "checkpoint-7"
    model_dir = source / "pytorch_model_fsdp_0"
    optimizer_dir = source / "optimizer_0"
    expected_model = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected_optimizer = torch.tensor([0.25, 0.5], dtype=torch.float32)
    dcp.save(
        {"model": {"weight": expected_model}},
        checkpoint_id=model_dir,
        no_dist=True,
    )
    dcp.save(
        {"optimizer": {"exp_avg": expected_optimizer}},
        checkpoint_id=optimizer_dir,
        no_dist=True,
    )

    for directory in (model_dir, optimizer_dir):
        assert branded_fragment.encode("ascii") in (directory / ".metadata").read_bytes().lower()

    assert make_dcp_metadata_portable(source) == (
        "pytorch_model_fsdp_0/.metadata",
        "optimizer_0/.metadata",
    )
    assert make_dcp_metadata_portable(source) == ()
    for directory in (model_dir, optimizer_dir):
        payload = (directory / ".metadata").read_bytes().lower()
        assert branded_fragment.encode("ascii") not in payload
        with (directory / ".metadata").open("rb") as stream:
            assert pickle.load(stream).storage_meta.checkpoint_id is None

    relocated = tmp_path / "relocated" / "checkpoint-7"
    relocated.parent.mkdir()
    shutil.move(source, relocated)
    loaded_model = torch.zeros_like(expected_model)
    loaded_optimizer = torch.zeros_like(expected_optimizer)
    dcp.load(
        {"model": {"weight": loaded_model}},
        checkpoint_id=relocated / "pytorch_model_fsdp_0",
        no_dist=True,
    )
    dcp.load(
        {"optimizer": {"exp_avg": loaded_optimizer}},
        checkpoint_id=relocated / "optimizer_0",
        no_dist=True,
    )
    torch.testing.assert_close(loaded_model, expected_model, rtol=0, atol=0)
    torch.testing.assert_close(loaded_optimizer, expected_optimizer, rtol=0, atol=0)


def test_periodic_checkpoint_finalizer_checks_files_written_by_prior_callbacks(tmp_path):
    output = tmp_path / "checkpoint-7"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    (output / "action_tokenizer_config.json").write_text(
        json.dumps({"type": "nvidia", "prompt_recipe": "policy_prompt.py"}),
        encoding="utf-8",
    )
    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload={**_manifest(), "global_step": 7},
        normalization_payload=None,
    )
    (output / TRAINER_STATE_FILENAME).write_text(
        json.dumps({"global_step": 7}),
        encoding="utf-8",
    )
    _write_safetensors_header(
        output / "model.safetensors",
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )
    torch.save({"state": {}, "param_groups": []}, output / "optimizer.pt")
    torch.save({"last_epoch": 7}, output / "scheduler.pt")
    torch.save({"cpu": torch.random.get_rng_state()}, output / "rng_state.pth")
    (output / TRAINING_ARGUMENTS_FILENAME).write_bytes(
        "".join(("/srv/", "en", "active", "/run")).encode("ascii")
    )

    callback = CheckpointArtifactFinalizerCallback()
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=7, is_world_process_zero=True)
    control = object()
    with pytest.raises(ValueError, match="must be removed by the checkpoint writer"):
        callback.on_save(args, state, control)
    assert (output / TRAINING_ARGUMENTS_FILENAME).exists()

    (output / TRAINING_ARGUMENTS_FILENAME).unlink()
    assert callback.on_save(args, state, control) is control

    (output / "late_writer.json").write_text(
        json.dumps({"producer": "".join(("x", "nav"))}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        callback.on_save(args, state, control)


def test_periodic_checkpoint_finalizer_admits_only_marked_partial_fsdp_save(tmp_path):
    output = tmp_path / "checkpoint-11"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload={**_manifest(), "global_step": 11},
        normalization_payload=None,
    )
    (output / TRAINER_STATE_FILENAME).write_text(
        json.dumps({"global_step": 11}),
        encoding="utf-8",
    )
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        (dcp_dir / ".metadata").write_bytes(
            pickle.dumps(
                Metadata(
                    state_dict_metadata={},
                    storage_data=[
                        {"relative_path": "__0_0.distcp"},
                        {"relative_path": "__1_0.distcp"},
                    ],
                    storage_meta=StorageMeta(checkpoint_id=dcp_dir),
                ),
                protocol=4,
            )
        )
        torch.save({"local_shard": torch.zeros(1)}, dcp_dir / "__0_0.distcp")
    torch.save({"last_epoch": 11}, output / "scheduler.pt")
    torch.save({"cpu": torch.random.get_rng_state()}, output / "rng_state.pth")

    args = SimpleNamespace(output_dir=str(tmp_path), should_save=True)
    state = SimpleNamespace(global_step=11, is_world_process_zero=False)
    control = object()
    DDPCheckpointConsistencyCallback()._write_marker(args, state)

    callback = CheckpointArtifactFinalizerCallback()
    assert callback.on_save(args, state, control) is control

    (output / CHECKPOINT_CONSISTENCY_MARKER_FILENAME).unlink()
    with pytest.raises(ValueError, match="do not exactly match"):
        callback.on_save(args, state, control)


def test_periodic_checkpoint_finalizer_admits_remote_node_without_dcp_metadata(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "checkpoint-12"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload={**_manifest(), "global_step": 12},
        normalization_payload=None,
    )
    (output / TRAINER_STATE_FILENAME).write_text(
        json.dumps({"global_step": 12}),
        encoding="utf-8",
    )
    (output / CHECKPOINT_CONSISTENCY_MARKER_FILENAME).write_text(
        json.dumps(
            {
                "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
                "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
                "global_step": 12,
                "world_size": 16,
            }
        ),
        encoding="utf-8",
    )
    for directory_name in ("pytorch_model_fsdp_0", "optimizer_0"):
        dcp_dir = output / directory_name
        dcp_dir.mkdir()
        torch.save({"local_shard": torch.zeros(1)}, dcp_dir / "__8_0.distcp")
    torch.save({"last_epoch": 12}, output / "scheduler.pt")
    torch.save({"cpu": torch.random.get_rng_state()}, output / "rng_state_8.pth")

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 16)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda failures, failure: None)
    callback = CheckpointArtifactFinalizerCallback()
    args = SimpleNamespace(output_dir=str(tmp_path), should_save=True)
    state = SimpleNamespace(global_step=12, is_world_process_zero=False)
    control = object()

    assert callback.on_save(args, state, control) is control

    (output / "optimizer_0" / "partial.tmp").write_bytes(b"partial")
    with pytest.raises(ValueError, match="unsupported or linked"):
        callback.on_save(args, state, control)


def test_periodic_checkpoint_finalizer_admits_node_local_deepspeed_save(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "checkpoint-13"
    output.mkdir()
    (output / "config.json").write_text(json.dumps(action_flow_checkpoint_config()), encoding="utf-8")
    save_vla_checkpoint_metadata(
        output,
        metadata_payload={"drone": {"statistics": {}}},
        manifest_payload={**_manifest(), "global_step": 13},
        normalization_payload=None,
    )
    (output / TRAINER_STATE_FILENAME).write_text(
        json.dumps({"global_step": 13}),
        encoding="utf-8",
    )
    _write_safetensors_header(
        output / "model.safetensors",
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
    )
    _write_deepspeed_training_state(
        output,
        step=13,
        dp_world_size=16,
        optimizer_dp_ranks=tuple(range(8, 16)),
        write_latest=False,
    )

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 16)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda failures, failure: None)
    callback = CheckpointArtifactFinalizerCallback()
    args = SimpleNamespace(output_dir=str(tmp_path), should_save=True, save_on_each_node=True,
                           process_index=8, local_process_index=0)
    state = SimpleNamespace(global_step=13, is_world_process_zero=False)
    control = object()

    assert callback.on_save(args, state, control) is control
    assert not (output / "latest").exists()
    assert not (output / CHECKPOINT_CONSISTENCY_MARKER_FILENAME).exists()

    (output / "global_step13/bf16_zero_pp_rank_15_mp_rank_00_optim_states.pt").unlink()
    with pytest.raises(ValueError, match="local world size"):
        callback.on_save(args, state, control)


def test_ddp_consistency_skips_deepspeed_without_marker(tmp_path, monkeypatch):
    callback = DDPCheckpointConsistencyCallback()
    args = SimpleNamespace(output_dir=str(tmp_path), deepspeed={"zero_stage": 2})
    state = SimpleNamespace(global_step=14)
    model = SimpleNamespace()

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        callback,
        "_model_checksum",
        lambda _model: pytest.fail("DeepSpeed checksum should be skipped"),
    )

    callback.on_save(args, state, control=object(), model=model)

    marker = tmp_path / "checkpoint-14" / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    assert not marker.exists()


@pytest.mark.parametrize("scheduler_location", ("embedded", "root", "both"))
def test_deepspeed_resume_scheduler_counts_successful_updates(tmp_path, scheduler_location):
    from enactive.core.checkpoint.schema import _validate_deepspeed_resume_state

    _write_deepspeed_training_state(tmp_path, step=7, dp_world_size=2, optimizer_dp_ranks=(0, 1))
    model_path = tmp_path / "global_step7/mp_rank_00_model_states.pt"
    state = torch.load(model_path, weights_only=True)
    state["skipped_steps"] = 2
    state["lr_scheduler"] = None if scheduler_location == "root" else {"last_epoch": 5}
    torch.save(state, model_path)
    if scheduler_location != "embedded":
        torch.save({"last_epoch": 5, "_step_count": 6}, tmp_path / "scheduler.pt")
    assert _validate_deepspeed_resume_state(tmp_path, global_step=7)

    if scheduler_location != "embedded":
        torch.save({"last_epoch": 7, "_step_count": 8}, tmp_path / "scheduler.pt")
    else:
        state["lr_scheduler"]["last_epoch"] = 7
        torch.save(state, model_path)
    with pytest.raises(ValueError, match="scheduler"):
        _validate_deepspeed_resume_state(tmp_path, global_step=7)


@pytest.mark.parametrize("skipped_steps", (-1, 8))
def test_deepspeed_resume_rejects_invalid_skipped_step_count(tmp_path, skipped_steps):
    from enactive.core.checkpoint.schema import _validate_deepspeed_resume_state

    _write_deepspeed_training_state(tmp_path, step=7, dp_world_size=1, optimizer_dp_ranks=(0,))
    model_path = tmp_path / "global_step7/mp_rank_00_model_states.pt"
    state = torch.load(model_path, weights_only=True)
    state["skipped_steps"] = skipped_steps
    torch.save(state, model_path)
    with pytest.raises(ValueError, match="skipped_steps"):
        _validate_deepspeed_resume_state(tmp_path, global_step=7)


def test_deepspeed_stage_zero_requires_embedded_optimizer(tmp_path):
    from enactive.core.checkpoint.schema import _validate_deepspeed_resume_state

    _write_deepspeed_training_state(tmp_path, step=7, dp_world_size=1, optimizer_dp_ranks=(0,))
    tag = tmp_path / 'global_step7'
    (tag / 'bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt').unlink()
    model_path = tag / 'mp_rank_00_model_states.pt'
    state = torch.load(model_path, weights_only=True)
    with pytest.raises(ValueError, match='optimizer-state shards'):
        _validate_deepspeed_resume_state(tmp_path, global_step=7)
    state.update(optimizer={'state': {}, 'param_groups': []}, ds_config={'zero_optimization': {'stage': 0}})
    torch.save(state, model_path)
    assert _validate_deepspeed_resume_state(tmp_path, global_step=7)
    state['ds_config']['zero_optimization']['stage'] = 2
    torch.save(state, model_path)
    with pytest.raises(ValueError, match='optimizer-state shards'):
        _validate_deepspeed_resume_state(tmp_path, global_step=7)
