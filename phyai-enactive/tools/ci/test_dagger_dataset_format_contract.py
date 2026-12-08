from __future__ import annotations

import hashlib
import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from enactive.core.common.trajectory_ops import compute_understander_pose_delta_local
from enactive.core.common.decoded_images import DecodedImageSequence, materialize_decoded_images
from enactive.data.dagger.collector import (
    DaggerCollector,
    HeuristicDaggerTeacher,
    reference_path_expert_label,
)
from enactive.data.dagger.replay_teacher import ReplayTeacherUnavailableError
from enactive.data.dagger.dataset import DaggerVLADataset, DaggerRecordIndex
from enactive.data.dagger.evtbench_replay_teacher import EVTBENCH_STT_SPATIAL_TARGET_CONTRACT
from enactive.data.dagger.export import DatasetViewWriter, detect_demonstration_dataset_format
from enactive.data.dagger.frame_store import DaggerFrameStore
from enactive.data.dagger.replay import (
    build_dagger_data_config,
    has_positive_loss,
    is_correction_record,
    supervised_steps,
)
from enactive.data.dagger.schema import (
    DAGGER_CONFIG_VERSION,
    DaggerConfig,
    DaggerLabel,
    DaggerModelFeatures,
    DaggerPolicyOutput,
    DaggerRolloutMetrics,
    load_dagger_config_artifact,
    resolve_dagger_config_from_env,
)
from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.runtime.inference.navigation.action_execution import (
    select_continuous_action_response,
)
from enactive.data.dagger.utils import metric_float
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorObservation
from enactive.core.config.validation import validate_data_config
from enactive.data.vla import (
    append_trajectory_replay_source,
    build_vla_data,
    trajectory_storage_executions,
    detect_trajectory_storage_execution,
)
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


def test_stt_replay_checks_shape_without_version_gating_or_resampling(tmp_path) -> None:
    index = tmp_path / "samples.jsonl"
    chunk = np.tile([0.025, 0.0, 0.0, 0.5], (16, 1)).tolist()
    record = {
        "schema": "enactive_dagger_v1",
        "label_source": "evtbench_pose_replay",
        "teacher_action_chunk": chunk,
        "loss_weights": [1.0] * 16,
        "action_horizon": 16,
        "valid_action_dim": 4,
        "trajectory_representation": "step_delta",
    }
    index.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="teacher_action_contract"):
        DaggerRecordIndex(index)
    record["teacher_action_contract"] = copy.deepcopy(EVTBENCH_STT_SPATIAL_TARGET_CONTRACT)
    index.write_text(json.dumps(record) + "\n")
    assert DaggerRecordIndex(index)[0]["teacher_action_chunk"] == chunk

    contract = record["teacher_action_contract"]
    contract.pop("version")
    contract["decel_zone_m"] = 1.5
    contract["extra_sampling_metadata"] = "allowed"
    index.write_text(json.dumps(record) + "\n")
    assert DaggerRecordIndex(index)[0]["teacher_action_chunk"] == chunk
    for key, wrong in [
        ("translation_unit", "cm"),
        ("yaw_unit", "rad"),
        ("trajectory_representation", "chunk_anchor"),
        ("action_horizon", 8),
        ("valid_action_dim", 3),
    ]:
        original = contract[key]
        contract[key] = wrong
        index.write_text(json.dumps(record) + "\n")
        with pytest.raises(ValueError, match=key):
            DaggerRecordIndex(index)
        contract[key] = original
    contract["nominal_control"]["lateral_speed"] = 5.0
    index.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="lateral_speed"):
        DaggerRecordIndex(index)
    contract["nominal_control"]["lateral_speed"] = 10.0

    record["teacher_action_chunk"] = chunk[:8]
    index.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="shape"):
        DaggerRecordIndex(index)

    # VLN sources retain their existing read/normalize path and have no STT marker.
    record["label_source"] = "habitat_pose_replay"
    record.pop("teacher_action_contract")
    index.write_text(json.dumps(record) + "\n")
    assert DaggerRecordIndex(index)[0]["teacher_action_chunk"] == chunk[:8]


def test_dagger_consumes_dataset_owned_storage_detection(tmp_path) -> None:
    dataset_root = tmp_path / "dataset"
    marker = dataset_root / "meta" / "modality.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")

    assert detect_trajectory_storage_execution(dataset_root) == "map"
    assert detect_demonstration_dataset_format(dataset_root) == "map"


def test_dagger_view_writer_accepts_every_declared_storage_backend(tmp_path) -> None:
    for backend in trajectory_storage_executions():
        writer = DatasetViewWriter(tmp_path / backend, dataset_format=backend)
        assert writer.dataset_format == backend


def test_dagger_config_builder_preserves_the_base_trajectory_execution(tmp_path) -> None:
    base = tmp_path / "base.yaml"
    output = tmp_path / "with_dagger.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "action_horizon": 16,
                "datasets": [
                    {
                        "adapter": "enactive_ce",
                        "path": "datasets/base",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    build_dagger_data_config(
        base_data_config=base,
        dagger_jsonl=tmp_path / "corrections.jsonl",
        output=output,
    )
    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    replay = config["datasets"][-1]
    assert replay["adapter"] == "dagger_replay"
    assert validate_data_config(config, repo=tmp_path).ok


def test_dagger_config_builder_can_disable_base_sampling_without_removing_stats_source(
    tmp_path,
) -> None:
    base = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "habitat_discrete_pose",
                "path": "datasets/base",
            }
        ],
    }

    config = append_trajectory_replay_source(
        base,
        path=tmp_path / "corrections.jsonl",
        correction_only=True,
        exclude_base_trajectory=True,
    )

    assert config["dagger_exclude_base_trajectory"] is True
    assert config["datasets"][0] == base["datasets"][0]
    assert validate_data_config(config, repo=tmp_path).ok


def test_dagger_config_builder_rejects_non_boolean_base_exclusion(tmp_path) -> None:
    base = {
        "action_horizon": 16,
        "datasets": [
            {
                "adapter": "enactive_ce",
                "path": "datasets/base",
            }
        ],
    }

    with pytest.raises(ValueError, match="dagger_exclude_base_trajectory must be a boolean"):
        append_trajectory_replay_source(
            base,
            path=tmp_path / "corrections.jsonl",
            correction_only=True,
            exclude_base_trajectory=0.5,
        )


def test_dagger_config_builder_preserves_vqa_and_routes_real_replay_samples(tmp_path) -> None:
    replay, record, _, _ = _write_replay_record(tmp_path)
    extra_replay = tmp_path / "extra-replay.jsonl"
    extra_record = {**record, "teacher_action_chunk": [[0.7, 0.0, 0.0, 0.0]] * 2}
    extra_replay.write_text(json.dumps(extra_record) + "\n")
    vqa = tmp_path / "vqa.jsonl"
    vqa.write_text(
        json.dumps({"image": record["image_path"], "question": "What is visible?", "answer": "A red mug."}) + "\n"
    )
    normalization = tmp_path / "normalization.json"
    normalization.write_text(
        json.dumps(
            {
                "action": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
                "state": {"min": [-10.0] * 4, "max": [10.0] * 4},
            }
        )
    )
    base_config = {
        "action_horizon": 2,
        "premerged_norm_stats_path": str(normalization),
        "understander_image_resolution": [6, 4],
        "vqa": {"index_cache_dir": str(tmp_path / "cache")},
        "datasets": [{"adapter": "dagger_replay", "path": str(replay)}, {"adapter": "vqa_jsonl", "path": str(vqa)}],
    }
    base_path, output = tmp_path / "base.yaml", tmp_path / "with-dagger.yaml"
    base_path.write_text(yaml.safe_dump(base_config))
    build_dagger_data_config(base_data_config=base_path, dagger_jsonl=extra_replay, output=output)
    config = yaml.safe_load(output.read_text())
    assert config["datasets"][:2] == base_config["datasets"]
    assert config["vqa"] == base_config["vqa"]
    assert validate_data_config(config, repo=tmp_path).ok
    built = build_vla_data(
        config_path=output,
        data_args=SimpleNamespace(
            visual_memory_config={
                "type": "native",
                "history": {
                    "num_frames": 3,
                    "views": ["front"],
                    "sampling": {"mode": "frame_ebbinghaus", "k": 0},
                },
            }
        ),
        training_args=SimpleNamespace(seed=7),
        traj_repr="step_delta",
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=False,
    )
    assert built.data_kind == "mixed"
    samples = list(built.train_dataset)
    assert len(samples) == 3
    language = [sample for sample in samples if "vqa_answer" in sample]
    actions = [sample for sample in samples if "vqa_answer" not in sample]
    assert len(language) == 1 and language[0]["vqa_answer"] == "A red mug."
    assert "action_input" not in language[0]
    assert sorted(round(float(sample["action_input"]["action"][0, 0, 0]), 2) for sample in actions) == [0.1, 0.7]
    assert all(torch.count_nonzero(sample["action_input"]["action_mask"]) == 8 for sample in actions)


def test_dagger_config_builder_requires_a_base_trajectory_source() -> None:
    with pytest.raises(ValueError, match="at least one trajectory source"):
        append_trajectory_replay_source(
            {"action_horizon": 2, "datasets": [{"adapter": "vqa_jsonl", "path": "questions.jsonl"}]},
            path="corrections.jsonl",
            correction_only=True,
        )


def test_replay_separates_correction_identity_from_loss_supervision(tmp_path) -> None:
    records = [
        {
            "schema": "enactive_dagger_v1",
            "teacher_action_chunk": [[0.25, 0.0, 0.0, 0.0]],
            "correction_weight": 0.0,
            "intervene_flags": [False],
            "loss_weights": [1.0],
            "label_source": "reference_path_expert",
        },
        {
            "schema": "enactive_dagger_v1",
            "teacher_action_chunk": [[0.25, 0.0, 0.0, 0.0]],
            "correction_weight": 1.0,
            "intervene_flags": [True],
            "loss_weights": [1.0],
            "label_source": "reference_path_expert",
        },
        {
            "schema": "enactive_dagger_v1",
            "teacher_action_chunk": [[0.0, 0.0, 0.0, 0.0]],
            "correction_weight": 1.0,
            "intervene_flags": [True],
            "loss_weights": [0.0],
        },
        {
            "schema": "enactive_dagger_v1",
            "teacher_action_chunk": [[0.25, 0.0, 0.0, 0.0]],
            "correction_weight": 1.0,
        },
    ]
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    assert has_positive_loss(records[0])
    assert not is_correction_record(records[0])
    assert is_correction_record(records[1])
    assert supervised_steps(records[0]) == 1
    assert not has_positive_loss(records[-1])
    assert supervised_steps(records[-1]) == 0
    assert len(DaggerRecordIndex(replay, correction_only=False)) == 2
    assert len(DaggerRecordIndex(replay, correction_only=True)) == 1


def test_reference_path_expert_provides_full_horizon_supervision() -> None:
    label, progress = reference_path_expert_label(
        current_pose=np.zeros(4, dtype=np.float32),
        reference_xy=np.asarray(
            [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0]],
            dtype=np.float32,
        ),
        progress_index=0,
        distance_to_goal_m=2.0,
        action_horizon=16,
        target_path_length_m=1.5,
        near_goal_m=0.35,
        positive_yaw_action=2,
    )

    assert progress is not None
    assert label.label_source == "reference_path_expert"
    assert label.correction_weight == 0.0
    assert np.all(label.loss_weights == 1.0)
    assert np.any(np.abs(label.teacher_action_chunk) > 0.0)


def _write_replay_record(tmp_path: Path) -> tuple[Path, dict, np.ndarray, np.ndarray]:
    image_paths = []
    for index in range(3):
        image_path = tmp_path / f"history-{index}.png"
        Image.fromarray(np.full((4, 6, 3), 20 * (index + 1), dtype=np.uint8)).save(image_path)
        image_paths.append(str(image_path))
    states = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 90.0],
        ],
        dtype=np.float32,
    )
    indices = np.asarray([2, 5, 9], dtype=np.int64)
    record = {
        "schema": "enactive_dagger_v1",
        "image_path": image_paths[-1],
        "understander_image_paths": image_paths,
        "understander_indices": indices.tolist(),
        "understander_states_xyzyaw": states.tolist(),
        "state_xyzyaw": states[-1].tolist(),
        "teacher_action_chunk": [[0.1, 0.0, 0.0, 0.0]] * 2,
        "student_action_chunk": [[-0.9, 0.0, 0.0, 0.0]] * 2,
        "intervene_flags": [True, True],
        "loss_weights": [1.0, 1.0],
        "correction_weight": 1.0,
    }
    replay = tmp_path / "replay.jsonl"
    replay.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return replay, record, states, indices


def _replay_dataset(path: Path, representation: str = "step_delta") -> DaggerVLADataset:
    return DaggerVLADataset(
        path,
        trajectory_representation=representation,
        action_stats={"q01": [-1.0] * 4, "q99": [1.0] * 4},
        state_stats={"min": [-10.0] * 4, "max": [10.0] * 4},
        action_horizon=2,
        valid_action_dim=4,
        understander_memory_size=4,
        understander_image_size=(6, 4),
    )


@pytest.mark.parametrize("mode,turn", [("hard_failure", False), ("hard_failure", True), ("gt_dense", True)])
@pytest.mark.parametrize("representation", ["step_delta", "chunk_anchor"])
def test_dagger_collected_teacher_coordinates_reach_training(tmp_path, monkeypatch, mode, turn, representation):
    from tools.ci.test_evtbench_dagger_contract import _context

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    output = tmp_path / "collection"
    config = DaggerConfig(enabled=True, output_dir=output, model_path="fixture", prompt_path="fixture", dataset_format="both",
                          dagger_mode=mode, trajectory_representation=representation, action_norm_mode="q99").validate()
    context = _context(output, step=0, x=0, distance=5)
    path = [[0, 0], [0.75, 0], [0.75, 4.25] if turn else [5, 0]]
    observation = replace(context.sim_obs, task_type="vln", episode_id="navigation", raw={
        "metrics": {"reference_path_gps": path, "distance_to_goal": 5.0},
    })
    context = replace(context, sim_obs=observation, gt_progress_index=0)
    assert DaggerCollector(config).record(context)["persisted"]
    replay_path = output / "all_samples.jsonl"
    record = json.loads(replay_path.read_text())
    assert record["teacher_action_contract"]["trajectory_representation"] == representation
    for execution in ("map", "sharded"):
        view = json.loads((output / "formats" / execution / "data/samples.jsonl").read_text())
        assert view["teacher_action_contract"] == record["teacher_action_contract"]
        assert view["trajectory_representation"] == representation
    np.testing.assert_array_equal(record["student_action_chunk"], context.recon_traj_4d)

    limits = np.array([2.0, 2.0, 2.0, 180.0], dtype=np.float32)
    stats = tmp_path / "normalization.json"
    stats.write_text(json.dumps({"action": {"q01": (-limits).tolist(), "q99": limits.tolist()},
                                 "state": {"min": [-10.] * 4, "max": [10.] * 4}}))

    def training_sample(selected):
        data = {"trajectory_representation": selected, "action_horizon": 16, "premerged_norm_stats_path": str(stats),
                "datasets": [{"adapter": "dagger_replay", "path": str(replay_path)}]}
        built = build_vla_data(
            config_path="unused.yaml", config_data=data, traj_repr=selected,
            data_args=SimpleNamespace(visual_memory_config={"type": "native", "history": {
                "num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}}}),
            training_args=SimpleNamespace(seed=42), resolved_inject_rel_pose_generator=False,
            world_size=1, rank=0, is_main_process=False,
        )
        return next(iter(built.train_dataset))["action_input"]

    expected = np.zeros((16, 4), dtype=np.float32)
    if representation == "chunk_anchor":
        arc = np.arange(1, 17) * (1.5 / 16)
        expected[:, 0] = np.minimum(arc, 0.75) if turn else arc
        if turn:
            expected[:, 1] = np.maximum(arc - 0.75, 0.)
            expected[7:, 3] = 90.
    else:
        expected[:, 0] = 1.5 / 16
        if turn:
            expected[7, 3] = 90.
    np.testing.assert_allclose(record["teacher_action_chunk"], expected, atol=1e-6)
    sample = training_sample(representation)
    np.testing.assert_allclose(sample["action"][0, :, :4].numpy() * limits, expected, atol=1e-6)
    assert sample["action_mask"][0, :, :4].all()
    other = "step_delta" if representation == "chunk_anchor" else "chunk_anchor"
    with pytest.raises(ValueError, match="differs from Data"):
        training_sample(other)
    if representation == "chunk_anchor":
        record["teacher_action_contract"]["trajectory_representation"] = "step_delta"
        replay_path.write_text(json.dumps(record) + "\n")
        with pytest.raises(ValueError, match="differs from the record"):
            training_sample(representation)
        del record["teacher_action_contract"]
        replay_path.write_text(json.dumps(record) + "\n")
        with pytest.raises(ValueError, match="legacy.*recollect"):
            training_sample(representation)


def test_dagger_replay_does_not_synthesize_generator_history(tmp_path: Path) -> None:
    replay, _, _, _ = _write_replay_record(tmp_path)

    sample = _replay_dataset(replay)[0]

    assert "generator_images" not in sample
    assert isinstance(sample["understander_images"], DecodedImageSequence)
    assert sample["understander_images"].materialize(device=torch.device("cpu")).shape == (1, 4, 3, 4, 6)


def test_task_statistics_cache_only_uses_step_delta_teacher_coordinates(tmp_path):
    from enactive.data.trajectory.sharded.navigation_stats import prepare_task_statistics

    path, record, _, _ = _write_replay_record(tmp_path)
    record.update(teacher_action_chunk=[[.25, 0., 0., 0.]] * 16, loss_weights=[1.] * 16)
    path.write_text(json.dumps(record) + "\n")
    data = {"datasets": [{"adapter": "dagger_replay", "navigation_task": "vln", "path": str(path)}]}
    cache = tmp_path / "stats"
    for status in ("computed", "existing"):
        stats, audit = prepare_task_statistics(data, "vln", cache_dir=cache, workers=1)
        assert stats.action_q99[0] == .25 and audit["datasets"][0]["status"] == status
    record.update(trajectory_representation="chunk_anchor", teacher_action_contract={"trajectory_representation": "chunk_anchor"})
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="differs from Data 'step_delta'"):
        prepare_task_statistics(data, "vln", cache_dir=cache, workers=1)


def test_dagger_replay_supervises_teacher_chunk_with_loss_weights(tmp_path: Path) -> None:
    replay, _, _, _ = _write_replay_record(tmp_path)

    sample = _replay_dataset(replay)[0]
    action_input = sample["action_input"]

    torch.testing.assert_close(
        action_input["action"][0, :, :4],
        torch.tensor([[0.1, 0.0, 0.0, 0.0]] * 2),
    )
    torch.testing.assert_close(
        action_input["action_mask"][0, :, :4],
        torch.ones(2, 4),
    )


def test_collator_does_not_batch_generator_images_for_non_consuming_model(
    tmp_path: Path,
) -> None:
    replay, _, _, _ = _write_replay_record(tmp_path)
    sample = materialize_decoded_images(_replay_dataset(replay)[0], device=torch.device("cpu"))
    sample["generator_images"] = torch.zeros(1, 8, 3, 224, 224)
    collator = object.__new__(VLACoTrainDataCollator)
    collator._processing_device = None
    collator.target_dtype = torch.float32
    collator.consume_generator_images = False
    collator.current_view_names = ()
    collator.enable_geometry_memory = False
    collator.action_targets_enabled = True

    batch, _ = collator._collate_sample_tensors([sample])

    assert "generator_images" not in batch


def test_dagger_replay_reconstructs_online_understander_motion(tmp_path: Path) -> None:
    replay, _, states, indices = _write_replay_record(tmp_path)

    sample = _replay_dataset(replay)[0]

    padded_states = np.concatenate([states[:1], states], axis=0)
    padded_indices = np.concatenate([indices[:1], indices], axis=0)
    expected_pose = compute_understander_pose_delta_local(padded_states)
    expected_gaps = padded_indices - padded_indices[-1]
    np.testing.assert_allclose(
        sample["visual_memory_pose_delta"].numpy()[0],
        expected_pose,
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_array_equal(
        sample["visual_memory_frame_gaps"].numpy()[0],
        expected_gaps,
    )
    assert np.any(np.abs(expected_pose[:-1]) > 0.0)
    np.testing.assert_array_equal(expected_pose[-1], np.zeros(4, dtype=np.float32))


def test_dagger_replay_is_identical_for_legacy_copies_and_shared_paths(
    tmp_path: Path,
) -> None:
    raw_views = {
        view: (np.arange(8 * 12 * 3, dtype=np.uint16).reshape(8, 12, 3) + view_index * 17).astype(np.uint8)
        for view_index, view in enumerate(NAVIGATION_RGB_VIEWS)
    }
    canonical_views = {
        view: np.asarray(Image.fromarray(raw, mode="RGB").resize((6, 4), Image.BILINEAR))
        for view, raw in raw_views.items()
    }
    frames = [np.full((4, 6, 3), value, dtype=np.uint8) for value in (20, 20, 80, 140)]
    frames[-1] = canonical_views["front"]
    states = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 90.0],
    ]
    indices = [0, 0, 4, 9]
    base_record = {
        "schema": "enactive_dagger_v1",
        "understander_indices": indices,
        "understander_states_xyzyaw": states,
        "state_xyzyaw": states[-1],
        "teacher_action_chunk": [[0.1, 0.0, 0.0, 0.0]] * 2,
        "intervene_flags": [True, True],
        "loss_weights": [1.0, 1.0],
        "correction_weight": 1.0,
    }

    legacy_paths = []
    for index, frame in enumerate(frames):
        path = tmp_path / "legacy" / f"slot_{index}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame, mode="RGB").save(path)
        legacy_paths.append(str(path))

    shared_paths = []
    for identity, frame in zip(indices, frames, strict=True):
        path = tmp_path / "shared" / f"frame_{identity}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame, mode="RGB").save(path)
        shared_paths.append(str(path))

    legacy_current_paths = {}
    shared_current_paths = {"front": shared_paths[-1]}
    for view in NAVIGATION_RGB_VIEWS:
        legacy_path = tmp_path / "legacy" / f"current_{view}.png"
        Image.fromarray(raw_views[view], mode="RGB").save(legacy_path)
        legacy_current_paths[view] = str(legacy_path)
        if view != "front":
            shared_path = tmp_path / "shared" / f"current_{view}.png"
            Image.fromarray(canonical_views[view], mode="RGB").save(shared_path)
            shared_current_paths[view] = str(shared_path)

    samples = []
    layouts = (
        ("legacy", legacy_paths, legacy_current_paths),
        ("shared", shared_paths, shared_current_paths),
    )
    for name, paths, current_paths in layouts:
        replay = tmp_path / f"{name}.jsonl"
        record = {
            **base_record,
            "image_path": current_paths["front"],
            "current_view_image_paths": current_paths,
            "understander_image_paths": paths,
        }
        replay.write_text(json.dumps(record) + "\n", encoding="utf-8")
        samples.append(materialize_decoded_images(_replay_dataset(replay)[0], device=torch.device("cpu")))

    legacy, shared = samples
    torch.testing.assert_close(legacy["understander_images"], shared["understander_images"])
    torch.testing.assert_close(
        legacy["understander_current_view_images"],
        shared["understander_current_view_images"],
    )
    torch.testing.assert_close(legacy["visual_memory_pose_delta"], shared["visual_memory_pose_delta"])
    torch.testing.assert_close(legacy["visual_memory_frame_gaps"], shared["visual_memory_frame_gaps"])
    for field in ("state", "action", "action_mask", "dagger_loss_weights"):
        torch.testing.assert_close(legacy["action_input"][field], shared["action_input"][field])


@pytest.mark.parametrize("representation", ["step_delta", "chunk_anchor"])
def test_collector_to_replay_preserves_understander_motion(tmp_path: Path, representation: str) -> None:
    states = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 90.0],
        ],
        dtype=np.float32,
    )
    indices = np.asarray([1, 4, 8], dtype=np.int64)
    marker = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    frames = [marker + 30 * (index + 1) for index in range(3)]
    raw_front = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    frames[-1] = np.asarray(Image.fromarray(raw_front).resize((6, 4), Image.BILINEAR))

    class Teacher:
        @staticmethod
        def label(ctx, config):
            del ctx
            teacher_chunk = np.asarray(
                [[0.1, 0.0, 0.0, 0.0]] * config.action_horizon,
                dtype=np.float32,
            )
            return DaggerLabel(
                teacher_action_chunk=teacher_chunk,
                execution_action_chunk=teacher_chunk.copy(),
                teacher_actions_discrete=[1],
                failure_type="test",
                oracle_stop_label=0,
                correction_weight=1.0,
                intervene_flags=np.ones(config.action_horizon, dtype=bool),
                loss_weights=np.ones(config.action_horizon, dtype=np.float32),
                label_source="test",
                teacher_execute_horizon=config.action_horizon,
            )

    output_dir = tmp_path / "collected"
    collector = DaggerCollector(
        DaggerConfig(
            enabled=True,
            output_dir=output_dir,
            action_horizon=2,
            valid_action_dim=4,
            trajectory_representation=representation,
            execute_corrections=True,
            nominal_execute_horizon=2,
        ),
        teacher=Teacher(),
    )
    front = raw_front
    current_views = {
        name: front if name == "front" else marker + index * 40 for index, name in enumerate(NAVIGATION_RGB_VIEWS)
    }
    record = collector.observe(
        simulator_obs=SimulatorObservation(
            rgb=front,
            state_xyzyaw=states[-1],
            instruction="turn left",
            assignment_id="assignment-1",
            env_id="env-1",
            request_id="request-7",
            step_id=0,
            episode_id="episode-1",
            scene_id="scene-1",
            raw={"dagger_teacher_rollout": {"audit": "must not be persisted"}},
        ),
        policy_output=DaggerPolicyOutput(
            actions_discrete=[1],
            action_chunk=np.zeros((2, 4), dtype=np.float32),
        ),
        model_features=DaggerModelFeatures(
            debug_base_dir=tmp_path,
            raw_rgb_np=front,
            current_view_rgbs=dict(reversed(list(current_views.items()))),
            current_frame_index=int(indices[-1]),
            understander_frames=frames,
            instruction="turn left",
            current_state=states[-1],
            current_global=states[-1],
            understander_indices=indices,
            understander_states_xyzyaw=states,
            past_actions_key=np.zeros((2, 4), dtype=np.float32),
            past_actions_interp=torch.zeros(2, 4),
        ),
        rollout_metrics=DaggerRolloutMetrics(
            move_dist=0.1,
            stagnation_count=0,
            stop_gate_debug={},
        ),
    )

    assert record is not None and record["persisted"] is True
    assert np.asarray(record["execute_teacher_action_chunk"]).shape == (2, 4)
    selected = select_continuous_action_response(
        enabled=True,
        model_action_chunk=np.zeros((2, 4), dtype=np.float32),
        trajectory_representation=representation,
        low_policy_mode="model",
        student_execute_horizon=1,
        nominal_execute_horizon=2,
        wants_stop=False,
        dagger_record=record,
    )
    np.testing.assert_allclose(selected.chunk, record["execute_teacher_action_chunk"])
    np.testing.assert_allclose(selected.chunk[:, 0], [.1, .1])
    assert selected.trajectory_representation == "step_delta"
    assert selected.execute_horizon == 2
    assert len(list(output_dir.rglob("*.png"))) == 6
    replay = output_dir / "all_samples.jsonl"
    persisted = json.loads(replay.read_text(encoding="utf-8").splitlines()[0])
    assert persisted["assignment_id"] == "assignment-1"
    assert persisted["env_id"] == "env-1"
    assert persisted["request_id"] == "request-7"
    assert "dagger_teacher_rollout" not in persisted
    assert "execute_teacher_action_chunk" not in persisted
    expected = [.1, .2] if representation == "chunk_anchor" else [.1, .1]
    np.testing.assert_allclose(np.asarray(persisted["teacher_action_chunk"])[:, 0], expected)
    np.testing.assert_array_equal(persisted["understander_states_xyzyaw"], states)
    assert persisted["image_path"] == persisted["understander_image_paths"][-1]
    sample = materialize_decoded_images(_replay_dataset(replay, representation)[0], device=torch.device("cpu"))
    stored = DaggerRecordIndex(replay)[0]
    for path, frame in zip(stored["understander_image_paths"], frames, strict=True):
        np.testing.assert_array_equal(np.asarray(Image.open(path)), frame)
    expected_history = np.stack([frames[0], *frames])
    np.testing.assert_array_equal(
        sample["understander_images"][0].permute(0, 2, 3, 1).numpy(),
        expected_history,
    )
    current_tensors = sample["understander_current_view_images"][0]
    assert current_tensors.shape == (4, 3, 4, 6)
    for index, name in enumerate(("front", "left", "right", "rear")):
        expected = frames[-1] if name == "front" else current_views[name]
        np.testing.assert_array_equal(current_tensors[index].permute(1, 2, 0).numpy(), expected)
        np.testing.assert_array_equal(np.asarray(Image.open(stored["current_view_image_paths"][name])), expected)
    collator = object.__new__(VLACoTrainDataCollator)
    collator._processing_device = None
    collator.consume_generator_images = False
    collator.target_dtype = torch.float32
    collator.current_view_names = ("front", "left", "right", "rear")
    collator.enable_geometry_memory = False
    collator.action_targets_enabled = True
    batch, prompt_views = collator._collate_sample_tensors([sample])
    torch.testing.assert_close(batch["understander_current_view_images"][0], current_tensors)
    torch.testing.assert_close(prompt_views[0][0], current_tensors)
    expected_states = np.concatenate([states[:1], states], axis=0)
    np.testing.assert_allclose(
        sample["visual_memory_pose_delta"].numpy()[0],
        compute_understander_pose_delta_local(expected_states),
        atol=0.0,
        rtol=0.0,
    )


def test_habitat_wall_recovery_uses_native_oracle_without_fixed_action_chunk() -> None:
    model_chunk = np.zeros((16, 4), dtype=np.float32)
    model_chunk[:, 0] = 0.1
    ctx = SimpleNamespace(
        sim_obs=SimpleNamespace(
            episode_id="episode-1",
            scene_id="scene-1",
            raw={
                "metrics": {
                    "collisions": {"is_collision": True},
                    "distance_to_goal": 5.0,
                    "reference_path_gps": [[0.0, 0.0], [2.0, 0.0]],
                }
            },
        ),
        actions_list=[1],
        wants_stop=False,
        recon_traj_4d=model_chunk,
        move_dist=0.0,
        stagnation_count=3,
        force_teacher_label=False,
        gt_path_error_delta_m=None,
        gt_path_error_m=None,
        gt_progress_index=None,
        divergent_action_tail=None,
        current_state=np.zeros(4, dtype=np.float32),
    )

    label = HeuristicDaggerTeacher().label(ctx, DaggerConfig(action_horizon=16))

    assert label.failure_type == "wall_hit_native_oracle_rejoin"
    assert label.correction_weight == 1.0
    assert label.oracle_goal_gps is not None
    assert label.execute_actions_discrete == []
    assert label.execution_action_chunk is None
    assert label.teacher_execute_horizon is None
    assert label.immediate_oracle_rejoin is True


def test_habitat_replay_teacher_unavailable_discards_cycle_and_aborts_episode(
    monkeypatch,
) -> None:
    import enactive.data.dagger.collector as collector_module

    monkeypatch.setattr(
        collector_module,
        "canonicalize_replay_teacher_payload",
        lambda *args, **kwargs: (_ for _ in ()).throw(ReplayTeacherUnavailableError("target_unreachable")),
    )
    model_chunk = np.zeros((16, 4), dtype=np.float32)
    model_chunk[:, 0] = 0.1
    ctx = SimpleNamespace(
        sim_obs=SimpleNamespace(
            episode_id="episode-1",
            scene_id="scene-1",
            raw={
                "metrics": {
                    "distance_to_goal": 5.0,
                    "reference_path_gps": [[0.0, 0.0], [2.0, 0.0]],
                },
                "dagger_teacher_rollout": {},
            },
        ),
        actions_list=[1],
        wants_stop=False,
        recon_traj_4d=model_chunk,
        recon_traj_4d_discrete=None,
        move_dist=0.25,
        stagnation_count=0,
        force_teacher_label=False,
        gt_path_error_delta_m=None,
        gt_path_error_m=None,
        gt_progress_index=0,
        divergent_action_tail=None,
        current_state=np.zeros(4, dtype=np.float32),
    )

    label = HeuristicDaggerTeacher().label(
        ctx,
        DaggerConfig(
            action_horizon=16,
            teacher_label_mode="habitat_replay",
        ),
    )

    assert label.abort_episode is True
    assert label.record_disposition == "discard_cycle"
    assert label.correction_weight == 0.0
    assert not np.any(label.loss_weights)
    assert label.failure_type.endswith("target_unreachable")

    collector = DaggerCollector(
        DaggerConfig(
            action_horizon=16,
            execute_corrections=True,
            teacher_label_mode="habitat_replay",
        )
    )
    collector.orchestrator.phase = "hold"
    outcome = collector._orchestrate(
        ctx,
        label,
        collector.config,
        client_machine_flag=False,
    )
    assert outcome.phase is None
    assert outcome.label.abort_episode is True
    assert outcome.label.failure_type == label.failure_type


def test_handoff_far_stop_enters_escort_after_hold_exits_same_request() -> None:
    config = DaggerConfig(
        execute_corrections=True,
        orchestration_hold_distance_m=1.0,
        action_horizon=16,
    )
    collector = DaggerCollector(config)
    collector.orchestrator.phase = "hold"
    collector.orchestrator._distance_m = 1.0
    ctx = SimpleNamespace(
        sim_obs=SimpleNamespace(
            raw={
                "metrics": {
                    "distance_to_goal": 5.0,
                    "reference_path_gps": [[0.0, 0.0], [2.0, 0.0]],
                }
            },
            episode_id="episode-1",
            scene_id="scene-1",
        ),
        current_state=np.zeros(4, dtype=np.float32),
        gt_progress_index=0,
        gt_path_error_m=0.1,
        move_dist=0.0,
        wants_stop=True,
        stagnation_count=0,
    )
    label = DaggerLabel(
        teacher_action_chunk=np.tile([0.1, 0.0, 0.0, 0.0], (16, 1)).astype(np.float32),
        execution_action_chunk=None,
        teacher_actions_discrete=[1],
        failure_type="student_agree",
        oracle_stop_label=0,
        correction_weight=0.0,
    )

    outcome = collector._orchestrate(
        ctx,
        label,
        config,
        client_machine_flag=False,
    )

    assert outcome.phase == "escort"
    assert outcome.emit_goal is not None


def test_metric_float_rejects_nonfinite_values() -> None:
    assert metric_float({"distance": float("nan")}, "distance", None) is None
    assert metric_float({"distance": float("inf")}, "distance", 7.0) == 7.0


def test_dagger_frame_store_rejects_identity_content_conflicts(tmp_path: Path) -> None:
    store = DaggerFrameStore()
    episode_dir = tmp_path / "episode"
    original = store.prepare(
        episode_dir=episode_dir,
        identity=3,
        view="front",
        image=np.zeros((4, 6, 3), dtype=np.uint8),
    )
    duplicate = store.prepare(
        episode_dir=episode_dir,
        identity=3,
        view="front",
        image=np.zeros((4, 6, 3), dtype=np.uint8),
    )
    payloads = {}
    store.merge(payloads, original)
    store.merge(payloads, duplicate)
    store.materialize(payloads.values())

    assert list(payloads) == [original.path]
    assert original.path.is_file()
    assert not list(original.path.parent.glob(".*.tmp"))

    conflict = store.prepare(
        episode_dir=episode_dir,
        identity=3,
        view="front",
        image=np.ones((4, 6, 3), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="different pixels"):
        store.merge(payloads, conflict)
    with pytest.raises(ValueError, match="different pixels"):
        store.materialize([conflict])


def test_dagger_replay_rejects_legacy_zero_pose_fallback(tmp_path: Path) -> None:
    replay, record, _, _ = _write_replay_record(tmp_path)
    record.pop("understander_states_xyzyaw")
    replay.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Legacy records.*cannot be used"):
        _replay_dataset(replay)


def test_history_buffer_exposes_states_for_the_exact_sampled_indices() -> None:
    history = HistoryBuffer(understander_memory_size=3)
    history.understander_raw_frames = [object(), object(), object(), object()]
    history.understander_state_buf = [
        np.asarray([float(index), 0.0, 0.0, float(index * 10)], dtype=np.float32) for index in range(4)
    ]
    indices = np.asarray([0, 2, 3], dtype=np.int64)

    states = history.get_understander_states_xyzyaw(indices)

    np.testing.assert_array_equal(
        states,
        np.stack(
            [
                history.understander_state_buf[0],
                history.understander_state_buf[2],
                history.understander_state_buf[3],
            ]
        ),
    )
    np.testing.assert_allclose(
        history.get_understander_pose_deltas(indices),
        compute_understander_pose_delta_local(states),
        atol=0.0,
        rtol=0.0,
    )
    assert history.get_current_frame_index() == 3


def test_dagger_config_round_trip_is_canonical_and_strict(tmp_path) -> None:
    config = DaggerConfig(
        output_dir=tmp_path / "samples",
        model_path="checkpoint",
        prompt_path="prompt.py",
        trajectory_representation="step_delta",
        action_norm_mode="max",
    )

    payload = config.to_dict()
    assert payload["schema_version"] == DAGGER_CONFIG_VERSION == 4
    assert DaggerConfig.from_dict(payload) == config
    assert json.loads(config.canonical_bytes()) == payload

    payload["config"]["unknown"] = True
    with pytest.raises(ValueError, match="fields differ"):
        DaggerConfig.from_dict(payload)


@pytest.mark.parametrize("version", [1, 2])
def test_dagger_config_rejects_retired_versions(tmp_path, version) -> None:
    payload = _artifact_config(tmp_path).to_dict()
    payload["schema_version"] = version
    with pytest.raises(ValueError, match="unsupported enactive_dagger_config schema"):
        DaggerConfig.from_dict(payload)


def test_dagger_environment_resolver_preserves_defaults_and_zero_hold(tmp_path) -> None:
    common = {
        "default_output_dir": tmp_path / "default",
        "model_path": "checkpoint",
        "prompt_path": "prompt.py",
        "trajectory_representation": "step_delta",
        "action_norm_mode": "max",
        "action_horizon": 16,
        "valid_action_dim": 4,
    }

    defaults = resolve_dagger_config_from_env(**common, environ={})
    assert defaults.enabled is False
    assert defaults.output_dir == tmp_path / "default"
    assert defaults.orchestration_hold_distance_m == 1.5

    overridden = resolve_dagger_config_from_env(
        **common,
        environ={
            "ENACTIVE_DAGGER_COLLECT": "1",
            "ENACTIVE_DAGGER_DIR": str(tmp_path / "override"),
            "ENACTIVE_DAGGER_EVERY_N": "7",
            "ENACTIVE_DAGGER_HOLD_DISTANCE_M": "0",
        },
    )
    assert overridden.enabled is True
    assert overridden.output_dir == tmp_path / "override"
    assert overridden.every_n == 7
    assert overridden.orchestration_hold_distance_m == 0.0


def test_legacy_dagger_representation_is_rejected_on_read(tmp_path) -> None:
    value = _artifact_config(tmp_path).to_dict()
    value["config"]["trajectory_representation"] = "relative"
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    with pytest.raises(ValueError, match="Action representation"):
        DaggerConfig.from_json_bytes(payload)


def test_dagger_config_json_rejects_ambiguous_values() -> None:
    with pytest.raises(ValueError, match="duplicate key 'schema'"):
        DaggerConfig.from_json_bytes(b'{"schema":"a","schema":"b"}')
    with pytest.raises(ValueError, match="non-finite value NaN"):
        DaggerConfig.from_json_bytes(b'{"schema":NaN}')


def _artifact_config(tmp_path: Path) -> DaggerConfig:
    return DaggerConfig(
        enabled=True,
        output_dir=tmp_path / "samples",
        model_path="checkpoint",
        prompt_path="prompt.py",
        trajectory_representation="step_delta",
        action_norm_mode="max",
        action_horizon=16,
        valid_action_dim=4,
        nominal_execute_horizon=8,
    )


def _load_artifact(
    artifact: Path,
    digest: str,
    *,
    action_horizon: int = 16,
) -> DaggerConfig:
    return load_dagger_config_artifact(
        artifact,
        digest,
        model_path="checkpoint",
        prompt_path="prompt.py",
        trajectory_representation="step_delta",
        action_norm_mode="max",
        action_horizon=action_horizon,
        valid_action_dim=4,
        positive_yaw_action=2,
        nominal_execute_horizon=8,
    )


def test_dagger_loader_accepts_digest_pinned_config(tmp_path: Path) -> None:
    config = _artifact_config(tmp_path)
    artifact = tmp_path / "resolved_dagger.json"
    artifact.write_bytes(config.canonical_bytes())
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()

    assert _load_artifact(artifact, digest) == config


def test_dagger_loader_rejects_tampered_artifact(tmp_path: Path) -> None:
    config = _artifact_config(tmp_path)
    artifact = tmp_path / "resolved_dagger.json"
    artifact.write_bytes(config.canonical_bytes())
    with pytest.raises(ValueError, match="does not match"):
        _load_artifact(artifact, "0" * 64)


def test_dagger_loader_rejects_config_for_a_different_policy_runtime(
    tmp_path: Path,
) -> None:
    config = _artifact_config(tmp_path)
    payload = config.canonical_bytes()
    artifact = tmp_path / "resolved_dagger.json"
    artifact.write_bytes(payload)

    with pytest.raises(ValueError, match="action_horizon"):
        _load_artifact(
            artifact,
            hashlib.sha256(payload).hexdigest(),
            action_horizon=8,
        )
