from __future__ import annotations

from io import BytesIO
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import TrainingArguments
import yaml

from enactive.core.config.validation import validate_config_bundle, validate_data_config
from enactive.data.adapters import (
    get_dataset_adapter,
    list_dataset_adapters,
    validate_dataset_source,
)
from enactive.data.common.dataloaders import build_vla_dataloaders
from enactive.data.common.canonical import (
    resolved_canonical_history_target_path_length_m,
)
from enactive.data.common.result import (
    VLADataBuildResult,
    merge_canonical_history_target_values,
    merge_canonical_history_targets,
)
from enactive.data.trajectory.sharded.factory import (
    _resolve_dataset_type_config,
    load_config as load_sharded_config,
)
from enactive.data.trajectory.sharded.transforms import HighPolicyTargetTransform
from enactive.data.vqa import build_vqa_data
from enactive.data.vla import (
    build_vla_data,
    normalize_dataset_config,
    read_dataset_config,
    resolve_valid_action_dim_from_config,
    resolve_visual_history_data_config,
    with_resolved_navigation_config,
)
from enactive.training.sft.objectives import normalize_training_objectives
from enactive.training.sft.vla_trainer import VLACoTrainer


REPO_ROOT = Path(__file__).resolve().parents[2]
RETIRED_SOURCE_FIELDS = {
    "kind",
    "profile",
    "storage",
    "execution",
    "supervision",
    "type",
    "weight",
    "interleave_weight",
}


def test_model_history_drives_navigation_reader_frames_and_preserves_current_views() -> None:
    import logging
    import pandas as pd

    from enactive.data.trajectory.sharded.data_types._pose_common import make_pose_only_fields
    from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeData
    from enactive.data.trajectory.sharded.step_extractor import FieldExtractor
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.model_wiring import sync_prompt_image_slots
    from enactive.training.sft.train_builder import _resolve_training_data_config

    data_args = SimpleNamespace(
        prompt_path=str(REPO_ROOT / "scripts/configs/prompts/cot_10img_current4view.py"),
        understander_memory_size=4,
    )
    sync_prompt_image_slots(data_args, logger=logging.getLogger(__name__), is_main_process=False)
    assert data_args.understander_memory_size == 10
    model_args = ModelArguments(
        visual_memory=json.dumps(
            {
                "type": "video_vit",
                "history": {
                    "num_frames": 6,
                    "views": ["front"],
                    "sampling": {"mode": "latest", "include_start": False},
                },
            }
        )
    )
    raw = {
        "understander_multiview": {"view_keys": {"front": "video.front_remapped"}},
        "datasets": [{"adapter": "habitat_discrete_pose", "path": "unused"}],
    }
    config = _resolve_training_data_config(data_args, SimpleNamespace(raw_config=raw), model_args)
    assert data_args.understander_memory_size == 6

    rows = [
        {
            "observation.state": [float(index), 0, 0, 0, 0, 0, 1],
            "task_index": 0,
            "extra.cot": "continue",
            **{
                f"video.{view}": np.full((2, 2, 3), index + offset, dtype=np.uint8)
                for view, offset in (("front", 0), ("front_remapped", 100), ("left", 20), ("right", 40), ("rear", 60))
            },
        }
        for index in range(12)
    ]
    fields = make_pose_only_fields(
        nature="discrete",
        action_horizon=4,
        key_action_horizon=4,
        understander_memory_size=data_args.understander_memory_size,
        understander_sampling=data_args.visual_memory_config["history"]["sampling"],
        understander_multiview=config["understander_multiview"],
    )
    with LeRobotEpisodeData(pd.DataFrame(rows), 0, {}, {0: "walk"}) as episode:
        sample = FieldExtractor(fields)(episode, 9)
    np.testing.assert_array_equal(sample["understander_images"][:, 0, 0, 0], [104, 105, 106, 107, 108, 109])
    np.testing.assert_array_equal(sample["understander_state_raw"][:, 0], [4, 5, 6, 7, 8, 9])
    for field in fields:
        if field.source_key in {"video.left", "video.right", "video.rear"}:
            assert sample[field.name].shape == (1, 2, 2, 3)
    assert sample["understander_current_view_front"][:, 0, 0, 0].tolist() == [109]


@pytest.mark.parametrize(
    "adapter, requested, emits",
    [("habitat_discrete_pose", True, True), ("habitat_discrete_pose", False, False),
     ("point_goal_pose", True, True), ("continuous_pose", True, False)],
)
def test_sharded_discrete_label_follows_adapter_and_pipeline_request(monkeypatch, adapter, requested, emits):
    from enactive.data.trajectory.sharded.transforms import ComputeDiscreteActionTargetTransform

    monkeypatch.setenv("ENACTIVE_EMIT_DISCRETE_ACTION_TARGET", "0" if requested else "1")
    config = load_sharded_config({"datasets": [{"adapter": adapter, "path": "unused"}]})
    reader = _resolve_dataset_type_config(config.datasets[0], None, emit_discrete_action_target=requested)
    assert any(field.name == "discrete_action_pose_window" for field in reader.train_extractor.fields) is emits
    transforms = [item for item in reader.train_transforms if isinstance(item, ComputeDiscreteActionTargetTransform)]
    assert bool(transforms) is emits
    if emits:
        poses = [[0., 0., 0., 0., 0., 0., 1.], [0., 0., 0.2, 0., 0., 0., 1.]]
        assert transforms[0]({"discrete_action_pose_window": poses})["discrete_action_target"] == 1


def test_model_history_overrides_stale_transform_metadata_in_training_and_statistics() -> None:
    from enactive.data.trajectory.sharded.builder import _prepare_enactive_transform_metadata
    from enactive.data.trajectory.sharded.step_extractor import understander_sampling_indices

    stale = {"understander_memory_size": 10, "understander_sampling": {"mode": "frame_ebbinghaus"}}
    metadata = _prepare_enactive_transform_metadata(
        stale,
        dataset_cfg={},
        enactive_cfg=None,
        traj_repr="step_delta",
        action_horizon=16,
        is_main_process=False,
        understander_memory_size=4,
        understander_sampling_config={"mode": "latest", "include_start": False},
    )
    indices = understander_sampling_indices(
        metadata["understander_memory_size"],
        config=metadata["understander_sampling"],
    )(9, 12)
    assert indices == [6, 7, 8, 9]
    assert stale == {"understander_memory_size": 10, "understander_sampling": {"mode": "frame_ebbinghaus"}}


@pytest.mark.parametrize("views", [["left"], ["front", "rear"], "all"])
def test_canonical_reader_rejects_unimplemented_camera_history(views) -> None:
    with pytest.raises(ValueError, match="no temporal input stream"):
        resolve_visual_history_data_config(
            {"understander_multiview": True, "datasets": [{"adapter": "habitat_discrete_pose", "path": "unused"}]},
            SimpleNamespace(
                visual_memory_config={
                    "type": "video_vit",
                    "history": {
                        "num_frames": 4,
                        "views": views,
                        "sampling": {"mode": "latest"},
                    },
                },
                understander_memory_size=10,
            ),
        )


def test_shared_reader_rejects_data_sampler_and_uses_model_history() -> None:
    from enactive.data.trajectory.map.transform.sampling import compute_understander_indices
    from enactive.data.trajectory.sharded.step_extractor import understander_sampling_indices

    raw = {"datasets": [{"adapter": "enactive_ce", "path": "unused"}]}
    data_args = SimpleNamespace(
        understander_memory_size=10,
        visual_memory_config={
            "type": "video_vit",
            "history": {
                "num_frames": 4,
                "views": ["front"],
                "sampling": {"mode": "latest", "include_start": False},
            },
        },
    )
    with pytest.raises(ValueError, match="understander_sampling is retired"):
        resolve_visual_history_data_config({**raw, "understander_sampling": {"mode": "latest"}}, data_args)
    assert data_args.understander_memory_size == 10
    assert resolve_visual_history_data_config(raw, data_args) == raw
    assert data_args.understander_memory_size == 4
    sampling = data_args.visual_memory_config["history"]["sampling"]
    np.testing.assert_array_equal(
        compute_understander_indices(
            base_index=9,
            memory_size=1,
            understander_memory_size=4,
            understander_sampling=sampling,
        ),
        [6, 7, 8, 9],
    )
    assert understander_sampling_indices(4, config=sampling)(9, 12) == [6, 7, 8, 9]


def _data_build_result(*, canonical_history_target_path_length_m):
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=object(),
        eval_dataset=None,
        norm_stats=None,
        canonical_history_target_path_length_m=(canonical_history_target_path_length_m),
    )


def test_resolved_canonical_history_contract_requires_an_actual_distance() -> None:
    assert resolved_canonical_history_target_path_length_m({"enabled": True, "target_path_length_m": 1.5}) == 1.5
    assert resolved_canonical_history_target_path_length_m(None) is None
    assert resolved_canonical_history_target_path_length_m({"enabled": False}) is None
    with pytest.raises(ValueError, match="must resolve target_path_length_m"):
        resolved_canonical_history_target_path_length_m({"enabled": True})


def test_mixed_trajectory_sources_require_one_canonical_history_contract() -> None:
    first = _data_build_result(canonical_history_target_path_length_m=1.5)
    same = _data_build_result(canonical_history_target_path_length_m=1.5)
    disabled = _data_build_result(canonical_history_target_path_length_m=None)

    assert merge_canonical_history_targets([first, same]) == 1.5
    assert merge_canonical_history_target_values([1.5, 1.5]) == 1.5
    with pytest.raises(ValueError, match="incompatible canonical history targets"):
        merge_canonical_history_targets([first, disabled])
    with pytest.raises(ValueError, match="incompatible canonical history targets"):
        merge_canonical_history_target_values([1.5, 2.0])


def _load(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    assert isinstance(value, dict)
    return value


def test_all_data_configs_use_only_adapter_and_semantic_source_options() -> None:
    paths = sorted((REPO_ROOT / "scripts/configs/data").glob("*.yaml"))
    assert paths
    source_count = 0
    for path in paths:
        raw = _load(path)
        assert "datasets" in raw and raw["datasets"], path
        assert "max_steps" not in raw, path
        assert "valid_action_dim" not in raw, path
        for source in raw["datasets"]:
            spec = validate_dataset_source(source)
            assert source["adapter"] == spec.name, path
            assert not RETIRED_SOURCE_FIELDS.intersection(source), path
            source_count += 1
        normalized, kind = normalize_dataset_config(raw)
        assert kind in {"trajectory", "vqa", "mixed"}
        assert all("execution" in source for source in normalized["datasets"])
    assert source_count > 0


@pytest.mark.parametrize("field", ["valid_action_dim", "effective_action_dim", "policy_action_dim", "actual_action_dim"])
@pytest.mark.parametrize("location", ["root", "source"])
def test_action_width_is_owned_by_the_adapter(field, location):
    source = {"adapter": "continuous_pose", "path": "unused"}
    config = {"action_horizon": 16, "datasets": [source]}
    assert resolve_valid_action_dim_from_config(config) == 4
    config_with_vqa = {**config, "datasets": [{"adapter": "vqa_jsonl", "path": "unused.jsonl"}]}
    assert resolve_valid_action_dim_from_config(config_with_vqa) is None
    if location == "root":
        config[field] = 8
    else:
        source[field] = 8

    assert validate_data_config(config).errors
    for parse in (normalize_dataset_config, resolve_valid_action_dim_from_config):
        with pytest.raises(ValueError, match=field):
            parse(config)


@pytest.mark.parametrize("field", ["_navigation_normalization", "_navigation_normalization_sources", "_navigation_selections"])
def test_a_source_config_cannot_supply_resolved_navigation_fields(tmp_path, field):
    config = {"action_horizon": 16, "datasets": [{"adapter": "continuous_pose", "path": "unused"}]}
    raw = {**config, field: {}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    assert any(issue.location == f"data.{field}" for issue in validate_data_config(raw).errors)
    with pytest.raises(ValueError, match=field):
        read_dataset_config(path)
    with pytest.raises(ValueError, match=field):
        normalize_dataset_config(raw)
    with pytest.raises(ValueError, match=field):
        with_resolved_navigation_config(raw, table={})


@pytest.mark.parametrize(
    "option, field",
    [
        ({"vqa": {"max_state_dim": 64}}, "max_state_dim"),
        ({"vqa": {"max_action_dim": 32}}, "max_action_dim"),
        ({"vqa": {"understander_frames": 2}}, "understander_frames"),
        ({"vqa": {"generator_frames": 8}}, "generator_frames"),
        ({"vqa": {"cache_dir": "cache"}}, "cache_dir"),
        ({"index_cache_dir": "cache"}, "index_cache_dir"),
    ],
)
def test_vqa_source_only_accepts_media_and_manifest_policy(option, field):
    config = {"action_horizon": 16, "datasets": [{"adapter": "vqa_jsonl", "path": "unused.jsonl"}], **option}
    assert any(issue.location.endswith(field) for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match=field):
        normalize_dataset_config(config)


@pytest.mark.parametrize("adapter,options,field", [
    ("droid", {"metadata": {"embodiment_tag": "oxe_droid"}}, "metadata"),
    ("continuous_pose", {"hist_action_horizon": 4}, "hist_action_horizon"),
    ("continuous_pose", {"include": "*.jsonl"}, "include"),
    ("vqa_jsonl", {"glob": "*.jsonl"}, "glob"),
    ("vqa_jsonl", {"key_action_horizon": 4}, "key_action_horizon"),
    ("continuous_pose", {"correction_only": True}, "correction_only"),
    ("manufacet_eef_action", {"require_all_episodes": False}, "require_all_episodes"),
])
def test_source_options_must_be_consumed_by_the_selected_adapter(adapter, options, field):
    config = {"action_horizon": 16, "datasets": [{"adapter": adapter, "path": "unused", **options}]}
    assert any(field in issue.message for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match=field):
        normalize_dataset_config(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("cot_source_key", "extra.cot2"),
        ("decel_zone_m", 0.0),
        ("default_instruction", "Follow the route."),
        ("step_index_path", "anchors.npz"),
        ("step_selection", "stop"),
    ],
)
def test_source_overrides_require_a_canonical_sharded_adapter(field, value):
    source = {"adapter": "continuous_pose", "path": "unused", field: value}
    config = {"action_horizon": 16, "datasets": [source]}
    assert not validate_data_config(config).errors
    normalized, _ = normalize_dataset_config(config)
    assert getattr(load_sharded_config(normalized).datasets[0], field) == value

    for adapter in ("enactive_n1", "joint_position_7d", "dagger_replay"):
        unrelated = {**config, "datasets": [{**source, "adapter": adapter}]}
        assert any(
            issue.code == "data.source" and adapter in issue.message and field in issue.message
            for issue in validate_data_config(unrelated).errors
        )
        with pytest.raises(ValueError, match=field):
            normalize_dataset_config(unrelated)


def test_cot_source_key_requires_a_canonical_sharded_source():
    field, value = "cot_source_key", "extra.cot2"
    sources = [{"adapter": "enactive_n1", "path": "unused"}, {"adapter": "vqa_jsonl", "path": "unused.jsonl"}]
    config = {"action_horizon": 16, "datasets": sources}
    assert not validate_data_config(config).errors

    with_option = {**config, field: value}
    assert any(issue.location == f"data.{field}" for issue in validate_data_config(with_option).errors)
    with pytest.raises(ValueError, match=rf"{field}.*canonical sharded"):
        normalize_dataset_config(with_option)

    sharded = {**with_option, "datasets": [*sources, {"adapter": "continuous_pose", "path": "unused-sharded"}]}
    assert not validate_data_config(sharded).errors
    normalized, kind = normalize_dataset_config(sharded)
    assert kind == "mixed"
    assert normalized[field] == value


@pytest.mark.parametrize("scope", ["root", "source"])
def test_data_configs_reject_retired_forward_keep_rate(scope):
    source = {"adapter": "continuous_pose", "path": "unused"}
    config = {"action_horizon": 16, "datasets": [source]}
    (config if scope == "root" else source)["forward_keep_rate"] = 1.0
    assert any("forward_keep_rate is retired" in issue.message for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match="forward_keep_rate is retired"):
        normalize_dataset_config(config)
    with pytest.raises(ValueError, match="forward_keep_rate is retired"):
        load_sharded_config(config)


@pytest.mark.parametrize("field,value", [("fallback", "front"), ("require_all_views", True)])
@pytest.mark.parametrize("multiview", [{}, {"missing_view_strategy": "omit"}, {"enabled": False}])
def test_multiview_rejects_retired_missing_view_aliases(field, value, multiview):
    config = {
        "action_horizon": 16,
        "understander_multiview": {**multiview, field: value},
        "datasets": [{"adapter": "continuous_pose", "path": "unused"}],
    }
    assert any(
        issue.location == "data.understander_multiview" and field in issue.message
        and "missing_view_strategy" in issue.message
        for issue in validate_data_config(config).errors
    )
    with pytest.raises(ValueError, match=rf"understander_multiview\.{field}.*missing_view_strategy"):
        normalize_dataset_config(config)


@pytest.mark.parametrize("group_by_length", [False, True])
@pytest.mark.parametrize("inherits_cot_key", [False, True])
def test_maximal_mixed_writer_emits_valid_data_config(tmp_path: Path, group_by_length, inherits_cot_key) -> None:
    for directory in (
        "datasets/DataEngine/astarM7_n/objectnav",
        "datasets/DataEngine/astarM7_n/vln",
        "datasets/InternData-N1/exp_all/source",
        "datasets/realworld_upload_datasets/go2-realworld",
        "datasets/VQA/processed",
    ):
        (tmp_path / directory).mkdir(parents=True)
    if inherits_cot_key:
        metadata = tmp_path / "datasets/DataEngine/astarM7_n/vln/meta"
        metadata.mkdir()
        (metadata / "modality.json").write_text(json.dumps({"extra": ["extra.cot2"]}), encoding="utf-8")
    output_path = tmp_path / "mixed.yaml"
    writer = REPO_ROOT / "tools/data/build_maximal_mixed_data_config.py"
    base = _load(REPO_ROOT / "scripts/configs/data/enactive__upload_all_vln_ce+ovon_cot2__h16.yaml")
    base["group_by_length"] = group_by_length
    base_config = tmp_path / "base.yaml"
    base_config.write_text(yaml.safe_dump(base), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(writer), "--base-config", str(base_config), "--output", str(output_path)],
        cwd=tmp_path,
        check=True,
    )
    config = read_dataset_config(output_path)
    report = validate_data_config(config, repo=tmp_path, strict_paths=True)
    assert not report.errors, report.errors
    normalized, kind = normalize_dataset_config(config)
    assert kind == "mixed"
    assert normalized["vqa"]["max_images"] == 10
    assert config.get("cot_source_key") == ("extra.cot2" if inherits_cot_key else None)
    assert config["batch_mixing"] is True
    assert config["group_by_length"] is group_by_length
    assert ("length_group_bucket_count" in config) is group_by_length


def test_vqa_configs_derive_prompt_image_count_without_a_single_image_switch() -> None:
    for path in sorted((REPO_ROOT / "scripts/configs/data").glob("*.yaml")):
        vqa = _load(path).get("vqa")
        if isinstance(vqa, dict):
            assert "single_image_prompt" not in vqa, path

    for relative_path in (
        "enactive/data/vqa.py",
        "enactive/training/sft/vla_collator.py",
        "tools/data/build_maximal_mixed_data_config.py",
    ):
        source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "single_image_prompt" not in source, relative_path


def test_vqa_manifest_preserves_all_real_prompt_images_before_padding(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_paths = []
    for index, value in enumerate((32, 96, 160)):
        path = image_dir / f"view_{index}.png"
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)
        image_paths.append(path.name)

    manifest = tmp_path / "samples.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "images": image_paths,
                "question": "Which views are provided?",
                "answer": "Three camera views.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = build_vqa_data(
        config={
            "understander_image_resolution": [8, 8],
            "vqa": {
                "image_roots": [str(image_dir)],
                "index_cache_dir": str(tmp_path / "cache"),
                "max_images": 4,
            },
            "datasets": [{"adapter": "vqa_jsonl", "path": str(manifest)}],
        },
        data_args=SimpleNamespace(understander_memory_size=4, memory_size=4),
        training_args=SimpleNamespace(seed=7),
        is_main_process=False,
    )

    sample = result.train_dataset[0]
    assert sample["vqa_prompt_image_count"] == 3
    assert "single_image_prompt" not in sample
    from enactive.core.common.decoded_images import DecodedImageSequence

    assert isinstance(sample["understander_images"], DecodedImageSequence)
    frames = sample["understander_images"].materialize(device=torch.device("cpu"))[0]
    assert tuple(frames.shape) == (4, 3, 8, 8)
    assert [int(frame[0, 0, 0]) for frame in frames] == [32, 32, 96, 160]


def test_cli_data_preset_paths_remain_stable_and_exist() -> None:
    payload = _load(REPO_ROOT / "cli/presets/data.yaml")
    presets = payload["entries"]
    assert presets["upload-all-h16"]["path"] == ("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml")
    assert presets["openpi-libero-h10"]["path"] == ("scripts/configs/data/openpi__libero__h10.yaml")
    assert payload["aliases"]["smoke-tiny"] == "smoke-tiny-h4"
    assert presets["smoke-tiny-h4"]["path"] == ("scripts/configs/data/smoke__tiny_navigation__h4.yaml")
    for item in presets.values():
        assert (REPO_ROOT / item["path"]).is_file()


def test_adapter_registry_is_the_single_source_routing_authority() -> None:
    adapters = set(list_dataset_adapters())
    assert {
        "enactive_ce",
        "habitat_discrete_pose",
        "libero_joint_action",
        "dagger_replay",
        "vqa_jsonl",
    } <= adapters
    habitat = get_dataset_adapter("habitat_discrete_pose")
    assert habitat.builder == "canonical_sharded"
    assert habitat.execution == "sharded"
    assert habitat.action_dim == 4
    assert habitat.targets == {"action", "high_policy_text"}
    assert get_dataset_adapter("dagger_replay").targets == {"action"}
    assert get_dataset_adapter("vqa_jsonl").kind == "vqa"


def test_public_data_config_documentation_tracks_registry() -> None:
    contract = (REPO_ROOT / "docs/data/configuration.md").read_text(encoding="utf-8")
    for adapter in list_dataset_adapters():
        assert f"`{adapter}`" in contract
    for required_contract in (
        "扁平文件",
        "datasets[].adapter",
        "datasets[].path",
        "sampling.mode: exhaustive",
        "sample_fraction",
        "num_train_epochs: 1",
        "max_steps: -1",
        "profile",
        "valid_action_dim",
        "warmup-trajectory-stats <preset-or-yaml>",
    ):
        assert required_contract in contract


def test_sharded_factory_consumes_adapter_and_exposes_optional_targets() -> None:
    parsed = load_sharded_config(
        {
            "datasets": [
                {
                    "adapter": "habitat_discrete_pose",
                    "path": "datasets/fixture",
                    "sample_fraction": 0.5,
                }
            ],
        }
    ).datasets[0]
    assert parsed.adapter == "habitat_discrete_pose"
    assert parsed.dataset_type == "HABITAT_POSE_ONLY"
    assert parsed.sample_fraction == 0.5

    exhaustive = load_sharded_config(
        {
            "sampling": {"mode": "exhaustive"},
            "datasets": [
                {
                    "adapter": "habitat_discrete_pose",
                    "path": "datasets/fixture",
                },
                {
                    "adapter": "continuous_pose",
                    "path": "datasets/continuous",
                },
            ],
        }
    )
    assert exhaustive.sampling_mode == "exhaustive"
    assert [source.sample_fraction for source in exhaustive.datasets] == [1.0, 1.0]

    config = _resolve_dataset_type_config(
        parsed,
        {
            "action_horizon": 16,
            "understander_memory_size": 10,
            "canonical_action": {"enabled": True, "target_path_length_m": 1.5},
        },
    )
    target_transform = next(
        transform for transform in config.train_transforms if isinstance(transform, HighPolicyTargetTransform)
    )
    sample = target_transform(
        {
            "instruction": json.dumps(
                {
                    "task": "Go to the kitchen",
                    "sub_tasks": [{"task": "Walk forward to the doorway", "range": [0, 4]}],
                }
            ),
            "cot": "source reasoning remains intact",
            "sample_meta": {"step_index": 0, "episode_length": 4},
        }
    )
    assert sample["instruction"] == "Go to the kitchen"
    assert sample["cot"] == "source reasoning remains intact"
    assert sample["training_targets"]["high_policy_text"].startswith("ENACTIVE_INSTRUCTION:")
    assert "HIGH_STATE:" in sample["training_targets"]["high_policy_text"]


def test_runtime_objectives_select_high_policy_without_changing_data_profile() -> None:
    data = _load(REPO_ROOT / "scripts/configs/data/enactive__high_policy_vln_ce_r2r__h16.yaml")
    runtime = _load(REPO_ROOT / "scripts/configs/runtime/vla__high_policy_qwen_native_lm_only.yaml")
    objectives = normalize_training_objectives(runtime["runtime"]["objectives"])
    assert objectives.action_weight == 0.0
    assert objectives.language_target == "high_policy_text"
    assert data["datasets"][0]["adapter"] == "habitat_discrete_pose"
    assert not validate_config_bundle(
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    ).errors

    dagger_data = _load(REPO_ROOT / "scripts/configs/data/enactive__vln_ce_r2r_plus_dagger_unseen__h16.yaml")
    report = validate_config_bundle(
        data_config=dagger_data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )
    assert any(issue.code == "runtime.objective_target" for issue in report.errors)


def test_retired_profile_and_supervision_dispatch_do_not_return() -> None:
    assert not (REPO_ROOT / "enactive/data/trajectory/profiles.py").exists()
    assert not (REPO_ROOT / "enactive/data/trajectory/sharded/supervision.py").exists()
    source = inspect.getsource(build_vla_data)
    assert "register_backend" not in source
    assert not [
        path
        for path in (REPO_ROOT / "enactive/data").rglob("*.py")
        if "HIGH_POLICY_VLN_CE" in path.read_text(encoding="utf-8")
    ]


def _encode_image(value: int) -> tuple[bytes, np.ndarray]:
    array = np.asarray(
        [
            [[value, 1, 2], [3, 4, 5]],
            [[6, 7, 8], [9, 10, 255]],
        ],
        dtype=np.uint8,
    )
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue(), array


def _write_openpi_fixture(root: Path) -> None:
    meta = root / "meta"
    data = root / "data/chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.0",
                "robot_type": "panda",
                "total_episodes": 2,
                "total_frames": 5,
                "total_tasks": 2,
                "total_videos": 0,
                "total_chunks": 1,
                "chunks_size": 1000,
                "fps": 10,
                "splits": {"train": "0:2"},
                "data_path": ("data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"),
                "video_path": ("videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"),
            }
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        '{"episode_index":0,"length":3}\n{"episode_index":1,"length":2}\n',
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        '{"task_index":0,"task":"task zero"}\n{"task_index":1,"task":"task one"}\n',
        encoding="utf-8",
    )
    (meta / "openpi_norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {"q01": [0.0] * 8, "q99": [1.0] * 8},
                    "actions": {"q01": [-1.0] * 7, "q99": [1.0] * 7},
                }
            }
        ),
        encoding="utf-8",
    )
    for episode, length in ((0, 3), (1, 2)):
        rows = []
        for frame in range(length):
            value = episode * 10 + frame
            base_bytes, _ = _encode_image(value)
            wrist_bytes, _ = _encode_image(value + 1)
            rows.append(
                {
                    "image": {"bytes": base_bytes, "path": None},
                    "wrist_image": {"bytes": wrist_bytes, "path": None},
                    "state": [float(value + dim) for dim in range(8)],
                    "actions": [float(value * 10 + dim) for dim in range(7)],
                    "task_index": episode,
                    "frame_index": frame,
                }
            )
        pq.write_table(
            pa.Table.from_pylist(rows),
            data / f"episode_{episode:06d}.parquet",
        )


def _openpi_build(root: Path, *, rank: int):
    config = _load(REPO_ROOT / "scripts/configs/data/openpi__libero__h10.yaml")
    config["datasets"][0].update(
        {
            "path": str(root),
            "norm_stats_path": str(root / "meta/openpi_norm_stats.json"),
            "require_all_episodes": True,
        }
    )
    training_args = SimpleNamespace(
        seed=42,
        output_dir=str(root / "output"),
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=2,
        process_index=rank,
    )
    data_args = SimpleNamespace(
        memory_size=None,
        understander_memory_size=None,
        group_by_vla_length=False,
    )
    return build_vla_data(
        config_path="unused.yaml",
        config_data=config,
        data_args=data_args,
        training_args=training_args,
        traj_repr="relative",
        resolved_inject_rel_pose_generator=False,
        world_size=2,
        rank=rank,
        is_main_process=False,
        inspect_sample=True,
    )


def test_openpi_build_rank_sharding_and_real_optimizer_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    root = tmp_path / "libero"
    _write_openpi_fixture(root)
    rank0 = _openpi_build(root, rank=0)
    rank1 = _openpi_build(root, rank=1)
    assert rank0.sample_contract == "libero_joint_physical_v1"
    assert len(rank0.train_dataset) == 5

    sample = rank0.train_dataset[2]
    _, expected_image = _encode_image(2)
    np.testing.assert_array_equal(sample["rgb_views"]["base"], expected_image)
    np.testing.assert_array_equal(
        sample["actions"],
        np.repeat(np.arange(20, 27, dtype=np.float32)[None, :], 10, axis=0),
    )
    assert list(iter(rank0.train_sampler)) == [4, 1]
    assert list(iter(rank1.train_sampler)) == [0, 3]

    training_args = TrainingArguments(
        output_dir=tmp_path / "train-output",
        report_to=[],
        use_cpu=True,
        max_steps=1,
        per_device_train_batch_size=1,
        dataloader_num_workers=0,
        disable_tqdm=True,
        remove_unused_columns=False,
    )

    def collate(samples: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "actions": torch.as_tensor(
                np.stack([item["actions"] for item in samples]),
                dtype=torch.float32,
            )
        }

    train_loader, _ = build_vla_dataloaders(
        vla_build=rank0,
        vla_collator=collate,
        training_args=training_args,
        train_drop_last=False,
    )

    class ActionScaleModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"loss": (self.scale * actions).square().mean()}

    model = ActionScaleModel()
    trainer = VLACoTrainer(
        model=model,
        args=training_args,
        train_dataloader=train_loader,
    )
    result = trainer.train()
    assert result.global_step == 1
    assert model.scale.item() < 1.0


def test_current_camera_physical_readers_do_not_invent_temporal_history():
    for adapter in ("joint_position", "libero_joint_action", "droid"):
        raw = {"datasets": [{"adapter": adapter, "path": "unused"}]}
        data_args = SimpleNamespace(visual_memory_config={"type": "native"}, understander_memory_size=3)
        assert resolve_visual_history_data_config(raw, data_args) == raw
        assert data_args.understander_memory_size == 3


def test_g1_frame_history_uses_model_sampler_and_preserves_two_frame_contract():
    from enactive.data.trajectory.map.data_configs.enactive_g1_data_config import G1ImageDelta

    delta = G1ImageDelta(understander_memory_size=2, understander_sampling={"mode": "frame_ebbinghaus", "k": 3.0})
    np.testing.assert_array_equal(delta.get_indices("video", "front", 9, 12)[:2], [0, 9])
    delta = G1ImageDelta(understander_memory_size=4, understander_sampling={"mode": "latest", "include_start": False})
    np.testing.assert_array_equal(delta.get_indices("video", "front", 9, 12)[:4], [6, 7, 8, 9])
