"""Bounded CPU integration of navigation sources, snapshots, and inference."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from transformers import BatchFeature

from enactive.core.common.navigation_normalization import NavigationNormalization, normalize_state
from enactive.data.trajectory.sharded.navigation_stats import prepare_task_statistics
from enactive.data.vla import build_vla_data, with_resolved_navigation_config
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization
from enactive.runtime.inference.navigation.normalization import NavigationNormalizers
from enactive.training.sft.navigation_normalization import resolve_training_normalization
from tools.ci.test_task_navigation_normalization import pair


def navigation_visual_memory():
    return {"type": "native", "history": {
        "num_frames": 2, "views": ["front"],
        "sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
    }}


def write_checkpoint(root, table, *, tasks=None, family="layerwise", contract="navigation"):
    from enactive.modeling.models.common.model_catalog import model_operator_spec
    from enactive.modeling.ops.config import operators_to_dicts

    root.mkdir(exist_ok=True)
    config = {"model_type": family}
    if family == "layerwise":
        config["generator_core"] = "action_flow"
    operators = model_operator_spec(family, config.get("generator_core")).default_operators()
    if operators:
        config["operators"] = operators_to_dicts(operators)
    (root / "config.json").write_text(json.dumps(config))
    manifest = {"schema": "checkpoint_manifest", "version": 1, "model_family": family,
                "metadata_file": "vla_metadata.json", "normalization_file": "normalization.json",
                "runtime": {"artifact_stage": "training", "online_policy_contract": contract,
                            "canonical_history_target_path_length_m": None,
                            "navigation_training_tasks": list(table.tasks if tasks is None else tasks), "action_horizon": 16}}
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    (root / "normalization.json").write_text(json.dumps(table.to_dict()))
    return manifest


@pytest.mark.parametrize("family", ["layerwise", "conditioned", "generator", "understander"])
@pytest.mark.parametrize("contract", [None, "navigation", "manipulation"])
def test_normalization_selection_uses_checkpoint_schema_for_every_model_family(tmp_path, family, contract):
    from enactive.runtime.inference.navigation.normalization import uses_task_normalization

    write_checkpoint(tmp_path, NavigationNormalization((("vln", pair()),)), family=family, contract=contract)
    assert uses_task_normalization(tmp_path)
    (tmp_path / "normalization.json").write_text(json.dumps(pair().to_dict()))
    assert not uses_task_normalization(tmp_path)


def test_language_only_source_does_not_request_navigation_statistics(tmp_path):
    from enactive.training.sft.navigation_normalization import training_navigation_tasks

    language = {"adapter": "vqa_jsonl", "path": "unused-language.jsonl"}
    config = {"action_horizon": 16, "datasets": [language, {
        "adapter": "continuous_pose", "path": "unused-tracking", "navigation_task": "tracking",
    }]}
    assert training_navigation_tasks(config) == ("tracking",)
    prepared = []

    def prepare(task):
        prepared.append(task)
        return pair(yaw=7, z=0), {}

    table = NavigationNormalization((("vln", pair()),))
    write_checkpoint(tmp_path, table)
    resolved, _ = resolve_training_normalization(config, checkpoint=tmp_path, prepare=prepare)
    assert prepared == ["tracking"] and resolved["vln"] == table["vln"]
    patched, _ = patch_eval_config_with_checkpoint_normalization(config, tmp_path)
    assert patched["datasets"][0] == language
    assert set(patched["_navigation_selections"]) == {"tracking"}
    assert patched["_navigation_selections"]["tracking"]["normalization_task"] == "vln"


def write_raw(root, *, flying=False):
    meta = root / "meta"
    meta.mkdir(parents=True)
    count = 6
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "robot_type": "drone", "total_episodes": 1,
        "total_frames": count, "fps": 10, "chunks_size": 1000,
        "data_path": "episode_{episode_index}.parquet", "video_path": "front.mp4",
        "features": {"video.front": {"dtype": "video"}},
    }))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": count}) + "\n")
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Follow the target"}) + "\n")
    poses = [[i * .2, .1 * i, .1 * i if flying else 0, 0, 0,
              np.sin(np.deg2rad(i * 2) / 2), np.cos(np.deg2rad(i * 2) / 2)] for i in range(count)]
    pd.DataFrame({"observation.state": poses, "task_index": [0] * count}).to_parquet(root / "episode_0.parquet")
    (root / "front.mp4").write_bytes(b"CPU fixture: video decoding is stubbed")
    return {"adapter": "continuous_pose", "navigation_task": "vln" if flying else "tracking", "path": str(root)}


def write_replay(root, task):
    root.mkdir(parents=True)
    image = root / "front.png"
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(image)
    path = root / "replay.jsonl"
    records = []
    for yaw in (-1., 1.):
        records.append({
            "schema": "enactive_dagger_v1", "image_path": str(image),
            "understander_image_paths": [str(image)], "understander_indices": [0],
            "understander_states_xyzyaw": [[0, 0, 0, 0]], "state_xyzyaw": [0, 0, 0, 0],
            "teacher_action_chunk": [[.1, 0, 0, yaw]] * 16,
            "intervene_flags": [True] * 16, "loss_weights": [1.] * 16,
        })
    path.write_text("".join(json.dumps(rec) + "\n" for rec in records))
    return {"adapter": "dagger_replay", "navigation_task": task, "path": str(path)}


def build(config, root, *, eval_mode=False):
    return build_vla_data(
        config_path=str(root / "data.yaml"), config_data=config,
        data_args=SimpleNamespace(memory_size=8, visual_memory_config=navigation_visual_memory(),
                                  group_by_vla_length=False),
        training_args=SimpleNamespace(seed=42, output_dir=str(root / "output"), per_device_train_batch_size=1,
                                      eval_strategy="no", world_size=1, process_index=0),
        traj_repr="step_delta", resolved_inject_rel_pose_generator=False,
        world_size=1, rank=0, is_main_process=False, eval_mode=eval_mode, inspect_sample=False,
    )


@pytest.mark.parametrize("model_dim,horizon,error", [
    (32, 16, None), (4, 16, None), (32, 8, "H16"), (2, 16, "exceeds"),
])
def test_training_entry_separates_model_width_from_navigation_dimensions(
    tmp_path, monkeypatch, model_dim, horizon, error,
):
    import yaml
    from enactive.training.sft import train_builder, navigation_normalization
    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments

    checkpoint = tmp_path / "checkpoint"
    table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7, z=0))))
    write_checkpoint(checkpoint, table)
    config = {"action_horizon": horizon,
              "trajectory_representation": "step_delta", "datasets": [
                  {"adapter": "dagger_replay", "navigation_task": task,
                   "path": "unused.jsonl"}
                  for task in ("vln", "tracking")
              ]}
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(config))
    for name in ("sync_prompt_image_slots", "normalize_adarms_layout_arg"):
        monkeypatch.setattr(train_builder, name, lambda *a, **k: None)
    for name in ("build_geometry_memory_config", "build_cognitive_map_config",
                 "build_generator_overrides"):
        monkeypatch.setattr(train_builder, name, lambda *a, **k: {})
    monkeypatch.setattr(train_builder, "load_prompt_adapter", lambda _: SimpleNamespace(
        allow_goal_text_labels=False, allow_prompt_only_branch_training=False, uses_action_tokenizer=False, select_context_mix=lambda s: s,
    ))
    resolved = []
    prepare = navigation_normalization.prepare_navigation_training_config

    def capture(*args, **kwargs):
        result = prepare(*args, **kwargs)
        resolved.append(result["_navigation_normalization"])
        return result

    class ReachedModelLoad(Exception):
        pass

    def load_model(path, **kwargs):
        assert path == checkpoint
        assert resolved == [table.to_dict()]
        assert kwargs["model_args"].action_dim == model_dim
        assert kwargs["action_horizon"] == horizon
        raise ReachedModelLoad

    monkeypatch.setattr(navigation_normalization, "prepare_navigation_training_config", capture)
    monkeypatch.setattr(train_builder, "load_enactive_checkpoint_model", load_model)
    with pytest.raises(ValueError if error else ReachedModelLoad, match=error):
        train_builder._build_conditioned_vla_session(
            ModelArguments(action_dim=model_dim, inject_rel_pose_generator=False,
                           visual_memory=navigation_visual_memory()),
            SimpleNamespace(prompt_path="unused.py", vla_dataset_config_path=str(data_yaml)),
            TrainingRuntimeArguments(objectives={"action": 1.}, online_policy_contract="navigation",
                                     tune_vlm=False, context_mix="none=1.0"),
            SimpleNamespace(output_dir=str(tmp_path / "output"), resume_from_checkpoint=None),
            SimpleNamespace(torch_dtype=torch.float32, world_size=1, rank=0, is_main_process=False),
            model_type="layerwise", model_path=checkpoint,
        )
    if error:
        assert not resolved


def test_raw_replay_auto_stats_builder_and_cache(tmp_path, monkeypatch):
    from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeData, LeRobotEpisodeLoader
    raw_vln = write_raw(tmp_path / "vln", flying=True)
    raw_tracking = write_raw(tmp_path / "tracking")
    replay = write_replay(tmp_path / "replay", "tracking")
    config = {"action_horizon": 16, "traj_align_length_m": 1.5, "shard_size": 8,
              "datasets": [raw_vln, raw_tracking, replay], "shuffle": False}
    table, _ = resolve_training_normalization(config, checkpoint=None, prepare=lambda task: prepare_task_statistics(
        config, task, cache_dir=tmp_path / "cache", workers=1,
    ))
    assert table["tracking"].state_min[2] == table["tracking"].state_max[2] == 0
    assert table["vln"].state_max[2] > 0
    reordered = {**config, "datasets": [replay, raw_tracking, {**raw_tracking, "step_selection": "stop", "sample_fraction": .5}, raw_vln]}
    with monkeypatch.context() as patch:
        patch.setattr(LeRobotEpisodeLoader, "load_episode", lambda *a, **k: pytest.fail("cache hit read raw records"))
        patch.setattr("enactive.data.dagger.dataset.iter_dagger_records", lambda *a, **k: pytest.fail("cache hit read replay records"))
        cached, audit = prepare_task_statistics(reordered, "tracking", cache_dir=tmp_path / "cache", workers=1)
    assert cached == table["tracking"]
    assert len(audit["datasets"]) == 2
    monkeypatch.setattr(LeRobotEpisodeData, "_get_video", lambda self, key, indices: np.zeros((len(indices), 6, 8, 3), dtype=np.uint8))
    result = build(with_resolved_navigation_config(config, table=table.to_dict()), tmp_path)
    assert result.checkpoint_norm_stats == table.to_dict()
    assert result.navigation_training_tasks == ("tracking", "vln")
    from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
    from enactive.data.common.metadata import build_vla_metadata
    metadata = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(vla_build=result), model_family="layerwise",
        navigation_training_tasks=result.navigation_training_tasks,
        reduce_action_horizon_stats=result.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=result.canonical_history_target_path_length_m,
        canonical_sampling_rule=result.canonical_sampling_rule,
        data_args=SimpleNamespace(action_horizon=16, valid_action_dim=4,
                                  visual_memory_config=navigation_visual_memory()),
    )
    assert metadata["manifest"]["runtime"]["navigation_training_tasks"] == ["tracking", "vln"]
    assert "drone" not in metadata["metadata"]
    samples = list(result.train_dataset)
    assert len(samples) == 14
    by_task = {"vln": [], "tracking": []}
    for sample in samples:
        ai = sample["action_input"]
        task = ai["navigation_task"][0]
        by_task[task].append(sample)
        assert ai["normalization_task"] == [task]
        assert ai["state"].shape[-1] == 64
        assert ai["action"].shape[-2:] == (16, 32)
        assert torch.count_nonzero(ai["state"][..., 4:]) == 0
        assert torch.count_nonzero(ai["action"][..., 4:]) == 0
        assert torch.count_nonzero(ai["action_mask"][..., 4:]) == 0
        if task == "tracking":
            assert float(ai["state"][0, 0, 2]) == 0
    assert all(by_task.values())
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    collator = object.__new__(VLACoTrainDataCollator)
    collator.consume_generator_images = False
    collator.current_view_names = ()
    collator.target_dtype = torch.float32
    collator.enable_geometry_memory = False
    collator.action_targets_enabled = True
    collator.set_navigation_normalization(table.to_dict())
    selected = [by_task["tracking"][0], by_task["vln"][0]]
    vqa = {**selected[0], "lm_only": True}
    del vqa["action_input"]
    batch, _ = collator._collate_sample_tensors(collator._with_language_only_action_inputs([*selected, vqa]))
    assert batch["action_input"]["navigation_task"] == ["tracking", "vln", None]
    assert batch["action_input"]["normalization_task"] == ["tracking", "vln", None]


@pytest.mark.parametrize("task", ["vln", "tracking"])
def test_replay_only_eval_ignores_training_paths_and_uses_zero_shot_source(tmp_path, task):
    table = NavigationNormalization((("vln", pair()),))
    root = tmp_path / "checkpoint"
    write_checkpoint(root, table, tasks=("vln",))
    config = {"action_horizon": 16, "datasets": [write_replay(tmp_path / "replay", task)],
              "navigation_normalization": {"stats_paths": {task: "/missing/training-stats.json"}}}
    patched, source = patch_eval_config_with_checkpoint_normalization(config, root)
    assert source == str(root / "normalization.json")
    result = build(patched, tmp_path)
    ai = result.train_dataset[0]["action_input"]
    assert ai["navigation_task"] == [task]
    assert ai["normalization_task"] == ["vln"]
    normalizer = NavigationNormalizers(root).for_task(task)
    online_state = normalizer.normalize_action_input(BatchFeature({"state": torch.zeros(1, 1, 64)}))["state"]
    torch.testing.assert_close(ai["state"], online_state)
    expected = torch.tensor([.1, 0, 0, -1.], dtype=torch.float64).expand(16, 4)
    decoded = normalizer.denormalize_action_pred(ai["action"][0, :, :4])
    assert torch.allclose(decoded.abs(), expected.abs(), atol=2e-5)
    tracking = NavigationNormalization((("tracking", pair(yaw=7, z=0)),))
    override = tmp_path / "external.json"
    override.write_text(json.dumps(tracking.to_dict()))
    patched, _ = patch_eval_config_with_checkpoint_normalization(config, root, normalization_path=str(override))
    assert patched["_navigation_selections"][task]["normalization_task"] == "tracking"
    with pytest.raises(FileNotFoundError):
        patch_eval_config_with_checkpoint_normalization(config, root, normalization_path="/missing/eval-stats.json")


@pytest.mark.parametrize("manifest", [False, True])
def test_explicit_task_table_opts_in_an_ordinary_checkpoint(tmp_path, manifest):
    root = tmp_path / "ordinary"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "layerwise", "generator_core": "action_flow"}))
    if manifest:
        (root / "checkpoint_manifest.json").write_text(json.dumps({"normalization_file": "normalization.json"}))
        (root / "normalization.json").write_text(json.dumps(pair().to_dict()))
    override = tmp_path / "task-table.json"
    override.write_text(json.dumps(NavigationNormalization((("vln", pair(yaw=7)),)).to_dict()))
    config = {"action_horizon": 16, "datasets": [write_replay(tmp_path / "replay", "objectnav")]}
    patched, source = patch_eval_config_with_checkpoint_normalization(
        config, root, normalization_path=str(override), normalization_task="vln",
    )
    assert source == str(override)
    selection = patched["_navigation_selections"]["objectnav"]
    assert selection["normalization_task"] == "vln"
    assert selection["source"] == "file"
    row = build(patched, tmp_path).train_dataset[0]["action_input"]
    online = NavigationNormalizers(root, normalization_path=override, normalization_task="vln").for_task("objectnav")
    decoded = online.denormalize_action_pred(row["action"][0, :, :4])
    torch.testing.assert_close(decoded[:, 3].abs(), torch.ones(16, dtype=torch.float64))
    with pytest.raises(ValueError, match="normalization_path"):
        patch_eval_config_with_checkpoint_normalization(config, root, normalization_task="vln")
    override.write_text(json.dumps(pair().to_dict()))
    with pytest.raises(ValueError, match="schema"):
        patch_eval_config_with_checkpoint_normalization(config, root, normalization_path=str(override))


def test_checkpoint_save_export_and_explicit_training_override(tmp_path):
    from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import CHECKPOINT_MANIFEST_SCHEMA, CHECKPOINT_MANIFEST_VERSION
    table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7, z=0))))
    root = tmp_path / "checkpoint"
    manifest = write_checkpoint(root, table)
    manifest.update(schema=CHECKPOINT_MANIFEST_SCHEMA, version=CHECKPOINT_MANIFEST_VERSION)
    save_vla_checkpoint_metadata(root, metadata_payload={}, manifest_payload=manifest, normalization_payload=table.to_dict())
    assert NavigationNormalizers(root).table == table
    exported = tmp_path / "export"
    exported.mkdir()
    (exported / "config.json").write_text((root / "config.json").read_text())
    write_policy_export_contract(exported, artifact_stage="converted_policy", action_horizon=16,
                                 runtime={**manifest["runtime"], "artifact_stage": "converted_policy"},
                                 normalization_payload=table.to_dict())
    assert NavigationNormalizers(exported).table == table
    replacement = NavigationNormalization((("tracking", pair(yaw=3, z=1)),))
    external = tmp_path / "override.json"
    external.write_text(json.dumps(replacement.to_dict()))
    config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": "tracking"}],
              "navigation_normalization": {"stats_paths": {"tracking": str(external)}}}
    result, _ = resolve_training_normalization(config, checkpoint=root, prepare=lambda _: pytest.fail("override recomputed"))
    assert result["vln"] == table["vln"] and result["tracking"] == replacement["tracking"]
    config["datasets"].append({"adapter": "dagger_replay", "navigation_task": "vln"})
    manifest["runtime"]["navigation_training_tasks"] = ["tracking"]
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Resume"):
        resolve_training_normalization(config, checkpoint=root, resume=True, prepare=lambda _: pytest.fail("resume computed"))


def test_mixed_batch_inverse_history_and_rtc_do_not_mutate_model(tmp_path):
    from enactive.modeling.models.common.enactive_base import EnactiveBase
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7, z=0))))
    write_checkpoint(tmp_path, table)
    registry = NavigationNormalizers(tmp_path)
    batch = registry.for_batch(["tracking", "vln"])
    physical = torch.tensor([[[.1, -.2, 0, -1.24521935]]] * 2)
    normalized = torch.stack([torch.from_numpy(batch.for_index(i).normalize_action_prefix(physical[i])) for i in range(2)])
    torch.testing.assert_close(batch.denormalize_action_pred(normalized), physical.double(), atol=2e-5, rtol=0)
    captures = []
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 1)
    action_tokenizer = SimpleNamespace(special_token_names=["one"], delimiter_names={"hist_start": "s", "hist_end": "e"},
                                       encode_hist=lambda value: captures.append(value.clone()) or [0])
    model = SimpleNamespace(get_action_tokenizer=lambda: action_tokenizer,
                            understander_processor=SimpleNamespace(tokenizer=tokenizer), generator=None)
    EnactiveBase._history_action_token_ids(model, physical, batch.history_action_bounds)
    collator = object.__new__(VLACoTrainDataCollator)
    collator.set_navigation_normalization(table.to_dict())
    for index, task in enumerate(("tracking", "vln")):
        torch.testing.assert_close(captures[index], collator._normalize_past_actions(physical[index], task))
    assert model.generator is None and registry.table == table
    # Selecting a second request cannot alter a normalizer already held by the first.
    held = registry.for_task("tracking")
    registry.for_task("vln")
    assert held.selection.stats == table["tracking"]


def test_nonzero_constant_and_negative_upper_quantile(tmp_path):
    from enactive.core.common.navigation_normalization import NavigationStats, normalize_action, denormalize_action
    stats = NavigationStats.from_dict({"state": {"min": [0, 0, 5, 0], "max": [1, 1, 5, 1]},
                                      "action": {"q01": [-2] * 4, "q99": [-1] * 4}})
    assert normalize_state(np.array([0., 0., 5., 0.]), stats.state_min, stats.state_max)[2] == 0
    physical = torch.full((1, 4), -1.5)
    torch.testing.assert_close(denormalize_action(normalize_action(physical, stats.action_q01, stats.action_q99),
                                                stats.action_q01, stats.action_q99), physical, atol=2e-5, rtol=0)
    from enactive.data.trajectory.sharded.transforms.base import NormalizeTransform
    transform = NormalizeTransform(["state", "action"], mode={"state": "min_max", "action": "q99"})
    transform.set_metadata({"navigation_normalization": NavigationNormalization((("tracking", stats),)).to_dict(),
                            "norm_stats": stats.data_statistics()})
    source = {"state": np.array([0., 0., 5., 0.]), "action": physical.numpy()}
    encoded = transform(copy.deepcopy(source))
    for key in source:
        np.testing.assert_allclose(transform.denormalize(key, encoded[key]), source[key], atol=2e-5, rtol=0)


def test_nine_navigation_templates_validate():
    import yaml
    from enactive.core.config.environment import expand_config_environment
    from enactive.core.config.validation import validate_data_config
    root = Path(__file__).resolve().parents[2] / "scripts/configs/data"
    stems = ["upload_125cm_30deg_vln_ce_pose_only", "upload_camera_vln_ce_pose_only", "upload_all_vln_ce",
             "vln_ce_r2r_plus_dagger_all", "vln_ce_r2r_plus_dagger_unseen", "habitat_r2r_dagger_only",
             "tracking_raw", "tracking_raw_plus_dagger", "vln_tracking"]
    for stem in stems:
        cfg = expand_config_environment(yaml.safe_load((root / f"enactive__{stem}__h16.yaml").read_text()))
        report = validate_data_config(cfg, strict_paths=False)
        assert report.ok, (stem, report.errors)


def test_replay_warmup_publishes_complete_pairs_and_reuses_cache(tmp_path, monkeypatch):
    from enactive.data.trajectory.sharded.builder import ensure_sharded_trajectory_norm_stats_for_config
    from enactive.data.trajectory.sharded.norm_audit import write_enactive_norm_stats_audit
    config = {"action_horizon": 16, "datasets": [write_replay(tmp_path / "vln", "vln"), write_replay(tmp_path / "tracking", "tracking")]}
    audit = ensure_sharded_trajectory_norm_stats_for_config(config, cache_dir=tmp_path / "cache", expected_datasets=2)
    assert audit["counts"]["computed"] == 2
    summary = write_enactive_norm_stats_audit(audit, tmp_path / "audit")
    assert NavigationNormalization.load(tmp_path / "audit/normalization.json").to_dict() == audit["normalization"]
    assert summary["counts"]["datasets"] == 2
    monkeypatch.setattr("enactive.data.dagger.dataset.iter_dagger_records", lambda *a, **k: pytest.fail("warm cache read records"))
    cached = ensure_sharded_trajectory_norm_stats_for_config(config, cache_dir=tmp_path / "cache")
    assert cached["counts"]["existing"] == 2
    with pytest.raises(ValueError, match="H16"):
        ensure_sharded_trajectory_norm_stats_for_config(config, action_horizon=8, cache_dir=tmp_path / "cache")


def test_replay_task_stats_cache_tracks_content_across_republish_and_move(tmp_path, monkeypatch):
    replay = write_replay(tmp_path / "replay", "tracking")
    config = {"datasets": [replay]}
    cache = tmp_path / "cache"
    original, audit = prepare_task_statistics(config, "tracking", cache_dir=cache, workers=1)
    first = audit["datasets"][0]
    assert first["status"] == "computed"

    path = Path(replay["path"])
    original_stat = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_bytes(path.read_bytes().replace(b"[0.1, 0, 0, 1.0]", b"[0.1, 0, 0, 3.0]"))
    os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == original_stat.st_size
    assert path.stat().st_mtime_ns == original_stat.st_mtime_ns

    updated, audit = prepare_task_statistics(config, "tracking", cache_dir=cache, workers=1)
    cold, _ = prepare_task_statistics(config, "tracking", cache_dir=tmp_path / "cold", workers=1)
    assert cold != original
    assert updated == cold
    revised = audit["datasets"][0]
    assert revised["status"] == "computed"
    assert revised["norm_stats_path"] != first["norm_stats_path"]

    moved_path = path.parent.rename(tmp_path / "moved") / path.name
    replay["path"] = str(moved_path)
    monkeypatch.setattr(
        "enactive.data.dagger.dataset.iter_dagger_records",
        lambda *args, **kwargs: pytest.fail("relocated cache hit read replay records"),
    )
    moved, audit = prepare_task_statistics(config, "tracking", cache_dir=cache, workers=1)
    assert moved == cold
    assert audit["datasets"] == [{**revised, "dataset_path": str(moved_path), "status": "existing"}]


def test_replay_task_stats_do_not_cache_a_republication_during_scan(tmp_path, monkeypatch):
    from enactive.data.dagger import dataset as dagger_dataset

    config = {"datasets": [write_replay(tmp_path / "replay", "tracking")]}
    cache = tmp_path / "cache"
    scan = dagger_dataset.iter_dagger_records

    def republish(path, **kwargs):
        replacement = path.with_suffix(".new")
        replacement.write_bytes(path.read_bytes().replace(b"[0.1, 0, 0, 1.0]", b"[0.1, 0, 0, 3.0]"))
        replacement.replace(path)
        return scan(path, **kwargs)

    monkeypatch.setattr(dagger_dataset, "iter_dagger_records", republish)
    with pytest.raises(RuntimeError, match="DAgger replay changed while preparing navigation statistics"):
        prepare_task_statistics(config, "tracking", cache_dir=cache, workers=1)
    assert not list(cache.glob("navigation_replay/*.json"))


def _distributed_resolve_worker(rank, root_string):
    import torch.distributed as dist
    from enactive.training.sft.navigation_normalization import prepare_navigation_training_config
    root = Path(root_string)
    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2)
    try:
        config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": "tracking"}],
                  "navigation_normalization": {"stats_paths": {"tracking": str(root / ("external.json" if rank == 0 else "not-on-this-node.json"))}}}
        resolved = prepare_navigation_training_config(config, checkpoint=root / "checkpoint", resume=False,
                                                       rank=rank, world_size=2, output_dir=root / f"output-{rank}")
        (root / f"rank-{rank}.json").write_text(json.dumps(resolved["_navigation_normalization"]))
    finally:
        dist.destroy_process_group()


def test_distributed_resolution_broadcasts_snapshot_without_shared_external_files(tmp_path):
    import torch.multiprocessing as mp
    inherited = NavigationNormalization((("vln", pair()),))
    write_checkpoint(tmp_path / "checkpoint", inherited, tasks=("vln",))
    override = NavigationNormalization((("tracking", pair(yaw=7, z=0)),))
    (tmp_path / "external.json").write_text(json.dumps(override.to_dict()))
    mp.spawn(_distributed_resolve_worker, args=(str(tmp_path),), nprocs=2, join=True)
    first = NavigationNormalization.load(tmp_path / "rank-0.json")
    assert first == NavigationNormalization.load(tmp_path / "rank-1.json")
    assert first["vln"] == inherited["vln"] and first["tracking"] == override["tracking"]


@pytest.mark.parametrize("family", ["layerwise", "conditioned", "generator", "understander"])
def test_actual_task_resume_checkpoint_is_bound_before_every_builder(tmp_path, monkeypatch, family):
    from enactive.training.sft import train_builder
    checkpoint = tmp_path / "checkpoint"
    write_checkpoint(checkpoint, NavigationNormalization((("vln", pair()),)), family=family)
    model_args = SimpleNamespace(model_type=family)
    training_args = SimpleNamespace(seed=42, output_dir=str(tmp_path / "output"), resume_from_checkpoint=True)
    monkeypatch.setattr(train_builder, "_resume_checkpoint", lambda _: checkpoint)
    monkeypatch.setattr(train_builder, "remove_training_completion_record", lambda _: None)

    class BuilderReached(Exception):
        pass

    def capture(*args, **kwargs):
        assert not hasattr(model_args, "model_name_or_path")
        assert training_args.resume_from_checkpoint == str(checkpoint)
        raise BuilderReached

    monkeypatch.setattr(train_builder, "build_enactive_trainer", capture)
    with pytest.raises(BuilderReached):
        train_builder.run_enactive_training(model_args, SimpleNamespace(), SimpleNamespace(), training_args, SimpleNamespace())


@pytest.mark.parametrize("task_normalization", [False, True])
def test_open_loop_batch_history_keeps_task_normalization_request_local(tmp_path, task_normalization):
    from enactive.evaluation.open_loop.batch import run_batch_inference
    table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7, z=0))))
    write_checkpoint(tmp_path, table)
    normalizer = NavigationNormalizers(tmp_path) if task_normalization else object()
    captured = {}

    def condition(**kwargs):
        captured.update(kwargs)
        return {"understander_condition": None}

    def get_action(**kwargs):
        captured.update(kwargs)
        return {"action_pred": torch.zeros(2, 16, 4)}

    model = SimpleNamespace(build_understander_condition=condition, get_action=get_action,
                            get_action_tokenizer=lambda: object(),
                            generate_policy_action=lambda **kwargs: {"action_pred": torch.zeros(2, 16, 4)})
    rt = SimpleNamespace(model=model, processor=None, device="cpu", normalizer=normalizer,
                         logger=None, inject_rel_pose_generator=False, generator_prompt_only=False, infer_generate=False)
    history = torch.ones(2, 8, 4)
    inf = run_batch_inference(
        rt, {}, None,
        {"generator_images": torch.zeros(2, 3, 4, 4), "action_input": {
            "navigation_task": ["vln", "tracking"], "normalization_task": ["vln", "tracking"], "past_actions": history}},
        SimpleNamespace(gt_goal_strs=["goal", "goal"]),
        {"input_ids": torch.zeros(2, 1, dtype=torch.long), "attention_mask": torch.ones(2, 1)}, {},
        SimpleNamespace(geometry_memory_enabled=False, cognitive_map_enabled=False), 2,
        num_inference_steps=1, action_dim=4,
    )
    assert inf.action_pred_full.shape == (2, 16, 4)
    if task_normalization:
        torch.testing.assert_close(captured["past_actions"], history)
        bounds = captured["normalizer"].history_action_bounds
        np.testing.assert_allclose(np.asarray(bounds[0])[:, 0], [table[t].action_q01 for t in ("vln", "tracking")])
    else:
        torch.testing.assert_close(captured["past_actions"], history)
        assert captured["normalizer"] is normalizer


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inference_does_not_quantize_physical_action_bounds(tmp_path, dtype):
    from enactive.core.common.navigation_normalization import NavigationStats
    stats = NavigationStats.from_dict({
        "state": {"min": [0] * 4, "max": [1] * 4},
        "action": {"q01": [-1, -1, 0, -105.048004], "q99": [1, 1, 0, 104.975990]},
    })
    write_checkpoint(tmp_path, NavigationNormalization((("vln", stats),)))
    normalizer = NavigationNormalizers(tmp_path).for_task("vln")
    encoded = torch.tensor([[[-1.] * 4, [0.] * 4, [1.] * 4]], dtype=dtype)
    physical = normalizer.denormalize_action_pred(encoded)
    expected = torch.tensor([stats.action_q01, [(lo + hi) / 2 for lo, hi in zip(stats.action_q01, stats.action_q99)],
                             stats.action_q99], dtype=torch.float64)[None]
    torch.testing.assert_close(physical, expected, atol=1e-10, rtol=0)
