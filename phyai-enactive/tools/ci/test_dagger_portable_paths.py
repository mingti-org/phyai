from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cli.app import run
from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.dataset import DaggerRecordIndex
from enactive.data.dagger.record_io import append_record, iter_records, relative_record, resolve_record
from enactive.data.dagger.replay import inspect_records, merge_records
from enactive.data.dagger.schema import DaggerConfig, DaggerModelFeatures, DaggerPolicyOutput, DaggerRolloutMetrics
from enactive.data.vla import build_vla_data
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorObservation


@pytest.mark.parametrize("layout", ["g8/node0/workers/gpu_0", "g32/node1/workers/run-b/gpu_7/server_1"])
def test_collection_views_merge_and_move(tmp_path, monkeypatch, layout):
    root = tmp_path / "collection"
    session = root / "shards" / layout / "dagger_samples/sessions/session-a"
    episode = session / "episode-1"
    frames = episode / "frames/frame_00000000"
    frames.mkdir(parents=True)
    views = {}
    for index, view in enumerate(("front", "left", "right", "rear")):
        image = frames / f"{view}.png"
        Image.new("RGB", (8, 6), (index * 40, 10, 20)).save(image)
        views[view] = str(image)
    record = {
        "schema": "enactive_dagger_v1", "episode_id": "episode-1", "step_id": 0,
        "image_path": views["front"], "current_view_image_paths": views,
        "understander_image_paths": [views["front"]] * 3,
        "episode_sample_path": str(episode / "samples.jsonl"),
        "teacher_action_chunk": [[0.25, 0, 0, 0]], "teacher_actions_discrete": [1],
        "loss_weights": [1], "correction_weight": 1, "failure_type": "test",
        "model_path": "/audit/unchanged/checkpoint", "prompt_path": "/audit/prompt.py",
    }
    DaggerCollector._publish_record(record, DaggerConfig(output_dir=session, dataset_format="both"))
    indexes = [episode / "samples.jsonl", session / "all_samples.jsonl", session / "records/all_samples.jsonl"]
    for execution in ("map", "sharded"):
        view_root = session / "formats" / execution
        indexes.append(view_root / "data/samples.jsonl")
        meta_file = view_root / "meta/info.json"
        meta = json.loads(meta_file.read_text())
        assert meta["schema"] == "enactive_dagger_dataset_view_v1"
        assert (meta_file.parent / meta["source_records"]).resolve() == session / "all_samples.jsonl"
    for index in indexes:
        disk = json.loads(index.read_text())
        assert not Path(disk["image_path"]).is_absolute()
        decoded = next(iter_records(index))
        assert decoded["current_view_image_paths"] == views
        assert decoded["understander_image_paths"] == [views["front"]] * 3
        assert Path(decoded.get("source_record", record["episode_sample_path"])).is_file()

    # The same record at different index depths must still deduplicate.
    node_index = root / "shards/node-merged/dagger_samples/all_samples.jsonl"
    assert merge_records(indexes[:3], node_index)["kept"] == 1
    top_index = root / "dagger_samples/all_samples.relative.jsonl"
    assert merge_records([node_index, session / "all_samples.jsonl"], top_index)["kept"] == 1
    assert DaggerRecordIndex(top_index)[0]["model_path"] == record["model_path"]
    before = DaggerRecordIndex(top_index)[0]
    pixels = {view: np.asarray(Image.open(path)) for view, path in before["current_view_image_paths"].items()}

    moved = tmp_path / "different-server/renamed-collection"
    moved.parent.mkdir()
    shutil.move(str(root), moved)
    monkeypatch.chdir(tmp_path.parent)
    relocated = moved / top_index.relative_to(root)
    after = DaggerRecordIndex(relocated)[0]
    assert inspect_records(relocated).missing_images == 0
    assert inspect_records(relocated).missing_understander_images == 0
    for view, path in after["current_view_image_paths"].items():
        np.testing.assert_array_equal(np.asarray(Image.open(path)), pixels[view])
    assert after["understander_image_paths"] == [after["image_path"]] * 3
    assert after["schema"] == before["schema"] == "enactive_dagger_v1"

    Path(after["current_view_image_paths"]["rear"]).unlink()
    assert inspect_records(relocated).missing_images == 1
    assert inspect_records(relocated, check_images=False).missing_images == 0
    Path(after["image_path"]).unlink()
    inspection = inspect_records(relocated)
    assert inspection.missing_images == 2
    assert inspection.missing_understander_images == 3


def test_resource_transform_is_non_mutating_and_round_trips(tmp_path):
    index = tmp_path / "indexes/replay.jsonl"
    index.parent.mkdir()
    record = {"image_path": str(tmp_path / "frames/image.png"), "schema": "enactive_dagger_v1",
              "understander_image_paths": [], "model_path": "/audit/model", "episode_sample_path": None}
    disk = relative_record(record, index)
    assert disk["image_path"] == "../frames/image.png"
    assert record["image_path"].startswith(str(tmp_path))
    assert resolve_record(disk, index) == record
    append_record(index, record)
    assert list(iter_records(index)) == [record]


def test_merge_rerun_uses_new_collection_rows_and_loads_paired_training_frames(tmp_path, monkeypatch, capsys):
    source = tmp_path / "capture" / "dagger_samples"
    collector = DaggerCollector(DaggerConfig(
        enabled=True, output_dir=source, action_horizon=2, near_goal_m=0.1,
        trajectory_representation="step_delta",
    ))
    frames = [np.full((4, 6, 3), pixel, dtype=np.uint8) for pixel in (32, 192)]
    states = np.array([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    actions = np.zeros((2, 4), dtype=np.float32)
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def collect(step_id):
        rgb, state = frames[step_id], states[step_id]
        instruction = f"fixture step {step_id}"
        result = collector.observe(
            simulator_obs=SimulatorObservation(
                rgb=rgb, state_xyzyaw=state, instruction=instruction, step_id=step_id,
                episode_id="episode-1", scene_id="fixture",
                raw={"metrics": {"reference_path_gps": [[0, 0], [2, 0]], "distance_to_goal": 2 - step_id}},
            ),
            policy_output=DaggerPolicyOutput(actions_discrete=[1], action_chunk=actions),
            model_features=DaggerModelFeatures(
                debug_base_dir=tmp_path, raw_rgb_np=rgb, current_view_rgbs=dict.fromkeys(NAVIGATION_RGB_VIEWS, rgb),
                current_frame_index=step_id, understander_frames=frames[:step_id + 1],
                instruction=instruction, current_state=state, current_global=state,
                understander_indices=list(range(step_id + 1)), understander_states_xyzyaw=states[:step_id + 1],
                past_actions_key=actions, past_actions_interp=torch.from_numpy(actions),
            ),
            rollout_metrics=DaggerRolloutMetrics(move_dist=0.1, stagnation_count=0, stop_gate_debug={}),
        )
        assert result is not None and result["persisted"]

    def merge(directory, destination):
        assert run(["--repo", str(repo), "--json", "dagger", "merge", str(directory),
                    "--output", str(destination)]) == 0
        return json.loads(capsys.readouterr().out)

    replay_path = Path("merged/mixed_samples.jsonl")
    collect(0)
    assert merge(source, source / replay_path)["kept"] == 1
    collect(1)

    relocated = tmp_path / "relocated" / "dagger_samples"
    relocated.parent.mkdir()
    shutil.move(source, relocated)
    monkeypatch.chdir(tmp_path)
    output = relocated / replay_path
    summary = merge(relocated, output.relative_to(tmp_path))

    stats = tmp_path / "normalization.json"
    stats.write_text(json.dumps({
        "action": {"q01": [-1] * 4, "q99": [1] * 4},
        "state": {"min": [-1] * 4, "max": [1] * 4},
    }))
    config = tmp_path / "data.yaml"
    config.write_text(json.dumps({
        "action_horizon": 2, "premerged_norm_stats_path": str(stats),
        "understander_image_resolution": [6, 4],
        "datasets": [{"adapter": "dagger_replay", "path": str(output)}],
    }))
    built = build_vla_data(
        config_path=config,
        data_args=SimpleNamespace(visual_memory_config={"type": "native", "history": {
            "num_frames": 2, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 0},
        }}),
        training_args=SimpleNamespace(seed=7),
        traj_repr="step_delta", resolved_inject_rel_pose_generator=False,
        world_size=1, rank=0, is_main_process=False, inspect_sample=False,
    )
    paired = {}
    for sample in built.train_dataset:
        history = sample["understander_images"].frames
        front = sample["understander_current_view_images"].frames[0]
        paired[sample["instruction"]] = (
            [int(frame[0, 0, 0]) for frame in history],
            int(front[0, 0, 0]),
            float(sample["action_input"]["action"][0, 0, 0]),
        )

    assert summary["kept"] == 2, {"summary": summary, "training_pairs": paired}
    assert summary["input_files"] == [str(relocated / "records/all_samples.jsonl")]
    assert paired == {
        "fixture step 0": ([32, 32], 32, 0.75),
        "fixture step 1": ([32, 192], 192, 0.5),
    }
    published = output.read_bytes()
    assert merge(relocated, output.relative_to(tmp_path)) == summary
    assert output.read_bytes() == published
