"""Focused CPU-only OVON DAgger contracts; no Habitat assets or GPU."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.ovon_teacher import (
    OVONObjectNavTeacher,
    OVON_TEACHER_LABEL_MODE,
    canonicalize_ovon_teacher_plan,
)
from enactive.data.dagger.schema import DaggerConfig
from enactive.evaluation.online import dynamic_evaluation as evaluation, ovon_pool
from enactive.evaluation.online.ovon_results import (
    merge_scheduled_ovon_collection,
    validate_ovon_collection,
)
from enactive.runtime.simulator import ovon
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.ovon_worker import load_collection_manifest, verify_collection_shard


def _plan(**updates):
    value = {
        "schema": "ovon_teacher_plan_v2",
        "status": "ready",
        "selection_identity": "subset-sha",
        "scene": "scene-a",
        "episode_id": "source-7",
        "dataset_index": 7,
        "source_step": 3,
        "target_identity": ["scene_key", "3", 0, 0.0, 0.0, -2.0],
        "goal_object_id": 3,
        "goal_key": "scene_key",
        "distance_to_goal_m": 2.0,
        "fixed_target_distance_m": 2.0,
        "current_pose": [0.0, 0.0, 0.0],
        "target_position": [0.0, 0.0, -2.0],
        "shadow_rollout": {
            "schema": "ovon_fixed_goal_shadow_v1",
            "poses_global": [[i * 0.25, 0.0, 0.0, 0.0] for i in range(7)],
            "actions": [1] * 6, "collisions": [False] * 6,
            "traveled_m": 1.5, "requested_length_m": 1.5,
            "stop_reason": "path_length", "rollout_ms": 1.0,
            "main_pose_unchanged": True,
        },
        "next_action": 1,
    }
    value.update(updates)
    return value


def _context(plan, **updates):
    raw = {
        "backend": "ovon",
        "dataset_index": 7,
        "native_step": 3,
        "source_scene": "scene-a",
        "selection_identity": "subset-sha",
        "ovon_teacher_plan": plan,
        "metrics": {"distance_to_goal": plan.get("distance_to_goal_m")},
        "previous_execution_control": {"execution_owner": "student"},
    }
    values = {
        "sim_obs": NS(raw=raw, episode_id="source-7", scene_id="scene-a"),
        "force_teacher_label": False,
        "gt_path_error_delta_m": None,
        "gt_path_error_m": None,
        "stagnation_count": 0,
        "wants_stop": False,
        "recon_traj_4d": np.tile([.1, 0., 0., 0.], (16, 1)),
        "recon_traj_4d_discrete": np.array([[.1 * (i+1), 0., 0., 0.] for i in range(8)]),
        "actions_list": [],
        "move_dist": 0.0,
        "gt_progress_index": 0,
    }
    values.update(updates)
    return NS(**values)


def _config():
    return DaggerConfig(
        teacher_label_mode=OVON_TEACHER_LABEL_MODE,
        trajectory_representation="step_delta",
        model_path="model",
        prompt_path="prompt",
        action_norm_mode="q99",
        execute_corrections=True,
    )


def test_teacher_keeps_h16_label_but_executes_one_native_primitive():
    chunk, execution, contract, stop = canonicalize_ovon_teacher_plan(
        _plan(), action_horizon=16, target_path_length_m=1.5
    )
    assert chunk.shape == execution.shape == (16, 4) and not stop
    assert np.sum(chunk[:, 0]) == pytest.approx(1.5)
    assert execution[0, 0] == pytest.approx(0.25)
    assert np.count_nonzero(execution[1:]) == 0
    assert contract["next_action"] == 1

    label = OVONObjectNavTeacher().label(_context(_plan()), _config())
    assert label.teacher_execute_horizon == 1
    assert label.execution_action_chunk[0, 0] == pytest.approx(0.25)


def test_teacher_stop_matches_official_strict_boundary():
    teacher = OVONObjectNavTeacher()
    stop = teacher.label(
        _context(_plan(distance_to_goal_m=0.249, next_action=0, path_xy=[])), _config()
    )
    assert stop.oracle_stop_label == 1 and stop.execute_teacher
    boundary = teacher.label(
        _context(_plan(distance_to_goal_m=0.25), wants_stop=True), _config()
    )
    assert boundary.failure_type == "ovon_wrong_stop"

    with pytest.raises(ValueError, match="stopped outside radius"):
        canonicalize_ovon_teacher_plan(
            _plan(distance_to_goal_m=0.25, next_action=0, path_xy=[]),
            action_horizon=16,
            target_path_length_m=1.5,
        )

    collector = DaggerCollector(_config())
    inside_outcome = collector._orchestrate(
        _context(_plan(distance_to_goal_m=0.249, next_action=0, path_xy=[])),
        stop,
        _config(),
        client_machine_flag=False,
    )
    assert inside_outcome.phase == "stop_at_final"

    boundary_motion = teacher.label(_context(_plan(distance_to_goal_m=0.25)), _config())
    collector.reset_episode()
    collector.objectnav_orchestrator.phase = "escort"
    boundary_motion_outcome = collector._orchestrate(
        _context(_plan(distance_to_goal_m=0.25)),
        boundary_motion,
        _config(),
        client_machine_flag=False,
    )
    assert boundary_motion_outcome.phase != "stop_at_final"

    collector = DaggerCollector(_config())
    outcome = collector._orchestrate(
        _context(_plan(distance_to_goal_m=0.25), wants_stop=True, actions_list=[0]),
        boundary,
        _config(),
        client_machine_flag=False,
    )
    assert outcome.phase == "correction"
    assert outcome.label.execute_teacher
    assert outcome.label.teacher_execute_horizon == 1


def test_precision_limited_is_explicit_and_discards_attempt():
    label = OVONObjectNavTeacher().label(
        _context(_plan(status="precision_limited", reason="native_precision")), _config()
    )
    assert label.abort_episode and label.record_disposition == "discard_cycle"
    assert label.failure_type == "ovon_teacher_precision_limited_native_precision"


def test_manifest_metadata_is_eager_but_shard_digest_is_lazy(tmp_path):
    subset = tmp_path / "subset"
    shard = subset / "train" / "scene-a.json.gz"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"scene")
    manifest = {
        "schema": "ovon_train_subset_v1",
        "selection_identity": "subset-sha",
        "target": 1,
        "shards": [{
            "scene": "scene-a", "file": "train/scene-a.json.gz",
            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        }],
        "episodes": [{
            "source_scene": "scene-a", "source_episode_id": "7", "output_dataset_index": 0,
        }],
    }
    (subset / "manifest.json").write_text(json.dumps(manifest))
    shards, indices = load_collection_manifest(subset, "subset-sha")
    assert indices["scene-a"][("scene-a", "7")] == 0
    assert verify_collection_shard(shards, "scene-a") == shard
    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_collection_shard(shards, "scene-a")


class _CollectionWorker:
    def __init__(self, _python, options, *, worker_script=None):
        self.commands = []
        self.views = options["rgb_view_names"]
        self.identity = options["selection_identity"]
        self.hello = {
            "collection": True,
            "selection_identity": self.identity,
            "ovon_commit": ovon.OVON_COMMIT,
            "actions": {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"},
            "max_episode_steps": 500,
            "config": {"habitat": {"simulator": {"forward_step_size": 0.25, "turn_angle": 30}}},
            "versions": {}, "episodes": [],
        }

    def request(self, command):
        self.commands.append(command)
        if command["command"] == "load_scene":
            self.scene = command["scene"]
            return {"loaded_scene": self.scene, "episode_count": 1,
                    "selection_identity": self.identity, "reused": False}
        step = 1 if command["command"] == "step" else 0
        return {
            "pose": [0.0, 0.0, 0.0],
            "rgb_views": {name: np.zeros((3, 4, 3), dtype=np.uint8) for name in self.views},
            "depth": np.ones((3, 4), dtype=np.float32), "camera_height": 1.5,
            "native_step": step, "done": False, "termination_reason": "",
            "metrics": {"distance_to_goal": 1.0, "success": 0.0, "spl": 0.0, "soft_spl": 0.0},
            "execution": ({"execution_owner": command.get("execution_owner")} if step else {}),
            "ovon_teacher_plan": {
                **_plan(episode_id="source-7", dataset_index=7, source_step=step),
                "reference_path_xy": [[0.0, 0.0], [1.0, 0.0]],
            },
        }

    def close(self):
        pass


def test_collection_client_loads_scene_and_executes_only_first_teacher_action(monkeypatch, tmp_path):
    monkeypatch.setattr(ovon, "NativeWorkerProcess", _CollectionWorker)
    client = ovon.OVONSimulatorClient(
        env_root="/unused", env_python=sys.executable, output=str(tmp_path),
        eval_split="train", scenes_dir="/scenes", collection=True,
        subset_root=str(tmp_path / "subset"), selection_identity="subset-sha",
    )
    spec = EpisodeSpec(
        "source-7", "Find a chair.", "scene.glb",
        {"dataset_index": 7, "artifact_id": "train_000007", "source_scene": "scene-a"},
    )
    client.reset(spec)
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[0, 0] = 0.25
    result = CanonicalAdapter(debug_dir_fallback=Path(".")).action_response(
        SimulatorActionPlan(
            wants_stop=False,
            action_chunk=chunk,
            trajectory_representation="step_delta",
            execute_horizon=1,
        )
    )
    result["dagger_execute_teacher"] = True
    client.apply_actions(result)
    steps = [row for row in client._worker.commands if row["command"] == "step"]
    assert len(steps) == 1
    assert steps[0]["action"] == 1 and steps[0]["execution_owner"] == "teacher"
    client._response["ovon_teacher_plan"].update(
        best_distance_to_goal_m=0.14,
        teacher_actions=[2, 1, 1],
        remaining_native_steps=487,
        teacher_owned_primitives=3,
    )
    client.apply_actions(
        {
            "dagger_abort_episode": True,
            "dagger_failure_type": "ovon_teacher_precision_limited_native_precision",
        }
    )
    terminal = client.termination_info()
    assert terminal["reason"] == "accepted_teacher_precision_limited"
    assert not terminal["native_complete"]
    assert terminal["teacher_diagnostics"]["best_distance_to_goal_m"] == 0.14


@pytest.mark.parametrize("single_step", [False, True])
def test_student_single_step_keeps_full_h8_planning(monkeypatch, tmp_path, single_step):
    monkeypatch.setattr(ovon, "NativeWorkerProcess", _CollectionWorker)
    client = ovon.OVONSimulatorClient(
        env_root="/unused", env_python=sys.executable, output=str(tmp_path),
        eval_split="train", scenes_dir="/scenes", collection=True,
        subset_root=str(tmp_path / "subset"), selection_identity="subset-sha",
    )
    client.reset(EpisodeSpec("source-7", "Find a chair.", "scene.glb",
                            {"dataset_index": 7, "artifact_id": "train_000007", "source_scene": "scene-a"}))
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = .1
    result = CanonicalAdapter(debug_dir_fallback=Path(".")).action_response(
        SimulatorActionPlan(wants_stop=False, action_chunk=chunk,
                            trajectory_representation="step_delta", execute_horizon=8))
    if single_step:
        result["dagger_student_native_action_limit"] = 1
    client.apply_actions(result)
    steps = [row for row in client._worker.commands if row["command"] == "step"]
    assert (len(steps) == 1) if single_step else (len(steps) > 1)
    assert client._response["execution"]["chunk_execute_horizon"] == 8
    assert len(client._response["execution"]["planned_chunk"]) == 16


def test_ovon_catalog_uses_frozen_manifest_without_habitat(tmp_path):
    subset = tmp_path / "subset"
    subset.mkdir()
    root = subset / "train.json.gz"
    config = subset / "hm3d_train_basis.scene_dataset_config.json"
    shard = subset / "train" / "scene-a.json.gz"
    shard.parent.mkdir()
    root.write_bytes(b"root")
    config.write_bytes(b"config")
    shard.write_bytes(b"shard")
    manifest = {
        "schema": "ovon_train_subset_v1", "selection_identity": "subset-sha", "target": 1,
        "root_file": root.name, "root_sha256": hashlib.sha256(root.read_bytes()).hexdigest(),
        "scene_dataset_config": config.name,
        "scene_dataset_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "shards": [{"scene": "scene-a", "file": "train/scene-a.json.gz",
                    "sha256": hashlib.sha256(shard.read_bytes()).hexdigest()}],
        "episodes": [{"output_dataset_index": 0, "source_episode_id": "7",
                      "source_scene": "scene-a", "scene_id": "hm3d/train/scene.glb",
                      "object_category": "chair", "instruction": "Find a chair."}],
    }
    (subset / "manifest.json").write_text(json.dumps(manifest))
    catalog = evaluation.load_ovon_subset_catalog(subset, benchmark_seed=17)
    assert catalog["backend"] == "ovon" and catalog["split"] == "train"
    assert catalog["episodes"][0]["dataset_index"] == 0
    assert catalog["episodes"][0]["source_scene"] == "scene-a"

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("CURRENT_VIEW_NAMES = ('front',)")
    task_config = tmp_path / "task.yaml"
    task_config.write_text("habitat: {}\n")
    profile = tmp_path / "profile.yaml"
    profile.write_text("camera: fixture\n")
    args = ovon_pool.build_parser().parse_args(
        [
            str(model), "--repo", str(Path(__file__).resolve().parents[2]),
            "--prompt", str(prompt), "--output", str(tmp_path / "out"),
            "--gpus", "0", "--ovon-data-root", str(tmp_path / "data"),
            "--ovon-python", sys.executable, "--ovon-config", str(task_config),
            "--ovon-profile", str(profile), "--ovon-scenes-dir", str(tmp_path / "scenes"),
            "--ovon-subset-root", str(subset), "--eval-split", "train",
            "--mode", "dagger", "--replay-teacher-mode", OVON_TEACHER_LABEL_MODE,
            "--target", "1",
        ]
    )

    def capture(**kwargs):
        assert kwargs["persistence_mode"] == "journal"
        assert kwargs["validate_result"] is validate_ovon_collection
        worker = next(spec for spec in kwargs["specs"] if spec.kind == "worker")
        assert worker.environment["OVON_COLLECTION"] == "1"
        assert worker.environment["OVON_SELECTION_IDENTITY"] == "subset-sha"
        assert "OVON_EPISODE_INDICES_FILE" not in worker.environment
        assert kwargs["contract"]["scenes_dir"] == str((tmp_path / "scenes").resolve())
        assert kwargs["contract"]["teacher_stop_distance_m"] == 0.25
        assert kwargs["contract"]["native_runtime"]["packages"]["habitat-sim"] == "0.2.3"
        return {"status": "complete"}, []

    original = evaluation.run_dynamic_pool
    original_identity = evaluation.python_package_identity
    evaluation.run_dynamic_pool = capture
    evaluation.python_package_identity = lambda *_args, **_kwargs: {
        "python": "3.10.0",
        "packages": {"habitat-sim": "0.2.3", "habitat-lab": "0.2.3", "numpy": "1"},
    }
    try:
        assert ovon_pool.run_pool(args)["status"] == "complete"
    finally:
        evaluation.run_dynamic_pool = original
        evaluation.python_package_identity = original_identity

    invalid = ovon_pool.build_parser().parse_args(
        [
            str(model), "--repo", str(Path(__file__).resolve().parents[2]),
            "--prompt", str(prompt), "--output", str(tmp_path / "invalid"),
            "--gpus", "0", "--ovon-data-root", str(tmp_path / "data"),
            "--ovon-python", sys.executable, "--ovon-config", str(task_config),
            "--ovon-profile", str(profile), "--ovon-scenes-dir", str(tmp_path / "scenes"),
            "--ovon-subset-root", str(subset), "--eval-split", "train", "--mode", "dagger",
            "--action-execute-horizon", "1",
        ]
    )
    with pytest.raises(ValueError, match="action_execute_horizon=8"):
        ovon_pool.run_pool(invalid)

    for instruction in ("Find and go to chair.", "Find a table.", ""):
        manifest["episodes"][0]["instruction"] = instruction
        (subset / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="OVON subset instruction must be"):
            evaluation.load_ovon_subset_catalog(subset, benchmark_seed=17)


def test_collection_summary_separates_both_controlled_abort_types(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "enactive.data.dagger.replay.committed_episode_index", lambda _row: None
    )
    items = [
        {
            "dataset_index": index,
            "episode_id": str(index),
            "scene_id": f"scene-{index}.glb",
            "source_scene": f"scene-{index}",
            "selection_identity": "subset-sha",
        }
        for index in range(2)
    ]
    reasons = ["accepted_teacher_unavailable", "accepted_teacher_precision_limited"]
    paths = []
    for item, reason in zip(items, reasons, strict=True):
        path = tmp_path / f"{item['dataset_index']}.json"
        path.write_text(
            json.dumps(
                {
                    "end_reason": reason,
                    "termination_kind": reason,
                    "server_episode_end": {"status": "not_started", "no_policy_session": True},
                    "termination_info": {
                        **item,
                        "schema": "ovon_collection_episode_result_v1",
                        "native_complete": False,
                        "reason": reason,
                        "teacher_diagnostics": {
                            "best_distance_to_goal_m": 0.14,
                            "teacher_actions": [1, 2],
                            "remaining_native_steps": 480,
                        },
                    },
                }
            )
        )
        paths.append(path)
    result = merge_scheduled_ovon_collection(
        paths, tmp_path, items, scheduler_state={"status": "complete"}
    )
    assert not result["completed"]
    assert len(result["unavailable"]) == len(result["precision_limited"]) == 1
    summary = json.loads((tmp_path / "collection_summary.json").read_text())
    assert summary["complete"]
    assert summary["accepted_teacher_unavailable"] == 1
    assert summary["accepted_teacher_precision_limited"] == 1
    assert len(summary["teacher_abort_diagnostics"]) == 2
