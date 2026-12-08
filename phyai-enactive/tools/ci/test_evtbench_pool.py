from __future__ import annotations

import json
from pathlib import Path
from enactive.evaluation.online.pool_topology import build_process_specs
from types import SimpleNamespace

import pytest

from cli.app import run
from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler
from enactive.evaluation.online.evtbench_pool import (
    server_environment,
    worker_environment,
)
from enactive.evaluation.online.evtbench_results import merge_evtbench_results, validate_evtbench
from tools.ci.test_episode_scheduler import event, publish, register


ROOT = Path(__file__).resolve().parents[2]


def _result_row(
    dataset_index: int,
    *,
    scene_id: str,
    official_episode_id: str,
    success: bool,
    following_step: int,
    total_step: int,
    collision: float,
) -> dict[str, object]:
    return {
        "episode_id": f"stt_{dataset_index:06d}",
        "end_reason": "episode_over",
        "termination_info": {
            "split": "stt",
            "dataset_index": dataset_index,
            "official_episode_id": official_episode_id,
            "scene_id": scene_id,
            "success": success,
            "following_step": following_step,
            "total_step": total_step,
            "collision": collision,
            "status": "Normal" if success else "Lost",
        },
    }


def test_process_specs_share_one_server_per_gpu(
    tmp_path: Path,
) -> None:
    servers, workers = build_process_specs(
        gpus=[2, 3],
        workers_per_gpu=2,
        policy_servers_per_gpu=1,
        base_port=19000,
        run_dir=tmp_path,
        episode_count=10,
    )

    assert [
        (spec.gpu, spec.port, spec.session_capacity) for spec in servers
    ] == [
        (2, 19000, 2),
        (3, 19001, 2),
    ]
    assert [(spec.gpu, spec.local_rank, spec.port) for spec in workers] == [
        (2, 0, 19000),
        (3, 0, 19001),
        (2, 1, 19000),
        (3, 1, 19001),
    ]


def test_process_specs_distribute_workers_across_two_model_replicas_per_gpu(
    tmp_path: Path,
) -> None:
    servers, workers = build_process_specs(
        gpus=[2, 3],
        workers_per_gpu=4,
        policy_servers_per_gpu=2,
        base_port=19000,
        run_dir=tmp_path,
        episode_count=16,
    )

    assert [
        (spec.rank, spec.gpu, spec.replica_index, spec.port, spec.session_capacity)
        for spec in servers
    ] == [
        (0, 2, 0, 19000, 2),
        (1, 2, 1, 19001, 2),
        (2, 3, 0, 19002, 2),
        (3, 3, 1, 19003, 2),
    ]
    assert [(spec.gpu, spec.local_rank, spec.server_rank, spec.port) for spec in workers] == [
        (2, 0, 0, 19000),
        (3, 0, 2, 19002),
        (2, 1, 1, 19001),
        (3, 1, 3, 19003),
        (2, 2, 0, 19000),
        (3, 2, 2, 19002),
        (2, 3, 1, 19001),
        (3, 3, 3, 19003),
    ]
    assert all(spec.output_dir.name in {"policy_server_0", "policy_server_1"} for spec in servers)


def test_evtbench_eval_cli_routes_model_replica_count(tmp_path: Path, capsys) -> None:
    checkpoint = tmp_path / "checkpoint"
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    ActionFlowConfig().save_pretrained(checkpoint)
    write_policy_export_contract(
        checkpoint, artifact_stage="initialization",
        runtime={"online_policy_contract": "navigation"},
    )
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "online",
            "evtbench",
            str(checkpoint),
            "--high-policy",
            "off",
            "--prompt",
            "prompt.py",
            "--suite",
            "stt",
            "--out",
            str(tmp_path / "eval"),
            "--gpus",
            "0",
            "1",
            "--workers-per-gpu",
            "32",
            "--policy-servers-per-gpu",
            "2",
            "--policy-inference-concurrency",
            "16",
        ]
    )

    assert exit_code == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert Path(command[command.index("--evtbench-python") + 1]) == ROOT / ".venv/bin/python"
    assert command[command.index("--policy-servers-per-gpu") + 1] == "2"
    assert command[command.index("--workers-per-gpu") + 1] == "32"
    assert command[command.index("--policy-inference-concurrency") + 1] == "16"


def test_approved_eight_gpu_topology_has_sixteen_models_and_256_workers(
    tmp_path: Path,
) -> None:
    servers, workers = build_process_specs(
        gpus=list(range(8)),
        workers_per_gpu=32,
        policy_servers_per_gpu=2,
        base_port=22500,
        run_dir=tmp_path,
        episode_count=1405,
    )

    assert len(servers) == 16
    assert len(workers) == 256
    assert {spec.session_capacity for spec in servers} == {16}
    assert {spec.port for spec in servers} == set(range(22500, 22516))
    assert all(
        sum(worker.server_rank == server.rank for worker in workers) == 16
        for server in servers
    )


def test_evtbench_process_environments_are_scoped_to_server_and_client(tmp_path: Path) -> None:
    servers, workers = build_process_specs(
        gpus=[2],
        workers_per_gpu=1,
        policy_servers_per_gpu=1,
        base_port=19000,
        run_dir=tmp_path,
        episode_count=1,
    )
    server = servers[0]
    worker = workers[0]
    args = SimpleNamespace(
        checkpoint=tmp_path / "checkpoint",
        repo=tmp_path,
        prompt=tmp_path / "prompt.yaml",
        evtbench_root=tmp_path / "evtbench",
        evtbench_python=tmp_path / "python",
        suite="stt",
        dataset_split="val",
        action_execute_horizon=None,
        save_snapshots=True,
        camera_profile=tmp_path / "camera.yaml",
        policy_cpu_threads=2,
        policy_inference_concurrency=2,
    )

    server_env = server_environment(args, server)
    assert server_env["ENACTIVE_POLICY_SESSION_CAPACITY"] == "1"
    assert server_env["ENACTIVE_POLICY_INFERENCE_CONCURRENCY"] == "2"
    assert server_env["OMP_NUM_THREADS"] == "2"
    assert server_env["MKL_NUM_THREADS"] == "2"
    assert server_env["OPENBLAS_NUM_THREADS"] == "2"
    assert server_env["NUMEXPR_NUM_THREADS"] == "2"
    assert server_env["TOKENIZERS_PARALLELISM"] == "false"

    automatic = worker_environment(args, worker)
    assert "EVTBENCH_ACTION_EXECUTE_HORIZON" not in automatic
    assert "EVTBENCH_EPISODE_INDICES_FILE" not in automatic
    assert automatic["EVTBENCH_CAMERA_PROFILE"] == str((tmp_path / "camera.yaml").resolve())
    assert "EVTBENCH_REPLAY_TEACHER_MODE" not in automatic
    assert "EVTBENCH_REPLAY_TEACHER_CONFIG" not in automatic
    assert "EVTBENCH_REPLAY_TEACHER_CONFIG_SHA256" not in automatic

    args.action_execute_horizon = 25
    explicit = worker_environment(args, worker)
    assert explicit["EVTBENCH_ACTION_EXECUTE_HORIZON"] == "25"


def test_evtbench_merge_uses_dataset_index_and_official_metrics(tmp_path: Path) -> None:
    root = tmp_path / "evtbench"
    reference = root / "track_episode_step" / "scene_a" / "7.json"
    reference.parent.mkdir(parents=True)
    reference.write_text(json.dumps({"total_step": 20}))
    first = tmp_path / "shard_0.json"
    second = tmp_path / "shard_1.json"
    first.write_text(
        json.dumps(
            _result_row(
                0,
                scene_id="data/scene_a/scene_a.glb",
                official_episode_id="7",
                success=True,
                following_step=10,
                total_step=12,
                collision=0.0,
            )
        )
        + "\n"
    )
    second.write_text(
        json.dumps(
            _result_row(
                1,
                scene_id="data/scene_b/scene_b.glb",
                official_episode_id="7",
                success=False,
                following_step=5,
                total_step=10,
                collision=1.0,
            )
        )
        + "\n"
    )

    rows, summary = merge_evtbench_results(
        [second, first],
        tmp_path / "merged",
        evtbench_root=root,
        suite="stt",
        expected_indices=range(2),
    )

    assert [row["dataset_index"] for row in rows] == [0, 1]
    assert [row["official_episode_id"] for row in rows] == ["7", "7"]
    assert [row["scene_id"] for row in rows] == [
        "data/scene_a/scene_a.glb",
        "data/scene_b/scene_b.glb",
    ]
    assert summary["success_rate"] == 0.5
    assert summary["following_rate"] == 0.5
    assert summary["collision_rate"] == 0.5
    assert summary["missing_dataset_indices"] == []
    assert summary["invalid_dataset_indices"] == []


def test_evtbench_merge_rewrites_worker_artifact_folder_from_root(tmp_path: Path) -> None:
    worker = tmp_path / "merged" / "workers" / "run_1" / "gpu_3" / "worker_0"
    worker.mkdir(parents=True)
    row = _result_row(
        0,
        scene_id="scene_a.glb",
        official_episode_id="1",
        success=False,
        following_step=0,
        total_step=3,
        collision=0.0,
    )
    row["folder"] = "evtbench_stt/stt_000000"
    row["termination_info"]["reason"] = "episode_over"
    row["termination_info"]["status"] = "Normal"
    result = worker / "result.json"
    result.write_text(json.dumps(row) + "\n")

    rows, summary = merge_evtbench_results(
        [result],
        tmp_path / "merged",
        evtbench_root=tmp_path,
        suite="stt",
        expected_indices=[0],
    )

    assert rows[0]["folder"] == "workers/run_1/gpu_3/worker_0/evtbench_stt/stt_000000"
    assert summary["failure_status_counts"] == {"episode_over": 1}


@pytest.mark.parametrize(
    "folder_metadata",
    [
        pytest.param({}, id="missing"),
        pytest.param({"folder": ""}, id="empty"),
        pytest.param({"folder": None}, id="null"),
    ],
)
def test_evtbench_merge_keeps_absent_worker_artifact_folder(
    tmp_path: Path, folder_metadata: dict[str, object]
) -> None:
    output = tmp_path / "merged"
    result = output / "workers" / "worker_0" / "result.json"
    result.parent.mkdir(parents=True)
    row = _result_row(
        0, scene_id="scene_a.glb", official_episode_id="1", success=True,
        following_step=3, total_step=3, collision=0.0,
    )
    row.update(folder_metadata)
    result.write_text(json.dumps(row) + "\n")

    rows, _ = merge_evtbench_results(
        [result], output, evtbench_root=tmp_path, suite="stt", expected_indices=[0]
    )

    assert {key: value for key, value in rows[0].items() if key == "folder"} == folder_metadata


def test_evtbench_merge_reports_missing_duplicate_and_invalid_rows(tmp_path: Path) -> None:
    row = _result_row(
        0,
        scene_id="scene_a.glb",
        official_episode_id="1",
        success=True,
        following_step=3,
        total_step=3,
        collision=0.0,
    )
    invalid = {"episode_id": "stt_000001", "scene_id": "scene_b.glb"}
    unexpected = _result_row(
        3, scene_id="scene_b.glb", official_episode_id="7", success=False,
        following_step=1, total_step=4, collision=1.0,
    )
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(row) + "\n" + json.dumps(invalid) + "\n")
    second.write_text(json.dumps(row) + "\n" + json.dumps(unexpected) + "\n")

    rows, summary = merge_evtbench_results(
        [first, second],
        tmp_path / "merged",
        evtbench_root=tmp_path,
        suite="stt",
        expected_indices=range(3),
    )

    assert [row["dataset_index"] for row in rows] == [0, 1, 3]
    assert summary["episode_count"] == 3
    assert summary["scored_episode_count"] == 1
    assert summary["success_rate"] == 1.0
    assert summary["following_rate"] == 1.0
    assert summary["collision_rate"] == 0.0
    assert summary["failure_status_counts"] == {}
    assert summary["missing_dataset_indices"] == [2]
    assert summary["unexpected_dataset_indices"] == [3]
    assert summary["duplicate_dataset_indices"] == [0]
    assert summary["invalid_dataset_indices"] == [1]


def test_evtbench_merge_replaces_incomplete_attempt_with_completed_result(tmp_path: Path) -> None:
    incomplete = {
        "episode_id": "stt_000000",
        "scene_id": "scene_a.glb",
        "end_reason": "server_error",
    }
    complete = _result_row(
        0,
        scene_id="scene_a.glb",
        official_episode_id="1",
        success=True,
        following_step=3,
        total_step=3,
        collision=0.0,
    )
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps(incomplete) + "\n")
    second.write_text(json.dumps(complete) + "\n")

    rows, summary = merge_evtbench_results(
        [first, second],
        tmp_path / "merged",
        evtbench_root=tmp_path,
        suite="stt",
        expected_indices=[0],
    )

    assert rows[0]["success"] is True
    assert summary["duplicate_dataset_indices"] == []
    assert summary["invalid_dataset_indices"] == []


@pytest.mark.parametrize("fault", ["max_calls", "multiple_rows"])
def test_evtbench_recovery_requires_one_terminal_result(tmp_path: Path, fault: str) -> None:
    task = {
        "key": "stt:0",
        "payload": {"suite": "stt", "dataset_index": 0, "scene_path": "scene_a.glb", "episode_id": "1"},
        "seed": 0,
    }
    row = _result_row(
        0, scene_id="scene_a.glb", official_episode_id="1", success=True,
        following_step=3, total_step=3, collision=0.0,
    )
    row["server_episode_end"] = {"status": "success"}
    if fault == "max_calls":
        row["end_reason"] = row["termination_kind"] = "max_calls"
        row["termination_info"].update(reason="running", finish=False)

    scheduler = EpisodeScheduler(tmp_path, [task], {}, validate_evtbench)
    try:
        register(scheduler)
        lease = event(scheduler, "claim")["task"]
        event(scheduler, "start", lease)
        publish(lease, row)
        if fault == "multiple_rows":
            path = Path(lease["result_path"])
            with path.open("a") as stream:
                stream.write(json.dumps({"episode_id": row["episode_id"], "end_reason": "server_error"}) + "\n")

        scheduler.recover_published("0", 1)
        assert scheduler.result_paths() == []
        scheduler.release_dead_worker("0", 1, "fixture interrupted")
        attempt = scheduler.state["episodes"][task["key"]]
        assert attempt["status"] == "retry_wait"
        assert attempt["attempts"] == len(attempt["history"]) == 1
    finally:
        scheduler.close()
