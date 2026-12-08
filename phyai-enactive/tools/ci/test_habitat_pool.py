from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import venv

import pytest

from enactive.evaluation.online.pool_topology import build_process_specs


import enactive.evaluation.online.habitat_pool as habitat_pool
from enactive.evaluation.online.habitat_pool import parse_episode_ids
from enactive.evaluation.online.habitat_results import (
    merge_habitat_results,
    read_result_rows,
    metrics_at_threshold,
    write_habitat_summary,
)


def test_worker_specs_interleave_gpus_and_limit_width_to_task_count(tmp_path: Path) -> None:
    servers, workers = build_process_specs(
        gpus=[0, 4],
        workers_per_gpu=3,
        policy_servers_per_gpu=1,
        base_port=12000,
        run_dir=tmp_path,
        episode_count=5,
    )

    assert [
        (spec.gpu, spec.local_rank, spec.server_rank, spec.port)
        for spec in workers
    ] == [
        (0, 0, 0, 12000),
        (4, 0, 1, 12001),
        (0, 1, 0, 12000),
        (4, 1, 1, 12001),
        (0, 2, 0, 12000),
    ]
    assert [
        (spec.gpu, spec.port, spec.session_capacity) for spec in servers
    ] == [(0, 12000, 3), (4, 12001, 2)]


def test_episode_id_ranges_are_expanded_once() -> None:
    assert parse_episode_ids("1,3-5,3") == ["1", "3", "4", "5"]


@pytest.mark.parametrize("backend,extra", [
    ("habitat", []),
    ("evtbench", ["--suite", "stt"]),
    ("hm3d", ["--hm3d-root", "native", "--hm3d-python", "python", "--hm3d-config", "config.yaml"]),
    ("ovon", ["--ovon-data-root", "data", "--ovon-python", "python", "--ovon-scenes-dir", "scenes"]),
    ("insight", ["--insight-python", "python", "--insight-config", "config.yaml"]),
])
def test_public_pool_concurrency_reaches_the_shared_server(tmp_path, backend, extra):
    from cli.app import build_parser
    from enactive.evaluation.online.pool_topology import server_environment

    parser = build_parser()
    argv = ["online", backend, "checkpoint", "--prompt", "prompt.py", "--gpus", "0",
            "--out", str(tmp_path), *extra]
    args = parser.parse_args([*argv, "--policy-inference-concurrency", "3"])
    servers, _ = build_process_specs(gpus=[0], workers_per_gpu=4, policy_servers_per_gpu=1,
                                    base_port=12000, run_dir=tmp_path, episode_count=4)
    assert server_environment(args, servers[0])["ENACTIVE_POLICY_INFERENCE_CONCURRENCY"] == "3"
    with pytest.raises(SystemExit):
        parser.parse_args([*argv, "--policy-max-batch-size", "3"])


def test_worker_environment_propagates_success_distance(tmp_path: Path) -> None:
    args = habitat_pool.build_parser().parse_args(
        [
            "checkpoint",
            "--repo",
            str(tmp_path),
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "output"),
            "--gpus",
            "0",
            "--success-distance",
            "3.0",
        ]
    )
    args.episode_ids = []
    args.num_workers = 1
    _, specs = build_process_specs(
        gpus=[0],
        workers_per_gpu=1,
        policy_servers_per_gpu=1,
        base_port=12000,
        run_dir=tmp_path,
        episode_count=1,
    )

    env = habitat_pool.worker_environment(args, specs[0])

    assert env["SUCCESS_DISTANCE"] == "3.0"
    assert env["REPO_ROOT"] == str(tmp_path.resolve())
    assert env["HABITAT_SHARD_RANK"] == "0"
    assert env["HABITAT_NUM_SHARDS"] == "1"
    assert "MODEL" not in env
    assert "PROMPT" not in env


@pytest.mark.parametrize("python_source", ["default", "absolute", "relative", "environment"])
def test_managed_habitat_venv_survives_start_and_resume(
    tmp_path, monkeypatch, reserve_tcp_port, python_source,
):
    from enactive.evaluation.online import dynamic_evaluation as evaluation

    repo = tmp_path / "repo"
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    environment = repo / ".venv"
    venv.EnvBuilder(symlinks=True).create(environment)
    python = environment / "bin/python"
    assert python.is_symlink()
    prompt = tmp_path / "prompt.py"
    prompt.touch()
    output = tmp_path / "output"
    argv = [
        "habitat_pool", str(tmp_path / "checkpoint"), "--repo", str(repo),
        "--prompt", str(prompt), "--output", str(output), "--gpus", "0",
        "--base-port", str(reserve_tcp_port()),
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HABITAT_ROOT", str(benchmark))
    monkeypatch.delenv("HABITAT_PYTHON", raising=False)
    monkeypatch.delenv("ENACTIVE_DAGGER_COLLECT", raising=False)
    monkeypatch.delenv("ENACTIVE_SIM_INFERENCE_RUNTIME", raising=False)
    if python_source == "environment":
        monkeypatch.setenv("HABITAT_PYTHON", ".venv/bin/python")
    elif python_source != "default":
        argv += ["--habitat-python", str(python if python_source == "absolute" else python.relative_to(repo))]

    def assert_venv(executable, *, cwd, env):
        probe = subprocess.run(
            [executable, "-c", "import sys; print(sys.prefix)"],
            cwd=cwd, env=env, check=True, capture_output=True, text=True, timeout=10,
        )
        assert Path(probe.stdout.strip()) == environment
        assert Path(executable) == python

    def fixture_catalog(command, *, cwd, env, **kwargs):
        assert cwd == benchmark
        assert_venv(command[0], cwd=cwd, env=env)
        destination = Path(command[command.index("--output") + 1])
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps({
            "backend": "habitat", "split": "val_unseen", "dataset_identity": "fixture",
            "benchmark_seed": 7, "native_config": {},
            "episodes": [{"dataset_index": 0, "episode_id": "0", "scene_id": "scene",
                          "scene_path": "data/scene/scene.glb"}],
        }))

    build_specs = evaluation.process_specs
    process_fixture = Path(__file__).parent / "fixtures/episode_scheduler_process.py"

    def fixture_specs(*args, **kwargs):
        for task in kwargs["tasks"]:
            task["payload"]["row"] = {
                "episode_id": "0", "scene_id": "scene", "success": 1, "spl": 1, "os": 1,
                "ne": 0, "min_distance": 0, "path_length": 1, "shortest_path_length": 1,
                "stopped": True, "success_distance": 1, "termination_kind": "model_stop",
            }
        specs = build_specs(*args, **kwargs)
        for spec in specs:
            spec.environment["PYTHONPATH"] = str(process_fixture.resolve().parents[3])
            spec.cwd = benchmark
            if spec.kind == "worker":
                executable = spec.environment["HABITAT_PYTHON"]
                assert_venv(executable, cwd=spec.cwd, env=spec.environment)
                spec.command = [executable, str(process_fixture), "worker"]
            else:
                spec.command = [sys.executable, str(process_fixture), "server", "--port", str(spec.port)]
        return specs

    monkeypatch.setattr(evaluation, "subprocess", SimpleNamespace(run=fixture_catalog, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(evaluation, "process_specs", fixture_specs)
    monkeypatch.setattr(sys, "argv", argv)
    habitat_pool.main()
    manifest = output / "run_manifest.json"
    started = json.loads(manifest.read_text())
    monkeypatch.setattr(sys, "argv", [*argv, "--resume-from", str(output)])
    habitat_pool.main()
    resumed = json.loads(manifest.read_text())
    assert started["status"] == resumed["status"] == "complete"
    assert started["completed_total"] == resumed["completed_total"] == 1
    assert started["run_id"] == resumed["run_id"]
    assert started["process_generations"] == resumed["process_generations"]


def test_server_environment_owns_one_model_and_multi_session_batch(
    tmp_path: Path, monkeypatch
) -> None:
    args = habitat_pool.build_parser().parse_args(
        [
            "checkpoint",
            "--repo",
            str(tmp_path),
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "output"),
            "--gpus",
            "3",
            "--workers-per-gpu",
            "4",
            "--policy-cpu-threads",
            "6",
            "--policy-inference-concurrency",
            "4",
            "--mode",
            "dagger",
        ]
    )
    args.episode_ids = []
    monkeypatch.setenv("ENACTIVE_DAGGER_MODE", "hard_failure")
    servers, _ = build_process_specs(
        gpus=[3],
        workers_per_gpu=4,
        policy_servers_per_gpu=1,
        base_port=12000,
        run_dir=tmp_path,
        episode_count=4,
    )

    env = habitat_pool.server_environment(args, servers[0])

    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["ENACTIVE_SIM_PORT"] == "12000"
    assert env["ENACTIVE_POLICY_SESSION_CAPACITY"] == "4"
    assert env["ENACTIVE_POLICY_INFERENCE_CONCURRENCY"] == "4"
    assert env["OMP_NUM_THREADS"] == "6"
    assert env["ENACTIVE_DAGGER_COLLECT"] == "1"
    assert env["ENACTIVE_DAGGER_DIR"] == "dagger_samples"


def test_process_specs_support_two_models_and_32_workers_per_gpu(
    tmp_path: Path,
) -> None:
    servers, workers = build_process_specs(
        gpus=list(range(8)),
        workers_per_gpu=32,
        policy_servers_per_gpu=2,
        base_port=23000,
        run_dir=tmp_path,
        episode_count=1024,
    )

    assert len(servers) == 16
    assert len(workers) == 256
    assert {spec.session_capacity for spec in servers} == {16}
    assert [spec.port for spec in servers] == list(range(23000, 23016))
    assert {
        (spec.gpu, spec.replica_index, spec.output_dir.name)
        for spec in servers
    } == {
        (gpu, replica, f"policy_server_{replica}")
        for gpu in range(8)
        for replica in range(2)
    }
    for worker in workers:
        replica = worker.local_rank % 2
        assert worker.server_rank == worker.gpu * 2 + replica
        assert worker.port == 23000 + worker.server_rank


def test_result_merge_deduplicates_resumed_episodes(tmp_path: Path) -> None:
    old = tmp_path / "old" / "result.json"
    new = tmp_path / "new" / "result.json"
    old.parent.mkdir()
    new.parent.mkdir()
    row = {
        "scene_id": "scene",
        "episode_id": "1",
        "success": 1.0,
        "spl": 0.5,
        "os": 1.0,
        "ne": 0.5,
        "min_distance": 0.5,
        "path_length": 5.0,
        "shortest_path_length": 4.0,
        "stopped": True,
        "success_distance": 1.0,
        "termination_kind": "model_stop",
    }
    old.write_text(json.dumps(row) + "\n", encoding="utf-8")
    new.write_text(json.dumps(row) + "\n", encoding="utf-8")

    rows = merge_habitat_results([old, new], tmp_path / "merged", native_success_distance_m=1.0)

    assert len(rows) == 1
    assert json.loads((tmp_path / "merged" / "summary.json").read_text())["length"] == 1


def test_threshold_spl_uses_initial_geodesic_distance() -> None:
    row = {
        "scene_id": "scene",
        "episode_id": "1",
        "success": 0.0,
        "spl": 0.0,
        "os": 0.0,
        "ne": 2.0,
        "min_distance": 1.0,
        "path_length": 10.0,
        "shortest_path_length": 5.0,
        "stopped": True,
        "success_distance": 1.0,
    }

    metrics = metrics_at_threshold([row], 3.0)

    assert metrics["sr"] == 1.0
    assert metrics["spl"] == 0.5
    assert metrics["invalid_count"] == 0


def test_non_finite_habitat_metrics_are_reported_as_invalid() -> None:
    row = {
        "scene_id": "scene",
        "episode_id": "1",
        "success": 0.0,
        "spl": float("nan"),
        "os": 0.0,
        "ne": float("inf"),
        "min_distance": float("inf"),
        "path_length": 1.0,
        "shortest_path_length": float("inf"),
        "stopped": False,
        "success_distance": 1.0,
    }

    metrics = metrics_at_threshold([row], 1.0)

    assert metrics["spl"] is None
    assert metrics["ne"] is None
    assert metrics["valid_count"] == 0
    assert metrics["invalid_count"] == 1
    assert metrics["invalid_episode_ids"] == ["1"]


def test_teacher_unavailable_is_resolved_but_excluded_from_navigation_metrics(
    tmp_path: Path,
) -> None:
    completed = {
        "scene_id": "scene",
        "episode_id": "1",
        "success": 1.0,
        "spl": 1.0,
        "os": 1.0,
        "ne": 0.0,
        "min_distance": 0.0,
        "path_length": 1.0,
        "shortest_path_length": 1.0,
        "stopped": True,
        "success_distance": 1.0,
        "termination_kind": "model_stop",
    }
    unavailable = {
        **completed,
        "episode_id": "2",
        "success": 0.0,
        "spl": 0.0,
        "termination_kind": "accepted_teacher_unavailable",
        "termination_reason": "target_unreachable",
    }

    summary = write_habitat_summary(
        [completed, unavailable],
        tmp_path,
        native_success_distance_m=1.0,
    )

    assert summary["resolved_total"] == 2
    assert summary["completed_total"] == 1
    assert summary["teacher_unavailable_total"] == 1
    assert summary["metrics_by_threshold"]["1m"]["count"] == 1


def test_resume_ignores_only_an_unterminated_partial_tail(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    row = {"scene_id": "scene", "episode_id": "1"}
    original = json.dumps(row) + "\n" + '{"scene_id":'
    path.write_text(original, encoding="utf-8")

    assert read_result_rows([path]) == [row]
    assert path.read_text(encoding="utf-8") == original


def test_result_reader_preserves_duplicate_diagnostics(tmp_path: Path) -> None:
    from tools.eval.consolidate_closed_loop_8shard import consolidate

    raw = tmp_path / "raw"
    shard = raw / "shard_0"
    shard.mkdir(parents=True)
    path = shard / "result.json"
    row = {
        "scene_id": "scene", "episode_id": "1", "success": 1.0,
        "spl": 0.5, "os": 1.0, "ne": 0.5, "min_distance": 0.5,
        "path_length": 8.0, "shortest_path_length": 4.0,
        "stopped": True, "success_distance": 1.0,
        "termination_kind": "model_stop",
    }
    resumed = {**row, "ne": 0.25, "min_distance": 0.25}
    path.write_text(json.dumps(row) + "\n" + json.dumps(resumed) + '\n{"scene_id":')
    diagnostics = {}

    assert read_result_rows([path], diagnostics=diagnostics) == [row]
    assert diagnostics == {
        "input_count": 2,
        "duplicate_episode_keys": [("scene", "1")],
    }

    summary = consolidate(raw, tmp_path / "final", "checkpoint", 1, 1)

    assert summary["episodes"] == 1
    assert summary["shard_counts"] == {"shard_0": 2}
    assert summary["duplicate_episode_ids"] == ["1"]
    assert summary["metrics_by_threshold"]["1m"]["count"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        '{"scene_id":\n' + json.dumps({"scene_id": "scene", "episode_id": "1"}) + "\n",
        '{"scene_id":\n',
    ],
)
@pytest.mark.parametrize("prepare_to_append", [False, True])
def test_resume_rejects_committed_or_non_tail_corruption(
    tmp_path: Path,
    payload: str,
    prepare_to_append: bool,
) -> None:
    path = tmp_path / "result.json"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match=r"result\.json:1"):
        read_result_rows([path], prepare_to_append=prepare_to_append)
    assert path.read_text(encoding="utf-8") == payload


def test_success_and_oracle_success_include_the_threshold_boundary() -> None:
    row = {
        "scene_id": "scene",
        "episode_id": "boundary",
        "success": 0.0,
        "spl": 0.0,
        "os": 0.0,
        "ne": 3.0,
        "min_distance": 3.0,
        "path_length": 5.0,
        "shortest_path_length": 4.0,
        "stopped": True,
        "success_distance": 1.0,
        "termination_kind": "model_stop",
    }

    metrics = metrics_at_threshold([row], 3.0)

    assert metrics["sr"] == 1.0
    assert metrics["os"] == 1.0
