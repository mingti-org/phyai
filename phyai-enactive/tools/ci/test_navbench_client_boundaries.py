from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import yaml

from cli.app import build_parser
from cli.commands import benchmark
from cli.core.paths import python_executable
from enactive.runtime.client.dashboard import Dashboard, _PAGE
from enactive.runtime.client.navbench_live_view import (
    LIVE_VIEW_NAMES,
    NavBenchLiveViewError,
    NavBenchLiveViewSource,
    decode_live_view_snapshot,
)
from enactive.runtime.simulator.remote.ue.navbench_contract import (
    decision_calls,
    to_navbench_assignment,
    validate_cpp_reset_task,
)
from enactive.runtime.simulator.remote.ue.tasks import UETaskDataset
from enactive.runtime.simulator.remote.ue import worker_client


ROOT = Path(__file__).resolve().parents[2]
NAVBENCH_ROOT = ROOT / "benchmarks" / "UE-Navigation-Benchmark"
NAVBENCH_PACKAGE = NAVBENCH_ROOT / "src" / "navbench" / "__init__.py"
NAVBENCH_DATASET = ROOT / "data" / "datasets" / "eval" / "navbench" / "dataset.json"
UE_RL_CONFIGS = (
    "ue_validation_grpo_2ue_8slot.yaml",
    "ue_validation_ppo_2ue_8slot.yaml",
)


def _canonical_task_fixture() -> dict:
    goal = [10.0, 20.0, 30.0]
    return {
        "task_id": "pointnav_val_seen_fixture",
        "source_episode_id": "source_fixture",
        "dataset_id": "navbench_navigation",
        "task_type": "pointnav",
        "split": "val_seen",
        "scene_dataset": "scene_library",
        "scene_category": "Fixture",
        "scene_id": "fixture_scene",
        "scene_ref": "Fixture/fixture_scene",
        "start": {"x": 0.0, "y": 0.0, "z": 30.0, "yaw_deg": 0.0},
        "goal": {"x": goal[0], "y": goal[1], "z": goal[2]},
        "success_radius_cm": 100.0,
        "require_explicit_stop": False,
        "embodiment": "go2",
        "length_bin": "short",
        "policy_context": {
            "artifact_id": "fixture",
            "goal_xyz_cm": goal,
        },
        "evaluation_context": {
            "goal_position_cm": goal,
            "reference_id": "source_fixture",
            "reference_path_cm": [[0.0, 0.0, 30.0], goal],
            "success_radius_cm": 100.0,
        },
    }


def _follower_fixture() -> dict[str, object]:
    return {
        "name": "navbench-standard",
        "controller": "character_movement_waypoint_v1",
        "interpolation": "piecewise_linear",
        "target_speed_cm_s": 150.0,
        "max_acceleration_cm_s2": 420.0,
        "braking_deceleration_cm_s2": 650.0,
        "turn_rate_deg_s": 80.0,
        "position_tolerance_cm": 2.0,
        "yaw_tolerance_deg": 3.0,
        "sample_spacing_cm": 5.0,
        "settle_linear_speed_cm_s": 1.0,
        "settle_position_delta_cm": 0.1,
        "settle_yaw_delta_deg": 0.05,
        "settle_required_ticks": 3,
        "settle_timeout_sec": 3.0,
        "chunk_timeout_min_sec": 6.0,
        "chunk_timeout_margin_sec": 2.0,
        "no_progress_timeout_sec": 2.0,
    }


def _project_assignment(
    row: dict, *, follower: dict[str, object] | None = None
) -> dict:
    follower = _follower_fixture() if follower is None else follower
    assignment = to_navbench_assignment(
        row,
        assignment_id="assignment",
        env_id="worker-slot00",
        gateway_url="http://127.0.0.1:9000",
        follower=follower,
        max_episode_steps=513,
        chunk_execute_horizon=16,
        timeout_sec=123.0,
        slot_index=0,
    )
    assert assignment["model_max_chunks"] == 33
    assert assignment["task"]["budget"] == {
        "max_path_length_cm": None,
        "max_decision_calls": 33,
        "max_elapsed_sec": 123.0,
        "path_ratio": None,
    }
    assert assignment["follower"] == follower
    assert "scene_ref" not in assignment["task"]
    assert "reference_path_cm" not in assignment["task"]["evaluation_context"]
    return assignment


def _benchmark_repository(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    repo = tmp_path / "Enactive"
    navbench = repo / benchmark.NAVBENCH_RELATIVE_ROOT
    navbench.mkdir(parents=True)
    (navbench / "pyproject.toml").write_text(
        "[project]\nname='navbench'\n", encoding="utf-8"
    )
    config = navbench / "configs" / "benchmark" / "runs" / "enactive.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("adapter: {host: 0.0.0.0, port: 8700}\n", encoding="utf-8")
    interpreter = navbench / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interpreter.chmod(0o755)
    return repo, navbench, config, interpreter


def _benchmark_args(
    repo: Path, navbench: Path, config: Path, interpreter: Path, **overrides
) -> argparse.Namespace:
    values = {
        "repo": repo,
        "simulator": "ue",
        "navbench_python": interpreter,
        "config": str(config.relative_to(navbench)),
        "task": None,
        "split": None,
        "limit": None,
        "benchmark_profile": None,
        "startup_timeout_sec": None,
        "run_timeout_sec": None,
        "resume_from": None,
        "no_visualize": False,
        "dashboard": False,
        "dashboard_port": 18080,
        "dashboard_slot": 0,
        "dry_run": False,
        "print_cmd": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _set_gitlink_result(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
) -> None:
    (repo / ".git").mkdir()
    expected_path = benchmark.NAVBENCH_RELATIVE_ROOT.as_posix()

    def fake_run(command, *, capture_output, check, text):
        assert command == [
            "git",
            "-C",
            str(repo.resolve()),
            "ls-files",
            "--stage",
            "--",
            expected_path,
        ]
        assert capture_output is True
        assert check is False
        assert text is True
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=f"{mode} {'1' * 40} 0\t{expected_path}\n",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", fake_run)


def test_resolve_navbench_accepts_initialized_gitlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    _set_gitlink_result(repo, monkeypatch, mode="160000")

    root, resolved_interpreter = benchmark.resolve_navbench(
        _benchmark_args(repo, navbench, config, interpreter)
    )

    assert root == navbench.resolve()
    assert resolved_interpreter == interpreter.absolute()
    assert benchmark.resolve_navbench_config(root, config) == config.resolve()


def test_resolve_navbench_rejects_non_gitlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    _set_gitlink_result(repo, monkeypatch, mode="100644")

    with pytest.raises(benchmark.CliError, match="is not an Enactive gitlink"):
        benchmark.resolve_navbench(
            _benchmark_args(repo, navbench, config, interpreter)
        )


def test_resolve_navbench_config_rejects_path_outside_submodule(
    tmp_path: Path,
) -> None:
    _, navbench, _, _ = _benchmark_repository(tmp_path)
    external_config = tmp_path / "external.yaml"
    external_config.write_text("adapter: {port: 8700}\n", encoding="utf-8")

    with pytest.raises(
        benchmark.CliError,
        match="must be inside the initialized submodule",
    ):
        benchmark.resolve_navbench_config(navbench.resolve(), external_config)


def test_benchmark_cli_uses_mode_then_simulator_axis(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "benchmark",
            "run",
            "--simulator",
            "ue",
            "--config",
            "configs/benchmark/runs/enactive_pointnav.yaml",
        ]
    )
    assert args.benchmark_mode == "run"
    assert args.simulator == "ue"
    assert args.func is benchmark.run_benchmark
    assert benchmark.BENCHMARK_CLIENTS == {"ue": benchmark._run_navbench_ue}


def test_python_executable_discovers_windows_project_venv(tmp_path: Path) -> None:
    interpreter = tmp_path / ".venv" / "Scripts" / "python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"python")
    interpreter.chmod(0o755)
    assert python_executable(tmp_path) == str(interpreter)


def test_benchmark_command_delegates_to_submodule_with_source_layout(
    tmp_path: Path,
) -> None:
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    resume_from = tmp_path / "previous-run"
    args = _benchmark_args(
        repo,
        navbench,
        config,
        interpreter,
        task="vln",
        split="val_unseen",
        limit=3,
        resume_from=resume_from,
        dashboard=True,
        dashboard_slot=2,
    )
    command, cwd, env = benchmark.navbench_command(args, config=config)
    assert command[:5] == [
        interpreter.absolute(),
        "-m",
        "navbench.cli",
        "benchmark",
        "run",
    ]
    assert command[-2:] == ["--live-view-slot", "2"]
    resume_index = command.index("--resume-from")
    assert command[resume_index + 1] == str(resume_from.resolve())
    dataset_index = command.index("--dataset-root")
    assert command[dataset_index + 1] == repo.resolve() / "data/datasets/eval/navbench"
    assert cwd == navbench.resolve()
    assert env["ENACTIVE_ROOT"] == str(repo.resolve())
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(
        (navbench / "src").resolve()
    )


@pytest.mark.parametrize("use_override", [False, True])
def test_navbench_command_keeps_effective_pythonpath(tmp_path, monkeypatch, use_override):
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    env_file = tmp_path / "benchmark.env"
    env_file.write_text("PYTHONPATH=/env-file\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", "/inherited")
    args = _benchmark_args(
        repo, navbench, config, interpreter, env_file=env_file,
        env=["PYTHONPATH=/explicit"] if use_override else [],
    )

    _, _, environment = benchmark.navbench_command(args, config=config)

    caller_path = "/explicit" if use_override else "/env-file"
    assert environment["PYTHONPATH"].split(os.pathsep) == [str(navbench / "src"), caller_path]


def test_benchmark_run_rejects_dagger_template(tmp_path: Path) -> None:
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    config.write_text(
        "agent: {mode: dagger}\nadapter: {host: 0.0.0.0, port: 8700}\n",
        encoding="utf-8",
    )

    with pytest.raises(benchmark.CliError, match="dagger collect --simulator ue"):
        benchmark._run_navbench_ue(
            _benchmark_args(repo, navbench, config, interpreter)
        )


def test_benchmark_cli_forwards_supported_dataset_episode_and_retry_options(tmp_path):
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    cluster = tmp_path / "cluster.yaml"
    cluster.write_text("{}\n", encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args([
        "benchmark", "run", "--simulator", "ue", "--config", str(config),
        "--navbench-python", str(interpreter), "--navbench-cluster", str(cluster),
        "--dataset-root", "custom-data", "--episode-id", "episode-a", "--episode-id", "episode-b",
        "--resume-from", str(tmp_path / "previous"),
        "--retry-termination-reason", "runtime_error", "--retry-termination-reason", "timeout",
        "--retry-scene-ref", "Fixture/scene-a", "--retry-scene-ref", "Fixture/scene-b",
    ])
    args.repo = repo
    command, cwd, env = benchmark.navbench_command(args, config=config)
    assert cwd == navbench.resolve()
    assert env["NAVBENCH_CLUSTER_CONFIG"] == str(cluster.resolve())
    assert command[command.index("--dataset-root") + 1] == repo / "custom-data"
    for flag, values in (
        ("--episode-id", ["episode-a", "episode-b"]),
        ("--retry-termination-reason", ["runtime_error", "timeout"]),
        ("--retry-scene-ref", ["Fixture/scene-a", "Fixture/scene-b"]),
    ):
        assert [command[i + 1] for i, value in enumerate(command) if value == flag] == values
    assert command[command.index("--cluster") + 1] == cluster.resolve()
    assert not {"--preflight", "--scene-category"}.intersection(command)


@pytest.mark.parametrize("overrides,error", [
    ({"episode_id": ["episode-a"], "limit": 1}, "cannot be combined"),
    ({"retry_termination_reason": ["runtime_error"]}, "require --resume-from"),
    ({"retry_scene_ref": ["Fixture/scene-a"]}, "require --resume-from"),
])
def test_benchmark_rejects_invalid_episode_selection_before_launch(tmp_path, overrides, error):
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    args = _benchmark_args(repo, navbench, config, interpreter, **overrides)
    with pytest.raises(benchmark.CliError, match=error):
        benchmark.navbench_command(args, config=config)


def test_ue_preflight_and_cluster_are_forwarded_without_starting_dashboard(tmp_path, monkeypatch):
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    cluster = tmp_path / "cluster.yaml"
    cluster.write_text("{}")
    calls = []
    monkeypatch.setattr(benchmark, "run_process", lambda args, command, **kwargs: calls.append(command) or 0)
    monkeypatch.setattr(benchmark, "_observer_components", lambda: pytest.fail("preflight started dashboard"))
    args = _benchmark_args(repo, navbench, config, interpreter, preflight=True,
                           navbench_cluster=cluster, dashboard=True, dataset_root=Path("custom-data"),
                           resume_from=tmp_path / "previous",
                           episode_id=["episode-a", "episode-b"], scene_category="BUPT",
                           retry_termination_reason=["runtime_error"], retry_scene_ref=["BUPT/BUPT_0018"])
    assert benchmark.run_benchmark(args) == 0
    assert "--preflight" in calls[0]
    assert calls[0][calls[0].index("--cluster") + 1] == cluster
    assert calls[0][calls[0].index("--dataset-root") + 1] == repo / "custom-data"
    selected = calls[0]
    assert [selected[i + 1] for i, value in enumerate(selected) if value == "--episode-id"] == ["episode-a", "episode-b"]
    for flag, value in (("--scene-category", "BUPT"), ("--retry-termination-reason", "runtime_error"), ("--retry-scene-ref", "BUPT/BUPT_0018")):
        assert selected[selected.index(flag) + 1] == value


def test_dashboard_url_comes_from_navbench_resolved_summary(tmp_path, monkeypatch):
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    def resolve(command, **kwargs):
        assert command[-1] == "--dry-run"
        assert kwargs["env"]["ENACTIVE_ROOT"] == str(repo)
        return subprocess.CompletedProcess(command, 0, '{"endpoints":{"adapter_local_url":"http://192.0.2.10:18800"}}', '')
    monkeypatch.setattr(benchmark.subprocess, "run", resolve)
    args = _benchmark_args(repo, navbench, config, interpreter)
    assert benchmark.navbench_adapter_url(args, config) == "http://192.0.2.10:18800"


@pytest.mark.skipif(
    not NAVBENCH_PACKAGE.is_file(),
    reason="NavBench checkout is not available",
)
def test_external_dagger_templates_are_single_train_jobs() -> None:
    for task in ("pointnav", "vln", "objectnav"):
        config = (
            NAVBENCH_ROOT
            / "configs"
            / "benchmark"
            / "runs"
            / f"enactive_{task}_dagger.yaml"
        )
        benchmark.validate_external_dagger_template(config)


def test_benchmark_dashboard_is_observer_and_preserves_child_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, navbench, config, interpreter = _benchmark_repository(tmp_path)
    events: list[object] = []
    monkeypatch.setattr(benchmark, "navbench_adapter_url", lambda args, config: "http://192.0.2.10:8800")

    class FakeDashboard:
        def __init__(self, **kwargs):
            events.append(("dashboard_init", kwargs))

        def start(self):
            events.append("dashboard_start")
            return self

        def stop(self):
            events.append("dashboard_stop")

    class FakeSource:
        def __init__(self, url, dashboard):
            events.append(("source_init", url, dashboard))

        def start(self):
            events.append("source_start")
            return self

        def stop(self):
            events.append("source_stop")

    monkeypatch.setattr(
        benchmark,
        "_observer_components",
        lambda: (FakeDashboard, FakeSource),
    )
    monkeypatch.setattr(
        benchmark,
        "run_process",
        lambda args, command, *, env=None, cwd=None: events.append(
            ("child", command, cwd, env)
        )
        or 23,
    )
    status = benchmark.run_benchmark(
        _benchmark_args(
            repo,
            navbench,
            config,
            interpreter,
            dashboard=True,
            dashboard_slot=3,
        )
    )
    assert status == 23
    assert events[0][0] == "dashboard_init"
    assert events[0][1]["observer_mode"] is True
    assert events[0][1]["server_url"] == "http://192.0.2.10:8800/v1/live-view/snapshot"
    assert next(event[1] for event in events if isinstance(event, tuple) and event[0] == "source_init") == events[0][1]["server_url"]
    assert events[-2:] == ["source_stop", "dashboard_stop"]


def test_benchmark_help_loads_without_site_packages() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-S", "-m", "cli", "benchmark", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "run" in result.stdout


def _png(color: tuple[int, int, int] = (30, 60, 90)) -> str:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _snapshot(
    *,
    sequence: int = 1,
    episode: str = "episode-a",
    position: list[float] | None = None,
    yaw: float = 30.0,
) -> dict:
    return {
        "schema": "navbench.live-view",
        "schema_version": 1,
        "sequence": sequence,
        "assignment_id": f"assignment-{episode}",
        "env_id": "worker-0",
        "episode_id": episode,
        "slot_index": 2,
        "step_id": sequence - 1,
        "position_cm": position or [100.0, 200.0, 20.0],
        "yaw_deg": yaw,
        "views": {name: _png() for name in LIVE_VIEW_NAMES},
        "task_type": "vln",
        "instruction": "walk to the red chair",
        "scene": "scenes/example",
        "decision_source": "model",
        "trajectory": [[0.1, 0.0, 0.0, 0.0]],
        "execution_event": {"type": "collision_blocked"},
        "collision": True,
        "external_dagger": {"execution_kind": "teacher_motion"},
        "termination_kind": "",
        "termination_reason": "",
        "terminated": False,
    }


def test_live_view_decodes_exact_views_and_tracks_ue_local_pose() -> None:
    snapshot, views = decode_live_view_snapshot(_snapshot())
    assert snapshot["slot_index"] == 2
    assert tuple(views) == LIVE_VIEW_NAMES
    assert all(view.shape == (3, 4, 3) for view in views.values())

    class FakeDashboard:
        observer_mode = True

        def __init__(self) -> None:
            self.instructions: list[str] = []
            self.updates: list[dict] = []

        def set_instruction(self, value: str) -> None:
            self.instructions.append(value)

        def update_live_views(self, views, pose, **kwargs) -> None:
            self.updates.append({"views": views, "pose": list(pose), **kwargs})

        def set_server_status(self, *args, **kwargs) -> None:
            return None

    dashboard = FakeDashboard()
    source = NavBenchLiveViewSource(
        "http://127.0.0.1:8700/v1/live-view/snapshot",
        dashboard,
        session=object(),
    )
    source.consume_snapshot(_snapshot())
    source.consume_snapshot(
        _snapshot(sequence=2, position=[250.0, 350.0, 20.0], yaw=45.0)
    )
    assert dashboard.updates[-1]["pose"] == [1.5, -1.5, -15.0]
    assert list(dashboard.updates[-1]["views"]) == list(LIVE_VIEW_NAMES)
    assert dashboard.updates[-1]["meta"]["dagger_execution_kind"] == "teacher_motion"
    assert dashboard.updates[-1]["meta"]["collision"] is True

    source.consume_snapshot(
        _snapshot(
            sequence=3,
            episode="episode-b",
            position=[9.0, 8.0, 7.0],
            yaw=-20.0,
        )
    )
    assert dashboard.updates[-1]["pose"] == [0.0, -0.0, -0.0]

    invalid = _snapshot()
    invalid["views"].pop("rear")
    with pytest.raises(NavBenchLiveViewError, match="exactly"):
        decode_live_view_snapshot(invalid)


def test_observer_dashboard_rejects_all_control_writes() -> None:
    httpx = pytest.importorskip("httpx")

    observer = Dashboard(autostart=False, observer_mode=True)

    async def exercise_routes() -> list[int]:
        transport = httpx.ASGITransport(app=observer._app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://dashboard.test",
        ) as client:
            responses = [
                await client.post("/instruction", json={"instruction": "move"}),
                await client.post("/control", json={"action": "resume"}),
                await client.post(
                    "/settings",
                    json={"stop_endpoint_threshold_m": 0.4},
                ),
            ]
        return [response.status_code for response in responses]

    assert asyncio.run(exercise_routes()) == [403, 403, 403]
    assert observer.get_instruction() == ("", 0)
    assert "updateObserverMode" in _PAGE


def test_rl_projector_matches_public_worker_wire_fixture() -> None:
    row = _canonical_task_fixture()
    assignment = _project_assignment(row)
    reset_task = dict(assignment["task"])
    reset_task["task_id"] = assignment["task_id"]
    reset_task["scene_ref"] = assignment["scene_ref"]
    assert validate_cpp_reset_task(reset_task) == reset_task
    assert reset_task["scene_ref"] == row["scene_ref"]


@pytest.mark.skipif(
    not NAVBENCH_PACKAGE.is_file(),
    reason="NavBench checkout is not available",
)
def test_rl_projector_round_trips_through_navbench_public_worker_contract() -> None:
    row = _canonical_task_fixture()
    assignment = _project_assignment(row)

    source = NAVBENCH_ROOT / "src"
    sys.path.insert(0, str(source))
    try:
        from navbench.environment.hosting.supervisor_protocol import TaskAssignment

        decoded = TaskAssignment.from_dict(assignment)
        assert decoded.to_dict() == assignment
        reset_task = dict(assignment["task"])
        reset_task["task_id"] = assignment["task_id"]
        reset_task["scene_ref"] = assignment["scene_ref"]
        if importlib.util.find_spec("flask") is not None:
            from navbench.environment.hosting.worker import build_bench_config

            built_task = build_bench_config([decoded])["tasks"][0]
            assert all(built_task[key] == value for key, value in reset_task.items())
            reset_task = built_task
    finally:
        sys.path.remove(str(source))
    assert validate_cpp_reset_task(reset_task) == reset_task
    assert reset_task["scene_ref"] == row["scene_ref"]


def test_rl_budget_uses_primitive_step_ceiling() -> None:
    assert decision_calls(512, 16) == 32
    assert decision_calls(513, 16) == 33
    with pytest.raises(ValueError, match="positive"):
        decision_calls(0, 16)


@pytest.mark.parametrize("config_name", UE_RL_CONFIGS)
def test_ue_rl_validation_config_matches_pinned_dataset_contract(
    config_name: str,
) -> None:
    config_path = ROOT / "scripts" / "configs" / "rl" / config_name
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ue = payload["env"]["ue"]
    from enactive.training.rl.backends.ue import UEBackend

    assert "task_type" not in ue
    assert (ue["dataset_id"], UEBackend.navigation_task, ue["split"]) == ("navbench_navigation", "pointnav", "val_seen")
    backend_source = (ROOT / "enactive/training/rl/backends/ue.py").read_text(
        encoding="utf-8"
    )
    assert "requires the canonical split" not in backend_source


@pytest.mark.skipif(
    not NAVBENCH_PACKAGE.is_file() or not NAVBENCH_DATASET.is_file(),
    reason="NavBench checkout or external evaluation dataset is not available",
)
@pytest.mark.parametrize("config_name", UE_RL_CONFIGS)
def test_ue_rl_validation_config_matches_installed_navbench_split(
    config_name: str,
) -> None:
    from enactive.training.rl.backends.ue import UEBackend

    config_path = ROOT / "scripts" / "configs" / "rl" / config_name
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ue = payload["env"]["ue"]
    dataset = UETaskDataset(
        NAVBENCH_ROOT,
        ROOT / "data/datasets/eval/navbench",
        dataset_id=ue["dataset_id"],
        task_type=UEBackend.navigation_task,
        split=ue["split"],
    )
    assert dataset.tasks


def test_ue_rl_refill_uses_canonical_scene_ref_status_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = {
        "active_batch_id": "batch-a",
        "active_scene_ref": "BUPT/BUPT_0002",
        "resolved_scene_key": "lcc:BUPT/BUPT_0002",
        "active_slot_states": {
            "0": {"refillable": True},
            "1": {"refillable": False},
        },
    }
    monkeypatch.setattr(worker_client, "get_worker_status", lambda *args, **kwargs: status)
    target = worker_client.wait_for_worker_refill_target(
        "http://worker",
        batch_id="batch-a",
        slot_indices=[0],
        scene_ref="BUPT/BUPT_0002",
        timeout=0.2,
        poll_interval=0.01,
    )
    assert target["mode"] == "refill"

    calls: list[tuple] = []
    monkeypatch.setattr(
        worker_client,
        "post_worker_control",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {"ok": True},
    )
    assignment = {"assignment_id": "a", "scene_ref": "BUPT/BUPT_0002"}
    payload = {
        "batch_id": "batch-a",
        "scene_ref": "BUPT/BUPT_0002",
        "assignments": [assignment],
    }
    assert worker_client.refill_worker_slots("http://worker", payload)["ok"] is True
    assert calls[0][0][1:3] == ("refill_slots", payload)
    with pytest.raises(ValueError, match="scene_key is not public wire"):
        worker_client.refill_worker_slots(
            "http://worker",
            {**payload, "scene_key": "legacy"},
        )

    env_source = (ROOT / "enactive/training/rl/env_workers/ue.py").read_text(encoding="utf-8")
    refill_section = env_source.split('elif mode == "refill":', 1)[1].split(
        'else:\n                raise RuntimeError', 1
    )[0]
    assert '"scene_ref": scene_ref' in refill_section
    assert '"scene_key": scene_ref' not in refill_section


def test_navbench_dependencies_stop_at_client_and_ue_rl_boundaries() -> None:
    client_sources = [
        ROOT / "cli/commands/benchmark.py",
        ROOT / "enactive/runtime/client/navbench_live_view.py",
        ROOT / "enactive/runtime/simulator/remote/ue/navbench_contract.py",
        ROOT / "enactive/runtime/simulator/remote/ue/tasks.py",
    ]
    for path in client_sources:
        text = path.read_text(encoding="utf-8")
        assert "enactive.runtime.inference" not in text
        assert "runtime_family" not in text
    for relative in (
        "enactive/runtime/inference/service.py",
        "enactive/runtime/inference/navigation/handler.py",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "navbench_contract" not in text
        assert "NAVBENCH_" not in text

    benchmark_source = (ROOT / "cli/commands/benchmark.py").read_text(
        encoding="utf-8"
    )
    assert "if simulator" not in benchmark_source
    for relative in (
        "docs/closed_loop/simulator.md",
        "docs/development/add_simulator.md",
    ):
        assert "Source/test1" not in (ROOT / relative).read_text(encoding="utf-8")


@pytest.mark.skipif(
    not NAVBENCH_PACKAGE.is_file(),
    reason="Real NavBench router/agent integration requires the optional private checkout (NAVBENCH_READ_TOKEN in CI)",
)
def test_navbench_external_handshake_uses_main_session_health(monkeypatch):
    """The real child router/agent accept main's concurrency-based service."""
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    from enactive.data.dagger.schema import DaggerConfig
    from enactive.runtime.inference.common.precision import load_inference_runtime
    from enactive.runtime.inference.navigation.artifacts import EpisodeArtifactWriter
    from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler
    from enactive.runtime.inference.navigation.high_policy import HighPolicyConfig
    from enactive.runtime.inference.navigation.session_runtime import SessionRuntimeRegistry
    from enactive.runtime.inference.service import create_policy_app

    monkeypatch.syspath_prepend(str(NAVBENCH_ROOT / "src"))
    from navbench.agents.canonical_http import CanonicalHTTPAgent
    from navbench.agents.config import load_agent_profile
    from navbench.agents.hosting.router import CanonicalReplicaRouter, ReplicaTarget

    handler = NavigationPolicyHandler.__new__(NavigationPolicyHandler)
    handler.config = SimpleNamespace(
        low_policy_mode="model", prompt_path="cot_current4view_only.py",
        visual_memory_config={}, visual_memory_history_diagnostics={},
        high_policy=HighPolicyConfig(), policy_memory_mode="episode",
    )
    handler.model = SimpleNamespace()
    handler.stream_capabilities = None
    handler.collector_config = DaggerConfig()
    handler.inference_runtime = load_inference_runtime(compute_precision="fp32")
    handler.dtype = handler.inference_runtime.precision.compute_dtype
    handler.adapter = SimpleNamespace(name="canonical")
    handler.num_understander_images = 1
    handler.prompt_module = SimpleNamespace(CURRENT_VIEW_NAMES=("front", "left", "right", "rear"))
    handler.session_registry = SessionRuntimeRegistry(
        lambda _: None, session_capacity=8, inference_concurrency=2,
        failure_factory=lambda _kind, message: {"error": message},
    )
    handler.artifact_writer = EpisodeArtifactWriter(queue_capacity=8)

    async def close():
        await handler.session_registry.close()
        await handler.artifact_writer.close()

    app = create_policy_app(status=handler.server_status, act=lambda _: {}, close=close)
    with TestClient(app) as transport:
        health = transport.get("/health").json()
        assert health["session_capacity"] == 8
        assert health["inference_runtime"] == {"compute_precision": "fp32"}
        assert not {"max_batch_size", "batch_size_histogram", "batch_scheduler"} & health.keys()
        router = CanonicalReplicaRouter(
            [ReplicaTarget("external-0", "http://testserver", capacity=8)],
            transport=transport,
        )
        assert router.app.test_client().get("/health").get_json()["session_capacity"] == 8
        agent = CanonicalHTTPAgent(
            agent_profile=load_agent_profile("enactive"), endpoint="http://testserver",
            connect_timeout_s=1, request_timeout_s=5, motion_yaw_tolerance_deg=3,
            session=transport,
        )
        assert agent.endpoint == "http://testserver"
        with pytest.raises(ValueError, match="capacity is smaller"):
            CanonicalReplicaRouter(
                [ReplicaTarget("overcommitted", "http://testserver", capacity=9)],
                transport=transport,
            )
