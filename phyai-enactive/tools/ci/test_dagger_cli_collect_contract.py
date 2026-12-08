from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cli.app import run
from cli.commands import dagger
from enactive.data.dagger.schema import DaggerConfig
from tools.ci.fixtures.navbench_checkout import NAVBENCH_PATH, pin_navbench_checkout


ROOT = Path(__file__).resolve().parents[2]


def test_dagger_iterate_uses_rounds_and_output(tmp_path, capsys):
    plan_file = ROOT / "scripts/configs/dagger/enactive_dagger_stage.yaml"
    assert run(["--repo", str(ROOT), "--json", "dagger", "iterate", "first-checkpoint", "--config",
                str(plan_file.relative_to(ROOT)), "--rounds", "2", "--output", str(tmp_path), "--plan-only"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rounds"] == 2
    first, second = payload["plan"]
    assert first["input_checkpoint"] == "first-checkpoint"
    assert second["input_checkpoint"] == str(tmp_path / "round_000/train/checkpoint-latest")
    assert second["eval_dir"] == str(tmp_path / "round_001/eval")


@pytest.mark.parametrize(("yaml_source", "error"), [
    ("collect: {}", "Unknown DAgger plan fields: collect"),
    ("rounds: 0", "rounds must be a positive integer"),
    ("rounds: true", "rounds must be a positive integer"),
    ("rounds: 1\nrounds: 2", "duplicate key 'rounds'"),
    ("output: ''", "output must be a nonempty path"),
])
def test_dagger_iterate_rejects_unusable_yaml(tmp_path, capsys, yaml_source, error):
    plan_file = tmp_path / "stage.yaml"
    plan_file.write_text(yaml_source, encoding="utf-8")
    assert run(["--repo", str(ROOT), "dagger", "iterate", "checkpoint", "--config", str(plan_file), "--plan-only"]) == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["dense_gt", "oracle_dense", "gt_oracle_dense"])
def test_dagger_mode_aliases_are_rejected_by_cli_and_schema(mode, capsys) -> None:
    from cli.app import build_parser

    with pytest.raises(ValueError, match="dagger_mode must be one of"):
        DaggerConfig(dagger_mode=mode).validate()
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["dagger", "collect", "checkpoint", "--mode", mode])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def _ue_dagger_repository(tmp_path: Path) -> Path:
    """Build a minimal external checkout for offline DAgger contracts."""

    repo = tmp_path / "Enactive"
    repo.mkdir()
    (repo / "pyproject.toml").write_text(
        "[project]\nname='enactive'\n",
        encoding="utf-8",
    )
    (repo / "enactive").mkdir()
    navbench = repo / NAVBENCH_PATH
    (navbench / "pyproject.toml").parent.mkdir(parents=True)
    (navbench / "pyproject.toml").write_text(
        "[project]\nname='navbench'\n",
        encoding="utf-8",
    )
    interpreter = navbench / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interpreter.chmod(0o755)

    run_configs = navbench / "configs" / "benchmark" / "runs"
    run_configs.mkdir(parents=True)
    for task in ("pointnav", "vln", "objectnav"):
        payload = {
            "cluster": "${NAVBENCH_CLUSTER_CONFIG}",
            "agent": {
                "mode": "dagger",
                "checkpoint": "${ENACTIVE_CHECKPOINT_PATH}",
            },
            "dagger": {
                "owner": "external",
                "payload": "${ENACTIVE_DAGGER_PAYLOAD_PATH}",
                "payload_sha256": "${ENACTIVE_DAGGER_PAYLOAD_SHA256}",
            },
            "evaluation": {"jobs": [{"task": task, "split": "train"}]},
            "output": {"root": "${NAVBENCH_OUTPUT_ROOT}"},
        }
        (run_configs / f"enactive_{task}_dagger.yaml").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    cluster = (
        navbench
        / "configs"
        / "benchmark"
        / "clusters"
        / "enactive.template.yaml"
    )
    cluster.parent.mkdir(parents=True)
    cluster.write_text("{}\n", encoding="utf-8")
    pin_navbench_checkout(repo)
    return repo


def test_dagger_collect_uses_habitat_train_split(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "collect"),
            "--target",
            "1",
            "--ids",
            "1",
            "--gpus",
            "0",
            "--workers-per-gpu",
            "4",
            "--policy-servers-per-gpu",
            "2",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert command[command.index("--eval-split") + 1] == "train"
    assert command[command.index("--mode") + 1] == "dagger"
    assert "--success-distance" not in command
    assert command[command.index("--workers-per-gpu") + 1] == "4"
    assert command[command.index("--policy-servers-per-gpu") + 1] == "2"
    assert payload["env"]["ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M"] == "1.5"
    assert payload["env"]["ENACTIVE_DAGGER_TEACHER_LABEL_MODE"] == "habitat_replay"
    assert payload["env"]["HABITAT_DAGGER_TEACHER_MODE"] == "habitat_replay"


def test_dagger_collect_accepts_full_habitat_train_split(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "collect-all"),
            "--target",
            "0",
            "--gpus",
            "0",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert command[command.index("--ids") + 1] == ""
    assert command[command.index("--target") + 1] == "0"
    assert command[command.index("--eval-split") + 1] == "train"


def test_dagger_collect_keeps_gt_dense_on_reference_path_teacher(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "collect-dense"),
            "--target",
            "1",
            "--gpus",
            "0",
            "--mode",
            "gt_dense",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["env"]["ENACTIVE_DAGGER_TEACHER_LABEL_MODE"] == "reference_path"
    assert "HABITAT_DAGGER_TEACHER_MODE" not in payload["env"]


def test_dagger_collect_routes_evtbench_through_train_pool(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "evtbench",
            "--suite",
            "stt",
            "--prompt",
            "prompt.py",
            "--camera-profile",
            "scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml",
            "--output",
            str(tmp_path / "collect"),
            "--target",
            "3",
            "--ids",
            "6295,6296,6297",
            "--gpus",
            "0",
            "--policy-servers-per-gpu",
            "2",
            "--execute-corrections",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert "enactive.evaluation.online.evtbench_pool" in command
    assert Path(command[command.index("--evtbench-python") + 1]) == ROOT / ".venv/bin/python"
    assert command[command.index("--dataset-split") + 1] == "train"
    assert command[command.index("--action-execute-horizon") + 1] == "8"
    assert command[command.index("--camera-profile") + 1] == str(
        ROOT
        / "scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml"
    )
    assert command[command.index("--policy-servers-per-gpu") + 1] == "2"
    assert command[command.index("--policy-cpu-threads") + 1] == "2"
    assert command[command.index("--policy-inference-concurrency") + 1] == "1"
    indices = command.index("--episode-indices")
    assert command[indices + 1 : indices + 4] == ["6295", "6296", "6297"]
    assert payload["env"]["ENACTIVE_DAGGER_DIR"] == "dagger_samples"
    assert payload["env"]["ENACTIVE_DAGGER_TEACHER_LABEL_MODE"] == "evtbench_pose_replay"
    replay_config = payload["env"]["ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_PATH"]
    replay_sha256 = payload["env"]["ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_SHA256"]
    assert replay_config.endswith("scripts/configs/dagger/evtbench_pose_replay_teacher.yaml")
    assert len(replay_sha256) == 64
    assert command[command.index("--replay-teacher-mode") + 1] == "evtbench_pose_replay"
    assert command[command.index("--replay-teacher-config") + 1] == replay_config
    assert command[command.index("--replay-teacher-config-sha256") + 1] == replay_sha256
    assert "HABITAT_DAGGER_TEACHER_MODE" not in payload["env"]
    assert "--success-distance" not in command


@pytest.mark.parametrize("simulator,distance,expected", [
    ("habitat", "3.0", 0),
    ("habitat", "0", 2),
    ("habitat", "nan", 2),
    ("habitat", "inf", 2),
    ("evtbench", "3.0", 2),
    ("hm3d", "3.0", 2),
    ("ovon", "3.0", 2),
    ("ue", "3.0", 2),
])
def test_dagger_collect_habitat_success_distance(tmp_path, capsys, simulator, distance, expected):
    config = "scripts/eval/configs/vln_scalevln_no_oracle.yaml"
    code = run([
        "--repo", str(ROOT), "--dry-run", "--json", "dagger", "collect", "checkpoint",
        "--prompt", "prompt.py", "--output", str(tmp_path / "collect"), "--target", "1",
        "--gpus", "0", "--simulator", simulator, "--success-distance", distance,
        "--habitat-config", config,
    ])
    assert code == expected
    payload = json.loads(capsys.readouterr().out)
    if expected == 0:
        command = payload["command"]
        assert command[command.index("--success-distance") + 1] == "3.0"
        assert command[command.index("--habitat-config") + 1] == config
    else:
        assert "--success-distance" in payload["error"]


def test_dagger_collect_rejects_evtbench_camera_profile_for_other_simulators(
    tmp_path, capsys
) -> None:
    camera_profile = (
        "scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml"
    )
    for simulator in ("habitat", "ue"):
        exit_code = run(
            [
                "--repo",
                str(ROOT),
                "--json",
                "dagger",
                "collect",
                "checkpoint",
                "--simulator",
                simulator,
                "--prompt",
                "prompt.py",
                "--camera-profile",
                camera_profile,
                "--output",
                str(tmp_path / simulator),
            ]
        )

        assert exit_code == 2
        payload = json.loads(capsys.readouterr().out)
        assert "only valid with --simulator evtbench" in payload["error"]


def test_dagger_collect_rejects_single_step_student_only_for_evtbench(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "evtbench",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "evtbench"),
            "--target",
            "1",
            "--gpus",
            "0",
            "--single-step-student",
        ]
    )

    assert exit_code == 2
    payload = json.loads(capsys.readouterr().out)
    assert "full h8 spatial lookahead" in payload["error"]

    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "habitat"),
            "--target",
            "1",
            "--ids",
            "1",
            "--gpus",
            "0",
            "--single-step-student",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["env"]["ENACTIVE_DAGGER_SINGLE_STEP_STUDENT"] == "1"


def test_dagger_collect_routes_hm3d_manifest_and_single_step_contract(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo", str(ROOT), "--dry-run", "--json", "dagger", "collect", "checkpoint",
            "--simulator", "hm3d", "--prompt", "prompt.py", "--output", str(tmp_path / "out"),
            "--target", "20", "--gpus", "0", "1", "--workers-per-gpu", "2",
            "--hm3d-root", "/data/hm3d-v2", "--hm3d-python", "/env/bin/python",
            "--hm3d-subset-root", "/data/hm3d-v2/train/subsets/train-20k",
            "--execute-corrections", "--single-step-student",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert "enactive.evaluation.online.hm3d_pool" in command
    assert command[command.index("--eval-split") + 1] == "train"
    assert command[command.index("--mode") + 1] == "dagger"
    assert command[command.index("--hm3d-subset-root") + 1] == "/data/hm3d-v2/train/subsets/train-20k"
    assert command[command.index("--replay-teacher-mode") + 1] == "hm3d_navmesh_objectnav_v1"
    assert payload["env"]["ENACTIVE_DAGGER_TEACHER_LABEL_MODE"] == "hm3d_navmesh_objectnav_v1"
    assert payload["env"]["ENACTIVE_DAGGER_SINGLE_STEP_STUDENT"] == "1"
    assert payload["env"]["ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M"] == "0.1"


def test_dagger_collect_requires_hm3d_assisted_hard_failure(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo", str(ROOT), "--json", "dagger", "collect", "checkpoint",
            "--simulator", "hm3d", "--prompt", "prompt.py", "--output", str(tmp_path / "out"),
            "--target", "1", "--gpus", "0", "--hm3d-root", "/data/hm3d-v2",
            "--hm3d-python", "/env/bin/python", "--hm3d-subset-root", "/data/subset",
        ]
    )
    assert exit_code == 2
    assert "--execute-corrections" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("single_step", [False, True])
def test_dagger_collect_routes_ovon_manifest_with_student_h8_teacher_h1(tmp_path, capsys, single_step) -> None:
    exit_code = run(
        [
            "--repo", str(ROOT), "--dry-run", "--json", "dagger", "collect", "checkpoint",
            "--simulator", "ovon", "--prompt", "prompt.py", "--output", str(tmp_path / "out"),
            "--target", "20", "--gpus", "0", "--workers-per-gpu", "2",
            "--ovon-data-root", "/data/ovon", "--ovon-python", "/env/bin/python",
            "--ovon-subset-root", "/data/ovon/collected",
            "--ovon-scenes-dir", "/data/hm3d", "--execute-corrections",
            *(["--single-step-student"] if single_step else []),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert "enactive.evaluation.online.ovon_pool" in command
    assert command[command.index("--eval-split") + 1] == "train"
    assert command[command.index("--mode") + 1] == "dagger"
    assert command[command.index("--replay-teacher-mode") + 1] == "ovon_navmesh_objectnav_v1"
    assert payload["env"]["ENACTIVE_DAGGER_TEACHER_LABEL_MODE"] == "ovon_navmesh_objectnav_v1"
    assert payload["env"]["ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M"] == "0.25"
    assert payload["env"]["ENACTIVE_DAGGER_SINGLE_STEP_STUDENT"] == ("1" if single_step else "0")


@pytest.mark.parametrize(
    "extra",
    [["--action-execute-horizon", "1"]],
)
def test_dagger_collect_rejects_non_h8_ovon_student(tmp_path, capsys, extra) -> None:
    exit_code = run(
        [
            "--repo", str(ROOT), "--json", "dagger", "collect", "checkpoint",
            "--simulator", "ovon", "--prompt", "prompt.py", "--output", str(tmp_path / "out"),
            "--target", "1", "--gpus", "0", "--ovon-data-root", "/data/ovon",
            "--ovon-python", "/env/bin/python", "--ovon-subset-root", "/data/subset",
            "--ovon-scenes-dir", "/data/hm3d", "--execute-corrections", *extra,
        ]
    )
    assert exit_code == 2
    assert "OVON DAgger" in json.loads(capsys.readouterr().out)["error"]


def test_dagger_collect_routes_ue_ids_through_navbench(tmp_path, capsys, monkeypatch) -> None:
    repo = _ue_dagger_repository(tmp_path)
    monkeypatch.setattr(dagger, "resolve_hist_token_horizon", lambda checkpoint: 16)
    monkeypatch.setattr(
        dagger,
        "resolve_trajectory_representation",
        lambda checkpoint: "step_delta",
    )
    monkeypatch.setattr(dagger, "resolve_valid_action_dim", lambda checkpoint: 4)
    output = tmp_path / "ue-collect"
    exit_code = run(
        [
            "--repo",
            str(repo),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "ue",
            "--navbench-config",
            "configs/benchmark/runs/enactive_vln_dagger.yaml",
            "--navbench-cluster",
            "benchmarks/UE-Navigation-Benchmark/configs/benchmark/clusters/enactive.template.yaml",
            "--prompt",
            "prompt.py",
            "--output",
            str(output),
            "--ids",
            "episode-a,episode-b",
            "--query-server-during-oracle",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert "navbench.cli" in command
    assert "--limit" not in command
    assert [command[index + 1] for index, value in enumerate(command) if value == "--episode-id"] == [
        "episode-a",
        "episode-b",
    ]
    assert "--query-server-during-oracle" in command
    assert payload["env"]["ENACTIVE_CHECKPOINT_PATH"] == str((repo / "checkpoint").resolve())
    assert payload["env"]["NAVBENCH_OUTPUT_ROOT"] == str(output.resolve())
    assert payload["env"]["ENACTIVE_DAGGER_PAYLOAD_PATH"] == str(output.resolve() / "_runtime/dagger_config.json")
    assert len(payload["env"]["ENACTIVE_DAGGER_PAYLOAD_SHA256"]) == 64
    assert not output.exists()


def test_dagger_collect_ue_uses_target_as_navbench_limit(tmp_path, capsys, monkeypatch) -> None:
    repo = _ue_dagger_repository(tmp_path)
    monkeypatch.setattr(dagger, "resolve_hist_token_horizon", lambda checkpoint: 16)
    monkeypatch.setattr(
        dagger,
        "resolve_trajectory_representation",
        lambda checkpoint: "step_delta",
    )
    monkeypatch.setattr(dagger, "resolve_valid_action_dim", lambda checkpoint: 4)
    exit_code = run(
        [
            "--repo",
            str(repo),
            "--dry-run",
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "ue",
            "--navbench-config",
            "configs/benchmark/runs/enactive_pointnav_dagger.yaml",
            "--navbench-cluster",
            "benchmarks/UE-Navigation-Benchmark/configs/benchmark/clusters/enactive.template.yaml",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "ue-target"),
            "--target",
            "3",
        ]
    )

    assert exit_code == 0
    command = json.loads(capsys.readouterr().out)["command"]
    assert command[command.index("--limit") + 1] == "3"


def test_dagger_collect_ue_writes_complete_internal_artifact(tmp_path, monkeypatch) -> None:
    repo = _ue_dagger_repository(tmp_path)
    monkeypatch.setattr(dagger, "resolve_hist_token_horizon", lambda checkpoint: 16)
    monkeypatch.setattr(
        dagger,
        "resolve_trajectory_representation",
        lambda checkpoint: "step_delta",
    )
    monkeypatch.setattr(dagger, "resolve_valid_action_dim", lambda checkpoint: 4)
    monkeypatch.setattr(dagger, "run_process", lambda *args, **kwargs: 0)
    finalized = []
    monkeypatch.setattr(
        dagger,
        "finalize_dagger_sessions",
        lambda path: finalized.append(path)
        or {"output": str(path / "all_samples.jsonl"), "kept": 1},
    )
    output = tmp_path / "ue-artifact"
    exit_code = run(
        [
            "--repo",
            str(repo),
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "ue",
            "--navbench-config",
            "configs/benchmark/runs/enactive_objectnav_dagger.yaml",
            "--navbench-cluster",
            "benchmarks/UE-Navigation-Benchmark/configs/benchmark/clusters/enactive.template.yaml",
            "--prompt",
            "prompt.py",
            "--output",
            str(output),
            "--target",
            "1",
            "--execute-corrections",
        ]
    )

    assert exit_code == 0
    artifact = output / "_runtime/dagger_config.json"
    payload = artifact.read_bytes()
    config = DaggerConfig.from_json_bytes(payload)
    assert config.enabled is True
    assert config.execute_corrections is True
    assert config.model_path == str((repo / "checkpoint").resolve())
    assert config.prompt_path == str((repo / "prompt.py").resolve())
    assert config.output_dir == output / "dagger_samples"
    assert config.teacher_label_mode == "reference_path"
    assert len(hashlib.sha256(payload).hexdigest()) == 64
    assert finalized == [output / "dagger_samples"]


def test_ue_preflight_uses_cluster_env_and_does_not_finalize(tmp_path, monkeypatch) -> None:
    repo = _ue_dagger_repository(tmp_path)
    cluster = repo / NAVBENCH_PATH / "configs/benchmark/clusters/enactive.template.yaml"
    monkeypatch.setenv("NAVBENCH_CLUSTER_CONFIG", str(cluster))
    monkeypatch.setattr(dagger, "resolve_hist_token_horizon", lambda checkpoint: 16)
    monkeypatch.setattr(dagger, "resolve_trajectory_representation", lambda checkpoint: "step_delta")
    monkeypatch.setattr(dagger, "resolve_valid_action_dim", lambda checkpoint: 4)
    launches, finalized = [], []
    monkeypatch.setattr(dagger, "run_process", lambda args, command, **kwargs: launches.append(command) or 0)
    monkeypatch.setattr(dagger, "finalize_dagger_sessions", lambda path: finalized.append(path))
    assert run([
        "--repo", str(repo), "dagger", "collect", "checkpoint", "--simulator", "ue",
        "--navbench-config", "configs/benchmark/runs/enactive_vln_dagger.yaml",
        "--prompt", "prompt.py", "--output", str(tmp_path / "preflight"),
        "--target", "1", "--preflight",
    ]) == 0
    assert "--preflight" in launches[0]
    assert launches[0][launches[0].index("--cluster") + 1] == cluster
    assert finalized == []


def test_dagger_collect_ue_hard_failure_rejects_noncanonical_output(tmp_path, capsys) -> None:
    exit_code = run(
        [
            "--repo",
            str(ROOT),
            "--json",
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "ue",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "ue-map"),
            "--dataset-format",
            "map",
        ]
    )

    assert exit_code == 2
    payload = json.loads(capsys.readouterr().out)
    assert "only produces canonical JSONL" in payload["error"]


@pytest.mark.parametrize("entry", ["eval", "dagger"])
@pytest.mark.parametrize("source", ["shell", "env_file", "env_arg", "explicit"])
def test_ue_cluster_source_priority_and_dataset_root_are_shared(
    tmp_path, monkeypatch, capsys, entry, source,
):
    repo = _ue_dagger_repository(tmp_path)
    configs = repo / NAVBENCH_PATH / "configs/benchmark/runs"
    (configs / "enactive_vln.yaml").write_text("agent: {mode: run}\n", encoding="utf-8")
    local = repo / "local"
    local.mkdir()
    for name in ("shell", "env_file", "env_arg", "explicit"):
        (local / f"{name}.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("NAVBENCH_CLUSTER_CONFIG", "local/shell.yaml")
    monkeypatch.chdir(tmp_path)
    env_file = local / "machine.env"
    env_file.write_text("NAVBENCH_CLUSTER_CONFIG=local/env_file.yaml\n", encoding="utf-8")
    flags = ["--repo", str(repo), "--dry-run", "--json"]
    if source != "shell":
        flags.extend(["--env-file", str(env_file)])
    if source in {"env_arg", "explicit"}:
        flags.extend(["--env", "NAVBENCH_CLUSTER_CONFIG=local/env_arg.yaml"])
    monkeypatch.setattr(dagger, "_ue_dagger_artifact", lambda *args, **kwargs: (tmp_path / "payload.json", "0" * 64))
    monkeypatch.setattr(dagger, "finalize_dagger_sessions", lambda *args: pytest.fail("dry-run finalized"))
    if entry == "eval":
        flags.extend(["benchmark", "run", "--simulator", "ue", "--config", "configs/benchmark/runs/enactive_vln.yaml"])
    else:
        flags.extend(["dagger", "collect", "checkpoint", "--simulator", "ue", "--navbench-config", "configs/benchmark/runs/enactive_vln_dagger.yaml", "--prompt", "prompt.py", "--output", str(tmp_path / "collect"), "--target", "1"])
    if source == "explicit":
        flags.extend(["--navbench-cluster", "local/explicit.yaml"])
    flags.extend(["--dataset-root", "data/custom_navbench"])
    assert run(flags) == 0
    payload = json.loads(capsys.readouterr().out)
    command = payload["command"]
    assert payload["env"]["NAVBENCH_CLUSTER_CONFIG"] == str(local / f"{source}.yaml")
    assert command[command.index("--dataset-root") + 1] == str(repo / "data/custom_navbench")
    assert command.count("--cluster") == 1
    assert command[command.index("--cluster") + 1] == str(local / f"{source}.yaml")
    assert not {"--preflight", "--scene-category"}.intersection(command)
    assert not (tmp_path / "collect").exists()


@pytest.mark.parametrize("simulator", ["habitat", "evtbench"])
def test_dataset_root_is_rejected_outside_ue(tmp_path, capsys, simulator):
    assert run([
        "--repo", str(ROOT), "--dry-run", "--json", "dagger", "collect", "checkpoint",
        "--simulator", simulator, "--prompt", "prompt.py", "--output", str(tmp_path / "collect"),
        "--dataset-root", "data/custom_navbench",
    ]) == 2
    assert "only valid with --simulator ue" in json.loads(capsys.readouterr().out)["error"]


def test_dagger_collect_ue_does_not_finalize_failed_navbench(tmp_path, monkeypatch) -> None:
    repo = _ue_dagger_repository(tmp_path)
    monkeypatch.setattr(dagger, "resolve_hist_token_horizon", lambda checkpoint: 16)
    monkeypatch.setattr(
        dagger,
        "resolve_trajectory_representation",
        lambda checkpoint: "step_delta",
    )
    monkeypatch.setattr(dagger, "resolve_valid_action_dim", lambda checkpoint: 4)
    monkeypatch.setattr(dagger, "run_process", lambda *args, **kwargs: 9)

    def fail_if_called(path):
        raise AssertionError(f"unexpected finalization for {path}")

    monkeypatch.setattr(dagger, "finalize_dagger_sessions", fail_if_called)
    exit_code = run(
        [
            "--repo",
            str(repo),
            "dagger",
            "collect",
            "checkpoint",
            "--simulator",
            "ue",
            "--navbench-config",
            "configs/benchmark/runs/enactive_vln_dagger.yaml",
            "--navbench-cluster",
            "benchmarks/UE-Navigation-Benchmark/configs/benchmark/clusters/enactive.template.yaml",
            "--prompt",
            "prompt.py",
            "--output",
            str(tmp_path / "ue-failed"),
            "--target",
            "1",
        ]
    )

    assert exit_code == 9
