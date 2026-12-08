from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _cli(*args: str) -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "cli", *args],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    return completed.stdout


def test_online_client_help_exposes_unified_arguments_only() -> None:
    help_text = _cli("online", "client", "--help")

    for expected in (
        "--env-url",
        "--env-profile",
        "--camera-profile",
        "--env-variant",
        "--env-config",
        "--env-root",
        "--env-python",
        "--action-execute-horizon",
        "--action-chunking",
        "--env-perception-resolution",
        "--net-iface",
        "--episodes",
        "--camera-views",
        "--camera-map",
        "--image-width",
        "--image-height",
        "--server-url",
        "--disable-motion",
        "--navigation-task",
        "--save-snapshots",
    ):
        assert expected in help_text

    for stale in (
        "--go2-iface",
        "--go2-camera-views",
        "--go2-fourcam-map",
        "--ue-bridge-url",
        "--habitat-config",
        "--habitat-root",
        "--num-episodes",
        "--server-ssh-target",
        "--server-ssh-port",
        "--server-ssh-remote-host",
        "--server-ssh-remote-port",
        "--server-dashboard-port",
        "--enable-motion",
        "--no-save-frames",
        "--no-save-video",
    ):
        assert stale not in help_text


def test_online_client_cli_does_not_import_torch(tmp_path: Path) -> None:
    (tmp_path / "torch.py").write_text(
        'raise RuntimeError("online client imported torch")\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(REPO_ROOT)))

    completed = subprocess.run(
        [sys.executable, "-m", "cli", "online", "client", "--help"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )

    assert "--backend" in completed.stdout


def test_online_client_unified_go2_arguments_expand_to_driver_flags() -> None:
    output = _cli(
        "online",
        "client",
        "--backend",
        "go2",
        "--server-url",
        "http://server:9998/act",
        "--instruction",
        "test",
        "--net-iface",
        "eth0",
        "--camera-views",
        "front,left,right,rear",
        "--image-width",
        "480",
        "--image-height",
        "270",
        "--dry-run",
        "--print-cmd",
    )

    assert "--go2-iface eth0" in output
    assert "--go2-camera-views front,left,right,rear" in output
    assert "--cam-width 480" in output
    assert "--go2-fourcam-width 480" in output
    assert "--cam-height 270" in output
    assert "--go2-fourcam-height 270" in output


def test_online_client_unified_habitat_and_ue_arguments_expand_to_driver_flags() -> None:
    habitat = _cli(
        "online",
        "client",
        "--backend",
        "habitat",
        "--server-url",
        "http://127.0.0.1:9998/act",
        "--env-root",
        "benchmarks/Habitat-Navigation-Benchmark",
        "--env-config",
        "scripts/eval/configs/vln_r2r_no_oracle.yaml",
        "--episodes",
        "2",
        "--dry-run",
        "--print-cmd",
    )
    assert "--env-root benchmarks/Habitat-Navigation-Benchmark" in habitat
    assert "--env-config scripts/eval/configs/vln_r2r_no_oracle.yaml" in habitat
    assert "--num-episodes 2" in habitat

    ue = _cli(
        "online",
        "client",
        "--backend",
        "ue",
        "--server-url",
        "http://server:9998/act",
        "--env-url",
        "http://127.0.0.1:8900",
        "--episodes",
        "1",
        "--dry-run",
        "--print-cmd",
    )
    assert "--ue-bridge-url http://127.0.0.1:8900" in ue
    assert "--num-episodes 1" in ue


def test_online_client_exposes_mujoco_as_a_composed_environment(tmp_path: Path) -> None:
    env_root = tmp_path / "libero"
    env_python = tmp_path / "libero-env" / "bin" / "python"
    output = _cli(
        "online",
        "client",
        "--backend",
        "mujoco",
        "--env-profile",
        "libero",
        "--env-variant",
        "pro",
        "--env-config",
        "libero_10_task",
        "--env-root",
        str(env_root),
        "--env-python",
        str(env_python),
        "--action-execute-horizon",
        "5",
        "--env-seed",
        "0",
        "--env-max-steps",
        "10000",
        "--env-perception-resolution",
        "1024",
        "--dry-run",
        "--print-cmd",
    )

    assert "--backend mujoco" in output
    assert "--env-profile libero" in output
    assert "--env-variant pro" in output
    assert "--env-config libero_10_task" in output
    assert f"--env-root {env_root}" in output
    assert f"--env-python {env_python}" in output
    assert "--action-execute-horizon 5" in output
    assert "--env-seed 0" in output
    assert "--env-max-steps 10000" in output
    assert "--env-perception-resolution 1024" in output


def test_online_client_keeps_evtbench_camera_profile_separate_from_env_profile() -> None:
    output = _cli(
        "online",
        "client",
        "--backend",
        "evtbench",
        "--camera-profile",
        "scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml",
        "--env-profile",
        "tracking",
        "--dry-run",
        "--print-cmd",
    )

    assert "--camera-profile scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml" in output
    assert "--env-profile tracking" in output


def test_online_client_agx_cobot_defaults_to_motion_with_explicit_disable() -> None:
    default_motion = _cli(
        "online",
        "client",
        "--backend",
        "agx_cobot",
        "--env-config",
        "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml",
        "--dry-run",
        "--print-cmd",
    )
    assert "--backend agx_cobot" in default_motion
    assert "--disable-motion" not in default_motion
    assert "--action-execute-horizon" not in default_motion
    assert "--instruction" not in default_motion

    observation_only = _cli(
        "online",
        "client",
        "--backend",
        "agx_cobot",
        "--env-config",
        "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml",
        "--disable-motion",
        "--dry-run",
        "--print-cmd",
    )
    assert "--disable-motion" in observation_only


def test_online_client_agx_cobot_uses_unified_server_url() -> None:
    output = _cli(
        "online",
        "client",
        "--backend",
        "agx_cobot",
        "--server-url",
        "http://127.0.0.1:10098/act",
        "--dashboard",
        "--dry-run",
        "--print-cmd",
    )

    assert "--server-url http://127.0.0.1:10098/act" in output
    assert "--server-ssh" not in output
    assert "--server-dashboard-port" not in output
    assert "--dashboard" in output
    assert "--disable-motion" not in output
    assert "--env-config" not in output
    assert "--env-python" not in output


def test_online_client_does_not_own_an_ssh_transport() -> None:
    assert not (REPO_ROOT / "enactive" / "runtime" / "client" / "ssh_tunnel.py").exists()


def test_online_client_forwards_explicit_action_execute_horizon_only() -> None:
    output = _cli(
        "online",
        "client",
        "--backend",
        "agx_cobot",
        "--env-config",
        "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml",
        "--action-execute-horizon",
        "25",
        "--dry-run",
        "--print-cmd",
    )

    assert "--action-execute-horizon 25" in output


def test_online_client_preserves_native_budget_and_forwards_task_snapshots() -> None:
    output = _cli(
        "online", "client", "--backend", "hm3d", "--navigation-task", "objectnav",
        "--save-snapshots", "--dry-run", "--print-cmd",
    )
    assert "--max-act-calls" not in output
    assert "--navigation-task objectnav" in output
    assert "--save-snapshots" in output


def test_online_client_rejects_retired_camera_flag() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cli", "online", "client", "--backend", "go2",
         "--go2-iface", "eth0", "--dry-run"],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "unrecognized arguments: --go2-iface" in result.stderr
