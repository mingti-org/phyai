import asyncio
from dataclasses import replace
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from enactive.core.common.navigation_normalization import normalize_action
from enactive.data.dagger.evtbench_replay_teacher import (
    EVTBENCH_STT_NATIVE_CONTROL,
    evtbench_normalized_controls_to_spatial_target,
)
from enactive.data.dagger.schema import resolve_dagger_config_from_env, DaggerConfig
from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
from enactive.runtime.protocol import canonical_continuous_response_fields, canonical_response_to_trajectory
from enactive.runtime.simulator import create_simulator_client
from enactive.runtime.simulator.base import EpisodeSpec, NAVIGATION_RGB_VIEWS
from enactive.runtime.simulator.evtbench import EVTBenchSimulatorClient, canonical_trajectory_to_evt_command
from enactive.runtime.simulator.evtbench_recovery import build_recovery_encoder
from scripts.entrypoints.realworld import deploy_client


@pytest.fixture
def runtime_context():
    return {
        "action_horizon": 16,
        "decel_zone_m": 1.5,
        "normalization": {"action": {"q01": [-0.09, -0.08, 0.0, -12.0], "q99": [0.09, 0.08, 0.0, 13.0]}},
    }


@pytest.mark.parametrize("horizon", [None, 1, 16])
@pytest.mark.parametrize("per_row", [False, True])
def test_recovery_encodes_production_velocity(runtime_context, horizon, per_row):
    controls = [[-0.8, 0.0, 0.5]] * 16
    stats = runtime_context["normalization"]["action"]
    if per_row:
        stats["q01"] = (np.linspace(0.5, 1.5, 16)[:, None] * stats["q01"]).tolist()
        stats["q99"] = (np.linspace(0.5, 1.5, 16)[:, None] * stats["q99"]).tolist()
    low, high = (np.asarray(stats[key], dtype=np.float64) for key in ("q01", "q99"))
    label, _ = evtbench_normalized_controls_to_spatial_target(
        controls, control=EVTBENCH_STT_NATIVE_CONTROL, decel_zone_m=runtime_context["decel_zone_m"],
    )
    norm = normalize_action(label.astype(np.float64), low, high, clip=True)
    decoded = MetadataNormalizer._q99_denorm(norm, low, high)
    response = canonical_continuous_response_fields(
        decoded, trajectory_representation="step_delta", execute_horizon=horizon, consumer="EVTBench",
    )
    expected = canonical_trajectory_to_evt_command(
        canonical_response_to_trajectory(response, consumer="EVTBench"), **EVTBENCH_STT_NATIVE_CONTROL,
    ).velocity
    encoder = build_recovery_encoder(runtime_context, horizon)
    np.testing.assert_allclose(encoder([{"actions_normalized": controls}], EVTBENCH_STT_NATIVE_CONTROL)[0], expected)


def test_recovery_default_opt_out_and_legacy_artifact(tmp_path):
    env = {
        "ENACTIVE_DAGGER_COLLECT": "1",
        "ENACTIVE_DAGGER_TEACHER_LABEL_MODE": "evtbench_pose_replay",
        "ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_PATH": str(tmp_path / "teacher.yaml"),
        "ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_SHA256": "a" * 64,
    }
    options = dict(default_output_dir=tmp_path, model_path="model", prompt_path="prompt",
                   trajectory_representation="step_delta", action_norm_mode="q99", action_horizon=16, valid_action_dim=4)
    config = resolve_dagger_config_from_env(**options, environ=env)
    assert config.evtbench_backward_recovery_active
    assert DaggerConfig.from_json_bytes(config.canonical_bytes()) == config
    assert not replace(config, enabled=False).evtbench_backward_recovery_active
    assert not replace(config, teacher_label_mode="ovon_navmesh_objectnav_v1").evtbench_backward_recovery_active
    env["ENACTIVE_DAGGER_EVTBENCH_BACKWARD_RECOVERY"] = "false"
    opt_out = resolve_dagger_config_from_env(**options, environ=env)
    assert not opt_out.evtbench_backward_recovery_active
    old = config.to_dict()
    del old["config"]["evtbench_backward_recovery"]
    with pytest.raises(ValueError, match="fields differ"):
        DaggerConfig.from_dict(old)
    old["schema_version"] = 3
    assert DaggerConfig.from_dict(old) == opt_out


@pytest.mark.parametrize("enabled", [False, True])
def test_status_publishes_selected_tracking_stats_only_when_active(runtime_context, enabled):
    stats = runtime_context["normalization"]["action"]
    normalizer = SimpleNamespace(action_q01=np.asarray(stats["q01"]), action_q99=np.asarray(stats["q99"]))
    task_normalizers = Mock()
    task_normalizers.for_task.return_value = normalizer
    handler = SimpleNamespace(
        collector_config=DaggerConfig(enabled=True, teacher_label_mode="evtbench_pose_replay",
                                      evtbench_backward_recovery=enabled),
        task_normalizers=task_normalizers,
        _runtime_metadata=lambda: {},
        session_registry=SimpleNamespace(metrics=AsyncMock(return_value={})),
        artifact_writer=SimpleNamespace(metrics=lambda: {}),
    )
    status = asyncio.run(NavigationPolicyHandler.server_status(handler))
    assert status["status"] == "ok"
    if enabled:
        task_normalizers.for_task.assert_called_once_with("tracking")
        assert status["evtbench_backward_recovery"] == runtime_context
    else:
        task_normalizers.for_task.assert_not_called()
        assert "evtbench_backward_recovery" not in status


@pytest.mark.parametrize("case", ["replace", "unblocked", "not_pending", "disabled"])
def test_evtbench_client_replaces_only_the_supervision_payload(tmp_path, case):
    config_path = Path(__file__).resolve().parents[2] / "scripts/configs/dagger/evtbench_pose_replay_teacher.yaml"
    encoder = Mock(side_effect=[[[-0.8, 0.0, 0.0]], [[0.0, 0.0, 1.0]]])
    client = EVTBenchSimulatorClient(
        env_config="stt", env_root=tmp_path, env_python="", replay_teacher_mode="evtbench_pose_replay",
        replay_teacher_config=config_path, replay_teacher_config_sha256="a" * 64,
        recovery_encoder=None if case == "disabled" else encoder,
    )
    original = dict(episode_id="4", source_step=2, actions_normalized=[[-0.8, 0.0, 0.0]] * 16)
    chosen = dict(original, actions_normalized=[[0.0, 0.0, 1.0]] * 16, robot_poses_world=[[0.0] * 4] * 17,
                  action_diagnostics=[{"distance_m": 1.0, "yaw_error_rad": 0.0}] * 16)
    candidates = [] if case == "unblocked" else [chosen]
    request = Mock(side_effect=[{"candidates": candidates}, {"payload": chosen}])
    client._worker = SimpleNamespace(request=request)
    client._current_spec = EpisodeSpec("stt_000004", "Follow.", "scene", {
        "artifact_id": "stt_000004", "dataset_index": 4, "official_episode_id": "4",
    })
    client._initial_world_pose = np.zeros(4)
    client._previous_execution = {"velocity": [0.2, 0.0, 0.0]}
    client._control = EVTBENCH_STT_NATIVE_CONTROL
    response = {
        "dagger_teacher_rollout": original,
        "backward_recovery_pending": case != "not_pending",
        "metrics": {"distance": 2},
        "pose_world": [0.0] * 4,
        "rgb_views": {view: np.zeros((1, 1, 3), dtype=np.uint8) for view in NAVIGATION_RGB_VIEWS},
        "step": 2,
    }
    client._update_observation(response)
    observation = client.get_observation()
    assert observation["dagger_teacher_rollout"] is (chosen if case == "replace" else original)
    assert client.prepare_observation_for_act(observation).get("navigation_task") == (
        None if case == "disabled" else "tracking"
    )
    assert observation["metrics"] == response["metrics"]
    assert observation["previous_execution_control"] == {"velocity": [0.2, 0.0, 0.0]}
    assert response["dagger_teacher_rollout"] is original
    commands = [call.args[0] for call in request.call_args_list]
    assert [command["command"] for command in commands] == {
        "replace": ["backward_recovery_probe", "backward_recovery_evaluate"],
        "unblocked": ["backward_recovery_probe"], "not_pending": [], "disabled": [],
    }[case]
    assert all((command["episode_id"], command["source_step"]) == ("4", 2) for command in commands)


@pytest.mark.parametrize("backend, mode, healthy, advertised, expected", [
    ("evtbench", "evtbench_pose_replay", True, True, True),
    ("evtbench", "evtbench_pose_replay", True, False, False),
    ("evtbench", "evtbench_pose_replay", False, False, None),
    ("evtbench", "", False, False, False),
    ("hm3d", "hm3d_navmesh_objectnav_v1", False, True, False),
])
def test_registered_builder_negotiates_recovery_before_reset(
    tmp_path, monkeypatch, runtime_context, backend, mode, healthy, advertised, expected,
):
    class BackendCreated(Exception):
        pass

    status = {"status": "ok"} if healthy else {}
    if advertised:
        status["evtbench_backward_recovery"] = runtime_context
    server = Mock()
    server.health_status.return_value = (healthy, "test")
    server.runtime_status.return_value = status
    monkeypatch.setattr(deploy_client, "EnactiveServerClient", Mock(return_value=server))

    def build(name, **options):
        if name == "evtbench":
            simulator = create_simulator_client(name, **options)
            assert (simulator._recovery_encoder is not None) is expected
        else:
            assert options["server_runtime_status"] == status
        raise BackendCreated

    monkeypatch.setattr(deploy_client, "create_simulator_client", build)
    args = deploy_client._build_parser().parse_args([
        "--backend", backend, "--replay-teacher-mode", mode, "--output", str(tmp_path),
        "--env-config", "stt", "--env-root", str(tmp_path), "--eval-split", "train" if mode else "val",
    ])
    if mode == "evtbench_pose_replay":
        teacher = tmp_path / "teacher.yaml"
        teacher.touch()
        args.replay_teacher_config = str(teacher)
        args.replay_teacher_config_sha256 = "a" * 64
    if expected is None:
        with pytest.raises(RuntimeError, match="handshake before reset"):
            deploy_client._run_client(args, logging.getLogger(__name__))
    else:
        with pytest.raises(BackendCreated):
            deploy_client._run_client(args, logging.getLogger(__name__))
