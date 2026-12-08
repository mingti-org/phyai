"""Master actions must cross exactly one calibrated robot execution boundary."""
import json
import numpy as np
import pytest
import yaml

from enactive.runtime.simulator.agx_cobot.client import AgxCobotSimulatorClient
from enactive.runtime.simulator.base import SimulatorActionPlan
from enactive.runtime.simulator.canonical import CanonicalAdapter
from tools.ci.test_agx_cobot_client import _write_config, _FakeWorker, _response


def client(tmp_path, calibrated):
    path = _write_config(tmp_path / 'robot.yaml')
    if calibrated:
        report = {'joint_mapping': [{'index': i, 'scale': 2., 'offset': .01} for i in range(14)]}
        (tmp_path / 'mapping.json').write_text(json.dumps(report))
        config = yaml.safe_load(path.read_text())
        config['control']['master_calibration'] = 'mapping.json'
        path.write_text(yaml.safe_dump(config))
    result = AgxCobotSimulatorClient(instruction='fixture', config_path=path,
                                    action_execute_horizon=1, worker_factory=_FakeWorker)
    result.reset(result.episodes()[0])
    return result


def response(frame):
    result = _response(action_horizon=1, execute_horizon=1)
    result['action_reference_frame'] = frame
    return result


@pytest.mark.parametrize('calibrated', [False, True])
def test_robot_frame_is_not_calibrated_again(tmp_path, calibrated):
    robot = client(tmp_path, calibrated)
    try:
        command = response('robot')
        robot.apply_actions(command)
        sent = [item for item in robot._worker.requests if item['command'] == 'execute']
        np.testing.assert_allclose(sent[0]['joint_targets'], command['continuous_action'])
    finally:
        robot.close()


@pytest.mark.parametrize("commit_first", [False, True])
def test_master_frame_is_calibrated_once_before_native_execution(tmp_path, commit_first):
    robot = client(tmp_path, True)
    try:
        command = response('master')
        expected = np.asarray(command['continuous_action']) * 2 + .01
        expected[:, [6, 13]] = .005  # physical metre grippers are not joint-affine coordinates
        if commit_first:
            command, actual = robot.commit_action_slice(command, start=0, count=1, policy_call_complete=True)
            assert command['action_reference_frame'] == 'robot'
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        robot.apply_actions(command)
        sent = [item for item in robot._worker.requests if item['command'] == 'execute']
        np.testing.assert_allclose(sent[0]['joint_targets'], expected, atol=1e-7)
    finally:
        robot.close()


@pytest.mark.parametrize('frame', ['master', None, 'world'])
def test_missing_calibration_or_invalid_frame_never_executes(tmp_path, frame):
    robot = client(tmp_path, False)
    try:
        with pytest.raises(ValueError, match='calibration|reference_frame'):
            robot.apply_actions(response(frame))
        assert not any(item['command'] == 'execute' for item in robot._worker.requests)
    finally:
        robot.close()


def test_canonical_joint_wire_rejects_unknown_frame(tmp_path):
    adapter = CanonicalAdapter(debug_dir_fallback=tmp_path)
    with pytest.raises(ValueError, match='reference_frame'):
        adapter.action_response(SimulatorActionPlan(wants_stop=False, action_chunk=np.zeros((1, 14)),
            trajectory_representation='joint', extra={'action_reference_frame': 'unknown'}))


def test_native_simulation_rejects_master_targets_before_stepping(tmp_path):
    from types import SimpleNamespace
    from enactive.runtime.simulator.base import EpisodeSpec
    from enactive.runtime.simulator.manipulation import ManipulationSimulatorClient
    simulator = object.__new__(ManipulationSimulatorClient)
    simulator._current_spec = EpisodeSpec('fixture', 'move')
    calls = []
    simulator._profile = SimpleNamespace(step=lambda actions: calls.append(actions))
    wire = CanonicalAdapter(debug_dir_fallback=tmp_path).action_response(SimulatorActionPlan(
        wants_stop=False, action_chunk=np.zeros((1, 7)), trajectory_representation='joint',
        extra={'action_reference_frame': 'master'},
    ))
    with pytest.raises(ValueError, match='action_reference_frame=robot'):
        simulator.apply_actions(wire)
    assert not calls


@pytest.mark.parametrize('entrypoint', ['standard', 'gateway'])
def test_calibrated_clients_reject_command_offsets_before_worker_start(tmp_path, entrypoint):
    from enactive.runtime.simulator.agx_cobot.gateway import AgxCobotRltGateway
    path = _write_config(tmp_path / 'robot.yaml')
    config = yaml.safe_load(path.read_text())
    config['control']['command_offsets'] = [.01] * 14
    if entrypoint == 'standard':
        config['control']['master_calibration'] = 'mapping.json'
    path.write_text(yaml.safe_dump(config))
    starts = []
    def worker(**kwargs):
        starts.append(kwargs)
        pytest.fail('invalid calibrated offsets reached the worker')
    with pytest.raises(ValueError, match='zero command_offsets'):
        if entrypoint == 'standard':
            AgxCobotSimulatorClient(instruction='fixture', config_path=path, worker_factory=worker)
        else:
            AgxCobotRltGateway(config_path=path, calibration_path=tmp_path / 'mapping.json', worker_factory=worker)
    assert not starts


def test_uncalibrated_robot_command_offsets_remain_valid(tmp_path):
    from enactive.runtime.simulator.agx_cobot.client import load_agx_cobot_config
    path = _write_config(tmp_path / 'robot.yaml')
    config = yaml.safe_load(path.read_text())
    config['control']['command_offsets'] = [.01] * 14
    path.write_text(yaml.safe_dump(config))
    loaded = load_agx_cobot_config(path)
    assert loaded.master_calibration is None
    assert loaded.command_offsets == (.01,) * 14
