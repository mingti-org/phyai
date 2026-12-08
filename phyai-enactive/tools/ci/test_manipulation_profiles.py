"""Native profile registration and exact shared-client prefix/IPC contracts."""
from pathlib import Path
import os
import sys
import numpy as np
import pytest

from enactive.runtime.simulator.base import EpisodeSpec
from enactive.runtime.simulator import create_simulator_client
from enactive.runtime.simulator import robotwin, robotwin_profile
from enactive.runtime.simulator.behavior import client as behavior
from enactive.runtime.simulator.mujoco import client as mujoco, robocasa_profile
from enactive.runtime.simulator.continuous import CONTINUOUS_SCHEMA_VERSION, JOINT_ACTION_FORMAT, JOINT_EXECUTION_SEMANTICS
from enactive.runtime.simulator.manipulation import ManipulationSimulatorClient
from enactive.runtime.simulator.native_worker import NativeWorkerProcess
from enactive.runtime.simulator.mujoco.robocasa_worker import _validated_native_action_chunk, _native_gym_action


def _response(dim, horizon):
    return dict(schema_version=CONTINUOUS_SCHEMA_VERSION, action_format=JOINT_ACTION_FORMAT, action_reference_frame="robot",
                execution_semantics=JOINT_EXECUTION_SEMANTICS, action_horizon=4, valid_action_dim=dim,
                continuous_action=np.arange(4*dim).reshape(4, dim), chunk_execute_horizon=horizon)


@pytest.mark.parametrize('backend,profile_name,dim,temporal', [
    ('robotwin', 'robotwin', 14, False),
    ('mujoco', 'robocasa', 12, False),
    ('mujoco', 'libero', 7, True),
    ('behavior', 'behavior', 23, False),
])
def test_native_backends_share_lifecycle_with_profile_owned_shape(
    monkeypatch, tmp_path, backend, profile_name, dim, temporal,
):
    calls = []
    options = {}
    class Profile:
        action_dim = dim
        temporal_action_chunks = temporal
        def episodes(self): return [EpisodeSpec('one', 'move', 'fixture')]
        def reset(self, spec): return {'observation': {'episode_id': spec.episode_id}}
        def step(self, actions):
            calls.append(actions)
            return dict(observation={'episode_id': 'one'}, success=False, done=False,
                        action_steps=len(actions), frames=[], execution={'actions_executed': len(actions)})
        def close(self): calls.append('closed')
    def build_profile(**kwargs):
        options.update(kwargs)
        return Profile()
    if backend == 'mujoco':
        monkeypatch.setitem(mujoco._MUJOCO_ENV_PROFILE_BUILDERS, profile_name, build_profile)
    elif backend == 'robotwin':
        monkeypatch.setattr(robotwin, 'build_robotwin_environment_profile', build_profile)
    else:
        monkeypatch.setattr(behavior, 'BehaviorEnvironmentProfile', build_profile)
    client = create_simulator_client(
        backend, env_profile=profile_name if backend == 'mujoco' else 'ignored',
        env_config='task', env_root=tmp_path, env_python=sys.executable,
        action_execute_horizon=2, env_seed=19, env_max_steps=12,
    )
    assert type(client) is ManipulationSimulatorClient
    assert client.name == backend
    assert client.env_profile == profile_name
    assert options['seed'] == 19 and options['max_steps'] == 12
    assert options['execute_horizon'] == 2
    assert client.episodes()[0].extra['backend'] == backend
    client.reset(client.episodes()[0])
    client.apply_actions(_response(dim, 2))
    np.testing.assert_array_equal(calls[0], _response(dim, 2)['continuous_action'][:2])
    assert client.drain_debug_execution_trace() == {'actions_executed': 2}
    assert client.drain_debug_execution_trace() == {}
    with pytest.raises(ValueError, match=f'valid_action_dim={dim}'):
        client.apply_actions(_response(dim+1, 2))
    assert len(calls) == 1
    assert client.capabilities.temporal_action_chunks is temporal
    client.reset(client.episodes()[0])
    assert not client.is_done()
    assert client.drain_debug_execution_trace() == {}
    client.close()
    assert calls[-1] == 'closed'


def test_mujoco_registry_rejects_unregistered_profile_before_start(tmp_path):
    with pytest.raises(ValueError, match='Unknown Manipulation env_profile.*libero, robocasa'):
        create_simulator_client(
            'mujoco', env_profile='unknown', env_root=tmp_path, env_python=sys.executable,
        )


def test_robocasa_flat_canonical_actions_have_one_native_named_mapping():
    chunk = np.arange(24, dtype=np.float32).reshape(2, 12)
    named, horizon = _validated_native_action_chunk({'actions': chunk}, np)
    assert horizon == 2
    assert list(named) == ['end_effector_position', 'end_effector_rotation', 'gripper_close', 'base_motion', 'control_mode']
    class Space:
        def contains(self, value): return set(value) == {f'action.{name}' for name in named}
    class Env:
        action_space = Space()
    mapped = _native_gym_action(named, 1, Env(), np)
    np.testing.assert_array_equal(mapped['action.end_effector_position'], chunk[1, :3])
    np.testing.assert_array_equal(mapped['action.base_motion'], chunk[1, 7:11])
    for invalid in (np.zeros((0, 12)), np.zeros((1, 13)), np.full((1, 12), np.nan)):
        with pytest.raises(ValueError):
            _validated_native_action_chunk({'actions': invalid}, np)


def test_native_worker_reuses_pipe_with_explicit_native_environment(tmp_path):
    script = tmp_path/'worker.py'
    script.write_text('''import os,sys
from multiprocessing.connection import Connection
pipe=Connection(int(sys.argv[2]))
assert pipe.recv()['command']=='initialize'
pipe.send({'ok':True,'path':os.environ['PYTHONPATH'],'cwd':os.getcwd(),'arg':sys.argv[3]})
try:
    while True: pipe.send(pipe.recv())
except EOFError: pipe.close()
''')
    worker = NativeWorkerProcess(Path(sys.executable), {}, worker_script=script,
                                 worker_args=('fixture',), cwd=tmp_path, environment={'PYTHONPATH':'native-only'})
    try:
        assert worker.hello == {'ok':True, 'path':'native-only', 'cwd':str(tmp_path), 'arg':'fixture'}
        assert worker.request({'command':'step','actions':[[1,2]]})['actions'] == [[1,2]]
    finally:
        worker.close()
    assert worker._process.returncode == 0


@pytest.mark.parametrize('backend,graphics', [('robocasa', None), ('robocasa', 'osmesa'), ('robotwin', None)])
@pytest.mark.parametrize('max_steps', [None, 13])
def test_profile_worker_preserves_native_process_contract(tmp_path, monkeypatch, backend, graphics, max_steps):
    native_root = tmp_path / backend
    if backend == 'robocasa':
        (native_root / 'robocasa').mkdir(parents=True)
        module = robocasa_profile
        factory = module._start_robocasa_worker
        specific = {'robocasa_root': native_root, 'split': 'target', 'perception_resolution': 96}
        native_args = ['--task-name', 'fixture', '--split', 'target']
    else:
        runtime = native_root / 'robotwin/envs/vector_env.py'
        runtime.parent.mkdir(parents=True)
        runtime.touch()
        config = native_root / 'task_config/demo_clean.yml'
        config.parent.mkdir()
        config.touch()
        module = robotwin_profile
        factory = module._start_robotwin_worker
        specific = {'robotwin_root': native_root, 'config_name': 'demo_clean', 'planner_backend': 'mplib'}
        native_args = ['--robotwin-root', str(native_root), '--task-name', 'fixture', '--config-name', 'demo_clean']
    monkeypatch.setattr(module, '__file__', str(tmp_path / f'{backend}_profile.py'))
    monkeypatch.setenv('PYTHONPATH', 'existing-path')
    for name in ('MUJOCO_GL', 'PYOPENGL_PLATFORM'):
        if graphics is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, graphics)
    script = tmp_path / f'{backend}_worker.py'
    script.write_text('''import os, sys
from multiprocessing.connection import Connection
pipe = Connection(int(sys.argv[2]))
assert pipe.recv() == {'command': 'initialize'}
keys = ('PYTHONPATH', 'PYTHONUNBUFFERED', 'PYTHONDONTWRITEBYTECODE', 'MUJOCO_GL',
        'PYOPENGL_PLATFORM', 'ROBOTWIN_PATH', 'ASSETS_PATH')
pipe.send({'args': sys.argv[3:], 'cwd': os.getcwd(), 'env': {key: os.environ.get(key) for key in keys}})
try:
    while True:
        command = pipe.recv()
        pipe.send({'error': 'native failure'} if command['command'] == 'fail' else command)
except EOFError:
    pipe.close()
''')
    native_args += ['--num-episodes', '2', '--trials-per-task', '3', '--execute-horizon', '4', '--seed', '5']
    native_args += ['--perception-resolution', '96'] if backend == 'robocasa' else ['--planner-backend', 'mplib']
    if max_steps is not None:
        native_args += ['--max-steps', str(max_steps)]
    worker = factory(
        python=Path(sys.executable), task_name='fixture', num_episodes=2, trials_per_task=3,
        execute_horizon=4, seed=5, max_steps=max_steps, **specific,
    )
    try:
        assert type(worker) is NativeWorkerProcess
        assert worker.hello['args'] == native_args
        assert worker.hello['cwd'] == str(native_root)
        environment = worker.hello['env']
        assert environment['PYTHONPATH'] == str(native_root) + os.pathsep + 'existing-path'
        assert environment['PYTHONUNBUFFERED'] == environment['PYTHONDONTWRITEBYTECODE'] == '1'
        if backend == 'robocasa':
            assert environment['MUJOCO_GL'] == environment['PYOPENGL_PLATFORM'] == (graphics or 'egl')
        else:
            assert environment['ROBOTWIN_PATH'] == environment['ASSETS_PATH'] == str(native_root)
        assert worker.request({'command': 'step', 'actions': [[1, 2]]})['actions'] == [[1, 2]]
        with pytest.raises(RuntimeError, match='native failure'):
            worker.request({'command': 'fail'})
    finally:
        worker.close()
    assert worker._process.returncode == 0


def test_robocasa_feedback_declares_native_gripper_and_rejects_7d_grasp_macros(monkeypatch):
    from enactive.runtime.simulator.mujoco import robocasa_worker as worker
    image = np.zeros((3, 3, 3), np.uint8)
    monkeypatch.setattr(worker, '_camera_view', lambda *args: (image, np.ones((3, 3)), np.eye(4)))
    monkeypatch.setattr(worker, '_world_eef_pose', lambda *args: (np.array([.1, .2, .3]), np.array([0., 0., 0., 1.])))
    monkeypatch.setattr(worker, '_task_instruction', lambda *args: 'move')
    monkeypatch.setattr(worker, '_check_success', lambda *args: False)
    state = {'obs': {'video.robot0_agentview_right': image,
                     'state.gripper_qpos': [.03, -.03],
                     'state.end_effector_position_relative': [.1, .2, .3],
                     'state.end_effector_rotation_relative': [0., 0., 0., 1.]},
             'task_name': 'fixture', 'episode_id': 'fixture:0', 'action_steps': 0,
             'split': 'target', 'seed': 0}
    observation = worker._wire_observation(state, object(), np)
    assert observation['manipulation_capabilities']['grasp_macros'] is False
    assert observation['manipulation_capabilities']['gripper_command'] == {'open': -1., 'close': 1.}
    assert observation['eef_poses']['left']['gripper_opening_m'] == pytest.approx(.06)
    np.testing.assert_allclose(observation['eef_poses']['left']['position_xyz'], [.1, .2, .3])
