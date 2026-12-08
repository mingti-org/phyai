"""Real local evaluator transport with canonical client actions and reset identity."""
from concurrent.futures import ThreadPoolExecutor
import json
import msgpack
import numpy as np
import pytest
from websockets.sync.client import connect

from enactive.runtime.simulator.behavior.client import BehaviorEnvironmentProfile, _pack_numpy, _unpack_numpy
from enactive.runtime.simulator.behavior.schema import R1PRO_CAMERA_RGB_SHAPES, R1PRO_CAMERA_SENSOR_NAMES


def _observation(step=0):
    proprio = np.zeros(61, np.float32)
    proprio[23] = proprio[48] = 1.
    proprio[24:26] = proprio[49:51] = .025
    proprio[17] = step * .01
    result = {'robot_r1::proprio': proprio,
              'robot_r1::cam_rel_poses': np.tile([0., 0., 0., 0., 0., 0., 1.], 3),
              'privileged_object_poses': [9., 9., 9.], 'task_success': True}
    for camera, native in R1PRO_CAMERA_SENSOR_NAMES.items():
        shape = R1PRO_CAMERA_RGB_SHAPES[camera]
        result[f'robot_r1::{native}::rgb'] = np.full(shape, step, dtype=np.uint8)
        result[f'robot_r1::{native}::depth_linear'] = np.ones(shape[:2], np.float32)
    return result


def _pack(value):
    return msgpack.packb(value, default=_pack_numpy)


def _unpack(value):
    return msgpack.unpackb(value, object_hook=_unpack_numpy, strict_map_key=False)


def test_official_websocket_roundtrip_uses_fresh_prefix_receipts_and_reset(tmp_path):
    config = tmp_path / 'native.yaml'
    config.write_text(json.dumps({'host': '127.0.0.1', 'port': 0, 'instruction': 'Move the object.'}))
    profile = BehaviorEnvironmentProfile(env_root=tmp_path, env_config=config, num_episodes=2, max_steps=10)
    with ThreadPoolExecutor() as executor:
        try:
            with connect(f'ws://127.0.0.1:{profile._exchange.port}') as evaluator:
                assert _unpack(evaluator.recv()) == {}
                evaluator.send(_pack({'reset': True}))
                evaluator.send(_pack(_observation()))
                reset = profile.reset(profile.episodes()[0])
                obs = reset['observation']
                assert obs['proprio_state'].shape == (23,)
                assert len(obs['proprio_schema']) == 23
                assert obs['environment_success_available'] is False
                assert obs['manipulation_capabilities']['grasp_macros'] is False
                assert obs['manipulation_capabilities']['gripper_command'] == {'open': 1., 'close': -1.}
                assert 'task_success' not in obs and 'privileged_object_poses' not in obs
                assert obs['eef_poses']['left']['gripper_opening_m'] == pytest.approx(.05)
                np.testing.assert_allclose(obs['camera_to_world_views']['head'][:3, :3],
                                          np.diag([1., -1., -1.]) @ np.linalg.inv(profile._raw.camera_calibrations['head'].intrinsics))
                actions = np.tile(np.arange(23, dtype=np.float32) * .01, (2, 1))
                future = executor.submit(profile.step, actions.tolist())
                for step in (1, 2):
                    np.testing.assert_allclose(_unpack(evaluator.recv())['action'], actions[step - 1])
                    evaluator.send(_pack(_observation(step)))
                result = future.result(timeout=5)
                assert result['actual_executed_steps'] == 2
                assert result['action_steps'] == 2
                assert result['observation']['step_id'] == 2
                assert result['observation']['eef_poses']['left']['position_xyz'][0] == pytest.approx(.02)
                reset_future = executor.submit(profile.reset, profile.episodes()[1])
                hold = _unpack(evaluator.recv())['action']
                np.testing.assert_allclose(hold[:3], 0.)
                evaluator.send(_pack({'reset': True}))
                evaluator.send(_pack(_observation()))
                next_obs = reset_future.result(timeout=5)['observation']
                assert next_obs['episode_id'] != obs['episode_id']
                assert next_obs['step_id'] == 0
        finally:
            profile.close()


def test_invalid_native_action_is_rejected_before_transport():
    profile = BehaviorEnvironmentProfile.__new__(BehaviorEnvironmentProfile)
    for value in (np.zeros((1, 22)), np.full((1, 23), np.nan), np.zeros((0, 23))):
        with pytest.raises(ValueError, match='finite nonempty'):
            profile.step(value)


def test_native_reset_interrupts_prefix_without_using_next_episode_observation(tmp_path):
    config = tmp_path / 'native.yaml'
    config.write_text(json.dumps({'port': 0, 'instruction': 'Move the object.'}))
    profile = BehaviorEnvironmentProfile(env_root=tmp_path, env_config=config, num_episodes=2, max_steps=10)
    with ThreadPoolExecutor() as executor:
        try:
            with connect(f'ws://127.0.0.1:{profile._exchange.port}') as evaluator:
                evaluator.recv()
                evaluator.send(_pack(_observation()))
                profile.reset(profile.episodes()[0])
                future = executor.submit(profile.step, np.zeros((3,23)).tolist())
                evaluator.recv()
                evaluator.send(_pack({'reset': True}))
                evaluator.send(_pack(_observation()))
                result = future.result(timeout=5)
                assert result['done'] and result['actual_executed_steps'] == 1
                assert result['observation']['last_primitive_result']['fresh_observation_available'] is False
                assert result['observation']['episode_id'] == 'behavior:0'
                assert profile.reset(profile.episodes()[1])['observation']['episode_id'] == 'behavior:1'
        finally:
            profile.close()
