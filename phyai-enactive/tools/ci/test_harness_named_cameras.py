"""Every native camera keeps its RGB, depth and pixel-to-geometry transform."""
from io import BytesIO
import base64
import dataclasses
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from enactive.runtime.inference.common.openai_responses import ResponsesClientConfig
from enactive.runtime.inference.manipulation.high_policy.config import CodexHarnessConfig
from enactive.runtime.inference.manipulation.high_policy.contract import ManipulationHighPolicyInput
from enactive.runtime.inference.manipulation.high_policy.codex_harness import CodexHarnessHighPolicy
from enactive.runtime.inference.manipulation.high_policy.codex_harness.prompt import tools_for


@pytest.fixture
def native_camera_case(tmp_path):
    names = ('head', 'left_wrist', 'right_wrist')
    images, depths, transforms = {}, {}, {}
    for index, name in enumerate(names):
        images[name] = np.full((4, 4, 3), [20 + index * 60, 30, 40], np.uint8)
        depths[name] = np.full((4, 4), index + 1., np.float32)
        transform = np.eye(4)
        if index:
            sign = 1 if index == 1 else -1
            transform[:2, :2] = [[0, -sign], [sign, 0]]
        transform[:3, 3] = [index * 10., index * 5., .1 * index]
        transforms[name] = transform
    observation = ManipulationHighPolicyInput(
        episode_id='native-cameras', scene_id='native', step_id=4,
        instruction='Move the right arm.', rgb=images['head'], rgb_views=images,
        proprio_state=np.zeros(14), depth_views=depths, camera_to_world_views=transforms,
        metadata={'geometry_frame': 'robot_base', 'eef_poses': {
            arm: {'position_xyz': [0., 0., 1.], 'quaternion_xyzw': [0., 0., 0., 1.], 'frame': 'robot_base'}
            for arm in ('left', 'right')},
            'manipulation_capabilities': {'arms': ['left', 'right'], 'grasp_macros': False}},
    )
    planner = CodexHarnessHighPolicy(
        CodexHarnessConfig(model='fixture', strict=True, artifact_dir=str(tmp_path), learn_memory=False,
                           memory_mode='none', max_images=3),
        client_config=ResponsesClientConfig(responses_base_url='https://fixture.invalid', api_key='fixture'),
    )
    planner._episode_id = observation.episode_id
    planner._select_tool_arm('move_to', {'arm': 'right'}, observation)
    planner._record_observation(observation)
    return planner, observation


def _decode_image(url):
    return np.asarray(Image.open(BytesIO(base64.b64decode(url.split(',', 1)[1]))))


@pytest.mark.parametrize('camera', ['head', 'left_wrist', 'right_wrist'])
def test_named_camera_tools_keep_actual_pixel_geometry_after_right_arm_selection(native_camera_case, camera, monkeypatch):
    planner, observation = native_camera_case
    tools = planner._tools_for_input(observation, tools_for(()))
    for tool in tools:
        camera_schema = tool['parameters']['properties'].get('camera')
        if camera_schema is not None:
            assert camera_schema['enum'] == list(observation.rgb_views)
    projected = planner._execute_local_tool('back_project', {'camera': camera, 'row': 1, 'col': 2}, observation)
    depth = observation.depth_views[camera][1, 2]
    expected = observation.camera_to_world_views[camera] @ [2 * depth, depth, depth, 1.]
    np.testing.assert_allclose(projected['world_xyz'], expected[:3])
    assert projected['source_artifact'] == camera
    region = planner._execute_local_tool('back_project', {'camera': camera, 'row_range': [0, 4], 'col_range': [0, 4]}, observation)
    region_expected = observation.camera_to_world_views[camera] @ [1.5 * depth, 1.5 * depth, depth, 1.]
    np.testing.assert_allclose(region['center_xyz'], region_expected[:3])
    calibration = planner._execute_local_tool('view_camera_meta', {'camera': camera}, observation)
    np.testing.assert_array_equal(calibration['camera_meta']['pixel_to_world_transform'], observation.camera_to_world_views[camera])
    driver = planner._execute_local_tool('view_driver_state', {'camera': camera}, observation)
    assert len(driver['_attached_images']) == 1
    np.testing.assert_array_equal(_decode_image(driver['_attached_images'][0]['image_url']), observation.rgb_views[camera])
    seen = []
    mask = np.ones((4, 4), bool)
    planner._sam3 = SimpleNamespace(configured=True, segment=lambda image, **kw: (
        seen.append(image.copy()) or SimpleNamespace(found=True, mask=mask, score=.99, box=[2., 1., 3., 2.])
    ))
    segmented = planner._execute_local_tool('segment', {'camera': camera, 'prompt': 'object'}, observation)
    np.testing.assert_array_equal(seen[0], observation.rgb_views[camera])
    np.testing.assert_allclose(segmented['world_xyz'], region_expected[:3])


def test_native_camera_observation_attaches_three_labeled_distinct_images(native_camera_case, monkeypatch):
    planner, observation = native_camera_case
    captured = []
    def response(**kwargs):
        captured.append(kwargs['input_items'])
        return {'output': [{'type': 'function_call', 'call_id': 'finish', 'name': 'finish',
                            'arguments': '{"status":"failure","summary":"camera test"}'}]}
    monkeypatch.setattr('enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools', response)
    planner.plan(observation)
    content = next(item['content'] for item in reversed(captured[0]) if item.get('role') == 'user')
    images = [item for item in content if item['type'] == 'input_image']
    assert len(images) == 3
    for image, name in zip(images, observation.rgb_views, strict=True):
        np.testing.assert_array_equal(_decode_image(image['image_url']), observation.rgb_views[name])
        assert {'type': 'input_text', 'text': f'Camera pixel frame: {name}'} in content
    planner.config = dataclasses.replace(planner.config, max_images=1)
    selected = planner._execute_local_tool('view_driver_state', {'camera': 'right_wrist'}, observation)
    np.testing.assert_array_equal(_decode_image(selected['_attached_images'][0]['image_url']), observation.rgb_views['right_wrist'])


def test_camera_tools_reject_synthetic_alias_and_separate_resolution(native_camera_case):
    planner, observation = native_camera_case
    assert 'error' in planner._execute_local_tool('back_project', {'camera': 'wrist', 'row': 1, 'col': 2}, observation)
    with pytest.raises(ValueError, match='resolution is not a separate argument'):
        planner._execute_local_tool('back_project', {'camera': 'right_wrist', 'resolution': 'high', 'row': 1, 'col': 2}, observation)


@pytest.mark.parametrize('open_command,close_command', [(1., -1.), (-1., 1.)])
@pytest.mark.parametrize('vla_tool_contract', ['macros', 'single_chunk'])
def test_native_prompt_uses_supplied_camera_and_gripper_contract(
    native_camera_case, monkeypatch, open_command, close_command, vla_tool_contract,
):
    planner, observation = native_camera_case
    planner.config = dataclasses.replace(planner.config, vla_tool_contract=vla_tool_contract)
    observation.supported_primitives = ('move_to', 'set_gripper')
    observation.metadata['manipulation_capabilities']['gripper_command'] = {
        'open': open_command, 'close': close_command,
    }
    captured = []

    def response(**kwargs):
        captured.append(kwargs)
        return {'output': [{'type': 'function_call', 'call_id': 'finish', 'name': 'finish',
                            'arguments': '{"status":"failure","summary":"contract test"}'}]}

    monkeypatch.setattr(
        'enactive.runtime.inference.manipulation.high_policy.codex_harness.session.post_responses_tools', response,
    )
    planner.plan(observation)
    request = captured[0]
    instructions = request['instructions']
    assert 'native tool contract' in instructions
    assert 'supplied camera names' in instructions
    assert 'agentview_high' not in instructions and 'wrist_high' not in instructions
    assert '-1=open' not in instructions and 'gripper=+1' not in instructions
    assert 'VLA PICK CONTRACT' not in instructions
    assert 'vla_pick default max_chunks' not in instructions
    assert 'vla_doubled defaults' not in instructions
    specs = {tool['name']: tool for tool in request['tools']}
    assert not {'vla_pick', 'vla_doubled'} & specs.keys()
    for name in ('move_to', 'set_gripper'):
        tool = specs[name]
        assert 'gripper=-1 opens' not in tool['description']
        assert tool['parameters']['properties']['gripper']['description'] == (
            f'Native gripper command: {open_command} open, {close_command} close.'
        )
    assert specs['view_driver_state']['parameters']['properties']['camera']['enum'] == [
        'head', 'left_wrist', 'right_wrist',
    ]
    user_content = next(item['content'] for item in request['input_items'] if item.get('role') == 'user')
    for name in ('head', 'left_wrist', 'right_wrist'):
        assert {'type': 'input_text', 'text': f'Camera pixel frame: {name}'} in user_content
