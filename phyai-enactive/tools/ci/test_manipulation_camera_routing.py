"""Camera identity across manipulation producers, wire format and model inputs.

These CPU tests exercise production adapters without ROS, MuJoCo or Isaac SDKs.
Each image varies by camera, row, column and channel: swaps, flips and RGB/BGR
mistakes cannot pass by preserving only an image's shape or mean intensity.
"""

from io import BytesIO
from itertools import permutations
import json
from types import SimpleNamespace

import json_numpy
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pytest
import torch

from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.runtime.client.openpi import droid_openpi_to_canonical, libero_openpi_to_canonical
from enactive.data.trajectory.libero import OpenPILiberoDataset
from enactive.modeling.models.common.policy_runtime import normalize_policy_input_contract, prepare_policy_images
from enactive.modeling.models.generator.input_normalizer import GeneratorInputNormalizer
from enactive.modeling.models.generator.runtime import build_generator_policy_inputs
from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter, build_pi05_policy_inputs
from enactive.core.prompt.layout import build_prompt_content
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.mujoco.libero_worker import _wire_observation
from enactive.runtime.simulator.mujoco.client import MuJoCoAdapter
from scripts.configs.prompts import cobot_joint_state_3view


@pytest.fixture
def cameras():
    rows, cols, channels = np.indices((8, 8, 3))
    return {
        name: (index * 53 + rows * 13 + cols * 3 + channels * 29).astype(np.uint8)
        for index, name in enumerate(("base", "left_wrist", "right_wrist", "secondary"))
    }


def _canonical(tmp_path, payload):
    # Exercise the real JSON NumPy wire codec as well as the receiving adapter.
    return CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        json_numpy.loads(json_numpy.dumps(payload))
    )


def _pi05_inputs(observation):
    model = SimpleNamespace(
        config=ActionFlowConfig(),
        understander=SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(image_size=8))),
        _pi05_policy_tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [2, 7]),
        _pi05_policy_image_token_id=100,
        _pi05_policy_image_seq_len=4,
        _pi05_policy_max_token_len=12,
        _pi05_policy_normalizer=SimpleNamespace(normalize_state=lambda state: state),
    )
    return build_pi05_policy_inputs(
        model, instruction=observation.instruction, rgb_views=observation.rgb_views,
        proprio_state=observation.proprio_state, device=torch.device("cpu"),
    )


def _assert_pi05_images(inputs, expected):
    for index, name in enumerate(("base", "left_wrist", "right_wrist")):
        actual = inputs["pixel_values"][index].numpy()
        if name in expected:
            # Independent expected pixels, without calling the preprocessor under test.
            pixels = (actual.transpose(1, 2, 0) + 1) * 127.5
            np.testing.assert_allclose(pixels, expected[name], atol=2e-5, rtol=0)
        else:
            np.testing.assert_array_equal(actual, -np.ones((3, 8, 8)))
        np.testing.assert_array_equal(
            inputs["attention_mask"][0, index * 4 : (index + 1) * 4], np.full(4, name in expected),
        )


def _pi05_training_images(feature):
    stats = {
        key: {"q01": [-1.0] * width, "q99": [1.0] * width}
        for key, width in (("state", len(feature["state"])), ("action", feature["actions"].shape[-1]))
    }
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None, norm_stats=stats, image_token_id=100,
        image_seq_len=4, image_size=8, prompt_collator_enabled=True,
    )
    return adapter(feature)["understander_images"][0]


@pytest.mark.parametrize("producer", ["native_worker", "official_bridge"])
def test_libero_camera_identity_and_rotation_reach_policy(tmp_path, cameras, producer):
    native = {"agentview_image": cameras["base"], "robot0_eye_in_hand_image": cameras["left_wrist"]}
    # The official LIBERO runner already rotates both images by 180 degrees;
    # the native worker owns that conversion when the SDK supplies raw renders.
    expected = {name: cameras[name][::-1, ::-1] for name in ("base", "left_wrist")}
    if producer == "native_worker":
        native.update(robot0_eef_pos=np.zeros(3), robot0_eef_quat=[0, 0, 0, 1], robot0_gripper_qpos=[0, 0])
        payload = {"observation": _wire_observation({
            "obs": native, "instruction": "pick the mug", "episode_id": "episode",
            "scene_id": "scene", "split": "test", "action_steps": 0, "success": False,
        }, SimpleNamespace(), np)}
        legacy = MuJoCoAdapter(debug_dir_fallback=tmp_path).parse_request(payload)
        for name, image in expected.items():
            np.testing.assert_array_equal(legacy.rgb_views[name], image)
    else:
        payload = libero_openpi_to_canonical({
            "observation/image": expected["base"], "observation/wrist_image": expected["left_wrist"],
            "observation/state": np.zeros(8), "prompt": "pick the mug",
        })
    observation = _canonical(tmp_path, payload)
    np.testing.assert_array_equal(observation.rgb, expected["base"])
    assert set(observation.rgb_views) == set(expected)
    for name, image in expected.items():
        np.testing.assert_array_equal(observation.rgb_views[name], image)
    _assert_pi05_images(_pi05_inputs(observation), expected)


@pytest.mark.parametrize("order", list(permutations(("base", "left_wrist", "right_wrist"))))
def test_bimanual_camera_roles_survive_mapping_order_and_prompt_labels(tmp_path, cameras, order):
    observation = _canonical(tmp_path, {"observation": {
        "rgb_views": {name: cameras[name] for name in order},
        "state_xyzyaw": [0, 0, 0, 0], "proprio_state": np.zeros(14),
        "instruction": "pick the mug", "backend": "agx_cobot",
    }})
    np.testing.assert_array_equal(observation.rgb, cameras["base"])
    _assert_pi05_images(_pi05_inputs(observation), cameras)
    training_images = _pi05_training_images({
        "rgb_views": observation.rgb_views, "state": observation.proprio_state,
        "actions": np.zeros((2, 14)), "instruction": observation.instruction,
    })
    for image, name in zip(training_images, ("base", "left_wrist", "right_wrist"), strict=True):
        np.testing.assert_array_equal(image.numpy().transpose(1, 2, 0), cameras[name])

    contract = normalize_policy_input_contract({
        "state_dim": 14, "valid_action_dim": 14, "image_view_count": 3,
        "image_view_order": ["base", "left_wrist", "right_wrist"],
    })
    images = prepare_policy_images(observation.rgb_views, contract)
    content, media, _ = build_prompt_content(
        cobot_joint_state_3view, user_text="pick the mug", prompt_images=images,
    )
    labels = ("Head", "Left wrist", "Right wrist")
    for index, name in enumerate(("base", "left_wrist", "right_wrist")):
        np.testing.assert_array_equal(media[index], cameras[name])
        position = next(i for i, item in enumerate(content) if item.get("image") is media[index])
        assert content[position - 1]["text"].endswith(f"{labels[index]} image: ")


def test_libero_dataset_camera_roles_match_online_and_training(tmp_path, cameras):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v2.0", "chunks_size": 1000,
        "data_path": "episode-{episode_index}.parquet",
    }))
    stats = {key: {"q01": [-1.0] * width, "q99": [1.0] * width} for key, width in (("state", 8), ("actions", 7))}
    (meta / "openpi_norm_stats.json").write_text(json.dumps(stats))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick the mug"}))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 1}))

    def cell(image):
        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        return {"bytes": buffer.getvalue()}

    pq.write_table(pa.Table.from_pylist([{
        "image": cell(cameras["base"]), "wrist_image": cell(cameras["left_wrist"]),
        "state": [0.0] * 8, "actions": [0.0] * 7, "task_index": 0, "frame_index": 0,
    }]), tmp_path / "episode-0.parquet")
    feature = OpenPILiberoDataset(tmp_path, action_horizon=2)[0]
    for name in ("base", "left_wrist"):
        np.testing.assert_array_equal(feature["rgb_views"][name], cameras[name])
    training_images = _pi05_training_images(feature)
    online = _pi05_inputs(_canonical(tmp_path, libero_openpi_to_canonical({
        "observation/image": cameras["base"], "observation/wrist_image": cameras["left_wrist"],
        "observation/state": feature["state"], "prompt": feature["instruction"],
    })))
    _assert_pi05_images(online, {name: cameras[name] for name in ("base", "left_wrist")})
    expected = torch.round((online["pixel_values"] + 1) * 127.5).to(torch.uint8)
    torch.testing.assert_close(training_images, expected)


@pytest.mark.parametrize("with_secondary", [False, True])
def test_droid_isaac_bridge_preserves_exterior_and_wrist_grid(tmp_path, cameras, with_secondary):
    request = {
        "observation/exterior_image_1_left": cameras["base"],
        "observation/wrist_image_left": cameras["left_wrist"],
        "observation/joint_position": np.zeros(7), "observation/gripper_position": [0.0],
        "prompt": "pick the mug",
    }
    if with_secondary:
        request["observation/exterior_image_2_left"] = cameras["secondary"]
    observation = _canonical(tmp_path, droid_openpi_to_canonical(request))
    model = SimpleNamespace(
        _generator_policy_image_hw=(8, 8),
        _generator_policy_stats={
            "state_joint_q01": -np.ones(7), "state_joint_q99": np.ones(7),
            "state_gripper_q01": -np.ones(1), "state_gripper_q99": np.ones(1),
        },
    )
    inputs = build_generator_policy_inputs(
        model, instruction=observation.instruction, rgb_views=observation.rgb_views,
        proprio_state=observation.proprio_state, device=torch.device("cpu"),
    )
    secondary = cameras["secondary"] if with_secondary else cameras["base"]
    for key, image in (("exterior_image_1_left", cameras["base"]), ("exterior_image_2_left", secondary), ("wrist_image_left", cameras["left_wrist"])):
        np.testing.assert_array_equal(inputs[f"video.{key}"][0], image)
    normalizer = GeneratorInputNormalizer(prompt_path=None, embodiment="oxe_droid")
    grid = normalizer._compose_raw_video(inputs)
    np.testing.assert_array_equal(grid[0, 0, :8], np.repeat(cameras["left_wrist"], 2, axis=1))
    np.testing.assert_array_equal(grid[0, 0, 8:, :8], cameras["base"])
    np.testing.assert_array_equal(grid[0, 0, 8:, 8:], secondary)
    training_images = np.stack((cameras["base"], secondary, cameras["left_wrist"]))[None, None]
    torch_grid = normalizer._compose_enactive_generator_images(training_images)
    np.testing.assert_array_equal(torch_grid.numpy(), grid)
