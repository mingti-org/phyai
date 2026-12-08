"""Keep camera identity and pixel orientation through data and online inputs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import json_numpy
import numpy as np
import pytest
import torch

from enactive.core.common.decoded_images import materialize_decoded_images
from enactive.core.common.wire_io import encode_image
from enactive.data.common.understander_multiview import normalize_understander_multiview_config
from enactive.data.trajectory.map.transform.understander_goal import ExtractUnderstanderImagesTransform
from enactive.data.trajectory.sharded.transforms.video import AssembleCurrentViewImagesTransform
from enactive.runtime.inference.navigation.visual import collect_current_view_rgbs
from enactive.core.prompt.layout import build_prompt_content
from enactive.runtime.simulator.canonical import CanonicalAdapter
from scripts.configs.prompts import cot_10img_current4view as prompt


VIEWS = ("front", "left", "right", "rear")
ORDERS = (VIEWS, tuple(reversed(VIEWS)), ("right", "front", "rear", "left"))


@pytest.fixture
def camera_images():
    # Different channels and asymmetric corners expose RGB/BGR, flips, rotations,
    # and camera swaps that constant-color or identical camera fixtures conceal.
    y, x = np.indices((6, 9))
    return {
        name: np.stack((x * 7 + i * 40, y * 9 + i * 20, x + 3 * y + i * 30), axis=-1).astype(np.uint8)
        for i, name in enumerate(VIEWS)
    }


@pytest.mark.parametrize("insertion_order", ORDERS)
@pytest.mark.parametrize("encoding", ("numpy", "list", "png", "rgba"))
def test_named_views_survive_wire_selection_and_prompt(camera_images, tmp_path, insertion_order, encoding):
    def encode(image):
        if encoding == "list":
            return image.tolist()
        if encoding == "png":
            return encode_image(image, ext=".png")
        if encoding == "rgba":
            return np.concatenate((image, np.full((*image.shape[:2], 1), 255, dtype=np.uint8)), axis=-1)
        return image

    request = {
        "observation": {
            "state_xyzyaw": [0, 0, 0, 0],
            "rgb": np.full_like(camera_images["front"], 255),
            "rgb_views": {name: encode(camera_images[name]) for name in insertion_order},
        }
    }
    # Decode the JSON object as the actual HTTP boundary does, leaving NumPy
    # envelopes for CanonicalAdapter to decode rather than bypassing that code.
    wire = json.loads(json_numpy.dumps(request))
    observation = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(wire)
    np.testing.assert_array_equal(observation.rgb, camera_images["front"])
    selected = collect_current_view_rgbs(
        observation,
        np.zeros_like(observation.rgb),
        view_names=VIEWS,
        logger=None,
    )
    assert tuple(selected) == VIEWS
    history = [np.full_like(observation.rgb, value) for value in (201, 211, 221)]
    content, images, videos = build_prompt_content(
        prompt,
        user_text="Inspect each named direction.",
        frames=history,
        use_video_mode=True,
        current_view_names=VIEWS,
        current_view_images=list(selected.values()),
    )
    assert len(images) == 4 and len(videos) == 1
    assert len(videos[0]) == 2
    for actual, expected in zip(videos[0], history[:2], strict=True):
        np.testing.assert_array_equal(actual, expected)
    media_positions = [i for i, item in enumerate(content) if item["type"] == "image"]
    for name, actual, position in zip(VIEWS, images, media_positions, strict=True):
        np.testing.assert_array_equal(actual, camera_images[name])
        np.testing.assert_array_equal(content[position]["image"], camera_images[name])
        assert content[position - 1] == {"type": "text", "text": f"Current {name} view:"}


@pytest.mark.parametrize("missing", VIEWS)
def test_current_view_selection_rejects_each_missing_camera(camera_images, tmp_path, missing):
    available = {name: image for name, image in camera_images.items() if name != missing}
    observation = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {
            "observation": {
                "state_xyzyaw": [0, 0, 0, 0],
                "rgb_views": available,
            }
        }
    )
    with pytest.raises(ValueError, match=missing):
        collect_current_view_rgbs(observation, camera_images["front"], view_names=VIEWS, logger=None)


@pytest.mark.parametrize("view_order", ORDERS)
@pytest.mark.parametrize("reader", ("sharded", "map_hwc", "map_chw"))
def test_training_camera_fields_keep_identity_time_and_configured_order(camera_images, view_order, reader):
    fields = {name: f"video.camera_{i}" for i, name in enumerate(reversed(VIEWS))}
    config = normalize_understander_multiview_config(
        {
            "view_keys": fields,
            "view_order": list(view_order),
            "missing_view_strategy": "error",
        }
    )
    sample = {
        fields[name]: np.stack((np.full_like(image, 240), image))
        for name, image in reversed(list(camera_images.items()))
    }
    if reader == "sharded":
        transform = AssembleCurrentViewImagesTransform(
            config["view_keys"],
            view_order=config["view_order"],
            missing_view_strategy="error",
        )
    else:
        sample["video.history"] = np.full((2, 6, 9, 3), 251, dtype=np.uint8)
        sample = {key: torch.from_numpy(value) for key, value in sample.items()}
        if reader == "map_chw":
            sample = {key: value.permute(0, 3, 1, 2) for key, value in sample.items()}
        transform = ExtractUnderstanderImagesTransform(
            apply_to=["video.history"],
            generator_memory_size=1,
            current_view_keys=config["view_keys"],
            current_view_order=list(config["view_order"]),
            missing_view_strategy="error",
        )
    assembled = materialize_decoded_images(transform(sample), device=torch.device("cpu"))[
        "understander_current_view_images"
    ]
    assert assembled.shape == (4, 6, 9, 3)
    for name, actual in zip(view_order, assembled, strict=True):
        np.testing.assert_array_equal(actual, camera_images[name])


@pytest.mark.parametrize("adapter", ("n1", "minti", "ce", "seg_ce"))
@pytest.mark.parametrize("view_order", ORDERS)
def test_navigation_adapter_visual_pipeline_preserves_current_views(camera_images, view_order, adapter):
    from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import EnactiveCEDataConfig
    from enactive.data.trajectory.map.data_configs.enactive_n1_data_config import EnactiveN1DataConfig
    from enactive.data.trajectory.map.data_configs.enactive_n1_minti_data_config import EnactiveN1MintiDataConfig
    from enactive.data.trajectory.map.data_configs.enactive_seg_ce_data_config import EnactiveSegCEDataConfig
    from enactive.data.trajectory.map.transform.video import VideoToNumpy, VideoToTensor

    config_type = {
        "n1": EnactiveN1DataConfig,
        "minti": EnactiveN1MintiDataConfig,
        "ce": EnactiveCEDataConfig,
        "seg_ce": EnactiveSegCEDataConfig,
    }[adapter]
    config = config_type(
        generator_memory_size=2,
        understander_memory_size=1,
        understander_image_height=6,
        understander_image_width=9,
        image_size=16,
        understander_multiview={"view_order": list(view_order), "missing_view_strategy": "error"},
    )
    sample = {
        f"video.{name}": np.stack((np.full_like(image, 240), np.full_like(image, 220), image))
        for name, image in camera_images.items()
    }
    metadata = SimpleNamespace(
        modalities=SimpleNamespace(video={name: SimpleNamespace(resolution=(9, 6)) for name in VIEWS})
    )
    # Exercise each registered adapter's actual visual stages before state/action
    # transforms. Current views must be extracted before generator cropping.
    started = False
    for transform in config.transforms.transforms:
        started = started or isinstance(transform, VideoToTensor)
        if not started:
            continue
        transform.set_metadata(metadata)
        transform.eval()
        sample = transform(sample)
        if isinstance(transform, VideoToNumpy):
            break
    sample = materialize_decoded_images(sample, device=torch.device("cpu"))
    current_views = materialize_decoded_images(
        {"images": sample["understander_current_view_images"]}, device=torch.device("cpu")
    )["images"]
    for name, actual in zip(view_order, current_views, strict=True):
        np.testing.assert_array_equal(actual, camera_images[name])
    np.testing.assert_array_equal(sample["understander_images"], np.full((1, 6, 9, 3), 240, dtype=np.uint8))
    assert sample["video.front"].shape == (3, 16, 16, 3)
