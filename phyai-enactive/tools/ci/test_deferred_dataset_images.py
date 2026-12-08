"""Worker image plans preserve legacy sampling and execute pixels on the model device."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from torchvision.transforms import v2 as T
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor, materialize_decoded_images
from enactive.data.common.image_processing import validate_device_image_processing
from enactive.data.trajectory.map.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from enactive.data.trajectory.map.transform.concat import ConcatTransform
from enactive.data.trajectory.map.transform.prepare_enactive import PrepareEnactiveTransform
from enactive.data.trajectory.map.transform.understander_goal import ExtractUnderstanderImagesTransform
from enactive.data.trajectory.map.transform.numpy_video import NumpyResizeTransform
from enactive.data.trajectory.sharded.transforms.video import (
    VideoColorJitterTransform,
    VideoCropTransform,
    VideoResizeTransform,
    _batch_color_jitter,
)


def _video(seed=37, shape=(5, 23, 31, 3)):
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


def _configured(cls, **kwargs):
    transform = cls(apply_to=["video.front", "video.left"], **kwargs)
    transform.original_resolutions = {key: (31, 23) for key in transform.apply_to}
    transform.train_transform = transform.get_transform("train")
    transform.eval_transform = transform.get_transform("eval")
    return transform


@pytest.mark.parametrize("seed", [0, 19, 300])
@pytest.mark.parametrize("training", [True, False])
def test_map_pipeline_matches_legacy_pixels_and_rng(seed, training, monkeypatch):
    raw = {"video.front": _video(), "video.left": _video(90)}
    transforms = [
        _configured(VideoToTensor),
        _configured(VideoColorJitter, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
        _configured(VideoResize, height=17, width=25),
        _configured(VideoCrop, height=17, width=25, scale=0.85),
        _configured(VideoResize, height=11, width=13),
        _configured(VideoToNumpy),
    ]
    # Original transform contract: concatenate camera/time dimensions, sample
    # once, execute then split. Reference intentionally has no deferred carrier.
    torch.manual_seed(seed)
    reference = torch.from_numpy(np.concatenate(list(raw.values()))).float().div(255).permute(0, 3, 1, 2)
    for transform in transforms[1:-1]:
        operation = transform.train_transform if training else transform.eval_transform
        if operation is not None:
            reference = operation(reference)
    reference = (reference.permute(0, 2, 3, 1) * 255).to(torch.uint8)
    expected_rng = torch.get_rng_state().clone()

    torch.manual_seed(seed)
    sample = dict(raw)
    # Dataset transforms may inspect shapes and draw RNG but may not run any
    # numerical image kernel before the rank receives the sample.
    with monkeypatch.context() as blocked:

        def reject(*args, **kwargs):
            raise AssertionError("image pixels processed inside dataset worker")

        for name in (
            "resize",
            "crop",
            "center_crop",
            "adjust_brightness",
            "adjust_contrast",
            "adjust_saturation",
            "adjust_hue",
        ):
            blocked.setattr(T.functional, name, reject)
        blocked.setattr(cv2, "resize", reject)
        for transform in transforms:
            transform.training = training
            sample = transform(sample)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    serialized = pickle.dumps(sample)
    result = materialize_decoded_images(pickle.loads(serialized), device=torch.device("cpu"))
    assert torch.equal(torch.cat(list(result.values())), reference)
    assert torch.equal(torch.get_rng_state(), expected_rng), "materialization must not draw augmentation RNG"
    np.testing.assert_array_equal(raw["video.front"], _video())


def test_understander_branch_layout_views_and_nested_goal():
    raw = {"video.front": _video(), "video.left": _video(91)}
    sample = _configured(VideoToTensor)(dict(raw))
    sample = ExtractUnderstanderImagesTransform(
        apply_to=["video.front"],
        generator_memory_size=2,
        current_view_keys={"front": "video.front", "left": "video.left"},
        current_view_order=["left", "front", "right"],
        missing_view_strategy="zero",
    )(sample)
    expected_history = raw["video.front"][:-2]
    expected_current = np.concatenate(
        [raw["video.left"][-1:], raw["video.front"][-1:], np.zeros_like(raw["video.front"][-1:])]
    )
    sample = _configured(VideoToNumpy)(sample)
    sample = ConcatTransform(video_concat_order=["video.front", "video.left"])(sample)
    image = PrepareEnactiveTransform._video_to_channel_first(sample["video"]).unsqueeze(0).float()
    features = BatchFeature(
        {
            "generator_images": image[:, -2:],
            "understander_images": DeferredImageTensor.from_value(sample["understander_images"])
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .float(),
            "goal": BatchFeature({"image": image[:, -1:]}),
            "current": sample["understander_current_view_images"],
            "action_input": {"state": torch.tensor([3.0])},
        }
    )
    out = materialize_decoded_images(features, device=torch.device("cpu"))
    assert isinstance(out, BatchFeature) and isinstance(out["goal"], BatchFeature)
    assert out["action_input"]["state"] is features["action_input"]["state"]
    assert tuple(out["generator_images"].shape) == (1, 2, 2, 3, 23, 31)
    assert torch.equal(
        out["generator_images"][0, :, 0], torch.from_numpy(raw["video.front"][-2:]).permute(0, 3, 1, 2).float()
    )
    assert torch.equal(out["understander_images"][0], torch.from_numpy(expected_history).permute(0, 3, 1, 2).float())
    assert torch.equal(out["current"], torch.from_numpy(expected_current))
    assert torch.equal(out["goal"]["image"], out["generator_images"][:, -1:])


@pytest.mark.parametrize(
    "shape,target", [((3, 23, 31, 3), (17, 25)), ((2, 8, 6, 3), (15, 13)), ((1, 77, 109, 3), (11, 17))]
)
def test_legacy_linear_resize_has_bounded_opencv_quantization_difference(shape, target):
    raw = _video(shape=shape)
    expected = np.stack([cv2.resize(frame, target[::-1], interpolation=cv2.INTER_LINEAR) for frame in raw])
    for transform in (
        NumpyResizeTransform(apply_to=["video"], height=target[0], width=target[1]),
        VideoResizeTransform(["video"], *target),
    ):
        node = transform({"video": raw})["video"]
        assert isinstance(node, DeferredImageTensor)
        actual = node.materialize(device="cpu").numpy()
        delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
        assert delta.max() <= 1
        assert delta.mean() < 0.2


def test_sharded_jitter_and_crop_sample_existing_rng_order(monkeypatch):
    raw = _video()
    original = raw.copy()
    seed = 120
    reference_rng = np.random.default_rng(seed)
    b, c, s = reference_rng.uniform(-0.3, 0.3), reference_rng.uniform(0.6, 1.4), reference_rng.uniform(0.5, 1.5)
    h = reference_rng.uniform(-0.08, 0.08) * 180
    expected = _batch_color_jitter(raw.copy(), b, c, s, h)
    expected_rng_state = reference_rng.bit_generator.state
    actual_rng = np.random.default_rng(seed)
    monkeypatch.setattr(np.random, "default_rng", lambda: actual_rng)
    node = VideoColorJitterTransform(["video"])({"video": raw})["video"]
    assert actual_rng.bit_generator.state == expected_rng_state
    actual = node.materialize(device="cpu").numpy()
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert delta.max() <= 2
    assert delta.mean() < 0.05
    np.testing.assert_array_equal(raw, original)

    rng = np.random.Generator(np.random.PCG64(90))
    oracle_rng = np.random.Generator(np.random.PCG64(90))
    monkeypatch.setattr(np.random, "default_rng", lambda: rng)
    crop_h, crop_w = int(23 * np.sqrt(0.95)), int(31 * np.sqrt(0.95))
    top = oracle_rng.integers(0, 23 - crop_h + 1)
    left = oracle_rng.integers(0, 31 - crop_w + 1)
    crop = VideoCropTransform(["video"], height=23, width=31)({"video": node})["video"]
    assert rng.bit_generator.state == oracle_rng.bit_generator.state
    assert torch.equal(
        crop.materialize(device="cpu"), torch.from_numpy(actual[:, top : top + crop_h, left : left + crop_w])
    )


def test_sharded_eval_preserves_rgb_and_center_crops(monkeypatch):
    raw = _video()
    jitter = VideoColorJitterTransform(["video"])
    crop = VideoCropTransform(["video"], height=23, width=31, scale=0.64)
    jitter.training = crop.training = False

    def reject_augmentation_rng(*_args, **_kwargs):
        pytest.fail("evaluation must not draw augmentation RNG")

    monkeypatch.setattr(np.random, "default_rng", reject_augmentation_rng)
    sample = jitter({"video": raw})
    assert sample["video"] is raw
    actual = crop(sample)["video"].materialize(device="cpu")
    expected = T.functional.center_crop(torch.from_numpy(raw).permute(0, 3, 1, 2), [18, 24])
    assert torch.equal(actual, expected.permute(0, 2, 3, 1))


def test_gpu_backend_validation_is_early_and_cpu_diagnostic_stays_available():
    transform = VideoResize(apply_to=["video"], backend="albumentations", height=7, width=9)
    dataset = SimpleNamespace(datasets=[SimpleNamespace(transforms=[transform])])
    # Device object alone is sufficient; validation must not initialize CUDA.
    validate_device_image_processing(dataset, device="cpu")
    with pytest.raises(ValueError, match="backend='torchvision'"):
        validate_device_image_processing(dataset, device="cuda")
    transform.backend = "torchvision"
    validate_device_image_processing(dataset, device="cuda")
    dataset.dataset = dataset  # wrapper cycle must terminate
    validate_device_image_processing(dataset, device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA validation runs in Slurm")
def test_cuda_materialization_all_operations_and_device():
    raw = _video()
    node = DeferredImageTensor.from_value(raw).unit_float().permute(0, 3, 1, 2)
    params = T.ColorJitter(0.3, 0.4, 0.5, 0.08).make_params([torch.empty(node.shape, device="meta")])
    node = node.torchvision_color_jitter(params).torchvision_resize((17, 25), "bilinear", True)
    node = node.torchvision_crop(top=2, left=1, height=11, width=13).permute(0, 2, 3, 1).uint8_from_unit()
    node = node.linear_resize_hwc((9, 7)).legacy_color_jitter_hwc(0.03, 1.1, 0.8)
    actual = pickle.loads(pickle.dumps(node)).materialize(device="cuda")
    expected = node.materialize(device="cpu")
    assert actual.is_cuda and actual.dtype == torch.uint8
    assert (actual.cpu().to(torch.int16) - expected.to(torch.int16)).abs().max() <= 2


def test_registered_navigation_visual_stages_defer_complete_source(monkeypatch):
    """The registered N1 source graph keeps every pixel kernel for rank materialization."""
    from types import SimpleNamespace
    from enactive.data.trajectory.map.data_configs.enactive_n1_data_config import EnactiveN1DataConfig
    from enactive.data.trajectory.map.transform.video import VideoToNumpy, VideoToTensor

    cfg = EnactiveN1DataConfig(
        generator_memory_size=2,
        understander_memory_size=1,
        understander_image_height=6,
        understander_image_width=9,
        image_size=16,
        understander_multiview={"view_order": ["front"], "missing_view_strategy": "error"},
    )
    raw = {f"video.{name}": _video(seed, (3, 6, 9, 3)) for seed, name in ((11, "front"), (12, "left"))}
    metadata = SimpleNamespace(
        modalities=SimpleNamespace(video={name: SimpleNamespace(resolution=(9, 6)) for name in ("front", "left")})
    )
    import enactive.core.common.image_processing as image_processing

    def reject(*args, **kwargs):
        raise AssertionError("worker resize")

    monkeypatch.setattr(image_processing, "resize_linear_image", reject)
    import enactive.core.common.decoded_images as decoded_images

    monkeypatch.setattr(decoded_images, "resize_linear_image", reject)
    started = False
    for transform in cfg.transforms.transforms:
        started = started or isinstance(transform, VideoToTensor)
        if not started:
            continue
        transform.set_metadata(metadata)
        transform.eval()
        raw = transform(raw)
        if isinstance(transform, VideoToNumpy):
            break
    assert isinstance(raw["video.front"], DeferredImageTensor)
    assert isinstance(raw["understander_images"], DeferredImageTensor)
    assert isinstance(raw["understander_current_view_images"], DeferredImageTensor)
    result = materialize_decoded_images(raw, device=torch.device("cpu"))
    assert result["video.front"].dtype == torch.uint8
    assert result["video.front"].shape == (3, 16, 16, 3)
    assert result["understander_images"].shape == (1, 6, 9, 3)
    assert result["understander_current_view_images"].shape == (1, 6, 9, 3)
