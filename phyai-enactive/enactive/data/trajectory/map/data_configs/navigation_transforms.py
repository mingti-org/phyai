"""Compose shared navigation transforms around adapter-owned action semantics."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from enactive.data.common.understander_multiview import (
    normalize_understander_multiview_config,
    understander_current_view_extract_kwargs,
)
from enactive.data.trajectory.map.dataset import ModalityConfig
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform, ModalityTransform
from enactive.data.trajectory.map.transform.concat import ConcatTransform
from enactive.data.trajectory.map.transform import (
    AddUnderstanderGoalTransform,
    ExtractUnderstanderImagesTransform,
    NumpyResizeTransform,
    PrepareEnactiveTransform,
)
from enactive.data.trajectory.map.transform.preprocess import SelectIndicesTransform
from enactive.data.trajectory.map.transform.state_action import StateActionToTensor, StateActionTransform
from enactive.data.trajectory.map.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)


def build_navigation_transforms(
    modalities: Mapping[str, ModalityConfig],
    metadata: Mapping[str, Any],
    *,
    action_horizon: int,
    action_key: str,
    action_transforms: Sequence[ModalityTransform],
    action_normalizer: ModalityTransform,
    instruction_transforms: Sequence[ModalityTransform] = (),
    pre_crop_size: tuple[int, int] | None = (270, 480),
    instruction_parser: Callable[[Any, int], str] | None = None,
) -> ComposedModalityTransform:
    """Preserve augmentation/action order while sharing video, state and packing.

    Adapters supply raw-action conversion and normalization explicitly. The
    resolved video selector owns history counts and sampling for images and
    pose reconstruction alike. Pre-crop resizing is a geometry choice.
    """
    video_keys = modalities["video"].modality_keys
    state_keys = modalities["state"].modality_keys
    action_keys = [action_key, "action.farthest_point"]
    image_size = metadata.get("image_size", 224)
    selector = modalities["video"].delta_indices
    generator_memory_size = selector.generator_memory_size
    understander_memory_size = selector.understander_memory_size
    sampling = selector.understander_sampling
    multiview = normalize_understander_multiview_config(metadata.get("understander_multiview"))
    understander_keys = ["understander_images"]
    if multiview.get("enabled", False):
        understander_keys.append("understander_current_view_images")
    crop_size = dict(zip(("height", "width"), pre_crop_size)) if pre_crop_size is not None else {}
    return ComposedModalityTransform(transforms=[
        *instruction_transforms,
        VideoToTensor(apply_to=video_keys, backend="torchvision"),
        VideoColorJitter(
            apply_to=video_keys, brightness=0.3, contrast=0.4, saturation=0.5,
            hue=0.08, backend="torchvision",
        ),
        ExtractUnderstanderImagesTransform(
            apply_to=video_keys, generator_memory_size=generator_memory_size,
            **understander_current_view_extract_kwargs(multiview),
        ),
        NumpyResizeTransform(
            apply_to=understander_keys,
            height=int(metadata.get("understander_image_height", 270)),
            width=int(metadata.get("understander_image_width", 480)),
        ),
        *([VideoResize(
            apply_to=video_keys, **crop_size, interpolation="linear", backend="torchvision",
        )] if pre_crop_size is not None else []),
        VideoCrop(apply_to=video_keys, scale=0.95, backend="torchvision", **crop_size),
        VideoResize(
            apply_to=video_keys, height=image_size, width=image_size,
            interpolation="linear", backend="torchvision",
        ),
        VideoToNumpy(apply_to=video_keys),
        StateActionToTensor(apply_to=state_keys),
        AddUnderstanderGoalTransform(apply_to=state_keys, understander_memory_size=understander_memory_size),
        SelectIndicesTransform(apply_to=state_keys, indices=[0]),
        *action_transforms,
        StateActionTransform(apply_to=state_keys, normalization_modes={key: "min_max" for key in state_keys}),
        StateActionToTensor(apply_to=action_keys),
        action_normalizer,
        ConcatTransform(
            video_concat_order=video_keys, state_concat_order=state_keys, action_concat_order=action_keys,
        ),
        PrepareEnactiveTransform(
            max_state_dim=64, max_action_dim=32, action_horizon=action_horizon,
            generator_memory_size=generator_memory_size, memory_size=selector.memory_size,
            understander_memory_size=understander_memory_size,
            understander_sampling_mode=sampling.get("mode", "frame_ebbinghaus") if isinstance(sampling, dict) else str(sampling),
            understander_sampling=sampling,
            inject_rel_pose_generator=bool(metadata.get("inject_rel_pose_generator", False)),
            cot_source_key=str(metadata.get("cot_source_key", "extra.cot")),
            instruction_parser=instruction_parser,
        ),
    ])
