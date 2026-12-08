"""Keep decoded samples on the host until their model rank prepares a batch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate, get_worker_info

from enactive.core.common.decoded_images import DeferredImageTensor


DEFERRED_COLLATION_KEY = "_deferred_collation"
_IMAGE_FIELDS = {"understander_images", "generator_images", "understander_current_view_images"}


@dataclass(frozen=True, slots=True)
class _PackedImage:
    batch: int
    index: int


def _packable_pixels(value: Any) -> bool:
    """NumPy bytes travel inline in the worker queue. Torch already shares its storage."""
    return (
        isinstance(value, np.ndarray)
        and value.dtype == np.uint8
        and value.ndim >= 3
        and value.flags.c_contiguous
        and all(stride >= 0 for stride in value.strides)
    )


def _shared_image_batch(images: list[np.ndarray]) -> torch.Tensor:
    """Copy decoded arrays, including read-only PIL views, directly into worker shared storage."""
    if all(image.flags.writeable for image in images):
        return default_collate([torch.from_numpy(image) for image in images])
    first = images[0]
    prototype = torch.empty(0, dtype=torch.uint8, device="cpu")
    storage = prototype._typed_storage()._new_shared(len(images) * first.size, device=prototype.device)
    batch = prototype.new(storage).view(len(images), *first.shape)
    np.stack(images, out=batch.numpy())
    return batch


def _uniform_cameras(features: list[dict[str, Any]]) -> bool:
    layout = None
    for row in features:
        views = row.get("rgb_views")
        if not isinstance(views, dict) or not views or not all(_packable_pixels(frame) for frame in views.values()):
            return False
        shapes = {name: frame.shape for name, frame in views.items()}
        if layout is not None and shapes != layout:
            return False
        layout = shapes
    return True


def _map_image_pixels(
    features: list[dict[str, Any]], map_pixel: Callable[[Any, str | None], Any], *, cameras: bool
) -> list[dict[str, Any]]:
    """Replace pixel leaves while preserving shared transform nodes and repeated frames."""
    memo: dict[int, Any] = {}

    def visit(value, camera=None):
        if id(value) in memo:
            return memo[id(value)]
        if isinstance(value, DeferredImageTensor):
            if value.inputs:
                result = replace(value, inputs=tuple(visit(node) for node in value.inputs))
            else:
                result = replace(value, pixels=visit(value.pixels))
        elif isinstance(value, (list, tuple)):
            result = type(value)(visit(item, camera) for item in value)
        else:
            result = map_pixel(value, camera)
        memo[id(value)] = result
        return result

    def map_fields(row):
        updates = {}
        for key, value in row.items():
            if cameras and key in ("rgb_views", "visual_memory_frames") and isinstance(value, dict):
                updates[key] = {name: visit(frames, name) for name, frames in value.items()}
            elif isinstance(value, DeferredImageTensor):
                updates[key] = visit(value)
            elif key == "goal" and isinstance(value, Mapping):
                mapped = map_fields(value)
                if mapped is not value:
                    updates[key] = mapped
        return type(row)({**row, **updates}) if updates else row

    return [map_fields(row) for row in features]


@dataclass(frozen=True)
class DeferredWorkerCollator:
    """Spawn-safe worker callable containing only a rank-owned collation key."""

    collator_key: str

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        return defer_collation(features, collator_key=self.collator_key)


@dataclass
class DeferredCollation:
    """Picklable raw samples, deliberately opaque to Accelerate's device transfer.

    No processor, model, CUDA tensor, or callable crosses the worker boundary.
    A sequence carries one instance per timestep, so only the current step is
    materialized on the device. The rank retains the actual collator instance.
    """

    collator_key: str
    features: list[dict[str, Any]]
    require_row_identity: bool = False
    drop_visual_memory: bool = False
    image_batches: tuple[torch.Tensor, ...] = ()
    current_view_names: tuple[str, ...] = ()

    def pack_images(self) -> None:
        """Stack decoded bytes in worker shared storage without executing image operations."""
        cameras = _uniform_cameras(self.features)
        if cameras and all("visual_memory_frames" not in row and _IMAGE_FIELDS.isdisjoint(row) for row in self.features):
            views = [row["rgb_views"] for row in self.features]
            self.current_view_names = tuple(views[0])
            self.image_batches = tuple(_shared_image_batch([view[name] for view in views]) for name in views[0])
            self.features = [type(row)({**row, "rgb_views": tuple(row["rgb_views"])}) for row in self.features]
            return

        groups: list[list[np.ndarray]] = []
        group_ids: dict[tuple[str | None, tuple[int, ...]], int] = {}

        def pack(pixels, camera):
            if not _packable_pixels(pixels):
                return pixels
            group_id = group_ids.setdefault((camera, tuple(pixels.shape)), len(groups))
            if group_id == len(groups):
                groups.append([])
            group = groups[group_id]
            slot = _PackedImage(group_id, len(group))
            group.append(pixels)
            return slot

        features = _map_image_pixels(self.features, pack, cameras=cameras)
        if groups:
            self.image_batches = tuple(_shared_image_batch(group) for group in groups)
            self.features = features

    def pin_memory(self) -> DeferredCollation:
        self.image_batches = tuple(batch.pin_memory() for batch in self.image_batches)
        return self

    def features_on_device(self, device: torch.device) -> list[dict[str, Any]]:
        if not self.image_batches:
            return self.features
        batches = [batch.to(device, non_blocking=True).unbind() for batch in self.image_batches]
        if self.current_view_names:
            cameras = dict(zip(self.current_view_names, batches, strict=True))
            return [
                type(row)({**row, "rgb_views": {name: cameras[name][index] for name in row["rgb_views"]}})
                for index, row in enumerate(self.features)
            ]

        def unpack(value, camera):
            return batches[value.batch][value.index] if isinstance(value, _PackedImage) else value

        return _map_image_pixels(self.features, unpack, cameras=True)


def defer_collation(features: list[dict[str, Any]], *, collator_key: str) -> dict[str, Any]:
    if not features:
        raise ValueError("Cannot defer an empty batch")
    payload = DeferredCollation(collator_key, features)
    if get_worker_info() is not None:
        payload.pack_images()
    # The first tensor declares the true batch size to Trainer/Accelerate without
    # exposing a variable-sized camera or a single sample's temporal dimension.
    batch = {
        "_deferred_batch_size": torch.empty((len(features), 0), dtype=torch.uint8),
        DEFERRED_COLLATION_KEY: payload,
        "sample_meta": [feature.get("sample_meta") or feature.get("_sample_meta") or {} for feature in features],
    }
    if all("action_input" in feature for feature in features):
        # Sequence distillation compares the canonical supervised carriers before
        # either processor runs. The deferred samples remain the source of truth.
        batch["action_input"] = [feature["action_input"] for feature in features]
    return batch


def prepare_deferred_collation(
    inputs: dict[str, Any],
    *,
    collator: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Resolve a worker envelope through the rank's existing collator graph."""
    payload = inputs.get(DEFERRED_COLLATION_KEY)
    if payload is None:
        return inputs
    if not isinstance(payload, DeferredCollation):
        raise TypeError("Invalid deferred collation payload")
    pending = [collator]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        if candidate is None or id(candidate) in visited:
            continue
        visited.add(id(candidate))
        if getattr(candidate, "_deferred_collator_key", None) == payload.collator_key:
            prepared = candidate.prepare_on_device(payload.features_on_device(device), device=device)
            if not isinstance(prepared, dict):
                raise TypeError("Rank-local collator must return a batch dictionary")
            if payload.require_row_identity:
                expected = [
                    feature.get("sample_meta") or feature.get("_sample_meta") or {} for feature in payload.features
                ]
                actual = prepared.get("sample_meta")
                identity_keys = ("source", "dataset_path", "episode_index", "step_index")
                expected_identity = [tuple(str(row.get(key)) for key in identity_keys) for row in expected]
                actual_identity = (
                    None if actual is None else [tuple(str(row.get(key)) for key in identity_keys) for row in actual]
                )
                if actual_identity != expected_identity:
                    raise RuntimeError("Device sequence collation changed row identity or ordering")
                if any(
                    key in prepared for key in ("long_sample_dropped_indices", "batch_memory_budget_dropped_indices")
                ):
                    raise RuntimeError("Device sequence collation cannot drop rows independently by timestep")
            if payload.drop_visual_memory:
                prepared = {key: value for key, value in prepared.items() if not key.startswith("visual_memory_")}
            return prepared
        # Existing resume, current-observation, sequence, and distillation
        # wrappers own these links; no model/dataset identity dispatch is needed.
        pending.extend(getattr(candidate, name, None) for name in ("collator", "base_collator", "student", "teacher"))
    raise ValueError("Deferred batch does not belong to this trainer's collator")
