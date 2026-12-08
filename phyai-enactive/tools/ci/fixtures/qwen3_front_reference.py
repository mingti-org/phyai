"""Frozen full-native mixing from eca9d334, for bounded equivalence checks."""
from typing import Optional
import torch

def reference_mix_current_front(
    self,
    model,
    pixel_values: torch.FloatTensor,
    image_grid_thw: torch.LongTensor,
    *,
    current_embeds: list[torch.Tensor],
    current_deepstack: list[torch.Tensor],
    visual,
    image_counts_per_sample: Optional[torch.Tensor] = None,
    sample_indices: Optional[torch.Tensor] = None,
):
    """Replace only the per-sample front-current image with video_vit tokens."""

    sample_count = len(current_embeds)
    image_count = int(image_grid_thw.shape[0])
    if image_counts_per_sample is not None:
        counts = [int(v) for v in image_counts_per_sample.detach().cpu().tolist()]
        if sum(counts) != image_count or any(v < 1 for v in counts):
            raise ValueError(
                "visual_memory_image_counts_per_sample must match image placeholders: "
                f"counts={counts}, image_count={image_count}, memory_samples={sample_count}"
            )
        if sample_indices is None:
            indices = list(range(len(counts)))
        else:
            indices = [int(v) for v in sample_indices.detach().cpu().tolist()]
        if len(indices) != sample_count:
            raise ValueError(
                "visual_memory_sample_indices must match memory batch size: "
                f"indices={indices}, memory_samples={sample_count}"
            )
        if any(idx < 0 or idx >= len(counts) for idx in indices):
            raise ValueError(
                "visual_memory_sample_indices are outside batch image-count range: "
                f"indices={indices}, batch_samples={len(counts)}"
            )
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        front_indices = []
        for sample_idx in indices:
            front_indices.append(offsets[sample_idx])
    else:
        if sample_count <= 0 or image_count % sample_count != 0:
            raise ValueError(
                "current multiview image count must be a fixed multiple of memory batch size: "
                f"image_count={image_count}, memory_samples={sample_count}"
            )
        views_per_sample = image_count // sample_count
        if views_per_sample < 2:
            raise ValueError(
                f"mixed current multiview path expected at least 2 views per sample, got {views_per_sample}"
            )
        front_indices = [i * views_per_sample for i in range(sample_count)]

    native_embeds, native_deepstack = self.native_image_features(model, pixel_values, image_grid_thw)
    native_embeds = list(native_embeds)

    native_sizes = [int(t.shape[0]) for t in native_embeds]
    expected_front_sizes = [native_sizes[idx] for idx in front_indices]
    actual_front_sizes = [int(t.shape[0]) for t in current_embeds]
    if expected_front_sizes != actual_front_sizes:
        raise ValueError(
            "video_vit front-current token count does not match front image placeholders: "
            f"front image sizes={expected_front_sizes}, video_vit sizes={actual_front_sizes}. "
            "The current front image processor and memory video processor must share a spatial grid."
        )

    for sample_idx, image_idx in enumerate(front_indices):
        native_embeds[image_idx] = current_embeds[sample_idx]

    if not native_deepstack or not current_deepstack:
        return native_embeds, native_deepstack

    image_offsets = [0]
    for size in native_sizes:
        image_offsets.append(image_offsets[-1] + int(size))
    current_offsets = [0]
    for size in actual_front_sizes:
        current_offsets.append(current_offsets[-1] + int(size))

    mixed_deepstack = []
    for native_layer, current_layer in zip(native_deepstack, current_deepstack, strict=True):
        mixed_layer = native_layer.clone()
        for sample_idx, image_idx in enumerate(front_indices):
            dst_start, dst_end = image_offsets[image_idx], image_offsets[image_idx + 1]
            src_start, src_end = current_offsets[sample_idx], current_offsets[sample_idx + 1]
            mixed_layer[dst_start:dst_end] = current_layer[src_start:src_end]
        mixed_deepstack.append(mixed_layer)
    return native_embeds, mixed_deepstack
