"""Exact CPU contracts for frame batching and native shared image outputs."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from enactive.training.sft.collator_helpers import cat_image_tensors, cast_batch_to_dtype
from enactive.training.sft.collator_visual import prepare_understander_frames, tensors_to_cpu_uint8_hwc_frames


def scalar_frame(tensor):
    # Frozen pre-optimization oracle; production has no legacy dispatch.
    if tensor.dtype in (torch.bfloat16, torch.float16):
        tensor = tensor.float()
    if torch.is_floating_point(tensor):
        if float(tensor.max().item()) <= 1.0 and float(tensor.min().item()) >= 0.0:
            tensor = (tensor * 255.0).round()
        tensor = tensor.clamp(0.0, 255.0).to(torch.uint8)
    else:
        tensor = tensor.to(torch.uint8)
    return tensor.permute(1, 2, 0).contiguous().cpu()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64,
                                  torch.uint8, torch.int16, torch.int64, torch.bool])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_per_frame_values_layout_rng_and_isolation(dtype, noncontiguous):
    images = torch.arange(6 * 3 * 5 * 7).reshape(2, 3, 3, 5, 7).to(torch.float64) % 256
    images[0, 0] /= 255
    images[0, 1] = 0.5 / 255
    images[1, 0] -= 30
    images[1, 1, 0, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    images = images.to(dtype)
    if noncontiguous:
        images = images.transpose(-1, -2)
    before = images.clone()
    rng = torch.get_rng_state().clone()
    result = tensors_to_cpu_uint8_hwc_frames(images)
    expected = torch.stack([torch.stack([scalar_frame(frame) for frame in sample]) for sample in images])
    assert torch.equal(result, expected) and result.is_contiguous()
    assert result.dtype == torch.uint8 and result.device.type == "cpu"
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(images, before, rtol=0, atol=0, equal_nan=True)
    saved = result[1].clone()
    result[0].zero_()
    assert torch.equal(result[1], saved)
    torch.testing.assert_close(images, before, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("time", [1, 2, 3, 10])
def test_frame_routing_and_original_precision_current_views(time):
    images = (torch.arange(2 * time * 3 * 4 * 5).reshape(2, time, 3, 4, 5) % 256).to(torch.bfloat16)
    views = [(torch.arange(4 * 3 * 4 * 5).reshape(1, 4, 3, 4, 5) % 256).float() / 255, None]
    result = prepare_understander_frames({"understander_images": images}, views,
                                        current_view_names=("f", "l", "r", "b"))
    current, videos, history, current_views = result
    assert current_views[1] is None
    for v in range(4):
        assert torch.equal(current_views[0][v], scalar_frame(views[0][0, v]))
    if time >= 3:
        assert videos is None
        for b in range(2):
            assert torch.equal(current[b], scalar_frame(images[b, -1]))
            assert all(torch.equal(history[b][t], scalar_frame(images[b, t])) for t in range(time - 1))
    elif time == 2:
        assert current is history is None
        assert all(torch.equal(videos[b][t], scalar_frame(images[b, t])) for b in range(2) for t in range(time))
    else:
        assert videos is history is None
        assert all(torch.equal(current[b], scalar_frame(images[b, 0])) for b in range(2))
    with pytest.raises(ValueError, match="view count"):
        prepare_understander_frames({"understander_images": images}, views, current_view_names=("f",))


@pytest.mark.parametrize("kind", ["unit", "nonunit", "mixed"])
def test_owned_scratch_across_group_boundaries(kind):
    frames = torch.linspace(0, 1, 17 * 3 * 4 * 5).reshape(1, 17, 3, 4, 5)
    if kind == "nonunit":
        frames = frames * 255 + 1
    elif kind == "mixed":
        frames[:, 7:10] = frames[:, 7:10] * 255 + 1
    before = frames.clone()
    expected = torch.stack([scalar_frame(f) for f in frames[0]]).unsqueeze(0)
    result = tensors_to_cpu_uint8_hwc_frames(frames)
    assert torch.equal(result, expected) and result.is_contiguous()
    assert torch.equal(frames, before)
    result.zero_()
    assert torch.equal(frames, before)


@pytest.mark.parametrize("dtype", [None, torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("source_dtype", [torch.float32, torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("worker", [False, True])
def test_shared_cat_survives_final_cast_exactly(monkeypatch, dtype, source_dtype, worker):
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0) if worker else None)
    inputs = [(torch.arange(120).reshape(1, 2, 3, 4, 5) + i).to(source_dtype).transpose(-1, -2) for i in range(4)]
    copies = [value.clone() for value in inputs]
    expected = cast_batch_to_dtype({"images": torch.cat(inputs)}, dtype)["images"]
    result = cat_image_tensors(inputs, dtype)
    final = cast_batch_to_dtype({"images": result}, dtype)["images"]
    assert final is result and torch.equal(final, expected) and final.dtype == expected.dtype
    assert final.is_contiguous() and final.is_shared() == worker
    later = cat_image_tensors(inputs, dtype)
    later.zero_()
    assert torch.equal(final, expected)
    assert all(torch.equal(value, copy) for value, copy in zip(inputs, copies))


class ImageDataset(Dataset):
    def __len__(self):
        return 24

    def __getitem__(self, index):
        return torch.full((1, 2, 3, 8, 8), float(index))


def shared_collate(samples):
    batch = cat_image_tensors(samples, torch.bfloat16)
    assert batch.is_shared()
    assert cast_batch_to_dtype({"images": batch}, torch.bfloat16)["images"] is batch
    return batch


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_native_dataloader_prefetch_cannot_overwrite_held_batches(method):
    loader = DataLoader(ImageDataset(), batch_size=4, num_workers=2, prefetch_factor=4,
                        multiprocessing_context=method, collate_fn=shared_collate,
                        generator=torch.Generator().manual_seed(42))
    held = list(loader)
    for batch_index, batch in enumerate(held):
        assert batch.is_shared()
        for i in range(4):
            assert torch.equal(batch[i], torch.full_like(batch[i], 4 * batch_index + i))
    held[-1].zero_()
    assert float(held[0][3, 0, 0, 0, 0]) == 3.0
