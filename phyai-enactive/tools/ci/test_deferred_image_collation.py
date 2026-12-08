"""Worker isolation and rank-local preparation of variable-size raw cameras."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate.utils import send_to_device
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import BatchFeature
from transformers.trainer_pt_utils import find_batch_size

from enactive.core.common.decoded_images import DecodedImageSequence, DeferredImageTensor
from enactive.core.common.trajectory_distillation_collator import CurrentObservationCollator
from enactive.core.common.trajectory_sequence_collator import TrajectorySequenceCollator
from enactive.data.vqa import build_vqa_data
from enactive.modeling.components.visual_memory.processor import validate_observation_history
from enactive.training.sft.collator_deferred import DeferredCollation, prepare_deferred_collation
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


PROMPT = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/openpi_pi05_instruction.py"
DEVICE = torch.device(os.environ.get("ENACTIVE_TEST_IMAGE_DEVICE", "cpu"))


class RawCameras(Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, index):
        if torch.utils.data.get_worker_info() is not None:
            assert not torch.cuda.is_initialized()
        return {
            "rgb_views": {"base": np.full((7 + index, 9, 3), index, dtype=np.uint8)},
            "state": np.asarray([1.000123, index], dtype=np.float32),
            "sample_meta": {"source": "fixture", "dataset_path": "fixture", "episode_index": 0, "step_index": index},
        }


class RankAdapter:
    model_ready_batch = True

    def __call__(self, feature):
        raise AssertionError("Raw feature adapter must not execute in worker collation")

    def prepare_on_device(self, feature, *, device):
        assert torch.utils.data.get_worker_info() is None
        image = torch.from_numpy(feature["rgb_views"]["base"]).to(device)
        # A numerical operation observes the requested destination and FP32 state
        # has not been quantized to the model's BF16 compute preference.
        return {
            "pixel_values": image.float().mean((0, 1))[None],
            "state": torch.from_numpy(feature["state"]).to(device)[None],
            "sample_meta": feature["sample_meta"],
        }


class LabelAdapter:
    """Tiny supervised sample adapter exercising the real trainer GA boundary."""

    def prepare_on_device(self, feature, *, device):
        return {key: value.to(device) for key, value in feature.items()}


def collator():
    return VLACoTrainDataCollator(
        None,
        target_dtype=torch.bfloat16,
        prompt_path=PROMPT,
        include_goal_text_labels=False,
        model_ready_batch=True,
        training_feature_adapter=RankAdapter(),
        preserve_model_ready_float32=True,
        defer_to_model_device=True,
    )


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_raw_cameras_cross_workers_without_processing_or_precision_loss(method):
    prepare = collator()
    loader = DataLoader(
        RawCameras(), batch_size=3, num_workers=2, multiprocessing_context=method, collate_fn=prepare.for_worker()
    )
    batches = list(loader)
    for batch_index, raw in enumerate(batches):
        assert find_batch_size(raw) == 3
        payload = raw["_deferred_collation"]
        assert isinstance(payload, DeferredCollation)
        assert payload.features[0]["rgb_views"]["base"].dtype == np.uint8
        assert payload.features[0]["rgb_views"]["base"].shape == (7 + batch_index * 3, 9, 3)
        # Accelerate's recursive transfer must not move an entire trajectory.
        assert send_to_device(raw, "cpu")["_deferred_collation"] is payload
        ready = prepare_deferred_collation(raw, collator=prepare, device=torch.device("cpu"))
        assert "_deferred_collation" not in ready
        assert ready["state"].dtype == torch.float32
        assert ready["state"][0, 0].item() == np.float32(1.000123)
        assert ready["pixel_values"][:, 0].tolist() == list(range(batch_index * 3, batch_index * 3 + 3))


@pytest.mark.parametrize("with_history", [False, True])
@pytest.mark.filterwarnings("error:The given NumPy array is not writable")
def test_worker_packs_uniform_cameras_and_shared_history_once_per_view(with_history):
    rows = [RawCameras()[index] for index in range(3)]
    for index, row in enumerate(rows):
        base = np.asarray(Image.new("RGB", (9, 7), (index, index, index)))
        assert base.flags.c_contiguous and not base.flags.writeable
        prior = base + 20
        wrist = np.full((5, 11, 3), index + 10, dtype=np.uint8)
        row["rgb_views"] = {"base": base, "wrist": wrist} if index % 2 else {"wrist": wrist, "base": base}
        if with_history:
            row["visual_memory_frames"] = {"base": [prior, prior, base]}
            row["visual_memory_frame_gaps"] = np.array([-1, -1, 0], dtype=np.float32)
    memory = {"type": "video_vit", "history": {"num_frames": 3, "interval_seconds": 1, "views": ["base"]}}
    loader = DataLoader(
        rows, batch_size=3, num_workers=1, collate_fn=collator().for_worker(), pin_memory=DEVICE.type == "cuda"
    )
    payload = next(iter(loader))["_deferred_collation"]
    assert sorted(batch.shape[0] for batch in payload.image_batches) == ([3, 6] if with_history else [3, 3])
    for batch in payload.image_batches:
        assert batch.is_pinned() if DEVICE.type == "cuda" else batch.is_shared()
    for expected, actual in zip(rows, payload.features_on_device(DEVICE), strict=True):
        assert actual["sample_meta"] == expected["sample_meta"]
        assert list(actual["rgb_views"]) == list(expected["rgb_views"])
        for name, image in expected["rgb_views"].items():
            assert actual["rgb_views"][name].device.type == DEVICE.type
            np.testing.assert_array_equal(actual["rgb_views"][name].cpu(), image)
        if with_history:
            _, (frames,), gaps = validate_observation_history(actual, memory, current_views=list(actual["rgb_views"]))
            assert frames[0] is frames[1] and frames[-1] is actual["rgb_views"]["base"]
            np.testing.assert_array_equal(frames[0].cpu(), expected["visual_memory_frames"]["base"][0])
            np.testing.assert_array_equal(gaps, expected["visual_memory_frame_gaps"])


@pytest.mark.parametrize("workers", [0, 1])
def test_mixed_vqa_and_vla_transport_matches_rank_collation(tmp_path, workers):
    rng = np.random.default_rng(42)
    for name, shape in (("first", (6, 13, 3)), ("second", (9, 7, 3))):
        Image.fromarray(rng.integers(0, 256, shape, np.uint8)).save(tmp_path / f"{name}.png")
    manifest = tmp_path / "vqa.jsonl"
    manifest.write_text(json.dumps({"images": ["first.png", "second.png"], "question": "Where?", "answer": "Here."}))
    vqa = build_vqa_data(
        config={
            "datasets": [{"adapter": "vqa_jsonl", "path": str(manifest)}],
            "understander_image_resolution": [8, 11],
            "vqa": {
                "index_cache_dir": str(tmp_path / "cache"),
                "max_images": 2,
            },
        },
        data_args=SimpleNamespace(understander_memory_size=3, memory_size=2),
        training_args=SimpleNamespace(seed=5),
        is_main_process=False,
    ).train_dataset[0]
    assert "action_input" not in vqa
    video = DeferredImageTensor.from_value(rng.integers(0, 256, (3, 10, 7, 3), np.uint8))
    video = video.linear_resize_hwc((8, 11)).permute(0, 3, 1, 2).unsqueeze(0).float()
    current = video[:, -1:]
    vla = BatchFeature({
        **vqa,
        "instruction": "move",
        "lm_only": False,
        "sample_meta": {"source": "vla"},
        "understander_images": video,
        "generator_images": video[:, -2:],
        "understander_current_view_images": current,
        "goal": BatchFeature({"image": current}),
        "action_input": BatchFeature({
            "state": torch.ones(1, 1, 13),
            "action": torch.ones(1, 2, 7),
            "action_mask": torch.ones(1, 2, 7),
            "embodiment_id": torch.tensor([1]),
            "past_actions": torch.ones(1, 3, 4),
        }),
    })
    rows = [vqa, vla]
    prepare = VLACoTrainDataCollator(
        None, prompt_path=PROMPT, include_goal_text_labels=False, model_ready_batch=True, defer_to_model_device=True
    )
    expected = prepare.prepare_on_device(rows, device=DEVICE)
    for key in ("state", "action", "past_actions", "action_mask"):
        assert torch.count_nonzero(expected["action_input"][key][0]) == 0
        torch.testing.assert_close(
            expected["action_input"][key][1].float().cpu(), vla["action_input"][key][0],
        )
    loader = DataLoader(
        rows, batch_size=2, num_workers=workers, collate_fn=prepare.for_worker(),
        multiprocessing_context="spawn" if workers else None, pin_memory=DEVICE.type == "cuda",
    )
    raw = next(iter(loader))
    payload = raw["_deferred_collation"]
    if workers:
        batch, = payload.image_batches
        assert batch.shape == (1, 3, 10, 7, 3)
        assert batch.is_pinned() if DEVICE.type == "cuda" else batch.is_shared()
    else:
        assert not payload.image_batches and payload.features[0] is vqa
    decoded, planned = payload.features_on_device(DEVICE)
    assert isinstance(decoded["understander_images"], DecodedImageSequence)
    first, padded, second = decoded["understander_images"].frames
    assert first is padded and first is not second
    assert all(frame is first for frame in decoded["generator_images"].frames)
    if workers:
        assert first.device.type == "cpu" and first.is_shared() and second.is_shared()
    assert decoded["vqa_prompt_image_count"] == 2 and decoded["assistant_response"] == "Here."
    assert isinstance(planned, BatchFeature) and isinstance(planned["goal"], BatchFeature)
    assert planned["goal"]["image"] is planned["understander_current_view_images"]
    assert planned["generator_images"].inputs[0] is planned["understander_images"]
    actual = prepare_deferred_collation(raw, collator=prepare, device=DEVICE)
    assert actual.keys() == expected.keys() and actual["sample_meta"] == expected["sample_meta"]
    assert actual["instruction"] == expected["instruction"]
    for key in ("understander_images", "generator_images", "action_input", "world_state_m"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    reverse = prepare.prepare_on_device([vla, vqa], device=DEVICE)
    assert reverse["instruction"] == list(reversed(expected["instruction"]))
    for key in ("state", "action", "past_actions", "action_mask"):
        torch.testing.assert_close(reverse["action_input"][key], expected["action_input"][key].flip(0))

    from enactive.training.sft.model_wiring import resolve_vqa_action_input_shape

    model = SimpleNamespace(config=SimpleNamespace(max_state_dim=19), resolve_action_dim=lambda: 11)
    prepare.vqa_action_input_shape = resolve_vqa_action_input_shape(model, action_horizon=4)
    vqa_only = prepare.prepare_on_device([vqa, vqa], device=DEVICE)["action_input"]
    assert vqa_only["state"].shape == (2, 1, 19)
    assert vqa_only["action"].shape == (2, 4, 11)
    assert torch.count_nonzero(vqa_only["action_mask"]) == 0


@pytest.mark.parametrize("pack_goal", [False, True])
def test_transport_preserves_native_storage_preprocessed_values_and_unsupported_layouts(pack_goal):
    storage = torch.arange(2 * 3 * 5 * 7, dtype=torch.uint8).reshape(2, 3, 5, 7).share_memory_()
    pixels = storage[1]
    reversed_array = pixels.numpy().copy()[:, :, ::-1]
    readonly = pixels.numpy().copy()
    readonly.flags.writeable = False
    precision = pixels.float().add_(1.000123)
    row = {
        "understander_images": DecodedImageSequence((pixels, pixels.transpose(1, 2)), (5, 7), "bilinear"),
        "generator_images": DeferredImageTensor.from_value(reversed_array),
        "understander_current_view_images": DeferredImageTensor.from_value(precision.numpy()),
        "images": pixels,
        "pixel_values": precision,
        "visual_memory_pixel_values_videos": precision.to(torch.bfloat16),
        "action_input": {"state": precision},
    }
    if pack_goal:
        row["goal"] = {"image": DeferredImageTensor.from_value(readonly)}
    payload = next(iter(DataLoader([row], num_workers=1, collate_fn=collator().for_worker())))["_deferred_collation"]
    assert len(payload.image_batches) == int(pack_goal)
    restored, = payload.features_on_device(DEVICE)
    contiguous, transposed = restored["understander_images"].frames
    assert contiguous is restored["images"] and contiguous.device.type == "cpu" and contiguous.is_shared()
    assert contiguous.storage_offset() == transposed.storage_offset() == pixels.storage_offset()
    assert contiguous.untyped_storage().data_ptr() == transposed.untyped_storage().data_ptr()
    assert transposed.stride() == pixels.transpose(1, 2).stride()
    torch.testing.assert_close(transposed, pixels.transpose(1, 2))
    if pack_goal:
        assert restored["goal"]["image"].pixels.device.type == DEVICE.type
        torch.testing.assert_close(restored["goal"]["image"].pixels.cpu(), pixels)
    for key in ("generator_images", "understander_current_view_images"):
        assert isinstance(restored[key].pixels, np.ndarray)
        np.testing.assert_array_equal(restored[key].pixels, row[key].pixels)
    for key in ("images", "pixel_values", "visual_memory_pixel_values_videos", "action_input"):
        torch.testing.assert_close(restored[key], row[key], rtol=0, atol=0)


def test_rank_hook_rejects_worker_execution_and_foreign_envelope(monkeypatch):
    prepare = collator()
    raw = prepare([RawCameras()[0]])
    with pytest.raises(ValueError, match="does not belong"):
        prepare_deferred_collation(raw, collator=collator(), device=torch.device("cpu"))
    features = [RawCameras()[0]]
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    with pytest.raises(RuntimeError, match="model rank"):
        prepare.prepare_on_device(features, device=torch.device("cpu"))


@pytest.mark.parametrize("image_key", ["understander_images", "generator_images", "understander_current_view_images"])
def test_deferred_frame_cast_does_not_quantize_raw_images(image_key):
    prepare = collator()
    prepare._processing_device = torch.device("cpu")
    pixels = torch.tensor([1.000123, 129.23], dtype=torch.float32)
    batch = prepare._cast_batch_to_dtype({image_key: pixels, "action_input": {"state": pixels.clone()}})
    assert batch[image_key] is pixels
    assert batch[image_key].dtype == torch.float32
    # The pre-existing action/state compute contract is independent of images.
    assert batch["action_input"]["state"].dtype == torch.bfloat16


def test_trainer_resolves_worker_payload_before_recursive_input_transfer():
    from enactive.training.sft.vla_trainer import VLACoTrainer

    prepare = collator()
    trainer = object.__new__(VLACoTrainer)
    trainer.data_collator = prepare
    trainer.args = SimpleNamespace(device=torch.device("cpu"), past_index=-1)
    trainer.model = None
    trainer._cpu_input_names = frozenset()
    trainer.is_deepspeed_enabled = False
    raw = prepare.for_worker()([RawCameras()[1]])
    ready = trainer._prepare_inputs(raw)
    assert "_deferred_collation" not in ready
    assert ready["pixel_values"][0, 0].item() == 1
    assert ready["state"][0, 0].item() == np.float32(1.000123)


def test_deferred_labels_preserve_ga_denominator_gradient_and_evaluation(tmp_path):
    from copy import deepcopy
    from tools.ci.test_gradient_accumulation_contract import _LossModel, _trainer

    torch.manual_seed(18)
    model = _LossModel()
    reference = deepcopy(model)
    trainer = _trainer(model, tmp_path, ga=2)
    prepare = collator()
    prepare.training_feature_adapter = LabelAdapter()
    trainer.data_collator = prepare
    trainer.current_gradient_accumulation_steps = 2
    batches = [
        {"features": torch.tensor([[0.2, -0.7]]), "labels": torch.tensor([[1, -100]])},
        {"features": torch.tensor([[0.8, 0.3]]), "labels": torch.tensor([[2, 3]])},
    ]
    raw = [prepare.for_worker()([batch]) for batch in batches]
    fetched, count = trainer.get_batch_samples(iter(raw), 2, trainer.args.device)
    assert count.item() == 3
    assert [batch["lm_valid_token_count_cpu"] for batch in fetched] == [1, 2]
    assert all("_deferred_collation" not in batch for batch in fetched)
    for batch, prepared in zip(batches, fetched, strict=True):
        expected = reference(**batch)
        # Real trainer averages actions per microbatch and LM per valid token
        # over the complete GA window, including unequal target counts.
        (2 * expected["loss_action"] / 2 + 0.5 * expected["loss_lm_sum"] / 3).backward()
        trainer.training_step(model, prepared, num_items_in_batch=count)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad)
    loss, _, _ = trainer.prediction_step(model, prepare.for_worker()([batches[0]]), True)
    assert loss is not None and torch.isfinite(loss)


def test_sequence_materializes_only_requested_step_and_rechecks_identity():
    prepare = collator()
    feature = {
        "sequence_steps": [RawCameras()[index] for index in range(3)],
        "step_mask": torch.ones(3, dtype=torch.bool),
        "action_loss_mask": torch.ones(3, dtype=torch.bool),
        "sample_meta": {
            "source": "fixture",
            "dataset_path": "fixture",
            "episode_index": 0,
            "kind": "trajectory_sequence",
            "step_index": 0,
            "window_start": 0,
            "valid_length": 3,
            "sequence_length": 3,
        },
    }
    wrapped = TrajectorySequenceCollator(prepare, tbptt_segment_length=2)
    raw = wrapped([feature])
    ready = prepare_deferred_collation(raw["sequence_steps"][1], collator=wrapped, device=torch.device("cpu"))
    assert ready["pixel_values"][0, 0].item() == 1
    assert all(isinstance(step["_deferred_collation"], DeferredCollation) for step in raw["sequence_steps"])
    original = prepare.prepare_on_device
    prepare.prepare_on_device = lambda features, device: {**original(features, device=device), "sample_meta": []}
    with pytest.raises(RuntimeError, match="identity"):
        prepare_deferred_collation(raw["sequence_steps"][0], collator=wrapped, device=torch.device("cpu"))


def test_current_only_filter_survives_deferred_materialization():
    prepare = collator()
    wrapper = CurrentObservationCollator(prepare)
    raw = wrapper([{**RawCameras()[0], "understander_images": torch.zeros(1, 4, 3, 7, 9)}])
    assert raw["_deferred_collation"].features[0]["understander_images"].shape[1] == 1
    original = prepare.prepare_on_device
    prepare.prepare_on_device = lambda features, device: {
        **original(features, device=device),
        "visual_memory_pixel_values": torch.ones(1),
    }
    ready = prepare_deferred_collation(raw, collator=wrapper, device=torch.device("cpu"))
    assert not any(key.startswith("visual_memory_") for key in ready)
