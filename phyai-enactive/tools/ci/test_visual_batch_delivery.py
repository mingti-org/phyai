"""Action-flow delivery keeps supervision and RNG while omitting consumed raw payloads."""

import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.core.common.training_rng import make_training_rng_key
from enactive.modeling.models.layerwise.action_flow.runtime import adapt_pi_training_batch
from enactive.training.sft.diagnostics import TrainingDiagnostics
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from enactive.training.sft.vla_trainer import VLACoTrainer
from tools.data.visualize_training_spike_samples import _load_sample_config


def test_raw_removal_preserves_processor_outputs_geometry_alias_supervision_and_rng():
    raw = torch.randn(2, 3, 4, 4)
    key = make_training_rng_key(training_seed=42, logical_epoch=0, component_name="test",
                                component_index=0, source_identity=[2, 3], sampling_cycle=0)
    batch = dict(understander_images=raw, understander_current_view_images=raw[:1],
                 geometry_memory_pixel_values=raw, pixel_values=raw.flatten(1),
                 labels=torch.tensor([[1, -100, 3]]), attention_mask=torch.ones(1, 3),
                 prompt_attention_mask=torch.tensor([[1, 0, 0]]),
                 state=torch.randn(1, 4), actions=torch.randn(1, 2, 4), action_mask=torch.ones(1, 2, 4),
                 sample_meta=[{"training_rng_key": key}])
    original_keys = tuple(batch)
    state = torch.get_rng_state().clone()
    actual = adapt_pi_training_batch(batch)
    without_raw = {k: v for k, v in batch.items() if k not in {"understander_images", "understander_current_view_images"}}
    expected = adapt_pi_training_batch(without_raw)
    assert tuple(batch) == original_keys
    assert actual.keys() == expected.keys()
    for k in ("labels", "attention_mask", "prompt_attention_mask", "pixel_values", "sample_meta"):
        assert actual[k] is batch[k]
    assert actual["geometry_memory_pixel_values"] is raw
    for k in ("flow_noise_seeds", "flow_time_seeds"):
        torch.testing.assert_close(actual[k], expected[k], rtol=0, atol=0)
    for flat, nested in (("state", "state"), ("actions", "action"), ("action_mask", "action_mask")):
        assert actual["action_input"][nested] is batch[flat]
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("frames", [4, 16])
@pytest.mark.parametrize("remove_raw", [True, False])
def test_image_delivery_preserves_diagnostics_and_spike_replay(tmp_path, frames, remove_raw):
    raw = torch.zeros(2, frames, 3, 5, 7, dtype=torch.float32)
    raw_ref = weakref.ref(raw)
    key = make_training_rng_key(training_seed=42, logical_epoch=0, component_name="test",
                                component_index=0, source_identity=[2, 3], sampling_cycle=0)
    sample_meta = {
        "training_rng_key": key,
        "action_is_pad": np.array([False, False, True], dtype=np.bool_),
        "episode_index": np.int64(1),
        "details": {
            "array": np.arange(260, dtype=np.int32)[::2],
            "tensor": torch.tensor([1, 2]),
        },
    }
    batch = {"understander_images": raw, "sample_meta": [sample_meta, {"training_rng_key": key}]}
    diagnostics = TrainingDiagnostics(SimpleNamespace(), SimpleNamespace(output_dir=str(tmp_path)))
    expected_metrics = diagnostics._batch_metrics(batch)
    expected_summary = diagnostics._batch_dump_summary(batch, {})
    collator = object.__new__(VLACoTrainDataCollator)
    collator.training_batch_adapter = adapt_pi_training_batch if remove_raw else None
    delivered = collator._adapt_training_batch(batch)

    assert diagnostics._batch_metrics(delivered) == expected_metrics
    summary = diagnostics._batch_dump_summary(delivered, {})
    assert summary["understander_images"] == expected_summary["understander_images"]
    assert summary["understander_images"]["shape"][1] == frames

    trainer = object.__new__(VLACoTrainer)
    trainer.args = SimpleNamespace(output_dir=str(tmp_path))
    trainer.state = SimpleNamespace(global_step=0)
    trainer._dump_forward_error_batch(delivered, {}, RuntimeError("test shape failure"))
    dump_dir = next(tmp_path.glob("training_diagnostics/forward_errors/*"))
    dump = json.loads((dump_dir / "batch_summary.json").read_text())
    assert dump["batch"]["understander_images"]["shape"] == [2, frames, 3, 5, 7]
    assert dump["batch"]["understander_images"]["dtype"] == "torch.float32"
    assert json.loads((dump_dir / "sample_meta.json").read_text()) == [
        {
            "training_rng_key": key,
            "action_is_pad": [False, False, True],
            "episode_index": 1,
            "details": {
                "array": {"shape": [130], "dtype": "int32", "values": list(range(0, 256, 2))},
                "tensor": {"shape": [2], "dtype": "torch.int64", "values": [1, 2]},
            },
        },
        {"training_rng_key": key},
    ]

    if remove_raw:
        assert "understander_images" not in delivered
        del batch, raw
        assert raw_ref() is None, "diagnostic metadata must not retain raw image storage"


@pytest.mark.parametrize("filter_inputs", [True, False])
def test_image_metadata_stays_out_of_model_inputs(filter_inputs):
    pixels = torch.ones(2, 3)
    batch = {"pixel_values": pixels, "understander_image_metadata": {
        "shape": [1, 4, 3, 5, 7], "dtype": "torch.float32",
    }}
    calls = []

    def adapt_model_inputs(payload, *, training, image_training_augmentation):
        assert training
        assert image_training_augmentation == "none"
        assert set(payload) == {"pixel_values"}
        calls.append(payload)
        return payload

    trainer = object.__new__(VLACoTrainer)
    trainer.filter_forward_inputs = filter_inputs
    trainer._forward_input_names = {"pixel_values"}
    trainer.model_forward_kwargs = {}
    trainer.trainer_runtime_config = SimpleNamespace(image_training_augmentation="none")
    trainer.forward_step_key = None
    trainer.model = SimpleNamespace(training=True, adapt_model_inputs=adapt_model_inputs)
    result = trainer._model_inputs(batch)
    assert len(calls) == 1 and result["pixel_values"] is pixels
    assert "understander_image_metadata" in batch



def test_spike_visualization_reads_history_from_model_not_image_slots(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"visual_memory": {"history": {
        "num_frames": 4, "views": ["front"],
        "sampling": {"mode": "latest", "include_start": False},
    }}}))
    config = _load_sample_config(None, path)
    assert config.history["num_frames"] == 4
    assert config.history["sampling"]["mode"] == "latest"
    path.write_text(json.dumps({"understander_memory_size": 10}))
    with pytest.raises(ValueError, match="explicit Model"):
        _load_sample_config(None, path)
