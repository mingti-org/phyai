"""Device-side uint8 normalization with explicit FP32 division rounding."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import sentencepiece
import torch

from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.modeling.models.layerwise.action_flow.runtime import (
    LIBERO_JOINT_PHYSICAL_CONTRACT,
    Pi05TrainingFeatureAdapter,
    build_pi05_policy_inputs,
    build_pi05_training_feature_adapter,
    preprocess_openpi_image,
)
from enactive.modeling.ops.arithmetic_spec import (
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
)
from enactive.modeling.ops.config import normalize_operator_selection


@pytest.fixture
def pixel_inputs(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Task pick up bowl Action State " + " ".join(map(str, range(256))) + "\n")
    prefix = tmp_path / "tokenizer"
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=64,
        hard_vocab_limit=False,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        minloglevel=2,
    )
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    return SimpleNamespace(
        tokenizer_path=prefix.with_suffix(".model"),
        config=SimpleNamespace(
            state_input_mode="gen",
            visual_memory={"type": "native"},
            operators={"pixel_normalization": PIXEL_NORM_TENSOR_RESCALE_EAGER.to_dict()},
        ),
        stats={name: {"q01": [0.0] * size, "q99": [1.0] * size} for name, size in (("state", 8), ("action", 7))},
        feature={
            "instruction": "pick up bowl",
            "state": np.zeros(8, np.float32),
            "rgb_views": {"base": image, "left_wrist": image.copy()},
            "actions": np.zeros((3, 7), np.float32),
        },
    )


@pytest.fixture(params=["cpu", "cuda"])
def pixel_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA pixel arithmetic requires an allocated GPU")
    return torch.device(request.param)


@pytest.fixture
def native_observation():
    root = os.environ.get("RLINF_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set RLINF_REFERENCE_ROOT for the actual pinned reference oracle")
    path = Path(root) / "rlinf/models/embodiment/openpi_rlinf/modules/model.py"
    spec = importlib.util.spec_from_file_location("_pixel_normalization_native_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Observation


@pytest.mark.parametrize("autocast", [False, True])
def test_all_256_values_match_actual_native_fp32_division(pixel_device, native_observation, autocast):
    image = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    expected = (
        native_observation.from_dict(
            {
                "image": {"base_0_rgb": image.copy()},
                "image_mask": {"base_0_rgb": True},
                "state": np.zeros(32, np.float32),
            }
        )
        .images["base_0_rgb"]
        .permute(2, 0, 1)
    )
    with torch.autocast(device_type=pixel_device.type, dtype=torch.bfloat16, enabled=autocast):
        actual = preprocess_openpi_image(
            image,
            size=16,
            device=pixel_device,
            pixel_normalization=PIXEL_NORM_FP32_DIVIDE_EAGER,
        )
        legacy = preprocess_openpi_image(image, size=16, device=pixel_device)
        explicit_reference = preprocess_openpi_image(
            image,
            size=16,
            device=pixel_device,
            pixel_normalization=PIXEL_NORM_TENSOR_RESCALE_EAGER,
        )
        legacy_expected = torch.from_numpy(image).permute(2, 0, 1).to(pixel_device).float() / 255.0 * 2.0 - 1.0
    assert actual.device == pixel_device or (pixel_device.type == "cuda" and actual.device.type == "cuda")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(legacy, legacy_expected, atol=0, rtol=0)
    torch.testing.assert_close(explicit_reference, legacy, atol=0, rtol=0)
    if pixel_device.type == "cuda":
        # This is an effective intervention, not two labels for one expression.
        assert torch.count_nonzero(actual != legacy) > 0


def test_resize_and_normalization_match_native_integer_pipeline(pixel_device, native_observation):
    source = np.random.default_rng(117).integers(0, 256, (384, 384, 3), dtype=np.uint8)
    resized = np.asarray(Image.fromarray(source).resize((224, 224), Image.Resampling.BILINEAR))
    expected = (
        native_observation.from_dict(
            {
                "image": {"base_0_rgb": resized.copy()},
                "image_mask": {"base_0_rgb": True},
                "state": np.zeros(32, np.float32),
            }
        )
        .images["base_0_rgb"]
        .permute(2, 0, 1)
    )
    actual = preprocess_openpi_image(
        source,
        device=pixel_device,
        pixel_normalization=PIXEL_NORM_FP32_DIVIDE_EAGER,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
def test_opt_in_rejects_non_uint8_without_changing_reference(dtype):
    source = torch.ones(3, 16, 16, dtype=dtype)
    with pytest.raises(TypeError, match="requires uint8"):
        preprocess_openpi_image(
            source,
            size=16,
            pixel_normalization=PIXEL_NORM_FP32_DIVIDE_EAGER,
        )
    assert preprocess_openpi_image(source, size=16).dtype == np.float32


def test_training_and_serving_use_checkpoint_pixel_choice(pixel_inputs, pixel_device):
    fixture = pixel_inputs
    fixture.config.operators["pixel_normalization"] = PIXEL_NORM_FP32_DIVIDE_EAGER.to_dict()
    fixture.config.operator = lambda name: normalize_operator_selection(
        name, fixture.config.operators[name]
    )
    model = SimpleNamespace(
        config=fixture.config,
        understander=SimpleNamespace(
            config=SimpleNamespace(
                image_token_id=257152,
                text_config=SimpleNamespace(),
                vision_config=SimpleNamespace(image_size=8, patch_size=4),
            )
        ),
        _pi05_policy_tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(fixture.tokenizer_path)),
        _pi05_policy_normalizer=PolicyNormalizer({"state": fixture.stats["state"], "actions": fixture.stats["action"]}),
        _pi05_policy_max_token_len=200,
        _pi05_policy_image_token_id=257152,
        _pi05_policy_image_seq_len=4,
    )
    adapter = build_pi05_training_feature_adapter(
        model,
        sample_contract=LIBERO_JOINT_PHYSICAL_CONTRACT,
        policy_tokenizer_path=fixture.tokenizer_path,
        norm_stats=fixture.stats,
    )
    assert adapter.pixel_normalization == PIXEL_NORM_FP32_DIVIDE_EAGER
    training = adapter.prepare_on_device(fixture.feature, device=pixel_device)
    inference = build_pi05_policy_inputs(
        model,
        instruction=fixture.feature["instruction"],
        rgb_views=fixture.feature["rgb_views"],
        proprio_state=fixture.feature["state"],
        device=pixel_device,
    )
    assert training["pixel_values"].device.type == inference["pixel_values"].device.type == pixel_device.type
    torch.testing.assert_close(training["pixel_values"], inference["pixel_values"], atol=0, rtol=0)
    expected = preprocess_openpi_image(
        fixture.feature["rgb_views"]["base"],
        size=8,
        device=pixel_device,
        pixel_normalization=PIXEL_NORM_FP32_DIVIDE_EAGER,
    )
    torch.testing.assert_close(inference["pixel_values"][0], expected, atol=0, rtol=0)
    assert torch.all(inference["pixel_values"][2] == -1)


def test_opt_in_cannot_be_silently_discarded_by_processor_collation():
    with pytest.raises(ValueError, match="processor collation"):
        Pi05TrainingFeatureAdapter(
            tokenizer_path=None,
            norm_stats={"state": {}, "action": {}},
            image_token_id=3,
            image_seq_len=4,
            prompt_collator_enabled=True,
            pixel_normalization=PIXEL_NORM_FP32_DIVIDE_EAGER,
        )
