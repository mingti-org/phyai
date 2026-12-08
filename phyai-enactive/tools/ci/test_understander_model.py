"""Real VLM training and portable FAST policy contracts on small CPU models."""

from __future__ import annotations

import json

import pytest
import torch
from enactive.training.sft.args import ComponentExportArguments
from types import SimpleNamespace
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PaliGemmaConfig, PaliGemmaForConditionalGeneration, PaliGemmaProcessor,
    GemmaTokenizerFast, Gemma2Config, Qwen3VLConfig, SiglipImageProcessor, TrainingArguments,
)

from enactive.modeling.components.fast_tokenizer import create_action_tokenizer
from enactive.modeling.models.common.registry import build_enactive_model, load_enactive_model
from enactive.modeling.models.understander.config import UnderstanderConfig
from enactive.modeling.models.understander.init_export import export_understander_init
from enactive.modeling.models.understander.model import UnderstanderModel
from enactive.training.sft.runtime_config import LossRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


def _processor():
    vocabulary = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "<image>": 4}
    vocabulary.update({f"word{i}": i + 5 for i in range(24)})
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = GemmaTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>",
        eos_token="<eos>", unk_token="<unk>", additional_special_tokens=["<image>"],
    )
    image_processor = SiglipImageProcessor(
        size={"height": 8, "width": 8}, image_seq_length=4,
    )
    return PaliGemmaProcessor(image_processor=image_processor, tokenizer=tokenizer)


def _vlm_config(vocab_size):
    return PaliGemmaConfig(
        text_config={
            "vocab_size": vocab_size, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "max_position_embeddings": 256,
            "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "image_size": 8, "patch_size": 4,
        },
        image_token_index=4, projection_dim=16, hidden_size=16,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(13)
    processor = _processor()
    codec = create_action_tokenizer("pi_fast", action_dim=3, H_fut=4, K_hist=4)
    codec.add_tokens_to_tokenizer(processor.tokenizer)
    path = tmp_path / "processor"
    processor.save_pretrained(path)
    config = UnderstanderConfig(
        action_dim=3, action_horizon=4, action_token_max_length=64,
        understander_backend="paligemma", dtype="float32",
        vlm_config={
            "backend": "paligemma", "vl_config": _vlm_config(len(processor.tokenizer)).to_dict(),
            "processor_path": str(path), "dtype": "float32", "attn_implementation": "eager",
        },
    )
    model = build_enactive_model(config)
    model.set_action_tokenizer(codec)
    return model


def _batch(batch_size=1):
    return {
        "input_ids": torch.tensor([[4, 4, 4, 4, 8, 9, 10]]).repeat(batch_size, 1),
        "attention_mask": torch.ones(batch_size, 7, dtype=torch.long),
        "pixel_values": torch.linspace(-1, 1, batch_size * 3 * 8 * 8).reshape(batch_size, 3, 8, 8),
        "action_input": {
            "action": torch.linspace(-0.4, 0.4, 12).reshape(1, 4, 3).repeat(batch_size, 1, 1),
            "action_mask": torch.ones(batch_size, 4, 3, dtype=torch.bool),
        },
    }


def test_state_route_setter_rejects_generator_input_without_changing_policy(model):
    with pytest.raises(ValueError, match="state_input:gen"):
        model.set_state_input_mode("gen")
    assert model.config.state_input_mode == "und"
    assert not hasattr(model, "generator")
    assert model.set_state_input_mode("und") == "und"


def test_action_objective_trains_the_vlm_without_a_generator(model):
    assert isinstance(model, UnderstanderModel)
    assert not hasattr(model, "generator")
    assert {name.split(".")[0] for name in model.state_dict()} == {"understander"}
    before = model.understander.get_input_embeddings().weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    outputs = model(**_batch(), compute_lm_loss=False)
    assert "loss_lm" not in outputs
    assert outputs["action_valid_token_count"] > 0
    assert torch.isfinite(outputs["loss_action"]) and outputs["loss_action"] > 0
    outputs["loss"].backward()
    gradients = [p.grad for p in model.understander.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    optimizer.step()
    assert not torch.equal(before, model.understander.get_input_embeddings().weight)


def test_masked_targets_and_empty_action_samples_do_not_create_training_signal(model):
    batch = _batch()
    batch["action_input"]["action_mask"][..., 2] = False
    baseline = model(**batch)["loss"]
    batch["action_input"]["action"][..., 2] = float("nan")
    torch.testing.assert_close(model(**batch)["loss"], baseline, rtol=0, atol=0)
    batch["action_input"]["action_mask"].zero_()
    model.zero_grad()
    output = model(**batch)
    assert output["action_valid_token_count"] == 0
    assert output["loss"].item() == 0
    output["loss"].backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_mixed_language_samples_keep_action_and_text_objectives_separate(model):
    batch = _batch(2)
    batch["action_input"]["action_mask"][1] = False
    batch["labels"] = torch.full_like(batch["input_ids"], -100)
    batch["labels"][1, -2:] = batch["input_ids"][1, -2:]
    outputs = model(**batch, compute_lm_loss=True, return_lm_statistics=True)
    assert model.count_lm_valid_tokens(batch) == outputs["lm_valid_token_count"] == 2
    assert outputs["lm_valid_tokens_per_sample"].tolist() == [0, 2]
    torch.testing.assert_close(outputs["loss"], outputs["loss_action"] + outputs["loss_lm"])
    batch["labels"][0, -1] = batch["input_ids"][0, -1]
    with pytest.raises(ValueError, match="LM-only"):
        model(**batch, compute_lm_loss=True)


def test_action_token_targets_are_causal_even_during_evaluation(model):
    model.eval()
    batch = _batch()
    ids, mask, language, actions, token_types = model._training_sequences(
        batch["input_ids"], batch["attention_mask"], None, batch["action_input"], run_action=True,
    )
    first = int(torch.where(actions[0] != -100)[0][0])
    assert first == batch["input_ids"].shape[1] + 1
    inputs = dict(input_ids=ids, attention_mask=mask, pixel_values=batch["pixel_values"],
                  token_type_ids=token_types, labels=actions, use_cache=False)
    original = model.understander(**inputs).logits
    changed_ids = ids.clone()
    changed_ids[0, first + 1] = ids[0, first]
    changed = model.understander(**{**inputs, "input_ids": changed_ids}).logits
    torch.testing.assert_close(original[:, :first + 1], changed[:, :first + 1], rtol=0, atol=0)
    assert torch.all(language == -100)


@pytest.mark.parametrize("prefix_is_condition", [True, False])
def test_checkpoint_token_layout_controls_training_and_cached_decoding(model, monkeypatch, prefix_is_condition):
    from transformers import LogitsProcessor

    model.eval()
    codec = model.get_action_tokenizer()
    tokenizer = model.understander_processor.tokenizer
    layout = {
        "code_token_ids": list(reversed(codec.token_ids(tokenizer))),
        "prefix_token_ids": [13, 14], "suffix_token_ids": [15, 2],
        "prefix_is_condition": prefix_is_condition,
    }
    model.config.action_token_layout = layout
    batch = _batch()
    codes = codec.encode_future(batch["action_input"]["action"][0])
    framed = layout["prefix_token_ids"] + [layout["code_token_ids"][code] for code in codes] + layout["suffix_token_ids"]
    ids, _, _, targets, token_types = model._training_sequences(
        batch["input_ids"], batch["attention_mask"], None, batch["action_input"], run_action=True,
    )
    prompt_width = batch["input_ids"].shape[1]
    assert ids[0, prompt_width:].tolist() == framed
    expected_targets = [-100, -100] + framed[2:] if prefix_is_condition else framed
    assert targets[0, prompt_width:].tolist() == expected_targets
    assert token_types[0, prompt_width:prompt_width + 2].tolist() == ([0, 0] if prefix_is_condition else [1, 1])
    vocabulary_size = len(tokenizer)
    assert model.prepare_action_tokenizer_vocabulary(codec, tokenizer) == 0
    assert len(tokenizer) == vocabulary_size
    native_generate = model.understander.generate
    expected_suffix = framed[2:] if prefix_is_condition else framed

    class ChosenTokens(LogitsProcessor):
        def __init__(self, length):
            self.length = length

        def __call__(self, input_ids, scores):
            selected = expected_suffix[input_ids.shape[1] - self.length]
            result = torch.full_like(scores, -float("inf"))
            result[:, selected] = scores[:, selected]
            return result

    def generate(**kwargs):
        expected_prompt = batch["input_ids"][0].tolist() + ([13, 14] if prefix_is_condition else [])
        assert kwargs["input_ids"][0].tolist() == expected_prompt
        return native_generate(**kwargs, logits_processor=[ChosenTokens(len(expected_prompt))])

    monkeypatch.setattr(model.understander, "generate", generate)
    prediction = model.get_action(**{key: value for key, value in batch.items() if key != "action_input"})
    torch.testing.assert_close(prediction["action_pred_full"][0], codec.decode_strict(codes, T=4), rtol=0, atol=0)
    assert UnderstanderConfig.from_dict(model.config.to_dict()).action_token_layout == layout


def test_checkpoint_roundtrip_preserves_vlm_and_fast_assets(model, tmp_path):
    destination = tmp_path / "checkpoint"
    model.eval().save_pretrained(destination)
    config = json.loads((destination / "config.json").read_text())
    assert config["model_type"] == "understander"
    assert config["dit_config"] == {}
    assert "generator_core" not in config
    restored = load_enactive_model(str(destination), torch_dtype=torch.float32).eval()
    assert restored.get_action_tokenizer()._get_config_dict() == model.get_action_tokenizer()._get_config_dict()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    torch.testing.assert_close(restored(**_batch())["loss"], model(**_batch())["loss"], rtol=0, atol=0)


def test_native_cached_generation_reaches_strict_action_decoder(model, monkeypatch):
    """Constrain only token choices; exercise real VLM prefill and cached decoding."""
    from transformers import LogitsProcessor

    model.eval()
    batch = _batch(2)
    batch["attention_mask"][1, -1] = 0
    codec = model.get_action_tokenizer()
    tokenizer = model.understander_processor.tokenizer
    codes = codec.encode_future(batch["action_input"]["action"][0])
    targets = codec.codes_to_token_ids(codes, tokenizer)
    targets += [tokenizer.convert_tokens_to_ids(codec.delimiter_names["fut_end"])]
    native_generate = model.understander.generate

    class ChosenTokens(LogitsProcessor):
        def __init__(self, prefix_length):
            self.prefix_length = prefix_length

        def __call__(self, input_ids, scores):
            index = input_ids.shape[1] - self.prefix_length
            constrained = torch.full_like(scores, -float("inf"))
            constrained[:, targets[index]] = scores[:, targets[index]]
            return constrained

    def generate(**kwargs):
        return native_generate(
            **kwargs, logits_processor=[ChosenTokens(kwargs["input_ids"].shape[1])],
        )

    monkeypatch.setattr(model.understander, "generate", generate)
    result = model.get_action(**{key: value for key, value in batch.items() if key != "action_input"})
    expected = codec.decode_strict(codes, T=4).unsqueeze(0).repeat(2, 1, 1)
    torch.testing.assert_close(result["action_pred_full"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("parameter_override", [False, True])
def test_native_vlm_init_export_is_self_contained(tmp_path, parameter_override):
    from enactive.modeling.models.understander.init_export import prepare_init_export_contract
    from enactive.training.sft.args import ModelArguments

    source = tmp_path / "source"
    processor = _processor()
    processor.save_pretrained(source)
    source_model = PaliGemmaForConditionalGeneration(_vlm_config(len(processor.tokenizer)))
    source_model.save_pretrained(source)
    prompt = tmp_path / "prompt.py"
    prompt.write_text("NUM_UNDERSTANDER_IMAGES = 1\n")
    destination = tmp_path / "export"
    export_kwargs, _ = prepare_init_export_contract(
        SimpleNamespace(**vars(ModelArguments(understander_backend="paligemma", state_input_mode="und", action_token_max_length=64)), **vars(ComponentExportArguments(vlm_path=str(source)))),
        SimpleNamespace(prompt_path=str(prompt)), action_dim=3, action_horizon=4,
        torch_dtype=torch.bfloat16 if parameter_override else torch.float32,
        runtime_args=SimpleNamespace(parameter_precision_overrides={"understander": "fp32"} if parameter_override else {}),
    )
    export_understander_init(**export_kwargs, output_dir=str(destination), verify=True)
    assert json.loads((destination / "checkpoint_manifest.json").read_text())["model_family"] == "understander"
    assert (destination / "action_tokenizer_config.json").is_file()
    assert (destination / "prompt.py").read_bytes() == prompt.read_bytes()
    prompt.unlink()
    model = load_enactive_model(str(destination), torch_dtype=torch.float32)
    for name, tensor in source_model.state_dict().items():
        restored = model.understander.state_dict()[name]
        # Action tokens extend the two tied vocabulary tables.
        if restored.shape != tensor.shape:
            restored = restored[:tensor.shape[0]]
        torch.testing.assert_close(restored, tensor, rtol=0, atol=0)
    model.save_pretrained(tmp_path / "resaved")
    assert (tmp_path / "resaved/prompt.py").is_file()
    replacement = tmp_path / "changed_recipe/prompt.py"
    replacement.parent.mkdir()
    replacement.write_text("NUM_UNDERSTANDER_IMAGES = 2\n")
    model.config.prompt_path = str(replacement)
    model.save_pretrained(tmp_path / "updated")
    assert (tmp_path / "updated/prompt.py").read_bytes() == replacement.read_bytes()
    (destination / "prompt.py").unlink()
    with pytest.raises(ValueError, match="checkpoint-local prompt"):
        load_enactive_model(str(destination), torch_dtype=torch.float32)


def test_shared_trainer_evaluates_and_weights_action_cross_entropy(model, tmp_path):
    args = TrainingArguments(output_dir=str(tmp_path), report_to="none", use_cpu=True)
    trainer = VLACoTrainer(
        model=model, args=args,
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=2.0, language_loss_weight=0.0, reweight_action_loss=True,
        ),
        model_forward_kwargs={"compute_lm_loss": False},
    )
    batch = _batch()
    expected = model(**batch)["loss_action"].detach() * 2
    actual = trainer.compute_loss(model, batch)
    torch.testing.assert_close(actual, expected)
    loss, _, _ = trainer.prediction_step(model, batch, prediction_loss_only=True)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("backend", ["paligemma2", "qwen3_vl", "qwen3_5", "gemma3"])
def test_action_cross_entropy_reuses_other_native_vlm_backends(backend, monkeypatch):
    from transformers import Gemma3Config, LogitsProcessor
    from enactive.modeling.components.vlm.qwen3_5 import Qwen35Config

    processor = _processor()
    codec = create_action_tokenizer("pi_fast", action_dim=3, H_fut=4, K_hist=4)
    codec.add_tokens_to_tokenizer(processor.tokenizer)
    if backend == "paligemma2":
        vlm = _vlm_config(len(processor.tokenizer))
        vlm.text_config = Gemma2Config(
            vocab_size=len(processor.tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, max_position_embeddings=256, sliding_window=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        batch = _batch()
    elif backend == "gemma3":
        source = _vlm_config(len(processor.tokenizer))
        text = source.text_config.to_dict()
        text["hidden_activation"] = "gelu_pytorch_tanh"
        text["layer_types"] = ["full_attention"]
        vlm = Gemma3Config(text_config=text, vision_config=source.vision_config.to_dict(),
                          mm_tokens_per_image=4, image_token_index=4,
                          boi_token_index=5, eoi_token_index=6)
        batch = _batch()
    else:
        vlm = Qwen3VLConfig(
            text_config=dict(
                vocab_size=len(processor.tokenizer), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                head_dim=8, rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
            ),
            vision_config=dict(
                depth=1, hidden_size=16, out_hidden_size=16, intermediate_size=32,
                num_heads=2, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
                num_position_embeddings=16, deepstack_visual_indexes=[],
            ),
            image_token_id=4, vision_start_token_id=5, vision_end_token_id=6,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        batch = _batch()
        batch["input_ids"] = torch.tensor([[5, 4, 6, 8, 9, 10, 11]])
        batch["pixel_values"] = torch.randn(4, 24)
        batch["image_grid_thw"] = torch.tensor([[1, 2, 2]])
        if backend == "qwen3_5":
            text = vlm.text_config.to_dict()
            text.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
                        linear_num_key_heads=2, linear_num_value_heads=2,
                        rope_parameters={"rope_type": "default", "partial_rotary_factor": 1.0,
                                         "mrope_section": [1, 1, 2]})
            vlm = Qwen35Config(text_config=text, vision_config=vlm.vision_config.to_dict(),
                              image_token_id=4, video_token_id=7, vision_start_token_id=5,
                              vision_end_token_id=6, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = UnderstanderModel(UnderstanderConfig(
        action_dim=3, action_horizon=4, action_token_max_length=64,
        understander_backend=backend, dtype="float32",
        vlm_config={"backend": backend, "vl_config": vlm.to_dict(), "dtype": "float32", "attn_implementation": "eager"},
    ))
    # A token vocabulary is all the model forward consumes from the processor;
    # native backend image tensors above still exercise the real vision encoder.
    model.understander_processor = SimpleNamespace(tokenizer=processor.tokenizer)
    model.set_action_tokenizer(codec)
    outputs = model(**batch)
    outputs["loss"].backward()
    assert torch.isfinite(outputs["loss"]) and outputs["loss"] > 0
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.understander.parameters())
    codes = codec.encode_future(batch["action_input"]["action"][0])
    code_ids = codec.codes_to_token_ids(codes, processor.tokenizer)
    end_id = processor.tokenizer.convert_tokens_to_ids(codec.delimiter_names["fut_end"])
    expected_ids = code_ids + [end_id]
    native_generate = model.understander.generate

    class ActionTokens(LogitsProcessor):
        def __init__(self, width):
            self.width = width

        def __call__(self, ids, scores):
            forced = torch.full_like(scores, -float("inf"))
            token = expected_ids[ids.shape[1] - self.width]
            forced[:, token] = scores[:, token]
            return forced

    def generate(**kwargs):
        return native_generate(**kwargs, logits_processor=[ActionTokens(kwargs["input_ids"].shape[1])])

    monkeypatch.setattr(model.understander, "generate", generate)
    model.eval()
    prediction = model.get_action(**{key: value for key, value in batch.items() if key != "action_input"})
    torch.testing.assert_close(prediction["action_pred_full"][0], codec.decode_strict(codes, T=4), rtol=0, atol=0)
