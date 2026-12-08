"""Action token inference and train/serve physical input agreement."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.modeling.components.fast_tokenizer.nvidia_binning_tokenizer import NvidiaBinningTokenizer
from enactive.modeling.components.fast_tokenizer.pi_fast_tokenizer import PIFastTokenizer
from enactive.modeling.models.common import policy_runtime
from enactive.modeling.models.understander.runtime import (
    PhysicalTrainingFeatureAdapter,
    build_understander_training_feature_adapter,
    generate_understander_actions,
)
from enactive.modeling.models.understander.model import UnderstanderModel
from enactive.modeling.components.vlm.paligemma import PaliGemmaBackend
from enactive.core.prompt.config import load_prompt_adapter


class TextTokenizer:
    pad_token_id = 0
    unk_token_id = 1

    def __init__(self, action_tokenizer):
        # Code IDs are deliberately non-contiguous and unrelated to codec indices.
        self.vocab = {name: 19 + index * 3 for index, name in enumerate(action_tokenizer.special_token_names)}

    def get_vocab(self):
        return dict(self.vocab)

    def convert_tokens_to_ids(self, name):
        return self.vocab.get(name, self.unk_token_id)


def _model(action_tokenizer, actions):
    tokenizer = TextTokenizer(action_tokenizer)
    end_id = tokenizer.convert_tokens_to_ids(action_tokenizer.delimiter_names["fut_end"])
    rows = [action_tokenizer.codes_to_token_ids(action_tokenizer.encode_future(row), tokenizer) + [end_id] for row in actions]
    model = SimpleNamespace(
        config=SimpleNamespace(
            action_horizon=action_tokenizer.H_fut,
            action_dim=action_tokenizer.action_dim,
            action_token_max_length=256,
        ),
        get_action_tokenizer=lambda: action_tokenizer,
        resolve_action_dim=lambda: action_tokenizer.action_dim,
        understander_processor=SimpleNamespace(tokenizer=tokenizer),
        understander_runtime=SimpleNamespace(native_visual_memory=lambda **_: nullcontext()),
        understander_backend=SimpleNamespace(generation_kwargs=lambda **kw: {
            key: value for key, value in kw.items() if key in {"input_ids", "attention_mask", "pixel_values"}
        }),
        rows=rows,
        observed={},
    )

    def generate(**kwargs):
        model.observed.update(kwargs)
        width = max(len(row) for row in model.rows)
        suffix = torch.tensor([row + [0] * (width - len(row)) for row in model.rows])
        return SimpleNamespace(sequences=torch.cat((kwargs["input_ids"], suffix), dim=1))

    model.understander = SimpleNamespace(generate=generate)
    model.get_action = lambda **kwargs: generate_understander_actions(model, **kwargs)
    return model


@pytest.mark.parametrize("codec", ["pi_fast", "nvidia"])
def test_action_generation_decodes_real_codec_and_repads_prompts(codec):
    tokenizer = (PIFastTokenizer(action_dim=2, H_fut=3, K_hist=3) if codec == "pi_fast"
                 else NvidiaBinningTokenizer(action_dim=2, H_fut=3, K_hist=3))
    actions = torch.tensor([[[0.0, 0.2], [0.3, -0.1], [-0.2, 0.5]],
                            [[0.2, 0.4], [0.0, 0.1], [0.5, -0.5]]])
    model = _model(tokenizer, actions)
    output = generate_understander_actions(model, {
        "input_ids": torch.tensor([[3, 4, 0], [5, 6, 7]]),
        "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        "pixel_values": torch.ones(2, 3, 2, 2),
        "action_dim": 1,
    })
    expected = torch.stack([tokenizer.decode_strict(tokenizer.encode_future(row), T=3) for row in actions])
    torch.testing.assert_close(output["action_pred_full"], expected)
    torch.testing.assert_close(output["action_pred"], expected[..., :1])
    start_id = model.understander_processor.tokenizer.convert_tokens_to_ids(tokenizer.delimiter_names["fut_start"])
    assert model.observed["input_ids"].tolist() == [[0, 3, 4, start_id], [5, 6, 7, start_id]]
    assert model.observed["attention_mask"].tolist() == [[0, 1, 1, 1], [1, 1, 1, 1]]
    assert model.observed["do_sample"] is False
    assert output["valid"] is True


@pytest.mark.parametrize("corruption, message", [
    ("no_end", "did not terminate"),
    ("text", "outside the action vocabulary"),
    ("short", "expected"),
    ("empty", "no action codes"),
])
def test_generation_rejects_malformed_action_chunks(corruption, message):
    tokenizer = NvidiaBinningTokenizer(action_dim=2, H_fut=3, K_hist=3)
    model = _model(tokenizer, torch.zeros(1, 3, 2))
    if corruption == "no_end":
        model.rows[0].pop()
    elif corruption == "text":
        model.rows[0][0] = 7
    elif corruption == "short":
        model.rows[0].pop(0)
    else:
        model.rows[0] = model.rows[0][-1:]
    with pytest.raises(ValueError, match=message):
        generate_understander_actions(model, input_ids=torch.tensor([[3, 4]]))


def test_generation_rejects_mismatched_tokenizer_and_unsupported_prefix():
    tokenizer = NvidiaBinningTokenizer(action_dim=2, H_fut=3, K_hist=3)
    model = _model(tokenizer, torch.zeros(1, 3, 2))
    with pytest.raises(ValueError, match="does not support action_prefix"):
        generate_understander_actions(model, input_ids=torch.tensor([[3]]), action_prefix=torch.zeros(1, 1, 2))
    model.config.action_horizon = 4
    with pytest.raises(ValueError, match="horizon/dimension"):
        generate_understander_actions(model, input_ids=torch.tensor([[3]]))


def test_generation_validates_checkpoint_delimiter_mapping_before_running_vlm():
    tokenizer = NvidiaBinningTokenizer(action_dim=2, H_fut=3, K_hist=3)
    model = _model(tokenizer, torch.zeros(1, 3, 2))
    text_tokenizer = model.understander_processor.tokenizer
    end = tokenizer.delimiter_names["fut_end"]
    text_tokenizer.vocab[end] = text_tokenizer.vocab[tokenizer.special_token_names[0]]
    with pytest.raises(ValueError, match="distinct"):
        generate_understander_actions(model, input_ids=torch.tensor([[3]]))
    assert not model.observed
    text_tokenizer.vocab.pop(end)
    with pytest.raises(ValueError, match="missing action delimiter"):
        generate_understander_actions(model, input_ids=torch.tensor([[3]]))


@pytest.mark.parametrize("method", ["quantile", "bounds"])
def test_physical_training_matches_checkpoint_inputs_and_absolute_decode(tmp_path, monkeypatch, method):
    policy_input = {
        "image_view_count": 2,
        "image_view_order": ["left_wrist", "base"],
        "image_resize_hw": [4, 4],
        "state_dim": 2,
        "model_state_dim": 4,
        "valid_action_dim": 2,
    }
    stats = {
        "state": {"q01": [0, -2], "q99": [4, 2], "normalization_type": method},
        "action": {"q01": [-2, -1], "q99": [2, 3], "normalization_type": method},
    }
    adapter = PhysicalTrainingFeatureAdapter(policy_input=policy_input, norm_stats=stats, action_horizon=3, action_dim=4)
    feature = {
        "instruction": "move the object", "state": np.array([2, 1], dtype=np.float32),
        "actions": np.array([[0, 1], [1, 2], [-1, 0]], dtype=np.float32),
        "rgb_views": {"base": np.full((6, 6, 3), 20, dtype=np.uint8),
                      "left_wrist": np.full((6, 6, 3), 50, dtype=np.uint8)},
        "sample_meta": {"action_is_pad": [False, False, True]},
    }
    train = adapter(feature)
    tokenizer = NvidiaBinningTokenizer(num_bins=11, action_dim=4, H_fut=3, K_hist=3)
    model = _model(tokenizer, train["action_input"]["action"])
    model.config.policy_input = policy_input
    model.config.prompt_path = "prompt.py"
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": model.config.prompt_path}), encoding="utf-8")
    (tmp_path / "prompt.py").write_text("# checkpoint-local prompt\n", encoding="utf-8")
    (tmp_path / "normalization.json").write_text(json.dumps(stats), encoding="utf-8")
    joint_metadata = {"joint_position": {"modalities": {"action": {"joint_position": {
        "shape": [2], "absolute": False, "representation": "chunk_anchor", "delta_mask": [True, False],
    }}}}}
    (tmp_path / "vla_metadata.json").write_text(json.dumps(joint_metadata), encoding="utf-8")
    rendered = {}

    def render_sample(**kwargs):
        rendered.update(kwargs)
        return SimpleNamespace(prompt_text="rendered", images=kwargs["prompt_images"])

    monkeypatch.setattr(policy_runtime, "load_prompt_adapter", lambda path: SimpleNamespace(
        render_sample=render_sample, processor_add_special_tokens=False,
    ))

    class Processor:
        def __init__(self, text_tokenizer):
            self.tokenizer = text_tokenizer

        def __call__(self, **kwargs):
            return {"input_ids": torch.tensor([[3, 4]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}

    model.understander_processor = Processor(model.understander_processor.tokenizer)
    metadata = UnderstanderModel.configure_policy_input_runtime(
        model, checkpoint=tmp_path,
        manifest={"normalization_file": "normalization.json", "metadata_file": "vla_metadata.json"},
        num_inference_steps=1,
    )
    inputs = policy_runtime.build_default_policy_inputs(
        model, instruction=feature["instruction"], rgb_views=feature["rgb_views"],
        proprio_state=feature["state"], device=torch.device("cpu"),
    )
    torch.testing.assert_close(inputs["action_input"]["state"], train["action_input"]["state"])
    np.testing.assert_allclose(rendered["state"], train["world_state_m"]["understander_state"].numpy())
    for index, image in enumerate(rendered["prompt_images"]):
        np.testing.assert_array_equal(np.asarray(image), train["understander_images"][0, index].permute(1, 2, 0).numpy())
    assert not train["action_input"]["action_mask"][0, -1].any()
    output = policy_runtime.infer_default_policy(model, inputs)
    physical = UnderstanderModel.decode_policy_actions(model, output, proprio_state=feature["state"])
    expected = adapter.normalizer.denormalize_actions(output["action_pred_full"][0].numpy())
    expected[:, 0] += feature["state"][0]
    np.testing.assert_allclose(physical, expected)
    assert physical.shape == (3, 2)
    assert metadata["model_action_dim"] == 4
    assert metadata["decoded_action_representation"] == "absolute_target"


def test_common_action_contract_keeps_generator_padding_width():
    model = SimpleNamespace(
        config=SimpleNamespace(action_horizon=3, dit_config={"generator_cfg": {"action_dim": 32}}),
        resolve_action_dim=lambda: 7,
    )
    assert policy_runtime._model_action_contract(model) == (3, 32)


def test_training_feature_factory_preserves_canonical_vla_samples():
    assert build_understander_training_feature_adapter(SimpleNamespace(), sample_contract="vla", norm_stats=None) is None
    with pytest.raises(ValueError, match="sample contract"):
        build_understander_training_feature_adapter(SimpleNamespace(), sample_contract="unsupported", norm_stats=None)


def test_training_factory_commits_metadata_contract_before_worker_adaptation():
    model = SimpleNamespace(
        config=SimpleNamespace(policy_input=None, action_horizon=3),
        resolve_action_dim=lambda: 4,
        understander=SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(image_size=8))),
        understander_processor=SimpleNamespace(),
    )
    metadata = {"synthetic": {"modalities": {
        "video": {"camera_b": {}, "camera_a": {}},
        "state": {"proprio": {"shape": [2]}},
        "action": {"control": {"shape": [2]}},
    }}}
    stats = {name: {"q01": [-1, -1, 0, 0], "q99": [1, 1, 0, 0]} for name in ("state", "action")}
    adapter = build_understander_training_feature_adapter(
        model, sample_contract="joint_position_physical_v1", norm_stats=stats, checkpoint_metadata=metadata,
    )
    assert isinstance(adapter, PhysicalTrainingFeatureAdapter)
    assert model.config.policy_input["image_view_order"] == ["camera_b", "camera_a"]
    assert model.config.policy_input["state_dim"] == 2
    assert model.config.policy_input["valid_action_dim"] == 2
    assert model.config.policy_input["image_resize_hw"] == [8, 8]
    assert adapter.normalizer.action_dim == 2
    model.config.policy_input["image_view_order"] = ["camera_a", "camera_b"]
    with pytest.raises(ValueError, match="does not match physical training metadata"):
        build_understander_training_feature_adapter(
            model, sample_contract="joint_position_physical_v1", norm_stats=stats, checkpoint_metadata=metadata,
        )


def test_default_policy_inputs_use_registered_raw_prompt_processor_contract():
    captured = {}

    def builder(**kwargs):
        captured.update(kwargs)
        return {"input_ids": torch.tensor([[11, 12]]), "attention_mask": torch.ones(1, 2)}

    model = SimpleNamespace(
        config=SimpleNamespace(understander_state_prompt_dims=2),
        _default_policy_input_contract=policy_runtime.normalize_policy_input_contract({
            "state_dim": 2, "valid_action_dim": 2, "image_view_count": 1,
        }),
        _default_policy_prompt_adapter=SimpleNamespace(
            prompt_serialization="raw_text", processor_add_special_tokens=False,
            render_sample=lambda **kw: SimpleNamespace(prompt_text="task/state", images=kw["prompt_images"]),
        ),
        # This object is deliberately not callable: the registered contract owns tokenization.
        understander_processor=SimpleNamespace(enactive_build_prompt_inputs=builder),
    )
    inputs = policy_runtime.build_default_policy_inputs(
        model, instruction="move", rgb_views={"base": np.zeros((4, 4, 3), dtype=np.uint8)},
        proprio_state=np.zeros(2), device=torch.device("cpu"),
    )
    assert captured["texts"] == ["task/state"]
    assert len(captured["batch_images"][0]) == 1
    assert inputs["input_ids"].tolist() == [[11, 12]]


def test_paligemma_training_and_online_share_native_prefix_and_image_normalization():
    from transformers import SiglipImageProcessor

    class CharacterTokenizer:
        pad_token_id = 0

        def encode(self, text, *, add_special_tokens):
            return ([2] if add_special_tokens else []) + [ord(char) + 3 for char in text]

    processor = SimpleNamespace(
        tokenizer=CharacterTokenizer(), image_token_id=999, image_seq_length=4,
        image_processor=SiglipImageProcessor(size={"height": 4, "width": 4}),
    )
    PaliGemmaBackend().prepare_processor_for_prompt(processor)
    adapter = load_prompt_adapter("scripts/configs/prompts/openpi_pi05_state_instruction.py")
    state = np.array([0.2, -0.4], dtype=np.float32)
    views = {"base": np.full((6, 6, 3), 40, dtype=np.uint8),
             "left_wrist": np.full((6, 6, 3), 200, dtype=np.uint8)}
    contract = policy_runtime.normalize_policy_input_contract({
        "state_dim": 2, "valid_action_dim": 2, "image_view_count": 2,
        "image_view_order": list(views), "image_resize_hw": [4, 4],
    })
    model = SimpleNamespace(
        config=SimpleNamespace(understander_state_prompt_dims=2),
        _default_policy_input_contract=contract, _default_policy_prompt_adapter=adapter,
        understander_processor=processor,
    )
    online = policy_runtime.build_default_policy_inputs(
        model, instruction="pick block", rgb_views=views, proprio_state=state, device=torch.device("cpu"),
    )
    images = policy_runtime.prepare_policy_images(views, contract)
    rendered = adapter.render_sample(
        processor=processor, instruction="pick block", prompt_images=images, state=state,
    )
    training, _, _, _ = adapter.tokenize_training_batch(
        processor=processor, batch_images=[rendered.images], text_fulls=[rendered.prompt_text],
        text_prompts=[rendered.prompt_text], any_has_labels=False, enable_prompt_only_branch_training=False,
    )
    torch.testing.assert_close(online["input_ids"][0], training["input_ids"][0])
    torch.testing.assert_close(online["attention_mask"][0], training["attention_mask"][0])
    torch.testing.assert_close(online["pixel_values"], training["pixel_values"])
    assert online["input_ids"][0, :8].tolist() == [999] * 8
    assert online["input_ids"][0, 8].item() == 2
    assert online["pixel_values"].shape == (2, 3, 4, 4)


@pytest.mark.parametrize("offsets, expected_prefix", [({}, [1, 2, 3]),
                                                      ({"position_id_offset": -1, "cached_position_id_offset": 0}, [0, 1, 2])])
def test_paligemma_checkpoint_position_offsets_preserve_cached_decode(offsets, expected_prefix):
    from transformers import PaliGemmaConfig

    config = PaliGemmaConfig(
        text_config={"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
                     "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 8, "patch_size": 4},
        image_token_index=31, projection_dim=16, hidden_size=16, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model, _ = PaliGemmaBackend().load_model_from_config({
        "vl_config": config.to_dict(), "dtype": "float32", "attn_implementation": "eager", **offsets,
    })
    model.eval()
    positions = []

    def capture(_module, _args, kwargs):
        positions.append(kwargs["position_ids"].detach().clone())

    model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
    ids = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        output = model(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            token_type_ids=torch.tensor([[0, 1, 1]]), labels=torch.tensor([[-100, 6, 7]]), use_cache=False,
        )
    assert torch.isfinite(output.logits).all()
    assert positions.pop().tolist() == [expected_prefix]
    model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=3,
                   min_new_tokens=3, do_sample=False, use_cache=True)
    assert [value.tolist() for value in positions] == [[expected_prefix], [[4]], [[5]]]
    positions.clear()
    model.generate(input_ids=torch.tensor([[0, 5, 6], [5, 6, 7]]),
                   attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
                   max_new_tokens=2, min_new_tokens=2, do_sample=False, use_cache=True)
    assert positions[0][0, 1:].tolist() == expected_prefix[:2]
    assert positions[0][1].tolist() == expected_prefix
    assert positions[1].tolist() == [[3], [4]]


@pytest.mark.parametrize("name, value", [("position_id_offset", True), ("cached_position_id_offset", 0.5)])
def test_paligemma_position_offset_validation_precedes_model_loading(name, value):
    with pytest.raises(ValueError, match=name):
        PaliGemmaBackend().load_model_from_config({name: value})


@pytest.mark.parametrize("separate", [True, False])
def test_paligemma_checkpoint_controls_final_newline_segmentation(separate):
    calls = []

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, *, add_special_tokens):
            calls.append((text, add_special_tokens))
            return [2, 10] if add_special_tokens else [11]

    processor = SimpleNamespace(
        tokenizer=Tokenizer(), image_token_id=99, image_seq_length=2,
        image_processor=lambda **kw: {"pixel_values": torch.ones(1, 3, 4, 4)},
    )
    config = SimpleNamespace(vlm_config={"separate_final_newline": separate}, max_token_len=12)
    PaliGemmaBackend().prepare_processor_for_prompt(processor, model_config=config)
    inputs = processor.enactive_build_prompt_inputs(texts=["Task: move;\n"], batch_images=[[object()]], padding=True)
    assert calls == ([("Task: move;", True), ("\n", False)] if separate else [("Task: move;\n", True)])
    assert inputs["input_ids"].tolist() == ([[99, 99, 2, 10, 11]] if separate else [[99, 99, 2, 10]])


def test_paligemma_bos_override_matches_sentencepiece_after_processor_reload(tmp_path):
    import sentencepiece
    from transformers import GemmaTokenizer, PaliGemmaProcessor, SiglipImageProcessor

    texts = ["Task: pick the red cube, State: 0 128 255;\n", "Task: turn left, State: 34 23 196;\n"]
    prefix = tmp_path / "small_sp"
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(texts * 8), model_prefix=str(prefix), vocab_size=320,
        model_type="bpe", hard_vocab_limit=False, pad_id=0, eos_id=1, bos_id=2, unk_id=3,
        pad_piece="<pad>", eos_piece="<eos>", bos_piece="<bos>", unk_piece="<unk>", minloglevel=2,
        normalization_rule_name="identity", add_dummy_prefix=False, remove_extra_whitespaces=False,
        byte_fallback=True, split_digits=True, allow_whitespace_only_pieces=True,
    )
    model_file = str(prefix.with_suffix(".model"))
    reference = sentencepiece.SentencePieceProcessor(model_file=model_file)
    tokenizer = GemmaTokenizer(model_file, add_bos_token=True, add_eos_token=False)
    processor = PaliGemmaProcessor(
        tokenizer=tokenizer,
        image_processor=SiglipImageProcessor(size={"height": 4, "width": 4}, image_seq_length=2),
    )
    processor.save_pretrained(tmp_path / "processor")
    restored = PaliGemmaProcessor.from_pretrained(tmp_path / "processor")
    assert restored.tokenizer.add_bos_token is False
    backend = PaliGemmaBackend()
    backend.prepare_processor_for_prompt(restored)
    assert restored.tokenizer.add_bos_token is False
    config = SimpleNamespace(max_token_len=250, vlm_config={"add_bos_token": True, "separate_final_newline": False})
    backend.prepare_processor_for_prompt(restored, model_config=config)
    for text in texts:
        actual = restored.enactive_build_prompt_inputs(
            texts=[text], batch_images=[[np.zeros((4, 4, 3), dtype=np.uint8)]], padding=True,
        )["input_ids"][0, 2:].tolist()
        assert actual == reference.encode(text, add_bos=True)
        assert actual[0] == reference.bos_id()
        assert reference.eos_id() not in actual


def test_paligemma_bos_override_rejects_non_boolean():
    with pytest.raises(ValueError, match="add_bos_token"):
        PaliGemmaBackend().prepare_processor_for_prompt(
            SimpleNamespace(tokenizer=SimpleNamespace()),
            model_config=SimpleNamespace(vlm_config={"add_bos_token": "true"}),
        )


@pytest.mark.parametrize("source_hw, target_hw", [((5, 9), (8, 8)), ((9, 5), (8, 8)), ((3, 7), (6, 10))])
def test_policy_padded_resize_matches_reference_pixels(source_hw, target_hw):
    from PIL import Image

    source = np.arange(source_hw[0] * source_hw[1] * 3, dtype=np.uint8).reshape(*source_hw, 3)
    contract = policy_runtime.normalize_policy_input_contract({
        "state_dim": 2, "valid_action_dim": 2, "image_resize_hw": list(target_hw), "image_resize_mode": "pad",
    })
    result = np.asarray(policy_runtime.prepare_policy_images({"base": source}, contract)[0])
    target_h, target_w = target_hw
    ratio = max(source_hw[1] / target_w, source_hw[0] / target_h)
    resized_h, resized_w = int(source_hw[0] / ratio), int(source_hw[1] / ratio)
    resized = np.asarray(Image.fromarray(source).resize((resized_w, resized_h), Image.Resampling.BILINEAR))
    expected = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    top, left = (target_h - resized_h) // 2, (target_w - resized_w) // 2
    expected[top:top + resized_h, left:left + resized_w] = resized
    np.testing.assert_array_equal(result, expected)
    assert np.count_nonzero(result[:top]) == 0


def test_policy_resize_defaults_to_stretch_and_rejects_unknown_modes():
    base = {"state_dim": 2, "valid_action_dim": 2, "image_resize_hw": [8, 8]}
    assert policy_runtime.normalize_policy_input_contract(base)["image_resize_mode"] == "stretch"
    with pytest.raises(ValueError, match="image_resize_mode"):
        policy_runtime.normalize_policy_input_contract({**base, "image_resize_mode": "unknown"})
