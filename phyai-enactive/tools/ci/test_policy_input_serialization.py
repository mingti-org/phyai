"""Physical observations must reach training and serving with identical tokens."""
from copy import deepcopy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import sentencepiece
import torch
from accelerate.utils import send_to_device
from transformers import GemmaTokenizer, PaliGemmaProcessor, SiglipImageProcessor

from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.common.training_rng import make_training_rng_key
from enactive.data.common.canonical import NAVIGATION_STATE_LAYOUT
from enactive.data.common.result import VLADataBuildResult
from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.runtime import (
    LIBERO_JOINT_PHYSICAL_CONTRACT,
    adapt_pi_training_batch,
    build_pi05_policy_inputs,
    build_pi05_training_feature_adapter,
)
from enactive.core.prompt.config import load_prompt_adapter
from enactive.training.sft.model_wiring import bind_training_state_prompt
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from tools.ci.pi05_e2e_initialization import build_random_model
from tools.ci.test_understander_model import _vlm_config


@pytest.fixture
def policy_inputs(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Task: pick up black bowl State: Action: \n" + " ".join(map(str, range(256))) + "\n")
    prefix = tmp_path / "tokenizer"
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(prefix), vocab_size=96, hard_vocab_limit=False,
        pad_id=0, eos_id=1, bos_id=2, unk_id=3, minloglevel=2,
    )
    tokenizer = GemmaTokenizer(str(prefix.with_suffix(".model")), add_bos_token=False, add_eos_token=False)
    processor = PaliGemmaProcessor(
        image_processor=SiglipImageProcessor(size={"height": 8, "width": 8}, image_seq_length=4),
        tokenizer=tokenizer,
    )
    config = ActionFlowConfig(
        max_token_len=200, vlm_config={}, state_input_mode="und", understander_state_prompt_dims=8,
        visual_memory={"type": "native"},
    )
    build_understander_backend("paligemma").prepare_processor_for_prompt(processor, model_config=config)
    stats = {name: {"q01": [0.0] * size, "q99": [1.0] * size} for name, size in (("state", 8), ("action", 7))}
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    feature = {
        "instruction": " pick_up\nblack bowl ", "state": np.linspace(0.1, 0.8, 8, dtype=np.float32),
        "rgb_views": {"base": image, "left_wrist": image[::-1].copy()},
        "actions": np.full((3, 7), 0.25, dtype=np.float32),
        "sample_meta": {
            "action_is_pad": [False, False, True],
            "training_rng_key": make_training_rng_key(
                training_seed=7, logical_epoch=0, component_name="physical", component_index=0,
                source_identity={"episode": 1, "frame": 0}, sampling_cycle=0,
            ),
        },
    }
    return SimpleNamespace(tokenizer_path=prefix.with_suffix(".model"), processor=processor,
                           config=config, stats=stats, feature=feature)


@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("right_wrist", [False, True])
@pytest.mark.parametrize("state_width", [8, 13])
def test_real_processor_preserves_selected_prompt_and_physical_input(policy_inputs, with_state, right_wrist, state_width):
    fixture = policy_inputs
    config, feature = fixture.config, deepcopy(fixture.feature)
    feature["state"] = np.linspace(0.1, 0.8, state_width, dtype=np.float32)
    fixture.stats["state"] = {"q01": [0.0] * state_width, "q99": [1.0] * state_width}
    config.understander_state_prompt_dims = state_width
    config = ActionFlowConfig.from_dict(config.to_dict())
    config.prompt_path = ("scripts/configs/prompts/openpi_pi05_state_instruction.py" if with_state
                          else "scripts/configs/prompts/openpi_pi05_instruction.py")
    if right_wrist:
        # An actual black third camera is present; a missing camera is masked.
        feature["rgb_views"]["right_wrist"] = np.zeros((8, 8, 3), dtype=np.uint8)
    processor = fixture.processor
    prompt = load_prompt_adapter(config.prompt_path)
    model = SimpleNamespace(
        config=config, understander_processor=processor,
        understander=SimpleNamespace(config=SimpleNamespace(
            image_token_id=processor.image_token_id, text_config=SimpleNamespace(),
            vision_config=SimpleNamespace(image_size=8, patch_size=4),
        )),
        _pi05_policy_prompt_adapter=prompt, _pi05_policy_prompt_runtime=prompt.resolve_runtime(None),
        _pi05_policy_normalizer=PolicyNormalizer({"state": fixture.stats["state"], "actions": fixture.stats["action"]}),
        _pi05_policy_tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(fixture.tokenizer_path)),
        _pi05_policy_max_token_len=200, _pi05_policy_image_token_id=processor.image_token_id,
        _pi05_policy_image_seq_len=4,
    )
    feature_adapter = build_pi05_training_feature_adapter(
        model, sample_contract=LIBERO_JOINT_PHYSICAL_CONTRACT, policy_tokenizer_path=fixture.tokenizer_path,
        norm_stats=fixture.stats, prompt_collator_enabled=prompt.uses_processor_collation(""),
    )
    feature_adapter = pickle.loads(pickle.dumps(feature_adapter))
    collator = VLACoTrainDataCollator(
        processor=processor, prompt_path=config.prompt_path, target_dtype=torch.float32,
        include_goal_text_labels=False, model_ready_batch=True, consume_generator_images=False,
        preserve_model_ready_float32=True, training_feature_adapter=feature_adapter,
        training_batch_adapter=adapt_pi_training_batch,
    )
    training = collator([feature])
    online = build_pi05_policy_inputs(
        model, instruction=feature["instruction"], rgb_views=feature["rgb_views"],
        proprio_state=feature["state"], device=torch.device("cpu"),
    )
    for key in ("input_ids", "attention_mask"):
        torch.testing.assert_close(training[key], online[key], check_dtype=False)
    torch.testing.assert_close(training["pixel_values"].reshape(3, 3, 8, 8), online["pixel_values"])
    torch.testing.assert_close(training["action_input"]["state"].reshape(1, 32), online["action_input"]["state"])
    assert online["attention_mask"][0, :12].tolist() == [True] * 8 + [right_wrist] * 4
    assert online["input_ids"][0, 12].item() == model._pi05_policy_tokenizer.bos_id()
    assert not processor.tokenizer.add_bos_token  # Reproduce the production HF/SP disagreement.
    for slot, name in enumerate(("base", "left_wrist")):
        expected = feature["rgb_views"][name].astype(np.float32) / np.float32(255) * np.float32(2) - np.float32(1)
        np.testing.assert_array_equal(online["pixel_values"][slot].numpy(), expected.transpose(2, 0, 1))
    assert torch.all(online["pixel_values"][2] == -1)
    normalized = (feature["state"] / np.float32(1 + 1e-6)) * np.float32(2) - np.float32(1)
    if with_state:
        codes = np.digitize(normalized, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = "Task: pick up black bowl, State: " + " ".join(map(str, codes)) + ";\nAction: "
        expected_text_ids = model._pi05_policy_tokenizer.encode(text, add_bos=True)
    else:
        # This is the previous correct instruction-only training serialization.
        expected_text_ids = (model._pi05_policy_tokenizer.encode("pick up black bowl", add_bos=True)
                             + model._pi05_policy_tokenizer.encode("\n"))
    active_text = online["input_ids"][0, 12:][online["attention_mask"][0, 12:].bool()].tolist()
    assert active_text == expected_text_ids
    changed = deepcopy(feature)
    changed["state"][-1] = 0.05
    changed_ids = feature_adapter(changed)["input_ids"]
    assert bool(np.array_equal(changed_ids, training["input_ids"][0].numpy())) is not with_state
    # Future terminal padding stays excluded; physical width stays seven.
    assert training["action_input"]["action_mask"][0].sum().item() == 14


def test_state_prompt_binding_uses_trajectory_layout_and_preserves_legacy_resume():
    config = SimpleNamespace(state_input_mode="und", understander_state_prompt_dims=3)

    def record_width(width):
        config.understander_state_prompt_dims = width

    model = SimpleNamespace(config=config, set_understander_state_prompt_dims=record_width)
    data = VLADataBuildResult("mixed", None, None, None, state_layouts=(NAVIGATION_STATE_LAYOUT,))
    bind_training_state_prompt(model, data, resume=True)
    assert config.understander_state_prompt_dims == 3
    bind_training_state_prompt(model, data, resume=False)
    assert config.understander_state_prompt_dims == 4
    assert VLADataBuildResult("vqa", None, None, None).state_prompt_width() is None
    layout = (("position", 3), ("gripper", 1))
    data.state_layouts = (layout, tuple(reversed(layout)))
    with pytest.raises(ValueError, match="one ordered state layout"):
        bind_training_state_prompt(model, data, resume=False)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("state_width", [8, 13])
@pytest.mark.parametrize("with_state", [False, True])
def test_selected_state_prompt_reaches_real_action_prediction_and_gradient(
    policy_inputs, tmp_path, with_state, state_width, device,
):
    fixture = policy_inputs
    prompt_path = ("scripts/configs/prompts/openpi_pi05_state_instruction.py" if with_state
                   else "scripts/configs/prompts/openpi_pi05_instruction.py")
    processor_path = tmp_path / "processor"
    fixture.processor.save_pretrained(processor_path)
    vlm = _vlm_config(len(fixture.processor.tokenizer))
    vlm.image_token_id = fixture.processor.image_token_id
    vlm.text_config.num_hidden_layers = 2
    vlm.text_config.bos_token_id, vlm.text_config.eos_token_id = 2, 1
    model = build_random_model({
        "operators": fixture.config.operators,
        "model_type": "layerwise", "generator_core": "action_flow", "understander_backend": "paligemma",
        "action_horizon": 3, "prompt_path": prompt_path, "max_token_len": 200,
        "state_input_mode": "und",
        "visual_memory": {"type": "native"},
        "vlm_config": {"vl_config": vlm.to_dict(), "attn_implementation": "eager",
                        "vision_attention_contract_version": 1},
        "dit_config": {"generator_cfg": {
            "action_horizon": 3, "action_dim": 32, "max_state_dim": 32,
            "und_embedding_dim": 16, "generator_hidden_size": 16, "generator_intermediate_size": 32,
            "adarms_layout": "split_per_norm", "state_input_mode": "und",
            "enable_knowledge_insulation": False, "enable_relative_aux_abs_loss": False,
        }},
    }, processor_path=processor_path, seed=41).to(device)
    data = VLADataBuildResult("trajectory", None, None, None, state_layouts=((("state", state_width),),))
    bind_training_state_prompt(model, data, resume=False)
    fixture.stats["state"] = {"q01": [0.0] * state_width, "q99": [1.0] * state_width}
    prompt = load_prompt_adapter(prompt_path)
    feature_adapter = build_pi05_training_feature_adapter(
        model, sample_contract=LIBERO_JOINT_PHYSICAL_CONTRACT, policy_tokenizer_path=fixture.tokenizer_path,
        norm_stats=fixture.stats, prompt_collator_enabled=prompt.uses_processor_collation(""),
    )
    collator = VLACoTrainDataCollator(
        processor=model.understander_processor, prompt_path=prompt_path, target_dtype=torch.float32,
        include_goal_text_labels=False, model_ready_batch=True, consume_generator_images=False,
        preserve_model_ready_float32=True, training_feature_adapter=feature_adapter,
        training_batch_adapter=adapt_pi_training_batch,
    )
    features = [deepcopy(fixture.feature), deepcopy(fixture.feature)]
    for feature, last_value in zip(features, (0.05, 0.95), strict=True):
        feature["state"] = np.linspace(0.1, 0.8, state_width, dtype=np.float32)
        feature["state"][-1] = last_value
    # Use Trainer's model-owned image-layout adapter; disable only stochastic
    # image augmentation so state is the sole changing observation.
    batches = [
        model.adapt_model_inputs(send_to_device(collator([feature]), device), training=False)
        for feature in features
    ]
    active_ids = [batch["input_ids"][batch["attention_mask"].bool()] for batch in batches]
    assert torch.equal(active_ids[0], active_ids[1]) is not with_state
    torch.testing.assert_close(batches[0]["pixel_values"], batches[1]["pixel_values"], atol=0, rtol=0)
    torch.testing.assert_close(batches[0]["action_input"]["action"], batches[1]["action_input"]["action"],
                               atol=0, rtol=0)
    assert not torch.equal(batches[0]["action_input"]["state"], batches[1]["action_input"]["state"])

    noise = torch.randn(1, 3, 32, generator=torch.Generator().manual_seed(19)).to(device)
    time = torch.tensor([0.6], device=device)
    # Native adaRMS attention gates start at zero. Open them with an actual
    # action-loss update, not hand-written weights or a substituted forward.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    model(**batches[0], compute_lm_loss=False, noise=noise, time=time)["loss_action"].backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    outputs = [model(**batch, compute_lm_loss=False, noise=noise, time=time, return_pred_velocity=True)
               for batch in batches]
    assert all(torch.isfinite(output["pred_velocity"]).all() for output in outputs)
    if with_state:
        assert (outputs[0]["pred_velocity"] - outputs[1]["pred_velocity"]).abs().max() > 1e-7
        outputs[0]["loss_action"].backward()
        shared_length = min(ids.numel() for ids in active_ids)
        changed_positions = (active_ids[0][:shared_length] != active_ids[1][:shared_length]).nonzero(as_tuple=True)[0]
        assert changed_positions.numel() > 0
        state_token = active_ids[0][changed_positions[0]]
        gradient = model.understander.get_input_embeddings().weight.grad[state_token]
        assert gradient.device.type == device
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    else:
        torch.testing.assert_close(outputs[0]["pred_velocity"], outputs[1]["pred_velocity"], atol=0, rtol=0)
        torch.testing.assert_close(outputs[0]["loss_action"], outputs[1]["loss_action"], atol=0, rtol=0)
    # The production denoising path must consume the same prefix at inference.
    # Generator-side continuous state is disabled in both configurations.
    model.eval()
    predictions = [model.get_action(**batch, initial_noise=noise, num_inference_steps=2,
                                    action_dim=7)["action_pred"] for batch in batches]
    assert all(torch.isfinite(prediction).all() for prediction in predictions)
    if with_state:
        assert (predictions[0] - predictions[1]).abs().max() > 1e-7
    else:
        torch.testing.assert_close(predictions[0], predictions[1], atol=0, rtol=0)
