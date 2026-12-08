"""Numeric video/action state must condition training and cached action sampling."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.models.layerwise.config import LayerwiseConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.video_action_flow.model import VideoActionFlowCore
from enactive.modeling.models.layerwise.video_action_flow.runtime import generator_state_for_batch
from enactive.modeling.models.layerwise.video_action_flow.sequence_packer import pack_single_sample


@pytest.fixture
def video_model(monkeypatch):
    # Forward/sampling consume supplied latents; no image codec is exercised.
    from tools.ci.test_layerwise_runtime import _LatentCodec

    monkeypatch.setattr(VideoActionFlowCore, "_build_vae", staticmethod(lambda _: _LatentCodec()))

    def build(mode="gen", **kwargs):
        torch.manual_seed(17)
        return LayerwiseModel(LayerwiseConfig(
            generator_core="video_action_flow", state_input_mode=mode, max_state_dim=6,
            transformer_cfg={
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "vocab_size": 128, "rope_scaling": {"mrope_section": [2, 1, 1]},
                "latent_channel": 4, "patch_latent_dim": 16,
            },
            vae_config={"z_dim": 4}, text_tokenizer_path="", action_dim=4,
            action_horizon=2, compute_dtype="float32", dtype="float32", domain_name="test",
            **kwargs,
        ))

    return build


def _batch():
    return dict(
        input_ids=torch.tensor([[3, 4, 5]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
        actions=torch.randn(1, 2, 4), video_latents=torch.randn(1, 4, 2, 2, 2),
        state=torch.randn(1, 2, 6), compute_lm_loss=False,
    )


def _loss(model, batch):
    torch.manual_seed(71)
    return model(**batch)["loss_action"]


def _sample(model, batch):
    torch.manual_seed(83)
    condition = model.build_understander_condition(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
        vision_latents=batch["video_latents"][:, :, :1], state=batch["state"], num_inference_steps=2,
    )["understander_condition"]
    return model.generate_policy_action(condition)["action_pred"], condition


@pytest.mark.parametrize("mode", ["gen", "both"])
@pytest.mark.parametrize("visibility", ["all_visible", "condition_block_causal", "world_action_cascade"])
def test_numeric_state_changes_loss_gradients_and_cached_actions(video_model, mode, visibility):
    model = video_model(mode, generator_visibility_mode=visibility).eval()
    batch = _batch()
    batch["state"].requires_grad_()
    loss = _loss(model, batch)
    changed = {**batch, "state": batch["state"].detach() + 4}
    assert not torch.equal(loss, _loss(model, changed))
    loss.backward()
    assert model.generator.state_proj.weight.grad.abs().sum() > 0
    assert batch["state"].grad[:, -1].abs().sum() > 0
    assert batch["state"].grad[:, :-1].count_nonzero() == 0
    actions, condition = _sample(model, batch)
    changed_actions, changed_condition = _sample(model, changed)
    assert torch.isfinite(actions).all() and actions.shape == (1, 2, 4)
    assert not torch.equal(actions, changed_actions)
    # Numeric state is generator-owned; it does not rewrite the cached text KV.
    for left, right in zip(condition["und_kv_cache"], changed_condition["und_kv_cache"], strict=True):
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_und_route_has_no_numeric_projection_and_ignores_raw_state(video_model):
    model = video_model("und").eval()
    batch = _batch()
    assert model.generator.state_proj is None
    expected = _loss(model, batch)
    torch.testing.assert_close(_loss(model, {**batch, "state": batch["state"] + 7}), expected, rtol=0, atol=0)
    no_state = {key: value for key, value in batch.items() if key != "state"}
    torch.testing.assert_close(_loss(model, no_state), expected, rtol=0, atol=0)


def test_state_route_switch_requires_existing_weights_and_is_atomic(video_model):
    model = video_model("gen")
    parameter = model.generator.state_proj.weight
    model.set_state_input_mode("both")
    assert model.config.state_input_mode == model.generator.config.state_input_mode == "both"
    assert model.generator.state_proj.weight is parameter
    with pytest.raises(ValueError, match="new initialization checkpoint"):
        model.set_state_input_mode("und")
    assert model.config.state_input_mode == model.generator.config.state_input_mode == "both"
    model = video_model("und")
    with pytest.raises(ValueError, match="new initialization checkpoint"):
        model.set_state_input_mode("gen")
    assert model.config.state_input_mode == "und" and model.generator.state_proj is None


@pytest.mark.parametrize("state", [None, torch.zeros(6), torch.zeros(2, 6), torch.zeros(1, 5), torch.zeros(1, 0, 6)])
def test_state_input_shape_rejected_before_transformer(video_model, state):
    model = video_model()
    with pytest.raises(ValueError, match="Numeric generator state"):
        _loss(model, {**_batch(), "state": state})


def test_canonical_action_input_and_current_state_shape_are_equivalent(video_model):
    model = video_model()
    batch = _batch()
    expected = _loss(model, batch)
    state = batch.pop("state")
    batch["action_input"] = BatchFeature({"state": state[:, -1]})
    torch.testing.assert_close(_loss(model, batch), expected, rtol=0, atol=0)
    assert generator_state_for_batch(model, batch, batch_size=1).data_ptr() == state[:, -1].data_ptr()


def test_multisample_state_gradients_match_single_samples_with_checkpoint_replay(video_model):
    model = video_model().train()
    model.gradient_checkpointing_enable()
    batch = {key: torch.cat((value, value.clone()), dim=0) if torch.is_tensor(value) else value
             for key, value in _batch().items()}
    batch["state"][1] += 5
    batch["state"].requires_grad_()
    torch.manual_seed(131)
    model(**batch)["loss"].backward()
    batch_grad = batch["state"].grad.clone()
    projection_grad = model.generator.state_proj.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(131)
    individual_grads = []
    for index in range(2):
        sample = {key: value[index:index + 1].detach().clone() if torch.is_tensor(value) else value
                  for key, value in batch.items()}
        sample["state"].requires_grad_()
        (model(**sample)["loss"] / 2).backward()
        individual_grads.append(sample["state"].grad)
    torch.testing.assert_close(batch_grad, torch.cat(individual_grads), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(projection_grad, model.generator.state_proj.weight.grad, rtol=1e-5, atol=1e-7)


def test_state_weights_config_outputs_roundtrip_and_missing_weights_fail(video_model, tmp_path):
    model = video_model("both").eval()
    batch = _batch()
    path = tmp_path / "policy"
    model.save_pretrained(path)
    restored = LayerwiseModel.from_pretrained(path, torch_dtype="auto").eval()
    assert restored.config.state_input_mode == "both" and restored.config.max_state_dim == 6
    torch.testing.assert_close(restored.generator.state_proj.weight, model.generator.state_proj.weight, rtol=0, atol=0)
    torch.testing.assert_close(_loss(restored, batch), _loss(model, batch), rtol=0, atol=0)
    torch.testing.assert_close(_sample(restored, batch)[0], _sample(model, batch)[0], rtol=0, atol=0)
    weights = load_file(path / "model.safetensors")
    weights.pop("generator.state_proj.weight")
    save_file(weights, path / "model.safetensors")
    with pytest.raises(RuntimeError, match="generator.state_proj.weight"):
        LayerwiseModel.from_pretrained(path)


@pytest.mark.parametrize("mode", ["und", "gen"])
def test_native_source_export_initializes_only_requested_state_weights(video_model, tmp_path, mode):
    import json

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from enactive.modeling.models.layerwise.video_action_flow.init_export import export_init

    model = video_model("und")
    source = tmp_path / "source"
    transformer_dir, tokenizer_dir, vae_dir = (source / name for name in ("transformer", "text_tokenizer", "vae"))
    for directory in (transformer_dir, tokenizer_dir, vae_dir):
        directory.mkdir(parents=True)
    (transformer_dir / "config.json").write_text(json.dumps(model.config.transformer_cfg))
    (vae_dir / "config.json").write_text(json.dumps(model.config.vae_config))
    save_file(model.vae.state_dict(), vae_dir / "diffusion_pytorch_model.safetensors")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")), unk_token="<unk>",
    ).save_pretrained(tokenizer_dir)
    source_weights = {}
    for key, tensor in model.state_dict().items():
        if key.startswith("vae."):
            continue
        source_key = key.split(".", 1)[1]
        if key.startswith("understander.layers."):
            for target, origin in (("q_proj", "to_q"), ("k_proj", "to_k"), ("v_proj", "to_v"),
                                   ("o_proj", "to_out"), ("q_norm", "norm_q"), ("k_norm", "norm_k")):
                source_key = source_key.replace(f"self_attn.{target}.", f"self_attn.{origin}.")
        source_weights[source_key] = tensor.clone()
    save_file(source_weights, transformer_dir / "diffusion_pytorch_model.safetensors")
    path = export_init(
        source_checkpoint_path=str(source), output_dir=str(tmp_path / "policy"),
        understander_vit_enabled=False, state_input_mode=mode, max_state_dim=6,
        training_attention_execution="joint",
        action_dim=4, action_horizon=2, domain_name="test", torch_dtype=torch.float32, verify=True,
    )
    restored = LayerwiseModel.from_pretrained(path)
    assert restored.generator.config.training_attention_execution == "joint"
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    assert (restored.generator.state_proj is not None) == (mode == "gen")
    assert torch.isfinite(_loss(restored, _batch()))


@pytest.mark.parametrize("visibility", ["all_visible", "condition_block_causal", "world_action_cascade"])
def test_clean_state_cannot_relay_future_targets_between_attention_layers(video_model, visibility):
    model = video_model(generator_visibility_mode=visibility)
    args = dict(input_ids=torch.tensor([3, 4]), vision_latents=torch.randn(1, 4, 2, 2, 2),
                action_tokens=torch.randn(2, 4), transformer_config=model.generator.config,
                condition_vision_frame_indexes=[0], condition_action_frame_indexes=[], generator_visibility_mode=visibility)
    baseline = pack_single_sample(**args)
    packed = pack_single_sample(**args, state_tokens=torch.randn(1, 6))
    mask = packed["gen_attn_mask"]
    assert mask[:, :, 0].all() and not mask[:, 0, 1:].any()
    expected = baseline["gen_attn_mask"]
    if expected is None:
        assert mask[:, 1:, 1:].all()
    else:
        torch.testing.assert_close(mask[:, 1:, 1:], expected)
    # State is never a denoising target, and existing losses retain all tokens.
    for stream in ("vision", "action"):
        torch.testing.assert_close(packed[f"{stream}_mse_loss_indexes"], baseline[f"{stream}_mse_loss_indexes"] + 1)


def test_pure_video_forward_does_not_require_numeric_state(video_model):
    model = video_model()
    packed = pack_single_sample(
        input_ids=torch.tensor([3, 4]), vision_latents=torch.randn(1, 4, 2, 2, 2), action_tokens=None,
        transformer_config=model.generator.config, condition_vision_frame_indexes=[0], condition_action_frame_indexes=[],
    )
    keys = ("input_ids", "text_indexes", "position_ids", "und_len", "sequence_length", "vision_tokens",
            "vision_token_shapes", "vision_sequence_indexes", "vision_mse_loss_indexes", "vision_noisy_frame_indexes")
    output = model.generator.forward_tokens(
        understander=model.understander, vision_timesteps=torch.ones(1), **{key: packed[key] for key in keys},
    )
    assert output[0] and torch.isfinite(output[0][0]).all()


@pytest.mark.parametrize("enabled", [False, True])
def test_video_training_builder_installs_classifier_before_data_and_trains_it(video_model, monkeypatch, enabled):
    from enactive.training.sft import train_builder
    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments
    from enactive.training.sft.train_builder import TrainingContext

    model = video_model()
    args = ModelArguments(action_dim=4, discrete_action_classifier_enabled=enabled)
    monkeypatch.setenv("ENACTIVE_EMIT_DISCRETE_ACTION_TARGET", "0")
    monkeypatch.setattr(train_builder, "resolve_action_dataset_spec", lambda *a, **k: SimpleNamespace(
        action_horizon=2, trajectory_representation="absolute"))
    for name in ("apply_action_dataset_spec_to_args", "log_action_dataset_spec", "apply_model_action_contract"):
        monkeypatch.setattr(train_builder, name, lambda *a, **k: None)
    monkeypatch.setattr(train_builder, "_resolve_training_data_config", lambda *a: {})
    monkeypatch.setattr(train_builder, "load_enactive_checkpoint_model", lambda *a, **k: model)

    class DataReached(Exception):
        pass

    def build_data(**kwargs):
        assert (model._discrete_action_classifier() is not None) == enabled
        assert kwargs["emit_discrete_action_target"] is enabled
        raise DataReached

    monkeypatch.setattr(train_builder, "build_vla_data", build_data)
    with pytest.raises(DataReached):
        train_builder._build_model_ready_session(
            args, SimpleNamespace(vla_dataset_config_path="unused", dataset_backend="auto"),
            TrainingRuntimeArguments(
                objectives={"action": 1.0}, parameter_precision="fp32", discrete_action_classifier_loss_weight=0.7,
            ), SimpleNamespace(),
            TrainingContext(torch.float32, torch.float32, "fp32", 1, 0, False), model_type="layerwise", model_path="policy",
        )
    batch = _batch()
    batch["action_input"] = BatchFeature({"discrete_action_target": torch.tensor([1])})
    output = model(**batch)
    if enabled:
        assert output["loss_discrete_action"] > 0
        torch.testing.assert_close(output["loss_discrete_action_weighted"], output["loss_discrete_action"] * 0.7)
        output["loss"].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model._discrete_action_classifier().parameters())
    else:
        assert "loss_discrete_action" not in output
