from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import BatchFeature, TrainingArguments
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)

from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


def _tiny_action_flow_generator_memory() -> ActionFlowConfig:
    text_config = Qwen3VLTextConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 0, 1]},
    ).to_dict()
    vision_config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        patch_size=2,
        spatial_merge_size=1,
        temporal_patch_size=1,
        out_hidden_size=8,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    ).to_dict()
    hf_config = Qwen3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=20,
        video_token_id=21,
        vision_start_token_id=22,
        vision_end_token_id=23,
    )
    backend = build_understander_backend("qwen3_vl")
    config = backend.build_action_flow_config_dict(
        vlm_config=hf_config,
        vlm_path="unused",
        torch_dtype=torch.bfloat16,
        device="cpu",
        action_dim=2,
        action_horizon=3,
        generator_hidden_size=8,
        generator_intermediate_size=16,
        generator_attention_layout="full",
    )
    config["vlm_config"].pop("processor_path")
    config["vlm_config"]["attn_implementation"] = "sdpa"
    config["model_type"] = "layerwise"
    config["generator_core"] = "action_flow"
    config["generator_memory"] = {
        "type": "ttt",
        "fast_hidden_size": 4,
        "num_register_tokens": 16,
        "inner_base_lr": 0.1,
        "rope_theta": 10000.0,
        "gate_init": 0.001,
    }
    return ActionFlowConfig(**config)


def _tiny_b2_t2_sequence_batch() -> dict:
    batch_size, sequence_length, action_horizon, action_dim = 2, 2, 3, 2
    sequence_steps = []
    for timestep in range(sequence_length):
        sequence_steps.append(
            {
                "input_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.long),
                "attention_mask": torch.ones(batch_size, 2, dtype=torch.long),
                "action_input": BatchFeature(
                    {
                        "state": torch.full(
                            (batch_size, 1, 64),
                            0.1 * (timestep + 1),
                            dtype=torch.bfloat16,
                        ),
                        "action": torch.full(
                            (batch_size, action_horizon, action_dim),
                            0.2 * (timestep + 1),
                            dtype=torch.bfloat16,
                        ),
                        "action_mask": torch.ones(
                            batch_size,
                            action_horizon,
                            action_dim,
                            dtype=torch.bool,
                        ),
                    }
                ),
            }
        )
    step_mask = torch.ones(batch_size, sequence_length, dtype=torch.bool)
    return {
        "sequence_steps": sequence_steps,
        "step_mask": step_mask,
        "action_loss_mask": step_mask.clone(),
        "sequence_tbptt_segment_length": sequence_length,
        "sequence_noise": torch.arange(
            batch_size * sequence_length * action_horizon * action_dim,
            dtype=torch.float32,
        ).reshape(batch_size, sequence_length, action_horizon, action_dim)
        / 10.0,
        "sequence_time": torch.tensor([[0.3, 0.7], [0.4, 0.8]], dtype=torch.float32),
    }


def _run_sequence_adapter(model: LayerwiseModel, **inputs):
    def forward_step(step_inputs):
        outputs = model(**step_inputs)
        return outputs["loss"], outputs

    def backward_fragment(loss, *, final_fragment):
        del final_fragment
        loss.backward()
        return loss.detach()

    return EpisodeSequenceBackwardAdapter()(
        model=model,
        inputs=inputs,
        forward_step=forward_step,
        backward_fragment=backward_fragment,
    )


def test_tiny_action_flow_memory_checkpoint_strict_save_load_round_trip(tmp_path) -> None:
    config = _tiny_action_flow_generator_memory()
    config.dit_config["model_type"] = "action_flow_generator"
    model = LayerwiseModel(config)
    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=False,
            tune_bridge=False,
            train_architecture="memory_only",
        )
    )
    state_keys = set(model.state_dict())
    assert "generator.flow_model.generator_memory.register_tokens" in state_keys
    assert all("fast_state" not in key for key in state_keys)
    register_before = model.generator.flow_model.generator_memory.register_tokens.detach().clone()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1.0e-3,
    )
    loss = sum(parameter.float().square().mean() for parameter in model.parameters() if parameter.requires_grad)
    loss.backward()
    optimizer.step()
    assert not torch.equal(
        model.generator.flow_model.generator_memory.register_tokens.detach(),
        register_before,
    )
    model.save_pretrained(tmp_path)
    saved_config = json.loads((tmp_path / "config.json").read_text())
    assert saved_config["dit_config"]["model_type"] == model.generator.config.model_type

    loaded, loading_info = load_enactive_model(
        str(tmp_path),
        model_type="layerwise",
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
    )
    assert isinstance(loaded, LayerwiseModel)
    assert loaded.generator.config.model_type == "action_flow_generator"
    assert loading_info["missing_keys"] == []
    assert loading_info["unexpected_keys"] == []
    layer = loaded.generator.flow_model.generator_memory.layers[0]
    fast_state = layer.initial_fast_state(1)
    step = layer(
        torch.randn(1, 2, layer.hidden_size, dtype=layer.query.weight.dtype),
        fast_state,
        token_mask=torch.ones(1, 2, dtype=torch.bool),
        active_mask=torch.ones(1, dtype=torch.bool),
        temporal_position=torch.zeros(1, dtype=torch.long),
        create_graph=True,
    )
    assert torch.isfinite(step.hidden_states).all()
    assert all("fast_state" not in key for key in loaded.state_dict())
    with pytest.raises(ValueError, match="does not match checkpoint"):
        load_enactive_model(str(tmp_path), model_type="conditioned")


def test_tiny_action_flow_memory_b2_t2_trainer_step_strict_reload_and_sequence_reforward(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    monkeypatch.setenv("ENACTIVE_PROFILE", "0")
    torch.manual_seed(17)
    model = LayerwiseModel(_tiny_action_flow_generator_memory())
    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=False,
            tune_bridge=False,
            train_architecture="memory_only",
        )
    )
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    frozen_before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters() if not parameter.requires_grad
    }
    trainable_before = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    assert len(trainable) == 19

    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=tmp_path / "trainer",
            report_to=[],
            use_cpu=True,
            max_steps=1,
            learning_rate=1.0e-2,
            disable_tqdm=True,
            save_strategy="no",
            remove_unused_columns=False,
        ),
        train_dataloader=DataLoader([_tiny_b2_t2_sequence_batch()], batch_size=None),
        model_forward_kwargs={"compute_lm_loss": False, "run_generator": True},
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision="bf16", parameter_precision="bf16", optimizer_precision="bf16",
        ),
        training_step_adapter=model.build_training_step_adapter(),
    )

    assert trainer.train().global_step == 1
    assert all(not torch.equal(parameter.detach(), trainable_before[name]) for name, parameter in trainable.items())
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            assert torch.equal(parameter.detach(), frozen_before[name]), name
    assert set(trainer.optimizer.state).issubset(set(trainable.values()))
    assert trainer.current_metrics["trajectory_batch"].item() == 2.0
    assert trainer.current_metrics["environment_timesteps"].item() == 4.0

    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    loaded, loading_info = load_enactive_model(
        str(checkpoint),
        model_type="layerwise",
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
    )
    assert loading_info["missing_keys"] == []
    assert loading_info["unexpected_keys"] == []
    assert all("fast_state" not in key for key in loaded.state_dict())
    loaded.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=False,
            tune_bridge=False,
            train_architecture="memory_only",
        )
    )

    outputs = _run_sequence_adapter(
        loaded,
        **_tiny_b2_t2_sequence_batch(),
        compute_lm_loss=False,
        run_generator=True,
    )
    assert torch.isfinite(outputs["loss"])
    assert len(outputs["memory_state"].layers) == 2
    assert outputs["metric_trajectory_batch"].item() == 2.0


@torch.no_grad()
def test_layerwise_ttt_real_navigation_action_preserves_input_state():
    model = LayerwiseModel(_tiny_action_flow_generator_memory()).eval()
    assert model.supports_policy_action_prefix_guidance is True
    assert model.get_stream_capabilities().supports_action_prefix_guidance is True
    inputs = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
    }
    action_input = BatchFeature({
        "state": torch.zeros(1, 1, 64, dtype=torch.bfloat16),
        "action": torch.ones(1, 3, 2, dtype=torch.bfloat16),
        "action_mask": torch.ones(1, 3, 2, dtype=torch.bool),
    })
    state = model.initial_policy_state(1)
    outputs = model.get_action(
        **inputs, action_input=action_input, policy_state=state,
        num_inference_steps=2, action_dim=2,
        initial_noise=torch.zeros(1, 3, 2),
    )
    assert torch.isfinite(outputs["action_pred"]).all()
    assert outputs["policy_state"].observation_sequence == 1
    assert state.observation_sequence == 0
    assert state.temporal_position.item() == 0

def test_ttt_batch_adapter_preserves_stable_rng_with_rtc_disabled():
    from enactive.core.common.training_rng import make_training_rng_key

    config = _tiny_action_flow_generator_memory()
    model = LayerwiseModel(config)
    batch = _tiny_b2_t2_sequence_batch()["sequence_steps"][0]
    batch["sample_meta"] = [{"training_rng_key": make_training_rng_key(
        training_seed=17, logical_epoch=0, component_name="fixture",
        component_index=0, source_identity=index, sampling_cycle=0,
    )} for index in range(2)]
    prepared = model.build_training_batch_adapter()(batch)
    assert prepared["flow_rtc_prefix_seeds"].device.type == "cpu"
    state = model.initial_fast_state(2)
    kwargs = dict(
        prepared, memory_state=state, memory_active_mask=torch.ones(2, dtype=torch.bool),
        memory_temporal_position=torch.zeros(2, dtype=torch.long), memory_create_graph=True,
        compute_lm_loss=False,
    )
    first = model(**kwargs)
    torch.rand(37)
    second = model(**kwargs)
    torch.testing.assert_close(first["loss"], second["loss"], rtol=0, atol=0)
    assert "fm_rtc_prefix_length" not in first
    assert "fm_rtc_prefix_length" not in second
    assert torch.isfinite(first["loss"])


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_ttt_preserves_trained_rtc_at_config_and_model_boundaries(delay):
    payload = _tiny_action_flow_generator_memory().to_dict()
    payload["dit_config"]["generator_cfg"]["rtc_training_max_delay_steps"] = delay
    model = LayerwiseModel(ActionFlowConfig.from_dict(payload))
    assert model.action_prefix_training_max_delay_steps == delay
    model.configure_action_training({"rtc_training_max_delay_steps": 1})
    model.apply_training_overrides(SimpleNamespace(rtc_training_max_delay_steps=1))
    assert model.action_prefix_training_max_delay_steps == 1
    assert model.stream_capabilities.supports_action_prefix_conditioning


@pytest.mark.parametrize("delay", [-1, 3])
def test_ttt_retains_shared_rtc_range_validation(delay):
    config = _tiny_action_flow_generator_memory()
    config.dit_config["generator_cfg"]["rtc_training_max_delay_steps"] = delay
    with pytest.raises(ValueError, match="rtc_training_max_delay_steps"):
        LayerwiseModel(config)


def test_trained_rtc_source_preserves_delay_when_adding_ttt():
    from enactive.core.common.action_chunking import model_supports_action_prefix_conditioning
    from enactive.core.common.training_rng import make_training_rng_key
    from enactive.modeling.models.layerwise.config import LayerwiseConfig

    payload = _tiny_action_flow_generator_memory().to_dict()
    generator_memory = payload.pop("generator_memory")
    payload["generator_core"] = "action_flow"
    payload["dit_config"]["generator_cfg"]["rtc_training_max_delay_steps"] = 1
    model = LayerwiseModel(LayerwiseConfig.from_dict(payload))
    assert model.stream_capabilities.supports_action_prefix_conditioning
    assert model_supports_action_prefix_conditioning(model)
    batch = _tiny_b2_t2_sequence_batch()["sequence_steps"][0]
    batch["sample_meta"] = [{"training_rng_key": make_training_rng_key(
        training_seed=17, logical_epoch=0, component_name="fixture",
        component_index=0, source_identity=index, sampling_cycle=0,
    )} for index in range(2)]
    prepared = model.build_training_batch_adapter()(batch)
    first = model(**prepared, compute_lm_loss=False)
    torch.rand(37)
    second = model(**prepared, compute_lm_loss=False)
    torch.testing.assert_close(first["loss"], second["loss"], rtol=0, atol=0)
    torch.testing.assert_close(first["fm_rtc_prefix_length"], second["fm_rtc_prefix_length"], rtol=0, atol=0)
    assert torch.isfinite(first["loss"])
    assert ((first["fm_rtc_prefix_length"] >= 0) & (first["fm_rtc_prefix_length"] <= 1)).all()
    recurrent = LayerwiseModel(ActionFlowConfig.from_dict({**model.config.to_dict(), "generator_memory": generator_memory}))
    assert recurrent.action_prefix_training_max_delay_steps == 1
    recurrent_result = recurrent(**prepared, compute_lm_loss=False, memory_state=recurrent.initial_fast_state(2),
                                 memory_active_mask=torch.ones(2, dtype=torch.bool),
                                 memory_temporal_position=torch.zeros(2, dtype=torch.long), memory_create_graph=True)
    torch.testing.assert_close(recurrent_result["fm_rtc_prefix_length"], first["fm_rtc_prefix_length"])
    assert torch.isfinite(recurrent_result["loss"])


def test_action_flow_retains_backend_owned_numerics():
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore

    calls = []
    flow = SimpleNamespace(config=SimpleNamespace(), generator_model=object())
    backend = SimpleNamespace(
        configure_pi_model_numerics=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    host = SimpleNamespace(
        config=_tiny_action_flow_generator_memory(), generator=SimpleNamespace(flow_model=flow),
        understander=object(), understander_backend=backend,
    )
    ActionFlowCore._configure_pi_model_numerics(host)
    assert calls[0][0] == (host.understander,)
    assert calls[0][1]["generator_model"] is flow.generator_model
    assert flow.config.operators["mot_attention"] == host.config.operators["mot_attention"]


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def test_memory_requires_full_generator_attention_independent_of_backend(backend):
    with pytest.raises(ValueError, match="generator_attention_layout='full'"):
        ActionFlowConfig(understander_backend=backend, generator_memory={"type": "ttt"},
                         generator_attention_layout="match_understander")


def test_checkpoint_load_rejects_memory_change_instead_of_ignoring_parameters(tmp_path):
    model = LayerwiseModel(_tiny_action_flow_generator_memory())
    model.save_pretrained(tmp_path)
    changed = ActionFlowConfig.from_dict({**model.config.to_dict(), "generator_memory": {"type": "none"}})
    with pytest.raises(ValueError, match="generator_memory does not match checkpoint"):
        LayerwiseModel.from_pretrained(tmp_path, config=changed)
