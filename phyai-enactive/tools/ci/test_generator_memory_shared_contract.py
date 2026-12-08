"""Both generator cores use the same episode and online state contracts."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from enactive.runtime.inference.common.stateful_policy import (
    commit_stateful_policy_candidate, pop_stateful_policy_candidate, prepare_stateful_policy_call,
)
from tools.ci.test_action_flow_ttt_backends import _model_and_inputs
from tools.ci.test_video_action_state import _batch

pytest_plugins = ["tools.ci.test_video_action_state"]


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_episode_backward_keeps_classifier_and_memory_gradients(core, video_model):
    if core == "action_flow":
        model, step = _model_and_inputs("qwen3_vl", classifier=True)
        action = step["action_input"]["action"]
    else:
        model = video_model(
            generator_memory={"type": "ttt", "fast_hidden_size": 8, "num_register_tokens": 2},
            discrete_action_classifier={"enabled": True, "num_classes": 4, "loss_weight": 0.3},
        )
        step = _batch()
        step["discrete_action_target"] = torch.tensor([2])
        action = step["actions"]
    model.train()
    adapter = model.build_training_step_adapter(action_loss_weight=0.4)
    assert isinstance(adapter, EpisodeSequenceBackwardAdapter)
    inputs = {
        "sequence_steps": [deepcopy(step) for _ in range(3)],
        "step_mask": torch.ones(1, 3, dtype=torch.bool),
        "action_loss_mask": torch.ones(1, 3, dtype=torch.bool),
        "sequence_tbptt_segment_length": 2,
        "sequence_noise": [torch.ones_like(action) for _ in range(3)],
        "sequence_time": torch.full((1, 3), 0.5),
        "compute_lm_loss": False,
    }
    positions, objectives = [], []

    def forward_step(payload):
        positions.append(payload["memory_temporal_position"].clone())
        output = model(**payload)
        assert output["loss_per_sample"].shape == (1,)
        assert (output["loss_per_sample"] > output["loss_action_per_sample"]).all()
        objectives.append((0.4 * output["loss_action_per_sample"]
                           + output["loss_per_sample"] - output["loss_action_per_sample"]).detach())
        return output["loss"], output

    result = adapter(
        model=model, inputs=inputs, forward_step=forward_step,
        backward_fragment=lambda loss, **_: loss.backward(),
    )
    assert [position.item() for position in positions] == [0, 1, 2]
    torch.testing.assert_close(result["loss"], torch.cat(objectives).mean())
    classifier = model._discrete_action_classifier()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in classifier.parameters())
    memory = model.generator_memory_module()
    assert memory.register_tokens.grad is not None and memory.register_tokens.grad.abs().sum() > 0
    assert all(not layer.fc1_weight.requires_grad for layer in result["memory_state"].layers)


def test_memory_batch_selection_and_concatenation_preserve_rows_and_gradient():
    model, _ = _model_and_inputs("qwen3_vl")
    original = model.initial_fast_state(2)
    assembled = GeneratorMemoryState.concatenate([original.select_batch(1), original.select_batch(0)])
    for before, after in zip(original.layers, assembled.layers, strict=True):
        torch.testing.assert_close(after.fc1_weight, before.fc1_weight[[1, 0]])
    sum(layer.fc1_weight.sum() for layer in assembled.layers).backward()
    assert all(layer.w0_fc1_weight.grad.abs().sum() > 0 for layer in model.generator_memory_module().layers)


def test_model_ready_episode_collation_reaches_shared_adapter(video_model, monkeypatch, tmp_path):
    model = video_model(generator_memory={"type": "ttt", "fast_hidden_size": 8, "num_register_tokens": 2})
    from enactive.training.sft import train_builder
    from enactive.training.sft.args import ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments

    # Substitute only asset/data loading and the final Trainer allocation. The
    # real model-ready builder must wire its collator, forward flags and adapter.
    model.training_requires_processor = False
    model.training_uses_common_action_tokenizer = False
    spec = SimpleNamespace(action_horizon=2, trajectory_representation="step_delta")
    monkeypatch.setattr(train_builder, "resolve_action_dataset_spec", lambda *a, **k: spec)
    for name in ("apply_action_dataset_spec_to_args", "log_action_dataset_spec", "apply_model_action_contract",
                 "apply_shared_training_features", "configure_model_training"):
        monkeypatch.setattr(train_builder, name, lambda *a, **k: None)
    monkeypatch.setattr(train_builder, "_resolve_training_data_config", lambda *a: {"sequence": {"mode": "full_episode"}})
    monkeypatch.setattr(train_builder, "load_enactive_checkpoint_model", lambda *a, **k: model)
    monkeypatch.setattr(
        train_builder, "build_vla_data",
        lambda **kwargs: SimpleNamespace(
            collation_contract="trajectory_sequence", data_kind="vla", state_prompt_width=lambda: None,
        ),
    )
    monkeypatch.setattr(train_builder, "_prepare_checkpoint_metadata", lambda **k: {})
    monkeypatch.setattr(train_builder, "_create_vla_trainer", lambda **k: k)
    built = train_builder._build_model_ready_session(
        ModelArguments(action_dim=4, generator_core="video_action_flow"),
        CoTrainDataArguments(prompt_path=str(Path(__file__).resolve().parents[2] / "scripts/configs/prompts/cot_current4view_only.py")),
        TrainingRuntimeArguments(objectives={"action": 1.0}, parameter_precision="fp32", sequence_tbptt_segment_length=2),
        SimpleNamespace(output_dir=str(tmp_path), gradient_checkpointing=False, fsdp=[], resume_from_checkpoint=None),
        train_builder.TrainingContext(torch.float32, torch.float32, "fp32", 1, 0, False),
        model_type="layerwise", model_path=str(tmp_path),
    )
    collator, adapter = built["collator"], built["training_step_adapter"]
    assert built["model_forward_kwargs"] == {"compute_lm_loss": False}
    episodes = []
    for episode, length in enumerate((2, 1)):
        steps = []
        for timestep in range(length):
            steps.append({**_batch(), "sample_meta": {
                "source": "fixture", "dataset_path": "model-ready", "episode_index": episode,
                "step_index": timestep,
            }})
        episodes.append({
            "sequence_steps": steps,
            "step_mask": [True] * length, "action_loss_mask": [True] * length,
            "sample_meta": {**steps[0]["sample_meta"], "kind": "trajectory_sequence",
                            "sequence_mode": "full_episode", "window_start": 0,
                            "valid_length": length, "sequence_length": length, "episode_length": length},
        })
    batch = collator(episodes)
    assert batch["step_mask"].tolist() == [[True, True], [True, False]]
    assert batch["sequence_steps"][0]["actions"].shape == (2, 2, 4)
    batch["compute_lm_loss"] = False
    states = []

    def forward_step(step):
        output = model(**step)
        states.append(output["memory_state"].detached())
        return None, output

    result = adapter(
        model=model, inputs=batch, forward_step=forward_step,
        backward_fragment=lambda loss, **_: loss.backward(),
    )
    assert result["sequence_valid_count"].item() == 3
    assert torch.isfinite(result["loss"])
    assert model.generator_memory_module().register_tokens.grad.abs().sum() > 0
    for first, second in zip(states[0].layers, states[1].layers, strict=True):
        torch.testing.assert_close(first.fc1_weight[1], second.fc1_weight[1], rtol=0, atol=0)


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("mode", ["episode", "reset_each_action", "bypass"])
def test_real_policy_warmup_commit_and_reset_share_lifecycle(core, mode, video_model):
    if core == "action_flow":
        model, inputs = _model_and_inputs("qwen3_vl")
    else:
        model = video_model(generator_memory={"type": "ttt", "fast_hidden_size": 8, "num_register_tokens": 2})
        batch = _batch()
        inputs = {key: batch[key] for key in ("input_ids", "attention_mask", "state")}
        inputs["vision_latents"] = batch["video_latents"][:, :, :1]
    model.eval()
    inputs.update(initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    runtime = SimpleNamespace(policy_state=None)

    def prepare():
        return prepare_stateful_policy_call(
            model=model, capabilities=model.stream_capabilities, current_state=runtime.policy_state,
            memory_mode=mode, batch_size=1, device="cpu",
        )

    warmup = prepare()
    before = [layer.fc1_weight.clone() for layer in warmup.input_state.memory_state.layers]
    warmed = model.get_action(**inputs, **warmup.kwargs)
    assert runtime.policy_state is None
    assert warmup.input_state.observation_sequence == 0
    for expected, actual in zip(before, warmup.input_state.memory_state.layers, strict=True):
        torch.testing.assert_close(expected, actual.fc1_weight, rtol=0, atol=0)
    call = prepare()
    output = model.get_action(**inputs, **call.kwargs)
    torch.testing.assert_close(output["action_pred"], warmed["action_pred"], rtol=0, atol=0)
    candidate = pop_stateful_policy_candidate(output, call)
    assert candidate.observation_sequence == 1 and candidate.temporal_position.tolist() == [1]
    if mode == "bypass":
        for old, new in zip(call.input_state.memory_state.layers, candidate.memory_state.layers, strict=True):
            torch.testing.assert_close(old.fc1_weight, new.fc1_weight, rtol=0, atol=0)
    commit_stateful_policy_candidate(runtime, candidate, memory_mode=mode)
    assert (runtime.policy_state is None) == (mode == "reset_each_action")
    next_call = prepare()
    assert next_call.input_state.observation_sequence == (0 if mode == "reset_each_action" else 1)
    runtime.policy_state = None
    reset = model.get_action(**inputs, **prepare().kwargs)
    torch.testing.assert_close(reset["action_pred"], warmed["action_pred"], rtol=0, atol=0)
    assert reset["policy_state"].observation_sequence == 1
    assert not any("policy_state" in name for name in model.state_dict())


def test_trainer_source_initialization_preserves_omitted_video_settings(video_model, tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import HfArgumentParser, PreTrainedTokenizerFast

    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.args import ComponentExportArguments

    source_model = video_model(
        generator_visibility_mode="world_action_cascade",
        generator_vision_frames_per_block=3, generator_action_tokens_per_block=2,
    ).eval()
    source = tmp_path / "source"
    source_model.save_pretrained(source)
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")),
        unk_token="<unk>",
    ).save_pretrained(source)
    write_policy_export_contract(
        source, artifact_stage="initialization", action_horizon=2,
        runtime={"online_policy_contract": "navigation"},
    )
    finalize_policy_checkpoint(source, purpose="load")
    args, = HfArgumentParser(ModelArguments).parse_args_into_dataclasses([
        "--generator_core", "video_action_flow",
        "--action_dim", "4", "--generator_memory", '{"type":"ttt","fast_hidden_size":8}',
    ])
    export_args = SimpleNamespace(**vars(args), **vars(ComponentExportArguments(source_checkpoint=str(source))))
    kwargs, _ = LayerwiseModel.prepare_init_export_contract(
        export_args, SimpleNamespace(), action_dim=4, action_horizon=2, torch_dtype=torch.float32,
    )
    path = LayerwiseModel.export_init_checkpoint(output_dir=str(tmp_path / "memory"), **kwargs)
    restored = LayerwiseModel.from_pretrained(path).eval()
    restored.apply_training_overrides(args)
    assert restored.config.generator_visibility_mode == "world_action_cascade"
    assert restored.config.generator_vision_frames_per_block == 3
    assert restored.config.generator_action_tokens_per_block == 2
    assert restored.generator_memory_module() is not None
    assert restored.stream_capabilities.supports_stateful_policy
    assert restored.supports_gradient_checkpointing
    for name, weight in source_model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], weight, rtol=0, atol=0)


@pytest.mark.parametrize("vlm_path, expected_vit", [(None, False), ("source-vlm", True)])
def test_native_trainer_initialization_infers_vision_only_without_policy_source(vlm_path, expected_vit):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft.args import ModelArguments

    from enactive.training.sft.args import ComponentExportArguments
    args = SimpleNamespace(**vars(ModelArguments(generator_core="video_action_flow")),
                           **vars(ComponentExportArguments(vlm_path=vlm_path)))
    export, _ = LayerwiseModel.prepare_init_export_contract(
        args, SimpleNamespace(), action_dim=4, action_horizon=2, torch_dtype=torch.float32,
    )
    assert export["understander_vit_enabled"] is expected_vit
    assert export["generator_init"] is None
    assert export["generator_vision_frames_per_block"] is None
