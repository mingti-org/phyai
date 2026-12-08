"""TTT parameter ownership and FP32 functional-memory boundaries."""
import copy
import json

import pytest
import torch

from enactive.modeling.components.generator_memory.ttt import TTTKVBLayer
from enactive.training.sft.precision import prepare_optimizer_parameter_precision
from tools.ci.test_generator_memory_ttt import _run, _state_tensors


@pytest.mark.parametrize("parameter_dtype", [torch.bfloat16, torch.float32])
def test_amp_memory_operators_are_fp32_and_gradients_reach_all_slow_parameters(
    monkeypatch, parameter_dtype,
):
    torch.manual_seed(83)
    layer = TTTKVBLayer(4, 3, dtype=parameter_dtype, gate_init=0.4)
    x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    observed = []
    original = torch.bmm

    def observe(left, right):
        result = original(left, right)
        observed.append((left.dtype, right.dtype, result.dtype))
        return result

    monkeypatch.setattr(torch, "bmm", observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = _run(layer, x, layer.initial_fast_state(2), create_graph=True)
        loss = result.hidden_states.float().square().sum() + result.inner_loss.sum()
    loss.backward()
    assert observed
    assert all(dtypes == (torch.float32,) * 3 for dtypes in observed)
    assert result.hidden_states.dtype == x.dtype
    assert all(t.dtype == torch.float32 for t in _state_tensors(result.fast_state))
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_shared_promotion_preserves_w0_gradient_and_episode_isolation():
    layer = TTTKVBLayer(4, 3, dtype=torch.bfloat16)
    assert prepare_optimizer_parameter_precision(
        layer, parameter_precision="bf16", optimizer_precision="fp32",
    )
    assert all(p.dtype == torch.float32 for p in layer.parameters())
    state = layer.initial_fast_state(2)
    second_episode = layer.initial_fast_state(2)
    for value, independent in zip(_state_tensors(state), _state_tensors(second_episode)):
        assert value.data_ptr() != independent.data_ptr()
        with torch.no_grad():
            saved = value[1].clone()
            value[0].add_(1)
        torch.testing.assert_close(value[1], saved)
    sum(t.sum() for t in _state_tensors(second_episode)).backward()
    for _, p in layer._w0_parameters():
        torch.testing.assert_close(p.grad, torch.full_like(p, 2))


def test_amp_memory_matches_same_projected_inputs_fp32_reference(monkeypatch):
    torch.manual_seed(91)
    layer = TTTKVBLayer(4, 3, dtype=torch.float32, gate_init=0.4)
    reference = copy.deepcopy(layer)
    x = torch.randn(1, 3, 4)
    # Quantize projections identically on both paths, while keeping their
    # autograd chain, to isolate memory arithmetic from projection rounding.
    for model in (layer, reference):
        for projection in (model.query, model.key, model.value):
            def project(value, projection=projection):
                with torch.autocast("cpu", enabled=False):
                    return torch.nn.functional.linear(value.float(), projection.weight).bfloat16()
            monkeypatch.setattr(projection, "forward", project)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = _run(layer, x, layer.initial_fast_state(1), create_graph=True)
    expected = _run(reference, x, reference.initial_fast_state(1), create_graph=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)
    torch.testing.assert_close(actual.inner_loss, expected.inner_loss, rtol=0, atol=0)
    for a, b in zip(_state_tensors(actual.fast_state), _state_tensors(expected.fast_state)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    gradients = []
    for model, result in ((layer, actual), (reference, expected)):
        grads = torch.autograd.grad(result.hidden_states.square().sum(), tuple(model.parameters()), create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), tuple(model.parameters()))
        gradients.append((grads, second))
    for order in (0, 1):
        for a, b in zip(gradients[0][order], gradients[1][order]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("kd", [False, True])
def test_real_trainer_fp32_optimizer_bf16_compute(tmp_path, monkeypatch, joint, kd):
    from torch.utils.data import DataLoader
    from transformers import TrainingArguments
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory, _tiny_b2_t2_sequence_batch

    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    monkeypatch.setenv("ENACTIVE_PROFILE", "0")
    torch.manual_seed(17)
    model = LayerwiseModel(_tiny_action_flow_generator_memory())
    model.configure_training(ModelTrainingPolicy(
        tune_understander=False, tune_generator=joint, tune_bridge=False,
        train_architecture="full" if joint else "memory_only",
    ))
    teacher = None
    teacher_before = None
    batch = _tiny_b2_t2_sequence_batch()
    # Three decisions, K=2: one complete fragment plus an incomplete tail.
    batch["sequence_steps"].append(copy.deepcopy(batch["sequence_steps"][-1]))
    for key in ("step_mask", "action_loss_mask", "sequence_noise", "sequence_time"):
        batch[key] = torch.cat((batch[key], batch[key][:, -1:]), dim=1)
    batch["step_mask"][1, -1] = False
    batch["action_loss_mask"][1, -1] = False
    batch["sequence_tbptt_segment_length"] = 2
    if kd:
        config = _tiny_action_flow_generator_memory().to_dict()
        config.pop("generator_memory")
        config["generator_core"] = "action_flow"
        teacher = LayerwiseModel(ActionFlowConfig(**config))
        teacher_before = {n: p.detach().clone() for n, p in teacher.named_parameters()}
        batch["teacher_sequence_steps"] = copy.deepcopy(batch["sequence_steps"])
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path), use_cpu=True, bf16=True, report_to=[],
            max_steps=1, learning_rate=1e-3, save_strategy="no", disable_tqdm=True,
            remove_unused_columns=False,
        ),
        train_dataloader=DataLoader([batch], batch_size=None),
        model_forward_kwargs={"compute_lm_loss": False, "run_generator": True},
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision="bf16", parameter_precision="bf16", optimizer_precision="fp32",
        ),
        training_step_adapter=EpisodeSequenceBackwardAdapter(
            teacher=teacher, distillation_weight=0.3 if kd else 0,
        ),
    )
    assert all(p.dtype == torch.float32 for p in model.parameters())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert trainer.train().global_step == 1
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed
    assert any("w0_" in n for n in changed)
    assert all(p.requires_grad for n, p in model.named_parameters() if n in changed)
    if not joint:
        assert all("generator_memory" in n or "register_tokens" in n for n in changed)
    else:
        assert any("generator_memory" not in n and "register_tokens" not in n for n in changed)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert trainer.current_metrics["environment_timesteps"].item() == 5
    for state in trainer.optimizer.state.values():
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32
    if teacher is not None:
        assert not teacher.training
        for n, p in teacher.named_parameters():
            assert p.grad is None and not p.requires_grad
            torch.testing.assert_close(p, teacher_before[n], rtol=0, atol=0)


def test_ttt_native_checkpoint_restores_fp32_master_and_next_update(tmp_path):
    from enactive.core.checkpoint.training_model_state import TRAINING_MODEL_STATE_FILENAME
    from safetensors.torch import load_file
    from transformers import TrainingArguments
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory

    def build(path):
        model = LayerwiseModel(_tiny_action_flow_generator_memory())
        model.configure_training(ModelTrainingPolicy(
            tune_understander=False, tune_generator=False, tune_bridge=False,
            train_architecture="memory_only",
        ))
        trainer = VLACoTrainer(
            model=model,
            args=TrainingArguments(output_dir=str(path), use_cpu=True, report_to=[], learning_rate=0.00321),
            trainer_runtime_config=TrainerRuntimeConfig(parameter_precision="bf16", optimizer_precision="fp32"),
        )
        trainer.create_optimizer_and_scheduler(num_training_steps=3)
        return trainer

    def step(trainer):
        trainer.optimizer.zero_grad()
        # Deterministic objective over the actual trainable TTT parameters;
        # real FM/KD backward is tested separately above.
        sum((p - 0.12345).square().sum() for p in trainer.model.parameters() if p.requires_grad).backward()
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.state.global_step += 1

    original = build(tmp_path / "original")
    step(original)
    original._save_checkpoint(original.model, trial=None)
    checkpoint = tmp_path / "original/checkpoint-1"
    # This memory/optimizer fixture does not install the policy metadata
    # callback. Declare its resume precision rather than relying on defaults.
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps({"runtime": {
        "artifact_stage": "training", "training_compute_precision": "fp32", "training_model_state_required": True, "training_parameter_precision": "bf16", "reduction_precision": "fp32",
        "parameter_precision": "bf16", "optimizer_precision": "fp32",
        "parameter_precision_overrides": {},
    }}))
    assert (checkpoint / TRAINING_MODEL_STATE_FILENAME).is_file()
    portable = load_file(str(checkpoint / "model.safetensors"))
    assert all(t.dtype == torch.bfloat16 for n, t in portable.items() if "w0_" in n)
    resumed = build(tmp_path / "resumed")
    resumed._load_from_checkpoint(checkpoint)
    resumed._load_optimizer_and_scheduler(checkpoint)
    for (name, left), (_, right) in zip(original.model.named_parameters(), resumed.model.named_parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=name)
    step(original)
    step(resumed)
    for (name, left), (_, right) in zip(original.model.named_parameters(), resumed.model.named_parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=name)
    for left, right in zip(original.optimizer.state.values(), resumed.optimizer.state.values()):
        for key in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    destination = tmp_path / "portable"
    original._save(destination)
    assert not (destination / TRAINING_MODEL_STATE_FILENAME).exists()
