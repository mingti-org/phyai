"""The OpenPI evidence observer preserves the production Trainer update."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import TrainingArguments

from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer
from tools.openpi import run_enactive_pi05_fsdp_trainer_lockstep as runner
from tools.openpi.lockstep_io import acknowledgement_path


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0, -3.0]))

    def forward(self, value):
        return {"loss": ((self.weight * value - 10.0) ** 2).mean()}


def test_lockstep_entrypoint_keeps_runtime_precision_axes(tmp_path, monkeypatch):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft import vla_trainer

    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        "runtime:\n  compute_precision: fp32\n  parameter_precision: fp32\n"
        "  optimizer_precision: fp32\n  reduction_precision: bf16\n  export_precision: fp16\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "lockstep", "--enactive-checkpoint", str(tmp_path / "checkpoint"),
        "--runtime-config", str(runtime), "--output-dir", str(output),
        "--exchange-dir", str(tmp_path / "exchange"), "--num-steps", "1",
        "--milestones", "1", "--expected-world-size", "1", "--global-batch-size", "1",
        "--expected-operators", json.dumps(
            {"mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()}
        ),
    ])
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
    model = TinyPolicy()
    model.config = SimpleNamespace(
        visual_memory={},
        operators={"mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()},
    )
    model.generator = SimpleNamespace(
        flow_model=SimpleNamespace(config=SimpleNamespace(training_attention_execution="joint"))
    )
    model.set_visual_memory_config = lambda value: None
    model.gradient_checkpointing_enable = lambda *args, **kwargs: None
    monkeypatch.setattr(LayerwiseModel, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(runner, "PARAMETER_NAMES", ("weight",))
    monkeypatch.setattr(runner, "_git", lambda *args: "test")
    monkeypatch.setattr(runner, "TrainingArguments", lambda **kwargs: TrainingArguments(use_cpu=True, **kwargs))
    captured = {}

    def capture_trainer(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            trainer_runtime_config=kwargs["trainer_runtime_config"],
            add_callback=lambda callback: None, train=lambda: None,
        )

    monkeypatch.setattr(vla_trainer, "VLACoTrainer", capture_trainer)
    runner.main()
    resolved = captured["trainer_runtime_config"]
    assert resolved.compute_precision == resolved.parameter_precision == resolved.optimizer_precision == "fp32"
    assert resolved.reduction_precision == "bf16"
    assert resolved.export_precision == "fp16"
    metadata = json.loads((output / "complete.json").read_text())
    assert metadata["training_attention_execution"] == "joint"
    assert metadata["reduction_precision"] == "bf16"
    assert metadata["export_precision"] == "fp16"
    assert metadata["parameter_precision_overrides"] == {}


def test_lockstep_observer_records_raw_gradients_updated_ema_and_ack_without_changing_training(tmp_path, monkeypatch):
    # Keep real snapshot/reconstruction code; substitute only the source name
    # mapping and the FSDP gather for this single-process CPU fixture.
    monkeypatch.setattr(runner, "PARAMETER_NAMES", ("weight",))
    monkeypatch.setattr(runner, "_canonical_parameters", lambda model: ({"weight": "weight"}, dict(model.named_parameters())))
    monkeypatch.setattr(runner, "_gather_snapshot", lambda snapshot, **kwargs: [snapshot])

    def train(name, observe):
        torch.manual_seed(17)
        output = tmp_path / name
        output.mkdir()
        exchange = output / "exchange"
        exchange.mkdir()
        trainer = VLACoTrainer(
            model=TinyPolicy(),
            args=TrainingArguments(
                output_dir=str(output), use_cpu=True, report_to=[], disable_tqdm=True,
                per_device_train_batch_size=1, max_steps=3, learning_rate=0.05,
                save_strategy="no", logging_strategy="no", max_grad_norm=1.0,
            ),
            train_dataset=[{"value": torch.tensor([3.0, 4.0])}] * 3,
            trainer_runtime_config=TrainerRuntimeConfig(parameter_ema_decay=0.9),
        )
        clips = []
        clip = trainer.accelerator.clip_grad_norm_

        def record_clip(parameters, *args, **kwargs):
            parameters = list(parameters)
            raw_gradient = trainer.model.weight.grad.detach().clone()
            norm = clip(parameters, *args, **kwargs)
            clips.append((raw_gradient, float(norm)))
            return norm

        trainer.accelerator.clip_grad_norm_ = record_clip
        if observe:
            trainer.add_callback(runner.LockstepObserver(
                trainer, milestones=[1, 3], global_shapes={"weight": (2,)},
                output_dir=output, exchange_dir=exchange,
            ))
        trainer.train()
        return trainer, clips, torch.get_rng_state().clone()

    baseline, baseline_clips, baseline_rng = train("baseline", False)
    observed, observed_clips, observed_rng = train("observed", True)
    assert len(baseline_clips) == len(observed_clips) == 3
    assert all(norm > 1 for _, norm in baseline_clips)
    for (expected_gradient, expected_norm), (actual_gradient, actual_norm) in zip(baseline_clips, observed_clips):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
        assert actual_norm == expected_norm
    torch.testing.assert_close(observed.model.weight, baseline.model.weight, rtol=0, atol=0)
    torch.testing.assert_close(observed._parameter_ema.shadow["weight"], baseline._parameter_ema.shadow["weight"], rtol=0, atol=0)
    assert torch.equal(baseline_rng, observed_rng)
    assert baseline.model.training == observed.model.training
    assert baseline.optimizer.state_dict()["param_groups"] == observed.optimizer.state_dict()["param_groups"]
    for index, state in baseline.optimizer.state_dict()["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(observed.optimizer.state_dict()["state"][index][key], value, rtol=0, atol=0)

    output = tmp_path / "observed"
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["update_step"] for row in metrics] == [1, 2, 3]
    assert not (output / "step-000002.npz").exists()
    for step, row in enumerate(metrics, 1):
        assert json.loads(acknowledgement_path(output / "exchange", step).read_text()) == row
        assert row["grad_norm"] == observed_clips[step - 1][1]
    for step in (1, 3):
        with np.load(output / f"step-{step:06d}.npz") as evidence:
            assert evidence["contract"].item() == "enactive.openpi.pi05.enactive-fsdp-lockstep-step.v1"
            np.testing.assert_array_equal(evidence["grad_0"], observed_clips[step - 1][0].numpy())
            np.testing.assert_array_equal(evidence["optimizer_update_0"], evidence["param_after_0"] - evidence["param_before_0"])
            assert evidence["grad_norm"].item() == observed_clips[step - 1][1]
            if step == 3:
                np.testing.assert_array_equal(evidence["param_after_0"], observed.model.weight.detach().numpy())
                np.testing.assert_array_equal(evidence["ema_0"], observed._parameter_ema.shadow["weight"].numpy())
