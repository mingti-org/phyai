"""CI contracts for model training entrypoints."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import TrainingArguments

from cli.core.model_scaffold import create_model_scaffold
from enactive.modeling.models.tiny import EnactiveTiny, EnactiveTinyConfig
from enactive.training.sft.model_wiring import build_understander_action_gradient_router
from enactive.training.sft.runtime_config import LossRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tiny_model_forward_computes_a_trainable_loss() -> None:
    model = EnactiveTiny(EnactiveTinyConfig())
    batch = {
        "state": torch.zeros(1, 4),
        "goal": torch.ones(1, 4),
        "actions": torch.zeros(1, 4, 4),
    }

    outputs = model(**batch)
    loss = outputs["loss"]
    loss.backward()

    assert outputs["action_pred"].shape == (1, 4, 4)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_vla_trainer_uses_forward_contract_and_preserves_model_aux_loss(tmp_path: Path) -> None:
    class ComponentLossModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.received_scale = None

        def forward(self, value: torch.Tensor, *, scale: float = 1.0):
            self.received_scale = scale
            loss_action = (self.weight * value).mean()
            loss_model_aux = self.weight.square()
            return {
                "loss": loss_action + loss_model_aux,
                "loss_action": loss_action,
                "loss_model_aux": loss_model_aux,
            }

    model = ComponentLossModel()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=tmp_path, report_to=[], use_cpu=True),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=3.0,
            reweight_action_loss=True,
        ),
        model_forward_kwargs={"scale": 2.0},
        filter_forward_inputs=True,
    )

    loss, outputs = trainer.compute_loss(
        model,
        {"value": torch.tensor([2.0]), "trainer_only_metadata": "ignored"},
        return_outputs=True,
    )

    assert model.received_scale == 2.0
    assert outputs["loss_model_aux"].item() == 1.0
    assert loss.item() == 7.0  # 3 * action(2) + model-owned aux(1)


def test_vla_trainer_reweights_action_and_language_without_losing_aux_loss(tmp_path: Path) -> None:
    class MultiObjectiveModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, value: torch.Tensor, **kwargs):
            del kwargs
            loss_action = (self.weight * value).mean()
            loss_lm = self.weight.square() * 3.0
            loss_aux = self.weight.square() * 5.0
            return {
                "loss": loss_action + loss_lm + loss_aux,
                "loss_action": loss_action,
                "loss_lm": loss_lm,
                "loss_lm_sum": loss_lm,
                "lm_valid_token_count": torch.tensor(1),
                "loss_aux": loss_aux,
            }

        @staticmethod
        def count_lm_valid_tokens(batch):
            del batch
            return torch.tensor(1)

    model = MultiObjectiveModel()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=tmp_path, report_to=[], use_cpu=True),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=0.0,
            language_loss_weight=2.0,
            reweight_action_loss=True,
        ),
        model_forward_kwargs={"compute_lm_loss": True},
    )

    loss = trainer.compute_loss(
        model,
        {"value": torch.tensor([2.0])},
        num_items_in_batch=torch.tensor(1),
    )

    assert loss.item() == 11.0  # action(2)*0 + language(3)*2 + aux(5)


def test_vla_trainer_runs_standard_forward_backward_and_optimizer_step(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")

    class OneBatchDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            del index
            return {"value": torch.tensor([2.0])}

    class StandardModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
            loss = (self.weight * value).square().mean()
            return {"loss": loss, "loss_model_aux": loss / 2}

    model = StandardModel()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(use_cpu=True,
            output_dir=tmp_path,
            report_to=[],
            max_steps=1,
            per_device_train_batch_size=1,
            disable_tqdm=True,
        ),
        train_dataset=OneBatchDataset(),
    )

    result = trainer.train()

    assert result.global_step == 1
    assert model.weight.item() < 1.0
    assert trainer.current_metrics["loss_model_aux"].item() == 2.0


def test_vla_trainer_uses_explicit_loader_without_batch_wrapper(tmp_path: Path) -> None:
    model = EnactiveTiny(EnactiveTinyConfig())
    loader = torch.utils.data.DataLoader([{"value": torch.tensor([1.0])}])
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(use_cpu=True, output_dir=tmp_path, report_to=[]),
        train_dataloader=loader,
    )

    assert trainer.get_train_dataloader() is loader
    batch = next(iter(trainer.get_train_dataloader()))
    assert tuple(batch) == ("value",)
    assert torch.equal(batch["value"], torch.tensor([[1.0]]))


def test_vla_trainer_routes_only_action_gradient_away_from_understander(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")

    class RoutedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.understander = torch.nn.Linear(1, 1, bias=False)
            self.generator_scale = torch.nn.Parameter(torch.tensor(1.0))
            torch.nn.init.ones_(self.understander.weight)

        def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
            condition = self.understander(value)
            loss_action = (self.generator_scale * condition).mean()
            loss_model_aux = condition.square().mean()
            return {
                "loss": loss_action + loss_model_aux,
                "loss_action": loss_action,
                "loss_model_aux": loss_model_aux,
            }

    model = RoutedModel()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(use_cpu=True, output_dir=tmp_path, report_to=[]),
        gradient_router=build_understander_action_gradient_router(
            model,
            last_n_layers=0,
        ),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=3.0,
            reweight_action_loss=True,
        ),
    )

    loss = trainer.training_step(model, {"value": torch.tensor([[2.0]])})

    assert loss.item() == 10.0  # 3 * action(2) + aux(4)
    assert model.understander.weight.grad.item() == 8.0  # aux only
    assert model.generator_scale.grad.item() == 6.0  # weighted action only


def test_vla_trainer_checkpoint_resumes_with_standard_trainer_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")

    class TwoBatchDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            return {"value": torch.tensor([2.0 + index])}

    class ResumeModel(torch.nn.Module):
        def __init__(self, weight: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(weight))

        def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"loss": (self.weight * value).square().mean()}

    first_model = ResumeModel(1.0)
    first_trainer = VLACoTrainer(
        model=first_model,
        args=TrainingArguments(use_cpu=True,
            output_dir=tmp_path,
            report_to=[],
            max_steps=1,
            per_device_train_batch_size=1,
            disable_tqdm=True,
            save_strategy="steps",
            save_steps=1,
        ),
        train_dataset=TwoBatchDataset(),
    )
    assert first_trainer.train().global_step == 1
    checkpoint = tmp_path / "checkpoint-1"
    assert (checkpoint / "optimizer.pt").is_file()
    assert (checkpoint / "trainer_state.json").is_file()
    # This plain-module Trainer fixture has no policy metadata writer. Record
    # its actual precision facts before exercising the resume boundary.
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps({"runtime": {
        "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32",
        "parameter_precision": "fp32",
        "optimizer_precision": "fp32",
    }}))

    resumed_model = ResumeModel(9.0)
    resumed_trainer = VLACoTrainer(
        model=resumed_model,
        args=TrainingArguments(use_cpu=True,
            output_dir=tmp_path,
            report_to=[],
            max_steps=2,
            per_device_train_batch_size=1,
            disable_tqdm=True,
            save_strategy="no",
            save_steps=1,
        ),
        train_dataset=TwoBatchDataset(),
    )

    result = resumed_trainer.train(resume_from_checkpoint=checkpoint)

    assert result.global_step == 2
    assert resumed_model.weight.item() < 2.0  # model state was restored, not left at 9.0


def test_train_builder_instantiates_one_concrete_trainer() -> None:
    source = (REPO_ROOT / "enactive" / "training" / "sft" / "train_builder.py").read_text(encoding="utf-8")

    assert source.count("VLACoTrainer(") == 1
    assert source.count("_create_vla_trainer(") == 3  # definition + both model-wiring sessions


def test_concrete_trainer_does_not_inspect_model_family_components() -> None:
    source = (REPO_ROOT / "enactive" / "training" / "sft" / "vla_trainer.py").read_text(encoding="utf-8")

    assert "model_type" not in source
    assert ".understander" not in source
    assert "latent_token_ids" not in source


def test_model_scaffold_generates_only_the_forward_training_contract(tmp_path) -> None:
    result = create_model_scaffold(tmp_path, "contract_probe")
    model_path = next(path for path in result.paths if path.name == "model.py")
    source = model_path.read_text(encoding="utf-8")

    compile(source, str(model_path), "exec")
    assert "def forward(" in source
    assert "compute_training_losses" not in source


def test_removed_model_template_vocabulary_does_not_return() -> None:
    roots = (
        REPO_ROOT / "enactive" / "modeling" / "models",
        REPO_ROOT / "enactive" / "training" / "sft",
        REPO_ROOT / "cli",
        REPO_ROOT / "scripts" / "configs",
        REPO_ROOT / "docs" / "architecture" / "models",
        REPO_ROOT / "docs" / "development",
        REPO_ROOT / "agents" / "skills" / "enactive-cli",
    )
    patterns = {
        "legacy model kind": re.compile(r"\b" + "direct" + r"[-_ ]" + "model" + r"\b", re.IGNORECASE),
        "legacy execution template": re.compile(r"\b" + "two" + r"[-_ ]" + "stage" + r"\b", re.IGNORECASE),
        "legacy architecture label": re.compile(r"\b" + "direct" + r"[ ]" + "architecture" + r"\b", re.IGNORECASE),
        "legacy numbered model phase": re.compile(r"\bis_" + "stage" + r"[12]\b", re.IGNORECASE),
    }
    violations: list[str] = []
    for root in roots:
        for path in sorted(p for p in root.rglob("*") if p.suffix in {".py", ".md", ".yaml", ".yml"}):
            source = path.read_text(encoding="utf-8")
            for label, pattern in patterns.items():
                if pattern.search(source):
                    violations.append(f"{path.relative_to(REPO_ROOT)}: {label}")

    assert not violations, "\n".join(violations)
