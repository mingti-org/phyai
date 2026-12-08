"""FLOPs bookkeeping equivalence without constructing a GPU Trainer."""
from unittest.mock import patch

import torch
from transformers import PretrainedConfig, PreTrainedModel

from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.runtime_config import TrainerRuntimeConfig


class TinyModel(PreTrainedModel):
    def __init__(self):
        super().__init__(PretrainedConfig())
        self.embed = torch.nn.Embedding(13, 4)
        self.linear = torch.nn.Linear(4, 4)
        self.frozen = torch.nn.Linear(4, 2).requires_grad_(False)
        self.tied = self.linear


def trainer_for(model):
    trainer = object.__new__(VLACoTrainer)
    trainer.model = model
    trainer._flops_parameter_count = None
    trainer._cuda_graph_training_step = None
    return trainer


def test_native_formula_and_cumulative_statistics_with_one_parameter_walk():
    model = TinyModel()
    trainer = trainer_for(model)
    batches = [{"input_ids": torch.zeros(shape, dtype=torch.long)}
               for shape in [(4, 11), (4, 3), (2, 17), (1, 1)]]
    expected = [model.floating_point_ops(batch) for batch in batches]
    with patch.object(model, "num_parameters", wraps=model.num_parameters) as count:
        actual = [trainer.floating_point_ops(batch) for batch in batches]
    assert actual == expected
    assert sum(actual) == sum(expected)
    count.assert_called_once_with(exclude_embeddings=True)


def test_custom_and_non_pretrained_estimators_are_unchanged():
    class CustomModel(TinyModel):
        def floating_point_ops(self, inputs):
            return inputs["input_ids"].numel() * 7
    batch = {"input_ids": torch.ones(2, 3, dtype=torch.long)}
    assert trainer_for(CustomModel()).floating_point_ops(batch) == 42
    assert trainer_for(torch.nn.Linear(2, 2)).floating_point_ops(batch) == 0


def test_new_train_invocation_recounts_after_model_structure_change(monkeypatch):
    from transformers import Trainer
    trainer = trainer_for(TinyModel())
    trainer.trainer_runtime_config = TrainerRuntimeConfig()
    batch = {"input_ids": torch.ones(2, 3, dtype=torch.long)}
    old = trainer.floating_point_ops(batch)
    trainer.model.extra = torch.nn.Linear(4, 5)
    monkeypatch.setattr(Trainer, "train", lambda self, *a, **kw: self.floating_point_ops(batch))
    assert trainer.train() == trainer.model.floating_point_ops(batch) > old
