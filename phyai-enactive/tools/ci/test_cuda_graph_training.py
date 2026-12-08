"""Exercise rank agreement for the Trainer's CUDA Graph dispatch on CPU."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import Trainer

from enactive.training.sft.runtime_config import LossRuntimeConfig, TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


def _graph_dispatch_worker(rank: int, root: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{Path(root) / 'rendezvous'}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _exercise_graph_dispatch(rank)
    finally:
        dist.destroy_process_group()


def _exercise_graph_dispatch(rank: int) -> None:
    phases = []
    trainer = object.__new__(VLACoTrainer)
    trainer.trainer_runtime_config = TrainerRuntimeConfig(cuda_graph_prefix_length=8)
    trainer.loss_runtime_config = LossRuntimeConfig()
    trainer.gradient_router = None
    trainer._train_batch_size = 2
    trainer._cuda_graph_training_step = None
    trainer._cuda_graph_admission_group = None
    trainer._last_forward_context = None
    trainer.current_metrics = {}
    trainer.state = SimpleNamespace(global_step=0)
    trainer.accelerator = SimpleNamespace(gradient_state=SimpleNamespace(end_of_dataloader=False))
    trainer._training_diagnostics = SimpleNamespace(needs_layer_forward=lambda step: False)
    trainer._profile_step_enabled = lambda: rank == 0 and trainer.state.global_step == 1
    trainer._record_step_outputs = lambda *args: None
    trainer._notify_training_observers = lambda *args, **kwargs: None
    trainer._write_step_profile = lambda *args: None
    trainer._explicit_train_dataloader = DataLoader(
        [{"input_ids": torch.tensor([index])} for index in range(8 - rank)], batch_size=2,
    )

    def close():
        phases.append("close")

    def graph_step(model, inputs, num_items_in_batch):
        phases.append("graph")
        trainer._cuda_graph_training_step = SimpleNamespace(close=close)
        return inputs, {}, torch.zeros(())

    def eager_step(self, model, inputs, num_items_in_batch):
        assert self._cuda_graph_training_step is None
        phases.append("eager")
        return torch.zeros(())

    def train_epoch(self, **kwargs):
        model = torch.nn.Linear(1, 1)
        batches = list(self.get_train_dataloader())
        for inputs in (*batches, batches[0]):
            self.training_step(model, inputs)
            self.state.global_step += 1

    trainer._run_cuda_graph_training_step = graph_step
    with patch.object(Trainer, "training_step", eager_step), patch.object(Trainer, "train", train_epoch):
        trainer.train()
    assert phases == ["graph", "close", "eager", "graph", "close", "eager", "graph", "close"], (rank, phases)
    assert trainer._cuda_graph_admission_group is None


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires CPU distributed support")
def test_graph_dispatch_agrees_on_rank_local_profile_and_short_tail(tmp_path):
    torch.multiprocessing.spawn(_graph_dispatch_worker, args=(str(tmp_path),), nprocs=2)
