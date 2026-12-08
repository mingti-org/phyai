from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import time

import pytest
import torch
from torch import nn

from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from enactive.modeling.models.layerwise.action_flow.policy_distillation import masked_velocity_distillation


@dataclass
class State:
    value: torch.Tensor

    def detached(self):
        return State(self.value.detach())


class ToyEpisodeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))
        self.w0 = nn.Parameter(torch.tensor(0.1))

    def initial_fast_state(self, batch_size, *, device):
        return State(self.w0.expand(batch_size).clone())

    def forward(self, action_input, memory_state, memory_active_mask, **kwargs):
        target = action_input["action"][:, 0, 0]
        if memory_state is None:
            memory_state = self.initial_fast_state(memory_active_mask.shape[0], device=memory_active_mask.device)
        new = torch.where(memory_active_mask, memory_state.value + self.weight, memory_state.value)
        loss = (new - target).square()
        return {"loss": loss.mean(), "loss_action": loss.mean(),
                "loss_action_per_sample": loss, "memory_state": State(new)}


def episode_batch(lengths, *, k=2, offset=0):
    t = max(lengths)
    mask = torch.arange(t)[None, :] < torch.tensor(lengths)[:, None]
    return {
        "sequence_steps": [
            {"action_input": {"action": torch.full((len(lengths), 1, 1), float(i + offset)),
                              "action_mask": torch.ones(len(lengths), 1, 1)}}
            for i in range(t)
        ],
        "step_mask": mask, "action_loss_mask": mask.clone(),
        "sequence_tbptt_segment_length": k, "compute_lm_loss": False,
    }


def run(model, batch, *, evaluate=False, action_weight=1.0):
    adapter = EpisodeSequenceBackwardAdapter(action_loss_weight=action_weight)
    fragments = []

    def forward(step):
        output = model(**step)
        return output["loss"], output

    if evaluate:
        return adapter.evaluate(model=model, inputs=batch, forward_step=forward)

    def backward(loss, *, final_fragment):
        fragments.append(final_fragment)
        loss.backward()

    output = adapter(model=model, inputs=batch, forward_step=forward, backward_fragment=backward)
    return output, fragments


@pytest.mark.parametrize("lengths,k,expected", [([2, 5], 2, 3), ([1, 2], 8, 1), ([2, 4], 2, 2)])
def test_episode_tail_and_inactive_rows(lengths, k, expected):
    model = ToyEpisodeModel()
    output, fragments = run(model, episode_batch(lengths, k=k))
    assert fragments == [False] * (expected - 1) + [True]
    assert output["sequence_valid_count"] == sum(lengths)
    torch.testing.assert_close(output["memory_state"].value, 0.1 + 0.25 * torch.tensor(lengths))
    assert model.weight.grad is not None and model.w0.grad is not None


def test_global_timestep_denominator_across_unequal_microbatches():
    combined = ToyEpisodeModel()
    split = ToyEpisodeModel()
    combined_out, _ = run(combined, episode_batch([2, 5]))
    loss_sum = 0
    for length in (2, 5):
        batch = episode_batch([length])
        batch["sequence_global_valid_count"] = 7
        out, _ = run(split, batch)
        loss_sum += out["sequence_loss_sum"]
    torch.testing.assert_close(loss_sum / 7, combined_out["loss"])
    for a, b in zip(combined.parameters(), split.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


def test_validation_carries_state_without_slow_gradients():
    model = ToyEpisodeModel().eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out = run(model, episode_batch([2, 5]), evaluate=True)
    assert out["sequence_valid_count"] == 7
    for name, parameter in model.named_parameters():
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before[name])


def test_distillation_valid_dimensions_and_teacher_isolation():
    student = torch.tensor([[[2., 100.]], [[4., 6.]]], requires_grad=True)
    teacher = torch.zeros_like(student, requires_grad=True)
    mask = torch.tensor([[[1., 0.]], [[1., 1.]]])
    losses = masked_velocity_distillation(student, teacher, mask)
    torch.testing.assert_close(losses, torch.tensor([4., 26.]))
    losses.sum().backward()
    assert teacher.grad is None
    assert student.grad[0, 0, 1] == 0


def test_teacher_forward_prepares_own_layout_and_filters_collator_metadata(tmp_path):
    from transformers import TrainingArguments
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from tools.ci.test_layerwise_generator_memory_checkpoint import (
        _tiny_action_flow_generator_memory, _tiny_b2_t2_sequence_batch,
    )

    config = _tiny_action_flow_generator_memory().to_dict()
    config.pop("generator_memory")
    config["generator_core"] = "action_flow"
    teacher = LayerwiseModel(ActionFlowConfig(**config)).requires_grad_(False)
    trainer = VLACoTrainer(
        model=ToyEpisodeModel(),
        args=TrainingArguments(output_dir=str(tmp_path), report_to=[], use_cpu=True),
    )
    batch = _tiny_b2_t2_sequence_batch()
    inputs = dict(batch["sequence_steps"][0])
    inputs.update(understander_image_metadata=object(), lm_valid_token_count_cpu=torch.tensor(7))
    seen = []
    handle = teacher.register_forward_pre_hook(lambda module, args, kwargs: seen.append(kwargs), with_kwargs=True)
    try:
        output = trainer._episode_teacher_forward(
            teacher, inputs, noise=batch["sequence_noise"][:, 0], time=batch["sequence_time"][:, 0],
        )
    finally:
        handle.remove()
    assert "understander_image_metadata" not in seen[0]
    assert "lm_valid_token_count_cpu" not in seen[0]
    assert "position_ids" in seen[0]
    assert "position_ids" not in inputs
    assert not teacher.training
    assert all(p.grad is None for p in teacher.parameters())
    assert output["pred_velocity"].shape == batch["sequence_noise"][:, 0].shape
    assert torch.isfinite(output["pred_velocity"]).all()
    assert not output["pred_velocity"].requires_grad


def _ddp_worker(rank, rendezvous, output_dir):
    import os
    from contextlib import nullcontext
    from torch.nn.parallel import DistributedDataParallel
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from transformers import TrainingArguments

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29671")
    torch.set_num_threads(1)
    (Path(output_dir) / f"ready-{rank}").touch()
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45),
    )
    try:
        model = ToyEpisodeModel()
        trainer = VLACoTrainer(
            model=model, training_step_adapter=EpisodeSequenceBackwardAdapter(),
            args=TrainingArguments(
                output_dir=str(Path(output_dir) / f"trainer-{rank}"), report_to=[], use_cpu=True,
                gradient_accumulation_steps=2, ddp_find_unused_parameters=True,
            ),
            model_forward_kwargs={"compute_lm_loss": False},
        )
        assert trainer.args.ddp_find_unused_parameters is False
        wrapped = trainer.accelerator.prepare_model(trainer._wrap_model(model, training=True))
        assert isinstance(wrapped, DistributedDataParallel)
        assert wrapped.find_unused_parameters is False
        assert trainer.accelerator.num_processes == 2
        trainer.current_gradient_accumulation_steps = 2
        local_batches = []
        # Two microbatches, different local T and fragment counts on each rank.
        for lengths in ((2, 5), (3, 1)):
            batch = episode_batch([lengths[rank]])
            local_t = len(batch["sequence_steps"])
            batch["sequence_noise"] = torch.zeros(1, local_t, 1, 1)
            batch["sequence_time"] = torch.zeros(1, local_t)
            local_batches.append(batch)
        batches, count = trainer.get_batch_samples(iter(local_batches), 2, torch.device("cpu"))
        assert count is None
        assert all(batch["sequence_global_valid_count"] == 11 for batch in batches)
        for index, batch in enumerate(batches):
            # Match a real GA window's unsynchronized first microbatch.
            sync_context = wrapped.no_sync() if index == 0 else nullcontext()
            with sync_context:
                trainer.training_step(wrapped, batch)
        torch.save({k: v.grad for k, v in model.named_parameters()}, Path(output_dir) / f"{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


def _run_two_gloo_ranks(worker, tmp_path):
    import torch.multiprocessing as mp

    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    processes = mp.spawn(worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2, join=False)
    # Fresh spawned interpreters import Torch and Transformers before joining Gloo.
    startup_deadline = time.monotonic() + 180
    schedule_deadline = None
    try:
        while not processes.join(timeout=1):
            now = time.monotonic()
            if schedule_deadline is None:
                if all((tmp_path / f"ready-{rank}").exists() for rank in range(2)):
                    schedule_deadline = now + 45
                elif now > startup_deadline:
                    pytest.fail("Gloo workers timed out during import/startup")
            elif now > schedule_deadline:
                pytest.fail("DDP episode collective schedule timed out")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
                process.join()


def test_real_ddp_unequal_episodes_and_accumulation(tmp_path):
    _run_two_gloo_ranks(_ddp_worker, tmp_path)
    reference = ToyEpisodeModel()
    for lengths in ([2, 5], [3, 1]):
        batch = episode_batch(lengths)
        batch["sequence_global_valid_count"] = 11
        run(reference, batch)
    for rank in range(2):
        gradients = torch.load(tmp_path / f"{rank}.pt", weights_only=True)
        for name, parameter in reference.named_parameters():
            torch.testing.assert_close(gradients[name], parameter.grad)


@pytest.mark.parametrize("action_weight", [1.0, 0.7])
def test_trainer_update_count_and_backward_match_reference(tmp_path, monkeypatch, action_weight):
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from enactive.training.sft.runtime_config import LossRuntimeConfig

    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    model = ToyEpisodeModel()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(tmp_path), report_to=[], use_cpu=True,
                               gradient_accumulation_steps=2),
        training_step_adapter=EpisodeSequenceBackwardAdapter(action_loss_weight=action_weight),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=action_weight, language_loss_weight=0.0, reweight_action_loss=True,
        ),
        model_forward_kwargs={"compute_lm_loss": False},
    )
    trainer.current_gradient_accumulation_steps = 2
    batches, count = trainer.get_batch_samples(
        iter([episode_batch([2]), episode_batch([5])]), 2, torch.device("cpu"),
    )
    assert count is None
    assert [batch["sequence_global_valid_count"] for batch in batches] == [7, 7]
    reported = []
    for batch in batches:
        reported.append(trainer.training_step(model, batch))
    reference = ToyEpisodeModel()
    expected, _ = run(reference, episode_batch([2, 5]), action_weight=action_weight)
    torch.testing.assert_close(sum(reported), expected["loss"])
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


def test_trainer_sequence_prediction_and_eval_weighting(tmp_path, monkeypatch):
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer

    monkeypatch.setenv("ENACTIVE_TRAIN_DIAGNOSTICS", "0")
    model = ToyEpisodeModel()
    trainer = VLACoTrainer(
        model=model, args=TrainingArguments(output_dir=str(tmp_path), report_to=[], use_cpu=True),
        training_step_adapter=EpisodeSequenceBackwardAdapter(),
        model_forward_kwargs={"compute_lm_loss": False},
    )
    trainer._episode_eval_totals = torch.zeros(4, dtype=torch.float64)
    for length in (2, 5):
        loss, prediction, labels = trainer.prediction_step(model, episode_batch([length]), True)
        assert loss.ndim == 0 and prediction is None and labels is None
    expected = run(ToyEpisodeModel(), episode_batch([2, 5]), evaluate=True)
    torch.testing.assert_close(
        (trainer._episode_eval_totals[0] / trainer._episode_eval_totals[3]).float(), expected["loss"],
    )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_non_ttt_trainer_keeps_requested_unused_detection(tmp_path):
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer
    trainer = VLACoTrainer(
        model=ToyEpisodeModel(), args=TrainingArguments(
            output_dir=str(tmp_path), report_to=[], use_cpu=True, ddp_find_unused_parameters=True,
        ),
    )
    assert trainer.args.ddp_find_unused_parameters is True


def _eval_ddp_worker(rank, rendezvous, output_dir):
    import os
    from torch.utils.data import DataLoader
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29671")
    torch.set_num_threads(1)
    (Path(output_dir) / f"ready-{rank}").touch()
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45),
    )
    try:
        trainer = VLACoTrainer(
            model=ToyEpisodeModel(),
            args=TrainingArguments(output_dir=str(Path(output_dir) / str(rank)),
                                   report_to=[], use_cpu=True),
            training_step_adapter=EpisodeSequenceBackwardAdapter(),
            model_forward_kwargs={"compute_lm_loss": False},
        )
        assert trainer.accelerator.num_processes == 2
        loader = trainer.accelerator.prepare_data_loader(DataLoader(
            [episode_batch([length]) for length in (2, 5, 3)],
            batch_size=1, collate_fn=lambda rows: rows[0],
        ))
        trainer._episode_eval_totals = torch.zeros(4, dtype=torch.float64)
        for batch in loader:
            trainer.prediction_step(trainer.model, batch, True)
        torch.save(trainer._episode_eval_totals, Path(output_dir) / f"eval-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


def test_native_accelerate_eval_deduplicates_episode_tail(tmp_path):
    _run_two_gloo_ranks(_eval_ddp_worker, tmp_path)
    reference = run(ToyEpisodeModel(), episode_batch([2, 5, 3]), evaluate=True)
    for rank in range(2):
        totals = torch.load(tmp_path / f"eval-{rank}.pt", weights_only=True)
        assert totals[3] == 10  # The sampler duplicated episode 0; it must not count twice.
        torch.testing.assert_close((totals[0] / totals[3]).float(), reference["loss"])
