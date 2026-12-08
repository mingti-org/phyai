"""Upstream routing migration and native PPO/GRPO update contracts."""

import asyncio
import base64
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict, deque
from contextlib import nullcontext
from datetime import timedelta
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.distributed.checkpoint import CheckpointException, FileSystemReader, FileSystemWriter

pytest.importorskip("rlinf")

from enactive.training.rl.rlinf.runtime import EnactiveOnPolicyActor, EnactiveChunkedEnvWorker, EnactiveRolloutWorker
from enactive.training.rl.rlinf.runners import EnactiveEmbodiedRunner
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.scheduler import Worker
from rlinf.data.schema.embodied_types import PolicyOutput, ChunkStepResult
from rlinf.data.schema.embodied_trajectory_builder import EmbodiedTrajectoryBuilder
from rlinf.utils.utils import get_rng_state, set_rng_state


class TinyLogprobPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, forward_inputs, **kwargs):
        x = forward_inputs["x"]
        return {
            "logprobs": x * self.weight,
            "values": x.mean(-1) * self.weight,
            "entropy": torch.ones_like(x) * self.weight,
        }


@pytest.mark.parametrize("adv_type,loss_type", [("grpo", "actor"), ("gae", "actor_critic")])
def test_native_on_policy_micro_update_and_optimizer_resume(tmp_path, monkeypatch, adv_type, loss_type):
    worker = object.__new__(EnactiveOnPolicyActor)
    worker.cfg = OmegaConf.create(
        {
            "algorithm": {
                "adv_type": adv_type,
                "loss_type": loss_type,
                "logprob_type": "action_level",
                "reward_type": "action_level",
                "entropy_type": "action_level",
                "clip_ratio_high": 0.2,
                "clip_ratio_low": 0.2,
                "value_clip": 0.2,
                "huber_delta": 10.0,
                "entropy_bonus": 0.0,
                "kl_beta": 0.0,
            },
            "actor": {"model": {"action_dim": 2}},
            "env": {"train": {"max_episode_steps": 6}},
            "runner": {"task_type": "embodied"},
        }
    )
    worker.model = TinyLogprobPolicy()
    worker.device = "cpu"
    worker.amp_context = nullcontext()
    worker.before_micro_batch = lambda *args, **kwargs: nullcontext()
    worker.gradient_accumulation = 1
    worker.optimizer_steps = worker.critic_warmup_steps = 0
    worker.grad_scaler = SimpleNamespace(scale=lambda loss: loss)
    monkeypatch.setattr(Worker, "torch_platform", SimpleNamespace(current_device=lambda: "cpu"))
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 1.0], [4.0, 3.0]]])
    batch = {
        "forward_inputs": {"x": x},
        "prev_logprobs": x * 0.1,
        "advantages": torch.ones(2, 2),
        "returns": torch.ones(2, 2),
        "prev_values": x.mean(-1) * 0.1,
        "loss_mask": torch.ones(2, 2, dtype=torch.bool),
        "loss_mask_sum": torch.ones(2, 2) * 4,
    }
    optimizer = torch.optim.Adam(worker.model.parameters(), lr=0.001)
    worker.train_micro_batch(batch, defaultdict(list), is_last=True)
    assert worker.model.weight.grad is not None and torch.isfinite(worker.model.weight.grad)
    optimizer.step()
    assert worker.model.weight.item() != pytest.approx(0.1)
    path = tmp_path / "optimizer.pt"
    torch.save({"model": worker.model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    restored = TinyLogprobPolicy()
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state["model"])
    restored_optimizer.load_state_dict(state["optimizer"])
    torch.testing.assert_close(restored.weight, worker.model.weight, rtol=0, atol=0)
    uninterrupted = worker.model
    next_batch = {**batch, "advantages": -batch["advantages"], "returns": -batch["returns"]}
    for model, next_optimizer in ((uninterrupted, optimizer), (restored, restored_optimizer)):
        worker.model = model
        next_optimizer.zero_grad(set_to_none=True)
        worker.train_micro_batch(next_batch, defaultdict(list), is_last=True)
        next_optimizer.step()
    torch.testing.assert_close(restored.weight, uninterrupted.weight, rtol=0, atol=0)
    torch.testing.assert_close(restored_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)


class TinyWarmupPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Linear(2, 2).requires_grad_(False)
        self.policy_model = torch.nn.Linear(2, 2)
        self.value_head = torch.nn.Linear(2, 1)

    def forward(self, inputs):
        return self.value_head(self.policy_model(self.frozen(inputs)))


def _use_cpu_worker_platform(monkeypatch, rank):
    device = torch.device("cpu")
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            set_device=torch.cpu.set_device,
            current_device=lambda: device,
            is_available=lambda: False,
            synchronize=torch.cpu.synchronize,
            ipc_collect=lambda: None,
            empty_cache=lambda: None,
        ),
    )


def _build_cpu_gloo_actor(warmup_steps, *, scaler=False, add_value_head=True, model_factory=None):
    from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

    actor = object.__new__(EnactiveOnPolicyActor)
    cfg = OmegaConf.create(
        {
            "model": {"precision": "fp32", "add_value_head": add_value_head},
            "optim": {
                "lr": 0.003,
                "value_lr": 0.002,
                "adam_beta1": 0.88,
                "adam_beta2": 0.97,
                "clip_grad": 1.0,
                "critic_warmup_steps": warmup_steps,
                "lr_scheduler": "cosine",
                "total_training_steps": 10,
            },
            "fsdp_config": {
                "strategy": "fsdp",
                "sharding_strategy": "no_shard",
                "amp_autocast": {"enabled": False},
                "grad_scaler": {"enabled": scaler},
            },
        }
    )
    FSDPModelManager.__init__(
        actor, cfg, world_size=torch.distributed.get_world_size(), rank=torch.distributed.get_rank()
    )
    if model_factory is None:
        model_factory = TinyWarmupPolicy if add_value_head else lambda: torch.nn.Linear(2, 1)
    actor.model_provider_func = model_factory
    actor._strategy.wrap_model = lambda model, device_mesh: FullyShardedDataParallel(
        model, device_id=torch.device("cpu"), device_mesh=device_mesh, use_orig_params=True,
        sharding_strategy=ShardingStrategy.NO_SHARD,
    )
    if scaler:
        actor.build_grad_scaler = lambda enabled: ShardedGradScaler(
            device="cpu", enabled=enabled, init_scale=16.0, growth_interval=2,
            process_group=torch.distributed.group.WORLD,
        )
    actor.setup_model_and_optimizer()
    return actor


@pytest.fixture
def cpu_gloo_actor(tmp_path, monkeypatch):
    _use_cpu_worker_platform(monkeypatch, rank=0)
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1,
        timeout=timedelta(seconds=30),
    )
    rng = get_rng_state()
    try:
        yield _build_cpu_gloo_actor
    finally:
        set_rng_state(rng)
        torch.distributed.destroy_process_group()


def _native_actor_attempt(actor, *, skip=False):
    actor.optimizer.zero_grad(set_to_none=True)
    inputs = torch.ones(3, 2) if skip else torch.randn(3, 2)
    loss = actor.model(inputs).square().mean()
    actor.grad_scaler.scale(loss).backward()
    if skip:
        actor.model.module.value_head.bias.grad.fill_(torch.inf)
    grad_norm, _ = actor.optimizer_step()
    return loss.detach(), grad_norm


def _finish_native_actor_round(actor):
    actor.lr_scheduler.step()
    actor.optimizer.zero_grad(set_to_none=True)


def _assert_native_actor_state_matches(actual, expected):
    def parameter_layout(actor):
        named = list(actor.model.module.named_parameters())
        names_by_id = {id(param): name for name, param in named}
        return (
            {name: param.requires_grad for name, param in named},
            [[names_by_id[id(param)] for param in group["params"]] for group in actor.optimizer.param_groups],
        )

    assert parameter_layout(actual) == parameter_layout(expected)
    torch.testing.assert_close(actual.model.state_dict(), expected.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(actual.optimizer.state_dict(), expected.optimizer.state_dict(), rtol=0, atol=0)
    assert actual.lr_scheduler.state_dict() == expected.lr_scheduler.state_dict()
    assert actual.lr_scheduler.optimizer is actual.optimizer
    assert actual.grad_scaler.state_dict() == expected.grad_scaler.state_dict()


@pytest.mark.parametrize(
    "warmup_steps,rounds", [(0, 1), (2, 1), (2, 2)], ids=["no-warmup", "boundary", "after"]
)
def test_native_on_policy_dcp_resume_restores_both_adamw_groups(tmp_path, cpu_gloo_actor, warmup_steps, rounds):
    torch.manual_seed(41)
    uninterrupted = cpu_gloo_actor(warmup_steps)
    for _ in range(rounds):
        for _ in range(2):
            _native_actor_attempt(uninterrupted)
        _finish_native_actor_round(uninterrupted)
    assert uninterrupted.optimizer_steps == 2 * rounds
    assert uninterrupted.critic_warmup_steps == 0
    assert len(uninterrupted.optimizer.param_groups) == 2
    assert isinstance(uninterrupted.optimizer, torch.optim.AdamW)
    for group in uninterrupted.optimizer.param_groups:
        for param in group["params"]:
            state = uninterrupted.optimizer.state[param]
            assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
            assert state["step"].item() == 2 * rounds - warmup_steps
    path = tmp_path / f"global_step_{rounds}" / "actor"
    FSDPModelManager.save_checkpoint(uninterrupted, str(path), rounds)
    rng = torch.get_rng_state()

    resumed = cpu_gloo_actor(warmup_steps)
    if warmup_steps:
        assert len(resumed.optimizer.param_groups) == 1
        resumed.offload_param_and_grad()
        resumed.offload_optimizer()
    resumed.load_checkpoint(str(path / "dcp_checkpoint" if rounds == 2 else path))

    assert resumed.critic_warmup_steps == 0
    assert not resumed.is_weight_offloaded and not resumed.is_optimizer_offloaded
    _assert_native_actor_state_matches(resumed, uninterrupted)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    expected_loss = _native_actor_attempt(uninterrupted)
    _finish_native_actor_round(uninterrupted)
    torch.set_rng_state(rng)
    torch.testing.assert_close(_native_actor_attempt(resumed), expected_loss, rtol=0, atol=0)
    _finish_native_actor_round(resumed)
    _assert_native_actor_state_matches(resumed, uninterrupted)

    if warmup_steps:
        assert resumed.optimizer_steps == 1
        new_path = tmp_path / "after_legacy_resume" / "actor"
        resumed.save_checkpoint(str(new_path), rounds + 1)
        reloaded = cpu_gloo_actor(warmup_steps)
        reloaded.load_checkpoint(str(new_path))
        assert reloaded.optimizer_steps == 1
        assert reloaded.critic_warmup_steps == 0
        _assert_native_actor_state_matches(reloaded, resumed)


def test_native_on_policy_dcp_still_accepts_legacy_actor_only_group(tmp_path, cpu_gloo_actor):
    actor = cpu_gloo_actor(0, add_value_head=False)
    _native_actor_attempt(actor)
    _finish_native_actor_round(actor)
    assert len(actor.optimizer.param_groups) == 1
    path = tmp_path / "actor"
    FSDPModelManager.save_checkpoint(actor, str(path), 1)
    resumed = cpu_gloo_actor(0, add_value_head=False)
    resumed.load_checkpoint(str(path))
    _assert_native_actor_state_matches(resumed, actor)


def test_native_on_policy_dcp_cannot_count_skipped_warmup_attempts(tmp_path, cpu_gloo_actor):
    torch.manual_seed(45)
    initial_rng = get_rng_state()
    runs = []
    paths = []
    for skip in (False, True):
        set_rng_state(initial_rng)
        actor = cpu_gloo_actor(3)
        _native_actor_attempt(actor)
        if skip:
            _native_actor_attempt(actor, skip=True)
        _finish_native_actor_round(actor)
        path = tmp_path / f"attempts_{actor.optimizer_steps}" / "global_step_1" / "actor"
        FSDPModelManager.save_checkpoint(actor, str(path), 1)
        runs.append(actor)
        paths.append(path)

    one_attempt, two_attempts = runs
    _assert_native_actor_state_matches(one_attempt, two_attempts)
    assert [actor.optimizer_steps for actor in runs] == [1, 2]
    assert [len(actor.optimizer.param_groups) for actor in runs] == [1, 1]

    readbacks = []
    for path in paths:
        native_reader = cpu_gloo_actor(3)
        FSDPModelManager.load_checkpoint(native_reader, str(path))
        readbacks.append((native_reader, torch.get_rng_state()))
    (first_reader, first_rng), (second_reader, second_rng) = readbacks
    _assert_native_actor_state_matches(first_reader, second_reader)
    torch.testing.assert_close(first_rng, second_rng, rtol=0, atol=0)

    for actor in runs:
        torch.set_rng_state(first_rng)
        _native_actor_attempt(actor)
    assert [actor.critic_warmup_steps for actor in runs] == [3, 0]

    for path in paths:
        for warmup_steps in (3, 0):
            resumed = cpu_gloo_actor(warmup_steps)
            with pytest.raises(ValueError, match="optimizer step attempts"):
                resumed.load_checkpoint(str(path))


@pytest.mark.parametrize("attempts", [2, 3, 4], ids=["before", "boundary", "after"])
def test_native_on_policy_dcp_resumes_versioned_warmup_after_grad_scaler_skip(tmp_path, cpu_gloo_actor, attempts):
    torch.manual_seed(46)
    uninterrupted = cpu_gloo_actor(3, scaler=True)
    _native_actor_attempt(uninterrupted)
    loss_and_norm = _native_actor_attempt(uninterrupted, skip=True)
    assert not torch.isfinite(torch.as_tensor(loss_and_norm[1]))
    assert uninterrupted.grad_scaler.get_scale() == 8.0
    assert uninterrupted.optimizer_steps == 2
    assert all(state["step"].item() == 1 for state in uninterrupted.optimizer.state.values())
    _finish_native_actor_round(uninterrupted)
    for _ in range(attempts - 2):
        _native_actor_attempt(uninterrupted)
        _finish_native_actor_round(uninterrupted)

    saved_phase = 3 if attempts == 2 else 0
    assert uninterrupted.critic_warmup_steps == saved_phase
    assert len(uninterrupted.optimizer.param_groups) == (1 if attempts == 2 else 2)
    path = tmp_path / f"global_step_{attempts - 1}" / "actor"
    uninterrupted.save_checkpoint(str(path), attempts - 1)
    rng = torch.get_rng_state()

    if attempts == 2:
        native_reader = cpu_gloo_actor(3, scaler=True)
        FSDPModelManager.load_checkpoint(native_reader, str(path))
        assert native_reader.lr_scheduler.state_dict() == uninterrupted.lr_scheduler.state_dict()
        torch.testing.assert_close(
            native_reader.optimizer.state_dict(), uninterrupted.optimizer.state_dict(), rtol=0, atol=0
        )
        for different_threshold in (0, 4):
            mismatched = cpu_gloo_actor(different_threshold, scaler=True)
            with pytest.raises(ValueError, match="threshold differs"):
                mismatched.load_checkpoint(str(path))

    if attempts == 3:
        legacy_path = tmp_path / "legacy_after_warmup" / "actor"
        FSDPModelManager.save_checkpoint(uninterrupted, str(legacy_path), attempts - 1)
        legacy_reader = cpu_gloo_actor(3, scaler=True)
        with pytest.raises(ValueError, match="does not save GradScaler state"):
            legacy_reader.load_checkpoint(str(legacy_path))

    resumed = cpu_gloo_actor(3, scaler=True)
    resumed.load_checkpoint(str(path))
    assert resumed.optimizer_steps == attempts
    assert resumed.critic_warmup_steps == saved_phase
    _assert_native_actor_state_matches(resumed, uninterrupted)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    expected_update = _native_actor_attempt(uninterrupted)
    _finish_native_actor_round(uninterrupted)
    torch.set_rng_state(rng)
    torch.testing.assert_close(_native_actor_attempt(resumed), expected_update, rtol=0, atol=0)
    _finish_native_actor_round(resumed)
    _assert_native_actor_state_matches(resumed, uninterrupted)
    assert resumed.optimizer_steps == attempts + 1
    assert resumed.critic_warmup_steps == 0
    assert len(resumed.optimizer.param_groups) == 2


def test_native_on_policy_dcp_can_retry_interrupted_warmup_publication(tmp_path, cpu_gloo_actor, monkeypatch):
    actor = cpu_gloo_actor(3)
    _native_actor_attempt(actor)
    _finish_native_actor_round(actor)
    previous_path = tmp_path / "global_step_1" / "actor"
    actor.save_checkpoint(str(previous_path), 1)
    _native_actor_attempt(actor)
    _finish_native_actor_round(actor)
    scheduler_state = actor.lr_scheduler.state_dict()
    path = tmp_path / "global_step_2" / "actor"

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before DCP publication")

    with monkeypatch.context() as patch:
        patch.setattr(FileSystemWriter, "finish", interrupt)
        with pytest.raises(CheckpointException, match="interrupted before DCP publication"):
            actor.save_checkpoint(str(path), 2)
    assert actor.lr_scheduler.state_dict() == scheduler_state
    assert list((path / "dcp_checkpoint").glob("*.distcp"))
    assert not (path / "dcp_checkpoint" / ".metadata").exists()
    resumed = cpu_gloo_actor(3)
    with pytest.raises(FileNotFoundError):
        resumed.load_checkpoint(str(path))
    resumed.load_checkpoint(str(previous_path))
    assert resumed.optimizer_steps == 1

    actor.save_checkpoint(str(path), 2)
    resumed = cpu_gloo_actor(3)
    resumed.load_checkpoint(str(path))
    assert resumed.optimizer_steps == 2
    assert resumed.critic_warmup_steps == 3
    _assert_native_actor_state_matches(resumed, actor)


def _check_native_warmup_dcp_ranks(rank, path):
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        _use_cpu_worker_platform(patch, rank)
        torch.distributed.init_process_group(
            "gloo", init_method=(path / "rendezvous").as_uri(), rank=rank, world_size=2,
            timeout=timedelta(seconds=45),
        )
        try:
            torch.manual_seed(47)
            actor = _build_cpu_gloo_actor(3, scaler=True)
            _native_actor_attempt(actor)
            _, grad_norm = _native_actor_attempt(actor, skip=rank == 1)
            assert bool(torch.isfinite(torch.as_tensor(grad_norm))) == (rank == 0)
            assert actor.optimizer_steps == 2
            assert actor.grad_scaler.get_scale() == 8.0
            assert all(state["step"].item() == 1 for state in actor.optimizer.state.values())
            _finish_native_actor_round(actor)

            mismatch = path / "inconsistent-counter"
            actor.optimizer_steps += rank
            with pytest.raises(ValueError, match="Actor ranks disagree"):
                actor.save_checkpoint(str(mismatch), 1)
            assert not (mismatch / "dcp_checkpoint" / ".metadata").exists()
            actor.optimizer_steps -= rank

            mismatch = path / "inconsistent-configuration"
            actor._cfg.optim.critic_warmup_steps = 3 if rank == 0 else 0
            with pytest.raises(ValueError, match="Actor ranks disagree"):
                actor.save_checkpoint(str(mismatch), 1)
            assert not (mismatch / "dcp_checkpoint" / ".metadata").exists()
            actor._cfg.optim.critic_warmup_steps = 3

            checkpoint = path / "actor"
            actor.save_checkpoint(str(checkpoint), 1)
            resumed = _build_cpu_gloo_actor(3, scaler=True)
            with pytest.raises(ValueError, match="Actor ranks disagree"):
                resumed.load_checkpoint(str(checkpoint if rank == 0 else path / "missing"))

            prior_checkpoint = path / "prior_actor"
            actor.save_checkpoint(str(prior_checkpoint), 1)
            with patch.context() as local_view:
                if rank == 1:
                    read_metadata = FileSystemReader.read_metadata
                    prior_save_id = FileSystemReader(prior_checkpoint / "dcp_checkpoint").read_metadata().storage_meta.save_id

                    def read_prior_generation(reader):
                        metadata = read_metadata(reader)
                        assert metadata.storage_meta.save_id != prior_save_id
                        metadata.storage_meta.save_id = prior_save_id
                        return metadata

                    local_view.setattr(FileSystemReader, "read_metadata", read_prior_generation)
                with pytest.raises(ValueError, match="Actor ranks disagree"):
                    resumed.load_checkpoint(str(checkpoint))

            resumed.load_checkpoint(str(checkpoint))
            assert resumed.optimizer_steps == 2
            assert resumed.critic_warmup_steps == 3
            _assert_native_actor_state_matches(resumed, actor)
            _native_actor_attempt(resumed)
            assert resumed.optimizer_steps == 3
            assert resumed.critic_warmup_steps == 0
            assert len(resumed.optimizer.param_groups) == 2
        finally:
            torch.distributed.destroy_process_group()


def test_native_on_policy_dcp_warmup_progress_agrees_across_actor_ranks(tmp_path):
    torch.multiprocessing.spawn(_check_native_warmup_dcp_ranks, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize(
    "resume_step,max_steps,expected_syncs,expected_rollout_versions",
    [
        (None, 3, [0, 2], [0, 0, 2]),
        (2, 5, [2, 4], [2, 2, 4]),
        (3, 6, [3, 4], [3, 4, 4]),
        (3, 3, [], []),
    ],
)
def test_native_runner_rolls_out_restored_actor_before_the_next_scheduled_sync(
    tmp_path, resume_step, max_steps, expected_syncs, expected_rollout_versions
):
    resume_dir = tmp_path / f"global_step_{resume_step}" if resume_step is not None else None
    if resume_dir is not None:
        (resume_dir / "actor").mkdir(parents=True)
    runner = object.__new__(EnactiveEmbodiedRunner)
    runner.cfg = OmegaConf.create(
        {"runner": {"resume_dir": str(resume_dir) if resume_dir else None, "val_check_interval": -1, "save_interval": -1}}
    )
    runner.global_step = 0
    runner.max_steps = max_steps
    runner.weight_sync_interval = 2
    runner.logger = logging.getLogger(__name__)
    runner.timer = Mock(side_effect=lambda *args, **kwargs: nullcontext())
    runner._profile_all_steps = False
    runner._profile_steps = None
    runner.overlap_env_bootstrap = False
    runner.reward = runner.reward_channel = None
    runner.env_channel, runner.rollout_channel, runner.actor_channel = object(), object(), object()
    runner.actor, runner.rollout, runner.env = Mock(), Mock(), Mock()
    runner._log_step_metrics = Mock()

    sync_steps = []
    rollout_versions = []

    def publish_actor():
        if resume_dir is not None:
            runner.actor.load_checkpoint.assert_called_once_with(str(resume_dir / "actor"))
        sync_steps.append(runner.actor.set_global_step.call_args.args[0])
        return Mock()

    def generate_rollout(**kwargs):
        rollout_versions.append(sync_steps[-1] if sync_steps else None)
        return Mock()

    runner.actor.sync_model_to_rollout.side_effect = publish_actor
    runner.rollout.generate.side_effect = generate_rollout
    runner.init_workers()
    runner.run()

    assert sync_steps == expected_syncs
    assert rollout_versions == expected_rollout_versions
    assert runner.global_step == max_steps


def test_native_runner_checkpoint_collision_preserves_published_rollout(tmp_path, cpu_gloo_actor):
    from rlinf.data.schema.embodied_types import EnvOutput
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from enactive.modeling.models.tiny import EnactiveTiny, EnactiveTinyConfig

    base = tmp_path / "base"
    EnactiveTiny.export_init_checkpoint(str(base))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        processor_class="PreTrainedTokenizerFast",
    ).save_pretrained(base)

    class CheckpointPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy_model = EnactiveTiny(EnactiveTinyConfig())
            gain = self.policy_model.generator.gain
            self.policy_model.generator.gain = torch.nn.Parameter(gain.detach().reshape(1))

        def forward(self):
            return self.policy_model.generator.gain.square().sum()

    def new_actor():
        return cpu_gloo_actor(0, add_value_head=False, model_factory=CheckpointPolicy)

    def advance(actor, direction):
        (direction * actor.model()).backward()
        actor.optimizer_step()
        _finish_native_actor_round(actor)

    def runner_for(actor, run_name):
        runner = object.__new__(EnactiveEmbodiedRunner)
        runner.cfg = OmegaConf.create(
            {
                "runner": {"logger": {"log_path": str(tmp_path), "experiment_name": run_name}},
                "actor": {"model": {"model_path": str(base)}},
            }
        )
        runner.logger = logging.getLogger(__name__)
        runner.actor = SimpleNamespace(
            save_checkpoint=lambda path, step: SimpleNamespace(
                wait=lambda: actor.save_checkpoint(path, step),
            )
        )
        return runner

    sizes = {"Env": 1, "Rollout": 1}
    env = _routed_worker(EnactiveChunkedEnvWorker, "Env", 0, sizes)
    rollout = _routed_worker(EnactiveRolloutWorker, "Rollout", 0, sizes)
    env.train_batch_size = rollout.train_batch_size = 1
    rollout.num_pipeline_stages, rollout.n_train_chunk_steps = 1, 2
    rollout.collect_prev_infos, rollout.expert_model, rollout.version = True, None, 2
    rollout._audit_record = Mock()
    observations, actions = _QueuedChannel(), _QueuedChannel()

    def rollout_then_pause(policy):
        def predict_action_batch(env_obs, mode):
            assert mode == "train"
            state = env_obs["states"]
            prediction = policy.get_action(state=state, goal=torch.ones_like(state))["action_pred"]
            return prediction, {
                "forward_inputs": {"state": state},
                "prev_logprobs": torch.zeros_like(prediction),
                "prev_values": torch.zeros(1, 1),
            }

        rollout.hf_model = SimpleNamespace(predict_action_batch=predict_action_batch)
        observation = EnvOutput(obs={"states": torch.zeros(1, 4)})
        env._send_train_env_batch(observations, observation)
        env._send_train_env_batch(
            observations, observation, rollout_complete=True, reason="all_assignments_done", epoch=0, chunk_count=1,
        )
        assert asyncio.run(rollout.generate_one_epoch(observations, actions))
        first = env._receive_policy_output(actions, stage_id=0)
        final = env._receive_policy_output(actions, stage_id=0)
        assert final.actions is None and final.prev_values is not None
        assert all(mailbox.empty() for channel in (observations, actions) for mailbox in channel.messages.values())
        return first.actions[0, -1, 0]

    original = new_actor()
    runner = runner_for(original, "original")
    advance(original, direction=1)
    runner.global_step = 1
    runner._save_checkpoint()
    earlier = tmp_path / "original/checkpoints/global_step_1"
    advance(original, direction=1)
    runner.global_step = 2
    runner._save_checkpoint()
    published = tmp_path / "original/checkpoints/global_step_2"
    saved_files = {path: path.read_bytes() for path in published.rglob("*") if path.is_file()}
    portable_gain = load_file(published / "policy_checkpoint/model.safetensors")["generator.gain"]
    torch.testing.assert_close(rollout_then_pause(original.model.module.policy_model), portable_gain, rtol=0, atol=0)

    candidate = new_actor()
    candidate.load_checkpoint(str(earlier / "actor"))
    advance(candidate, direction=-1)
    candidate_gain = candidate.model.module.policy_model.generator.gain.detach().squeeze().clone()
    assert not torch.equal(candidate_gain, portable_gain)
    retry = runner_for(candidate, "original")
    retry.global_step = 2
    with pytest.raises(FileExistsError):
        retry._save_checkpoint()

    restored = new_actor()
    restored.load_checkpoint(str(published / "actor"))
    torch.testing.assert_close(rollout_then_pause(restored.model.module.policy_model), portable_gain, rtol=0, atol=0)
    assert {path: path.read_bytes() for path in published.rglob("*") if path.is_file()} == saved_files

    retry.cfg.runner.logger.experiment_name = "resumed"
    retry._save_checkpoint()
    continued = tmp_path / "resumed/checkpoints/global_step_2"
    continued_gain = load_file(continued / "policy_checkpoint/model.safetensors")["generator.gain"]
    torch.testing.assert_close(continued_gain, candidate_gain, rtol=0, atol=0)
    restored.load_checkpoint(str(continued / "actor"))
    torch.testing.assert_close(rollout_then_pause(restored.model.module.policy_model), continued_gain, rtol=0, atol=0)


def test_upstream_trajectory_builder_retains_partial_action_mask():
    builder = EmbodiedTrajectoryBuilder(max_episode_length=6)
    output = PolicyOutput(
        actions=torch.ones(1, 3, 2),
        forward_inputs={"action": torch.ones(1, 3, 2), "action_valid_mask": torch.tensor([[True, True, False]])},
    )
    builder.append_step_result(ChunkStepResult(actions=output.actions, forward_inputs=output.forward_inputs))
    trajectory = builder.to_trajectory()
    assert trajectory.forward_inputs["action_valid_mask"].tolist() == [[[True, True, False]]]


class _Ready:
    def __init__(self, value):
        self.value = value

    async def async_wait(self):
        return self.value


class _Channel:
    """A local byte-free mailbox; real RLinf routing owns split, keys and merge."""

    def __init__(self):
        self.messages = {}

    def put(self, item, *, key, async_op=False):
        assert key not in self.messages
        self.messages[key] = item
        return _Ready(None) if async_op else None

    def get(self, *, key, async_op=False):
        # A missing key fails immediately, rather than hiding a routed deadlock.
        item = self.messages.pop(key)
        return _Ready(item) if async_op else item


class _QueuedChannel:
    def __init__(self):
        self.messages = {}
        self._lock = threading.Lock()

    def _mailbox(self, key):
        with self._lock:
            queue = self.messages.get(key)
            if queue is None:
                queue = Queue()
                self.messages[key] = queue
            return queue

    def put(self, item, *, key=None, async_op=False):
        self._mailbox(key).put(item)
        return _Ready(None) if async_op else None

    def get(self, *, key=None, async_op=False):
        item = self._mailbox(key).get(timeout=5)
        return _Ready(item) if async_op else item


def _routed_worker(cls, group, rank, sizes):
    from rlinf.scheduler.manager import WorkerAddress

    worker = object.__new__(cls)
    worker._worker_address = WorkerAddress(group, rank)
    worker._rank = rank
    worker._world_size = sizes[group]
    worker._manager_proxy = SimpleNamespace(
        get_worker_info=lambda address: SimpleNamespace(group_world_size=sizes[address.root_group_name])
    )
    worker.cfg = OmegaConf.create({"env": {"group_name": "Env"}, "rollout": {"group_name": "Rollout"}})
    worker.train_batch_size = worker.eval_batch_size = 8
    worker._obs_split_fn = None
    return worker


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("env_ranks,rollout_ranks", [(4, 2), (2, 4)])
def test_real_upstream_routing_matches_both_directions_and_stages(mode, env_ranks, rollout_ranks):
    from enactive.training.rl.rlinf.runtime import ENACTIVE_ROLLOUT_CONTROL_KEY

    sizes = {"Env": env_ranks, "Rollout": rollout_ranks}
    environments = [_routed_worker(EnactiveChunkedEnvWorker, "Env", rank, sizes) for rank in range(env_ranks)]
    policies = [_routed_worker(EnactiveRolloutWorker, "Rollout", rank, sizes) for rank in range(rollout_ranks)]
    channel = _Channel()
    expected = {}
    for stage in (0, 2):
        expected[stage] = torch.arange(8).reshape(8, 1) + stage * 100
        for rank, worker in enumerate(environments):
            local = expected[stage].chunk(env_ranks)[rank]
            worker._send_observation(
                channel,
                {
                    "obs": {"states": local},
                    "final_obs": None,
                    ENACTIVE_ROLLOUT_CONTROL_KEY: {"complete": True, "reason": f"stage-{stage}"},
                },
                stage_id=stage,
                mode=mode,
            )
    # Reverse the stage order to prove streams cannot consume each other's messages.
    for stage in (2, 0):
        received = [asyncio.run(worker.recv_env_output(channel, mode=mode, stage_id=stage)) for worker in policies]
        torch.testing.assert_close(torch.cat([item["obs"]["states"] for item in received]), expected[stage])
        assert all(item[ENACTIVE_ROLLOUT_CONTROL_KEY]["reason"] == f"stage-{stage}" for item in received)
        for worker, item in zip(policies, received, strict=True):
            worker._send_policy_output(channel, PolicyOutput(actions=item["obs"]["states"]), stage_id=stage, mode=mode)
        outputs = [worker._receive_policy_output(channel, stage_id=stage, mode=mode) for worker in environments]
        torch.testing.assert_close(torch.cat([output.actions for output in outputs]), expected[stage])
    assert not channel.messages


@pytest.mark.parametrize("chunk_steps,epochs", [(1, 1), (2, 1), (1, 2)])
def test_repeated_evaluation_leaves_routed_channels_empty(chunk_steps, epochs):
    from rlinf.data.schema.embodied_types import EnvOutput

    sizes = {"Env": 1, "Rollout": 1}
    env = _routed_worker(EnactiveChunkedEnvWorker, "Env", 0, sizes)
    rollout = _routed_worker(EnactiveRolloutWorker, "Rollout", 0, sizes)
    env.cfg.env.eval = {"auto_reset": False}
    env.cfg.algorithm = {"eval_rollout_epoch": epochs}
    rollout.cfg.algorithm = env.cfg.algorithm
    env.stage_num = rollout.num_pipeline_stages = 1
    env.n_eval_chunk_steps = rollout.n_eval_chunk_steps = chunk_steps
    env.eval_num_envs_per_stage = env.eval_batch_size = rollout.eval_batch_size = 1
    env.eval_prev_done = [None]
    env.eval_enable_offload = rollout.enable_offload = False
    obs = {"states": torch.ones(1, 1)}
    env.eval_env_list = [SimpleNamespace(reset=lambda: (obs, {}), rollout_window_complete=lambda: True)]
    env.env_evaluate_step = Mock(return_value=(EnvOutput(obs=obs), {"finished": torch.ones(1)}))
    env.finish_rollout = env._audit_record = rollout._audit_record = Mock()
    rollout.predict = Mock(return_value=(torch.ones(1, 1), {}))
    observations, actions = _QueuedChannel(), _QueuedChannel()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(2):
            result = pool.submit(env.evaluate, actions, observations)
            asyncio.run(rollout.evaluate(observations, actions))
            assert result.result(timeout=5)["finished"].tolist() == [1.0]
            assert all(mailbox.empty() for mailbox in observations.messages.values())
            assert all(mailbox.empty() for mailbox in actions.messages.values())
    assert rollout.predict.call_count == 2


def _ppo_observation(values):
    return {"states": torch.tensor(values, dtype=torch.float32).unsqueeze(1)}


def _ppo_chunk(values, rewards, *, valid=None, terminated=(), truncated=(), final_values=None):
    rewards = torch.tensor(rewards, dtype=torch.float32)
    mask = torch.ones_like(rewards, dtype=torch.bool) if valid is None else torch.tensor(valid)
    terminations = torch.zeros_like(mask)
    truncations = torch.zeros_like(mask)
    for slot in terminated:
        terminations[slot, mask[slot].nonzero()[-1]] = True
    for slot in truncated:
        truncations[slot, mask[slot].nonzero()[-1]] = True
    info = {"action_valid_mask": mask}
    if final_values is not None:
        info["final_observation"] = _ppo_observation(final_values)
        info["_final_observation"] = terminations | truncations
    return [_ppo_observation(values)], rewards, terminations, truncations, [info]


def _make_ppo_workers(
    num_envs, horizon, *, chunks_per_epoch, reward_type, batch_size, epochs=1,
    stages=1, gae_lambda=1.0, auto_reset=True, max_episode_steps=12,
):
    observation = _ppo_observation([1] * num_envs)
    sizes = {"Env": 1, "Rollout": 1}
    env = _routed_worker(EnactiveChunkedEnvWorker, "Env", 0, sizes)
    rollout = _routed_worker(EnactiveRolloutWorker, "Rollout", 0, sizes)
    actor = object.__new__(EnactiveOnPolicyActor)
    env.cfg.env.train = {
        "auto_reset": auto_reset, "ignore_terminations": False, "rollout_epoch": epochs,
        "max_steps_per_rollout_epoch": chunks_per_epoch * horizon,
        "max_episode_steps": max_episode_steps, "video_cfg": {"save_video": False},
    }
    env.cfg.algorithm = {
        "adv_type": "gae", "gamma": 0.5, "gae_lambda": gae_lambda, "rollout_epoch": epochs,
        "reward_type": reward_type, "normalize_advantages": False,
    }
    env.cfg.actor = {
        "global_batch_size": batch_size, "model": {"num_action_chunks": horizon},
    }
    env.cfg.runner = {"task_type": "embodied"}
    rollout.cfg = actor.cfg = env.cfg
    env.model_cfg = env.cfg.actor.model
    env.stage_num = rollout.num_pipeline_stages = actor.stage_num = stages
    env.rollout_epoch = rollout.rollout_epoch = epochs
    env.n_train_chunk_steps = rollout.n_train_chunk_steps = chunks_per_epoch
    env.train_num_envs_per_stage = env.train_batch_size = rollout.train_batch_size = num_envs
    env._prefetched_train_bootstrap = None
    env.last_obs_list = [observation] * stages
    env.last_intervened_info_list = [(None, None)] * stages
    env.only_eval = env.enable_rlt = env.train_enable_offload = False
    env.enable_online_lerobot = False
    env.env_decoupled_mode = env.collect_transitions = env.use_training_pipeline = False
    env.collect_prev_infos = rollout.collect_prev_infos = True
    env.reward_mode, env.actor_split_num = "none", 1
    rollout.enable_offload, rollout.expert_model, rollout.rlt_feature_model = False, None, None
    rollout.version = 0
    actor._world_size = 1
    actor._component_placement = SimpleNamespace(get_world_size=lambda component: 1)
    for worker in (env, rollout, actor):
        worker._accelerator_type = None
        worker.worker_timer = lambda *args, **kwargs: nullcontext()
        worker._audit_record = Mock()
    actor._post_runtime_status = actor._audit_advantages_and_returns = Mock()

    def predict_action_batch(env_obs, mode):
        assert mode == "train"
        actions = torch.zeros(num_envs, horizon, 1)
        values = env_obs["states"]
        if reward_type == "action_level":
            values = values.expand(-1, horizon)
        return actions, {
            "prev_logprobs": actions,
            "prev_values": values,
            "forward_inputs": {"action_valid_mask": torch.ones(num_envs, horizon, dtype=torch.bool)},
        }

    rollout.hf_model = SimpleNamespace(value_head=True, predict_action_batch=predict_action_batch)
    return env, rollout, actor


def _collect_ppo_rollout(env, rollout, actor):
    observations, actions, trajectories = _QueuedChannel(), _QueuedChannel(), _QueuedChannel()
    trajectories.put = Mock(wraps=trajectories.put)
    with ThreadPoolExecutor(max_workers=1) as pool:
        interaction = pool.submit(asyncio.run, env.interact(actions, observations, None, trajectories))
        try:
            asyncio.run(rollout.generate(observations, actions))
        except Exception:
            if interaction.done():
                interaction.result()
            raise
        env_metrics = interaction.result(timeout=5)
    asyncio.run(actor.recv_rollout_trajectories(trajectories))
    assert all(
        mailbox.empty()
        for channel in (observations, actions, trajectories)
        for mailbox in channel.messages.values()
    )
    return env_metrics, [call.args[0] for call in trajectories.put.call_args_list]


def _run_ppo_rollout(
    chunks, *, chunks_per_epoch, reward_type, batch_size, epochs=1, stages=1,
    gae_lambda=1.0, stop_early=False,
):
    num_envs, horizon = chunks[0][1].shape
    env, rollout, actor = _make_ppo_workers(
        num_envs, horizon, chunks_per_epoch=chunks_per_epoch, reward_type=reward_type,
        batch_size=batch_size, epochs=epochs, stages=stages, gae_lambda=gae_lambda,
    )
    env.env_list = []
    for _ in range(stages):
        chunk_step = Mock(side_effect=chunks)
        env.env_list.append(SimpleNamespace(
            auto_reset=True, chunk_step=chunk_step,
            rollout_window_complete=lambda step=chunk_step: stop_early and step.call_count == len(chunks),
        ))
    env.finish_rollout = Mock()
    _collect_ppo_rollout(env, rollout, actor)
    actor.compute_advantages_and_returns()
    return actor.rollout_batch


class _HabitatRolloutPhysics:
    def __init__(self, slot_index, outcomes):
        self.slot_index = slot_index
        self.outcomes = iter(outcomes)
        self.reset_index = -1
        self.episodes = [SimpleNamespace(episode_id="fixture", scene_id="fixture")]
        self.current_episode = self.episodes[0]

    def reset(self):
        self.reset_index += 1
        self.terminates_at, self.success = next(self.outcomes)
        self.steps = 0
        self.episode_over = self.terminates_at == 0
        return self.observation()

    def observation(self):
        import numpy as np

        image = np.zeros((2, 2, 3), dtype=np.uint8)
        return {
            "rgb": image, "rgb_left": image, "rgb_right": image, "rgb_rear": image,
            "gps": [self.reset_index * 100 + self.slot_index * 10 + self.steps, 0],
        }

    def step(self, action):
        from enactive.runtime.simulator.base import FORWARD

        assert not self.episode_over and action == FORWARD
        self.steps += 1
        self.episode_over = self.steps == self.terminates_at
        return self.observation()

    def get_metrics(self):
        return {"success": float(self.episode_over and self.success)}


def _collect_habitat_rollout(
    episode_plans, *, auto_reset, target_rollouts, step_limit, group_size=1, short_first_chunk=False,
):
    from enactive.runtime.simulator.habitat import HabitatSimulatorClient
    from enactive.training.rl.env_workers.habitat import HabitatRLEnv

    num_envs = len(episode_plans)
    env, rollout, actor = _make_ppo_workers(
        num_envs, 2, chunks_per_epoch=2, reward_type="chunk_level",
        batch_size=num_envs, auto_reset=auto_reset, max_episode_steps=step_limit,
    )
    if group_size > 1:
        env.cfg.algorithm.adv_type = "grpo"
        env.cfg.algorithm.group_size = group_size
    simulator = HabitatRLEnv(cfg={
        "auto_reset": auto_reset, "max_episode_steps": step_limit, "num_action_chunks": 2,
        "rollout_target_per_process": target_rollouts,
        "group_size": group_size, "algorithm_group_size": group_size,
        "tasks": [{"episode_id": "fixture", "scene_id": "fixture"}],
    }, num_envs=num_envs)
    physics = [_HabitatRolloutPhysics(slot, outcomes) for slot, outcomes in enumerate(episode_plans)]

    def build_client(slot_index, assignment):
        assert assignment["episode_id"] == "fixture"
        client = HabitatSimulatorClient(config_path="", max_act_calls=100)
        client._env = physics[slot_index]
        client.init_look_down_steps = 0
        return client

    simulator._build_client_for_slot = build_client
    env.env_list = [simulator]
    env.enable_train, env.enable_eval = True, False
    env.last_obs_list.clear()
    env.last_intervened_info_list.clear()
    env._init_env()

    def predict_action_batch(env_obs, mode):
        assert mode == "train"
        actions = torch.tensor([0.25, 0, 0, 0]).expand(num_envs, 2, 4).contiguous()
        observed_x = env_obs["states"][:, :1].float()
        if short_first_chunk:
            actions[observed_x.squeeze(1) == 0, :, 0] = 0.125
        return actions, {
            "prev_logprobs": torch.zeros(num_envs, 1),
            "prev_values": observed_x,
            "forward_inputs": {"action": actions, "observed_x": observed_x},
        }

    rollout.hf_model.predict_action_batch = predict_action_batch
    env_metrics, (trajectory,) = _collect_ppo_rollout(env, rollout, actor)
    assert simulator.rollout_update_status()["emitted_rollouts"] == target_rollouts
    return env_metrics, trajectory, actor, [world.steps for world in physics]


@pytest.mark.parametrize(
    "auto_reset, target_rollouts, step_limit",
    [
        pytest.param(True, 4, 4, id="auto-reset"),
        pytest.param(False, 4, 4, id="fixed-window"),
        pytest.param(True, 5, 3, id="refill-and-partial-timeout"),
    ],
)
def test_habitat_execution_reaches_schema_actor_and_runner_once(
    cpu_worker_collective, auto_reset, target_rollouts, step_limit,
):
    from rlinf.utils.metric_utils import compute_evaluate_metrics
    from rlinf.utils.nested_dict_process import process_nested_dict_for_train

    env_metrics, trajectory, actor, simulator_steps = _collect_habitat_rollout(
        [[(0, False), (1, True)], [(1, True)], [(None, False)], [(3, True)]],
        auto_reset=auto_reset, target_rollouts=target_rollouts, step_limit=step_limit,
    )
    aggregated = compute_evaluate_metrics([env_metrics])
    flat = process_nested_dict_for_train(actor.rollout_batch, torch.arange(8))
    compacted, _ = actor._compact_rollout_batch_for_model_forward(flat)
    active_rows = compacted["loss_mask"].squeeze(-1)
    trainer_states = compacted["forward_inputs"]["observed_x"].squeeze(-1)
    executed = trajectory.forward_inputs["action_valid_mask"].sum(dim=(0, 2))
    refilled = target_rollouts == 5
    assert {
        "simulator_steps": simulator_steps,
        "rollout_indices": env_metrics["rollout_index"].tolist(),
        "metric_steps": env_metrics["executed_action_count"].tolist(),
        "trajectory_count": aggregated["num_trajectories"],
        "success_rate": float(aggregated["success"]),
        "schema_steps": executed.tolist(),
        "schema_terminal": trajectory.terminations.nonzero().tolist(),
        "schema_timeout": trajectory.truncations.nonzero().tolist(),
        "trainer_rows": trainer_states[active_rows].sort().values.tolist(),
        "schema_last_success_reward": trajectory.rewards[-1, -1].tolist(),
        "trainer_last_success_reward": compacted["rewards"][active_rows & (trainer_states == 32)].tolist(),
    } == {
        "simulator_steps": [int(refilled), 1, step_limit, 3],
        "rollout_indices": [0, 1, 4, 2, 3] if refilled else [0, 1, 2, 3],
        "metric_steps": [0, 1, 1, 3, 3] if refilled else [0, 1, 4, 3],
        "trajectory_count": target_rollouts,
        "success_rate": pytest.approx(0.6 if refilled else 0.5),
        "schema_steps": [int(refilled), 1, step_limit, 3],
        "schema_terminal": [[1, 0, 1], [1, 1, 0], *([[2, 0, 0]] if refilled else []), [2, 3, 0]],
        "schema_timeout": [[2, 2, 0 if refilled else 1]],
        "trainer_rows": [10, 20, 22, 30, 32, *([100] if refilled else [])],
        "schema_last_success_reward": [1.0, 0.0],
        "trainer_last_success_reward": [[1.0, 0.0]],
    }


def test_habitat_short_nonterminal_chunk_counts_only_executed_actions(cpu_worker_collective):
    env_metrics, trajectory, actor, simulator_steps = _collect_habitat_rollout(
        [[(3, True)], [(None, False)]], auto_reset=True, target_rollouts=2, step_limit=4,
        short_first_chunk=True,
    )
    assert simulator_steps == env_metrics["executed_action_count"].tolist() == [3, 4]
    assert not trajectory.dones[1, 0].any()
    assert {
        "schema_mask": trajectory.forward_inputs["action_valid_mask"][:, 0].tolist(),
        "trainer_episode_action_count": actor.rollout_batch["loss_mask_sum"][:, 0, 0].tolist(),
    } == {
        "schema_mask": [[True, False], [True, True]],
        "trainer_episode_action_count": [3, 3],
    }


def test_habitat_grpo_group_wait_keeps_success_on_executed_chunk(cpu_worker_collective):
    from rlinf.utils.metric_utils import compute_evaluate_metrics
    from rlinf.utils.nested_dict_process import process_nested_dict_for_train

    env_metrics, trajectory, actor, simulator_steps = _collect_habitat_rollout(
        [[(1, True)], [(None, False)]], auto_reset=False, target_rollouts=2, step_limit=4,
        group_size=2,
    )
    flat = process_nested_dict_for_train(actor.rollout_batch, torch.arange(4))
    compacted, _ = actor._compact_rollout_batch_for_model_forward(flat)
    success_row = (compacted["forward_inputs"]["observed_x"] == 0) & compacted["loss_mask"]
    assert simulator_steps == env_metrics["executed_action_count"].tolist() == [1, 4]
    assert env_metrics["rollout_index"].tolist() == [0, 1]
    assert float(compute_evaluate_metrics([env_metrics])["success"]) == 0.5
    assert {
        "schema_mask": trajectory.forward_inputs["action_valid_mask"][:, 0].tolist(),
        "schema_terminal": trajectory.terminations.nonzero().tolist(),
        "schema_rewards": trajectory.rewards[:, 0].tolist(),
        "trainer_rewards": compacted["rewards"][success_row.squeeze(1)].tolist(),
    } == {
        "schema_mask": [[True, False], [False, False]],
        "schema_terminal": [[1, 0, 0]],
        "schema_rewards": [[1.0, 0.0], [0.0, 0.0]],
        "trainer_rewards": [[1.0, 0.0]],
    }


class _ScriptedUEGateway:
    def __init__(self, events, timeout_token):
        self.events = {assignment_id: deque(items) for assignment_id, items in events.items()}
        self.timeout_token = timeout_token
        self.calls = []
        self.last_token = {}

    def register_assignments(self, assignments):
        assert all(assignment["assignment_id"] in self.events for assignment in assignments)

    def submit_action(self, token, payload):
        self.calls.append(token)
        self.last_token[payload["assignment_id"]] = token
        assert payload["action_horizon"] == 2

    def wait_event(self, assignment_id, timeout=None):
        if self.timeout_token and self.last_token.get(assignment_id) == self.timeout_token:
            raise TimeoutError("scripted worker timeout")
        return self.events[assignment_id].popleft()


def _ue_observation(assignment_id, step, label, executed):
    from enactive.runtime.simulator.remote.ue.gateway import GatewayEvent

    rgb = np.full((2, 2, 3), label, dtype=np.uint8)
    return GatewayEvent(
        assignment_id,
        "observation",
        {
            "assignment_id": assignment_id,
            "episode_id": assignment_id,
            "step_id": step,
            "instruction": "fixture",
            "rgb": {"__numpy__": base64.b64encode(rgb.tobytes()).decode(), "shape": rgb.shape, "dtype": "uint8"},
            "executed_action_count_in_chunk": executed,
        },
        token=f"{assignment_id}:{step}",
    )


def _ue_outcome(assignment_id, *, success, executed, truncated=False):
    from enactive.runtime.simulator.remote.ue.gateway import GatewayEvent

    return GatewayEvent(assignment_id, "outcome", {
        "assignment_id": assignment_id,
        "success": success,
        "executed_action_count": executed,
        "_truncated": truncated,
    })


def _bind_test_ue_follower_profile(monkeypatch, root):
    profile = root / "benchmarks/UE-Navigation-Benchmark/configs/benchmark/profiles/navbench-standard.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({"yaw_tolerance_deg": 5.0}), encoding="utf-8")
    monkeypatch.setattr(
        "enactive.runtime.simulator.ue.__file__",
        str(root / "enactive/runtime/simulator/ue.py"),
    )


def _replay_ue_grpo_group_wait(monkeypatch, scenario):
    from enactive.training.rl.common.rewards import build_reward_calculator
    from enactive.training.rl.common.scheduling import UpdateAdmissionController
    from enactive.training.rl.env_workers.ue import UEEnv

    bad_or_early_group = [
        {"assignment_id": key, "task_id": "fixture", "group_key": "asynchronous"}
        for key in ("early", "late")
    ]
    healthy_group = [
        {"assignment_id": key, "task_id": "fixture", "group_key": "healthy", "reset_generation": 0}
        for key in ("control-success", "control-failure")
    ]
    events = {
        "early": [_ue_observation("early", 0, 0, 0), _ue_outcome("early", success=True, executed=1)],
        "late": [
            _ue_observation("late", 0, 10, 0), _ue_observation("late", 1, 12, 2),
            _ue_outcome("late", success=False, executed=4, truncated=True),
        ],
    }
    auto_reset = scenario in {"refill", "refill-after-timeout"}
    has_healthy_group = auto_reset or scenario == "healthy-peer"
    if has_healthy_group:
        events.update({
            "control-success": [
                _ue_observation("control-success", 0, 20, 0), _ue_outcome("control-success", success=True, executed=1),
            ],
            "control-failure": [
                _ue_observation("control-failure", 0, 30, 0), _ue_outcome("control-failure", success=False, executed=2),
            ],
        })
    worker_timeout = scenario != "regular"
    gateway = _ScriptedUEGateway(events, "late:1" if worker_timeout else None)
    assignments = healthy_group if scenario == "refill" else bad_or_early_group
    if scenario == "healthy-peer":
        assignments = [*assignments, *healthy_group]
    simulator = UEEnv(gateway=gateway, assignments=assignments, assign_batch=lambda payload: None)
    simulator._rlinf_mode = True
    simulator.group_size = simulator.algorithm_group_size = 2
    simulator.num_action_chunks = simulator.chunk_execute_horizon = 2
    simulator.valid_action_dim = 4
    simulator.auto_reset = auto_reset
    if has_healthy_group:
        simulator.reward_calculator = build_reward_calculator({"type": "navigation_progress"})
    if auto_reset:
        simulator.rollouts_per_update = 2
        simulator.logical_slots = [None] * 2
        simulator._admission = UpdateAdmissionController(
            algorithm="grpo", target_groups=2, group_size=2, target_rollouts=4,
        )
        refill_group = bad_or_early_group if scenario == "refill" else healthy_group
        monkeypatch.setattr(
            simulator, "_build_refill_assignments",
            lambda slots, generation: [{**assignment, "reset_generation": generation} for assignment in refill_group],
        )
        monkeypatch.setattr(simulator, "_refill_assignments", lambda assignments: None)

    slots = len(assignments)
    chunks = 3 if auto_reset else 2
    env, rollout, actor = _make_ppo_workers(
        slots, 2, chunks_per_epoch=chunks,
        reward_type="action_level" if has_healthy_group else "chunk_level",
        batch_size=2,
        auto_reset=auto_reset, max_episode_steps=4,
    )
    env.cfg.algorithm.adv_type = "grpo"
    env.cfg.algorithm.group_size = 2
    env.env_list = [simulator]
    env.enable_train, env.enable_eval = True, False
    env.last_obs_list = []
    env.last_intervened_info_list = []
    env._init_env()

    def predict_action_batch(env_obs, mode):
        assert mode == "train"
        actions = torch.zeros(slots, 2, 4)
        return actions, {
            "prev_logprobs": torch.zeros(slots, 1),
            "prev_values": torch.zeros(slots, 1),
            "forward_inputs": {"action": actions, "label": env_obs["main_images"][:, 0, 0, :1]},
        }

    rollout.hf_model.predict_action_batch = predict_action_batch
    metrics, (trajectory,) = _collect_ppo_rollout(env, rollout, actor)
    actor.compute_advantages_and_returns()
    return gateway.calls, metrics, trajectory, actor


def _flatten_ue_actor_batch(actor):
    from rlinf.utils.nested_dict_process import process_nested_dict_for_train

    steps, slots = actor.rollout_batch["prev_logprobs"].shape[:2]
    return process_nested_dict_for_train(actor.rollout_batch, torch.arange(steps * slots))


@pytest.mark.parametrize("scenario", ["regular", "timeout", "healthy-peer", "refill", "refill-after-timeout"])
def test_ue_grpo_group_wait_and_timeout_reach_trainer_and_metrics(
    cpu_worker_collective, monkeypatch, tmp_path, scenario,
):
    from rlinf.utils.metric_utils import compute_evaluate_metrics

    _bind_test_ue_follower_profile(monkeypatch, tmp_path)
    submissions, metrics, trajectory, actor = _replay_ue_grpo_group_wait(monkeypatch, scenario)
    aggregated = compute_evaluate_metrics([metrics])
    flat = _flatten_ue_actor_batch(actor)
    active = flat["loss_mask"].any(dim=1)
    trainer_rows = []
    if active.any():
        compacted, _ = actor._compact_rollout_batch_for_model_forward(flat)
        active = compacted["loss_mask"].any(dim=1)
        trainer_rows = sorted(
            (int(label), reward.tolist())
            for label, reward in zip(
                compacted["forward_inputs"]["label"][active, 0], compacted["rewards"][active], strict=True,
            )
        )
    successful_step = 2 if scenario == "refill-after-timeout" else 0
    successful_slot = 2 if scenario == "healthy-peer" else 0
    observed = {
        "scenario": scenario,
        "submitted": submissions,
        "schema_mask": trajectory.forward_inputs["action_valid_mask"].tolist(),
        "schema_rewards": trajectory.rewards.tolist(),
        "terminals": trajectory.terminations.nonzero().tolist(),
        "truncations": trajectory.truncations.nonzero().tolist(),
        "active_trainer_rows": int(active.sum()),
        "trainer_rows": trainer_rows,
        "healthy_success_advantage": float(actor.rollout_batch["advantages"][successful_step, successful_slot, 0]),
        "success": metrics["success"].tolist(),
        "invalid_rollout": metrics["invalid_rollout"].tolist(),
        "executed_actions": metrics["executed_action_count"].tolist(),
        "events": aggregated["num_trajectories"],
        "success_rate": float(aggregated["success"]),
    }
    print(json.dumps(observed))
    control_submissions = ["control-success:0", "control-failure:0"]
    assert submissions == {
        "regular": ["early:0", "late:0", "late:1"],
        "timeout": ["early:0", "late:0", "late:1"],
        "healthy-peer": ["early:0", "late:0", *control_submissions, "late:1"],
        "refill": [*control_submissions, "early:0", "late:0", "late:1"],
        "refill-after-timeout": ["early:0", "late:0", "late:1", *control_submissions],
    }[scenario]
    if scenario == "regular":
        assert observed["schema_mask"] == [[[True, False], [True, True]], [[False, False], [True, True]]]
        assert observed["schema_rewards"] == [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]
        assert observed["terminals"] == [[1, 0, 0]]
        assert observed["truncations"] == [[2, 1, 1]]
        assert observed["active_trainer_rows"] == 3
        assert trainer_rows == [(0, [1.0, 0.0]), (10, [0.0, 0.0]), (10, [0.0, 0.0])]
    else:
        invalid_steps = {
            "timeout": slice(None),
            "healthy-peer": slice(None),
            "refill": slice(1, None),
            "refill-after-timeout": slice(0, 2),
        }[scenario]
        assert not trajectory.forward_inputs["action_valid_mask"][invalid_steps, :2].any()
        assert not trajectory.rewards[invalid_steps, :2].any()
        assert not actor.rollout_batch["advantages"][invalid_steps, :2].any()
        if scenario == "timeout":
            assert observed["active_trainer_rows"] == 0
            with pytest.raises(RuntimeError, match="no valid rollout rows"):
                actor._compact_rollout_batch_for_model_forward(flat)
        else:
            assert observed["active_trainer_rows"] == 2
            assert trainer_rows == [(20, [1.0, 0.0]), (30, [0.0, 0.0])]
    assert observed["success"] == {
        "regular": [1.0, 0.0],
        "timeout": [0.0, 0.0],
        "healthy-peer": [1.0, 0.0, 0.0, 0.0],
        "refill": [1.0, 0.0, 0.0, 0.0],
        "refill-after-timeout": [0.0, 0.0, 1.0, 0.0],
    }[scenario]
    assert observed["invalid_rollout"] == {
        "regular": [0.0, 0.0],
        "timeout": [1.0, 1.0],
        "healthy-peer": [0.0, 0.0, 1.0, 1.0],
        "refill": [0.0, 0.0, 1.0, 1.0],
        "refill-after-timeout": [1.0, 1.0, 0.0, 0.0],
    }[scenario]
    assert observed["executed_actions"] == {
        "regular": [1.0, 4.0],
        "timeout": [1.0, 2.0],
        "healthy-peer": [1.0, 2.0, 1.0, 2.0],
        "refill": [1.0, 2.0, 1.0, 2.0],
        "refill-after-timeout": [1.0, 2.0, 1.0, 2.0],
    }[scenario]
    assert observed["events"] == (2 if scenario in {"regular", "timeout"} else 4)
    assert observed["success_rate"] == {"regular": 0.5, "timeout": 0.0}.get(scenario, 0.25)
    if scenario != "timeout":
        assert observed["healthy_success_advantage"] == pytest.approx(2 ** -0.5, abs=2e-6)


def _check_ue_compaction_ranks(rank, path):
    with pytest.MonkeyPatch.context() as patch:
        _bind_test_ue_follower_profile(patch, path / f"rank-{rank}")
        _use_cpu_worker_platform(patch, rank)
        torch.distributed.init_process_group(
            "gloo", init_method=(path / "compaction").as_uri(), rank=rank, world_size=2,
            timeout=timedelta(seconds=30),
        )
        try:
            scenario = "regular" if rank == 0 else "healthy-peer"
            _, _, _, actor = _replay_ue_grpo_group_wait(patch, scenario)
            actor._world_size = 2
            actor.cfg.actor.global_batch_size = 4
            compacted, info = actor._compact_rollout_batch_for_model_forward(_flatten_ue_actor_batch(actor))
            print(json.dumps({"rank": rank, "scenario": scenario, **info}))
            assert info["row_count_after"] == 4
            assert info["valid_rows"] == (3 if rank == 0 else 2)
            assert int(compacted["loss_mask"].any(dim=1).sum()) == info["valid_rows"]

            scenario = "regular" if rank == 0 else "timeout"
            _, _, _, actor = _replay_ue_grpo_group_wait(patch, scenario)
            actor._world_size = 2
            actor.cfg.actor.global_batch_size = 4
            with pytest.raises(RuntimeError, match="no valid rollout rows"):
                actor._compact_rollout_batch_for_model_forward(_flatten_ue_actor_batch(actor))
        finally:
            torch.distributed.destroy_process_group()


def test_ue_timeout_keeps_actor_compaction_in_sync_across_cpu_ranks(tmp_path):
    torch.multiprocessing.spawn(_check_ue_compaction_ranks, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("reward_type,horizon", [("chunk_level", 1), ("chunk_level", 2), ("action_level", 2)])
def test_ppo_timeout_bootstraps_once_and_terminal_cuts_reset_episode(cpu_worker_collective, reward_type, horizon):
    padding = [0.0] * (horizon - 1)
    mask = [[True] + [False] * (horizon - 1)] * 4
    boundary = _ppo_chunk(
        [100, 200, 300, 400], [[2.0, *padding]] * 4, valid=mask,
        terminated=(1, 2), truncated=(0, 1, 3), final_values=[8, 16, 32, 64],
    )
    boundary[-1][0]["_final_observation"][3].zero_()
    chunks = [
        boundary,
        _ppo_chunk([8, 8, 8, 8], [[10.0, *padding]] * 4, valid=mask),
    ]
    batch = _run_ppo_rollout(chunks, chunks_per_epoch=2, reward_type=reward_type, batch_size=4)
    torch.testing.assert_close(batch["rewards"][0, :, 0], torch.tensor([6.0, 2.0, 2.0, 2.0]))
    torch.testing.assert_close(batch["returns"][..., 0], torch.tensor([[6.0, 2.0, 2.0, 2.0], [14.0] * 4]))


@pytest.mark.parametrize("reward_type", ["chunk_level", "action_level"])
@pytest.mark.parametrize("batch_size", [2, 4])
def test_ppo_padding_preserves_open_cutoff_and_gae(cpu_worker_collective, reward_type, batch_size):
    chunks = [
        _ppo_chunk([4], [[2.0, 90.0]], valid=[[True, False]]),
        _ppo_chunk([8], [[4.0, 90.0]], valid=[[True, False]]),
    ]
    batch = _run_ppo_rollout(
        chunks, chunks_per_epoch=2, reward_type=reward_type, batch_size=batch_size, gae_lambda=0.5,
    )
    torch.testing.assert_close(batch["returns"][batch["loss_mask"]], torch.tensor([5.0, 8.0]))


@pytest.mark.parametrize(
    "chunks_per_epoch,collected,stages,expected",
    [
        pytest.param(1, 2, 1, [6, 14], id="complete"),
        pytest.param(2, 3, 1, [9, 11, 14], id="partial-second"),
        pytest.param(2, 2, 1, [9, 14], id="epoch-boundary"),
        pytest.param(2, 2, 2, [9, 9, 14, 14], id="epoch-boundary-two-stages"),
        pytest.param(2, 1, 1, [6], id="partial-first"),
    ],
)
def test_ppo_epoch_endpoints_survive_actor_padding(cpu_worker_collective, chunks_per_epoch, collected, stages, expected):
    chunks = [_ppo_chunk([8], [[2.0]]), _ppo_chunk([20], [[4.0]]), _ppo_chunk([16], [[3.0]])]
    batch = _run_ppo_rollout(
        chunks[:collected], chunks_per_epoch=chunks_per_epoch, reward_type="chunk_level", batch_size=6,
        epochs=2, stages=stages, stop_early=collected < 2 * chunks_per_epoch,
    )
    torch.testing.assert_close(batch["returns"][batch["loss_mask"]], torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize("algorithm", ["grpo", "ppo"])
@pytest.mark.parametrize("evaluate", [False, True])
def test_generated_on_policy_config_populates_new_environment_epoch_contract(
    tmp_path, monkeypatch, algorithm, evaluate
):
    from enactive.training.rl.config import load_rl_config
    from enactive.training.rl.launcher import build_rlinf_config
    from tools.ci.fixtures.rl_policy_checkpoint import write_rl_policy_checkpoint

    checkpoint = write_rl_policy_checkpoint(tmp_path / "policy")
    monkeypatch.setenv("ENACTIVE_RL_MODEL_PATH", str(checkpoint))
    name = "habitat_validation_grpo_8habitat_1slot" if algorithm == "grpo" else "habitat_stable_ppo_8habitat_1slot"
    path = __import__("pathlib").Path("scripts/configs/rl") / f"{name}.yaml"
    config = load_rl_config(path)
    config["algorithm"]["eval_rollout_epoch"] = 3
    generated = build_rlinf_config(config, config_path=path, rlinf_root=tmp_path, evaluate=evaluate)
    assert generated["algorithm"]["name"] == algorithm
    assert generated["env"]["train"]["rollout_epoch"] == generated["algorithm"]["rollout_epoch"]
    assert generated["env"]["eval"]["rollout_epoch"] == 3


@pytest.mark.parametrize("adv_type", ["grpo", "gae"])
def test_collected_trajectory_reaches_native_advantage_processing(adv_type, cpu_worker_collective):
    from rlinf.data.schema.embodied_types import Trajectory, convert_trajectories_to_batch

    worker = object.__new__(EnactiveOnPolicyActor)
    worker.cfg = OmegaConf.create(
        {
            "algorithm": {
                "adv_type": adv_type,
                "group_size": 2,
                "rollout_epoch": 1,
                "reward_type": "action_level",
                "gamma": 0.96,
                "gae_lambda": 0.95,
                "normalize_advantages": True,
            },
            "actor": {"global_batch_size": 2, "micro_batch_size": 2},
            "env": {"train": {"rollout_epoch": 1, "auto_reset": False, "ignore_terminations": False}},
            "runner": {"task_type": "embodied"},
        }
    )
    worker._world_size = 1
    worker._accelerator_type = None
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    worker._audit_record = lambda *args, **kwargs: None
    worker._post_runtime_status = lambda *args, **kwargs: None
    worker._audit_advantages_and_returns = lambda *args, **kwargs: None
    dones = torch.zeros(3, 2, 2, dtype=torch.bool)
    dones[-1, :, -1] = True
    rewards = torch.zeros(2, 2, 2)
    rewards[-1, 0, -1] = 1.0
    mask = torch.ones(2, 2, 2, dtype=torch.bool)
    trajectory = Trajectory(
        actions=torch.ones(2, 2, 2, 2),
        prev_logprobs=torch.zeros(2, 2, 2, 2),
        prev_values=torch.zeros(3, 2, 2),
        rewards=rewards,
        dones=dones,
        terminations=dones,
        truncations=torch.zeros_like(dones),
        forward_inputs={"action_valid_mask": mask},
    )
    worker.rollout_batch = worker._process_received_rollout_batch(convert_trajectories_to_batch([trajectory]))
    worker.compute_advantages_and_returns()
    assert torch.isfinite(worker.rollout_batch["advantages"]).all()
    assert worker.rollout_batch["loss_mask"].any()
    if adv_type == "gae":
        assert torch.isfinite(worker.rollout_batch["returns"]).all()


@pytest.fixture
def cpu_worker_collective(tmp_path, monkeypatch):
    monkeypatch.setattr(Worker, "torch_platform", SimpleNamespace(
        current_device=lambda: "cpu", ipc_collect=lambda: None, empty_cache=lambda: None,
    ))
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "collective").as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


def test_local_ray_failure_cleanup_binds_the_launched_cluster(monkeypatch, tmp_path):
    """A state-API callable imported before isolation still sees this GCS address."""
    from types import SimpleNamespace
    import ray
    import ray.util.state
    from enactive.training.rl.entrypoint import _prepare_local_ray_isolation

    calls = []
    def init(**kwargs):
        calls.append(kwargs)
        return "launched"

    monkeypatch.setattr(ray, "init", init)
    monkeypatch.setattr(ray.util.state, "list_actors", lambda **kwargs: [])
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(gcs_address="127.0.0.1:49231"))
    monkeypatch.setenv("RAY_ADDRESS", "127.0.0.1:40000")
    monkeypatch.setenv("ENACTIVE_RAY_TMPDIR", str(tmp_path / "ray"))
    _prepare_local_ray_isolation(SimpleNamespace())
    assert ray.init(address="local") == "launched"
    assert os.environ["RAY_ADDRESS"] == "127.0.0.1:49231"
    assert calls[0]["address"] == "local"


@pytest.mark.parametrize("fails", [False, True])
def test_local_ray_ports_use_native_dynamic_binding_and_restore_constructor(monkeypatch, fails):
    from ray._private.parameter import RayParams
    from enactive.training.rl.entrypoint import _local_ray_ports

    for service in (
        "METRICS_EXPORT", "DASHBOARD", "DASHBOARD_AGENT_GRPC",
        "DASHBOARD_AGENT_LISTEN", "RUNTIME_ENV_AGENT",
    ):
        monkeypatch.delenv(f"ENACTIVE_RAY_{service}_PORT", raising=False)
    original_init = RayParams.__init__
    kwargs = {}
    try:
        with _local_ray_ports(kwargs):
            params = RayParams()
            assert isinstance(params, RayParams)
            assert params.metrics_agent_port == 0
            assert params.dashboard_agent_listen_port == 0
            assert params.runtime_env_agent_port == 0
            if fails:
                raise ConnectionError("startup failed")
    except ConnectionError:
        assert fails
    assert kwargs == {"_metrics_export_port": 0, "dashboard_port": 0}
    assert RayParams.__init__ is original_init


def test_local_ray_ports_honor_explicit_overrides(monkeypatch, tmp_path):
    from ray._private.parameter import RayParams
    from enactive.training.rl.entrypoint import _local_ray_ports
    from enactive.training.rl.run import standard_environment

    explicit = {
        "METRICS_EXPORT": 20001, "DASHBOARD": 20002, "DASHBOARD_AGENT_GRPC": 20003,
        "DASHBOARD_AGENT_LISTEN": 20004, "RUNTIME_ENV_AGENT": 20005,
    }
    for service, port in explicit.items():
        monkeypatch.setenv(f"ENACTIVE_RAY_{service}_PORT", str(port))
    environment = standard_environment(ray_tmpdir=tmp_path / "ray")
    for service, port in explicit.items():
        assert environment[f"ENACTIVE_RAY_{service}_PORT"] == str(port)
    kwargs = {"_metrics_export_port": 21001, "dashboard_port": 21002}
    with _local_ray_ports(kwargs):
        params = RayParams(runtime_env_agent_port=21005)
        assert params.metrics_agent_port == 20003
        assert params.dashboard_agent_listen_port == 20004
        assert params.runtime_env_agent_port == 21005
    assert kwargs == {"_metrics_export_port": 21001, "dashboard_port": 21002}
