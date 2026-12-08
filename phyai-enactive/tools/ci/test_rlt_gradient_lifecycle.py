"""The upstream RLT update loop must clip only the optimizer it is updating."""

from contextlib import nullcontext
from copy import deepcopy
from itertools import repeat
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")

from enactive.training.rl.policies.rlt import RLTActorCritic
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from rlinf.utils.nested_dict_process import split_dict_to_chunk
from tools.ci.pi05_rlt_e2e_checks import _equal
from tools.ci.test_rlt_session import config as actor_config


class _CPUModel(RLTActorCritic):
    def clip_grad_norm_(self, max_norm):
        return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _worker():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = _CPUModel(actor_config())
        obs = {"z_rl": torch.randn(4, 8), "proprio": torch.randn(4, 2) * 0.1,
               "ref_chunk": torch.randn(4, 3, 2) * 0.1}
        batch = {"curr_obs": obs, "next_obs": deepcopy(obs), "actions": torch.randn(4, 3, 2),
                 "rewards": torch.tensor([[0., 0., 1.], [0., 0., 0.]] * 2),
                 "terminations": torch.tensor([[True], [False]] * 2),
                 "forward_inputs": {"valid_mask": torch.ones(4, 3, dtype=torch.bool)}}
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create({
        "training": {}, "env": {"train": {"env_type": "real"}},
        "actor": {"global_batch_size": 4, "micro_batch_size": 2,
                  "model": {"native_actor": actor_config(), "num_action_chunks": 3, "action_dim": 2},
                  "optim": {"clip_grad": 0.01}, "critic_optim": {"clip_grad": 0.01}},
        "algorithm": {"gamma": 0.96, "q_weight": 0.1, "bc_weight": 5.0,
                      "reference_dropout_prob": 0.5, "bootstrap_type": "standard",
                      "q_head_type": "default", "tau": 0.005, "target_update_freq": 1},
    })
    worker.model, worker.target_model = model, deepcopy(model).requires_grad_(False)
    worker.optimizer = torch.optim.Adam(model.actor.parameters(), lr=0.001)
    worker.qf_optimizer = torch.optim.Adam(model.q_head.parameters(), lr=0.001)
    worker.lr_scheduler = torch.optim.lr_scheduler.StepLR(worker.optimizer, 1, gamma=0.99)
    worker.qf_lr_scheduler = torch.optim.lr_scheduler.StepLR(worker.qf_optimizer, 1, gamma=0.99)
    worker._world_size, worker.gradient_accumulation, worker.critic_actor_ratio = 1, 2, 4
    worker.update_step = 0
    worker.device, worker.torch_dtype, worker._accelerator_type = torch.device("cpu"), torch.float32, None
    worker.enable_drq, worker.target_model_initialized, worker.target_update_type = False, True, "all"
    worker.alpha_optimizer, worker.entropy_temp = None, SimpleNamespace(alpha=0.)
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    worker.tracking = SimpleNamespace(update=lambda *args, **kwargs: None)
    worker.buffer_dataloader_iter = iter(repeat(batch))
    return worker, batch


def _manual_step(worker, batch, *, train_actor):
    """Independent reference: clip each explicit optimizer parameter list."""
    metrics = {}
    phases = [("critic", worker.forward_critic, worker.qf_optimizer, worker.qf_lr_scheduler)]
    if train_actor and worker.update_step % 4 == 0:
        phases.append(("actor", worker.forward_actor, worker.optimizer, worker.lr_scheduler))
    for name, forward, optimizer, scheduler in phases:
        worker.model.zero_grad(set_to_none=True)
        losses = []
        for micro in split_dict_to_chunk(batch, 2):
            loss = forward(micro)[0]
            (loss / 2).backward()
            losses.append(loss.item())
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        metrics[f"{name}/grad_norm"] = torch.nn.utils.clip_grad_norm_(parameters, 0.01)
        assert metrics[f"{name}/grad_norm"] > 0.01  # Exercise actual clipping, not just norm logging.
        metrics[f"sac/{name}_loss"] = np.mean(losses)
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        for target, current in zip(worker.target_model.parameters(), worker.model.parameters(), strict=True):
            target.mul_(0.995).add_(current * 0.005)
    worker.model.zero_grad(set_to_none=True)
    return metrics


def _state(worker):
    return {"model": worker.model.state_dict(), "target": worker.target_model.state_dict(),
            "actor_optimizer": worker.optimizer.state_dict(), "critic_optimizer": worker.qf_optimizer.state_dict(),
            "actor_scheduler": worker.lr_scheduler.state_dict(), "critic_scheduler": worker.qf_lr_scheduler.state_dict()}


@pytest.mark.parametrize("train_actor, step", [(True, 0), (True, 1), (False, 0)])
def test_upstream_update_matches_independent_low_clip_reference_with_dirty_gradients(train_actor, step):
    actual, batch = _worker()
    reference, _ = _worker()
    actual.update_step = reference.update_step = step
    for parameter in actual.model.parameters():
        parameter.grad = torch.full_like(parameter, 7.)
    torch.manual_seed(95)
    expected = _manual_step(reference, batch, train_actor=train_actor)
    torch.manual_seed(95)
    observed = actual.update_one_epoch(train_actor=train_actor)
    _equal(expected, {name: observed[name] for name in expected}, "independent_clipping")
    _equal(_state(reference), _state(actual), "independent_update")
    assert all(parameter.grad is None for parameter in actual.model.parameters())
    assert "clip_grad_norm_" not in vars(actual.model)


def test_optimizer_phase_clipping_survives_fresh_state_restore():
    continuous, _ = _worker()
    split, _ = _worker()

    def update(worker, step):
        worker.update_step = step
        return worker.update_one_epoch()

    torch.manual_seed(100)
    expected = [update(continuous, step) for step in range(8)]
    torch.manual_seed(100)
    observed = [update(split, step) for step in range(4)]
    saved = deepcopy(_state(split))
    sampling_rng = torch.get_rng_state().clone()
    restored, _ = _worker()
    for name, component in (("model", restored.model), ("target", restored.target_model),
                            ("actor_optimizer", restored.optimizer), ("critic_optimizer", restored.qf_optimizer),
                            ("actor_scheduler", restored.lr_scheduler), ("critic_scheduler", restored.qf_lr_scheduler)):
        component.load_state_dict(saved[name])
    torch.set_rng_state(sampling_rng)
    observed.extend(update(restored, step) for step in range(4, 8))
    _equal(expected, observed, "fresh_restore_metrics")
    _equal(_state(continuous), _state(restored), "fresh_restore_state")


@pytest.mark.parametrize("instance_override", [False, True])
def test_failed_update_cleans_gradients_and_restores_original_clipper(instance_override):
    worker, _ = _worker()
    if instance_override:
        worker.model.clip_grad_norm_ = lambda max_norm: torch.nn.utils.clip_grad_norm_(worker.model.parameters(), max_norm)
    original = worker.model.clip_grad_norm_
    forward = worker.forward_actor

    def interrupted(batch):
        # Critic already stepped and actor forward began; cleanup must cover both.
        forward(batch)
        raise RuntimeError("interrupted actor phase")

    worker.forward_actor = interrupted
    with pytest.raises(RuntimeError, match="interrupted actor phase"):
        worker.update_one_epoch()
    assert all(parameter.grad is None for parameter in worker.model.parameters())
    assert ("clip_grad_norm_" in vars(worker.model)) == instance_override
    assert worker.model.clip_grad_norm_ == original
