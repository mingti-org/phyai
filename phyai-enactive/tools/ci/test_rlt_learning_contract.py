"""Synthetic mathematical oracles for RLT learning, not LIBERO success evidence.

The small deterministic policy makes gradients hand-computable. Losses and the
optimizer loop remain the production NativeRLTMaskedLoss and pinned RLinf loop.
"""

from contextlib import nullcontext
from copy import deepcopy
import os
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")

from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from rlinf.models.embodiment.base_policy import ForwardType


@pytest.fixture(autouse=True)
def selected_device():
    with torch.device(os.environ.get("ENACTIVE_RLT_TEST_DEVICE", "cpu")):
        yield


class _AnalyticPolicy(torch.nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.actor = torch.nn.Linear(1, horizon, bias=False)
        self.q_head = torch.nn.Linear(horizon, 2)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.zero_()

    def forward(self, *, forward_type, obs, actions=None, **kwargs):
        if forward_type == ForwardType.SAC:
            action = self.actor(torch.ones_like(obs["proprio"])).tanh()
            return action, torch.zeros_like(action), None
        assert forward_type == ForwardType.SAC_Q
        action = actions.flatten(1)
        self.last_q = self.q_head(action)
        return self.last_q

    def clip_grad_norm_(self, max_norm):
        return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)


def _worker(horizon, *, batch_size=2, bc_weight=1.0, q_weight=1.0):
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(
        {
            "training": {},
            "env": {"train": {"env_type": "real"}},
            "actor": {
                "global_batch_size": batch_size,
                "micro_batch_size": batch_size,
                "model": {
                    "num_action_chunks": horizon,
                    "action_dim": 1,
                    "native_actor": {
                        "chunk_size": horizon,
                        "action_dim": 1,
                        "action_encoding": {
                            "version": "direct_affine_v1",
                            "scale": [1.0],
                            "center": [0.0],
                            "source_to_robot_scale": [1.0],
                            "source_to_robot_offset": [0.0],
                        },
                    },
                },
                "optim": {"clip_grad": 100.0},
                "critic_optim": {"clip_grad": 100.0},
            },
            "algorithm": {
                "gamma": 0.5,
                "bc_weight": bc_weight,
                "q_weight": q_weight,
                "reference_dropout_prob": 0.0,
                "bootstrap_type": "standard",
                "q_head_type": "default",
            },
        }
    )
    worker.model = _AnalyticPolicy(horizon)
    # Intentionally require gradients: the loss must stop target gradients itself.
    worker.target_model = deepcopy(worker.model)
    worker.torch_dtype = torch.float32
    worker._accelerator_type = None
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    return worker


def _batch(rewards, valid, *, bootstrap, reference=None, actions=None):
    rewards = torch.tensor(rewards, dtype=torch.float32)
    valid = torch.tensor(valid, dtype=torch.bool)
    batch_size, horizon = rewards.shape
    obs = {
        "proprio": torch.zeros(batch_size, 1),
        "z_rl": torch.zeros(batch_size, 1),
        "ref_chunk": torch.zeros(batch_size, horizon, 1)
        if reference is None
        else torch.tensor(reference, dtype=torch.float32)[..., None],
    }
    return {
        "curr_obs": obs,
        "next_obs": deepcopy(obs),
        "actions": torch.zeros(batch_size, horizon, 1)
        if actions is None
        else torch.tensor(actions, dtype=torch.float32)[..., None],
        "rewards": rewards,
        "terminations": ~torch.tensor(bootstrap, dtype=torch.bool)[:, None],
        "forward_inputs": {"valid_mask": valid, "bootstrap": torch.tensor(bootstrap)},
    }


@pytest.mark.parametrize("partial", [False, True], ids=["official-full-chunk", "native-partial-chunk"])
@pytest.mark.parametrize("gamma", [0.5, 0.9])
def test_td_target_matches_independent_discount_and_terminal_oracle(partial, gamma):
    worker = _worker(3, batch_size=4)
    worker.cfg.algorithm.gamma = gamma
    with torch.no_grad():
        worker.target_model.q_head.bias.copy_(torch.tensor([8.0, 4.0]))
    lengths = [3, 3, 2, 1] if partial else [3, 3, 3, 3]
    valid = [[step < length for step in range(3)] for length in lengths]
    rewards = [[2.0, 0.0, 8.0], [1.0, 3.0, 0.0], [0.0, 2.0, 9.0], [7.0, 3.0, 1.0]]
    for row, length in zip(rewards, lengths, strict=True):
        row[length:] = [999.0] * (3 - length)  # Padding must not contribute reward.
    bootstrap = [True, False, True, False]
    batch = _batch(rewards, valid, bootstrap=bootstrap)
    # Both a bootstrappable truncation and a terminal truncation; the explicit
    # bootstrap/termination contract, not the truncation flag alone, selects it.
    batch["truncations"] = torch.tensor([[False], [False], [True], [True]])
    expected = torch.tensor(
        [
            sum(gamma**step * row[step] for step in range(length)) + (gamma**length * 4.0 if can_bootstrap else 0.0)
            for row, length, can_bootstrap in zip(rewards, lengths, bootstrap, strict=True)
        ]
    )
    loss, metrics = worker.forward_critic(batch)
    assert metrics["sampled_positive_reward_fraction"] == pytest.approx(6 / 9 if partial else 9 / 12)
    assert metrics["sampled_zero_reward_fraction"] == pytest.approx(3 / 9 if partial else 3 / 12)
    # d mean((Q-y)^2) / dQ at Q=0 reveals every sample's target, avoiding
    # cancellation between wrongly assigned rewards in an aggregate loss.
    derivative = torch.autograd.grad(loss, worker.model.last_q, retain_graph=True)[0]
    torch.testing.assert_close(derivative, -expected[:, None].expand(-1, 2) / 4)
    torch.testing.assert_close(loss, expected.square().mean())
    loss.backward()
    assert worker.model.q_head.bias.grad is not None
    assert all(parameter.grad is None for parameter in worker.model.actor.parameters())
    assert all(parameter.grad is None for parameter in worker.target_model.parameters())


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize(
    "bc_weight,q_weight", [(0.7, 0.4), (0.0, 0.4), (0.7, 0.0)], ids=["q-plus-bc", "q-only", "bc-only"]
)
def test_actor_gradient_matches_independent_q1_and_masked_bc_oracle(partial, bc_weight, q_weight):
    worker = _worker(3, bc_weight=bc_weight, q_weight=q_weight)
    logits = torch.tensor([0.2, -0.1, 0.3])
    q1 = torch.tensor([1.5, -0.5, 0.75])
    with torch.no_grad():
        worker.model.actor.weight[:, 0].copy_(logits)
        worker.model.q_head.weight.copy_(torch.stack((q1, -10 * q1)))
    valid = [[True, True, True], [True, not partial, not partial]]
    reference = [[0.7, -0.6, 0.1], [-0.4, 100.0 if partial else 0.2, -100.0 if partial else -0.3]]
    batch = _batch(
        [[0.0] * 3] * 2, valid, bootstrap=[False, False], reference=reference, actions=[[20.0] * 3] * 2
    )  # BC must use the teacher, not replay actions.
    mask = torch.tensor(valid)
    action = logits.tanh()
    ref = torch.tensor(reference)
    expected_bc = (((action - ref) ** 2) * mask).sum() / mask.sum()
    expected_q = (action * q1).sum()
    expected_gradient = (-q_weight * q1 + bc_weight * 2 * ((action - ref) * mask).sum(0) / mask.sum()) * (
        1 - action.square()
    )
    loss, _, metrics = worker.forward_actor(batch)
    gradient = torch.autograd.grad(loss, worker.model.actor.weight)[0][:, 0]
    torch.testing.assert_close(loss, -q_weight * expected_q + bc_weight * expected_bc)
    torch.testing.assert_close(gradient, expected_gradient)
    assert metrics["bc_loss"] == pytest.approx(float(expected_bc))
    # Actor optimization uses Q1, while the critic's TD target uses min(Q1,Q2).
    with torch.no_grad():
        worker.model.q_head.weight[1].mul_(-100)
    changed_loss = worker.forward_actor(batch)[0]
    changed_gradient = torch.autograd.grad(changed_loss, worker.model.actor.weight)[0][:, 0]
    torch.testing.assert_close(changed_loss, loss)
    torch.testing.assert_close(changed_gradient, gradient)


def _one_upstream_update(rewards, *, q_weight, learning_rate_scale=1.0):
    worker = _worker(1, q_weight=q_weight)
    batch = _batch([[value] for value in rewards], [[True], [True]], bootstrap=[False, False], actions=[[1.0], [-1.0]])
    worker.optimizer = torch.optim.SGD(worker.model.actor.parameters(), lr=0.1 * learning_rate_scale)
    worker.qf_optimizer = torch.optim.SGD(worker.model.q_head.parameters(), lr=0.2 * learning_rate_scale)
    worker.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(worker.optimizer, lambda _: 1.0)
    worker.qf_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(worker.qf_optimizer, lambda _: 1.0)
    worker._world_size, worker.gradient_accumulation, worker.critic_actor_ratio = 1, 1, 1
    worker.update_step = 0
    worker.device = worker.model.actor.weight.device
    worker.enable_drq, worker.target_model_initialized = False, False
    worker.alpha_optimizer, worker.entropy_temp = None, SimpleNamespace(alpha=0.0)
    worker.tracking = SimpleNamespace(update=lambda *args, **kwargs: None)
    worker.buffer_dataloader_iter = iter([batch])
    metrics = worker.update_one_epoch()
    # One SGD critic step from zero: w=.2*(r(+1)-r(-1))/2, b=.2*sum(r)/2.
    slope = 0.1 * learning_rate_scale * (rewards[0] - rewards[1])
    bias = 0.1 * learning_rate_scale * sum(rewards)
    torch.testing.assert_close(worker.model.q_head.weight, torch.full((2, 1), slope))
    torch.testing.assert_close(worker.model.q_head.bias, torch.full((2,), bias))
    # At tanh(0)=teacher=0, BC's derivative is zero and da/dlogit=1.
    torch.testing.assert_close(
        worker.model.actor.weight, torch.tensor([[0.1 * learning_rate_scale * q_weight * slope]])
    )
    assert metrics["sac/critic_loss"] == pytest.approx(sum(r * r for r in rewards) / 2)
    assert metrics["critic/sampled_positive_reward_fraction"] == sum(r > 0 for r in rewards) / 2
    assert metrics["critic/sampled_zero_reward_fraction"] == sum(r == 0 for r in rewards) / 2
    return float(worker.model.actor.weight.detach().item())


def test_real_upstream_update_detects_missing_or_misassigned_reward_and_disconnected_q():
    # Same observation and action pair in every run; change only the causal input.
    positive = _one_upstream_update([1.0, 0.0], q_weight=1.0)
    permuted = _one_upstream_update([0.0, 1.0], q_weight=1.0)
    zero_reward = _one_upstream_update([0.0, 0.0], q_weight=1.0)
    no_q_positive = _one_upstream_update([1.0, 0.0], q_weight=0.0)
    no_q_permuted = _one_upstream_update([0.0, 1.0], q_weight=0.0)
    no_learning = _one_upstream_update([1.0, 0.0], q_weight=1.0, learning_rate_scale=0.0)
    assert positive > 0 > permuted
    assert positive == -permuted
    assert zero_reward == no_q_positive == no_q_permuted == no_learning == 0.0
