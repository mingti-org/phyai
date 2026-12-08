"""Request-level critic inputs retain tails despite post-execution termination."""

from copy import deepcopy

import pytest
import torch

pytest.importorskip("rlinf")
from rlinf.models.embodiment.base_policy import ForwardType
from enactive.training.rl.common.rlt_replay import episode_trajectory
from enactive.training.rl.policies.rlt import RLTActorCritic
from tools.ci.test_rlt_session import config, row


def test_terminal_prefix_retains_full_request_but_not_unobserved_rewards():
    sample = row(2)
    sample["requested_chunk_normalized"][2] = torch.tensor([0.7, -0.8])
    sample["rewards"] = torch.tensor([0.0, 1.0])
    trajectory = episode_trajectory([sample], chunk_size=3, action_dim=2, policy_version=0)
    torch.testing.assert_close(trajectory.actions[0, 0], sample["requested_chunk_normalized"])
    assert trajectory.rewards[0, 0].tolist() == [0.0, 1.0, 0.0]
    assert trajectory.forward_inputs["valid_mask"][0, 0].tolist() == [True, True, False]
    assert not trajectory.forward_inputs["bootstrap"].any()


@pytest.mark.parametrize("damage", ["missing", "short", "prefix", "nan"])
def test_partial_request_provenance_is_required(damage):
    sample = row(2)
    if damage == "missing":
        sample.pop("requested_chunk_normalized")
    elif damage == "short":
        sample["requested_chunk_normalized"] = sample["requested_normalized"]
    elif damage == "prefix":
        sample["requested_chunk_normalized"][0, 0] += 0.1
    else:
        sample["requested_chunk_normalized"][2, 0] = float("nan")
    with pytest.raises(ValueError, match="requested|request prefix"):
        episode_trajectory([sample], chunk_size=3, action_dim=2, policy_version=0)


def test_full_receipt_needs_no_reconstructed_tail():
    sample = row()
    sample.pop("requested_chunk_normalized")
    trajectory = episode_trajectory([sample], chunk_size=3, action_dim=2, policy_version=0)
    torch.testing.assert_close(trajectory.actions[0, 0], sample["requested_normalized"])


def test_real_critic_is_independent_of_historical_mask_and_keeps_tail_gradient():
    torch.manual_seed(47)
    model = RLTActorCritic(config())
    obs = row(2)["obs"]
    actions = torch.full((1, 3, 2), 0.3, requires_grad=True)
    seen = []
    hook = model.q_head.register_forward_pre_hook(lambda _, args: seen.append(args[1].detach().clone()))
    try:
        full = model(ForwardType.SAC_Q, obs, actions)
        masked = model(ForwardType.SAC_Q, {**deepcopy(obs), "valid_mask": torch.tensor([[True, True, False]])}, actions)
    finally:
        hook.remove()
    assert torch.equal(full, masked)
    assert all(torch.equal(x, actions.detach().flatten(1)) for x in seen)
    gradient = torch.autograd.grad(masked.sum(), actions)[0]
    assert gradient[0, 2].abs().sum() > 0
