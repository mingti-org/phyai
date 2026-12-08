from types import SimpleNamespace

import pytest
import torch

from enactive.training.rl.common.rlt_journal import PAIRED_TERMINAL_EVIDENCE, EpisodeJournal


@pytest.mark.parametrize("terminal", ["matched", "wrong_result", "wrong_authority", "stale", "missing"])
def test_terminal_reward_requires_the_executors_final_receipt(tmp_path, terminal):
    journal = EpisodeJournal(tmp_path)
    authority = {"executor_id": "executor", "lease_id": "lease", "episode_id": 1, "generation": 3}
    journal.begin("episode", {"terminal_semantics": PAIRED_TERMINAL_EVIDENCE})
    journal.append(
        "episode",
        0,
        {
            "result_id": "action",
            "execution_authority": authority,
            "q_eligible": True,
            "valid_count": 2,
            "next_obs": {"proprio": torch.zeros(14)},
        },
    )
    if terminal != "missing":
        journal.record_terminal_receipt(
            "episode",
            {
                "status": "missing" if terminal == "stale" else "observed",
                "owner": "model",
                "result_id": "earlier-action" if terminal == "wrong_result" else "action",
                "execution_authority": {**authority, "generation": 2} if terminal == "wrong_authority" else authority,
                "next_obs": {"proprio": torch.ones(14)},
                "feedback_after": torch.ones(14),
            },
        )
    journal.finalize("episode", "success")
    _, rows, label = journal.read("episode")
    if terminal == "matched":
        assert label["reliable"]
        assert len(rows) == 1
        assert rows[-1]["rewards"].tolist() == [0.0, 1.0]
        assert rows[-1]["terminated"] and not rows[-1]["bootstrap"]
        torch.testing.assert_close(rows[-1]["next_obs"]["proprio"], torch.ones(14))
    else:
        assert not label["reliable"] and rows == []


def test_executed_replay_masks_critic_tail_and_requested_replay_retains_it():
    pytest.importorskip("rlinf")
    from rlinf.models.embodiment.base_policy import ForwardType

    from enactive.training.rl.policies.rlt import RLTActorCritic

    model = RLTActorCritic(
        {
            "z_dim": 2,
            "proprio_dim": 2,
            "action_dim": 2,
            "chunk_size": 2,
            "hidden_dim": 4,
            "action_encoding": {
                "version": "direct_affine_v1",
                "scale": [1.0, 1.0],
                "center": [0.0, 0.0],
                "source_to_robot_scale": [1.0, 1.0],
                "source_to_robot_offset": [0.0, 0.0],
            },
        },
        critic_mask_execution=True,
    )

    class QHead(torch.nn.Module):
        def forward(self, state, actions):
            return actions.sum(dim=-1, keepdim=True).expand(-1, 2)

    model.q_head = QHead()
    obs = {"z_rl": torch.zeros(1, 2), "proprio": torch.zeros(1, 2), "valid_mask": torch.tensor([[True, False]])}
    action = torch.tensor([[[1.0, 2.0], [100.0, 100.0]]])
    torch.testing.assert_close(model(ForwardType.SAC_Q, obs, action), torch.tensor([[3.0, 3.0]]))
    model.critic_mask_execution = False
    torch.testing.assert_close(model(ForwardType.SAC_Q, obs, action), torch.tensor([[203.0, 203.0]]))


def test_worker_latches_replay_readiness_and_caps_later_updates():
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf

    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create({
        "training": {
            "vla_warmup": {
                "min_replay_records": 8,
                "warmup_post_collect_updates": 10,
            },
            "utd_ratio": 2.0,
        },
        "algorithm": {"replay_buffer": {"sample_window_size": 1}, "critic_actor_ratio": 2},
    })
    worker.critic_actor_ratio = 2
    worker.update_step = 0
    worker.replay_seeded = False
    worker.replay_buffer = SimpleNamespace(
        size=2, _trajectory_id_list=[1, 2],
        _trajectory_index={1: {"num_samples": 50}, 2: {"num_samples": 7}},
    )
    assert worker._episode_update_budget(4) == 0
    assert not worker.replay_seeded
    worker.replay_buffer._trajectory_index[2]["num_samples"] = 8
    assert worker._episode_update_budget(4) == 10
    assert worker.replay_seeded
    worker.update_step = 10
    worker.replay_buffer._trajectory_index[2]["num_samples"] = 6
    assert worker._episode_update_budget(4) == 2
