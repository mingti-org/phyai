"""Official loss parity and durable labeled-episode replay contracts."""

from contextlib import nullcontext
from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
from enactive.training.rl.common.rlt_journal import EpisodeJournal
from enactive.training.rl.common.rlt_replay import episode_trajectory
from enactive.training.rl.policies.rlt import RLTActorCritic


def config():
    return {
        "z_dim": 8,
        "proprio_dim": 2,
        "action_dim": 2,
        "chunk_size": 3,
        "hidden_dim": 16,
        "action_encoding": {
            "version": "chunk_anchor_v1",
            "delta_mask": [True, True],
            "scale": [1.0, 1.0],
            "center": [0.0, 0.0],
            "source_to_robot_scale": [1.0, 1.0],
            "source_to_robot_offset": [0.0, 0.0],
        },
    }


def row(count=3):
    obs = {"z_rl": torch.randn(1, 8), "proprio": torch.zeros(1, 2), "ref_chunk": torch.randn(1, 3, 2) * 0.1}
    return {
        "obs": obs,
        "next_obs": deepcopy(obs),
        "requested_normalized": torch.ones(count, 2) * 0.4,
        "requested_chunk_normalized": torch.ones(3, 2) * 0.4,
        "requested_physical": torch.ones(count, 2) * 0.4,
        "executed_physical": torch.ones(count, 2) * 0.1,
        "robot_targets": torch.ones(count, 2) * 0.1,
        "valid_count": count,
        "source": "actor",
        "q_eligible": True,
        "terminated": True,
        "bootstrap": False,
        "rewards": torch.zeros(count),
    }


class LossContext:
    _accelerator_type = None
    torch_dtype = torch.float32
    worker_timer = staticmethod(lambda *args, **kwargs: nullcontext())

    def __init__(self, model):
        self.model, self.target_model = model, deepcopy(model).requires_grad_(False)
        self.cfg = OmegaConf.create(
            {
                "actor": {"model": {"native_actor": config(), "num_action_chunks": 3, "action_dim": 2}},
                "env": {"train": {"env_type": "real"}},
                "algorithm": {
                    "gamma": 0.96,
                    "q_weight": 0.1,
                    "bc_weight": 5.0,
                    "reference_dropout_prob": 0.5,
                    "bootstrap_type": "standard",
                    "q_head_type": "default",
                },
            }
        )


class NativeLoss(NativeRLTMaskedLoss, LossContext):
    pass


class OfficialLoss(RLTACLossMixin, LossContext):
    pass


def test_full_chunk_losses_and_gradients_match_official_rlt_exactly():
    torch.manual_seed(12)
    native = NativeLoss(RLTActorCritic(config()))
    official = OfficialLoss(deepcopy(native.model))
    replay = TrajectoryReplayBuffer(seed=1234, enable_cache=True, cache_size=200, sample_window_size=200)
    try:
        replay.add_trajectories([episode_trajectory([row(), row()], chunk_size=3, action_dim=2, policy_version=0)])
        batch = replay.sample(2)
        for name in ("forward_critic", "forward_actor"):
            torch.manual_seed(777)
            actual = getattr(native, name)(batch)[0]
            torch.manual_seed(777)
            expected = getattr(official, name)(batch)[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            native.model.zero_grad()
            official.model.zero_grad()
            actual.backward()
            expected.backward()
            for a, b in zip(native.model.parameters(), official.model.parameters(), strict=True):
                if a.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    finally:
        replay.close()


def test_journal_recovers_unlabeled_episode_and_replay_uses_requests(tmp_path):
    journal = EpisodeJournal(tmp_path)
    journal.begin("episode", {"contract": "test", "policy_version": 3})
    journal.append("episode", 0, row(2))
    recovered = EpisodeJournal(tmp_path)
    assert recovered.pending() == ["episode"]
    recovered.finalize("episode", "success")
    recovered.finalize("episode", "success")  # idempotent label
    with pytest.raises(ValueError, match="already finalized"):
        recovered.finalize("episode", "failure")
    _, rows, _ = recovered.read("episode")
    assert rows[0]["rewards"].tolist() == [0.0, 1.0]
    replay = TrajectoryReplayBuffer(seed=1, enable_cache=True, cache_size=200, sample_window_size=200)
    try:
        replay.add_trajectories([episode_trajectory(rows, chunk_size=3, action_dim=2, policy_version=3)])
        batch = replay.sample(256)
        assert batch["actions"].shape == (1, 3, 2)
        assert batch["actions"][0, :2].eq(0.4).all()
        assert batch["forward_inputs"]["executed_physical"][0, :2].eq(0.1).all()
        assert batch["forward_inputs"]["valid_mask"][0].tolist() == [True, True, False]
        assert batch["actions"][0, 2].eq(0.4).all()
        loss = NativeLoss(RLTActorCritic(config()))
        assert torch.isfinite(loss.forward_actor(batch)[0])
        assert torch.isfinite(loss.forward_critic(batch)[0])
    finally:
        replay.close()


def test_unreliable_or_discarded_episodes_never_supply_training_rows(tmp_path):
    journal = EpisodeJournal(tmp_path)
    for identity, outcome, reliable in (("lost-receipt", "success", False), ("discard", "discard", True)):
        journal.begin(identity, {})
        journal.append(identity, 0, row())
        journal.finalize(identity, outcome, reliable=reliable)
        assert journal.read(identity)[1] == []


def test_env_worker_remains_responsive_while_operator_start_is_pending(tmp_path):
    import asyncio
    import threading
    import time
    from types import SimpleNamespace
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

    release, entered = threading.Event(), threading.Event()

    class WaitingEnvironment:
        recorder = None

        def begin_episode(self):
            entered.set()
            release.wait(timeout=2)
            return None

        def close(self):
            release.set()

    worker = object.__new__(EnactiveRLTEnvWorker)
    worker.environment = WaitingEnvironment()
    worker.journal = EpisodeJournal(tmp_path)
    worker.cfg = SimpleNamespace()
    channel = SimpleNamespace(put=lambda *args, **kwargs: None)

    async def exercise():
        begin = time.monotonic()
        task = asyncio.create_task(worker.collect(channel, channel))
        await asyncio.sleep(0.05)
        try:
            assert entered.is_set()
            assert time.monotonic() - begin < 0.8
        finally:
            worker.stop()
        assert await asyncio.wait_for(task, timeout=1) == {"closed": True}

    asyncio.run(exercise())


def test_pending_episode_recovery_preserves_video_and_next_collection_uses_new_identity(tmp_path):
    import asyncio
    from types import SimpleNamespace
    import numpy as np
    from enactive.training.rl.common.episode_artifacts import EpisodeArtifacts
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

    journal = EpisodeJournal(tmp_path / "journal")
    journal.begin("interrupted", {"contract": "same", "policy_version": 7})
    previous = EpisodeArtifacts(tmp_path / "episodes/interrupted", enabled=True)
    evidence = previous.root / "evidence.txt"
    evidence.write_text("preserve interrupted evidence")
    worker = object.__new__(EnactiveRLTEnvWorker)
    worker.cfg = OmegaConf.create(
        {
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "training": {"save_video": True},
            "contract_digest": "same",
            "rollout": {"mode": "vla"},
        }
    )
    worker.journal = journal
    raw = {"episode_id": 42, "rgb_views": {"base": np.zeros((16, 16, 3), dtype=np.uint8)}, "proprio_state": np.zeros(2)}
    worker.environment = SimpleNamespace(
        begin_episode=lambda: raw,
        update_status=lambda **kwargs: None,
        await_outcome=lambda: "discard",
        complete_label=lambda: None,
        active=False,
    )

    async def infer(*args):
        return {"policy_version": 7}

    worker._infer = infer
    requests = SimpleNamespace(put=lambda *args, **kwargs: None)
    recovered = asyncio.run(worker.collect(requests, object()))
    assert recovered == {"episode_id": "interrupted", "recovered_pending": True}
    assert journal.pending() == []
    collected = asyncio.run(worker.collect(requests, object()))
    directory = tmp_path / "episodes" / collected["episode_id"]
    assert (directory / "video.json").is_file()
    assert (directory / "view-0.mp4").stat().st_size > 0
    assert evidence.read_text() == "preserve interrupted evidence"
    assert set(journal.finalized()) == {"interrupted", collected["episode_id"]}
