"""Schedule-only resume migration and privacy-limited W&B metrics."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from enactive.training.rl.common.rlt_tracking import RLTTracking


def test_resume_allows_only_explicit_update_budget_change(tmp_path):
    old = {"actor": {"scale": 0.3}, "feature": {"sha": "fixed"}, "algorithm": {"update_epoch": 8, "lr": 0.0003}}
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "complete").write_text("ok")
    torch.save({"contract": contract_digest(old), "contract_payload": old}, snapshot / "runner.pt")
    current = deepcopy(old)
    current["algorithm"]["update_epoch"] = 32
    training = {"resume_dir": str(snapshot)}
    with pytest.raises(ValueError, match="explicitly"):
        resume_contracts(current, training)
    training["resume_allow_schedule_change"] = True
    accepted = resume_contracts(current, training)
    assert set(accepted) == {contract_digest(old), contract_digest(current)}
    changed = deepcopy(current)
    changed["actor"]["scale"] = 0.5
    with pytest.raises(ValueError, match="Only"):
        resume_contracts(changed, training)
    torch.save({"contract": "wrong", "contract_payload": old}, snapshot / "runner.pt")
    with pytest.raises(ValueError, match="does not match"):
        resume_contracts(current, training)


def test_wandb_logs_updates_episode_outcomes_and_no_private_config(tmp_path, monkeypatch):
    calls = []

    class Run:
        url = "https://wandb.ai/team/cobot-rlt/runs/test"
        summary = {}

        def define_metric(self, *args, **kwargs):
            pass

        def log(self, metrics):
            calls.append(metrics)

        def finish(self):
            calls.append("finished")

    captured = {}

    def init(**kwargs):
        captured.update(kwargs)
        return Run()

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Settings=lambda **kwargs: kwargs))
    cfg = OmegaConf.create(
        {
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "training": {
                "wandb": {"enabled": True, "project": "cobot-rlt", "entity": "team"},
                "resume_dir": "/private/snapshot",
            },
            "algorithm": {
                "update_epoch": 32,
                "critic_actor_ratio": 2,
                "lr": 0.0003,
                "gamma": 0.96,
                "bc_weight": 5,
                "q_weight": 0.1,
                "reference_dropout_prob": 0.5,
            },
            "summary": {"chunk_size": 25},
            "model": {"compute_precision": "bf16", "parameter_precision": "bf16"},
            "contract_digest": "abc",
            "env": {"train": {"mode": "mock"}},
        }
    )
    logger = RLTTracking(cfg)
    logger.update({"sac/critic_loss": torch.tensor(0.5), "bad": float("nan")}, critic_updates=41, actor_updates=11)
    logger.episode(
        {"outcome": "success", "reliable": True, "chunks": 12},
        {"critic_updates": 72, "actor_updates": 18, "replay_episodes": 6, "replay_size": 216},
    )
    assert captured["config"]["critic_updates_per_episode"] == 32
    assert captured["config"]["actor_updates_per_episode"] == 16
    assert "/private" not in json.dumps(captured["config"])
    assert calls[0]["train/critic_updates"] == 41 and "bad" not in calls[0]
    assert calls[1]["episode/success"] == 1
    assert json.loads((tmp_path / "tracking.json").read_text())["url"] == Run.url
    assert len((tmp_path / "training_updates.jsonl").read_text().splitlines()) == 2
    logger.close()
    assert calls[-1] == "finished"
