"""Fixed heldout episodes must be selected before any simulator execution."""

from types import SimpleNamespace

import pytest

from enactive.runtime.client import deploy
from enactive.runtime.simulator.base import EpisodeSpec


def _backend():
    executed = []
    backend = SimpleNamespace(
        episodes=lambda: [EpisodeSpec(episode_id=str(i), instruction="test") for i in range(4)],
        reset=lambda spec: executed.append(spec.episode_id), reset_episode_history=lambda: None,
        close=lambda: None,
    )
    return backend, executed


def test_explicit_episode_selection_executes_only_requested_ids_in_order(tmp_path, monkeypatch):
    backend, executed = _backend()
    monkeypatch.setattr("enactive.core.common.episode_scheduler_protocol.SchedulerClient.from_environment", lambda: None)
    monkeypatch.setattr(deploy, "_write_summary", lambda *args, run_summary, **kwargs: run_summary)

    def run_one(*args, spec, episode_index, **kwargs):
        return dict(episode_index=episode_index, folder=spec.episode_id, episode_id=spec.episode_id,
                    instruction=spec.instruction, num_act_calls=1, stopped_by_model=False,
                    end_reason="max_steps", termination_kind="max_steps", final_pose_xyyaw=[], wall_time_s=0.)

    monkeypatch.setattr(deploy, "_run_one_episode", run_one)
    client = SimpleNamespace(end_episode=lambda **kwargs: None)
    result = deploy.run_episodes(backend, client, tmp_path, episode_ids=["3", "2"])
    assert executed == ["3", "2"]
    assert [row["episode_id"] for row in result] == executed


@pytest.mark.parametrize("ids", [[], ["2", "2"], ["unknown"]])
def test_invalid_selection_fails_before_executing_any_episode(tmp_path, monkeypatch, ids):
    backend, executed = _backend()
    monkeypatch.setattr("enactive.core.common.episode_scheduler_protocol.SchedulerClient.from_environment", lambda: None)
    with pytest.raises(ValueError, match="unique known episodes"):
        deploy.run_episodes(backend, None, tmp_path, episode_ids=ids)
    assert not executed


@pytest.mark.parametrize("scheduled", [True, False])
def test_explicit_selection_rejects_another_episode_owner(tmp_path, monkeypatch, scheduled):
    backend, executed = _backend()
    monkeypatch.setattr("enactive.core.common.episode_scheduler_protocol.SchedulerClient.from_environment",
                        lambda: object() if scheduled else None)
    with pytest.raises(ValueError, match="finite evaluation"):
        deploy.run_episodes(backend, None, tmp_path, episode_ids=["2"],
                            dashboard=None if scheduled else object())
    assert not executed
