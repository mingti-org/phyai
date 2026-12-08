"""The critic filter for cobot_sync rows, and the journal round trip that carries the evidence."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("rlinf")

from enactive.training.rl.common.rlt_journal import EpisodeJournal
from enactive.training.rl.common.rlt_replay import eligible_model_rows, episode_trajectory


def row(source="actor", **extra):
    obs = {"z_rl": torch.zeros(1, 4), "proprio": torch.zeros(1, 2), "ref_chunk": torch.zeros(1, 3, 2)}
    base = {
        "obs": obs,
        "next_obs": obs,
        "requested_normalized": torch.zeros(3, 2),
        "requested_physical": torch.zeros(3, 2),
        "executed_physical": torch.zeros(3, 2),
        "robot_targets": torch.zeros(3, 2),
        "valid_count": 3,
        "source": source,
    }
    base.update(extra)
    return base


def test_rows_without_explicit_q_eligibility_are_rejected():
    vla, actor = row("vla"), row("actor")
    assert eligible_model_rows([vla, actor]) == []


@pytest.mark.parametrize("source", ["actor", "vla"])
def test_only_an_explicit_true_keeps_a_model_row_for_the_critic(source):
    keep = row(source, q_eligible=True)
    drop = [row(source, q_eligible=value) for value in (False, None, "yes", 1, 0)]
    assert eligible_model_rows([keep, *drop]) == [keep]


def test_a_cut_off_row_is_left_out_but_its_neighbours_stay():
    a, cut, b = row(q_eligible=True), row(q_eligible=False, q_reason="handover:owner_human"), row(q_eligible=True)
    assert eligible_model_rows([a, cut, b]) == [a, b]


def test_filtering_does_not_mutate_or_drop_the_original_list():
    rows = [row(q_eligible=True), row(q_eligible=False)]
    snapshot = list(rows)
    eligible_model_rows(rows)
    assert rows == snapshot and rows[1]["q_eligible"] is False


@pytest.mark.parametrize("source", ["human", "mixed", "unknown", None])
def test_non_model_sources_never_reach_the_critic_whatever_they_claim(source):
    assert eligible_model_rows([row(source, q_eligible=True)]) == []


def test_confirmed_vla_and_actor_rows_share_the_replay_path():
    rows = [row("vla", q_eligible=True), row("actor", q_eligible=True)]
    assert eligible_model_rows(rows) == rows


def prepared(rows):
    out = []
    for index, item in enumerate(rows):
        item = dict(item)
        item["rewards"] = torch.zeros(3)
        item["terminated"] = index == len(rows) - 1
        item["bootstrap"] = not item["terminated"]
        out.append(item)
    return out


def test_a_trajectory_built_after_filtering_contains_only_eligible_chunks():
    rows = prepared([row(q_eligible=True), row(q_eligible=False), row(q_eligible=True)])
    trajectory = episode_trajectory(eligible_model_rows(rows), chunk_size=3, action_dim=2, policy_version=1)
    assert trajectory.actions.shape[0] == 2


def journal_with(tmp_path, rows, outcome):
    journal = EpisodeJournal(tmp_path)
    journal.begin("ep", {"contract": "c", "policy_version": 1, "environment_episode_id": "1"})
    for index, item in enumerate(rows):
        journal.record_intent(
            "ep", index, {"obs": {}, "requested_normalized": 0, "requested_physical": 0, "policy_version": 1}
        )
        journal.append("ep", index, item)
    journal.finalize("ep", outcome, reliable=True)
    return journal.read("ep")[1]


@pytest.mark.parametrize("source", ["actor", "vla"])
def test_if_the_last_row_is_cut_off_the_terminal_reward_is_not_moved_to_an_earlier_chunk(tmp_path, source):
    """P2: a reward earned during a human takeover must not be credited to an earlier actor chunk.

    Goes through the REAL journal.read, which stamps `terminated` and the success reward onto rows[-1]; the filter
    then drops that row, and what remains must be non-terminal, bootstrapped and reward-free.
    """
    rows = journal_with(
        tmp_path, [row(source, q_eligible=True), row(source, q_eligible=True), row(source, q_eligible=False)], "success"
    )
    assert rows[-1]["terminated"] is True and float(rows[-1]["rewards"][-1]) == 1.0  # what read() really does
    kept = eligible_model_rows(rows)
    assert len(kept) == 2
    assert [bool(r["terminated"]) for r in kept] == [False, False]
    assert all(float(r["rewards"].sum()) == 0.0 for r in kept)
    assert all(r["bootstrap"] is True for r in kept)


def test_when_the_last_row_is_eligible_it_keeps_the_terminal_reward(tmp_path):
    rows = journal_with(tmp_path, [row(q_eligible=True), row(q_eligible=False), row(q_eligible=True)], "success")
    kept = eligible_model_rows(rows)
    assert len(kept) == 2 and kept[-1]["terminated"] is True and float(kept[-1]["rewards"][-1]) == 1.0
    assert kept[0]["bootstrap"] is True


def test_evidence_fields_survive_the_journal_round_trip(tmp_path):
    journal = EpisodeJournal(tmp_path)
    journal.begin("ep", {"contract": "c", "policy_version": 1, "environment_episode_id": "1"})
    evidence = [{"kind": "cobot_sync_forward_v1", "forward": "confirmed", "hardware_ack": False}]
    journal.record_intent("ep", 0, {"obs": {}, "requested_normalized": 0, "requested_physical": 0, "policy_version": 1})
    journal.append(
        "ep",
        0,
        row(
            q_eligible=False,
            q_reason="handover:owner_human",
            forward_evidence=evidence,
            handover={"reason": "owner_human", "executed_steps": 1},
        ),
    )
    journal.finalize("ep", "success", reliable=True)
    _, rows, label = journal.read("ep")
    assert label == {"outcome": "success", "reliable": True}
    assert rows[0]["q_eligible"] is False and rows[0]["forward_evidence"] == evidence
    assert rows[0]["handover"]["executed_steps"] == 1
    assert eligible_model_rows(rows) == []  # kept in the journal, out of the critic
