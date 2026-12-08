"""Contract fixtures for executed ARX replay, using the real RLinf storage path."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from enactive.training.rl.common.rlt_arx_replay import (
    ARX_REPLAY_SEMANTICS,
    EXECUTED_CRITIC_ACTION,
    MEASURED_CRITIC_ACTION,
    eligible_arx_rows,
    validate_arx_replay_contract,
)
from enactive.training.rl.common.rlt_journal import EpisodeJournal, contract_digest
from enactive.training.rl.common.rlt_replay import REPLAY_SEMANTICS, episode_trajectory

pytest.importorskip("rlinf")

CHUNK_SIZE = 3
ACTION_DIM = 14
GRIPPERS = [6, 13]


@pytest.fixture
def replay_contract():
    return {
        "replay_semantics": ARX_REPLAY_SEMANTICS,
        "critic_action": EXECUTED_CRITIC_ACTION,
        "actor": {
            "chunk_size": CHUNK_SIZE,
            "action_dim": ACTION_DIM,
            "action_encoding": {
                "version": "chunk_anchor_v1",
                "delta_mask": [dim not in GRIPPERS for dim in range(ACTION_DIM)],
                "center": [0.125 if dim in GRIPPERS else 0.0 for dim in range(ACTION_DIM)],
                "scale": [0.5] * ACTION_DIM,
                "source_to_robot_scale": [-2.0, 2.0] * (ACTION_DIM // 2),
                "source_to_robot_offset": [0.25] * ACTION_DIM,
            },
        },
    }


@pytest.fixture
def encoding(replay_contract):
    return RLTActionEncoding(ACTION_DIM, replay_contract["actor"]["action_encoding"])


@pytest.fixture
def row(encoding):
    count = 2
    obs = {
        "z_rl": torch.zeros(1, 8),
        "proprio": torch.ones(1, ACTION_DIM),
        "ref_chunk": torch.full((1, CHUNK_SIZE + 2, ACTION_DIM), 0.125),
    }
    request_source = torch.full((count, ACTION_DIM), 0.375)
    submitted_robot = encoding.to_robot(request_source).clamp(-0.25, 0.75)
    return {
        "source": "actor",
        "valid_count": count,
        "obs": obs,
        "next_obs": {**obs, "proprio": torch.full((1, ACTION_DIM), 0.5)},
        "result_id": "executor-receipt",
        "q_eligible": True,
        "requested_physical": request_source,
        "requested_normalized": encoding.encode(request_source[None], obs["proprio"])[0],
        "executed_physical": submitted_robot.numpy(),
        "robot_targets": submitted_robot.tolist(),
        "feedback_after": torch.full((ACTION_DIM,), 0.5).numpy(),
        "measured_qpos_after_steps": torch.full((count, ACTION_DIM), 0.625).numpy(),
        "rewards": torch.tensor([0.0, 0.0]),
        "terminated": False,
        "truncated": False,
        "bootstrap": True,
    }


def trajectory(rows, contract):
    return episode_trajectory(
        rows, chunk_size=CHUNK_SIZE, action_dim=ACTION_DIM, policy_version=7, contract=contract
    )


def test_executed_prefix_uses_submitted_robot_targets_and_keeps_request_audit(row, encoding, replay_contract):
    request = row["requested_physical"]
    full_request = torch.cat((request, torch.full((1, ACTION_DIM), 0.875)))
    full_normalized = encoding.encode(full_request[None], row["obs"]["proprio"])[0]
    result = trajectory(
        [row, {**row, "requested_chunk_physical": full_request, "requested_chunk_normalized": full_normalized}],
        replay_contract,
    )
    assert result.model_weights_id == "7"
    assert result.actions.shape == (2, 1, CHUNK_SIZE, ACTION_DIM)
    inputs = result.forward_inputs
    robot_actions = encoding.decode_robot(result.actions[:, 0], row["obs"]["proprio"])
    torch.testing.assert_close(robot_actions[:, :2], torch.tensor(row["robot_targets"]).expand(2, -1, -1))
    assert result.actions[:, :, 2].count_nonzero() == 0
    assert inputs["valid_mask"].tolist() == [[[True, True, False]]] * 2
    assert inputs["requested_chunk_mask"].tolist() == [[[True, True, False]], [[True, True, True]]]
    torch.testing.assert_close(inputs["requested_chunk_physical"][0, 0, :2], request)
    torch.testing.assert_close(inputs["requested_chunk_normalized"][1, 0], full_normalized)


@pytest.mark.parametrize("truncated", [False, True])
def test_actual_end_keeps_observation_reward_and_bootstrap(row, replay_contract, truncated):
    row.update(
        end_result={"status": "observed", "result_id": row["result_id"], "source": row["source"]},
        rewards=torch.tensor([0.0, float(not truncated)]),
        terminated=not truncated,
        truncated=truncated,
        bootstrap=truncated,
    )
    result = trajectory([row], replay_contract)
    torch.testing.assert_close(result.next_obs["proprio"][0], row["next_obs"]["proprio"])
    assert result.rewards.tolist() == [[[0.0, float(not truncated), 0.0]]]
    assert result.terminations.item() is not truncated
    assert result.truncations.item() is truncated
    assert result.dones.item() is True
    assert result.forward_inputs["bootstrap"].item() is truncated


def test_legacy_journal_terminal_without_paired_evidence_is_rejected(tmp_path, row, replay_contract):
    journal = EpisodeJournal(tmp_path)
    journal.begin("episode", {})
    journal.append("episode", 0, row)
    journal.finalize("episode", "success")
    _, rows, _ = journal.read("episode")
    with pytest.raises(ValueError, match="paired journal evidence"):
        trajectory(rows, replay_contract)
    rows[0]["end_result"] = {"status": "observed", "result_id": "other-receipt"}
    with pytest.raises(ValueError, match="does not match the execution receipt"):
        trajectory(rows, replay_contract)


def test_measured_critic_anchors_feedback_and_keeps_vla_reference(row, encoding, replay_contract):
    executed = trajectory([row], replay_contract)
    measured_contract = {**replay_contract, "critic_action": MEASURED_CRITIC_ACTION}
    measured = trajectory([row], measured_contract)
    decoded = encoding.decode_robot(measured.actions[0], row["obs"]["proprio"])
    torch.testing.assert_close(decoded[0, :2], torch.from_numpy(row["measured_qpos_after_steps"]))
    torch.testing.assert_close(measured.curr_obs["ref_chunk"], executed.curr_obs["ref_chunk"])


@pytest.mark.parametrize("positions", [None, [[0.0] * ACTION_DIM], [[float("nan")] * ACTION_DIM] * 2])
def test_measured_mode_requires_complete_step_feedback(row, replay_contract, positions):
    row["measured_qpos_after_steps"] = positions
    with pytest.raises(ValueError, match="measured_qpos_after_steps"):
        trajectory([row], {**replay_contract, "critic_action": MEASURED_CRITIC_ACTION})
    assert trajectory([row], replay_contract).actions.shape == (1, 1, CHUNK_SIZE, ACTION_DIM)


def test_measured_filter_keeps_the_terminal_reward_bound_to_its_original_window(row):
    missing = {**row, "measured_qpos_after_steps": None}
    options = {"critic_action": MEASURED_CRITIC_ACTION, "action_dim": ACTION_DIM}
    assert eligible_arx_rows([missing, row], **options) == [row]
    assert eligible_arx_rows([row, missing], **options) == []


def test_confirmed_windows_use_upstream_replay_storage(row, replay_contract):
    from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

    result = trajectory([row], replay_contract)
    buffer = TrajectoryReplayBuffer(seed=0, enable_cache=True, cache_size=2, sample_window_size=2)
    try:
        buffer.add_trajectories([result])
        batch = buffer.sample(1)
        torch.testing.assert_close(batch["actions"], result.actions[0])
        assert batch["forward_inputs"]["valid_mask"].tolist() == [[True, True, False]]
    finally:
        buffer.close()


def test_rejects_unconfirmed_windows_and_missing_request_prefix(row, replay_contract):
    rejected = [
        {**row, "source": "human"},
        {**row, "q_eligible": False},
        {**row, "handover": {"reason": "phase_boundary"}},
        {**row, "actor_preview": True},
        {**row, "result_id": None},
    ]
    assert eligible_arx_rows([*rejected, row], critic_action=EXECUTED_CRITIC_ACTION, action_dim=ACTION_DIM) == [row]
    for invalid in rejected:
        with pytest.raises(ValueError, match="confirmed.*receipt"):
            trajectory([invalid], replay_contract)
    damaged = deepcopy(row)
    damaged["requested_chunk_physical"] = row["requested_physical"] + 0.125
    with pytest.raises(ValueError, match="confirmed request prefix"):
        trajectory([damaged], replay_contract)


def test_persisted_contract_is_explicit_and_default_uses_full_request(tmp_path, row, encoding, replay_contract):
    from enactive.training.rl.rlinf.rlt_config import resume_contracts

    old = {**replay_contract, "replay_semantics": REPLAY_SEMANTICS, "critic_action": "requested_normalized"}
    for incompatible in (old, {}, {"critic_action": EXECUTED_CRITIC_ACTION}):
        with pytest.raises(ValueError, match="replay_semantics"):
            validate_arx_replay_contract(incompatible)
    bad = {**replay_contract, "critic_action": "requested_normalized"}
    with pytest.raises(ValueError, match="critic_action"):
        trajectory([row], bad)
    with pytest.raises(ValueError, match="replay_semantics"):
        trajectory([row], {})
    (tmp_path / "complete").touch()
    old["algorithm"] = replay_contract["algorithm"] = {"update_epoch": 4}
    torch.save({"contract": contract_digest(old), "contract_payload": old}, tmp_path / "runner.pt")
    with pytest.raises(ValueError, match="must match"):
        resume_contracts(replay_contract, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": True})
    new_digest = contract_digest(replay_contract)
    torch.save({"contract": new_digest, "contract_payload": replay_contract}, tmp_path / "runner.pt")
    assert resume_contracts(replay_contract, {"resume_dir": str(tmp_path)}) == [new_digest]
    with pytest.raises(ValueError, match="must match"):
        resume_contracts(
            {**replay_contract, "critic_action": MEASURED_CRITIC_ACTION},
            {"resume_dir": str(tmp_path), "resume_allow_schedule_change": True},
        )

    full = torch.cat((row["requested_physical"], torch.zeros(1, ACTION_DIM)))
    row.update(
        requested_chunk_physical=full,
        requested_chunk_normalized=encoding.encode(full[None], row["obs"]["proprio"])[0],
    )
    result = trajectory([row], None)
    explicit = trajectory([row], old)
    assert result.intervene_flags is None
    torch.testing.assert_close(result.actions, row["requested_chunk_normalized"][None, None])
    torch.testing.assert_close(result.actions, explicit.actions, rtol=0, atol=0)
    assert result.forward_inputs.keys() == explicit.forward_inputs.keys()


@pytest.mark.parametrize(("semantics", "critic_action", "expected_ids"), [
    ("confirmed_model_full_requests_v2", "requested_normalized", [None, "command", "ending"]),
    ("confirmed_robot_executed_windows_v1", EXECUTED_CRITIC_ACTION, ["command", "ending"]),
    ("confirmed_robot_executed_windows_v1", MEASURED_CRITIC_ACTION, ["ending"]),
    ("unknown_replay_v1", "requested_normalized", None),
])
def test_live_learner_and_snapshot_import_share_replay_semantics(
    tmp_path, row, encoding, replay_contract, semantics, critic_action, expected_ids,
):
    from omegaconf import OmegaConf

    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
    from enactive.training.rl.common.rlt_import import imported_episodes, prepare_replay_import
    from enactive.training.rl.common.rlt_journal import PAIRED_TERMINAL_EVIDENCE
    from enactive.training.rl.common.rlt_model_config import bind_episode_model
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
    from tools.ci.fixtures.rlt_model import tiny_rlt_model

    model = normalize_rlt_policy_model(tiny_rlt_model())
    head = bind_episode_model(model, {**replay_contract["actor"], "z_dim": 8, "proprio_dim": ACTION_DIM})
    actor = head["actor_config"]
    paired = {"terminal_semantics": PAIRED_TERMINAL_EVIDENCE} if semantics == ARX_REPLAY_SEMANTICS else {}
    contract = {"version": 5, "model": model, "head_component": head, "actor": actor,
                "replay_semantics": semantics, "critic_action": critic_action, **paired}
    digest = contract_digest(contract)
    journal = EpisodeJournal(tmp_path / "journal")
    journal.begin("episode", {"contract": digest, "policy_version": 7, **paired})
    full = torch.cat((row["requested_physical"], torch.ones(1, ACTION_DIM)))
    full_normalized = encoding.encode(full[None], row["obs"]["proprio"])[0]
    authority = {"episode_id": 1, "generation": 3, "executor_id": "fixture", "lease_id": "lease"}
    for index, receipt_id in enumerate((None, "command", "ending")):
        journal.append("episode", index, {
            **row, "result_id": receipt_id, "execution_authority": authority, "requested_chunk_physical": full,
            "requested_chunk_normalized": full_normalized,
            "measured_qpos_after_steps": row["measured_qpos_after_steps"] if receipt_id == "ending" else None,
            "obs": {**row["obs"], "z_rl": torch.full((1, 8), float(index))},
        })
    if paired:
        journal.record_terminal_receipt("episode", {
            "status": "observed", "owner": "model", "result_id": "ending", "execution_authority": authority,
            "next_obs": row["next_obs"], "feedback_after": row["feedback_after"],
        })
    journal.finalize("episode", "success")
    (tmp_path / "complete").touch()
    saved = {"contract": digest, "contract_payload": contract, "journal_dir": str(journal.root)}
    torch.save(saved, tmp_path / "runner.pt")
    spec = {"snapshot": str(tmp_path), "episode_ids": ["episode"]}
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create({
        "contract": contract, "accepted_contracts": [digest], "model": {"config": {"model": model}},
        "actor": {"model": {"native_actor": actor, "head_component": head}},
        "algorithm": {}, "training": {"journal_dir": str(journal.root)},
        "summary": {"chunk_size": CHUNK_SIZE, "action_dim": ACTION_DIM},
        "rollout": {"mode": "train"}, "runner": {"only_eval": False},
    })
    worker.ingested, worker.pending_updates = set(), False
    trajectories = []
    worker.replay_buffer = SimpleNamespace(add_trajectories=trajectories.extend)
    if expected_ids is None:
        with pytest.raises(ValueError, match="replay_semantics"):
            worker.model_provider_func()
        with pytest.raises(ValueError, match="replay_semantics"):
            worker.ingest_episode("episode")
        with pytest.raises(ValueError, match="replay_semantics"):
            prepare_replay_import(spec, contract)
        assert not worker.ingested and not trajectories
        return

    assert worker.model_provider_func().critic_mask_execution is bool(paired)
    assert worker.ingest_episode("episode")
    live, = trajectories
    manifest = prepare_replay_import(spec, contract)
    assert ("replay" in manifest) is bool(paired)
    (_, _, imported), = imported_episodes(manifest)
    assert [item["result_id"] for item in imported] == expected_ids
    restored = trajectory(imported, contract)
    torch.testing.assert_close(live.curr_obs["z_rl"], restored.curr_obs["z_rl"])
    torch.testing.assert_close(live.actions, restored.actions)
