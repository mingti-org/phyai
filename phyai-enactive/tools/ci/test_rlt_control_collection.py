"""The REAL `collect` loop with a scripted environment: what happens to the loop around a cobot_sync takeover.

Two things are pinned here:
* the actor execution guard (enabled by the Stage 2 config generator) must not reject the first chunk after a
  hand-back just because the human moved the arms -- its "previous targets" belong to before the takeover;
* a chunk cut off by a takeover is journaled with its evidence and q_eligible=False, and a takeover on the very first
  step (nothing executed) still leaves a consistent journal.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")

from enactive.training.rl.common.rlt_journal import EpisodeJournal
from enactive.training.rl.common.rlt_replay import eligible_model_rows
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

ENCODING = {
    "version": "chunk_anchor_v1",
    "delta_mask": [True, False],
    "scale": [0.8, 0.05],
    "center": [0.0, 0.05],
    "source_to_robot_scale": [-2.0, 1.0],
    "source_to_robot_offset": [0.1, 0.0],
}
LIMITS = {
    "max_joint_step_rad": 0.02,
    "max_gripper_step_m": 0.005,
    "max_joint_second_diff_rad": 0.03,
    "max_gripper_second_diff_m": 0.01,
    "max_joint_anchor_error_rad": 0.03,
    "max_gripper_anchor_error_m": 0.01,
}
CHUNK = 5


def receipt(executed, *, handover=None, truncated=False, terminated=False, q_eligible=None):
    targets = [[0.1, 0.0]] * executed
    out = {
        "actions": np.zeros((executed, 2), dtype=np.float32),
        "requested_actions": [[0.0, 0.0]] * executed,
        "robot_targets": targets,
        "clipped_steps": 0,
        "rewards": np.zeros(executed, dtype=np.float32),
        "late_reward": 0.0,
        "terminated": terminated,
        "truncated": truncated,
        "reason": "",
        "episode_id": 1,
        "observation": {"proprio_state": np.zeros(2, dtype=np.float32), "episode_id": 1},
        "execution_timing": {},
    }
    if handover is not None:
        out.update(
            handover=handover,
            q_eligible=False,
            q_reason="handover:" + handover["reason"],
            forward_evidence=[{"kind": "cobot_sync_forward_v1", "forward": "confirmed", "hardware_ack": False}],
        )
    elif q_eligible is not None:
        out.update(q_eligible=q_eligible, q_reason="ok", forward_evidence=[], handover=None)
    return out


class Env:
    active, source, recorder, mock = True, "actor", None, False

    from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

    check_execution = staticmethod(CobotRLEnvironment.check_execution)

    def __init__(self, receipts):
        self.receipts, self.requests, self.message, self.finished = list(receipts), [], "", None

    def begin_episode(self):
        return {"episode_id": 1}

    def execute(self, actions, **kwargs):
        self.requests.append(np.array(actions))
        out = self.receipts.pop(0)
        if out["terminated"] or out["truncated"]:
            self.active = False
        return out

    def finish_episode(self, reason):
        self.finished = reason
        self.active = False

    def update_status(self, **kwargs):
        self.message = kwargs.get("message", self.message)

    def await_outcome(self):
        return "success"

    def complete_label(self):
        pass


def worker(tmp_path, env, plan, guard=True):
    """`plan` is a list of (physical request, live robot pose) pairs, one per inference, in order."""
    w = object.__new__(EnactiveRLTEnvWorker)
    w.environment, w.journal = env, EpisodeJournal(tmp_path / "journal")
    w.completed, w.execution_versions = 0, []
    training = {"save_video": False}
    if guard:
        training["actor_execution_guard"] = LIMITS
    w.cfg = OmegaConf.create(
        {
            "contract_digest": "test",
            "rollout": {"mode": "train"},
            "training": training,
            "actor": {"model": {"native_actor": {"action_encoding": ENCODING}}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
        }
    )
    calls = []

    def obs(pose):
        return {
            "z_rl": torch.zeros(1, 4),
            "proprio": torch.as_tensor(pose, dtype=torch.float32)[None],
            "ref_chunk": torch.zeros(1, CHUNK, 2),
        }

    async def infer(raw, kind, *args):
        # The loop calls `act` once at the start of the episode (initial observation, never executed when the source is
        # the actor) and `act_cached` for every chunk that is actually executed.  `plan[k]` therefore belongs to the
        # k-th EXECUTED chunk: only `act_cached` consumes a plan item.
        if kind == "features":
            return {"obs": obs(POSE_A)}
        calls.append(kind)
        executed = sum(1 for k in calls if k == "act_cached")
        physical, pose = plan[min(max(executed - 1, 0), len(plan) - 1)]
        return {
            "policy_version": 0,
            "requested_normalized": torch.zeros(CHUNK, 2),
            "requested_physical": torch.as_tensor(physical, dtype=torch.float32),
            "coverage": {},
            "obs": obs(pose),
        }

    w._infer = infer
    return w


def collect(w):
    channel = SimpleNamespace(put=lambda *args, **kwargs: None)
    return asyncio.run(w.collect(channel, channel))


# The guard works in robot coordinates: joint target = 0.1 - 2*a, gripper target = a.  So a request of 0 asks for a
# joint at 0.1, and a request of -0.75 asks for 1.6 (a pose the human could have left the arm in after a takeover).
ASK_A = np.zeros((CHUNK, 2))  # chunk anchored at pose A
ASK_B = np.tile([-0.75, 0.0], (CHUNK, 1))  # chunk anchored at pose B
POSE_A = [0.1, 0.0]
POSE_B = [1.6, 0.0]


def test_control_two_normal_chunks_at_the_same_pose_pass_the_guard(tmp_path):
    env = Env([receipt(CHUNK, q_eligible=True), receipt(CHUNK, terminated=True, q_eligible=True)])
    result = collect(worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_A, POSE_A)]))
    assert result["chunks"] == 2 and result["reliable"] is True and env.finished is None


def test_control_a_real_jump_between_consecutive_chunks_is_still_rejected(tmp_path):
    """No takeover: the arm cannot have moved 1.5 rad between two chunks, so the guard is right to refuse.  This is
    what gives the takeover test below its teeth -- it must not be weakened."""
    env = Env([receipt(2, q_eligible=True), receipt(CHUNK, terminated=True, q_eligible=True)])
    result = collect(worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_B)]))
    assert result["reliable"] is False and "guard rejected" in env.message


def test_after_a_takeover_the_arm_may_legitimately_be_elsewhere(tmp_path):
    """The human moved the arms to pose B.  Judging the post-hand-back chunk against the pre-takeover targets (pose
    A) would reject it and wreck the episode; it must be judged against the live pose."""
    handover = {"reason": "owner_human", "executed_steps": 2, "control": {}}
    env = Env([receipt(2, handover=handover), receipt(CHUNK, terminated=True, q_eligible=True)])
    result = collect(worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_B)]))
    assert result["reliable"] is True and env.finished is None, env.message
    assert result["chunks"] == 2 and len(env.requests) == 2


def test_after_a_takeover_a_chunk_that_does_not_start_at_the_live_pose_is_still_refused(tmp_path):
    """Resetting the previous targets does not switch the guard off: it then measures against the LIVE pose.  A chunk
    that asks from pose B while the arm is at pose A is refused, and the numbers show it is measured against A.

    (With the live pose as the prefix, step, second difference and anchor error all express the same 1.5 rad gap, so
    all three joint checks fail together -- that is expected, not a leftover of the stale targets.)
    """
    handover = {"reason": "owner_human", "executed_steps": 2, "control": {}}
    env = Env([receipt(2, handover=handover), receipt(CHUNK, terminated=True, q_eligible=True)])
    w = worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_A)])  # asks from B while the arm is at A
    result = collect(w)
    assert result["reliable"] is False and "guard rejected" in env.message
    report = torch.load(w.journal.root / result["episode_id"] / "action-guard-000001.pt", weights_only=False)
    gap = abs(POSE_B[0] - POSE_A[0])
    for name in ("max_joint_step_rad", "max_joint_anchor_error_rad"):
        assert report["metrics"][name] == pytest.approx(gap, abs=1e-6), name
    assert report["checks"]["max_gripper_step_m"] and report["checks"]["max_gripper_anchor_error_m"]


def test_the_cut_off_chunk_is_journaled_with_evidence_and_kept_out_of_the_critic(tmp_path):
    handover = {"reason": "owner_human", "executed_steps": 2, "control": {}}
    env = Env([receipt(2, handover=handover), receipt(CHUNK, terminated=True, q_eligible=True)])
    w = worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_B)])
    result = collect(w)
    _, rows, label = w.journal.read(result["episode_id"])
    assert label["reliable"] is True and len(rows) == 2
    cut, normal = rows
    assert cut["q_eligible"] is False and cut["handover"]["executed_steps"] == 2 and cut["valid_count"] == 2
    assert cut["forward_evidence"][0]["hardware_ack"] is False
    assert normal["q_eligible"] is True and normal["terminated"] is True
    assert eligible_model_rows(rows) == [normal]


def test_a_takeover_on_the_first_step_leaves_a_consistent_journal_and_the_loop_goes_on(tmp_path):
    handover = {"reason": "owner_human", "executed_steps": 0, "control": {}}
    env = Env([receipt(0, handover=handover), receipt(CHUNK, terminated=True, q_eligible=True)])
    w = worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_B)])
    result = collect(w)
    root = w.journal.root / result["episode_id"]
    assert result["reliable"] is True and result["chunks"] == 1
    assert (root / "chunk-000001.pt").is_file()
    assert (root / "intent-000001.pt").is_file()
    assert not (root / "cancelled-000001.pt").exists()
    assert (root / "cancelled-000000.pt").is_file()  # the intent that executed nothing
    cancelled = torch.load(root / "cancelled-000000.pt", weights_only=False)
    assert cancelled["confirmed_steps"] == 0 and cancelled["q_eligible"] is False
    assert cancelled["handover"]["reason"] == "owner_human"
    assert w.journal.reliable_prefix(result["episode_id"]) is True
    assert len(env.requests) == 2  # re-inferred from the new pose, not stuck
    _, rows, _ = w.journal.read(result["episode_id"])
    assert len(rows) == 1 and rows[0]["q_eligible"] is True


def test_collected_rows_without_explicit_q_eligibility_are_not_replayed(tmp_path):
    env = Env([receipt(CHUNK), receipt(CHUNK, terminated=True)])
    w = worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_A, POSE_A)])
    result = collect(w)
    _, rows, _ = w.journal.read(result["episode_id"])
    assert all(not ({"q_eligible", "q_reason", "forward_evidence", "handover"} & set(r)) for r in rows)
    assert eligible_model_rows(rows) == []


def test_repeated_takeovers_in_one_episode_stay_reliable(tmp_path):
    handover = {"reason": "owner_human", "executed_steps": 3, "control": {}}
    env = Env(
        [receipt(3, handover=handover), receipt(3, handover=handover), receipt(CHUNK, terminated=True, q_eligible=True)]
    )
    w = worker(tmp_path, env, [(ASK_A, POSE_A), (ASK_B, POSE_B), (ASK_A, POSE_A)])
    result = collect(w)
    assert result["reliable"] is True and result["chunks"] == 3
    _, rows, _ = w.journal.read(result["episode_id"])
    assert [r["q_eligible"] for r in rows] == [False, False, True]
