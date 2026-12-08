"""Control-boundary behaviour of the cobot_sync worker (audit F1 and F5), with the REAL tracking code.

The older runtime tests replace `_wait_for_tracking` / `_raise_tracking_error` with no-ops.  That is exactly why F5
was never seen, so every test here runs the genuine tracking methods and only fakes the ROS edge (graph, sync
forwarder, feedback source).

F1  A step is bound to the control segment it started in.  Once the worker has OBSERVED the arms leave that segment,
    the rest of the step is void -- even if control returns to the model a moment later (a NEW segment).  No further
    interpolation point may be published, and the step must not be resumed from the old target.
F5  A takeover seen while the worker waits for tracking feedback is a normal hand-over: pause, not a tracking fault.
    A genuine tracking failure while the model still owns the segment must still latch, exactly as before.
"""
from __future__ import annotations

import time
import types

import numpy as np
import pytest

from enactive.runtime.simulator.agx_cobot import sync_contract as C
from enactive.runtime.simulator.agx_cobot.worker import CobotSafetyError, Ros2CobotRuntime
from tools.ci.test_agx_cobot_sync_runtime import Rig

MODEL, HUMAN = C.MODE_MODEL, C.MODE_HUMAN


@pytest.fixture
def make():
    made = []

    def build(real_tracking=False, **kw):
        rig = Rig(**kw)
        made.append(rig)
        rig.segment(HUMAN, 0, 0.0)
        rig.segment(MODEL, 1, 1.0)
        time.sleep(0.002)
        if real_tracking:
            rig.rt._wait_for_tracking = types.MethodType(Ros2CobotRuntime._wait_for_tracking, rig.rt)
            rig.rt._raise_tracking_error = types.MethodType(Ros2CobotRuntime._raise_tracking_error, rig.rt)
            # the genuine tracking code asks for fresh feedback newer than the command: serve the scripted pose
            rig.rt._joint_feedback_snapshot = lambda **kw: (
                rig.feedback.copy(), {"left": time.monotonic(), "right": time.monotonic()})
        return rig
    yield build
    for rig in made:
        rig.close()


def quick_handback(rig, at_message, new_segment_id=2):
    """sync flips model -> human -> model between two of our publishes (the audited F1 case)."""
    def rule(index, arm, position):
        if index == at_message:
            rig.segment(HUMAN, 1, 0.0)
            rig.segment(MODEL, new_segment_id, 1.0)
        return "forward"
    rig.rule = rule


# ------------------------------------------------------------------------------------------------- F1
def test_f1_no_interpolation_point_is_published_after_the_segment_changed_even_if_model_is_back(make):
    rig = make()
    quick_handback(rig, at_message=4)
    out = rig.step()
    after_change = len(rig.received) - 4
    assert after_change <= 1, "published %d messages after the control segment was observed to change" % after_change
    assert out.get("paused") is True and out["pause_reason"] == "control_segment_changed"


def test_f1_the_voided_step_is_not_evidence_and_not_executed(make):
    rig = make()
    quick_handback(rig, at_message=4)
    out = rig.step()
    assert out["executed_steps"] == 0 and out.get("hardware_ack") is False
    assert all(e["forward"] != "confirmed" or e["window"]["clean"] is False for e in out["forward_evidence"])
    assert C.chunk_q_eligibility(out["forward_evidence"])[0] is False


def test_f1_the_old_target_is_not_resumed_on_the_next_step(make):
    rig = make()
    rig.rt._last_published_command = np.full(14, 0.3)               # a distinctive old anchor
    quick_handback(rig, at_message=4)
    rig.step()
    assert rig.rt._last_published_command is None                  # dropped, not kept for "resumption"
    rig.rule = lambda i, a, p: "forward"
    rig.received.clear()
    time.sleep(1.1)                                                # let the ledger's quiet period pass
    out = rig.step(0.012)
    assert "paused" not in out
    assert max(abs(v) for _, p, _ in rig.received for v in p) < 0.05   # interpolates from live feedback, never from 0.3


def test_f1_a_change_that_is_only_a_heartbeat_gap_does_not_void_the_step(make):
    rig = make()
    rig.rule = lambda i, a, p: (rig.segment(MODEL, 1, 1.0), "forward")[1] if i == 4 else "forward"   # same values again
    out = rig.step()
    assert "paused" not in out and out["forward_evidence"][0]["forward"] == "confirmed"
    assert len(rig.received) == 12


@pytest.mark.parametrize("flip", [
    lambda r: (r.segment(HUMAN, 1, 0.0),),                                  # plain takeover, never handed back
    lambda r: (r.segment(HUMAN, 1, 0.0), r.segment(MODEL, 2, 1.0)),         # quick hand-back, new segment id
    lambda r: (r.segment(MODEL, 1, 0.0),),                                  # DAGGER -> INFER: same owner, mirror flips
    lambda r: (r.segment(MODEL, 0, 1.0),),                                  # sync restarted: segment id goes backwards
], ids=["takeover", "quick_handback", "mirror_flip_same_owner", "sync_restart"])
@pytest.mark.parametrize("at_message", [2, 7, 11])
def test_f1_every_kind_of_boundary_at_every_position_stops_publishing(make, flip, at_message):
    rig = make()
    rig.rule = lambda i, a, p: (flip(rig), "forward")[1] if i == at_message else "forward"
    out = rig.step()
    assert len(rig.received) - at_message <= 1
    assert out.get("paused") is True
    assert rig.rt._motion_authorized is True                                # a hand-over is not a fault


def test_f1_heartbeat_going_stale_in_the_middle_of_a_step_stops_publishing_as_unknown(make):
    """No segment change at all -- the stream just goes silent.  Nobody can say who owns the arms, so stop."""
    rig = make()

    def rule(index, arm, position):
        if index == 4:
            rig.rt._sync_tracker.last_seen -= 10.0                         # the heartbeat is now older than stale_s
        return "forward"
    rig.rule = rule
    out = rig.step()
    assert len(rig.received) - 4 <= 1
    # The publish gate's older owner check fires first and names it a mid-step change; the segment check
    # (`control_unknown`) is the second line.  Either way: stop, pause, not a fault.
    assert out.get("paused") is True and out["pause_reason"] in ("control_changed_mid_step", "control_unknown")
    assert rig.rt._motion_authorized is True


def test_f5_a_segment_change_seen_BEFORE_the_tracking_wait_never_enters_it(make):
    """The pre-check: if the step's segment is already gone when the wait would begin, do not even sample feedback."""
    rig = make(real_tracking=True)
    samples = {"n": 0}
    original = rig.rt._joint_feedback_snapshot

    def counted(**kw):
        samples["n"] += 1
        return original(**kw)
    rig.rt._joint_feedback_snapshot = counted
    rig.rt._sync_begin_step()                                              # the step starts in segment 1
    rig.segment(HUMAN, 1, 0.0)                                             # then the human takes over
    before = samples["n"]
    with pytest.raises(Exception) as caught:
        rig.rt._wait_for_tracking(np.zeros(14), command_at=time.monotonic(), step_index=1)
    assert caught.type.__name__ == "SyncPaused"
    assert samples["n"] == before, "the tracking wait sampled feedback although the step's segment was already void"


def test_f1_publish_gate_itself_refuses_a_foreign_segment(make):
    """Unit level: even if a caller forgot the step check, `_publish_sync` must not publish into another segment."""
    rig = make()
    rig.rt._sync_begin_step()
    rig.segment(HUMAN, 1, 0.0)
    rig.segment(MODEL, 2, 1.0)                                             # model owns again, but it is a new segment
    before = len(rig.received)
    with pytest.raises(Exception) as caught:
        rig.rt._publish_sync(np.full(14, 0.01), apply_offsets=True, wait_for_receipt=False)
    assert caught.type.__name__ == "SyncPaused" and len(rig.received) == before


# ------------------------------------------------------------------------------------------------- F5
def test_f5_takeover_while_waiting_for_tracking_is_a_pause_not_a_tracking_fault(make):
    rig = make(real_tracking=True)

    def rule(index, arm, position):
        if index == 12:                                                    # last publish of the step
            rig.segment(HUMAN, 1, 0.0)
            walk_one_joint_away(rig)                                       # the human walks the arm away
        return "forward"
    rig.rule = rule
    out = rig.step()                                                       # must NOT raise CobotSafetyError
    assert out.get("paused") is True and out["pause_reason"] in ("control_changed_mid_step", "control_segment_changed")
    assert rig.rt._motion_authorized is True and rig.rt._last_published_command is None
    assert C.chunk_q_eligibility(out["forward_evidence"])[0] is False


# How a tracking failure is produced in this rig (found with a probe, not guessed):
#   * the per-step rate limit makes the published command follow the CURRENT pose, so "start far away" gives no error
#     (the command simply starts there); the error has to appear AFTER the command was issued, i.e. the arm must jump
#     away from the commanded trajectory while the step is running;
#   * moving all 14 dimensions to one value would hit the narrow limits of joints 2 and 3 and turn the scenario into a
#     position-limit fault -- what the first attempt did by mistake -- so a single legal joint is moved instead.
def walk_one_joint_away(rig, value=0.9, joint=0):
    rig.feedback[:] = 0.0
    rig.feedback[joint] = value


def jump_after_publishing(rig, at_message, value=0.9):
    """The arm leaves the commanded trajectory right after publish #at_message (no segment change involved)."""
    def rule(index, arm, position):
        if index == at_message:
            walk_one_joint_away(rig, value)
        return "forward"
    rig.rule = rule


def flip_during_the_tracking_wait(rig, to_pose=0.9):
    """Make the takeover happen INSIDE the tracking wait, i.e. after the pre-check has already passed.

    The first feedback sample the real `_wait_for_tracking` takes still shows the model's segment; from the second
    sample on the human has the arms and the pose has moved.  This is the situation audit F5 describes: the wait
    keeps comparing the moving arm with the old target.
    """
    taken = {"n": 0}

    def snapshot(**kw):
        taken["n"] += 1
        if taken["n"] == 2:
            rig.segment(HUMAN, 1, 0.0)
            walk_one_joint_away(rig, to_pose)
        return rig.feedback.copy(), {"left": time.monotonic(), "right": time.monotonic()}
    rig.rt._joint_feedback_snapshot = snapshot
    return taken


def test_f5_takeover_DURING_the_tracking_wait_is_a_pause_and_only_the_post_failure_check_can_catch_it(make):
    rig = make(real_tracking=True)
    rig.rule = lambda i, a, p: "forward"
    taken = flip_during_the_tracking_wait(rig)
    walk_one_joint_away(rig, 0.5)              # already off target at the first sample so the wait keeps polling
    out = rig.step()                           # unfixed: raises tracking_error and the gateway ends the episode
    assert out.get("paused") is True and out["pause_reason"] == "control_segment_changed"
    assert taken["n"] >= 2, "the flip must really have happened inside the wait"
    assert rig.rt._motion_authorized is True and rig.rt._last_published_command is None


def test_f5_a_tracking_failure_during_the_wait_with_NO_takeover_still_raises(make):
    rig = make(real_tracking=True)
    jump_after_publishing(rig, at_message=12)
    with pytest.raises(CobotSafetyError) as caught:
        rig.step()
    assert caught.value.reason == "tracking_error"
    assert rig.rt._sync_tracker.owner(time.monotonic()) == C.OWNER_MODEL       # no takeover happened: a real failure


def test_f5_stale_feedback_with_no_takeover_still_raises_and_is_not_called_a_handover(make):
    """`joint_feedback_stale` shares the post-failure check; with the model still in charge it must still raise."""
    rig = make(real_tracking=True)
    rig.rule = lambda i, a, p: "forward"

    def stale(**kw):
        raise CobotSafetyError("Cobot joint feedback stale: test", reason="joint_feedback_stale")
    rig.rt._joint_feedback_snapshot = stale
    with pytest.raises(CobotSafetyError) as caught:
        rig.step()
    assert caught.value.reason == "joint_feedback_stale"


def test_f5_a_fault_of_another_kind_during_a_takeover_is_not_excused(make):
    """The excuse is limited to the two feedback faults.  A position-limit style fault stays a fault."""
    rig = make(real_tracking=True)
    rig.rule = lambda i, a, p: "forward"
    seen = {"n": 0}

    def snapshot(**kw):
        seen["n"] += 1
        if seen["n"] == 2:
            rig.segment(HUMAN, 1, 0.0)
            raise CobotSafetyError("Cobot joint target exceeds configured position limits", reason="position_limit")
        return rig.feedback.copy(), {"left": time.monotonic(), "right": time.monotonic()}
    rig.rt._joint_feedback_snapshot = snapshot
    walk_one_joint_away(rig, 0.5)
    with pytest.raises(CobotSafetyError) as caught:
        rig.step()
    assert caught.value.reason == "position_limit"


def test_f5_a_genuine_tracking_failure_while_the_model_still_owns_the_segment_still_latches(make):
    rig = make(real_tracking=True)

    def rule(index, arm, position):
        if index == 12:
            walk_one_joint_away(rig)                                       # the arm is NOT following -- but no takeover
        return "forward"
    rig.rule = rule
    with pytest.raises(CobotSafetyError) as caught:
        rig.step()
    # The worker reports the fault by raising; the GATEWAY latches on any exception from `execute` (covered by
    # test_agx_cobot_sync_gateway::test_a_real_fault_still_latches...).  So "still latches" here means "still raises".
    assert caught.value.reason == "tracking_error"
    assert len(rig.received) == 12                                         # the whole step was published, then judged


def test_f5_tracking_failure_is_not_excused_by_a_takeover_that_happened_later(make):
    """The pause applies only if the segment change was observed BEFORE the tracking verdict, never after the fact."""
    rig = make(real_tracking=True)

    def rule(index, arm, position):
        if index == 12:
            walk_one_joint_away(rig)
        return "forward"
    rig.rule = rule
    with pytest.raises(CobotSafetyError) as caught:
        rig.step()
    rig.segment(HUMAN, 1, 0.0)                                             # a takeover AFTER the verdict changes nothing
    assert caught.value.reason == "tracking_error"


def test_f5_takeover_between_interpolation_steps_with_real_tracking_is_also_a_pause(make):
    rig = make(real_tracking=True)

    def rule(index, arm, position):
        if index == 6:                                                     # between the two targets of a 2-step chunk
            rig.segment(HUMAN, 1, 0.0)
            walk_one_joint_away(rig)
        return "forward"
    rig.rule = rule
    target = np.full((2, 14), 0.012)
    out = rig.rt.execute(target)
    assert out.get("paused") is True and rig.rt._motion_authorized is True


def test_f5_model_phase_normal_step_with_real_tracking_is_unaffected(make):
    rig = make(real_tracking=True)
    rig.feedback[:] = 0.012
    out = rig.step(0.012)
    assert "paused" not in out and out["forward_evidence"][0]["forward"] == "confirmed"
