from __future__ import annotations

import pytest

from enactive.runtime.simulator.agx_cobot import sync_contract as C


def seg(mode, segment_id=0, mirror=0.0):
    return [float(mode), float(segment_id), float(mirror), 0.0, 0.0, 0.0, 0.0]


def vec(base=0.1):
    return [base + 0.01 * i for i in range(7)]


# ------------------------------------------------------------------------------------- tracker
def test_unknown_until_first_message_and_stale_after_gap():
    t = C.ControlSegmentTracker(stale_s=2.5)
    assert t.owner(0.0) == C.OWNER_UNKNOWN and not t.model_may_publish(0.0)
    assert t.observe(1.0, seg(C.MODE_MODEL, 1, 1.0))
    assert t.model_may_publish(1.5)
    assert t.owner(3.6) == C.OWNER_UNKNOWN      # 2.6 s since the last heartbeat
    assert not t.model_may_publish(3.6)


def test_heartbeats_do_not_create_segments_but_changes_do():
    t = C.ControlSegmentTracker()
    assert t.observe(0.0, seg(1, 1, 1.0))
    for k in range(1, 6):
        assert not t.observe(float(k), seg(1, 1, 1.0))
    assert len(t.segments) == 1
    assert t.observe(6.0, seg(2, 1, 0.0))            # human
    assert t.observe(7.0, seg(1, 2, 1.0))            # model again, new segment_id
    assert [s.owner for s in t.segments] == ["model", "human", "model"]
    assert [s.index for s in t.segments] == [0, 1, 2]


def test_infer_to_dagger_is_a_new_segment_even_though_mode_code_is_the_same():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(1, 0, 0.0))                   # INFER: mode 1, mirror 0
    assert t.observe(1.0, seg(1, 1, 1.0))            # DAGGER: mode 1, segment_id+1, mirror 1
    assert len(t.segments) == 2


def test_window_after_first_observation_is_clean_even_if_segment_start_was_unseen():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(1, 1, 1.0))                   # we joined mid-segment: start_uncertain
    t.observe(1.0, seg(1, 1, 1.0))
    t.observe(2.0, seg(1, 1, 1.0))
    assert t.segments[0].start_uncertain
    assert t.classify_window(0.5, 1.5, now=2.0) == (True, "clean_model_segment")
    assert t.classify_window(-1.0, 1.5, now=2.0) == (False, "window_starts_before_segment")


def test_window_after_an_observed_entry_is_clean():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(1, 1, 1.0))
    t.observe(3.0, seg(2, 1, 0.0))
    t.observe(4.0, seg(1, 2, 1.0))
    t.observe(5.0, seg(1, 2, 1.0))
    assert t.classify_window(4.2, 4.8, now=5.0) == (True, "clean_model_segment")
    ev = t.window_evidence(4.2, 4.8, now=5.0)
    assert ev["clean"] and ev["local_index"] == t.segments[-1].index and ev["segment_id"] == 2 and ev["mirror"] is True


def test_window_crossing_a_takeover_is_not_clean():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(2, 0, 0.0))
    t.observe(1.0, seg(1, 1, 1.0))
    t.observe(2.0, seg(2, 1, 0.0))
    ok, reason = t.classify_window(1.2, 2.5, now=2.5)
    assert not ok and reason == "crosses_segment_boundary"


def test_window_starting_before_segment_start_is_not_clean():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(2, 0, 0.0))
    t.observe(1.0, seg(1, 1, 1.0))
    ok, reason = t.classify_window(0.5, 1.5, now=1.5)
    assert not ok and reason == "crosses_segment_boundary"
    ok, reason = t.classify_window(1.0 - 1e-3, 1.4, now=1.5)
    assert not ok


def test_human_and_idle_owners_are_never_clean():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(0, 0, 0.0))
    t.observe(1.0, seg(2, 0, 0.0))
    t.observe(2.0, seg(2, 0, 0.0))
    assert t.classify_window(1.2, 1.8, now=2.0) == (False, "owner_human")
    assert not t.model_may_publish(2.0)


def test_heartbeat_gap_splits_the_segment_and_a_straddling_window_is_not_clean():
    t = C.ControlSegmentTracker(stale_s=2.5)
    t.observe(0.0, seg(1, 1, 1.0))
    t.observe(10.0, seg(1, 1, 1.0))                  # same values after a long silence
    assert len(t.segments) == 2
    assert t.segments[0].end_uncertain and t.segments[1].start_uncertain
    assert t.classify_window(9.0, 10.5, now=10.5) == (False, "crosses_segment_boundary")
    assert t.classify_window(10.1, 10.5, now=10.5) == (True, "clean_model_segment")   # starts after recovery
    # inside the tolerance after the last real message: still vouched for by the old segment
    assert t.classify_window(0.5, 2.0, now=10.5) == (True, "clean_model_segment")
    # deep inside the silence nobody was watching, even though the old segment nominally "ended" at 10.0
    assert t.classify_window(4.0, 6.0, now=10.5) == (False, "window_in_observation_gap")
    assert t.window_evidence(4.0, 6.0, now=10.5)["reason"] == "window_in_observation_gap"


def test_segment_id_going_backwards_means_sync_restart():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(1, 5, 1.0))
    t.observe(1.0, seg(1, 5, 1.0))
    assert t.observe(2.0, seg(1, 0, 0.0))
    assert t.segments[-1].restart_suspected and t.segments[-1].start_uncertain
    assert t.segments[-2].end_uncertain


@pytest.mark.parametrize("bad", [[], [1.0], [3.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.5, 0.0],
                                 [1.0, 0.0, 0.5], [float("nan"), 0.0, 0.0], ["x", 0, 0], None])
def test_invalid_messages_fail_closed_until_a_valid_one(bad):
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(1, 1, 1.0))
    t.observe(1.0, seg(1, 1, 1.0))
    t.observe(2.0, bad)
    assert t.invalid_messages == 1
    assert t.owner(2.0) == C.OWNER_UNKNOWN and not t.fresh(2.0)
    assert t.segments[-1].end_uncertain
    assert t.observe(3.0, seg(1, 1, 1.0))            # recovery starts a NEW uncertain segment
    assert t.model_may_publish(3.0)
    assert t.segments[-1].start_uncertain


def test_classify_requires_fresh_heartbeat_at_decision_time():
    t = C.ControlSegmentTracker(stale_s=2.5)
    t.observe(0.0, seg(2, 0, 0.0))
    t.observe(1.0, seg(1, 1, 1.0))
    assert t.classify_window(1.1, 1.5, now=1.5)[0]
    assert t.classify_window(1.1, 1.5, now=9.0) == (False, "segment_stale")


# ------------------------------------------------------------------------------------- segment_status (F1)
def test_segment_status_same_while_the_step_segment_is_current_fresh_and_model():
    t = C.ControlSegmentTracker(stale_s=2.5)
    t.observe(0.0, seg(C.MODE_MODEL, 1, 1.0))
    t.observe(1.0, seg(C.MODE_MODEL, 1, 1.0))
    assert t.segment_status(t.current.index, 1.5) == "same"


def test_segment_status_superseded_even_when_the_owner_is_model_again():
    """The heart of audit F1: model -> human -> model leaves the OWNER as model, but it is a different segment."""
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(C.MODE_MODEL, 1, 1.0))
    mine = t.current.index
    t.observe(1.0, seg(C.MODE_HUMAN, 1, 0.0))
    t.observe(2.0, seg(C.MODE_MODEL, 2, 1.0))
    assert t.owner(2.1) == C.OWNER_MODEL                                   # the naive check would say "still fine"
    assert t.segment_status(mine, 2.1) == "superseded"


@pytest.mark.parametrize("second", [seg(C.MODE_MODEL, 1, 0.0), seg(C.MODE_MODEL, 0, 1.0)],
                         ids=["mirror_flip_same_owner", "sync_restart_segment_id_backwards"])
def test_segment_status_superseded_by_a_same_owner_boundary(second):
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(C.MODE_MODEL, 1, 1.0))
    mine = t.current.index
    t.observe(1.0, second)
    assert t.segment_status(mine, 1.1) == "superseded"


def test_segment_status_unknown_when_the_heartbeat_goes_stale():
    """No newer segment exists -- the stream just stopped.  Ownership cannot be vouched for."""
    t = C.ControlSegmentTracker(stale_s=2.5)
    t.observe(0.0, seg(C.MODE_MODEL, 1, 1.0))
    mine = t.current.index
    assert t.segment_status(mine, 2.0) == "same"
    assert t.segment_status(mine, 2.6) == "unknown"
    assert t.segment_status(mine, 60.0) == "unknown"


def test_segment_status_unknown_after_an_invalid_message_and_not_superseded():
    t = C.ControlSegmentTracker()
    t.observe(0.0, seg(C.MODE_MODEL, 1, 1.0))
    mine = t.current.index
    t.observe(0.5, [9.0, 0.0, 0.0])                                        # garbage: closes the segment as uncertain
    assert t.segment_status(mine, 0.6) == "unknown"


def test_segment_status_not_model_for_a_human_or_idle_segment():
    for mode in (C.MODE_HUMAN, C.MODE_IDLE):
        t = C.ControlSegmentTracker()
        t.observe(0.0, seg(mode, 1, 0.0))
        assert t.segment_status(t.current.index, 0.5) == "not_model"


def test_segment_status_gone_for_an_index_that_was_never_or_no_longer_recorded():
    t = C.ControlSegmentTracker(history=2)
    for k in range(5):
        t.observe(float(k), seg(C.MODE_MODEL if k % 2 == 0 else C.MODE_HUMAN, k, 1.0 if k % 2 == 0 else 0.0))
    assert t.segment_status(0, 5.0) == "gone"                              # pruned from the bounded history
    assert t.segment_status(999, 5.0) == "gone"


# ------------------------------------------------------------------------------------- ledger
def two(base=0.1):
    return {"left": vec(base), "right": vec(base + 1)}


def test_both_arms_echo_in_order_confirms_with_latency_and_skew():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    cmd = two()
    seq = L.publish(10.0, cmd)
    assert L.status(seq, 10.0).kind == "pending"
    L.on_echo("left", 10.010, cmd["left"])
    assert L.status(seq, 10.011).kind == "pending"
    L.on_echo("right", 10.030, cmd["right"])
    s = L.status(seq, 10.031)
    assert s.kind == "confirmed" and s.echo_latency_s["left"] == pytest.approx(0.010)
    assert s.echo_skew_s == pytest.approx(0.020)
    assert L.desynced is None


def test_missing_one_arm_times_out_and_locks_until_quiet_resync():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    cmd = two()
    seq = L.publish(0.0, cmd)
    L.on_echo("left", 0.01, cmd["left"])
    s = L.status(seq, 0.30)
    assert s.kind == "missing" and s.reason == "missing_echo:right"
    ok, why = L.can_publish()
    assert not ok and why.startswith("ledger_desynced")
    with pytest.raises(RuntimeError):
        L.publish(0.31, two(0.2))
    assert not L.resync(0.5, quiet_s=1.0)            # activity was 0.01 s
    assert L.resync(1.2, quiet_s=1.0)
    assert L.can_publish() == (True, "")


def test_value_mismatch_is_ambiguous_and_locks():
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(0.0, cmd)
    wrong = list(cmd["left"])
    wrong[3] += 1e-3
    L.on_echo("left", 0.01, wrong)
    s = L.status(seq, 0.02)
    assert s.kind == "ambiguous" and s.reason == "value_mismatch:left"
    assert L.desynced == "value_mismatch:left"


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("bad", [
    [NAN] * 7, [INF] * 7, [-INF] * 7,                                   # the audited case, and its siblings
    lambda v: v[:3] + [NAN] + v[4:],                                    # a single bad element
    lambda v: v[:6] + [INF],
], ids=["all_nan", "all_inf", "all_neg_inf", "one_nan", "one_inf"])
def test_non_finite_echo_is_ambiguous_and_locks_never_confirmed(bad):
    """Audit F4: `abs(nan - x) > tol` is False, so a NaN echo used to compare equal and was CONFIRMED."""
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    cmd = two()
    seq = L.publish(0.0, cmd)
    echoed = bad(list(cmd["left"])) if callable(bad) else bad
    L.on_echo("left", 0.01, echoed)
    L.on_echo("right", 0.02, cmd["right"])                              # the other arm is perfectly fine
    s = L.status(seq, 0.03)
    assert s.kind == "ambiguous" and s.reason == "non_finite_echo:left"
    assert L.desynced == "non_finite_echo:left"
    assert L.counters["confirmed"] == 0 and not L.can_publish()[0]


def test_a_non_finite_echo_on_the_second_arm_is_caught_too():
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(0.0, cmd)
    L.on_echo("left", 0.01, cmd["left"])
    L.on_echo("right", 0.02, [NAN] * 7)
    s = L.status(seq, 0.03)
    assert s.kind == "ambiguous" and s.reason == "non_finite_echo:right"


@pytest.mark.parametrize("bad", [[], [0.1] * 6, [0.1] * 8, None], ids=["empty", "short", "long", "none"])
def test_wrong_length_or_unreadable_echo_is_ambiguous_not_an_exception(bad):
    """Wrong dimension (or an unreadable payload) must end as `ambiguous`, never as an exception out of a ROS callback."""
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(0.0, cmd)
    L.on_echo("left", 0.01, bad)                                        # must not raise
    L.on_echo("right", 0.02, cmd["right"])
    s = L.status(seq, 0.03)
    assert s.kind == "ambiguous" and s.reason in ("echo_wrong_length:left", "unreadable_echo:left")
    assert L.desynced and L.counters["confirmed"] == 0


def test_a_finite_echo_within_tolerance_is_still_confirmed():
    """The fix must not turn the normal case into a failure."""
    L = C.ForwardedCommandLedger(tolerance=1e-9)
    cmd = two()
    seq = L.publish(0.0, cmd)
    L.on_echo("left", 0.01, [v + 5e-10 for v in cmd["left"]])
    L.on_echo("right", 0.02, cmd["right"])
    assert L.status(seq, 0.03).kind == "confirmed" and L.desynced is None


def test_non_finite_echo_with_no_pending_command_is_unattributed_not_an_error():
    L = C.ForwardedCommandLedger()
    L.on_echo("left", 0.0, [NAN] * 7)
    assert L.desynced == "unattributed_echo:left"


def test_repeated_identical_commands_are_attributed_by_count_not_by_value():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    cmd = two()
    a = L.publish(0.0, cmd)
    b = L.publish(0.001, cmd)                        # identical values
    for arm in C.ARMS:
        L.on_echo(arm, 0.01, cmd[arm])               # only ONE echo each (second not forwarded)
    assert L.status(a, 0.02).kind == "confirmed"
    assert L.status(b, 0.02).kind == "pending"
    assert L.status(b, 0.40).kind == "missing"       # no second echo -> not silently accepted
    assert L.desynced is not None


def test_extra_echo_after_everything_matched_is_unattributed():
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(0.0, cmd)
    for arm in C.ARMS:
        L.on_echo(arm, 0.01, cmd[arm])
    assert L.status(seq, 0.02).kind == "confirmed"
    L.on_echo("left", 0.03, cmd["left"])             # duplicate / late
    assert L.desynced == "unattributed_echo:left"
    assert L.counters["late_or_extra_echoes"] == 1
    assert not L.can_publish()[0]


def test_late_echo_beyond_timeout_is_ambiguous_not_confirmed():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    cmd = two()
    seq = L.publish(0.0, cmd)
    L.on_echo("left", 0.01, cmd["left"])
    L.on_echo("right", 0.50, cmd["right"])
    s = L.status(seq, 0.51)
    assert s.kind == "ambiguous" and s.reason == "late_echo"


def test_cancel_outstanding_locks_and_late_echoes_do_not_confirm_anything():
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(0.0, cmd)
    assert L.cancel_outstanding(0.05) == 1
    assert L.status(seq, 0.06).kind == "cancelled"
    assert L.desynced == "cancelled_in_flight"
    L.on_echo("left", 0.07, cmd["left"])             # in-flight message still got forwarded
    L.on_echo("right", 0.07, cmd["right"])
    assert L.status(seq, 0.08).kind == "cancelled"   # stays cancelled
    assert not L.can_publish()[0]
    assert L.resync(2.0, quiet_s=1.0)
    s2 = L.publish(2.0, two(0.3))
    for arm in C.ARMS:
        L.on_echo(arm, 2.01, two(0.3)[arm])
    assert L.status(s2, 2.02).kind == "confirmed"


def test_cancel_with_nothing_in_flight_does_not_lock():
    L = C.ForwardedCommandLedger()
    assert L.cancel_outstanding(0.0) == 0
    assert L.desynced is None


def test_repeated_empty_cancellation_does_not_delay_resync():
    ledger = C.ForwardedCommandLedger()
    ledger.publish(0.0, two())
    assert ledger.cancel_outstanding(0.25) == 1
    assert ledger.cancel_outstanding(0.75) == 0
    assert not ledger.resync(1.0, quiet_s=1.0)
    assert ledger.cancel_outstanding(1.25) == 0
    assert ledger.resync(1.25, quiet_s=1.0)
    assert ledger.can_publish()[0]


def test_echo_before_publish_time_is_never_confirmed():
    L = C.ForwardedCommandLedger()
    cmd = two()
    seq = L.publish(5.0, cmd)
    for arm in C.ARMS:
        L.on_echo(arm, 4.9, cmd[arm])
    assert L.status(seq, 5.1).kind == "ambiguous"


@pytest.mark.parametrize("values", [
    {"left": vec()}, {"left": vec(), "right": vec(), "extra": vec()},
    {"left": vec()[:6], "right": vec()}, {"left": [float("nan")] * 7, "right": vec()},
    {"left": [float("inf")] + vec()[1:], "right": vec()}])
def test_publish_rejects_malformed_commands(values):
    L = C.ForwardedCommandLedger()
    with pytest.raises((ValueError, RuntimeError)):
        L.publish(0.0, values)


def test_too_many_unconfirmed_commands_blocks_publishing():
    L = C.ForwardedCommandLedger(max_open=2)
    L.publish(0.0, two())
    L.publish(0.001, two(0.2))
    ok, why = L.can_publish()
    assert not ok and why == "too_many_unconfirmed"


def test_single_arm_ledger_for_single_arm_configs():
    L = C.ForwardedCommandLedger(arms=("right",))
    seq = L.publish(0.0, {"right": vec()})
    L.on_echo("right", 0.01, vec())
    assert L.status(seq, 0.02).kind == "confirmed"
    L.on_echo("left", 0.02, vec())                   # an arm we do not track is ignored
    assert L.desynced is None


# ------------------------------------------------------------------------------------- aggregate / evidence
def test_aggregate_confirmed_reports_worst_latency_and_skew():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    seqs = []
    for k in range(3):
        cmd = two(0.1 * (k + 1))
        seqs.append(L.publish(float(k), cmd))
        L.on_echo("left", k + 0.01 * (k + 1), cmd["left"])
        L.on_echo("right", k + 0.02 * (k + 1), cmd["right"])
    agg = L.aggregate(seqs, 3.0)
    assert agg.kind == "confirmed"
    assert agg.echo_latency_s["right"] == pytest.approx(0.06)
    assert agg.echo_skew_s == pytest.approx(0.03)


def test_aggregate_worst_outcome_wins_and_pending_only_when_nothing_worse():
    L = C.ForwardedCommandLedger(timeout_s=0.25)
    a, b = two(0.1), two(0.2)
    s1 = L.publish(0.0, a)
    s2 = L.publish(0.001, b)
    for arm in C.ARMS:
        L.on_echo(arm, 0.01, a[arm])
    assert L.aggregate([s1, s2], 0.05).kind == "pending"
    assert L.aggregate([s1, s2], 0.40).kind == "missing"      # second never echoed


def test_open_slots_count_only_commands_still_waiting_for_an_echo():
    L = C.ForwardedCommandLedger(max_open=2, timeout_s=0.25)
    for k in range(5):                                         # echoed immediately, never queried
        cmd = two(0.1 + k)
        L.publish(k * 0.01, cmd)
        for arm in C.ARMS:
            L.on_echo(arm, k * 0.01 + 0.001, cmd[arm])
    assert L.can_publish() == (True, "")


def _window(local_index=3, clean=True, reason="clean_model_segment"):
    return {"clean": clean, "reason": reason, "local_index": local_index, "segment_id": 2, "mirror": True,
            "start_uncertain": False}


def _step(first, last=None, forward="confirmed", window=None, **over):
    ev = C.build_evidence(C.ForwardStatus(forward, "" if forward == "confirmed" else "x", {"left": .01, "right": .01}, 0.0),
                          _window() if window is None else window, seq_first=first,
                          seq_last=first + 5 if last is None else last)
    ev.update(over)
    return ev


def test_evidence_never_claims_hardware_ack_and_counts_commands():
    ev = _step(1)
    assert ev["hardware_ack"] is False and ev["kind"] == C.EVIDENCE_KIND and ev["commands"] == 6
    with pytest.raises(ValueError):
        C.build_evidence(C.ForwardStatus("confirmed"), None, seq_first=5, seq_last=4)


def test_q_eligible_only_for_contiguous_confirmed_steps_in_one_clean_segment():
    steps = [_step(1), _step(7), _step(13)]
    assert C.chunk_q_eligibility(steps) == (True, "ok")


def test_q_rejects_empty_and_non_confirmed_forward():
    assert C.chunk_q_eligibility([]) == (False, "no_evidence")
    for kind in ("missing", "ambiguous", "cancelled", "pending"):
        assert C.chunk_q_eligibility([_step(1), _step(7, forward=kind)]) == (False, "forward_%s" % kind)


def test_q_rejects_forged_or_foreign_evidence():
    assert C.chunk_q_eligibility([_step(1, hardware_ack=True)]) == (False, "foreign_or_forged_evidence")
    assert C.chunk_q_eligibility([_step(1, kind="split_bridge_receipt")]) == (False, "foreign_or_forged_evidence")
    assert C.chunk_q_eligibility([_step(1, contract_version=99)]) == (False, "foreign_or_forged_evidence")
    assert C.chunk_q_eligibility(["not a mapping"]) == (False, "foreign_or_forged_evidence")


def test_q_rejects_unclean_window_with_its_reason_and_missing_verdict():
    bad = _window(clean=False, reason="crosses_segment_boundary")
    assert C.chunk_q_eligibility([_step(1), _step(7, window=bad)]) == (False, "crosses_segment_boundary")
    assert C.chunk_q_eligibility([_step(1, window=_window(clean=False, reason="owner_human"))]) == (False, "owner_human")
    no_verdict = _step(1)
    no_verdict["window"] = None
    assert C.chunk_q_eligibility([no_verdict]) == (False, "no_window_verdict")


def test_q_rejects_a_chunk_spanning_two_local_segments_even_if_every_window_is_clean():
    steps = [_step(1, window=_window(local_index=3)), _step(7, window=_window(local_index=4))]
    assert C.chunk_q_eligibility(steps) == (False, "crosses_segment_boundary")


def test_q_rejects_sequence_gaps_and_malformed_sequences():
    assert C.chunk_q_eligibility([_step(1), _step(9)]) == (False, "sequence_gap")
    assert C.chunk_q_eligibility([_step(1), _step(1)]) == (False, "sequence_gap")
    assert C.chunk_q_eligibility([_step(1, seq_first="a")]) == (False, "bad_sequence")


@pytest.mark.parametrize("window", ["model", [1], 42, True])
def test_malformed_window_is_ineligible_without_crashing(window):
    record = {"kind": C.EVIDENCE_KIND, "contract_version": C.SYNC_CONTRACT_VERSION,
              "hardware_ack": False, "forward": "confirmed", "window": window}
    assert C.chunk_q_eligibility([record]) == (False, "no_window_verdict")
