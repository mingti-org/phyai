"""Evidence contract for the shared cobot-dagger ``sync`` control stack.

Pure Python (no ROS, no worker import) so it can be tested exhaustively off the robot.

What the shared stack gives us, and what it does NOT:

* RLT publishes ONLY ``/policy_{left,right}_states``.  ``cobot.sync`` owns ``/joint_*``.
* While the model drives, sync forwards *every* received policy message to the vendor node and echoes
  the same values on ``/dagger/recording/action_{left,right}``.  That echo proves "sync received and
  forwarded this command".  It is NOT a hardware acknowledgement and does not prove execution; the
  worker's front-arm feedback tracking remains the execution evidence.
* ``/dagger/recording/segment`` carries ``[mode_code, segment_id, mirror, 0, 0, 0, 0]`` on every state
  change plus a ~1 Hz heartbeat.  ``segment_id`` only increments when sync *enters* DAGGER, and restarts
  at 0 when sync restarts, so it can never be used alone to delimit a control segment.

Everything here fails closed: unknown / stale / ambiguous means "do not publish" and "not Q eligible".
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

SYNC_CONTRACT_VERSION = 1
EVIDENCE_KIND = "cobot_sync_forward_v1"

ARMS = ("left", "right")
ARM_DIM = 7

# ROS topic and field constants defined by the external cobot-dagger sync protocol.
POLICY_TOPICS = {"left": "/policy_left_states", "right": "/policy_right_states"}
RECORD_ACTION_TOPICS = {
    "left": "/dagger/recording/action_left",
    "right": "/dagger/recording/action_right",
}
RECORD_SEGMENT_TOPIC = "/dagger/recording/segment"
SHARED_JOINT_TOPICS = {"left": "/joint_left_states", "right": "/joint_right_states"}  # sync-owned
SEGMENT_HEARTBEAT_HZ = 1.0
MODE_IDLE, MODE_MODEL, MODE_HUMAN = 0, 1, 2

OWNER_UNKNOWN = "unknown"
OWNER_IDLE = "idle"
OWNER_MODEL = "model"
OWNER_HUMAN = "human"
_OWNER_BY_MODE = {MODE_IDLE: OWNER_IDLE, MODE_MODEL: OWNER_MODEL, MODE_HUMAN: OWNER_HUMAN}

# Our own choices (configurable, conservative):
DEFAULT_SEGMENT_STALE_S = 2.5   # > 2 heartbeat periods; beyond it the owner is unknown
DEFAULT_ECHO_TIMEOUT_S = 0.25   # command-to-echo budget; echo is a local ROS hop
DEFAULT_ECHO_TOLERANCE = 1e-9   # values are float64 -> float64 over ROS; any real difference is a mismatch
DEFAULT_RESYNC_QUIET_S = 1.0    # silence required before the ledger may trust ordering again


# ------------------------------------------------------------------------------------------ segments
@dataclass
class LocalSegment:
    """One locally-delimited control segment (never trusted to equal a shared ``segment_id``)."""

    index: int
    owner: str
    segment_id: int
    mirror: bool
    started: float
    start_uncertain: bool
    last_seen: float = 0.0          # last message that actually belonged to this segment
    ended: float | None = None
    end_uncertain: bool = False
    restart_suspected: bool = False


class ControlSegmentTracker:
    """Tracks who controls the arms from the segment topic, failing closed.

    A new local segment starts whenever ``(owner, segment_id, mirror)`` changes, after a heartbeat gap
    longer than ``stale_s`` (a transition may have been missed) and when ``segment_id`` goes backwards
    (sync restarted).  Boundaries that could not be observed are marked uncertain on both neighbours.
    """

    def __init__(self, *, stale_s: float = DEFAULT_SEGMENT_STALE_S, history: int = 256):
        if not (math.isfinite(stale_s) and stale_s > 0):
            raise ValueError("stale_s must be positive and finite")
        self.stale_s = float(stale_s)
        self._history_limit = int(history)
        self.segments: list[LocalSegment] = []
        self.last_seen: float | None = None
        self.invalid_messages = 0
        self._next_index = 0
        self._invalid_since: float | None = None

    # -- ingestion
    def observe(self, now: float, position: Sequence[float]) -> bool:
        """Feed one segment message; returns True when it started a new local segment."""
        parsed = self._parse(position)
        if parsed is None:
            self.invalid_messages += 1
            self._invalid_since = now if self._invalid_since is None else self._invalid_since
            self._close_current(now, uncertain=True)
            return False
        self._invalid_since = None
        owner, segment_id, mirror = parsed
        current = self.segments[-1] if self.segments else None
        gap = current is not None and self.last_seen is not None and now - self.last_seen > self.stale_s
        restart = current is not None and segment_id < current.segment_id
        self.last_seen = now
        if current is not None and current.ended is None and not gap and not restart \
                and (current.owner, current.segment_id, current.mirror) == (owner, segment_id, mirror):
            current.last_seen = now
            return False
        unobserved = current is None or gap or restart or current.ended is not None
        if current is not None and current.ended is None:
            current.ended = now
            current.end_uncertain = bool(gap or restart)
        self.segments.append(LocalSegment(
            index=self._next_index, owner=owner, segment_id=segment_id, mirror=mirror, started=now,
            start_uncertain=bool(unobserved), last_seen=now, restart_suspected=bool(restart)))
        self._next_index += 1
        if len(self.segments) > self._history_limit:
            del self.segments[: len(self.segments) - self._history_limit]
        return True

    @staticmethod
    def _parse(position: Sequence[float]):
        try:
            values = [float(v) for v in position]
        except (TypeError, ValueError):
            return None
        if len(values) < 3 or not all(math.isfinite(v) for v in values[:3]):
            return None
        mode, segment_id, mirror = values[:3]
        if mode not in (0.0, 1.0, 2.0) or segment_id < 0 or segment_id != int(segment_id) or mirror not in (0.0, 1.0):
            return None
        return _OWNER_BY_MODE[int(mode)], int(segment_id), bool(mirror)

    def _close_current(self, now: float, *, uncertain: bool) -> None:
        if self.segments and self.segments[-1].ended is None:
            self.segments[-1].ended = now
            self.segments[-1].end_uncertain = uncertain

    # -- queries
    @property
    def current(self) -> LocalSegment | None:
        if not self.segments or self.segments[-1].ended is not None:
            return None
        return self.segments[-1]

    def fresh(self, now: float) -> bool:
        return self.last_seen is not None and self._invalid_since is None and now - self.last_seen <= self.stale_s

    def owner(self, now: float) -> str:
        if not self.fresh(now) or self.current is None:
            return OWNER_UNKNOWN
        return self.current.owner

    def model_may_publish(self, now: float) -> bool:
        return self.owner(now) == OWNER_MODEL

    def segment_status(self, index: int, now: float) -> str:
        """Is local segment ``index`` still the one we are in, and has it been continuously a fresh MODEL segment?

        Returns ``"same"`` or the reason it is not: ``"superseded"`` (a LATER segment has been observed, even if
        control is back with the model -- that is a new segment, not the old one resumed), ``"unknown"`` (stale or
        invalid segment stream: nobody can say who owns the arms), ``"not_model"`` (the segment itself is not a model
        segment), ``"gone"`` (pruned from history, treated as not provable).

        This is what makes a control boundary impossible to cross silently: comparing only the CURRENT
        owner would call a quick model -> human -> model flip "still model", because the owner is model again.
        """
        known = {segment.index: segment for segment in self.segments}
        segment = known.get(index)
        if segment is None:
            return "gone"
        if any(other.index > index for other in self.segments):
            return "superseded"
        if not self.fresh(now) or segment.ended is not None:
            return "unknown"
        if segment.owner != OWNER_MODEL:
            return "not_model"
        return "same"

    def classify_window(self, start: float, end: float, now: float) -> tuple[bool, str]:
        """Is [start, end] entirely inside ONE continuously observed, fresh model segment?

        ``start_uncertain`` / ``end_uncertain`` do not disqualify a window: they say the segment's own
        start (or end) happened while we were not watching, which cannot matter for a window that begins
        after we first saw the segment.  What matters is that the window starts at or after
        ``segment.started`` (checked below) and overlaps no other segment, so nothing we did not observe
        can lie inside it.
        """
        return self._classify(start, end, now)[:2]

    def window_evidence(self, start: float, end: float, now: float) -> dict:
        """JSON-able verdict that travels with the step evidence across processes."""
        clean, reason, segment = self._classify(start, end, now)
        return {"clean": bool(clean), "reason": reason,
                "local_index": None if segment is None else segment.index,
                "segment_id": None if segment is None else segment.segment_id,
                "mirror": None if segment is None else segment.mirror,
                "start_uncertain": None if segment is None else segment.start_uncertain}

    def _classify(self, start: float, end: float, now: float):
        if end < start:
            raise ValueError("window end precedes start")
        if not self.fresh(now):
            return False, "segment_stale", None
        overlapping = [s for s in self.segments
                       if s.started <= end and (s.ended is None or s.ended >= start)]
        if not overlapping:
            return False, "no_segment_observed", None
        if len(overlapping) > 1:
            return False, "crosses_segment_boundary", None
        segment = overlapping[0]
        if segment.owner != OWNER_MODEL:
            return False, "owner_%s" % segment.owner, segment
        if segment.started > start:
            return False, "window_starts_before_segment", segment
        # A segment that ended after a silence only vouches for the stretch up to its last message plus
        # the staleness tolerance; later time inside the gap was not observed by anyone.
        if segment.ended is not None and end > segment.last_seen + self.stale_s:
            return False, "window_in_observation_gap", segment
        return True, "clean_model_segment", segment

    def snapshot(self, now: float) -> dict:
        cur = self.current
        return {
            "owner": self.owner(now), "fresh": self.fresh(now),
            "age_s": None if self.last_seen is None else max(0.0, now - self.last_seen),
            "local_index": None if cur is None else cur.index,
            "segment_id": None if cur is None else cur.segment_id,
            "mirror": None if cur is None else cur.mirror,
            "start_uncertain": None if cur is None else cur.start_uncertain,
            "invalid_messages": self.invalid_messages,
        }


# ------------------------------------------------------------------------------------------ ledger
@dataclass
class ForwardStatus:
    kind: str                       # pending | confirmed | ambiguous | missing | cancelled
    reason: str = ""
    echo_latency_s: dict = field(default_factory=dict)
    echo_skew_s: float | None = None


@dataclass
class _Entry:
    seq: int
    published: float
    values: dict
    echoes: dict = field(default_factory=dict)
    state: str = "open"             # open | closed | cancelled
    verdict: ForwardStatus | None = None


class ForwardedCommandLedger:
    """Associates each published command with sync's echo of it, by order AND value, per arm.

    The k-th echo on an arm belongs to the k-th message published on it (same publisher, ordered
    reliable stream).  Any deviation (missing, extra, late, different values) desynchronises the ledger;
    nothing is attributed again until ``resync`` sees a quiet period.  A desynchronised ledger refuses
    new publishes so ambiguous commands never reach the robot or the replay.
    """

    def __init__(self, *, arms: Sequence[str] = ARMS, timeout_s: float = DEFAULT_ECHO_TIMEOUT_S,
                 tolerance: float = DEFAULT_ECHO_TOLERANCE, max_open: int = 4):
        self.arms = tuple(arms)
        self.timeout_s = float(timeout_s)
        self.tolerance = float(tolerance)
        self.max_open = int(max_open)
        self._entries: list[_Entry] = []
        self._next_seq = 1
        self.desynced: str | None = None
        self._last_activity: float | None = None
        self.counters = {"published": 0, "confirmed": 0, "missing": 0, "ambiguous": 0,
                         "late_or_extra_echoes": 0, "cancelled": 0}

    # -- publish / echo
    def can_publish(self) -> tuple[bool, str]:
        if self.desynced:
            return False, "ledger_desynced:%s" % self.desynced
        waiting = sum(1 for e in self._entries
                      if e.state == "open" and e.verdict is None and not all(a in e.echoes for a in self.arms))
        if waiting >= self.max_open:
            return False, "too_many_unconfirmed"
        return True, ""

    def publish(self, now: float, values: Mapping[str, Sequence[float]]) -> int:
        ok, reason = self.can_publish()
        if not ok:
            raise RuntimeError("cobot_sync ledger refuses publish: %s" % reason)
        if set(values) != set(self.arms):
            raise ValueError("publish needs values for exactly the enabled arms %s" % (self.arms,))
        clean = {}
        for arm in self.arms:
            vec = tuple(float(v) for v in values[arm])
            if len(vec) != ARM_DIM or not all(math.isfinite(v) for v in vec):
                raise ValueError("%s command must be 7 finite values" % arm)
            clean[arm] = vec
        entry = _Entry(seq=self._next_seq, published=float(now), values=clean)
        self._next_seq += 1
        self._entries.append(entry)
        self._last_activity = now
        self.counters["published"] += 1
        return entry.seq

    def on_echo(self, arm: str, now: float, values: Sequence[float]) -> None:
        if arm not in self.arms:
            return
        self._last_activity = now
        target = next((e for e in self._entries if arm not in e.echoes and e.state in ("open", "cancelled")), None)
        if target is None:
            self.counters["late_or_extra_echoes"] += 1
            self._desync("unattributed_echo:%s" % arm)
            return
        target.echoes[arm] = float(now)
        expected = target.values[arm]
        problem = self._echo_problem(values, expected)
        if problem:
            reason = "%s:%s" % (problem, arm)
            self._desync(reason)
            if target.state == "open":
                self._close(target, ForwardStatus("ambiguous", reason))

    def _echo_problem(self, values, expected) -> str | None:
        """Why this echo cannot be accepted as the forward of ``expected`` (None = it can).

        Strict on purpose, in this order: unreadable payload, wrong dimension, non-finite element, value mismatch.
        Finiteness has to be tested explicitly: ``abs(nan - x) > tol`` is False, so a NaN echo would otherwise
        compare as "no difference" and be confirmed.  Never raises -- this runs in a ROS callback.
        """
        try:
            vec = tuple(float(v) for v in values)
        except (TypeError, ValueError):
            return "unreadable_echo"
        if len(vec) != ARM_DIM:
            return "echo_wrong_length"
        if not all(math.isfinite(v) for v in vec):
            return "non_finite_echo"
        if any(abs(a - b) > self.tolerance for a, b in zip(vec, expected)):
            return "value_mismatch"
        return None

    # -- verdicts
    def status(self, seq: int, now: float) -> ForwardStatus:
        entry = self._find(seq)
        if entry.verdict is not None:
            return entry.verdict
        if entry.state == "cancelled":
            return ForwardStatus("cancelled", "takeover_or_cancel")
        if all(arm in entry.echoes for arm in self.arms):
            if self.desynced:
                return self._close(entry, ForwardStatus("ambiguous", "ledger_desynced:%s" % self.desynced))
            latency = {arm: entry.echoes[arm] - entry.published for arm in self.arms}
            if any(v < 0 for v in latency.values()):
                self._desync("echo_before_publish")
                return self._close(entry, ForwardStatus("ambiguous", "echo_before_publish"))
            if max(latency.values()) > self.timeout_s:
                self._desync("late_echo")
                return self._close(entry, ForwardStatus("ambiguous", "late_echo", latency))
            skew = max(entry.echoes.values()) - min(entry.echoes.values())
            self.counters["confirmed"] += 1
            return self._close(entry, ForwardStatus("confirmed", "", latency, skew))
        if now - entry.published > self.timeout_s:
            missing = [arm for arm in self.arms if arm not in entry.echoes]
            self._desync("missing_echo:%s" % ",".join(missing))
            self.counters["missing"] += 1
            return self._close(entry, ForwardStatus("missing", "missing_echo:%s" % ",".join(missing)))
        return ForwardStatus("pending")

    def aggregate(self, seqs: Sequence[int], now: float) -> ForwardStatus:
        """One verdict for several commands: the worst outcome wins, pending only if nothing worse."""
        if not seqs:
            raise ValueError("aggregate needs at least one sequence")
        results = [self.status(seq, now) for seq in seqs]
        for kind in ("ambiguous", "missing", "cancelled"):
            worst = next((r for r in results if r.kind == kind), None)
            if worst is not None:
                return worst
        if any(r.kind == "pending" for r in results):
            return ForwardStatus("pending")
        latency = {arm: max(r.echo_latency_s[arm] for r in results) for arm in self.arms}
        return ForwardStatus("confirmed", "", latency, max(r.echo_skew_s or 0.0 for r in results))

    def cancel_outstanding(self, now: float) -> int:
        """Takeover / abort: in-flight commands cannot be attributed to a completed step any more."""
        count = 0
        for entry in self._entries:
            if entry.state == "open" and entry.verdict is None:
                entry.state = "cancelled"
                entry.verdict = ForwardStatus("cancelled", "takeover_or_cancel")
                count += 1
        self.counters["cancelled"] += count
        if count:
            self._last_activity = now
            # Messages already handed to the transport cannot be recalled, and sync may or may not
            # forward them.  A later echo would be matched to the wrong entry, so require quiet first.
            self._desync("cancelled_in_flight")
        return count

    def resync(self, now: float, *, quiet_s: float = DEFAULT_RESYNC_QUIET_S) -> bool:
        """Trust ordering again only after ``quiet_s`` without any publish or echo."""
        if self._last_activity is not None and now - self._last_activity < quiet_s:
            return False
        self._entries.clear()
        self.desynced = None
        return True

    # -- internals
    def _find(self, seq: int) -> _Entry:
        for entry in self._entries:
            if entry.seq == seq:
                return entry
        raise KeyError("unknown or already pruned command sequence %s" % seq)

    def _close(self, entry: _Entry, verdict: ForwardStatus) -> ForwardStatus:
        entry.state = "closed" if entry.state == "open" else entry.state
        entry.verdict = verdict
        if verdict.kind == "ambiguous":
            self.counters["ambiguous"] += 1
        return verdict

    def _desync(self, reason: str) -> None:
        if self.desynced is None:
            self.desynced = reason

    def prune(self, keep_last: int = 32) -> None:
        """Drop old finished entries (never ones still waiting for an echo)."""
        done = [e for e in self._entries if e.verdict is not None and all(a in e.echoes for a in self.arms)]
        for entry in done[:-keep_last] if keep_last else done:
            self._entries.remove(entry)


# ------------------------------------------------------------------------------------------ evidence
def build_evidence(status: ForwardStatus, window: Mapping | None, *, seq_first: int, seq_last: int,
                   published_at: float | None = None, finished_at: float | None = None) -> dict:
    """One step's receipt-side record (all of its commands).  ``hardware_ack`` is always False.

    ``window`` is ``ControlSegmentTracker.window_evidence`` evaluated inside the worker that owns the
    tracker, so the verdict is self-contained and survives the worker -> gateway -> env process hops.
    """
    if seq_last < seq_first:
        raise ValueError("seq_last precedes seq_first")
    return {
        "kind": EVIDENCE_KIND, "contract_version": SYNC_CONTRACT_VERSION,
        "seq_first": int(seq_first), "seq_last": int(seq_last), "commands": int(seq_last - seq_first + 1),
        "hardware_ack": False, "forward": status.kind, "forward_reason": status.reason,
        "echo_latency_s": dict(status.echo_latency_s), "echo_skew_s": status.echo_skew_s,
        "window": None if window is None else dict(window),
        "published_at_monotonic": published_at, "finished_at_monotonic": finished_at,
    }


def chunk_q_eligibility(evidence: Sequence[Mapping]) -> tuple[bool, str]:
    """Does the chunk have enough confirmed step evidence for critic replay?

    Fails closed on anything missing or odd.  This answers the CRITIC question only; whether the chunk
    may still teach the actor by behaviour cloning is decided elsewhere.
    """
    if not evidence:
        return False, "no_evidence"
    previous_last = None
    local_index = None
    for item in evidence:
        if not isinstance(item, Mapping) or item.get("kind") != EVIDENCE_KIND \
                or item.get("contract_version") != SYNC_CONTRACT_VERSION or item.get("hardware_ack") is not False:
            return False, "foreign_or_forged_evidence"
        if item.get("forward") != "confirmed":
            return False, "forward_%s" % item.get("forward")
        window = item.get("window")
        if not isinstance(window, Mapping):
            return False, "no_window_verdict"
        if window.get("clean") is not True:
            return False, str(window.get("reason") or "no_window_verdict")
        if local_index is None:
            local_index = window.get("local_index")
        elif window.get("local_index") != local_index:
            return False, "crosses_segment_boundary"
        first, last = item.get("seq_first"), item.get("seq_last")
        if type(first) is not int or type(last) is not int or last < first:
            return False, "bad_sequence"
        if previous_last is not None and first != previous_last + 1:
            return False, "sequence_gap"
        previous_last = last
    if local_index is None:
        return False, "no_segment_index"
    return True, "ok"


def observation_control_verdict(evidence: Sequence[Mapping], control: Mapping | None) -> tuple[bool, str]:
    """Extend a confirmed chunk's ownership proof through its next observation."""
    if not isinstance(control, Mapping):
        return False, "next_obs:no_control_evidence"
    if control.get("fresh") is not True:
        return False, "next_obs:stale_control"
    owner = control.get("owner")
    if owner != OWNER_MODEL:
        return False, "next_obs:owner_%s" % (owner if owner in (OWNER_HUMAN, OWNER_IDLE) else OWNER_UNKNOWN)
    index, worker_id = control.get("local_index"), control.get("worker_id")
    if type(index) is not int or not isinstance(worker_id, str) or not worker_id:
        return False, "next_obs:no_control_evidence"
    for step in evidence:
        if step.get("worker_id") != worker_id:
            return False, "next_obs:worker_changed"
        if step["window"].get("local_index") != index:
            return False, "next_obs:control_segment_changed"
    return True, "ok"
