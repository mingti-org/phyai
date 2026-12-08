from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from enactive.data.dagger.collector import DaggerCollector
from enactive.data.dagger.record_io import record_index_receipt, validate_record_index_receipt, iter_records
from enactive.data.dagger.replay import (
    committed_episode_index, finalize_dagger_sessions, merge_records, merge_scheduled_dagger_records,
)
from enactive.data.dagger.schema import DaggerConfig


def _write_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _record(*, request_id: str, marker: str, loss: float = 1.0) -> dict:
    return {
        "assignment_id": "assignment-1",
        "env_id": "env-1",
        "episode_id": "episode-1",
        "request_id": request_id,
        "scene_id": "scene-1",
        "step_id": 1,
        "image_path": f"/images/{marker}.png",
        "failure_type": marker,
        "teacher_actions_discrete": [1],
        "loss_weights": [loss],
        "correction_weight": 1.0,
        "marker": marker,
    }


def test_finalize_dagger_sessions_keeps_latest_request_and_raw_sessions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dagger_samples"
    older = root / "sessions" / "older" / "all_samples.jsonl"
    newer = root / "sessions" / "newer" / "all_samples.jsonl"
    _write_records(
        older,
        [
            _record(request_id="request-1", marker="old"),
            _record(request_id="request-zero", marker="old-zero", loss=0.0),
        ],
    )
    _write_records(
        newer,
        [
            _record(request_id="request-1", marker="new"),
            _record(request_id="request-2", marker="second"),
        ],
    )
    os.utime(older, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer, ns=(2_000_000_000, 2_000_000_000))

    summary = finalize_dagger_sessions(root)

    replay = root / "all_samples.jsonl"
    records = [json.loads(line) for line in replay.read_text(encoding="utf-8").splitlines()]
    assert [(record["request_id"], record["marker"]) for record in records] == [
        ("request-1", "new"),
        ("request-2", "second"),
    ]
    assert summary["total_seen"] == 4
    assert summary["kept"] == 2
    assert summary["keep_latest_request"] is True
    assert replay.with_suffix(".jsonl.summary.json").is_file()
    assert older.is_file()
    assert newer.is_file()


def test_normal_merge_keeps_existing_first_record_behavior(tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    old = _record(request_id="request-1", marker="same")
    new = {**old, "marker": "new"}
    _write_records(first, [old])
    _write_records(second, [new])

    output = tmp_path / "merged.jsonl"
    summary = merge_records([first, second], output)

    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["marker"] == "same"
    assert "keep_latest_request" not in summary


@pytest.mark.parametrize("prior_replay", [False, True])
def test_merge_below_min_corrections_preserves_publication(tmp_path: Path, prior_replay: bool) -> None:
    source = tmp_path / "source.jsonl"
    _write_records(source, [_record(request_id="new", marker="new")])
    output = tmp_path / "replay" / "all_samples.jsonl"
    summary = output.with_suffix(".jsonl.summary.json")
    if prior_replay:
        prior_source = tmp_path / "prior.jsonl"
        _write_records(prior_source, [_record(request_id="prior", marker="prior")])
        merge_records([prior_source], output, min_corrections=1)
        prior_records, prior_summary = output.read_bytes(), summary.read_bytes()

    with pytest.raises(ValueError, match="Only 1 corrections, below required 2"):
        merge_records([source], output, min_corrections=2)

    if prior_replay:
        assert output.read_bytes() == prior_records
        assert summary.read_bytes() == prior_summary
    else:
        assert not output.parent.exists()


def test_finalize_without_session_records_matches_pool_behavior(tmp_path: Path) -> None:
    assert finalize_dagger_sessions(tmp_path / "dagger_samples") is None


def test_episode_receipt_commits_an_explicitly_empty_session(tmp_path):
    collector = DaggerCollector(DaggerConfig(enabled=True, output_dir=tmp_path / "session"))
    receipt = collector.episode_receipt(tmp_path)
    assert receipt["records"] == 0
    assert validate_record_index_receipt(receipt).read_bytes() == b""
    assert collector.episode_receipt(tmp_path) == receipt
    collector = DaggerCollector(DaggerConfig(enabled=False, output_dir=tmp_path / "disabled"))
    assert collector.episode_receipt(tmp_path) is None
    assert not (tmp_path / "disabled").exists()


@pytest.mark.parametrize("damage", ["missing", "changed", "partial_json"])
def test_episode_receipt_rejects_lost_or_changed_records(tmp_path, damage):
    index = tmp_path / "all_samples.jsonl"
    _write_records(index, [_record(request_id="request", marker="committed")])
    receipt = record_index_receipt(index)
    if damage == "missing":
        index.unlink()
    elif damage == "partial_json":
        index.write_text('{"truncated":')
    else:
        _write_records(index, [_record(request_id="request", marker="different")])
    with pytest.raises((ValueError, OSError)):
        validate_record_index_receipt(receipt)


@pytest.mark.parametrize("termination", ["model_stop", "accepted_teacher_unavailable"])
def test_scheduled_merge_uses_only_committed_attempts_and_preserves_paths(tmp_path, termination):
    failed = tmp_path / "attempts" / "failed" / "dagger_samples" / "all_samples.jsonl"
    committed = tmp_path / "attempts" / "committed" / "dagger_samples" / "all_samples.jsonl"
    _write_records(failed, [_record(request_id="same", marker="failed")])
    _write_records(committed, [_record(request_id="same", marker="superseded"),
                               _record(request_id="same", marker="committed")])
    row = {"termination_kind": termination, "server_episode_end": {
        "status": "success", "dagger_receipt": record_index_receipt(committed)}}
    result = committed.parent.parent / "result.json"
    result.write_text(json.dumps(row))
    summary = merge_scheduled_dagger_records([result], tmp_path)
    replay = tmp_path / "dagger_samples" / "all_samples.jsonl"
    records = list(iter_records(replay))
    assert summary["kept"] == 1 and records[0]["marker"] == "committed"
    assert records[0]["image_path"] == "/images/committed.png"
    assert failed.is_file()
    assert merge_scheduled_dagger_records([result], tmp_path) == summary
    with pytest.raises(ValueError, match="same session"):
        merge_scheduled_dagger_records([result, result], tmp_path)


@pytest.mark.parametrize("collecting", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
def test_navigation_terminal_response_seals_only_the_accepted_session(tmp_path, monkeypatch, collecting, accepted):
    from enactive.runtime.inference.navigation import handler as module

    collector = DaggerCollector(DaggerConfig(enabled=collecting, output_dir=Path("dagger_samples/sessions/lease")))
    handler = SimpleNamespace(logger=Mock(), _submit_episode_artifacts=AsyncMock(return_value=False))
    monkeypatch.setattr(module, "finalize_episode_observation", lambda *_a, **_k: SimpleNamespace(
        accepted=accepted, episode_id="episode", trajectory_points=0,
        trajectory_updated=False, reason="fixture"))

    async def end():
        runtime = SimpleNamespace(
            collector=collector, simulator=object(),
            episode_state=SimpleNamespace(lock=asyncio.Lock(), last_debug_base_dir=tmp_path,
                                          last_episode_id="episode"))
        return await module.NavigationPolicyHandler._episode_end_impl(
            handler, runtime, {"termination_kind": "model_stop"}, event_id="fixture-end")

    response = asyncio.run(end())
    if collecting and accepted:
        index = validate_record_index_receipt(response["dagger_receipt"])
        assert index == tmp_path / "dagger_samples/sessions/lease/all_samples.jsonl"
        assert response["dagger_receipt"]["records"] == 0
    else:
        assert "dagger_receipt" not in response
        assert not (tmp_path / "dagger_samples").exists()


def test_unavailable_teacher_before_first_request_has_no_replay(tmp_path):
    row = {"termination_kind": "accepted_teacher_unavailable", "server_episode_end": {
        "status": "not_started", "no_policy_session": True}}
    assert committed_episode_index(row) is None
    row["termination_kind"] = "execution_error"
    with pytest.raises(ValueError, match="first request"):
        committed_episode_index(row)
    with pytest.raises(ValueError, match="completion receipt"):
        committed_episode_index({})
