"""Regressions for verifying captured Stage 2 evidence."""

from __future__ import annotations

import hashlib
import json

import pytest

from tools.ci.rlt_stage2_alignment import MICROBATCH_LOSSES, _binding_input, _budget, _compare_streams, _expected_counts
from tools.ci.rlt_upstream_workflow import verify_stage2_only


def _update(index, event="forward_critic/after", loss="a"):
    return {
        "index": index,
        "event": event,
        "sha256": "a" * 64,
        "leaves": {
            MICROBATCH_LOSSES[event]: {"kind": "tensor", "dtype": "torch.float32", "shape": [], "sha256": loss * 64}
        },
    }


def _write_stream(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_exact_stream_reports_a_microbatch_loss_difference(tmp_path):
    native = _write_stream(tmp_path / "native.jsonl", [_update(0), _update(1)])
    enactive = _write_stream(tmp_path / "enactive.jsonl", [_update(0), _update(1, loss="b")])

    with pytest.raises(ValueError, match=r"first difference at event 2 \(forward_critic/after\).*loss"):
        _compare_streams(native, enactive, exact=True)


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("unfinished", "Unterminated JSONL record"),
        ("short", "stream lengths differ"),
        ("index", "index is not contiguous"),
    ],
)
def test_identical_receipts_cannot_hide_invalid_streams(tmp_path, damage, error):
    native = _write_stream(tmp_path / "native.jsonl", [_update(0), _update(2 if damage == "index" else 1)])
    enactive = tmp_path / "enactive.jsonl"
    if damage == "short":
        enactive.write_bytes(native.read_bytes().splitlines(keepends=True)[0])
    elif damage == "unfinished":
        native.write_bytes(native.read_bytes()[:-1])
        enactive.write_bytes(native.read_bytes())
    else:
        enactive.write_bytes(native.read_bytes())

    with pytest.raises(ValueError, match=error):
        _compare_streams(native, enactive, exact=True)


def test_recovered_reference_must_match_whole_available_prefix(tmp_path):
    native = _write_stream(tmp_path / "native.jsonl", [_update(i) for i in range(3)])
    enactive = _write_stream(tmp_path / "enactive.jsonl", [_update(i) for i in range(3)])
    original = _write_stream(tmp_path / "original.jsonl", [_update(i) for i in range(2)])
    _, evidence = _compare_streams(native, enactive, exact=True, prefix=original)
    assert evidence["records"] == evidence["loss_events"] == 3
    assert evidence["original_prefix_records"] == 2
    assert evidence["sha256"] == hashlib.sha256(native.read_bytes()).hexdigest()

    _write_stream(original, [_update(0), _update(1, loss="b")])
    with pytest.raises(ValueError, match="original prefix at event 2"):
        _compare_streams(native, enactive, exact=True, prefix=original)


def test_independent_budget_includes_warmup_cap_and_critic_only_steps():
    cfg = {
        "actor": {"global_batch_size": 8, "micro_batch_size": 2},
        "algorithm": {
            "rlt_schedule": {
                "enable": True,
                "warmup_min_size": 5,
                "warmup_post_collect_updates": 2,
                "max_updates_per_train_step": 3,
                "train_every_transitions": 2,
            },
            "critic_actor_ratio": 4,
            "replay_buffer": {"min_buffer_size": 5},
            "update_epoch": 1,
            "target_update_freq": 2,
        },
    }
    rows = [
        {
            "update_step": step,
            "updates_to_run": updates,
            "metrics": {"rlt/global_min_replay_size": added, "rlt/global_total_transitions_added": added},
        }
        for step, updates, added in [(0, 0, 3), (0, 2, 5), (2, 3, 20)]
    ]
    budget = _budget(rows, cfg)
    assert budget == [{"critic": 0, "actor": 0}, {"critic": 2, "actor": 1}, {"critic": 3, "actor": 1}]
    counts = _expected_counts(budget, cfg)
    assert counts["forward_critic/after"] == 20 and counts["forward_actor/after"] == 8
    assert counts["target/after"] == 3
    rows[2]["updates_to_run"] = 2
    with pytest.raises(ValueError, match="budget at round 3"):
        _budget(rows, cfg)


def test_filesystem_move_preserves_only_the_sealed_input(tmp_path):
    relocated = tmp_path / "relocated.json"
    relocated.write_bytes(b"the original normalization")
    symlink = tmp_path / "norm_stats.json"
    symlink.symlink_to(relocated)
    expected = hashlib.sha256(relocated.read_bytes()).hexdigest()
    assert _binding_input(symlink, expected)["realpath"] == str(relocated)
    relocated.write_bytes(b"a different task")
    with pytest.raises(ValueError, match="Input digest differs"):
        _binding_input(symlink, expected)


def test_old_reset_receipt_cannot_pass_verification(tmp_path, monkeypatch):
    from tools.ci import rlt_upstream_workflow

    monkeypatch.setattr(
        rlt_upstream_workflow, "_execute_stage", lambda *args, **kwargs: pytest.fail("Launched training")
    )
    result = verify_stage2_only({"schema": "enactive.stage2.online-reset-result.v1"}, output=tmp_path / "verify")

    assert result["passed"] is False and result["stage2_alignment_passed"] is False
    assert "former online-reset" in result["error"]
    assert json.loads((tmp_path / "verify/complete.json").read_text()) == result
