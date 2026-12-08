from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "eval" / "consolidate_closed_loop_8shard.py"
SPEC = importlib.util.spec_from_file_location("closed_loop_consolidator", MODULE_PATH)
consolidator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(consolidator)


def _row(**overrides):
    return {
        "scene_id": "scene",
        "episode_id": "1",
        "ne": 2.0,
        "min_distance": 1.0,
        "path_length": 10.0,
        "shortest_path_length": 5.0,
        "stopped": False,
        "success_distance": 1.0,
        "success": 0.0,
        "spl": 0.0,
        "os": 0.0,
        "termination_kind": "budget_exhausted",
        "steps": 10,
        **overrides,
    }


def test_recomputed_threshold_success_requires_stop():
    metrics = consolidator._threshold_metrics([_row()], 3.0)

    assert metrics["SR"] == 0.0
    assert metrics["SPL"] == 0.0
    assert metrics["OS"] == 1.0


def test_recomputed_threshold_matches_stop_conditioned_spl():
    metrics = consolidator._threshold_metrics([_row(stopped=True)], 3.0)

    assert metrics["SR"] == 1.0
    assert metrics["SPL"] == 0.5
    assert metrics["OS"] == 1.0


def test_native_threshold_preserves_recorded_metrics():
    row = _row(ne=0.5, min_distance=0.5, path_length=5.0, stopped=True,
               spl=0.25, os=0.75, termination_kind="model_stop")
    metrics = consolidator._threshold_metrics([row], 1.0)

    assert metrics["SR"] == 0.0
    assert metrics["SPL"] == 0.25
    assert metrics["OS"] == 0.75


def test_missing_terminal_status_is_rejected():
    row = _row(ne=1.0, min_distance=1.0, stopped=True)
    row.pop("termination_kind")
    with pytest.raises(ValueError, match="no recognized terminal status"):
        consolidator.habitat_terminal_status(row)


def test_recomputed_oracle_success_includes_threshold_boundary():
    metrics = consolidator._threshold_metrics([_row(ne=4.0, min_distance=3.0)], 3.0)

    assert metrics["OS"] == 1.0


def test_nonfinite_metric_keeps_invalid_evidence():
    metrics = consolidator._threshold_metrics(
        [_row(ne=float("inf"), min_distance=float("inf"), shortest_path_length=float("inf"))],
        3.0,
    )

    assert metrics["SPL"] is None
    assert metrics["NE"] is None
    assert metrics["invalid_count"] == 1
    assert metrics["invalid_episode_ids"] == ["1"]


def test_consolidation_preserves_first_completed_unique_episode(tmp_path):
    raw = tmp_path / "raw"
    final = tmp_path / "final"
    old = _row(stopped=True, termination_kind="model_stop")
    resumed = {**old, "ne": 0.5, "min_distance": 0.5, "success": 1.0, "spl": 0.5, "os": 1.0}
    unavailable = _row(episode_id="2", termination_kind="accepted_teacher_unavailable",
                       termination_reason="no_teacher_path", steps=99)
    for shard, rows in enumerate(([old, unavailable], [resumed])):
        path = raw / f"shard_{shard}"
        path.mkdir(parents=True)
        (path / "result.json").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (path / "step_metrics.jsonl").write_text(json.dumps({"shard": shard}) + "\n")
    # Interrupted writes are handled identically by the canonical reader.
    with (raw / "shard_1" / "result.json").open("a") as stream:
        stream.write('{"scene_id":')

    summary = consolidator.consolidate(raw, final, "output/checkpoint-10", 3, 2)

    assert summary["episodes"] == 2
    assert summary["resolved_total"] == 2
    assert summary["completed_total"] == 1
    assert summary["teacher_unavailable_total"] == 1
    assert summary["teacher_unavailable_by_reason"] == {"no_teacher_path": 1}
    assert summary["duplicate_episode_ids"] == ["1"]
    assert summary["missing_episode_ids"] == ["3"]
    assert summary["metrics_by_threshold"]["1m"]["count"] == 1
    assert summary["metrics_by_threshold"]["1m"]["SR"] == 0.0
    assert summary["avg_steps"] == 10.0
    assert summary["step_metrics_lines"] == 2
    assert summary["thresholds_m"] == [1.0, 2.0, 3.0]
    for filename in ("result.json", "summary.json", "metrics_summary.json", "step_metrics.jsonl"):
        assert (raw / filename).read_bytes() == (final / filename).read_bytes()
    merged = [json.loads(line) for line in (final / "result.json").read_text().splitlines()]
    assert len(merged) == 2
    assert merged[0]["ne"] == old["ne"]


def test_consolidation_rejects_unrecognized_terminal_status(tmp_path):
    raw = tmp_path / "raw"
    shard = raw / "shard_0"
    shard.mkdir(parents=True)
    (shard / "result.json").write_text(json.dumps(_row(termination_kind="execution_error")) + "\n")

    with pytest.raises(ValueError, match="recognized terminal status"):
        consolidator.consolidate(raw, tmp_path / "final", "checkpoint", 1, 1)


def test_same_episode_id_in_distinct_scenes_is_not_a_duplicate(tmp_path):
    raw = tmp_path / "raw"
    for shard in range(2):
        path = raw / f"shard_{shard}"
        path.mkdir(parents=True)
        (path / "result.json").write_text(json.dumps(_row(scene_id=f"scene-{shard}")) + "\n")

    summary = consolidator.consolidate(raw, tmp_path / "final", "checkpoint", 1, 2)

    assert summary["episodes"] == 2
    assert summary["duplicate_episode_ids"] == []


@pytest.mark.parametrize("baseline_kind", ["invalid", "teacher_unavailable", "empty"])
def test_paired_curve_preserves_unavailable_metrics(tmp_path, monkeypatch, baseline_kind):
    import sys

    from tools.eval import summarize_paired_validation_curve as curve

    baseline_rows = []
    if baseline_kind == "invalid":
        baseline_rows = [_row(ne=float("inf"), min_distance=float("inf"),
                              shortest_path_length=float("inf"))]
    elif baseline_kind == "teacher_unavailable":
        baseline_rows = [_row(termination_kind="accepted_teacher_unavailable")]
    current_rows = [_row(ne=0.5, stopped=True, success=1.0, spl=0.5, os=1.0)]
    for label, rows in (("baseline", baseline_rows), ("current", current_rows)):
        raw = tmp_path / f"{label}_raw"
        shard = raw / "shard_0"
        shard.mkdir(parents=True)
        (shard / "result.json").write_text("".join(json.dumps(row) + "\n" for row in rows))
        consolidator.consolidate(raw, tmp_path / label, "checkpoint", 1, 1)
    out_dir = tmp_path / "curve"
    monkeypatch.setattr(sys, "argv", [
        "summarize_paired_validation_curve.py", "--out-dir", str(out_dir),
        f"baseline={tmp_path / 'baseline'}", f"current={tmp_path / 'current'}",
    ])

    curve.main()

    baseline, current = json.loads((out_dir / "paired_validation_curve.json").read_text())
    assert baseline["episodes"] == (1 if baseline_kind == "invalid" else 0)
    assert current["episodes"] == 1
    for key in ("spl_1m", "ne_1m", "spl_3m", "ne_3m"):
        assert baseline[key] is None
        assert baseline[f"delta_{key}"] is None
        assert current[key] is not None
        assert current[f"delta_{key}"] is None
    markdown = (out_dir / "paired_validation_curve.md").read_text()
    assert "N/A" in markdown
    assert "None" not in markdown
    assert (out_dir / "paired_validation_curve.csv").is_file()


@pytest.mark.parametrize("case", ["mixed", "teacher_only", "empty"])
def test_failure_buckets_exclude_unavailable_and_render_empty_buckets(tmp_path, monkeypatch, case):
    import sys

    from tools.eval import summarize_closed_loop_failure_buckets as buckets

    unavailable = {
        "scene_id": "scene", "episode_id": "unavailable",
        "termination_kind": "accepted_teacher_unavailable",
        "termination_reason": "no_teacher_path",
    }
    rows = []
    if case == "mixed":
        rows = [_row(success=1.0), _row(episode_id="2"), unavailable]
    elif case == "teacher_only":
        rows = [unavailable]
    # The watcher hands the consolidated result straight to this CLI.
    raw = tmp_path / "raw"
    shard = raw / "shard_0"
    shard.mkdir(parents=True)
    (shard / "result.json").write_text("".join(json.dumps(row) + "\n" for row in rows))
    final = tmp_path / "final"
    consolidator.consolidate(raw, final, "checkpoint", len(rows), 1)
    monkeypatch.setattr(sys, "argv", [
        "summarize_closed_loop_failure_buckets.py", str(final / "result.json"),
        "--out-dir", str(final),
    ])

    buckets.main()

    summary = json.loads((final / "failure_buckets.json").read_text())
    assert summary["total"] == (2 if case == "mixed" else 0)
    assert summary["failures"] == (1 if case == "mixed" else 0)
    assert summary["resolved_total"] == len(rows)
    assert summary["teacher_unavailable_total"] == (0 if case == "empty" else 1)
    assert summary["teacher_unavailable_by_reason"] == (
        {} if case == "empty" else {"no_teacher_path": 1}
    )
    markdown = (final / "failure_buckets.md").read_text()
    assert "N/A/N/A" in markdown
    assert "None" not in markdown
    assert "unavailable" not in (final / "failure_buckets.csv").read_text()
