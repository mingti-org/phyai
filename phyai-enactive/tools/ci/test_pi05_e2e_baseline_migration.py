"""Fail-closed migration boundaries; no GPU or fabricated learning acceptance."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from tools.ci.archive import pi05_e2e_baseline_migration as migration


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def manifest(root):
    files = {
        p.relative_to(root).as_posix(): migration.sha(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "source-manifest.json"
    }
    dump(root / "source-manifest.json", {"files": files})


@pytest.fixture
def snapshots(tmp_path):
    roots = [tmp_path / "old", tmp_path / "new"]
    for root in roots:
        (root / "enactive/runtime/inference/manipulation").mkdir(parents=True)
        (root / migration.HANDLER).write_text("before\nafter\n")
        for name in ("pi05_e2e.py", "pi05_e2e_evaluation.py", "pi05_e2e_training.py"):
            path = root / "tools/ci" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(Path(__file__).with_name(name).read_bytes())
    (roots[1] / migration.HANDLER).write_text("before\n" + migration.RESET_FIX + "after\n")
    for root in roots:
        manifest(root)
    return roots


def test_reviewed_inference_only_change(snapshots):
    before, after = migration.verify_source_change(*snapshots)
    assert before != after


@pytest.mark.parametrize("change", ["model", "recipe", "handler_extra", "unsealed", "mutated"])
def test_source_changes_fail_closed(snapshots, change):
    new = snapshots[1]
    if change == "model":
        path = new / "enactive/modeling/models/model.py"
        path.parent.mkdir(parents=True)
        path.write_text("changed")
    elif change == "recipe":
        (new / "tools/ci/pi05_e2e.py").write_text("changed")
    elif change == "handler_extra":
        with (new / migration.HANDLER).open("a") as handle:
            handle.write("extra")
    elif change == "unsealed":
        (new / "tools/ci/unsealed.py").write_text("extra")
    else:
        (new / migration.HANDLER).write_text("tampered")
    if change not in ("unsealed", "mutated"):
        manifest(new)
    with pytest.raises(ValueError):
        migration.verify_source_change(*snapshots)


@pytest.fixture
def candidate():
    measurements = {
        "initializer_sha256": "weights",
        "seed": 7,
        "environment": {},
        "dataset_files": {},
        "gpu": "H800",
        "recipe": "learning",
        "recipe_settings": {},
        "sample_order": {},
        "normalization_sha256": "norm",
        "loss": [1.0],
        "grad_norm": [2.0],
        "open_loop": {"mae": 0.2},
        "closed_loop": {"fixed": True},
        "task_learning": {"native_successes": {"baseline": 0, "candidate": 1}},
    }
    return {
        "migration_schema": migration.SCHEMA,
        "verified": False,
        "source_sha256": "runtime",
        "measurements": measurements,
        "tolerances": {name: {"abs_tol": 1e-6, "rel_tol": 1e-5} for name in ("loss", "grad_norm", "open_loop")},
        "provenance": {
            "training_output": "/calibration",
            "training_report_sha256": "first",
            "full_training_started": 1,
        },
    }


def independent(candidate):
    result = deepcopy(candidate)
    result["provenance"] = {
        "training_output": "/independent",
        "training_report_sha256": "second",
        "full_training_started": 2,
    }
    return result


def test_distinct_execution_uses_original_baseline_gate(candidate):
    result = migration.promote(candidate, independent(candidate))
    assert result["verified"] is True
    assert candidate["verified"] is False


@pytest.mark.parametrize("field", ["training_output", "training_report_sha256", "full_training_started"])
def test_copied_training_cannot_be_independent(candidate, field):
    second = independent(candidate)
    second["provenance"][field] = candidate["provenance"][field]
    with pytest.raises(ValueError, match="distinct completed execution"):
        migration.promote(candidate, second)


@pytest.mark.parametrize("field", ["loss", "grad_norm", "closed_loop", "native_successes", "source"])
def test_regression_or_protocol_mismatch_rejected(candidate, field):
    second = independent(candidate)
    if field in ("loss", "grad_norm"):
        second["measurements"][field] = [999.0]
    elif field == "closed_loop":
        second["measurements"][field] = {"fixed": False}
    elif field == "native_successes":
        second["measurements"]["task_learning"][field]["candidate"] = 0
    else:
        second["source_sha256"] = "another-runtime"
    with pytest.raises((ValueError, AssertionError)):
        migration.promote(candidate, second)


def test_incomplete_training_report_rejected(tmp_path):
    with pytest.raises(ValueError, match="Incomplete training"):
        migration.validate_training_report({"passed": False}, tmp_path)


def test_missing_independent_receipt_writes_nothing(tmp_path, monkeypatch, candidate):
    path = tmp_path / "candidate.json"
    dump(path, candidate)
    output = tmp_path / "fixture.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "migration",
            "verify",
            "--candidate",
            str(path),
            "--evidence",
            str(tmp_path / "absent"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(FileNotFoundError):
        migration.main()
    assert not output.exists()


def test_native_trace_tampering_rejected(tmp_path):
    steps = [{"step_id": 0, "continuous_action": [[0.0] * 7], "chunk_execute_horizon": 1}]
    digest = hashlib.sha256(json.dumps(steps, sort_keys=True, allow_nan=False).encode()).hexdigest()
    episodes = []
    for index in range(10):
        detail = {
            "steps": steps,
            "episode_id": str(index),
            "success": True,
            "server_episode_end": True,
            "end_reason": "success",
            "termination_info": {"success": True},
        }
        dump(tmp_path / f"closed_loop/{index}/client_result.json", detail)
        episodes.append(
            {
                "folder": str(index),
                "episode_id": str(index),
                "success": True,
                "action_trace_sha256": digest,
                "termination_info": {"success": True},
            }
        )
    evaluation = {"closed_loop": {"episodes": episodes}}
    migration.verify_native_artifacts(tmp_path, evaluation)
    path = tmp_path / "closed_loop/0/client_result.json"
    detail = json.loads(path.read_text())
    detail["steps"][0]["continuous_action"][0][0] = 1.0
    dump(path, detail)
    with pytest.raises(ValueError, match="trace changed"):
        migration.verify_native_artifacts(tmp_path, evaluation)


def test_old_measured_fixture_can_be_absent_from_eval_snapshot(snapshots):
    old, _ = snapshots
    dump(old / "tools/ci/fixtures/pi05_e2e/learning-baseline.json", {"measurements": {}})
    manifest(old)
    migration.verify_source_change(*snapshots)


def test_candidate_cannot_write_repository_fixture(tmp_path, monkeypatch):
    output = Path(__file__).resolve().parent / "fixtures/unverified-migration-test.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "migration",
            "candidate",
            "--evidence",
            str(tmp_path / "absent"),
            "--original-baseline",
            str(tmp_path / "absent"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(ValueError, match="unverified candidate"):
        migration.main()
    assert not output.exists()


def test_unsealed_tolerance_substitution_rejected(tmp_path, candidate):
    path = tmp_path / "original.json"
    dump(path, candidate)
    report = {
        "baseline": {"recorded": str(path)},
        "measurements": candidate["measurements"],
        "source_sha256": candidate["source_sha256"],
    }
    seal = {"files": {str(path.resolve()): migration.sha(path)}}
    migration.original_baseline(report, path, seal)
    changed = deepcopy(candidate)
    changed["tolerances"]["loss"]["abs_tol"] = 999
    dump(path, changed)
    with pytest.raises(ValueError, match="not bound"):
        migration.original_baseline(report, path, seal)
    other = tmp_path / "substitute.json"
    dump(other, candidate)
    with pytest.raises(ValueError, match="original recorded"):
        migration.original_baseline(report, other, seal)


@pytest.mark.parametrize("change", ["missing_stage", "failed_stage", "pretrained"])
def test_incomplete_or_nonrandom_chain_rejected(tmp_path, change):
    report = {
        "schema": "enactive.pi05-e2e.v2",
        "passed": True,
        "recipe": "learning",
        "initialization": "random",
        "recipe_settings": migration.RECIPES["learning"],
        "stages": [{"name": name, "returncode": 0} for name in migration.STAGES],
    }
    if change == "missing_stage":
        report["stages"].pop()
    elif change == "failed_stage":
        report["stages"][3]["returncode"] = 1
    else:
        report["initialization"] = "pretrained"
    with pytest.raises(ValueError):
        migration.validate_training_report(report, tmp_path)


def test_verify_rejects_swapped_baseline_path_hash_and_tolerances(tmp_path, monkeypatch, candidate):
    original = tmp_path / "training/original.json"
    dump(original, candidate)
    report = {
        "baseline": {"recorded": str(original)},
        "measurements": candidate["measurements"],
        "source_sha256": candidate["source_sha256"],
    }
    dump(tmp_path / "training/report.json", report)
    seal_path = tmp_path / "seal.json"
    dump(seal_path, {"files": {str(original.resolve()): migration.sha(original)}})
    evidence_path = tmp_path / "calibration.json"
    dump(evidence_path, {"training_output": str(tmp_path / "training"), "evaluation_seal": str(seal_path)})
    candidate["provenance"]["evidence"] = str(evidence_path)
    calibration = deepcopy(candidate)
    second = independent(candidate)
    second_evidence = tmp_path / "independent.json"
    dump(second_evidence, {"training_output": str(tmp_path / "independent")})
    # Attack all three self-reported fields together, keeping measurements plausible.
    relaxed = deepcopy(candidate)
    relaxed["tolerances"]["loss"]["abs_tol"] = 999.0
    substituted = tmp_path / "relaxed.json"
    dump(substituted, relaxed)
    candidate["provenance"]["original_baseline"] = str(substituted)
    candidate["provenance"]["original_baseline_sha256"] = migration.sha(substituted)
    candidate["tolerances"] = relaxed["tolerances"]
    candidate_path = tmp_path / "candidate.json"
    dump(candidate_path, candidate)
    output = tmp_path / "verified.json"
    monkeypatch.setattr(migration, "collect", lambda path: calibration if path == evidence_path else second)
    monkeypatch.setattr(
        "sys.argv",
        [
            "migration",
            "verify",
            "--candidate",
            str(candidate_path),
            "--evidence",
            str(second_evidence),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(ValueError, match="identity differs from sealed calibration"):
        migration.main()
    assert not output.exists()
