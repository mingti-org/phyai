import hashlib
import json
from pathlib import Path

import pytest

from tools.ci.stage1_alignment import comparator_source_sha256, verify_receipt
from tools.ci.stage1_tensor_compare import (
    CANDIDATE_TENSOR_COUNT,
    SHARED_TENSOR_COUNT,
    TensorComparisonError,
    compare_tensor_summaries,
    compare_tensor_summary_files,
    digest_valid,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result_sha256(value: dict) -> str:
    encoded = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(encoded).hexdigest()


def _summary_files(tmp_path):
    record = {"shape": [1], "parameter": _digest()}
    shared_records = {
        "weight": record,
        "understander.lm_head.weight": record,
        "understander.model.language_model.embed_tokens.weight": record,
    }
    shared_records.update({f"shared.tensor.{index:03d}": record for index in range(SHARED_TENSOR_COUNT - 3)})
    native = {
        "phase": "initial",
        "canonical_tensor_count": SHARED_TENSOR_COUNT,
        "records": shared_records,
    }
    candidate = {
        "phase": "initial",
        "canonical_tensor_count": CANDIDATE_TENSOR_COUNT,
        "records": {
            **native["records"],
            "generator.flow_model.state_proj.weight": record,
            "generator.flow_model.state_proj.bias": record,
        },
        "aliases": {
            "understander.lm_head.weight": {
                "primary": "understander.model.language_model.embed_tokens.weight",
                "same_tensor_object": True,
                "same_storage": True,
                "not_an_additional_parameter": True,
                "gradient_and_optimizer_state_reference": ("understander.model.language_model.embed_tokens.weight"),
            }
        },
    }
    paths = {
        "native": tmp_path / "native.json",
        "candidate": tmp_path / "candidate.json",
        "initial_candidate": tmp_path / "initial-candidate.json",
    }
    for name, value in (
        ("native", native),
        ("candidate", candidate),
        ("initial_candidate", candidate),
    ):
        paths[name].write_text(json.dumps(value, sort_keys=True) + "\n")
    return paths


def _receipt(tmp_path, **overrides):
    paths = _summary_files(tmp_path)
    manifest_path = tmp_path / "step-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "stage1-step-manifest.v1",
                "steps": 2000,
                "ranks": 4,
                "first_divergence": None,
                "rows": [
                    {
                        "step": step,
                        "full_state": step < 53,
                        "ranks": [
                            {
                                "rank": rank,
                                "phase": "update",
                                "all_exact": True,
                                "comparison_complete": True,
                                "comparison_sha256": "a" * 64,
                            }
                            for rank in range(4)
                        ],
                    }
                    for step in range(2000)
                ],
            },
            sort_keys=True,
        )
        + "\n"
    )
    result = compare_tensor_summary_files(paths["native"], paths["candidate"], paths["initial_candidate"])
    value = {
        "numeric_comparison_passed": True,
        "checkpoint_save_passed": True,
        "runtime_passed": False,
        "full_acceptance_passed": False,
        "first_divergence": None,
        "alignment_step_count": 2000,
        "comparator": {
            "module": "tools.ci.stage1_tensor_compare",
            "source_sha256": comparator_source_sha256(),
        },
        "comparison": {
            "all_exact": True,
            "first_divergence": None,
            "steps": 2000,
            "method": "raw_tensor_summary",
            "raw_tensor_summary_recomputed": True,
            "coverage": {
                "steps": 2000,
                "ranks": 4,
                "observed_exact_count": 2000,
                "comparison_complete_count": 2000,
                "full_state_sample_count": 53,
                "step_manifest": {
                    "path": str(manifest_path),
                    "sha256": _sha256(manifest_path),
                },
            },
            "inputs": {name: {"path": str(path), "sha256": _sha256(path)} for name, path in paths.items()},
            "result": result,
            "result_sha256": _result_sha256(result),
        },
        "progress": [
            {"rank": rank, "updates": 2000, "last_completed_step": 1999, "complete": True, "passed": True}
            for rank in range(4)
        ],
    }
    value.update(overrides)
    path = tmp_path / "legacy-readonly-comparison.json"
    path.write_text(json.dumps(value))
    return path


def test_stage1_numeric_alignment_does_not_depend_on_launcher_lifecycle(tmp_path):
    result = verify_receipt(_receipt(tmp_path))

    assert result["passed"] is True
    assert result["numeric_alignment_passed"] is True
    assert result["numeric_snapshot_passed"] is True
    assert result["step_manifest_passed"] is True
    assert result["checkpoint_save_reported"] is True
    assert result["launcher_lifecycle_passed"] is False
    assert result["full_acceptance_passed"] is False
    assert result["release_ready"] is False


def test_stage1_snapshot_gate_is_explicitly_not_a_step_alignment(tmp_path):
    receipt = _receipt(tmp_path)
    payload = json.loads(receipt.read_text())
    del payload["comparison"]["coverage"]["step_manifest"]
    receipt.write_text(json.dumps(payload))

    result = verify_receipt(receipt, require_step_manifest=False)

    assert result["passed"] is True
    assert result["gate"] == "numeric_snapshot"
    assert result["numeric_snapshot_passed"] is True
    assert result["numeric_alignment_passed"] is False
    assert result["step_manifest_passed"] is False
    assert result["release_ready"] is False


def test_stage1_strict_gate_rejects_receipt_coverage_without_manifest(tmp_path):
    receipt = _receipt(tmp_path)
    payload = json.loads(receipt.read_text())
    del payload["comparison"]["coverage"]["step_manifest"]
    receipt.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="requires a step manifest"):
        verify_receipt(receipt)


def test_stage1_release_gate_keeps_checkpoint_failure_visible(tmp_path):
    receipt = _receipt(
        tmp_path,
        checkpoint_save_passed=False,
        runtime_passed=True,
        full_acceptance_passed=True,
    )

    result = verify_receipt(receipt)

    assert result["checkpoint_save_reported"] is False
    assert result["release_ready"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"numeric_comparison_passed": False},
        {"first_divergence": {"step": 7}},
        {"alignment_step_count": 1999},
        {"progress": []},
    ],
)
def test_stage1_alignment_rejects_incomplete_or_divergent_receipts(tmp_path, overrides):
    with pytest.raises(ValueError):
        verify_receipt(_receipt(tmp_path, **overrides))


def _summary(phase, records, **extra):
    return {"phase": phase, "records": records, **extra}


def _digest():
    return {
        "sha256": "a" * 64,
        "shape": [1],
        "numel": 1,
        "dtype": "torch.float32",
        "finite": True,
    }


def test_tensor_compare_accepts_the_declared_candidate_contract():
    record = {"shape": [1], "parameter": _digest()}
    shared = {
        "weight": record,
        "understander.lm_head.weight": record,
        "understander.model.language_model.embed_tokens.weight": record,
        **{f"shared.tensor.{index:03d}": record for index in range(SHARED_TENSOR_COUNT - 3)},
    }
    records = {
        **shared,
        "generator.flow_model.state_proj.weight": record,
        "generator.flow_model.state_proj.bias": record,
    }
    summary = _summary(
        "initial",
        records,
        canonical_tensor_count=CANDIDATE_TENSOR_COUNT,
        aliases={
            "understander.lm_head.weight": {
                "primary": "understander.model.language_model.embed_tokens.weight",
                "same_tensor_object": True,
                "same_storage": True,
                "not_an_additional_parameter": True,
                "gradient_and_optimizer_state_reference": ("understander.model.language_model.embed_tokens.weight"),
            }
        },
    )
    native = _summary(
        "initial",
        shared,
        canonical_tensor_count=SHARED_TENSOR_COUNT,
    )
    result = compare_tensor_summaries(native, summary, summary)

    assert digest_valid(record["parameter"])
    assert result["all_exact"] is True
    assert result["candidate_extra_contract"]["passed"] is True


def test_tensor_compare_reports_a_real_field_divergence():
    record = {"shape": [1], "parameter": _digest()}
    shared = {
        "weight": record,
        "understander.lm_head.weight": record,
        "understander.model.language_model.embed_tokens.weight": record,
        **{f"shared.tensor.{index:03d}": record for index in range(SHARED_TENSOR_COUNT - 3)},
    }
    native = _summary("initial", shared, canonical_tensor_count=SHARED_TENSOR_COUNT)
    candidate_digest = {**_digest(), "sha256": "b" * 64}
    candidate_records = {
        **{name: {**value} for name, value in shared.items()},
        "generator.flow_model.state_proj.weight": {"shape": [1], "parameter": _digest()},
        "generator.flow_model.state_proj.bias": {"shape": [1], "parameter": _digest()},
    }
    candidate_records["weight"]["parameter"] = candidate_digest
    candidate = _summary("initial", candidate_records, canonical_tensor_count=CANDIDATE_TENSOR_COUNT)

    result = compare_tensor_summaries(native, candidate, candidate)

    assert result["all_exact"] is False
    assert result["mismatch_count"] == 1
    assert result["mismatches"][0]["field"] == "parameter"


def test_tensor_compare_rejects_incomplete_inventory():
    record = {"shape": [1], "parameter": _digest()}
    summary = _summary("initial", {"weight": record}, canonical_tensor_count=1)

    with pytest.raises(TensorComparisonError, match="canonical tensor count"):
        compare_tensor_summaries(summary, summary, summary)


def test_stage1_alignment_recomputes_the_declared_inputs(tmp_path):
    receipt = _receipt(tmp_path)
    payload = json.loads(receipt.read_text())
    candidate_path = Path(payload["comparison"]["inputs"]["candidate"]["path"])
    candidate = json.loads(candidate_path.read_text())
    candidate["records"]["weight"]["parameter"]["sha256"] = "b" * 64
    candidate_path.write_text(json.dumps(candidate))

    with pytest.raises(ValueError, match="comparison input changed"):
        verify_receipt(receipt)


def test_stage1_alignment_rejects_malformed_progress_rows(tmp_path):
    receipt = _receipt(tmp_path)
    payload = json.loads(receipt.read_text())
    payload["progress"][0] = []
    receipt.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="progress record is malformed"):
        verify_receipt(receipt)


def test_stage1_alignment_rejects_a_self_reported_comparison(tmp_path):
    receipt = _receipt(tmp_path)
    payload = json.loads(receipt.read_text())
    payload["comparison"]["result"]["all_exact"] = False
    receipt.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="does not match the recomputed comparator"):
        verify_receipt(receipt)


def test_stage1_ci_sources_do_not_reference_ignored_experiment_roots():
    paths = (
        Path(".github/workflows/stage1-alignment.yml"),
        Path("tools/ci/stage1_alignment.py"),
        Path("tools/ci/stage1_tensor_compare.py"),
    )
    source = "\n".join(path.read_text() for path in paths)
    ignored_roots = []
    for line in Path(".gitignore").read_text().splitlines():
        pattern = line.strip()
        if not pattern or pattern.startswith("#"):
            continue
        if pattern.startswith("/") or pattern.endswith("/"):
            ignored_roots.append(pattern.rstrip("/").rstrip("*"))
    for root in ignored_roots:
        if root:
            assert root not in source
