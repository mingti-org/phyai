"""Verify a completed RLinf/Enactive Stage 1 alignment artifact.

The tensor-summary comparison implementation lives in
``tools.ci.stage1_tensor_compare``.  This module validates the final receipt
and remains separate from the launcher lifecycle result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from tools.ci.stage1_tensor_compare import (
    CANDIDATE_TENSOR_COUNT,
    SHARED_TENSOR_COUNT,
    TensorComparisonError,
    compare_tensor_summary_files,
)


COMPARATOR_SOURCE = Path(__file__).with_name("stage1_tensor_compare.py")
STEP_MANIFEST_SCHEMA = "stage1-step-manifest.v1"


def comparator_source_sha256() -> str:
    return hashlib.sha256(COMPARATOR_SOURCE.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_input(receipt_path: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("comparison input path must be a non-empty string")
    path = Path(value)
    return path if path.is_absolute() else receipt_path.parent / path


def _require_tracked(path: Path) -> None:
    """Reject repository-local inputs that are absent from a clean checkout."""
    if path.is_symlink():
        raise ValueError(f"comparison evidence may not be a symlink: {path}")
    repo = Path(__file__).resolve().parents[2]
    try:
        # Keep the lexical path for the repository check.  Resolving first
        # would let an ignored symlink escape the repository check by pointing
        # at an external file.
        relative = path.absolute().relative_to(repo)
    except ValueError:
        return
    current = path.absolute()
    while True:
        if current.is_symlink():
            raise ValueError(f"comparison evidence may not use symlinked paths: {path}")
        if current == repo:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", str(relative)],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"comparison input is not tracked by the repository: {relative}")
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", "--", str(relative)],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if ignored.returncode == 0:
        raise ValueError(f"comparison input is ignored by the repository: {relative}")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _validate_step_manifest(
    receipt_path: Path,
    coverage: dict[str, Any],
    *,
    expected_steps: int,
    require_tracked_inputs: bool,
) -> Path:
    metadata = coverage.get("step_manifest")
    if not isinstance(metadata, dict):
        raise ValueError("strict Stage 1 alignment requires a step manifest")
    manifest_path = _resolve_input(receipt_path, metadata.get("path"))
    if require_tracked_inputs:
        _require_tracked(manifest_path)
    if not manifest_path.is_file():
        raise ValueError(f"step manifest does not exist: {manifest_path}")
    expected_sha = metadata.get("sha256")
    actual_sha = _sha256(manifest_path)
    if expected_sha != actual_sha:
        raise ValueError(f"step manifest changed: {manifest_path}")
    manifest = _load(manifest_path)
    if manifest.get("schema") != STEP_MANIFEST_SCHEMA:
        raise ValueError("step manifest schema is unsupported")
    if manifest.get("steps") != expected_steps or manifest.get("ranks") != 4:
        raise ValueError("step manifest coverage differs from the requested Stage 1 budget")
    if manifest.get("first_divergence") is not None:
        raise ValueError("step manifest contains a first divergence")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_steps:
        raise ValueError("step manifest must contain one row for every update")
    full_state_steps = 0
    for step, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("step") != step:
            raise ValueError(f"step manifest row {step} is malformed")
        if type(row.get("full_state")) is not bool:
            raise ValueError(f"step manifest full_state flag is malformed at step {step}")
        rank_rows = row.get("ranks")
        if not isinstance(rank_rows, list) or len(rank_rows) != 4:
            raise ValueError(f"step manifest rank coverage is malformed at step {step}")
        for rank, rank_row in enumerate(rank_rows):
            if not isinstance(rank_row, dict) or rank_row.get("rank") != rank:
                raise ValueError(f"step manifest rank row is malformed at step {step}")
            if (
                rank_row.get("phase") != "update"
                or rank_row.get("all_exact") is not True
                or rank_row.get("comparison_complete") is not True
                or not _is_sha256(rank_row.get("comparison_sha256"))
            ):
                raise ValueError(f"step manifest rank {rank} failed at step {step}")
        if row["full_state"]:
            full_state_steps += 1
    if coverage.get("steps") != expected_steps or coverage.get("ranks") != 4:
        raise ValueError("comparison coverage does not match the step manifest")
    if coverage.get("observed_exact_count") != expected_steps:
        raise ValueError("comparison exact-step count does not match the step manifest")
    if coverage.get("comparison_complete_count") != expected_steps:
        raise ValueError("comparison complete-step count does not match the step manifest")
    if coverage.get("full_state_sample_count") != full_state_steps:
        raise ValueError("comparison full-state sample count does not match the step manifest")
    return manifest_path


def verify_receipt(
    path: Path,
    *,
    expected_steps: int = 2000,
    require_tracked_inputs: bool = False,
    require_step_manifest: bool = True,
) -> dict[str, Any]:
    if require_tracked_inputs:
        _require_tracked(path)
    receipt = _load(path)
    required = {
        "numeric_comparison_passed",
        "runtime_passed",
        "full_acceptance_passed",
        "first_divergence",
        "alignment_step_count",
        "progress",
        "comparator",
        "comparison",
    }
    missing = required - receipt.keys()
    if missing:
        raise ValueError(f"alignment receipt is missing fields: {sorted(missing)}")
    if receipt["alignment_step_count"] != expected_steps:
        raise ValueError("alignment step count differs from the requested Stage 1 budget")
    if receipt["numeric_comparison_passed"] is not True:
        raise ValueError("strict numerical comparison did not pass")
    if receipt["first_divergence"] is not None:
        raise ValueError("alignment contains a first divergence")
    comparator = receipt["comparator"]
    if (
        not isinstance(comparator, dict)
        or comparator.get("module") != "tools.ci.stage1_tensor_compare"
        or comparator.get("source_sha256") != comparator_source_sha256()
    ):
        raise ValueError("alignment receipt was not produced by the repository comparator")
    comparison = receipt["comparison"]
    if (
        not isinstance(comparison, dict)
        or comparison.get("all_exact") is not True
        or comparison.get("first_divergence") is not None
        or comparison.get("steps") != expected_steps
    ):
        raise ValueError("alignment receipt does not contain a passing repository comparison")
    if comparison.get("method") != "raw_tensor_summary":
        raise ValueError("comparison was not produced from raw tensor summaries")
    if comparison.get("raw_tensor_summary_recomputed") is not True:
        raise ValueError("comparison does not declare a raw tensor recomputation")
    coverage = comparison.get("coverage")
    if (
        not isinstance(coverage, dict)
        or type(coverage.get("steps")) is not int
        or type(coverage.get("ranks")) is not int
    ):
        raise ValueError("comparison coverage metadata is malformed")
    manifest_path: Path | None = None
    if require_step_manifest:
        manifest_path = _validate_step_manifest(
            path,
            coverage,
            expected_steps=expected_steps,
            require_tracked_inputs=require_tracked_inputs,
        )
    inputs = comparison.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != {
        "native",
        "candidate",
        "initial_candidate",
    }:
        raise ValueError("comparison must bind native, candidate, and initial summaries")
    input_paths: dict[str, Path] = {}
    for name, metadata in inputs.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"comparison input metadata is malformed: {name}")
        input_path = _resolve_input(path, metadata.get("path"))
        if require_tracked_inputs:
            _require_tracked(input_path)
        if not input_path.is_file():
            raise ValueError(f"comparison input does not exist: {input_path}")
        expected_sha = metadata.get("sha256")
        actual_sha = _sha256(input_path)
        if expected_sha != actual_sha:
            raise ValueError(f"comparison input changed: {input_path}")
        input_paths[name] = input_path
    try:
        recomputed = compare_tensor_summary_files(
            input_paths["native"],
            input_paths["candidate"],
            input_paths["initial_candidate"],
        )
    except TensorComparisonError as exc:
        raise ValueError(f"raw tensor comparator failed: {exc}") from exc
    if recomputed.get("all_exact") is not True:
        raise ValueError("recomputed raw tensor comparison did not pass")
    if (
        recomputed.get("native_canonical_tensor_count") != SHARED_TENSOR_COUNT
        or recomputed.get("candidate_canonical_tensor_count") != CANDIDATE_TENSOR_COUNT
    ):
        raise ValueError("recomputed comparison has incomplete tensor inventory")
    recorded_result = comparison.get("result")
    if not isinstance(recorded_result, dict) or recorded_result != recomputed:
        raise ValueError("receipt comparison does not match the recomputed comparator result")
    if (
        comparison.get("result_sha256")
        != hashlib.sha256((json.dumps(recomputed, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    ):
        raise ValueError("receipt comparator result digest does not match")
    progress = receipt["progress"]
    if not isinstance(progress, list) or len(progress) != 4:
        raise ValueError("alignment receipt must contain four rank progress records")
    for rank, row in enumerate(progress):
        if not isinstance(row, dict):
            raise ValueError(f"rank {rank} progress record is malformed")
        if (
            row.get("rank") != rank
            or row.get("updates") != expected_steps
            or row.get("last_completed_step") != expected_steps - 1
            or row.get("complete") is not True
            or row.get("passed") is not True
        ):
            raise ValueError(f"rank {rank} did not complete the exact Stage 1 budget")
    launcher_lifecycle_passed = receipt["runtime_passed"] is True
    full_acceptance_passed = receipt["full_acceptance_passed"] is True
    checkpoint_save_reported = receipt.get("checkpoint_save_passed") is True
    return {
        "schema": "stage1-alignment-ci-result.v2",
        "passed": True,
        "gate": "numeric_alignment" if require_step_manifest else "numeric_snapshot",
        "numeric_alignment_passed": require_step_manifest,
        "numeric_snapshot_passed": True,
        "step_manifest_passed": require_step_manifest,
        "checkpoint_save_reported": checkpoint_save_reported,
        "launcher_lifecycle_passed": launcher_lifecycle_passed,
        "full_acceptance_passed": full_acceptance_passed,
        "release_ready": (
            require_step_manifest and checkpoint_save_reported and launcher_lifecycle_passed and full_acceptance_passed
        ),
        "steps": expected_steps,
        "first_divergence": None,
        "step_manifest": str(manifest_path) if manifest_path is not None else None,
        "source_receipt": str(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--require-tracked-inputs",
        action="store_true",
        help="Require repository-local tensor summaries to be tracked files.",
    )
    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help="Verify one raw tensor snapshot without claiming a complete step alignment.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    result = verify_receipt(
        args.receipt,
        expected_steps=args.steps,
        require_tracked_inputs=args.require_tracked_inputs,
        require_step_manifest=not args.snapshot_only,
    )
    payload = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
