"""Repository-owned strict comparison for Stage 1 tensor-summary evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


EXTRA_CANDIDATE_PARAMETERS = frozenset(
    {"generator.flow_model.state_proj.weight", "generator.flow_model.state_proj.bias"}
)
SHARED_ALIAS = "understander.lm_head.weight"
EMBEDDING = "understander.model.language_model.embed_tokens.weight"
SHARED_TENSOR_COUNT = 877
CANDIDATE_TENSOR_COUNT = 879
_REQUIRED_FIELDS = {
    "initial": ("parameter",),
    "gradient": ("parameter", "gradient"),
    "optimizer": ("parameter", "step", "exp_avg", "exp_avg_sq"),
}
_DTYPE_BYTES = {
    "torch.bfloat16": 2,
    "torch.float16": 2,
    "torch.float32": 4,
    "torch.float64": 8,
}


class TensorComparisonError(ValueError):
    """Raised when tensor-summary evidence is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TensorComparisonError(message)


def digest_valid(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    shape = value.get("shape")
    digest = value.get("sha256")
    return (
        isinstance(digest, str)
        and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest)
        and isinstance(shape, list)
        and all(type(size) is int and size >= 0 for size in shape)
        and type(value.get("numel")) is int
        and value.get("numel") == math.prod(shape)
        and value["numel"] > 0
        and value.get("dtype") in _DTYPE_BYTES
        and value.get("finite") is True
    )


def _zero_digest(num_bytes: int) -> str:
    digest = hashlib.sha256()
    block = bytes(min(num_bytes, 1024 * 1024))
    while num_bytes:
        size = min(num_bytes, len(block))
        digest.update(block[:size])
        num_bytes -= size
    return digest.hexdigest()


def _is_zero_tensor(value: Any) -> bool:
    return digest_valid(value) and value["sha256"] == _zero_digest(value["numel"] * _DTYPE_BYTES[value["dtype"]])


def _candidate_extra_contract(
    native: dict[str, Any],
    candidate: dict[str, Any],
    initial_candidate: dict[str, Any],
) -> dict[str, Any]:
    native_records = native["records"]
    candidate_records = candidate["records"]
    initial_records = initial_candidate["records"]
    _require(
        EMBEDDING in candidate_records,
        f"candidate embedding record is missing: {EMBEDDING}",
    )
    extras = set(candidate_records) - set(native_records)
    aliases = candidate.get("aliases", {})
    _require(isinstance(aliases, dict), "candidate aliases are malformed")
    alias = aliases.get(SHARED_ALIAS, {})
    _require(isinstance(alias, dict), "shared alias contract is malformed")
    checks: dict[str, bool] = {
        "only_expected_candidate_extras": extras == EXTRA_CANDIDATE_PARAMETERS,
        "one_shared_alias": set(aliases) == {SHARED_ALIAS},
        "shared_primary_correct": alias.get("primary") == EMBEDDING,
        "shared_identity": alias.get("same_tensor_object") is True,
        "shared_storage": alias.get("same_storage") is True,
        "no_duplicate_parameter": alias.get("not_an_additional_parameter") is True,
        "shared_optimizer_reference": (alias.get("gradient_and_optimizer_state_reference") == EMBEDDING),
    }
    for name in sorted(extras):
        row = candidate_records[name]
        _require(isinstance(row, dict), f"candidate record is malformed for {name}")
        if native["phase"] == "initial":
            checks[f"{name}.finite"] = row["parameter"].get("finite") is True
        elif native["phase"] == "gradient":
            checks[f"{name}.gradient_absent"] = row.get("gradient") is None
        else:
            _require(
                name in initial_records,
                f"initial candidate record is missing for {name}",
            )
            checks[f"{name}.parameter_unchanged"] = row["parameter"] == initial_records[name]["parameter"]
            checks[f"{name}.optimizer_step_inactive"] = row.get("step") in (None, 0)
            for field in ("exp_avg", "exp_avg_sq"):
                value = row.get(field)
                checks[f"{name}.{field}_inactive"] = value is None or _is_zero_tensor(value)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "names": sorted(extras),
    }


def _validate_summary_records(
    name: str,
    summary: dict[str, Any],
    *,
    expected_count: int,
) -> None:
    phase = summary.get("phase")
    required = _REQUIRED_FIELDS.get(phase)
    _require(required is not None, f"{name} has an unsupported summary phase")
    records = summary["records"]
    _require(
        summary.get("canonical_tensor_count") == expected_count,
        f"{name} canonical tensor count differs",
    )
    _require(
        len(records) == expected_count,
        f"{name} record coverage differs",
    )
    for key, record in records.items():
        missing = set(required) - set(record)
        _require(not missing, f"{name} record {key} is missing {sorted(missing)}")
        parameter = record.get("parameter")
        if parameter is not None:
            _require(digest_valid(parameter), f"{name} parameter digest is invalid for {key}")
        else:
            _require("parameter" not in required, f"{name} parameter is missing for {key}")
        for field in ("gradient", "exp_avg", "exp_avg_sq"):
            value = record.get(field)
            _require(
                value is None or digest_valid(value),
                f"{name} {field} digest is invalid for {key}",
            )
        if "step" in record:
            _require(
                type(record["step"]) is int and record["step"] >= 0,
                f"{name} optimizer step is invalid for {key}",
            )


def compare_tensor_summaries(
    native: dict[str, Any],
    candidate: dict[str, Any],
    initial_candidate: dict[str, Any],
) -> dict[str, Any]:
    """Compare complete native/candidate tensor summaries without tolerances.

    The only candidate-only state accepted is the declared flow-model extra
    parameter set and the single shared lm-head alias contract.
    """
    _require(native.get("phase") == candidate.get("phase"), "tensor summary phases differ")
    _require(isinstance(native.get("records"), dict), "native records are missing")
    _require(isinstance(candidate.get("records"), dict), "candidate records are missing")
    _require(isinstance(initial_candidate, dict), "initial candidate summary is missing")
    _require(
        initial_candidate.get("phase") == native.get("phase"),
        "initial candidate summary phase differs",
    )
    _require(
        isinstance(initial_candidate.get("records"), dict),
        "initial candidate records are missing",
    )
    for summary_name, summary in (
        ("native", native),
        ("candidate", candidate),
        ("initial_candidate", initial_candidate),
    ):
        for name, record in summary["records"].items():
            _require(
                isinstance(record, dict),
                f"{summary_name} record is malformed for {name}",
            )
    _validate_summary_records("native", native, expected_count=SHARED_TENSOR_COUNT)
    _validate_summary_records("candidate", candidate, expected_count=CANDIDATE_TENSOR_COUNT)
    _validate_summary_records("initial_candidate", initial_candidate, expected_count=CANDIDATE_TENSOR_COUNT)
    extra = _candidate_extra_contract(native, candidate, initial_candidate)
    mismatches: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    names = sorted(set(native["records"]) | (set(candidate["records"]) - EXTRA_CANDIDATE_PARAMETERS))
    for name in names:
        left = native["records"].get(name)
        right = candidate["records"].get(name)
        if left is None or right is None:
            mismatches.append(
                {"key": name, "field": "presence", "native": left is not None, "candidate": right is not None}
            )
            continue
        _require(left.get("shape") == right.get("shape"), f"shape differs for {name}")
        # ``source`` identifies the producing implementation and is expected to
        # differ between native and candidate summaries; shape remains part of
        # the contract and is checked above.
        for field in sorted((set(left) | set(right)) - {"source", "shape"}):
            expected = left.get(field)
            actual = right.get(field)
            counts[f"{field}_total"] += 1
            equal = expected == actual
            if isinstance(expected, dict) and "sha256" in expected:
                equal = equal and digest_valid(expected) and digest_valid(actual)
            if equal:
                counts[f"{field}_exact"] += 1
            else:
                mismatches.append({"key": name, "field": field, "native": expected, "candidate": actual})
    return {
        "phase": native["phase"],
        "all_exact": not mismatches and extra["passed"],
        "candidate_extra_contract": extra,
        "native_canonical_tensor_count": native.get("canonical_tensor_count"),
        "candidate_canonical_tensor_count": candidate.get("canonical_tensor_count"),
        "counts": dict(counts),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _load_summary(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TensorComparisonError(f"cannot read tensor summary {path}: {exc}") from exc
    _require(isinstance(value, dict), f"tensor summary {path} must be a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_tensor_summary_files(
    native_path: Path,
    candidate_path: Path,
    initial_candidate_path: Path,
) -> dict[str, Any]:
    """Load and compare the three declared summary files.

    The file digests are returned with the comparison so a receipt can bind
    the exact inputs that the repository comparator consumed.
    """
    paths = {
        "native": native_path,
        "candidate": candidate_path,
        "initial_candidate": initial_candidate_path,
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise TensorComparisonError(f"tensor summary file is missing: {missing}")
    result = compare_tensor_summaries(
        _load_summary(native_path),
        _load_summary(candidate_path),
        _load_summary(initial_candidate_path),
    )
    result["input_sha256"] = {name: _sha256(path) for name, path in paths.items()}
    return result
