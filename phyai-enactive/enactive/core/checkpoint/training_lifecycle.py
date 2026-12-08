"""Shared training-checkpoint boundaries and strict policy completion lifecycle.

Periodic ``checkpoint-N`` directories are resumable only when the shared policy
checkpoint validator accepts their model, optimizer, scheduler, RNG, manifest,
and Trainer state. A completed run root is a loadable final policy rather than a
resume point; its versioned completion record is published only after policy and
step validation succeeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.publication import fsync_checkpoint_directory, write_checkpoint_json
from enactive.core.checkpoint.resume_validation import active_training_world_size
from enactive.core.checkpoint.schema import (
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_MANIFEST_FILENAME,
    COMPONENT_MANIFEST_FILENAME,
    assert_brand_neutral_checkpoint_payload,
    ensure_deepspeed_latest_record,
    finalize_policy_checkpoint,
    validate_checkpoint_consistency_marker,
    validate_policy_checkpoint_directory,
    validate_policy_checkpoint_node_local_save_candidate,
    validate_policy_checkpoint_sync_candidate,
    training_precision_contract,
    training_model_state_required,
)


logger = logging.getLogger(__name__)

TRAINING_COMPLETE_FILENAME = "training_complete.json"
TRAINING_COMPLETE_SCHEMA = "training_complete"
TRAINING_COMPLETE_VERSION = 1

_CHECKPOINT_NAME_PATTERN = re.compile(r"^checkpoint-(\d+)$")
_TRAINING_COMPLETE_FIELDS = {"schema", "version", "global_step"}
_TRAINER_STATE_NODE_LOCAL_FIELDS = {
    "is_local_process_zero",
    "is_world_process_zero",
    "log_history",
}


def prepare_training_checkpoint_save(checkpoint_dir: str | Path) -> None:
    """Revoke completion records before a writer overwrites training state."""

    root = Path(checkpoint_dir)
    removed = False
    try:
        for filename in (
            CHECKPOINT_MANIFEST_FILENAME,
            COMPONENT_MANIFEST_FILENAME,
            CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
        ):
            try:
                (root / filename).unlink()
            except FileNotFoundError:
                continue
            removed = True
    finally:
        if removed:
            fsync_checkpoint_directory(root)


def validate_training_checkpoint_precision(
    checkpoint_dir: str | Path,
    *,
    compute_precision: str,
    parameter_precision: str,
    optimizer_precision: str,
    reduction_precision: str,
    parameter_precision_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate resume precision and return the checkpoint-owned runtime facts."""
    root = Path(checkpoint_dir)
    manifests = [root / name for name in (CHECKPOINT_MANIFEST_FILENAME, COMPONENT_MANIFEST_FILENAME)
                 if (root / name).is_file()]
    if len(manifests) != 1:
        raise ValueError("Training resume requires exactly one policy or component manifest")
    manifest_path = manifests[0]
    try:
        runtime = _load_json_object(manifest_path, artifact_name=manifest_path.name).get("runtime")
        if not isinstance(runtime, dict):
            raise ValueError("runtime must be an object")
        stored = training_precision_contract(runtime)
        training_model_state_required(runtime)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot validate checkpoint precision contract at {manifest_path}: {exc}") from exc
    requested = training_precision_contract({
        "training_compute_precision": compute_precision,
        "training_parameter_precision": parameter_precision,
        "optimizer_precision": optimizer_precision,
        "reduction_precision": reduction_precision,
        "training_parameter_precision_overrides": parameter_precision_overrides,
    })
    for field, label in (
        ("training_compute_precision", "compute precision"),
        ("training_parameter_precision", "parameter precision"),
        ("optimizer_precision", "optimizer precision"),
        ("training_parameter_precision_overrides", "parameter precision overrides"),
        ("reduction_precision", "reduction precision"),
    ):
        if stored[field] != requested[field]:
            raise ValueError(
                f"Checkpoint/runtime {label} mismatch: checkpoint={stored[field]!r}, runtime={requested[field]!r}"
            )

    return runtime


def _load_json_object(path: Path, *, artifact_name: str) -> dict[str, Any]:
    from enactive.core.common.json_utils import load_json_object

    return load_json_object(path, artifact_name=artifact_name)


def _non_negative_step(value: Any, *, artifact_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{artifact_name} global_step must be a non-negative integer, got {value!r}"
        )
    return value


def validate_resumable_policy_checkpoint(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int | None = None,
    expected_world_size: int | None = None,
) -> dict[str, Any]:
    """Validate one full policy checkpoint before passing it to Trainer."""

    return validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
        require_trainer_state=True,
        purpose="resume",
    )


def classify_checkpoint_layout(
    checkpoint_dir: str | Path, *, expected_global_step: int
) -> str:
    """Classify local state before synchronization without writing or admitting it for resume."""
    step = _non_negative_step(expected_global_step, artifact_name="checkpoint layout")
    root = Path(checkpoint_dir)
    if root.is_symlink() or not root.is_dir():
        return "missing"
    expected_tag = f"global_step{step}"
    tags = list(root.glob("global_step*"))
    for tag in tags:
        if tag.name != expected_tag:
            raise ValueError(f"Foreign DeepSpeed tag {tag.name}; expected {expected_tag}")
        if tag.is_symlink() or not tag.is_dir():
            raise ValueError(f"DeepSpeed tag must be a local directory: {tag}")

    latest = root / "latest"
    if latest.exists() or latest.is_symlink():
        if latest.is_symlink() or not latest.is_file():
            raise ValueError(f"DeepSpeed latest must be a local file: {latest}")
        value = latest.read_text(encoding="utf-8").rstrip("\n")
        if value != expected_tag or not tags:
            raise ValueError(f"DeepSpeed latest must reference existing {expected_tag}: {value!r}")

    has_fsdp = any(
        path.exists() or path.is_symlink()
        for path in (root / "pytorch_model_fsdp_0", root / "optimizer_0")
    )
    if tags and has_fsdp:
        raise ValueError("Checkpoint mixes DeepSpeed and FSDP state")
    return "deepspeed" if tags else "fsdp" if has_fsdp else "plain"


def validate_coordinated_sync_candidate(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int | None = None,
) -> dict[str, Any]:
    """Admit a leader checkpoint to coordinated gather, never to resume."""

    return validate_policy_checkpoint_sync_candidate(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
    )


def validate_coordinated_checkpoint_marker(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int,
) -> dict[str, Any]:
    """Validate one peer's rank-identical checkpoint consistency marker."""

    return validate_checkpoint_consistency_marker(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
    )


def validate_coordinated_node_local_save(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int,
    expected_local_world_size: int | None = None,
    deepspeed_local_ranks: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Admit one node's rank-local distributed save."""

    return validate_policy_checkpoint_node_local_save_candidate(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
        expected_local_world_size=expected_local_world_size,
        deepspeed_local_ranks=deepspeed_local_ranks,
    )


def _positive_int_env(*names: str) -> int | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0:
            return value
    return None


def _non_negative_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _distributed_resume_world_size() -> int | None:
    world_size = active_training_world_size()
    if world_size is not None:
        return world_size
    num_nodes = _positive_int_env("NUM_NODES")
    gpus_per_node = _positive_int_env("NUM_GPUS_PER_NODE", "NUM_GPUS")
    if num_nodes is not None and gpus_per_node is not None:
        return num_nodes * gpus_per_node
    return None


def _distributed_resume_local_world_size() -> int | None:
    return _positive_int_env("LOCAL_WORLD_SIZE", "NUM_GPUS_PER_NODE", "NUM_GPUS")


def _distributed_resume_local_ranks() -> tuple[int, ...] | None:
    rank = _non_negative_int_env("RANK")
    local_rank = _non_negative_int_env("LOCAL_RANK")
    local_world_size = _distributed_resume_local_world_size()
    if rank is None or local_rank is None or local_world_size is None:
        return None
    first_rank = rank - local_rank
    if first_rank < 0 or first_rank % local_world_size:
        return None
    return tuple(range(first_rank, first_rank + local_world_size))


def _validate_node_local_deepspeed_resume_if_available(
    checkpoint: Path,
    *,
    expected_global_step: int | None = None,
) -> bool:
    directory_step: int | None = expected_global_step
    if directory_step is None:
        match = _CHECKPOINT_NAME_PATTERN.fullmatch(checkpoint.name)
        if match is not None:
            directory_step = int(match.group(1))
    if directory_step is None:
        return False
    world_size = _distributed_resume_world_size()
    local_size = _distributed_resume_local_world_size()
    if world_size is None or local_size is None or not 0 < local_size < world_size or world_size % local_size:
        return False
    if not ensure_deepspeed_latest_record(
        checkpoint,
        expected_global_step=directory_step,
    ):
        return False
    validate_coordinated_node_local_save(
        checkpoint,
        expected_global_step=directory_step,
        expected_world_size=world_size,
        expected_local_world_size=local_size,
        deepspeed_local_ranks=_distributed_resume_local_ranks(),
    )
    return True


def trainer_state_resume_fingerprint(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
) -> str:
    """Hash resume-relevant Trainer state while ignoring node-local diagnostics."""

    state_path = Path(checkpoint_dir) / "trainer_state.json"
    payload = _load_json_object(state_path, artifact_name="trainer_state.json")
    step = _non_negative_step(
        payload.get("global_step"),
        artifact_name="trainer_state.json",
    )
    if step != expected_global_step:
        raise ValueError(
            "trainer_state.json global_step does not match the coordinated "
            f"checkpoint step: {step} != {expected_global_step}"
        )
    resume_state = {
        key: value
        for key, value in payload.items()
        if key not in _TRAINER_STATE_NODE_LOCAL_FIELDS
    }
    try:
        canonical = json.dumps(
            resume_state,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("trainer_state.json is not canonically serializable") from exc
    return hashlib.sha256(canonical).hexdigest()


def _latest_resumable_policy_checkpoint(output_dir: str | Path) -> Path:
    root = Path(output_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Cannot auto-resume because the training output directory does not exist: {root}"
        )

    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        match = _CHECKPOINT_NAME_PATTERN.fullmatch(child.name)
        if match is not None and child.is_dir():
            candidates.append((int(match.group(1)), child))
    candidates.sort(key=lambda item: item[0], reverse=True)

    if not candidates:
        raise FileNotFoundError(
            f"Cannot auto-resume because no checkpoint-N directories exist in {root}"
        )

    failures: list[str] = []
    for expected_step, candidate in candidates:
        try:
            validate_resumable_policy_checkpoint(
                candidate,
                expected_global_step=expected_step,
                expected_world_size=_distributed_resume_world_size() or 1,
            )
        except (OSError, ValueError) as exc:
            try:
                if _validate_node_local_deepspeed_resume_if_available(
                    candidate,
                    expected_global_step=expected_step,
                ):
                    return candidate
            except (OSError, ValueError) as node_local_exc:
                failures.append(f"{candidate.name}: {node_local_exc}")
                logger.warning(
                    "Skipping invalid node-local DeepSpeed checkpoint %s: %s",
                    candidate,
                    node_local_exc,
                )
                continue
            failures.append(f"{candidate.name}: {exc}")
            logger.warning("Skipping invalid resume checkpoint %s: %s", candidate, exc)
            continue
        return candidate

    detail = "; ".join(failures)
    raise ValueError(
        f"No complete policy checkpoint is available for auto-resume in {root}: {detail}"
    )


def resolve_policy_resume_checkpoint(
    resume_from_checkpoint: Any,
    *,
    output_dir: str | Path,
) -> str | None:
    """Resolve explicit/automatic Trainer resume through the policy ABI gate."""

    value = resume_from_checkpoint
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() in {"false", "none", "off", "no"}:
            return None
        if value.lower() == "true":
            value = True
    if value is None or value is False:
        return None

    if value is True:
        return str(_latest_resumable_policy_checkpoint(output_dir))

    checkpoint = Path(os.fspath(value)).expanduser()
    try:
        expected_global_step = None
        match = _CHECKPOINT_NAME_PATTERN.fullmatch(checkpoint.name)
        if match is not None:
            expected_global_step = int(match.group(1))
        if expected_global_step is not None:
            ensure_deepspeed_latest_record(
                checkpoint,
                expected_global_step=expected_global_step,
            )
        validate_resumable_policy_checkpoint(checkpoint, expected_world_size=_distributed_resume_world_size() or 1)
    except ValueError as strict_exc:
        try:
            admitted = _validate_node_local_deepspeed_resume_if_available(
                checkpoint,
                expected_global_step=expected_global_step,
            )
        except (OSError, ValueError) as node_local_exc:
            raise node_local_exc from strict_exc
        if not admitted:
            raise
    return str(checkpoint)


def remove_training_completion_record(output_dir: str | Path) -> None:
    """Remove a prior success record before starting or extending a run."""

    root = Path(output_dir)
    marker = root / TRAINING_COMPLETE_FILENAME
    existed = marker.exists() or marker.is_symlink()
    marker.unlink(missing_ok=True)
    if existed:
        fsync_checkpoint_directory(root)


def finalize_training_output(
    output_dir: str | Path,
    *,
    global_step: int,
) -> dict[str, Any]:
    """Validate the final policy root and atomically publish run completion."""

    root = Path(output_dir)
    step = _non_negative_step(global_step, artifact_name=TRAINING_COMPLETE_FILENAME)
    marker_path = root / TRAINING_COMPLETE_FILENAME
    marker_existed = marker_path.exists() or marker_path.is_symlink()
    marker_path.unlink(missing_ok=True)
    if marker_existed:
        fsync_checkpoint_directory(root)

    finalize_policy_checkpoint(
        root,
        expected_global_step=step,
        require_trainer_state=True,
        recursive=False,
        purpose="load",
    )
    payload = {
        "schema": TRAINING_COMPLETE_SCHEMA,
        "version": TRAINING_COMPLETE_VERSION,
        "global_step": step,
    }
    assert_brand_neutral_checkpoint_payload(
        payload,
        artifact_name=TRAINING_COMPLETE_FILENAME,
    )
    write_checkpoint_json(marker_path, payload)
    return payload


def validate_training_complete(output_dir: str | Path) -> dict[str, Any]:
    """Validate a run completion record against the final policy and state."""

    root = Path(output_dir)
    marker_path = root / TRAINING_COMPLETE_FILENAME
    if not marker_path.is_file():
        raise FileNotFoundError(f"Missing training completion record: {marker_path}")
    payload = _load_json_object(
        marker_path,
        artifact_name=TRAINING_COMPLETE_FILENAME,
    )
    unknown = sorted(set(payload) - _TRAINING_COMPLETE_FIELDS)
    missing = sorted(_TRAINING_COMPLETE_FIELDS - set(payload))
    if missing or unknown:
        raise ValueError(
            f"Invalid {TRAINING_COMPLETE_FILENAME} fields: missing={missing}, unknown={unknown}"
        )
    if payload["schema"] != TRAINING_COMPLETE_SCHEMA:
        raise ValueError(
            f"Unsupported training completion schema={payload['schema']!r}; "
            f"expected {TRAINING_COMPLETE_SCHEMA!r}"
        )
    if (
        isinstance(payload["version"], bool)
        or not isinstance(payload["version"], int)
        or payload["version"] != TRAINING_COMPLETE_VERSION
    ):
        raise ValueError(
            f"Unsupported training completion version={payload['version']!r}; "
            f"expected {TRAINING_COMPLETE_VERSION}"
        )
    step = _non_negative_step(
        payload["global_step"],
        artifact_name=TRAINING_COMPLETE_FILENAME,
    )
    assert_brand_neutral_checkpoint_payload(
        payload,
        artifact_name=TRAINING_COMPLETE_FILENAME,
    )
    validate_policy_checkpoint_directory(
        root,
        expected_global_step=step,
        require_trainer_state=True,
        recursive=False,
        purpose="load",
    )
    return payload


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    checkpoint_parser = subparsers.add_parser("checkpoint")
    checkpoint_parser.add_argument("path")
    layout_parser = subparsers.add_parser("layout")
    layout_parser.add_argument("path")
    layout_parser.add_argument("expected_step", type=int)
    sync_candidate_parser = subparsers.add_parser("sync-candidate")
    sync_candidate_parser.add_argument("path")
    sync_candidate_parser.add_argument("expected_step", type=int)
    sync_candidate_parser.add_argument("expected_world_size", type=int, nargs="?")
    consistency_parser = subparsers.add_parser("consistency-marker")
    consistency_parser.add_argument("path")
    consistency_parser.add_argument("expected_step", type=int)
    consistency_parser.add_argument("expected_world_size", type=int)
    node_local_parser = subparsers.add_parser("node-local-save")
    node_local_parser.add_argument("path")
    node_local_parser.add_argument("expected_step", type=int)
    node_local_parser.add_argument("expected_world_size", type=int)
    node_local_parser.add_argument("expected_local_world_size", type=int, nargs="?")
    trainer_state_parser = subparsers.add_parser("trainer-state-fingerprint")
    trainer_state_parser.add_argument("path")
    trainer_state_parser.add_argument("expected_step", type=int)
    trainer_state_parser.add_argument("expected_fingerprint", nargs="?")
    complete_parser = subparsers.add_parser("training-complete")
    complete_parser.add_argument("path")
    args = parser.parse_args(argv)
    try:
        if args.command == "checkpoint":
            validate_resumable_policy_checkpoint(args.path)
        elif args.command == "layout":
            print(classify_checkpoint_layout(args.path, expected_global_step=args.expected_step))
        elif args.command == "sync-candidate":
            validate_coordinated_sync_candidate(
                args.path,
                expected_global_step=args.expected_step,
                expected_world_size=args.expected_world_size,
            )
        elif args.command == "consistency-marker":
            validate_coordinated_checkpoint_marker(
                args.path,
                expected_global_step=args.expected_step,
                expected_world_size=args.expected_world_size,
            )
        elif args.command == "node-local-save":
            validate_coordinated_node_local_save(
                args.path,
                expected_global_step=args.expected_step,
                expected_world_size=args.expected_world_size,
                expected_local_world_size=args.expected_local_world_size,
            )
        elif args.command == "trainer-state-fingerprint":
            fingerprint = trainer_state_resume_fingerprint(
                args.path,
                expected_global_step=args.expected_step,
            )
            if (
                args.expected_fingerprint is not None
                and fingerprint != args.expected_fingerprint
            ):
                raise ValueError(
                    "trainer_state.json resume fingerprint does not match the "
                    "coordinator's checkpoint"
                )
            print(fingerprint)
        else:
            validate_training_complete(args.path)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "TRAINING_COMPLETE_FILENAME",
    "TRAINING_COMPLETE_SCHEMA",
    "TRAINING_COMPLETE_VERSION",
    "finalize_training_output",
    "prepare_training_checkpoint_save",
    "remove_training_completion_record",
    "resolve_policy_resume_checkpoint",
    "trainer_state_resume_fingerprint",
    "validate_coordinated_checkpoint_marker",
    "validate_coordinated_node_local_save",
    "validate_coordinated_sync_candidate",
    "validate_resumable_policy_checkpoint",
    "validate_training_complete",
    "validate_training_checkpoint_precision",
]
