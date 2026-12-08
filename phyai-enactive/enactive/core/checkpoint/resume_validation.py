"""Distributed resume-state validation (DCP, PyTorch archives, DeepSpeed) for checkpoints."""

from __future__ import annotations

import os
import pickletools
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from enactive.core.checkpoint.hygiene import _MAX_OPAQUE_METADATA_BYTES
from enactive.core.common.json_utils import atomic_write_path

_HF_OPTIMIZER_FILENAMES = ("optimizer.pt", "optimizer.bin")
_HF_SCHEDULER_FILENAME = "scheduler.pt"
_HF_SCALER_FILENAME = "scaler.pt"
_HF_RNG_STATE_FILENAME = "rng_state.pth"
_HF_RANKED_RNG_STATE_PATTERN = re.compile(r"^rng_state_(\d+)\.pth$")
_DEEPSPEED_TAG_PATTERN = re.compile(r"^global_step(\d+)$")
_DEEPSPEED_ZERO2_MODEL_PATTERN = re.compile(r"^mp_rank_(\d+)_model_states\.pt$")
_DEEPSPEED_ZERO3_MODEL_PATTERN = re.compile(
    r"^zero_pp_rank_(\d+)_mp_rank_(\d+)_model_states\.pt$"
)
_DEEPSPEED_OPTIMIZER_PATTERN = re.compile(
    r"^(?:(bf16)_)?zero_pp_rank_(\d+)_mp_rank_(\d+)_optim_states\.pt$"
)


def _local_dcp_shard_filename(value: str, *, metadata_path: Path) -> str:
    filename = value.strip()
    is_absolute = PurePosixPath(filename).is_absolute() or PureWindowsPath(filename).is_absolute()
    if (
        not filename
        or is_absolute
        or PurePosixPath(filename).name != filename
        or PureWindowsPath(filename).name != filename
        or not filename.endswith(".distcp")
    ):
        raise ValueError(
            f"DCP metadata references a non-local shard path {value!r}: {metadata_path}"
        )
    return filename


def _dcp_metadata_shard_names(metadata_path: Path) -> set[str]:
    """Extract DCP relative shard paths by statically parsing pickle opcodes."""

    try:
        payload = metadata_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read DCP metadata: {metadata_path}") from exc
    if not payload or len(payload) > _MAX_OPAQUE_METADATA_BYTES:
        raise ValueError(
            f"DCP metadata is empty or exceeds the safe parsing limit: {metadata_path}"
        )
    try:
        operations = list(pickletools.genops(payload))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(
            f"DCP metadata is not a safely parseable pickle stream: {metadata_path}"
        ) from exc
    if (
        not operations
        or operations[-1][0].name != "STOP"
        or operations[-1][2] != len(payload) - 1
    ):
        raise ValueError(
            f"DCP metadata has an incomplete or trailing pickle stream: {metadata_path}"
        )

    shard_names: set[str] = set()
    for _opcode, argument, _position in operations:
        if isinstance(argument, bytes):
            try:
                text = argument.decode("utf-8")
            except UnicodeError:
                continue
        elif isinstance(argument, str):
            text = argument
        else:
            continue
        if text.strip().endswith(".distcp"):
            shard_names.add(
                _local_dcp_shard_filename(text, metadata_path=metadata_path)
            )
    if not shard_names:
        raise ValueError(
            f"DCP metadata declares no checkpoint-local *.distcp shards: {metadata_path}"
        )
    return shard_names


def _validate_dcp_layout(
    dcp_dir: Path,
    *,
    artifact_name: str,
    allow_missing_shards: bool = False,
    allow_missing_metadata: bool = False,
) -> None:
    metadata_path = dcp_dir / ".metadata"
    try:
        entries = list(dcp_dir.iterdir())
    except OSError as exc:
        raise ValueError(f"Cannot inspect {artifact_name} DCP directory: {dcp_dir}") from exc
    invalid_entries = sorted(
        entry.name
        for entry in entries
        if entry.is_symlink()
        or not entry.is_file()
        or (entry.name != ".metadata" and not entry.name.endswith(".distcp"))
    )
    if invalid_entries:
        raise ValueError(
            f"{artifact_name} DCP directory contains unsupported or linked entries: "
            f"{invalid_entries}"
        )
    actual_shards = {
        entry.name for entry in entries if entry.name.endswith(".distcp")
    }
    if not actual_shards:
        raise ValueError(f"{artifact_name} contains no local DCP shards: {dcp_dir}")
    empty_shards = sorted(
        name for name in actual_shards if (dcp_dir / name).stat().st_size == 0
    )
    if empty_shards:
        raise ValueError(f"{artifact_name} contains empty DCP shards: {empty_shards}")

    if not metadata_path.is_file():
        if allow_missing_metadata:
            return
        raise ValueError(
            f"{artifact_name} has no DCP .metadata completion record: {metadata_path}"
        )
    declared_shards = _dcp_metadata_shard_names(metadata_path)
    unexpected_shards = actual_shards - declared_shards
    missing_shards = declared_shards - actual_shards
    if unexpected_shards or (missing_shards and not allow_missing_shards):
        raise ValueError(
            f"{artifact_name} DCP shards do not exactly match .metadata: "
            f"files={sorted(actual_shards)}, declared={sorted(declared_shards)}, "
            f"missing={sorted(missing_shards)}, unexpected={sorted(unexpected_shards)}"
        )


def _pytorch_zip_pickle_operations(path: Path) -> list[tuple[Any, Any, int]]:
    """Read and statically decode only the pickle opcodes of a torch ZIP."""

    if not zipfile.is_zipfile(path):
        raise ValueError(f"Checkpoint state is not a supported PyTorch ZIP: {path}")
    try:
        with zipfile.ZipFile(path, mode="r") as archive:
            candidates = [
                entry
                for entry in archive.infolist()
                if PurePosixPath(entry.filename).name == "data.pkl" and not entry.is_dir()
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Checkpoint state must contain exactly one data.pkl: {path}"
                )
            entry = candidates[0]
            if entry.file_size > _MAX_OPAQUE_METADATA_BYTES:
                raise ValueError(f"Checkpoint data.pkl exceeds safe parsing limit: {path}")
            payload = archive.read(entry)
    except (OSError, RuntimeError, NotImplementedError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Cannot inspect DeepSpeed PyTorch ZIP: {path}") from exc
    try:
        operations = list(pickletools.genops(payload))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Checkpoint data.pkl is not safely parseable: {path}") from exc
    if (
        not operations
        or operations[-1][0].name != "STOP"
        or operations[-1][2] != len(payload) - 1
    ):
        raise ValueError(f"Checkpoint data.pkl has an incomplete pickle stream: {path}")
    return operations


def _validate_pytorch_state_archive(
    path: Path,
    *,
    artifact_name: str,
) -> list[tuple[Any, Any, int]]:
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size == 0
    ):
        raise ValueError(
            f"{artifact_name} must be a non-empty regular checkpoint-local file: {path}"
        )
    return _pytorch_zip_pickle_operations(path)


def _pickle_optional_integer_after_key(
    operations: list[tuple[Any, Any, int]],
    key: str,
    *,
    artifact: Path,
) -> int | None:
    memo_opcodes = {"BINPUT", "LONG_BINPUT", "MEMOIZE", "PUT"}
    for index, (_opcode, argument, _position) in enumerate(operations):
        if argument != key:
            continue
        for opcode, value, _ in operations[index + 1 : index + 8]:
            if opcode.name in memo_opcodes:
                continue
            if (
                opcode.name in {"BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4"}
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                return value
            raise ValueError(
                f"Checkpoint state key {key!r} is not followed by a static integer: "
                f"{artifact}"
            )
    return None


def _pickle_integer_after_key(
    operations: list[tuple[Any, Any, int]],
    key: str,
    *,
    artifact: Path,
) -> int:
    value = _pickle_optional_integer_after_key(
        operations,
        key,
        artifact=artifact,
    )
    if value is not None:
        return value
    raise ValueError(
        f"Checkpoint state does not expose integer {key!r} for static validation: {artifact}"
    )


def _pickle_has_non_none_value_after_key(
    operations: list[tuple[Any, Any, int]],
    key: str,
) -> bool:
    memo_opcodes = {"BINPUT", "LONG_BINPUT", "MEMOIZE", "PUT"}
    for index, (_opcode, argument, _position) in enumerate(operations):
        if argument != key:
            continue
        for opcode, _value, _ in operations[index + 1 : index + 8]:
            if opcode.name in memo_opcodes:
                continue
            return opcode.name != "NONE"
    return False


def _validate_scheduler_state_archive(
    path: Path,
    *,
    global_step: int,
) -> None:
    operations = _validate_pytorch_state_archive(
        path,
        artifact_name="Trainer scheduler state",
    )
    last_epoch = _pickle_integer_after_key(
        operations,
        "last_epoch",
        artifact=path,
    )
    if last_epoch != global_step:
        raise ValueError(
            "Trainer scheduler last_epoch/global_step mismatch: "
            f"last_epoch={last_epoch}, global_step={global_step}"
        )


def _deepspeed_tag_dirs(checkpoint_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in checkpoint_dir.iterdir()
        if path.is_dir() and path.name.startswith("global_step")
    )


def ensure_deepspeed_latest_record(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
) -> bool:
    """Ensure a node-local DeepSpeed checkpoint has its local ``latest`` tag."""

    root = Path(checkpoint_dir)
    if not root.is_dir():
        return False
    expected_tag = f"global_step{int(expected_global_step)}"
    tag_dirs = _deepspeed_tag_dirs(root)
    if not tag_dirs:
        return False
    if [path.name for path in tag_dirs] != [expected_tag]:
        raise ValueError(
            "DeepSpeed checkpoint has unexpected global_step tag directories: "
            f"files={[path.name for path in tag_dirs]}, expected={[expected_tag]}"
        )
    latest_path = root / "latest"
    if latest_path.exists() or latest_path.is_symlink():
        if not latest_path.is_file() or latest_path.is_symlink():
            raise ValueError(
                f"DeepSpeed latest must be a checkpoint-local regular file: {latest_path}"
            )
        try:
            latest_tag = latest_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ValueError(
                f"Cannot read DeepSpeed latest record: {latest_path}"
            ) from exc
        if latest_tag != expected_tag:
            raise ValueError(
                f"DeepSpeed latest/tag mismatch: latest={latest_tag!r}, tag={expected_tag!r}"
            )
        return True

    with atomic_write_path(latest_path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{expected_tag}\n")
            stream.flush()
            os.fsync(stream.fileno())
    return True


def active_training_world_size() -> int | None:
    """Read a running process group's size without initializing the training stack."""
    distributed = sys.modules.get("torch.distributed")
    if distributed is not None and distributed.is_available() and distributed.is_initialized():
        return distributed.get_world_size()
    value = os.environ.get("WORLD_SIZE")
    if value is None:
        return None
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"Invalid training WORLD_SIZE: {value!r}")
    return int(value)


def validate_deepspeed_resume_state(
    checkpoint_dir: Path,
    *,
    global_step: int,
    allow_partial_deepspeed_shards: bool = False,
    require_latest: bool = True,
    expected_world_size: int | None = None,
    expected_local_world_size: int | None = None,
    deepspeed_local_ranks: tuple[int, ...] | None = None,
) -> bool:
    return _deepspeed_resume_topology(
        checkpoint_dir, global_step=global_step, allow_partial_deepspeed_shards=allow_partial_deepspeed_shards,
        require_latest=require_latest, expected_world_size=expected_world_size,
        expected_local_world_size=expected_local_world_size, deepspeed_local_ranks=deepspeed_local_ranks,
    ) is not None


def _deepspeed_resume_topology(
    checkpoint_dir: Path, *, global_step: int, allow_partial_deepspeed_shards: bool, require_latest: bool,
    expected_world_size: int | None, expected_local_world_size: int | None, deepspeed_local_ranks: tuple[int, ...] | None,
) -> tuple[int, tuple[int, ...] | None] | None:
    tag_dirs = _deepspeed_tag_dirs(checkpoint_dir)
    if not tag_dirs:
        return None
    if len(tag_dirs) != 1:
        raise ValueError(
            "Resumable DeepSpeed checkpoint requires exactly one global_stepN tag directory: "
            f"{[path.name for path in tag_dirs]}"
        )
    tag_dir = tag_dirs[0]
    tag_match = _DEEPSPEED_TAG_PATTERN.fullmatch(tag_dir.name)
    if tag_match is None or int(tag_match.group(1)) != global_step:
        raise ValueError(
            "DeepSpeed tag/global_step mismatch: "
            f"tag={tag_dir.name!r}, expected=global_step{global_step}"
        )
    latest_path = checkpoint_dir / "latest"
    latest_tag: str | None = None
    if latest_path.exists() or latest_path.is_symlink():
        if not latest_path.is_file() or latest_path.is_symlink():
            raise ValueError(
                f"DeepSpeed latest must be a checkpoint-local regular file: {latest_path}"
            )
        try:
            latest_tag = latest_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ValueError(
                f"Resumable DeepSpeed checkpoint requires readable latest: {latest_path}"
            ) from exc
        if latest_tag != tag_dir.name:
            raise ValueError(
                f"DeepSpeed latest/tag mismatch: latest={latest_tag!r}, tag={tag_dir.name!r}"
            )
    elif require_latest:
        raise ValueError(
            f"Resumable DeepSpeed checkpoint requires readable latest: {latest_path}"
        )

    zero2_models: dict[int, Path] = {}
    zero3_models: dict[tuple[int, int], Path] = {}
    optimizers: dict[tuple[int, int], tuple[str, Path]] = {}
    recognized_names: set[str] = set()
    for path in tag_dir.iterdir():
        if not path.is_file():
            continue
        if match := _DEEPSPEED_ZERO2_MODEL_PATTERN.fullmatch(path.name):
            zero2_models[int(match.group(1))] = path
            recognized_names.add(path.name)
        elif match := _DEEPSPEED_ZERO3_MODEL_PATTERN.fullmatch(path.name):
            zero3_models[(int(match.group(1)), int(match.group(2)))] = path
            recognized_names.add(path.name)
        elif match := _DEEPSPEED_OPTIMIZER_PATTERN.fullmatch(path.name):
            key = (int(match.group(2)), int(match.group(3)))
            optimizers[key] = (match.group(1) or "fp32", path)
            recognized_names.add(path.name)
    state_names = {
        path.name
        for path in tag_dir.iterdir()
        if path.is_file() and path.name.endswith("_states.pt")
    }
    if state_names != recognized_names:
        raise ValueError(
            "DeepSpeed tag contains unsupported or ambiguous state shards: "
            f"{sorted(state_names - recognized_names)}"
        )
    if bool(zero2_models) == bool(zero3_models):
        raise ValueError(
            "DeepSpeed tag must contain exactly one ZeRO-2 or ZeRO-3 model-state layout"
        )
    empty = sorted(
        path.name
        for path in [*zero2_models.values(), *zero3_models.values(), *(item[1] for item in optimizers.values())]
        if path.stat().st_size == 0
    )
    if empty:
        raise ValueError(f"DeepSpeed tag contains empty state shards: {empty}")
    for _prefix, optimizer_path in optimizers.values():
        _validate_pytorch_state_archive(
            optimizer_path,
            artifact_name="DeepSpeed optimizer state",
        )
    prefixes = {prefix for prefix, _ in optimizers.values()}
    if optimizers and len(prefixes) != 1:
        raise ValueError(f"DeepSpeed optimizer shards mix precision prefixes: {sorted(prefixes)}")

    model_paths = list(zero2_models.values() or zero3_models.values())
    metadata_values: set[tuple[int, int, int, int]] = set()
    embedded_scheduler_states: set[bool] = set()
    for model_path in model_paths:
        operations = _pytorch_zip_pickle_operations(model_path)
        if not optimizers:
            # Stage 0 embeds the complete optimizer in the model-state file.
            # Missing ZeRO shards must not be mistaken for that layout.
            if (
                not zero2_models
                or not _pickle_has_non_none_value_after_key(operations, "optimizer")
                or _pickle_integer_after_key(operations, "stage", artifact=model_path) != 0
            ):
                raise ValueError("DeepSpeed tag contains no ZeRO optimizer-state shards or embedded stage-0 optimizer")
        step = _pickle_integer_after_key(
            operations,
            "global_steps",
            artifact=model_path,
        )
        skipped_steps = _pickle_optional_integer_after_key(
            operations, "skipped_steps", artifact=model_path,
        )
        skipped_steps = 0 if skipped_steps is None else skipped_steps
        if not 0 <= skipped_steps <= global_step:
            raise ValueError(f"DeepSpeed skipped_steps is invalid: {model_path.name}: {skipped_steps}")
        optimizer_steps = global_step - skipped_steps
        dp_world_size = _pickle_integer_after_key(
            operations,
            "dp_world_size",
            artifact=model_path,
        )
        mp_world_size = _pickle_integer_after_key(
            operations,
            "mp_world_size",
            artifact=model_path,
        )
        if step != global_step or dp_world_size <= 0 or mp_world_size <= 0:
            raise ValueError(
                "DeepSpeed model-state step/topology metadata is invalid: "
                f"{model_path.name} global_steps={step}, dp_world_size={dp_world_size}, "
                f"mp_world_size={mp_world_size}"
            )
        has_embedded_scheduler = _pickle_has_non_none_value_after_key(
            operations,
            "lr_scheduler",
        )
        embedded_scheduler_states.add(has_embedded_scheduler)
        if has_embedded_scheduler:
            embedded_last_epoch = _pickle_integer_after_key(
                operations,
                "last_epoch",
                artifact=model_path,
            )
            if embedded_last_epoch != optimizer_steps:
                raise ValueError(
                    "DeepSpeed embedded scheduler last_epoch/global_step mismatch: "
                    f"{model_path.name} last_epoch={embedded_last_epoch}, "
                    f"optimizer_steps={optimizer_steps} (global_step={global_step}, skipped_steps={skipped_steps})"
                )
        metadata_values.add((step, dp_world_size, mp_world_size, skipped_steps))
    if len(metadata_values) != 1:
        raise ValueError(
            f"DeepSpeed model-state shards disagree on step/topology: {sorted(metadata_values)}"
        )
    if len(embedded_scheduler_states) != 1:
        raise ValueError(
            "DeepSpeed model-state shards disagree on embedded lr_scheduler presence"
        )
    _, dp_world_size, mp_world_size, skipped_steps = next(iter(metadata_values))
    optimizer_steps = global_step - skipped_steps
    scheduler_path = checkpoint_dir / _HF_SCHEDULER_FILENAME
    if embedded_scheduler_states == {False} or scheduler_path.exists():
        if not scheduler_path.is_file() or scheduler_path.stat().st_size == 0:
            raise ValueError(
                "DeepSpeed model state has lr_scheduler=None and requires a non-empty "
                f"root {_HF_SCHEDULER_FILENAME}: {scheduler_path}"
            )
        _validate_scheduler_state_archive(
            scheduler_path,
            global_step=optimizer_steps,
        )
        scheduler_operations = _pytorch_zip_pickle_operations(scheduler_path)
        step_count = _pickle_optional_integer_after_key(
            scheduler_operations,
            "_step_count",
            artifact=scheduler_path,
        )
        if step_count is not None and step_count != optimizer_steps + 1:
            raise ValueError(
                "DeepSpeed root scheduler _step_count/global_step mismatch: "
                f"_step_count={step_count}, expected={optimizer_steps + 1}"
            )
    declared_world_size = dp_world_size * mp_world_size
    if expected_world_size is not None:
        if (
            isinstance(expected_world_size, bool)
            or not isinstance(expected_world_size, int)
            or expected_world_size <= 0
        ):
            raise ValueError(
                f"DeepSpeed expected_world_size must be a positive integer, got {expected_world_size!r}"
            )
        if declared_world_size != expected_world_size:
            raise ValueError(
                "DeepSpeed topology world size mismatch: "
                f"checkpoint={declared_world_size}, expected={expected_world_size}"
            )
    if not optimizers:
        if set(zero2_models) != set(range(mp_world_size)):
            raise ValueError("DeepSpeed stage-0 model states do not match mp_world_size")
        return declared_world_size, None
    dp_ranks = tuple(range(dp_world_size))
    if deepspeed_local_ranks is not None:
        if not zero2_models or mp_world_size != 1:
            raise ValueError(
                "Node-local DeepSpeed save requires ZeRO-2 with mp_world_size=1"
            )
        local_ranks = tuple(int(rank) for rank in deepspeed_local_ranks)
        if (
            not local_ranks
            or local_ranks != tuple(range(local_ranks[0], local_ranks[-1] + 1))
            or local_ranks[0] < 0
            or local_ranks[-1] >= dp_world_size
        ):
            raise ValueError(
                "Node-local DeepSpeed save requires an exact contiguous local rank set"
            )
        if expected_local_world_size is not None and len(local_ranks) != expected_local_world_size:
            raise ValueError(
                "DeepSpeed local rank set does not match expected local world size: "
                f"ranks={local_ranks}, expected={expected_local_world_size}"
            )
        dp_ranks = local_ranks
    expected_mp_ranks = set(range(mp_world_size))
    optimizer_keys = set(optimizers)
    expected_optimizer_keys = {
        (dp_rank, mp_rank)
        for dp_rank in dp_ranks
        for mp_rank in range(mp_world_size)
    }
    invalid_optimizer_keys = optimizer_keys - expected_optimizer_keys
    if invalid_optimizer_keys:
        raise ValueError(
            "DeepSpeed optimizer shard ranks fall outside declared topology: "
            f"files={sorted(optimizer_keys)}, invalid={sorted(invalid_optimizer_keys)}, "
            f"expected={sorted(expected_optimizer_keys)}"
        )
    if allow_partial_deepspeed_shards:
        if not zero2_models:
            raise ValueError(
                "Node-local DeepSpeed checkpoint validation currently supports ZeRO-2 "
                "model-state layout only"
            )
        if expected_local_world_size is not None:
            if (
                isinstance(expected_local_world_size, bool)
                or not isinstance(expected_local_world_size, int)
                or expected_local_world_size <= 0
                or expected_local_world_size > declared_world_size
            ):
                raise ValueError(
                    "DeepSpeed expected_local_world_size must be a positive integer "
                    f"not larger than {declared_world_size}, got {expected_local_world_size!r}"
                )
            if len(optimizer_keys) != expected_local_world_size:
                raise ValueError(
                    "DeepSpeed node-local optimizer shard count does not match local "
                    "world size: "
                    f"files={len(optimizer_keys)}, expected={expected_local_world_size}, "
                    f"ranks={sorted(optimizer_keys)}"
                )
        mp_ranks_by_dp: dict[int, set[int]] = {}
        for dp_rank, mp_rank in optimizer_keys:
            mp_ranks_by_dp.setdefault(dp_rank, set()).add(mp_rank)
        incomplete_dp_ranks = {
            dp_rank: sorted(expected_mp_ranks - mp_ranks)
            for dp_rank, mp_ranks in mp_ranks_by_dp.items()
            if mp_ranks != expected_mp_ranks
        }
        if incomplete_dp_ranks:
            raise ValueError(
                "DeepSpeed node-local optimizer shards do not contain every MP rank "
                f"for each local DP rank: {incomplete_dp_ranks}"
            )
        local_dp_ranks = sorted(mp_ranks_by_dp)
        if local_dp_ranks != list(range(local_dp_ranks[0], local_dp_ranks[-1] + 1)):
            raise ValueError(
                "DeepSpeed node-local optimizer shards have a non-contiguous DP "
                f"rank set: {local_dp_ranks}"
            )
    elif optimizer_keys != expected_optimizer_keys:
        raise ValueError(
            "DeepSpeed optimizer shard ranks do not match declared topology: "
            f"files={sorted(optimizer_keys)}, expected={sorted(expected_optimizer_keys)}"
        )

    if zero2_models:
        if set(zero2_models) != expected_mp_ranks:
            raise ValueError(
                "DeepSpeed ZeRO-2 model shard ranks do not match mp_world_size: "
                f"files={sorted(zero2_models)}, expected={sorted(expected_mp_ranks)}"
            )
    elif set(zero3_models) != expected_optimizer_keys:
        raise ValueError(
            "DeepSpeed ZeRO-3 model shard ranks do not match optimizer topology: "
            f"files={sorted(zero3_models)}, expected={sorted(expected_optimizer_keys)}"
        )
    local_ranks = None
    if allow_partial_deepspeed_shards:
        local_ranks = tuple(sorted(dp_rank * mp_world_size + mp_rank for dp_rank, mp_rank in optimizer_keys))
    return declared_world_size, local_ranks


def _validate_rng_state(
    checkpoint_dir: Path, *, world_size: int | None, local_ranks: tuple[int, ...] | None,
    partial_dcp: bool, local_world_size: int | None, leader: bool,
) -> None:
    if world_size is not None and (type(world_size) is not int or world_size < 1):
        raise ValueError(f"Invalid training world size: {world_size!r}")
    unranked = checkpoint_dir / _HF_RNG_STATE_FILENAME
    ranked = {}
    for path in checkpoint_dir.glob("rng_state_*.pth"):
        match = _HF_RANKED_RNG_STATE_PATTERN.fullmatch(path.name)
        if match is None or path.name != f"rng_state_{int(match[1])}.pth" or not path.is_file():
            raise ValueError(f"Invalid Trainer RNG state filename: {path}")
        ranked[int(match[1])] = path
    if unranked.is_file() and ranked:
        raise ValueError("Resumable policy checkpoint has ambiguous ranked and unranked RNG state")
    if unranked.is_file():
        if world_size not in (None, 1):
            raise ValueError(f"Training world size {world_size} requires ranked RNG state; found {unranked.name}")
        paths = [unranked]
    elif ranked:
        ranks = sorted(ranked)
        if world_size is None:
            raise ValueError("Ranked RNG state requires a saved or explicitly supplied training world size")
        if world_size == 1:
            raise ValueError("Single-process training requires rng_state.pth")
        contiguous = ranks[-1] - ranks[0] + 1 == len(ranks)
        complete = contiguous and ranks[0] == 0 and len(ranks) == world_size
        if local_ranks is not None:
            valid = tuple(ranks) == local_ranks
        elif partial_dcp and not complete:
            valid = contiguous and ranks[-1] < world_size and (not leader or ranks[0] == 0)
            if local_world_size is not None:
                valid = valid and len(ranks) == local_world_size and ranks[0] % len(ranks) == 0
        else:
            valid = complete
        if not valid:
            raise ValueError(f"Trainer RNG rank set {ranks} does not match the expected topology "
                             f"(world_size={world_size}, local_ranks={local_ranks}, local_world_size={local_world_size})")
        paths = ranked.values()
    else:
        raise ValueError("Resumable policy checkpoint requires rng_state.pth or ranked rng_state_<rank>.pth files")
    for path in paths:
        if path.stat().st_size == 0:
            raise ValueError(f"Resumable policy checkpoint contains empty RNG state: {path}")
        _validate_pytorch_state_archive(path, artifact_name="Trainer RNG state")


def _validate_resume_state(
    checkpoint_dir: Path,
    *,
    model_layout: str,
    global_step: int,
    runtime: Mapping[str, Any],
    allow_partial_dcp_shards: bool = False,
    allow_missing_dcp_metadata: bool = False,
    allow_partial_deepspeed_shards: bool = False,
    require_deepspeed_latest: bool = True,
    allow_partial_ranked_rng: bool = False,
    expected_world_size: int | None = None,
    expected_local_world_size: int | None = None,
    deepspeed_local_ranks: tuple[int, ...] | None = None,
) -> None:
    """Require the state HF Trainer needs for an actual continuation."""

    from enactive.core.checkpoint.schema import (
        TRAINING_MODEL_STATE_FILENAME,
        training_model_state_required,
        training_precision_contract,
    )

    training_precision_contract(runtime)
    requires_training_state = training_model_state_required(runtime)
    optimizer_files = [
        checkpoint_dir / filename
        for filename in _HF_OPTIMIZER_FILENAMES
        if (checkpoint_dir / filename).is_file()
    ]
    optimizer_dcp_dirs = sorted(
        path
        for path in checkpoint_dir.glob("optimizer_*")
        if path.is_dir()
    )
    deepspeed_topology = _deepspeed_resume_topology(
        checkpoint_dir,
        global_step=global_step,
        allow_partial_deepspeed_shards=allow_partial_deepspeed_shards,
        require_latest=require_deepspeed_latest,
        expected_world_size=expected_world_size,
        expected_local_world_size=expected_local_world_size,
        deepspeed_local_ranks=deepspeed_local_ranks,
    )
    has_deepspeed = deepspeed_topology is not None
    from enactive.core.checkpoint.training_model_state import (
        validate_training_model_state,
    )
    training_model_path = checkpoint_dir / TRAINING_MODEL_STATE_FILENAME
    if has_deepspeed or model_layout == "dcp":
        if requires_training_state or training_model_path.exists():
            raise ValueError("Ordinary training model state cannot be mixed with DeepSpeed/FSDP state")
    elif requires_training_state:
        validate_training_model_state(checkpoint_dir, runtime=runtime, global_step=global_step)
    elif training_model_path.exists():
        raise ValueError("Unexpected training model state for the declared precision contract")
    if has_deepspeed:
        if model_layout != "safetensors":
            raise ValueError(
                "DeepSpeed resume state cannot be mixed with FSDP/DCP model weights"
            )
        if optimizer_files or optimizer_dcp_dirs:
            raise ValueError(
                "DeepSpeed resume state cannot be mixed with HF/FSDP optimizer artifacts"
            )
        # DeepSpeed's validator already checked root/embedded schedulers against
        # successful optimizer steps, excluding recorded overflow skips.
    elif model_layout == "dcp":
        expected_optimizer = checkpoint_dir / "optimizer_0"
        if optimizer_files or optimizer_dcp_dirs != [expected_optimizer]:
            raise ValueError(
                "Resumable FSDP/DCP checkpoint requires exactly optimizer_0 DCP state "
                "and no root optimizer archive"
            )
        _validate_dcp_layout(
            expected_optimizer,
            artifact_name="FSDP optimizer state",
            allow_missing_shards=allow_partial_dcp_shards,
            allow_missing_metadata=allow_missing_dcp_metadata,
        )
    else:
        if optimizer_dcp_dirs or len(optimizer_files) != 1:
            raise ValueError(
                "Resumable safetensors checkpoint requires exactly one HF Trainer "
                f"optimizer archive from {list(_HF_OPTIMIZER_FILENAMES)}"
            )
        if optimizer_files[0].stat().st_size == 0:
            raise ValueError(f"Optimizer state is empty: {optimizer_files[0]}")
        _validate_pytorch_state_archive(
            optimizer_files[0],
            artifact_name="Trainer optimizer state",
        )

    if not has_deepspeed:
        scheduler_path = checkpoint_dir / _HF_SCHEDULER_FILENAME
        if not scheduler_path.is_file() or scheduler_path.stat().st_size == 0:
            raise ValueError(
                f"Resumable policy checkpoint requires non-empty {_HF_SCHEDULER_FILENAME}"
            )
        _validate_scheduler_state_archive(
            scheduler_path,
            global_step=global_step,
        )

    world_size, local_ranks = deepspeed_topology or (expected_world_size, None)
    _validate_rng_state(
        checkpoint_dir, world_size=world_size, local_ranks=local_ranks,
        partial_dcp=allow_partial_ranked_rng, local_world_size=expected_local_world_size,
        leader=not allow_missing_dcp_metadata,
    )

    scaler_path = checkpoint_dir / _HF_SCALER_FILENAME
    if scaler_path.exists() and (
        not scaler_path.is_file() or scaler_path.stat().st_size == 0
    ):
        raise ValueError(f"Trainer scaler state is not a non-empty file: {scaler_path}")
    if scaler_path.exists():
        _validate_pytorch_state_archive(
            scaler_path,
            artifact_name="Trainer scaler state",
        )




_validate_deepspeed_resume_state = validate_deepspeed_resume_state
