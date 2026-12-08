"""Safetensors shard layout and policy weight validation for checkpoints."""

from __future__ import annotations

import json
import struct
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from enactive.core.checkpoint.hygiene import (
    _MAX_OPAQUE_METADATA_BYTES,
    assert_brand_neutral_checkpoint_payload,
)
from enactive.core.checkpoint.resume_validation import _validate_dcp_layout
from enactive.core.common.json_utils import load_json_object as _load_json_object

_SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "F64": 64,
    "I64": 64,
    "U64": 64,
}


def _load_safetensors_tensor_layout(path: Path) -> tuple[set[str], int]:
    """Statically validate a safetensors file and return tensor names/data bytes."""

    try:
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"Safetensors file has no complete header length: {path}")
            header_length = struct.unpack("<Q", raw_length)[0]
            if (
                header_length <= 0
                or header_length % 8 != 0
                or header_length > _MAX_OPAQUE_METADATA_BYTES
                or header_length > file_size - 8
            ):
                raise ValueError(
                    f"Safetensors file has invalid header length {header_length}: {path}"
                )
            raw_header = stream.read(header_length)
    except OSError as exc:
        raise ValueError(f"Cannot read safetensors header from {path}") from exc

    if not raw_header.startswith(b"{"):
        raise ValueError(f"Safetensors JSON header must begin with '{{': {path}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Safetensors file has an invalid JSON header: {path}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {path}")
    assert_brand_neutral_checkpoint_payload(
        header,
        artifact_name=f"{path.name} header",
    )

    data_bytes = file_size - 8 - header_length
    tensor_names: set[str] = set()
    tensor_ranges: list[tuple[int, int, str]] = []
    for tensor_name, descriptor in header.items():
        if tensor_name == "__metadata__":
            if not isinstance(descriptor, Mapping):
                raise ValueError(
                    f"Safetensors __metadata__ must be a JSON object: {path}"
                )
            if any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in descriptor.items()
            ):
                raise ValueError(
                    f"Safetensors __metadata__ keys and values must be strings: {path}"
                )
            continue
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(f"Safetensors file has an invalid tensor name: {path}")
        if not isinstance(descriptor, Mapping):
            raise ValueError(
                f"Safetensors tensor descriptor must be an object: {path}:{tensor_name}"
            )
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BITS:
            raise ValueError(
                f"Safetensors tensor has an invalid dtype: {path}:{tensor_name}"
            )
        if (
            not isinstance(shape, list)
            or any(
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 0
                for dimension in shape
            )
        ):
            raise ValueError(
                f"Safetensors tensor has an invalid shape: {path}:{tensor_name}"
            )
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
        ):
            raise ValueError(
                f"Safetensors tensor has invalid data_offsets: {path}:{tensor_name}"
            )
        start, end = offsets
        if start < 0 or end < start or end > data_bytes:
            raise ValueError(
                "Safetensors tensor data_offsets are outside the file data section: "
                f"{path}:{tensor_name} offsets={offsets}, data_bytes={data_bytes}"
            )
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        expected_bits = element_count * _SAFETENSORS_DTYPE_BITS[dtype]
        if expected_bits % 8 != 0:
            raise ValueError(
                "Safetensors sub-byte tensor shape is not byte-aligned: "
                f"{path}:{tensor_name} dtype={dtype}, shape={shape}"
            )
        expected_bytes = expected_bits // 8
        if end - start != expected_bytes:
            raise ValueError(
                "Safetensors tensor byte length disagrees with dtype and shape: "
                f"{path}:{tensor_name} dtype={dtype}, shape={shape}, "
                f"range_bytes={end - start}, expected_bytes={expected_bytes}"
            )
        tensor_names.add(tensor_name)
        tensor_ranges.append((start, end, tensor_name))

    if not tensor_names:
        raise ValueError(f"Safetensors policy weight file contains no tensors: {path}")

    cursor = 0
    for start, end, tensor_name in sorted(tensor_ranges):
        if start != cursor:
            issue = "overlap" if start < cursor else "gap"
            raise ValueError(
                f"Safetensors tensor data_offsets contain a {issue}: "
                f"{path}:{tensor_name} starts at {start}, expected {cursor}"
            )
        cursor = end
    if cursor != data_bytes:
        raise ValueError(
            "Safetensors tensor data_offsets do not cover the complete file data section: "
            f"{path} covered={cursor}, data_bytes={data_bytes}"
        )
    return tensor_names, data_bytes


def _local_safetensors_shard_filename(value: Any, *, tensor_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Safetensors weight_map value must be a non-empty local filename: "
            f"tensor={tensor_name!r}, value={value!r}"
        )
    filename = value.strip()
    is_absolute = PurePosixPath(filename).is_absolute() or PureWindowsPath(filename).is_absolute()
    if (
        is_absolute
        or PurePosixPath(filename).name != filename
        or PureWindowsPath(filename).name != filename
        or not filename.endswith(".safetensors")
    ):
        raise ValueError(
            "Safetensors weight_map must reference checkpoint-local safetensors shards: "
            f"tensor={tensor_name!r}, value={filename!r}"
        )
    return filename


def _validate_policy_safetensors_layout(checkpoint_dir: Path) -> bool:
    single_path = checkpoint_dir / "model.safetensors"
    index_path = checkpoint_dir / "model.safetensors.index.json"
    linked_layout_entries = [
        path.name
        for path in (single_path, index_path, *checkpoint_dir.glob("model*.safetensors"))
        if path.is_symlink()
    ]
    if linked_layout_entries:
        raise ValueError(
            "Policy safetensors layout must be self-contained; symbolic links are not allowed: "
            f"{sorted(set(linked_layout_entries))}"
        )
    artifact_shards = {
        path.name
        for path in checkpoint_dir.glob("model*.safetensors")
        if path.is_file()
    }
    has_portable_layout = single_path.is_file() or index_path.is_file() or bool(artifact_shards)
    if not has_portable_layout:
        return False
    if single_path.is_file() == index_path.is_file():
        raise ValueError(
            "Policy checkpoint must contain exactly model.safetensors or "
            "model.safetensors.index.json"
        )
    if single_path.is_file():
        if artifact_shards != {single_path.name}:
            raise ValueError(
                "Policy checkpoint contains stale or ambiguous safetensors shards: "
                f"{sorted(artifact_shards)}"
            )
        _load_safetensors_tensor_layout(single_path)
        return True

    index = _load_json_object(index_path, artifact_name=index_path.name)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(
            f"Safetensors index requires a non-empty weight_map: {index_path}"
        )
    shards: set[str] = set()
    for tensor_name, raw_filename in weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(
                f"Safetensors index contains an invalid tensor name: {index_path}"
            )
        shards.add(
            _local_safetensors_shard_filename(
                raw_filename,
                tensor_name=tensor_name,
            )
        )
    missing = sorted(
        name
        for name in shards
        if not (checkpoint_dir / name).is_file()
        or (checkpoint_dir / name).stat().st_size == 0
    )
    if missing:
        raise ValueError(
            f"Safetensors index references missing or empty shards: {missing}"
        )
    if artifact_shards != shards:
        raise ValueError(
            "Policy safetensors files do not exactly match their index: "
            f"files={sorted(artifact_shards)}, indexed={sorted(shards)}"
        )

    actual_tensor_locations: dict[str, str] = {}
    total_data_bytes = 0
    for shard_name in sorted(shards):
        tensor_names, data_bytes = _load_safetensors_tensor_layout(
            checkpoint_dir / shard_name
        )
        total_data_bytes += data_bytes
        for tensor_name in tensor_names:
            previous = actual_tensor_locations.setdefault(tensor_name, shard_name)
            if previous != shard_name:
                raise ValueError(
                    "Safetensors tensor is duplicated across indexed shards: "
                    f"tensor={tensor_name!r}, shards={[previous, shard_name]}"
                )

    indexed_tensor_names = set(weight_map)
    actual_tensor_names = set(actual_tensor_locations)
    if indexed_tensor_names != actual_tensor_names:
        raise ValueError(
            "Safetensors index tensor names do not exactly match shard headers: "
            f"indexed_only={sorted(indexed_tensor_names - actual_tensor_names)}, "
            f"shard_only={sorted(actual_tensor_names - indexed_tensor_names)}"
        )
    wrong_shards = sorted(
        tensor_name
        for tensor_name, raw_filename in weight_map.items()
        if actual_tensor_locations[tensor_name]
        != _local_safetensors_shard_filename(raw_filename, tensor_name=tensor_name)
    )
    if wrong_shards:
        raise ValueError(
            "Safetensors index maps tensors to shards that do not contain them: "
            f"{wrong_shards}"
        )

    index_metadata = index.get("metadata")
    if isinstance(index_metadata, Mapping) and "total_size" in index_metadata:
        total_size = index_metadata["total_size"]
        if (
            isinstance(total_size, bool)
            or not isinstance(total_size, int)
            or total_size != total_data_bytes
        ):
            raise ValueError(
                "Safetensors index metadata.total_size does not match shard tensor bytes: "
                f"declared={total_size!r}, actual={total_data_bytes}"
            )
    return True


def validate_policy_safetensors_layout(checkpoint_dir: str | Path) -> bool:
    """Validate a checkpoint-local HF safetensors layout, if present."""

    return _validate_policy_safetensors_layout(Path(checkpoint_dir))


def _validate_policy_weight_layout(
    checkpoint_dir: Path,
    *,
    purpose: str,
    allow_partial_dcp_shards: bool = False,
    allow_missing_dcp_metadata: bool = False,
) -> str:
    if purpose not in {"any", "load", "resume"}:
        raise ValueError(
            f"Unsupported policy checkpoint validation purpose={purpose!r}; "
            "expected 'any', 'load', or 'resume'"
        )

    has_safetensors = _validate_policy_safetensors_layout(checkpoint_dir)
    dcp_dir = checkpoint_dir / "pytorch_model_fsdp_0"
    has_dcp = dcp_dir.is_dir()
    # A dual-format checkpoint can be loadable from complete safetensors while
    # its node-local DCP shards are still awaiting cross-node synchronization.
    # DCP remains authoritative, and therefore strict, for exact resume.
    if has_dcp and not (purpose == "load" and has_safetensors):
        _validate_dcp_layout(
            dcp_dir,
            artifact_name="FSDP policy weights",
            allow_missing_shards=allow_partial_dcp_shards,
            allow_missing_metadata=allow_missing_dcp_metadata,
        )

    if purpose == "load" and not has_safetensors:
        raise ValueError(
            "Loadable policy checkpoint requires model.safetensors or a complete indexed "
            "safetensors shard set"
        )
    if not has_safetensors and not has_dcp:
        raise ValueError(
            "Policy checkpoint has no model weights; expected safetensors or "
            "pytorch_model_fsdp_0/.metadata plus *.distcp shards"
        )
    # Periodic FSDP checkpoints may intentionally carry two representations:
    # portable safetensors for inference and DCP shards for exact resume.  The
    # caller's purpose selects the authoritative layout instead of treating the
    # additional representation as ambiguous.
    if purpose == "load":
        return "safetensors"
    return "dcp" if has_dcp else "safetensors"


