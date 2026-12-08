"""Checkpoint brand-neutrality scanning, nonportable artifact cleanup, and atomic publication."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import struct
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Mapping

CHECKPOINT_MANIFEST_FILENAME = "checkpoint_manifest.json"
TRAINING_ARGUMENTS_FILENAME = "training_args.bin"


# The retired project name must not leak into newly written checkpoint
# metadata. The current project name, Enactive, is allowed.
_FORBIDDEN_BRAND_FRAGMENTS = ("".join(("x", "nav")),)
_RETIRED_INTERNAL_NAME_PATTERN = re.compile(
    r"(?:^|[.:/])(?:"
    r"(?:bridge_use_dual_stream|enable_dual_branch_training|allow_dual_branch_training|uses_dual_bridge_training)(?=$|[.:/])"
    r"|(?:enactive[_-])?(?:dual(?![_-]arms?(?:$|[_-]))|dreamzero|cosmos3)(?:$|[_-]))",
    re.IGNORECASE,
)
_RETIRED_INTERNAL_CLASS_PATTERN = re.compile(
    r"(?:^|[.:/])(?:Enactive)?(?:Dual(?!Arms?(?:[A-Z]|$))|DreamZero|Cosmos3)(?=[A-Z]|$)"
)
_INTERNAL_IDENTITY_FIELDS = frozenset({
    "adapter", "architectures", "component_type", "model_type", "model_family",
    "schema", "model_class", "processor_class", "_target_",
})
_PYTORCH_ARCHIVE_SUFFIXES = {".pt", ".pth", ".bin"}
_PYTORCH_METADATA_ENTRY_NAMES = {
    ".format_version",
    ".storage_alignment",
    "byteorder",
    "data.pkl",
    "serialization_id",
    "version",
}
_PYTORCH_STORAGE_ENTRY_PATTERN = re.compile(r"(?:^|/)(?:constants|data)/[0-9]+$")
_SMALL_METADATA_SUFFIXES = {
    ".cfg", ".ini", ".md", ".model", ".py", ".tiktoken", ".toml", ".yaml", ".yml",
}
_SMALL_METADATA_FILENAMES = {".metadata"}
_MAX_OPAQUE_METADATA_BYTES = 64 * 1024 * 1024


def forbidden_checkpoint_brand_fragments(payload: Any) -> tuple[str, ...]:
    serialized = json.dumps(payload, default=str, ensure_ascii=True).lower()
    return tuple(token for token in _FORBIDDEN_BRAND_FRAGMENTS if token in serialized)


def assert_brand_neutral_checkpoint_payload(
    payload: Any,
    *,
    artifact_name: str,
) -> None:
    matches = forbidden_checkpoint_brand_fragments(payload)
    if matches:
        raise ValueError(
            f"Refusing to write branded checkpoint artifact {artifact_name!r}; "
            f"forbidden fragments={list(matches)}"
        )
    # Inspect identifiers rather than arbitrary strings: an external source URL
    # or attribution may retain its actual project name. Tensor namespaces and
    # nested component/config fields are part of our own artifact contract.
    filename = PurePosixPath(artifact_name).name
    if (
        filename in {"vocab.json", "added_tokens.json"}
        and isinstance(payload, Mapping)
        and all(type(token_id) is int and token_id >= 0 for token_id in payload.values())
    ):
        return
    is_tokenizer_artifact = filename == "tokenizer.json"
    pending = [("", payload, False)]
    while pending:
        path, value, identity = pending.pop()
        if is_tokenizer_artifact and path == "model.vocab":
            # Vocabulary keys are literal tokens, not model configuration fields.
            continue
        if isinstance(value, Mapping):
            for key, child in value.items():
                name = str(key)
                child_path = f"{path}.{name}" if path else name
                if _RETIRED_INTERNAL_NAME_PATTERN.search(name) or _RETIRED_INTERNAL_CLASS_PATTERN.search(name):
                    raise ValueError(
                        f"Retired internal model field {child_path!r} in {artifact_name!r}; "
                        "use the current structural configuration fields."
                    )
                pending.append((child_path, child, name.lower() in _INTERNAL_IDENTITY_FIELDS))
        elif isinstance(value, (list, tuple)):
            pending.extend((f"{path}[{index}]", child, identity) for index, child in enumerate(value))
        elif identity and isinstance(value, str):
            if _RETIRED_INTERNAL_NAME_PATTERN.search(value) or _RETIRED_INTERNAL_CLASS_PATTERN.search(value):
                raise ValueError(
                    f"Retired internal model identity {value!r} at {path!r} in {artifact_name!r}; "
                    "use the current architecture or component identity."
                )


def _raise_forbidden_byte_fragments(payload: bytes, *, artifact_name: str) -> None:
    lowered = payload.lower()
    matches = [
        fragment
        for fragment in _FORBIDDEN_BRAND_FRAGMENTS
        if fragment.encode("ascii") in lowered
    ]
    if matches:
        raise ValueError(
            f"Refusing to write branded checkpoint artifact {artifact_name!r}; "
            f"forbidden fragments={matches}"
        )


def _assert_brand_neutral_byte_stream(
    stream: BinaryIO,
    *,
    artifact_name: str,
    max_bytes: int,
) -> None:
    max_fragment_length = max(len(fragment) for fragment in _FORBIDDEN_BRAND_FRAGMENTS)
    overlap = b""
    total = 0
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(
                f"Opaque checkpoint metadata {artifact_name!r} exceeds the "
                f"{max_bytes}-byte verification limit"
            )
        combined = overlap + chunk
        _raise_forbidden_byte_fragments(combined, artifact_name=artifact_name)
        overlap = combined[-(max_fragment_length - 1) :]


def remove_nonportable_checkpoint_artifacts(
    checkpoint_dir: str | Path,
) -> tuple[str, ...]:
    """Remove HF metadata that is neither portable nor required for resume.

    ``Trainer`` only writes ``training_args.bin``; it never reads the file when
    resuming. The pickle serializes machine-specific output/log paths, so it is
    intentionally excluded from the checkpoint artifact contract.
    """

    root = Path(checkpoint_dir)
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")

    artifact = root / TRAINING_ARGUMENTS_FILENAME
    if not artifact.exists() and not artifact.is_symlink():
        return ()
    if artifact.is_dir() and not artifact.is_symlink():
        raise ValueError(
            f"Refusing to remove non-file checkpoint artifact: {artifact}"
        )
    try:
        artifact.unlink()
    except OSError as exc:
        raise ValueError(
            f"Cannot remove non-portable checkpoint artifact: {artifact}"
        ) from exc
    return (TRAINING_ARGUMENTS_FILENAME,)


def _linux_rename_no_replace(source: Path, target: Path) -> bool:
    """Use Linux renameat2 when available; return False when unsupported."""

    if not sys.platform.startswith("linux"):
        return False
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except (AttributeError, OSError):
        return False

    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(target),
        rename_noreplace,
    )
    if result == 0:
        return True
    error_number = ctypes.get_errno()
    if error_number in {errno.ENOSYS, errno.EINVAL, errno.ENOTSUP}:
        return False
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(error_number, os.strerror(error_number), target)
    raise OSError(error_number, os.strerror(error_number), target)


def publish_path_no_replace(source: str | Path, target: str | Path) -> None:
    """Atomically publish a staged file or directory without replacing a peer.

    A sibling exclusive lock serializes publishers using this helper. Linux
    additionally uses ``renameat2(RENAME_NOREPLACE)`` for kernel-enforced
    no-clobber publication. Windows ``os.rename`` already refuses an existing
    destination. Other platforms retain the cooperative lock plus an immediate
    existence check because Python exposes no portable no-replace directory
    rename primitive there.
    """

    staged = Path(source)
    destination = Path(target)
    if not staged.exists() and not staged.is_symlink():
        raise FileNotFoundError(f"Publication source does not exist: {staged}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    reservation = destination.with_name(f".{destination.name}.publish.lock")
    try:
        descriptor = os.open(
            reservation,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
    except FileExistsError as exc:
        raise FileExistsError(
            f"Another publisher already reserved target: {destination}"
        ) from exc

    try:
        os.close(descriptor)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Publication target already exists: {destination}")
        if _linux_rename_no_replace(staged, destination):
            return
        os.rename(staged, destination)
    finally:
        reservation.unlink(missing_ok=True)


_RETIRED_MODEL_IDENTITIES = frozenset({
    "pi", "dual", "cosmos3", "dreamzero",
    "layer_conditioned", "conditioned_action", "generator_owned",
})
_DIAGNOSTIC_MODEL_IDENTITIES = frozenset({"tiny"})



def _assert_brand_neutral_safetensors_header(path: Path) -> None:
    from enactive.core.checkpoint.schema import _load_safetensors_tensor_layout
    _load_safetensors_tensor_layout(path)


def _assert_safe_archive_entry_name(name: str, *, artifact_name: str) -> None:
    assert_brand_neutral_checkpoint_payload(
        name,
        artifact_name=f"{artifact_name} archive entry name",
    )
    pure_path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or pure_path.is_absolute()
        or ".." in pure_path.parts
    ):
        raise ValueError(
            f"PyTorch ZIP artifact {artifact_name!r} contains an unsafe entry name: {name!r}"
        )


def _is_pytorch_storage_entry(name: str) -> bool:
    return bool(_PYTORCH_STORAGE_ENTRY_PATTERN.search(name))


def _is_pytorch_metadata_entry(name: str) -> bool:
    basename = PurePosixPath(name).name
    return basename in _PYTORCH_METADATA_ENTRY_NAMES


class _ArchiveSlice:
    """Seekable view over one torch.save record without materializing tensors."""

    def __init__(self, stream: BinaryIO, start: int, length: int):
        self.stream, self.start, self.length = stream, start, length
        self.position = 0

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.length)
        if position < 0 or whence not in {0, 1, 2}:
            raise ValueError("Invalid checkpoint archive seek")
        self.position = position
        return position

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self.length - self.position)
        self.stream.seek(self.start + self.position)
        payload = self.stream.read(remaining if size < 0 else min(size, remaining))
        self.position += len(payload)
        return payload


def _assert_brand_neutral_dcp_shard(path: Path, *, artifact_name: str) -> None:
    """DCP concatenates independently serialized tensors and non-tensor values."""

    with path.open("rb") as stream:
        end = path.stat().st_size
        if not end:
            raise ValueError(f"Empty DCP shard: {artifact_name}")
        while end:
            # Only calculate the record boundary here. ZipFile and the shared
            # PyTorch metadata gate validate each complete bounded archive.
            tail_start = max(0, end - zipfile.sizeEndCentDir)
            stream.seek(tail_start)
            tail = stream.read(end - tail_start)
            if not (tail.startswith(zipfile.stringEndArchive) and tail[-2:] == b"\x00\x00"):
                tail_start = max(0, end - (1 << 16) - zipfile.sizeEndCentDir)
                stream.seek(tail_start)
                tail = stream.read(end - tail_start)
            marker = tail.rfind(zipfile.stringEndArchive)
            if marker < 0 or marker + zipfile.sizeEndCentDir > len(tail):
                raise ValueError(f"DCP shard has no complete PyTorch ZIP record: {artifact_name}")
            record = struct.unpack(zipfile.structEndArchive, tail[marker:marker + zipfile.sizeEndCentDir])
            if marker + zipfile.sizeEndCentDir + record[zipfile._ECD_COMMENT_SIZE] != len(tail):
                raise ValueError(f"DCP shard has trailing or incomplete archive data: {artifact_name}")
            directory_end = tail_start + marker
            start = directory_end - record[zipfile._ECD_SIZE] - record[zipfile._ECD_OFFSET]
            if directory_end >= zipfile.sizeEndCentDir64Locator:
                stream.seek(directory_end - zipfile.sizeEndCentDir64Locator)
                locator = stream.read(zipfile.sizeEndCentDir64Locator)
                if locator.startswith(zipfile.stringEndArchive64Locator):
                    _, _, relative_end, _ = struct.unpack(zipfile.structEndArchive64Locator, locator)
                    start = directory_end - zipfile.sizeEndCentDir64Locator - zipfile.sizeEndCentDir64 - relative_end
            if not 0 <= start < end:
                raise ValueError(f"DCP shard has invalid archive offsets: {artifact_name}")
            stream.seek(start)
            if stream.read(4) != zipfile.stringFileHeader:
                raise ValueError(f"DCP shard has an invalid archive start: {artifact_name}")
            _assert_brand_neutral_pytorch_zip(
                path, artifact_name=f"{artifact_name}[{start}:{end}]",
                source=_ArchiveSlice(stream, start, end - start),
            )
            end = start


def _assert_brand_neutral_pytorch_zip(path: Path, *, artifact_name: str, source=None) -> None:
    source = path if source is None else source
    if not zipfile.is_zipfile(source):
        raise ValueError(
            f"Opaque checkpoint artifact {artifact_name!r} is not a supported PyTorch ZIP; "
            "legacy pickle streams cannot be verified without unsafe deserialization"
        )

    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            _raise_forbidden_byte_fragments(
                archive.comment,
                artifact_name=f"{artifact_name} ZIP comment",
            )
            seen_names: set[str] = set()
            archive_root: str | None = None
            data_pickle_count = 0
            version_count = 0
            for entry in archive.infolist():
                name = entry.filename
                _assert_safe_archive_entry_name(name, artifact_name=artifact_name)
                if name in seen_names:
                    raise ValueError(
                        f"PyTorch ZIP artifact {artifact_name!r} contains duplicate entry {name!r}"
                    )
                seen_names.add(name)
                _raise_forbidden_byte_fragments(
                    entry.comment + entry.extra,
                    artifact_name=f"{artifact_name}:{name} ZIP metadata",
                )
                if entry.is_dir():
                    continue
                parts = PurePosixPath(name).parts
                if len(parts) < 2:
                    raise ValueError(
                        f"PyTorch ZIP artifact {artifact_name!r} entry has no archive root: {name!r}"
                    )
                if archive_root is None:
                    archive_root = parts[0]
                elif parts[0] != archive_root:
                    raise ValueError(
                        f"PyTorch ZIP artifact {artifact_name!r} has multiple archive roots"
                    )
                if entry.flag_bits & 0x1:
                    raise ValueError(
                        f"PyTorch ZIP artifact {artifact_name!r} contains encrypted entry {name!r}"
                    )
                if _is_pytorch_storage_entry(name):
                    continue
                if not _is_pytorch_metadata_entry(name):
                    raise ValueError(
                        f"PyTorch ZIP artifact {artifact_name!r} contains unsupported opaque "
                        f"entry {name!r}"
                    )
                if parts[-1] == "data.pkl":
                    data_pickle_count += 1
                elif parts[-1] == "version":
                    version_count += 1
                if entry.file_size > _MAX_OPAQUE_METADATA_BYTES:
                    raise ValueError(
                        f"PyTorch ZIP metadata entry {artifact_name}:{name} exceeds the "
                        f"{_MAX_OPAQUE_METADATA_BYTES}-byte verification limit"
                    )
                with archive.open(entry, mode="r") as stream:
                    _assert_brand_neutral_byte_stream(
                        stream,
                        artifact_name=f"{artifact_name}:{name}",
                        max_bytes=_MAX_OPAQUE_METADATA_BYTES,
                    )
            if data_pickle_count != 1 or version_count != 1:
                raise ValueError(
                    f"PyTorch ZIP artifact {artifact_name!r} must contain exactly one "
                    f"data.pkl and version entry; found {data_pickle_count} and {version_count}"
                )
    except (OSError, RuntimeError, NotImplementedError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Cannot safely inspect PyTorch ZIP artifact: {path}") from exc

    lower_name = path.name.lower()
    if lower_name.startswith("pytorch_model") and lower_name.endswith(".bin"):
        raise ValueError(
            f"Legacy pickle model weights are not accepted by the checkpoint ABI: {path.name}; "
            "save model weights as safetensors"
        )


def _assert_brand_neutral_small_metadata(path: Path, *, artifact_name: str) -> None:
    try:
        file_size = path.stat().st_size
        if file_size > _MAX_OPAQUE_METADATA_BYTES:
            raise ValueError(
                f"Opaque checkpoint metadata {artifact_name!r} exceeds the "
                f"{_MAX_OPAQUE_METADATA_BYTES}-byte verification limit"
            )
        with path.open("rb") as stream:
            _assert_brand_neutral_byte_stream(
                stream,
                artifact_name=artifact_name,
                max_bytes=_MAX_OPAQUE_METADATA_BYTES,
            )
    except OSError as exc:
        raise ValueError(f"Cannot inspect checkpoint metadata artifact: {path}") from exc


def assert_brand_neutral_checkpoint_directory(
    checkpoint_dir: str | Path,
    *,
    recursive: bool = True,
) -> None:
    """Perform the final brand-neutrality check for a checkpoint directory.

    Opaque tensor bytes are intentionally excluded. Tensor names and metadata
    live in the safetensors JSON header and are checked without loading tensor
    storage. Symbolic-link targets are checked as serialized checkpoint
    references, while only relative artifact paths below ``checkpoint_dir`` are
    checked so a still-renamed repository parent cannot leak into the payload.
    ``recursive=False`` is reserved for a Trainer run root that also contains
    non-checkpoint diagnostics; its root artifacts and manifest remain strict.
    """

    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")
    assert_brand_neutral_checkpoint_payload(
        root.name,
        artifact_name="checkpoint directory name",
    )

    for current, directory_names, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        artifact_names = (
            list(directory_names) + list(filenames)
            if recursive
            else list(filenames)
        )
        for name in artifact_names:
            path = current_path / name
            relative_name = path.relative_to(root).as_posix()
            assert_brand_neutral_checkpoint_payload(
                relative_name,
                artifact_name="checkpoint artifact path",
            )
            if path.is_symlink():
                try:
                    link_target = os.readlink(path)
                except OSError as exc:
                    raise ValueError(f"Cannot read checkpoint symbolic link: {path}") from exc
                assert_brand_neutral_checkpoint_payload(
                    link_target,
                    artifact_name=f"{relative_name} symbolic-link target",
                )

        # Python's os.walk does not follow directory links with followlinks=False,
        # but removing them explicitly keeps this invariant stable on Windows
        # junction implementations as well.
        directory_names[:] = [
            name for name in directory_names if not (current_path / name).is_symlink()
        ]
        if not recursive:
            directory_names[:] = []

        for filename in filenames:
            path = current_path / filename
            if not path.is_file():
                continue
            if filename == TRAINING_ARGUMENTS_FILENAME:
                raise ValueError(
                    f"Non-portable checkpoint artifact {path.relative_to(root).as_posix()!r} "
                    "must be removed by the checkpoint writer before validation"
                )
            suffix = path.suffix.lower()
            if suffix == ".json":
                payload = _load_json_object_or_value(path)
                assert_brand_neutral_checkpoint_payload(
                    payload,
                    artifact_name=path.relative_to(root).as_posix(),
                )
            elif suffix in {".txt", ".jinja"}:
                try:
                    payload = path.read_text(encoding="utf-8")
                except (OSError, UnicodeError) as exc:
                    raise ValueError(f"Cannot read checkpoint text artifact: {path}") from exc
                assert_brand_neutral_checkpoint_payload(
                    payload,
                    artifact_name=path.relative_to(root).as_posix(),
                )
            elif suffix == ".safetensors":
                _assert_brand_neutral_safetensors_header(path)
            elif suffix == ".distcp":
                _assert_brand_neutral_dcp_shard(path, artifact_name=path.relative_to(root).as_posix())
            elif suffix in _PYTORCH_ARCHIVE_SUFFIXES:
                _assert_brand_neutral_pytorch_zip(
                    path,
                    artifact_name=path.relative_to(root).as_posix(),
                )
            elif suffix in _SMALL_METADATA_SUFFIXES or filename in _SMALL_METADATA_FILENAMES:
                _assert_brand_neutral_small_metadata(
                    path,
                    artifact_name=path.relative_to(root).as_posix(),
                )

    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    if manifest_path.is_file():
        from enactive.core.checkpoint.schema import load_checkpoint_manifest

        load_checkpoint_manifest(manifest_path)


def _load_json_object_or_value(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON checkpoint artifact at {path}") from exc


__all__ = [
    "CHECKPOINT_MANIFEST_FILENAME",
    "TRAINING_ARGUMENTS_FILENAME",
    "assert_brand_neutral_checkpoint_payload",
    "assert_brand_neutral_checkpoint_directory",
    "forbidden_checkpoint_brand_fragments",
    "publish_path_no_replace",
    "remove_nonportable_checkpoint_artifacts",
]
