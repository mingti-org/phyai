"""Host-local, atomically published offsets for validated immutable replay files."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from array import array
from collections.abc import Callable
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from enactive.core.common.artifacts import file_sha256
from enactive.core.common.file_lock import FileLock


def _source_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "device": stat.st_dev, "inode": stat.st_ino,
            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def cached_offsets(path: Path, contract: dict, build: Callable[[], array]) -> tuple[array, str]:
    """Return validated offsets and the SHA-256 of their replay index.

    The caller owns the validation version in contract. Source files are immutable
    during training, as required by byte-offset random access itself.
    """
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "enactive/data/dagger-index"
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps({"path": str(path), "contract": contract},
                                   sort_keys=True).encode()).hexdigest()
    target = root / f"{key}.npz"
    source = _source_identity(path)
    # Filesystems can return identical timestamps for same-size rapid rewrites.
    # Hash bytes rather than trusting stat alone. This is parallel across ranks
    # and avoids the much slower JSON decoding, path conversion and validation.
    digest = file_sha256(path, chunk_size=8 * 1024 * 1024)
    if _source_identity(path) != source:
        raise RuntimeError(f"DAgger replay changed while hashing its index: {path}")
    with FileLock(root / f"{key}.lock"):
        if _source_identity(path) != source:
            raise RuntimeError(f"DAgger replay changed while waiting for its index: {path}")
        identity = {"source": source, "sha256": digest, "contract": contract}
        encoded = json.dumps(identity, sort_keys=True)
        offsets = None
        if target.exists():
            try:
                with np.load(target, allow_pickle=False) as cached:
                    values = cached["offsets"]
                    if (str(cached["identity"].item()) == encoded
                            and values.dtype == np.dtype("uint64") and values.ndim == 1
                            and values.size > 0 and values[-1] < identity["source"]["size"]
                            and np.all(values[1:] > values[:-1])):
                        offsets = array("Q")
                        offsets.frombytes(values.tobytes())
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                # Only disposable derived cache data is rebuilt. Source errors
                # from build() below propagate to every caller.
                offsets = None
        if offsets is None:
            offsets = build()
            if _source_identity(path) != identity["source"]:
                raise RuntimeError(f"DAgger replay changed while building its index: {path}")
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    np.savez(stream, identity=encoded, offsets=np.asarray(offsets, dtype=np.uint64))
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if _source_identity(path) != identity["source"]:
            raise RuntimeError(f"DAgger replay changed while loading its index: {path}")
        return offsets, digest
