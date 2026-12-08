"""Length-prefixed pickle frames for trusted, local native-worker pipes.

Keep this module stdlib-only and Python 3.9 compatible: native SDK workers use
their own interpreter, without Enactive's training or simulator dependencies.
"""

from __future__ import annotations

import os
import pickle
import select
import struct
import time
from typing import Any, BinaryIO


def read_exact(stream: BinaryIO, size: int, *, timeout_s: float | None = None) -> bytes:
    """Read up to size bytes, returning a short result only at EOF.

    Timed reads use the descriptor directly so buffered lookahead cannot hide
    readable bytes from select. A timeout covers this entire read, not each chunk.
    """
    chunks = []
    remaining = size
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while remaining:
        if deadline is None:
            chunk = stream.read(remaining)
        else:
            timeout = max(0.0, deadline - time.monotonic())
            if not select.select([stream], [], [], timeout)[0]:
                raise TimeoutError("native response timed out")
            chunk = os.read(stream.fileno(), min(remaining, 65536))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_framed_pickle(stream: BinaryIO, *, timeout_s: float | None = None) -> Any:
    header = read_exact(stream, 8, timeout_s=timeout_s)
    if len(header) != 8:
        raise EOFError("protocol closed before replying")
    size = struct.unpack(">Q", header)[0]
    payload = read_exact(stream, size, timeout_s=timeout_s)
    if len(payload) != size:
        raise EOFError("truncated response")
    return pickle.loads(payload)


def write_framed_pickle(stream: BinaryIO, value: Any) -> None:
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    for part in (struct.pack(">Q", len(payload)), payload):
        remaining = memoryview(part)
        while remaining:
            written = stream.write(remaining)
            if written is None or written <= 0:
                raise BrokenPipeError("worker pipe stopped accepting data")
            remaining = remaining[written:]
    stream.flush()
