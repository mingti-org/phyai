"""Exclusive process locks for host-local cache and scheduler sidecars.

Lock files are persistent coordination points: never truncate or unlink them
while other processes may use the same path. All participants must use this
helper (or the same native locking protocol). No third-party dependencies.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import time
from types import TracebackType
from typing import BinaryIO

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class FileLock:
    """Own an exclusive OS lock until release, context exit, or process exit.

    Nonblocking contention raises BlockingIOError on both platforms. Blocking
    acquisition waits until the owner releases the lock and remains interruptible.
    Instances are not reentrant; use a separate instance per acquisition owner.
    The parent directory must already exist. Lock-file contents are untouched.
    """

    def __init__(self, path: str | os.PathLike[str], *, blocking: bool = True) -> None:
        self.path = Path(path)
        self.blocking = blocking
        self._stream: BinaryIO | None = None

    def acquire(self) -> FileLock:
        if self._stream is not None:
            raise RuntimeError("FileLock is already acquired")
        stream = self.path.open("a+b")
        try:
            if os.name == "nt":
                # Lock byte zero even for an empty file; Windows permits ranges
                # beyond EOF. LK_LOCK only retries finitely, unlike POSIX flock.
                os.lseek(stream.fileno(), 0, os.SEEK_SET)
                while True:
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                            raise
                        if not self.blocking:
                            raise BlockingIOError(
                                errno.EAGAIN, "File lock is held by another owner", str(self.path)
                            ) from exc
                        time.sleep(0.05)
            else:
                flags = fcntl.LOCK_EX | (0 if self.blocking else fcntl.LOCK_NB)
                fcntl.flock(stream.fileno(), flags)
        except BaseException:
            stream.close()
            raise
        self._stream = stream
        return self

    def release(self) -> None:
        stream = self._stream
        if stream is None:
            return
        self._stream = None
        try:
            if os.name == "nt":
                os.lseek(stream.fileno(), 0, os.SEEK_SET)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()

    def __enter__(self) -> FileLock:
        return self.acquire()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()
