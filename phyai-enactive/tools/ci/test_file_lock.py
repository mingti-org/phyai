from __future__ import annotations

from contextlib import contextmanager
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import time

import pytest

from enactive.core.common.file_lock import FileLock


def _lock_peer(path: str, blocking: bool, connection: Connection) -> None:
    connection.send("ready")
    connection.recv()
    try:
        with FileLock(path, blocking=blocking):
            connection.send("acquired")
            connection.recv()
        connection.send("released")
    except BlockingIOError:
        connection.send("blocked")
    finally:
        connection.close()


def _receive(connection: Connection, *, timeout: float = 10.0) -> str:
    assert connection.poll(timeout), "Lock peer did not respond before the deadline"
    return connection.recv()


@contextmanager
def _peer(path: Path, *, blocking: bool):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_lock_peer, args=(str(path), blocking, child))
    process.start()
    child.close()
    try:
        assert _receive(parent) == "ready"
        yield parent, process
    finally:
        process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        parent.close()
        assert not process.is_alive(), "Lock peer did not stop"


def _increment_worker(lock_path: str, counter_path: str, start) -> None:
    if not start.wait(timeout=15):
        raise TimeoutError("Counter start signal was not received")
    counter = Path(counter_path)
    for _ in range(20):
        with FileLock(lock_path):
            value = int(counter.read_text(encoding="ascii"))
            time.sleep(0.002)
            counter.write_text(str(value + 1), encoding="ascii")


def test_real_process_locks_serialize_read_modify_write(tmp_path: Path) -> None:
    context = mp.get_context("spawn")
    start = context.Event()
    lock_path, counter_path = tmp_path / "counter.lock", tmp_path / "counter.txt"
    lock_path.write_bytes(b"persistent coordination file")
    counter_path.write_text("0", encoding="ascii")
    workers = [context.Process(target=_increment_worker, args=(str(lock_path), str(counter_path), start))
               for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        start.set()
        for worker in workers:
            worker.join(timeout=15)
            assert worker.exitcode == 0
        assert counter_path.read_text(encoding="ascii") == "60"
        assert lock_path.read_bytes() == b"persistent coordination file"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)


def test_nonblocking_contention_is_immediate_and_success_is_possible(tmp_path: Path) -> None:
    path = tmp_path / "owner.lock"
    with FileLock(path):
        with _peer(path, blocking=False) as (connection, _):
            connection.send("acquire")
            assert _receive(connection, timeout=2) == "blocked"
    with _peer(path, blocking=False) as (connection, _):
        connection.send("acquire")
        assert _receive(connection) == "acquired"
        connection.send("release")
        assert _receive(connection) == "released"
    assert path.read_bytes() == b""


def test_blocking_waits_until_release_even_past_windows_crt_retry_limit(tmp_path: Path) -> None:
    path = tmp_path / "wait.lock"
    with _peer(path, blocking=True) as (connection, _):
        with FileLock(path):
            connection.send("acquire")
            # LK_LOCK alone fails after its finite retry window on Windows.
            assert not connection.poll(11.0 if os.name == "nt" else 0.25)
        assert _receive(connection) == "acquired"
        connection.send("release")
        assert _receive(connection) == "released"


def test_exception_releases_lock_for_another_process(tmp_path: Path) -> None:
    path = tmp_path / "exception.lock"
    with pytest.raises(ValueError, match="failed publication"):
        with FileLock(path):
            raise ValueError("failed publication")
    with _peer(path, blocking=False) as (connection, _):
        connection.send("acquire")
        assert _receive(connection) == "acquired"
        connection.send("release")
        assert _receive(connection) == "released"


def test_failed_acquisition_closes_handle_and_allows_retry(tmp_path: Path) -> None:
    path = tmp_path / "retry.lock"
    contender = FileLock(path, blocking=False)
    with FileLock(path):
        for _ in range(5):
            with pytest.raises(BlockingIOError):
                contender.acquire()
    assert contender.acquire() is contender
    contender.release()
    contender.release()
    # On Windows a leaked handle from a failed attempt prevents deletion.
    path.unlink()
    assert not path.exists()


def test_process_termination_releases_native_lock(tmp_path: Path) -> None:
    path = tmp_path / "crash.lock"
    with _peer(path, blocking=True) as (connection, process):
        connection.send("acquire")
        assert _receive(connection) == "acquired"
        with pytest.raises(BlockingIOError):
            FileLock(path, blocking=False).acquire()
        process.terminate()
        process.join(timeout=5)
        assert not process.is_alive()
        with FileLock(path, blocking=False):
            pass


def test_invalid_path_errors_are_not_retried_as_contention(tmp_path: Path) -> None:
    lock = FileLock(tmp_path / "missing" / "file.lock")
    with pytest.raises(FileNotFoundError):
        lock.acquire()
    (tmp_path / "missing").mkdir()
    with lock:
        with pytest.raises(RuntimeError, match="already acquired"):
            lock.acquire()
