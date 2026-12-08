from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from enactive.core.common.episode_scheduler_protocol import process_identity
from enactive.evaluation.online import worker_resources as resources
from enactive.evaluation.online.worker_resources import OOMEvents, owns_listening_port, process_groups, stop_owned_group


@pytest.mark.parametrize("state", ["gone", "zombie", "live", "reused", "new_member"])
def test_orphan_cleanup_rechecks_members_after_permission_error(monkeypatch, state):
    identity = dict(pid=100, pgid=100, start_ticks=10, hostname="host", boot_id="boot")

    def identify(pid=None):
        if pid is not None:
            raise FileNotFoundError
        return {**identity, "pid": 999, "pgid": 999}

    second_snapshot = {100: [{"pid": 102, "start_ticks": 13}]} if state == "new_member" else {}
    snapshots = iter([{100: [{"pid": 101, "start_ticks": 11}]}, second_snapshot, {}])
    monkeypatch.setattr(resources, "process_identity", identify)
    monkeypatch.setattr(resources, "process_groups", lambda: next(snapshots))
    monkeypatch.setattr(resources.os, "getpgrp", lambda: 999)
    signals = []
    monkeypatch.setattr(resources.os, "killpg", lambda *args: signals.append(args))

    def deny_environ(path):
        assert path == Path("/proc/101/environ")
        raise PermissionError

    def read_stat(path, **_kwargs):
        if path == Path("native_process.json"):
            raise FileNotFoundError
        assert path == Path("/proc/101/stat")
        if state in {"gone", "new_member"}:
            raise FileNotFoundError
        fields = ["0"] * 20
        fields[0] = "Z" if state == "zombie" else "S"
        fields[2] = "100"
        fields[19] = "12" if state == "reused" else "11"
        return "101 (native) " + " ".join(fields)

    monkeypatch.setattr(Path, "read_bytes", deny_environ)
    monkeypatch.setattr(Path, "read_text", read_stat)
    failure = {"live": "cannot verify live orphan", "reused": "identity changed", "new_member": "membership changed"}
    if state in failure:
        with pytest.raises(RuntimeError, match=failure[state]):
            stop_owned_group(identity, marker="owned")
    else:
        stop_owned_group(identity, marker="owned")
    assert signals == []


def test_oom_events_use_only_own_scope_and_a_fresh_baseline(tmp_path):
    (tmp_path / "memory.events").write_text("oom_kill 99\n")
    child = tmp_path / "job"
    child.mkdir()
    events = child / "memory.events"
    events.write_text("oom_kill 2\n")
    observer = OOMEvents(cgroup_path=child)
    assert observer.observe_oom() == 0
    events.write_text("oom_kill 3\n")
    assert observer.observe_oom() == 1
    assert observer.observe_oom() == 0
    assert OOMEvents(cgroup_path=child).observe_oom() == 0
    # No memory.max, memory.current, RSS, or host budget is needed.


def test_cgroup_root_without_memory_controller_is_valid(tmp_path):
    assert OOMEvents(cgroup_path=tmp_path).observe_oom() == 0


def test_readiness_rejects_a_reachable_port_owned_by_someone_else():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert owns_listening_port(process_identity(), port)
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        try:
            assert not owns_listening_port(process_identity(process.pid), port)
        finally:
            stop_owned_group(process_identity(process.pid), process=process, grace=.2)


def test_owned_group_cleanup_and_pid_reuse_protection(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    identity = process_identity(process.pid)
    try:
        with pytest.raises(RuntimeError, match="identity changed"):
            stop_owned_group({**identity, "start_ticks": identity["start_ticks"] - 1}, process=process, grace=0.2)
        assert process.poll() is None
        with pytest.raises(RuntimeError, match="unowned"):
            stop_owned_group(process_identity(), grace=0.2)
        stop_owned_group(identity, process=process, grace=0.2)
        assert process.poll() is not None
        assert identity["pgid"] not in process_groups()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_bootstrap_cannot_execute_before_durable_permit(tmp_path):
    from enactive.core.common import episode_scheduler_protocol
    marker = tmp_path / "process.json"
    executed = tmp_path / "executed"
    code = "from pathlib import Path; Path(%s).touch()" % repr(str(executed))
    process = subprocess.Popen([sys.executable, episode_scheduler_protocol.__file__, sys.executable, "-c", code],
                               env={**os.environ, "ENACTIVE_PROCESS_MARKER": str(marker)}, start_new_session=True)
    import time
    try:
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists() and not executed.exists()
        identity = json.loads(marker.read_text())
        assert identity == process_identity(process.pid)
        (tmp_path / "permit.json").write_text("{}")
        assert process.wait(timeout=3) == 0
        assert executed.exists()
    finally:
        if process.poll() is None:
            stop_owned_group(process_identity(process.pid), process=process, grace=.2)


def test_orphan_group_requires_its_generation_marker(tmp_path):
    marker = tmp_path / "process.json"
    child_ready = tmp_path / "child.json"
    child_code = (
        "import json,time; from pathlib import Path; "
        "from enactive.core.common.episode_scheduler_protocol import process_identity; "
        f"Path({str(child_ready)!r}).write_text(json.dumps(process_identity())); time.sleep(30)"
    )
    leader_code = f"import subprocess,sys,time; subprocess.Popen([sys.executable, '-c', {child_code!r}]); time.sleep(.2)"
    leader = subprocess.Popen([sys.executable, "-c", leader_code], start_new_session=True,
                              env={**os.environ, "ENACTIVE_PROCESS_MARKER": str(marker)})
    identity = process_identity(leader.pid)
    try:
        leader.wait(timeout=5)
        deadline = time.monotonic() + 5
        while not child_ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert child_ready.exists()
        assert identity["pgid"] in process_groups()
        # A recycled PGID may also have no leader. Newer start_ticks alone do
        # not authorize signals to descendants of a different invocation.
        with pytest.raises(RuntimeError, match="generation marker"):
            stop_owned_group(identity, marker=tmp_path / "foreign.json", grace=.2)
        assert identity["pgid"] in process_groups()
        with pytest.raises(RuntimeError, match="generation marker"):
            stop_owned_group(identity, grace=.2)
        stop_owned_group(identity, marker=marker, grace=.2)
        assert identity["pgid"] not in process_groups()
    finally:
        # Cleanup must also work when the regression fails before the repair.
        if leader.poll() is None:
            leader.kill()
        leader.wait(timeout=5)
        if child_ready.exists():
            child = json.loads(child_ready.read_text())
            try:
                if process_identity(child["pid"]) == child:
                    os.kill(child["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
            except FileNotFoundError:
                pass


def test_term_exit_keeps_verified_descendant_ownership(tmp_path):
    marker = tmp_path / "process.json"
    ready = tmp_path / "child.json"
    # Match a native descendant whose leader exits on TERM while its own
    # shutdown makes /proc/environ unreadable. KILL must still reach this exact
    # previously verified descendant, without weakening orphan recovery checks.
    child_code = "\n".join([
        "import ctypes,json,signal,time",
        "from pathlib import Path",
        "from enactive.core.common.episode_scheduler_protocol import process_identity",
        "def shutting_down(*_): ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)",
        "signal.signal(signal.SIGTERM, shutting_down)",
        f"Path({str(ready)!r}).write_text(json.dumps(process_identity()))",
        "time.sleep(30)",
    ])
    leader_code = f"import subprocess,sys,time; subprocess.Popen([sys.executable, '-c', {child_code!r}]); time.sleep(30)"
    leader = subprocess.Popen([sys.executable, "-c", leader_code], start_new_session=True,
                              env={**os.environ, "ENACTIVE_PROCESS_MARKER": str(marker)})
    identity = process_identity(leader.pid)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        stop_owned_group(identity, marker=marker, process=leader, grace=.2)
        assert identity["pgid"] not in process_groups()
    finally:
        if leader.poll() is None:
            leader.kill()
        leader.wait(timeout=5)
        if ready.exists():
            child = json.loads(ready.read_text())
            try:
                if process_identity(child["pid"]) == child:
                    os.kill(child["pid"], signal.SIGKILL)
            except (ProcessLookupError, FileNotFoundError):
                pass


def test_registered_native_orphan_is_cleaned_up_without_readable_environment(tmp_path):
    marker = tmp_path / "process.json"
    registration_path = tmp_path / "native_process.json"
    ready = tmp_path / "ready"
    child_code = "\n".join([
        "import ctypes, time",
        "from pathlib import Path",
        "assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0",
        f"Path({str(ready)!r}).touch()",
        "time.sleep(30)",
    ])
    launcher_code = "\n".join([
        "import subprocess, sys",
        "from pathlib import Path",
        "from enactive.core.common.episode_scheduler_protocol import register_native_process",
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])",
        f"register_native_process(Path({str(marker)!r}), child.pid)",
    ])
    leader_code = "\n".join([
        "import subprocess, sys",
        "from pathlib import Path",
        "from enactive.core.common.episode_scheduler_protocol import atomic_json, process_identity",
        f"atomic_json(Path({str(marker)!r}), process_identity())",
        f"subprocess.run([sys.executable, '-c', {launcher_code!r}], check=True)",
    ])
    leader = subprocess.Popen([sys.executable, "-c", leader_code], start_new_session=True)
    child = None
    try:
        assert leader.wait(timeout=5) == 0
        registration = json.loads(registration_path.read_text())
        owner, child = registration["owner"], registration["child"]
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        registration_path.write_text(json.dumps({**registration, "child": {**child, "start_ticks": 0}}))
        with pytest.raises(RuntimeError, match="cannot verify live orphan|generation marker/identity mismatch"):
            stop_owned_group(owner, marker=marker, grace=.2)
        assert process_identity(child["pid"]) == child
        registration_path.write_text(json.dumps(registration))
        stop_owned_group(owner, marker=marker, grace=.2)
        assert owner["pgid"] not in process_groups()
    finally:
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=5)
        if child is not None:
            try:
                if process_identity(child["pid"]) == child:
                    os.kill(child["pid"], signal.SIGKILL)
            except (ProcessLookupError, FileNotFoundError):
                pass
