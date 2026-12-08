"""OOM event evidence and identity-scoped process group teardown."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

from enactive.core.common.episode_scheduler_protocol import process_identity



def process_groups():
    """Snapshot process identities for ownership checks and teardown only."""
    groups = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] == "Z":
                continue
            groups.setdefault(int(fields[2]), []).append({
                "pid": int(entry.name), "start_ticks": int(fields[19]),
            })
        except (OSError, ValueError, IndexError):
            continue  # A process may exit during the snapshot.
    return groups


def _registered_native_process(marker, owner):
    try:
        registration = json.loads(Path(marker).with_name("native_process.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(registration, dict) and registration.get("owner") == owner:
        child = registration.get("child")
        if isinstance(child, dict):
            return child
    return None


def stop_owned_group(identity, *, marker=None, process=None, grace=5.0):
    current = process_identity()
    if any(identity[key] != current[key] for key in ("hostname", "boot_id")):
        raise RuntimeError("cannot verify process ownership on a different node/boot")
    pid, pgid = identity["pid"], identity["pgid"]
    if pid != pgid or pgid == os.getpgrp():
        raise RuntimeError("refusing to terminate an unowned process group")
    verified_members = set()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            observed = process_identity(pid)
        except FileNotFoundError:
            observed = None
        if observed and observed != identity:
            raise RuntimeError("PID identity changed; refusing process cleanup")
        members = process_groups().get(pgid, [])
        if not members:
            break
        if any(member["start_ticks"] < identity["start_ticks"] for member in members):
            raise RuntimeError("process group ownership is inconsistent")
        checked = {(member["pid"], member["start_ticks"]) for member in members}
        if observed is None:
            # After a coordinator outage the PGID could have been reused and
            # its new leader exited too. Require the inherited generation
            # marker before signalling orphans, not just a newer start time.
            if marker is None:
                raise RuntimeError("orphan process group requires its generation marker")
            expected = os.fsencode("ENACTIVE_PROCESS_MARKER=" + str(marker))
            native = _registered_native_process(marker, identity)
            for member in members:
                # A descendant verified before TERM may become non-dumpable
                # during exit. Its unchanged PID/start time/PGID still proves
                # ownership; do not require reading environ a second time.
                if (member["pid"], member["start_ticks"]) in verified_members:
                    continue
                try:
                    if native and native.get("pid") == member["pid"]:
                        actual = process_identity(member["pid"])
                        if actual == native and actual["pgid"] == pgid and actual["start_ticks"] == member["start_ticks"]:
                            continue
                    environment = Path(f"/proc/{member['pid']}/environ").read_bytes().split(b"\0")
                    actual = process_identity(member["pid"])
                except FileNotFoundError:
                    checked.discard((member["pid"], member["start_ticks"]))
                    continue
                except PermissionError as exc:
                    try:
                        fields = Path(f"/proc/{member['pid']}/stat").read_text().rsplit(")", 1)[1].split()
                    except FileNotFoundError:
                        checked.discard((member["pid"], member["start_ticks"]))
                        continue
                    if int(fields[2]) != pgid or int(fields[19]) != member["start_ticks"]:
                        raise RuntimeError("orphan process identity changed during cleanup") from exc
                    if fields[0] == "Z":
                        checked.discard((member["pid"], member["start_ticks"]))
                        continue
                    raise RuntimeError(
                        f"cannot verify live orphan process {member['pid']}: environ is unreadable"
                    ) from exc
                if (expected not in environment or actual["pgid"] != pgid
                        or actual["start_ticks"] != member["start_ticks"]):
                    raise RuntimeError("orphan process group generation marker/identity mismatch")
            live = {(member["pid"], member["start_ticks"]) for member in process_groups().get(pgid, [])}
            if not live:
                break
            if not live <= checked:
                raise RuntimeError("process group membership changed during orphan cleanup")
        verified_members.update(checked)
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        # TERM gets a grace period before escalation. Once KILL is sent, wait
        # for actual resource release rather than failing the entire pool after
        # another arbitrary five seconds. Leases remain owned until this ends.
        deadline = time.monotonic() + grace if sig == signal.SIGTERM else None
        while process_groups().get(pgid) and (deadline is None or time.monotonic() < deadline):
            if process is not None:
                process.poll()
            time.sleep(0.05)
    if process is not None:
        process.wait()
    if process_groups().get(pgid):
        raise RuntimeError("owned process group did not release resources")


def owns_listening_port(identity, port):
    """A reachable port alone may belong to another Run; verify the owning group."""
    if process_identity(identity["pid"]) != identity:
        return False
    inodes = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        if not table.exists():
            continue
        for line in table.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                inodes.add("socket:[" + fields[9] + "]")
    for member in process_groups().get(identity["pgid"], []):
        try:
            for descriptor in Path(f"/proc/{member['pid']}/fd").iterdir():
                try:
                    if os.readlink(descriptor) in inodes:
                        return True
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, PermissionError):
            continue
    return False


class OOMEvents:
    """Read only this process's cgroup OOM events, never usage or memory limits."""

    def __init__(self, *, cgroup_path=None):
        if cgroup_path is None:
            membership = next((line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                               if line.startswith("0::")), None)
            mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
                      if " - cgroup2 " in line]
            if membership is None or len(mounts) != 1:
                raise RuntimeError("cannot resolve this process's cgroup v2 OOM events")
            root, mount = Path(mounts[0][3]), Path(mounts[0][4])
            cgroup_path = mount / Path(membership).relative_to(root)
        self.base = Path(cgroup_path)
        self.last_oom = self.oom_count()

    def oom_count(self):
        path = self.base / "memory.events"
        # A hierarchy root without the memory controller has no events. Forced
        # termination is still handled conservatively by the supervisor.
        if not path.exists():
            return 0
        events = dict(line.split() for line in path.read_text().splitlines())
        return int(events.get("oom_kill", 0))

    def observe_oom(self):
        value = self.oom_count()
        delta = max(0, value - self.last_oom)
        self.last_oom = value
        return delta
