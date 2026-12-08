"""Lifecycle client for the independent ARX DAgger recorder."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from enactive.core.common.episode_scheduler_protocol import atomic_json


RECORDING_HZ = 30.0
RECORDING_SCHEMA = "rlt_independent_capture_v1"


def recording_settings(spec: dict) -> dict:
    """Resolve the local recorder endpoint and its separate credential file."""
    if not isinstance(spec, dict) or set(spec) - {"url", "token_file", "finalize_timeout_s"}:
        raise ValueError("env.arx.human_recording requires url, token_file and optional finalize_timeout_s")
    url, credential = spec.get("url"), spec.get("token_file")
    if not isinstance(url, str) or not isinstance(credential, (str, Path)):
        raise ValueError("ARX human recording requires a recorder URL and credential file")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("ARX human recording requires a loopback HTTP endpoint")
    path = Path(credential).expanduser().resolve()
    if not path.is_file() or re.fullmatch(r"[A-Za-z0-9_-]{24,256}", path.read_text().strip()) is None:
        raise ValueError("ARX human recording requires a valid independent recorder credential")
    timeout = spec.get("finalize_timeout_s", 120.0)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("ARX human recording finalize_timeout_s must be positive and finite")
    return {"url": url.rstrip("/"), "token_file": str(path), "finalize_timeout_s": float(timeout)}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def capture_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recording_episode_id(episode_uuid: str, segment: str) -> str:
    """Identity used by the Grus recorder for an episode/segment pair."""
    return hashlib.sha256(f"{episode_uuid}/{segment}".encode()).hexdigest()[:32]


class ArxCorrectionRecorder:
    """Own one training episode's recording leases and durable boundary receipts."""

    def __init__(
        self, root: Path, spec: dict, *, instruction: str, checkpoint: str, run_id: str, hardware_episode_id: int,
    ):
        settings = recording_settings(spec)
        self.root = root
        self.root.mkdir(parents=True, exist_ok=False)
        self.url = settings["url"]
        self._token = Path(settings["token_file"]).read_text().strip()
        self.finalize_timeout = settings["finalize_timeout_s"]
        self._http = build_opener(ProxyHandler({}), _NoRedirect())
        self.active: dict | None = None
        self.segments: list[dict] = []
        self._next_segment = 0
        self._last_heartbeat = 0.0
        self.metadata = {
            "schema": RECORDING_SCHEMA,
            "instruction": instruction,
            "checkpoint": checkpoint,
            "run_id": run_id,
            "episode_uuid": root.name,
            "hardware_episode_id": hardware_episode_id,
            "fps": RECORDING_HZ,
        }
        atomic_json(root / "session.json", self.metadata)

    def _post(self, path: str, body: dict, *, timeout: float = 8.0) -> dict:
        message = Request(
            f"{self.url}/{path}",
            data=json.dumps(body, allow_nan=False).encode(),
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        with self._http.open(message, timeout=timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Invalid ARX recorder reply")
        return result

    def _record_boundary(self, record: dict) -> None:
        atomic_json(self.root / record["segment"] / "external_recording.json", record)

    def _accept_heartbeat(self, record: dict, reply: dict) -> None:
        capture_id = reply.get("capture_id")
        if (
            reply.get("episode_id") != record["episode_id"]
            or reply.get("recording") is not True
            or not isinstance(capture_id, str)
            or not capture_id
            or record.get("capture_id", capture_id) != capture_id
            or type(reply.get("frames")) is not int
            or reply["frames"] < record.get("frames", 0)
        ):
            raise ValueError("ARX recorder did not acknowledge this recording")
        record.update(capture_id=capture_id, frames=reply["frames"])
        self._last_heartbeat = time.monotonic()

    def begin(self, teaching: dict, initial_targets: dict[str, float]) -> None:
        if self.active is not None or (self.segments and "handback" not in self.segments[-1]):
            raise ValueError("Close the previous ARX recording and bind its handback first")
        if teaching.get("teaching") is not True or teaching.get("episode_id") != self.metadata["hardware_episode_id"]:
            raise ValueError("ARX recorder requires the acknowledged teaching episode")
        name = f"correction_{self._next_segment:06d}"
        self._next_segment += 1
        segment = self.root / name
        segment.mkdir()
        body = {
            "session_id": self.root.name,
            "segment_id": name,
            "instruction": self.metadata["instruction"],
            "checkpoint": self.metadata["checkpoint"],
            "data_route": "rlt",
            "run_id": self.metadata["run_id"],
            "training_episode_id": self.root.name,
            "hardware_episode_id": self.metadata["hardware_episode_id"],
        }
        record = {
            "segment": name,
            "episode_id": recording_episode_id(self.root.name, name),
            "initial_targets": dict(initial_targets),
            "control_context": {**teaching, "run_id": self.metadata["run_id"]},
        }
        self.active = record
        atomic_json(segment / "recording.json", body)
        self._record_boundary(record)
        self._accept_heartbeat(record, self._post("start", body))
        self._record_boundary(record)

    def heartbeat(self) -> None:
        record = self.active
        if record is not None and time.monotonic() - self._last_heartbeat >= 0.5:
            self._accept_heartbeat(
                record,
                self._post(f"{record['episode_id']}/heartbeat", {"session_id": self.root.name}),
            )

    def end(self, *, keep: bool) -> None:
        record = self.active
        if record is None:
            return
        reply = self._post(f"{record['episode_id']}/end", {"session_id": self.root.name, "keep": keep})
        if (
            reply.get("episode_id") != record["episode_id"]
            or reply.get("boundary_closed") is not True
            or reply.get("keep") is not keep
            or reply.get("capture_id", record.get("capture_id")) != record.get("capture_id")
        ):
            raise ValueError("ARX recorder did not acknowledge the closed recording boundary")
        record["receipt"] = reply
        self._record_boundary(record)
        self.segments.append(record)
        self.active = None

    def bind_handback(self, handback: dict) -> dict | None:
        if self.active is not None or not self.segments:
            raise ValueError("ARX handback requires a closed recording boundary")
        record = self.segments[-1]
        teaching = record["control_context"]
        if (
            handback.get("teaching") is not False
            or handback.get("episode_id") != teaching["episode_id"]
            or type(handback.get("control_generation")) is not int
            or handback["control_generation"] <= teaching["control_generation"]
            or (
                "handback" in record and record["handback"] != handback
            )
        ):
            raise ValueError("ARX handback differs from its recorded teaching boundary")
        record["handback"] = handback
        self._record_boundary(record)
        if record["receipt"]["keep"] and not record["receipt"].get("capture_failed") and record.get("capture_id"):
            return {key: record[key] for key in ("segment", "capture_id", "handback")}
        return None

    def archive(self) -> list[dict]:
        """Copy retained HDF5 byte-for-byte after the recorder has closed each boundary."""
        reports = []
        for record in self.segments:
            if not record["receipt"]["keep"] or record["receipt"].get("capture_failed"):
                continue
            status = self._await_conversion(record)
            source = Path(status["hdf5_path"])
            if not source.is_absolute() or source.is_symlink() or not source.is_file():
                raise ValueError("ARX recorder must publish a readable completed HDF5 archive")
            segment = self.root / record["segment"]
            target = segment / "recording.hdf5"
            expected = capture_digest(source)
            if not target.exists():
                temporary = target.with_suffix(".hdf5.part")
                shutil.copyfile(source, temporary)
                if capture_digest(temporary) != expected or capture_digest(source) != expected:
                    raise ValueError("ARX recorder archive changed while copying")
                os.replace(temporary, target)
            if target.is_symlink() or capture_digest(target) != expected:
                raise ValueError("ARX retained HDF5 differs from the recorder archive")
            report = {
                "schema": "rlt_independent_hdf5_segment_v1",
                "segment": record["segment"],
                "capture_id": record["capture_id"],
                "source_episode_id": record["episode_id"],
                "owner": self.root.name,
                "hdf5_sha256": expected,
                "source_path": str(source),
                "conversion": status,
            }
            atomic_json(segment / "recording_manifest.json", report)
            reports.append(report)
        atomic_json(self.root / "independent_capture.json", {**self.metadata, "segments": reports})
        return reports

    def _await_conversion(self, record: dict) -> dict:
        deadline = time.monotonic() + self.finalize_timeout
        while (remaining := deadline - time.monotonic()) > 0:
            status = self._post(
                f"{record['episode_id']}/status", {"session_id": self.root.name}, timeout=min(8.0, remaining),
            )
            expected = {
                "episode_id": record["episode_id"],
                "capture_id": record["capture_id"],
                "data_route": "rlt",
                "run_id": self.metadata["run_id"],
                "training_episode_id": self.root.name,
            }
            if any(status.get(key) != value for key, value in expected.items()):
                raise ValueError("Independent recording belongs to another training episode")
            if status.get("capture_failed") or status.get("conversion_state") == "FAILED" or status.get("state") == "DISCARDED":
                raise ValueError("Independent ARX recording conversion failed")
            if status.get("conversion_state") == "DONE" and status.get("boundary_closed") is True and status.get("hdf5_path"):
                return status
            time.sleep(min(0.1, remaining))
        raise TimeoutError("Independent ARX recording conversion timed out")
