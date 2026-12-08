"""Health checks for remote Windows UE workers."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request

from enactive.runtime.simulator.remote.http import (
    get_json,
    post_worker_control,
    urlopen_no_proxy,
    wait_for_worker_health,
    worker_control_url,
)


def build_supervisor_payload(
    workers: Sequence[Mapping[str, Any]], supervisor: Mapping[str, Any]
) -> dict[str, Any]:
    """Encode the UE supervisor protocol for the caller's physical worker set."""
    items = []
    for worker in workers:
        url = str(worker.get("url", "")).strip().rstrip("/")
        if not url:
            continue
        port = worker.get("service_port")
        if port is None:
            port = urlsplit(url).port
        if port is None:
            raise ValueError(f"UE worker requires service_port or an explicit URL port: {url}")
        item = {"env_id": str(worker.get("env_id", "")).strip(), "url": url, "port": int(port)}
        item.update({key: worker[key] for key in ("host", "launcher", "ue_log") if worker.get(key)})
        items.append(item)
    return {
        "workers": items,
        **{key: supervisor[key] for key in ("service_host", "launcher", "ue_log") if supervisor.get(key)},
    }


def build_start_payload(
    worker: Mapping[str, Any], *, gateway_url: str, model_max_chunks: int
) -> dict[str, Any]:
    """Encode one start request after the caller resolves gateway routing."""
    worker_url = str(worker.get("ue_worker_url", "")).strip()
    if not worker_url:
        raise ValueError("each worker requires ue_worker_url")
    slots = int(worker.get("slots_per_worker", 1))
    if slots <= 0:
        raise ValueError("worker.slots_per_worker must be positive")
    return {
        "gateway_url": gateway_url.rstrip("/"),
        "model_max_chunks": model_max_chunks,
        "ue_worker_url": worker_url,
        "slots_per_worker": slots,
    }


def wait_for_workers_ready(
    worker_urls: list[str],
    *,
    timeout: float = 30.0,
    poll_interval: float = 0.5,
    request_timeout: float = 2.0,
    require_ue_ready: bool = False,
) -> list[dict]:
    return wait_for_worker_health(
        worker_urls,
        timeout=timeout,
        poll_interval=poll_interval,
        request_timeout=request_timeout,
        is_ready=lambda health: bool(health.get("ok", False))
        and (
            not require_ue_ready
            or (
                bool(health.get("running", False))
                and float(health.get("last_next_batch_time", 0.0) or 0.0) > 0.0
            )
        ),
        label="UE workers" if require_ue_ready else "UE worker services",
    )


def refill_worker_slots(
    worker_url: str,
    payload: dict,
    timeout: float = 10.0,
) -> dict:
    if "scene_key" in payload:
        raise ValueError("refill payload uses scene_ref; scene_key is not public wire")
    scene_ref = str(payload.get("scene_ref", "")).strip()
    if not scene_ref:
        raise ValueError("refill payload requires scene_ref")
    assignments = payload.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("refill payload requires assignments")
    if any(str(item.get("scene_ref", "")).strip() != scene_ref for item in assignments):
        raise ValueError("refill assignments must match payload scene_ref")
    return post_worker_control(worker_url, "refill_slots", payload, timeout=timeout)


def get_worker_status(worker_url: str, timeout: float = 5.0) -> dict:
    return get_json(worker_control_url(worker_url, "status"), timeout=timeout)


def wait_for_worker_refill_target(
    worker_url: str,
    *,
    batch_id: str,
    slot_indices: list[int],
    scene_ref: str,
    timeout: float = 30.0,
    poll_interval: float = 0.1,
    request_timeout: float = 2.0,
) -> dict:
    """Wait until a worker can accept either a live slot refill or a new batch."""

    deadline = time.monotonic() + timeout
    target_slots = {int(slot_index) for slot_index in slot_indices}
    if not target_slots:
        raise ValueError("slot_indices must be non-empty")
    expected_batch_id = str(batch_id).strip()
    expected_scene_ref = str(scene_ref).strip()
    last_status: dict | None = None
    last_error = ""
    while time.monotonic() < deadline:
        try:
            status = get_worker_status(worker_url, timeout=request_timeout)
        except (OSError, URLError) as exc:
            last_error = str(exc)
            time.sleep(max(0.05, poll_interval))
            continue
        last_status = status
        active_batch_id = str(status.get("active_batch_id", "")).strip()
        if not active_batch_id:
            return {"mode": "assign", "batch_id": "", "status": status}
        if expected_batch_id and active_batch_id != expected_batch_id:
            last_error = f"active batch is {active_batch_id}, expected {expected_batch_id}"
            time.sleep(max(0.05, poll_interval))
            continue
        active_scene_ref = str(status.get("active_scene_ref", "")).strip()
        resolved_scene_key = str(status.get("resolved_scene_key", "")).strip()
        if expected_scene_ref and active_scene_ref != expected_scene_ref:
            last_error = (
                f"active scene_ref is {active_scene_ref}, expected {expected_scene_ref}; "
                f"resolved_scene_key={resolved_scene_key}"
            )
            time.sleep(max(0.05, poll_interval))
            continue
        if not resolved_scene_key:
            last_error = "active scene has not reported resolved_scene_key"
            time.sleep(max(0.05, poll_interval))
            continue
        slot_states = dict(status.get("active_slot_states") or {})
        active_slots = {int(slot_index) for slot_index in slot_states}
        if active_slots and active_slots <= target_slots:
            last_error = (
                "target slots cover the whole active worker batch; waiting for "
                f"worker idle before assigning new batch slots={sorted(target_slots)}"
            )
            time.sleep(max(0.05, poll_interval))
            continue
        refillable = {
            int(slot_index)
            for slot_index, state in slot_states.items()
            if bool(dict(state).get("refillable", False))
        }
        if target_slots <= refillable:
            return {"mode": "refill", "batch_id": active_batch_id, "status": status}
        last_error = (
            f"refillable slots {sorted(refillable & target_slots)} "
            f"do not cover {sorted(target_slots)}"
        )
        time.sleep(max(0.05, poll_interval))
    details = last_error
    if last_status is not None:
        details = json.dumps(last_status, ensure_ascii=False)[:2000]
    raise TimeoutError(
        "worker not ready for refill or assign before timeout: "
        f"{worker_url} batch_id={batch_id} slots={sorted(target_slots)} {details}"
    )


def group_assignments_by_worker(
    assignments: list[dict],
) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for assignment in assignments:
        worker_url = str(assignment.get("worker_url", "")).rstrip("/")
        if not worker_url:
            raise ValueError("each assignment requires worker_url")
        payload = dict(assignment)
        payload.pop("worker_url", None)
        grouped[worker_url].append(payload)
    return dict(grouped)


def post_assignment_batch(
    worker_url: str,
    payload: dict,
    timeout: float = 10.0,
    *,
    busy_retries: int = 150,
    busy_retry_delay: float = 0.2,
) -> dict:
    request = Request(
        f"{worker_url.rstrip('/')}/v1/assign",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(busy_retries + 1):
        try:
            with urlopen_no_proxy(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code != 409 or attempt == busy_retries:
                raise RuntimeError(
                    _format_http_error(
                        "assign",
                        f"{worker_url.rstrip('/')}/v1/assign",
                        exc,
                    )
                ) from exc
            time.sleep(busy_retry_delay)
    raise RuntimeError("unreachable")


def _format_http_error(action: str, url: str, exc: HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        body = ""
    message = f"worker {action} failed: {url} HTTP {exc.code}"
    if body:
        message = f"{message}: {body[:4000]}"
    return message


def dispatch_assignment_batches(
    assignments: list[dict],
    *,
    batch_id: str,
    post_batch: Callable[[str, dict], object] = post_assignment_batch,
) -> list[object]:
    results = []
    for worker_url, worker_assignments in group_assignments_by_worker(assignments).items():
        results.append(
            post_batch(
                worker_url,
                {"batch_id": batch_id, "assignments": worker_assignments},
            )
        )
    return results
