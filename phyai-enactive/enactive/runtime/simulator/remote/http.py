"""Small HTTP helpers shared by online-RL remote worker protocols."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def urlopen_no_proxy(request_or_url, *, timeout: float):
    return _NO_PROXY_OPENER.open(request_or_url, timeout=timeout)


def worker_health_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/v1/health"


def worker_control_url(base_url: str, action: str) -> str:
    action = str(action).strip().strip("/")
    if not action:
        raise ValueError("worker control action must be non-empty")
    return f"{base_url.rstrip('/')}/v1/{action}"


def worker_status_endpoints(workers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Resolve configured worker status sinks for the RL actor runtime."""

    return [
        {
            "url": worker_control_url(str(worker["url"]).strip(), "debug_status"),
            "timeout": float(worker.get("status_timeout", 2.0)),
        }
        for worker in workers
        if str(worker.get("url", "")).strip()
    ]


def get_json(url: str, *, timeout: float = 5.0) -> dict:
    with urlopen_no_proxy(url, timeout=timeout) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError(f"HTTP JSON response must be an object: {url}")
    return payload


def post_json(
    url: str,
    payload: dict | None = None,
    *,
    timeout: float = 10.0,
) -> dict:
    request = Request(
        url,
        data=json.dumps(payload or {}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen_no_proxy(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(_format_http_error(url, exc)) from exc
    if not isinstance(result, dict):
        raise ValueError(f"HTTP JSON response must be an object: {url}")
    return result


def post_worker_control(
    worker_url: str,
    action: str,
    payload: dict | None = None,
    *,
    timeout: float = 10.0,
) -> dict:
    return post_json(
        worker_control_url(worker_url, action),
        payload or {},
        timeout=timeout,
    )


def check_worker_health(worker_url: str, *, timeout: float = 5.0) -> dict:
    url = worker_health_url(worker_url)
    return {"url": worker_url, "health_url": url, **get_json(url, timeout=timeout)}


def wait_for_worker_health(
    worker_urls: list[str],
    *,
    timeout: float = 30.0,
    poll_interval: float = 0.5,
    request_timeout: float = 2.0,
    is_ready: Callable[[dict], bool] | None = None,
    label: str = "workers",
) -> list[dict]:
    deadline = time.monotonic() + timeout
    pending = {str(url).strip().rstrip("/") for url in worker_urls if str(url).strip()}
    ready: dict[str, dict] = {}
    last_errors: dict[str, str] = {}
    readiness = is_ready or (lambda health: bool(health.get("ok", False)))
    while pending and time.monotonic() < deadline:
        for worker_url in list(pending):
            try:
                health = check_worker_health(worker_url, timeout=request_timeout)
            except (OSError, URLError, RuntimeError, ValueError) as exc:
                last_errors[worker_url] = str(exc)
                continue
            if readiness(health):
                ready[worker_url] = health
                pending.remove(worker_url)
            else:
                last_errors[worker_url] = json.dumps(health, ensure_ascii=False)
        if pending:
            time.sleep(max(0.1, poll_interval))
    if pending:
        details = ", ".join(
            f"{url}: {last_errors.get(url, 'no response')}" for url in sorted(pending)
        )
        raise TimeoutError(f"{label} not ready after {timeout:.1f}s: {details}")
    return [ready[url.rstrip("/")] for url in worker_urls if str(url).strip()]


def read_http_json_body(handler: Any) -> dict[str, Any]:
    """Read and validate a JSON object body from a BaseHTTPRequestHandler."""
    length = int(handler.headers.get("Content-Length", "0"))
    payload = json.loads(handler.rfile.read(length) or b"{}")
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def _format_http_error(url: str, exc: HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        body = ""
    message = f"{url} returned HTTP {exc.code}"
    if body:
        message = f"{message}: {body[:4000]}"
    return message


__all__ = [
    "check_worker_health",
    "get_json",
    "post_json",
    "post_worker_control",
    "read_http_json_body",
    "urlopen_no_proxy",
    "wait_for_worker_health",
    "worker_control_url",
    "worker_health_url",
    "worker_status_endpoints",
]
