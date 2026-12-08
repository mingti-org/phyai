"""Shared OpenAI Responses API transport used by agentic policy providers."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from io import BytesIO
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

from enactive.core.common.profiling import profiled, span


@dataclass(frozen=True)
class ResponsesClientConfig:
    responses_base_url: str = ""
    responses_url: str = ""
    api_key: str = ""


class _ResponsesError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str = "",
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.retry_after_s = retry_after_s


class ResponsesTransientError(_ResponsesError):
    """A Responses transport failure that is safe to retry before tool execution."""


class ResponsesRequestError(_ResponsesError):
    """A non-retryable upstream Responses HTTP failure."""


class ResponsesCancelledError(RuntimeError):
    """A caller cancelled an in-flight Responses request."""


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ResponsesCancelledError("Responses request was cancelled")


def retry_responses(
    request: Callable[[int], dict[str, Any]],
    *,
    max_retries: int,
    base_delay_s: float,
    max_delay_s: float = float("inf"),
    cancel_event: threading.Event | None = None,
    on_retry: Callable[[ResponsesTransientError, int, float], None] | None = None,
) -> dict[str, Any]:
    """Retry transient requests before tool execution; attempts are zero-based.

    Providers own each attempt's task state and telemetry. This transport owner
    alone determines retry eligibility, backoff, Retry-After, and cancellation.
    """
    for attempt in range(max_retries + 1):
        _raise_if_cancelled(cancel_event)
        try:
            return request(attempt)
        except ResponsesTransientError as exc:
            if attempt >= max_retries:
                raise
            delay = min(max_delay_s, max(base_delay_s * (2**attempt), exc.retry_after_s or 0.0))
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            with span("planner.retry_wait"):
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        raise ResponsesCancelledError("Responses request was cancelled") from exc
                else:
                    time.sleep(delay)
    raise ValueError("max_retries must be non-negative")


def load_codex_config() -> dict[str, Any]:
    path = Path.home() / ".codex" / "config.toml"
    if not path.exists():
        return {}
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_codex_auth() -> dict[str, Any]:
    path = Path.home() / ".codex" / "auth.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def responses_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/responses"):
        return base
    return f"{base}/responses"


def image_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def image_array_data_url(image: np.ndarray) -> str:
    from PIL import Image

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"Responses image must be HWC RGB/RGBA, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if array.size and float(np.nanmax(array)) <= 1.0 else 1.0
        array = array * scale
    array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
    array = np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data}"


def resolve_endpoint_model_key(
    model: str,
    client_config: ResponsesClientConfig,
) -> tuple[str, str, str]:
    config = load_codex_config()
    auth = load_codex_auth()
    endpoint = client_config.responses_url.strip()
    if not endpoint:
        base_url = client_config.responses_base_url.strip()
        if not base_url:
            base_url = str(config.get("model_providers", {}).get("OpenAI", {}).get("base_url", "")).strip()
        if base_url:
            endpoint = responses_endpoint(base_url)
    model = model or str(config.get("model", "")).strip()
    api_key = client_config.api_key.strip() or str(auth.get("OPENAI_API_KEY", "")).strip()
    if not endpoint or not model or not api_key:
        raise RuntimeError("missing Responses endpoint/model/auth")
    return endpoint, model, api_key


def post_responses(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    content: list[dict[str, Any]],
    schema: dict[str, Any],
    schema_name: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    timeout_s: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "store": False,
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "schema": schema,
                "strict": True,
            }
        },
        "max_output_tokens": int(max_output_tokens),
    }
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    return _post_json(endpoint, api_key=api_key, payload=payload, timeout_s=timeout_s)


def post_responses_tools(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    input_items: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_output_tokens: int,
    reasoning_effort: str | None,
    timeout_s: float,
    previous_response_id: str | None = None,
    tool_choice: str | dict[str, Any] = "required",
    parallel_tool_calls: bool | None = None,
    reasoning_summary: str | None = None,
    stream: bool = False,
    stream_event_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    instructions: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "store": False,
        "input": input_items,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_output_tokens": int(max_output_tokens),
    }
    if instructions:
        payload["instructions"] = instructions
    if previous_response_id:
        payload["previous_response_id"] = previous_response_id
    if parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = bool(parallel_tool_calls)
    if reasoning_effort or reasoning_summary:
        reasoning: dict[str, Any] = {}
        if reasoning_effort:
            reasoning["effort"] = reasoning_effort
        if reasoning_summary:
            reasoning["summary"] = reasoning_summary
        payload["reasoning"] = reasoning
    if stream:
        payload["stream"] = True
        return _post_sse(
            endpoint,
            api_key=api_key,
            payload=payload,
            timeout_s=timeout_s,
            stream_event_callback=stream_event_callback,
            cancel_event=cancel_event,
        )
    return _post_json(endpoint, api_key=api_key, payload=payload, timeout_s=timeout_s, cancel_event=cancel_event)


@profiled("planner.api_attempt")
def _post_json(
    endpoint: str,
    *,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    _raise_if_cancelled(cancel_event)
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, timeout_s)) as response:
            with _interrupt_read_on_cancel(response, cancel_event):
                raw = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise _responses_http_exception(exc, cancel_event=cancel_event) from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        _raise_if_cancelled(cancel_event)
        raise ResponsesTransientError(f"Responses connection failed: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError(f"Responses API returned {type(raw).__name__}, expected object")
    return raw


@contextmanager
def _interrupt_read_on_cancel(response: Any, cancel_event: threading.Event | None) -> Iterator[None]:
    """Shut down urllib's socket without waiting for its buffered read lock."""
    if cancel_event is None:
        yield
        return
    _raise_if_cancelled(cancel_event)
    raw_reader = getattr(getattr(response, "fp", None), "raw", None)
    upstream_socket = getattr(raw_reader, "_sock", None)
    watcher_stop = threading.Event()

    def interrupt_on_cancel() -> None:
        while not watcher_stop.wait(0.05):
            if cancel_event.is_set():
                try:
                    if upstream_socket is not None:
                        upstream_socket.shutdown(socket.SHUT_RDWR)
                    else:
                        response.close()
                except (OSError, ValueError):
                    pass
                return

    watcher = threading.Thread(target=interrupt_on_cancel, name="enactive-responses-cancel", daemon=True)
    watcher.start()
    try:
        yield
    except Exception as exc:
        if cancel_event.is_set() and not isinstance(exc, ResponsesCancelledError):
            raise ResponsesCancelledError("Responses request was cancelled") from exc
        raise
    else:
        _raise_if_cancelled(cancel_event)
    finally:
        watcher_stop.set()
        watcher.join(timeout=0.5)


@profiled("planner.api_attempt")
def _post_sse(
    endpoint: str,
    *,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float,
    stream_event_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    _raise_if_cancelled(cancel_event)
    idle_timeout_s = max(1.0, float(timeout_s))
    last_typed_event_at = time.monotonic()
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=idle_timeout_s) as response:
            with _interrupt_read_on_cancel(response, cancel_event):
                content_type = str(response.headers.get("Content-Type", "")).lower()
                if "text/event-stream" not in content_type:
                    raw = response.read()
                    _raise_if_cancelled(cancel_event)
                    return _response_object(raw)

                data_lines: list[str] = []
                for raw_line in response:
                    _raise_if_cancelled(cancel_event)
                    idle_s = time.monotonic() - last_typed_event_at
                    if idle_s >= idle_timeout_s:
                        raise ResponsesTransientError(
                            f"Responses SSE made no typed-event progress for {idle_s:.1f}s"
                        )
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if not line:
                        if data_lines:
                            completed = _consume_responses_sse(
                                "\n".join(data_lines),
                                stream_event_callback=stream_event_callback,
                            )
                            last_typed_event_at = time.monotonic()
                            data_lines.clear()
                            if completed is not None:
                                return completed
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                _raise_if_cancelled(cancel_event)
                if data_lines:
                    completed = _consume_responses_sse(
                        "\n".join(data_lines),
                        stream_event_callback=stream_event_callback,
                    )
                    last_typed_event_at = time.monotonic()
                    if completed is not None:
                        return completed
    except urllib.error.HTTPError as exc:
        raise _responses_http_exception(exc, cancel_event=cancel_event) from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        _raise_if_cancelled(cancel_event)
        raise ResponsesTransientError(f"Responses SSE connection failed: {exc}") from exc
    _raise_if_cancelled(cancel_event)
    raise RuntimeError("Responses SSE stream ended without a terminal event")


def _responses_http_exception(
    exc: urllib.error.HTTPError, *, cancel_event: threading.Event | None = None,
) -> RuntimeError:
    status = int(exc.code)
    reason = str(exc.reason or "HTTP error").strip()
    request_id = _response_header(exc, "x-request-id")
    retry_after_s = _retry_after_seconds(_response_header(exc, "Retry-After"))
    with exc, _interrupt_read_on_cancel(exc.fp, cancel_event):
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - preserve the original HTTP failure
            body = ""
    body = " ".join(body.split())[:1000]
    message = f"Responses HTTP {status} {reason}"
    if body:
        message = f"{message}: {body}"
    metadata = []
    if request_id:
        metadata.append(f"request_id={request_id}")
    if retry_after_s is not None:
        metadata.append(f"retry_after_s={retry_after_s:g}")
    if metadata:
        message = f"{message} ({', '.join(metadata)})"
    if status in {408, 409, 429} or status >= 500:
        return ResponsesTransientError(
            message,
            status_code=status,
            request_id=request_id,
            retry_after_s=retry_after_s,
        )
    return ResponsesRequestError(
        message,
        status_code=status,
        request_id=request_id,
        retry_after_s=retry_after_s,
    )


def _response_header(exc: urllib.error.HTTPError, name: str) -> str:
    headers = getattr(exc, "headers", None)
    if headers is None:
        return ""
    value = headers.get(name, "")
    return " ".join(str(value or "").split())[:256]


def _retry_after_seconds(value: str) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _consume_responses_sse(
    data: str,
    *,
    stream_event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any] | None:
    if not data or data == "[DONE]":
        return None
    event = json.loads(data)
    if not isinstance(event, dict):
        raise TypeError(f"Responses SSE event must be an object, got {type(event).__name__}")
    if stream_event_callback is not None:
        try:
            stream_event_callback(dict(event))
        except ResponsesTransientError:
            raise
        except Exception:  # noqa: BLE001 - progress observers must not abort inference
            pass
    event_type = str(event.get("type") or "")
    if event_type == "response.completed":
        return _response_object(event.get("response"))
    if event_type in {"response.failed", "response.incomplete", "response.cancelled", "error"}:
        detail = event.get("error") or event.get("response") or event
        message = f"Responses SSE terminal event {event_type}: {str(detail)[:1000]}"
        if _is_transient_responses_error(detail):
            raise ResponsesTransientError(message)
        raise RuntimeError(message)
    return None


def _is_transient_responses_error(detail: Any) -> bool:
    if not isinstance(detail, dict):
        return False
    tokens = {str(detail.get(key) or "").strip().lower() for key in ("type", "code", "message")}
    return bool(
        tokens.intersection(
            {
                "connection_error",
                "server_error",
                "stream_read_error",
                "timeout",
                "upstream_error",
            }
        )
    )


def _response_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = json.loads(raw.decode("utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Responses API returned {type(raw).__name__}, expected object")
    return raw


def extract_function_calls(response: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    raw_calls = response.get("tool_calls")
    if isinstance(raw_calls, list):
        for index, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            arguments = item.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            calls.append(
                {
                    "name": str(item.get("name") or ""),
                    "call_id": str(item.get("call_id") or item.get("id") or f"replay_{index}"),
                    "arguments": arguments if isinstance(arguments, dict) else {},
                }
            )
        return calls

    for item in response.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        arguments = item.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        calls.append(
            {
                "name": str(item.get("name") or ""),
                "call_id": str(item.get("call_id") or item.get("id") or ""),
                "arguments": arguments if isinstance(arguments, dict) else {},
            }
        )
    return calls


def extract_responses_json(response: dict[str, Any]) -> dict[str, Any]:
    text = str(response.get("output_text") or "").strip()
    if not text:
        chunks: list[str] = []
        for item in response.get("output", []) or []:
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []) or []:
                if not isinstance(content, dict):
                    continue
                if content.get("type") in {"output_text", "text"} and content.get("text"):
                    chunks.append(str(content.get("text")))
        text = "\n".join(chunks).strip()
    if not text:
        raise ValueError("Responses API returned no output text")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        raw = json.loads(text[start : end + 1])
    if not isinstance(raw, dict):
        raise ValueError(f"Responses JSON must be an object, got {type(raw).__name__}")
    return raw


__all__ = [
    "ResponsesCancelledError",
    "ResponsesClientConfig",
    "ResponsesRequestError",
    "ResponsesTransientError",
    "extract_function_calls",
    "extract_responses_json",
    "image_array_data_url",
    "image_data_url",
    "load_codex_auth",
    "load_codex_config",
    "post_responses",
    "post_responses_tools",
    "resolve_endpoint_model_key",
    "responses_endpoint",
]
