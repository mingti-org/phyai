from __future__ import annotations

from http.client import HTTPResponse
from io import BytesIO
import json
import socket
import threading
import urllib.error

import pytest

from enactive.runtime.inference.common import openai_responses


class _Headers(dict):
    pass


class _Response:
    def __init__(self, lines: list[bytes], *, content_type: str = "text/event-stream") -> None:
        self._lines = lines
        self.headers = _Headers({"Content-Type": content_type})

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)

    def close(self) -> None:
        return None


def _event(payload: dict) -> list[bytes]:
    return [f"data: {json.dumps(payload)}\n".encode(), b"\n"]


def _stream_request(
    monkeypatch,
    lines: list[bytes],
    *,
    stream_event_callback=None,
    timeout_s: float = 600,
) -> tuple[dict, dict]:
    captured: dict = {}

    def urlopen(request, *, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _Response(lines)

    monkeypatch.setattr(openai_responses.urllib.request, "urlopen", urlopen)
    result = openai_responses.post_responses_tools(
        endpoint="https://example.test/v1/responses",
        model="model",
        api_key="secret",
        input_items=[{"role": "user", "content": "act"}],
        tools=[],
        max_output_tokens=128,
        reasoning_effort="xhigh",
        timeout_s=timeout_s,
        parallel_tool_calls=False,
        reasoning_summary="auto",
        stream=True,
        stream_event_callback=stream_event_callback,
        instructions="stable system instructions",
    )
    return result, captured


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://proxy.example", "https://proxy.example/responses"),
        ("https://api.openai.com/v1", "https://api.openai.com/v1/responses"),
        ("https://proxy.example/responses", "https://proxy.example/responses"),
    ],
)
def test_responses_endpoint_treats_base_url_as_an_exact_api_prefix(
    base_url: str,
    expected: str,
) -> None:
    assert openai_responses.responses_endpoint(base_url) == expected


@pytest.mark.parametrize(
    ("base_url", "url", "expected"),
    [
        ("", "https://endpoint.test/custom/responses", "https://endpoint.test/custom/responses"),
        ("https://base.test/v1", "", "https://base.test/v1/responses"),
        ("https://base.test/v1", "https://endpoint.test/responses", "https://endpoint.test/responses"),
    ],
)
def test_explicit_response_connection_does_not_require_local_codex_configuration(monkeypatch, base_url, url, expected):
    monkeypatch.setattr(openai_responses, "load_codex_config", lambda: {})
    monkeypatch.setattr(openai_responses, "load_codex_auth", lambda: {})
    config = openai_responses.ResponsesClientConfig(
        responses_base_url=base_url, responses_url=url, api_key="fixture-key",
    )
    assert openai_responses.resolve_endpoint_model_key("fixture-model", config) == (
        expected, "fixture-model", "fixture-key",
    )


@pytest.mark.parametrize("missing", ["endpoint", "model", "auth"])
def test_response_connection_requires_endpoint_model_and_auth(monkeypatch, missing):
    monkeypatch.setattr(openai_responses, "load_codex_config", lambda: {})
    monkeypatch.setattr(openai_responses, "load_codex_auth", lambda: {})
    config = openai_responses.ResponsesClientConfig(
        responses_url="" if missing == "endpoint" else "https://endpoint.test/responses",
        api_key="" if missing == "auth" else "fixture-key",
    )
    with pytest.raises(RuntimeError, match="missing Responses endpoint/model/auth"):
        openai_responses.resolve_endpoint_model_key("" if missing == "model" else "fixture-model", config)


def test_responses_tools_stream_returns_completed_response(monkeypatch) -> None:
    expected = {
        "id": "resp_123",
        "status": "completed",
        "output": [{"type": "function_call", "name": "move_to"}],
    }
    lines = [
        *_event({"type": "response.created", "response": {"id": "resp_123"}}),
        b": keep-alive\n",
        b"\n",
        *_event({"type": "response.completed", "response": expected}),
    ]

    result, captured = _stream_request(monkeypatch, lines)

    assert result == expected
    assert captured["payload"]["stream"] is True
    assert captured["payload"]["store"] is False
    assert captured["payload"]["parallel_tool_calls"] is False
    assert captured["payload"]["reasoning"]["summary"] == "auto"
    assert captured["payload"]["instructions"] == "stable system instructions"
    assert captured["timeout"] == 600


def test_responses_tools_stream_forwards_typed_events_to_progress_observer(monkeypatch) -> None:
    observed: list[dict] = []
    expected = {
        "id": "resp_123",
        "status": "completed",
        "output": [{"type": "function_call", "name": "move_to"}],
    }
    lines = [
        *_event({"type": "response.reasoning_summary_text.delta", "delta": "先定位"}),
        *_event(
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "name": "move_to"},
            }
        ),
        *_event({"type": "response.function_call_arguments.delta", "delta": '{"xyz":'}),
        *_event({"type": "response.completed", "response": expected}),
    ]

    result, _ = _stream_request(monkeypatch, lines, stream_event_callback=observed.append)

    assert result == expected
    assert [event["type"] for event in observed] == [
        "response.reasoning_summary_text.delta",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.completed",
    ]


def test_responses_tools_stream_has_no_total_wall_clock_deadline(monkeypatch) -> None:
    clock = [100.0]
    expected = {
        "id": "resp_long",
        "status": "completed",
        "output": [{"type": "function_call", "name": "move_to"}],
    }

    def observe(_event_payload: dict) -> None:
        clock[0] += 9.0

    monkeypatch.setattr(openai_responses.time, "monotonic", lambda: clock[0])
    lines = [
        *_event({"type": "response.created", "response": {"id": "resp_long"}}),
        *_event({"type": "response.reasoning_summary_text.delta", "delta": "继续规划"}),
        *_event({"type": "response.output_item.added", "item": {"type": "function_call"}}),
        *_event({"type": "response.completed", "response": expected}),
    ]

    result, _ = _stream_request(
        monkeypatch,
        lines,
        stream_event_callback=observe,
        timeout_s=10.0,
    )

    assert result == expected
    assert clock[0] - 100.0 > 10.0


def test_responses_tools_stream_rejects_keepalive_without_typed_event_progress(monkeypatch) -> None:
    clock = [100.0]

    class _KeepAliveResponse(_Response):
        def __iter__(self):
            for line in self._lines:
                clock[0] += 4.0
                yield line

    monkeypatch.setattr(openai_responses.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        openai_responses.urllib.request,
        "urlopen",
        lambda _request, *, timeout: _KeepAliveResponse([b": keep-alive\n"] * 3),
    )

    with pytest.raises(openai_responses.ResponsesTransientError, match="no typed-event progress for 12.0s"):
        openai_responses.post_responses_tools(
            endpoint="https://example.test/v1/responses",
            model="model",
            api_key="secret",
            input_items=[{"role": "user", "content": "act"}],
            tools=[],
            max_output_tokens=128,
            reasoning_effort="xhigh",
            timeout_s=10.0,
            stream=True,
        )


def test_responses_tools_stream_allows_provider_to_abort_for_retry(monkeypatch) -> None:
    lines = [
        *_event({"type": "response.reasoning_summary_text.delta", "delta": "still planning"}),
        *_event({"type": "response.completed", "response": {"id": "too-late"}}),
    ]

    def abort(_event_payload: dict) -> None:
        raise openai_responses.ResponsesTransientError("protocol stalled")

    with pytest.raises(openai_responses.ResponsesTransientError, match="protocol stalled"):
        _stream_request(monkeypatch, lines, stream_event_callback=abort)


def test_responses_tools_stream_surfaces_terminal_error(monkeypatch) -> None:
    lines = _event({"type": "response.failed", "error": {"message": "upstream failed"}})

    with pytest.raises(RuntimeError, match="response.failed.*upstream failed"):
        _stream_request(monkeypatch, lines)


def test_responses_tools_stream_classifies_stream_read_error_as_transient(
    monkeypatch,
) -> None:
    lines = _event(
        {
            "type": "error",
            "error": {
                "type": "upstream_error",
                "message": "stream_read_error",
                "code": "stream_read_error",
            },
        }
    )

    with pytest.raises(openai_responses.ResponsesTransientError, match="stream_read_error"):
        _stream_request(monkeypatch, lines)


@pytest.mark.parametrize(
    "status, reason",
    [
        (408, "Request Timeout"),
        (409, "Conflict"),
        (429, "Too Many Requests"),
        (502, "Bad Gateway"),
    ],
)
def test_responses_tools_stream_classifies_retryable_http_errors(
    monkeypatch,
    status: int,
    reason: str,
) -> None:
    def urlopen(_request, *, timeout):
        raise urllib.error.HTTPError(
            "https://example.test/v1/responses",
            status,
            reason,
            hdrs=None,
            fp=BytesIO(b'{"error":{"message":"stream_read_error"}}'),
        )

    monkeypatch.setattr(openai_responses.urllib.request, "urlopen", urlopen)

    with pytest.raises(
        openai_responses.ResponsesTransientError,
        match=rf"Responses HTTP {status} {reason}.*stream_read_error",
    ):
        openai_responses.post_responses_tools(
            endpoint="https://example.test/v1/responses",
            model="model",
            api_key="secret",
            input_items=[{"role": "user", "content": "act"}],
            tools=[],
            max_output_tokens=128,
            reasoning_effort="xhigh",
            timeout_s=300.0,
            stream=True,
        )


def test_responses_json_classifies_retryable_http_error(monkeypatch) -> None:
    def urlopen(_request, *, timeout):
        raise urllib.error.HTTPError(
            "https://example.test/v1/responses",
            503,
            "Service Unavailable",
            hdrs=_Headers(
                {
                    "x-request-id": "request-503",
                    "Retry-After": "17",
                }
            ),
            fp=BytesIO(b'{"error":{"message":"overloaded"}}'),
        )

    monkeypatch.setattr(openai_responses.urllib.request, "urlopen", urlopen)

    with pytest.raises(
        openai_responses.ResponsesTransientError,
        match=r"Responses HTTP 503 Service Unavailable.*overloaded.*request-503.*retry_after_s=17",
    ) as caught:
        openai_responses.post_responses(
            endpoint="https://example.test/v1/responses",
            model="model",
            api_key="secret",
            content=[{"type": "input_text", "text": "act"}],
            schema={"type": "object"},
            schema_name="decision",
            max_output_tokens=128,
            reasoning_effort="high",
            timeout_s=300.0,
        )

    assert caught.value.status_code == 503
    assert caught.value.request_id == "request-503"
    assert caught.value.retry_after_s == 17.0


def test_responses_tools_stream_preserves_non_retryable_http_error(monkeypatch) -> None:
    def urlopen(_request, *, timeout):
        raise urllib.error.HTTPError(
            "https://example.test/v1/responses",
            401,
            "Unauthorized",
            hdrs=None,
            fp=BytesIO(b'{"error":{"message":"invalid authentication"}}'),
        )

    monkeypatch.setattr(openai_responses.urllib.request, "urlopen", urlopen)

    with pytest.raises(
        openai_responses.ResponsesRequestError,
        match=r"Responses HTTP 401 Unauthorized.*invalid authentication",
    ):
        openai_responses.post_responses_tools(
            endpoint="https://example.test/v1/responses",
            model="model",
            api_key="secret",
            input_items=[{"role": "user", "content": "act"}],
            tools=[],
            max_output_tokens=128,
            reasoning_effort="xhigh",
            timeout_s=300.0,
            stream=True,
        )


def test_responses_tools_stream_closes_upstream_when_cancelled(monkeypatch) -> None:
    opened = threading.Event()
    closed = threading.Event()
    cancel = threading.Event()

    class _BlockingResponse(_Response):
        def __init__(self) -> None:
            super().__init__([])

        def __enter__(self):
            opened.set()
            return self

        def __iter__(self):
            assert closed.wait(2.0)
            return iter(())

        def close(self) -> None:
            closed.set()

    monkeypatch.setattr(
        openai_responses.urllib.request,
        "urlopen",
        lambda _request, *, timeout: _BlockingResponse(),
    )
    errors: list[Exception] = []

    def request() -> None:
        try:
            openai_responses.post_responses_tools(
                endpoint="https://example.test/v1/responses",
                model="model",
                api_key="secret",
                input_items=[{"role": "user", "content": "act"}],
                tools=[],
                max_output_tokens=128,
                reasoning_effort="xhigh",
                timeout_s=300.0,
                stream=True,
                cancel_event=cancel,
            )
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=request)
    worker.start()
    assert opened.wait(1.0)
    cancel.set()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert closed.is_set()
    assert len(errors) == 1
    assert isinstance(errors[0], openai_responses.ResponsesCancelledError)


@pytest.mark.parametrize("mode", ["json", "sse", "http_error"])
def test_responses_cancellation_interrupts_buffered_http_response(monkeypatch, mode) -> None:
    reading = threading.Event()
    cancel = threading.Event()
    errors = []

    class ObservedSocket(socket.socket):
        headers_received = False

        def recv_into(self, *args, **kwargs):
            if self.headers_received:
                reading.set()
            return super().recv_into(*args, **kwargs)

    def request():
        try:
            openai_responses.post_responses_tools(
                endpoint="https://fixture.test/responses",
                model="model",
                api_key="key",
                input_items=[],
                tools=[],
                max_output_tokens=128,
                reasoning_effort=None,
                timeout_s=5,
                stream=mode == "sse",
                cancel_event=cancel,
            )
        except Exception as exc:
            errors.append(exc)

    reader, peer = socket.socketpair()
    connection = ObservedSocket(fileno=reader.detach())
    with connection, peer:
        connection.settimeout(5)
        content_type = "text/event-stream" if mode == "sse" else "application/json"
        status = "429 Too Many Requests" if mode == "http_error" else "200 OK"
        peer.sendall(f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: 16\r\n\r\n".encode())
        response = HTTPResponse(connection)
        response.begin()
        connection.headers_received = True
        connection.close()

        def urlopen(request, *, timeout):
            if mode == "http_error":
                raise urllib.error.HTTPError(request.full_url, 429, "slow down", response.headers, response)
            return response

        monkeypatch.setattr(openai_responses.urllib.request, "urlopen", urlopen)
        worker = threading.Thread(target=request)
        worker.start()
        try:
            assert reading.wait(2)
            cancel.set()
            worker.join(timeout=1)
            assert not worker.is_alive(), "A cancelled request waited for the peer to finish sending"
            assert len(errors) == 1
            assert isinstance(errors[0], openai_responses.ResponsesCancelledError)
        finally:
            peer.shutdown(socket.SHUT_RDWR)
            worker.join(timeout=5)
            response.close()


def test_retry_owns_transient_backoff_and_exhaustion(monkeypatch):
    calls, delays, retries = [], [], []
    monkeypatch.setattr(openai_responses.time, "sleep", delays.append)

    def request(attempt):
        calls.append(attempt)
        raise openai_responses.ResponsesTransientError("temporary", retry_after_s=3)

    with pytest.raises(openai_responses.ResponsesTransientError, match="temporary"):
        openai_responses.retry_responses(
            request, max_retries=3, base_delay_s=2, max_delay_s=5,
            on_retry=lambda exc, attempt, delay: retries.append((attempt, delay)),
        )
    assert calls == [0, 1, 2, 3]
    assert delays == [3, 4, 5]
    assert retries == [(0, 3), (1, 4), (2, 5)]


def test_retry_does_not_repeat_permanent_errors_or_cancelled_requests(monkeypatch):
    from unittest.mock import Mock

    request = Mock(side_effect=openai_responses.ResponsesRequestError("bad request"))
    with pytest.raises(openai_responses.ResponsesRequestError, match="bad request"):
        openai_responses.retry_responses(request, max_retries=2, base_delay_s=0)
    assert request.call_count == 1
    request.reset_mock(side_effect=True)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(openai_responses.ResponsesCancelledError):
        openai_responses.retry_responses(request, max_retries=2, base_delay_s=0, cancel_event=cancel)
    request.assert_not_called()


def test_retry_cancellation_interrupts_backoff():
    from unittest.mock import Mock

    request = Mock(side_effect=openai_responses.ResponsesTransientError("temporary"))
    cancel = threading.Event()
    with pytest.raises(openai_responses.ResponsesCancelledError):
        openai_responses.retry_responses(
            request, max_retries=2, base_delay_s=60, cancel_event=cancel,
            on_retry=lambda *_: cancel.set(),
        )
    assert request.call_count == 1
