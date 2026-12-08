"""Single canonical HTTP service host for every online policy handler."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from enactive.core.common.policy_protocol import resource_error_kind
from enactive.core.common.profiling import PROFILE_HEADER, PROFILE_ID_HEADER, PROFILE_VERSION, collect, enabled
import uvicorn


_LOGGER = logging.getLogger(__name__)
_PROFILE_SCOPE_KEY = "enactive_act_profile"


class _ProfileActHTTP:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/act":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        incoming = Headers(scope=scope).get(PROFILE_ID_HEADER, "")
        request_id = incoming if re.fullmatch(r"[0-9a-f]{32}", incoming) else uuid.uuid4().hex
        record = {"request_id": request_id, "request_bytes_received": 0, "server_body_receive_ms": 0.0}
        scope[_PROFILE_SCOPE_KEY] = record

        async def measured_receive() -> Message:
            before = time.perf_counter()
            message = await receive()
            if message["type"] == "http.request":
                record["server_body_receive_ms"] += (time.perf_counter() - before) * 1000.0
                record["request_bytes_received"] += len(message.get("body", b""))
            return message

        async def measured_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                now = time.perf_counter()
                record["server_to_headers_ms"] = (now - started) * 1000.0
                returned = record.pop("_handler_returned_at", None)
                if returned is not None:
                    record["response_encode_dispatch_ms"] = (now - returned) * 1000.0
                MutableHeaders(scope=message)[PROFILE_HEADER] = json.dumps(record, separators=(",", ":"))
            await send(message)

        await self.app(scope, measured_receive, measured_send)


async def _invoke(function: Callable[..., Any], *args: Any) -> Any:
    if inspect.iscoroutinefunction(function):
        result = function(*args)
    else:
        result = await asyncio.to_thread(function, *args)
    return await result if inspect.isawaitable(result) else result


def create_policy_app(
    *,
    status: Callable[[], Any],
    reset: Callable[[], Any] | None = None,
    act: Callable[[Request], Any],
    episode_end: Callable[[Request], Any] | None = None,
    policy_context: Callable[[Request], Any] | None = None,
    close: Callable[[], Any] | None = None,
) -> FastAPI:
    """Bind handler capabilities to the repository's canonical HTTP routes."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if close is not None:
                await _invoke(close)

    app = FastAPI(lifespan=lifespan)
    if enabled():
        app.add_middleware(_ProfileActHTTP)

    @app.exception_handler(MemoryError)
    @app.exception_handler(OSError)
    async def allocation_error(_request: Request, exc: Exception):
        kind = resource_error_kind(exc)
        if kind != "cpu_oom":
            raise exc
        return JSONResponse(status_code=500, content={"error_kind": kind,
                            "error": f"{type(exc).__name__}: {exc}"})

    @app.get("/")
    @app.get("/health")
    @app.get("/healthz")
    async def status_route() -> Any:
        return await _invoke(status)

    if reset is not None:

        @app.post("/reset")
        async def reset_route() -> Any:
            return await _invoke(reset)

    @app.post("/act")
    async def act_route(request: Request) -> Any:
        record = request.scope.get(_PROFILE_SCOPE_KEY)
        if record is None:
            return await _invoke(act, request)
        started = time.perf_counter()
        with collect() as events:
            try:
                result = await _invoke(act, request)
            except BaseException as exc:
                _LOGGER.info("PROFILE_HTTP_ERROR %s", json.dumps({
                    "request_id": record["request_id"],
                    "error_type": type(exc).__name__,
                    "server_events": list(events),
                }))
                raise
            finally:
                now = time.perf_counter()
                record["handler_ms"] = (now - started) * 1000.0
                record["_handler_returned_at"] = now
        if isinstance(result, dict):
            return {**result, "_profile": {
                "schema_version": PROFILE_VERSION,
                "request_id": record["request_id"],
                "server_events": list(events),
            }}
        return result

    if episode_end is not None:

        @app.post("/episode_end")
        async def episode_end_route(request: Request) -> Any:
            return await _invoke(episode_end, request)

    if policy_context is not None:

        @app.post("/policy_context")
        async def policy_context_route(request: Request) -> Any:
            return await _invoke(policy_context, request)

    return app


def run_policy_service(app: FastAPI, *, host: str, port: int) -> None:
    uvicorn.run(app, host=host, port=int(port))


__all__ = ["create_policy_app", "run_policy_service"]
