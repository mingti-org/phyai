#!/usr/bin/env python3
"""Serve the local AGX Cobot gateway required by the RLinf Stage 2 environment."""

from __future__ import annotations

import argparse
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from enactive.runtime.simulator.agx_cobot.client import AGX_COBOT_DEFAULT_CONFIG
from enactive.runtime.simulator.agx_cobot.gateway import (
    AgxCobotRltGateway,
    GatewayConflictError,
)


def _read_json(request: BaseHTTPRequestHandler) -> dict[str, Any]:
    size = int(request.headers.get("Content-Length", "0"))
    if size <= 0:
        return {}
    payload = json.loads(request.rfile.read(size))
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def _write_json(request: BaseHTTPRequestHandler, status: HTTPStatus, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request.send_response(status)
    request.send_header("Content-Type", "application/json; charset=utf-8")
    request.send_header("Content-Length", str(len(data)))
    request.end_headers()
    try:
        request.wfile.write(data)
    except BrokenPipeError:
        pass


def _write_npz(request: BaseHTTPRequestHandler, values: dict[str, Any]) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **values)
    data = buffer.getvalue()
    request.send_response(HTTPStatus.OK)
    request.send_header("Content-Type", "application/octet-stream")
    request.send_header("Content-Length", str(len(data)))
    request.end_headers()
    try:
        request.wfile.write(data)
    except BrokenPipeError:
        pass


def _handler(gateway: AgxCobotRltGateway) -> type[BaseHTTPRequestHandler]:
    class GatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler contract
            try:
                gateway.touch_session(self.headers.get("X-Enactive-Session", ""))
                if self.path == "/v1/health":
                    _write_json(self, HTTPStatus.OK, {"ok": True, "motion_enabled": gateway.motion_enabled, **gateway.contract_identity})
                elif self.path == "/v1/observation":
                    gateway.authorize_session(self.headers.get("X-Enactive-Session", ""))
                    _write_npz(self, gateway.observation())
                elif self.path == "/v1/control":
                    gateway.authorize_session(self.headers.get("X-Enactive-Session", ""))
                    _write_json(self, HTTPStatus.OK, gateway.control_snapshot())
                elif self.path == "/v1/frames":
                    _write_npz(self, gateway.frames())
                elif self.path == "/v1/status":
                    _write_json(self, HTTPStatus.OK, gateway.status())
                else:
                    _write_json(self, HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            except Exception as exc:  # noqa: BLE001 - translate hardware errors to HTTP
                _write_json(self, HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler contract
            try:
                body = _read_json(self)
                if self.path == "/v1/session/claim":
                    result = gateway.claim_session(str(body.get("owner", "")))
                    _write_json(self, HTTPStatus.OK, result)
                    return
                gateway.authorize_session(self.headers.get("X-Enactive-Session", ""))
                if self.path == "/v1/session/release":
                    result = gateway.release_session(str(body.get("owner", "")))
                    _write_json(self, HTTPStatus.OK, result)
                elif self.path == "/v1/episode/start":
                    status = gateway.status()
                    if (int(body["expected_episode_id"]) != status["episode_id"]
                            and body.get("request_id") != status["start_request_id"]):
                        raise GatewayConflictError("stale start episode")
                    result = gateway.start_episode(
                        str(body.get("request_id") or ""),
                        str(body.get("enable_confirmation_id") or "") or None,
                    )
                    _write_json(self, HTTPStatus.ACCEPTED, {"ok": True, **result})
                elif self.path == "/v1/reset":
                    _write_json(self, HTTPStatus.ACCEPTED, gateway.reset_to_startup(str(body.get("request_id", ""))))
                elif self.path == "/v1/reset/target":
                    _write_json(self, HTTPStatus.OK, gateway.restore_reset_target(body["target"]))
                elif self.path == "/v1/hold":
                    _write_json(self, HTTPStatus.OK, gateway.hold_and_revoke())
                elif self.path == "/v1/motion/confirm_enabled":
                    result = gateway.confirm_enabled(
                        str(body.get("request_id") or "")
                    )
                    _write_json(self, HTTPStatus.OK, {"ok": True, **result})
                elif self.path == "/v1/event":
                    result = gateway.mark_event(
                        body["event_type"],
                        body.get("event_id"),
                        body.get("failure_reason", ""),
                        episode_id=int(body["episode_id"]),
                    )
                    _write_json(self, HTTPStatus.OK, result)
                elif self.path == "/v1/action":
                    result = gateway.apply_action(
                        body.get("action"), episode_id=int(body["episode_id"]),
                        request_id=str(body.get("request_id", "")))
                    _write_json(
                        self,
                        HTTPStatus.OK,
                        {
                            "accepted": bool(result["accepted"]),
                            "motion_enabled": bool(result["motion_enabled"]),
                            "executed_steps": int(result.get("executed_steps", 0)),
                            "executed_action": result.get("executed_action"),
                            "executed_target": result.get("executed_target"),
                            "episode_id": result["episode_id"],
                            "request_id": result["request_id"],
                            "paused": bool(result.get("paused", False)),
                            "pause_reason": result.get("pause_reason", ""),
                            "forward_evidence": result.get("forward_evidence", []),
                            "control": result.get("control"),
                            "hardware_ack": result.get("hardware_ack", False),
                            "published_commands": int(result.get("published_commands", 0)),
                        },
                    )
                else:
                    _write_json(self, HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            except GatewayConflictError as exc:
                _write_json(self, HTTPStatus.CONFLICT, {"error": str(exc)})
            except (KeyError, TypeError, ValueError) as exc:
                _write_json(self, HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - translate hardware errors to HTTP
                _write_json(self, HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})

    return GatewayHandler


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(AGX_COBOT_DEFAULT_CONFIG),
        help="AGX Cobot robot YAML; defaults to the standard dual-arm RLinf profile.",
    )
    parser.add_argument("--calibration", required=True, help="master_to_puppet_report.json path.")
    parser.add_argument("--host", default="127.0.0.1", help="Listener host; keep loopback when using SSH forwarding.")
    parser.add_argument("--port", type=int, default=18081, help="Listener port.")
    parser.add_argument(
        "--enable-motion",
        action="store_true",
        help="Allow calibrated dual-arm actions after an operator starts this process.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    gateway = AgxCobotRltGateway(
        config_path=Path(args.config),
        calibration_path=Path(args.calibration),
        motion_enabled=bool(args.enable_motion),
    )
    server = ThreadingHTTPServer((args.host, args.port), _handler(gateway))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
