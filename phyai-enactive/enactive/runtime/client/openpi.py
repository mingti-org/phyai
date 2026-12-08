"""OpenPI websocket protocol bridge for stateless canonical policy requests."""

from __future__ import annotations

import argparse
import asyncio
import functools
import http
import logging
import time
import traceback
from typing import Any, Callable

import msgpack
import numpy as np
import websockets
import websockets.asyncio.server as websocket_server
import websockets.frames

from enactive.runtime.client.policy import EnactiveServerClient
from enactive.runtime.simulator.canonical import CANONICAL_OBSERVATION_PROTOCOL
from enactive.runtime.simulator.continuous import JOINT_EXECUTION_SEMANTICS, canonical_continuous_client_capabilities


logger = logging.getLogger(__name__)


def _pack_numpy(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported NumPy dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_numpy(value: dict[bytes, Any]) -> Any:
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


OpenPIPacker = functools.partial(msgpack.Packer, default=_pack_numpy)
pack_openpi = functools.partial(msgpack.packb, default=_pack_numpy)
unpack_openpi = functools.partial(msgpack.unpackb, object_hook=_unpack_numpy)


def libero_openpi_to_canonical(request: dict[str, Any]) -> dict[str, Any]:
    """Map the official LIBERO runner payload to the shared client contract."""

    required = (
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    )
    missing = [key for key in required if key not in request]
    if missing:
        raise ValueError(f"LIBERO client request is missing fields: {missing}")
    state = np.asarray(request["observation/state"], dtype=np.float32).reshape(-1)
    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError(f"LIBERO observation/state must be finite shape (8,), got {state.shape}")
    base = np.asarray(request["observation/image"])
    wrist = np.asarray(request["observation/wrist_image"])
    return {
        "observation": {
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "request_scope": "stateless",
            "client_capabilities": canonical_continuous_client_capabilities(
                execution_semantics=(JOINT_EXECUTION_SEMANTICS,),
            ),
            "backend": "mujoco",
            "rgb": base,
            "rgb_views": {"base": base, "left_wrist": wrist},
            "proprio_state": state,
            "state_xyzyaw": np.zeros(4, dtype=np.float32),
            "instruction": str(request["prompt"]),
            "task_type": "libero",
        }
    }


def droid_openpi_to_canonical(request: dict[str, Any]) -> dict[str, Any]:
    """Map the sim-evals DROID payload to the shared client contract."""

    required = (
        "observation/exterior_image_1_left",
        "observation/wrist_image_left",
        "observation/joint_position",
        "observation/gripper_position",
        "prompt",
    )
    missing = [key for key in required if key not in request]
    if missing:
        raise ValueError(f"DROID client request is missing fields: {missing}")
    joint = np.asarray(request["observation/joint_position"], dtype=np.float32).reshape(-1)[:7]
    gripper = np.asarray(request["observation/gripper_position"], dtype=np.float32).reshape(-1)[:1]
    if joint.shape != (7,) or gripper.shape != (1,) or not np.all(np.isfinite(np.r_[joint, gripper])):
        raise ValueError("DROID joint/gripper state must contain 8 finite values")
    base = np.asarray(request["observation/exterior_image_1_left"])
    wrist = np.asarray(request["observation/wrist_image_left"])
    views = {"base": base, "left_wrist": wrist}
    secondary = request.get("observation/exterior_image_2_left")
    if secondary is not None:
        views["secondary"] = np.asarray(secondary)
    return {
        "observation": {
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "request_scope": "stateless",
            "client_capabilities": canonical_continuous_client_capabilities(
                execution_semantics=(JOINT_EXECUTION_SEMANTICS,),
            ),
            "backend": "isaac",
            "rgb": base,
            "rgb_views": views,
            "proprio_state": np.concatenate((joint, gripper)),
            "state_xyzyaw": np.zeros(4, dtype=np.float32),
            "instruction": str(request["prompt"]),
            "task_type": "droid",
        }
    }


def canonical_to_openpi(response: dict[str, Any]) -> dict[str, Any]:
    if response.get("execution_semantics") != JOINT_EXECUTION_SEMANTICS:
        raise ValueError(
            "LIBERO client bridge requires joint action semantics, got "
            f"{response.get('execution_semantics')!r}"
        )
    actions = np.asarray(response.get("continuous_action"), dtype=np.float32)
    expected = (int(response.get("action_horizon", 0)), int(response.get("valid_action_dim", 0)))
    if actions.ndim != 2 or actions.shape != expected or not np.all(np.isfinite(actions)):
        raise ValueError(f"Canonical joint action shape mismatch: expected {expected}, got {actions.shape}")
    return {"actions": np.ascontiguousarray(actions)}


class HttpPolicyClient:
    """Forward one official OpenPI request to the canonical HTTP policy server."""

    def __init__(
        self,
        server_url: str,
        *,
        request_mapper: Callable[[dict[str, Any]], dict[str, Any]] = libero_openpi_to_canonical,
        timeout: float = 120.0,
    ) -> None:
        self.request_mapper = request_mapper
        self.client = EnactiveServerClient(str(server_url), timeout=float(timeout))

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        payload = self.request_mapper(observation)
        return canonical_to_openpi(self.client.act(payload["observation"]))



class OpenPIWebsocketBridge:
    """Protocol-only bridge; model loading remains in the HTTP policy server."""

    def __init__(
        self,
        forward: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.forward = forward
        self.host = host
        self.port = int(port)
        self.metadata = dict(metadata or {"policy": "enactive", "bridge": "openpi"})

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        async with websocket_server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            logger.info("OpenPI client bridge listening on %s:%d", self.host, self.port)
            await server.serve_forever()

    async def _handler(self, websocket: websocket_server.ServerConnection) -> None:
        packer = OpenPIPacker()
        await websocket.send(packer.pack(self.metadata))
        previous_total_time = None
        while True:
            try:
                start = time.monotonic()
                message = await websocket.recv()
                if isinstance(message, str):
                    raise TypeError("OpenPI policy requests must be msgpack bytes")
                observation = unpack_openpi(message)
                if not isinstance(observation, dict):
                    raise TypeError("OpenPI policy request must decode to a dict")
                infer_start = time.monotonic()
                response = await asyncio.to_thread(self.forward, observation)
                infer_time = time.monotonic() - infer_start
                response["server_timing"] = {"infer_ms": infer_time * 1000.0}
                if previous_total_time is not None:
                    response["server_timing"]["prev_total_ms"] = previous_total_time * 1000.0
                await websocket.send(packer.pack(response))
                previous_total_time = time.monotonic() - start
            except websockets.ConnectionClosed:
                return
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal bridge error. Traceback included in previous frame.",
                )
                raise


def _health_check(
    connection: websocket_server.ServerConnection,
    request: websocket_server.Request,
) -> websocket_server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--profile", choices=("libero", "droid"), required=True)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    mapper = {
        "libero": libero_openpi_to_canonical,
        "droid": droid_openpi_to_canonical,
    }[args.profile]
    client = HttpPolicyClient(args.server_url, request_mapper=mapper, timeout=args.timeout)
    OpenPIWebsocketBridge(
        client.infer,
        host=args.host,
        port=args.port,
        metadata={"policy": "enactive", "bridge": "openpi", "profile": args.profile},
    ).serve_forever()


if __name__ == "__main__":
    main()


__all__ = [
    "HttpPolicyClient",
    "OpenPIPacker",
    "OpenPIWebsocketBridge",
    "canonical_to_openpi",
    "droid_openpi_to_canonical",
    "libero_openpi_to_canonical",
    "pack_openpi",
    "unpack_openpi",
]
