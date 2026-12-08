"""Keep one native Habitat environment and its renderer in a dedicated process."""

from __future__ import annotations

import argparse
import logging
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from enactive.runtime.simulator.habitat import HabitatSimulatorClient


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc-fd", type=int, required=True)
    args = parser.parse_args()
    with Connection(args.rpc_fd) as connection:
        _serve(connection)


def _serve(connection: Connection) -> None:
    from enactive.runtime.simulator.habitat import HabitatSimulatorClient

    client = None
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            try:
                command = request["command"]
                if command == "initialize" and client is None:
                    client = HabitatSimulatorClient(**request["options"])
                    response = {"ok": True}
                elif client is None:
                    raise RuntimeError("Habitat slot must be initialized first")
                else:
                    response = _execute(client, request)
            except Exception as exc:
                logger.exception("Habitat slot request failed")
                response = {"error": str(exc)}
            connection.send(response)
    finally:
        if client is not None:
            client.close()


def _execute(client: HabitatSimulatorClient, request: dict[str, Any]) -> dict[str, Any]:
    match request["command"]:
        case "episodes":
            return {"episodes": client.episodes()}
        case "reset":
            client.reset(request["episode"])
            return {"ok": True}
        case "observation":
            return {"observation": client.get_observation()}
        case "actions":
            client.apply_actions(request["result"])
            return {"done": client.is_done()}
        case "done":
            return {"done": client.is_done()}
        case "metrics":
            return {"metrics": client.metrics()}
        case command:
            raise ValueError(f"Unknown Habitat slot command: {command!r}")


if __name__ == "__main__":
    main()
