"""Simulator adapter interfaces.

This package is the simulator-facing public namespace for inference,
evaluation, and DAgger collection.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import SimulatorAdapter, SimulatorClient


_SIMULATOR_ADAPTERS = {
    "canonical": "enactive.runtime.simulator.canonical:CanonicalAdapter",
    "go2": "enactive.runtime.simulator.go2:Go2Adapter",
    "habitat": "enactive.runtime.simulator.habitat:HabitatAdapter",
    "mujoco": "enactive.runtime.simulator.mujoco.client:MuJoCoAdapter",
    "ue": "enactive.runtime.simulator.ue:UEAdapter",
}

_SIMULATOR_CLIENT_BUILDERS = {
    "behavior": "enactive.runtime.simulator.behavior.client:build_simulator_client",
    "robotwin": "enactive.runtime.simulator.robotwin:build_simulator_client",
    "spacesim": "enactive.runtime.simulator.spacesim:build_simulator_client",
    "agx_cobot": "enactive.runtime.simulator.agx_cobot.client:build_simulator_client",
    "arx": "enactive.runtime.simulator.arx:build_simulator_client",
    "evtbench": "enactive.runtime.simulator.evtbench:build_simulator_client",
    "go2": "enactive.runtime.simulator.go2:build_simulator_client",
    "habitat": "enactive.runtime.simulator.habitat:build_simulator_client",
    "hm3d": "enactive.runtime.simulator.hm3d:build_simulator_client",
    "ovon": "enactive.runtime.simulator.ovon:build_simulator_client",
    "mujoco": "enactive.runtime.simulator.mujoco.client:build_simulator_client",
    "ue": "enactive.runtime.simulator.ue:build_simulator_client",
}

_LAZY_EXPORTS = {
    **{name: f"enactive.runtime.simulator.base:{name}" for name in (
        "EpisodeSpec", "ResetDecision", "SimulatorActionPlan", "SimulatorAdapter",
        "SimulatorClient", "SimulatorClientCapabilities", "SimulatorObservation",
    )},
    "AgxCobotSimulatorClient": "enactive.runtime.simulator.agx_cobot.client:AgxCobotSimulatorClient",
    "ArxSimulatorClient": "enactive.runtime.simulator.arx:ArxSimulatorClient",
    "EVTBenchSimulatorClient": "enactive.runtime.simulator.evtbench:EVTBenchSimulatorClient",
    "Go2Adapter": "enactive.runtime.simulator.go2:Go2Adapter",
    "Go2SimulatorClient": "enactive.runtime.simulator.go2:Go2SimulatorClient",
    "HabitatAdapter": "enactive.runtime.simulator.habitat:HabitatAdapter",
    "HabitatSimulatorClient": "enactive.runtime.simulator.habitat:HabitatSimulatorClient",
    "HM3DSimulatorClient": "enactive.runtime.simulator.hm3d:HM3DSimulatorClient",
    "OVONSimulatorClient": "enactive.runtime.simulator.ovon:OVONSimulatorClient",
    "MuJoCoAdapter": "enactive.runtime.simulator.mujoco.client:MuJoCoAdapter",
    "ManipulationSimulatorClient": "enactive.runtime.simulator.manipulation:ManipulationSimulatorClient",
    "UEAdapter": "enactive.runtime.simulator.ue:UEAdapter",
    "UESimulatorClient": "enactive.runtime.simulator.ue:UESimulatorClient",
}


def _load_symbol(target: str) -> Any:
    module_name, symbol_name = target.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _load_adapter(name: str) -> type:
    target = _SIMULATOR_ADAPTERS.get(name)
    if target is None:
        raise ValueError(
            f"Unknown simulator adapter: {name!r}. Available: {', '.join(sorted(_SIMULATOR_ADAPTERS))}"
        )
    return _load_symbol(target)


def create_simulator_adapter(
    name: str,
    *,
    debug_dir_fallback: Path,
) -> SimulatorAdapter:
    """Build a simulator adapter from the shared registry."""
    normalized = (name or "").strip().lower()
    adapter = _load_adapter(normalized)(debug_dir_fallback=debug_dir_fallback)
    positive_yaw_action = getattr(adapter, "positive_yaw_action", None)
    if positive_yaw_action is not None and not isinstance(positive_yaw_action, int):
        # A silent default would mirror DAgger turn labels for any sim whose
        # convention differs — fail at startup instead.
        raise ValueError(
            f"Simulator adapter {normalized!r} positive_yaw_action must be int or None."
        )
    action_transport = getattr(adapter, "action_transport", None)
    if action_transport not in {"discrete", "chunk"}:
        raise ValueError(
            f"Simulator adapter {normalized!r} must declare action_transport as "
            "'discrete' or 'chunk'."
        )
    if bool(adapter.discretizes) != (action_transport == "discrete"):
        raise ValueError(
            f"Simulator adapter {normalized!r} has inconsistent discretizes/action_transport capabilities."
        )
    supported_action_transports = tuple(
        str(item).strip().lower()
        for item in getattr(adapter, "supported_action_transports", (action_transport,))
    )
    if not supported_action_transports or any(
        item not in {"discrete", "chunk"} for item in supported_action_transports
    ):
        raise ValueError(
            f"Simulator adapter {normalized!r} must declare supported_action_transports "
            "using only 'discrete' and 'chunk'."
        )
    if action_transport not in supported_action_transports:
        raise ValueError(
            f"Simulator adapter {normalized!r} default action_transport={action_transport!r} "
            f"is not supported by {supported_action_transports!r}."
        )
    if not isinstance(getattr(adapter, "supports_oracle_goal", None), bool):
        raise ValueError(
            f"Simulator adapter {normalized!r} must declare supports_oracle_goal (bool)."
        )
    return adapter


SIMULATOR_CLIENTS = tuple(sorted(_SIMULATOR_CLIENT_BUILDERS))


def create_simulator_client(
    name: str, *, max_act_calls: int | None = None, **kwargs: Any,
) -> SimulatorClient:
    """Build the client-side simulator driver used by live/deploy entrypoints."""

    normalized = (name or "").strip().lower()
    target = _SIMULATOR_CLIENT_BUILDERS.get(normalized)
    if target is None:
        raise ValueError(f"Unknown simulator client: {name!r}. Available: {', '.join(SIMULATOR_CLIENTS)}")
    if max_act_calls is not None:
        from enactive.core.common.json_utils import require_positive_int

        kwargs["max_act_calls"] = require_positive_int(max_act_calls, field="--max-act-calls")
    return _load_symbol(target)(**kwargs)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    return _load_symbol(target)


__all__ = [
    "AgxCobotSimulatorClient",
    "ArxSimulatorClient",
    "EVTBenchSimulatorClient",
    "Go2Adapter",
    "Go2SimulatorClient",
    "HabitatAdapter",
    "HabitatSimulatorClient",
    "MuJoCoAdapter",
    "ManipulationSimulatorClient",
    "EpisodeSpec",
    "ResetDecision",
    "SimulatorActionPlan",
    "SimulatorAdapter",
    "SimulatorClient",
    "SimulatorClientCapabilities",
    "SimulatorObservation",
    "SIMULATOR_CLIENTS",
    "UEAdapter",
    "UESimulatorClient",
    "create_simulator_adapter",
    "create_simulator_client",
]
