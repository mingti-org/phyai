"""RoboTwin backend using the shared manipulation client lifecycle."""
from typing import Any

from .manipulation import ManipulationSimulatorClient, build_profile_client
from .robotwin_profile import build_robotwin_environment_profile


def build_simulator_client(**options: Any) -> ManipulationSimulatorClient:
    return build_profile_client(
        name="robotwin", profile_builders={"robotwin": build_robotwin_environment_profile},
        **{**options, "env_profile": "robotwin"},
    )
