"""AGX Cobot environment, gateway and isolated ROS worker."""

from typing import Any

__all__ = [
    "AGX_COBOT_ACTION_DIM",
    "AGX_COBOT_CAMERA_VIEWS",
    "AGX_COBOT_CONFIG_SCHEMA",
    "AGX_COBOT_DEFAULT_CONFIG",
    "AGX_COBOT_DEFAULT_INSTRUCTION",
    "AgxCobotConfig",
    "AgxCobotSimulatorClient",
    "build_agx_cobot_reset_path",
    "build_simulator_client",
    "load_agx_cobot_config",
    "validate_agx_cobot_action_response",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from . import client

    return getattr(client, name)
