"""Declarative plugin registry for lazy robot/simulator adapter instantiation (L5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Tuple

from src.contracts.profiles import EnvProfile
from src.contracts.robot import RobotAdapter

AdapterFactory = Callable[[EnvProfile, Dict[str, Any]], RobotAdapter]


@dataclass(frozen=True)
class AdapterPluginSpec:
    """Declarative metadata for one registered RobotAdapter backend."""

    kind: str
    factory: AdapterFactory
    description: str = ""
    cli_flags: Tuple[str, ...] = ()
    default_env_profile: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


_PLUGINS: Dict[str, AdapterPluginSpec] = {}


def register_adapter(
    kind: str,
    factory: AdapterFactory,
    *,
    description: str = "",
    cli_flags: Tuple[str, ...] = (),
    default_env_profile: str = "",
) -> None:
    key = str(kind).strip()
    _PLUGINS[key] = AdapterPluginSpec(
        kind=key,
        factory=factory,
        description=description,
        cli_flags=cli_flags,
        default_env_profile=default_env_profile,
    )


def available_adapters() -> List[str]:
    return sorted(_PLUGINS)


def get_adapter_spec(kind: str) -> AdapterPluginSpec:
    key = str(kind).strip()
    spec = _PLUGINS.get(key)
    if spec is None:
        raise ValueError(
            f"Unknown adapter kind {key!r}; available: {', '.join(available_adapters())}"
        )
    return spec


def _build_libero(profile: EnvProfile, kwargs: Dict[str, Any]) -> RobotAdapter:
    from adapters.libero.adapter import LiberoAdapter

    return LiberoAdapter(**kwargs)


def _build_spacesim_workbench(
    profile: EnvProfile, kwargs: Dict[str, Any]
) -> RobotAdapter:
    from adapters.spacesim.config import SpaceSimConfig
    from adapters.spacesim.workbench_adapter import SpaceSimWorkbenchAdapter

    client = kwargs.pop("client", None)
    cfg = kwargs.pop("config", None) or SpaceSimConfig.for_single_workbench(**kwargs)
    return SpaceSimWorkbenchAdapter(config=cfg, client=client, env_profile=profile)


def _build_spacesim_dual(profile: EnvProfile, kwargs: Dict[str, Any]) -> RobotAdapter:
    from adapters.spacesim.config import SpaceSimConfig
    from adapters.spacesim.dual_floating_adapter import SpaceSimDualFloatingAdapter

    client = kwargs.pop("client", None)
    cfg = kwargs.pop("config", None) or SpaceSimConfig.for_dual_floating(**kwargs)
    return SpaceSimDualFloatingAdapter(config=cfg, client=client, env_profile=profile)


def _build_spacesim_capture_service(
    profile: EnvProfile, kwargs: Dict[str, Any]
) -> RobotAdapter:
    from adapters.spacesim.capture_service_adapter import SpaceSimCaptureServiceAdapter
    from adapters.spacesim.config import SpaceSimConfig

    client = kwargs.pop("client", None)
    cfg = kwargs.pop("config", None) or SpaceSimConfig.for_capture_service(**kwargs)
    return SpaceSimCaptureServiceAdapter(config=cfg, client=client, env_profile=profile)


def _build_xarm6(profile: EnvProfile, kwargs: Dict[str, Any]) -> RobotAdapter:
    from adapters.xarm6.adapter import XArm6Adapter

    return XArm6Adapter(**kwargs)


register_adapter(
    "libero",
    _build_libero,
    description="LIBERO / robosuite single-arm tabletop Panda",
    cli_flags=("--suite", "--task", "--seed"),
    default_env_profile="libero",
)
register_adapter(
    "spacesim_workbench",
    _build_spacesim_workbench,
    description="SpaceSim Scene 1 7D single-arm satellite workbench",
    cli_flags=(
        "--spacesim-url",
        "--layout-pool-path",
        "--layout-id",
        "--policy-evaluation-task",
    ),
    default_env_profile="spacesim_single_workbench",
)
register_adapter(
    "spacesim_dual",
    _build_spacesim_dual,
    description="SpaceSim 14D dual-arm free-floating capture",
    cli_flags=("--spacesim-url", "--template-id", "--source-episode-id"),
    default_env_profile="spacesim_dual_floating",
)
register_adapter(
    "spacesim_capture_service",
    _build_spacesim_capture_service,
    description="SpaceSim Scene 2/3 15D heterogeneous dual-arm capture and servicing",
    cli_flags=("--spacesim-url", "--policy-evaluation-task", "--gripper-variant"),
    default_env_profile="spacesim_capture_service",
)
register_adapter(
    "xarm6",
    _build_xarm6,
    description="Real xArm6 HTTP bridge tabletop robot",
    cli_flags=("--xarm-url", "--xarm-token", "--rig"),
    default_env_profile="xarm6",
)


def build_adapter(profile: EnvProfile, **kwargs: Any) -> RobotAdapter:
    spec = get_adapter_spec(profile.adapter)
    return spec.factory(profile, dict(kwargs))
