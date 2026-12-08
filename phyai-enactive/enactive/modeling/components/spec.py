from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


COMPONENT_CONFIG_SCOPES = frozenset({"family", "model", "runtime"})


@dataclass(frozen=True)
class ComponentSpec:
    """Serializable description of one composable Enactive component.

    ``ComponentSpec`` is metadata only: enumerating a model stack must never
    download weights or construct torch modules. Runtime modules remain owned
    by their model/component packages.
    """

    kind: str
    name: str
    summary: str
    status: str = "stable"
    aliases: tuple[str, ...] = ()
    compatible_model_modes: frozenset[str] = field(default_factory=frozenset)
    requires: frozenset[str] = field(default_factory=frozenset)
    provides: frozenset[str] = field(default_factory=frozenset)
    config_scope: str = "model"
    config_key: str | None = None
    config_value: Any = None
    properties: tuple[tuple[str, Any], ...] = ()
    source: str | None = None

    def __post_init__(self) -> None:
        if self.config_scope not in COMPONENT_CONFIG_SCOPES:
            raise ValueError(
                f"Unknown component config_scope={self.config_scope!r}; "
                f"expected one of {sorted(COMPONENT_CONFIG_SCOPES)}"
            )

    @property
    def id(self) -> str:
        return f"{self.kind}:{self.name}"

    def property_dict(self) -> dict[str, Any]:
        return dict(self.properties)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "summary": self.summary,
            "status": self.status,
            "aliases": list(self.aliases),
            "compatible_model_modes": sorted(self.compatible_model_modes),
            "requires": sorted(self.requires),
            "provides": sorted(self.provides),
            "config_scope": self.config_scope,
            "config_key": self.config_key,
            "config_value": self.config_value,
            "properties": self.property_dict(),
            "source": self.source,
        }
