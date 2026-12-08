"""Repository-owned YAML preset resolver for model/data/runtime/accelerate configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from enactive.core.config.yaml_io import read_yaml_mapping


class PresetResolutionError(ValueError):
    """Raised when a preset kind, file, alias, or reference cannot be resolved."""


KIND_ALIASES = {
    "model": "models",
    "models": "models",
    "data": "data",
    "dataset": "data",
    "runtime": "runtime",
    "train": "runtime",
    "accelerate": "accelerate",
    "accel": "accelerate",
    "eval": "eval",
}

CONFIG_DIRS = {
    "models": ("scripts/configs/models",),
    "data": ("scripts/configs/data",),
    "runtime": ("scripts/configs/runtime",),
    "accelerate": ("scripts/configs/runtime/accelerate",),
}


@dataclass(frozen=True)
class ConfigRef:
    kind: str
    name: str
    path: Path
    source: str
    description: str = ""


def normalize_kind(kind: str, *, error_cls: type[Exception] = PresetResolutionError) -> str:
    normalized = KIND_ALIASES.get(kind)
    if not normalized:
        raise error_cls(f"未知配置类型: {kind}")
    return normalized


class PresetResolver:
    error_cls: type[Exception] = PresetResolutionError

    def __init__(self, repo: str | Path) -> None:
        self.repo = Path(repo)
        self.preset_dir = self.repo / "cli" / "presets"

    def load(self, kind: str) -> dict[str, Any]:
        normalized = normalize_kind(kind, error_cls=self.error_cls)
        path = self.preset_dir / f"{normalized}.yaml"
        try:
            data = read_yaml_mapping(path)
        except FileNotFoundError:
            data = {}
        except (ValueError, yaml.YAMLError) as exc:
            raise self.error_cls(f"preset 文件解析失败: {path}: {exc}") from exc
        data.setdefault("entries", {})
        data.setdefault("aliases", {})
        return data

    def list(self, kind: str) -> list[ConfigRef]:
        normalized = normalize_kind(kind, error_cls=self.error_cls)
        data = self.load(normalized)
        result: list[ConfigRef] = []
        for name, entry in sorted((data.get("entries") or {}).items()):
            ref = self._entry_to_ref(normalized, name, entry, source="preset")
            result.append(ref)
        return result

    def aliases_by_path(self, kind: str) -> dict[Path, list[str]]:
        """Group aliases that resolve to registered presets by their physical file."""
        registry = self.load(kind)
        aliases = registry.get("aliases") or {}
        by_path: dict[Path, list[str]] = {}
        for alias in sorted(name for name in aliases if isinstance(name, str)):
            try:
                ref = self._resolve(kind, alias, registry=registry)
            except self.error_cls:
                continue
            if ref.source == "preset":
                by_path.setdefault(ref.path, []).append(alias)
        return by_path

    def resolve(self, kind: str, value: str | Path | None, *, default: str | None = None) -> ConfigRef:
        return self._resolve(kind, value or default)

    def _resolve(
        self, kind: str, value: str | Path | None, *, registry: dict[str, Any] | None = None,
    ) -> ConfigRef:
        normalized = normalize_kind(kind, error_cls=self.error_cls)
        selected = str(value or "").strip()
        if not selected:
            raise self.error_cls(f"缺少 {normalized} 配置名或路径")

        explicit = Path(selected).expanduser()
        if explicit.suffix in {".yaml", ".yml", ".json"} or "/" in selected:
            path = explicit if explicit.is_absolute() else self.repo / explicit
            if path.exists():
                return ConfigRef(normalized, path.stem, path.resolve(), "path")

        data = self.load(normalized) if registry is None else registry
        aliases = data.get("aliases") or {}
        entries = data.get("entries") or {}
        seen: set[str] = set()
        name = selected
        while name in aliases:
            if name in seen:
                raise self.error_cls(f"preset alias 存在循环: {selected}")
            seen.add(name)
            name = str(aliases[name])
        if name in entries:
            ref = self._entry_to_ref(normalized, name, entries[name], source="preset")
            return ConfigRef(
                normalized,
                selected,
                ref.path,
                "preset",
                ref.description,
            )

        path = self._resolve_from_config_dirs(normalized, selected)
        if path is not None:
            return ConfigRef(normalized, selected, path.resolve(), "config-dir")
        raise self.error_cls(f"找不到 {normalized} 配置 preset 或文件: {selected}")

    def _entry_to_ref(self, kind: str, name: str, entry: object, *, source: str) -> ConfigRef:
        if isinstance(entry, str):
            raw_path = entry
            description = ""
        elif isinstance(entry, dict):
            raw_path = str(entry.get("path") or "")
            description = str(entry.get("description") or "")
        else:
            raise self.error_cls(f"preset {kind}.{name} 格式错误")
        if not raw_path:
            raise self.error_cls(f"preset {kind}.{name} 缺少 path")
        path = Path(raw_path)
        if not path.is_absolute():
            path = self.repo / path
        if not path.exists():
            raise self.error_cls(f"preset {kind}.{name} 指向不存在的文件: {path}")
        return ConfigRef(kind, name, path.resolve(), source, description)

    def _resolve_from_config_dirs(self, kind: str, value: str) -> Path | None:
        candidates = [value]
        if not value.endswith((".yaml", ".yml", ".json")):
            candidates.extend([f"{value}.yaml", f"{value}.yml"])
        for directory in CONFIG_DIRS.get(kind, ()):
            root = self.repo / directory
            for candidate in candidates:
                path = root / candidate
                if path.exists():
                    return path
            matches = [p for p in root.glob("*.yaml") if p.stem == value]
            if len(matches) == 1:
                return matches[0]
        return None
