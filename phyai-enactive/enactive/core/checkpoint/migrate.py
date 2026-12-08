"""One-time migrations for checkpoint metadata namespaces."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.hygiene import _RETIRED_MODEL_IDENTITIES


# Kept in this isolated migration module on purpose. Runtime checkpoint
# readers must never fall back to this retired key.
_LEGACY_MODEL_KEY = "model_mode"
_MODEL_TYPE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
# Historical identities belong only to this offline migration, never to loaders.
_LEGACY_IDENTITIES = {
    "pi": ("layerwise", "action_flow"),
    "cosmos3": ("layerwise", "video_action_flow"),
    "dreamzero": ("generator", None),
    "layer_conditioned": ("layerwise", None),
    "conditioned_action": ("conditioned", None),
    "generator_owned": ("generator", None),
}
_CANONICAL_MODEL_TYPES = frozenset(
    {"layerwise", "conditioned", "generator", "understander", "tiny"}
)
_MANIFEST_FILENAME = "checkpoint_manifest.json"


@dataclass(frozen=True)
class ModelTypeMigration:
    """Result for one checkpoint ``config.json`` migration candidate."""

    path: Path
    changed: bool
    model_type: str | None
    legacy_value: str | None
    generator_core: str | None = None
    updated_files: tuple[Path, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "changed": self.changed,
            "model_type": self.model_type,
            "legacy_value": self.legacy_value,
            "generator_core": self.generator_core,
            "updated_files": [str(path) for path in self.updated_files],
        }


def _normalize(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized or None


def reject_unsupported_legacy_identity(payload: dict[str, Any], *, path: Path) -> None:
    for field in ("model_type", _LEGACY_MODEL_KEY, "model_family"):
        value = _normalize(payload.get(field))
        if value in _RETIRED_MODEL_IDENTITIES and value not in _LEGACY_IDENTITIES:
            raise ValueError(f"Cannot migrate {path}: unsupported retired {field}={value!r}")


def _read_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read checkpoint metadata: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint metadata must contain an object: {path}")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def migrate_model_identity(value: str, core: str | None, *, path: Path) -> tuple[str, str | None]:
    """Resolve historical identity metadata for explicit offline migrations."""
    value = _normalize(value) or ""
    core = _normalize(core)
    if _MODEL_TYPE_PATTERN.fullmatch(value) is None:
        raise ValueError(f"Cannot migrate {path}: invalid model_type={value!r}")
    family, expected_core = _LEGACY_IDENTITIES.get(value, (value, None))
    if family not in _CANONICAL_MODEL_TYPES:
        raise ValueError(f"Cannot migrate {path}: unknown Enactive model_type={value!r}")
    if expected_core is not None:
        if core is not None and core != expected_core:
            raise ValueError(
                f"Cannot migrate {path}: model_type={value!r} conflicts with "
                f"generator_core={core!r}; expected {expected_core!r}"
            )
        core = expected_core
    if core is not None:
        from enactive.modeling.models.common.model_catalog import model_execution_spec
        model_execution_spec(family, {"generator_core": core})
    return family, core


def _plan(path: Path) -> tuple[ModelTypeMigration, list[tuple[Path, dict[str, Any]]]]:
    payload = _read_object(path)
    reject_unsupported_legacy_identity(payload, path=path)
    legacy_value = _normalize(payload.get(_LEGACY_MODEL_KEY))
    model_type = _normalize(payload.get("model_type"))
    core = _normalize(payload.get("generator_core"))
    # Recursive checkpoint trees can contain external VLM/component config.json
    # assets. Do not reinterpret their model_type or any nested model_type key.
    if (
        _LEGACY_MODEL_KEY not in payload
        and model_type not in _LEGACY_IDENTITIES
        and model_type not in _CANONICAL_MODEL_TYPES
    ):
        return ModelTypeMigration(path, False, model_type, None), []
    if model_type is None and legacy_value is None:
        raise ValueError(
            f"Cannot migrate {path}: both model_type and {_LEGACY_MODEL_KEY} are empty"
        )
    selected = migrate_model_identity(model_type or legacy_value, core, path=path)
    if legacy_value is not None:
        legacy_identity = migrate_model_identity(legacy_value, core, path=path)
        # A canonical family may coexist with its retired model_mode during a
        # partial migration; the historical identity then supplies the core.
        if selected[0] != legacy_identity[0] or (
            selected[1] is not None
            and legacy_identity[1] is not None
            and selected[1] != legacy_identity[1]
        ):
            raise ValueError(
                "Checkpoint identity fields disagree: "
                f"model_type={model_type!r}, {_LEGACY_MODEL_KEY}={legacy_value!r}, path={path}"
            )
        selected = selected[0], selected[1] or legacy_identity[1]
    family, core = selected
    migrated = dict(payload)
    migrated["model_type"] = family
    migrated.pop(_LEGACY_MODEL_KEY, None)
    if core is not None:
        migrated["generator_core"] = core
    # Use the same validation as runtime loading after the explicit rewrite.
    from enactive.core.checkpoint.schema import checkpoint_model_family

    checkpoint_model_family(migrated)
    writes = [(path, migrated)] if migrated != payload else []
    manifest_path = path.parent / _MANIFEST_FILENAME
    if manifest_path.exists():
        manifest = _read_object(manifest_path)
        manifest_family = _normalize(manifest.get("model_family"))
        manifest_core = _normalize(manifest.get("generator_core"))
        if manifest_family is None:
            raise ValueError(f"Checkpoint manifest has no model_family: {manifest_path}")
        manifest_identity = migrate_model_identity(manifest_family, manifest_core, path=manifest_path)
        if manifest_identity[0] != family or (
            manifest_identity[1] is not None and manifest_identity[1] != core
        ):
            raise ValueError(
                f"Checkpoint manifest/config identity fields disagree: {manifest_path}"
            )
        migrated_manifest = dict(manifest)
        migrated_manifest["model_family"] = family
        # Preserve the existing manifest schema: generator_core is config-owned.
        # If a manifest already repeats identity metadata, keep it consistent.
        if "generator_core" in manifest:
            migrated_manifest["generator_core"] = core
        for key in ("model_type", _LEGACY_MODEL_KEY):
            if key not in manifest:
                continue
            value = _normalize(manifest[key])
            if value is None:
                raise ValueError(f"Checkpoint manifest has empty {key}: {manifest_path}")
            repeated = migrate_model_identity(value, manifest_core, path=manifest_path)
            if repeated[0] != family or (repeated[1] is not None and repeated[1] != core):
                raise ValueError(
                    f"Checkpoint manifest/config identity fields disagree: {manifest_path}"
                )
            migrated_manifest.pop(key, None)
        if migrated_manifest != manifest:
            writes.append((manifest_path, migrated_manifest))
    return ModelTypeMigration(
        path, bool(writes), family, legacy_value, core,
        tuple(write_path for write_path, _ in writes),
    ), writes


def _candidate_paths(path: str | Path, *, recursive: bool) -> list[Path]:
    root = Path(path).expanduser()
    if root.is_file():
        if root.name != "config.json":
            raise ValueError(f"Expected a checkpoint directory or config.json: {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {root}")
    if recursive:
        return sorted(root.rglob("config.json"))
    return [root / "config.json"]


def migrate_checkpoint_model_type(
    path: str | Path,
    *,
    recursive: bool = False,
    dry_run: bool = False,
) -> tuple[ModelTypeMigration, ...]:
    """Migrate supported checkpoint identities to their current model types.

    Config and manifest edits for the entire tree are validated before writing
    any file. Weights, nested component identities, and other sidecars are never
    rewritten. Each JSON replacement is atomic; filesystem failures during
    publication still require rerunning this idempotent migration.
    """

    plans: list[tuple[ModelTypeMigration, list[tuple[Path, dict[str, Any]]]]] = []
    for config_path in _candidate_paths(path, recursive=recursive):
        if not config_path.is_file():
            raise FileNotFoundError(f"Checkpoint config.json does not exist: {config_path}")
        plans.append(_plan(config_path))

    if not dry_run:
        for _result, writes in plans:
            for write_path, payload in writes:
                _write_json_atomic(write_path, payload)
    return tuple(result for result, _writes in plans)


__all__ = ["ModelTypeMigration", "migrate_checkpoint_model_type", "migrate_model_identity"]
