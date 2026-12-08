from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from enactive.modeling.models.common.registry import infer_model_type_from_config_data


def checkpoint_dir(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    return resolved.parent if resolved.is_file() else resolved


def checkpoint_config_path(path: str | Path) -> Path:
    return checkpoint_dir(path) / "config.json"


def has_checkpoint_config(path: str | Path) -> bool:
    return checkpoint_config_path(path).exists()


def load_checkpoint_config(path: str | Path) -> dict:
    config_path = checkpoint_config_path(path)
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def checkpoint_model_type(path: str | Path) -> str | None:
    if not has_checkpoint_config(path):
        return None
    return infer_model_type_from_config_data(load_checkpoint_config(path))


_MISSING = object()


def _config_value(config: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = config
    for key in dotted_path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value


def validate_enactive_checkpoint(
    path: str | Path,
    expected_model_type: str | None = None,
    expected_config_values: Mapping[str, Any] | None = None,
    legacy_config_defaults: Mapping[str, Any] | None = None,
    legacy_config_aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> str:
    config_path = checkpoint_config_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Missing Enactive config.json: {config_path}")
    model_type = checkpoint_model_type(path)
    if expected_model_type is not None and model_type != expected_model_type:
        raise ValueError(
            "Enactive checkpoint architecture mismatch: "
            f"expected={expected_model_type}, found={model_type}, path={config_path}"
        )
    config = load_checkpoint_config(path)
    for key, expected in (expected_config_values or {}).items():
        found = _config_value(config, key)
        if found is _MISSING:
            alias_values = [
                value
                for alias in (legacy_config_aliases or {}).get(key, ())
                if (value := _config_value(config, alias)) is not _MISSING
            ]
            if alias_values:
                found = alias_values[0]
                if any(value != found for value in alias_values[1:]):
                    raise ValueError(
                        "Enactive checkpoint legacy config aliases disagree: "
                        f"field={key!r}, values={alias_values!r}, path={config_path}"
                    )
        if found is _MISSING:
            found = (legacy_config_defaults or {}).get(key, _MISSING)
        if found is _MISSING or found != expected:
            displayed = "<missing>" if found is _MISSING else repr(found)
            raise ValueError(
                "Enactive checkpoint config mismatch: "
                f"field={key!r}, expected={expected!r}, found={displayed}, path={config_path}. "
                "Choose a matching model configuration or re-export the init checkpoint "
                "with --force_export_init."
            )
    return model_type
