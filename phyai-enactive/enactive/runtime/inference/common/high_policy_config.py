"""Config input shared by the two High Policy registries."""

from pathlib import Path
from typing import Any

import yaml

from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.runtime.inference.common.openai_responses import ResponsesClientConfig


def read_high_policy_yaml(path: str | Path, *, label: str) -> dict[str, Any]:
    try:
        payload = read_yaml_mapping(Path(path).expanduser())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid {label} YAML {path}: {exc}") from exc
    if payload.get("provider") is False:
        payload["provider"] = "off"
    return payload


def validate_high_policy_keys(payload: dict[str, Any], *, source: str) -> None:
    for key, value in payload.items():
        if not isinstance(key, str):
            raise ValueError(f"{source} contains a non-string field name: {key!r}")
        if isinstance(value, dict):
            validate_high_policy_keys(value, source=f"{source}.{key}")


def validate_responses_endpoint(config: ResponsesClientConfig, *, field: str) -> None:
    if config.responses_base_url.strip() and config.responses_url.strip():
        raise ValueError(f"{field} accepts either responses_base_url or responses_url, not both")
