from __future__ import annotations

import os
import re
from typing import Any


_ENV_VAR_PATTERN = re.compile(r"\$\{([^}:]+)(:-([^}]*))?\}")


def expand_config_environment(value: Any) -> Any:
    """Expand environment references recursively without inventing missing values."""

    if isinstance(value, str):
        return _expand_environment_string(value)
    if isinstance(value, list):
        return [expand_config_environment(item) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_config_environment(item) for item in value)
    if isinstance(value, dict):
        return {key: expand_config_environment(item) for key, item in value.items()}
    return value


def _expand_environment_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(3)
        current = os.environ.get(name)
        if current:
            return current
        return default if default is not None else match.group(0)

    return os.path.expandvars(_ENV_VAR_PATTERN.sub(replace, value))


__all__ = ["expand_config_environment"]
