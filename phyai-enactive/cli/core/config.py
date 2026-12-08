from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from enactive.core.config.training_recipe import runtime_recipe
from enactive.core.config.yaml_io import (
    DuplicateConfigKeyError,
    RecursiveConfigAliasError,
    parse_config_yaml,
    read_yaml_mapping,
)

from .errors import CliError


class StoreOnce(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, f"specify {option_string} once")
        setattr(namespace, self.dest, values)


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        return read_yaml_mapping(path)
    except FileNotFoundError as exc:
        raise CliError(f"配置文件不存在: {path}") from exc
    except OSError as exc:
        raise CliError(f"无法读取配置文件 {path}: {exc}") from exc
    except (yaml.YAMLError, ValueError) as exc:
        raise CliError(f"配置文件解析失败: {path}: {exc}") from exc


def selected_runtime_recipe(config: dict[str, Any], path: Path) -> str | None:
    try:
        return runtime_recipe(config)
    except ValueError as exc:
        raise CliError(f"{path}: {exc}") from exc


def data_config_display_kind(datasets: list[dict]) -> str:
    from enactive.data.adapters import get_dataset_adapter
    from enactive.data.vla import derive_data_kind

    if datasets and all(get_dataset_adapter(source.get("adapter")).builder == "fixture" for source in datasets):
        return "smoke"
    return derive_data_kind(datasets)


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CliError(f"JSON 文件不存在: {p}") from exc
    except json.JSONDecodeError as exc:
        raise CliError(f"JSON 解析失败: {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise CliError(f"JSON 顶层必须是 object: {p}")
    return data


def parse_scalar(raw: str) -> Any:
    # 用 YAML 标量解析可以自然支持 true/false、数字、null 和简单列表。
    try:
        return parse_config_yaml(raw)
    except (DuplicateConfigKeyError, RecursiveConfigAliasError) as exc:
        raise CliError(f"--set 配置解析失败: {exc}") from exc
    except yaml.YAMLError:
        return raw


def set_dot_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    if not dotted:
        raise CliError("override key 不能为空")
    cursor: dict[str, Any] = data
    parts = dotted.split(".")
    for key in parts[:-1]:
        next_value = cursor.get(key)
        if next_value is None:
            next_value = {}
            cursor[key] = next_value
        if not isinstance(next_value, dict):
            raise CliError(f"无法覆盖 {dotted!r}: {key!r} 已经不是 mapping")
        cursor = next_value
    cursor[parts[-1]] = value


def apply_overrides(data: dict[str, Any], overrides: list[tuple[str, Any]]) -> dict[str, Any]:
    patched = deepcopy(data)
    for key, value in overrides:
        set_dot_path(patched, key, value)
    return patched


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def add_override_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--set",
        dest="override",
        action="append",
        default=[],
        metavar="SCOPE.KEY=VALUE",
        help="临时覆盖所选 YAML 的 model/data/runtime/training 字段，可重复传入。",
    )


def _parse_override(raw: str) -> tuple[str, str, Any]:
    if "=" not in raw:
        raise CliError(f"--set 需要 KEY=VALUE 格式: {raw!r}")
    lhs, rhs = raw.split("=", 1)
    lhs = lhs.strip()
    if "." not in lhs:
        raise CliError("--set 需要带作用域，例如 training.learning_rate=1e-5 或 data.action_horizon=16")
    scope, rest = lhs.split(".", 1)
    if scope == "data":
        return "data", rest, parse_scalar(rhs)
    if scope == "model":
        return "model", lhs, parse_scalar(rhs)
    if scope in {"runtime", "training"}:
        return "runtime", lhs, parse_scalar(rhs)
    raise CliError(f"未知 --set 作用域: {scope!r}; 支持 model/data/runtime/training")


def materialize_overrides(
    paths: dict[str, Path],
    raw_overrides: list[str],
    tempdir: Path,
) -> dict[str, Path]:
    overrides: dict[str, list[tuple[str, Any]]] = {}
    for raw in raw_overrides:
        target, key, value = _parse_override(raw)
        if target not in paths:
            raise CliError(f"--set {raw!r} requires --{target} to select a configuration")
        overrides.setdefault(target, []).append((key, value))
    resolved = dict(paths)
    for target, items in overrides.items():
        patched_path = tempdir / f"{target}.cli.yaml"
        write_yaml(patched_path, apply_overrides(load_yaml(paths[target]), items))
        resolved[target] = patched_path
    return resolved
