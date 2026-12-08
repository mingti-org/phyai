"""Unified navigation, manipulation, and whole-body trajectory data studio."""

from __future__ import annotations

import hashlib
from ipaddress import ip_address
import json
from pathlib import Path
from typing import Any

import yaml

from enactive.data.adapters import get_dataset_adapter

from .contract import CameraCalibration, EpisodeView, SourceSummary, SupportFrame
from .server import TrajectoryStudio, TrajectoryStudioServer
from .source import LeRobotStudioSource, StudioSource, SyntheticStudioSource
from .workspace import AnnotationWorkspace


def create_sources(
    inputs: list[str | Path] | None = None,
    *,
    format_spec: str | Path | dict[str, Any] | None = None,
    include_demo: bool = False,
) -> list[StudioSource]:
    spec = _load_mapping(format_spec)
    sources: list[StudioSource] = []
    if not inputs or include_demo:
        sources.append(SyntheticStudioSource())
    for raw_input in inputs or []:
        path = Path(raw_input).expanduser().resolve()
        if path.is_dir():
            roots = _lerobot_roots(path)
            if not roots:
                raise ValueError(
                    f"Trajectory Studio directory contains no LeRobot datasets: {path}"
                )
            for root in roots:
                collection = len(roots) > 1 or root != path
                sources.append(
                    LeRobotStudioSource(
                        root,
                        source_id=_source_id(root),
                        label=root.name if collection else "",
                        format_spec=spec,
                    )
                )
            continue
        if path.suffix.lower() not in {".yaml", ".yml"}:
            raise ValueError(f"Trajectory Studio source must be a LeRobot directory or data YAML: {path}")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"Expected a data YAML mapping: {path}")
        for entry in config.get("datasets") or []:
            if not isinstance(entry, dict):
                continue
            adapter = get_dataset_adapter(entry.get("adapter"))
            if adapter.kind != "trajectory":
                continue
            source_path = Path(str(entry.get("path") or "")).expanduser()
            if not source_path.is_absolute():
                source_path = (Path.cwd() / source_path).resolve()
            sources.append(
                LeRobotStudioSource(
                    source_path,
                    source_id=_source_id(source_path),
                    profile=adapter.name,
                    label=f"{source_path.name} · {adapter.name}",
                    format_spec=spec,
                )
            )
    return sources


def launch(
    inputs: list[str | Path] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    format_spec: str | Path | dict[str, Any] | None = None,
    include_demo: bool = False,
    workspace: str | Path | None = None,
    read_only: bool = False,
    materialize_root: str | Path | None = None,
) -> None:
    if not read_only and not _is_loopback_host(host):
        raise ValueError(
            "Write-enabled Trajectory Studio may only bind a loopback address; "
            "use --read-only for remote access"
        )
    sources = create_sources(inputs, format_spec=format_spec, include_demo=include_demo)
    annotation_workspace = AnnotationWorkspace(
        workspace or Path.cwd() / "outputs" / "data" / "studio_annotations"
    )
    studio = TrajectoryStudio(
        sources,
        annotation_workspace=annotation_workspace,
        editable=not read_only,
        materialize_root=(
            None
            if read_only
            else materialize_root or Path.cwd() / "outputs" / "data" / "curated"
        ),
    )
    server = TrajectoryStudioServer((host, int(port)), studio)
    print(f"Trajectory Studio: http://{host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _load_mapping(value: str | Path | dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None or isinstance(value, dict):
        return value
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Trajectory Studio format spec must be a mapping: {path}")
    return payload


def _lerobot_roots(path: Path) -> list[Path]:
    if (path / "meta" / "info.json").is_file():
        return [path]
    roots = []
    for candidate in sorted(path.iterdir(), key=lambda item: item.name.lower()):
        if candidate.is_dir() and (candidate / "meta" / "info.json").is_file():
            roots.append(candidate.resolve())
    return roots


def _is_loopback_host(host: str) -> bool:
    if str(host).strip().lower() == "localhost":
        return True
    try:
        return ip_address(str(host).strip()).is_loopback
    except ValueError:
        return False


def _source_id(path: Path) -> str:
    return f"lerobot-{hashlib.sha256(str(path.resolve()).encode('utf-8')).hexdigest()[:16]}"


__all__ = [
    "EpisodeView",
    "CameraCalibration",
    "LeRobotStudioSource",
    "SupportFrame",
    "SourceSummary",
    "StudioSource",
    "SyntheticStudioSource",
    "TrajectoryStudio",
    "TrajectoryStudioServer",
    "AnnotationWorkspace",
    "create_sources",
    "launch",
]
