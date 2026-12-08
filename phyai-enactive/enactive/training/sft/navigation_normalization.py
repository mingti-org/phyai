"""Resolve a navigation training run's normalization before building datasets."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

from enactive.core.common.navigation_normalization import (
    NavigationNormalization, navigation_task, stats_from_data_asset,
)
from enactive.data.adapters import ACTION_TARGET, get_dataset_adapter

logger = logging.getLogger(__name__)


def uses_task_normalization(config: dict) -> bool:
    return "navigation_normalization" in config or any(
        entry.get("navigation_task") is not None for entry in config.get("datasets", ())
    )


def training_navigation_tasks(config: dict) -> tuple[str, ...]:
    tasks = set()
    for entry in config["datasets"]:
        adapter = get_dataset_adapter(entry["adapter"])
        if ACTION_TARGET not in adapter.targets:
            continue
        if adapter.builder not in {"canonical_sharded", "dagger_replay"}:
            raise ValueError(f"Task normalization does not support adapter {adapter.name!r}")
        tasks.add(navigation_task(entry.get("navigation_task")))
        if entry.get("norm_stats_path"):
            raise ValueError("Use navigation_normalization.stats_paths instead of source norm_stats_path")
    if int(config.get("action_horizon", 16)) != 16 or int(config.get("valid_action_dim", 4)) != 4:
        raise ValueError("Task normalization requires H16 / 4D navigation")
    if config.get("trajectory_representation", "step_delta") != "step_delta":
        raise ValueError("Task normalization requires trajectory_representation=step_delta")
    if config.get("premerged_norm_stats_path"):
        raise ValueError("Use navigation_normalization.stats_paths instead of premerged_norm_stats_path")
    return tuple(sorted(tasks))


def resolve_training_normalization(
    config: dict, *, checkpoint: str | Path | None, resume: bool = False, prepare,
) -> tuple[NavigationNormalization, dict]:
    """New run: explicit > inherited > data. Resume: actual snapshot only."""
    tasks = training_navigation_tasks(config)
    inherited = {}
    manifest = {}
    if checkpoint is not None:
        root = Path(checkpoint)
        manifest_path = root / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        filename = manifest.get("normalization_file")
        if filename:
            payload = json.loads((root / filename).read_text())
            if payload.get("schema") == "navigation_normalization_v1":
                inherited = dict(NavigationNormalization.from_dict(payload).entries)
            elif manifest.get("runtime", {}).get("navigation_training_tasks"):
                raise ValueError("Checkpoint navigation_training_tasks requires task normalization statistics")
        elif manifest and manifest.get("runtime", {}).get("artifact_stage") != "initialization":
            raise ValueError("Trained navigation checkpoint is missing normalization.json")
    if resume:
        expected = manifest.get("runtime", {}).get("navigation_training_tasks")
        if expected is None or tuple(sorted(expected)) != tasks or not set(tasks) <= inherited.keys():
            raise ValueError("Resume requires the checkpoint's navigation_training_tasks and complete statistics")
        logger.info("Navigation resume uses the actual checkpoint snapshot; YAML stats_paths are not read")
        return NavigationNormalization(tuple(sorted(inherited.items()))), {
            task: {"source": "resume", "source_path": str(checkpoint)} for task in tasks
        }

    settings = config.get("navigation_normalization") or {}
    if set(settings) - {"stats_paths"}:
        raise ValueError("navigation_normalization only accepts stats_paths")
    paths = settings.get("stats_paths") or {}
    if set(paths) - set(tasks):
        raise ValueError("stats_paths must refer to tasks trained in this run")
    sources = {}
    for task in tasks:
        if task in paths:
            path = Path(paths[task]).expanduser()
            inherited[task] = stats_from_data_asset(json.loads(path.read_text()), task)
            sources[task] = {"source": "file", "source_path": str(path)}
        elif task in inherited:
            sources[task] = {"source": "checkpoint", "source_path": str(checkpoint)}
        else:
            inherited[task], audit = prepare(task)
            sources[task] = {"source": "data", "audit": audit}
    if not inherited:
        raise ValueError("No navigation task statistics resolved")
    table = NavigationNormalization(tuple(sorted(inherited.items())))
    logger.info("Resolved navigation normalization tasks=%s sources=%s", table.tasks, sources)
    return table, sources


def prepare_navigation_training_config(
    config: dict, *, checkpoint: str | Path, resume: bool, output_dir,
    rank: int = 0, world_size: int = 1, **stats_kwargs,
) -> dict:
    from enactive.data.trajectory.sharded.navigation_stats import prepare_task_statistics

    def resolve():
        table, sources = resolve_training_normalization(
            config, checkpoint=checkpoint, resume=resume,
            prepare=lambda task: prepare_task_statistics(
                config, task, output_dir=output_dir, **stats_kwargs,
            ),
        )
        return {"table": table.to_dict(), "sources": sources}

    if world_size == 1:
        resolved = resolve()
    else:
        import torch.distributed as dist
        group = dist.new_group(backend="gloo", timeout=timedelta(days=1))
        envelope = [None]
        try:
            if rank == 0:
                try:
                    envelope[0] = {"result": resolve()}
                except Exception as exc:
                    envelope[0] = {"error": f"{type(exc).__name__}: {exc}"}
            dist.broadcast_object_list(envelope, src=0, group=group)
            if "error" in envelope[0]:
                raise ValueError(envelope[0]["error"])
            resolved = envelope[0]["result"]
        finally:
            dist.destroy_process_group(group)
    return {**config, "_navigation_normalization": resolved["table"],
            "_navigation_normalization_sources": resolved["sources"]}
