from __future__ import annotations

import json
from pathlib import Path

from enactive.data.vla import (
    dataset_config_accepts_checkpoint_normalization,
    with_resolved_navigation_config,
)


def patch_eval_config_with_checkpoint_normalization(
    raw_cfg: dict,
    model_path: str | Path,
    *,
    normalization_path: str | None = None,
    normalization_task: str | None = None,
) -> tuple[dict, str | None]:
    """Freeze evaluation transforms to the inference source, never training paths."""
    from enactive.data.adapters import ACTION_TARGET, source_target_capabilities
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers, uses_task_normalization

    cfg = json.loads(json.dumps(raw_cfg))
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    # Model loading validates the complete artifact; transform preparation only
    # reads its explicit metadata and also supports normalization-only setup.
    manifest_path = Path(model_path) / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    runtime = manifest.get("runtime", {})
    if "canonical_history_target_path_length_m" in runtime:
        target = runtime["canonical_history_target_path_length_m"]
        cfg["traj_align_length_m"] = -1 if target is None else float(target)
        if target is None:
            cfg.pop("canonical_sampling_rule", None)
        else:
            rule = runtime.get("canonical_sampling_rule")
            if not isinstance(rule, dict):
                raise ValueError("Checkpoint canonical sampling rule is required for evaluation")
            cfg["canonical_sampling_rule"] = resolve_sampling_rule(rule)["version"]
        for entry in cfg.get("datasets", []):
            entry.pop("traj_align_length_m", None)

    if normalization_path or uses_task_normalization(model_path):
        normalizers = NavigationNormalizers(
            model_path, normalization_path=normalization_path,
            normalization_task=normalization_task,
        )
        selections = {}
        for entry in cfg["datasets"]:
            if ACTION_TARGET not in source_target_capabilities(entry):
                continue
            task = entry.get("navigation_task")
            selections[task] = normalizers.for_task(task).selection.to_dict()
            entry.pop("norm_stats_path", None)
        cfg.pop("navigation_normalization", None)
        cfg.pop("premerged_norm_stats_path", None)
        cfg = with_resolved_navigation_config(cfg, table=normalizers.table.to_dict(), selections=selections)
        return cfg, normalizers.source_path
    if normalization_task:
        raise ValueError("normalization_task requires checkpoint task normalization or an explicit normalization_path")
    if not dataset_config_accepts_checkpoint_normalization(cfg):
        return cfg, None

    sidecar = Path(model_path) / "normalization.json"
    if not sidecar.is_file():
        return cfg, None

    cfg["premerged_norm_stats_path"] = str(sidecar)
    return cfg, str(sidecar)


def select_eval_normalizer(normalizer, action_input, *, device, action_targets: tuple[bool, ...] | None = None):
    """Bind task statistics to scorable rows, preserving batch shape for inference."""
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers

    if not isinstance(normalizer, NavigationNormalizers):
        return normalizer
    if action_targets is not None and not any(action_targets):
        return None
    tasks = action_input["navigation_task"]
    normalization_tasks = action_input["normalization_task"]
    if action_targets is not None and not all(action_targets):
        placeholder_index = action_targets.index(True)
        tasks = [
            task if valid else tasks[placeholder_index]
            for task, valid in zip(tasks, action_targets, strict=True)
        ]
        normalization_tasks = [
            task if valid else normalization_tasks[placeholder_index]
            for task, valid in zip(normalization_tasks, action_targets, strict=True)
        ]
    selected = normalizer.for_batch(tasks, device=device)
    expected = [item.selection.normalization_task for item in selected.normalizers]
    if list(normalization_tasks) != expected:
        raise ValueError("Evaluation labels and inference selected different normalization tasks")
    return selected
