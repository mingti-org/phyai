from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)


def load_eval_dataset_config(
    config_path: str | Path,
    *,
    repo_root: str | Path,
    dataset_path: str,
    dataset_config: str,
    dataset_backend: str,
) -> dict:
    """Read the Data YAML and resolve an optional single-source override."""
    from enactive.data.vla import apply_dataset_config_override, read_dataset_config, resolve_dataset_kind

    raw_config = read_dataset_config(config_path)
    if not dataset_path:
        return raw_config

    datasets = raw_config.get("datasets") or []
    if not datasets:
        raise ValueError(f"No datasets found in metadata config: {config_path}")
    selected_path = Path(dataset_path).expanduser().resolve()

    def matches(entry: Mapping[str, Any]) -> bool:
        entry_path = str(entry.get("path") or "").strip()
        if not entry_path:
            return False
        return (Path(repo_root) / Path(entry_path).expanduser()).resolve() == selected_path

    matched_entry = next((entry for entry in datasets if isinstance(entry, dict) and matches(entry)), None)
    override_entry = dict(matched_entry if matched_entry is not None else datasets[0], path=dataset_path)
    if dataset_config:
        requested_backend = dataset_backend.strip().lower()
        if requested_backend == "auto":
            requested_backend = resolve_dataset_kind(
                dataset_config, requested_backend=requested_backend, configured_kind=None,
            )
        override_entry = apply_dataset_config_override(
            override_entry, config_name=dataset_config, kind=requested_backend,
        )

    logger.info(
        "Eval dataset override path=%s adapter=%s config=%s",
        dataset_path, override_entry.get("adapter"), config_path,
    )
    return {**raw_config, "datasets": [override_entry]}
