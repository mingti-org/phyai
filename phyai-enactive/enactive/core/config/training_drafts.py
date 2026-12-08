"""Validate and relocate training configuration drafts using their owning loaders."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

from enactive.core.config.environment import expand_config_environment
from enactive.core.config.presets import PresetResolver
from enactive.core.config.training_recipe import OFFLINE_ACTOR_CRITIC


TRAINING_DRAFT_SCOPES = frozenset({"rl", OFFLINE_ACTOR_CRITIC})


def is_standalone_offline_fit(config: dict[str, Any]) -> bool:
    """Identify the legacy fit whose feature and output paths are relative to the working directory."""
    return {"features", "output_dir"} <= config.keys() and not config.keys() & {"runtime", "rl_config", "prepare"}


def _anchor_model_reference(reference: str, *, source_path: Path, destination_dir: Path, repo: Path) -> str:
    """Keep the selected Model file live, including presets shadowed by an export YAML."""
    from enactive.training.rl.common.rlt_model_config import read_rlt_model_selection

    expanded = expand_config_environment(reference)
    if "$" in expanded:
        raise ValueError("Resolve environment variables in model.config before saving to another directory")
    try:
        read_rlt_model_selection(expanded, config_path=source_path, repo=repo)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid model.config {reference!r}: {exc}") from exc
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        local = source_path.parent / path
        if local.is_file():
            return str(local.resolve())
        if path.suffix == ".yaml" or (destination_dir / path).is_file():
            return str(PresetResolver(repo).resolve("models", expanded).path)
    return reference


def _anchor_online_references(
    config: dict[str, Any], *, source_path: Path, destination_dir: Path, repo: Path,
) -> dict[str, Any]:
    def job_path(value: Any, field: str) -> str:
        reference = expand_config_environment(value)
        if not isinstance(reference, str) or not reference.strip() or "$" in reference:
            raise ValueError(f"{field} requires a resolved path")
        return str((source_path.parent / Path(reference).expanduser()).resolve())

    anchored = dict(config)
    if "runtime" in config:
        anchored["runtime"] = job_path(config["runtime"], "runtime")
    training = config.get("training")
    if isinstance(training, dict) and "component_init_dir" in training:
        anchored["training"] = {
            **training, "component_init_dir": job_path(training["component_init_dir"], "training.component_init_dir"),
        }
    model = config.get("model")
    moved = source_path.parent.resolve() != destination_dir.resolve()
    if moved and isinstance(model, dict) and isinstance(model.get("config"), str):
        anchored["model"] = {**model, "config": _anchor_model_reference(
            model["config"], source_path=source_path, destination_dir=destination_dir, repo=repo,
        )}
    return anchored


@contextmanager
def _draft_file(config: dict[str, Any], *, directory: Path | None = None) -> Iterator[Path]:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory) as draft:
        yaml.safe_dump(config, draft, sort_keys=False, allow_unicode=True)
        draft.flush()
        yield Path(draft.name)


def validate_training_draft(
    scope: str, config: dict[str, Any], *, source_path: Path, destination_dir: Path, repo: Path,
) -> None:
    """Check an online job beside its future export with source-relative references intact.

    Offline recipes use the owner's original source-path or working-directory semantics.
    """
    if scope == "rl":
        from enactive.training.rl.config import load_rl_config, validate_rl_config

        anchored = _anchor_online_references(config, source_path=source_path, destination_dir=destination_dir, repo=repo)
        destination_dir.mkdir(parents=True, exist_ok=True)
        with _draft_file(anchored, directory=destination_dir) as draft:
            try:
                validate_rl_config(load_rl_config(draft, repo=repo))
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid online job configuration: {exc}") from exc
        return
    if scope != OFFLINE_ACTOR_CRITIC:
        raise ValueError(f"Unsupported training draft scope: {scope}")
    if is_standalone_offline_fit(config):
        from enactive.training.rl.rlt_bc_mc_config import load_bc_mc_training

        with _draft_file(config) as draft:
            load_bc_mc_training(draft, repo=repo)
    else:
        from enactive.training.rl.rlt_bc_mc_config import validate_offline_actor_critic_config

        validate_offline_actor_critic_config(config, source_path=source_path, repo=repo)


def relocate_training_draft(
    scope: str, config: dict[str, Any], *, source_path: Path, destination_dir: Path, repo: Path,
) -> dict[str, Any]:
    """Keep source-relative references usable when exporting a draft to another directory."""
    if scope not in TRAINING_DRAFT_SCOPES:
        raise ValueError(f"Unsupported training draft scope: {scope}")
    if source_path.parent.resolve() == destination_dir.resolve():
        return config
    if scope == "rl":
        return _anchor_online_references(config, source_path=source_path, destination_dir=destination_dir, repo=repo)
    if "rl_config" in config:
        from enactive.training.rl.rlt_bc_mc_config import resolve_bc_mc_paths

        return resolve_bc_mc_paths(config, source_path=source_path)
    return config
