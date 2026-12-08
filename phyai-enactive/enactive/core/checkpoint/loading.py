"""Checkpoint loading and lightweight sidecar resolution helpers."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    _local_safetensors_shard_filename,
)
from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME, read_bundled_prompt_sources


def _not_allowed(keys: Sequence[str], patterns: Sequence[str]) -> list[str]:
    compiled = tuple(re.compile(pattern) for pattern in patterns)
    return [key for key in keys if not any(pattern.fullmatch(key) for pattern in compiled)]


def validate_checkpoint_loading_info(
    loading_info: Mapping[str, Any],
    *,
    allowed_missing_patterns: Sequence[str] = (),
    allowed_unexpected_patterns: Sequence[str] = (),
    allow_mismatched_sizes: bool = False,
    model_name: str = "Policy",
) -> None:
    """Reject a policy that did not restore every declared model tensor."""

    missing = _not_allowed(
        [str(key) for key in loading_info.get("missing_keys", ())],
        allowed_missing_patterns,
    )
    unexpected = _not_allowed(
        [str(key) for key in loading_info.get("unexpected_keys", ())],
        allowed_unexpected_patterns,
    )
    mismatched = list(loading_info.get("mismatched_keys", ()))
    errors = [str(message) for message in loading_info.get("error_msgs", ())]

    failures: list[str] = []
    if missing:
        failures.append(f"missing={missing[:10]}")
    if unexpected:
        failures.append(f"unexpected={unexpected[:10]}")
    if mismatched and not allow_mismatched_sizes:
        failures.append(f"mismatched={mismatched[:10]}")
    if errors:
        failures.append(f"errors={errors[:3]}")
    if failures:
        raise RuntimeError(f"{model_name} checkpoint is incomplete or incompatible: " + "; ".join(failures))


def restore_checkpoint_buffer_storage(model: Any, checkpoint_dir: str | Path) -> None:
    """Restore persistent floating buffers from their saved tensors on auto load.

    Construction and parameter materialization may cast buffers through a lower
    dtype. Read their original values, not a widened copy of those rounded
    intermediates. Non-persistent caches keep the model's runtime policy.
    """
    from safetensors import safe_open

    buffers = {
        f"{module_name}.{name}" if module_name else name: value
        for module_name, module in model.named_modules(remove_duplicate=False)
        for name, value in module.named_buffers(recurse=False, remove_duplicate=False)
        if name not in module._non_persistent_buffers_set and value.is_floating_point()
    }
    if not buffers:
        return
    root = Path(checkpoint_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shards: dict[Path, list[str]] = {}
        for name in buffers:
            if name in weight_map:
                filename = _local_safetensors_shard_filename(
                    weight_map[name],
                    tensor_name=name,
                )
                shards.setdefault(root / filename, []).append(name)
    else:
        shards = {root / "model.safetensors": list(buffers)}
    for path, names in shards.items():
        with safe_open(str(path), framework="pt", device="cpu") as archive:
            saved_names = set(archive.keys())
            for name in names:
                if name not in saved_names:
                    # Missing-key allowances have already been checked by the
                    # shared loader. Keep model initialization for those keys.
                    continue
                buffer = buffers[name]
                saved = archive.get_tensor(name)
                if saved.shape != buffer.shape:
                    raise ValueError(f"Checkpoint buffer shape differs: {name}")
                buffer.data = saved.to(device=buffer.device)


def safe_load_json(path: str | Path | None):
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def checkpoint_sidecar_source_dirs(model_path: str | Path) -> list[Path]:
    """Return aliases of the one directory that owns checkpoint sidecars.

    A symlinked checkpoint may be addressed through both its visible and
    resolved paths, but a checkpoint never inherits sidecars from its parent.
    """

    base = Path(model_path).expanduser()
    if base.is_file():
        base = base.parent
    dirs = [base]
    try:
        resolved_base = base.resolve(strict=False)
    except Exception:
        resolved_base = base
    if resolved_base != base:
        dirs.append(resolved_base)

    return _dedupe_paths(dirs)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        try:
            key = str(path.resolve(strict=False))
        except Exception:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def find_action_tokenizer_config(model_path: str | Path) -> Path | None:
    for source_dir in checkpoint_sidecar_source_dirs(model_path):
        candidate = source_dir / "action_tokenizer_config.json"
        if candidate.is_file():
            return candidate
    return None


def find_checkpoint_manifest(model_path: str | Path) -> Path | None:
    for source_dir in checkpoint_sidecar_source_dirs(model_path):
        candidate = source_dir / CHECKPOINT_MANIFEST_FILENAME
        if candidate.is_file():
            return candidate
    return None


def read_checkpoint_runtime(model_path: str | Path) -> dict:
    """Return the validated checkpoint runtime mapping."""

    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

    checkpoint_dir = checkpoint_sidecar_source_dirs(model_path)[0]
    manifest = validate_loadable_policy_checkpoint(checkpoint_dir)
    runtime = manifest["runtime"]
    return dict(runtime)


def resolve_declared_prompt_path(
    model_path: str | Path,
    value: str,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve an unversioned declaration, preferring files in the artifact."""

    root = Path(repo_root) if repo_root is not None else Path(".")
    declared = _prompt_declaration(value)
    basename = PureWindowsPath(value).name if "\\" in value else declared.name
    local = _local_prompt_candidates(model_path, declared, basename)
    for candidate in (*local, root / declared, root / "scripts/configs/prompts" / basename):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Checkpoint prompt does not exist: {value}")


def _prompt_declaration(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Checkpoint prompt must be a non-empty path string")
    return Path(value).expanduser()


def _local_prompt_candidates(model_path: str | Path, declared: Path, basename: str) -> list[Path]:
    candidates = []
    for root in checkpoint_sidecar_source_dirs(model_path):
        for candidate in (root / declared, root / basename):
            if Path(os.path.abspath(candidate)).is_relative_to(Path(os.path.abspath(root))):
                candidates.append(candidate)
    return candidates


def resolve_checkpoint_prompt_resource(
    model_path: str | Path, *, repo_root: str | Path | None = None, require_resource: bool = False,
) -> tuple[str, str] | None:
    """Resolve the checkpoint default and reconcile its legacy metadata references."""
    root = checkpoint_sidecar_source_dirs(model_path)[0]
    model_config = safe_load_json(root / "config.json")
    tokenizer_config = safe_load_json(find_action_tokenizer_config(model_path))
    model_prompt = model_config.get("prompt_path") if isinstance(model_config, dict) else None
    declarations = []
    if model_prompt is not None and model_prompt != "":
        declarations.append(("model.config.prompt_path", model_prompt))
    if isinstance(tokenizer_config, dict):
        for name in ("prompt_recipe", "prompt_path"):
            value = tokenizer_config.get(name)
            if value is not None and value != "":
                declarations.append((f"action_tokenizer_config.{name}", value))

    marker = root / PROMPT_RESOURCE_FILENAME
    if not require_resource and not (marker.exists() or marker.is_symlink()):
        manifest = safe_load_json(root / CHECKPOINT_MANIFEST_FILENAME)
        require_resource = isinstance(manifest, dict) and manifest.get("prompt_resource_file") is not None
    if require_resource or marker.exists() or marker.is_symlink():
        if not isinstance(model_prompt, str) or re.fullmatch(r"[^/\\]+\.py", model_prompt) is None:
            raise ValueError("Versioned checkpoint prompt requires a local .py filename in model.config.prompt_path")
        path = root / model_prompt
        if not path.is_file():
            raise ValueError(f"Checkpoint requires its checkpoint-local prompt recipe: {path}")
        read_bundled_prompt_sources(path, required=True)
        for owner, value in declarations[1:]:
            declared = _prompt_declaration(value)
            basename = PureWindowsPath(value).name if "\\" in value else declared.name
            local = _local_prompt_candidates(root, declared, basename)
            resolved = next((candidate for candidate in local if candidate.is_file()), None)
            if resolved is None or not resolved.samefile(path):
                raise ValueError(f"Checkpoint prompt declarations disagree: model.config.prompt_path and {owner}")
        return str(path), "model.config.prompt_path"

    if not declarations:
        return None
    owner, value = declarations[0]
    path = resolve_declared_prompt_path(model_path, value, repo_root=repo_root)
    for other_owner, other_value in declarations[1:]:
        try:
            other_path = resolve_declared_prompt_path(model_path, other_value, repo_root=repo_root)
        except FileNotFoundError as exc:
            raise ValueError(f"Checkpoint prompt declarations disagree: {owner} and {other_owner}") from exc
        if not path.samefile(other_path):
            raise ValueError(f"Checkpoint prompt declarations disagree: {owner} and {other_owner}")
    return str(path), owner


def resolve_prompt_path(
    model_path: str | Path,
    *,
    prompt_path: str | Path | None = None,
    env_var: str | None = "ENACTIVE_SIM_PROMPT_PATH",
    repo_root: str | Path | None = None,
    require_checkpoint: bool = True,
) -> tuple[str, str]:
    if require_checkpoint:
        read_checkpoint_runtime(model_path)
    root = Path(repo_root) if repo_root is not None else Path(".")

    def existing_prompt(value: str | Path | None) -> Path | None:
        candidate = Path(value).expanduser() if value else None
        if candidate is not None and not candidate.is_absolute():
            candidate = root / candidate
        return candidate if candidate is not None and candidate.is_file() else None

    explicit_prompt = existing_prompt(prompt_path)
    if prompt_path is not None:
        if explicit_prompt is None:
            raise FileNotFoundError(f"Explicit prompt does not exist: {prompt_path}")
        return str(explicit_prompt), "explicit"

    prompt_override = os.getenv(env_var, "").strip() if env_var else ""
    if prompt_override:
        resolved_override = existing_prompt(prompt_override)
        if resolved_override is None:
            raise FileNotFoundError(f"{env_var} prompt does not exist: {prompt_override}")
        return str(resolved_override), f"env:{env_var}"

    resolved = resolve_checkpoint_prompt_resource(model_path, repo_root=root)
    if resolved is not None:
        return resolved
    raise ValueError("Checkpoint must declare a prompt recipe or receive an explicit prompt override")


__all__ = [
    "checkpoint_sidecar_source_dirs",
    "find_action_tokenizer_config",
    "find_checkpoint_manifest",
    "read_checkpoint_runtime",
    "resolve_checkpoint_prompt_resource",
    "resolve_declared_prompt_path",
    "resolve_prompt_path",
    "safe_load_json",
    "validate_checkpoint_loading_info",
]
