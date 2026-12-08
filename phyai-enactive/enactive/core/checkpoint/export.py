from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    COMPONENT_MANIFEST_FILENAME,
    VLA_METADATA_FILENAME,
    checkpoint_model_family,
)
from enactive.core.checkpoint.publication import revoke_checkpoint_completion_record
from enactive.core.checkpoint.policy_contract import normalize_online_policy_contract


_POLICY_EXPORT_STAGES = frozenset({"initialization", "converted_policy"})


def begin_policy_export(checkpoint_dir: str | Path) -> Path:
    """Revoke any older policy completion record before rewriting artifacts."""

    root = Path(checkpoint_dir).expanduser()
    component_manifest = root / COMPONENT_MANIFEST_FILENAME
    if component_manifest.exists() or component_manifest.is_symlink():
        raise ValueError(
            "Component artifact cannot be re-exported in place as a full policy checkpoint: "
            f"found {component_manifest}"
        )
    return revoke_checkpoint_completion_record(
        root,
        manifest_filename=CHECKPOINT_MANIFEST_FILENAME,
    )


def _load_policy_config(checkpoint_dir: Path) -> dict[str, Any]:
    config_path = checkpoint_dir / "config.json"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Policy export is missing checkpoint-local config.json: {config_path}"
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Policy export has invalid config.json: {config_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Policy export config.json must contain an object: {config_path}")
    return payload


def write_policy_export_contract(
    checkpoint_dir: str | Path,
    *,
    artifact_stage: str,
    action_horizon: int | None = None,
    runtime: Mapping[str, Any] | None = None,
    metadata_payload: Mapping[str, Any] | None = None,
    normalization_payload: Mapping[str, Any] | None = None,
    policy_tokenizer_path: str | Path | None = None,
) -> dict[str, Any]:
    """Publish the manifest transaction for a complete exported policy.

    Exporters call this only after weights, config, processor, tokenizer, and
    conversion reports have been written. The shared metadata writer publishes
    ``checkpoint_manifest.json`` last. Exporters may attach real policy input
    sidecars, but this function never synthesizes normalization or tokenizer
    data when the source artifact does not provide them.
    """

    root = Path(checkpoint_dir)
    stage = str(artifact_stage).strip().lower()
    if stage not in _POLICY_EXPORT_STAGES:
        raise ValueError(
            f"Unsupported policy export artifact_stage={artifact_stage!r}; "
            f"expected one of {sorted(_POLICY_EXPORT_STAGES)}"
        )

    config = _load_policy_config(root)
    model_family = checkpoint_model_family(config)
    runtime_payload = dict(runtime or {})
    runtime_payload["online_policy_contract"] = normalize_online_policy_contract(
        runtime_payload.get("online_policy_contract"),
        model_family=model_family,
    )
    existing_stage = runtime_payload.get("artifact_stage")
    if existing_stage is not None and existing_stage != stage:
        raise ValueError(
            "Policy export runtime artifact_stage conflicts with the explicit stage: "
            f"runtime={existing_stage!r}, explicit={stage!r}"
        )
    runtime_payload["artifact_stage"] = stage

    if action_horizon is not None:
        if isinstance(action_horizon, bool) or not isinstance(action_horizon, int):
            raise TypeError("Policy export action_horizon must be an integer")
        if action_horizon <= 0:
            raise ValueError("Policy export action_horizon must be positive")
        existing_horizon = runtime_payload.get("action_horizon")
        if existing_horizon is not None and existing_horizon != action_horizon:
            raise ValueError(
                "Policy export runtime action_horizon conflicts with the explicit value: "
                f"runtime={existing_horizon!r}, explicit={action_horizon!r}"
            )
        runtime_payload["action_horizon"] = action_horizon

    metadata = dict(metadata_payload or {})
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": model_family,
        "metadata_file": VLA_METADATA_FILENAME,
        "runtime": runtime_payload,
    }

    # Import lazily so lightweight config/export discovery does not eagerly
    # import the Trainer stack.
    from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata

    save_vla_checkpoint_metadata(
        root,
        metadata_payload=metadata,
        manifest_payload=manifest,
        normalization_payload=(
            dict(normalization_payload) if normalization_payload is not None else None
        ),
        policy_tokenizer_path=policy_tokenizer_path,
    )
    return json.loads(
        (root / CHECKPOINT_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )


__all__ = ["begin_policy_export", "write_policy_export_contract"]
