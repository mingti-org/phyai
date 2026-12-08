"""Bind native batched policy evaluation to its weights, features and update count."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.common.rlt_schedule import validate_schedule_state


from enactive.modeling.models.common.rlt_initialization import file_digest as weights_sha256


def evaluation_contract(cfg: Any) -> dict[str, Any]:
    """Exclude allocation, seeds and output paths while retaining policy semantics."""
    value = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    env = value["env"]["eval"]
    return {
        "feature": value["contract"]["feature"],
        "actor": value["contract"]["actor"],
        "feature_inference": {
            key: item for key, item in value["rollout"]["rlt_feature_model"].items() if key != "model_path"
        },
        "schedule": value["algorithm"]["rlt_schedule"],
        "environment": {
            "env_type": env["env_type"],
            "wrap_obs_mode": env["wrap_obs_mode"],
            "task": env["init_params"]["id"],
            "control_mode": env["init_params"]["control_mode"],
            "policy_switch": env["rlt_policy_switch"],
        },
    }


def checkpoint_evaluation_metadata(cfg: Any, weights: str | Path) -> dict[str, Any]:
    return {"version": 1, "weights_sha256": weights_sha256(weights), "contract": evaluation_contract(cfg)}


def resolve_actor_checkpoint(path: str | Path | None) -> Path | None:
    """Resolve optional actor weights before constructing any rollout workers."""
    if path is None or path == "":
        return None
    if not isinstance(path, (str, Path)):
        raise ValueError("runner.ckpt_path must be an actor weights file path")
    weights = Path(path).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"runner.ckpt_path does not point to an actor weights file: {weights}")
    return weights


def validate_evaluation_checkpoint(cfg: Any) -> dict[str, Any]:
    """Fail closed on legacy/unbound assets; never infer readiness from filenames."""
    weights = resolve_actor_checkpoint(cfg["runner"].get("ckpt_path"))
    if weights is None:
        raise ValueError("Batched evaluation requires runner.ckpt_path from a saved Enactive actor checkpoint")
    if weights.name != "full_weights.pt" or weights.parent.name != "model_state_dict":
        raise ValueError("Batched evaluation requires actor/model_state_dict/full_weights.pt")
    sidecar = weights.parent.parent / "enactive-schedule-rank-0.pt"
    if not sidecar.is_file():
        raise ValueError("Batched evaluation requires the checkpoint schedule sidecar")
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    metadata = payload.get("evaluation")
    if not isinstance(metadata, dict) or metadata.get("version") != 1:
        raise ValueError("Legacy batched checkpoint lacks weight-bound evaluation metadata")
    digest = weights_sha256(weights)
    if metadata.get("weights_sha256") != digest:
        raise ValueError("Batched evaluation checkpoint weight digest mismatch")
    expected = evaluation_contract(cfg)
    if metadata.get("contract") != expected:
        raise ValueError("Batched evaluation feature, actor, schedule or route contract differs from its checkpoint")
    update_step = payload.get("update_step")
    validate_schedule_state(payload.get("schedule"), update_step=update_step)
    return {
        "checkpoint": str(weights),
        "weights_sha256": digest,
        "sidecar": str(sidecar),
        "contract_digest": contract_digest(expected),
        "update_step": update_step,
        "ready_for_online": update_step >= int(expected["schedule"]["warmup_post_collect_updates"]),
    }
