from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from enactive.modeling.models.common.registry import load_enactive_model
from enactive.core.common.artifacts import file_sha256 as _sha256


ASSET_ROOT = Path(__file__).resolve().parent / "fixtures" / "smoke"



def prepare_smoke(workspace: str | Path, *, force: bool = False) -> dict[str, Any]:
    workspace_path = Path(workspace).resolve()
    checkpoint_source = ASSET_ROOT / "checkpoint"
    data_source = ASSET_ROOT / "episodes.jsonl"
    if not (checkpoint_source / "config.json").is_file() or not (checkpoint_source / "model.safetensors").is_file():
        raise FileNotFoundError(f"Packaged smoke checkpoint is incomplete: {checkpoint_source}")
    checkpoint_target = workspace_path / "checkpoint"
    data_target = workspace_path / "episodes.jsonl"
    if workspace_path.exists() and any(workspace_path.iterdir()) and not force:
        raise FileExistsError(f"smoke workspace is not empty: {workspace_path}; use --force")
    workspace_path.mkdir(parents=True, exist_ok=True)
    if checkpoint_target.exists():
        shutil.rmtree(checkpoint_target)
    shutil.copytree(checkpoint_source, checkpoint_target)
    shutil.copy2(data_source, data_target)
    manifest = {
        "format": "enactive-smoke-v1",
        "checkpoint": str(checkpoint_target),
        "data": str(data_target),
        "checkpoint_sha256": _sha256(checkpoint_target / "model.safetensors"),
        "sample_count": sum(1 for line in data_target.read_text(encoding="utf-8").splitlines() if line.strip()),
    }
    (workspace_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def run_smoke(workspace: str | Path) -> dict[str, Any]:
    workspace_path = Path(workspace).resolve()
    checkpoint = workspace_path / "checkpoint"
    data_path = workspace_path / "episodes.jsonl"
    if not checkpoint.is_dir() or not data_path.is_file():
        raise FileNotFoundError(f"smoke fixture is not prepared in {workspace_path}")

    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    state = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    goal = torch.tensor([row["goal"] for row in rows], dtype=torch.float32)
    expected = torch.tensor([row["expected_endpoint"] for row in rows], dtype=torch.float32)
    model = load_enactive_model(str(checkpoint), model_type="tiny").eval()
    with torch.no_grad():
        output = model.get_action({"state": state, "goal": goal})
    prediction = output["action_pred"][:, -1, : expected.shape[-1]].cpu()
    error = prediction - expected
    max_abs_error = float(error.abs().max().item())
    result = {
        "ok": max_abs_error <= 1e-6,
        "sample_count": len(rows),
        "checkpoint": str(checkpoint),
        "data": str(data_path),
        "endpoint_mse": float(error.square().mean().item()),
        "max_abs_error": max_abs_error,
        "predictions": [
            {"id": row["id"], "endpoint": [float(value) for value in pred.tolist()]}
            for row, pred in zip(rows, prediction, strict=True)
        ],
    }
    (workspace_path / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result
