"""Route the original FastWAM checkpoints through PHYAI loaders."""

from pathlib import Path

import torch
from torch import nn

from phyai.weights.loader import LoadReport, WeightLoadSession, load_pretrained


def wam_weight_remap(name: str) -> str:
    while name.startswith(("module.", "model.", "_orig_mod.")):
        name = name.split(".", 1)[1]
    return name.replace(".ffn.0.", ".ffn.fc1.").replace(".ffn.2.", ".ffn.fc2.")


def fastwam_weight_remap(name: str) -> str:
    return wam_weight_remap(name).removeprefix("mot.").removeprefix("mixtures.")


def load_fastwam_weights(model: nn.Module, path: str | Path) -> LoadReport:
    path = Path(path)
    if path.is_dir() and (path / "model.pt").is_file():
        path = path / "model.pt"
    if path.suffix not in {".pt", ".pth", ".bin"}:
        return load_pretrained(model, path, remap=fastwam_weight_remap, strict=True)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    session = WeightLoadSession(
        model, remap=fastwam_weight_remap, source_label=path.name
    )
    if "mot" in payload:
        session.load(payload["mot"])
        if "proprio_encoder" in payload:
            session.load(
                (f"proprio_encoder.{key}", value)
                for key, value in payload["proprio_encoder"].items()
            )
    else:
        for wrapper in ("model_state_dict", "module", "state_dict"):
            if isinstance(payload.get(wrapper), dict):
                payload = payload[wrapper]
                break
        session.load(
            (key, value)
            for key, value in payload.items()
            if isinstance(value, torch.Tensor)
        )
    return session.finish(strict=True)
