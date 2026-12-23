"""Route the original StarWAM checkpoints through PHYAI loaders."""

from pathlib import Path

import torch
from torch import nn

from phyai.weights.loader import LoadReport, WeightLoadSession, load_pretrained
from phyai.models.starwam.configuration_starwam import StarWAMConfig


def wam_weight_remap(name: str) -> str:
    while name.startswith(("module.", "model.", "_orig_mod.")):
        name = name.split(".", 1)[1]
    return name.replace(".ffn.0.", ".ffn.fc1.").replace(".ffn.2.", ".ffn.fc2.")


def starwam_weight_remap(name: str, framework: str) -> str | None:
    name = wam_weight_remap(name)
    if name.startswith("backbone.vae.") or ".block." in name:
        return None
    name = name.replace(".ff.net.0.proj.", ".ff.fc1.").replace(".ff.net.2.", ".ff.fc2.")
    if framework == "shared_dit":
        if name.startswith("backbone.dit."):
            return None
        return name.replace("shared_dit.", "video.", 1)
    if name.startswith("mot.experts."):
        return name.removeprefix("mot.experts.")
    if name.startswith("backbone.dit."):
        return "video." + name.removeprefix("backbone.dit.")
    if name.startswith("action_expert."):
        return "action." + name.removeprefix("action_expert.")
    return name


def load_starwam_weights(
    model: nn.Module, path: str | Path, config: StarWAMConfig
) -> LoadReport:
    path = Path(path)
    aliases = set()

    def remap(name: str) -> str | None:
        key = starwam_weight_remap(name, config.framework)
        if config.framework == "mot" and key is not None:
            if key in aliases and key.startswith(("video.", "action.")):
                return None
            aliases.add(key)
        return key

    if path.is_dir() and (path / "model.pt").is_file():
        path = path / "model.pt"
    if path.suffix not in {".pt", ".pth", ".bin"}:
        return load_pretrained(model, path, remap=remap, strict=True)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    session = WeightLoadSession(model, remap=remap, source_label=path.name)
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
