"""Model and batch inputs recorded for the B8 attribution benchmarks."""

import hashlib
import json
from pathlib import Path

import yaml


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "outputs/training_analysis/pi05_manufacet_20261126/optimization/b8_attribution/frozen/fixture"
)


def load_frozen_model(fixture: Path) -> dict:
    root = fixture.parent
    checksums = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    names = [
        name for name in checksums
        if Path(name).name == name and name.startswith("enactive_layerwise__") and name.endswith(".yaml")
    ]
    if len(names) != 1:
        raise ValueError(f"Expected one layerwise model YAML in {root / 'sha256.json'}, found {names}")
    path = root / names[0]
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != checksums[path.name]:
        raise ValueError(f"Frozen model YAML checksum mismatch for {path}")
    return yaml.safe_load(contents)["model"]
