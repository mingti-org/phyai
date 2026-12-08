"""Mode names shared by Habitat RL recipe validation and execution."""

from typing import Any


def resolve_stop_gate_mode(value: Any) -> str:
    modes = {
        "": "raw",
        "raw": "raw",
        "none": "raw",
        "off": "raw",
        "guard": "guarded",
        "guarded": "guarded",
        "no_early": "no_early_stop",
        "no_early_stop": "no_early_stop",
    }
    mode = str(value).strip().lower()
    if mode not in modes:
        raise ValueError(f"env.stop_gate.mode must be raw, guarded, or no_early_stop, got {value!r}")
    return modes[mode]
