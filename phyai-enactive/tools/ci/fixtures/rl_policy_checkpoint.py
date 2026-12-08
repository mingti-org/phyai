import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from enactive.core.checkpoint.schema import CHECKPOINT_MANIFEST_SCHEMA, CHECKPOINT_MANIFEST_VERSION
from tools.ci.fixtures.checkpoint_config import action_flow_checkpoint_config


def write_rl_policy_checkpoint(
    root: Path, *, width: int = 4, horizon: int = 16, steps: int = 6, representation: str = "step_delta"
) -> Path:
    root.mkdir(parents=True)
    config = {
        **action_flow_checkpoint_config(),
        "prompt_path": "nav_prompt.py",
        "visual_memory": {"type": "native", "history": {"num_frames": 2, "views": ["front"], "sampling": {"mode": "latest"}}},
        "dit_config": {"generator_cfg": {"action_horizon": horizon, "action_dim": 32, "max_num_embodiments": 32}},
    }
    runtime = {
        "artifact_stage": "initialization",
        "valid_action_dim": width,
        "action_horizon": horizon,
        "num_inference_steps": steps,
        "trajectory_representation": representation,
        "embodiment_id": 3,
        "key_action_horizon": 7,
        "canonical_history_target_path_length_m": None,
    }
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "runtime": runtime,
    }
    state_stats = {"min": [-1.0] * 4, "max": [1.0] * 4}
    action_stats = {key: [bound] * width for key, bound in (("min", -1.0), ("max", 1.0), ("q01", -0.5), ("q99", 0.5))}
    action_key = "abs_pose" if representation == "chunk_anchor" else "delta_pose"
    metadata = {"drone": {"statistics": {"state": {"drone": state_stats}, "action": {action_key: action_stats}}}}
    for filename, value in (("config.json", config), ("checkpoint_manifest.json", manifest), ("vla_metadata.json", metadata)):
        (root / filename).write_text(json.dumps(value), encoding="utf-8")
    prompt = Path(__file__).resolve().parents[3] / "scripts/configs/prompts/cot_10img.py"
    (root / "nav_prompt.py").write_bytes(prompt.read_bytes())
    save_file({"placeholder.weight": torch.ones(1)}, root / "model.safetensors")
    return root
