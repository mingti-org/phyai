#!/usr/bin/env python3
"""Export data-owned metadata through the same resolved builder used by training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from transformers import HfArgumentParser

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.data.common.metadata import build_vla_metadata
from enactive.data.vla import build_vla_data, read_dataset_config
from enactive.training.sft.args import CoTrainDataArguments, ModelArguments
from enactive.training.sft.cli_config import load_cli_args_from_yaml
from enactive.training.sft.model_wiring import build_visual_memory_config


def export_metadata(
    config_path: str | Path, output_dir: str | Path, *, model_config_path: str | Path,
) -> Path:
    config = read_dataset_config(config_path)
    (model_args,) = HfArgumentParser(ModelArguments).parse_args_into_dataclasses(
        load_cli_args_from_yaml(str(model_config_path)),
    )
    data_args = CoTrainDataArguments()
    data_args.visual_memory_config = build_visual_memory_config(model_args)
    trajectory_representation = config.get("trajectory_representation", "step_delta")
    data = build_vla_data(
        config_path=config_path,
        config_data=config,
        data_args=data_args,
        training_args=SimpleNamespace(
            seed=int(config.get("seed", 42)), eval_strategy="no",
            per_device_train_batch_size=1, output_dir=str(output_dir),
        ),
        traj_repr=trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1, rank=0, is_main_process=True, inspect_sample=False,
    )
    if data.norm_stats is None and data.checkpoint_metadata is None:
        raise ValueError("Metadata export requires a trajectory source with resolved normalization statistics")
    payload = build_vla_metadata(vla_build=data, trajectory_representation=trajectory_representation)
    output = Path(output_dir) / "metadata.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Current Data YAML using registered adapters.")
    parser.add_argument("--model-config", required=True, help="Model YAML owning the visual history contract.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = export_metadata(args.config, args.output_dir, model_config_path=args.model_config)
    print(f"Saved resolved data metadata to {output}")


if __name__ == "__main__":
    main()
