#!/usr/bin/env python3
"""Create a fixed real LIBERO training batch for OpenPI/Enactive parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from enactive.data.trajectory.libero import OpenPILiberoDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/openpi/libero")
    parser.add_argument("--tokenizer-model", default="datasets/openpi/paligemma_tokenizer.model")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--time", type=float, default=0.625)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = OpenPILiberoDataset(
        args.dataset,
        tokenizer_model=args.tokenizer_model,
        require_all_episodes=False,
    )
    sample = dataset[args.index]
    rng = np.random.default_rng(args.seed)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        contract=np.asarray("enactive.openpi.pi05.training-input.v1"),
        input_ids=sample["input_ids"][None],
        attention_mask=sample["attention_mask"][None],
        position_ids=sample["position_ids"][None],
        pixel_values=sample["pixel_values"][None],
        state=sample["state"][None],
        actions=sample["actions"][None],
        action_mask=sample["action_mask"][None],
        noise=rng.standard_normal((1, 10, 32), dtype=np.float32),
        time=np.asarray([args.time], dtype=np.float32),
        augmentation_seed=np.asarray(args.seed, dtype=np.int64),
        sample_meta=np.asarray(json.dumps(sample["sample_meta"], default=lambda value: value.tolist())),
    )
    print(f"saved_training_fixture={output}")
    print(f"sample_meta={sample['sample_meta']}")


if __name__ == "__main__":
    main()
