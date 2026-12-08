#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a deterministic model input and flow noise for Pi0.5 parity.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--action-horizon", type=int, required=True)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260520)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action_horizon <= 0 or args.action_dim <= 0:
        raise ValueError("action horizon and dimension must be positive")

    rng = np.random.default_rng(args.seed)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenized_prompt = np.zeros((1, 200), dtype=np.int64)
    tokenized_prompt[:, 0] = 2
    tokenized_prompt[:, 1:40] = rng.integers(3, 32_000, size=(1, 39), dtype=np.int64)
    tokenized_prompt_mask = np.zeros((1, 200), dtype=np.bool_)
    tokenized_prompt_mask[:, :40] = True
    base_image = rng.uniform(-1.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    left_wrist_image = rng.uniform(-1.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    np.savez_compressed(
        output,
        contract=np.asarray("enactive.openpi.pi05.model-input.v1"),
        seed=np.asarray(args.seed, dtype=np.int64),
        base_0_rgb=base_image,
        left_wrist_0_rgb=left_wrist_image,
        right_wrist_0_rgb=np.zeros_like(base_image),
        image_mask_base_0_rgb=np.asarray([True]),
        image_mask_left_wrist_0_rgb=np.asarray([True]),
        image_mask_right_wrist_0_rgb=np.asarray([False]),
        state=rng.uniform(-0.75, 0.75, size=(1, args.action_dim)).astype(np.float32),
        tokenized_prompt=tokenized_prompt,
        tokenized_prompt_mask=tokenized_prompt_mask,
        noise=rng.standard_normal(size=(1, args.action_horizon, args.action_dim), dtype=np.float32),
    )
    print(f"saved_fixture={output}")


if __name__ == "__main__":
    main()
