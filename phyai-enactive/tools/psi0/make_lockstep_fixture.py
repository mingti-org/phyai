from __future__ import annotations

import argparse
from pathlib import Path

from safetensors import safe_open
import torch

from tools.psi0.checkpoint import resolve_action_tensor_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic action-train fixtures.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--action-checkpoint")
    parser.add_argument("--action-horizon", type=int)
    parser.add_argument("--action-dim", type=int)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--rtc-max-delay",
        type=int,
        default=0,
        help="Official exclusive max_delay; 0 disables RTC fixtures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inferred_horizon = 16
    inferred_dim = 36
    if args.action_checkpoint:
        action_file = resolve_action_tensor_file(args.action_checkpoint)
        with safe_open(action_file, framework="pt", device="cpu") as handle:
            prefix = (
                "action_header."
                if "action_header.action_proj_in.dec_pos" in handle.keys()
                else ""
            )
            inferred_horizon = int(
                handle.get_slice(f"{prefix}action_proj_in.dec_pos").get_shape()[0]
            )
            inferred_dim = int(
                handle.get_slice(f"{prefix}action_proj_out.linear.weight").get_shape()[0]
            )
    if args.action_horizon is not None and int(args.action_horizon) != inferred_horizon:
        raise ValueError(
            f"Explicit action_horizon={args.action_horizon} differs from checkpoint={inferred_horizon}"
        )
    if args.action_dim is not None and int(args.action_dim) != inferred_dim:
        raise ValueError(f"Explicit action_dim={args.action_dim} differs from checkpoint={inferred_dim}")
    action_horizon = int(args.action_horizon or inferred_horizon)
    action_dim = int(args.action_dim or inferred_dim)
    if args.rtc_max_delay < 0 or args.rtc_max_delay > action_horizon:
        raise ValueError(
            "rtc_max_delay must be 0 or an exclusive upper bound within the action horizon"
        )
    if (
        min(
            args.num_steps,
            args.batch_size,
            args.sequence_length,
            action_horizon,
            action_dim,
            args.hidden_size,
        )
        <= 0
    ):
        raise ValueError("All fixture dimensions must be positive")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    for step in range(args.num_steps):
        payload = {
            "vlm_hidden_states": torch.randn(
                args.batch_size,
                args.sequence_length,
                args.hidden_size,
                generator=generator,
                dtype=torch.bfloat16,
            ),
            "attention_mask": torch.ones(
                args.batch_size,
                args.sequence_length,
                dtype=torch.float32,
            ),
            "state": torch.randn(
                args.batch_size,
                1,
                action_dim,
                generator=generator,
                dtype=torch.float32,
            ),
            "action": torch.randn(
                args.batch_size,
                action_horizon,
                action_dim,
                generator=generator,
                dtype=torch.float32,
            ),
            "action_mask": torch.ones(
                args.batch_size,
                action_horizon,
                action_dim,
                dtype=torch.float32,
            ),
            "noise": torch.randn(
                args.batch_size,
                action_horizon,
                action_dim,
                generator=generator,
                dtype=torch.float32,
            ),
            "sigmas": torch.rand(args.batch_size, generator=generator, dtype=torch.float32),
            "dropout_seed": args.seed + 10_000 + step,
        }
        if args.rtc_max_delay > 0:
            payload["rtc_prefix_lengths"] = torch.randint(
                low=0,
                high=args.rtc_max_delay,
                size=(args.batch_size,),
                generator=generator,
                dtype=torch.long,
            )
        torch.save(payload, output_dir / f"step-{step:06d}.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
