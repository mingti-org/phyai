#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tools.openpi import pi05_mapper as mapper
from enactive.modeling.models.common.registry import load_enactive_model


REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check OpenPI pi0.5 -> layerwise action-flow weight mapping.")
    parser.add_argument("--openpi-checkpoint", required=True, help="OpenPI PyTorch checkpoint file/dir.")
    parser.add_argument("--enactive-checkpoint", required=True, help="layerwise action-flow checkpoint dir using the split_per_norm adaRMS layout.")
    parser.add_argument("--save-mapped", default=None, help="Optional output .pt path for mapped state_dict.")
    parser.add_argument(
        "--scope",
        choices=("generator", "full"),
        default="full",
        help="Map only the generator stack, or full LayerwiseModel state including the understander.",
    )
    parser.add_argument("--strict-unmapped", action="store_true", help="Fail if any OpenPI keys are unmapped.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    openpi_state = mapper.load_openpi_pi05_generator_state_dict(args.openpi_checkpoint)
    if args.scope == "generator":
        mapped, report = mapper.map_openpi_pi05_generator_state_dict(
            openpi_state,
            target_prefix="generator.flow_model",
            strict_unmapped=bool(args.strict_unmapped),
        )
    else:
        mapped, report = mapper.map_openpi_pi05_full_state_dict(
            openpi_state,
            generator_prefix="generator.flow_model",
            understander_key_base="understander",
            strict_unmapped=bool(args.strict_unmapped),
        )

    model = load_enactive_model(args.enactive_checkpoint, model_type="layerwise", torch_dtype=torch.float32)
    missing, unexpected = model.load_state_dict(mapped, strict=False)

    print(f"scope={args.scope}")
    mapped_keys = len(mapped)
    print(f"mapped_keys={mapped_keys}")
    print(f"unmapped_openpi_keys={len(report.unmapped)}")
    print(f"load_missing_keys={len(missing)}")
    print(f"load_unexpected_keys={len(unexpected)}")
    if unexpected:
        print("unexpected:")
        for key in unexpected[:50]:
            print(f"  {key}")
    if report.unmapped:
        print("unmapped sample:")
        for key in report.unmapped[:50]:
            print(f"  {key}")

    if args.save_mapped:
        output = Path(args.save_mapped).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(mapped, output)
        print(f"saved_mapped={output}")


if __name__ == "__main__":
    main()
