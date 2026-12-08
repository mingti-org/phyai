#!/usr/bin/env python3
"""Analyze OneVLA sensitivity to current-frame grid occlusion."""

from __future__ import annotations

from onevla_replay_common import OCCLUSION_VARIANTS, parse_args, run_replay_analysis

OUTPUT_STEM = "onevla_grid_occlusion"


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=OCCLUSION_VARIANTS,
        output_stem=OUTPUT_STEM,
    )


if __name__ == "__main__":
    main()
