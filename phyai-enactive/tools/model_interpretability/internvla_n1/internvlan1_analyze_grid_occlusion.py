#!/usr/bin/env python3
"""Analyze InternVLA-N1 sensitivity to current-frame grid occlusion."""

from __future__ import annotations

from internvlan1_replay_common import OCCLUSION_VARIANTS, parse_args, run_replay_analysis

OUTPUT_STEM = "internvla_n1_grid_occlusion"


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=OCCLUSION_VARIANTS,
        output_stem=OUTPUT_STEM,
        report_name=f"{OUTPUT_STEM}_report.txt",
    )


if __name__ == "__main__":
    main()
