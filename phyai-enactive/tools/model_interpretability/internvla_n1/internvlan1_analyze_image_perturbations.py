#!/usr/bin/env python3
"""Analyze InternVLA-N1 sensitivity to full-image perturbations on Enactive closed-loop snapshot states."""

from __future__ import annotations

from internvlan1_replay_common import IMAGE_VARIANTS, parse_args, run_replay_analysis

OUTPUT_STEM = "internvla_n1_image_perturbations"


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=IMAGE_VARIANTS,
        output_stem=OUTPUT_STEM,
        report_name=f"{OUTPUT_STEM}_report.txt",
    )


if __name__ == "__main__":
    main()
