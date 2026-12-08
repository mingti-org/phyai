#!/usr/bin/env python3
"""Analyze OneVLA sensitivity to full-image perturbations on Enactive closed-loop snapshot states."""

from __future__ import annotations

from onevla_replay_common import IMAGE_VARIANTS, parse_args, run_replay_analysis


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=IMAGE_VARIANTS,
        output_stem="onevla_image_perturbations",
    )


if __name__ == "__main__":
    main()
