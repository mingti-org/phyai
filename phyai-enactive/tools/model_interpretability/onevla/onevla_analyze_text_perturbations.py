#!/usr/bin/env python3
"""Analyze OneVLA sensitivity to instruction perturbations on Enactive closed-loop snapshot states."""

from __future__ import annotations

from onevla_replay_common import TEXT_VARIANTS, parse_args, run_replay_analysis


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=TEXT_VARIANTS,
        output_stem="onevla_text_perturbations",
    )


if __name__ == "__main__":
    main()
