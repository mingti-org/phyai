#!/usr/bin/env python3
"""Analyze OneVLA sensitivity to current/history frame perturbations."""

from __future__ import annotations

from onevla_replay_common import TEMPORAL_VARIANTS, parse_args, run_replay_analysis


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=TEMPORAL_VARIANTS,
        output_stem="onevla_temporal_perturbations",
    )


if __name__ == "__main__":
    main()
