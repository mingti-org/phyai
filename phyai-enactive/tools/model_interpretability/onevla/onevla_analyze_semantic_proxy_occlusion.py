#!/usr/bin/env python3
"""Analyze OneVLA sensitivity to semantic-proxy current-frame occlusions."""

from __future__ import annotations

from onevla_replay_common import SEMANTIC_VARIANTS, parse_args, run_replay_analysis

OUTPUT_STEM = "onevla_semantic_proxy_occlusion"


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=SEMANTIC_VARIANTS,
        output_stem=OUTPUT_STEM,
    )


if __name__ == "__main__":
    main()
