#!/usr/bin/env python3
"""Analyze InternVLA-N1 sensitivity to semantic-proxy current-frame occlusions."""

from __future__ import annotations

from internvlan1_replay_common import SEMANTIC_VARIANTS, parse_args, run_replay_analysis

OUTPUT_STEM = "internvla_n1_semantic_proxy_occlusion"


def main() -> None:
    args = parse_args()
    run_replay_analysis(
        args=args,
        requested_variants=SEMANTIC_VARIANTS,
        output_stem=OUTPUT_STEM,
        report_name=f"{OUTPUT_STEM}_report.txt",
    )


if __name__ == "__main__":
    main()
