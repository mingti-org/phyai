"""Multi-GPU Habitat evaluation and DAgger worker pool."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from enactive.evaluation.online import pool_topology


def parse_episode_ids(value: str) -> list[str]:
    """Parse comma-separated ids, including inclusive numeric ranges."""
    episode_ids: list[str] = []
    for token in (part.strip() for part in value.split(",")):
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            if start_text.isdigit() and end_text.isdigit():
                start, end = int(start_text), int(end_text)
                if end < start:
                    raise ValueError(f"Invalid episode id range: {token}")
                episode_ids.extend(str(index) for index in range(start, end + 1))
                continue
        episode_ids.append(token)
    return list(dict.fromkeys(episode_ids))


def server_environment(args: argparse.Namespace, spec: pool_topology.PolicyServerSpec) -> dict[str, str]:
    return pool_topology.dagger_server_environment(
        args, spec, dagger_dir="dagger_samples", always_set_flag=False
    )


def resolve_habitat_python(args: argparse.Namespace) -> str:
    """Locate the interpreter without dereferencing its virtualenv symlink."""
    configured = args.habitat_python or os.environ.get("HABITAT_PYTHON") or ".venv/bin/python"
    return str((Path(args.repo) / Path(configured).expanduser()).absolute())


def scalevln_environment(args: argparse.Namespace) -> dict[str, str]:
    root = os.environ.get("SCALEVLN_ROOT")
    if root and not Path(root).is_absolute():
        return {"SCALEVLN_ROOT": str(Path(args.repo).absolute() / root)}
    return {}


def worker_environment(args: argparse.Namespace, spec: pool_topology.EnvWorkerSpec) -> dict[str, str]:
    extra: dict[str, str] = {
        "IDS": "",
        "HABITAT_CONFIG": args.habitat_config,
        "HABITAT_EVAL_SPLIT": args.eval_split,
        "HABITAT_PYTHON": resolve_habitat_python(args),
        "SUCCESS_DISTANCE": str(args.success_distance),
        "HABITAT_SHARD_RANK": "0",
        "HABITAT_NUM_SHARDS": "1",
        "MAX_EVAL_EPISODES": "0",
        **scalevln_environment(args),
    }
    if args.mode == "dagger":
        extra["ENACTIVE_DAGGER_COLLECT"] = "1"
        extra["HABITAT_DAGGER_TEACHER_MODE"] = "habitat_replay"
    return pool_topology.base_worker_environment(
        args,
        spec,
        backend="habitat",
        include_client_python=False,
        extra=extra,
        pop_keys=("HABITAT_EXCLUDE_EPISODE_IDS_FILE",),
    )


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    from enactive.evaluation.online.dynamic_evaluation import run_habitat

    return run_habitat(args, sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = pool_topology.add_common_pool_args(
        argparse.ArgumentParser(description=__doc__), include_episode_indices=False
    )
    p.add_argument("--ids", default="")
    p.add_argument("--habitat-config", default="scripts/eval/configs/vln_r2r_no_oracle.yaml")
    p.add_argument("--eval-split", default="val_unseen")
    p.add_argument("--habitat-python")
    p.add_argument("--success-distance", type=float, default=1.0)
    p.add_argument("--mode", choices=["eval", "dagger"], default="eval")
    return p


def main() -> None:
    args = build_parser().parse_args()
    pool_topology.validate_common_pool_args(args, strict_threads=True)
    args.episode_ids = parse_episode_ids(args.ids)
    print(json.dumps(run_pool(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["parse_episode_ids", "run_pool"]
