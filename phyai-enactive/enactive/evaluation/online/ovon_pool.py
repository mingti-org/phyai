"""Single-node HM3D-OVON dynamic evaluation pool."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from enactive.evaluation.online import pool_topology


def server_environment(args: argparse.Namespace, spec: pool_topology.PolicyServerSpec) -> dict[str, str]:
    return pool_topology.dagger_server_environment(args, spec)


def worker_environment(args: argparse.Namespace, spec: pool_topology.EnvWorkerSpec) -> dict[str, str]:
    is_dagger = "1" if args.mode == "dagger" else "0"
    return pool_topology.base_worker_environment(
        args,
        spec,
        backend="ovon",
        extra={
            "OVON_ROOT": str(Path(args.ovon_data_root).resolve()),
            "OVON_PYTHON": str(Path(args.ovon_python).resolve()),
            "OVON_CONFIG": str(Path(args.ovon_config).resolve()),
            "OVON_PROFILE": str(Path(args.ovon_profile).resolve()),
            "OVON_SCENES_DIR": str(Path(args.ovon_scenes_dir).resolve()),
            "OVON_SCENE_DATASET_CONFIG": str(Path(args.ovon_scene_dataset_config).resolve()),
            "OVON_SPLIT": args.eval_split,
            "OVON_SEED": str(args.env_seed),
            "OVON_ACTION_EXECUTE_HORIZON": str(args.action_execute_horizon),
            "OVON_COLLECTION": is_dagger,
            "OVON_SUBSET_ROOT": str(Path(args.ovon_subset_root).resolve()) if args.ovon_subset_root else "",
            "OVON_SELECTION_IDENTITY": str(getattr(args, "ovon_selection_identity", "")),
            "ENACTIVE_DAGGER_COLLECT": is_dagger,
        },
    )


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    from enactive.evaluation.online.dynamic_evaluation import run_ovon

    return run_ovon(args, sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = pool_topology.add_common_pool_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--ovon-data-root", required=True)
    p.add_argument("--ovon-python", required=True)
    p.add_argument("--ovon-config", default="")
    p.add_argument("--ovon-profile", default="")
    p.add_argument("--ovon-scenes-dir", required=True)
    p.add_argument("--ovon-scene-dataset-config", default="")
    p.add_argument("--ovon-subset-root", default="")
    p.add_argument("--ovon-selection-identity", default="")
    return pool_topology.add_objectnav_pool_args(
        p,
        eval_split_default="val_seen",
        eval_split_choices=("val_seen", "val_unseen_easy", "val_unseen_hard", "train"),
    )


def main() -> None:
    pool_topology.run_pool_cli(build_parser, run_pool)


if __name__ == "__main__":
    main()
