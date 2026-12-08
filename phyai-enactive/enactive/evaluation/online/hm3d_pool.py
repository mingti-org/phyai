"""Single-node HM3D ObjectNav dynamic evaluation pool."""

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
        backend="hm3d",
        extra={
            "HM3D_ROOT": str(Path(args.hm3d_root).resolve()),
            "HM3D_PYTHON": str(Path(args.hm3d_python).resolve()),
            "HM3D_CONFIG": str(Path(args.hm3d_config).resolve()),
            "HM3D_PROFILE": str(Path(args.hm3d_profile).resolve()) if args.hm3d_profile else "",
            "HM3D_SPLIT": args.eval_split,
            "HM3D_MAX_STEPS": str(args.env_max_steps or ""),
            "HM3D_SEED": str(args.env_seed),
            "HM3D_ACTION_EXECUTE_HORIZON": str(args.action_execute_horizon),
            "HM3D_COLLECTION": is_dagger,
            "HM3D_SUBSET_ROOT": str(Path(args.hm3d_subset_root).resolve()) if args.hm3d_subset_root else "",
            "HM3D_SELECTION_IDENTITY": str(getattr(args, "hm3d_selection_identity", "")),
            "ENACTIVE_DAGGER_COLLECT": is_dagger,
        },
    )


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    from enactive.evaluation.online.dynamic_evaluation import run_hm3d

    return run_hm3d(args, sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = pool_topology.add_common_pool_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--hm3d-root", required=True)
    p.add_argument("--hm3d-python", required=True)
    p.add_argument("--hm3d-config", required=True)
    p.add_argument("--hm3d-profile", default="")
    p.add_argument("--hm3d-subset-root", default="")
    p.add_argument("--hm3d-selection-identity", default="")
    return pool_topology.add_objectnav_pool_args(p, eval_split_default="val", include_env_max_steps=True)


def main() -> None:
    pool_topology.run_pool_cli(build_parser, run_pool)


if __name__ == "__main__":
    main()
