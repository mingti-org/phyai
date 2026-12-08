"""Merge completed dynamic Habitat node Runs against one full native catalog."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from enactive.evaluation.online.dynamic_evaluation import make_tasks, validate_habitat
from enactive.core.common.episode_scheduler_protocol import atomic_json, stable_digest
from enactive.evaluation.online.evaluation_catalog import select_catalog
from enactive.evaluation.online.habitat_results import merge_habitat_results
from enactive.evaluation.online.split_merge import (
    collect_split_results,
    tasks_by_key,
    validate_split_paths,
)


def merge_split(*, catalog: Path, sources: list[Path], output: Path) -> dict:
    """Validate every node and its committed population before publishing output."""
    sources, output = validate_split_paths(sources, output)

    native = json.loads(Path(catalog).read_text())
    if native.get("backend") != "habitat":
        raise ValueError("catalog backend must be habitat")
    episodes = select_catalog(native["episodes"], backend="habitat")
    expected = tasks_by_key(make_tasks(native, episodes, "habitat"))
    if not expected:
        raise ValueError("full Habitat catalog must contain at least one episode")
    catalog_contract = {"backend": "habitat", "split": native["split"],
                        "dataset_identity": native["dataset_identity"],
                        "ndtw_contract": native.get("ndtw_contract"),
                        "native_config_digest": stable_digest(native["native_config"])}

    def validate_result(task: dict, result: Path, contract: dict) -> None:
        threshold = float(contract["success_distance"])
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("native success distance must be finite and positive")
        validate_habitat(task, result)
        if float(json.loads(result.read_text())["success_distance"]) != threshold:
            raise ValueError(f"native result threshold differs from source contract: {result}")

    results, _, common_contract = collect_split_results(sources, expected, catalog_contract, validate_result)
    rows = merge_habitat_results(
        results, output, native_success_distance_m=float(common_contract["success_distance"]),
    )

    atomic_json(output / "coverage.json", {
        "expected": len(expected), "completed": len(rows), "missing": [], "unexpected": [],
    })
    finished_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "status": "complete", "finished_at": finished_at, "eval_split": native["split"],
        "requested_total": len(expected), "completed_total": len(rows),
        "num_sources": len(sources), "sources": [str(path) for path in sources],
        "contract": common_contract,
    }
    atomic_json(output / "run_manifest.json", manifest)
    (output / f"EVALUATION_COMPLETE_{native['split']}").write_text(
        f"complete {finished_at}\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True, help="Full native_catalog JSON for this split")
    parser.add_argument("--source", type=Path, action="append", required=True, help="Completed dynamic node Run")
    args = parser.parse_args()
    merge_split(catalog=args.catalog, sources=args.source, output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
