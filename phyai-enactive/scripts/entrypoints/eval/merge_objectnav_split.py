"""Merge complete disjoint HM3D or OVON node Runs against one native catalog."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from enactive.evaluation.online.dynamic_evaluation import make_tasks
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.evaluation_catalog import select_catalog
from enactive.evaluation.online.hm3d_results import merge_scheduled_hm3d_results, validate_hm3d
from enactive.evaluation.online.ovon_results import merge_scheduled_ovon_results, validate_ovon
from enactive.evaluation.online.split_merge import (
    collect_split_results,
    tasks_by_key,
    validate_split_paths,
)


def merge_split(*, backend: str, catalog: Path, sources: list[Path], output: Path) -> dict:
    if backend not in {"hm3d", "ovon"}:
        raise ValueError("backend must be hm3d or ovon")
    sources, output = validate_split_paths(sources, output)

    native = json.loads(Path(catalog).read_text())
    if native.get("backend") != backend:
        raise ValueError(f"catalog backend must be {backend}")
    episodes = select_catalog(native["episodes"], backend=backend)
    expected = tasks_by_key(make_tasks(native, episodes, backend))
    catalog_contract = {key: native[key] for key in ("backend", "split", "dataset_identity")}
    validator = validate_hm3d if backend == "hm3d" else validate_ovon
    results, combined, common_contract = collect_split_results(
        sources, expected, catalog_contract, lambda task, result, contract: validator(task, result),
    )

    output.mkdir(parents=True, exist_ok=True)
    merger = merge_scheduled_hm3d_results if backend == "hm3d" else merge_scheduled_ovon_results
    rows = merger(results, output, episodes, scheduler_state=combined)
    summary_path = output / "benchmark_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.pop("scheduler_state", None)
    summary["sources"] = [str(path) for path in sources]
    atomic_json(summary_path, summary)
    if not summary.get("complete") or len(rows) != len(expected):
        raise ValueError("native result merger did not produce a complete split")

    finished_at = datetime.now(timezone.utc).isoformat()
    benchmark_valid = bool(summary.get("benchmark_valid", True))
    manifest = {
        "schema": "objectnav_multinode_evaluation_v1",
        "status": (
            "complete" if benchmark_valid else "complete_with_invalid_benchmark_episodes"
        ),
        "finished_at": finished_at,
        "backend": backend,
        "eval_split": native["split"],
        "requested_total": len(expected),
        "completed_total": len(rows),
        "benchmark_valid": benchmark_valid,
        "invalid_benchmark_episode_count": len(
            summary.get("invalid_benchmark_episodes", [])
        ),
        "sources": [str(path) for path in sources],
        "contract": common_contract,
    }
    atomic_json(output / "run_manifest.json", manifest)
    marker = (
        f"EVALUATION_COMPLETE_{native['split']}"
        if benchmark_valid
        else f"EVALUATION_EXECUTION_COMPLETE_{native['split']}"
    )
    (output / marker).write_text(
        f"complete {finished_at}\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hm3d", "ovon"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    args = parser.parse_args()
    manifest = merge_split(backend=args.backend, catalog=args.catalog, sources=args.source, output=args.output)
    return 0 if manifest["benchmark_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
