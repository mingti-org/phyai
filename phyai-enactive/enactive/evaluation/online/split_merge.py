"""Shared identity and committed-result checks for distributed evaluation Runs."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable

from enactive.core.common.episode_scheduler_protocol import SCHEMA, stable_digest


def validate_split_paths(sources: list[Path], output: Path) -> tuple[list[Path], Path]:
    sources = [Path(path).resolve() for path in sources]
    output = Path(output).resolve()
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("sources must be distinct node Run directories")
    if any(output == source or source in output.parents or output in source.parents for source in sources):
        raise ValueError("output must not overlap any source Run directory or its ancestors")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory; preserve existing merge artifacts separately")
    return sources, output


def collect_split_results(
    sources: list[Path], expected: dict[str, dict], catalog_contract: dict,
    validate_result: Callable[[dict, Path, dict], None],
) -> tuple[list[Path], dict, dict]:
    """Verify disjoint complete populations before a backend publishes metrics."""
    common_contract = None
    common_portable = None
    seen: set[str] = set()
    results: list[Path] = []
    combined = {"status": "complete", "reason": "", "cleanup_errors": [], "episodes": {}}
    for source in sources:
        state, tasks = completed_node(source)
        contract = state["identity"]["contract"]
        if any(contract.get(key) != value for key, value in catalog_contract.items()):
            raise ValueError(f"source contract differs from full catalog: {source}")
        portable = portable_inference_contract(contract)
        if common_portable is None:
            common_contract, common_portable = contract, portable
        elif portable != common_portable:
            raise ValueError(
                "source inference contracts differ; model files without "
                f"SHA-256 fingerprints retain exact timestamp checks: {source}"
            )
        if seen.intersection(tasks):
            raise ValueError("source episode populations overlap")
        for key, task in tasks.items():
            if expected.get(key) != task:
                raise ValueError(f"source task differs from full catalog: {key}")
            result = committed_result_path(source, state, task)
            validate_result(task, result, contract)
            results.append(result)
            for attempt in state["episodes"][key].get("history", []):
                lease = attempt["lease"]
                lease["result_path"] = str(_local_attempt_result(source, key, lease["lease_id"]))
        seen.update(tasks)
        combined["episodes"].update(state["episodes"])
    if common_contract is None or seen != set(expected):
        raise ValueError("source episode populations do not cover the full catalog")
    return results, combined, common_contract


def tasks_by_key(tasks: list[dict]) -> dict[str, dict]:
    indexed = {task["key"]: task for task in tasks}
    if len(indexed) != len(tasks):
        raise ValueError("duplicate episode keys")
    return indexed


def completed_node(source: Path) -> tuple[dict, dict[str, dict]]:
    state = json.loads((source / "scheduler_state.json").read_text())
    manifest = json.loads((source / "run_manifest.json").read_text())
    if any(doc.get("status") != "complete" or doc.get("schema") != SCHEMA for doc in (state, manifest)):
        raise ValueError(f"source must be a complete dynamic Run: {source}")
    if state.get("cleanup_errors"):
        raise ValueError(f"source has cleanup errors: {source}")
    if not state.get("run_id") or any(
        state.get(key) != manifest.get(key) for key in ("run_id", "identity", "episodes")
    ):
        raise ValueError(f"source ledger/manifest mismatch: {source}")
    tasks = tasks_by_key(state["identity"]["tasks"])
    if set(state["episodes"]) != set(tasks):
        raise ValueError(f"source episode population differs from its identity: {source}")
    for key, task in tasks.items():
        row = state["episodes"][key]
        if row.get("task") != task or row.get("status") != "completed":
            raise ValueError(f"source has an inconsistent or incomplete task: {key}")
    return state, tasks


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value.lower())
    )


def portable_inference_contract(contract: dict) -> dict:
    """Ignore copy metadata only when content digests prove inference identity."""
    portable = dict(contract)
    if _is_sha256(contract.get("normalization_sha256")):
        portable.pop("normalization_path", None)
    model_files = contract.get("model_files")
    if isinstance(model_files, dict):
        model_files = {name: info for name, info in model_files.items() if name != "trainer_state.json"}
        if all(isinstance(info, dict) and _is_sha256(info.get("sha256")) for info in model_files.values()):
            model_files = {
                name: {key: value for key, value in info.items() if key != "mtime_ns"}
                for name, info in model_files.items()
            }
        portable["model_files"] = model_files
    return portable


def _local_attempt_result(source: Path, key: str, lease_id: object) -> Path:
    if not isinstance(lease_id, str) or not lease_id or lease_id in {".", ".."} or Path(lease_id).name != lease_id:
        raise ValueError("invalid lease ID")
    return source / "attempts" / stable_digest(key)[:20] / lease_id / "result.json"


def committed_result_path(source: Path, state: dict, task: dict) -> Path:
    lease = state["episodes"][task["key"]]["lease"]
    if lease.get("run_id") != state["run_id"] or any(lease.get(key) != value for key, value in task.items()):
        raise ValueError(f"current lease does not match its task: {task['key']}")
    lease_id = lease["lease_id"]
    # A copied Run keeps its original absolute pointer, but its local lease leaf moves.
    result = _local_attempt_result(source, task["key"], lease_id)
    pointer = json.loads((result.parent / "completion.json").read_text())
    if pointer != {"schema": SCHEMA, "key": task["key"], "lease_id": lease_id,
                   "result_path": lease["result_path"]}:
        raise ValueError(f"current lease completion pointer mismatch: {result}")
    return result
