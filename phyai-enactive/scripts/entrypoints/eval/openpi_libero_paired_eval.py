#!/usr/bin/env python3
"""Run official Pi0.5 and converted layerwise action-flow policies on the same LIBERO episodes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from enactive.core.common.executables import resolve_executable


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EVAL_STAGE_ORDER = ("enactive", "openpi-reference")
PUBLISHED_REFERENCE = {
    "libero_spatial": 0.988,
    "libero_object": 0.982,
    "libero_goal": 0.980,
    "libero_10": 0.924,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--official-checkpoint", required=True)
    parser.add_argument("--openpi-root", default="../reference/openpi")
    parser.add_argument("--openpi-python", default=".openpi-official-venv/bin/python")
    parser.add_argument("--libero-python", default=".libero-eval-venv/bin/python")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        help="Run suites concurrently on these GPUs; --gpu remains the single-GPU fallback.",
    )
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--inference-runtime")
    parser.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--average-tolerance-pp", type=float, default=2.0)
    parser.add_argument("--suite-tolerance-pp", type=float, default=4.0)
    parser.add_argument("--official-published-tolerance-pp", type=float, default=3.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _resolve(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _tail(path: Path, lines: int = 80) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _resolve_gpus(gpu: int, gpus: list[int] | None) -> tuple[int, ...]:
    selected = tuple(gpus) if gpus else (gpu,)
    if not selected or len(selected) > len(SUITES):
        raise ValueError(f"LIBERO paired eval requires 1-{len(SUITES)} GPUs, got {selected}")
    if any(device < 0 for device in selected):
        raise ValueError(f"GPU indices must be non-negative, got {selected}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"GPU indices must be unique, got {selected}")
    return selected


def _partition_suites(gpus: tuple[int, ...]) -> tuple[tuple[int, tuple[str, ...]], ...]:
    return tuple((gpu, tuple(SUITES[index :: len(gpus)])) for index, gpu in enumerate(gpus))


@dataclass(frozen=True)
class SuiteWorker:
    gpu: int
    port: int
    suites: tuple[str, ...]
    command: tuple[str, ...]
    summary_path: Path
    log_path: Path


def _build_stage_workers(
    *,
    runner_python: str,
    suite_script: Path,
    backend: str,
    checkpoint: Path,
    output: Path,
    common: list[str],
    assignments: tuple[tuple[int, tuple[str, ...]], ...],
    base_port: int,
) -> tuple[SuiteWorker, ...]:
    workers: list[SuiteWorker] = []
    for index, (gpu, suites) in enumerate(assignments):
        worker_name = f"worker-{index:02d}-gpu-{gpu}"
        process_output = output / "_workers" / worker_name
        summary_path = process_output / "summary.json"
        log_path = process_output / "driver.log"
        command = (
            runner_python,
            str(suite_script),
            "--server-backend",
            backend,
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--process-output",
            str(process_output),
            "--summary-path",
            str(summary_path),
            "--suites",
            *suites,
            "--gpu",
            str(gpu),
            "--port",
            str(base_port + index),
            *common,
        )
        workers.append(
            SuiteWorker(
                gpu=gpu,
                port=base_port + index,
                suites=suites,
                command=command,
                summary_path=summary_path,
                log_path=log_path,
            )
        )
    return tuple(workers)


def _stage_summary_is_current(
    summary_path: Path,
    *,
    expected_checkpoint: Path,
    expected_backend: str,
    force: bool,
) -> bool:
    if force or not summary_path.is_file():
        return False
    existing = _read_json(summary_path)
    existing_checkpoint = Path(str(existing.get("checkpoint", ""))).expanduser()
    return bool(
        existing.get("complete") is True
        and existing.get("schema") == "enactive.openpi.libero-eval.v2"
        and existing.get("server_backend") == expected_backend
        and existing_checkpoint.resolve() == expected_checkpoint.resolve()
    )


def _stop_worker(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=90)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _merge_worker_summaries(
    workers: tuple[SuiteWorker, ...],
    output_path: Path,
    *,
    expected_checkpoint: Path,
    expected_backend: str,
) -> dict[str, Any]:
    suites: dict[str, Any] = {}
    common_settings: dict[str, Any] | None = None
    first: dict[str, Any] | None = None
    for worker in workers:
        summary = _read_json(worker.summary_path)
        checkpoint = Path(str(summary.get("checkpoint", ""))).expanduser()
        if (
            summary.get("schema") != "enactive.openpi.libero-eval.v2"
            or summary.get("server_backend") != expected_backend
            or checkpoint.resolve() != expected_checkpoint.resolve()
            or summary.get("complete") is not True
        ):
            raise ValueError(f"Invalid or incomplete LIBERO worker summary: {worker.summary_path}")
        worker_suites = summary.get("suites")
        settings = summary.get("settings")
        if not isinstance(worker_suites, dict) or set(worker_suites) != set(worker.suites):
            raise ValueError(f"Worker {worker.log_path} returned unexpected suites: {worker_suites}")
        if not isinstance(settings, dict) or settings.get("suites") != list(worker.suites):
            raise ValueError(f"Worker {worker.log_path} returned unexpected settings: {settings}")
        comparable_settings = {key: value for key, value in settings.items() if key != "suites"}
        if common_settings is None:
            common_settings = comparable_settings
            first = summary
        elif comparable_settings != common_settings:
            raise ValueError(f"LIBERO workers used different settings: {worker.summary_path}")
        overlap = set(suites).intersection(worker_suites)
        if overlap:
            raise ValueError(f"LIBERO suites were evaluated more than once: {sorted(overlap)}")
        suites.update(worker_suites)
    if first is None or common_settings is None or set(suites) != set(SUITES):
        raise ValueError(f"Parallel LIBERO stage did not cover all suites: {sorted(suites)}")
    ordered_suites = {suite: suites[suite] for suite in SUITES}
    rates = [float(ordered_suites[suite]["success_rate"]) for suite in SUITES]
    average = sum(rates) / len(rates)
    merged = {
        "schema": "enactive.openpi.libero-eval.v2",
        "server_backend": expected_backend,
        "checkpoint": str(expected_checkpoint),
        "openpi_root": first["openpi_root"],
        "official_runner": first["official_runner"],
        "suites": ordered_suites,
        "settings": {"suites": list(SUITES), **common_settings},
        "execution": {
            "mode": "suite_parallel",
            "workers": [
                {"gpu": worker.gpu, "port": worker.port, "suites": list(worker.suites)} for worker in workers
            ],
        },
        "average_success_rate": average,
        "average_success_rate_percent": average * 100.0,
        "complete": True,
    }
    _atomic_json(output_path, merged)
    return merged


def _run_parallel_suite_stage(
    workers: tuple[SuiteWorker, ...],
    summary_path: Path,
    *,
    expected_checkpoint: Path,
    expected_backend: str,
    force: bool,
    cwd: Path,
) -> None:
    if _stage_summary_is_current(
        summary_path,
        expected_checkpoint=expected_checkpoint,
        expected_backend=expected_backend,
        force=force,
    ):
        return
    processes: list[tuple[SuiteWorker, subprocess.Popen[Any]]] = []
    logs = []
    try:
        for worker in workers:
            worker.log_path.parent.mkdir(parents=True, exist_ok=True)
            log = worker.log_path.open("w", encoding="utf-8")
            logs.append(log)
            process = subprocess.Popen(
                list(worker.command),
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            processes.append((worker, process))
        pending = set(range(len(processes)))
        while pending:
            for index in tuple(pending):
                worker, process = processes[index]
                returncode = process.poll()
                if returncode is None:
                    continue
                pending.remove(index)
                if returncode != 0:
                    for other_index in pending:
                        _stop_worker(processes[other_index][1])
                    raise RuntimeError(
                        f"LIBERO worker failed with code {returncode} on GPU {worker.gpu}:\n{_tail(worker.log_path)}"
                    )
            if pending:
                time.sleep(1.0)
        _merge_worker_summaries(
            workers,
            summary_path,
            expected_checkpoint=expected_checkpoint,
            expected_backend=expected_backend,
        )
    except BaseException:
        for _, process in processes:
            _stop_worker(process)
        raise
    finally:
        for log in logs:
            log.close()


def _mcnemar_exact_two_sided(official_only: int, enactive_only: int) -> float:
    discordant = int(official_only) + int(enactive_only)
    if discordant == 0:
        return 1.0
    tail = min(int(official_only), int(enactive_only))
    probability = sum(math.comb(discordant, index) for index in range(tail + 1)) / (2**discordant)
    return min(1.0, 2.0 * float(probability))


def _episode_map(result: dict[str, Any], *, suite: str, backend: str) -> dict[str, dict[str, Any]]:
    records = result.get("episode_records")
    if not isinstance(records, list):
        raise ValueError(f"{backend} {suite} result is missing episode_records")
    mapped: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("episode_id"), str):
            raise ValueError(f"{backend} {suite} contains an invalid episode record: {record!r}")
        episode_id = record["episode_id"]
        if episode_id in mapped:
            raise ValueError(f"{backend} {suite} contains duplicate episode_id={episode_id!r}")
        task_index = record.get("task_index")
        trial_index = record.get("trial_index")
        if (
            isinstance(task_index, bool)
            or not isinstance(task_index, int)
            or isinstance(trial_index, bool)
            or not isinstance(trial_index, int)
        ):
            raise ValueError(f"{backend} {suite} contains invalid task/trial indices: {record!r}")
        expected_id = f"{suite}:task-{task_index:02d}:trial-{trial_index:02d}"
        if episode_id != expected_id:
            raise ValueError(
                f"{backend} {suite} episode_id does not match its task/trial fields: "
                f"actual={episode_id!r}, expected={expected_id!r}"
            )
        mapped[episode_id] = record
    return mapped


def _compare(official: dict[str, Any], enactive: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if official.get("settings") != enactive.get("settings"):
        raise ValueError(
            "Paired LIBERO runs must use identical settings: "
            f"official={official.get('settings')}, enactive={enactive.get('settings')}"
        )
    shared_setting_keys = ("suites", "num_trials_per_task", "environment_seed", "replan_steps")
    official_settings = official.get("settings") or {}
    enactive_settings = enactive.get("settings") or {}
    mismatched_settings = {
        key: (official_settings.get(key), enactive_settings.get(key))
        for key in shared_setting_keys
        if official_settings.get(key) != enactive_settings.get(key)
    }
    if mismatched_settings:
        raise ValueError(f"Paired LIBERO summaries use different runner settings: {mismatched_settings}")

    suites: dict[str, Any] = {}
    official_rates: list[float] = []
    enactive_rates: list[float] = []
    for suite in SUITES:
        official_result = official["suites"][suite]
        enactive_result = enactive["suites"][suite]
        official_records = _episode_map(official_result, suite=suite, backend="official")
        enactive_records = _episode_map(enactive_result, suite=suite, backend="enactive")
        if len(official_records) != 500 or len(enactive_records) != 500:
            raise ValueError(
                f"Paired LIBERO comparison requires 500 uniquely identified episodes per suite: "
                f"{suite} official={len(official_records)} enactive={len(enactive_records)}"
            )
        if official_records.keys() != enactive_records.keys():
            missing_from_enactive = sorted(official_records.keys() - enactive_records.keys())[:5]
            missing_from_official = sorted(enactive_records.keys() - official_records.keys())[:5]
            raise ValueError(
                f"Paired LIBERO episode IDs differ for {suite}: "
                f"missing_from_enactive={missing_from_enactive}, missing_from_official={missing_from_official}"
            )
        paired_outcomes: list[tuple[bool, bool]] = []
        for episode_id in sorted(official_records):
            official_record = official_records[episode_id]
            enactive_record = enactive_records[episode_id]
            identity_fields = ("task_index", "trial_index", "task")
            if any(official_record.get(key) != enactive_record.get(key) for key in identity_fields):
                raise ValueError(f"Paired LIBERO episode metadata differs for {episode_id}")
            paired_outcomes.append((bool(official_record.get("success")), bool(enactive_record.get("success"))))
        both_success = sum(a and b for a, b in paired_outcomes)
        official_only = sum(a and not b for a, b in paired_outcomes)
        enactive_only = sum(not a and b for a, b in paired_outcomes)
        both_failure = 500 - both_success - official_only - enactive_only
        official_rate = float(official_result["success_rate"])
        enactive_rate = float(enactive_result["success_rate"])
        delta_pp = (enactive_rate - official_rate) * 100.0
        published_delta_pp = (official_rate - PUBLISHED_REFERENCE[suite]) * 100.0
        official_rates.append(official_rate)
        enactive_rates.append(enactive_rate)
        suites[suite] = {
            "official_success_rate_percent": official_rate * 100.0,
            "enactive_success_rate_percent": enactive_rate * 100.0,
            "enactive_minus_official_pp": delta_pp,
            "official_minus_published_pp": published_delta_pp,
            "paired_outcomes": {
                "both_success": both_success,
                "official_only": official_only,
                "enactive_only": enactive_only,
                "both_failure": both_failure,
            },
            "mcnemar_exact_two_sided_p": _mcnemar_exact_two_sided(official_only, enactive_only),
            "runtime_ratio_enactive_over_official": (
                float(enactive_result["runtime_seconds"]) / float(official_result["runtime_seconds"])
            ),
            "within_suite_tolerance": delta_pp >= -float(args.suite_tolerance_pp) - 1e-9,
            "official_baseline_matches_published": abs(published_delta_pp)
            <= float(args.official_published_tolerance_pp),
        }

    official_average = sum(official_rates) / len(official_rates)
    enactive_average = sum(enactive_rates) / len(enactive_rates)
    average_delta_pp = (enactive_average - official_average) * 100.0
    official_baseline_valid = all(value["official_baseline_matches_published"] for value in suites.values())
    within_tolerance = average_delta_pp >= -float(args.average_tolerance_pp) - 1e-9 and all(
        value["within_suite_tolerance"] for value in suites.values()
    )
    return {
        "schema": "enactive.openpi.libero-paired-comparison.v2",
        "official_checkpoint": official["checkpoint"],
        "enactive_checkpoint": enactive["checkpoint"],
        "episodes": 2000,
        "pairing": "joined by stable suite/task/trial episode_id with identical task metadata and runner settings",
        "thresholds": {
            "average_tolerance_pp": float(args.average_tolerance_pp),
            "suite_tolerance_pp": float(args.suite_tolerance_pp),
            "official_published_tolerance_pp": float(args.official_published_tolerance_pp),
        },
        "official_average_success_rate_percent": official_average * 100.0,
        "enactive_average_success_rate_percent": enactive_average * 100.0,
        "enactive_minus_official_average_pp": average_delta_pp,
        "official_baseline_valid": official_baseline_valid,
        "within_policy_tolerance": within_tolerance,
        "aligned": bool(official_baseline_valid and within_tolerance),
        "evaluation_order": list(EVAL_STAGE_ORDER),
        "suites": suites,
    }


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    output = _resolve(repo, args.output)
    official_output = output / "official_reference"
    enactive_output = output / "enactive_30k"
    suite_script = repo / "scripts" / "entrypoints" / "eval" / "openpi_libero_suite.py"
    assignments = _partition_suites(_resolve_gpus(args.gpu, args.gpus))
    common = [
        "--openpi-root",
        str(_resolve(repo, args.openpi_root)),
        "--openpi-python",
        str(resolve_executable(repo, args.openpi_python)),
        "--libero-python",
        str(resolve_executable(repo, args.libero_python)),
        *(["--inference-runtime", str(_resolve(repo, args.inference_runtime))] if args.inference_runtime else []),
    ]
    if args.compute_precision is not None:
        common.extend(("--compute-precision", args.compute_precision))
    official_checkpoint = _resolve(repo, args.official_checkpoint)
    enactive_checkpoint = _resolve(repo, args.enactive_checkpoint)
    official_workers = _build_stage_workers(
        runner_python=sys.executable,
        suite_script=suite_script,
        backend="openpi-reference",
        checkpoint=official_checkpoint,
        output=official_output,
        common=common,
        assignments=assignments,
        base_port=args.port,
    )
    enactive_workers = _build_stage_workers(
        runner_python=sys.executable,
        suite_script=suite_script,
        backend="enactive",
        checkpoint=enactive_checkpoint,
        output=enactive_output,
        common=common,
        assignments=assignments,
        base_port=args.port,
    )
    stages = {
        "enactive": (
            enactive_workers,
            enactive_output / "summary.json",
            enactive_checkpoint,
        ),
        "openpi-reference": (
            official_workers,
            official_output / "summary.json",
            official_checkpoint,
        ),
    }
    for backend in EVAL_STAGE_ORDER:
        workers, summary_path, checkpoint = stages[backend]
        _run_parallel_suite_stage(
            workers,
            summary_path,
            expected_checkpoint=checkpoint,
            expected_backend=backend,
            force=args.force,
            cwd=repo,
        )
    comparison = _compare(
        _read_json(official_output / "summary.json"),
        _read_json(enactive_output / "summary.json"),
        args,
    )
    _atomic_json(output / "comparison.json", comparison)
    return 0 if comparison["aligned"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
