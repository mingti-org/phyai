"""UE RL access to NavBench's public canonical dataset API."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class UETaskDataset:
    """Load canonical tasks without duplicating NavBench's dataset parser."""

    def __init__(
        self,
        navbench_root: str | Path,
        dataset_root: str | Path,
        *,
        dataset_id: str,
        task_type: str,
        split: str,
    ) -> None:
        self.navbench_root = Path(navbench_root).expanduser().resolve()
        self.data_root = Path(dataset_root).expanduser().resolve()
        self.dataset_id = _text(dataset_id, "dataset_id")
        self.task_type = _text(task_type, "task_type").lower()
        self.split = _text(split, "split")
        if not self.navbench_root.is_dir():
            raise ValueError(f"NavBench root is not a directory: {self.navbench_root}")
        JsonEpisodeDataset, build_runtime_assignment, load_follower_runtime = _load_navbench_api(
            self.navbench_root
        )
        try:
            dataset = JsonEpisodeDataset.load(
                self.data_root,
                dataset_id=self.dataset_id,
                task_type=self.task_type,
                split=self.split,
            )
            self.assignment = build_runtime_assignment(
                dataset,
                task_config={
                    "task_type": self.task_type,
                    "runtime": {
                        "max_decision_calls": 1,
                        "timeout_sec": 1.0,
                        "path_budget_ratio": 1.0,
                    },
                },
                require_explicit_stop=False,
            )
            self.follower = load_follower_runtime().as_dict()
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(
                f"cannot load NavBench dataset {self.dataset_id}/"
                f"{self.task_type}/{self.split}: {exc}"
            ) from exc
        self.descriptor_path = self.data_root / "dataset.json"
        self.tasks = [dict(task) for task in self.assignment["tasks"]]
        self._tasks_by_id = {str(task["task_id"]): task for task in self.tasks}

    def reference_for(self, task_id: str) -> list[list[float]]:
        try:
            task = self._tasks_by_id[str(task_id)]
        except KeyError as exc:
            raise ValueError(f"unknown canonical episode_id: {task_id}") from exc
        return _reference_path(task.get("evaluation_context"))

    def enrich_outcome(self, outcome: dict[str, Any]) -> dict[str, Any]:
        row = dict(outcome)
        task_id = str(row.get("task_id", "")).strip()
        if task_id and not row.get("ground_truth_path_xyz_cm"):
            row["ground_truth_path_xyz_cm"] = self.reference_for(task_id)
        row.setdefault("task_type", self.task_type)
        return row


def _load_navbench_api(root: Path):
    source = (root / "src").resolve()
    package = source / "navbench" / "__init__.py"
    if not package.is_file():
        raise ValueError(f"NavBench Python package is missing: {package}")
    loaded = sys.modules.get("navbench")
    loaded_file = getattr(loaded, "__file__", None) if loaded is not None else None
    if loaded_file is not None:
        try:
            Path(loaded_file).resolve().relative_to(source)
        except ValueError as exc:
            raise ValueError(
                "a different NavBench checkout is already imported: "
                f"{loaded_file}"
            ) from exc
    inserted = str(source) not in sys.path
    if inserted:
        sys.path.insert(0, str(source))
    try:
        from navbench.benchmark.assignment import build_runtime_assignment
        from navbench.benchmark.profiles import load_follower_runtime
        from navbench.datasets import JsonEpisodeDataset
    except ImportError as exc:
        raise ValueError(f"cannot import NavBench public API from {source}: {exc}") from exc
    finally:
        if inserted:
            try:
                sys.path.remove(str(source))
            except ValueError:
                pass
    return JsonEpisodeDataset, build_runtime_assignment, load_follower_runtime


def _reference_path(evaluation: Any) -> list[list[float]]:
    if not isinstance(evaluation, Mapping):
        raise ValueError("episode evaluation payload must be an object")
    value = evaluation.get("reference_path_cm")
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError("episode reference_path_cm must contain at least two points")
    result: list[list[float]] = []
    for index, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            raise ValueError(f"reference_path_cm[{index}] must contain x/y/z")
        result.append([float(item) for item in point])
    return result


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty")
    return value.strip()


__all__ = ["UETaskDataset"]
