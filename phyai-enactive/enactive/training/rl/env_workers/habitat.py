"""Habitat RL env using local simulator clients or remote farm clients."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from enactive.training.rl.common.task_selection import slice_task_table
from enactive.training.rl.env_workers.simulator import SimulatorRLEnv
from enactive.runtime.simulator.remote.habitat.worker_client import (
    HabitatFarmClient,
    episode_specs_to_tasks,
)
from enactive.runtime.simulator.habitat import HabitatSimulatorClient


class HabitatRLEnv(SimulatorRLEnv):
    simulator_name = "habitat"

    def __init__(self, *args, **kwargs) -> None:
        self._remote_logical_slots: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)
        self._init_remote_slots()

    def _default_reset_state_table(self) -> list[dict[str, Any]]:
        cfg = self._backend_config()
        if self._mode(cfg) == "remote":
            return self._remote_reset_state_table(cfg)
        client = self._local_client(allocate_video=False)
        try:
            specs = client.episodes()
        finally:
            client.close()
        tasks = []
        for index, spec in enumerate(specs):
            task_id = str(spec.episode_id or f"habitat_{index}")
            tasks.append(
                {
                    "task_id": task_id,
                    "episode_id": str(spec.episode_id or task_id),
                    "instruction": str(spec.instruction),
                    "scene_id": str(spec.scene_id),
                }
            )
        return slice_task_table(tasks, cfg, base_dir=_repo_root())

    def _remote_reset_state_table(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        if not self._remote_logical_slots:
            self._init_remote_slots()
        if not self._remote_logical_slots:
            return []
        client_cfg = dict(cfg.get("client") or {})
        client_cfg.setdefault("run_metadata", dict(self.run_metadata))
        first_slot = self._remote_logical_slots[0]
        client = HabitatFarmClient(
            worker_url=str(first_slot["url"]),
            slot_index=int(first_slot.get("slot_index", 0)),
            timeout=float(cfg.get("timeout", 30.0)),
            client_config=client_cfg,
        )
        try:
            tasks = episode_specs_to_tasks(client.episodes())
        finally:
            client.close()
        return slice_task_table(tasks, cfg, base_dir=_repo_root())

    def _build_client_for_slot(
        self,
        slot_index: int,
        assignment: dict[str, Any],
    ):
        cfg = self._backend_config()
        if self._mode(cfg) != "remote":
            return super()._build_client_for_slot(slot_index, assignment)
        if not self._remote_logical_slots:
            self._init_remote_slots()
        try:
            slot = self._remote_logical_slots[int(slot_index)]
        except IndexError as exc:
            raise ValueError(
                f"remote Habitat slot_index={slot_index} is not assigned to this env rank"
            ) from exc
        client_cfg = dict(cfg.get("client") or {})
        client_cfg.setdefault("run_metadata", dict(self.run_metadata))
        return HabitatFarmClient(
            worker_url=str(slot["url"]),
            slot_index=int(slot.get("slot_index", 0)),
            timeout=float(cfg.get("timeout", 30.0)),
            client_config=client_cfg,
        )

    def _build_client(self) -> HabitatSimulatorClient:
        return self._local_client(allocate_video=True)

    @staticmethod
    def _executed_chunk_action_count(metrics: dict[str, Any], *, submitted: int) -> int:
        trace = metrics.get("last_action_trace", ())
        return sum(step.get("action") is not None for step in trace)

    def _local_client(self, *, allocate_video: bool) -> HabitatSimulatorClient:
        cfg = self._backend_config()
        if self._mode(cfg) == "remote":
            raise RuntimeError("remote Habitat must build clients through _build_client_for_slot")
        client_cfg = dict(cfg.get("client") or {})
        paths = _resolve_habitat_paths(client_cfg)
        return HabitatSimulatorClient(
            config_path=paths["config_path"],
            num_episodes=client_cfg["num_episodes"],
            camera_height=float(client_cfg.get("camera_height", 0.88)),
            max_act_calls=int(client_cfg.get("max_act_calls", 200)),
            habitat_root=paths["root"],
            eval_split=client_cfg.get("eval_split"),
            success_distance=client_cfg.get("success_distance"),
            sim_gpu=client_cfg.get("sim_gpu"),
            save_video=allocate_video and bool(client_cfg.get("save_video", False)),
            video_base_dir=str(client_cfg.get("video_base_dir", "")),
            video_fps=int(client_cfg.get("video_fps", 6)),
        )

    def _init_remote_slots(self) -> None:
        cfg = self._backend_config()
        if self._mode(cfg) != "remote" or self._remote_logical_slots:
            return
        all_slots = _expand_remote_slots(cfg.get("workers") or [])
        expected = self.num_envs * self.total_num_processes
        if len(all_slots) != expected:
            raise ValueError(
                "remote Habitat logical slot count must equal "
                f"num_envs * total_num_processes: got {len(all_slots)}, expected {expected}"
            )
        start = self.seed * self.num_envs
        self._remote_logical_slots = all_slots[start : start + self.num_envs]
        if len(self._remote_logical_slots) != self.num_envs:
            raise ValueError("not enough remote Habitat slots for this env rank")

    @staticmethod
    def _mode(cfg: dict[str, Any]) -> str:
        mode = str(cfg.get("mode", "local")).strip().lower()
        if mode not in {"local", "remote"}:
            raise ValueError("env.habitat.mode must be local or remote")
        return mode


def _resolve_habitat_paths(cfg: dict[str, Any]) -> dict[str, str]:
    repo_root = _repo_root()
    root = Path(
        str(cfg.get("root", "benchmarks/Habitat-Navigation-Benchmark"))
    ).expanduser()
    root = root if root.is_absolute() else (repo_root / root)
    root = root.resolve()
    raw_config = Path(str(cfg.get("config_path", ""))).expanduser()
    if raw_config.is_absolute():
        config_path = raw_config.resolve()
    else:
        repo_candidate = (repo_root / raw_config).resolve()
        root_candidate = (root / raw_config).resolve()
        config_path = repo_candidate if repo_candidate.exists() else root_candidate
    return {
        "root": str(root),
        "config_path": str(config_path),
    }


def _expand_remote_slots(workers: Any) -> list[dict[str, Any]]:
    if not isinstance(workers, list) or not workers:
        raise ValueError("remote Habitat requires env.habitat.workers")
    slots = []
    global_index = 0
    for worker_index, worker in enumerate(workers):
        if not isinstance(worker, dict):
            raise ValueError("each remote Habitat worker must be a mapping")
        url = str(worker.get("url", "")).strip().rstrip("/")
        if not url:
            raise ValueError("each remote Habitat worker requires url")
        slot_count = int(worker.get("slots_per_worker", 1) or 1)
        if slot_count <= 0:
            raise ValueError("remote Habitat worker.slots_per_worker must be positive")
        for slot_index in range(slot_count):
            slots.append(
                {
                    "global_slot_index": global_index,
                    "physical_worker_index": worker_index,
                    "slot_index": slot_index,
                    "env_id": str(worker.get("env_id", f"habitat_{worker_index}")),
                    "url": url,
                    "worker": dict(worker),
                }
            )
            global_index += 1
    return slots


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


__all__ = ["HabitatRLEnv"]
