"""Shared native-worker base client for isolated ObjectNav simulators (HM3D, OVON)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

from . import episode_geometry
from .base import SimulatorClient
from .native_worker import NativeWorkerProcess


class NativeObjectNavSimulatorClient(SimulatorClient):
    """Common native-worker lifecycle, observation preparation, and teacher-plan plumbing."""

    _worker_script_name: str = ""
    _display_name: str = ""

    def _ensure_worker(self) -> dict[str, Any]:
        if self._worker is None:
            worker_cls = getattr(sys.modules.get(type(self).__module__), "NativeWorkerProcess", NativeWorkerProcess)
            self._worker = worker_cls(
                self.env_python,
                self.options,
                worker_script=Path(__file__).with_name(self._worker_script_name),
            )
            if bool(self._worker.hello.get("collection")) != self.collection:
                raise RuntimeError(f"{self._display_name} native worker mode mismatch")
            if self.collection and self._worker.hello.get("selection_identity") != self.selection_identity:
                raise RuntimeError(f"{self._display_name} native worker subset identity mismatch")
        return self._worker.hello

    def _attach_collection_teacher_plan(
        self,
        response: dict[str, Any],
        *,
        reset: bool,
        plan_key: str,
    ) -> None:
        plan = response.get(plan_key)
        if not isinstance(plan, dict):
            raise RuntimeError(f"{self._display_name} collection observation lacks teacher plan")
        self._observation["source_scene"] = self._spec.extra["source_scene"]
        self._observation["selection_identity"] = self.selection_identity
        self._observation[plan_key] = plan
        self._observation["metrics"] = dict(response.get("metrics") or {})
        if reset and plan.get("reference_path_xy") is not None:
            reference = episode_geometry.relative_xy(plan["reference_path_xy"], self._origin)
            if len(reference) == 1:
                reference = [reference[0], reference[0]]
            if len(reference) < 2:
                raise RuntimeError(f"{self._display_name} teacher reference path is empty")
            self._observation["reference_path_gps"] = reference
            self._observation["metrics"]["reference_path_gps"] = reference
            self._observation["metrics"]["goal_gps"] = reference[-1]

    def get_observation(self) -> dict[str, Any]:
        if self._observation is None:
            raise RuntimeError(f"{self._display_name} observation requested before reset")
        return dict(self._observation)

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        prepared = super().prepare_observation_for_act(obs)
        prepared.pop("rgb", None)
        prepared.pop("client_trajectory_xyyaw_m", None)
        if not np.isfinite(prepared["depth"]).all():
            prepared.pop("depth")
        return prepared

    def is_done(self) -> bool:
        return self._done

    def pose_xyyaw(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self._pose)

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            **self.options,
            "env_python": str(self.env_python),
            "chunk_execute_horizon": self.chunk_execute_horizon,
        }

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
