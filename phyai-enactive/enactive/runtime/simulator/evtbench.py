"""EVTBench client for Enactive's canonical online policy server."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from typing import Any
import uuid

import numpy as np

from enactive.core.common.episode_scheduler_protocol import register_native_process
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle
from enactive.core.geometry.action import (
    BoundedSE2Command,
    CONTINUOUS_YAW_ZERO_TOLERANCE_DEG,
    bounded_se2_command_from_spatial_trajectory,
)

from .base import EpisodeSpec, NAVIGATION_RGB_VIEWS, SimulatorClient, SimulatorClientCapabilities
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .continuous import canonical_response_to_trajectory
from .evtbench_camera import EVTBenchCameraProfile, load_evtbench_camera_profile


logger = logging.getLogger(__name__)

_EVTBENCH_REPLAY_TEACHER_MODE = "evtbench_pose_replay"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

RecoveryEncoder = Callable[[list[dict[str, Any]], dict[str, float]], list[list[float]]]


_CONFIGS = {
    "val": {
        "stt": "habitat-lab/habitat/config/benchmark/nav/track/track_infer_stt.yaml",
        "dt": "habitat-lab/habitat/config/benchmark/nav/track/track_infer_dt.yaml",
        "at": "habitat-lab/habitat/config/benchmark/nav/track/track_infer_at.yaml",
    },
    "train": {
        "stt": "habitat-lab/habitat/config/benchmark/nav/track/track_train_stt.yaml",
        "dt": "habitat-lab/habitat/config/benchmark/nav/track/track_train_dt.yaml",
        "at": "habitat-lab/habitat/config/benchmark/nav/track/track_train_at.yaml",
    },
}


def canonical_trajectory_to_evt_command(
    trajectory: np.ndarray,
    *,
    ctrl_freq: float,
    longitudinal_speed: float,
    lateral_speed: float,
    angular_speed: float,
) -> BoundedSE2Command:
    """Retime one canonical spatial prefix into one EVTBench native tick."""

    command = bounded_se2_command_from_spatial_trajectory(
        trajectory,
        ctrl_freq=ctrl_freq,
        longitudinal_speed=longitudinal_speed,
        lateral_speed=lateral_speed,
        angular_speed=angular_speed,
    )
    if not command.held:
        return command
    # Keep the translation deadband, but do not suppress an executable net yaw.
    # This is EVTBench policy execution; shared teacher preview rules are unchanged.
    net_yaw = (float(trajectory[-1, 3]) + 180.0) % 360.0 - 180.0
    if abs(net_yaw) <= CONTINUOUS_YAW_ZERO_TOLERANCE_DEG:
        return command
    yaw_limit_rad = float(angular_speed) / float(ctrl_freq)
    yaw_step_rad = float(np.clip(math.radians(net_yaw), -yaw_limit_rad, yaw_limit_rad))
    return BoundedSE2Command(
        velocity=np.asarray([0.0, 0.0, yaw_step_rad / yaw_limit_rad], dtype=np.float32),
        target_pose=np.asarray([0.0, 0.0, 0.0, math.degrees(yaw_step_rad)], dtype=np.float32),
        selected_row=float(len(trajectory)),
        path_translation_m=command.path_translation_m,
        held=False,
    )


class _EVTBenchWorkerProcess:
    """Length-framed RPC process for the isolated TrackVLA Habitat runtime."""

    def __init__(
        self,
        *,
        python: Path,
        evtbench_root: Path,
        config: Path,
        num_episodes: int,
        episode_indices_file: Path | None,
        camera_profile: EVTBenchCameraProfile | None,
        replay_teacher_mode: str,
        replay_teacher_config: Path | None,
        replay_teacher_config_sha256: str,
        backward_recovery: bool = False,
    ) -> None:
        if not python.is_file():
            raise FileNotFoundError(f"EVTBench environment Python does not exist: {python}")
        if not (evtbench_root / "evt_bench").is_dir() or not (evtbench_root / "habitat-lab").is_dir():
            raise FileNotFoundError(f"TrackVLA checkout is incomplete: {evtbench_root}")
        if not config.is_file():
            raise FileNotFoundError(f"EVTBench config does not exist: {config}")

        environment = os.environ.copy()
        python_path = str(evtbench_root)
        if environment.get("PYTHONPATH"):
            python_path += os.pathsep + environment["PYTHONPATH"]
        environment.update(
            {
                "PYTHONPATH": python_path,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONFAULTHANDLER": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        worker = Path(__file__).with_name("evtbench_worker.py")
        command = [
            str(python),
            str(worker),
            "--config",
            str(config),
            "--num-episodes",
            str(num_episodes),
        ]
        if episode_indices_file is not None:
            command.extend(["--episode-indices-file", str(episode_indices_file)])
        if camera_profile is not None:
            command.extend(
                [
                    "--camera-views",
                    ",".join(camera_profile.views),
                    "--camera-mount-height",
                    str(camera_profile.mount_height_m),
                    "--camera-hfov",
                    str(camera_profile.hfov_deg),
                ]
            )
        if replay_teacher_mode:
            command.extend(
                [
                    "--replay-teacher-config",
                    str(replay_teacher_config),
                    "--replay-teacher-config-sha256",
                    replay_teacher_config_sha256,
                ]
            )
        if backward_recovery:
            command.append("--backward-recovery")
        self._last_command = "initialize"
        self._dataset_index: int | None = None
        self._native_step: int | None = None
        scheduled = bool(environment.get("ENACTIVE_SCHEDULER_ADDRESS"))
        marker = Path(environment["ENACTIVE_PROCESS_MARKER"]) if scheduled else None
        self._process = subprocess.Popen(
            command,
            cwd=evtbench_root,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=not scheduled,
        )
        try:
            if marker is not None:
                register_native_process(marker, self._process.pid)
            self.hello = self._receive()
        except Exception:
            self.close()
            raise

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        kind = str(command.get("command", "unknown"))
        self._last_command = kind
        if kind == "reset":
            self._dataset_index = int(command["dataset_index"])
            self._native_step = 0
        if self._process.stdin is None:
            raise RuntimeError(f"EVTBench worker stdin is closed ({self._request_context()})")
        try:
            write_framed_pickle(self._process.stdin, command)
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"EVTBench worker request pipe failed ({self._request_context()})") from exc
        response = self._receive()
        if kind in {"reset", "step"} and "step" in response:
            self._native_step = int(response["step"])
        return response

    def _request_context(self) -> str:
        returncode = self._process.poll()
        if returncode is None:
            process_state = "running"
        elif returncode < 0:
            try:
                signal_name = signal.Signals(-returncode).name
            except ValueError:
                signal_name = f"signal_{-returncode}"
            process_state = f"terminated_by={signal_name}"
        else:
            process_state = f"returncode={returncode}"
        return (
            f"command={getattr(self, '_last_command', 'unknown')} "
            f"dataset_index={getattr(self, '_dataset_index', None)} "
            f"native_step={getattr(self, '_native_step', None)} "
            f"pid={self._process.pid} {process_state}"
        )

    def _receive(self) -> dict[str, Any]:
        if self._process.stdout is None:
            raise RuntimeError(f"EVTBench worker stdout is closed ({self._request_context()})")
        try:
            response = read_framed_pickle(
                self._process.stdout, timeout_s=getattr(self, "_request_timeout_s", 300.0),
            )
        except TimeoutError as exc:
            raise TimeoutError(f"EVTBench {exc} ({self._request_context()})") from exc
        except EOFError as exc:
            raise RuntimeError(f"EVTBench worker {exc} ({self._request_context()})") from exc
        if not isinstance(response, dict):
            raise RuntimeError(
                f"EVTBench worker returned {type(response).__name__}, expected mapping "
                f"({self._request_context()})"
            )
        if not response.get("ok", False):
            detail = str(response.get("traceback") or response.get("error") or "unknown error")
            raise RuntimeError(f"EVTBench worker failed ({self._request_context()}):\n{detail}")
        return response

    def close(self) -> None:
        try:
            if self._process.poll() is not None:
                return
            self._request_timeout_s = 5.0
            try:
                self.request({"command": "close"})
                self._process.wait(timeout=10)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("EVTBench worker graceful shutdown failed: %s", exc)
            if self._process.poll() is None:
                try:
                    if os.environ.get("ENACTIVE_SCHEDULER_ADDRESS"):
                        self._process.terminate()
                    else:
                        os.killpg(self._process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return
            try:
                self._process.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                if self._process.poll() is None:
                    try:
                        if os.environ.get("ENACTIVE_SCHEDULER_ADDRESS"):
                            self._process.kill()
                        else:
                            os.killpg(self._process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        return
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"EVTBench worker did not exit after kill ({self._request_context()})") from exc
        finally:
            if self._process.poll() is not None:
                for stream in (self._process.stdin, self._process.stdout):
                    if stream is not None:
                        stream.close()


class EVTBenchSimulatorClient(SimulatorClient):
    """Drive official EVTBench episodes through the shared Enactive client loop."""

    name = "evtbench"
    capabilities = SimulatorClientCapabilities(scheduled_episode_evaluation=True)
    deliver_stop_response = True
    terminates_on_policy_stop = False

    def __init__(
        self,
        *,
        env_config: str,
        env_root: str | Path,
        env_python: str | Path,
        num_episodes: int = 10,
        episode_indices_file: str | Path | None = None,
        action_execute_horizon: int | None = None,
        camera_height: float = 0.88,
        camera_profile: str | Path | None = None,
        dataset_split: str = "val",
        replay_teacher_mode: str = "",
        replay_teacher_config: str | Path | None = None,
        replay_teacher_config_sha256: str = "",
        recovery_encoder: RecoveryEncoder | None = None,
    ) -> None:
        self.env_root = Path(env_root).expanduser().resolve()
        self.env_python = Path(env_python or sys.executable).expanduser().absolute()
        config_name = str(env_config or "stt").strip().lower()
        self.dataset_split = str(dataset_split).strip().lower()
        if self.dataset_split not in _CONFIGS:
            raise ValueError("EVTBench dataset_split must be 'train' or 'val'")
        self.benchmark_split = config_name if config_name in _CONFIGS[self.dataset_split] else Path(config_name).stem
        config_value = _CONFIGS[self.dataset_split].get(config_name, str(env_config))
        raw_config = Path(config_value).expanduser()
        self.env_config = raw_config.resolve() if raw_config.is_absolute() else (self.env_root / raw_config).resolve()
        self.num_episodes = int(num_episodes)
        self.episode_indices_file = (
            Path(episode_indices_file).expanduser().resolve()
            if episode_indices_file
            else None
        )
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        camera_profile_value = str(camera_profile or "").strip()
        self.camera_profile_path = (
            Path(camera_profile_value).expanduser().resolve() if camera_profile_value else None
        )
        self.camera_profile = (
            load_evtbench_camera_profile(self.camera_profile_path)
            if self.camera_profile_path is not None
            else None
        )
        self.camera_height = (
            self.camera_profile.mount_height_m
            if self.camera_profile is not None
            else float(camera_height)
        )
        self.replay_teacher_mode = str(replay_teacher_mode or "").strip().lower()
        replay_config_value = str(replay_teacher_config or "").strip()
        self.replay_teacher_config = (
            Path(replay_config_value).expanduser().resolve()
            if replay_config_value
            else None
        )
        self.replay_teacher_config_sha256 = str(
            replay_teacher_config_sha256 or ""
        ).strip()
        replay_values_present = (
            bool(self.replay_teacher_mode),
            self.replay_teacher_config is not None,
            bool(self.replay_teacher_config_sha256),
        )
        if any(replay_values_present) and not all(replay_values_present):
            raise ValueError(
                "EVTBench replay teacher mode, config, and config SHA-256 must be set together"
            )
        if self.replay_teacher_mode and self.replay_teacher_mode != _EVTBENCH_REPLAY_TEACHER_MODE:
            raise ValueError(
                f"unsupported EVTBench replay teacher mode: {self.replay_teacher_mode!r}"
            )
        if recovery_encoder is not None and not self.replay_teacher_mode:
            raise ValueError("EVTBench backward label recovery requires pose replay collection")
        self._recovery_encoder = recovery_encoder
        if self.replay_teacher_config is not None and not self.replay_teacher_config.is_file():
            raise FileNotFoundError(
                f"EVTBench replay teacher config does not exist: {self.replay_teacher_config}"
            )
        if self.replay_teacher_mode and _SHA256_PATTERN.fullmatch(
            self.replay_teacher_config_sha256
        ) is None:
            raise ValueError("EVTBench replay teacher config SHA-256 is invalid")
        self._client_env_id = f"evtbench-{uuid.uuid4().hex[:12]}"
        if self.num_episodes == 0 or self.num_episodes < -1:
            raise ValueError("EVTBench num_episodes must be positive or -1 for all episodes")
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("EVTBench action_execute_horizon must be positive")

        self._worker: _EVTBenchWorkerProcess | None = None
        self._worker_asset_identity: tuple[str, tuple[str, ...], int] | None = None
        self._specs: list[EpisodeSpec] = []
        self._observation: dict[str, Any] | None = None
        self._current_spec: EpisodeSpec | None = None
        self._act_step_id = 0
        self._initial_world_pose: np.ndarray | None = None
        self._pose = np.zeros(3, dtype=np.float32)
        self._trajectory: list[list[float]] = []
        self._done = False
        self._metrics: dict[str, Any] = {}
        self._planned_action_rows = 0
        self._executed_native_ticks = 0
        self._held_action_ticks = 0
        self._selected_spatial_rows: list[float] = []
        self._previous_execution: dict[str, Any] = {}
        self._previous_execution_teacher = False
        self._control: dict[str, float] = {}
        self._replay_teacher_failure: str | None = None

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            return
        self._worker = _EVTBenchWorkerProcess(
            python=self.env_python,
            evtbench_root=self.env_root,
            config=self.env_config,
            num_episodes=self.num_episodes,
            episode_indices_file=self.episode_indices_file,
            camera_profile=self.camera_profile,
            replay_teacher_mode=self.replay_teacher_mode,
            replay_teacher_config=self.replay_teacher_config,
            replay_teacher_config_sha256=self.replay_teacher_config_sha256,
            backward_recovery=self._recovery_encoder is not None,
        )
        hello = self._worker.hello
        if self.replay_teacher_mode:
            expected_hello = {
                "replay_teacher_enabled": True,
                "replay_teacher_schema": "evtbench_pose_replay_teacher_v1",
                "replay_teacher_config_sha256": self.replay_teacher_config_sha256,
                "replay_teacher_simple_pid_version": "2.0.1",
            }
            mismatches = {
                key: (hello.get(key), expected)
                for key, expected in expected_hello.items()
                if hello.get(key) != expected
            }
            if mismatches:
                raise RuntimeError(
                    f"EVTBench replay teacher worker hello mismatch: {mismatches}"
                )
        self._control = {
            key: float(hello[key]) for key in ("ctrl_freq", "longitudinal_speed", "lateral_speed", "angular_speed")
        }
        episodes = hello.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise RuntimeError("EVTBench worker did not expose any episodes")
        self._specs = [
            EpisodeSpec(
                episode_id=(
                    f"{self.benchmark_split}_{int(item['dataset_index']):06d}"
                    if self.dataset_split == "val"
                    else f"{self.benchmark_split}_{self.dataset_split}_{int(item['dataset_index']):06d}"
                ),
                instruction=str(item["instruction"]),
                scene_id=str(item["scene_id"]),
                extra={
                    "backend": self.name,
                    "task_type": "evtbench",
                    "split": self.benchmark_split,
                    "dataset_split": self.dataset_split,
                    "artifact_id": (
                        f"{self.benchmark_split}_{int(item['dataset_index']):06d}"
                        if self.dataset_split == "val"
                        else f"{self.benchmark_split}_{self.dataset_split}_{int(item['dataset_index']):06d}"
                    ),
                    "dataset_index": int(item["dataset_index"]),
                    "official_episode_id": str(item["official_episode_id"]),
                    "avatar_names": list(item["avatar_names"]),
                    "main_human_semantic_id": int(item["main_human_semantic_id"]),
                    "max_act_calls": int(item["max_steps"]),
                },
            )
            for item in episodes
        ]

    def episodes(self) -> list[EpisodeSpec]:
        self._ensure_worker()
        return list(self._specs)

    def reset(self, spec: EpisodeSpec) -> None:
        scheduled = "scheduler_seed" in spec.extra
        random_state = None
        asset_identity = (spec.scene_id, tuple(spec.extra["avatar_names"]), int(spec.extra["main_human_semantic_id"]))
        if self._worker is not None and self._worker_asset_identity is not None and self._worker_asset_identity != asset_identity:
            logger.info("Recycling EVTBench native worker: %s -> %s", self._worker_asset_identity, asset_identity)
            if not scheduled:
                # Collection owns an ordered RNG stream, not per-episode seeds.
                random_state = self._worker.request({"command": "random_state"})["random_state"]
            self.close()  # Release old assets; the policy server remains alive.
        self._ensure_worker()
        assert self._worker is not None
        command = {
            "command": "reset",
            "dataset_index": int(spec.extra["dataset_index"]),
            "scene_id": spec.scene_id,
            "official_episode_id": str(spec.extra["official_episode_id"]),
            "instruction": spec.instruction,
            "avatar_names": list(spec.extra["avatar_names"]),
            "main_human_semantic_id": int(spec.extra["main_human_semantic_id"]),
        }
        if scheduled:
            command["seed"] = int(spec.extra["scheduler_seed"])
        elif random_state is not None:
            command["random_state"] = random_state
        response = self._worker.request(command)
        self._worker_asset_identity = asset_identity
        self._current_spec = spec
        self._act_step_id = 0
        self._initial_world_pose = np.asarray(response["pose_world"], dtype=np.float64)
        self._pose = np.zeros(3, dtype=np.float32)
        self._trajectory = [[0.0, 0.0, 0.0]]
        self._done = False
        self._metrics = dict(response.get("metrics", {}))
        self._planned_action_rows = 0
        self._executed_native_ticks = 0
        self._held_action_ticks = 0
        self._selected_spatial_rows = []
        self._previous_execution = {}
        self._previous_execution_teacher = False
        self._update_observation(response, reset=True)

    def _relative_pose(self, pose_world: Any) -> np.ndarray:
        if self._initial_world_pose is None:
            raise RuntimeError("EVTBench pose requested before reset")
        pose = np.asarray(pose_world, dtype=np.float64)
        origin = self._initial_world_pose
        dx = float(pose[0] - origin[0])
        dz = float(pose[2] - origin[2])
        heading = float(origin[3])
        x_forward = dx * math.cos(heading) - dz * math.sin(heading)
        y_left = -dx * math.sin(heading) - dz * math.cos(heading)
        yaw_deg = math.degrees((float(pose[3] - heading) + math.pi) % (2.0 * math.pi) - math.pi)
        return np.array([x_forward, y_left, yaw_deg], dtype=np.float32)

    def _relative_world_point(self, point_world: Any) -> np.ndarray:
        if self._initial_world_pose is None:
            raise RuntimeError("EVTBench point requested before reset")
        point = np.asarray(point_world, dtype=np.float64).reshape(3)
        origin = self._initial_world_pose
        dx = float(point[0] - origin[0])
        dz = float(point[2] - origin[2])
        heading = float(origin[3])
        return np.asarray(
            [
                dx * math.cos(heading) - dz * math.sin(heading),
                -dx * math.sin(heading) - dz * math.cos(heading),
            ],
            dtype=np.float32,
        )

    def _recover_teacher_label(self, response: dict[str, Any]) -> dict[str, Any] | None:
        payload = response.get("dagger_teacher_rollout")
        if self._recovery_encoder is None or not response.get("backward_recovery_pending") or payload is None:
            return payload
        worker = self._worker
        if worker is None:
            raise RuntimeError("EVTBench backward label recovery requires a live worker")
        identity = {"episode_id": payload["episode_id"], "source_step": payload["source_step"]}
        velocity = self._recovery_encoder([payload], self._control)[0]
        candidates = worker.request({"command": "backward_recovery_probe", **identity, "velocity": velocity})["candidates"]
        if not candidates:
            return payload
        velocities = self._recovery_encoder(candidates, self._control)
        return worker.request({"command": "backward_recovery_evaluate", **identity, "velocities": velocities})["payload"]

    def _update_observation(self, response: dict[str, Any], *, reset: bool = False) -> None:
        if self._current_spec is None:
            raise RuntimeError("EVTBench observation received before reset")
        artifact_id = str(self._current_spec.extra["artifact_id"])
        self._pose = self._relative_pose(response["pose_world"])
        if not reset:
            self._trajectory.append(self._pose.astype(float).tolist())
        rgb_views = {
            view_name: np.ascontiguousarray(np.asarray(response["rgb_views"][view_name], dtype=np.uint8))
            for view_name in NAVIGATION_RGB_VIEWS
        }
        self._observation = {
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "rgb": rgb_views["front"],
            "rgb_views": rgb_views,
            "state_xyzyaw": np.array(
                [self._pose[0], self._pose[1], self.camera_height, self._pose[2]],
                dtype=np.float32,
            ),
            "instruction": self._current_spec.instruction,
            "assignment_id": self._current_spec.extra.get("scheduler_lease_id") or f"{self._client_env_id}:{artifact_id}",
            "artifact_id": artifact_id,
            "env_id": self._client_env_id,
            "episode_id": self._current_spec.episode_id,
            "dataset_index": int(self._current_spec.extra["dataset_index"]),
            "official_episode_id": str(self._current_spec.extra["official_episode_id"]),
            "scene_id": self._current_spec.scene_id,
            "step_id": self._act_step_id,
            "native_step": int(response["step"]),
            "reset": bool(reset),
            "backend": self.name,
            "task_type": "evtbench",
            "motion_yaw_tolerance_deg": CONTINUOUS_YAW_ZERO_TOLERANCE_DEG,
            "suite": self.benchmark_split,
            "split": self.dataset_split,
            "metrics": dict(response.get("metrics", {})),
            "previous_execution_teacher": bool(self._previous_execution_teacher),
            "previous_execution_control": dict(self._previous_execution),
            "client_trajectory_xyyaw_m": list(self._trajectory),
        }
        if self.replay_teacher_mode:
            self._observation["dagger_teacher_rollout"] = self._recover_teacher_label(response)
            failure = response.get("dagger_teacher_failure")
            if "dagger_teacher_rollout" not in response and failure is None:
                failure = "worker_response_missing_dagger_teacher_rollout"
            self._replay_teacher_failure = str(failure) if failure else None
            self._observation["dagger_teacher_failure"] = self._replay_teacher_failure
        oracle_plan = response.get("oracle_plan")
        if isinstance(oracle_plan, dict):
            recovery_candidates_world = [
                np.asarray(path, dtype=np.float32).reshape(-1, 3)
                for path in oracle_plan.get("recovery_path_candidates", [])
            ]
            self._observation["dynamic_teacher_plan"] = {
                "recovery_path_candidates_xy_model": [
                    [self._relative_world_point(point).astype(float).tolist() for point in path]
                    for path in recovery_candidates_world
                ],
                "leader_xy_model": self._relative_world_point(oracle_plan["leader_position"]).astype(float).tolist(),
                "predicted_leader_xy_model": self._relative_world_point(
                    oracle_plan["predicted_leader_position"]
                )
                .astype(float)
                .tolist(),
                "leader_motion_source": str(oracle_plan["leader_motion_source"]),
                "leader_planned_step_distance_m": float(oracle_plan["leader_planned_step_distance_m"]),
            }
            self._observation["dynamic_execution_control"] = dict(self._control)

    def get_observation(self) -> dict[str, Any]:
        if self._observation is None:
            raise RuntimeError("EVTBench observation requested before reset")
        return dict(self._observation)

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Send only the EVTBench fields needed by one policy decision."""

        prepared = super().prepare_observation_for_act(obs)
        prepared.pop("rgb", None)
        prepared.pop("client_trajectory_xyyaw_m", None)
        if self._recovery_encoder is not None:
            prepared["navigation_task"] = "tracking"
        return prepared

    def apply_actions(self, result: dict[str, Any]) -> None:
        if self._worker is None or self._current_spec is None:
            raise RuntimeError("EVTBench action requested before reset")
        if bool(result.get("dagger_abort_episode", False)):
            self._done = True
            self._metrics = {
                **self._metrics,
                "reason": "dagger_teacher_unavailable",
                "status": "DAggerAbort",
                "success": False,
            }
            self._previous_execution = {"aborted": True}
            self._previous_execution_teacher = False
            return
        if bool(result.get("stop", False)):
            command = BoundedSE2Command(
                velocity=np.zeros(3, dtype=np.float32),
                target_pose=np.zeros(4, dtype=np.float32),
                selected_row=0.0,
                path_translation_m=0.0,
                held=True,
            )
            planned_rows = 1
        else:
            execute_horizon = int(result.get("chunk_execute_horizon", 0))
            if (
                self.chunk_execute_horizon is not None
                and execute_horizon != self.chunk_execute_horizon
            ):
                raise ValueError(
                    "EVTBench policy response did not honor the configured "
                    "action_execute_horizon: "
                    f"expected {self.chunk_execute_horizon}, got {execute_horizon}"
                )
            trajectory = canonical_response_to_trajectory(result, consumer="EVTBench")
            command = canonical_trajectory_to_evt_command(trajectory, **self._control)
            planned_rows = int(len(trajectory))
        self._planned_action_rows += planned_rows
        self._executed_native_ticks += 1
        self._held_action_ticks += int(command.held)
        self._selected_spatial_rows.append(float(command.selected_row))
        self._previous_execution = {
            "velocity": command.velocity.astype(float).tolist(),
            "target_pose": command.target_pose.astype(float).tolist(),
            "selected_spatial_row": float(command.selected_row),
            "planned_spatial_rows": planned_rows,
            "path_translation_m": float(command.path_translation_m),
            "held": bool(command.held),
        }
        before_pose = self._pose.astype(float).tolist()
        response = self._worker.request({"command": "step", "velocity": command.velocity.tolist()})
        self._previous_execution_teacher = bool(result.get("dagger_execute_teacher", False))
        self._act_step_id += 1
        self._done = bool(response["done"])
        self._metrics = dict(response["metrics"])
        self._update_observation(response)
        try:
            logger.info("EVTBenchActionConversion: %s", json.dumps({
                "episode_id": self._current_spec.episode_id,
                "step_id": self._act_step_id - 1,
                "stop": bool(result.get("stop", False)),
                **self._previous_execution,
                "pose_before": before_pose,
                "pose_after": self._pose.astype(float).tolist(),
                "metrics_after": self._metrics,
            }, separators=(",", ":")))
        except Exception:
            logger.warning("Unable to record EVTBench execution diagnostics", exc_info=True)

    def is_done(self) -> bool:
        return self._done

    def pose_xyyaw(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self._pose)

    def termination_info(self) -> dict[str, Any]:
        if self._current_spec is None:
            return dict(self._metrics)
        return {
            **self._metrics,
            "split": self.benchmark_split,
            "dataset_index": int(self._current_spec.extra["dataset_index"]),
            "official_episode_id": str(self._current_spec.extra["official_episode_id"]),
            "scene_id": self._current_spec.scene_id,
            "planned_action_rows": self._planned_action_rows,
            "executed_native_ticks": self._executed_native_ticks,
            "held_action_ticks": self._held_action_ticks,
            "mean_selected_spatial_row": (
                float(np.mean(self._selected_spatial_rows)) if self._selected_spatial_rows else 0.0
            ),
            "max_selected_spatial_row": (
                float(max(self._selected_spatial_rows)) if self._selected_spatial_rows else 0.0
            ),
            "replay_teacher_schema": (
                "evtbench_pose_replay_teacher_v1" if self.replay_teacher_mode else ""
            ),
            "replay_teacher_config_sha256": self.replay_teacher_config_sha256,
            "replay_teacher_failure": self._replay_teacher_failure,
        }

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            "env_config": str(self.env_config),
            "env_root": str(self.env_root),
            "env_python": str(self.env_python),
            "benchmark_split": self.benchmark_split,
            "dataset_split": self.dataset_split,
            "episode_indices_file": (str(self.episode_indices_file) if self.episode_indices_file else ""),
            "action_execute_horizon": (
                self.chunk_execute_horizon
                if self.chunk_execute_horizon is not None
                else "auto_half"
            ),
            "policy_stop_terminates_episode": False,
            "camera_profile": str(self.camera_profile_path or ""),
            "camera_views": list(
                self.camera_profile.views if self.camera_profile is not None else NAVIGATION_RGB_VIEWS
            ),
            "camera_mount_height_m": self.camera_height,
            "camera_hfov_deg": (
                self.camera_profile.hfov_deg if self.camera_profile is not None else "benchmark_default"
            ),
            "replay_teacher_mode": self.replay_teacher_mode,
            "replay_teacher_config": str(self.replay_teacher_config or ""),
            "replay_teacher_config_sha256": self.replay_teacher_config_sha256,
        }

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
            self._worker_asset_identity = None


def build_simulator_client(**options: Any) -> EVTBenchSimulatorClient:
    replay_mode = str(options.get("replay_teacher_mode") or "").strip().lower()
    execute_horizon = options.get("action_execute_horizon")
    recovery_encoder = None
    if replay_mode == _EVTBENCH_REPLAY_TEACHER_MODE and "server_ready" in options:
        runtime_status = options["server_runtime_status"]
        if not options["server_ready"] or runtime_status.get("status") != "ok":
            raise RuntimeError("EVTBench pose replay requires a successful runtime handshake before reset")
        recovery_context = runtime_status.get("evtbench_backward_recovery")
        if recovery_context is not None:
            if options.get("navigation_task") not in (None, "tracking"):
                raise ValueError("EVTBench backward label recovery requires --navigation-task tracking")
            from .evtbench_recovery import build_recovery_encoder

            recovery_encoder = build_recovery_encoder(recovery_context, execute_horizon)
    return EVTBenchSimulatorClient(
        env_config=str(options.get("env_config", "")),
        env_root=str(options.get("env_root", "")),
        env_python=str(options.get("env_python", "")),
        num_episodes=int(options.get("num_episodes", 10)),
        episode_indices_file=options.get("episode_indices_file"),
        action_execute_horizon=None if execute_horizon is None else int(execute_horizon),
        camera_height=float(options.get("camera_height", 0.88)),
        camera_profile=str(options.get("camera_profile", "")),
        dataset_split=str(options.get("eval_split", "val")),
        replay_teacher_mode=replay_mode,
        replay_teacher_config=options.get("replay_teacher_config"),
        replay_teacher_config_sha256=str(
            options.get("replay_teacher_config_sha256", "")
        ),
        recovery_encoder=recovery_encoder,
    )


__all__ = [
    "EVTBenchSimulatorClient",
    "build_simulator_client",
    "canonical_trajectory_to_evt_command",
]
