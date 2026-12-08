"""Navigation episode finalization and asynchronous debug artifacts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from enactive.runtime.inference.navigation.session_runtime import IdentityKey
from enactive.core.common.video_codec import write_h264_video


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeFinalization:
    accepted: bool
    episode_id: str
    reason: str
    trajectory_updated: bool = False
    trajectory_points: int = 0


@dataclass(frozen=True)
class EpisodeArtifactSnapshot:
    """Immutable ownership transfer from one terminal session to the writer."""

    identity: IdentityKey
    event_id: str
    artifact_name: str
    frames: tuple[np.ndarray, ...]
    positions_xyyaw: tuple[tuple[float, float, float], ...]
    base_dir: Path
    trajectory_source: str
    termination_kind: str
    termination_reason: str
    success: bool | None
    steps: int | None
    complete: bool

    @property
    def key(self) -> tuple[IdentityKey, str]:
        return self.identity, self.event_id


def finalize_episode_observation(
    payload: dict[str, Any],
    *,
    episode_state,
    simulator,
) -> EpisodeFinalization:
    """Apply a client's terminal trajectory without crossing episode boundaries."""

    episode_id = str(
        payload.get("episode_id", "") or payload.get("task_id", "") or ""
    )
    active_episode_id = str(episode_state.last_episode_id or "")
    if not active_episode_id:
        return EpisodeFinalization(False, episode_id, "no_active_episode")
    if episode_id and episode_id != active_episode_id:
        return EpisodeFinalization(False, episode_id, "episode_id_mismatch")

    trajectory = simulator.parse_episode_end_trajectory(payload)
    if trajectory is None:
        return EpisodeFinalization(True, active_episode_id, "no_client_trajectory")
    trajectory = np.asarray(trajectory, dtype=np.float32)
    episode_state.client_trajectory_xyyaw = [
        row.copy() for row in trajectory[:, :3]
    ]
    return EpisodeFinalization(
        True,
        active_episode_id,
        "client_trajectory_updated",
        trajectory_updated=True,
        trajectory_points=int(trajectory.shape[0]),
    )


def take_episode_artifact_snapshot(
    *,
    identity: IdentityKey,
    event_id: str,
    episode_state,
    save_enabled: bool,
    termination_kind: str,
    terminal_payload: dict[str, Any] | None,
    complete: bool,
) -> EpisodeArtifactSnapshot | None:
    """Consume one episode's artifact state exactly once at its terminal event."""

    prior_event_id = episode_state.artifact_terminal_event_id
    if prior_event_id is not None:
        if prior_event_id != event_id:
            raise RuntimeError(
                "episode artifact state was already consumed by "
                f"event_id={prior_event_id}"
            )
        return None
    episode_state.artifact_terminal_event_id = event_id

    artifact_name = str(episode_state.last_artifact_folder or "")
    if not save_enabled or not artifact_name:
        return None

    raw_positions = (
        episode_state.client_trajectory_xyyaw
        or episode_state.mapping_states_xyzyaw
        or episode_state.episode_positions
    )
    positions: list[tuple[float, float, float]] = []
    for position in raw_positions or ():
        row = np.asarray(position, dtype=np.float64).reshape(-1)
        if row.size >= 3 and np.all(np.isfinite(row[:3])):
            positions.append((float(row[0]), float(row[1]), float(row[2])))

    frames = tuple(np.asarray(frame) for frame in episode_state.episode_frames)
    if not frames and not positions:
        return None
    facts = terminal_payload or {}
    raw_success = facts.get("success")
    success = bool(raw_success) if isinstance(raw_success, (bool, np.bool_)) else None
    raw_steps = facts.get("steps")
    steps = (
        int(raw_steps)
        if isinstance(raw_steps, int) and not isinstance(raw_steps, bool)
        else None
    )
    termination_reason = str(
        facts.get("termination_reason")
        or facts.get("reason")
        or termination_kind
        or "client_end"
    )
    return EpisodeArtifactSnapshot(
        identity=identity,
        event_id=event_id,
        artifact_name=artifact_name,
        frames=frames,
        positions_xyyaw=tuple(positions),
        base_dir=Path(episode_state.last_debug_base_dir),
        trajectory_source=(
            "client"
            if episode_state.client_trajectory_xyyaw
            else "server_observation"
        ),
        termination_kind=str(termination_kind or "client_end"),
        termination_reason=termination_reason,
        success=success,
        steps=steps,
        complete=bool(complete),
    )


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_save_png(path: Path, image: Image.Image) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def save_episode_artifacts(
    folder_name: str,
    frames,
    positions,
    base_dir: str | Path,
    *,
    trajectory_source: str = "server_observation",
    termination_kind: str = "client_end",
    termination_reason: str = "client_end",
    success: bool | None = None,
    steps: int | None = None,
    complete: bool = True,
    event_id: str = "",
) -> None:
    """Write one terminal navigation snapshot and browser-compatible video."""

    if not folder_name:
        return
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    save_dir = Path(base_dir) / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)

    position_rows: list[list[float]] = []
    for position in positions if positions is not None else ():
        row = np.asarray(position, dtype=np.float64).reshape(-1)
        if row.size >= 3 and np.all(np.isfinite(row[:3])):
            position_rows.append(
                [float(row[0]), float(row[1]), float(row[2])]
            )
    _atomic_write_json(
        save_dir / "episode_trajectory.json",
        {
            "schema_version": 2,
            "coordinate_frame": "episode_model_xyyaw",
            "position_unit": "m",
            "yaw_unit": "degree",
            "source": str(trajectory_source),
            "termination_kind": str(termination_kind),
            "termination_reason": str(termination_reason),
            "success": success,
            "steps": steps,
            "complete": bool(complete),
            "event_id": str(event_id),
            "positions_xyyaw": position_rows,
        },
    )

    failures: list[Exception] = []
    if frames:
        video_path = save_dir / f"episode_video_{timestamp}.mp4"
        frames_dir = save_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        def video_frames() -> Iterator[np.ndarray]:
            resolution = np.asarray(frames[0]).shape[:2]
            for index, raw_frame in enumerate(frames):
                frame = np.asarray(raw_frame)
                if frame.ndim != 3 or frame.shape[-1] not in {3, 4}:
                    raise ValueError(
                        f"episode frame must be HWC RGB/RGBA, got {frame.shape}"
                    )
                frame = frame[..., :3]
                if frame.dtype != np.uint8:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                if frame.shape[:2] != resolution:
                    height, width = resolution
                    frame = cv2.resize(frame, (width, height))
                _atomic_save_png(
                    frames_dir / f"frame_{index:06d}.png",
                    Image.fromarray(frame),
                )
                yield frame

        try:
            write_h264_video(video_path, video_frames(), fps=5.0)
            logger.info("Saved episode video to %s", video_path)
        except Exception as exc:  # artifact failures never rewrite eval metrics
            failures.append(exc)

    if len(position_rows) > 1:
        trajectory_path = save_dir / f"episode_traj_{timestamp}.png"
        temporary_plot = trajectory_path.with_name(
            f".{trajectory_path.name}.{os.getpid()}.tmp"
        )
        figure = None
        try:
            values = np.asarray(position_rows, dtype=np.float64)
            figure = plt.figure(figsize=(8, 8))
            plt.plot(
                values[:, 0],
                values[:, 1],
                "b-",
                linewidth=2,
                label="Trajectory",
            )
            yaw_rad = np.deg2rad(values[:, 2])
            plt.quiver(
                values[:, 0],
                values[:, 1],
                np.cos(yaw_rad),
                np.sin(yaw_rad),
                color="purple",
                alpha=0.8,
                angles="xy",
                scale_units="xy",
                scale=5,
            )
            plt.scatter(
                values[0, 0], values[0, 1], c="green", marker="^", label="Start"
            )
            plt.scatter(
                values[-1, 0], values[-1, 1], c="red", marker="s", label="End"
            )
            plt.title(f"Episode Trajectory: {folder_name}")
            plt.axis("equal")
            plt.legend()
            plt.grid(True)
            plt.savefig(temporary_plot, format="png", dpi=150, bbox_inches="tight")
            os.replace(temporary_plot, trajectory_path)
            logger.info("Saved episode plot to %s", trajectory_path)
        except Exception as exc:  # artifact failures never rewrite eval metrics
            failures.append(exc)
        finally:
            if figure is not None:
                plt.close(figure)
            temporary_plot.unlink(missing_ok=True)

    if failures:
        details = "; ".join(str(exc) for exc in failures)
        raise RuntimeError(f"episode artifact write failed: {details}")


def write_episode_artifact_snapshot(snapshot: EpisodeArtifactSnapshot) -> None:
    save_episode_artifacts(
        snapshot.artifact_name,
        snapshot.frames,
        snapshot.positions_xyyaw,
        snapshot.base_dir,
        trajectory_source=snapshot.trajectory_source,
        termination_kind=snapshot.termination_kind,
        termination_reason=snapshot.termination_reason,
        success=snapshot.success,
        steps=snapshot.steps,
        complete=snapshot.complete,
        event_id=snapshot.event_id,
    )


class EpisodeArtifactWriter:
    """One bounded process-owned worker for terminal navigation artifacts."""

    def __init__(
        self,
        *,
        queue_capacity: int,
        write_snapshot: Callable[[EpisodeArtifactSnapshot], None] = (
            write_episode_artifact_snapshot
        ),
    ) -> None:
        if isinstance(queue_capacity, bool) or int(queue_capacity) <= 0:
            raise ValueError("queue_capacity must be a positive integer")
        self._queue: asyncio.Queue[EpisodeArtifactSnapshot | None] = (
            asyncio.Queue(maxsize=int(queue_capacity))
        )
        self._write_snapshot = write_snapshot
        self._worker: asyncio.Task[None] | None = None
        self._accepted_keys: set[tuple[IdentityKey, str]] = set()
        self._active = 0
        self._completed = 0
        self._failed = 0
        self._closing = False

    async def submit(self, snapshot: EpisodeArtifactSnapshot) -> bool:
        if self._closing:
            raise RuntimeError("episode artifact writer is closing")
        if snapshot.key in self._accepted_keys:
            return False
        self._accepted_keys.add(snapshot.key)
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())
        try:
            await self._queue.put(snapshot)
        except BaseException:
            self._accepted_keys.discard(snapshot.key)
            raise
        # ``Queue.put`` completes synchronously when capacity is available. Yield
        # once so the worker can claim the item before a caller immediately
        # enters ``close`` and waits for ``Queue.join``.
        await asyncio.sleep(0)
        return True

    def metrics(self) -> dict[str, int]:
        return {
            "artifact_pending": self._queue.qsize() + self._active,
            "artifact_completed": self._completed,
            "artifact_failed": self._failed,
        }

    async def close(self) -> None:
        if self._closing:
            if self._worker is not None:
                await asyncio.shield(self._worker)
            return
        self._closing = True
        if self._worker is None:
            return
        # The worker drains snapshots in FIFO order. Waiting for the worker
        # after its sentinel also avoids relying on Queue.join's internal event
        # when an event loop is being torn down by an embedding test runner.
        await self._queue.put(None)
        await asyncio.shield(self._worker)

    async def _write_off_loop(self, snapshot: EpisodeArtifactSnapshot) -> None:
        """Write one snapshot without using asyncio's process-wide executor."""

        loop = asyncio.get_running_loop()
        complete = asyncio.Event()
        failure: list[Exception] = []

        def write() -> None:
            try:
                self._write_snapshot(snapshot)
            except Exception as exc:  # forwarded on the event-loop thread
                failure.append(exc)
            finally:
                loop.call_soon_threadsafe(complete.set)

        threading.Thread(
            target=write,
            name="enactive-artifact-writer",
            daemon=True,
        ).start()
        await complete.wait()
        if failure:
            raise failure[0]

    async def _run(self) -> None:
        while True:
            snapshot = await self._queue.get()
            try:
                if snapshot is None:
                    return
                self._active = 1
                try:
                    await self._write_off_loop(snapshot)
                except Exception:
                    self._failed += 1
                    logger.exception(
                        "Failed to write episode artifact identity=%s event_id=%s",
                        snapshot.identity,
                        snapshot.event_id,
                    )
                else:
                    self._completed += 1
                finally:
                    self._active = 0
            finally:
                self._queue.task_done()


__all__ = [
    "EpisodeArtifactSnapshot",
    "EpisodeArtifactWriter",
    "EpisodeFinalization",
    "finalize_episode_observation",
    "save_episode_artifacts",
    "take_episode_artifact_snapshot",
    "write_episode_artifact_snapshot",
]
