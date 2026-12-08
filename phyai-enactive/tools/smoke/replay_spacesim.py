"""Replay a recorded 50 Hz LeRobot episode through the shared SpaceSim client.

This is a transport/execution diagnostic, not a learned-policy evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from enactive.runtime.simulator import create_simulator_client
from enactive.core.common.joint_action import joint_axis_unit
from enactive.data.common.lerobot_metadata import feature_axis_labels
from enactive.runtime.simulator.continuous import joint_action_response_fields
from enactive.runtime.simulator.manipulation import ManipulationSimulatorClient
from enactive.runtime.simulator.spacesim_profile import validate_joint_rows


def load_episode_targets(dataset_root: Path, episode_index: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Read existing named absolute targets without relabeling or resampling them."""
    import pyarrow.dataset as ds

    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8-sig"))
    if info.get("fps") != 50:
        raise ValueError("SpaceSim replay requires a recorded 50 Hz episode (20 ms per action)")
    feature = info.get("features", {}).get("action", {})
    names = feature_axis_labels(feature)
    if not names or len(set(names)) != len(names) or feature.get("shape") != [len(names)]:
        raise ValueError("SpaceSim replay requires unique ordered action feature names")
    dataset = ds.dataset(str(dataset_root / "data"), format="parquet", exclude_invalid_files=True)
    table = dataset.to_table(columns=["frame_index", "timestamp", "action"],
                             filter=ds.field("episode_index") == episode_index).sort_by("frame_index")
    if table.num_rows == 0:
        raise ValueError("SpaceSim replay episode was not found")
    frames = np.asarray(table["frame_index"].to_pylist())
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("SpaceSim replay requires contiguous frame_index values starting at zero")
    expected_time = np.arange(len(frames), dtype=np.float64) / 50.0
    if not np.all(np.isfinite(timestamps)) or not np.allclose(timestamps, expected_time, rtol=1e-6, atol=1e-6):
        raise ValueError("SpaceSim replay timestamps must preserve the recorded 20 ms cadence")
    return _targets(table["action"].to_pylist(), names), names


def _targets(actions: Any, names: tuple[str, ...]) -> np.ndarray:
    axes = []
    for name in names:
        unit = joint_axis_unit(name)
        if unit is None:
            raise ValueError(f"SpaceSim replay action axis has an unknown unit: {name!r}")
        axes.append((name, unit))
    return validate_joint_rows(actions, axes=tuple(axes), field="replay actions")


class SpaceSimReplayError(RuntimeError):
    """Retain acknowledged execution evidence when execution or cleanup fails."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__("SpaceSim recorded-target replay failed; see execution report")
        self.report = report


def replay_targets(
    client: ManipulationSimulatorClient, actions: np.ndarray, *, action_names: tuple[str, ...], chunk_size: int = 1,
) -> dict[str, Any]:
    """Use the shared canonical action path and always release the environment."""
    report = {"backend": "spacesim", "mode": "recorded_target_replay", "period_ns": 20_000_000,
              "seed_randomization_supported": False, "episodes": [],
              "execution_complete": False, "close_complete": False}
    try:
        targets = _targets(actions.tolist(), action_names)
        if chunk_size <= 0:
            raise ValueError("SpaceSim replay chunk_size must be positive")
        for spec in client.episodes():
            episode = {"episode_id": spec.episode_id, "execution": [],
                       "requested_steps": len(targets), "executed_steps": 0, "all_targets_applied": False}
            report["episodes"].append(episode)
            client.reset(spec)
            initial = client.get_observation()
            contract = initial["joint_environment_contract"]
            expected = [{"name": name, "unit": joint_axis_unit(name)} for name in action_names]
            if contract["action_axes"] != expected or contract["period_ns"] != report["period_ns"]:
                raise ValueError("SpaceSim session action axes, units or cadence differ from the recorded targets")
            episode["joint_contract"] = contract
            episode["initial_sim_time_ns"] = initial["sim_time_ns"]
            receipts = episode["execution"]
            offset = 0
            while offset < len(targets) and not client.is_done():
                chunk = targets[offset:offset + chunk_size]
                fields = joint_action_response_fields(chunk, execute_horizon=len(chunk), consumer="SpaceSim replay")
                client.apply_actions({**fields, "stop": False})
                receipt = client.drain_debug_execution_trace()
                receipts.append(receipt)
                offset += receipt["executed_steps"]
                episode.update(executed_steps=offset, all_targets_applied=offset == len(targets))
                client.drain_render_frames()
            final = client.get_observation()
            episode.update({**client.termination_info(), "execution": receipts,
                            "final_sim_time_ns": final["sim_time_ns"],
                            "final_render_frame_id": final["render_frame_id"]})
        report["execution_complete"] = True
    except Exception as error:
        report["execution_error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        try:
            client.close()
            report["close_complete"] = True
        except Exception as error:
            report["close_error"] = {"type": type(error).__name__, "message": str(error)}
    if not report["execution_complete"] or not report["close_complete"]:
        raise SpaceSimReplayError(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True, help="SpaceSim JSON/YAML config or inline JSON")
    parser.add_argument("--dataset-root", required=True, type=Path, help="LeRobot root with meta/info.json and data/")
    parser.add_argument("--episode-index", required=True, type=int)
    parser.add_argument("--max-steps", type=int, help="Optional bound on real 20 ms actions")
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1, help="Number of deterministic current-scene repetitions")
    parser.add_argument("--output", required=True, type=Path, help="JSON execution report")
    args = parser.parse_args(argv)
    if args.episode_index < 0 or args.chunk_size <= 0 or args.episodes <= 0:
        parser.error("episode-index must be non-negative; chunk-size and episodes must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("max-steps must be positive")
    actions, action_names = load_episode_targets(args.dataset_root, args.episode_index)
    if args.max_steps is not None:
        actions = actions[:args.max_steps]
    client = create_simulator_client(
        "spacesim", env_config=args.env_config, num_episodes=args.episodes, trials_per_task=args.episodes,
        env_max_steps=len(actions),
    )
    exit_code = 0
    try:
        report = replay_targets(client, actions, action_names=action_names, chunk_size=args.chunk_size)
    except SpaceSimReplayError as error:
        report, exit_code = error.report, 1
    report.update({"dataset_root": str(args.dataset_root), "episode_index": args.episode_index,
                   "requested_steps_per_episode": len(actions)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for episode in report["episodes"]:
        print(f"SpaceSim replay {episode['episode_id']}: "
              f"{episode['executed_steps']}/{episode['requested_steps']} targets applied; "
              f"termination={episode.get('reason', 'execution_error')}")
    print(f"SpaceSim recorded-target replay report: {args.output}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
