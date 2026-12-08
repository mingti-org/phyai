#!/usr/bin/env python3
"""Check train/eval pose and delta conventions for VLN-CE/Habitat.

This script has two independent modes:

- ``training`` reads one VLN-CE parquet episode and verifies that
  ``action[:4]`` matches the local delta reconstructed from consecutive
  ``observation.state`` rows.
- ``habitat`` opens one Habitat episode, executes a short action sequence,
  and prints the same state/delta convention using GPS + compass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def wrap_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def local_delta(prev_state: np.ndarray, curr_state: np.ndarray) -> np.ndarray:
    """Return [dx, dy, dz, dyaw] in the previous state's local frame."""
    dx_w = float(curr_state[0] - prev_state[0])
    dy_w = float(curr_state[1] - prev_state[1])
    dz = float(curr_state[2] - prev_state[2])
    dyaw = wrap_deg(float(curr_state[3] - prev_state[3]))
    theta = math.radians(float(prev_state[3]))
    cos_a = math.cos(-theta)
    sin_a = math.sin(-theta)
    dx = dx_w * cos_a - dy_w * sin_a
    dy = dx_w * sin_a + dy_w * cos_a
    return np.asarray([dx, dy, dz, dyaw], dtype=np.float64)


def summarize_errors(rows: list[dict]) -> dict:
    if not rows:
        return {}
    err = np.asarray([r["abs_err"] for r in rows], dtype=np.float64)
    return {
        "n": int(err.shape[0]),
        "max_abs_err": err.max(axis=0).tolist(),
        "mean_abs_err": err.mean(axis=0).tolist(),
    }


def run_training(args: argparse.Namespace) -> dict:
    import pyarrow.parquet as pq

    table = pq.read_table(
        args.parquet,
        columns=["observation.state", "action"],
    ).to_pydict()
    states = [np.asarray(v[:4], dtype=np.float64) for v in table["observation.state"]]
    actions = [np.asarray(v[:4], dtype=np.float64) for v in table["action"]]

    rows = []
    max_steps = min(args.max_steps, len(states) - 1)
    for idx in range(max_steps):
        recon = local_delta(states[idx], states[idx + 1])
        action = actions[idx]
        rows.append(
            {
                "idx": idx,
                "state": states[idx].tolist(),
                "next_state": states[idx + 1].tolist(),
                "action_first4": action.tolist(),
                "reconstructed_delta": recon.tolist(),
                "abs_err": np.abs(recon - action).tolist(),
            }
        )

    return {
        "mode": "training",
        "parquet": str(args.parquet),
        "summary": summarize_errors(rows),
        "rows": rows,
    }


def _habitat_state_from_obs(obs: dict, rel_height: float) -> np.ndarray:
    gps = np.asarray(obs["gps"], dtype=np.float64).reshape(-1)
    compass = float(np.asarray(obs["compass"]).reshape(-1)[0])
    # Match Enactive training coordinates: +x forward, +y physical left, +yaw
    # physical left. Habitat GPS is [forward, physical-right].
    return np.asarray([gps[0], -gps[1], rel_height, math.degrees(compass)], dtype=np.float64)


def run_habitat(args: argparse.Namespace) -> dict:
    benchmark_root = Path(args.benchmark_root).resolve()
    sys.path.insert(0, str(benchmark_root))

    import habitat
    from habitat import Env
    from habitat import get_config as get_habitat_config

    config = get_habitat_config(str(args.config))
    with habitat.config.read_write(config):
        config.habitat.dataset.split = args.split
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = int(args.sim_gpu)

    env = Env(config=config)
    try:
        obs = env.reset()
        initial_height = float(env.sim.get_agent_state().position[1])
        states = []
        states.append(_habitat_state_from_obs(obs, 0.0))

        actions = [int(x) for x in args.actions.split(",") if x.strip()]
        rows = []
        prev_state = states[-1]
        for step, action in enumerate(actions):
            obs = env.step(action)
            current_height = float(env.sim.get_agent_state().position[1])
            curr_state = _habitat_state_from_obs(obs, current_height - initial_height)
            delta = local_delta(prev_state, curr_state)
            rows.append(
                {
                    "step": step,
                    "habitat_action": action,
                    "prev_state": prev_state.tolist(),
                    "curr_state": curr_state.tolist(),
                    "reconstructed_delta": delta.tolist(),
                }
            )
            states.append(curr_state)
            prev_state = curr_state

        forward_deltas = [r["reconstructed_delta"] for r in rows if r["habitat_action"] == 1]
        turn_right_deltas = [r["reconstructed_delta"] for r in rows if r["habitat_action"] == 3]
        turn_left_deltas = [r["reconstructed_delta"] for r in rows if r["habitat_action"] == 2]

        def _mean_or_none(values):
            if not values:
                return None
            return np.asarray(values, dtype=np.float64).mean(axis=0).tolist()

        return {
            "mode": "habitat",
            "config": str(args.config),
            "split": args.split,
            "episode_id": getattr(env.current_episode, "episode_id", None),
            "scene_id": getattr(env.current_episode, "scene_id", None),
            "actions": actions,
            "mean_forward_delta": _mean_or_none(forward_deltas),
            "mean_turn_right_delta": _mean_or_none(turn_right_deltas),
            "mean_turn_left_delta": _mean_or_none(turn_left_deltas),
            "rows": rows,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["training", "habitat"], required=True)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=REPO_ROOT / "datasets/InternData-N1/exp/VLN-CE-r2r/data/chunk-000/episode_000000.parquet",
    )
    parser.add_argument("--max_steps", type=int, default=32)
    parser.add_argument(
        "--benchmark_root",
        type=Path,
        default=REPO_ROOT / "benchmarks/Habitat-Navigation-Benchmark",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "benchmarks/Habitat-Navigation-Benchmark/scripts/eval/configs/vln_r2r_no_oracle.yaml",
    )
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--sim_gpu", type=int, default=0)
    parser.add_argument("--actions", default="1,1,3,1,2,1")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = run_training(args) if args.mode == "training" else run_habitat(args)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
