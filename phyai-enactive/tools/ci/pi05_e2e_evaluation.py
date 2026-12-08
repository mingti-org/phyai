"""Evaluate a newly exported policy through production HTTP and native LIBERO."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterator

import numpy as np
import requests


def action_metrics(prediction: np.ndarray, target: np.ndarray, scale: np.ndarray) -> dict[str, Any]:
    """Score unpadded physical actions, with quantile-scaled metrics for mixed units."""
    prediction, target, scale = (np.asarray(value, dtype=np.float64) for value in (prediction, target, scale))
    if prediction.ndim != 2 or not prediction.size or prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical non-empty [step, action] shapes")
    if scale.shape != (prediction.shape[1],) or not np.all(scale > 0):
        raise ValueError("Action quantile ranges must be positive and cover all physical action dimensions")
    if not all(np.isfinite(value).all() for value in (prediction, target, scale)):
        raise ValueError("Action metrics require finite predictions, targets, and quantile ranges")
    error = prediction - target
    normalized = 2.0 * error / scale
    return {
        "steps": len(prediction),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mae_per_dimension": np.abs(error).mean(axis=0).tolist(),
        "normalized_mae": float(np.abs(normalized).mean()),
        "normalized_rmse": float(np.sqrt(np.square(normalized).mean())),
    }


def compare_evaluations(
    baseline: dict[str, Any], candidate: dict[str, Any], *, max_relative_regression: float,
    absolute_tolerance: float = 1e-6, max_action_abs_error: float = 0.0,
) -> dict[str, Any]:
    """Gate a paired smoke; native successes are required to remain successes."""
    if not np.isfinite(max_relative_regression) or max_relative_regression < 0:
        raise ValueError("max_relative_regression must be finite and non-negative")
    if not np.isfinite(absolute_tolerance) or absolute_tolerance < 0:
        raise ValueError("absolute_tolerance must be finite and non-negative")
    if not np.isfinite(max_action_abs_error) or max_action_abs_error < 0:
        raise ValueError("max_action_abs_error must be finite and non-negative")
    if baseline["settings"] != candidate["settings"]:
        raise ValueError("Paired evaluation settings differ")
    first, second = baseline["open_loop"], candidate["open_loop"]
    if first["sample_ids"] != second["sample_ids"]:
        raise ValueError("Paired open-loop sample identities differ")
    if first["source_files_sha256"] != second["source_files_sha256"]:
        raise ValueError("Paired heldout source file contents differ")
    if first.get("selection") != second.get("selection"):
        raise ValueError("Paired open-loop action selection differs")
    checks = {}
    differences = []
    for old, new in zip(first["samples"], second["samples"], strict=True):
        if old.get("action_indices") != new.get("action_indices"):
            raise ValueError("Paired open-loop action indices differ")
        if old["target"] != new["target"]:
            raise ValueError("Paired heldout targets differ")
        old_actions, new_actions = np.asarray(old["prediction"]), np.asarray(new["prediction"])
        if old_actions.shape != new_actions.shape or not old_actions.size:
            raise ValueError("Paired policy output shapes differ or are empty")
        differences.append(float(np.abs(old_actions - new_actions).max()))
    checks["restored_policy_actions"] = {
        "max_abs_error": max(differences), "limit": max_action_abs_error,
        "passed": bool(np.isfinite(differences).all() and max(differences) <= max_action_abs_error),
    }
    for metric in ("normalized_mae", "normalized_rmse"):
        before, after = float(first["metrics"][metric]), float(second["metrics"][metric])
        limit = before * (1.0 + max_relative_regression) + absolute_tolerance
        checks[metric] = {"baseline": before, "candidate": after, "limit": limit,
                          "passed": bool(np.isfinite([before, after]).all() and after <= limit)}
    old_episodes, new_episodes = baseline["closed_loop"]["episodes"], candidate["closed_loop"]["episodes"]
    if not old_episodes or len(old_episodes) != len(new_episodes):
        raise ValueError("Paired closed-loop episode counts differ or are empty")
    lost = []
    for old, new in zip(old_episodes, new_episodes, strict=True):
        if old["episode_id"] != new["episode_id"]:
            raise ValueError("Paired closed-loop episode identities differ")
        if old["success"] and not new["success"]:
            lost.append(old["episode_id"])
    checks["closed_loop_successes"] = {
        "baseline": sum(bool(item["success"]) for item in old_episodes),
        "candidate": sum(bool(item["success"]) for item in new_episodes),
        "lost_episode_ids": lost, "passed": not lost,
    }
    checks["restored_closed_loop"] = {
        "passed": all(old["action_trace_sha256"] == new["action_trace_sha256"]
                      and old["termination_info"] == new["termination_info"]
                      for old, new in zip(old_episodes, new_episodes, strict=True)),
    }
    checks["seeded_open_loop_repeat"] = {
        "passed": bool(first["repeat_exact"] and second["repeat_exact"]),
    }
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks,
            "scope": "Fixed small smoke, not a full-suite LIBERO success-rate claim"}


@contextmanager
def policy_server(args: argparse.Namespace, output: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    # Reuse the existing server process lifecycle; do not assign a physical GPU
    # number because Slurm owns CUDA_VISIBLE_DEVICES and its logical device map.
    from scripts.entrypoints.eval.openpi_libero_suite import _free_port, _terminate, _wait_for_server

    port = _free_port()
    environment = os.environ.copy()
    for key in ("ENACTIVE_SIM_COMPUTE_PRECISION", "ENACTIVE_SIM_COMPILE_MODE", "ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE",
                "ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG"):
        environment.pop(key, None)
    environment.update({
        "ENACTIVE_SIM_MODEL_PATH": str(args.checkpoint),
        "ENACTIVE_SIM_PORT": str(port),
        "ENACTIVE_SIM_HOST": "127.0.0.1",
        "ENACTIVE_SIM_INFERENCE_RUNTIME": str(args.inference_runtime) if args.inference_runtime else "",
        "ENACTIVE_SIM_NUM_INFERENCE_STEPS": str(args.inference_steps),
        "ENACTIVE_SIM_POLICY_SEED": str(args.seed),
        "ENACTIVE_SIM_DEBUG_DIR": str(output / "server_debug"),
        "ENACTIVE_MANIPULATION_HIGH_POLICY": "off",
        "PYTHONHASHSEED": str(args.seed),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    command = [sys.executable, "-c", (
        "import runpy,torch; "
        "assert torch.cuda.is_available(), 'Real CUDA is required for the policy E2E smoke'; "
        "torch.use_deterministic_algorithms(True); "
        "torch.backends.cuda.matmul.allow_tf32=False; "
        "torch.backends.cudnn.allow_tf32=False; "
        "torch.backends.cudnn.benchmark=False; "
        "runpy.run_module('enactive.runtime.inference.server',run_name='__main__')"
    )]
    log_path = output / "policy_server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, text=True)
        try:
            _wait_for_server(process, port=port, timeout=args.server_timeout, log_path=log_path)
            base_url = f"http://127.0.0.1:{port}"
            response = requests.get(base_url + "/healthz", timeout=30)
            response.raise_for_status()
            status = response.json()
            if Path(status["checkpoint"]).resolve() != args.checkpoint.resolve():
                raise ValueError("Production server loaded a different checkpoint from the requested stage")
            yield base_url, status
        finally:
            _terminate(process)


def evaluate_open_loop(args: argparse.Namespace, base_url: str, status: dict[str, Any]) -> dict[str, Any]:
    from enactive.runtime.client.openpi import HttpPolicyClient
    from enactive.data.trajectory.libero import OpenPILiberoDataset

    horizon = int(status["policy_action_horizon"])
    width = int(status["policy_action_dim"])
    selected_horizon = getattr(args, "open_loop_horizon", None)
    if selected_horizon is not None:
        if type(selected_horizon) is not int or selected_horizon <= 0:
            raise ValueError("open-loop-horizon must be a positive integer")
        if horizon < selected_horizon:
            raise ValueError(f"Policy horizon {horizon} is shorter than open-loop-horizon {selected_horizon}")
    dataset = OpenPILiberoDataset(args.dataset, action_horizon=horizon, require_all_episodes=False)
    indices = args.sample_indices
    if not indices or len(set(indices)) != len(indices) or any(index < 0 or index >= len(dataset) for index in indices):
        raise ValueError("sample-indices must be unique valid heldout dataset indices")
    stats = dataset.norm_stats["actions"]
    scale = np.asarray(stats["q99"][:width]) - np.asarray(stats["q01"][:width])
    client = HttpPolicyClient(base_url + "/act")
    require_state_response = getattr(args, "require_state_response", False)
    if require_state_response and len(indices) < 2:
        raise ValueError("State response requires two fixed real sample indices")

    def infer(payload: dict[str, Any]) -> np.ndarray:
        response = requests.post(base_url + "/reset", timeout=30)
        response.raise_for_status()
        prediction = np.asarray(client.infer(payload)["actions"], dtype=np.float32)
        if prediction.shape != (horizon, width):
            raise ValueError(f"Policy action shape {prediction.shape} differs from {(horizon, width)}")
        if not np.isfinite(prediction).all():
            raise ValueError("Policy actions must be finite before open-loop selection")
        return prediction

    samples, predictions, targets, source_files = [], [], [], {}
    repeat_exact = True
    state_response = None
    state_response_validation_error = "State response requires two finite physical LIBERO states of shape (8,)"
    for index in indices:
        try:
            sample = dataset[index]
        except ValueError as exc:
            if require_state_response:
                raise ValueError(state_response_validation_error) from exc
            raise
        metadata = sample["sample_meta"]
        source = dataset._episode_path(metadata["episode_index"])
        relative = str(source.relative_to(dataset.root))
        if relative not in source_files:
            source_files[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
        padding = np.asarray(metadata["action_is_pad"], dtype=bool)
        target = np.asarray(sample["actions"])
        if selected_horizon is not None and (
            target.ndim != 2 or len(target) < selected_horizon or padding.shape != (len(target),)
            or padding[:selected_horizon].any()
        ):
            raise ValueError(f"Open-loop sample {index} must contain {selected_horizon} real unpadded target actions")
        payload = {"observation/image": sample["rgb_views"]["base"],
                   "observation/wrist_image": sample["rgb_views"]["left_wrist"],
                   "observation/state": sample["state"], "prompt": sample["instruction"]}
        probe_state = require_state_response and index == indices[0]
        if probe_state:
            try:
                donor = dataset[indices[-1]]
            except ValueError as exc:
                raise ValueError(state_response_validation_error) from exc
            states = [np.asarray(item["state"], dtype=np.float32) for item in (sample, donor)]
            if any(state.shape != (8,) or not np.isfinite(state).all() for state in states):
                raise ValueError(state_response_validation_error)
            if np.array_equal(*states):
                raise ValueError("State response requires distinct states at the fixed sample indices")
            # Change only state. Reusing the complete donor observation would
            # confound this probe with its different image or instruction.
            changed_payload = {**payload, "observation/state": states[1]}
        repeated, changed = [], []
        # Every sample gets the same explicit noise seed on both checkpoints;
        # neither checkpoint paths nor random HTTP request IDs affect noise.
        for _ in range(2):
            repeated.append(infer(payload))
            if probe_state:
                changed.append(infer(changed_payload))
        exact = np.array_equal(repeated[0], repeated[1])
        repeat_exact = repeat_exact and exact
        if probe_state:
            max_change = float(np.abs(repeated[0].astype(np.float64) - changed[0]).max())
            state_repeat_exact = exact and np.array_equal(changed[0], changed[1])
            state_response = {
                "passed": bool(state_repeat_exact and max_change > 0),
                "sample_indices": [indices[0], indices[-1]],
                "sample_ids": [f"episode-{item['sample_meta']['episode_index']:06d}:frame-{item['sample_meta']['frame_index']:06d}"
                               for item in (sample, donor)],
                "states": [state.tolist() for state in states], "noise_seed": args.seed,
                "action_max_abs_change": max_change, "repeat_exact": bool(state_repeat_exact),
                "predictions": [repeated[0].tolist(), changed[0].tolist()],
                "scope": "Fixed first-sample images/instruction; last-sample state only; reset before A/B/A/B inference",
            }
        selected = slice(0, selected_horizon) if selected_horizon is not None else ~padding
        prediction, target = repeated[0][selected], target[selected]
        identity = f"episode-{metadata['episode_index']:06d}:frame-{metadata['frame_index']:06d}"
        samples.append({"sample_id": identity, "dataset_index": index,
                        "task_index": metadata["task_index"], "instruction": sample["instruction"],
                        "noise_seed": args.seed, "repeat_exact": exact,
                        "prediction": prediction.tolist(), "target": target.tolist(),
                        "metrics": action_metrics(prediction, target, scale)})
        if selected_horizon is not None:
            samples[-1]["action_indices"] = list(range(selected_horizon))
        predictions.append(prediction)
        targets.append(target)
    report = {"sample_ids": [sample["sample_id"] for sample in samples], "samples": samples,
              "repeat_exact": repeat_exact, "source_files_sha256": source_files, "quantile_ranges": scale.tolist(),
              "metrics": action_metrics(np.concatenate(predictions), np.concatenate(targets), scale)}
    if selected_horizon is not None:
        report["selection"] = {"mode": "prefix", "horizon": selected_horizon, "requires_unpadded_targets": True}
    if state_response is not None:
        report["state_response"] = state_response
    return report


def evaluate_closed_loop(args: argparse.Namespace, base_url: str, output: Path) -> dict[str, Any]:
    from enactive.runtime.client.deploy import run_episodes
    from enactive.runtime.client.policy import EnactiveServerClient
    from enactive.runtime.simulator.mujoco.client import build_simulator_client

    backend = build_simulator_client(
        env_profile="libero", env_config=args.suite, env_root=args.libero_root,
        env_python=args.libero_python, num_episodes=args.episode_offset + args.episodes,
        trials_per_task=args.trials_per_task,
        action_execute_horizon=args.execute_horizon, env_seed=args.seed, env_max_steps=args.max_steps,
    )
    expected_ids = [f"{args.suite}:task-{index // args.trials_per_task:02d}:trial-{index % args.trials_per_task:02d}"
                    for index in range(args.episode_offset, args.episode_offset + args.episodes)]
    try:
        if [spec.episode_id for spec in backend.episodes()][args.episode_offset:] != expected_ids:
            raise ValueError("LIBERO fixed task/trial manifest changed; missing initial states cannot be skipped")
    except BaseException:
        backend.close()
        raise
    client = EnactiveServerClient(base_url + "/act", action_chunking="sync")
    summary = run_episodes(backend, client, output, save_snapshots=True, video_fps=10,
                           episode_ids=expected_ids)
    if summary["num_episodes"] != args.episodes:
        raise ValueError("LIBERO did not produce the requested fixed episode count")
    for episode in summary["episodes"]:
        detail = json.loads((output / episode["folder"] / "client_result.json").read_text())
        errors = [name for name in ("execution_error", "termination_info_error", "server_episode_end_error") if name in detail]
        if errors or detail["end_reason"] not in {"success", "max_steps"}:
            raise ValueError(f"Incomplete native LIBERO episode {episode['episode_id']}: {errors}, {detail['end_reason']}")
        if not detail.get("server_episode_end") or not detail["steps"]:
            raise ValueError("LIBERO smoke requires executed policy actions and confirmed episode release")
        for step in detail["steps"]:
            actions = np.asarray(step["continuous_action"], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                raise ValueError("Native LIBERO rollout contains invalid physical policy actions")
        action_trace = [{key: step[key] for key in ("step_id", "continuous_action", "chunk_execute_horizon")}
                        for step in detail["steps"]]
        episode["action_trace_sha256"] = hashlib.sha256(
            json.dumps(action_trace, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if not 0 < episode["termination_info"]["action_steps"] <= args.max_steps:
            raise ValueError("LIBERO action count is outside the fixed execution budget")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset", "libero-root", "libero-python", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--inference-runtime", type=Path)
    parser.add_argument("--sample-indices", nargs="+", type=int, required=True)
    parser.add_argument("--require-state-response", action="store_true",
                        help="Require deterministic actions to change when only the first sample's state is replaced by the last sample's state")
    parser.add_argument("--open-loop-horizon", type=int,
                        help="Score this common real action prefix; policy and unpadded targets must cover it (default: full policy horizon)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--episode-offset", type=int, default=0,
                        help="Start at this index in the fixed task/trial catalogue; excludes training trials")
    parser.add_argument("--trials-per-task", type=int, default=2)
    parser.add_argument("--suite", default="libero_spatial", choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"))
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--execute-horizon", type=int, default=5)
    parser.add_argument("--server-timeout", type=float, default=1200)
    args = parser.parse_args()
    if min(args.episodes, args.trials_per_task, args.max_steps, args.execute_horizon, args.inference_steps) <= 0:
        parser.error("Episode, action and inference budgets must be positive")
    if args.episode_offset < 0:
        parser.error("episode-offset must be nonnegative")
    if args.open_loop_horizon is not None and args.open_loop_horizon <= 0:
        parser.error("open-loop-horizon must be a positive integer")
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {name: getattr(args, name) for name in (
        "sample_indices", "seed", "inference_steps", "episodes", "trials_per_task", "suite", "max_steps", "execute_horizon",
    )}
    if args.episode_offset:
        settings["episode_offset"] = args.episode_offset
    if args.open_loop_horizon is not None:
        settings["open_loop_horizon"] = args.open_loop_horizon
    # Dataset content and runtime identity are paired, not machine-specific paths.
    from enactive.runtime.inference.common.precision import load_inference_runtime

    runtime = load_inference_runtime(args.inference_runtime)
    settings["inference_runtime"] = {"compute_precision": runtime.precision.compute_precision, "compile_mode": runtime.compile_mode}
    settings["inference_runtime_sha256"] = hashlib.sha256(args.inference_runtime.read_bytes()).hexdigest() if args.inference_runtime else None
    settings["dataset_meta_sha256"] = {
        name: hashlib.sha256((args.dataset / "meta" / name).read_bytes()).hexdigest()
        for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "openpi_norm_stats.json")
    }
    settings["libero_assets_sha256"] = {}
    package = args.libero_root / "libero" / "libero"
    for kind in ("bddl_files", "init_files"):
        files = sorted((package / kind / args.suite).glob("*"))
        if not files:
            raise FileNotFoundError(f"LIBERO suite {args.suite} has no {kind}")
        settings["libero_assets_sha256"].update({
            str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files if path.is_file()
        })
    with policy_server(args, args.output) as (base_url, status):
        open_loop = evaluate_open_loop(args, base_url, status)
        closed_loop = evaluate_closed_loop(args, base_url, args.output / "closed_loop")
    report = {"schema": "enactive.pi05-e2e-evaluation.v1", "checkpoint": str(args.checkpoint.absolute()),
              "settings": settings, "policy_status": status, "open_loop": open_loop, "closed_loop": closed_loop}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not open_loop["repeat_exact"]:
        raise RuntimeError("Seeded repeated open-loop inference differs")
    if args.require_state_response and not open_loop["state_response"]["passed"]:
        raise RuntimeError("State-only intervention must change actions with exact seeded repeats")


if __name__ == "__main__":
    main()
