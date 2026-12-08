"""INSIGHT native-interpreter catalog, episode execution and aggregation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
import uuid

from enactive.runtime.client.insight import EnactivePolicyDriver
from enactive.runtime.client.policy import EnactiveServerClient
from enactive.core.common.episode_scheduler_protocol import SchedulerClient, atomic_json, stable_digest
from enactive.evaluation.online.evaluation_catalog import select_catalog
from enactive.evaluation.online.insight_results import SCHEMA, merge_insight_results, validate_insight
from enactive.runtime.simulator.insight import InsightConfig

RUNNER_ID = "enactive-canonical-v1"


def build_catalog(config, *, scene_datasets=(), ids=(), target=1):
    from insight_bench.registry import Registry
    from insight_bench.runners.api import load_selected_episodes
    from insight_bench.vln_runtime.episodes.loader import load_episode_records
    from insight_bench.vln_runtime.episodes.scenes import scene_renderer
    from insight_bench.vln_runtime.episodes.selection import select_episode_records

    manifest = Registry.load().get(config.benchmark)
    if not config.episodes_path.is_file():
        raise ValueError(f"episodes_path must be a file: {config.episodes_path}")
    if not config.scene_root.is_dir():
        raise ValueError(f"scene_root must be a directory: {config.scene_root}")
    records = load_episode_records(config.episodes_path)
    all_ids = [str(record["episode_id"]) for record in records]
    if len(all_ids) != len(set(all_ids)) or len(ids) != len(set(ids)):
        raise ValueError("duplicate INSIGHT episode IDs")
    selected = select_episode_records(records, scene_datasets=scene_datasets)
    candidates = [{"episode_id": str(record["episode_id"]),
                   "scene_path": str(config.scene_root / record["scene"]["asset"])} for record in selected]
    selected = select_catalog(candidates, backend="insight", ids=ids, target=target)
    if not selected:
        raise ValueError("INSIGHT episode selection is empty")
    episodes = load_selected_episodes(manifest, config.episodes_path, config.scene_root,
                                     episode_ids=tuple(item["episode_id"] for item in selected))
    rows = [{"episode_id": episode.episode_id, "scene_id": episode.scene.scene_id,
             "scene_path": episode.scene.asset_path, "scene_dataset": episode.scene.dataset,
             "renderer": scene_renderer(episode.scene), "native_episode": episode.to_dict()}
            for episode in episodes]
    for row in rows:
        if row["renderer"] not in {"mesh", "neural"}:
            raise ValueError(f"unsupported INSIGHT renderer: {row['renderer']}")
        row["scheduling_stage"] = {"mesh": 0, "neural": 1}[row["renderer"]]
    rows.sort(key=lambda row: (row["scheduling_stage"], row["scene_path"], row["episode_id"]))
    return {"backend": "insight", "split": config.benchmark, "benchmark_seed": 0,
            "dataset_identity": stable_digest(records), "native_config": config.as_dict(),
            "manifest": manifest.model_dump(mode="json"), "episodes": rows}


def task_config(config):
    from insight_bench.vln_runtime.suite import get_task_config

    native = get_task_config("insight_bench")
    camera = config.camera
    sensors = tuple(replace(sensor, width=camera["width"], height=camera["height"],
                            params={**sensor.params, "hfov_deg": camera["hfov_deg"],
                                    "camera_height_m": camera["height_m"],
                                    "view_yaw_offsets_deg": camera["view_yaw_offsets_deg"]})
                    if sensor.name == "rgb" else sensor for sensor in native.sensors)
    rollout = {**native.metadata.get("rollout", {}), "control_mode": "delta", "drop_lateral": False,
               "waypoint_index": 0, "yaw_lookahead_steps": 1,
               "control_dt_sec": config.control["dt_sec"], "num_steps": config.control["max_steps"],
               "max_horizontal_step_m": config.control["max_horizontal_step_m"],
               "max_yaw_step_deg": config.control["max_yaw_step_deg"]}
    return replace(native, sensors=sensors, metadata={**native.metadata, "rollout": rollout})


def execute_episode(simulator, *, catalog, task, identity, server_url, save_snapshots=False):
    """One transaction used by both front doors. The caller registers identity first."""
    from insight_bench.contracts import AdapterDescriptor, BenchmarkManifest
    from insight_bench.runner import RunContext, VisOptions
    from insight_bench.runners.api import bind_scene_task, open_vis_session, run_scored_episode
    from insight_bench.vln_runtime.episodes import EpisodeSpec
    from insight_bench.vln_runtime.scoring import ScoreManager

    result_path = Path(task["result_path"])
    attempt = result_path.parent
    atomic_json(attempt / "session.json", {"identity": identity, "server_url": server_url, "task_key": task["key"]})
    config = InsightConfig.from_dict(catalog["native_config"])
    episode = EpisodeSpec.from_dict(task["payload"]["native_episode"])
    native_task = bind_scene_task(task_config(config), episode)
    manifest = BenchmarkManifest.model_validate(catalog["manifest"])
    client = EnactiveServerClient(server_url, debug_output_path=str(attempt) if save_snapshots else None,
                                 action_chunking="sync", navigation_task="vln")
    policy = EnactivePolicyDriver(client, config=config, identity=identity, scene_id=episode.scene.scene_id)
    vis = None
    ended = False
    try:
        healthy, detail = client.health_status()
        if not healthy:
            raise RuntimeError(f"policy service unavailable: {detail}")
        if client.runtime_status().get("high_policy_active"):
            raise ValueError("INSIGHT currently requires high policy off")
        descriptor = AdapterDescriptor(adapter_id="enactive-canonical", model_id=os.environ.get("MODEL") or server_url,
                                       metadata={"endpoint": server_url, "runtime": client.runtime_status()})
        vis = open_vis_session(RunContext(artifact_dir=attempt / "native",
                                         vis=VisOptions() if save_snapshots else None),
                               task_config=native_task, episode_ids=[episode.episode_id])
        # The native backend owns scene reuse and resets. Keep one Kit per worker.
        if getattr(simulator, "enactive_scene_path", None) != episode.scene.asset_path:
            simulator.open_scene(native_task)
            simulator.enactive_scene_path = episode.scene.asset_path
        native = run_scored_episode(simulator=simulator, policy=policy, episode=episode,
                                   task_config=native_task, score_manager=ScoreManager(native_task.scoring),
                                   adapter_descriptor=descriptor, manifest=manifest, runner_id=RUNNER_ID,
                                   seed=task["seed"], artifact_dir=attempt / "native", vis=vis)
        if native.status == "error":
            raise RuntimeError(f"INSIGHT episode execution failed: {native.error}")
        ack = client.end_episode(termination_kind=native.response.output, observation=policy.end_observation())
        ended = True
        row = {"schema": SCHEMA, "task_key": task["key"], "episode_id": episode.episode_id,
               "scene_id": episode.scene.scene_id, "scene_dataset": episode.scene.dataset,
               "identity": identity, "native_result": native.model_dump(mode="json"),
               "session_end_ack": ack, "termination": native.response.metadata["termination"],
               "client_trajectory_xyyaw_m": policy.end_observation()["client_trajectory_xyyaw_m"],
               "native_paths": {name: str(attempt / "native" / episode.episode_id / f"{name}.json")
                                for name in ("result", "trace")},
               "manifest": catalog["manifest"], "adapter_descriptor": descriptor.model_dump(mode="json"),
               "runtime_attestation": simulator.runtime_attestation().model_dump(mode="json")}
        atomic_json(result_path, row)
        validate_insight(task, result_path)
        return row
    except Exception as exc:
        cleanup_error = None
        if not ended:
            try:
                client.end_episode(termination_kind="execution_error", observation=policy.end_observation())
            except Exception as cleanup:
                cleanup_error = str(cleanup)
        atomic_json(attempt / "error.json", {"identity": identity, "error": str(exc), "cleanup_error": cleanup_error})
        raise
    finally:
        if vis is not None:
            vis.write_manifest()


def summarize(output):
    from insight_bench.contracts import AdapterDescriptor, BenchmarkManifest, EpisodeRunResult, RuntimeAttestation
    from insight_bench.runners.api import summarize_episode_results

    output = Path(output)
    rows = [json.loads(line) for line in (output / "result.json").read_text().splitlines() if line.strip()]
    if not rows:
        return
    first = rows[0]
    manifest = BenchmarkManifest.model_validate(first["manifest"])
    result = summarize_episode_results(
        manifest=manifest, adapter_descriptor=AdapterDescriptor.model_validate(first["adapter_descriptor"]),
        runner_id=RUNNER_ID, seed=0, episode_results=[EpisodeRunResult.model_validate(row["native_result"]) for row in rows],
        attestation=RuntimeAttestation.model_validate(first["runtime_attestation"]),
        expected_episodes=manifest.metadata.get("episode_count"))
    atomic_json(output / "run-result.json", result.model_dump(mode="json"))


def run_worker(catalog, simulator, scheduler, *, server_url, save_snapshots):
    while True:
        response = scheduler.claim(scene_path=getattr(simulator, "enactive_scene_path", None),
                                   recycle_on_scene_change=True)
        if response.get("stop"):
            return
        task = response.get("task")
        if task is None:
            time.sleep(response["wait_seconds"])
            continue
        scheduler.start(task)
        identity = {"assignment_id": task["lease_id"],
                    "env_id": f"insight:{scheduler.worker}:{scheduler.generation}",
                    "episode_id": task["payload"]["episode_id"]}
        scheduler.session(task, identity)
        try:
            row = execute_episode(simulator, catalog=catalog, task=task, identity=identity,
                                  server_url=server_url, save_snapshots=save_snapshots)
            scheduler.complete(task, row)
        except Exception as exc:
            scheduler.error(task, exc)
            raise


def run_standalone(catalog, simulator, *, server_url, output, save_snapshots):
    from enactive.evaluation.online.dynamic_evaluation import make_tasks

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    atomic_json(output / "catalog.json", catalog)
    atomic_json(output / "run_identity.json", {"run_uuid": run_id, "server_url": server_url})
    tasks = make_tasks(catalog, catalog["episodes"], "insight")
    completed = []
    try:
        for task in tasks:
            episode_id = task["payload"]["episode_id"]
            identity = {"assignment_id": f"standalone:{run_id}:{episode_id}",
                        "env_id": f"standalone:{run_id}:0", "episode_id": episode_id}
            task["result_path"] = str(output / "attempts" / stable_digest(task["key"])[:20] / run_id / "result.json")
            execute_episode(simulator, catalog=catalog, task=task, identity=identity,
                            server_url=server_url, save_snapshots=save_snapshots)
            completed.append(task["result_path"])
            atomic_json(output / "completed.json", completed)
    finally:
        merge_insight_results(completed, output, tasks=tasks)
        summarize(output)


def add_selection_args(parser):
    parser.add_argument("--insight-config", required=True)
    parser.add_argument("--scene-datasets", default="", help="comma-separated native scene datasets")
    parser.add_argument("--ids", default="", help="comma-separated string episode IDs")
    parser.add_argument("--target", type=int, default=1, help="0 selects all matching episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("catalog", "standalone"):
        child = sub.add_parser(command)
        add_selection_args(child)
        child.add_argument("--insight-root", type=Path, required=True)
        child.add_argument("--out", type=Path, required=True)
        if command == "standalone":
            child.add_argument("--server-url", required=True)
            child.add_argument("--gpu", type=int, default=0)
            child.add_argument("--save-snapshots", action="store_true")
    sub.add_parser("run")
    reducer = sub.add_parser("summarize")
    reducer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command in {"catalog", "standalone"}:
        sys.path.insert(0, str(args.insight_root.resolve() / "src"))
        catalog = build_catalog(InsightConfig.load(args.insight_config),
                                scene_datasets=tuple(filter(None, args.scene_datasets.split(","))),
                                ids=tuple(filter(None, args.ids.split(","))), target=args.target)
    if args.command == "catalog":
        atomic_json(args.out, catalog)
        return
    if args.command == "summarize":
        summarize(args.out)
        return
    if args.command == "run":
        catalog = json.loads(Path(os.environ["ENACTIVE_EVALUATION_CATALOG"]).read_text())
    # Kit must receive the physical GPU index without a second visibility remap.
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    from insight_bench.simulator.base import default_backend
    from insight_bench.simulator.isaac import isaac_app, load_camera_walk_backend, release_isaac_app_on_success

    isaac_app().configure_device(args.gpu if args.command == "standalone" else int(os.environ["GPU"]))
    simulator = load_camera_walk_backend(default_backend().backend_id)
    try:
        if args.command == "standalone":
            run_standalone(catalog, simulator, server_url=args.server_url, output=args.out,
                           save_snapshots=args.save_snapshots)
        else:
            scheduler = SchedulerClient.from_environment()
            if scheduler is None:
                raise ValueError("managed INSIGHT worker requires scheduler environment")
            run_worker(catalog, simulator, scheduler, server_url=f"http://127.0.0.1:{os.environ['PORT']}/act",
                       save_snapshots=os.environ.get("ENACTIVE_SIM_SAVE_SNAPSHOTS") == "1")
    finally:
        simulator.close()
    release_isaac_app_on_success(0)


if __name__ == "__main__":
    main()
