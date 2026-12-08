"""Backend-specific catalogs and native result contracts for the shared supervisor."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from functools import partial
from pathlib import Path

from enactive.runtime.client.policy import episode_end_event_id
from enactive.evaluation.online.dynamic_pool import ProcessSpec, check_resume_paths, run_dynamic_pool
from enactive.core.common.episode_scheduler_protocol import atomic_json, episode_seed, stable_digest
from enactive.core.common.policy_protocol import episode_end_acknowledged
from enactive.evaluation.online.evaluation_catalog import select_catalog
from enactive.evaluation.online.pool_topology import build_process_specs
from enactive.evaluation.online.evtbench_results import merge_evtbench_results, validate_evtbench
from enactive.evaluation.online.habitat_results import merge_habitat_results, validate_habitat
from enactive.evaluation.online.hm3d_results import (
    merge_scheduled_hm3d_collection,
    merge_scheduled_hm3d_results,
    validate_hm3d,
    validate_hm3d_collection,
)
from enactive.evaluation.online.ovon_results import (
    merge_scheduled_ovon_collection,
    merge_scheduled_ovon_results,
    validate_ovon,
    validate_ovon_collection,
)
from enactive.runtime.simulator.objectnav_instruction import objectnav_instruction


def python_package_identity(python: Path, packages: tuple[str, ...]) -> dict:
    """Read lightweight native-runtime identity without importing a simulator."""
    script = (
        "import importlib.metadata,json,platform,sys;"
        "print(json.dumps({'python':platform.python_version(),"
        "'packages':{name:importlib.metadata.version(name) for name in sys.argv[1:]}}))"
    )
    completed = subprocess.run(
        [str(Path(python).absolute()), "-c", script, *packages],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    payload = json.loads(completed.stdout)
    versions = payload.get("packages") if isinstance(payload, dict) else None
    if not isinstance(versions, dict) or set(versions) != set(packages):
        raise ValueError("native Python package identity is incomplete")
    return {
        "python": str(payload.get("python", "")),
        "packages": {name: str(versions[name]) for name in packages},
    }


def load_catalog(
    args,
    *,
    backend,
    root,
    python,
    config,
    split,
    data_root=None,
    ovon_root=None,
    scenes_dir=None,
    benchmark_seed=None,
    env_overrides=None,
):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "catalog_probes" / (uuid.uuid4().hex + ".json")
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    search_paths = [str(args.repo), str(root)]
    if backend == "habitat":
        search_paths.append(str(root / "habitat-lab/habitat-lab"))
    elif backend != "evtbench":
        search_paths.append(str(root / "habitat-lab"))
    env["PYTHONPATH"] = os.pathsep.join([*search_paths, env.get("PYTHONPATH", "")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with (output / "catalog.log").open("a") as log:
        subprocess.run(
            [
                str(python),
                "-m",
                "enactive.evaluation.online.evaluation_catalog",
                "--backend",
                backend,
                "--config",
                str(config),
                "--split",
                split,
                "--output",
                str(destination),
                *(["--data-root", str(data_root)] if data_root else []),
                *(["--ovon-root", str(ovon_root)] if ovon_root else []),
                *(["--scenes-dir", str(scenes_dir)] if scenes_dir else []),
                *(
                    ["--benchmark-seed", str(benchmark_seed)]
                    if benchmark_seed is not None
                    else []
                ),
            ],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    return json.loads(destination.read_text())


def inference_contract(args, *, collection=False, backend=None):
    checkpoint = Path(args.checkpoint).resolve()
    model_files = [*checkpoint.glob("*.safetensors"), *checkpoint.glob("*.json"),
                   *checkpoint.glob("meta/*.json"), *checkpoint.glob("*.bin"), *checkpoint.glob("*.model")]
    identity = {}
    for path in sorted(model_files):
        if not path.is_file() or path.name == "trainer_state.json":
            continue
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Checkpoint changed while computing its inference contract: {path}")
        identity[str(path.relative_to(checkpoint))] = {"size": before.st_size, "sha256": digest.hexdigest()}
    prompt = Path(args.prompt).resolve()
    environment = {
        key: value
        for key, value in os.environ.items()
        if (
            key.startswith(("ENACTIVE_SIM_", "ENACTIVE_HIGH_POLICY_", "HABITAT_", "EVTBENCH_"))
            or key in {"INIT_LOOK_DOWN_STEPS", "MAX_STEPS"}
        )
        and not any(word in key for word in ("PATH", "DIR", "ROOT", "PYTHON", "PORT", "GPU"))
        and key not in {"ENACTIVE_SIM_NORMALIZATION_TASK", "ENACTIVE_SIM_NORMALIZATION_PATH"}
    }
    runtime = os.environ.get("ENACTIVE_SIM_INFERENCE_RUNTIME", "")
    normalization = {
        field: str(getattr(args, "normalization_" + field, None)
                   or os.environ.get("ENACTIVE_SIM_NORMALIZATION_" + field.upper(), "")).strip() or None
        for field in ("task", "path")
    }
    normalization_path = Path(normalization["path"]).expanduser() if normalization["path"] else None
    if normalization_path is not None:
        normalization_path = (Path(args.repo) / normalization_path).resolve()
    contract = {
        "checkpoint": str(checkpoint),
        "model_files": identity,
        "prompt_sha256": stable_digest(prompt.read_text()),
        "inference_runtime_sha256": stable_digest(Path(runtime).read_text()) if runtime else None,
        "inference_environment_digest": stable_digest(environment),
        "normalization_task": normalization["task"],
        "normalization_path": str(normalization_path) if normalization_path is not None else None,
        "normalization_sha256": (
            hashlib.sha256(normalization_path.read_bytes()).hexdigest() if normalization_path is not None else None
        ),
        # Keep the existing shared contract for non-native-ObjectNav backends;
        # native retiming versions are selected only by their owning backend.
        "action_execution_version": (
            "ovon_habitat_discrete_v1"
            if backend == "ovon"
            else "551cd3fa"
        ),
        "scheduler_rng": "episode_sha256_v1",
    }
    if backend == "hm3d":
        # HM3D H8 near-origin turns now preserve and execute terminal yaw, so
        # ledgers produced by the older executor must not be resumed here.
        contract["action_execution_version"] = "hm3d_path_tracking_sliding_h8_v3"
    if collection or backend in {"hm3d", "ovon"}:
        contract["scheduler_rng"] = "episode_sha256_reset_v2"
    return contract


def make_tasks(catalog, episodes, backend, suite="", *, collection=False):
    tasks = []
    for episode in episodes:
        key = json.dumps(
            [
                backend,
                catalog["dataset_identity"],
                catalog["split"],
                suite,
                episode["dataset_index"]
                if backend == "evtbench"
                else (
                    [episode["dataset_index"], episode["scene_id"], episode["episode_id"]]
                    if backend == "ovon"
                    else [episode["scene_id"], episode["episode_id"]]
                ),
            ],
            separators=(",", ":"),
        )
        tasks.append(
            {
                "key": key,
                "payload": {**episode, "backend": backend, "suite": suite},
                "seed": episode_seed(catalog["benchmark_seed"], catalog["dataset_identity"], key),
            }
        )
        if collection:
            tasks[-1]["payload"]["collection"] = True
        if backend == "habitat" and "ndtw_contract" in catalog:
            tasks[-1]["payload"]["ndtw_contract"] = catalog["ndtw_contract"]
    return tasks


def _load_objectnav_subset_catalog(
    subset_root: Path, *, benchmark_seed: int, backend: str, schema: str
) -> dict:
    """Build native ObjectNav scheduler metadata without loading Habitat."""
    subset_root = Path(subset_root).resolve()
    manifest_path = subset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    label = backend.upper()
    if manifest.get("schema") != schema:
        raise ValueError(f"unsupported {label} train subset manifest")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != int(manifest.get("target", -1)):
        raise ValueError(f"{label} subset manifest episode count mismatch")
    selection_identity = str(manifest.get("selection_identity", ""))
    if not selection_identity:
        raise ValueError(f"{label} subset manifest lacks selection_identity")

    def verified_file(file_field: str, digest_field: str) -> tuple[str, str]:
        relative = str(manifest.get(file_field, ""))
        expected = str(manifest.get(digest_field, ""))
        path = (subset_root / relative).resolve()
        try:
            path.relative_to(subset_root)
        except ValueError as exc:
            raise ValueError(f"{label} subset {file_field} escapes its root") from exc
        if not relative or len(expected) != 64 or not path.is_file():
            raise ValueError(f"{label} subset manifest has invalid {file_field}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{label} subset {file_field} SHA256 mismatch")
        return relative, actual

    root_file, root_sha256 = verified_file("root_file", "root_sha256")
    scene_dataset_config, scene_dataset_config_sha256 = verified_file(
        "scene_dataset_config", "scene_dataset_config_sha256"
    )
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{label} subset manifest has no scene shards")
    shard_scenes = set()
    for shard in shards:
        scene = str(shard.get("scene", "")) if isinstance(shard, dict) else ""
        relative = str(shard.get("file", "")) if isinstance(shard, dict) else ""
        digest = str(shard.get("sha256", "")) if isinstance(shard, dict) else ""
        path = (subset_root / relative).resolve()
        try:
            path.relative_to(subset_root)
        except ValueError as exc:
            raise ValueError(f"{label} subset shard escapes its root") from exc
        if not scene or scene in shard_scenes or not relative or len(digest) != 64:
            raise ValueError(f"{label} subset manifest contains invalid shard metadata")
        shard_scenes.add(scene)
    normalized = []
    identities = set()
    for row in episodes:
        index = row.get("output_dataset_index")
        source_scene = str(row.get("source_scene", ""))
        episode_id = str(row.get("source_episode_id", ""))
        identity = (index, source_scene, episode_id)
        if type(index) is not int or index < 0 or not source_scene or not episode_id or identity in identities:
            raise ValueError(f"{label} subset manifest contains an invalid episode identity")
        if source_scene not in shard_scenes:
            raise ValueError(f"{label} subset episode references an unknown scene shard")
        identities.add(identity)
        normalized.append(
            {
                **row,
                "dataset_index": index,
                "episode_id": episode_id,
                "scene_path": source_scene,
                "scene_id": str(row["scene_id"]),
                "selection_identity": selection_identity,
            }
        )
    normalized.sort(key=lambda row: row["dataset_index"])
    if [row["dataset_index"] for row in normalized] != list(range(len(normalized))):
        raise ValueError(f"{label} subset dataset indices must be continuous")
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return {
        "backend": backend,
        "split": "train",
        "dataset_identity": stable_digest(manifest),
        "benchmark_seed": int(benchmark_seed),
        "native_config": {
            "schema": manifest["schema"],
            "selection_identity": selection_identity,
            "manifest_sha256": manifest_digest,
            "root_file": root_file,
            "root_sha256": root_sha256,
            "scene_dataset_config": scene_dataset_config,
            "scene_dataset_config_sha256": scene_dataset_config_sha256,
            "shards": shards,
        },
        "episodes": normalized,
        "subset_root": str(subset_root),
        "selection_identity": selection_identity,
        "manifest_sha256": manifest_digest,
    }


def load_hm3d_subset_catalog(subset_root: Path, *, benchmark_seed: int) -> dict:
    return _load_objectnav_subset_catalog(
        subset_root,
        benchmark_seed=benchmark_seed,
        backend="hm3d",
        schema="hm3d_v2_train_subset_v1",
    )


def load_ovon_subset_catalog(subset_root: Path, *, benchmark_seed: int) -> dict:
    catalog = _load_objectnav_subset_catalog(
        subset_root,
        benchmark_seed=benchmark_seed,
        backend="ovon",
        schema="ovon_train_subset_v1",
    )
    for row in catalog["episodes"]:
        expected = objectnav_instruction(row["object_category"], benchmark="ovon")
        if row.get("instruction") != expected:
            raise ValueError(
                f"OVON subset instruction must be {expected!r}; "
                "freeze a new subset manifest before collection"
            )
    return catalog






def process_specs(args, pool, *, backend, tasks, catalog_path, session_end_event_id=None):
    """Use existing replica/session topology, not its obsolete evaluation shards."""
    output = Path(args.output).resolve()
    servers, workers = build_process_specs(
        gpus=args.gpus,
        workers_per_gpu=args.workers_per_gpu,
        policy_servers_per_gpu=args.policy_servers_per_gpu,
        base_port=args.base_port,
        run_dir=output / "topology",
        episode_count=len(tasks),
    )
    specs = []
    # Interleave replicas across GPUs during startup.
    for server in sorted(servers, key=lambda spec: (spec.replica_index, spec.gpu)):
        specs.append(
            ProcessSpec(
                key=f"server:{server.rank}",
                kind="server",
                gpu=server.gpu,
                command=[sys.executable, "-m", "enactive.runtime.inference.server"],
                cwd=Path(args.repo),
                environment=pool.server_environment(args, server),
                port=server.port,
            )
        )
    for worker in sorted(workers, key=lambda spec: (spec.rank % args.workers_per_gpu, spec.gpu)):
        env = pool.worker_environment(args, worker)
        env.update(
            ENACTIVE_EVALUATION_CATALOG=str(catalog_path),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        specs.append(
            ProcessSpec(
                key=f"worker:{worker.rank}",
                kind="worker",
                gpu=worker.gpu,
                server_key=f"server:{worker.server_rank}",
                command=["bash", str(Path(args.repo) / "scripts/entrypoints/eval/clients" / f"{backend}.sh")],
                cwd=Path(args.repo),
                environment=env,
                session_end_event_id=(session_end_event_id or partial(
                    episode_end_event_id,
                    prefix="habitat-episode-end" if backend == "habitat" else "deploy-episode-end",
                )),
            )
        )
    return specs


def execute_evaluation(
    args,
    *,
    backend,
    catalog,
    episodes,
    pool,
    extra_contract,
    merge,
    validate_result=None,
    session_end_event_id=None,
    collection=False,
):
    output = Path(args.output).resolve()
    tasks = make_tasks(catalog, episodes, backend, getattr(args, "suite", ""), collection=collection)
    contract = {
        **inference_contract(args, collection=collection, backend=backend),
        **extra_contract,
        "native_config_digest": stable_digest(catalog["native_config"]),
        "backend": backend,
        "split": catalog["split"],
        "dataset_identity": catalog["dataset_identity"],
    }
    if collection:
        dagger_environment = {
            key: value
            for key, value in os.environ.items()
            if key.startswith("ENACTIVE_DAGGER_") and not key.endswith(("_DIR", "_PATH"))
        }
        replay_teacher_mode = getattr(args, "replay_teacher_mode", "habitat_replay")
        if (
            backend == "evtbench"
            and replay_teacher_mode == "evtbench_pose_replay"
            and not os.environ.get("ENACTIVE_DAGGER_CONFIG_PATH")
        ):
            from enactive.data.dagger.schema import (
                DAGGER_EVTBENCH_BACKWARD_RECOVERY_ENV,
                evtbench_backward_recovery_from_env,
            )

            if evtbench_backward_recovery_from_env(dagger_environment):
                dagger_environment[DAGGER_EVTBENCH_BACKWARD_RECOVERY_ENV] = "1"
            else:
                dagger_environment.pop(DAGGER_EVTBENCH_BACKWARD_RECOVERY_ENV, None)
        contract["dagger"] = {
            "environment": dagger_environment,
            "dataset_format": os.environ.get("ENACTIVE_DAGGER_DATASET_FORMAT", "jsonl"),
            "replay_teacher_mode": replay_teacher_mode,
            "replay_teacher_config_sha256": (
                hashlib.sha256(Path(args.replay_teacher_config).read_bytes()).hexdigest()
                if getattr(args, "replay_teacher_mode", "") and getattr(args, "replay_teacher_config", "")
                else None
            ),
        }
    path = output / "catalog_probes" / (uuid.uuid4().hex + "-selected.json")
    atomic_json(path, {**catalog, "episodes": episodes})
    specs = process_specs(
        args,
        pool,
        backend=backend,
        tasks=tasks,
        catalog_path=path,
        session_end_event_id=session_end_event_id,
    )
    if backend in {"hm3d", "ovon"} and not collection:
        indices_path = path.with_name(path.stem + "-indices.json")
        atomic_json(indices_path, [int(task["payload"]["dataset_index"]) for task in tasks])
        prefix = backend.upper()
        for spec in specs:
            if spec.kind == "worker":
                spec.environment[f"{prefix}_EPISODE_INDICES_FILE"] = str(indices_path)
                spec.environment[f"{prefix}_NUM_EPISODES"] = str(len(tasks))

    def finalize(state, paths):
        merge(paths, state)
        if collection:
            from enactive.data.dagger.replay import merge_scheduled_dagger_records
            replay_paths = paths
            if backend in {"hm3d", "ovon"}:
                replay_paths = [
                    path for path in paths
                    if json.loads(Path(path).read_text()).get("termination_kind")
                    not in {
                        "accepted_teacher_unavailable",
                        "accepted_teacher_precision_limited",
                    }
                ]
            state["dagger_merge"] = merge_scheduled_dagger_records(replay_paths, output)
        state["completed_total"] = len(paths)
        state["requested_episode_count"] = len(tasks)
        atomic_json(output / "run_manifest.json", state)

    validator = validate_result or {
        "evtbench": validate_evtbench,
        "habitat": validate_habitat,
        "hm3d": validate_hm3d_collection if collection else validate_hm3d,
        "ovon": validate_ovon_collection if collection else validate_ovon,
    }[backend]
    state, paths = run_dynamic_pool(
        output=output,
        tasks=tasks,
        contract=contract,
        validate_result=validator,
        specs=specs,
        finalize=finalize,
        persistence_mode="journal" if collection and backend in {"habitat", "hm3d", "ovon"} else "snapshot",
    )
    if state["status"] != "complete":
        raise RuntimeError(f"{backend} result set incomplete; see {output / 'scheduler_state.json'}")
    return state


def run_evtbench(args, pool):
    check_resume_paths(args.output, args.resume_from)
    from enactive.runtime.simulator.evtbench import _CONFIGS
    from enactive.runtime.simulator.evtbench_camera import load_evtbench_camera_profile

    args.evtbench_root = Path(args.evtbench_root).resolve()
    args.evtbench_python = Path(args.evtbench_python).absolute()
    config = args.evtbench_root / _CONFIGS[args.dataset_split][args.suite]
    catalog = load_catalog(
        args,
        backend="evtbench",
        root=args.evtbench_root,
        python=args.evtbench_python,
        config=config,
        split=args.dataset_split,
    )
    episodes = select_catalog(catalog["episodes"], backend="evtbench", indices=args.episode_indices, target=args.target)
    indices = [item["dataset_index"] for item in episodes]
    camera = load_evtbench_camera_profile(args.camera_profile).as_dict() if args.camera_profile else None

    def merge(paths, state):
        return merge_evtbench_results(
            paths, args.output, evtbench_root=args.evtbench_root, suite=args.suite, expected_indices=indices
        )

    return execute_evaluation(
        args,
        backend="evtbench",
        catalog=catalog,
        episodes=episodes,
        pool=pool,
        extra_contract={"camera_profile": camera, "action_execute_horizon": args.action_execute_horizon},
        merge=merge,
        collection=os.environ.get("ENACTIVE_DAGGER_COLLECT") == "1",
    )


def run_habitat(args, pool):
    check_resume_paths(args.output, args.resume_from)
    if os.environ.get("ENACTIVE_DAGGER_COLLECT") == "1":
        args.mode = "dagger"
    root = Path(os.environ.get("HABITAT_ROOT", Path(args.repo) / "benchmarks/Habitat-Navigation-Benchmark")).resolve()
    args.habitat_python = pool.resolve_habitat_python(args)
    config = Path(args.habitat_config)
    config = config if config.is_absolute() else root / config
    catalog = load_catalog(
        args, backend="habitat", root=root, python=args.habitat_python, config=config, split=args.eval_split,
        env_overrides=pool.scalevln_environment(args),
    )
    episodes = select_catalog(catalog["episodes"], backend="habitat", ids=args.episode_ids, target=args.target)

    def merge(paths, state):
        rows = merge_habitat_results(paths, args.output, native_success_distance_m=args.success_distance)
        keys = {(str(row["scene_id"]), str(row["episode_id"])) for row in rows}
        expected = {(row["scene_id"], row["episode_id"]) for row in episodes}
        atomic_json(
            Path(args.output) / "coverage.json",
            {
                "expected": len(expected),
                "completed": len(keys),
                "missing": sorted(expected - keys),
                "unexpected": sorted(keys - expected),
            },
        )
        return rows

    return execute_evaluation(
        args,
        backend="habitat",
        catalog=catalog,
        episodes=episodes,
        pool=pool,
        extra_contract={
            "success_distance": args.success_distance,
            **({"ndtw_contract": catalog["ndtw_contract"]} if "ndtw_contract" in catalog else {}),
        },
        merge=merge,
        collection=args.mode == "dagger",
    )


def run_hm3d(args, pool):
    check_resume_paths(args.output, args.resume_from)
    args.hm3d_root = Path(args.hm3d_root).resolve()
    args.hm3d_python = Path(args.hm3d_python).absolute()
    config = Path(args.hm3d_config)
    if not config.is_absolute():
        config = Path(args.repo) / config
    from enactive.runtime.simulator.hm3d import DEFAULT_PROFILE

    args.hm3d_config = config.resolve()
    profile = Path(args.hm3d_profile) if args.hm3d_profile else DEFAULT_PROFILE
    args.hm3d_profile = (profile if profile.is_absolute() else Path(args.repo) / profile).resolve()
    collection = args.mode == "dagger"
    if collection:
        catalog = load_hm3d_subset_catalog(args.hm3d_subset_root, benchmark_seed=args.env_seed)
        args.hm3d_selection_identity = catalog["selection_identity"]
    else:
        catalog = load_catalog(
            args,
            backend="hm3d",
            root=Path(args.repo),
            python=args.hm3d_python,
            config=config,
            split=args.eval_split,
            data_root=args.hm3d_root,
            benchmark_seed=args.env_seed,
        )
    episodes = select_catalog(catalog["episodes"], backend="hm3d", indices=args.episode_indices, target=args.target)

    def merge(paths, state):
        if collection:
            return merge_scheduled_hm3d_collection(paths, args.output, episodes, scheduler_state=state)
        return merge_scheduled_hm3d_results(paths, args.output, episodes, scheduler_state=state)

    return execute_evaluation(
        args,
        backend="hm3d",
        catalog=catalog,
        episodes=episodes,
        pool=pool,
        extra_contract={
            "env_seed": args.env_seed,
            "native_config_path": str(args.hm3d_config),
            "native_config_sha256": hashlib.sha256(args.hm3d_config.read_bytes()).hexdigest(),
            "camera_profile": str(args.hm3d_profile),
            "camera_profile_sha256": hashlib.sha256(args.hm3d_profile.read_bytes()).hexdigest(),
            "native_step_budget": (
                args.env_max_steps
                if args.env_max_steps is not None
                else 500
            ),
            "action_execute_horizon": args.action_execute_horizon,
            **({
                "subset_root": str(Path(args.hm3d_subset_root).resolve()),
                "dagger_action_contract": "student_h8+teacher_velocity_tick_h1+fixed_goal_shadow_h16_v1",
                "teacher_stop_distance_m": 0.1,
                "selection_identity": catalog["selection_identity"],
                "manifest_sha256": catalog["manifest_sha256"],
            } if collection else {}),
        },
        merge=merge,
        collection=collection,
    )


def run_ovon(args, pool):
    check_resume_paths(args.output, args.resume_from)
    from enactive.runtime.simulator.ovon import (
        DEFAULT_CONFIG,
        DEFAULT_OVON_ROOT,
        DEFAULT_PROFILE,
        OVON_COMMIT,
    )

    args.ovon_data_root = Path(args.ovon_data_root).resolve()
    args.ovon_python = Path(args.ovon_python).absolute()
    args.ovon_root = DEFAULT_OVON_ROOT.resolve()
    config = Path(args.ovon_config or DEFAULT_CONFIG)
    profile = Path(args.ovon_profile or DEFAULT_PROFILE)
    args.ovon_config = (
        config if config.is_absolute() else Path(args.repo) / config
    ).resolve()
    args.ovon_profile = (
        profile if profile.is_absolute() else Path(args.repo) / profile
    ).resolve()
    args.ovon_scenes_dir = Path(args.ovon_scenes_dir).resolve()
    collection = args.mode == "dagger"
    if collection and int(args.action_execute_horizon) != 8:
        raise ValueError("OVON collection requires student action_execute_horizon=8")
    native_runtime_identity = (
        python_package_identity(
            args.ovon_python, ("habitat-sim", "habitat-lab", "numpy")
        )
        if collection
        else None
    )
    if collection:
        catalog = load_ovon_subset_catalog(
            args.ovon_subset_root, benchmark_seed=args.env_seed
        )
        args.ovon_selection_identity = catalog["selection_identity"]
        args.eval_split = "train"
        scene_config = Path(args.ovon_subset_root) / catalog["native_config"][
            "scene_dataset_config"
        ]
        configured_scene_config = str(args.ovon_scene_dataset_config or "").strip()
        if configured_scene_config and Path(configured_scene_config).resolve() != scene_config.resolve():
            raise ValueError(
                "OVON collection scene dataset config must be the frozen subset config"
            )
    else:
        scene_config = (
            Path(args.ovon_scene_dataset_config)
            if args.ovon_scene_dataset_config
            else args.ovon_scenes_dir / "hm3d/hm3d_val_basis.scene_dataset_config.json"
        )
    args.ovon_scene_dataset_config = scene_config.resolve()
    if not collection:
        catalog = load_catalog(
            args,
            backend="ovon",
            root=Path(args.repo),
            python=args.ovon_python,
            config=args.ovon_config,
            split=args.eval_split,
            data_root=args.ovon_data_root,
            ovon_root=args.ovon_root,
            scenes_dir=args.ovon_scenes_dir,
            benchmark_seed=args.env_seed,
        )
    episodes = select_catalog(
        catalog["episodes"],
        backend="ovon",
        indices=args.episode_indices,
        target=args.target,
    )

    def merge(paths, state):
        if collection:
            return merge_scheduled_ovon_collection(
                paths, args.output, episodes, scheduler_state=state
            )
        return merge_scheduled_ovon_results(
            paths, args.output, episodes, scheduler_state=state
        )

    return execute_evaluation(
        args,
        backend="ovon",
        catalog=catalog,
        episodes=episodes,
        pool=pool,
        extra_contract={
            "ovon_commit": OVON_COMMIT,
            "ovon_source": str(args.ovon_root),
            "env_seed": args.env_seed,
            "camera_profile": str(args.ovon_profile),
            "camera_profile_sha256": hashlib.sha256(
                args.ovon_profile.read_bytes()
            ).hexdigest(),
            "task_config_sha256": hashlib.sha256(
                args.ovon_config.read_bytes()
            ).hexdigest(),
            "scene_dataset_config": str(args.ovon_scene_dataset_config),
            "scene_dataset_config_sha256": hashlib.sha256(
                args.ovon_scene_dataset_config.read_bytes()
            ).hexdigest(),
            "native_step_budget": 500,
            "native_actions": {
                "0": "stop",
                "1": "move_forward",
                "2": "turn_left",
                "3": "turn_right",
            },
            "action_execute_horizon": args.action_execute_horizon,
            **(
                {
                    "subset_root": str(Path(args.ovon_subset_root).resolve()),
                    "selection_identity": catalog["selection_identity"],
                    "manifest_sha256": catalog["manifest_sha256"],
                    "native_python": str(args.ovon_python),
                    "native_runtime": native_runtime_identity,
                    "scenes_dir": str(args.ovon_scenes_dir),
                    "official_success_distance_m": 0.25,
                    "teacher_stop_distance_m": 0.25,
                    "dagger_action_contract": "student_h8+teacher_native_h1+fixed_goal_shadow_h16_v1",
                }
                if collection
                else {}
            ),
            "topology": {
                "gpus": list(args.gpus),
                "workers_per_gpu": args.workers_per_gpu,
                "policy_servers_per_gpu": args.policy_servers_per_gpu,
            },
        },
        merge=merge,
        collection=collection,
    )


def run_scheduled_backend(backend, client, out_dir, scheduler, *, run_one_episode, dashboard=None, **options):
    """Reuse the one-episode action loop; scheduling never interprets model actions."""
    from enactive.runtime.simulator.base import EpisodeSpec

    if not backend.capabilities.scheduled_episode_evaluation or dashboard is not None:
        raise ValueError("scheduled deployment supports only non-interactive benchmark clients")
    from enactive.evaluation.online.scheduled_backend import backend_contract
    contract = backend_contract(backend.name)
    completed = 0
    specs = None
    current_scene = None
    collection = os.environ.get("ENACTIVE_DAGGER_COLLECT") == "1"
    try:
        while True:
            response = scheduler.claim(scene_path=current_scene) if collection else scheduler.claim()
            if response.get("stop"):
                return {"completed": completed, "scheduler_stop": response.get("reason")}
            task = response.get("task")
            if task is None:
                time.sleep(response["wait_seconds"])
                continue
            scheduler.start(task)
            try:
                payload = task["payload"]
                if collection and contract.collection_episode is not None:
                    original = contract.collection_episode(payload)
                else:
                    if specs is None:
                        specs = {int(spec.extra["dataset_index"]): spec for spec in backend.episodes()}
                    original = specs[payload["dataset_index"]]
                identity_mismatch = contract.episode_identity(original) != contract.task_identity(payload)
                if identity_mismatch:
                    scheduler.error(task, "native catalog identity mismatch", invalid=True)
                    raise ValueError("native catalog identity mismatch")
                spec = EpisodeSpec(
                    original.episode_id,
                    original.instruction,
                    original.scene_id,
                    {**original.extra, "scheduler_seed": task["seed"], "scheduler_lease_id": task["lease_id"]},
                )
                backend.reset(spec)
                if collection:
                    current_scene = str(payload["scene_path"])
                backend.reset_episode_history()
                observation = backend.get_observation()
                if not backend.is_done():
                    scheduler.session(
                        task, {key: str(observation[key]) for key in ("assignment_id", "env_id", "episode_id")}
                    )
                attempt_dir = Path(task["result_path"]).parent
                if collection:
                    client.debug_output_path = str(attempt_dir / "enactive_server_snapshots")
                row = run_one_episode(backend, client, attempt_dir, spec=spec, episode_index=0, **options)
                if row.get("end_reason") in {"server_error", "execution_error"}:
                    atomic_json(Path(task["result_path"]), row)
                    error = RuntimeError(
                        "native execution error: " + str(row.get("execution_error") or row["end_reason"])
                    )
                    error.error_kind = row.get("resource_error_kind", "execution_error")
                    raise error
                if row.get("server_episode_end_skipped") != "policy_not_started" and (
                    row.get("server_episode_end_error")
                    or not episode_end_acknowledged(row.get("server_episode_end"))
                ):
                    atomic_json(Path(task["result_path"]), row)
                    terminal = client.end_episode(termination_kind=row["termination_kind"])
                    if terminal is not None:
                        row["server_episode_end"] = terminal
                        row.pop("server_episode_end_error", None)
                validate_result = contract.validate_collection if collection else contract.validate_result
                scheduler.complete(task, row, validate_result=validate_result)
                completed += 1
            except Exception as exc:
                scheduler.error(task, exc)
                raise
    finally:
        try:
            client.end_episode(termination_kind="client_close")
        finally:
            backend.close()
