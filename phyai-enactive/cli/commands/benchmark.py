"""Client-side benchmark orchestration across simulator backends."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

from ..core.errors import CliError
from ..core.env import child_env
from ..core.paths import python_executable
from ..core.process import run_process


NAVBENCH_RELATIVE_ROOT = Path("benchmarks/UE-Navigation-Benchmark")


def resolve_navbench(args) -> tuple[Path, Path]:
    repo = Path(args.repo).resolve()
    root = repo / NAVBENCH_RELATIVE_ROOT
    if not root.is_dir() or not (root / "pyproject.toml").is_file():
        raise CliError(
            f"NavBench submodule is missing or uninitialized at {NAVBENCH_RELATIVE_ROOT}; initialize it before launch"
        )
    if (repo / ".git").exists():
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "ls-files",
                "--stage",
                "--",
                NAVBENCH_RELATIVE_ROOT.as_posix(),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        if result.returncode or not result.stdout.startswith("160000 "):
            raise CliError(f"{NAVBENCH_RELATIVE_ROOT} is not an Enactive gitlink")
    requested = getattr(args, "navbench_python", None)
    if requested:
        interpreter = Path(requested).expanduser()
        if not interpreter.is_absolute():
            interpreter = repo / interpreter
    else:
        platform_candidates = (
            root / ".venv" / "Scripts" / "python.exe",
            root / ".venv" / "bin" / "python",
        )
        interpreter = next(
            (candidate for candidate in platform_candidates if candidate.is_file()),
            platform_candidates[0] if os.name == "nt" else platform_candidates[1],
        )
    # Keep a venv entry path intact. Resolving a Python symlink may bypass
    # pyvenv.cfg and launch the base interpreter instead of the NavBench env.
    interpreter = Path(os.path.abspath(interpreter))
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise CliError(
            f"NavBench interpreter is missing or not executable: {interpreter}; "
            "install the submodule environment explicitly"
        )
    return root.resolve(), interpreter


def resolve_navbench_config(root: Path, value: str | Path) -> Path:
    config = Path(value).expanduser()
    if not config.is_absolute():
        config = root / config
    config = config.resolve()
    try:
        config.relative_to(root)
    except ValueError as exc:
        raise CliError("NavBench config must be inside the initialized submodule") from exc
    if not config.is_file():
        raise CliError(f"NavBench config does not exist: {config}")
    return config


def resolve_navbench_cluster(args) -> Path | None:
    """Select CLI > effective environment, with paths relative to Enactive."""
    value = getattr(args, "navbench_cluster", None)
    if value is None:
        value = child_env(args).get("NAVBENCH_CLUSTER_CONFIG")
        if not value:
            return None
    config = Path(value).expanduser()
    if not config.is_absolute():
        config = Path(args.repo).resolve() / config
    config = config.resolve()
    if not config.is_file():
        raise CliError(f"NavBench cluster config does not exist: {config}")
    return config


def load_navbench_run_metadata(config: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise CliError("PyYAML is required to inspect a NavBench run config") from exc
    try:
        payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CliError(f"Cannot read NavBench run config: {config}") from exc
    if not isinstance(payload, dict):
        raise CliError(f"NavBench run config must be a YAML object: {config}")
    return payload


def validate_external_dagger_template(config: Path) -> None:
    """Require the UE DAgger template shape owned by the Enactive CLI."""

    payload = load_navbench_run_metadata(config)
    agent = payload.get("agent")
    dagger = payload.get("dagger")
    evaluation = payload.get("evaluation")
    output = payload.get("output")
    if not isinstance(agent, dict) or str(agent.get("mode", "run")).strip().lower() != "dagger":
        raise CliError("UE DAgger collection requires a NavBench config with agent.mode=dagger")
    if not isinstance(dagger, dict) or str(dagger.get("owner", "")).strip().lower() != "external":
        raise CliError("UE DAgger collection requires dagger.owner=external")
    jobs = evaluation.get("jobs") if isinstance(evaluation, dict) else None
    if (
        not isinstance(jobs, list)
        or len(jobs) != 1
        or not isinstance(jobs[0], dict)
        or str(jobs[0].get("split", "")).strip().lower() != "train"
    ):
        raise CliError("UE DAgger collection requires exactly one train job in the NavBench config")
    bindings = {
        "cluster": (payload.get("cluster"), "${NAVBENCH_CLUSTER_CONFIG}"),
        "agent.checkpoint": (agent.get("checkpoint"), "${ENACTIVE_CHECKPOINT_PATH}"),
        "dagger.payload": (dagger.get("payload"), "${ENACTIVE_DAGGER_PAYLOAD_PATH}"),
        "dagger.payload_sha256": (
            dagger.get("payload_sha256"),
            "${ENACTIVE_DAGGER_PAYLOAD_SHA256}",
        ),
        "output.root": (
            output.get("root") if isinstance(output, dict) else None,
            "${NAVBENCH_OUTPUT_ROOT}",
        ),
    }
    mismatches = [name for name, (actual, expected) in bindings.items() if actual != expected]
    if mismatches:
        raise CliError("UE DAgger config must leave CLI-owned values as placeholders: " + ", ".join(mismatches))


def navbench_command(
    args,
    *,
    config: Path,
    episode_ids: tuple[str, ...] | None = None,
) -> tuple[list[str | Path], Path, dict[str, str]]:
    root, interpreter = resolve_navbench(args)
    dataset_root = Path(getattr(args, "dataset_root", None) or "data/datasets/eval/navbench").expanduser()
    if not dataset_root.is_absolute():
        dataset_root = Path(args.repo).resolve() / dataset_root
    selected_ids = tuple(getattr(args, "episode_id", ()) or ()) if episode_ids is None else episode_ids
    if selected_ids and getattr(args, "limit", None) is not None:
        raise CliError("--episode-id cannot be combined with --limit")
    retry_reasons = getattr(args, "retry_termination_reason", ()) or ()
    retry_scenes = getattr(args, "retry_scene_ref", ()) or ()
    if (retry_reasons or retry_scenes) and getattr(args, "resume_from", None) is None:
        raise CliError("retry selectors require --resume-from")
    command: list[str | Path] = [
        interpreter,
        "-m",
        "navbench.cli",
        "benchmark",
        "run",
        "--config",
        config,
        "--project-root",
        root,
        "--dataset-root",
        dataset_root.resolve(),
    ]
    cluster = resolve_navbench_cluster(args)
    if cluster is not None:
        command.extend(["--cluster", cluster])
    if getattr(args, "preflight", False):
        command.append("--preflight")
    for option, value in (
        ("--task", getattr(args, "task", None)),
        ("--split", getattr(args, "split", None)),
        ("--scene-category", getattr(args, "scene_category", None)),
        ("--limit", getattr(args, "limit", None)),
        ("--benchmark-profile", getattr(args, "benchmark_profile", None)),
        ("--startup-timeout-sec", getattr(args, "startup_timeout_sec", None)),
        ("--run-timeout-sec", getattr(args, "run_timeout_sec", None)),
    ):
        if value is not None:
            command.extend([option, str(value)])
    for episode_id in selected_ids:
        command.extend(["--episode-id", episode_id])
    resume_from = getattr(args, "resume_from", None)
    if resume_from is not None:
        command.extend(["--resume-from", str(resume_from.expanduser().resolve())])
    for flag, values in (("--retry-termination-reason", retry_reasons), ("--retry-scene-ref", retry_scenes)):
        for value in values:
            command.extend([flag, value])
    if getattr(args, "no_visualize", False):
        command.append("--no-visualize")
    if getattr(args, "query_server_during_oracle", False):
        command.append("--query-server-during-oracle")
    if getattr(args, "dashboard", False):
        command.extend(["--live-view-slot", str(int(getattr(args, "dashboard_slot", 0)))])
    # These locate the simulator-neutral Enactive policy executable. They are
    # consumed by NavBench's client-side deployment adapter, not by /act.
    env = {
        "ENACTIVE_ROOT": str(Path(args.repo).resolve()),
        "ENACTIVE_PYTHON": python_executable(args.repo),
    }
    if cluster is not None:
        env["NAVBENCH_CLUSTER_CONFIG"] = str(cluster)
    source_root = str((root / "src").resolve())
    existing_pythonpath = child_env(args).get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(item for item in (source_root, existing_pythonpath) if item)
    return command, root, env


def navbench_adapter_url(args, config: Path) -> str:
    """Ask the configuration owner for the resolved endpoint, including env."""
    import json

    command, cwd, env = navbench_command(args, config=config)
    result = subprocess.run(
        [str(item) for item in command] + ["--dry-run"],
        cwd=cwd, env=child_env(args, env), capture_output=True, text=True,
        timeout=30, check=False,
    )
    if result.returncode:
        raise CliError(f"Cannot resolve NavBench dashboard endpoint: {result.stderr.strip()}")
    try:
        value = json.loads(result.stdout)["endpoints"]["adapter_local_url"]
        if not isinstance(value, str) or not value:
            raise ValueError("invalid adapter URL")
        return value
    except (ValueError, KeyError, TypeError) as exc:
        raise CliError("NavBench summary is missing the resolved adapter URL") from exc


def run_benchmark(args) -> int:
    simulator = str(args.simulator).strip().lower()
    try:
        runner = BENCHMARK_CLIENTS[simulator]
    except KeyError as exc:
        available = ", ".join(BENCHMARK_CLIENTS)
        raise CliError(f"unsupported benchmark simulator: {simulator}; available: {available}") from exc
    return runner(args)


def _run_navbench_ue(args) -> int:
    root, _ = resolve_navbench(args)
    config = resolve_navbench_config(root, args.config)
    metadata = load_navbench_run_metadata(config)
    agent = metadata.get("agent")
    if isinstance(agent, dict) and str(agent.get("mode", "run")).strip().lower() == "dagger":
        raise CliError(
            "enactive benchmark run only runs evaluation; start UE DAgger with `enactive dagger collect --simulator ue`"
        )
    dashboard_enabled = bool(getattr(args, "dashboard", False))
    try:
        dashboard_port = int(getattr(args, "dashboard_port", 18080))
        dashboard_slot = int(getattr(args, "dashboard_slot", 0))
    except (TypeError, ValueError) as exc:
        raise CliError("--dashboard-port and --dashboard-slot must be integers") from exc
    if dashboard_enabled and not 1 <= dashboard_port <= 65535:
        raise CliError("--dashboard-port must be in range 1..65535")
    if dashboard_enabled and dashboard_slot < 0:
        raise CliError("--dashboard-slot must be non-negative")
    command, root, env = navbench_command(args, config=config)
    if not dashboard_enabled or getattr(args, "dry_run", False) or getattr(args, "preflight", False):
        return run_process(args, command, env=env, cwd=root)

    adapter_url = navbench_adapter_url(args, config)
    source_url = f"{adapter_url}/v1/live-view/snapshot"
    Dashboard, NavBenchLiveViewSource = _observer_components()
    dashboard = Dashboard(
        port=dashboard_port,
        observer_mode=True,
        server_url=source_url,
    ).start()
    source = None
    try:
        source = NavBenchLiveViewSource(source_url, dashboard).start()
        return run_process(args, command, env=env, cwd=root)
    finally:
        if source is not None:
            try:
                source.stop()
            except Exception:
                pass
        try:
            dashboard.stop()
        except Exception:
            pass


def _observer_components():
    """Import the visual observer only for an actual dashboard run."""

    from enactive.runtime.client.dashboard import Dashboard
    from enactive.runtime.client.navbench_live_view import NavBenchLiveViewSource

    return Dashboard, NavBenchLiveViewSource


# Benchmark mode and simulator are independent CLI axes. Simulator-specific
# orchestration is registered here and remains entirely on the client side.
BENCHMARK_CLIENTS = {"ue": _run_navbench_ue}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("must be positive")
    return parsed


def register(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_subparsers(dest="benchmark_mode", required=True)
    run = modes.add_parser("run", help="Run a benchmark workload.")
    run.add_argument(
        "--simulator",
        required=True,
        choices=tuple(sorted(BENCHMARK_CLIENTS)),
        help="Simulator client used for the benchmark.",
    )
    run.add_argument(
        "--config",
        required=True,
        help="Run config relative to the selected benchmark submodule.",
    )
    run.add_argument(
        "--navbench-python",
        help="Explicit NavBench Python; defaults to its platform venv entry.",
    )
    run.add_argument("--navbench-cluster", type=Path, help="UE machine-cluster YAML; overrides NAVBENCH_CLUSTER_CONFIG")
    run.add_argument("--dataset-root", type=Path, help="UE dataset directory containing dataset.json; relative to Enactive or absolute")
    run.add_argument("--preflight", action="store_true", help="validate UE resources without starting a workload")
    run.add_argument("--task", choices=["pointnav", "vln", "objectnav"])
    run.add_argument("--split")
    run.add_argument("--scene-category")
    run.add_argument("--limit", type=_positive_int)
    run.add_argument("--episode-id", action="append", default=[], help="select an episode; repeatable, cannot combine with --limit")
    run.add_argument("--retry-termination-reason", action="append", default=[], help="retry this termination reason from --resume-from; repeatable")
    run.add_argument("--retry-scene-ref", action="append", default=[], help="retry this scene from --resume-from; repeatable")
    run.add_argument(
        "--benchmark-profile",
        choices=[
            "navbench-standard",
            "official-interface-parity",
            "objectnav-instruction-transfer",
        ],
    )
    run.add_argument("--startup-timeout-sec", type=float)
    run.add_argument("--run-timeout-sec", type=float)
    run.add_argument(
        "--resume-from",
        type=Path,
        help="Resume from a previous NavBench run directory.",
    )
    run.add_argument("--no-visualize", action="store_true")
    run.add_argument(
        "--dashboard",
        action="store_true",
        help="Start a read-only dashboard for one selected benchmark slot.",
    )
    run.add_argument("--dashboard-port", type=int, default=18080)
    run.add_argument("--dashboard-slot", type=int, default=0)
    run.set_defaults(func=run_benchmark)


__all__ = [
    "BENCHMARK_CLIENTS",
    "navbench_adapter_url",
    "navbench_command",
    "register",
    "resolve_navbench",
    "resolve_navbench_cluster",
    "resolve_navbench_config",
    "run_benchmark",
    "validate_external_dagger_template",
]
