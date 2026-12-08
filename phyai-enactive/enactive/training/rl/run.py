"""Stable RL run orchestration used by CLI and wrappers."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.backends import RLEnvBackend, get_backend_from_config
from enactive.training.rl.common.ray_tmpdir import prepare_ray_tmpdir
from enactive.training.rl.launcher import build_launch_spec

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class RLRunPlan:
    repo_root: Path
    config_path: Path
    config: dict[str, Any]
    summary: dict[str, Any]
    backend: RLEnvBackend
    generated_config_path: Path
    command: list[str]
    environment: dict[str, str]
    run_stamp: str
    output_dir: Path
    run_output_dir: Path | None
    ray_tmpdir: Path
    experiment_name: str
    video_base_dir: str | None
    metrics_log_path: Path | None
    outcome_log_path: Path | None
    supervisor_url: str | None
    worker_urls: list[str]
    worker_payload: dict[str, Any]
    model_max_chunks: int


def repo_root() -> Path:
    return REPO_ROOT


def _prepend_pythonpath(existing: str | None, *paths: Path) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for raw in [*(str(path) for path in paths), *(existing or "").split(os.pathsep)]:
        part = raw.strip()
        if not part or part in seen:
            continue
        seen.add(part)
        parts.append(part)
    return os.pathsep.join(parts)


def resolve_config_path(config: str | Path, *, repo_root: Path = REPO_ROOT) -> Path:
    return (repo_root / Path(config).expanduser()).resolve()


def _configured_ray_tmpdir(
    env: Mapping[str, str],
    *,
    include_ray_tmpdir: bool = False,
) -> Path | None:
    keys = ("ENACTIVE_RAY_TMPDIR", "RAY_TMPDIR") if include_ray_tmpdir else ("ENACTIVE_RAY_TMPDIR",)
    for key in keys:
        value = str(env.get(key, "")).strip()
        if value:
            return Path(value).expanduser()
    return None


def default_ray_tmpdir(
    run_output_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    configured = _configured_ray_tmpdir(
        env or os.environ,
        include_ray_tmpdir=run_output_dir is None,
    )
    if configured is not None:
        return configured
    if run_output_dir is not None:
        return Path(run_output_dir).expanduser() / "ray_runtime"
    return Path("outputs/ray_tmp")


def _ray_process_tmpdir(ray_tmpdir: Path | str, env: Mapping[str, str]) -> Path:
    configured = str(env.get("ENACTIVE_RAY_PROCESS_TMPDIR", "")).strip()
    if configured:
        return Path(configured).expanduser()
    digest = hashlib.sha1(str(Path(ray_tmpdir)).encode("utf-8")).hexdigest()[:10]
    local_root = str(env.get("ENACTIVE_RAY_LOCAL_TMP_ROOT", "")).strip()
    if local_root:
        return Path(local_root).expanduser() / f"enactive-ray-{digest}"
    return Path(ray_tmpdir).expanduser() / "process_tmp"


def _prepared_ray_process_tmpdir(ray_tmpdir: Path | str, env: Mapping[str, str]):
    return prepare_ray_tmpdir(_ray_process_tmpdir(ray_tmpdir, env))


def _env_flag(env: Mapping[str, str], key: str, *, default: bool) -> bool:
    raw = str(env.get(key, "")).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def runtime_ray_tmpdir(path: str | Path, *, repo_root: Path = REPO_ROOT) -> Path:
    return prepare_ray_tmpdir(repo_root / Path(path).expanduser()).runtime


def standard_environment(
    extra: dict[str, str] | None = None,
    *,
    ray_tmpdir: str | Path | None = None,
    run_output_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, str]:
    env = dict(os.environ)
    if extra:
        env.update(extra)
    ray_tmp = ray_tmpdir if ray_tmpdir is not None else default_ray_tmpdir(run_output_dir, env=env)
    ray_tmp = repo_root / Path(ray_tmp).expanduser()
    prepared_ray_tmpdir = prepare_ray_tmpdir(ray_tmp)
    env["PYTHONPATH"] = _prepend_pythonpath(env.get("PYTHONPATH"), repo_root, repo_root / "third_party/RLinf")
    prestart_ray = _env_flag(env, "ENACTIVE_RL_PRESTART_RAY", default=False)
    env["ENACTIVE_RAY_TMPDIR"] = str(prepared_ray_tmpdir.runtime)
    env["RAY_TMPDIR"] = str(prepared_ray_tmpdir.runtime)
    env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    env.setdefault("RAY_raylet_start_wait_time_s", "180")
    env.setdefault("ENACTIVE_RAY_NUM_CPUS", "16")
    env.setdefault("ENACTIVE_RAY_INCLUDE_DASHBOARD", "1")
    for service in (
        "METRICS_EXPORT",
        "DASHBOARD_AGENT_GRPC",
        "DASHBOARD_AGENT_LISTEN",
        "RUNTIME_ENV_AGENT",
        "DASHBOARD",
    ):
        env.setdefault(f"ENACTIVE_RAY_{service}_PORT", "0")
    env.setdefault("ENACTIVE_RAY_PROCESS_TMPDIR", str(_ray_process_tmpdir(ray_tmp, env)))
    if prestart_ray:
        env["RAY_ADDRESS"] = "auto"
        env["ENACTIVE_RL_FORCE_LOCAL_RAY"] = "0"
    else:
        # Let enactive.training.rl.entrypoint start an isolated local Ray runtime with the
        # configured tmpdir. A leftover RAY_ADDRESS can make Ray attach to, or
        # wait on, a stale cluster before our isolation wrapper gets control.
        env.pop("RAY_ADDRESS", None)
        env["ENACTIVE_RL_FORCE_LOCAL_RAY"] = "1"
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(key, None)
    return env


def load_plan(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    evaluate: bool = False,
    generated_dir: str | Path | None = None,
    python_executable: str | None = None,
) -> RLRunPlan:
    repo_root = repo_root.expanduser().resolve()
    path = resolve_config_path(config_path, repo_root=repo_root)
    config = load_rl_config(path, repo=repo_root)
    summary = validate_rl_config(config)
    backend = get_backend_from_config(config)
    default_stamp = _timestamp()
    mode = "evaluate" if evaluate else "train"
    training = config.get("training") or {}
    output_dir = Path(str(training.get("output_dir", f"outputs/rl/{backend.name}"))).expanduser()
    output_root = repo_root / output_dir
    if "output_dir" in training:
        training["output_dir"] = str(output_root)
    generated_root = (
        Path(generated_dir).expanduser()
        if generated_dir
        else output_root / "generated" / mode / f"{path.stem}_{default_stamp}"
    )
    if not generated_root.is_absolute():
        generated_root = repo_root / generated_root
    spec = build_launch_spec(
        config,
        config_path=path,
        repo_root=repo_root,
        evaluate=evaluate,
        generated_dir=generated_root,
        python_executable=python_executable,
    )
    run_metadata = ((spec.config.get("env") or {}).get("train") or {}).get("run_metadata") or {}
    run_stamp = str(run_metadata.get("run_stamp") or _timestamp())
    experiment_name = str(training.get("experiment_name", f"enactive_{backend.name}"))
    generated_logger = (spec.config.get("runner") or {}).get("logger") or {}
    logger_root = str(generated_logger.get("log_path", "")).strip()
    run_output_dir = repo_root / logger_root if logger_root else None
    metrics_log_path = run_output_dir / "metrics.log" if run_output_dir else None
    ray_tmpdir = default_ray_tmpdir(run_output_dir, env=spec.environment)
    ray_tmpdir = repo_root / ray_tmpdir
    env = standard_environment(spec.environment, ray_tmpdir=ray_tmpdir, repo_root=repo_root)
    backend_metadata = backend.plan_metadata(
        config=config,
        summary=summary,
        generated_config=spec.config,
    )
    return RLRunPlan(
        repo_root=repo_root,
        config_path=path,
        config=config,
        summary=summary,
        backend=backend,
        generated_config_path=spec.config_path,
        command=spec.command,
        environment=env,
        run_stamp=run_stamp,
        output_dir=output_root,
        run_output_dir=run_output_dir,
        ray_tmpdir=ray_tmpdir,
        experiment_name=experiment_name,
        video_base_dir=backend_metadata.get("video_base_dir"),
        metrics_log_path=metrics_log_path,
        outcome_log_path=backend_metadata.get("outcome_log_path"),
        supervisor_url=backend_metadata.get("supervisor_url"),
        worker_urls=list(backend_metadata.get("worker_urls") or []),
        worker_payload=dict(backend_metadata.get("worker_payload") or {}),
        model_max_chunks=int(backend_metadata.get("model_max_chunks", 0)),
    )


def worker_supervisor_payload(config: dict[str, Any]) -> dict[str, Any]:
    backend = get_backend_from_config(config)
    builder = getattr(backend, "worker_supervisor_payload", None)
    if builder is None:
        return {}
    return dict(builder(config))


def worker_start_payload(plan: RLRunPlan, worker: dict[str, Any]) -> dict[str, Any]:
    builder = getattr(plan.backend, "worker_start_payload", None)
    if builder is None:
        return {}
    return dict(builder(plan, worker))


def print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def run_command(command: list[str], *, env: dict[str, str], repo_root: Path = REPO_ROOT) -> int:
    print(f"[enactive-rl] command: {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=repo_root, env=env, check=False)
    return int(completed.returncode)


def _python_module_command_prefix_for_plan(plan: RLRunPlan) -> list[str]:
    command = list(plan.command)
    for index, part in enumerate(command):
        name = Path(str(part)).name
        if name in {"python", "python3"} or name.startswith("python3."):
            return command[: index + 1]
    return [sys.executable]


def _prestart_ray_cluster(plan: RLRunPlan, env: dict[str, str]) -> bool:
    if not _env_flag(env, "ENACTIVE_RL_PRESTART_RAY", default=False):
        return False
    prepared_ray_process_tmpdir = _prepared_ray_process_tmpdir(plan.ray_tmpdir, env)
    ray_tmpdir = prepared_ray_process_tmpdir.runtime
    env["RAY_TMPDIR"] = str(ray_tmpdir)
    command = [
        *_python_module_command_prefix_for_plan(plan),
        "-m",
        "ray.scripts.scripts",
        "start",
        "--head",
        "--port=0",
        f"--temp-dir={ray_tmpdir}",
        f"--num-cpus={env.get('ENACTIVE_RAY_NUM_CPUS', '32')}",
        f"--include-dashboard={env.get('ENACTIVE_RAY_INCLUDE_DASHBOARD', '0')}",
        f"--metrics-export-port={env['ENACTIVE_RAY_METRICS_EXPORT_PORT']}",
        f"--dashboard-agent-grpc-port={env['ENACTIVE_RAY_DASHBOARD_AGENT_GRPC_PORT']}",
        f"--dashboard-agent-listen-port={env['ENACTIVE_RAY_DASHBOARD_AGENT_LISTEN_PORT']}",
        f"--runtime-env-agent-port={env['ENACTIVE_RAY_RUNTIME_ENV_AGENT_PORT']}",
        "--disable-usage-stats",
    ]
    if _env_flag(env, "ENACTIVE_RAY_INCLUDE_DASHBOARD", default=True):
        command.append(f"--dashboard-port={env['ENACTIVE_RAY_DASHBOARD_PORT']}")
    print(f"[enactive-rl] prestarting Ray: {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=plan.repo_root, env=env, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            "failed to prestart Ray for Enactive RL; run "
            "`uv run python -m cli train ray --stop` if a stale Ray runtime exists"
        )
    env["RAY_ADDRESS"] = "auto"
    env["ENACTIVE_RL_FORCE_LOCAL_RAY"] = "0"
    return True


def _stop_prestarted_ray(plan: RLRunPlan, env: dict[str, str]) -> dict[str, Any]:
    command = [
        *_python_module_command_prefix_for_plan(plan),
        "-m",
        "ray.scripts.scripts",
        "stop",
        "--force",
    ]
    completed = subprocess.run(command, cwd=plan.repo_root, env=env, check=False)
    return {"command": shlex.join(command), "returncode": int(completed.returncode)}


def plan_payload(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    evaluate: bool = False,
    generated_dir: str | Path | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    plan = load_plan(
        config_path,
        repo_root=repo_root,
        evaluate=evaluate,
        generated_dir=generated_dir,
        python_executable=python_executable,
    )
    cfg = plan.config
    training = cfg.get("training") or {}
    cluster = cfg.get("cluster") or {}
    payload = {
        "ok": True,
        "backend": plan.backend.name,
        "config": str(plan.config_path),
        "generated_config": str(plan.generated_config_path),
        "command": shlex.join(plan.command),
        "run_stamp": plan.run_stamp,
        "algorithm": plan.summary["algorithm"],
        "summary": plan.summary,
        "ray_tmpdir": str(plan.ray_tmpdir),
        "component_placement": cluster.get("component_placement", "0-0"),
        "training": {
            "max_epochs": training.get("max_epochs"),
            "max_steps": training.get("max_steps"),
            "micro_batch_size": training.get("micro_batch_size"),
            "global_batch_size": training.get("global_batch_size"),
            "output_dir": str(plan.output_dir),
            "experiment_name": plan.experiment_name,
            "metrics_log_path": str(plan.metrics_log_path) if plan.metrics_log_path else None,
        },
    }
    payload.update(plan.backend.describe_plan(plan))
    return payload


def check_backend_workers(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    timeout: float = 5.0,
) -> dict[str, Any]:
    path = resolve_config_path(config_path, repo_root=repo_root)
    config = load_rl_config(path, repo=repo_root)
    validate_rl_config(config)
    backend = get_backend_from_config(config)
    payload = backend.check_workers(config, timeout=timeout)
    payload.setdefault("backend", backend.name)
    return payload


def ensure_backend_ready(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    service_only: bool = False,
    shutdown_after_check: bool = False,
    timeout: float | None = None,
    service_timeout: float | None = None,
    request_timeout: float = 5.0,
) -> dict[str, Any]:
    plan = load_plan(config_path, repo_root=repo_root)
    return plan.backend.ensure_ready(
        plan,
        service_only=service_only,
        shutdown_after_check=shutdown_after_check,
        timeout=timeout,
        service_timeout=service_timeout,
        request_timeout=request_timeout,
    )


def stop_backend_workers(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    services: bool = False,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    plan = load_plan(config_path, repo_root=repo_root)
    return plan.backend.stop_workers(
        plan,
        services=services,
        raise_on_error=raise_on_error,
    )


def launch_rl_run(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    evaluate: bool = False,
    generated_dir: str | Path | None = None,
    python_executable: str | None = None,
    skip_readiness: bool = False,
    stop_services: bool = True,
) -> int:
    plan = load_plan(
        config_path,
        repo_root=repo_root,
        evaluate=evaluate,
        generated_dir=generated_dir,
        python_executable=python_executable,
    )
    runtime_ray_tmpdir(plan.ray_tmpdir, repo_root=plan.repo_root)
    env = dict(plan.environment)
    manifest_path = write_manifest(plan)
    print_json(
        {
            "ok": True,
            "event": "launch_plan",
            "config": str(plan.config_path),
            "generated_config": str(plan.generated_config_path),
            "run_manifest": str(manifest_path),
            "run_stamp": plan.run_stamp,
            "ray_tmpdir": str(plan.ray_tmpdir),
            "backend": plan.backend.name,
            "workers": plan.worker_urls,
            "supervisor_url": plan.supervisor_url,
            "command": plan.command,
        }
    )
    should_check = plan.backend.should_check_readiness(plan)
    if not skip_readiness and should_check:
        print(
            f"[enactive-rl] checking {plan.backend.name} worker services before training",
            flush=True,
        )
        try:
            ensure_backend_ready(plan.config_path, repo_root=plan.repo_root, service_only=True)
        except Exception:
            stop_backend_workers(
                plan.config_path,
                repo_root=plan.repo_root,
                services=stop_services,
                raise_on_error=False,
            )
            raise

    prestarted_ray = _prestart_ray_cluster(plan, env)
    try:
        process = subprocess.Popen(plan.command, cwd=plan.repo_root, env=env)
    except Exception:
        if prestarted_ray:
            _stop_prestarted_ray(plan, env)
        raise
    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[enactive-rl] received signal {signum}; terminating training", flush=True)
        process.terminate()

    previous_int = signal.signal(signal.SIGINT, _handle_signal)
    previous_term = signal.signal(signal.SIGTERM, _handle_signal)
    return_code = 1
    try:
        return_code = int(process.wait())
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)
        cleanup = stop_backend_workers(
            plan.config_path,
            repo_root=plan.repo_root,
            services=stop_services,
            raise_on_error=False,
        )
        ray_cleanup: dict[str, Any] | None = None
        if prestarted_ray:
            ray_cleanup = _stop_prestarted_ray(plan, env)
        manifest_path = write_manifest(
            plan,
            returncode=return_code,
            cleanup_errors=cleanup["errors"],
        )
        print_json(
            {
                "ok": return_code == 0 and not cleanup["errors"] and not stop_requested,
                "event": "cleanup",
                "training_returncode": return_code,
                "stop_requested": stop_requested,
                "cleanup_errors": cleanup["errors"],
                "ray_cleanup": ray_cleanup,
                "run_manifest": str(manifest_path),
            }
        )
    return return_code


def write_manifest(
    plan: RLRunPlan,
    *,
    returncode: int | None = None,
    cleanup_errors: list[dict[str, Any]] | None = None,
) -> Path:
    cst = timezone(timedelta(hours=8))
    now = datetime.now(timezone.utc).astimezone(cst).isoformat(timespec="seconds")
    manifest_dir = (plan.run_output_dir or plan.output_dir / plan.experiment_name) / "run_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{plan.run_stamp}.json"
    payload = {
        "config": str(plan.config_path),
        "generated_config": str(plan.generated_config_path),
        "run_stamp": plan.run_stamp,
        "updated_at": now,
        "command": plan.command,
        "ray_tmpdir": str(plan.ray_tmpdir),
        "backend": plan.backend.name,
        "output_dir": str(plan.output_dir),
        "experiment_name": plan.experiment_name,
        "video_base_dir": plan.video_base_dir,
        "metrics_log_path": str(plan.metrics_log_path) if plan.metrics_log_path else None,
        "outcome_log_path": str(plan.outcome_log_path) if plan.outcome_log_path else None,
        "supervisor_url": plan.supervisor_url,
        "workers": plan.worker_urls,
        "summary": plan.summary,
        "returncode": returncode,
        "cleanup_errors": cleanup_errors or [],
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return manifest_path


def cleanup_ray_run(*, repo_root: Path = REPO_ROOT, stop: bool = False, dry_run: bool = False) -> dict[str, Any]:
    ray_tmpdir = default_ray_tmpdir()
    runtime_tmpdir = runtime_ray_tmpdir(ray_tmpdir, repo_root=repo_root)
    payload: dict[str, Any] = {
        "ray_tmpdir": str(ray_tmpdir),
        "runtime_ray_tmpdir": str(runtime_tmpdir),
        "exists": runtime_tmpdir.exists(),
        "action": "none",
    }
    if stop:
        payload["action"] = "ray stop"
        if not dry_run:
            env = standard_environment(ray_tmpdir=ray_tmpdir, repo_root=repo_root)
            ray_cli = [sys.executable, "-m", "ray.scripts.scripts", "stop"]
            completed = subprocess.run(ray_cli, cwd=repo_root, env=env, check=False)
            payload["returncode"] = int(completed.returncode)
            payload["python"] = sys.executable
            payload["effective_env"] = {
                key: env.get(key)
                for key in (
                    "RAY_ADDRESS",
                    "ENACTIVE_RAY_TMPDIR",
                    "ENACTIVE_RL_FORCE_LOCAL_RAY",
                    "RAY_TMPDIR",
                )
            }
    return payload


def _timestamp() -> str:
    cst = timezone(timedelta(hours=8))
    return datetime.now(timezone.utc).astimezone(cst).strftime("%Y%m%d_%H%M%S")
