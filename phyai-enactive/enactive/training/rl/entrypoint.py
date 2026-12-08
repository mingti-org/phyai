"""Enactive-owned RLinf entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from omegaconf import OmegaConf, open_dict
from enactive.training.rl.backends import get_rl_env_backend
from enactive.training.rl.common.ray_tmpdir import prepare_ray_tmpdir


def validate_rlinf_config(cfg):
    from enactive.training.rl.algorithms.registry import get_rl_algorithm

    if cfg.actor.model.model_type != "policy_model":
        raise ValueError("actor.model.model_type must be policy_model")
    env_backend = get_rl_env_backend(str(cfg.env.backend))
    env_backend.validate_rlinf_config(cfg)
    algorithm = get_rl_algorithm(str(cfg.algorithm.name))
    pair = (str(cfg.algorithm.adv_type), str(cfg.algorithm.loss_type))
    if pair != (algorithm.adv_type, algorithm.loss_type):
        raise ValueError(f"Generated RLinf objective does not match algorithm.name={algorithm.name}")
    actor_rollout = cfg.actor.model.get("rollout")
    if not actor_rollout or cfg.rollout.model.get("rollout") != actor_rollout:
        raise ValueError("Actor and eval-only model rollout contracts must match. Regenerate the RLinf config from source.")
    with open_dict(cfg):
        cfg.runner.per_worker_log_path = (
            os.path.join(cfg.runner.logger.log_path, "worker_logs")
            if cfg.runner.get("per_worker_log", False)
            else None
        )
    return cfg


def run(cfg) -> None:
    from enactive.training.rl.algorithms.registry import get_rl_algorithm

    previous_address = os.environ.get("RAY_ADDRESS")
    _prepare_local_ray_isolation(cfg)
    try:
        return get_rl_algorithm(cfg.algorithm.name).run(cfg)
    finally:
        if previous_address is None:
            os.environ.pop("RAY_ADDRESS", None)
        else:
            os.environ["RAY_ADDRESS"] = previous_address


def _run_on_policy(cfg) -> None:

    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from enactive.training.rl.registration import register_rlinf_components
    from enactive.training.rl.rlinf.runtime import (
        EnactiveEmbodiedEvalRunner,
        EnactiveEmbodiedRunner,
        EnactiveOnPolicyActor,
        EnactiveRolloutWorker,
    )

    register_rlinf_components(force=True)
    cfg = validate_rlinf_config(cfg)
    env_backend = get_rl_env_backend(str(cfg.env.backend))
    env_worker_class = env_backend.env_worker_class()
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    cluster = Cluster(
        cluster_cfg=cfg.cluster,
        distributed_log_dir=cfg.runner.per_worker_log_path,
    )
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = EnactiveRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )
    env = env_worker_class.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    if bool(cfg.runner.get("only_eval", False)):
        runner = EnactiveEmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
        runner.init_workers()
        runner.run()
        return
    actor = EnactiveOnPolicyActor.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    runner = EnactiveEmbodiedRunner(cfg=cfg, actor=actor, rollout=rollout, env=env)
    runner.init_workers()
    runner.run()


def _default_ray_tmpdir_from_cfg(cfg) -> str:
    try:
        log_path = str(cfg.runner.logger.log_path or "").strip()
    except (AttributeError, KeyError, TypeError):
        log_path = ""
    if log_path:
        run_id = hashlib.sha1(log_path.encode("utf-8")).hexdigest()[:8]
        base = os.path.join("outputs", "r", run_id)
    else:
        base = "outputs/ray_tmp"
    return os.path.abspath(os.path.expanduser(base))


def _prepare_local_ray_isolation(cfg) -> None:
    """Avoid attaching Enactive RL jobs to a stale Ray cluster owned by another user."""
    import ray
    import ray.util.state

    original_list_actors = ray.util.state.list_actors

    def list_actors_current_runtime(*args, **kwargs):
        if kwargs.get("address") is None and ray.is_initialized():
            context = ray.get_runtime_context()
            gcs_address = getattr(context, "gcs_address", None)
            if gcs_address:
                kwargs["address"] = gcs_address
        return original_list_actors(*args, **kwargs)

    ray.util.state.list_actors = list_actors_current_runtime
    if os.environ.get("ENACTIVE_RL_FORCE_LOCAL_RAY", "1") == "0":
        return

    ray_tmp = os.environ.get("ENACTIVE_RAY_TMPDIR") or _default_ray_tmpdir_from_cfg(cfg)
    prepared_ray_tmpdir = prepare_ray_tmpdir(ray_tmp)
    ray_tmp = str(prepared_ray_tmpdir.runtime)
    os.environ["ENACTIVE_RAY_TMPDIR"] = ray_tmp
    os.environ["RAY_TMPDIR"] = ray_tmp
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    original_init = ray.init

    def init_local_first(*args, **kwargs):
        if kwargs.get("address") == "auto":
            raise ConnectionError("Enactive RL is configured to start a local Ray instance")
        kwargs.setdefault("_temp_dir", ray_tmp)
        _set_default_ray_num_cpus(kwargs)
        _set_default_ray_dashboard(kwargs)
        _strip_local_ray_working_dir(kwargs)
        with _local_ray_ports(kwargs):
            result = original_init(*args, **kwargs)
        # RLinf imports its state-API function before this wrapper on some
        # launch paths. Bind that API's environment fallback to this cluster,
        # including failure cleanup when other users run Ray on the same host.
        os.environ["RAY_ADDRESS"] = ray.get_runtime_context().gcs_address
        return result

    ray.init = init_local_first


def _set_default_ray_num_cpus(kwargs: dict[str, Any]) -> None:
    """Keep Ray startup bounded on large CPU hosts unless the caller overrides it."""
    if "num_cpus" in kwargs:
        return
    raw = str(os.environ.get("ENACTIVE_RAY_NUM_CPUS", "")).strip()
    if not raw:
        return
    try:
        value = int(raw)
    except ValueError:
        return
    if value > 0:
        kwargs["num_cpus"] = value


def _set_default_ray_dashboard(kwargs: dict[str, Any]) -> None:
    """Keep Ray's state API available for RLinf worker-failure cleanup."""
    if "include_dashboard" in kwargs:
        return
    raw = str(os.environ.get("ENACTIVE_RAY_INCLUDE_DASHBOARD", "1")).strip().lower()
    kwargs["include_dashboard"] = raw in {"1", "true", "yes", "on"}


@contextmanager
def _local_ray_ports(kwargs: dict[str, Any]) -> Iterator[None]:
    """Let the OS assign ports; adapt agent fields absent from pinned ray.init."""
    from ray._private.parameter import RayParams

    kwargs.setdefault(
        "_metrics_export_port", int(os.environ.get("ENACTIVE_RAY_METRICS_EXPORT_PORT", "0"))
    )
    kwargs.setdefault(
        "dashboard_port", int(os.environ.get("ENACTIVE_RAY_DASHBOARD_PORT", "0"))
    )
    agent_ports = {
        name: int(os.environ.get(f"ENACTIVE_RAY_{service}_PORT", "0"))
        for name, service in (
            ("metrics_agent_port", "DASHBOARD_AGENT_GRPC"),
            ("dashboard_agent_listen_port", "DASHBOARD_AGENT_LISTEN"),
            ("runtime_env_agent_port", "RUNTIME_ENV_AGENT"),
        )
    }
    original_init = RayParams.__init__

    def init_parameters(self, *args, **parameters):
        for name, port in agent_ports.items():
            parameters.setdefault(name, port)
        original_init(self, *args, **parameters)

    # Preserve RayParams class identity and restore even when startup fails.
    RayParams.__init__ = init_parameters
    try:
        yield
    finally:
        RayParams.__init__ = original_init


def _strip_local_ray_working_dir(kwargs: dict[str, Any]) -> None:
    """Use the shared checkout directly instead of packaging the whole repo for Ray."""
    if os.environ.get("ENACTIVE_RL_ALLOW_RAY_WORKING_DIR", "0") == "1":
        return
    runtime_env = kwargs.get("runtime_env")
    if not isinstance(runtime_env, dict) or "working_dir" not in runtime_env:
        return
    runtime_env = dict(runtime_env)
    removed = runtime_env.pop("working_dir", None)
    if removed:
        print(
            "[enactive-rl] stripped Ray runtime_env.working_dir="
            f"{removed!r}; set ENACTIVE_RL_ALLOW_RAY_WORKING_DIR=1 to package code"
        )
    if runtime_env:
        kwargs["runtime_env"] = runtime_env
    else:
        kwargs.pop("runtime_env", None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    run(OmegaConf.load(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
