"""Validation runners for Enactive online RL experiments."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from enactive.runtime.protocol import default_chunk_execute_horizon
from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.common.source_config import source_mapping
from enactive.training.rl.run import REPO_ROOT, resolve_config_path


@dataclass(frozen=True)
class RLValidationPlan:
    engine: str
    backend: str
    config_path: Path
    output_dir: Path
    command: list[str | Path]
    environment: dict[str, str]
    summary: dict[str, Any]

    def payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine": self.engine,
            "backend": self.backend,
            "config": str(self.config_path),
            "output_dir": str(self.output_dir),
            "command": shlex.join(str(part) for part in self.command),
            "env": self.environment,
            "summary": self.summary,
        }


def build_habitat_canary_validation_plan(
    config_path: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
    output_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    prompt: str | Path | None = None,
    port: int | None = None,
    gpu: str | int | None = None,
    target: int | None = None,
    ids: str | None = None,
    habitat_python: str | Path | None = None,
    save_snapshots: bool = False,
) -> RLValidationPlan:
    """Build a Habitat validation plan that reuses the closed-loop canary runner."""

    path = resolve_config_path(config_path, repo_root=repo_root)
    config = load_rl_config(path, repo=repo_root)
    env_cfg = source_mapping(config.get("env", {}), "env")
    backend = str(env_cfg.get("backend", "")).strip().lower()
    if backend != "habitat":
        raise ValueError(
            "canary validation currently supports env.backend=habitat; "
            "use --engine rlinf for backend-internal rollout debugging"
        )
    habitat = source_mapping(env_cfg.get("habitat", {}), "env.habitat")
    model = dict(source_mapping(config.get("model", {}), "model"))
    canary = _canary_config(config)
    if selected_checkpoint := checkpoint or canary.get("checkpoint"):
        model["model_path"] = selected_checkpoint
    if selected_prompt := prompt or canary.get("prompt"):
        model["prompt_path"] = selected_prompt
    summary = validate_rl_config({**config, "model": model})
    training = config["training"]
    checkpoint_value = summary["model_path"]
    prompt_value = summary["prompt_path"]

    ids_value = _ids_string(ids if ids is not None else canary.get("ids", ""))
    target_value = _target_count(
        explicit=target if target is not None else canary.get("target"),
        ids=ids_value,
        fallback=habitat.get("task_limit"),
    )
    max_eval_episodes = canary.get("max_eval_episodes")
    if max_eval_episodes is None and not ids_value and target_value > 0:
        max_eval_episodes = target_value

    output_root = _resolve_output_dir(
        output_dir
        or canary.get("output_dir")
        or _default_output_dir(training, path),
        repo_root=repo_root,
    )
    canary_horizon = default_chunk_execute_horizon(summary["num_action_chunks"])
    max_steps = int(habitat.get("max_act_calls", env_cfg.get("max_episode_steps", 500)))
    save_snapshots_value = bool(save_snapshots)

    validation_summary = {
        "contract": "habitat_closed_loop_canary",
        "checkpoint": checkpoint_value,
        "prompt": prompt_value,
        "target": target_value,
        "ids": ids_value,
        "max_eval_episodes": int(max_eval_episodes) if max_eval_episodes is not None else None,
        "habitat_root": str(habitat.get("root", "benchmarks/Habitat-Navigation-Benchmark")),
        "habitat_config": str(habitat.get("config_path", "scripts/eval/configs/vln_r2r_no_oracle.yaml")),
        "eval_split": str(habitat.get("eval_split", "val_unseen")),
        "success_distance": float(habitat.get("success_distance", 1.0)),
        "max_steps": max_steps,
        "chunk_execute_horizon": canary_horizon,
        "save_snapshots": save_snapshots_value,
    }
    environment = {
        "ENACTIVE_CLIENT_BACKEND": "habitat",
        "OUT": str(output_root),
        "PORT": str(port if port is not None else canary.get("port", 9998)),
        "GPU": str(gpu if gpu is not None else canary.get("gpu", 0)),
        "TARGET": str(target_value),
        "IDS": ids_value,
        "MODEL": checkpoint_value,
        "PROMPT": prompt_value,
        "HABITAT_ROOT": str(habitat.get("root", "benchmarks/Habitat-Navigation-Benchmark")),
        "HABITAT_CONFIG": str(habitat.get("config_path", "scripts/eval/configs/vln_r2r_no_oracle.yaml")),
        "HABITAT_EVAL_SPLIT": str(habitat.get("eval_split", "val_unseen")),
        "SUCCESS_DISTANCE": str(habitat.get("success_distance", 1.0)),
        "MAX_STEPS": str(max_steps),
        "INIT_LOOK_DOWN_STEPS": str(canary.get("init_look_down_steps", 2)),
        "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if save_snapshots_value else "0",
    }
    if summary["metadata_path"] is not None:
        environment["ENACTIVE_SIM_METADATA_PATH"] = summary["metadata_path"]
    if max_eval_episodes is not None:
        environment["MAX_EVAL_EPISODES"] = str(int(max_eval_episodes))
    if habitat_python or canary.get("habitat_python"):
        environment["HABITAT_PYTHON"] = str(habitat_python or canary.get("habitat_python"))
    return RLValidationPlan(
        engine="canary",
        backend=backend,
        config_path=path,
        output_dir=output_root,
        command=[
            "bash",
            repo_root / "scripts" / "entrypoints" / "eval" / "policy_server_eval.sh",
        ],
        environment=environment,
        summary=validation_summary,
    )


def write_validation_manifest(plan: RLValidationPlan) -> Path:
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = plan.output_dir / "rl_validation_manifest.json"
    payload = {
        **plan.payload(),
        "updated_at": _timestamp(),
    }
    manifest.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return manifest


def _canary_config(config: dict[str, Any]):
    validation = source_mapping(config.get("validation", {}), "validation", keys=("canary",))
    return source_mapping(validation.get("canary", {}), "validation.canary")


def _default_output_dir(training: dict[str, Any], config_path: Path) -> Path:
    output_dir = Path(str(training.get("output_dir", "outputs/rl/validation")))
    return output_dir / "validation_canary" / f"{config_path.stem}_{_timestamp(compact=True)}"


def _resolve_output_dir(value: str | Path, *, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _ids_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return ",".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _target_count(*, explicit: Any, ids: str, fallback: Any) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    if ids:
        return len([item for item in ids.split(",") if item.strip()])
    if fallback is not None:
        return max(0, int(fallback))
    return 0


def _timestamp(*, compact: bool = False) -> str:
    cst = timezone(timedelta(hours=8))
    fmt = "%Y%m%d_%H%M%S" if compact else "%Y-%m-%dT%H:%M:%S%z"
    return datetime.now(timezone.utc).astimezone(cst).strftime(fmt)
