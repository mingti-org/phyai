"""Compose an offline Actor–Critic fit with a Stage 1 checkpoint and frozen feature cache."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from yaml import YAMLError

from enactive.core.config.environment import expand_config_environment
from enactive.core.config.training_recipe import OFFLINE_ACTOR_CRITIC, runtime_recipe
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.training.rl.algorithms.rlt_config import (
    _ALGORITHM_DEFAULTS,
    _EPISODE_CRITIC_ACTOR_RATIO,
    normalize_critic_input_projection,
    validate_rlinf_schedule,
)
from enactive.training.rl.common.rlt_feature_contract import (
    episode_feature_backend, episode_feature_contract, feature_precision, joint_feature_contract, positive_action_std,
)
from enactive.training.rl.common.rlt_schedule import validate_actor_weight_schedule, validate_critic_lr_schedule
from enactive.training.rl.common.source_config import source_mapping
from enactive.training.rl.config import load_rl_config


_TRAINER = {
    "max_steps": 20000, "per_device_train_batch_size": 256, "seed": 1234, "logging_steps": 100, "use_cpu": False,
}
_PREPARE = ("data", "annotations", "device", "seed")
_LEGACY_OPTIM = {"actor_lr": 1e-4, "critic_lr": 3e-4, "critic_actor_ratio": 2}
_LEGACY_OBJECTIVE = {"gamma": "gamma", "bc_weight": "bc_weight", "reference_dropout": "reference_dropout_prob"}
_FIT_OBJECTIVE = (
    "gamma", "bc_weight", "reference_dropout_prob", "actor_weight_schedule",
)
_FIT_OPTIM = {
    "learning_rate": "lr", "actor_lr": "actor_lr", "critic_lr": "critic_lr", "max_grad_norm": "clip_grad",
    "critic_lr_schedule": "critic_lr_schedule",
}
_FEATURE_FIELDS = (
    "chunk_size", "num_inference_steps", "feature_compute_precision",
    "feature_parameter_precision", "device",
)
_LEGACY_FIT_FIELDS = (
    "action_std", "output_activation", "bc_weight", "reference_dropout_prob", "actor_weight_schedule",
    "gamma", "critic_input_projection",
)


def _read_config(path: Path) -> dict:
    try:
        return read_yaml_mapping(path)
    except YAMLError as exc:
        raise ValueError(f"Invalid offline Actor–Critic YAML {path}: {exc}") from exc


def resolve_bc_mc_paths(
    config: Mapping[str, Any], *, source_path: str | Path, allow_unresolved: bool = False,
) -> dict[str, Any]:
    """Anchor job paths at the source file before moving the job to another directory."""
    job = deepcopy(dict(source_mapping(config, "offline job")))
    prepared = source_mapping(job.get("prepare", {}), "prepare", keys=_PREPARE)
    base = Path(source_path).expanduser().resolve().parent
    for section, prefix, keys in (
        (job, "", ("rl_config", "features", "output_dir")), (prepared, "prepare.", ("data", "annotations")),
    ):
        for key in keys:
            if key in section:
                value = section[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{prefix}{key} must be a nonempty path")
                expanded = expand_config_environment(value)
                if not expanded.strip():
                    raise ValueError(f"{prefix}{key} must resolve to a nonempty path")
                if "$" in expanded:
                    if allow_unresolved:
                        section[key] = expanded
                        continue
                    raise ValueError(f"Resolve environment variables in {prefix}{key} before saving to another directory")
                section[key] = str((base / Path(expanded).expanduser()).resolve())
    return job


def _path(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "$" in value:
        raise ValueError(f"Offline training requires a resolved path for {field}")
    return Path(value).expanduser()


def _prepare_types(prepared: Mapping[str, Any]) -> None:
    device = prepared.get("device", "cpu")
    if not isinstance(device, str) or not device.strip() or type(prepared.get("seed", 1234)) is not int:
        raise ValueError("prepare.device must be a device string and prepare.seed must be an integer")


def _owner_config(config: Mapping[str, Any], source_path: str | Path) -> dict:
    source_mapping(config, "", keys=("rl_config", "features", "output_dir", "prepare", "training"))
    job = resolve_bc_mc_paths(expand_config_environment(dict(config)), source_path=source_path, allow_unresolved=True)
    job["training"] = _trainer_settings(source_mapping(job.get("training", {}), "training", keys=_TRAINER))
    _prepare_types(job.get("prepare", {}))
    return job


def _trainer_settings(settings: Mapping[str, Any]) -> dict:
    trainer = {key: settings.get(key, default) for key, default in _TRAINER.items()}
    for key in ("max_steps", "per_device_train_batch_size", "logging_steps"):
        if type(trainer[key]) is not int or trainer[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if type(trainer["seed"]) is not int or type(trainer["use_cpu"]) is not bool:
        raise ValueError("training.seed must be an integer and training.use_cpu must be a boolean")
    return trainer


def _training_paths(job: dict) -> tuple[Path, Path]:
    features = _path(job.get("features"), "features")
    output = _path(job.get("output_dir"), "output_dir")
    cache_root, run_root = features.resolve(), output.resolve()
    if cache_root.is_relative_to(run_root) or run_root.is_relative_to(cache_root):
        raise ValueError("features and output_dir must be disjoint directories")
    return features, output


def _rlt_source(path: Path, *, repo: Path | None) -> dict:
    try:
        source = load_rl_config(path, repo=repo)
    except OSError as exc:
        raise ValueError(f"Cannot read rl_config {path}: {exc}") from exc
    episode_feature_backend(source)
    model = source.get("model", {})
    model_path = model.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("The legacy offline job requires RLT model.model_path")
    validate_offline_actor_critic_model(model.get("config"))
    return source


def _check_numbers(algorithm: dict, *, legacy: bool = False) -> None:
    for key in ("gamma", "bc_weight", "reference_dropout_prob", "actor_lr", "critic_lr", "clip_grad"):
        value = algorithm[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    if not 0 < algorithm["gamma"] <= 1 or algorithm["reference_dropout_prob"] > 1 or algorithm["clip_grad"] <= 0:
        raise ValueError("Offline training requires gamma in (0, 1], reference dropout in [0, 1] and positive clip_grad")
    if legacy and any(algorithm[k] == 0 for k in ("actor_lr", "critic_lr", "bc_weight")):
        raise ValueError("Standalone offline job actor_lr, critic_lr and bc_weight must be positive")


def _shared_algorithm(source: dict, *, legacy_online: bool = True) -> dict:
    algorithm = {**_ALGORITHM_DEFAULTS, **source["algorithm"]}
    if algorithm.get("critic_input_normalization", "none") != "none":
        raise ValueError("Offline fitting starts from fresh components and requires algorithm.critic_input_normalization=none")
    settings = {key: algorithm[key] for key in ("gamma", "bc_weight", "reference_dropout_prob", "clip_grad")}
    settings.update({key: algorithm.get(key, algorithm["lr"]) for key in ("actor_lr", "critic_lr")})
    training = source_mapping(source.get("training", {}), "training")
    _check_numbers(settings)
    ratio = training.get("critic_actor_ratio")
    if "critic_actor_ratio" in training and (type(ratio) is not int or ratio < 1):
        raise ValueError("training.critic_actor_ratio must be a positive integer")
    native_schedule = validate_rlinf_schedule(training, algorithm) if legacy_online else None
    if native_schedule is not None:
        settings["actor_weight_schedule"] = native_schedule["weights"]
        settings["actor_weight_schedule_mode"] = "rlinf"
    elif "actor_weight_schedule" in algorithm:
        settings["actor_weight_schedule"] = validate_actor_weight_schedule(algorithm, training)
    schedule = validate_critic_lr_schedule(algorithm)
    if schedule is not None:
        settings["critic_lr_schedule"] = schedule
    if legacy_online:
        settings["mc_weight"] = 1.0
    if algorithm.get("bc_group_weights") is not None:
        raise ValueError("Offline behavior cloning uses a masked demonstration MSE and does not support algorithm.bc_group_weights")
    return settings


def _runtime_fit_fields(config: Mapping[str, Any]) -> Mapping[str, Any]:
    if runtime_recipe(config) != OFFLINE_ACTOR_CRITIC:
        raise ValueError(f"Expected runtime.recipe: {OFFLINE_ACTOR_CRITIC}")
    runtime = config["runtime"]
    if "bc_mc" in runtime:
        return source_mapping(runtime["bc_mc"], "runtime.bc_mc", keys=(
            *_FEATURE_FIELDS, *_LEGACY_FIT_FIELDS,
        ))
    source_mapping(runtime, "runtime", keys=("recipe", "objectives", *_FEATURE_FIELDS))
    objectives = source_mapping(runtime.get("objectives"), "runtime.objectives", keys=(
        "behavior_cloning", "monte_carlo_return",
    ))
    actor = source_mapping(objectives.get("behavior_cloning"), "runtime.objectives.behavior_cloning", keys=(
        "weight", "reference_dropout_prob", "weight_schedule",
    ))
    critic = source_mapping(objectives.get("monte_carlo_return"), "runtime.objectives.monte_carlo_return", keys=(
        "weight", "gamma",
    ))
    for name, objective in (("behavior_cloning", actor), ("monte_carlo_return", critic)):
        weight = objective.get("weight")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"runtime.objectives.{name}.weight must be a positive finite number")
    return {
        **{key: runtime[key] for key in _FEATURE_FIELDS if key in runtime},
        "bc_weight": actor["weight"], "mc_weight": critic["weight"],
        **{key: actor[key] for key in ("reference_dropout_prob",) if key in actor},
        **({"actor_weight_schedule": actor["weight_schedule"]} if "weight_schedule" in actor else {}),
        **({"gamma": critic["gamma"]} if "gamma" in critic else {}),
    }


def _runtime_config(config: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    from enactive.modeling.models.common.rlt_action import validate_actor_output_activation

    source_mapping(config, "", keys=("runtime", "training"))
    fit = _runtime_fit_fields(config)
    training = source_mapping(config.get("training", {}), "training", keys=(*_TRAINER, *_FIT_OPTIM, "critic_actor_ratio"))
    if "actor_weight_schedule" in fit:
        source_mapping(fit["actor_weight_schedule"], "runtime.objectives.behavior_cloning.weight_schedule", keys=(
            "enable", "update_unit", "warmup_updates", "ramp_updates", "warmup_bc_weight", "online_bc_weight",
        ))
    algorithm = _shared_algorithm({
        "algorithm": {**{key: fit[key] for key in _FIT_OBJECTIVE if key in fit},
                      **{target: training[key] for key, target in _FIT_OPTIM.items() if key in training}},
        "training": {"critic_actor_ratio": training.get("critic_actor_ratio", _LEGACY_OPTIM["critic_actor_ratio"])},
    }, legacy_online=False)
    if "mc_weight" in fit:
        algorithm["mc_weight"] = fit["mc_weight"]
    if "critic_input_projection" in fit:
        algorithm["critic_input_projection"] = normalize_critic_input_projection(fit["critic_input_projection"])

    for key in ("chunk_size", "num_inference_steps"):
        if key in fit and (type(fit[key]) is not int or fit[key] < 1):
            raise ValueError(f"runtime.{key} must be a positive integer")
    device = fit.get("device", "cpu")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("runtime.device must be a device string")
    std = positive_action_std(fit.get("action_std", 0.002), "runtime.bc_mc.action_std", allow_scalar=True)
    feature = {
        "device": device, "output_activation": validate_actor_output_activation(fit),
        "action_std": std, "chunk_size": fit.get("chunk_size", 25),
        **feature_precision(fit.get("feature_compute_precision", "bf16"), fit.get("feature_parameter_precision", "bf16")),
        **({"num_inference_steps": fit["num_inference_steps"]} if "num_inference_steps" in fit else {}),
    }
    return feature, {**training, **_trainer_settings(training)}, algorithm


def _job_and_source(config: Mapping[str, Any], source_path: str | Path, *, repo: Path | None) -> tuple[dict, dict, dict]:
    job = _owner_config(config, source_path)
    source = _rlt_source(_path(job.get("rl_config"), "rl_config"), repo=repo)
    return job, source, _shared_algorithm(source)


def validate_offline_actor_critic_config(
    config: Mapping[str, Any], *, source_path: str | Path | None = None, repo: Path | None = None,
) -> dict[str, Any]:
    """Validate a Runtime or legacy job without opening a checkpoint, dataset or cache."""
    if "runtime" in config:
        _, training, algorithm = _runtime_config(expand_config_environment(dict(config)))
        return {**config, "training": training, "algorithm": algorithm}
    if source_path is None:
        raise ValueError("A legacy offline training job needs its source_path to resolve relative paths")
    job, _, algorithm = _job_and_source(config, source_path, repo=repo)
    _training_paths(job)
    return {**job, "algorithm": algorithm}


validate_bc_mc_config = validate_offline_actor_critic_config


def validate_offline_actor_critic_model(config: Mapping[str, Any], *, checkpoint_rlt: Mapping | None = None) -> dict:
    """Select the Stage 2 complete policy Model and its RLT Actor–Critic head."""
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model

    return normalize_rlt_policy_model(config, checkpoint_rlt=checkpoint_rlt)


def prepare_bc_monte_carlo(
    config_path: Path, *, init: Path | None = None, data: Path | None = None, annotations: Path | None = None,
    output: Path | None = None,
    device: str | None = None, seed: int | None = None, dry_run: bool = False, repo: Path | None = None,
) -> dict:
    from enactive.training.rl.common.rlt_offline_data import prepare_features

    config = _read_config(config_path)
    if "runtime" in config:
        return _prepare_runtime(config, init=init, data=data, annotations=annotations, output=output,
                                device=device, seed=seed, dry_run=dry_run)
    if init is not None:
        raise ValueError("--init requires a Runtime; legacy offline jobs select their checkpoint in rl_config")
    job = None
    if "algorithm" in config and "rl_config" not in config:
        rl_config, prepared = config_path, {}
    else:
        job = _owner_config(config, config_path)
        rl_config, prepared = _path(job.get("rl_config"), "rl_config"), dict(job.get("prepare", {}))
        if "features" in job:
            prepared["output"] = job["features"]
    supplied = {"data": data, "annotations": annotations, "output": output, "device": device, "seed": seed}
    for key, value in supplied.items():
        field = "features" if key == "output" else f"prepare.{key}"
        if value is not None:
            if key in prepared:
                raise ValueError(f"Specify {field} or --{key} once")
            prepared[key] = str(value) if isinstance(value, Path) else value
        if key in ("data", "annotations", "output"):
            prepared[key] = _path(prepared.get(key), f"{field} or --{key}")
    _prepare_types(prepared)
    device, seed = prepared.get("device", "cpu"), prepared.get("seed", 1234)
    if job is not None:
        _shared_algorithm(_rlt_source(rl_config, repo=repo))
        if "output_dir" in job:
            _training_paths({**job, "features": str(prepared["output"])})
    try:
        result = prepare_features(rl_config, prepared["data"], prepared["output"], device=device, seed=seed,
                                  demonstration_annotations=prepared["annotations"], dry_run=dry_run, repo=repo)
        return {**result, "rl_config": str(rl_config), "annotations": str(prepared["annotations"])} if dry_run else result
    except YAMLError as exc:
        raise ValueError(f"Invalid Data YAML {prepared['data']}: {exc}") from exc


def _cli_path(value: str | Path | None, flag: str) -> Path:
    return _path(str(value) if value is not None else None, flag)


def _prepare_runtime(config: dict, *, init, data, annotations, output, device, seed, dry_run) -> dict:
    from enactive.data.vla import read_dataset_config
    from enactive.training.rl.common.rlt_offline_data import prepare_features_from_contract

    feature, _, algorithm = _runtime_config(config)
    checkpoint = _cli_path(init, "--init")
    data_path = _cli_path(data, "--data")
    annotation_path = _cli_path(annotations, "--annotations")
    cache = _cli_path(output, "--output")
    settings = {"device": device if device is not None else feature["device"],
                "seed": seed if seed is not None else 1234}
    _prepare_types(settings)
    try:
        raw_data = read_dataset_config(data_path)
        summary = joint_feature_contract(checkpoint, feature, coordinates=raw_data.get("joint_action_coordinates"))
        result = prepare_features_from_contract(
            checkpoint, summary, {**algorithm, "action_std": summary["action_std"]}, data_path, cache,
            demonstration_annotations=annotation_path, raw_data=raw_data, dry_run=dry_run, **settings,
        )
        return {**result, "init": str(checkpoint), "annotations": str(annotation_path)} if dry_run else result
    except YAMLError as exc:
        raise ValueError(f"Invalid Data YAML {data_path}: {exc}") from exc


@dataclass
class BCMonteCarloTraining:
    features: Path
    output: Path
    trainer: dict
    algorithm: dict
    critic_actor_ratio: int
    expected_cache: dict
    model: dict | None = None


def _expected_cache(root: Path, summary: dict, action_std: list, *, model_selected: bool = False) -> dict:
    from enactive.training.rl.common.rlt_assets import feature_execution_identity

    actor = {key: summary[key] for key in ("z_dim", "proprio_dim", "action_dim", "chunk_size", "action_encoding")}
    actor["action_std"] = action_std
    feature = feature_execution_identity(root, summary)
    inputs = {"input_contract": feature_input_contract(actor)} if model_selected else {"actor_config": actor}
    return {**inputs, "feature": feature, "reference_horizon": summary["num_action_chunks"]}


def load_bc_mc_training(
    path: Path, *, init: str | Path | None = None, features: str | Path | None = None,
    output_dir: str | Path | None = None, model_path: str | Path | None = None, repo: Path | None = None,
) -> BCMonteCarloTraining:
    config = _read_config(path)
    if "runtime" in config:
        from enactive.training.rl.common.rlt_offline_data import read_feature_manifest

        feature, training, algorithm = _runtime_config(config)
        model = None
        model_source = None
        if "bc_mc" not in config["runtime"]:
            model_source = _read_config(_cli_path(model_path, "--model"))
            validate_offline_actor_critic_model(model_source)
        elif model_path is not None:
            raise ValueError("--model requires runtime.recipe and runtime.objectives; migrate the legacy runtime.bc_mc first")
        checkpoint = _cli_path(init, "--init")
        if model_source is not None:
            from enactive.core.checkpoint.training_init import validate_frozen_training_model
            from enactive.core.checkpoint.validate import load_checkpoint_config

            model = validate_offline_actor_critic_model(
                model_source, checkpoint_rlt=load_checkpoint_config(checkpoint).get("rlt"),
            )
            validate_frozen_training_model(checkpoint, model, trainable_components=("rlt_head",))
        cache, output = _training_paths({"features": str(_cli_path(features, "--features")),
                                         "output_dir": str(_cli_path(output_dir, "--output-dir"))})
        coordinates = read_feature_manifest(cache)["source"].get("joint_action_coordinates") if cache.exists() else None
        summary = joint_feature_contract(checkpoint, feature, coordinates=coordinates)
        expected = _expected_cache(checkpoint, summary, summary["action_std"], model_selected=model is not None)
        return BCMonteCarloTraining(cache, output, _trainer_settings(training), algorithm,
                                    training.get("critic_actor_ratio", _LEGACY_OPTIM["critic_actor_ratio"]), expected, model)
    if any(value is not None for value in (init, features, output_dir, model_path)):
        raise ValueError("--model, --init, --features and --output-dir require an offline Actor–Critic Runtime")
    if "rl_config" in config or "prepare" in config:
        job, source, algorithm = _job_and_source(config, path, repo=repo)
        features, output = _training_paths(job)
        summary = episode_feature_contract(source)
        expected = _expected_cache(
            Path(source["model"]["model_path"]).expanduser(), summary, summary["action_std"], model_selected=True,
        )
        ratio = source.get("training", {}).get("critic_actor_ratio", _EPISODE_CRITIC_ACTOR_RATIO)
        return BCMonteCarloTraining(features, output, job["training"], algorithm, ratio, expected, summary["model_config"])

    # Original recipes are self-contained and resolve paths against the caller's working directory.
    source_mapping(config, "", keys=("features", "output_dir", "objective", "training", "critic_input_projection"))
    features, output = _training_paths(config)
    objective = source_mapping(config.get("objective", {}), "objective", keys=_LEGACY_OBJECTIVE)
    training = source_mapping(config.get("training", {}), "training", keys=(*_TRAINER, *_LEGACY_OPTIM))
    algorithm = {key: objective.get(old, _ALGORITHM_DEFAULTS[key]) for old, key in _LEGACY_OBJECTIVE.items()}
    algorithm["clip_grad"] = _ALGORITHM_DEFAULTS["clip_grad"]
    for key in ("actor_lr", "critic_lr"):
        algorithm[key] = training.get(key, _LEGACY_OPTIM[key])
    if "critic_input_projection" in config:
        algorithm["critic_input_projection"] = normalize_critic_input_projection(config["critic_input_projection"])
    ratio = training.get("critic_actor_ratio", _LEGACY_OPTIM["critic_actor_ratio"])
    _check_numbers(algorithm, legacy=True)
    if type(ratio) is not int or ratio < 1:
        raise ValueError("training.critic_actor_ratio must be a positive integer")
    return BCMonteCarloTraining(features, output, _trainer_settings(training), algorithm, ratio, {})


def _actor_contract(actor: dict) -> dict:
    from enactive.modeling.models.common.rlt_action import validate_actor_output_activation

    encoding = source_mapping(actor.get("action_encoding"), "action_encoding")
    return {**actor, "action_encoding": {**encoding, "output_activation": validate_actor_output_activation(encoding)}}


def feature_input_contract(actor: dict) -> dict:
    """Keep data dimensions and coordinates, not a cached choice of head architecture."""
    encoding = source_mapping(actor.get("action_encoding"), "action_encoding")
    return {
        **{key: actor[key] for key in ("z_dim", "proprio_dim", "action_dim", "chunk_size")},
        "action_encoding": {key: value for key, value in encoding.items() if key != "output_activation"},
    }


def validate_cache_inputs(manifest: dict, expected: dict) -> None:
    for key, value in expected.items():
        actual = feature_input_contract(manifest["actor_config"]) if key == "input_contract" else manifest.get(key)
        if key == "actor_config" and isinstance(actual, dict):
            # Older caches can omit the default tanh activation.
            actual, value = _actor_contract(actual), _actor_contract(value)
        if actual != value:
            raise ValueError(f"Offline cache {key} differs from the RLT recipe")


def cache_critic_config(manifest: dict, algorithm: dict, expected: dict) -> dict:
    validate_cache_inputs(manifest, expected)
    source = manifest["source"]
    field = "critic_input_projection"
    projection = normalize_critic_input_projection(source.get(field))
    if field in source:
        if field in algorithm and projection != algorithm[field]:
            raise ValueError("critic_input_projection conflicts with the feature cache")
    else:
        projection = algorithm.get(field)
    return {"critic_mask_execution": True, **({field: projection} if projection is not None else {})}
