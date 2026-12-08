"""Preserve a resolved synchronous recipe while replacing registered models."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from enactive.training.rl.common.rlt_journal import contract_digest


def _feature_model_selection(selected: Any, *, config_path: str | Path | None = None) -> dict[str, Any]:
    """Use the shared preset owner; relative files belong to the input RL YAML."""
    from enactive.training.sft.cli_config import flatten_config_mapping

    from enactive.training.rl.common.rlt_model_config import read_rlt_model_selection

    return flatten_config_mapping(read_rlt_model_selection(selected, config_path=config_path))


def resolve_feature_model_config(model: Any, *, config_path: str | Path | None = None) -> dict[str, Any] | None:
    """Compose existing Model YAML choices over checkpoint-owned structure."""
    selected = model.get("config")
    if selected is None:
        return None
    from transformers import HfArgumentParser
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.common.registry import infer_model_type_from_path, resolve_enactive_model_class
    from enactive.training.sft.args import ModelArguments

    requested = deepcopy(_feature_model_selection(selected, config_path=config_path))
    from enactive.core.checkpoint.training_init import check_understander_architecture
    path = str(Path(model["model_path"]).expanduser().resolve())
    family = infer_model_type_from_path(path)
    if requested.get("model_type") is not None and requested["model_type"] != family:
        raise ValueError("model.config.model_type conflicts with the checkpoint model family")
    (arguments,) = HfArgumentParser(ModelArguments).parse_dict(requested)
    model_class = resolve_enactive_model_class(family)
    resolved = model_class.prepare_training_load_config(path, arguments)
    if not isinstance(resolved, ActionFlowConfig):
        raise ValueError("Batched features require a layerwise action_flow Model config")
    effective = resolved.to_dict()
    check_understander_architecture(requested.get("understander_architecture"), effective["vlm_config"].get("vl_config", {}))
    generator = effective["dit_config"]["generator_cfg"]
    for key, expected in requested.items():
        if key in {"understander_architecture", "vlm_config"}:
            continue
        if key == "visual_memory_type":
            actual = effective["visual_memory"]["type"]
        else:
            actual = effective.get(key)
            if actual is None:
                actual = generator.get(key)
        if isinstance(expected, str) and expected.lstrip().startswith(("{", "[")):
            expected = json.loads(expected)
        if key == "operators":
            # The saved config also includes operators inherited from the checkpoint.
            expected = expected or {}
            actual = {name: effective["operators"].get(name) for name in expected}
        elif key == "visual_memory" and expected is not None:
            from enactive.core.config.visual_memory import normalize_visual_memory_config

            expected = normalize_visual_memory_config(expected)
            actual = {name: actual.get(name) for name in expected}
        elif key == "rlt" and expected is not None:
            from enactive.modeling.components.representation_tokens import normalize_rlt_config

            if actual is not None and "sdpa_backend" not in expected:
                expected = {"sdpa_backend": actual["sdpa_backend"], **expected}
            expected = normalize_rlt_config(expected, understander_hidden_size=(actual or {}).get("input_dim"))
        elif key == "rlt_head":
            from enactive.modeling.components.rlt.config import normalize_rlt_head

            expected = normalize_rlt_head(expected, rlt=effective.get("rlt"))
            actual = normalize_rlt_head(actual, rlt=effective.get("rlt"))
        if actual != expected:
            raise ValueError(
                f"model.config.{key} differs from the checkpoint-owned feature structure or "
                f"is not a supported loading override: checkpoint={actual!r}, requested={expected!r}"
            )
    # Run the checkpoint codec after every hook, including nested VLM attention.
    return ActionFlowConfig.from_dict(effective).to_dict()


def validate_batched_config(config: Any, *, config_path: str | Path | None = None) -> dict[str, Any]:
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
    from enactive.training.rl.backends import get_backend_from_config
    from enactive.training.rl.policies.rlt_batched import (
        feature_compute_settings,
        identity_actor_config,
        validate_native_actor_config,
    )
    from enactive.training.rl.common.feature_initialization import normalize_feature_initialization
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import resolve_actor_checkpoint

    if config["algorithm"].get("loss_type") != "rlt_ac" or config["algorithm"].get("adv_type") != "embodied_sac":
        raise ValueError("Batched RLT requires the original embodied_sac/rlt_ac objective")
    training = config.get("training", {})
    if set(training) - {"output_dir", "experiment_name"}:
        raise ValueError("Batched RLT uses native runner/actor/algorithm fields, not journal training options")
    native_feature = config["rollout"]["rlt_feature_model"]
    if "model_path" in native_feature:
        raise ValueError("Remove rollout.rlt_feature_model.model_path and select feature weights only with model.model_path")
    actor_checkpoint = resolve_actor_checkpoint(config["runner"].get("ckpt_path"))
    model = config["model"]
    if set(model) - {
        "model_path",
        "config",
        "initialization",
        "compute_precision",
        "parameter_precision",
        "compute_contract",
        "float32_matmul_precision",
        "mha_fastpath_enabled",
    }:
        raise ValueError("Unsupported batched feature model fields")
    compute_settings = feature_compute_settings(model)
    initialization = normalize_feature_initialization(model.get("initialization"))
    compute_contract = model.get("compute_contract")
    if compute_contract == "checkpoint_selective_no_autocast":
        if model.get("compute_precision") != "checkpoint" or model.get("parameter_precision") != "auto":
            raise ValueError(
                "Checkpoint-selective features require compute_precision=checkpoint and parameter_precision=auto"
            )
    elif compute_contract is None:
        for key in ("compute_precision", "parameter_precision"):
            if model.get(key) not in {"fp32", "bf16"}:
                raise ValueError(f"model.{key} must be explicit fp32 or bf16")
        if model["compute_precision"] == "fp32" and model["parameter_precision"] != "fp32":
            raise ValueError("fp32 compute requires fp32 feature parameters")
    else:
        raise ValueError("Unsupported batched feature compute_contract")
    root = Path(model["model_path"]).expanduser()
    manifest = validate_loadable_policy_checkpoint(root)
    checkpoint = json.loads((root / "config.json").read_text())
    model_config = resolve_feature_model_config(model, config_path=config_path)
    small = config["actor"]["model"]
    if small.get("model_type") != "rlt_mlp_policy" or config["rollout"]["model"].get("model_type") != "rlt_mlp_policy":
        raise ValueError("Input recipe must declare the original fixed-std RLT MLP")
    if small.get("policy_setup") != "panda-qpos" or small.get("proprio_dim") != 9 or small.get("action_dim") != 8:
        raise ValueError("Native ManiSkill requires panda-qpos, normalized state9 and action8")
    validate_native_actor_config(small)
    if not isinstance(small.get("fixed_std"), (int, float)) or small["fixed_std"] <= 0:
        raise ValueError("Native fixed_std must be positive")
    for key in (
        "action_dim",
        "proprio_dim",
        "num_action_chunks",
        "ref_num_action_chunks",
        "z_dim",
        "fixed_std",
        "precision",
    ):
        if config["rollout"]["model"].get(key) != small.get(key):
            raise ValueError(f"Actor/rollout native contract differs: {key}")
    if (
        manifest["runtime"]["valid_action_dim"] != 8
        or manifest["runtime"]["action_horizon"] != small["num_action_chunks"]
    ):
        raise ValueError("Feature checkpoint physical action contract differs from the native recipe")
    if not checkpoint.get("rlt") or int(checkpoint["rlt"]["embed_dim"]) != small["z_dim"]:
        raise ValueError("Feature representation width differs from the native small actor")
    if config["rollout"].get("expert_model") or config.get("reward", {}).get("use_reward_model"):
        raise ValueError("This paired native integration declares no expert and no learned reward")
    if config["runner"].get("resume_dir"):
        raise ValueError("Batched environment exact resume is not admitted; use a fresh matched run")
    if config["runner"].get("use_training_pipeline", False):
        raise ValueError("Batched RLT uses the original synchronous runner")
    if config["rollout"].get("enable_torch_compile", False) or config["rollout"].get("enable_cuda_graph", False):
        raise ValueError("Batched feature/policy adapters require ordinary eager execution")
    algorithm = config["algorithm"]
    if not algorithm.get("rlt_schedule", {}).get("enable") or algorithm.get("q_head_type") != "default":
        raise ValueError("Batched RLT requires its native synchronous schedule and default Q")
    if (
        algorithm.get("bc_target_source", "reference") != "reference"
        or algorithm.get("bc_prediction_source", "sampled") != "sampled"
        or algorithm.get("bc_rehearsal_fraction", 0)
    ):
        raise ValueError("Batched RLT uses the native sampled reference objective without rehearsal")
    if algorithm.get("critic_input_normalization", "none") != "none" or algorithm.get("bc_group_weights"):
        raise ValueError("Native feature coordinates and uniform BC dimensions are fixed")
    if (
        "critic_input_projection" in algorithm
        or "critic_lr_schedule" in algorithm
        or "update_unit" in (algorithm.get("actor_weight_schedule") or {})
        or "output_activation" in (algorithm.get("action_encoding") or {})
    ):
        raise ValueError("Batched RLT uses its native Actor output, Critic architecture, and schedules")
    for key in ("global_batch_size", "micro_batch_size"):
        if type(config["actor"].get(key)) is not int or config["actor"][key] <= 0:
            raise ValueError(f"actor.{key} must be a positive integer")
    if config["actor"]["global_batch_size"] % config["actor"]["micro_batch_size"]:
        raise ValueError("Global learner batch must be divisible by its micro batch")
    summary = {
        "algorithm": "rlt_ac",
        "action_dim": 8,
        "chunk_size": small["num_action_chunks"],
        "num_action_chunks": small["num_action_chunks"],
        "z_dim": small["z_dim"],
        "mode": "train",
        "batch_size": config["actor"]["global_batch_size"],
        "num_inference_steps": native_feature["num_steps"],
        "schedule": "native_batched",
        "action_encoding": identity_actor_config(OmegaConf.create(small))["action_encoding"],
        **{key: model[key] for key in ("compute_precision", "parameter_precision")},
        **({"compute_contract": compute_contract} if compute_contract is not None else {}),
        **compute_settings,
        **({"model_config": model_config} if model_config is not None else {}),
        **({"initialization": initialization} if initialization is not None else {}),
        **({"actor_checkpoint": str(actor_checkpoint)} if actor_checkpoint is not None else {}),
    }
    return {**summary, **get_backend_from_config(config).validate_config(config, common=summary)}


def build_batched_config(
    config: Any,
    *,
    config_path: str | Path,
    rlinf_root: str | Path,
    evaluate: bool,
) -> dict[str, Any]:
    from rlinf.config import validate_fsdp_cfg
    from enactive.training.rl.common.rlt_assets import feature_identity
    from enactive.training.rl.policies.rlt_batched import feature_compute_settings, identity_actor_config

    summary = validate_batched_config(config, config_path=config_path)
    result = deepcopy(config)
    if config["model"].get("config") is not None:
        result["model"]["config"] = _feature_model_selection(config["model"]["config"], config_path=config_path)
    if "initialization" in summary:
        result["model"]["initialization"] = summary["initialization"]
    original = {
        key: deepcopy(config[key])
        for key in ("actor", "rollout", "env", "runner", "algorithm", "weight_syncer", "cluster")
    }
    result["runner"]["only_eval"] = bool(evaluate)
    if "actor_checkpoint" in summary:
        result["runner"]["ckpt_path"] = summary["actor_checkpoint"]
    if evaluate:
        result["runner"]["task_type"] = "embodied_eval"
    if config.get("training", {}).get("output_dir"):
        result["runner"]["logger"]["log_path"] = str(Path(config["training"]["output_dir"]).expanduser().resolve())
    if config.get("training", {}).get("experiment_name"):
        result["runner"]["logger"]["experiment_name"] = config["training"]["experiment_name"]
    small = result["actor"]["model"]
    actor_cfg = identity_actor_config(OmegaConf.create(small))
    small.update(model_type="enactive_rlt_actor_critic", native_actor=actor_cfg)
    result["rollout"]["model"].update(model_type="enactive_rlt_actor_critic", native_actor=actor_cfg)
    native_feature = deepcopy(result["rollout"]["rlt_feature_model"])
    result["rollout"]["rlt_feature_model"] = {
        "model_type": "enactive_rlt_features",
        "model_path": str(Path(config["model"]["model_path"]).resolve()),
        # RLinf parses this dispatch hint before invoking our registered builder.
        # Selective loading ignores that hint and uses its explicit contract.
        "precision": native_feature["precision"]
        if "compute_contract" in summary
        else config["model"]["parameter_precision"],
        "is_lora": False,
        "compute_precision": config["model"]["compute_precision"],
        "parameter_precision": config["model"]["parameter_precision"],
        "z_dim": small["z_dim"],
        "proprio_dim": small["proprio_dim"],
        "action_dim": small["action_dim"],
        "num_action_chunks": small["num_action_chunks"],
        "num_steps": native_feature["num_steps"],
        **({"compute_contract": summary["compute_contract"]} if "compute_contract" in summary else {}),
        **feature_compute_settings(config["model"]),
        **({"model_config": summary["model_config"]} if "model_config" in summary else {}),
        **({"initialization": summary["initialization"]} if "initialization" in summary else {}),
    }
    validate_fsdp_cfg(OmegaConf.create(result["actor"]))
    feature = feature_identity(
        config["model"]["model_path"],
        compute_precision=summary["compute_precision"],
        parameter_precision=summary["parameter_precision"],
    )
    if "compute_contract" in summary:
        feature["compute_contract"] = summary["compute_contract"]
    feature.update(feature_compute_settings(config["model"]))
    if "model_config" in summary:
        feature["model_config"] = summary["model_config"]
    if "initialization" in summary:
        feature["initialization"] = summary["initialization"]
    contract = {
        "version": 1,
        "execution": "native_batched",
        "native_recipe": original,
        "feature": feature,
        "actor": actor_cfg,
        "replay": "original_critical_phase_dense_chunk",
        "initializer": "pinned_rlt_mlp_mapped_to_enactive_including_unused_logstd",
        "loss": "enactive_native_masked_all_dense_then_original_rlt",
        "feature_owner": "enactive.modeling.models",
        "policy_owner": "enactive.training.rl.policies.rlt_batched",
    }
    result.update(summary=summary, contract=contract, contract_digest=contract_digest(contract))
    if evaluate:
        from enactive.training.rl.rlinf.rlt_batched_checkpoint import validate_evaluation_checkpoint

        result["evaluation_checkpoint"] = validate_evaluation_checkpoint(result)
        result["summary"]["mode"] = "eval"
    return result
