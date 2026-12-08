"""Translate native RLT configuration to the pinned RLinf worker interfaces."""

from pathlib import Path

from omegaconf import OmegaConf

from enactive.training.rl.common.rlt_journal import PAIRED_TERMINAL_EVIDENCE, EpisodeJournal, contract_digest


def complete_worker_config(value, *, rlinf_root):
    from rlinf.config import validate_fsdp_cfg
    from enactive.training.rl.algorithms.rlt_config import (
        validate_bc_prediction,
        validate_bc_rehearsal,
        validate_bc_target,
        validate_online_schedule,
        validate_rlinf_schedule,
    )
    from enactive.training.rl.common.rlt_replay import REPLAY_SEMANTICS
    from enactive.training.rl.common.rlt_schedule import (
        critic_lr_optim_fields,
        validate_actor_weight_schedule,
        validate_critic_lr_schedule,
    )

    result = OmegaConf.create(value)
    algorithm = result.algorithm
    critic_normalization = algorithm.get("critic_input_normalization", "none")
    if type(critic_normalization) is not str or critic_normalization not in {"none", "actor_stats_v1"}:
        raise ValueError("algorithm.critic_input_normalization must be none or actor_stats_v1")
    from enactive.training.rl.common.source_config import reject_retired_fields
    from enactive.training.rl.common.rlt_model_config import bind_episode_model

    reject_retired_fields(algorithm, "algorithm", {
        key: "RLT structure belongs to the complete Model rlt_head declaration."
        for key in ("action_std", "output_activation", "critic_input_projection", "action_encoding")
    })
    selected = OmegaConf.to_container(result.model.config.model, resolve=True)
    inputs = OmegaConf.to_container(result.summary, resolve=True)
    head_component = bind_episode_model(selected, inputs)
    if head_component != inputs["head_component"]:
        raise ValueError("Model rlt_head differs from the validated learner component")
    if head_component["critic_input_projection"] is not None and critic_normalization != "none":
        raise ValueError("Model rlt_head.critic.input_projection conflicts with critic_input_normalization=actor_stats_v1")
    critic_lr_schedule = validate_critic_lr_schedule(algorithm)
    if critic_lr_schedule is None:
        algorithm.pop("critic_lr_schedule", None)
    else:
        algorithm.critic_lr_schedule = critic_lr_schedule
    # Canonical absence preserves existing default-mode snapshot contract digests.
    if critic_normalization == "none":
        algorithm.pop("critic_input_normalization", None)
    training = result.training
    native_schedule = validate_rlinf_schedule(training, algorithm)
    actor_weight_schedule = None if native_schedule else validate_actor_weight_schedule(algorithm, training)

    if validate_bc_prediction(algorithm) == "sampled":
        algorithm.pop("bc_prediction_source", None)
    bc_target = validate_bc_target(algorithm, training)
    if bc_target == "reference":
        algorithm.pop("bc_target_source", None)
    rehearsal = validate_bc_rehearsal(algorithm, training)
    if not rehearsal:
        algorithm.pop("bc_rehearsal_fraction", None)
    summary = result.summary
    actor_config = head_component["actor_config"]
    fsdp = OmegaConf.load(Path(rlinf_root) / "examples/embodiment/config/hybrid_engines/fsdp.yaml")
    fsdp.sharding_strategy = "no_shard"
    fsdp.use_orig_params = False
    optim = {
        "lr": float(algorithm.lr),
        "clip_grad": float(algorithm.clip_grad),
        "lr_scheduler": "torch_constant",
        "total_training_steps": 1000000,
        "warmup_steps": 0,
        "weight_decay": 0.0,
    }
    batch = summary.batch_size
    result.actor = {
        "group_name": "RLTActor",
        "training_backend": "fsdp",
        "global_batch_size": batch,
        "micro_batch_size": batch,
        "seed": int(training.get("seed", 1234)),
        "enable_offload": False,
        "model": {
            "model_type": "rlt_mlp_policy",
            "precision": "fp32",
            "is_lora": False,
            "action_dim": int(summary.action_dim),
            "num_action_chunks": int(summary.chunk_size),
            "native_actor": actor_config,
            "head_component": head_component,
        },
        "optim": {**optim, "lr": float(algorithm.get("actor_lr", algorithm.lr))},
        "critic_optim": {
            **optim, **critic_lr_optim_fields(algorithm), "lr": float(algorithm.get("critic_lr", algorithm.lr)),
        },
        "fsdp_config": fsdp,
    }
    validate_fsdp_cfg(result.actor)
    algorithm.update_epoch = native_schedule["update_epoch"] if native_schedule else summary.updates_per_episode
    algorithm.critic_actor_ratio = summary.critic_actor_ratio
    algorithm.train_actor_steps = 1
    algorithm.target_update_freq = 1
    algorithm.target_update_type = "all"
    algorithm.q_head_type = "default"
    algorithm.bootstrap_type = "standard"
    algorithm.backup_entropy = False
    algorithm.entropy_tuning = {"alpha_type": "fixed_alpha", "initial_alpha": 0.0}
    ramp, warmup, cap, minimum = validate_online_schedule(training)
    if native_schedule:
        algorithm.rlt_schedule = native_schedule["schedule"]
        algorithm.actor_weight_schedule = native_schedule["weights"]
    elif actor_weight_schedule is not None:
        algorithm.actor_weight_schedule = actor_weight_schedule
        # Record the rates actually used, including rates inherited from the shared optimizer setting.
        algorithm.actor_lr = result.actor.optim.lr
        algorithm.critic_lr = result.actor.critic_optim.lr
    elif ramp or warmup:
        algorithm.actor_weight_schedule = {
            "enable": True,
            "warmup_updates": warmup,
            "ramp_updates": ramp,
            "warmup_bc_weight": float(algorithm.bc_weight),
            "online_bc_weight": float(algorithm.bc_weight),
            "warmup_q_weight": 0.0,
            "online_q_weight": float(algorithm.q_weight),
        }
    algorithm.replay_buffer = {
        "enable_cache": True,
        "cache_size": native_schedule["capacity"] if native_schedule else summary.replay_episodes,
        "sample_window_size": native_schedule["capacity"] if native_schedule else summary.replay_episodes,
        "min_buffer_size": 1 if native_schedule else minimum,
        "auto_save": False,
    }
    result.weight_syncer = {
        "type": "bucket",
        "bucket": {"bucket_size": 16777216, "bucket_dtype": "float32", "bucket_device": "cpu", "load_instant": True},
    }
    result.runner.weight_sync_interval = 1
    result.runner.use_training_pipeline = False
    result.runner.max_epochs = 1000000
    result.runner.max_steps = -1
    result.runner.val_check_interval = -1
    result.runner.save_interval = -1
    result.runner.resume_dir = None
    result.runner.ckpt_path = None
    training.seed = int(training.get("seed", 1234))
    training.save_video = bool(training.get("save_video", True))
    journal = training.get("journal_dir")
    saved = _resume_snapshot(training.resume_dir) if training.get("resume_dir") else None
    if not journal and saved is not None:
        journal = saved.get("journal_dir")
        if not journal:
            raise ValueError("Resume snapshot is missing its durable episode journal path")
    training.journal_dir = str(Path(journal or Path(result.runner.logger.log_path) / "episode_journal").resolve())
    for side in ("train", "eval"):
        env = result.env[side]
        env.rollout_mode = result.rollout.mode
    from enactive.training.rl.common.rlt_assets import feature_execution_identity

    feature = inputs.get("feature_identity") or feature_execution_identity(result.model.model_path, summary)
    from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization

    initialization = training.get("actor_init_dir")
    artifact = None
    if training.get("require_actor_init", False) and not initialization:
        raise ValueError("A validated offline actor initialization is required")
    if initialization:
        path = str(Path(initialization).expanduser().resolve())
        artifact = validate_actor_initialization(path, feature=feature, actor_config=actor_config)
        if "input_normalization" in artifact["actor_config"]:
            actor_config["input_normalization"] = artifact["actor_config"]["input_normalization"]
            result.actor.model.native_actor = actor_config
            result.actor.model.head_component = head_component
        training.actor_init_dir = path
        training.actor_init_digest = artifact["digest"]
    if critic_normalization == "actor_stats_v1" and (
        not artifact or not actor_config.get("input_normalization", False)
    ):
        raise ValueError(
            "critic_input_normalization=actor_stats_v1 requires a validated calibrated actor initialization"
        )
    snapshot_algorithm = OmegaConf.to_container(algorithm, resolve=True)
    contract = {
        "version": 5,
        "critic_action": summary.get("critic_action", "requested_normalized"),
        "feature": feature,
        "actor": actor_config,
        "model": selected,
        "head_component": head_component,
        "batch_size": summary.batch_size,
        "algorithm": snapshot_algorithm,
        "robot": OmegaConf.to_container(result.env.train.contract_identity, resolve=True),
        "environment": OmegaConf.to_container(result.env.train.episode_contract, resolve=True),
        "replay_semantics": summary.get("replay_semantics", REPLAY_SEMANTICS),
    }
    if contract["replay_semantics"] != REPLAY_SEMANTICS:
        from enactive.training.rl.common.rlt_arx_replay import validate_arx_replay_contract

        validate_arx_replay_contract(contract)
    if result.env.train.episode_contract.get("terminal_semantics") == PAIRED_TERMINAL_EVIDENCE:
        contract["terminal_semantics"] = PAIRED_TERMINAL_EVIDENCE
    if result.env.train.episode_contract.get("phased_replay") is not None:
        contract["phased_replay"] = OmegaConf.to_container(
            result.env.train.episode_contract.phased_replay, resolve=True,
        )
    if summary.get("human_critic") is not None:
        contract["human_critic"] = OmegaConf.to_container(summary.human_critic, resolve=True)
    if native_schedule:
        contract["training_schedule"] = "rlinf_sync_chunks_v1"
        contract["replay_layout"] = "one_requested_chunk_per_trajectory"
    if summary.get("vla_warmup") is not None:
        warmup_contract = OmegaConf.to_container(summary.vla_warmup, resolve=True)
        training.vla_warmup = warmup_contract
        result.env.train.vla_warmup = warmup_contract
        result.env.eval.vla_warmup = warmup_contract
        contract["training_schedule"] = warmup_contract["schema"]
        contract["vla_warmup"] = warmup_contract
    if summary.get("utd_ratio") is not None:
        training.utd_ratio = float(summary.utd_ratio)
        contract["utd_ratio"] = training.utd_ratio
    if initialization:
        contract["initialization"] = training.actor_init_digest
    if training.get("component_init_dir"):
        training.component_init_dir = str(Path(training.component_init_dir).expanduser().resolve())
        training.component_init_digest = inputs["component_init_digest"]
        contract["component_initialization"] = training.component_init_digest
    elif saved is not None and "component_initialization" in saved.get("contract_payload", {}):
        contract["component_initialization"] = saved["contract_payload"]["component_initialization"]
    if bc_target == "initial_actor":
        contract["bc_target"] = {"source": bc_target, "initialization": training.actor_init_digest}
    if rehearsal:
        from enactive.training.rl.common.rlt_offline_data import rehearsal_dataset

        training.bc_rehearsal_cache = str(Path(training.bc_rehearsal_cache).expanduser().resolve())
        _, identity = rehearsal_dataset(training.bc_rehearsal_cache, artifact)
        training.bc_rehearsal_identity = identity
        contract["bc_rehearsal"] = identity
    if training.get("actor_execution_guard"):
        contract["actor_execution_guard"] = OmegaConf.to_container(training.actor_execution_guard, resolve=True)
    if any(
        k in training
        for k in (
            "online_ramp_updates",
            "online_q_warmup_updates",
            "online_exploration_max_scale",
            "min_replay_episodes",
        )
    ):
        contract["online_schedule"] = {"warmup": warmup, "ramp": ramp, "cap": cap, "minimum": minimum}
    if training.get("replay_import"):
        from enactive.training.rl.common.rlt_import import prepare_replay_import

        imported = prepare_replay_import(OmegaConf.to_container(training.replay_import, resolve=True), contract)
        training.replay_import_manifest = imported
        contract["replay_import_digest"] = imported["digest"]
    if training.get("candidate_guard"):
        from enactive.training.rl.common.rlt_guard import guard_datasets, validate_guard_training_roles

        validate_guard_training_roles(
            OmegaConf.to_container(training.candidate_guard, resolve=True),
            initialization=artifact,
            replay_import=training.get("replay_import_manifest"),
        )
        _, digest = guard_datasets(OmegaConf.to_container(training.candidate_guard, resolve=True), contract)
        training.candidate_guard_digest = digest
        contract["candidate_guard_digest"] = digest
    if training.get("actor_update_bound"):
        from enactive.training.rl.common.rlt_update_bound import update_bound_anchors

        _, digest = update_bound_anchors(
            OmegaConf.to_container(training.actor_update_bound, resolve=True),
            contract,
            OmegaConf.to_container(training.candidate_guard, resolve=True),
        )
        training.actor_update_bound_digest = digest
        contract["actor_update_bound_digest"] = digest
    result.contract_digest = contract_digest(contract)
    result.contract = contract
    result.accepted_contracts = resume_contracts(contract, training, saved=saved)
    if training.get("resume_dir"):
        EpisodeJournal(training.journal_dir, create=False)
    tracking = dict(training.get("wandb") or {})
    if tracking.get("enabled", False) and not str(tracking.get("project", "")).strip():
        raise ValueError("training.wandb.project must be explicit when enabled")
    return OmegaConf.to_container(result, resolve=True)


def _resume_snapshot(directory: str | Path) -> dict:
    import torch

    path = Path(directory)
    if not (path / "complete").is_file():
        raise ValueError("Cannot resume an incomplete snapshot")
    saved = torch.load(path / "runner.pt", map_location="cpu", weights_only=False)
    if "contract_payload" in saved and contract_digest(saved["contract_payload"]) != saved["contract"]:
        raise ValueError("Resume configuration does not match the snapshot contract")
    return saved


def resume_contracts(contract, training, *, saved: dict | None = None):
    """Compare effective optimizer rates and permit an explicit update-count change."""
    from copy import deepcopy

    current = contract_digest(contract)
    accepted = [current]
    resume = training.get("resume_dir")
    if not resume:
        return accepted
    if saved is None:
        saved = _resume_snapshot(resume)
    old_digest = saved["contract"]
    compatible = sorted(set(accepted + [old_digest] + list(saved.get("accepted_contracts", []))))
    if old_digest == current:
        return compatible
    old = saved.get("contract_payload")
    if old is None:
        raise ValueError("Resume configuration does not match the snapshot contract")
    before, after = deepcopy(old), deepcopy(contract)
    for payload in (before, after):
        algorithm = payload["algorithm"]
        for key in ("actor_lr", "critic_lr"):
            if key in algorithm and algorithm[key] == algorithm.get("lr"):
                del algorithm[key]
    if before == after:
        return compatible
    if contract.get("training_schedule") or old.get("training_schedule"):
        raise ValueError("RLinf schedule resume requires the exact scheduling/replay contract")
    if not training.get("resume_allow_schedule_change", False):
        raise ValueError("Contract differs; explicitly enable resume_allow_schedule_change for update-count changes")
    before["algorithm"].pop("update_epoch", None)
    after["algorithm"].pop("update_epoch", None)
    if before != after:
        raise ValueError("Only updates_per_episode may change; assets/actions/algorithm must match")
    return compatible
