"""Offline Stage 2 component fitting from complete demonstrations."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, default_collate

from enactive.core.checkpoint.publication import write_checkpoint_json
from enactive.modeling.components.rlt.objectives import offline_actor_critic_loss
from enactive.modeling.models.common.rlt_initialization import digest_payload, file_digest
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, feature_selection_identity
from enactive.training.rl.common.rlt_returns import complete_demonstration_returns
from enactive.training.rl.common.rlt_schedule import build_critic_lr_scheduler, resolve_actor_weight_schedule
from enactive.training.rl.rlt_bc_mc_config import (
    cache_critic_config, feature_input_contract, load_bc_mc_training, validate_cache_inputs,
)


class DemonstrationDataset(Dataset):
    def __init__(self, features: str | Path, gamma: float):
        self.features = RLTFeatureDataset(features, demonstrations=True)
        rewards, masks, terminal = [], [], []
        for row in self.features:
            rewards.append(row["demonstration"]["rewards"])
            masks.append(row["valid_mask"])
            terminal.append(row["demonstration"]["terminal"])
        entries = self.features.entries
        self.returns = complete_demonstration_returns(
            torch.stack(rewards), torch.stack(masks), torch.tensor(terminal),
            [row["episode_id"] for row in entries], [row["frame_index"] for row in entries], gamma,
        )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError(index)
        row = self.features[index]
        return {
            "obs": row["obs"],
            "valid_mask": row["valid_mask"],
            "actions": row["demonstration"]["actions"],
            "returns": self.returns[index],
        }


class BCMonteCarloModel(nn.Module):
    """Fit the Actor to demonstrated actions and both Q heads to fixed returns."""

    def __init__(self, policy, *, bc_weight: float, reference_dropout: float, critic_actor_ratio: int,
                 actor_weight_schedule: dict | None = None, actor_weight_schedule_mode: str = "episode",
                 mc_weight: float = 1.0):
        super().__init__()
        self.policy = policy
        self.bc_weight = bc_weight
        self.mc_weight = mc_weight
        self.actor_weight_schedule = actor_weight_schedule
        self.actor_weight_schedule_mode = actor_weight_schedule_mode
        self.reference_dropout = reference_dropout
        self.critic_actor_ratio = critic_actor_ratio

    def forward(self, obs, valid_mask, actions, returns, update_step=0):
        weight = self.bc_weight
        if self.actor_weight_schedule is not None:
            algorithm = {"actor_weight_schedule": self.actor_weight_schedule, "bc_weight": weight}
            weight = resolve_actor_weight_schedule(algorithm, update_step, mode=self.actor_weight_schedule_mode)["bc_weight"]
        return offline_actor_critic_loss(
            self.policy, obs=obs, valid_mask=valid_mask, actions=actions, returns=returns,
            bc_weight=weight, mc_weight=self.mc_weight,
            reference_dropout=self.reference_dropout if self.training else 0.0,
            train_actor=not self.training or update_step % self.critic_actor_ratio == 0,
        )


def train_bc_monte_carlo(
    config_path: str | Path, *, init: str | Path | None = None, features: str | Path | None = None,
    output_dir: str | Path | None = None, model_path: str | Path | None = None, dry_run: bool = False, repo: Path | None = None,
) -> dict:
    """Run the shared Trainer and publish an offline Actor–Critic experiment."""
    config = load_bc_mc_training(Path(config_path), init=init, features=features, output_dir=output_dir, model_path=model_path, repo=repo)
    algorithm, settings = config.algorithm, config.trainer
    root, ratio = config.output, config.critic_actor_ratio
    dataset = DemonstrationDataset(config.features, algorithm["gamma"])
    features = dataset.features.manifest
    validate_cache_inputs(features, config.expected_cache)
    objective = {"gamma": algorithm["gamma"], "bc_weight": algorithm["bc_weight"],
                 "reference_dropout": algorithm["reference_dropout_prob"]}
    if "actor_weight_schedule" in algorithm:
        objective["actor_weight_schedule"] = algorithm["actor_weight_schedule"]
    if "actor_weight_schedule_mode" in algorithm:
        objective["actor_weight_schedule_mode"] = algorithm["actor_weight_schedule_mode"]
    if config.model is not None:
        objective["mc_weight"] = algorithm["mc_weight"]
    training = {**settings, "critic_actor_ratio": ratio, "max_grad_norm": algorithm["clip_grad"],
                "actor_lr": algorithm["actor_lr"], "critic_lr": algorithm["critic_lr"]}
    if "critic_lr_schedule" in algorithm:
        training["critic_lr_schedule"] = algorithm["critic_lr_schedule"]
    contract = {
        "version": 1, "feature": features["feature"],
        "feature_cache_digest": features["digest"], "objective": objective,
        "training": training, "episode_ids": dataset.features.episode_ids, "chunks": len(dataset),
    }
    component_spec = None
    if config.model is not None:
        from enactive.modeling.components.rlt.config import bind_rlt_actor_critic_inputs

        inputs = feature_input_contract(features["actor_config"])
        component_spec = bind_rlt_actor_critic_inputs(config.model["rlt_head"], inputs, strict_inputs=True)
        contract.update(schema="enactive_rlt_actor_critic_component", version=2, model=config.model,
                        trainable_component="rlt_head", input_contract=inputs,
                        training_data_identity=feature_selection_identity(dataset.features))
    else:
        critic_settings = cache_critic_config(features, algorithm, config.expected_cache)
        contract.update(schema="enactive_rlt_bc_mc_experiment", actor_config=features["actor_config"],
                        critic_config=critic_settings)
    if dry_run:
        return {"features": str(config.features), "output_dir": str(root), **contract}

    from transformers import TrainingArguments, set_seed

    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer

    set_seed(settings["seed"])
    if component_spec is not None:
        from enactive.modeling.models.common.component_factory import build_component

        policy = build_component(component_spec)
    else:
        from enactive.training.rl.policies.rlt import RLTActorCritic

        policy = RLTActorCritic(features["actor_config"], **critic_settings)
    model = BCMonteCarloModel(
        policy, bc_weight=algorithm["bc_weight"], reference_dropout=algorithm["reference_dropout_prob"],
        critic_actor_ratio=ratio, actor_weight_schedule=algorithm.get("actor_weight_schedule"),
        actor_weight_schedule_mode=algorithm.get("actor_weight_schedule_mode", "episode"),
        mc_weight=algorithm.get("mc_weight", 1.0),
    )
    optimizer = torch.optim.Adam([
        {"params": policy.actor.parameters(), "lr": algorithm["actor_lr"]},
        {"params": policy.q_head.parameters(), "lr": algorithm["critic_lr"]},
    ])
    scheduler = None
    if "critic_lr_schedule" in algorithm:
        # The RLT validator has already converted any absolute floor using the Critic LR.
        scheduler = build_critic_lr_scheduler(optimizer, algorithm)
        if algorithm["critic_lr_schedule"]["type"] == "warmup_cosine":
            # Use the pinned Critic multiplier. Keep group zero (also logged by Trainer) at the Actor LR.
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lambda step: 1.0, scheduler.lr_lambdas[1]])
    arguments = TrainingArguments(
        output_dir=str(root), report_to=[], remove_unused_columns=False, save_strategy="no",
        save_safetensors=True, disable_tqdm=True, max_grad_norm=algorithm["clip_grad"], lr_scheduler_type="constant",
        ddp_find_unused_parameters=ratio > 1, **settings,
    )
    trainer = VLACoTrainer(
        model=model, args=arguments, train_dataset=dataset, data_collator=default_collate,
        optimizers=(optimizer, scheduler), forward_step_key="update_step",
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision="fp32", parameter_precision="fp32", optimizer_precision="fp32",
            reduction_precision="fp32", export_precision="fp32",
        ),
    )
    admission_error = [None]
    if trainer.is_world_process_zero():
        try:
            root.mkdir(parents=True, exist_ok=True)
            if any(root.iterdir()):
                raise ValueError("Offline Actor–Critic output must be empty")
            (root / "training_run.lock").touch(exist_ok=False)
            write_checkpoint_json(root / "experiment.json", contract)
        except (OSError, ValueError) as error:
            admission_error[0] = str(error)
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(admission_error, src=0)
    if admission_error[0] is not None:
        raise ValueError(admission_error[0])
    trainer.accelerator.wait_for_everyone()
    fitted = trainer.train()
    if not math.isfinite(fitted.training_loss):
        raise ValueError("Offline Actor–Critic fitting returned a nonfinite training loss")

    destination = root / "model"
    trainer.save_model(str(destination))
    trainer.accelerator.wait_for_everyone()
    steps = trainer.state.global_step
    result = {"output_dir": str(root), "component": str(destination), "critic_updates": steps,
              "actor_updates": (steps + ratio - 1) // ratio, "training_loss": fitted.training_loss}
    if trainer.is_world_process_zero():
        manifest = {
            **contract, "weights_sha256": file_digest(destination / "model.safetensors"), "result": result,
        }
        if config.model is not None:
            manifest["digest"] = digest_payload(manifest)
        write_checkpoint_json(destination / "component_manifest.json", manifest)
        write_checkpoint_json(root / "result.json", result)
    return result
