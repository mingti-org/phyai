"""Original synchronous batch pipeline with registered Enactive model owners.

No journal collection, custom update planner, or alternative environment loop
is used here. The dense mask adapts the native replay contract to our loss
boundary; it does not claim all commands happened before physical termination.
"""

import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
from enactive.training.rl.common.rlt_journal import atomic_torch_save
from enactive.training.rl.common.rlt_schedule import schedule_state
from enactive.training.rl.policies.rlt_batched import register_batched_rlt_models
from enactive.training.rl.rlinf.rlt_batched_checkpoint import checkpoint_evaluation_metadata, validate_evaluation_checkpoint


class NativeDenseChunkLoss(NativeRLTMaskedLoss):
    """Use original ManiSkill reward vectors and done semantics unchanged."""

    def _dense_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        horizon, dim = int(self.cfg.actor.model.num_action_chunks), int(self.cfg.actor.model.action_dim)
        rewards = batch["rewards"]
        if rewards.ndim != 2 or rewards.shape[1] != horizon:
            raise ValueError("Native dense replay requires one complete reward vector per chunk")
        if batch["actions"].shape != (len(rewards), horizon * dim):
            raise ValueError("Native dense replay requires complete flattened requested actions")
        if any(batch[key].shape != rewards.shape for key in ("dones", "terminations", "truncations")):
            raise ValueError("Native dense reward and terminal vectors must have identical shapes")
        inputs = batch.get("forward_inputs", {})
        if "valid_mask" in inputs:
            valid = inputs["valid_mask"]
            if valid.dtype != torch.bool or valid.shape != rewards.shape or not bool(valid.all()):
                raise ValueError("A partial execution-prefix mask is not native dense replay")
        return {**batch, "forward_inputs": {**inputs, "valid_mask": torch.ones_like(rewards, dtype=torch.bool)}}

    def forward_actor(self, batch: dict[str, Any]) -> Any:
        return super().forward_actor(self._dense_batch(batch))

    def forward_critic(self, batch: dict[str, Any]) -> Any:
        return super().forward_critic(self._dense_batch(batch))


class BatchedRLTActorWorker(NativeDenseChunkLoss, RLTACFSDPPolicy):
    """Actual Enactive loss/model, unchanged native replay and optimizer steps."""

    def __init__(self, cfg: Any) -> None:
        register_batched_rlt_models()
        super().__init__(cfg)

    def init_worker(self) -> None:
        super().init_worker()
        self.initialize_bc_target(self.device)
        self.bc_rehearsal_data = None
        self.last_schedule_metrics = {}

    def run_training(self) -> Any:
        metrics = super().run_training()
        self.last_schedule_metrics = {key: float(value) for key, value in metrics.items() if key.startswith("rlt/")}
        root = Path(self.cfg.runner.logger.log_path)
        root.mkdir(parents=True, exist_ok=True)
        record = {
            "update_step_after": int(self.update_step),
            "weight_version": int(self.get_rollout_sync_version()),
            "schedule": schedule_state(self),
            "metrics": {key: float(value) for key, value in metrics.items()},
        }
        with (root / f"native-schedule-rank-{self._rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        return metrics

    def save_checkpoint(self, save_base_path: str | Path, step: int) -> None:
        super().save_checkpoint(save_base_path, step)
        # Native checkpoints omit planner counters. Preserve them as evidence;
        # replay/physical simulator exact recovery is deliberately not admitted.
        evaluation = (
            checkpoint_evaluation_metadata(self.cfg, Path(save_base_path) / "model_state_dict/full_weights.pt")
            if self._rank == 0
            else None
        )
        atomic_torch_save(
            {
                "version": 1,
                "contract_digest": self.cfg.contract_digest,
                "update_step": int(self.update_step),
                "schedule": schedule_state(self),
                **({"evaluation": evaluation} if evaluation is not None else {}),
                "physical_environment_resume_supported": False,
            },
            Path(save_base_path) / f"enactive-schedule-rank-{self._rank}.pt",
        )


class BatchedRLTRolloutWorker(MultiStepRolloutWorker):
    """Register the Enactive builders in each Ray process before native setup."""

    def __init__(self, cfg: Any) -> None:
        register_batched_rlt_models()
        super().__init__(cfg)

    def init_worker(self) -> None:
        evaluation = validate_evaluation_checkpoint(self.cfg) if self.cfg.runner.get("only_eval", False) else None
        super().init_worker()
        if evaluation is not None:
            # Native standalone evaluation starts version=0. Preserve the saved
            # learner count so the original critical-phase/readiness gate applies.
            self.version = evaluation["update_step"]
            self.hf_model.eval().requires_grad_(False)
            root = Path(self.cfg.runner.logger.log_path)
            root.mkdir(parents=True, exist_ok=True)
            (root / f"evaluation-checkpoint-rank-{self._rank}.json").write_text(json.dumps(evaluation, indent=2) + "\n")

    def _predict_rollout_actions(self, *args, **kwargs):
        actions, result = super()._predict_rollout_actions(*args, **kwargs)
        if self.cfg.runner.get("only_eval", False):
            switched = result["forward_inputs"]["actor_switch"].bool()
            actor = int(switched.sum())
            record = {"version": int(self.version), "actor_chunks": actor, "reference_chunks": switched.numel() - actor}
            root = Path(self.cfg.runner.logger.log_path)
            with (root / f"evaluation-route-rank-{self._rank}.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return actions, result


def run_batched_rlt(cfg: Any) -> None:
    only_eval = bool(cfg.runner.get("only_eval", False))
    if only_eval:
        validate_evaluation_checkpoint(cfg)

    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from enactive.training.rl.backends import get_backend_from_config

    register_batched_rlt_models()
    cfg = validate_cfg(cfg)
    backend = get_backend_from_config(OmegaConf.to_container(cfg, resolve=True))
    backend.validate_rlinf_config(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    if not only_eval:
        actor = BatchedRLTActorWorker.create_group(cfg).launch(
            cluster, name=cfg.actor.group_name, placement_strategy=placement.get_strategy("actor")
        )
    rollout = BatchedRLTRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout")
    )
    env = (
        backend.env_worker_class()
        .create_group(cfg)
        .launch(cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
    )
    if only_eval:
        from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner

        runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
    else:
        runner = EmbodiedRunner(cfg=cfg, actor=actor, rollout=rollout, env=env, reward=None)
    runner.init_workers()
    runner.run()
