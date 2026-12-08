"""Three RLinf workers with Enactive model and operator episode contracts."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
from omegaconf import OmegaConf
import torch
from rlinf.scheduler import Worker
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.runtime.inference.common.precision import InferencePrecision
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
from enactive.training.rl.common.rlt_journal import (
    PAIRED_TERMINAL_EVIDENCE,
    EpisodeJournal,
    atomic_torch_save,
    matches_terminal_receipt,
)
from enactive.training.rl.common.rlt_replay import (
    REPLAY_SEMANTICS,
    eligible_replay_rows,
    episode_trajectory,
    uses_executed_windows,
)
from enactive.modeling.models.common.rlt_initialization import load_actor_initialization
from enactive.training.rl.policies.rlt import RLTActorCritic
from enactive.training.rl.common.rlt_schedule import (
    episode_update_budget,
    restore_schedule_state,
    schedule_state,
    schedule_enabled,
    scheduled_source,
    validate_schedule_state,
)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if isinstance(device, int) or str(device).startswith("cuda") else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def seed_worker(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _read_admitted_component(cfg):
    from enactive.modeling.models.common.rlt_initialization import read_actor_critic_initialization

    contract = OmegaConf.to_container(cfg.contract, resolve=True)
    policy, manifest = read_actor_critic_initialization(
        cfg.training.component_init_dir, feature=contract["feature"], model=contract["model"],
        head_component=contract["head_component"],
    )
    if manifest["digest"] != cfg.training.component_init_digest:
        raise ValueError("Actor-Critic component initialization changed after launch validation")
    return policy, manifest


@contextmanager
def _clip_active_optimizer_gradients(model, optimizers):
    """Keep upstream FSDP clipping scoped to the optimizer being updated."""
    original_clip = model.clip_grad_norm_
    missing = object()
    instance_clip = vars(model).get("clip_grad_norm_", missing)
    phases = iter(optimizers)

    def clip(*args, **kwargs):
        optimizer = next(phases)
        active = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        for parameter in model.parameters():
            if id(parameter) not in active:
                parameter.grad = None
        return original_clip(*args, **kwargs)

    model.zero_grad(set_to_none=True)
    model.clip_grad_norm_ = clip
    try:
        yield
    finally:
        if instance_clip is missing:
            del model.clip_grad_norm_
        else:
            model.clip_grad_norm_ = instance_clip
        model.zero_grad(set_to_none=True)


class EnactiveRLTActorWorker(NativeRLTMaskedLoss, RLTACFSDPPolicy):
    """Use the official FSDP RLT optimizer/update/synchronization machinery."""

    def setup_model_and_optimizer(self, initialize_target: bool = False) -> None:
        super().setup_model_and_optimizer(initialize_target=initialize_target)
        from enactive.training.rl.common.rlt_update_bound import initialize_adam_state

        for optimizer in (self.optimizer, self.qf_optimizer):
            initialize_adam_state(optimizer)

    async def heartbeat(self):
        return {"contract": self.cfg.contract_digest}

    def init_worker(self):
        seed_worker(int(self.cfg.training.seed))
        super().init_worker()
        self.ingested = set()
        self.pending_updates = False
        self.last_schedule_metrics = {}
        self.replay_seeded = False
        from enactive.training.rl.common.rlt_tracking import RLTTracking

        self.tracking = RLTTracking(self.cfg)
        self.training_paused = False
        self.candidate_pending = False
        self.accepted_version = int(self.update_step)
        self.accepted_actor = None
        self.guard_baseline = None
        self.last_admission = None
        self.initialize_bc_target(self.device)
        self.bc_rehearsal_data = None
        if self.cfg.algorithm.get("bc_rehearsal_fraction", 0):
            from enactive.training.rl.common.rlt_offline_data import rehearsal_dataset, collate_features
            from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization

            data, identity = rehearsal_dataset(
                self.cfg.training.bc_rehearsal_cache, validate_actor_initialization(self.cfg.training.actor_init_dir)
            )
            if identity != OmegaConf.to_container(self.cfg.training.bc_rehearsal_identity, resolve=True):
                raise ValueError("BC rehearsal inputs changed after launch validation")
            self.bc_rehearsal_data = collate_features([data[index] for index in range(len(data))])
        self.update_bound = None
        if self.cfg.training.get("candidate_guard"):
            from enactive.training.rl.common.rlt_guard import guard_datasets, evaluate_guard

            self.guard_data, digest = guard_datasets(
                OmegaConf.to_container(self.cfg.training.candidate_guard, resolve=True),
                OmegaConf.to_container(self.cfg.contract, resolve=True),
            )
            if digest != self.cfg.training.candidate_guard_digest:
                raise ValueError("Guard observations changed after launch validation")
            if not (self.cfg.training.get("resume_dir") and self.cfg.contract.get("component_initialization")):
                self.accepted_actor = {k: v.detach().cpu().clone() for k, v in self._candidate_actor_state().items()}
                actor = self._cpu_candidate_actor()
                self.guard_baseline = evaluate_guard(actor, self.guard_data, self.cfg.training.candidate_guard)
                if not self.guard_baseline["passed"]:
                    raise ValueError("Initial actor does not pass candidate guard")
        if self.cfg.training.get("actor_update_bound"):
            from enactive.training.rl.common.rlt_update_bound import RLTUpdateBound, update_bound_anchors

            if self._world_size != 1:
                raise ValueError("Physical update bounds require the validated single-rank RLT recipe")
            spec = OmegaConf.to_container(self.cfg.training.actor_update_bound, resolve=True)
            anchors, digest = update_bound_anchors(
                spec,
                OmegaConf.to_container(self.cfg.contract, resolve=True),
                OmegaConf.to_container(self.cfg.training.candidate_guard, resolve=True),
            )
            if digest != self.cfg.training.actor_update_bound_digest:
                raise ValueError("Update-bound training anchors changed after launch validation")
            self.update_bound = RLTUpdateBound(
                self._cpu_candidate_actor(), anchors, spec, apply_actor_state=self._apply_bounded_actor_state
            )
            self._bound_batches = []
            # Hooks surround the upstream Adam step, before its scheduler/target EMA.
            self._bound_hooks = [
                self.optimizer.register_step_pre_hook(self._before_bounded_step),
                self.optimizer.register_step_post_hook(self._after_bounded_step),
            ]
        if self.cfg.training.get("replay_import_manifest"):
            from enactive.training.rl.common.rlt_import import imported_episodes

            manifest = OmegaConf.to_container(self.cfg.training.replay_import_manifest, resolve=True)
            for entry, (_, metadata, rows) in zip(manifest["episodes"], imported_episodes(manifest), strict=True):
                directory = Path(manifest["journal_dir"]) / entry["id"]
                self._add_episode_to_replay(self._stride_windows(rows, directory), metadata["policy_version"])
                # Imported trajectories seed replay without consuming this run's episode budget.
        # Only the lightweight actor and its buffers are synchronized.
        self.param_names_need_sync = list(self.get_rollout_state_dict())

    def model_provider_func(self):
        contract = getattr(self.cfg, "contract", {})
        actor_config = OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True)
        spec = OmegaConf.to_container(self.cfg.actor.model.head_component, resolve=True)
        selected = OmegaConf.to_container(self.cfg.model.config.model, resolve=True)
        if contract.get("model") != selected:
            raise ValueError("Complete Model configuration differs from the learner contract")
        if contract.get("actor") is not None and contract["actor"] != actor_config:
            raise ValueError("Actor model configuration differs from the learner contract")
        if contract.get("head_component") != spec or spec["actor_config"] != actor_config:
            raise ValueError("Model rlt_head component differs from the learner contract")
        model = RLTActorCritic.from_component_spec(
            spec,
            critic_mask_execution=uses_executed_windows(contract.get("replay_semantics", REPLAY_SEMANTICS)),
        )
        initialization = self.cfg.training.get("actor_init_dir")
        if initialization:
            # Before distributed wrapping/optimizer creation; Q starts from scratch.
            value = load_actor_initialization(model.actor, initialization)
            if value["digest"] != self.cfg.training.actor_init_digest:
                raise ValueError("Actor initialization changed after launch validation")
        elif self.cfg.training.get("component_init_dir") and not self.cfg.training.get("resume_dir"):
            component, _ = _read_admitted_component(self.cfg)
            model.load_state_dict(component.state_dict(), strict=True)
        model.configure_critic_input_normalization(
            self.cfg.algorithm.get("critic_input_normalization", "none"),
            initialize=not bool(self.cfg.training.get("resume_dir")),
        )
        return model

    def get_rollout_state_dict(self):
        if getattr(self, "accepted_actor", None) is not None:
            return {k: v.to(self.device) for k, v in self.accepted_actor.items()}
        return self._candidate_actor_state()

    def get_rollout_sync_version(self):
        return self.accepted_version if self.cfg.training.get("candidate_guard") else self.update_step

    def _add_episode_to_replay(self, rows, policy_version):
        scheduled = getattr(self, "use_rlt_schedule", False)
        contract = getattr(self.cfg, "contract", None)
        replay_contract = None
        if contract is not None and uses_executed_windows(contract.get("replay_semantics", REPLAY_SEMANTICS)):
            replay_contract = OmegaConf.to_container(contract, resolve=True)
        # Upstream's window counts trajectories. One complete requested chunk
        # per trajectory makes capacity and warmup refer to chunks, not episodes.
        groups = ([row] for row in rows) if scheduled else [rows]
        trajectories = [
            episode_trajectory(
                group,
                chunk_size=int(self.cfg.summary.chunk_size),
                action_dim=int(self.cfg.summary.action_dim),
                policy_version=policy_version,
                contract=replay_contract,
            )
            for group in groups
        ]
        if scheduled:
            for trajectory in trajectories:
                # Upstream scheduling counts completed timeouts as episodes too.
                # The TD target still uses the unchanged explicit bootstrap mask.
                trajectory.dones = trajectory.terminations | trajectory.truncations
        self.replay_buffer.add_trajectories(trajectories)
        if scheduled:
            added = sum(self._trajectory_transition_count(item) for item in trajectories)
            completed = sum(self._trajectory_completed_episodes(item) for item in trajectories)
            self._update_rollout_ingest_counters(added, completed)
            self._last_replay_metrics = self._transition_replay_metrics(trajectories)

    def _stride_windows(self, rows, directory):
        contract = getattr(self.cfg, "contract", {})
        phases = contract.get("phased_replay")
        if not rows or not phases or phases["replay_stride"] <= 1:
            return rows
        from enactive.modeling.models.common.rlt_action import RLTActionEncoding
        from enactive.training.rl.common.rlt_stride_replay import expand_stride_rows

        encoding = RLTActionEncoding(
            int(self.cfg.summary.action_dim), OmegaConf.to_container(contract.actor.action_encoding, resolve=True),
        )
        return expand_stride_rows(
            rows, directory, stride=int(phases["replay_stride"]), chunk=int(self.cfg.summary.chunk_size),
            encoding=encoding,
        )

    def ingest_episode(self, episode_id):
        if episode_id in self.ingested:
            return False
        training = self.cfg.training
        journal = EpisodeJournal(training.journal_dir, create=not training.get("resume_dir"))
        if self.cfg.training.get("candidate_guard"):
            from enactive.training.rl.common.rlt_guard import validate_journal_training_role

            validate_journal_training_role(self.cfg.training.candidate_guard, journal.root, episode_id)
        metadata, rows, label = journal.read(episode_id)
        if metadata["contract"] not in self.cfg.accepted_contracts:
            raise ValueError("Episode journal belongs to a different action/asset contract")
        if self.pending_updates:
            raise RuntimeError("Complete pending episode updates before ingesting another")
        contract = getattr(self.cfg, "contract", {})
        rows = eligible_replay_rows(rows, contract, action_dim=int(self.cfg.summary.action_dim))
        if rows:
            self._add_episode_to_replay(self._stride_windows(rows, journal.root / episode_id), metadata["policy_version"])
        if rows or getattr(self, "use_rlt_schedule", False):
            self.pending_updates = self.cfg.rollout.mode == "train" and not self.cfg.runner.only_eval
        self.ingested.add(episode_id)
        return bool(rows)

    def run_training(self):
        if not self.pending_updates:
            return self.status()
        if self.training_paused:
            self.pending_updates = False
            return self.status()
        if self.candidate_pending:
            raise RuntimeError("Admit or reject the saved candidate before further updates")
        planned = int(self.cfg.algorithm.get("update_epoch", 1))
        if not getattr(self, "use_rlt_schedule", False):
            planned = self._episode_update_budget(planned)
        if planned <= 0:
            self.pending_updates = False
            return self.status()
        before = int(self.update_step)
        if getattr(self, "update_bound", None) is not None and self.update_bound.spec.get("direction_projection"):
            from enactive.training.rl.common.rlt_replay import replay_bound_observations

            self.update_bound.replay_anchors = replay_bound_observations(self.replay_buffer)
        if planned == self.cfg.algorithm.get("update_epoch", 1):
            metrics = super().run_training()
        else:
            original = self.cfg.algorithm.update_epoch
            try:
                self.cfg.algorithm.update_epoch = planned
                metrics = super().run_training()
            finally:
                self.cfg.algorithm.update_epoch = original
        if getattr(self, "use_rlt_schedule", False):
            self.last_schedule_metrics = cpu_tree(metrics)
            self.tracking.schedule(self.last_schedule_metrics, critic_updates=int(self.update_step))
        self.pending_updates = False
        self.candidate_pending = bool(self.cfg.training.get("candidate_guard")) and int(self.update_step) > before
        return {**self.status(), "losses": cpu_tree(metrics)}

    def _episode_update_budget(self, planned):
        training = self.cfg.training
        wait = int(self.replay_buffer.size) < int(training.get("min_replay_episodes", 1))
        warmup = training.get("vla_warmup")
        utd = training.get("utd_ratio")
        if warmup is None and utd is None:
            return 0 if wait else planned
        samples = self._sampling_chunk_count(int(self.cfg.algorithm.replay_buffer.sample_window_size))
        if warmup is not None and samples >= warmup["min_replay_records"]:
            self.replay_seeded = True
        return episode_update_budget(
            wait_for_samples=wait,
            critic_updates=int(self.update_step),
            sampling_chunk_samples=samples,
            update_epoch=planned,
            critic_actor_ratio=int(self.critic_actor_ratio),
            vla_warmup=warmup,
            utd_ratio=utd,
            replay_seeded=getattr(self, "replay_seeded", False),
        )

    def update_one_epoch(self, train_actor=True):
        self._bound_batches = []
        # RLinf clips the whole model after each optimizer's backward pass.
        # Actor and Q gradients must not contaminate one another's norm, and
        # completed updates must not retain gradients absent from checkpoints.
        with _clip_active_optimizer_gradients(self.model, (self.qf_optimizer, self.optimizer)):
            metrics = super().update_one_epoch(train_actor=train_actor)
        if getattr(self, "update_bound", None) is not None and self._bound_batches:
            metrics.update({f"actor/update_bound/{k}": v for k, v in self.update_bound.last.items()})
            metrics["actor/update_bound/applied_updates"] = self.update_bound.applied
            metrics["actor/update_bound/rejected_updates"] = self.update_bound.rejected
        if "online_exploration_max_scale" in self.cfg.training:
            from enactive.training.rl.algorithms.rlt_config import exploration_scale

            metrics["sampling/exploration_scale"] = exploration_scale(self.cfg.training, self.update_step)
        self.tracking.update(
            metrics, critic_updates=int(self.update_step) + 1, actor_updates=self._actor_updates(int(self.update_step) + 1)
        )
        return metrics

    def _candidate_actor_state(self):
        state = self.get_model_state_dict(cpu_offload=False, full_state_dict=True)
        return {key.removeprefix("actor."): value for key, value in state.items() if key.startswith("actor.")}

    def _cpu_candidate_actor(self):
        # CPU construction must not consume learner sampling RNG.
        with torch.random.fork_rng(devices=[]):
            actor = RLTActor(**OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True))
        actor.load_state_dict(cpu_tree(self._candidate_actor_state()), strict=True)
        return actor.eval()

    def sync_report(self):
        from enactive.training.rl.common.rlt_assets import actor_sync_report

        return actor_sync_report(
            OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True),
            self.get_rollout_state_dict(),
            self.get_rollout_sync_version(),
        )

    def admit_candidate(self):
        if not self.candidate_pending:
            return self.last_admission
        from enactive.training.rl.common.rlt_guard import evaluate_guard, write_guard_report

        report = evaluate_guard(
            self._cpu_candidate_actor(), self.guard_data, self.cfg.training.candidate_guard, self.guard_baseline
        )
        if getattr(self, "update_bound", None) is not None:
            report["update_bound"] = {
                "passed": not self.update_bound.exhausted,
                "applied_updates": self.update_bound.applied,
                "rejected_updates": self.update_bound.rejected,
                "minimum_scale": self.update_bound.minimum_scale,
                "projected_updates": getattr(self.update_bound, "projected_updates", 0),
            }
            report["passed"] = report["passed"] and report["update_bound"]["passed"]
        report.update(
            candidate_version=int(self.update_step),
            previous_accepted_version=self.accepted_version,
            contract=self.cfg.contract_digest,
            guard_digest=self.cfg.training.candidate_guard_digest,
        )
        write_guard_report(
            Path(self.cfg.runner.logger.log_path) / "admission" / f"candidate-{self.update_step:08d}.json", report
        )
        if report["passed"]:
            self.accepted_actor = {k: v.detach().cpu().clone() for k, v in self._candidate_actor_state().items()}
            self.accepted_version = int(self.update_step)
        else:
            self.training_paused = True
        self.candidate_pending = False
        self.last_admission = report
        self.tracking.admission(report, self.status())
        return report

    def validate_replay_round(self, directory):
        """Diagnostic CLI only: exercise the same update/save/admission path."""
        if self.training_paused:
            return {"status": self.status(), "admission": self.last_admission}
        self.pending_updates = True
        self.run_training()
        directory = Path(directory)
        self.save_state(directory / "candidate")
        report = self.admit_candidate()
        self.save_state(directory / "decided")
        (directory / "complete").write_text("rlt-update-validation-v1\n")
        return {"status": self.status(), "admission": report}

    def _before_bounded_step(self, optimizer, args, kwargs):
        self.update_bound.begin(optimizer, self._candidate_actor_state(), self._bound_batches)

    def _after_bounded_step(self, optimizer, args, kwargs):
        self.update_bound.finish(optimizer, self._candidate_actor_state())

    def _apply_bounded_actor_state(self, actor_state):
        state = self.get_model_state_dict(cpu_offload=False, full_state_dict=True)
        for name, value in actor_state.items():
            key = "actor." + name
            state[key] = value.to(state[key].device)
        self.load_model_with_state_dict(state, cpu_offload=False, full_state_dict=True)
        return cpu_tree(self._candidate_actor_state())

    def _admission_state(self):
        if not self.cfg.get("training", {}).get("candidate_guard"):
            return None
        return {
            "training_paused": self.training_paused,
            "candidate_pending": self.candidate_pending,
            "accepted_version": self.accepted_version,
            "accepted_actor": self.accepted_actor,
            "guard_baseline": self.guard_baseline,
            "last_admission": self.last_admission,
        }

    def record_episode(self, episode):
        self.tracking.episode(episode, self.status())

    def _sampling_chunk_count(self, capacity):
        retained = list(self.replay_buffer._trajectory_id_list[-capacity:])
        return sum(self.replay_buffer._trajectory_index[key]["num_samples"] for key in retained)

    def _actor_updates(self, critic_updates):
        ratio = int(self.cfg.algorithm.get("critic_actor_ratio", 4))
        return (int(critic_updates) + ratio - 1) // ratio

    def status(self):
        capacity = int(self.cfg.algorithm.replay_buffer.sample_window_size)
        samples = self._sampling_chunk_count(capacity)
        warmup = self.cfg.training.get("vla_warmup")
        bound = getattr(self, "update_bound", None)
        bounds = (
            {}
            if bound is None
            else {
                "actor_applied_updates": bound.applied,
                "actor_rejected_updates": bound.rejected,
                "actor_update_minimum_scale": bound.minimum_scale,
                "actor_projected_updates": bound.projected_updates,
            }
        )
        return {
            **bounds,
            "episodes": len(self.ingested),
            "policy_version": int(self.get_rollout_sync_version()),
            "critic_updates": int(self.update_step),
            "actor_updates": self._actor_updates(self.update_step),
            "candidate_policy_version": int(self.update_step),
            "accepted_policy_version": int(self.get_rollout_sync_version()),
            "training_paused": self.training_paused,
            "candidate_pending": self.candidate_pending,
            "message": "Candidate rejected; accepted actor retained and training paused"
            if self.training_paused
            else "",
            "replay_episodes": None
            if getattr(self, "use_rlt_schedule", False)
            else min(int(self.replay_buffer.size), capacity),
            "replay_size": int(samples),
            **(
                {
                    "replay_seeded": self.replay_seeded,
                    "warmup_actor_ready": self.replay_seeded
                    and int(self.update_step) >= warmup["actor_enable_after_critic_updates"],
                    "warmup_min_replay_records": warmup["min_replay_records"],
                    "warmup_required_critic_updates": warmup["actor_enable_after_critic_updates"],
                }
                if warmup is not None
                else {}
            ),
            **(
                {
                    "replay_unit": "requested_chunk",
                    "replay_trajectories": min(int(self.replay_buffer.size), capacity),
                    "schedule_state": schedule_state(self),
                    "schedule_metrics": self.last_schedule_metrics,
                }
                if getattr(self, "use_rlt_schedule", False)
                else {}
            ),
            "pid": os.getpid(),
            "wandb_url": self.tracking.url,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
        }

    def save_state(self, directory):
        directory = Path(directory)
        super().save_checkpoint(str(directory), self.update_step)
        target = self.bc_target_receipt()
        atomic_torch_save(
            {
                **({"bc_target": target} if target is not None else {}),
                "contract": self.cfg.contract_digest,
                "update_step": self.update_step,
                **({"vla_replay_seeded": self.replay_seeded} if self.cfg.training.get("vla_warmup") else {}),
                **({"rlinf_schedule": schedule_state(self)} if getattr(self, "use_rlt_schedule", False) else {}),
                "ingested": sorted(self.ingested),
                "pending_updates": self.pending_updates,
                "rng": rng_state(self.device),
                "admission": self._admission_state(),
                "actor_update_bound": self.update_bound.state_dict()
                if getattr(self, "update_bound", None) is not None
                else None,
                "replay_rng": self.replay_buffer.random_generator.get_state(),
            },
            directory / "native_state.pt",
        )
        return self.status()

    def load_state(self, directory):
        state = torch.load(Path(directory) / "native_state.pt", map_location="cpu", weights_only=False)
        if state["contract"] not in self.cfg.accepted_contracts:
            raise ValueError("Training snapshot contract differs")
        if self.cfg.training.get("vla_warmup") is not None:
            seeded = state.get("vla_replay_seeded")
            if type(seeded) is not bool or (state["update_step"] > 0 and not seeded):
                raise ValueError("Snapshot is missing valid VLA replay seeding evidence")
            self.replay_seeded = seeded
        if getattr(self, "use_rlt_schedule", False):
            validate_schedule_state(state.get("rlinf_schedule"), update_step=state["update_step"])
        self.validate_bc_target_receipt(state.get("bc_target"))
        super().load_checkpoint(str(directory))
        if getattr(self, "update_bound", None) is not None:
            if not state.get("actor_update_bound"):
                raise ValueError("Bounded restore requires persisted update-bound state")
            self.update_bound.load_state_dict(state["actor_update_bound"])
        self.update_step = int(state["update_step"])
        restore_schedule_state(self, state.get("rlinf_schedule"))
        self.ingested = set(state["ingested"])
        self.pending_updates = state["pending_updates"]
        admission = state.get("admission")
        if self.cfg.get("training", {}).get("candidate_guard"):
            if not admission or admission["accepted_actor"] is None or admission["guard_baseline"] is None:
                raise ValueError("Guarded restore requires persisted admission state")
            for name, value in admission.items():
                setattr(self, name, value)
        self.replay_buffer.random_generator.set_state(state["replay_rng"])
        restore_rng(state["rng"], self.device)
        self.tracking.update({}, critic_updates=self.update_step, actor_updates=self._actor_updates(self.update_step))
        return self.status()

    def stop(self):
        try:
            self.replay_buffer.close()
        finally:
            self.tracking.close()


class EnactiveRLTRolloutWorker(Worker):
    async def heartbeat(self):
        return {"contract": self.cfg.contract_digest}

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = self.torch_platform.current_device()
        self.version = -1

    def init_worker(self):
        seed_worker(int(self.cfg.training.seed) + 1)
        self.actor = (
            RLTActor(**OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True)).to(self.device).eval()
        )
        root = Path(self.cfg.model.model_path)
        manifest = validate_loadable_policy_checkpoint(root)
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[self.cfg.model.parameter_precision]
        self.features = load_enactive_model(str(root), torch_dtype=dtype).eval().to(self.device)
        if getattr(self.cfg, "contract", {}).get("human_critic") and self.features.stream_capabilities.supports_stateful_policy:
            raise ValueError("ARX endpoint replay requires stateless frozen rollout features")
        self.feature_precision = InferencePrecision(self.cfg.model.compute_precision)
        self.feature_precision.validate_device(next(self.features.parameters()).device)
        self.feature_precision.validate_model(self.features)
        self.features.configure_policy_input_runtime(
            checkpoint=root,
            manifest=manifest,
            num_inference_steps=int(self.cfg.summary.num_inference_steps),
        )
        if phases := getattr(self.cfg, "contract", {}).get("phased_replay"):
            from enactive.core.common.action_chunking import model_supports_action_prefix_conditioning

            if self.features.get_stream_capabilities().supports_stateful_policy:
                raise ValueError("Phased replay requires a stateless frozen policy")
            if phases["rtc_delay"] and (
                not model_supports_action_prefix_conditioning(self.features)
                or self.features.action_prefix_training_max_delay_steps < phases["rtc_delay"]
            ):
                raise ValueError("Loaded policy cannot execute the planned trained prefix")
        self.features.requires_grad_(False)
        self._feature_versions = {name: value._version for name, value in self.features.named_parameters()}
        self.syncer = WeightSyncer.create(self.cfg.weight_syncer)
        return {"pid": os.getpid(), "contract": self.cfg.contract_digest}

    async def sync_model_from_actor(self):
        async def receive():
            return await self.broadcast(
                None,
                groups=[(self.cfg.actor.group_name, 0), (self._group_name, [0])],
                src=(self.cfg.actor.group_name, 0),
                async_op=True,
                options=self.syncer.comm_options,
            ).async_wait()

        if not self.syncer.receiver_initialized():
            await self.syncer.init_receiver(state_dict=self.actor.state_dict(), recv=receive)
        self.version = await self.syncer.apply(self.actor, receive)
        return self.version

    @torch.no_grad()
    def features_for(self, raw, *, policy_state=None):
        with self.feature_precision.autocast(next(self.features.parameters()).device):
            return self.features.extract_rl_observation(
                instruction=raw["instruction"],
                rgb_views=raw["rgb_views"],
                proprio_state=raw["proprio_state"],
                policy_state=policy_state,
            )

    @torch.no_grad()
    def phased_prediction(self, request):
        from enactive.training.rl.common.rlt_phase_rtc import infer_trained_prefix

        raw = request["raw"]
        if request["kind"] == "phase_features":
            return {"obs": cpu_tree(self.features_for(raw)), "policy_version": self.version}
        with self.feature_precision.autocast(next(self.features.parameters()).device):
            actions = infer_trained_prefix(
                self.features, raw, raw.get("rtc_action_prefix"), device=self.device,
                horizon=int(self.cfg.summary.num_action_chunks), action_dim=int(self.cfg.summary.action_dim),
            )
        return {"full_physical": actions, "policy_version": self.version}

    async def generate(self, input_channel, output_channel):
        cached_obs = None
        policy_state = (
            self.features.initial_policy_state(1, device=self.device)
            if self.features.stream_capabilities.supports_stateful_policy
            else None
        )
        while True:
            request = await input_channel.get(async_op=True).async_wait()
            if request["kind"] == "end":
                return {
                    "policy_version": self.version,
                    "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                }
            if request["kind"] in {"rtc_vla", "phase_features"}:
                try:
                    result = self.phased_prediction(request)
                except (ValueError, RuntimeError, TypeError, KeyError) as error:
                    result = {"inference_error": str(error)}
                cached_obs = None
                output_channel.put(result, async_op=True)
                continue
            begin = time.perf_counter()
            if request["kind"] == "human_features":
                obs = self.features_for(request["raw"])
            elif request.get("reuse_features") and cached_obs is not None:
                obs = cached_obs
            else:
                obs = self.features_for(request["raw"], policy_state=policy_state)
                policy_state = obs.pop("policy_state", policy_state)
            cached_obs = obs
            ref = self.actor.reference(obs)
            result = {
                "obs": cpu_tree(obs),
                "policy_version": self.version,
                "feature_seconds": time.perf_counter() - begin,
                "coverage": {
                    "outside_fraction": float((ref.abs() > 1).float().mean()),
                    "max_abs": cpu_tree(ref.abs().amax(dim=(0, 1))).tolist(),
                    "per_dimension_outside_fraction": cpu_tree((ref.abs() > 1).float().mean(dim=(0, 1))).tolist(),
                },
            }
            if request["kind"] in {"act", "act_cached"}:
                from enactive.training.rl.algorithms.rlt_config import exploration_scale

                with InferencePrecision("fp32").autocast(next(self.actor.parameters()).device):
                    # Like the original route, retain the actor draw before
                    # choosing the reference during learner warmup.
                    normalized = (
                        self.actor(
                            obs,
                            deterministic=bool(self.cfg.runner.only_eval),
                            exploration_scale=exploration_scale(
                                self.cfg.training, self.version, only_eval=bool(self.cfg.runner.only_eval)
                            ),
                        )
                        if request["source"] == "actor"
                        else ref
                    )
                    source = scheduled_source(self.cfg, request["source"], self.version)
                    warmup = getattr(self.cfg, "training", {}).get("vla_warmup")
                    if source == "actor" and warmup is not None and self.version < warmup["actor_enable_after_critic_updates"]:
                        source = "vla"
                    if source == "vla":
                        normalized = ref
                    physical = self.actor.encoding.decode(normalized, obs["proprio"])
                result.update(requested_normalized=cpu_tree(normalized[0]), requested_physical=cpu_tree(physical[0]))
                if schedule_enabled(self.cfg) or warmup is not None:
                    result["source"] = source
            output_channel.put(result, async_op=True)

    def sync_report(self):
        from enactive.training.rl.common.rlt_assets import actor_sync_report

        return actor_sync_report(
            OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True),
            self.actor.state_dict(),
            self.version,
        )

    def verify_initialization(self):
        """Confirm the production weight sync loaded the configured component."""
        if self.cfg.training.get("component_init_dir"):
            component, value = _read_admitted_component(self.cfg)
            expected = component.actor
        else:
            with torch.random.fork_rng(devices=[]):
                expected = RLTActor(**OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True))
            value = load_actor_initialization(expected, self.cfg.training.actor_init_dir)
            if value["digest"] != self.cfg.training.actor_init_digest:
                raise ValueError("Actor initialization changed after configuration validation")
        actual = self.actor.state_dict()
        expected_state = expected.state_dict()
        if actual.keys() != expected_state.keys() or any(
            not torch.equal(tensor, actual[key].detach().cpu()) for key, tensor in expected_state.items()
        ):
            raise RuntimeError("Rollout actor differs from the configured initialization")
        return {
            "digest": value["digest"],
            "all_tensors_equal": True,
            "tensor_count": len(actual),
            "policy_version": self.version,
        }

    def save_state(self, directory):
        atomic_torch_save(
            {"contract": self.cfg.contract_digest, "version": self.version, "rng": rng_state(self.device)},
            Path(directory) / "rollout.pt",
        )

    def load_state(self, directory):
        state = torch.load(Path(directory) / "rollout.pt", map_location="cpu", weights_only=False)
        if state["contract"] not in self.cfg.accepted_contracts:
            raise ValueError("Rollout snapshot contract differs")
        restore_rng(state["rng"], self.device)

    def export_policy(self, directory):
        if any(value._version != self._feature_versions[name] for name, value in self.features.named_parameters()):
            raise RuntimeError("Frozen Stage 1 parameters changed")
        result = self.features.export_rl_policy(
            output_dir=directory,
            actor_config=OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True),
            actor_state=cpu_tree(self.actor.state_dict()),
            feature_checkpoint=self.cfg.model.model_path,
            num_inference_steps=self.cfg.summary.num_inference_steps,
            expected_prompt_sha256=self.cfg.contract.feature.prompt_resource_sha256,
        )
        return {"path": result, "policy_version": self.version, "execution_mode": "actor_only"}

    def stop(self):
        self.features = self.actor = None


class EnactiveRLTEnvWorker(Worker):
    async def heartbeat(self):
        return {"contract": self.cfg.contract_digest}

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def init_worker(self):
        from enactive.training.rl.backends import get_rl_env_backend

        training = self.cfg.training
        self.journal = EpisodeJournal(training.journal_dir, create=not training.get("resume_dir"))
        seed_worker(int(training.seed) + 2)
        self.environment = get_rl_env_backend(self.cfg.env.backend).build_environment(
            OmegaConf.to_container(self.cfg.env.train, resolve=True)
        )
        self.environment.ready_for_episode = False
        self.environment.update_status(phase="initializing")
        self.execution_versions = []
        return {"pid": os.getpid(), "contract": self.cfg.contract_digest}

    async def _infer(self, raw, kind, request_channel, response_channel, source="vla"):
        request_channel.put(
            {"raw": raw, "kind": kind, "source": source, "reuse_features": kind == "act_cached"}, async_op=True
        )
        result = await response_channel.get(async_op=True).async_wait()
        if result.get("inference_error") is not None:
            raise RuntimeError(result["inference_error"])
        return result

    async def _record_terminal(self, identity, last_row, ending, version, infer, human_rows=()):
        if ending and ending.get("owner") == "human":
            candidates = [
                row for row in human_rows
                if matches_terminal_receipt(row, {**ending, "result_id": row["result_id"]})
            ]
            if len(candidates) != 1:
                return False
            last_row = candidates[0]
            ending = {**ending, "result_id": last_row["result_id"]}
        if not matches_terminal_receipt(last_row, ending):
            return False
        terminal = ending["raw"]
        feature = await infer(terminal)
        if feature["policy_version"] != version:
            raise RuntimeError("Policy changed before the terminal observation")
        self.journal.record_terminal_receipt(
            identity,
            {
                **{key: ending[key] for key in ("schema", "event", "status", "owner", "result_id", "execution_authority")},
                **({"human_boundary": ending["human_boundary"]} if ending["owner"] == "human" else {}),
                "terminal_evidence": ending.get("terminal_evidence"),
                "next_obs": feature["obs"],
                "feedback_after": terminal["proprio_state"],
            },
        )
        return True

    async def observe(self, request_channel, response_channel):
        from enactive.training.rl.common.episode_artifacts import EpisodeArtifacts

        self.environment.update_status(phase="observe")
        count = int(self.cfg.training.get("observation_samples", 10))
        recorder = EpisodeArtifacts(
            Path(self.cfg.runner.logger.log_path) / "observe", enabled=self.cfg.training.save_video
        )
        records = []
        try:
            for step in range(count):
                raw = await asyncio.to_thread(self.environment.observe)
                result = await self._infer(raw, "features", request_channel, response_channel)
                recorder.record(raw, step, "observe")
                records.append({"feature_seconds": result["feature_seconds"], "coverage": result["coverage"]})
            return {"observations": count, "records": records}
        finally:
            recorder.close()
            request_channel.put({"kind": "end"}, async_op=True)

    async def collect(self, request_channel, response_channel):
        env = self.environment
        from enactive.training.rl.common.episode_artifacts import EpisodeArtifacts

        recorder = None
        identity = None
        deferred = None
        phases = getattr(env, "phased_replay", None)
        contract = getattr(self.cfg, "contract", None)
        terminal_semantics = getattr(contract, "terminal_semantics", None)
        human_contract = contract.get("human_critic") if contract is not None else None
        paired_terminal = terminal_semantics == PAIRED_TERMINAL_EVIDENCE
        try:
            if self.journal.pending():
                identity = self.journal.pending()[0]
                env.ready_for_episode = False
                directory = self.journal.root / identity
                saved_outcome = directory / "insertion-outcome.pt"
                if phases and human_contract is not None and saved_outcome.is_file():
                    saved = torch.load(saved_outcome, map_location="cpu", weights_only=True)
                    reliable = (
                        saved["reliable"] and self.journal.reliable_prefix(identity)
                        and (directory / "terminal.pt").is_file()
                    )
                    self.journal.finalize(identity, saved["outcome"], reliable=reliable)
                    env.complete_label()
                    return {"episode_id": identity, "recovered_pending": True}
                env.update_status(message=f"恢复待标注回合 {identity}")
                outcome = await asyncio.to_thread(env.await_outcome)
                # A crash may have lost an execution receipt; never train an uncertain tail.
                reliable = self.journal.reliable_prefix(identity)
                if paired_terminal:
                    reliable = reliable and (self.journal.root / identity / "terminal.pt").is_file()
                self.journal.finalize(identity, outcome or "discard", reliable=reliable)
                env.complete_label()
                return {"episode_id": identity, "recovered_pending": True}
            raw = await asyncio.to_thread(env.begin_episode)
            if raw is None:
                return {"closed": True}
            env.ready_for_episode = False
            identity = str(uuid.uuid4())
            environment_episode = str(raw["episode_id"])
            result = await self._infer(raw, "act", request_channel, response_channel)
            version = result["policy_version"]
            stride = int(phases["replay_stride"]) if phases else 1
            rtc_delay = int(phases["rtc_delay"]) if phases else 0
            chunk = int(self.cfg.summary.chunk_size) if phases else 0
            self.journal.begin(
                identity,
                {
                    "contract": self.cfg.contract_digest,
                    "policy_version": version,
                    "environment_episode_id": environment_episode,
                    **({"terminal_semantics": terminal_semantics} if paired_terminal else {}),
                    **({"phased_replay": dict(phases)} if phases else {}),
                    **({
                        "human_critic": OmegaConf.to_container(human_contract, resolve=True),
                        "human_chunk_size": int(self.cfg.summary.chunk_size),
                    } if human_contract is not None else {}),
                    **(
                        {"environment_episode_sequence": raw["training_episode_sequence"]}
                        if raw.get("training_episode_sequence") is not None
                        else {}
                    ),
                },
            )
            if human_contract is not None:
                from enactive.training.rl.common.rlt_arx_human import HUMAN_CAPTURE_DIR

                human_root = self.journal.root / identity / HUMAN_CAPTURE_DIR / identity
                try:
                    await asyncio.to_thread(env.begin_human_recording, human_root)
                except (OSError, ValueError, RuntimeError):
                    await asyncio.to_thread(env.finish_episode, "execution_error")
                    raise
            recorder = EpisodeArtifacts(
                Path(self.cfg.runner.logger.log_path) / "episodes" / identity, enabled=self.cfg.training.save_video
            )
            env.recorder = recorder
            recorder.record(raw, 0, env.source if self.cfg.rollout.mode == "train" else "vla")
            directory = self.journal.root / identity
            if phases:
                from enactive.modeling.models.common.rlt_action import RLTActionEncoding
                from enactive.training.rl.common.rlt_stride_replay import DeferredInsertionFeatures, stride_observations

                encoding = RLTActionEncoding(
                    int(self.cfg.summary.action_dim),
                    OmegaConf.to_container(self.cfg.actor.model.native_actor.action_encoding, resolve=True),
                )
                deferred = DeferredInsertionFeatures(directory, stride=stride)

            async def features_after_stop(observation):
                return await self._infer(observation, "phase_features", request_channel, response_channel)

            async def terminal_features(observation):
                return await self._infer(observation, "features", request_channel, response_channel)

            async def replay_features(observation):
                reply = await features_after_stop(observation)
                if reply["policy_version"] != version:
                    raise RuntimeError("Policy changed while materializing insertion replay")
                return reply["obs"]

            async def materialize(last_row):
                last_rtc = await deferred.materialize(self.journal, identity, replay_features, encoding)
                if last_rtc and (last_row is None or last_rtc["journal_index"] > last_row["journal_index"]):
                    return last_rtc
                return last_row

            async def collect_human(outcome, reliable):
                nonlocal index
                if human_contract is None:
                    return []
                from enactive.training.rl.common.rlt_arx_human import materialize_human_rows

                async def infer_human(observation):
                    reply = await self._infer(observation, "human_features", request_channel, response_channel)
                    if reply["policy_version"] != version:
                        raise RuntimeError("Policy changed while materializing ARX human replay")
                    return reply

                try:
                    archives = await asyncio.to_thread(env.archive_human_recordings)
                    if not archives or not reliable or outcome not in {"success", "failure"}:
                        return []
                    rows = await materialize_human_rows(
                        human_root,
                        episode_uuid=identity,
                        environment_episode=environment_episode,
                        outcome=outcome,
                        policy_version=version,
                        actor=OmegaConf.to_container(contract.actor, resolve=True),
                        contract=OmegaConf.to_container(human_contract, resolve=True),
                        features_for=infer_human,
                    )
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                    env.update_status(human_recording={"mode": "independent", "state": "rejected", "error": str(error)})
                    return []
                for row in rows:
                    self.journal.append(identity, index, row)
                    index += 1
                return rows

            index = completed_chunks = attempt = 0
            reliable = True
            last_row = None
            human_rows = []
            previous_targets = []
            rtc_previous = insertion_ending = sealed = None
            features_cached = True
            while env.active:
                if phases and (boundary := env.apply_phase_boundary()):
                    try:
                        action = boundary["action"]
                        atomic_torch_save(boundary, directory / f"phase-{boundary['phase_epoch']:06d}.pt")
                        if action != "stage2_start":
                            insertion_ending = await asyncio.to_thread(env.capture_insertion_end, action)
                            last_row = await materialize(last_row)
                            outcome = {"stage2_success": "success", "stage2_failure": "failure"}.get(action)
                            if outcome:
                                if human_contract is None:
                                    reliable = reliable and await self._record_terminal(
                                        identity, last_row, insertion_ending, version, features_after_stop,
                                    )
                                    self.journal.finalize(identity, outcome, reliable=reliable)
                                else:
                                    # Recorder conversion is admitted after releasing the lease.
                                    # Seal the insertion result before starting the VLA tail.
                                    reliable = reliable and insertion_ending.get("reliable") is True
                                    # Resume reads only the sealed outcome and its receipt identity.
                                    # Keep raw NumPy camera frames out of the weights-only record.
                                    proof = {key: value for key, value in insertion_ending.items() if key != "raw"}
                                    atomic_torch_save(
                                        {"outcome": outcome, "reliable": reliable, "ending": proof},
                                        directory / "insertion-outcome.pt",
                                    )
                                sealed = (outcome, reliable)
                            env.complete_insertion_boundary(outcome)
                            if outcome != "success" or not reliable:
                                await asyncio.to_thread(env.finish_episode, action)
                                break
                        if not boundary["preserve_rtc"]:
                            rtc_previous = None
                            raw = insertion_ending["raw"] if insertion_ending else await asyncio.to_thread(env.observe)
                        elif insertion_ending:
                            raw = insertion_ending["raw"]
                        features_cached, previous_targets = False, []
                    except Exception as error:  # noqa: BLE001 - keep motion stopped and retain the audit
                        reliable = False
                        await asyncio.to_thread(env.finish_episode, "execution_error")
                        env.update_status(message=str(error))
                        break
                if human_contract is not None and sealed is None:
                    model_observation = await asyncio.to_thread(env.wait_for_model_control, raw)
                    if model_observation is None:
                        break
                    if model_observation is not raw:
                        raw, rtc_previous = model_observation, None
                        previous_targets, features_cached = [], False
                    if phases and env.phase_requires_handoff:
                        continue

                capture = not phases or env.stage2_active
                attempt += 1
                start_step = env.steps if phases else 0
                offset = start_step - env.insertion_start_step if phases and capture else 0
                row_scope = ({
                    "journal_index": index, "start_step": start_step, "stride_offset": offset,
                    "phase_epoch": env.phase_epoch, "stage2_segment_id": env.stage2_segment_id,
                } if phases and capture else {})

                if rtc_delay and env.effective_rtc_mode == "training_prefix":
                    from enactive.training.rl.common.rlt_phase_rtc import RTCPrefixSuperseded, rtc_cycle, rtc_execution_row

                    cycle_raw = raw
                    part_index = 0
                    confirmed_offset = 0
                    commit_rejection = None

                    async def predict(observation, prefix):
                        reply = await self._infer(
                            {**observation, "rtc_action_prefix": prefix}, "rtc_vla", request_channel, response_channel,
                        )
                        if reply["policy_version"] != version:
                            raise RuntimeError("Policy changed within an RTC episode")
                        return reply["full_physical"]

                    async def commit(actions, *, generation=cycle_raw["control_generation"]):
                        nonlocal commit_rejection
                        try:
                            return await asyncio.to_thread(env.commit_prefix, actions, expected_generation=generation)
                        except RTCPrefixSuperseded as error:
                            commit_rejection = error
                            raise

                    async def execute(
                        actions, commit_id, *, attempt=attempt, active_stride=stride if capture else 1, offset=offset,
                        cycle_raw=cycle_raw, sealed=sealed,
                    ):
                        nonlocal part_index, confirmed_offset
                        audit = directory / f"rtc-{attempt:06d}-{part_index:02d}"
                        part_index += 1
                        atomic_torch_save({"actions": actions, "phase_epoch": env.phase_epoch}, audit.with_suffix(".intent.pt"))
                        receipt = await asyncio.to_thread(
                            env.execute, actions, source="vla", policy_version=version, commit_id=commit_id,
                            replay_stride=active_stride, step_offset=offset + confirmed_offset,
                            **({"expected_generation": cycle_raw["control_generation"]}
                               if human_contract is not None and sealed is None else {}),
                        )
                        confirmed_offset += len(receipt["actions"])
                        atomic_torch_save(
                            {key: receipt[key] for key in ("actions", "robot_targets", "result_id",
                                                          "execution_authority", "q_eligible")},
                            audit.with_suffix(".receipt.pt"),
                        )
                        return receipt

                    try:
                        raw, rtc_previous, parts = await rtc_cycle(
                            raw, rtc_previous, chunk=chunk, delay=rtc_delay, infer=predict,
                            commit=commit, execute=execute,
                            cancelled=lambda: not env.active or env.phase_requires_handoff
                            or env.effective_rtc_mode != "training_prefix"
                            or (human_contract is not None and env.human_handoff_pending),
                        )
                        if capture and (row := rtc_execution_row(parts, chunk=chunk)):
                            row.update(row_scope)
                            samples = stride_observations(parts, offset=offset, stride=stride, chunk=chunk) if stride > 1 else {}
                            self.journal.record_intent(identity, index, {"requested_physical": row["requested_physical"]})
                            deferred.record(index, samples=samples, cycle=(row, cycle_raw, raw))
                            index += 1
                            completed_chunks += 1
                        if (
                            rtc_previous is None and env.active and not env.phase_requires_handoff
                            and (human_contract is None or not env.human_handoff_pending)
                        ):
                            if parts and any(
                                part.get("q_eligible") is not True and not part.get("handover") for _, part in parts
                            ):
                                raise RuntimeError("RTC execution lost its confirmed control authority")
                            raw = await asyncio.to_thread(env.observe)
                    except Exception as error:  # noqa: BLE001 - stop the episode after an uncertain command
                        if error is commit_rejection and human_contract is not None and sealed is None:
                            handback = await asyncio.to_thread(env.wait_for_model_control, cycle_raw)
                            if (
                                handback is not None and handback["episode_id"] == cycle_raw["episode_id"]
                                and handback["control_generation"] > cycle_raw["control_generation"]
                            ):
                                raw, rtc_previous = handback, None
                                previous_targets, features_cached = [], False
                                continue
                        reliable = False
                        await asyncio.to_thread(env.finish_episode, "execution_error")
                        env.update_status(message=str(error))
                        break
                    features_cached = False
                    continue

                source = env.source if self.cfg.rollout.mode == "train" else "vla"
                if source != "vla" or index or not features_cached:
                    kind = "act_cached" if features_cached else "act"
                    result = await self._infer(raw, kind, request_channel, response_channel, source)
                source = result.get("source", source)
                if result["policy_version"] != version:
                    raise RuntimeError("Policy changed within an episode")
                intent = {
                    "obs": result["obs"], "requested_normalized": result["requested_normalized"],
                    "requested_physical": result["requested_physical"], "policy_version": version,
                }
                if capture:
                    self.journal.record_intent(identity, index, intent)
                else:
                    atomic_torch_save(intent, directory / f"outside-{attempt:06d}.intent.pt")
                try:
                    if source == "actor" and self.cfg.training.get("actor_execution_guard"):
                        report = env.check_execution(
                            result["requested_physical"].numpy(),
                            result["obs"]["proprio"][0].numpy(),
                            previous_targets,
                            OmegaConf.to_container(self.cfg.actor.model.native_actor.action_encoding, resolve=True),
                            OmegaConf.to_container(self.cfg.training.actor_execution_guard, resolve=True),
                        )
                        atomic_torch_save(report, self.journal.root / identity / f"action-guard-{index:06d}.pt")
                        if not report["passed"]:
                            failed = {k: report["metrics"][k] for k, ok in report["checks"].items() if not ok}
                            raise ValueError(f"Actor execution guard rejected requested chunk: {failed}")
                    receipt = await asyncio.to_thread(
                        env.execute, result["requested_physical"].numpy(), source=source, policy_version=version,
                        **({"replay_stride": stride, "step_offset": offset} if phases and capture else {}),
                        **({"expected_generation": raw["control_generation"]}
                           if human_contract is not None and sealed is None else {}),
                    )
                except Exception as error:  # noqa: BLE001 - preserve evidence, stop motion and await label
                    reliable = False
                    env.finish_episode("execution_error")
                    env.update_status(message=str(error))
                    break
                count = len(receipt["actions"])
                if not capture:
                    atomic_torch_save(
                        {key: receipt[key] for key in ("actions", "robot_targets", "result_id", "execution_authority")},
                        directory / f"outside-{attempt:06d}.receipt.pt",
                    )
                    raw, features_cached = receipt["observation"], False
                    if receipt["terminated"] or receipt["truncated"]:
                        env.active = False
                    continue
                if count:
                    previous_targets = [*previous_targets, *receipt["robot_targets"]][-2:]
                    next_features = await self._infer(
                        receipt["observation"], "features", request_channel, response_channel
                    )
                    row = {
                        "obs": result["obs"],
                        "next_obs": next_features["obs"],
                        "requested_chunk_normalized": result["requested_normalized"],
                        "requested_chunk_physical": result["requested_physical"],
                        "requested_normalized": result["requested_normalized"][:count],
                        "requested_physical": result["requested_physical"][:count],
                        "executed_physical": receipt["actions"],
                        "robot_targets": receipt["robot_targets"],
                        "feedback_after": receipt["observation"]["proprio_state"],
                        "valid_count": count,
                        "truncated": receipt["truncated"],
                        "source": source,
                        "coverage": result["coverage"],
                        **row_scope,
                    }
                    for key in (
                        "q_eligible", "q_reason", "forward_evidence", "handover",
                        "result_id", "execution_authority", "measured_qpos_after_steps",
                    ):
                        if key in receipt:
                            row[key] = receipt[key]
                    self.journal.append(identity, index, row)
                    if phases and stride > 1:
                        deferred.record(index, samples={
                            item["step"]: item["observation"] for item in receipt.get("stride_observations", ())
                        })
                    last_row = row
                    completed_chunks += 1
                    if source == "actor":
                        self.execution_versions.append(int(version))
                    raw = receipt["observation"]
                    features_cached = True
                if receipt.get("handover") is not None:
                    previous_targets = []
                    raw = receipt["observation"]
                    # Refresh cached features even when takeover interrupted before the first step.
                    if not count and human_contract is None:
                        await self._infer(raw, "features", request_channel, response_channel)
                if not count:
                    atomic_torch_save(
                        {
                            "confirmed_steps": 0,
                            "q_eligible": False,
                            **{
                                key: receipt[key]
                                for key in ("handover", "forward_evidence", "q_reason")
                                if key in receipt
                            },
                        },
                        self.journal.root / identity / f"cancelled-{index:06d}.pt",
                    )
                index += 1
                if receipt["terminated"] or receipt["truncated"]:
                    env.active = False
            if sealed is not None:
                await asyncio.to_thread(env.finish_episode, "episode_end")
                outcome, reliable = sealed
                if human_contract is not None:
                    human_rows = await collect_human(outcome, reliable)
                    reliable = reliable and await self._record_terminal(
                        identity, last_row, insertion_ending, version, features_after_stop, human_rows,
                    )
                    self.journal.finalize(identity, outcome, reliable=reliable)
            else:
                outcome = await asyncio.to_thread(env.await_outcome)
                try:
                    if phases and insertion_ending is None and reliable and outcome in {"success", "failure"}:
                        last_row = await materialize(last_row)
                    ending = None
                    if paired_terminal and (human_contract is not None or (reliable and outcome in {"success", "failure"})):
                        ending = insertion_ending or await asyncio.to_thread(env.end_result)
                    human_rows = await collect_human(outcome, reliable)
                    if ending and reliable and outcome in {"success", "failure"}:
                        reliable = await self._record_terminal(
                            identity, last_row, ending, version,
                            features_after_stop if phases else terminal_features, human_rows,
                        )
                    elif paired_terminal and outcome in {"success", "failure"}:
                        reliable = False
                except Exception as error:  # noqa: BLE001 - an unmaterialized insertion cannot enter replay
                    if not phases:
                        raise
                    reliable = False
                    env.update_status(message=str(error))
                self.journal.finalize(identity, outcome or "discard", reliable=reliable)
            env.complete_label()
            return {
                "episode_id": identity, "outcome": outcome, "reliable": reliable, "chunks": completed_chunks,
                **({"human_chunks": len(human_rows)} if human_contract is not None else {}),
            }
        except BaseException:
            if phases or human_contract is not None:
                await asyncio.to_thread(env.finish_episode, "execution_error")
            raise
        finally:
            if recorder is not None:
                recorder.close()
            if deferred is not None:
                await asyncio.to_thread(deferred.close)
            env.recorder = None
            request_channel.put({"kind": "end"}, async_op=True)

    def set_ready(self, status):
        self.environment.set_ready(**status)

    def complete_episode(self, identity):
        directory = self.journal.root / identity
        if not (directory / "outcome.pt").is_file():
            raise ValueError("Cannot advance the environment for an unfinished journal episode")
        metadata = torch.load(directory / "metadata.pt", map_location="cpu", weights_only=False)
        if metadata["contract"] not in self.cfg.accepted_contracts:
            raise ValueError("Finalized episode contract differs from the environment")
        sequence = metadata.get("environment_episode_sequence")
        if sequence is None:
            self.environment.complete_episode(metadata["environment_episode_id"])
        else:
            self.environment.complete_episode(metadata["environment_episode_id"], sequence=sequence)

    def save_state(self, directory):
        atomic_torch_save(
            {
                "contract": self.cfg.contract_digest,
                "execution_versions": self.execution_versions,
                "environment": self.environment.snapshot_state(),
                "rng": rng_state("cpu"),
            },
            Path(directory) / "env.pt",
        )

    def load_state(self, directory):
        state = torch.load(Path(directory) / "env.pt", map_location="cpu", weights_only=False)
        if state["contract"] not in self.cfg.accepted_contracts:
            raise ValueError("Environment snapshot contract differs")
        self.execution_versions = list(state["execution_versions"])
        self.environment.restore_state(state["environment"])
        restore_rng(state["rng"], "cpu")

    def status(self):
        return {"executed_policy_versions": sorted(set(self.execution_versions))}

    def stop(self):
        self.environment.close()
