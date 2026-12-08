"""Native action/mask adaptation of the pinned official RLinf RLT losses.

Training/optimizers belong to RLinf's RLTACFSDPPolicy worker. This module only
adapts BC target selection, physical reference encoding and execution masks.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

from enactive.modeling.models.common.rlt_action import RLTActionEncoding, validate_actor_output_activation
from enactive.training.rl.common.rlt_returns import discounted_target
from enactive.modeling.models.common.rlt_imitation import grouped_reference_mse
from enactive.training.rl.algorithms.rlt_config import exploration_scale, validate_bc_prediction
from enactive.training.rl.common.rlt_schedule import resolve_actor_weight_schedule


class NativeRLTMaskedLoss(RLTACLossMixin):
    def _actor_objective_weights(self):
        algorithm = self.cfg.algorithm
        spec = algorithm.get("actor_weight_schedule") or {}
        if spec.get("update_unit") != "critic_updates" or not spec.get("enable", True):
            return super()._actor_objective_weights()
        weights = resolve_actor_weight_schedule(algorithm, self.update_step)
        return weights["bc_weight"], weights["q_weight"], {
            "bc_weight": weights["bc_weight"],
            "q_weight": weights["q_weight"],
            "actor_weight_schedule_enabled": 1.0,
            "actor_weight_in_warmup": float(weights["step"] < weights["warmup_updates"]),
            "actor_weight_ramp_progress": weights["progress"],
        }

    def initialize_bc_target(self, device):
        """Reload the original admitted anchor, never the resumed learner."""
        self.bc_target_actor = None
        if self.cfg.algorithm.get("bc_target_source", "reference") == "reference":
            return
        from omegaconf import OmegaConf
        from enactive.modeling.models.common.rlt_actor import RLTActor
        from enactive.modeling.models.common.rlt_initialization import load_actor_initialization
        from enactive.training.rl.common.rlt_assets import tensor_digest

        device = torch.device(device)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        )
        with torch.random.fork_rng(devices=devices):
            anchor = RLTActor(**OmegaConf.to_container(self.cfg.actor.model.native_actor, resolve=True))
            artifact = load_actor_initialization(anchor, self.cfg.training.actor_init_dir)
            if artifact["digest"] != self.cfg.training.actor_init_digest:
                raise ValueError("BC target original actor identity changed")
            anchor = anchor.to(device).eval().requires_grad_(False)
        # Worker-only module, outside wrapped learner, optimizers and export.
        self.bc_target_actor = anchor
        self._bc_target_digest = tensor_digest(anchor.state_dict())

    def bc_target_receipt(self):
        if self.cfg.algorithm.get("bc_target_source", "reference") == "reference":
            return None
        from enactive.training.rl.common.rlt_assets import tensor_digest

        anchor = self.bc_target_actor
        if anchor.training or any(p.requires_grad or p.grad is not None for p in anchor.parameters()):
            raise ValueError("BC target must remain frozen and outside optimization")
        digest = tensor_digest(anchor.state_dict())
        if digest != self._bc_target_digest:
            raise ValueError("Frozen BC target tensors changed")
        return {
            "source": "initial_actor",
            "initialization": self.cfg.training.actor_init_digest,
            "tensor_digest": digest,
            "frozen": True,
        }

    def validate_bc_target_receipt(self, receipt):
        if receipt != self.bc_target_receipt():
            raise ValueError("Snapshot BC target identity or frozen tensors differ")

    def _ref_chunk(self, obs):
        config = self.cfg.actor.model.native_actor
        encoding = RLTActionEncoding(int(config.action_dim), dict(config.action_encoding)).to(obs["proprio"].device)
        teacher = encoding.encode(obs["ref_chunk"][:, : int(config.chunk_size)], obs["proprio"]).flatten(1)
        if self.cfg.algorithm.get("bc_target_source", "reference") == "reference":
            return teacher
        self._bc_teacher_reference = teacher
        with torch.no_grad():
            return self.bc_target_actor(obs, deterministic=True).flatten(1)

    def _bc_prediction(self, pi, obs):
        if validate_bc_prediction(self.cfg.algorithm) == "sampled":
            return pi
        # Use the wrapped learner forward so its actor owns gradients and FSDP hooks.
        prediction, _, _ = self.model(forward_type=ForwardType.SAC, obs=obs, bc_prediction_source="mean")
        return prediction

    def _bc_metrics(self, pi, actions, ref_chunk, intervene_flags):
        pi = self._bc_prediction(pi, getattr(self, "_rlt_actor_obs", None))
        online, metrics = self._reference_bc_metrics(pi, actions, ref_chunk, intervene_flags)
        if self.cfg.algorithm.get("bc_prediction_source", "sampled") == "mean":
            metrics["bc_prediction_mean"] = 1.0
        fraction = float(self.cfg.algorithm.get("bc_rehearsal_fraction", 0))
        if not fraction:
            return online, metrics
        data = self.bc_rehearsal_data
        indices = torch.randint(len(data["valid_mask"]), (pi.shape[0],), device="cpu")
        obs = {key: value[indices].to(pi.device) for key, value in data["obs"].items()}
        valid = data["valid_mask"][indices].to(pi.device)
        obs = {**self._sampling_observation(obs), "valid_mask": valid}
        rehearsal_pi, _, _ = self.model(
            forward_type=ForwardType.SAC,
            obs=obs,
            apply_reference_dropout=True,
            reference_dropout_prob=float(self.cfg.algorithm.get("reference_dropout_prob", 0)),
        )
        # Retain the original sample above and its RNG ordering in both modes.
        rehearsal_pi = self._bc_prediction(rehearsal_pi, obs)
        online_teacher = getattr(self, "_bc_teacher_reference", None)
        reference = self._ref_chunk(obs)
        online_mask = self._rlt_valid_mask
        try:
            self._rlt_valid_mask = valid
            rehearsal, rehearsal_metrics = self._reference_bc_metrics(rehearsal_pi, reference, reference, None)
        finally:
            self._rlt_valid_mask = online_mask
            if self.cfg.algorithm.get("bc_target_source", "reference") == "initial_actor":
                self._bc_teacher_reference = online_teacher
        if self.cfg.algorithm.get("bc_target_source", "reference") == "initial_actor":
            for name in ("bc_anchor_normalized_mae", "bc_teacher_normalized_mae"):
                metrics["rehearsal_" + name] = rehearsal_metrics[name]
        mixture = (1 - fraction) * online + fraction * rehearsal
        metrics.update(
            bc_online_loss=float(online.detach()),
            bc_rehearsal_loss=float(rehearsal.detach()),
            bc_mixture_loss=float(mixture.detach()),
            bc_loss=float(mixture.detach()),
            bc_rehearsal_fraction=fraction,
            bc_rehearsal_rows=len(indices),
            bc_rehearsal_index_min=int(indices.min()),
            bc_rehearsal_index_max=int(indices.max()),
            bc_rehearsal_index_sum=int(indices.sum()),
        )
        return mixture, metrics

    def _reference_bc_metrics(self, pi, actions, ref_chunk, intervene_flags):
        valid = self._rlt_valid_mask
        groups = self.cfg.algorithm.get("bc_group_weights")
        supervision = getattr(self, "_rlt_human_supervision", None)
        if supervision is not None and intervene_flags is not None:
            targets, source_human = supervision
            predicted = pi.reshape(valid.shape[0], valid.shape[1], -1)
            human = valid & intervene_flags.reshape_as(predicted).any(-1)
            policy = valid & ~source_human.reshape(-1, 1)
            ref_error = (predicted - ref_chunk.reshape_as(predicted)).square().mean(-1)
            human_error = (predicted - targets.reshape_as(predicted)).square().mean(-1)
            ref_sum, human_sum = (ref_error * policy).sum(), (human_error * human).sum()
            loss = (ref_sum + human_sum) / (policy.sum() + human.sum()).clamp_min(1)
            metrics = {
                "bc_loss": float(loss.detach()),
                "bc_ref_loss": float((ref_sum / policy.sum().clamp_min(1)).detach()),
                "bc_human_loss": float((human_sum / human.sum().clamp_min(1)).detach()),
                "human_mask_ratio": float(human.sum() / valid.sum()),
                "policy_mask_ratio": float(policy.sum() / valid.sum()),
            }
        elif groups:
            if intervene_flags is not None and intervene_flags.any():
                raise ValueError("Grouped reference BC does not support human corrections")
            predicted = pi.reshape(valid.shape[0], valid.shape[1], -1)
            reference = ref_chunk.reshape_as(predicted)
            joint = torch.as_tensor(
                self.cfg.actor.model.native_actor.action_encoding["delta_mask"], dtype=torch.bool, device=pi.device
            )
            losses = grouped_reference_mse(predicted - reference, valid, joint)
            total = float(groups.joint) + float(groups.gripper)
            loss = (float(groups.joint) * losses["joint"] + float(groups.gripper) * losses["gripper"]) / total
            metrics = {
                "bc_loss": float(loss.detach()),
                "bc_ref_loss": float(loss.detach()),
                "bc_joint_loss": float(losses["joint"].detach()),
                "bc_gripper_loss": float(losses["gripper"].detach()),
                "bc_human_loss": 0.0,
                "human_mask_ratio": 0.0,
                "policy_mask_ratio": 1.0,
            }
        elif bool(valid.all()):
            loss, metrics = super()._bc_metrics(pi, actions, ref_chunk, intervene_flags)
        else:
            if intervene_flags is not None and intervene_flags.any():
                raise ValueError("Human corrective actions are not enabled")
            predicted = pi.reshape(valid.shape[0], valid.shape[1], -1)
            reference = ref_chunk.reshape_as(predicted)
            loss = ((predicted - reference).square() * valid[..., None]).sum() / (valid.sum() * predicted.shape[-1])
            metrics = {
                "bc_loss": float(loss.detach()),
                "bc_ref_loss": float(loss.detach()),
                "bc_human_loss": 0.0,
                "human_mask_ratio": 0.0,
                "policy_mask_ratio": 1.0,
            }
        with torch.no_grad():
            predicted = pi.reshape(valid.shape[0], valid.shape[1], -1)
            reference = ref_chunk.reshape_as(predicted)
            mask = valid[..., None]
            count = valid.sum().clamp_min(1)
            if self.cfg.algorithm.get("bc_target_source", "reference") == "initial_actor":
                metrics["bc_target_initial_actor"] = 1.0
                metrics["bc_anchor_normalized_mae"] = float(
                    ((predicted - reference).abs() * mask).sum() / (count * predicted.shape[-1])
                )
                # Existing reference_* diagnostics retain VLA-teacher semantics.
                reference = self._bc_teacher_reference.reshape_as(predicted)
            error = predicted - reference
            metrics["reference_normalized_mae"] = float((error.abs() * mask).sum() / (count * predicted.shape[-1]))
            if self.cfg.algorithm.get("bc_target_source", "reference") == "initial_actor":
                metrics["bc_teacher_normalized_mae"] = metrics["reference_normalized_mae"]
            encoding = self.cfg.actor.model.native_actor.action_encoding
            if validate_actor_output_activation(encoding) == "tanh":
                metrics["reference_outside_fraction"] = float(
                    ((reference.abs() > 1) * mask).sum() / (count * predicted.shape[-1])
                )
                metrics["action_saturation_fraction"] = float(
                    ((predicted.abs() > 0.95) * mask).sum() / (count * predicted.shape[-1])
                )
            units = self.cfg.get("summary", {}).get("action_units")
            if units is not None:
                delta_mask = encoding.get("delta_mask", [False] * len(units))
                for dim, (scale, relative, unit) in enumerate(zip(encoding["scale"], delta_mask, units, strict=True)):
                    metrics[f"reference_error/d{dim}_{unit}_mae"] = (
                        float((error[..., dim].abs() * valid).sum() / count) * scale
                    )
                    metrics[f"reference_error/d{dim}_{unit}_bias"] = (
                        float((error[..., dim] * valid).sum() / count) * scale
                    )
                    if relative:
                        metrics[f"requested_delta/d{dim}_{unit}_mean"] = (
                            float((predicted[..., dim] * valid).sum() / count) * scale
                        )
        return loss, metrics

    def forward_actor(self, batch):
        inputs = batch["forward_inputs"]
        valid = inputs["valid_mask"].bool()
        if getattr(self, "update_bound", None) is not None:
            from enactive.training.rl.common.rlt_update_bound import cpu_batch

            self._bound_batches.append(cpu_batch(batch["curr_obs"], valid))
        self._rlt_valid_mask = valid
        obs = self._sampling_observation(batch["curr_obs"])
        adapted = {**batch, "curr_obs": {**obs, "valid_mask": valid}}
        self._rlt_actor_obs = adapted["curr_obs"]
        self._rlt_human_supervision = None
        if "actor_bc_normalized" in inputs:
            self._rlt_human_supervision = inputs["actor_bc_normalized"], inputs["source_human"].bool()
        try:
            return super().forward_actor(adapted)
        finally:
            self._rlt_actor_obs = None
            self._rlt_valid_mask = None
            self._rlt_human_supervision = None
            if self.cfg.algorithm.get("bc_target_source", "reference") == "initial_actor":
                self._bc_teacher_reference = None

    def _sampling_observation(self, obs):
        training = self.cfg.get("training", {})
        if not any(
            key in training
            for key in ("online_ramp_updates", "online_q_warmup_updates", "online_exploration_max_scale")
        ):
            return obs
        return {**obs, "_rlt_sampling_scale": exploration_scale(training, self.update_step)}

    def _next_actions_for_critic_target(self, next_obs):
        return super()._next_actions_for_critic_target(self._sampling_observation(next_obs))

    def forward_critic(self, batch):
        valid = batch["forward_inputs"]["valid_mask"].bool()
        if bool(valid.all()):
            loss, metrics = super().forward_critic(batch)
        else:
            obs, next_obs = batch["curr_obs"], batch["next_obs"]
            with torch.no_grad():
                next_actions, _, _ = self._next_actions_for_critic_target(next_obs)
                next_q = self._min_twin_q(
                    self.target_model(forward_type=ForwardType.SAC_Q, obs=next_obs, actions=next_actions)
                )
                target = discounted_target(
                    batch["rewards"],
                    valid,
                    batch["forward_inputs"]["bootstrap"],
                    next_q,
                    float(self.cfg.algorithm.gamma),
                )
            data_q = self.model(
                forward_type=ForwardType.SAC_Q, obs={**obs, "valid_mask": valid}, actions=batch["actions"]
            )
            loss, metrics = F.mse_loss(data_q, target.expand_as(data_q)), {"q_data": float(data_q.detach().mean())}
        sampled_rewards = batch["rewards"][valid]
        metrics.update(
            sampled_positive_reward_fraction=float((sampled_rewards > 0).float().mean()),
            sampled_zero_reward_fraction=float((sampled_rewards == 0).float().mean()),
        )
        if "source_human" in batch["forward_inputs"]:
            metrics["sampled_human_fraction"] = float(batch["forward_inputs"]["source_human"].float().mean())
        return loss, metrics
