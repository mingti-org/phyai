"""Offline RLT actor imitation on frozen features using the shared VLA Trainer."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, default_collate



def masked_mean(value, mask):
    return value.masked_select(mask[..., None]).sum() / (mask.sum().clamp_min(1) * value.shape[-1])


def grouped_reference_mse(error, valid_mask, joint_mask):
    """Shared group means, excluding padding identically offline and online."""
    if not joint_mask.any() or joint_mask.all():
        raise ValueError('Grouped BC requires both joint and gripper dimensions')
    return {'joint': masked_mean(error[..., joint_mask].square(), valid_mask),
            'gripper': masked_mean(error[..., ~joint_mask].square(), valid_mask)}


class RLTImitationModel(nn.Module):
    """Training-only component wrapper; public inference remains RLTActor."""
    def __init__(self, actor, weights, *, reference_intervention_prob=0.0):
        super().__init__()
        self.actor = actor
        self.reference_intervention_prob = float(reference_intervention_prob)
        if not math.isfinite(self.reference_intervention_prob) or not 0 <= self.reference_intervention_prob <= 1:
            raise ValueError('reference_intervention_prob must be in [0, 1]')
        groups = {'joint': 1.0, 'gripper': 1.0} if actor.encoding.uses_proprio_anchor else {'action': 1.0}
        self.weights = {**groups, 'velocity': 0.0, 'acceleration': 0.0, **weights}
        if set(self.weights) != set(groups) | {'velocity', 'acceleration'}:
            raise ValueError('Unknown imitation loss weight')
        if any(not math.isfinite(float(v)) or float(v) < 0 for v in self.weights.values()):
            raise ValueError('Imitation weights must be finite and nonnegative')
        if any(self.weights[name] <= 0 for name in groups):
            raise ValueError('Action imitation group weights must be positive')
        if actor.encoding.uses_proprio_anchor and (not actor.encoding.delta_mask.any() or actor.encoding.delta_mask.all()):
            raise ValueError('Imitation requires joint and gripper action dimensions')

    def forward(self, obs, valid_mask):
        if self.training and self.reference_intervention_prob:
            # Supervised counterfactual only: decode donor coordinates at the current anchor.
            # Never write these synthetic requests into physical transition replay.
            normalized = self.actor.reference(obs).detach()
            donor = normalized[torch.randperm(len(normalized), device=normalized.device)]
            use_donor = torch.rand(len(normalized), 1, 1, device=normalized.device) < self.reference_intervention_prob
            reference = torch.where(use_donor, donor, normalized)
            source = self.actor.encoding.decode(reference, obs['proprio'])
            full_reference = obs['ref_chunk'].clone()
            full_reference[:, :self.actor.chunk_size] = source
            obs = {**obs, 'ref_chunk': full_reference}
        predicted = self.actor(obs, deterministic=True, reference_dropout=0.0)
        reference = self.actor.reference(obs).detach()
        error = predicted - reference
        if self.actor.encoding.uses_proprio_anchor:
            joint = self.actor.encoding.delta_mask
            losses = grouped_reference_mse(error, valid_mask, joint)
            derivative_error = error[..., joint]
        else:
            losses = {'action': masked_mean(error.square(), valid_mask)}
            derivative_error = error
        # Match teacher derivatives; do not flatten legitimate fast motion to zero.
        for name, order in (('velocity', 1), ('acceleration', 2)):
            mask = valid_mask[:, order:].clone()
            for offset in range(order):
                mask &= valid_mask[:, offset:valid_mask.shape[1] - order + offset]
            losses[name] = masked_mean(torch.diff(derivative_error, n=order, dim=1).square(), mask)
        loss = sum(float(self.weights[k]) * v for k, v in losses.items())
        return {'loss': loss, 'loss_action': loss, **{f'imitation_{k}': v.detach() for k, v in losses.items()}}


def validate_holdout_thresholds(thresholds, *, anchored: bool) -> dict:
    required = ({'max_joint_mae_rad', 'max_joint_error_rad', 'max_gripper_mae_m',
                 'max_second_diff_ratio', 'min_reference_response_gain'} if anchored else
                {'max_action_mae', 'max_action_error', 'min_reference_response_gain'})
    if (not isinstance(thresholds, dict) or set(thresholds) != required
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in thresholds.values())):
        raise ValueError('Explicit positive holdout thresholds are required')
    return thresholds


@torch.no_grad()
def evaluate_actor(actor, dataset, thresholds, *, batch_size=256):
    """Score joint targets in robot units, or direct commands in normalized coordinates."""
    anchored = actor.encoding.uses_proprio_anchor
    validate_holdout_thresholds(thresholds, anchored=anchored)
    device = next(actor.parameters()).device
    was_training = actor.training
    actor.eval()
    try:
        dimensions = actor.encoding.delta_mask if anchored else torch.ones(actor.action_dim, device=device, dtype=torch.bool)
        error_sum = torch.zeros(actor.action_dim, device=device, dtype=torch.float64)
        second_sum = torch.zeros_like(error_sum)
        max_error, reference_second_sum, gain_sum = 0.0, 0.0, 0.0
        outside_reference, max_reference = 0, 0.0
        temporal_support, valid_steps = 0, 0
        for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=default_collate,
                                generator=torch.Generator().manual_seed(0)):
            obs = {key: value.to(device) for key, value in batch['obs'].items()}
            valid = batch['valid_mask'].to(device)
            predicted = actor(obs, deterministic=True)
            reference = actor.reference(obs)
            measured = actor.encoding.decode_robot(predicted, obs['proprio']) if anchored else predicted
            teacher = actor.encoding.decode_robot(reference, obs['proprio']) if anchored else reference
            error = (measured - teacher)[valid].abs()
            error_sum += error.sum(0, dtype=torch.float64)
            max_error = max(max_error, float(error[:, dimensions].max()))
            if not anchored:
                absolute_reference = reference[valid].abs()
                outside_reference += int((absolute_reference > 1).sum())
                max_reference = max(max_reference, float(absolute_reference.max()))
            valid_steps += len(error)
            mask = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
            second_sum += torch.diff(measured, n=2, dim=1).abs()[mask].sum(0, dtype=torch.float64)
            reference_second_sum += float(torch.diff(teacher[..., dimensions], n=2, dim=1).abs()[mask].sum())
            temporal_support += int(mask.sum())
            changed = {**obs, 'ref_chunk': obs['ref_chunk'].clone()}
            amount = 0.1 * actor.encoding.scale / actor.encoding.source_to_robot_scale
            changed['ref_chunk'][..., dimensions] += amount[dimensions]
            response = actor(changed, deterministic=True) - predicted
            gain_sum += float((response[..., dimensions][valid] / 0.1).sum())
        mae = error_sum / valid_steps
        second_mean = second_sum / max(1, temporal_support)
        metrics = {'reference_response_gain': gain_sum / (valid_steps * int(dimensions.sum())),
                   'temporal_support': temporal_support}
        checks = {'reference_response': metrics['reference_response_gain'] >= thresholds['min_reference_response_gain']}
        if anchored:
            # The floor avoids treating near-static teacher noise as a physical tolerance.
            teacher_second = reference_second_sum / max(1, temporal_support * int(dimensions.sum()))
            ratio = float(second_mean[dimensions].mean()) / max(1e-3, teacher_second)
            metrics.update(joint_mae_rad=float(mae[dimensions].mean()), joint_max_error_rad=max_error,
                           gripper_mae_m=float(mae[~dimensions].mean()), per_dimension_mae=mae.tolist(),
                           per_dimension_second_diff_rad=second_mean.tolist(),
                           second_diff_ratio=ratio, second_diff_denominator_floor_rad=1e-3)
            checks.update(joint_mae=metrics['joint_mae_rad'] <= thresholds['max_joint_mae_rad'],
                          joint_max_error=max_error <= thresholds['max_joint_error_rad'],
                          gripper_mae=metrics['gripper_mae_m'] <= thresholds['max_gripper_mae_m'],
                          smoothness=temporal_support > 0 and ratio <= thresholds['max_second_diff_ratio'])
        else:
            metrics.update(action_mae_normalized=float(mae.mean()), action_max_error_normalized=max_error,
                           per_dimension_mae_normalized=mae.tolist(),
                           per_dimension_second_diff_normalized=second_mean.tolist(),
                           reference_outside_fraction=outside_reference / (valid_steps * actor.action_dim),
                           reference_max_abs_normalized=max_reference)
            checks.update(action_mae=metrics['action_mae_normalized'] <= thresholds['max_action_mae'],
                          action_max_error=max_error <= thresholds['max_action_error'],
                          reference_representable=actor.output_activation == 'identity' or outside_reference == 0)
        return {'episode_ids': dataset.episode_ids, 'metrics': metrics, 'thresholds': thresholds,
                'checks': checks, 'passed': all(checks.values()),
                'scope': 'episode holdout, deterministic offline predictions; not physical acceptance'}
    finally:
        actor.train(was_training)
