"""Physical output bounds around the existing Adam step, on training observations."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch.func import functional_call

from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, collate_features


LIMITS = ('max_joint_step_rad', 'max_gripper_step_m',
          'max_joint_second_diff_step_rad', 'max_joint_drift_rad',
          'max_gripper_drift_m', 'max_joint_second_diff_increase_rad')


def validate_update_bound(spec: dict) -> None:
    required = {'features', 'episode_ids', 'anchor_samples', 'anchor_seed', 'max_backtracks', *LIMITS}
    if set(spec)-{'direction_projection'} != required:
        raise ValueError('actor_update_bound requires explicit training anchors and physical limits')
    for key in LIMITS:
        if not math.isfinite(float(spec[key])) or float(spec[key]) <= 0:
            raise ValueError(f'actor_update_bound.{key} must be positive and finite')
    for key, lo, hi in [('anchor_samples', 2, 100000), ('max_backtracks', 0, 20), ('anchor_seed', 0, 2**63-1)]:
        value = spec[key]
        if isinstance(value, bool) or int(value) != value or not lo <= int(value) <= hi:
            raise ValueError(f'actor_update_bound.{key} must be an integer in [{lo}, {hi}]')
    ids = spec['episode_ids']
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Update anchors require unique explicit training episodes')
    projection = spec.get('direction_projection')
    if projection is not None:
        if set(projection) != {'max_iterations', 'margin_fraction', 'replay_scope'}:
            raise ValueError('Direction projection requires max_iterations, margin_fraction and replay_scope')
        if projection['replay_scope'] != 'window_all':
            raise ValueError('Direction projection must constrain all reliable replay-window observations')
        count = projection['max_iterations']
        if isinstance(count, bool) or int(count) != count or not 1 <= int(count) <= 128:
            raise ValueError('Projection max_iterations must be an integer in [1, 128]')
        margin = float(projection['margin_fraction'])
        if not math.isfinite(margin) or not 0 < margin < .1:
            raise ValueError('Projection margin_fraction must be in (0, .1)')


def update_bound_anchors(spec: dict, contract: dict, guard: dict) -> tuple[dict, str]:
    validate_update_bound(spec)
    data = RLTFeatureDataset(spec['features'], spec['episode_ids'])
    config = {k: v for k, v in contract['actor'].items() if k != 'input_normalization'}
    if data.manifest['feature'] != contract['feature'] or data.manifest['actor_config'] != config:
        raise ValueError('Update anchors have incompatible feature/action semantics')
    from enactive.training.rl.common.rlt_offline_data import feature_selection_identity, require_disjoint_features
    for entry in guard['datasets']:
        if entry['kind'] == 'features':
            holdout = RLTFeatureDataset(entry['path'], entry.get('episode_ids'))
            require_disjoint_features(feature_selection_identity(data), feature_selection_identity(holdout))
    count = int(spec['anchor_samples'])
    if count > len(data):
        raise ValueError('Update anchor count exceeds selected training observations')
    indices = torch.linspace(0, len(data)-1, count).long().tolist()
    batch = collate_features([data[i] for i in indices])
    identity = {'manifest': data.manifest['digest'], 'episode_ids': data.episode_ids,
                'samples': [data.entries[i]['sha256'] for i in indices], 'spec': dict(spec)}
    return batch, contract_digest(identity)


def initialize_adam_state(optimizer: torch.optim.Adam | torch.optim.AdamW) -> None:
    """Materialize a fresh optimizer at step zero before hooks or offloading.

    DCP requires state for every trainable parameter when saving multiple
    optimizers. A rejected first actor update must therefore restore explicit
    zero moments, not an empty state alongside an already updated critic.
    Let Adam create its own state layout, then undo the dummy step counter.
    """
    if optimizer.state:
        raise ValueError('Adam state must be initialized before its first update')
    settings = [(group['lr'], group['weight_decay']) for group in optimizer.param_groups]
    try:
        for group in optimizer.param_groups:
            group['lr'], group['weight_decay'] = 0.0, 0.0
            for parameter in group['params']:
                parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
    finally:
        for group, (lr, decay) in zip(optimizer.param_groups, settings, strict=True):
            group['lr'], group['weight_decay'] = lr, decay
        optimizer.zero_grad(set_to_none=True)


def cpu_batch(obs: dict[str, torch.Tensor], valid: torch.Tensor) -> dict:
    return {'obs': {k: obs[k].detach().float().cpu().clone() for k in ('z_rl', 'proprio', 'ref_chunk')},
            'valid_mask': valid.detach().bool().cpu().clone()}


class RLTUpdateBound:
    """Interpolate an Adam proposal; moments advance once only for a kept step.

    The caller owns the optimizer and FSDP state gather. No optimizer, model,
    reward replay, or robot lifecycle is created here. Current RLT validates one
    rank before launch; callers must not use rank-local decisions in multi-rank.
    """
    def __init__(self, actor, anchors, spec, *, apply_actor_state=None):
        self.actor = actor.cpu().eval()
        self.spec = dict(spec)
        self.apply_actor_state = apply_actor_state
        if spec.get('direction_projection') and apply_actor_state is None:
            raise ValueError('Direction projection requires native actor-state application')
        self.initial = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        self.anchors = cpu_batch(anchors['obs'], anchors['valid_mask'])
        # The same supervised donor intervention used by actor initialization.
        # Local generator and functional forwards never consume learner RNG.
        with torch.no_grad():
            reference = actor.reference(self.anchors['obs'])
            permutation = torch.randperm(len(reference), generator=torch.Generator().manual_seed(int(spec['anchor_seed'])))
            changed = {k: v.clone() for k, v in self.anchors['obs'].items()}
            changed['ref_chunk'][:, :actor.chunk_size] = actor.encoding.decode(reference[permutation], changed['proprio'])
            self.anchors = {'obs': {k: torch.cat((self.anchors['obs'][k], changed[k])) for k in changed},
                            'valid_mask': self.anchors['valid_mask'].repeat(2, 1)}
        self.applied = self.rejected = 0
        self.last = {}
        self.minimum_scale = 1.0
        self.exhausted = False
        self.projected_updates = 0
        self.replay_anchors = None

    def worst_constraint(self, outputs: list[torch.Tensor]) -> dict | None:
        """Identify a violated scalar physical constraint on training data only."""
        joint = self.actor.encoding.delta_mask
        worst = None
        for bucket, (batch, value, before, initial) in enumerate(zip(
                self.batches, outputs, self.before_outputs, self.initial_outputs, strict=True)):
            valid = batch['valid_mask']
            temporal = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
            candidates = []
            for kind, other in [('step', before), ('drift', initial)]:
                change = value-other
                for group, axes, unit in [('joint', joint, 'rad'), ('gripper', ~joint, 'm')]:
                    key = f'max_{group}_{kind}_{unit}'
                    candidates.append((key, change.abs(), valid[..., None] & axes[None, None], change))
            if temporal.any():
                current_d2 = torch.diff(value, n=2, dim=1)
                step_d2 = current_d2-torch.diff(before, n=2, dim=1)
                increase = current_d2.abs()-torch.diff(initial, n=2, dim=1).abs()
                mask = temporal[..., None] & joint[None, None]
                candidates.extend([('max_joint_second_diff_step_rad', step_d2.abs(), mask, step_d2),
                                   ('max_joint_second_diff_increase_rad', increase, mask, current_d2)])
            for key, amount, mask, signed in candidates:
                amount = amount.masked_fill(~mask, -torch.inf)
                index = int(amount.argmax())
                violation = float(amount.flatten()[index])-float(self.spec[key])
                ratio = violation/float(self.spec[key])
                if ratio > 0 and (worst is None or ratio > worst['ratio']):
                    width, horizon = value.shape[-1], amount.shape[1]
                    worst = {'key': key, 'bucket': bucket, 'row': index//(width*horizon),
                             'time': (index//width) % horizon, 'dim': index % width,
                             'sign': float(signed.flatten()[index].sign()), 'violation': violation, 'ratio': ratio}
        return worst

    def project_direction(self, state: dict, outputs: list[torch.Tensor]) -> tuple[dict | None, dict | None, int]:
        """Correct the proposal's private output-head rows near active budgets.

        Each correction follows the exact scalar constraint gradient at the
        trial point. Backbone, critic, BC/Q objective and optimizer are untouched.
        Nonlinear feasibility is recomputed after every correction; linearized
        feasibility never substitutes for the existing exact bound check.
        """
        config = self.spec['direction_projection']
        head_names = ('actor_mean.weight', 'actor_mean.bias')
        current = {**state, **{k: state[k].clone() for k in head_names}}
        for iteration in range(int(config['max_iterations'])):
            active = self.worst_constraint(outputs)
            if active is None:
                return current, self.measurements(outputs), iteration
            batch = self.batches[active['bucket']]
            row, time, dim, sign = (active[k] for k in ('row', 'time', 'dim', 'sign'))
            obs = {k: v[row:row+1] for k, v in batch['obs'].items()}
            with torch.enable_grad():
                differentiable = {**current, **{k: current[k].detach().requires_grad_() for k in head_names}}
                normalized = functional_call(self.actor, differentiable, (obs,),
                    {'deterministic': True, 'reference_dropout': 0.0})
                physical = self.actor.encoding.decode_robot(normalized, obs['proprio'])
                scalar = physical[0, time, dim]
                if 'second_diff' in active['key']:
                    scalar = physical[0, time, dim]-2*physical[0, time+1, dim]+physical[0, time+2, dim]
                gradients = torch.autograd.grad(sign*scalar, [differentiable[k] for k in head_names])
            norm2 = sum(float(g.square().sum()) for g in gradients)
            if not math.isfinite(norm2) or norm2 <= 1e-20:
                return None, None, iteration
            inward = float(config['margin_fraction'])*float(self.spec[active['key']])
            amount = (active['violation']+inward)/norm2
            for key, gradient in zip(head_names, gradients, strict=True):
                current[key] = (current[key]-amount*gradient).detach()
            outputs = [self.physical(current, b) for b in self.batches]
            if any(not torch.isfinite(value).all() for value in outputs):
                return None, None, iteration+1
        values = self.measurements(outputs)
        if values is not None and all(values[k] <= float(self.spec[k]) for k in LIMITS):
            return current, values, int(config['max_iterations'])
        return None, None, int(config['max_iterations'])

    @torch.no_grad()
    def physical(self, state: dict, batch: dict) -> torch.Tensor:
        values = functional_call(self.actor, state, (batch['obs'],), {'deterministic': True, 'reference_dropout': 0.0})
        return self.actor.encoding.decode_robot(values, batch['obs']['proprio'])

    def begin(self, optimizer: torch.optim.Optimizer, state: dict, batches: list[dict]) -> None:
        if not batches:
            raise RuntimeError('Bounded actor step is missing its training observations')
        if self.spec.get('direction_projection') and self.replay_anchors is None:
            raise RuntimeError('Direction projection is missing full reliable replay-window observations')
        self.parameters = [p for group in optimizer.param_groups for p in group['params']]
        self.old_parameters = [p.detach().clone() for p in self.parameters]
        self.old_optimizer = deepcopy(optimizer.state_dict())
        self.before = {k: v.detach().cpu().clone() for k, v in state.items()}
        self.batches = [self.anchors, *([self.replay_anchors] if self.replay_anchors is not None else []), *batches]
        self.before_outputs = [self.physical(self.before, b) for b in self.batches]
        self.initial_outputs = [self.physical(self.initial, b) for b in self.batches]

    def measurements(self, outputs: list[torch.Tensor]) -> dict | None:
        joint = self.actor.encoding.delta_mask
        result = dict.fromkeys(LIMITS, 0.0)
        for batch, value, before, initial in zip(self.batches, outputs, self.before_outputs, self.initial_outputs, strict=True):
            valid = batch['valid_mask']
            d2_valid = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
            for kind, other in [('step', before), ('drift', initial)]:
                change = value-other
                result[f'max_joint_{kind}_rad'] = max(result[f'max_joint_{kind}_rad'], float(change[valid][:, joint].abs().max()))
                result[f'max_gripper_{kind}_m'] = max(result[f'max_gripper_{kind}_m'], float(change[valid][:, ~joint].abs().max()))
                if d2_valid.any() and kind == 'step':
                    result['max_joint_second_diff_step_rad'] = max(result['max_joint_second_diff_step_rad'],
                        float(torch.diff(change[..., joint], n=2, dim=1)[d2_valid].abs().max()))
            if d2_valid.any():
                increase = (torch.diff(value[..., joint], n=2, dim=1).abs()
                            - torch.diff(initial[..., joint], n=2, dim=1).abs()).clamp_min(0)
                result['max_joint_second_diff_increase_rad'] = max(result['max_joint_second_diff_increase_rad'],
                    float(increase[d2_valid].max()))
            if not torch.isfinite(value).all():
                return None
        return result

    @torch.no_grad()
    def finish(self, optimizer: torch.optim.Optimizer, proposal: dict) -> dict:
        proposal = {k: v.detach().cpu() for k, v in proposal.items()}
        scale, selected, attempts = 0.0, None, 0
        previously_exhausted = self.exhausted
        full_trial = last_trial = None
        projected_state = None
        projection_iterations = 0
        if not self.exhausted:
            for attempt in range(int(self.spec['max_backtracks'])+1):
                alpha = 2.0**(-attempt)
                state = {k: self.before[k]+alpha*(value-self.before[k]) if value.is_floating_point() else value
                         for k, value in proposal.items()}
                outputs = [self.physical(state, b) for b in self.batches]
                values = self.measurements(outputs)
                if attempt == 0:
                    full_trial = values
                last_trial = values
                attempts = attempt
                if values is not None and all(values[k] <= float(self.spec[k]) for k in LIMITS):
                    scale, selected = alpha, values
                    break
                # First bound the proposal's single-step magnitude, then repair
                # its direction at cumulative budget faces. Large raw steps are
                # backtracked rather than spending many projection iterations.
                step_keys = [k for k in LIMITS if '_step_' in k]
                if (values is not None and self.spec.get('direction_projection')
                        and all(values[k] <= float(self.spec[k]) for k in step_keys)):
                    corrected, checked, iterations = self.project_direction(state, outputs)
                    projection_iterations += iterations
                    if corrected is not None:
                        scale, selected, projected_state = alpha, checked, corrected
                        break
        for p, old in zip(self.parameters, self.old_parameters, strict=True):
            if scale:
                p.copy_(old+scale*(p-old))
            else:
                p.copy_(old)
        if projected_state is not None:
            actual_state = self.apply_actor_state(projected_state)
            actual = self.measurements([self.physical(actual_state, b) for b in self.batches])
            if actual is None or any(actual[k] > float(self.spec[k]) for k in LIMITS):
                scale, selected, projected_state = 0.0, None, None
            else:
                selected = actual
        if scale and all(torch.equal(p, old) for p, old in zip(self.parameters, self.old_parameters, strict=True)):
            scale = 0.0
        if scale:
            self.applied += 1
            self.minimum_scale = min(self.minimum_scale, scale)
            self.projected_updates += int(projected_state is not None)
        else:
            # Rejected proposal is a transaction: do not keep new Adam moments.
            for p, old in zip(self.parameters, self.old_parameters, strict=True):
                p.copy_(old)
            optimizer.load_state_dict(self.old_optimizer)
            self.rejected += 1
            self.exhausted = True
        self.last = {'scale': scale, 'backtracks': attempts, 'applied': int(bool(scale)),
                     'projected': int(projected_state is not None), 'projection_iterations': projection_iterations,
                     'budget_exhausted': int(not bool(scale)),
                     'nonfinite_proposal': int(full_trial is None and not previously_exhausted),
                     **(selected or dict.fromkeys(LIMITS, 0.0))}
        if full_trial is not None:
            self.last.update({f'proposal/{k}': v for k, v in full_trial.items()})
        if not scale and last_trial is not None:
            self.last.update({f'minimum_trial/{k}': v for k, v in last_trial.items()})
            self.last.update({f'failed/{k}': int(last_trial[k] > float(self.spec[k])) for k in LIMITS})
        del self.parameters, self.old_parameters, self.old_optimizer, self.before
        del self.batches, self.before_outputs, self.initial_outputs
        return dict(self.last)

    def state_dict(self) -> dict:
        return {'initial_actor': self.initial, 'applied': self.applied, 'rejected': self.rejected,
                'last': self.last, 'minimum_scale': self.minimum_scale, 'exhausted': self.exhausted,
                'projected_updates': self.projected_updates}

    def load_state_dict(self, state: dict) -> None:
        if set(state['initial_actor']) != set(self.initial) or any(
                not torch.equal(v, state['initial_actor'][k].cpu()) for k, v in self.initial.items()):
            raise ValueError('Update-bound initial actor changed on restore')
        self.applied, self.rejected = int(state['applied']), int(state['rejected'])
        self.last = dict(state['last'])
        self.minimum_scale = float(state['minimum_scale'])
        self.exhausted = bool(state['exhausted'])
        self.projected_updates = int(state.get('projected_updates', 0))
