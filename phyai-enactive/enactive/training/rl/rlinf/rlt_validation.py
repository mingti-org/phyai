"""Robot-free replay validation using the production RLinf actor worker."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf

from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.launcher import build_rlinf_config, resolve_rlinf_root
from enactive.training.rl.run import resolve_config_path


def load_replay_validation_config(config_path: str | Path, *, repo_root: Path) -> dict:
    config = load_rl_config(resolve_config_path(config_path, repo_root=repo_root), repo=repo_root)
    validate_rl_config(config)
    if config['algorithm']['name'] != 'rlt_ac' or not config['training'].get('candidate_guard'):
        raise ValueError('Replay validation requires guarded RLT configuration')
    if config['training'].get('resume_dir') or not config['training'].get('replay_import'):
        raise ValueError('Replay validation starts from actor initialization and explicit replay import')
    return config


def replay_validation_checks(reports: list[dict], rounds: int, *, projection_required: bool,
                             projected_restore_round: int | None) -> dict[str, bool]:
    def accepted(report):
        return bool(report.get('admission') and report['admission']['passed'])
    after_restore = (projected_restore_round is not None and len(reports) > projected_restore_round
                     and accepted(reports[projected_restore_round])
                     and reports[projected_restore_round]['status']['actor_applied_updates'] >
                     reports[projected_restore_round-1]['status']['actor_applied_updates'])
    return {'all_rounds_accepted': len(reports) == rounds and all(accepted(r) for r in reports),
            'restore_then_update': len(reports) > 1 and accepted(reports[1]) and
                reports[1]['status']['critic_updates'] > reports[0]['status']['critic_updates'],
            'projection_restore_then_update': not projection_required or after_restore}


def validate_replay_updates(config_path: str | Path, output: str | Path, *, repo_root: str | Path,
                            seeds: list[int], rounds: int = 20) -> dict:
    if rounds < 2 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('At least two validation rounds and unique seeds are required')
    repo_root = Path(repo_root).expanduser().resolve()
    config_path = resolve_config_path(config_path, repo_root=repo_root)
    load_replay_validation_config(config_path, repo_root=repo_root)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in seeds:
        # RLinf Cluster retains node placement state. A new interpreter per seed
        # avoids binding a worker to a Ray node from a prior, shut-down cluster.
        process = subprocess.run([sys.executable, '-m', __name__, '--config', str(config_path),
            '--output', str(root), '--repo-root', str(repo_root),
            '--seed', str(seed), '--rounds', str(rounds)], check=False)
        result_path = root/f'seed-{seed}'/'result.json'
        if process.returncode not in (0, 1) or not result_path.is_file():
            raise RuntimeError(f'Replay validation worker failed for seed {seed}')
        results.append(json.loads(result_path.read_text()))
    summary = {'passed': all(r['passed'] for r in results), 'seeds': results,
               'scope': 'real replay and production RLinf updates; no environment or rollout workers'}
    (root/'result.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary


def _validate_seed(config_path: str | Path, output: str | Path, *, repo_root: str | Path,
                   seed: int, rounds: int) -> dict:
    repo_root = Path(repo_root).expanduser().resolve()
    config_path = resolve_config_path(config_path, repo_root=repo_root)
    config = load_replay_validation_config(config_path, repo_root=repo_root)
    cfg = OmegaConf.create(build_rlinf_config(config, config_path=config_path,
        rlinf_root=resolve_rlinf_root(repo_root, config), evaluate=False))
    root = Path(output).resolve()
    if (root/f'seed-{seed}').exists():
        raise ValueError('Refuse to overwrite an existing seed validation')
    from enactive.training.rl.entrypoint import _prepare_local_ray_isolation
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    import ray
    seed_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    seed_root = root/f'seed-{seed}'
    seed_cfg.runner.logger.log_path = str(seed_root)
    seed_cfg.training.seed = seed_cfg.actor.seed = seed
    seed_cfg.training.wandb = {'enabled': False}
    _prepare_local_ray_isolation(seed_cfg)
    cluster = Cluster(cluster_cfg=seed_cfg.cluster, distributed_log_dir=None)
    placement = HybridComponentPlacement(seed_cfg, cluster)
    group = EnactiveRLTActorWorker.create_group(seed_cfg).launch(cluster, name=seed_cfg.actor.group_name,
        placement_strategy=placement.get_strategy('actor'))
    reports = []
    projected_restore_round = None
    try:
        group.init_worker().wait()
        initial = group.status().wait()[0]
        for index in range(rounds):
            folder = seed_root/f'round-{index+1:04d}'
            report = group.validate_replay_round(str(folder)).wait()[0]
            reports.append(report)
            if not report['admission'] or not report['admission']['passed']:
                restored = group.load_state(str(folder/'decided')).wait()[0]
                probe = group.validate_replay_round(str(folder/'paused-probe')).wait()[0]['status']
                if not restored['training_paused'] or probe['critic_updates'] != restored['critic_updates']:
                    raise RuntimeError('Rejected candidate resumed optimization after restore')
                break
            projected = report['status'].get('actor_projected_updates', 0) > 0
            if index == 0 or (projected and projected_restore_round is None):
                # Complete production checkpoint restore, including optimizer,
                # target critic, replay RNG and accepted actor, then update again.
                restored = group.load_state(str(folder/'decided')).wait()[0]
                for key in ('policy_version', 'critic_updates', 'actor_updates',
                            'replay_episodes', 'replay_size', 'training_paused',
                            *(['actor_applied_updates', 'actor_rejected_updates', 'actor_update_minimum_scale', 'actor_projected_updates']
                              if seed_cfg.training.get('actor_update_bound') else [])):
                    if restored[key] != report['status'][key]:
                        raise RuntimeError(f'Restore continuity failed: {key}')
                if projected:
                    projected_restore_round = index+1
        checks = replay_validation_checks(reports, rounds,
            projection_required=bool((seed_cfg.training.get('actor_update_bound') or {}).get('direction_projection')),
            projected_restore_round=projected_restore_round)
        result = {'seed': seed, 'initial': initial, 'rounds': reports,
                  'passed': all(checks.values()), 'checks': checks,
                  'robot_connected': False, 'restore_then_update': len(reports) > 1,
                  'projected_restore_round': projected_restore_round,
                  'projected_restore_then_update': projected_restore_round is not None and len(reports) > projected_restore_round}
        (seed_root/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    finally:
        try:
            group.stop().wait()
        finally:
            try:
                for rank in group.worker_info_list:
                    ray.kill(rank.worker, no_restart=True)
            finally:
                ray.shutdown()
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repo-root', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--rounds', required=True, type=int)
    args = parser.parse_args()
    result = _validate_seed(args.config, args.output, repo_root=args.repo_root, seed=args.seed, rounds=args.rounds)
    raise SystemExit(0 if result['passed'] else 1)
