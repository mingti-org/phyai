"""Actual CUDA FSDP projection and distributed offline Trainer resume."""
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import yaml

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_offline_data import write_feature_cache
from enactive.training.rl.common.rlt_update_bound import LIMITS, RLTUpdateBound
from tools.ci.test_rlt_update_bound import config, spec


def _assert_training_state_equal(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_training_state_equal(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_training_state_equal(left, right)
    elif isinstance(actual, str) or actual is None:
        assert actual == expected
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fsdp_projected_update_and_restore(tmp_path):
    if os.environ.get("ENACTIVE_RLT_TEST_DEVICE") != "cuda":
        pytest.skip("Set ENACTIVE_RLT_TEST_DEVICE=cuda for the CUDA RLT contracts")
    assert torch.cuda.is_available(), "CUDA RLT contracts require an allocated GPU"
    torch.cuda.set_device(0)
    torch.manual_seed(123)
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        actor = RLTActor(**config())
        actor.requires_grad_(False)
        actor.actor_mean.bias.requires_grad_(True)
        with torch.no_grad():
            actor.actor_mean.weight.zero_()
            actor.actor_mean.bias.zero_()
        initial = deepcopy(actor)
        batch = {
            "obs": {"z_rl": torch.randn(2, 4), "proprio": torch.zeros(2, 2),
                    "ref_chunk": torch.tensor([0., .05]).expand(2, 5, 2).clone()},
            "valid_mask": torch.tensor([[True] * 5, [True, True, False, False, False]]),
        }
        model = FSDP(actor.to("cuda"), device_id=0, use_orig_params=True)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.0001)
        settings = spec(direction_projection={"max_iterations": 64, "margin_fraction": .01,
                                              "replay_scope": "window_all"})

        def state():
            return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        def apply(values):
            model.load_state_dict(values)
            return state()

        bound = RLTUpdateBound(initial, batch, settings, apply_actor_state=apply)
        bound.replay_anchors = batch
        optimizer.register_step_pre_hook(lambda opt, args, kwargs: bound.begin(opt, state(), [batch]))
        optimizer.register_step_post_hook(lambda opt, args, kwargs: bound.finish(opt, state()))
        active = state()
        active["actor_mean.bias"].reshape(5, 2)[2, 0] = .000499 / (2 * .8)
        apply(active)
        before = bound.physical(state(), batch)
        values = model({key: value.to("cuda") for key, value in batch["obs"].items()})
        loss = -(values[:, 2, 0].mean() + values[..., 1].mean())
        loss.backward()
        optimizer.step()
        after = bound.physical(state(), batch)
        assert bound.applied == 1 and bound.rejected == 0 and bound.projected_updates == 1
        assert all(bound.last[key] <= settings[key] for key in LIMITS)
        assert (after - before)[batch["valid_mask"]][:, 1].mean() > 0
        checkpoint = {"model": state(), "optimizer": FSDP.optim_state_dict(model, optimizer),
                      "bound": bound.state_dict()}
        torch.save(checkpoint, tmp_path / "projected.pt")
        restored = torch.load(tmp_path / "projected.pt", weights_only=False)
        apply(restored["model"])
        optimizer.load_state_dict(FSDP.optim_state_dict_to_load(model, optimizer, restored["optimizer"]))
        bound.load_state_dict(restored["bound"])
        assert bound.projected_updates == 1
        assert all(torch.equal(value, state()[key]) for key, value in restored["model"].items())
        assert optimizer.state[actor.actor_mean.bias]["step"].item() == 1
    finally:
        dist.destroy_process_group()


def test_two_gpu_actor_initialization_cli_resume_is_exact(tmp_path):
    if os.environ.get('ENACTIVE_RUN_RLT_DDP_TEST') != '1':
        pytest.skip('Set ENACTIVE_RUN_RLT_DDP_TEST=1 for two-GPU offline Actor resume')
    assert torch.cuda.device_count() >= 2, 'Enabled RLT DDP regression requires two allocated GPUs'
    from safetensors.torch import load_file

    rows = []
    for episode in range(4):
        for step in range(4):
            proprio = torch.tensor([episode * .1 + step * .01, .04])
            reference = proprio.repeat(5, 1)
            reference[:, 0] += torch.arange(5).square() * (.002 * (episode + 1) + .001 * step)
            rows.append({'episode_id': str(episode), 'frame_index': step,
                'obs': {'z_rl': torch.full((4,), float(episode + step)),
                        'proprio': proprio, 'ref_chunk': reference},
                'valid_mask': torch.arange(5) < (3 if step == 3 else 5)})
    features = tmp_path / 'features'
    write_feature_cache(rows, features, actor_config=config(), feature={'version': FEATURE_IDENTITY_VERSION, 'fixture': 'ddp-resume'},
                        reference_horizon=5, source={'fixture': 'synthetic offline resume only'})
    settings = {
        'features': str(features), 'validation_episodes': ['3'], 'input_normalization': True,
        # Stochastic donor selection makes per-rank CUDA RNG restoration observable.
        'reference_intervention_prob': .5,
        'validation': {'max_joint_mae_rad': 1e6, 'max_joint_error_rad': 1e6,
                       'max_gripper_mae_m': 1e6, 'max_second_diff_ratio': 1e6,
                       'min_reference_response_gain': 1e-12},
        'training': {'max_steps': 4, 'save_steps': 2, 'logging_steps': 1,
                     'per_device_train_batch_size': 2, 'learning_rate': .003,
                     'seed': 1234, 'use_cpu': False},
    }
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('ACCELERATE_', 'FSDP_'))
           and key not in {'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'}}
    visible = env.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(torch.cuda.device_count()))))
    env.update(CUDA_VISIBLE_DEVICES=','.join(visible.split(',')[:2]), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', PYTHONFAULTHANDLER='1')
    roots = [tmp_path / 'full', tmp_path / 'resumed']
    results = []
    for index, root in enumerate(roots):
        run_config = {**settings, 'output_dir': str(root)}
        if index:
            run_config['resume_from_checkpoint'] = str(roots[0] / 'checkpoint-2')
        path = tmp_path / f'{root.name}.yaml'
        path.write_text(yaml.safe_dump(run_config))
        log = tmp_path / f'{root.name}.log'
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                   '-m', 'cli', 'train', '--config', str(path)]
        with log.open('w') as stream:
            process = subprocess.Popen(command, env=env, cwd=Path(__file__).resolve().parents[2],
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                pytest.fail(f'{root.name} DDP training timed out:\n{log.read_text()[-24000:]}')
        result_file = root / 'result.json'
        assert result_file.is_file(), log.read_text()[-24000:]
        result = json.loads(result_file.read_text())
        assert result['steps'] == 4, result
        # Four optimization steps need not pass behavioral holdout admission.
        # The CLI reports that completed training separately through result.json.
        assert returncode == int(not result['passed']), log.read_text()[-24000:]
        results.append(result)

    for root in roots:
        checkpoint = root / 'checkpoint-4'
        manifest = json.loads((checkpoint / 'component_manifest.json').read_text())
        assert manifest['training_contract']['world_size'] == 2
        assert manifest['global_step'] == 4
        assert {path.name for path in checkpoint.glob('rng_state*.pth')} == {
            'rng_state_0.pth', 'rng_state_1.pth'}
    original = load_file(str(Path(results[0]['component']) / 'actor.safetensors'))
    resumed = load_file(str(Path(results[1]['component']) / 'actor.safetensors'))
    torch.testing.assert_close(original, resumed, rtol=0, atol=0)
    boundary = load_file(str(roots[0] / 'checkpoint-2' / 'model.safetensors'))
    assert any(not torch.equal(value, boundary[f'actor.{key}']) for key, value in original.items())
    for filename in ('optimizer.pt', 'scheduler.pt', 'rng_state_0.pth', 'rng_state_1.pth'):
        actual, expected = [torch.load(root / 'checkpoint-4' / filename, map_location='cpu', weights_only=False)
                            for root in roots]
        _assert_training_state_equal(actual, expected)
