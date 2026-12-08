"""CPU native/Enactive RLT arithmetic gate, never a task-learning result.

Invokes both actual policies, actual loss boundaries, and the same unmodified
upstream update_one_epoch. CPU clipping replaces only FSDP's distributed norm;
GPU/FSDP, feature extraction and environment behavior are separate admissions.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

from omegaconf import OmegaConf
import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.mlp_policy.rlt_mlp_policy import RLTMLPPolicy
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy
from enactive.training.rl.policies.rlt_batched import BatchedRLTPolicy, identity_actor_config
from enactive.training.rl.rlinf.rlt_batched_runtime import BatchedRLTActorWorker


def canonical_name(name):
    return name.removeprefix("actor.") if name.startswith(("actor.backbone.", "actor.actor_mean.")) else name


def parameters(model):
    return {canonical_name(key): value for key, value in model.named_parameters()}


def exact(a, b, path="root"):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            error = float((a - b).abs().max()) if isinstance(b, torch.Tensor) and a.shape == b.shape else None
            raise AssertionError(f"{path}: tensor mismatch; max_abs={error}")
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for key in a:
            exact(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            exact(left, right, f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)


def make_pair(cfg):
    small = cfg.actor.model
    torch.manual_seed(int(cfg.actor.seed))
    native = RLTMLPPolicy(
        **{
            key: small[key]
            for key in (
                "z_dim",
                "proprio_dim",
                "action_dim",
                "num_action_chunks",
                "ref_num_action_chunks",
                "add_q_head",
                "q_head_type",
                "fixed_std",
            )
        }
    )
    rng = torch.get_rng_state().clone()
    torch.manual_seed(int(cfg.actor.seed))
    enactive = BatchedRLTPolicy(small)
    exact(rng, torch.get_rng_state(), "initializer_rng")
    exact(parameters(native), parameters(enactive), "initializer_parameters")
    assert list(parameters(native)) == list(parameters(enactive)), "parameter order"
    return native, enactive


def synthetic_batch(cfg, count=None):
    """Finite deterministic fixture covers success, timeout and continuation."""
    count = count or cfg.actor.global_batch_size
    small = cfg.actor.model
    gen = torch.Generator().manual_seed(438)

    def obs():
        return {
            "z_rl": torch.randn(count, small.z_dim, generator=gen),
            "proprio": torch.randn(count, small.proprio_dim, generator=gen),
            "ref_chunk": torch.randn(count, small.num_action_chunks, small.action_dim, generator=gen) * 0.3,
        }

    horizon = small.num_action_chunks
    term = torch.zeros(count, horizon, dtype=torch.bool)
    trunc = term.clone()
    term[::3, -1], trunc[1::3, -1] = True, True
    rewards = torch.zeros(count, horizon)
    rewards[::3, -1] = 1
    return {
        "curr_obs": obs(),
        "next_obs": obs(),
        "actions": torch.rand(count, horizon * small.action_dim, generator=gen) * 2 - 1,
        "rewards": rewards,
        "terminations": term,
        "truncations": trunc,
        "dones": term | trunc,
        "forward_inputs": {},
    }


def worker(cfg, model, batch, *, enactive):
    cls = BatchedRLTActorWorker if enactive else RLTACFSDPPolicy
    obj = object.__new__(cls)
    obj.cfg = deepcopy(cfg)
    if enactive:
        obj.cfg.actor.model.native_actor = identity_actor_config(cfg.actor.model)
    obj.model, obj.target_model = model, deepcopy(model).requires_grad_(False)
    obj.clip_receipts = []

    def clip(module, max_norm):
        obj.clip_receipts.append(
            {
                canonical_name(key): None if value.grad is None else value.grad.clone()
                for key, value in module.named_parameters()
            }
        )
        return torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm)

    obj.model.clip_grad_norm_ = MethodType(clip, obj.model)
    actor = [p for key, p in model.named_parameters() if not key.startswith("q_head.")]
    obj.optimizer = torch.optim.Adam(actor, lr=cfg.actor.optim.lr)
    obj.qf_optimizer = torch.optim.Adam(model.q_head.parameters(), lr=cfg.actor.critic_optim.lr)
    obj.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(obj.optimizer, factor=1.0)
    obj.qf_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(obj.qf_optimizer, factor=1.0)
    obj._world_size, obj.gradient_accumulation = 1, cfg.actor.global_batch_size // cfg.actor.micro_batch_size
    obj.critic_actor_ratio, obj.update_step = cfg.algorithm.critic_actor_ratio, 0
    obj.device, obj.torch_dtype, obj._accelerator_type = torch.device("cpu"), torch.float32, None
    obj.enable_drq, obj.target_model_initialized, obj.target_update_type = False, True, cfg.algorithm.target_update_type
    obj.alpha_optimizer, obj.entropy_temp = None, SimpleNamespace(alpha=0.0)
    obj.worker_timer = lambda *args, **kwargs: nullcontext()
    obj.buffer_dataloader_iter = iter([batch])
    obj.bc_target_actor, obj.bc_rehearsal_data = None, None
    return obj


def run(cfg, batch=None, *, updates=1):
    native, enactive = make_pair(cfg)
    batch = synthetic_batch(cfg) if batch is None else batch
    for deterministic in (False, True):
        for dropout in (0.0, 0.5, 1.0):
            torch.manual_seed(95)
            left = native(
                ForwardType.SAC,
                obs=batch["curr_obs"],
                deterministic=deterministic,
                apply_reference_dropout=True,
                reference_dropout_prob=dropout,
            )
            rng = torch.get_rng_state().clone()
            torch.manual_seed(95)
            right = enactive(
                ForwardType.SAC,
                obs=batch["curr_obs"],
                deterministic=deterministic,
                apply_reference_dropout=True,
                reference_dropout_prob=dropout,
            )
            exact(left, right, f"SAC_det{deterministic}_drop{dropout}")
            exact(rng, torch.get_rng_state(), "SAC_rng")
    left = worker(cfg, native, batch, enactive=False)
    right = worker(cfg, enactive, batch, enactive=True)
    # Compare critic targets independently, including native timeout no-bootstrap.
    torch.manual_seed(103)
    pi = native(ForwardType.SAC, obs=batch["next_obs"])[0]
    with torch.no_grad():
        next_q = left.target_model(ForwardType.SAC_Q, obs=batch["next_obs"], actions=pi).min(-1, keepdim=True).values
        powers = torch.tensor(float(cfg.algorithm.gamma)) ** torch.arange(batch["rewards"].shape[1])
        target = (batch["rewards"] * powers).sum(-1, keepdim=True) + (
            ~batch["dones"].any(-1, keepdim=True)
        ) * cfg.algorithm.gamma ** len(powers) * next_q
    for obj in (left, right):
        torch.manual_seed(103)
        loss, _ = obj.forward_critic(batch)
        q = obj.model(ForwardType.SAC_Q, obs=batch["curr_obs"], actions=batch["actions"])
        exact(loss, torch.nn.functional.mse_loss(q, target.expand_as(q)), "independent_TD")
    for obj in (left, right):
        obj.buffer_dataloader_iter = iter([batch] * updates)
    torch.manual_seed(111)
    for step in range(updates):
        # Both arms enter each update with the state produced by the previous one.
        before = torch.get_rng_state()
        lhs = left.update_one_epoch()
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        rhs = right.update_one_epoch()
        exact(lhs, {key: rhs[key] for key in lhs}, f"update[{step}].metrics")
        exact(after, torch.get_rng_state(), f"update[{step}].rng")
        assert ("sac/actor_loss" in lhs) == (step % cfg.algorithm.critic_actor_ratio == 0)
        for obj in (left, right):
            obj.update_step += 1
    exact(left.clip_receipts, right.clip_receipts, "all_preclip_gradients")
    exact(parameters(left.model), parameters(right.model), "updated_parameters")
    exact(parameters(left.target_model), parameters(right.target_model), "updated_target")
    for name in ("optimizer", "qf_optimizer", "lr_scheduler", "qf_lr_scheduler"):
        exact(getattr(left, name).state_dict(), getattr(right, name).state_dict(), name)
    for obj in (left, right):
        for parameter in obj.model.actor_logstd.parameters():
            assert parameter.grad is None and parameter not in obj.optimizer.state
    return {
        "passed": True,
        "scope": "CPU real policy/loss/update on common replay; no FSDP/environment/learning claim",
        "replay_rows": len(batch["actions"]),
        "global_batch_size": cfg.actor.global_batch_size,
        "micro_batch_size": cfg.actor.micro_batch_size,
        "initialization_and_rng_exact": True,
        "sac_all6_cases_exact": True,
        "independent_dense_TD_exact": True,
        "all_gradients_parameters_adam_scheduler_target_rng_exact": True,
        "unused_logstd_explicitly_retained_without_gradient_or_cpu_adam_state": True,
        "metrics": {key: float(value) for key, value in lhs.items()},
    }, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay", type=Path, help="Optional certified native dense replay; defaults to declared synthetic fixture"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = OmegaConf.load(args.config)
    batch = torch.load(args.replay, map_location="cpu", weights_only=False) if args.replay else None
    report, targets = run(cfg, batch)
    report.update(
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        replay_source=str(args.replay) if args.replay else "deterministic_synthetic_fixture",
        replay_sha256=hashlib.sha256(args.replay.read_bytes()).hexdigest() if args.replay else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(targets, args.output / "targets.pt")
    (args.output / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
