"""Small real action-flow DDP update and portable save/resume contract."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import os
import time
import traceback
import weakref
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.runtime_config import LossRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_rlt_representation import batch


def _trace(phase: str) -> None:
    print(f"RLT rank={os.environ['RANK']} pid={os.getpid()} time={time.monotonic():.3f}: {phase}", flush=True)


def main():
    faulthandler.dump_traceback_later(60, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--action-weight", type=float, choices=(0.0, 0.3), default=0.3)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if args.backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    _trace("initialize process group")
    dist.init_process_group(args.backend)
    group_ref = weakref.ref(dist.group.WORLD)
    try:
        _run_contract(args, rank, device)
    except BaseException as error:
        # A failing assertion's traceback otherwise retains helper-local models.
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        # Drop DDP/Reducer owners while the registry still owns the group.
        # Keep final destruction on PyTorch's GIL-releasing PG holder path so
        # Gloo workers can finish Python-owned tensor finalizers.
        _trace("release model owners")
        gc.collect()
        _trace("destroy process group")
        dist.destroy_process_group()
    assert group_ref() is None, "The contract retained its destroyed process group"
    _trace("process group destroyed and owners released")


def _run_contract(args: argparse.Namespace, rank: int, device: torch.device) -> None:
    _trace("construct model")
    torch.manual_seed(24)
    model = LayerwiseModel(tiny_rlt_config()).to(device)
    policy = ModelTrainingPolicy(tune_understander=False, tune_generator=args.action_weight > 0, tune_bridge=False)
    model.configure_training(policy)
    model.configure_representation_training(enabled=True)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.003)
    wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    _trace("initial DDP constructed")
    trainer = object.__new__(VLACoTrainer)
    trainer.loss_runtime_config = LossRuntimeConfig(
        action_loss_weight=args.action_weight, representation_loss_weight=2.0, reweight_action_loss=True
    )
    payload = batch()
    payload["input_ids"] += rank
    payload["action_input"]["action"] += 0.03 * rank
    payload = {k: v.to(device) if hasattr(v, "to") else v for k, v in payload.items()}

    def update(policy, optim):
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = policy(**payload)
            loss = trainer._resolve_total_loss(out, {})
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters() if p.requires_grad)
        optim.step()
        return loss.detach().float()

    _trace("initial update")
    update(wrapped, optimizer)
    path = args.output / f"rank-{rank}"
    path.mkdir(parents=True, exist_ok=True)
    _trace("save checkpoint")
    model.save_pretrained(path / "model")
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    before = {name: p.detach().clone() for name, p in model.state_dict().items()}
    _trace("reference update")
    expected_loss = update(wrapped, optimizer)
    expected = {name: p.detach().clone() for name, p in model.state_dict().items()}
    expected_optim = optimizer.state_dict()
    _trace("reload checkpoint")
    restored = LayerwiseModel.from_pretrained(path / "model", torch_dtype="auto").to(device)
    _trace("checkpoint reloaded")
    restored.configure_training(policy)
    restored.configure_representation_training(enabled=True)
    restored.train()
    resumed_optimizer = torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad], lr=0.003)
    resumed_optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True))
    _trace("construct resumed DDP")
    resumed = DistributedDataParallel(restored, device_ids=[device.index] if device.type == "cuda" else None)
    _trace("resumed update")
    actual_loss = update(resumed, resumed_optimizer)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    changed = []
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        if not torch.equal(value, before[name]):
            changed.append(name)
    for key, state in resumed_optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, expected_optim["state"][key][name], rtol=0, atol=0)
    assert any(n.startswith("rlt_module.encoder") for n in changed)
    assert any(n.startswith("rlt_module.decoder") for n in changed)
    assert any(n.startswith("generator") for n in changed) == (args.action_weight > 0)
    assert not any(n.startswith("understander") for n in changed)
    if args.action_weight == 0:
        assert all(n.startswith("rlt_module.") for n in changed)
    _trace("verify rank agreement")
    for parameter in restored.parameters():
        reference = parameter.detach().clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
    (args.output / f"rank-{rank}.json").write_text(
        json.dumps(
            {
                "rank": rank,
                "backend": args.backend,
                "action_weight": args.action_weight,
                "representation_weight": 2.0,
                "parameter_precision": "fp32",
                "compute_precision": "bf16" if device.type == "cuda" else "fp32",
                "changed_parameters": len(changed),
                "exact_resume_max_error": 0.0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
