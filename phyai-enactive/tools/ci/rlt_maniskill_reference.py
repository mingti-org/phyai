"""Dump original RLinf ManiSkill inputs and initialization without Enactive imports.

Run with the repository `.venv` Python and a clean pinned RLinf source
PYTHONPATH. These artifacts support an implementation comparison; they are not
a learning test.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.abc
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

PIN = "db66ac56d1aa4a9c8441c4026e4212b21811970d"
ROWS = [16740, 9160, 21961, 18765, 4115, 11060, 2658, 15866]


class RejectEnactive(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "enactive" or fullname.startswith("enactive."):
            raise ImportError("Original reference forbids Enactive runtime imports")
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_check(args) -> dict:
    sys.meta_path.insert(0, RejectEnactive())
    if any(n == "enactive" or n.startswith("enactive.") for n in sys.modules):
        raise RuntimeError("Enactive imported before original reference guard")
    root = args.upstream_root.resolve()
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Original RLinf revision differs")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip():
        raise ValueError("Original RLinf checkout is dirty")
    import rlinf

    if not Path(rlinf.__file__).resolve().is_relative_to(root):
        raise ValueError("Imported RLinf from a different checkout")
    return {
        "commit": PIN,
        "root": str(root),
        "clean": True,
        "config": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "tool_sha256": sha256(Path(__file__)),
        "python": sys.executable,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def tree_equal(left, right) -> None:
    import numpy as np
    import torch

    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            tree_equal(left[key], right[key])
    elif isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    else:
        assert left == right


def tensor_inventory(value, path="") -> dict:
    import numpy as np
    import torch

    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            result.update(tensor_inventory(child, f"{path}/{key}"))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for i, child in enumerate(value):
            result.update(tensor_inventory(child, f"{path}/{i}"))
        return result
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            assert value.isfinite().all(), path
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return {
            path: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        }
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating):
            assert np.isfinite(value).all(), path
        return {
            path: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                "bytes": value.nbytes,
            }
        }
    return {}


def data_reference(args, provenance) -> None:
    import jax
    import torch
    from omegaconf import OmegaConf
    import openpi.transforms as transforms
    from openpi.models.model import Observation as OfficialObservation
    from rlinf.data.datasets.openpi_rlinf import build_openpi_rlinf_sft_dataloader
    from rlinf.models.embodiment.openpi_rlinf.modules.model import Observation, preprocess_observation

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("JAX_PLATFORMS") == "cpu"
    cfg = OmegaConf.load(args.config)
    torch.manual_seed(0)
    torch.distributed.init_process_group("gloo", init_method=(args.output / "gloo-init").as_uri(), rank=0, world_size=1)
    try:
        loader, data_cfg = build_openpi_rlinf_sft_dataloader(
            cfg, world_size=1, rank=0, data_paths=cfg.data.train_data_paths, eval_dataset=False
        )
        actual_loader = loader._data_loader._data_loader
        dataset, raw_dataset = actual_loader.dataset, actual_loader.dataset._dataset
        assert len(raw_dataset) == 28681 and raw_dataset.num_episodes == 400
        assert next(iter(actual_loader.batch_sampler)) == ROWS
        first_observation, first_actions = next(iter(loader))
        first = Observation.from_observation_like(first_observation)
        first_end = int(raw_dataset.episode_data_index["to"][0]) - 1
        groups = {"sampler_microbatch8": ROWS, "episode_boundaries": [0, first_end, len(raw_dataset) - 1]}
        specimens, batches = {}, {}
        for group, rows in groups.items():
            for row in rows:
                if row in specimens:
                    continue
                raw = raw_dataset[row]
                value = copy.deepcopy(raw)
                stages = {"raw": copy.deepcopy(value)}
                for stage, owners in (
                    ("repacked", data_cfg.repack_transforms.inputs),
                    ("data_transformed", data_cfg.data_transforms.inputs),
                    (
                        "normalized",
                        [transforms.Normalize(data_cfg.norm_stats, use_quantiles=data_cfg.use_quantile_norm)],
                    ),
                    ("model_transformed", data_cfg.model_transforms.inputs),
                ):
                    for owner in owners:
                        value = owner(value)
                    stages[stage] = copy.deepcopy(value)
                tree_equal(value, dataset[row])
                specimens[row] = {
                    "source_id": {
                        "global_row": row,
                        "episode_index": int(raw["episode_index"]),
                        "frame_index": int(raw["frame_index"]),
                        "task_index": int(raw["task_index"]),
                    },
                    **stages,
                }
            batch = jax.tree.map(
                torch.as_tensor,
                actual_loader.collate_fn([copy.deepcopy(specimens[row]["model_transformed"]) for row in rows]),
            )
            obs = Observation.from_observation_like(OfficialObservation.from_dict(batch))
            actions = batch["actions"]
            if group == "sampler_microbatch8":
                tree_equal(dataclasses.asdict(first), dataclasses.asdict(obs))
                tree_equal(first_actions, actions)
            rng_before = torch.get_rng_state().clone()
            after = preprocess_observation(copy.deepcopy(obs), train=True, rng=None)
            rng_after = torch.get_rng_state().clone()
            assert torch.equal(rng_before, rng_after)
            batches[group] = {
                "rows": rows,
                "before_preprocess": dataclasses.asdict(obs),
                "after_preprocess": dataclasses.asdict(after),
                "actions": actions,
                "preprocess_rng_before": rng_before,
                "preprocess_rng_after": rng_after,
            }
        # CPU tape is an explicit fixture; the GPU harness records its own original CUDA draw tape.
        torch.manual_seed(0)
        state = torch.get_rng_state().clone()
        noise = torch.randn((8, 10, 32), dtype=torch.float32)
        time = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((8,)) * 0.999 + 0.001
        payload = {
            "groups": batches,
            "specimens": specimens,
            "cpu_tape": {"rng_before": state, "noise": noise, "time": time, "rng_after": torch.get_rng_state()},
            "scope": "Original transformed data and train=True/rng=None preprocessing; no model forward",
        }
        torch.save(payload, args.output / "reference-inputs.pt")
        summary = {
            **provenance,
            "passed": True,
            "groups": groups,
            "dataset_rows": len(raw_dataset),
            "dataset_episodes": raw_dataset.num_episodes,
            "normalization_path": cfg.actor.model.openpi_data.norm_stats_path,
            "normalization_sha256": sha256(Path(cfg.actor.model.openpi_data.norm_stats_path)),
            "payload_sha256": sha256(args.output / "reference-inputs.pt"),
            "all_staged_transforms_equal_actual_dataset": True,
            "sampler_batch_exact_actual_loader": True,
            "train_preprocess_consumes_rng_with_rng_none": False,
            "tensor_inventory": tensor_inventory(payload),
            "owner_sources": {
                str(Path(inspect.getfile(fn)).resolve()): sha256(Path(inspect.getfile(fn)))
                for fn in (build_openpi_rlinf_sft_dataloader, preprocess_observation, transforms.Normalize)
            },
            "enactive_modules": [n for n in sys.modules if n == "enactive" or n.startswith("enactive.")],
        }
        assert not summary["enactive_modules"]
        write_json(args.output / "reference-inputs.json", summary)
    finally:
        torch.distributed.destroy_process_group()


def initial_reference(args, provenance) -> None:
    import random
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from rlinf.models.embodiment.openpi_rlinf import get_model
    from rlinf.utils.ckpt_convertor.openpi.openpi_rlinf_to_openpi_pytorch import new_to_old_state_dict
    from tools.openpi.pi05_mapper import map_openpi_pi05_full_state_dict

    cfg = OmegaConf.load(args.config)
    base = Path(cfg.actor.model.model_path) / "model.safetensors"
    ready = json.loads((base.parent.parent / "assets-ready.json").read_text())
    assert sha256(base) == ready["model_sha256"]
    # This explicit, shared seed is a probe condition, not a claim about queued worker seeding.
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    rng_before = torch.get_rng_state().clone()
    model = get_model(cfg.actor.model)
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    inventory = tensor_inventory(state)
    save_file(state, str(args.output / "native-initial.safetensors"))
    rlt = {key.removeprefix("rlt_module."): value for key, value in state.items() if key.startswith("rlt_module.")}
    assert rlt
    torch.save(rlt, args.output / "rlt-initial.pt")
    torch.save(
        {"before_initialization": rng_before, "after_initialization": torch.get_rng_state()},
        args.output / "initialization-rng.pt",
    )
    meta = {
        key: torch.empty(value.shape, dtype=value.dtype, device="meta")
        for key, value in state.items()
        if not key.startswith("rlt_module.")
    }
    mapped, report = map_openpi_pi05_full_state_dict(new_to_old_state_dict(meta, action_expert_uses_adarms=True))
    assert not report.unmapped
    mapped.update(
        {"rlt_module." + key: torch.empty(value.shape, dtype=value.dtype, device="meta") for key, value in rlt.items()}
    )
    params = dict(model.named_parameters())
    dtype_counts = {}
    for name, parameter in params.items():
        group = (
            "rlt"
            if name.startswith("rlt_module.")
            else "vision"
            if name.startswith("img.")
            else "llm"
            if name.startswith("llm.")
            else "action_heads"
        )
        key = group + "/" + str(parameter.dtype)
        dtype_counts[key] = dtype_counts.get(key, 0) + parameter.numel()
    result = {
        **provenance,
        "passed": True,
        "seed": 0,
        "scope": "Original get_model construction and complete base load; explicit shared probe seed, no optimizer step",
        "base_sha256": ready["model_sha256"],
        "model_embed_dtype": str(model.embed_dtype),
        "complete_native_state_sha256": sha256(args.output / "native-initial.safetensors"),
        "rlt_state_sha256": sha256(args.output / "rlt-initial.pt"),
        "rlt_tensor_count": len(rlt),
        "per_component_parameter_numel_by_dtype": dtype_counts,
        "native_state_inventory": inventory,
        "native_parameters": {
            name: {"shape": list(p.shape), "dtype": str(p.dtype), "requires_grad": p.requires_grad}
            for name, p in params.items()
        },
        "enactive_expected_forward_state": {
            key: {"shape": list(v.shape), "dtype": str(v.dtype)} for key, v in mapped.items()
        },
        "mapping_scope": "Forward tensor keys; converter-only unused state and training buffers excluded",
        "owner_source": str(Path(inspect.getfile(get_model)).resolve()),
        "enactive_modules": [n for n in sys.modules if n == "enactive" or n.startswith("enactive.")],
    }
    assert not result["enactive_modules"]
    write_json(args.output / "native-initial.json", result)


def step_reference(args, provenance) -> None:
    """Two unchanged original joint forwards, including first nonzero-LR update.

    This is a single-microbatch mechanism comparison, not the distributed
    global-batch training recipe. Optimizer/scheduler builders are original.
    """
    import logging
    from types import SimpleNamespace
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from rlinf.models.embodiment.openpi_rlinf import get_model
    from rlinf.models.embodiment.openpi_rlinf.modules.model import Observation
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    cfg = OmegaConf.load(args.config)
    ref = json.loads((args.initial / "native-initial.json").read_text())
    assert ref["passed"] and ref["config_sha256"] == provenance["config_sha256"]
    assert sha256(args.initial / "native-initial.safetensors") == ref["complete_native_state_sha256"]
    data = json.loads((args.data / "reference-inputs.json").read_text())
    assert data["passed"] and sha256(args.data / "reference-inputs.pt") == data["payload_sha256"]
    payload = torch.load(args.data / "reference-inputs.pt", map_location="cpu", weights_only=False)
    batch = payload["groups"]["sampler_microbatch8"]
    assert batch["rows"] == ROWS
    model = get_model(cfg.actor.model)
    model.load_state_dict(load_file(str(args.initial / "native-initial.safetensors")), strict=True)
    model.cuda().train()
    manager = SimpleNamespace(
        _cfg=cfg.actor, _logger=logging.getLogger("native-step"), store_requires_grad_param_name=[]
    )
    optimizer = FSDPModelManager.build_optimizer(manager, model)
    scheduler = FSDPModelManager.build_lr_scheduler(manager, optimizer, cfg.actor.optim)
    parameters = dict(model.named_parameters())

    def sample(tensor):
        flat = tensor.detach().flatten()
        # Generate indices in float64: float32 cannot represent the last index
        # of multi-billion element tensors and can produce an out-of-bounds
        # CUDA gather before the comparison even starts.
        indices = torch.linspace(
            0, max(0, flat.numel() - 1), min(32, flat.numel()), device=flat.device, dtype=torch.float64
        ).long()
        return flat[indices].cpu().clone()

    def opt_summary():
        return {
            name: {
                "step": float(optimizer.state[p]["step"]),
                "exp_avg": sample(optimizer.state[p]["exp_avg"]),
                "exp_avg_sq": sample(optimizer.state[p]["exp_avg_sq"]),
                "param": sample(p),
                "shape": list(p.shape),
                "dtype": str(p.dtype),
            }
            for name, p in parameters.items()
            if p in optimizer.state
        }

    initial_optim = opt_summary()
    assert all(v["step"] == 0 and not v["exp_avg"].any() and not v["exp_avg_sq"].any() for v in initial_optim.values())
    torch.save(initial_optim, args.output / "optimizer-initial-probes.pt")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    results = []
    for iteration in range(2):
        directory = args.output / f"step-{iteration}"
        directory.mkdir()
        optimizer.zero_grad(set_to_none=True)
        cpu_before, cuda_before = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        noise = torch.randn((8, 10, 32), device="cuda", dtype=torch.float32)
        beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((8,))
        time = beta.to(device="cuda", dtype=torch.float32) * 0.999 + 0.001
        expected_cpu, expected_cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        torch.set_rng_state(cpu_before)
        torch.cuda.set_rng_state(cuda_before)
        captured_noise, captured_beta = [], []
        original_randn, original_sample = torch.randn, torch.distributions.Beta.sample

        def observed_randn(*a, _original_randn=original_randn, _captured_noise=captured_noise, **kw):
            value = _original_randn(*a, **kw)
            _captured_noise.append(value.detach().clone())
            return value

        def observed_beta(distribution, *a, _original_sample=original_sample, _captured_beta=captured_beta, **kw):
            value = _original_sample(distribution, *a, **kw)
            _captured_beta.append(value.detach().clone())
            return value

        # Read-only sampling observers; original model/loss methods stay untouched.
        torch.randn, torch.distributions.Beta.sample = observed_randn, observed_beta
        try:
            observation = Observation(**batch["before_preprocess"])
            output = model(forward_type=ForwardType.SFT, data=(observation, batch["actions"]))
        finally:
            torch.randn, torch.distributions.Beta.sample = original_randn, original_sample
        assert len(captured_noise) == len(captured_beta) == 1
        assert torch.equal(captured_noise[0], noise) and torch.equal(captured_beta[0], beta)
        assert torch.equal(torch.get_rng_state(), expected_cpu) and torch.equal(
            torch.cuda.get_rng_state(), expected_cuda
        )
        output["loss"].backward()
        gradients = {name: p.grad.detach().cpu() for name, p in parameters.items() if p.grad is not None}
        gradient_inventory = tensor_inventory(gradients)
        torch.save(gradients, directory / "gradients.pt")
        del gradients
        before = {name: sample(p) for name, p in parameters.items()}
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.actor.optim.clip_grad))
        assert torch.isfinite(grad_norm)
        lr = [group["lr"] for group in optimizer.param_groups]
        optimizer.step()
        probes = opt_summary()
        for name, values in probes.items():
            values["param_after"] = values.pop("param")
            values["param_before"] = before[name]
            values["delta"] = values["param_after"].float() - before[name].float()
        torch.save(probes, directory / "optimizer_probes.pt")
        scheduler.step()
        tape = {
            "noise": noise.cpu(),
            "time": time.cpu(),
            "beta_cpu": beta,
            "cpu_rng_before": cpu_before,
            "cuda_rng_before": cuda_before,
            "cpu_rng_after": expected_cpu,
            "cuda_rng_after": expected_cuda,
        }
        torch.save(tape, directory / "tape.pt")
        result = {
            "iteration": iteration,
            "passed": True,
            "loss": float(output["loss"]),
            "vla_loss": float(output["vla_loss"]),
            "rlt_loss": float(output["rlt_loss"]),
            "grad_norm": float(grad_norm),
            "lr": lr,
            "lr_after_scheduler": [group["lr"] for group in optimizer.param_groups],
            "gradient_inventory": gradient_inventory,
            "unused_parameter_names": [name for name, p in parameters.items() if p.grad is None],
            "all_actual_noise_time_and_rng_exact": True,
            "artifacts": {
                name: sha256(directory / name) for name in ("gradients.pt", "optimizer_probes.pt", "tape.pt")
            },
        }
        write_json(directory / "step.json", result)
        results.append({k: v for k, v in result.items() if k != "gradient_inventory"})
        optimizer.zero_grad(set_to_none=True)
    assert results[0]["lr"][0] == 0 and results[1]["lr"][0] > 0
    write_json(
        args.output / "RESULTS.json",
        {
            **provenance,
            "passed": True,
            "steps": results,
            "initial_receipt_sha256": sha256(args.initial / "native-initial.json"),
            "data_receipt_sha256": sha256(args.data / "reference-inputs.json"),
            "scope": "Unwrapped original joint model + original optimizer/scheduler; two repeated microbatch8 iterations, not FSDP/global256 parity",
            "clipping": "torch clip_grad_norm_ maxnorm1, no distributed collectives",
            "sampling_observers": "torch.randn and Beta.sample read-only forwarding wrappers restored in finally; no model/loss replacement",
            "enactive_modules": [name for name in sys.modules if name == "enactive" or name.startswith("enactive.")],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["data", "initial", "step"])
    parser.add_argument("--upstream-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.command == "step" and (args.initial is None or args.data is None):
        parser.error("step requires --initial and --data")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = source_check(args)
    try:
        {"data": data_reference, "initial": initial_reference, "step": step_reference}[args.command](args, provenance)
    except BaseException as error:
        write_json(args.output / "FAILED.json", {**provenance, "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
