"""Paired P0/P1 VLA evaluation using the repository `.venv` and pinned RLinf source.

Both arms use explicit paired Gaussian noise and the original rollout topology.
This command also replays a captured real observation through either policy.
It does not enable Stage2 actor evaluation or claim learning from a smoke test.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from tools.ci.rlt_upstream_control import IMPORT_GUARD, PIN, input_identity, sha256, source_provenance, write_json
from tools.ci.pi05_matched_compute import compute_contract, compute_state, configure_compute, verify_compute


TASK = "ManiSkill/PegInsertionSideWideClearance-v1"
COMPUTE = {"parameter_storage": "checkpoint", **compute_contract()}


def configure_physx_gpu_library() -> dict[str, Any]:
    """Load an explicitly selected PhysX GPU asset before either evaluation arm."""
    configured_dir = os.environ.get("PHYSX_DIR")
    if not configured_dir:
        return {"selection": "sapien_default", "physx_dir": None}

    import ctypes
    import sapien.physx as physx

    root = Path(configured_dir).expanduser().resolve()
    version = str(physx.version())
    if root.name != version:
        raise ValueError(f"PHYSX_DIR must name the installed PhysX version {version!r}: {root}")
    library = (root / "libPhysXGpu_64.so").resolve()
    if not library.is_file():
        raise FileNotFoundError(f"PHYSX_DIR has no PhysX GPU library: {library}")

    mapped = {
        Path(line.split(maxsplit=5)[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libPhysXGpu_64.so" in line
    }
    if mapped and mapped != {library}:
        raise RuntimeError(f"A different PhysX GPU library is already loaded: {sorted(map(str, mapped))}")
    if not physx.is_gpu_enabled():
        ctypes.CDLL("libcuda.so", ctypes.RTLD_GLOBAL)
        ctypes.CDLL(str(library), ctypes.RTLD_LOCAL)
        physx._enable_gpu()
    elif not mapped:
        raise RuntimeError("PhysX GPU was enabled without an identifiable library; configure PHYSX_DIR first")
    if not physx.is_gpu_enabled():
        raise RuntimeError(f"PhysX GPU initialization did not enable the selected library: {library}")
    return {
        "selection": "PHYSX_DIR",
        "physx_dir": str(root),
        "physx_version": version,
        "library_path": str(library),
        "library_sha256": sha256(library),
    }


def vision_attention_inventory(model: Any) -> list[dict[str, Any]]:
    """Describe constructed vision attention modules without changing execution."""
    from transformers.models.siglip.modeling_siglip import SiglipAttention

    inventory = []
    operators = {
        name: dict(selection)
        for name, selection in dict(getattr(model.config, "operators", {}) or {}).items()
    }
    for name, module in model.named_modules():
        if not isinstance(module, SiglipAttention):
            continue
        forward = getattr(module.forward, "__func__", module.forward)
        record = {
            "name": name,
            "classname": type(module).__qualname__,
            "class_module": type(module).__module__,
            "_attn_implementation": module.config._attn_implementation,
            "operators": operators,
            "training": module.training,
            "forward_module": forward.__module__,
            "forward_qualname": forward.__qualname__,
        }
        if hasattr(module, "_enactive_attention_execution"):
            record["_enactive_attention_execution"] = module._enactive_attention_execution
        inventory.append(record)
    return inventory


def prepare_config(
    receipt_path: Path, *, arm: str, checkpoint: Path, output: Path, noise_seed: int, mha_fastpath: str = "preserve"
) -> tuple[dict, dict]:
    """Inherit a verified original P0/P1 recipe without changing environment settings."""
    import yaml

    receipt = json.loads(receipt_path.read_text())
    native_path = receipt_path.parent / "resolved.yaml"
    if (
        receipt.get("stage") != "evaluate"
        or receipt.get("policy") not in {"P0", "P1"}
        or receipt.get("task") != TASK
        or receipt.get("config_resolved") is not True
        or receipt.get("source", {}).get("commit") != PIN
        or not receipt["source"].get("clean")
    ):
        raise ValueError("Evaluation requires a resolved clean original P0/P1 ManiSkill receipt")
    if sha256(native_path) != receipt.get("resolved_sha256"):
        raise ValueError("Original evaluation configuration digest differs")
    root = Path(receipt["source"]["root"]).resolve()
    provenance = source_provenance(root, "evaluate")
    if provenance != receipt["source"]:
        raise ValueError("Original source provenance differs from the evaluation receipt")
    if Path(receipt["runtime_python"]).absolute() != Path(sys.executable).absolute():
        raise ValueError("Both evaluation arms must use the original receipt's Python interpreter")
    cfg = yaml.safe_load(native_path.read_text())
    native_model, env = cfg["rollout"]["model"], cfg["env"]["eval"]
    if (
        not cfg["runner"].get("only_eval")
        or cfg["runner"].get("task_type") != "embodied_eval"
        or cfg["runner"].get("ckpt_path")
        or cfg["runner"].get("resume_dir")
        or cfg["rollout"].get("rlt_feature_model")
        or cfg["rollout"].get("expert_model")
    ):
        raise ValueError("P0/P1 evaluation must run a direct VLA without an actor, resume or expert")
    if (
        env.get("env_type") != "maniskill_rlt"
        or env["init_params"].get("id") != TASK.split("/")[1]
        or env.get("wrap_obs_mode") != "rlt_openpi_joint"
        or env.get("auto_reset") is not False
        or env.get("ignore_terminations") is not False
        or not env.get("use_fixed_reset_state_ids")
        or env.get("rlt_policy_switch", {}).get("enable")
        or env.get("rlt_policy_switch", {}).get("expert_takeover", {}).get("enable")
    ):
        raise ValueError("P0/P1 requires the fixed native full-task evaluation without policy switching")
    if (
        native_model.get("model_type") != "openpi_rlinf"
        or native_model.get("policy_setup") != "panda-qpos"
        or native_model.get("action_dim") != 8
        or native_model.get("precision") != "bf16"
        or native_model["openpi"].get("task") != "eval"
        or native_model["openpi"].get("action_horizon") != native_model["num_action_chunks"]
        or bool(native_model["openpi"].get("use_rlt")) != (receipt["policy"] == "P1")
    ):
        raise ValueError("Original VLA precision/action/task contract differs from the matched recipe")
    if (
        cfg["rollout"].get("enable_torch_compile")
        or cfg["rollout"].get("enable_cuda_graph")
        or cfg["runner"].get("enable_decoupled_mode")
        or cfg["runner"].get("rtc", {}).get("enabled")
    ):
        raise ValueError("Paired evaluation requires the original synchronous eager VLA path")
    if not env.get("video_cfg", {}).get("save_video"):
        raise ValueError("The original evaluation receipt must enable videos")
    original_env = deepcopy(env)
    native_model["model_path"] = str(checkpoint)
    if arm == "enactive":
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.core.checkpoint.policy_normalization import PolicyNormalizer

        manifest = validate_loadable_policy_checkpoint(checkpoint)
        runtime = manifest["runtime"]
        valid_dim = runtime.get("valid_action_dim")
        if valid_dim is None:
            valid_dim = PolicyNormalizer.from_checkpoint(checkpoint, manifest).action_dim
        if runtime.get("action_horizon") != native_model["num_action_chunks"] or valid_dim != 8:
            raise ValueError("Checkpoint action contract differs from the original evaluation")
        cfg["rollout"]["model"] = {
            key: native_model[key]
            for key in (
                "model_path",
                "precision",
                "policy_setup",
                "num_action_chunks",
                "action_dim",
                "num_steps",
                "is_lora",
            )
        }
        cfg["rollout"]["model"].update(
            model_type="enactive_vla_eval",
            policy=receipt["policy"],
            compute_contract="checkpoint_selective_no_autocast",
        )
    elif arm != "original":
        raise ValueError("Unknown evaluation arm")
    cfg["runner"]["logger"].update(
        log_path=str(output / "results"), experiment_name=f"paired_{arm}_{receipt['policy']}"
    )
    env["video_cfg"]["video_base_dir"] = str(output / "results/videos")
    compute = {
        **COMPUTE,
        **compute_contract(mha_fastpath=mha_fastpath),
        "parameter_storage": "checkpoint" if arm == "enactive" else "native_selective_bf16_fp32",
    }
    cfg["paired_eval"] = {
        "arm": arm,
        "policy": receipt["policy"],
        "output": str(output),
        "noise_seed": int(noise_seed),
        "compute": compute,
    }
    report = {
        "task": TASK,
        "arm": arm,
        "policy": receipt["policy"],
        "original_receipt": str(receipt_path),
        "original_receipt_sha256": sha256(receipt_path),
        "original_config_sha256": sha256(native_path),
        "source": provenance,
        "runtime_python": sys.executable,
        "compute": compute,
        "original_eval_environment": original_env,
        "noise": {
            "seed": noise_seed,
            "dtype": "float32",
            "namespace": "rollout_rank_then_call",
            "requires_identical_topology": True,
        },
        "task_learning_proven": False,
        "simulation_verified": False,
    }
    return cfg, report


def cpu_tree(value: Any) -> Any:
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, Mapping):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def tensor_digest(value: Any) -> str:
    import torch

    data = value.detach().cpu().contiguous()
    return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()


def runtime_receipt() -> dict:
    import torch

    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        **compute_state(),
        "enactive_modules": [name for name in sys.modules if name == "enactive" or name.startswith("enactive.")],
    }


def register_policy(cfg: Any) -> None:
    if cfg.paired_eval.arm == "enactive":
        from enactive.training.rl.policies.rlt_batched import register_batched_vla_eval_model

        register_batched_vla_eval_model()


def guard_original_imports(arm: str) -> None:
    if arm == "original" and not getattr(sys, "_paired_original_import_guard", False):
        exec(IMPORT_GUARD, {})
        sys._paired_original_import_guard = True


def capture_prepared_inputs(policy: Any, arm: str, path: Path) -> None:
    """Observe one existing input boundary without replacing its preparation."""
    import torch

    owner, method = (policy.model, "infer_policy") if arm == "enactive" else (policy, "build_prefix_cache")
    original = getattr(owner, method)
    captured = False

    def observed(inputs, *args, **kwargs):
        nonlocal captured
        if not captured:
            payload = inputs if isinstance(inputs, dict) else vars(inputs)
            torch.save(cpu_tree(payload), path)
            captured = True
        return original(inputs, *args, **kwargs)

    setattr(owner, method, observed)


def runtime_workers():
    """Only model registration, paired noise and observational artifacts differ."""
    import torch
    from rlinf.envs.utils import get_env_attr
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    class PairedVLARollout(MultiStepRolloutWorker):
        def __init__(self, cfg):
            guard_original_imports(cfg.paired_eval.arm)
            register_policy(cfg)
            super().__init__(cfg)

        def init_worker(self):
            super().init_worker()
            configure_compute(self.cfg.paired_eval.compute)
            self.noise_generator = torch.Generator(device=self.device).manual_seed(
                int(self.cfg.paired_eval.noise_seed) + self._rank
            )
            self.eval_call_index = 0
            root = Path(self.cfg.paired_eval.output)
            write_json(
                root / f"vision-attention-loaded-rank{self._rank}.json", vision_attention_inventory(self.hf_model)
            )
            write_json(root / f"runtime-rank-{self._rank}.json", runtime_receipt())
            capture_prepared_inputs(
                self.hf_model, self.cfg.paired_eval.arm, root / f"prepared-inputs-rank-{self._rank}.pt"
            )
            inventory = {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in self.hf_model.named_parameters()
            }
            write_json(root / f"parameter-inventory-rank-{self._rank}.json", inventory)
            write_json(
                root / f"buffer-inventory-rank-{self._rank}.json",
                {
                    name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                    for name, value in self.hf_model.named_buffers()
                },
            )

        def predict(self, env_obs, mode="eval"):
            if mode != "eval":
                raise ValueError("Paired SFT rollout is evaluation-only")
            noise = torch.randn(
                len(env_obs["states"]),
                self.model_cfg.num_action_chunks,
                32,
                device=self.device,
                dtype=torch.float32,
                generator=self.noise_generator,
            )
            root = Path(self.cfg.paired_eval.output)
            if self.eval_call_index == 0:
                verify_compute(self.cfg.paired_eval.compute, path=root / f"first-forward-rank-{self._rank}.json")
                torch.save(
                    cpu_tree({"observation": env_obs, "noise": noise}), root / f"observation-rank-{self._rank}.pt"
                )
            actions, result = self.hf_model.predict_action_batch(env_obs, mode="eval", noise=noise)
            if self.eval_call_index == 0:
                write_json(
                    root / f"vision-attention-first-forward-rank{self._rank}.json",
                    vision_attention_inventory(self.hf_model),
                )
            with (root / f"noise-rank-{self._rank}.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"call": self.eval_call_index, "shape": list(noise.shape), "sha256": tensor_digest(noise)}
                    )
                    + "\n"
                )
            if self.eval_call_index == 0:
                torch.save(
                    cpu_tree({"actions": actions, "model_actions": result.get("model_actions")}),
                    root / f"actions-rank-{self._rank}.pt",
                )
            self.eval_call_index += 1
            return actions, result

    class RecordedEvalEnv(EnvWorker):
        def __init__(self, cfg):
            guard_original_imports(cfg.paired_eval.arm)
            super().__init__(cfg)

        def init_worker(self):
            simulator_runtime = configure_physx_gpu_library()
            super().init_worker()
            write_json(
                Path(self.cfg.paired_eval.output) / f"simulator-runtime-rank-{self._rank}.json", simulator_runtime
            )
            self.eval_chunk_index = [0] * self.stage_num
            self.eval_reset_manifest = []
            for stage, env in enumerate(self.eval_env_list):
                self.eval_reset_manifest.append(
                    {
                        "stage": stage,
                        "seed": int(get_env_attr(env, "seed")),
                        "reset_state_ids": cpu_tree(get_env_attr(env, "reset_state_ids")).tolist(),
                    }
                )
            write_json(Path(self.cfg.paired_eval.output) / f"reset-rank-{self._rank}.json", self.eval_reset_manifest)

        def env_evaluate_step(self, raw_actions, stage_id):
            previous = self.eval_prev_done[stage_id].clone()
            output, metrics = super().env_evaluate_step(raw_actions, stage_id)
            finished = self.eval_prev_done[stage_id] & ~previous.to(self.eval_prev_done[stage_id].device)
            slots = finished.nonzero().flatten().tolist()
            if slots:
                ids = cpu_tree(get_env_attr(self.eval_env_list[stage_id], "reset_state_ids")).tolist()
                records = [
                    {
                        "stage": stage_id,
                        "slot": slot,
                        "reset_state_id": ids[slot],
                        "chunk": self.eval_chunk_index[stage_id],
                        "metrics": {key: cpu_tree(value)[index].tolist() for key, value in metrics.items()},
                    }
                    for index, slot in enumerate(slots)
                ]
                with (Path(self.cfg.paired_eval.output) / f"episodes-rank-{self._rank}.jsonl").open("a") as stream:
                    stream.writelines(json.dumps(record) + "\n" for record in records)
            self.eval_chunk_index[stage_id] += 1
            return output, metrics

    return PairedVLARollout, RecordedEvalEnv


def run_observation(cfg: Any, path: Path, output: Path) -> None:
    """Replay one captured real observation/noise pair without a new simulator loop."""
    import torch
    from rlinf.models import get_model

    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = get_model(cfg.rollout.model).cuda().eval().requires_grad_(False)
    configure_compute(cfg.paired_eval.compute)
    write_json(output / "runtime.json", runtime_receipt())
    capture_prepared_inputs(model, cfg.paired_eval.arm, output / "prepared-inputs.pt")
    verify_compute(cfg.paired_eval.compute, path=output / "first-forward.json")
    actions, result = model.predict_action_batch(payload["observation"], mode="eval", noise=payload["noise"].cuda())
    torch.save(cpu_tree({"actions": actions, "model_actions": result.get("model_actions")}), output / "actions.pt")
    write_json(
        output / "observation-canary.json",
        {
            "source": str(path),
            "source_sha256": sha256(path),
            "noise_sha256": tensor_digest(payload["noise"]),
            "action_shape": list(actions.shape),
            "all_finite": bool(torch.isfinite(actions).all()),
            "simulation_verified": False,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-receipt", type=Path, required=True)
    parser.add_argument("--arm", choices=("original", "enactive"), required=True)
    parser.add_argument("--policy", choices=("P0", "P1"), help="Require the original receipt's policy to match")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise-seed", type=int, required=True)
    parser.add_argument(
        "--mha-fastpath",
        choices=("preserve", "enabled", "disabled"),
        default="preserve",
        help="Explicit paired CI execution contract; preserve leaves the model runtime default unchanged",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--observation", type=Path, help="Replay a captured observation/noise payload on GPU")
    args = parser.parse_args(argv)
    guard_original_imports(args.arm)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Evaluation output must be new: {output}")
    cfg, report = prepare_config(
        args.original_receipt.resolve(),
        arm=args.arm,
        checkpoint=args.checkpoint.resolve(),
        output=output,
        noise_seed=args.noise_seed,
        mha_fastpath=args.mha_fastpath,
    )
    if args.policy is not None and args.policy != report["policy"]:
        raise ValueError("Requested policy differs from the original evaluation receipt")
    import rlinf
    from omegaconf import OmegaConf

    if not Path(rlinf.__file__).resolve().is_relative_to(Path(report["source"]["root"])):
        raise ValueError("Runtime RLinf import differs from the clean original receipt")
    cfg = OmegaConf.create(cfg)
    register_policy(cfg)
    # The inherited native configuration is already resolved and checked above.
    # RLinf validate_cfg also starts a Ray cluster; only a closed-loop run needs
    # that scheduler. A dry run or local observation replay must not launch it.
    if not args.dry_run and args.observation is None:
        from rlinf.config import validate_cfg

        cfg = validate_cfg(cfg)
        report["validation_scope"] = "resolved_native_and_local_contracts_plus_rlinf_cluster"
    else:
        report["validation_scope"] = "resolved_native_and_local_contracts_without_cluster"
    if args.arm == "original" and any(name == "enactive" or name.startswith("enactive.") for name in sys.modules):
        raise RuntimeError("Original evaluation must not import Enactive runtime modules")
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "resolved.yaml", resolve=True)
    report["checkpoint"] = input_identity(args.checkpoint.resolve(), full_hash=not args.dry_run)
    report["resolved_sha256"] = sha256(output / "resolved.yaml")
    report["enactive_modules"] = [name for name in sys.modules if name == "enactive" or name.startswith("enactive.")]
    write_json(output / "receipt.json", report)
    if args.dry_run:
        return 0
    if args.observation:
        run_observation(cfg, args.observation.resolve(), output)
        return 0
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement

    rollout_cls, env_cls = runtime_workers()
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = rollout_cls.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout")
    )
    env = env_cls.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env")
    )
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
    runner.init_workers()
    runner.run()
    report["process_completed"] = True
    report["video_files"] = [str(path.relative_to(output)) for path in output.rglob("*.mp4")]
    report["simulation_verified"] = True
    write_json(output / "receipt.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
