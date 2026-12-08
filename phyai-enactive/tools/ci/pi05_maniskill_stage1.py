"""Run the existing RLinf SFT worker with an Enactive model boundary.

The matched config retains the original loader, sampling, FSDP, optimizer and
runner. Use rlt_upstream_control for the clean source-boundary original
control; both arms run from the repository `.venv`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from omegaconf import OmegaConf
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.ops.arithmetic_spec import (
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    PIXEL_NORM_TENSOR_RESCALE_EAGER,
)
from enactive.training.sft.runtime_config import normalize_image_training_augmentation
from tools.ci.pi05_matched_compute import compute_contract, configure_compute, observe_first_forward
from tools.ci.pi05_pretrained_provenance import file_sha256, verify_pretrained_provenance

PIN = "db66ac56d1aa4a9c8441c4026e4212b21811970d"


def load_policy_export_contract(source, *, expected_sha256=None):
    """Read explicitly selected inference sidecars, never another policy's weights."""
    root = Path(source).resolve()
    path = root / "contract.json"
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Policy export contract changed after preparation")
    payload = json.loads(path.read_text())
    if payload.get("schema") != "enactive.policy-export-contract.v1":
        raise ValueError("Unsupported policy export contract schema")
    files = payload.get("files_sha256", {})
    allowed_files = {"normalization.json", "vla_metadata.json", "policy_tokenizer.model"}
    if set(files) != allowed_files or {p.name for p in root.iterdir()} != allowed_files | {"contract.json"}:
        raise ValueError("Policy export contract must contain only the declared inference sidecars, not weights")
    for name, expected in files.items():
        if not (root / name).is_file() or file_sha256(root / name) != expected:
            raise ValueError(f"Policy export sidecar digest differs: {name}")
    runtime = payload.get("runtime", {})
    if set(runtime) != {
        "online_policy_contract",
        "trajectory_representation",
        "valid_action_dim",
        "action_horizon",
        "num_inference_steps",
    }:
        raise ValueError("Policy export contract runtime contains unsupported or missing fields")
    from enactive.core.checkpoint.schema import validate_checkpoint_runtime_abi

    validate_checkpoint_runtime_abi(runtime)
    config = payload.get("config", {})
    if set(config) - {
        "use_absolute_trajectory",
        "normalization_arithmetic",
        "pixel_normalization_implementation",
        "image_batch_size",
    }:
        raise ValueError("Policy export contract cannot override model structure, operators or precision")
    return payload, {"path": str(root), "sha256": digest, "files_sha256": files}


def apply_policy_export_config(staging, model_config_class, *, num_inference_steps, contract=None):
    """Update the serialized inference contract without mutating the live training model."""
    path = staging / "config.json"
    payload = json.loads(path.read_text())
    generator = payload["dit_config"]["generator_cfg"]
    generator["num_inference_timesteps"] = int(num_inference_steps)
    if contract is not None:
        for name, value in contract["config"].items():
            if name == "image_batch_size":
                payload.setdefault("visual_memory", {})[name] = value
            elif name == "pixel_normalization_implementation":
                # The v1 sidecar predates operator pairs. Translate it when
                # publishing the checkpoint, whose config uses the current schema.
                selection = {
                    "reference": PIXEL_NORM_TENSOR_RESCALE_EAGER,
                    "fp32_divide": PIXEL_NORM_FP32_DIVIDE_EAGER,
                }.get(value)
                if selection is None:
                    raise ValueError(f"Unsupported v1 policy pixel normalization: {value!r}")
                payload["operators"]["pixel_normalization"] = selection.to_dict()
            else:
                payload[name] = value
                if name == "use_absolute_trajectory":
                    generator[name] = value
    # Validate the actual public config owner before publishing modified JSON.
    model_config_class.from_dict(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def export_stage1_policy(
    model,
    *,
    source,
    save_path,
    state_spec,
    parameter_names,
    step,
    action_dim,
    num_inference_steps,
    policy_contract_source=None,
    policy_contract_sha256=None,
):
    """Publish native full weights through the existing portable policy owners."""
    import torch
    from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
    from enactive.core.checkpoint.publication import write_checkpoint_json
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint, publish_path_no_replace
    from enactive.core.checkpoint.sidecars import save_checkpoint_prompt, save_vla_checkpoint_metadata
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    source, save_path = Path(source), Path(save_path)
    output = save_path / "policy"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Portable Stage 1 checkpoint already exists: {output}")
    weights = save_path / "model_state_dict/full_weights.pt"
    saved = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if not saved or any(not name.startswith("model.") for name in saved):
        raise ValueError("Matched Stage 1 weights require the exact model. policy wrapper")
    state = {name.removeprefix("model."): value for name, value in saved.items()}
    if state.keys() != state_spec.keys():
        raise ValueError("Matched Stage 1 saved tensor keys differ from the constructed model")
    for name, (shape, dtype) in state_spec.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"Matched Stage 1 saved tensor shape/dtype differs: {name}")
    parameter_names = set(parameter_names)
    storage = build_parameter_storage_metadata(
        ((name, value) for name, value in state.items() if name in parameter_names),
        named_buffers=((name, value) for name, value in state.items() if name not in parameter_names),
    )
    contract, contract_receipt = (None, None)
    if policy_contract_source is not None:
        contract, contract_receipt = load_policy_export_contract(
            policy_contract_source, expected_sha256=policy_contract_sha256
        )
        runtime = contract["runtime"]
        if (
            runtime["valid_action_dim"] != int(action_dim)
            or runtime["num_inference_steps"] != int(num_inference_steps)
            or runtime["action_horizon"] != model.config.action_horizon
        ):
            raise ValueError(
                "Policy export contract disagrees with the trained action dimensions/horizon or inference steps"
            )
    manifest = deepcopy(validate_loadable_policy_checkpoint(source))
    if contract is not None:
        manifest["runtime"].update(contract["runtime"])
    manifest["global_step"] = int(step)
    manifest["runtime"].update(
        artifact_stage="converted_policy",
        valid_action_dim=int(action_dim),
        num_inference_steps=int(num_inference_steps),
        **storage,
    )
    # This policy is portable inference state. Exact resume remains owned by
    # the native checkpoint beside it, including optimizer, loader and RNG.
    for key in tuple(manifest["runtime"]):
        if key.startswith("training_") or key in {"optimizer_precision", "reduction_precision"}:
            manifest["runtime"].pop(key)
    metadata = json.loads((source / manifest["metadata_file"]).read_text())
    normalization_file = manifest.get("normalization_file")
    normalization = json.loads((source / normalization_file).read_text()) if normalization_file else None
    tokenizer = manifest["runtime"].get("policy_tokenizer_file")
    tokenizer_path = source / tokenizer if tokenizer else None
    if contract is not None:
        sidecars = Path(policy_contract_source)
        metadata = json.loads((sidecars / "vla_metadata.json").read_text())
        normalization = json.loads((sidecars / "normalization.json").read_text())
        tokenizer_path = sidecars / "policy_tokenizer.model"
    staging = output.with_name(f".{output.name}.exporting-{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        _save_pretrained_safetensors(
            model,
            state,
            staging,
            max_shard_size="5GB",
            parameter_dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[storage["parameter_precision"]],
        )
        apply_policy_export_config(
            staging, type(model.config), num_inference_steps=num_inference_steps, contract=contract
        )
        save_checkpoint_prompt(staging, model.config)
        save_vla_checkpoint_metadata(
            staging,
            metadata_payload=metadata,
            manifest_payload=manifest,
            normalization_payload=normalization,
            policy_tokenizer_path=tokenizer_path,
        )
        finalize_policy_checkpoint(staging, expected_global_step=int(step), purpose="load")
        publish_path_no_replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    receipt = {
        "policy": str(output),
        "global_step": int(step),
        "native_weights_sha256": file_sha256(weights),
        "source_manifest_sha256": file_sha256(source / "checkpoint_manifest.json"),
        "policy_manifest_sha256": file_sha256(output / "checkpoint_manifest.json"),
        "portable_exact_resume": False,
        "task_learning_proven": False,
    }
    if contract_receipt is not None:
        receipt["inference_contract_source"] = contract_receipt
    write_checkpoint_json(save_path / "policy-export.json", receipt)
    return receipt


class EnactiveVlaSftWorker(FSDPVlaSftWorker):
    """Native training/resume with model construction and portable export hooks."""

    def init_worker(self) -> None:
        super().init_worker()
        settings = self.cfg.enactive_sft
        from enactive.training.rl.policies.sft_fsdp import (
            install_guarded_direct_tensor_views,
            normalize_fsdp_tensor_view_setter,
            validate_fsdp_tensor_view_setter_config,
        )

        view_setter = normalize_fsdp_tensor_view_setter(settings.get("fsdp_tensor_view_setter"))
        if view_setter == "guarded_direct":
            validate_fsdp_tensor_view_setter_config(
                self.cfg.actor, wrap_strategy=settings.get("fsdp_wrap_strategy", "precision_leaf"), setter=view_setter
            )
            self._matched_tensor_view_contract = install_guarded_direct_tensor_views(self.model)
        from enactive.training.rl.policies.sft_comm import normalize_fsdp_reduction_strategy

        reduction = normalize_fsdp_reduction_strategy(settings.get("fsdp_reduction_strategy"))
        if settings.get("reduction_layout_contract") is not None:
            if reduction != "flat":
                raise ValueError("Reference reduction layout and logical_groups are mutually exclusive")
            from tools.ci.flat_reduce_contract import communication_modes
            from tools.ci.fsdp_reference_reduction import (
                install_reference_layout_reduction,
                validate_reduction_checkpoint_format,
            )

            if self.cfg.actor.get("enable_offload", False):
                raise ValueError("Reference reduction rejects actor offload")
            contract_path = Path(settings.reduction_layout_contract)
            if file_sha256(contract_path) != settings.reduction_layout_contract_sha256:
                raise ValueError("Gradient reduction layout changed after preparation")
            contract = json.loads(contract_path.read_text())
            validate_reduction_checkpoint_format(
                communication_modes(contract), settings.get("checkpoint_format", "dcp")
            )
            self._reference_reducer, self._matched_reduction_contract = install_reference_layout_reduction(
                self.model,
                contract,
                contract_sha256=settings.reduction_layout_contract_sha256,
                grad_scaler=self.grad_scaler,
            )
        if reduction == "logical_groups":
            from enactive.training.rl.policies.sft_comm import install_logical_group_reduction, validate_fsdp_reduction_config

            validate_fsdp_reduction_config(
                self.cfg.actor,
                wrap_strategy=settings.get("fsdp_wrap_strategy", "precision_leaf"),
                reduction_strategy=reduction,
            )
            self._matched_reduction_contract = install_logical_group_reduction(self.model)
        if settings.get("checkpoint_format", "dcp") != "dcp":
            from enactive.training.rl.policies.sft_fsdp import NativeCheckpointStrategy

            self._strategy = NativeCheckpointStrategy(self._strategy, checkpoint_format=settings.checkpoint_format)
        from enactive.training.rl.policies.sft_fsdp import GROUPED_FSDP_WRAP_STRATEGIES

        if settings.get("fsdp_wrap_strategy", "precision_leaf") in GROUPED_FSDP_WRAP_STRATEGIES:
            from enactive.training.rl.policies.sft_fsdp import GroupedClipStrategy

            # Native optimizer_step calls the strategy callback, not a method
            # on the FSDP model. Keep its scaler/optimizer/scheduler path intact.
            self._strategy = GroupedClipStrategy(self._strategy)
        if settings.get("clip_layout_contract") is not None:
            from tools.ci.flat_clip_contract import FlatClipStrategy

            contract_path = Path(settings.clip_layout_contract)
            if file_sha256(contract_path) != settings.clip_layout_contract_sha256:
                raise ValueError("Gradient clip layout changed after preparation")
            self._strategy = FlatClipStrategy(self._strategy, self.model, json.loads(contract_path.read_text()))
        output = Path(settings.output)
        report = configure_compute(settings.compute)
        (output / f"runtime-rank-{self._rank}.json").write_text(json.dumps(report, indent=2) + "\n")
        observe_first_forward(self.model, settings.compute, path=output / f"first-forward-rank-{self._rank}.json")
        (output / f"fsdp-wrap-rank-{self._rank}.json").write_text(
            json.dumps(self._fsdp_wrap_contract(), indent=2) + "\n"
        )

    def get_train_model_output(self, batch):
        controller = getattr(self, "_paired_training_rng", None)
        if controller is not None:
            controller.before_first_training_step()
        return super().get_train_model_output(batch)

    def run_training(self) -> dict[str, float]:
        reducer = getattr(self, "_reference_reducer", None)
        if reducer is not None:
            reducer.begin_update(self.optimizer_steps)
        return super().run_training()

    def _reduce_reference_gradients(self) -> dict[str, Any] | None:
        """Return only after deferred communication; entry gradients are local.

        CI observers requiring postcommunication/preclip gradients must capture
        AFTER this method returns, not at optimizer_step entry. The parent
        still owns unscale, clip, optimizer/scaler updates and step counters.
        """
        reducer = getattr(self, "_reference_reducer", None)
        if reducer is not None:
            return reducer.reduce_(self.optimizer_steps)
        return None

    def optimizer_step(self) -> tuple[float, list[float]]:
        self._reduce_reference_gradients()
        return super().optimizer_step()

    def _fsdp_wrap_contract(self):
        policy = self.model.module
        receipt = dict(getattr(policy, "_matched_fsdp_wrap_receipt", {"strategy": "precision_leaf"}))
        controller = getattr(self, "_paired_training_rng", None)
        if controller is not None:
            receipt["training_rng"] = controller.checkpoint_contract()
        if self.cfg.enactive_sft.get("fsdp_tensor_view_setter", "checked") == "guarded_direct":
            receipt["tensor_view_setter"] = dict(self._matched_tensor_view_contract)
        if self.cfg.enactive_sft.get("fsdp_reduction_strategy", "flat") == "logical_groups":
            receipt["gradient_reduction"] = dict(self._matched_reduction_contract)
        if self.cfg.enactive_sft.get("reduction_layout_contract") is not None:
            receipt["gradient_reduction"] = dict(self._matched_reduction_contract)
        receipt["checkpoint_format"] = self.cfg.enactive_sft.get("checkpoint_format", "dcp")
        from tools.ci.fsdp_reference_reduction import validate_reduction_checkpoint_format

        validate_reduction_checkpoint_format(
            receipt.get("gradient_reduction", {}).get("communication", []), receipt["checkpoint_format"]
        )
        if self.cfg.enactive_sft.get("clip_layout_contract") is not None:
            receipt["clip_layout_contract_sha256"] = self.cfg.enactive_sft.clip_layout_contract_sha256
        if self.cfg.enactive_sft.get("autotune_contract") is not None:
            receipt["compiler_autotune"] = dict(self._autotune_contract_receipt["checkpoint_contract"])
        if "deterministic_algorithms" in self.cfg.enactive_sft.get("compute", {}):
            receipt["compute"] = dict(self.cfg.enactive_sft.compute)
            receipt["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if receipt["checkpoint_format"] == "local_shard":
            receipt["world_size"] = self._world_size
        return receipt

    def load_checkpoint(self, load_path: str) -> None:
        path = Path(load_path) / "enactive-fsdp-wrap.json"
        expected = self._fsdp_wrap_contract()
        saved = json.loads(path.read_text()) if path.is_file() else {"strategy": "precision_leaf"}
        saved.setdefault("checkpoint_format", "dcp")
        if saved != expected:
            raise ValueError(
                "Exact Stage 1 resume requires the same FSDP wrap contract; "
                "use a portable policy for a fresh cross-strategy run"
            )
        controller = getattr(self, "_paired_training_rng", None)
        if controller is None:
            super().load_checkpoint(load_path)
            return
        from tools.ci.pi05_native_rng_restore import require_native_rng_restore

        with require_native_rng_restore(
            load_path, data_loader=self.data_loader, rank=self._rank, world_size=self._world_size
        ):
            super().load_checkpoint(load_path)
        controller.after_checkpoint_restore()

    def model_provider_func(self):
        settings = self.cfg.enactive_sft
        if settings.get("autotune_contract") is not None:
            from tools.ci.inductor_autotune_contract import seed_rank

            self._autotune_contract_receipt = seed_rank(
                contract_path=Path(settings.autotune_contract),
                expected_sha256=settings.autotune_contract_sha256,
                cache_root=Path(settings.autotune_cache_root),
                rank=self._rank,
                world_size=self._world_size,
            )
            (Path(settings.output) / f"autotune-rank-{self._rank}.json").write_text(
                json.dumps(self._autotune_contract_receipt, indent=2) + "\n"
            )
        from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy, load_matched_stage1_model

        if settings.get("paired_rng") is not None:
            from tools.ci.pi05_matched_rng import PairedTrainingRNG

            self._paired_training_rng = PairedTrainingRNG.from_config(
                settings.paired_rng,
                rank=self._rank,
                world_size=self._world_size,
                report_path=Path(settings.output) / f"training-rng-rank-{self._rank}.jsonl",
            )
            self._paired_training_rng.before_model_construction()
        native = self.cfg.actor.model.openpi
        structure = {
            name: native["rlt_" + name]
            for name in ("input_dim", "embed_dim", "prefix_seq_len", "num_layers", "num_heads", "mlp_ratio")
        }
        if settings.get("rlt_sdpa_backend") is not None:
            structure["sdpa_backend"] = settings.rlt_sdpa_backend
        model = load_matched_stage1_model(
            settings.checkpoint,
            reference_dir=settings.reference_dir,
            rlt_config=structure,
            trace_path=settings.get("trace_path"),
            fp32_patch_path=settings.get("fp32_patch_path"),
            operators=settings.get("operators"),
            training_attention_execution=settings.get("training_attention_execution"),
            vision_qkv_layout=settings.get("vision_qkv_layout"),
            flow_matching_loss_reduction=settings.get("flow_matching_loss_reduction"),
        )
        # Capture names before FSDP wraps/flat-packs parameters. Serialization
        # later uses the native full state, never rank-local flattened tensors.
        self._export_model = model
        self._export_state_spec = {
            name: (tuple(value.shape), value.dtype) for name, value in model.state_dict().items()
        }
        self._export_parameter_names = tuple(name for name, _ in model.named_parameters(remove_duplicate=False))
        return EnactiveSFTPolicy(
            model,
            action_dim=self.cfg.actor.model.action_dim,
            trace_path=settings.get("trace_path"),
            fsdp_wrap_strategy=settings.get("fsdp_wrap_strategy", "precision_leaf"),
            image_training_augmentation=settings.get("image_training_augmentation"),
        )

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        import torch

        wrap_contract = self._fsdp_wrap_contract()
        super().save_checkpoint(save_path, step)
        error = [None]
        if self._rank == 0:
            try:
                (Path(save_path) / "enactive-fsdp-wrap.json").write_text(json.dumps(wrap_contract, indent=2) + "\n")
                export_stage1_policy(
                    self._export_model,
                    source=self.cfg.enactive_sft.checkpoint,
                    save_path=save_path,
                    state_spec=self._export_state_spec,
                    parameter_names=self._export_parameter_names,
                    step=step,
                    action_dim=self.cfg.actor.model.action_dim,
                    num_inference_steps=self.cfg.actor.model.num_steps,
                    policy_contract_source=getattr(self.cfg.enactive_sft, "policy_contract_source", None),
                    policy_contract_sha256=getattr(self.cfg.enactive_sft, "policy_contract_sha256", None),
                )
            except Exception as exc:
                import traceback

                traceback.print_exc()
                error[0] = f"{type(exc).__name__}: {exc}"
        # Propagate ordinary rank-zero export failures to every waiting rank;
        # a plain barrier would leave nonzero ranks stuck when publication fails.
        torch.distributed.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f"Portable Stage 1 checkpoint export failed: {error[0]}")


def prepare(args):
    autotune_values = tuple(
        getattr(args, name, None) for name in ("autotune_contract", "autotune_contract_sha256", "autotune_cache_root")
    )
    if any(value is not None for value in autotune_values) and not all(value is not None for value in autotune_values):
        raise ValueError(
            "--autotune-contract, --autotune-contract-sha256 and --autotune-cache-root must be supplied together"
        )
    from rlinf.config import validate_cfg
    from tools.ci.pi05_e2e import checkpoint_digest
    import rlinf

    root = args.upstream_root.resolve()
    if not Path(rlinf.__file__).resolve().is_relative_to(root):
        raise ValueError("RLinf import does not come from the pinned source checkout")
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Original worker source revision differs")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip():
        raise ValueError("Original worker source must remain clean")
    cfg = OmegaConf.load(args.config)
    if cfg.actor.model.model_type != "openpi_rlinf" or cfg.actor.model.openpi.config_name != "pi05_rlt_maniskill_joint":
        raise ValueError("Matched worker requires the original ManiSkill joint loader config")
    if (
        cfg.actor.model.precision is not None
        or cfg.actor.fsdp_config.amp_autocast.enabled
        or cfg.actor.model.openpi.rlt_alpha != 1.0
        or cfg.actor.model.openpi.rlt_image_only
        or not cfg.actor.model.openpi.rlt_use_mask
    ):
        raise ValueError("Unsupported change to matched precision or objective")
    initial = json.loads((args.reference_dir / "native-initial.json").read_text())
    if not initial.get("passed") or initial["config_sha256"] != file_sha256(args.config):
        raise ValueError("Initialization reference is not bound to this original config")
    checkpoint_sha = checkpoint_digest(args.checkpoint)
    admission = verify_pretrained_provenance(args.checkpoint, args.provenance, args.provenance_sha256, checkpoint_sha)
    cfg.enactive_sft = {
        "checkpoint": str(args.checkpoint.resolve()),
        "reference_dir": str(args.reference_dir.resolve()),
        "output": str(args.output.resolve()),
        "image_training_augmentation": normalize_image_training_augmentation(
            getattr(args, "image_training_augmentation", None)
        ),
        "compute": compute_contract(
            args.float32_matmul_precision,
            deterministic_algorithms=True if getattr(args, "deterministic_compute", False) else None,
        ),
    }
    from enactive.training.rl.policies.sft_fsdp import (
        GROUPED_FSDP_WRAP_STRATEGIES,
        normalize_fsdp_wrap_strategy,
        validate_grouped_fsdp_config,
    )

    wrap_strategy = normalize_fsdp_wrap_strategy(getattr(args, "fsdp_wrap_strategy", None))
    cfg.enactive_sft.fsdp_wrap_strategy = wrap_strategy
    from enactive.training.rl.policies.sft_fsdp import (
        normalize_fsdp_tensor_view_setter,
        validate_fsdp_tensor_view_setter_config,
    )

    view_setter = normalize_fsdp_tensor_view_setter(getattr(args, "fsdp_tensor_view_setter", None))
    cfg.enactive_sft.fsdp_tensor_view_setter = view_setter
    validate_fsdp_tensor_view_setter_config(cfg.actor, wrap_strategy=wrap_strategy, setter=view_setter)
    from enactive.training.rl.policies.sft_comm import normalize_fsdp_reduction_strategy, validate_fsdp_reduction_config

    reduction = normalize_fsdp_reduction_strategy(getattr(args, "fsdp_reduction_strategy", None))
    cfg.enactive_sft.fsdp_reduction_strategy = reduction
    validate_fsdp_reduction_config(cfg.actor, wrap_strategy=wrap_strategy, reduction_strategy=reduction)
    reduction_layout = getattr(args, "reduction_layout_contract", None)
    if reduction_layout is not None:
        if reduction != "flat":
            raise ValueError("--reduction-layout-contract and logical_groups are mutually exclusive")
        validate_grouped_fsdp_config(cfg.actor)
        if cfg.actor.get("enable_offload", False):
            raise ValueError("--reduction-layout-contract rejects actor offload")
        payload = json.loads(reduction_layout.read_text())
        from tools.ci.flat_reduce_contract import communication_modes

        reduction_communication = communication_modes(payload)
        cfg.enactive_sft.reduction_layout_contract = str(reduction_layout.resolve())
        cfg.enactive_sft.reduction_layout_contract_sha256 = file_sha256(reduction_layout)
    checkpoint_format = getattr(args, "checkpoint_format", "dcp")
    if checkpoint_format not in {"dcp", "local_shard"}:
        raise ValueError("--checkpoint-format must be dcp or local_shard")
    if reduction_layout is not None:
        from tools.ci.fsdp_reference_reduction import validate_reduction_checkpoint_format

        validate_reduction_checkpoint_format(reduction_communication, checkpoint_format)
    cfg.enactive_sft.checkpoint_format = checkpoint_format
    if wrap_strategy in GROUPED_FSDP_WRAP_STRATEGIES:
        validate_grouped_fsdp_config(cfg.actor)
    policy_contract_receipt = None
    if getattr(args, "policy_contract_source", None) is not None:
        contract, policy_contract_receipt = load_policy_export_contract(args.policy_contract_source)
        if (
            contract["runtime"]["num_inference_steps"] != cfg.actor.model.num_steps
            or contract["runtime"]["valid_action_dim"] != cfg.actor.model.action_dim
            or contract["runtime"]["action_horizon"] != cfg.actor.model.openpi.action_horizon
        ):
            raise ValueError("Policy export contract differs from the selected training/evaluation recipe")
        cfg.enactive_sft.policy_contract_source = policy_contract_receipt["path"]
        cfg.enactive_sft.policy_contract_sha256 = policy_contract_receipt["sha256"]
    actor_placement = getattr(args, "actor_placement", None)
    if actor_placement is not None:
        cfg.cluster.component_placement = {"actor,env,rollout": actor_placement}
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")
        cfg.runner.max_steps = int(args.max_steps)
    if args.micro_batch_size is not None:
        if args.micro_batch_size < 1:
            raise ValueError("--micro-batch-size must be positive")
        cfg.actor.micro_batch_size = int(args.micro_batch_size)
    if args.global_batch_size is not None:
        if args.global_batch_size < 1:
            raise ValueError("--global-batch-size must be positive")
        cfg.actor.global_batch_size = int(args.global_batch_size)
    if args.actor_seed is not None:
        cfg.actor.seed = int(args.actor_seed)
    if getattr(args, "paired_rng", False):
        from tools.ci.pi05_matched_rng import paired_rng_config

        cfg.enactive_sft.paired_rng = paired_rng_config(
            initialization_seed=initial["seed"], training_seed=cfg.actor.seed
        )
    if args.trace_path is not None:
        cfg.enactive_sft.trace_path = str(args.trace_path.resolve())
    if args.fp32_patch_path is not None:
        cfg.enactive_sft.fp32_patch_path = str(args.fp32_patch_path.resolve())
    clip_layout = getattr(args, "clip_layout_contract", None)
    if clip_layout is not None:
        from enactive.training.rl.policies.sft_fsdp import GROUPED_FSDP_WRAP_STRATEGIES, validate_grouped_fsdp_config

        if args.fsdp_wrap_strategy not in GROUPED_FSDP_WRAP_STRATEGIES:
            raise ValueError("--clip-layout-contract requires explicit grouped NO_SHARD wrapping")
        validate_grouped_fsdp_config(cfg.actor)
        clip_payload = json.loads(clip_layout.read_text())
        if clip_payload.get("version") != 1 or not clip_payload.get("groups"):
            raise ValueError("--clip-layout-contract requires a nonempty version 1 layout")
        cfg.enactive_sft.clip_layout_contract = str(clip_layout.resolve())
        cfg.enactive_sft.clip_layout_contract_sha256 = file_sha256(clip_layout)
    if args.operators is not None:
        cfg.enactive_sft.operators = args.operators
    for name in (
        "training_attention_execution",
        "vision_qkv_layout",
        "flow_matching_loss_reduction",
        "rlt_sdpa_backend",
    ):
        value = getattr(args, name, None)
        if value is not None:
            cfg.enactive_sft[name] = value
    if args.no_save:
        cfg.runner.save_interval = -1
    if cfg.runner.save_interval != -1 and not cfg.actor.fsdp_config.get("save_full_model_weights", True):
        raise ValueError("Matched Stage 1 portable export requires native save_full_model_weights")
    cfg.runner.logger.log_path = str(args.output.resolve() / "results")
    cfg.runner.logger.experiment_name = "matched_enactive_stage1"
    if getattr(args, "deterministic_compute", False):
        from tools.ci.pi05_matched_compute import prepare_compute_environment

        environment = prepare_compute_environment(cfg.enactive_sft.compute)
        cfg.enactive_sft.compute.cublas_workspace_config = environment["CUBLAS_WORKSPACE_CONFIG"]
    # Declare optional Enactive fields before the upstream validator locks the config.
    if autotune_values[0] is not None:
        cfg.enactive_sft.autotune_contract = str(autotune_values[0].resolve())
        cfg.enactive_sft.autotune_contract_sha256 = autotune_values[1]
        cfg.enactive_sft.autotune_cache_root = str(autotune_values[2])
    cfg = validate_cfg(cfg)
    autotune_receipt = None
    if autotune_values[0] is not None:
        from tools.ci.inductor_autotune_contract import prepare_contract

        autotune_receipt = prepare_contract(
            contract_path=autotune_values[0], expected_sha256=autotune_values[1], cache_root=autotune_values[2]
        )
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.output / "resolved.yaml", resolve=True)
    receipt = {
        "source": {"root": str(root), "commit": PIN, "clean": True},
        "original_config": str(args.config.resolve()),
        "original_config_sha256": file_sha256(args.config),
        "resolved_config_sha256": file_sha256(args.output / "resolved.yaml"),
        "checkpoint_sha256": checkpoint_sha,
        "pretrained_admission": admission,
        "reference_receipt_sha256": file_sha256(args.reference_dir / "native-initial.json"),
        "worker": "EnactiveVlaSftWorker: native training/resume with model construction and portable export",
        "portable_policy_subdirectory": "policy",
        "policy_contract_source": policy_contract_receipt,
        "runtime_max_steps": int(cfg.runner.max_steps),
        "max_steps_override": args.max_steps,
        "runtime_micro_batch_size": int(cfg.actor.micro_batch_size),
        "runtime_global_batch_size": int(cfg.actor.global_batch_size),
        "image_training_augmentation": cfg.enactive_sft.image_training_augmentation,
        "actor_seed_override": args.actor_seed,
        "paired_rng": OmegaConf.to_container(cfg.enactive_sft.paired_rng, resolve=True)
        if cfg.enactive_sft.get("paired_rng") is not None
        else None,
        "actor_placement_override": actor_placement,
        "fsdp_wrap_strategy": wrap_strategy,
        "fsdp_tensor_view_setter": view_setter,
        "fsdp_reduction_strategy": reduction,
        "checkpoint_format": checkpoint_format,
        "trace_path": str(args.trace_path.resolve()) if args.trace_path else None,
        "fp32_patch_path": str(args.fp32_patch_path.resolve()) if args.fp32_patch_path else None,
        "training_attention_override": getattr(args, "training_attention_execution", None),
        "operators": args.operators,
        "operator_overrides": {
            name: getattr(args, name, None)
            for name in (
                "vision_qkv_layout",
                "flow_matching_loss_reduction",
                "rlt_sdpa_backend",
            )
        },
        "compute": OmegaConf.to_container(cfg.enactive_sft.compute, resolve=True),
        "input_dtype_hooks": False,
        "batch_size_overrides": {
            "micro": args.micro_batch_size,
            "global": args.global_batch_size,
        },
        "save_interval": int(cfg.runner.save_interval),
        "no_save": bool(args.no_save),
        "original_owners": [
            "FSDPVlaSftWorker.build_dataloader",
            "FSDPSftWorker.run_training",
            "FSDPModelManager.build_optimizer",
            "FSDPModelManager.build_lr_scheduler",
            "SFTRunner",
        ],
        "dry_run": args.dry_run,
        "runtime_admitted": False,
        "learning_proven": False,
        "original_control_is_separate": True,
    }
    if autotune_receipt is not None:
        receipt["compiler_autotune"] = autotune_receipt
    if reduction_layout is not None:
        receipt["reference_reduction_candidate"] = {
            "strategy": "reference_layout_deferred",
            "layout_version": payload["version"],
            "contract_sha256": cfg.enactive_sft.reduction_layout_contract_sha256,
            "full_model_validation_passed": False,
        }
        if payload["version"] >= 2:
            receipt["reference_reduction_candidate"]["communication"] = list(reduction_communication)
        if payload["version"] == 3:
            from tools.ci.flat_reduce_contract import reduction_trees

            receipt["reference_reduction_candidate"]["reduction_trees"] = list(reduction_trees(payload))
    (args.output / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return cfg, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream-root", "config", "checkpoint", "reference-dir", "provenance", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--provenance-sha256", required=True)
    parser.add_argument(
        "--policy-contract-source",
        type=Path,
        help="Optional hashed inference-only metadata directory for portable exports; "
        "never changes training inputs, weights, precision or resume state",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Optional bounded smoke run after validating the original config"
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Optional bounded smoke override after validating the original config",
    )
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help="Optional bounded smoke override after validating the original config",
    )
    parser.add_argument(
        "--actor-seed",
        type=int,
        default=None,
        help="Override the loader seed; with --paired-rng also sets the fresh process "
        "training seed base (rank is added)",
    )
    parser.add_argument(
        "--paired-rng",
        action="store_true",
        help="Explicitly pair process RNG: reference receipt seed before model construction, "
        "actor.seed + rank before the first fresh forward; exact resume keeps restored RNG",
    )
    parser.add_argument(
        "--deterministic-compute",
        action="store_true",
        help="Opt into deterministic PyTorch kernels; requires CUBLAS_WORKSPACE_CONFIG "
        "set before CUDA starts; omission preserves the existing kernel policy",
    )
    parser.add_argument(
        "--actor-placement",
        default=None,
        help="Explicit native component placement, for example 1-2; omitted preserves the source config",
    )
    from enactive.training.rl.policies.sft_fsdp import FSDP_TENSOR_VIEW_SETTERS, FSDP_WRAP_STRATEGIES

    parser.add_argument(
        "--fsdp-wrap-strategy",
        choices=FSDP_WRAP_STRATEGIES,
        default="precision_leaf",
        help="Optional homogeneous forward grouping with original logical gradient clipping; "
        "NO_SHARD only, exact resume requires the same strategy",
    )
    from enactive.training.rl.policies.sft_comm import FSDP_REDUCTION_STRATEGIES

    parser.add_argument(
        "--fsdp-reduction-strategy",
        choices=FSDP_REDUCTION_STRATEGIES,
        default="flat",
        help="flat keeps existing FSDP reduction; logical_groups uses original precision-leaf "
        "collective boundaries with grouped wrapping; exact resume requires the same layout",
    )
    parser.add_argument(
        "--fsdp-tensor-view-setter",
        choices=FSDP_TENSOR_VIEW_SETTERS,
        default="checked",
        help="checked preserves existing FSDP assignment; guarded_direct selects the upstream "
        "tensor-view fast setter only for validated matched grouped owners, preserving "
        "Parameter assignment; exact resume requires the same choice",
    )
    parser.add_argument(
        "--checkpoint-format",
        choices=("dcp", "local_shard"),
        default="dcp",
        help="Existing native training-state format; local_shard stores one state per rank "
        "and requires the same world size to resume; mandatory with local gradient "
        "communication; portable policy export is unchanged",
    )
    parser.add_argument(
        "--trace-path", type=Path, default=None, help="Optional small JSONL tensor trace for a parity probe"
    )
    parser.add_argument(
        "--fp32-patch-path", type=Path, default=None, help="Optional native-mapped FP32-only checkpoint parity patch"
    )
    parser.add_argument(
        "--clip-layout-contract",
        type=Path,
        help="Explicit CI flat-gradient layout JSON captured from a reference execution; "
        "preserves dtype and optimizer ownership, requires grouped NO_SHARD; "
        "exact resume requires the same layout digest",
    )
    parser.add_argument(
        "--reduction-layout-contract",
        type=Path,
        help="Explicit candidate CI reference layout: v1 averages all active groups; "
        "v2/v3 require per-group communication mean or local; "
        "v3 mean groups may specify a storage-dtype binary reduction_tree; "
        "NO_SHARD/no AMP or offload only, incompatible with logical_groups; "
        "keeps dtype and parent optimizer; resume requires the same contract and world size",
    )
    parser.add_argument(
        "--autotune-contract",
        type=Path,
        help="Optional portable CI compiler-selection JSON captured from actual reference launches; "
        "seeds only fresh Enactive per-rank caches before model construction",
    )
    parser.add_argument(
        "--autotune-contract-sha256",
        help="Required SHA256 with --autotune-contract; exact resume binds this digest, "
        "compiler identity and world size",
    )
    parser.add_argument(
        "--autotune-cache-root",
        type=Path,
        help="Required absolute private cache root with --autotune-contract; each rank-N "
        "must be absent; may be node-local; use a fresh root on restart",
    )
    parser.add_argument(
        "--operators",
        type=json.loads,
        help='JSON mapping of operator names to {"numerics", "backend"} pairs; omitted preserves the checkpoint',
    )
    parser.add_argument(
        "--training-attention-execution",
        choices=("split", "joint"),
        type=normalize_training_attention_execution,
        help="Training attention topology; joint combines compatible rotary inputs automatically; cached inference remains split",
    )
    parser.add_argument(
        "--vision-qkv-layout",
        choices=("separate", "packed"),
        help="Explicit arithmetic override; omitted preserves checkpoint configuration",
    )
    parser.add_argument(
        "--image-training-augmentation",
        choices=("random", "fixed_crop", "none"),
        help="Training image transform (default: random); choose none for preprocessed inputs",
    )
    parser.add_argument(
        "--flow-matching-loss-reduction",
        choices=("masked_mean", "dense_mean"),
        help="Explicit dense mean requires fully supervised effective loss elements",
    )
    parser.add_argument(
        "--rlt-sdpa-backend",
        choices=("auto", "math"),
        help="Explicit arithmetic override; omitted preserves checkpoint configuration",
    )
    parser.add_argument(
        "--float32-matmul-precision",
        choices=("high", "highest"),
        default="high",
        help="Matched worker arithmetic after initialization: high matches native Pi0; "
        "highest selects a controlled comparison without changing model dtypes",
    )
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint writes for a bounded smoke run")
    args = parser.parse_args()
    cfg, receipt = prepare(args)
    if args.dry_run:
        print(json.dumps(receipt, indent=2))
        return
    from rlinf.runners.sft_runner import SFTRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster).get_strategy("actor")
    actor = EnactiveVlaSftWorker.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=placement
    )
    runner = SFTRunner(cfg=cfg, actor=actor)
    runner.init_workers()
    runner.run()
    receipt.update(runtime_admitted=True, process_exit=0)
    (args.output / "completion.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
