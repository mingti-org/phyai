"""Strict, CPU-only import of a full Pi0.5/RLT feature checkpoint.

Tensor layout adapted from RLinf's Apache-2.0 checkpoint converter.
Source: RLinf/RLinf, openpi_rlinf_to_openpi_pytorch.py (db66ac56).
No reference package is imported at runtime.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

from tools.openpi.pi05_mapper import openpi_pi05_key_to_enactive_full_key


WEIGHT_LOAD_SEMANTICS = ("source", "rlinf_selective_bf16")
_RLINF_FP32_ISLANDS = (
    "img.stem.weight",
    "img.stem.bias",
    "img.pos_embedding",
    "pre_attention_norms",
    "pre_ffw_norms",
    "final_norms",
)


def _tensor_sha256(value: torch.Tensor) -> str:
    digest = hashlib.sha256(
        json.dumps({"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True).encode()
    )
    digest.update(memoryview(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def apply_weight_load_semantics(
    source: dict[str, torch.Tensor],
    *,
    semantics: str = "source",
    preserve_source_storage: bool = False,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Choose source values or explicit RLinf post-load values before mapping.

    The pinned RLinf loader first copies weights into FP32 Pi0 parameters, then
    casts llm/img to BF16 and restores designated FP32 islands. The restoration
    keeps BF16-rounded values. Other action/time/state/RLT parameters never pass
    through that BF16 cast. This is an offline reference-loading contract, not a
    model precision option or a correction to source training weights.
    """
    if semantics not in WEIGHT_LOAD_SEMANTICS:
        raise ValueError(f"weight_load_semantics must be one of {WEIGHT_LOAD_SEMANTICS}")
    effective, tensors = {}, {}
    source_digest, effective_digest = hashlib.sha256(), hashlib.sha256()
    changed_tensors = changed_elements = dtype_changes = 0
    for original in sorted(source):
        value = source[original]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise TypeError(f"CPU tensor required for source checkpoint entry: {original}")
        selected = value
        operation = "identity"
        if semantics == "rlinf_selective_bf16" and value.is_floating_point():
            if value.dtype not in {torch.float32, torch.bfloat16}:
                raise ValueError(f"rlinf_selective_bf16 requires FP32/BF16 source tensors: {original}")
            key = original.removeprefix("model.")
            if key.startswith(("llm.", "img.")):
                selected = value.to(torch.bfloat16)
                operation = "bf16"
                if any(part in key for part in _RLINF_FP32_ISLANDS):
                    selected = selected.float()
                    operation = "bf16_then_fp32"
            else:
                # Pi0 action/time/state/value heads and RLT owners load in FP32.
                selected = value.float()
                operation = "fp32_load"
        if preserve_source_storage and selected.dtype != value.dtype:
            raise ValueError(
                f"--preserve-source-storage conflicts with {semantics} for {original}: "
                f"source {value.dtype}, effective {selected.dtype}. Use a source checkpoint "
                "with matching selective storage; the importer will not silently recast it."
            )
        changed = int(torch.count_nonzero(selected != value)) if selected is not value else 0
        before = _tensor_sha256(value)
        after = before if selected is value else _tensor_sha256(selected)
        effective[original] = selected
        tensors[original] = {
            "shape": list(value.shape),
            "elements": value.numel(),
            "operation": operation,
            "source_dtype": str(value.dtype),
            "effective_dtype": str(selected.dtype),
            "source_sha256": before,
            "effective_sha256": after,
            "changed_elements": changed,
        }
        changed_tensors += bool(changed)
        changed_elements += changed
        dtype_changes += selected.dtype != value.dtype
        for digest, tensor_hash in ((source_digest, before), (effective_digest, after)):
            digest.update(json.dumps([original, tensor_hash], separators=(",", ":")).encode())
    return effective, {
        "semantics": semantics,
        "reference_contract": "RLinf db66ac56: load_full_weights then _apply_openpi_param_dtypes(bfloat16)"
        if semantics != "source"
        else None,
        "purpose": "Reproduce the reference loader's effective weights; not a training-weight repair"
        if semantics != "source"
        else "Preserve source checkpoint values before export dtype selection",
        "source_state_sha256": source_digest.hexdigest(),
        "effective_state_sha256": effective_digest.hexdigest(),
        "changed_tensor_count": changed_tensors,
        "changed_element_count": changed_elements,
        "dtype_changed_tensor_count": dtype_changes,
        "tensors": tensors,
    }


def map_rlt_checkpoint(source):
    """Consume every source tensor; return native weights and a complete mapping ledger."""
    mapped, ledger = {}, {}
    vision = "understander.model.vision_tower.vision_model."
    und = "understander.model.language_model."
    gen = "generator.flow_model."

    def put(src, dst, value):
        if dst in mapped:
            raise ValueError(f"Duplicate target tensor: {dst}")
        mapped[dst] = value
        ledger.setdefault(src, []).append(dst)

    for original, value in source.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Non-tensor checkpoint entry: {original}")
        key = original.removeprefix("model.")
        if original.startswith("rlt_module."):
            put(original, original, value)
        elif key == "llm.embedder.embedding.weight":
            put(original, und + "embed_tokens.weight", value)
            put(original, "understander.lm_head.weight", value)
        elif key == "img.pos_embedding":
            put(original, vision + "embeddings.position_embedding.weight", value.squeeze(0))
        elif key.startswith("img.stem."):
            put(original, vision + "embeddings.patch_embedding." + key.split(".")[-1], value)
        elif key.startswith("img.head."):
            put(original, "understander.model.multi_modal_projector.linear." + key.split(".")[-1], value)
        elif key.startswith("img.encoder.norm."):
            put(original, vision + "post_layernorm." + key.split(".")[-1], value)
        elif match := re.fullmatch(r"img.encoder.layers.(\d+).(.+)", key):
            index, tail = match.groups()
            base = vision + f"encoder.layers.{index}."
            if tail.startswith("attn.in_proj_"):
                suffix = tail.removeprefix("attn.in_proj_")
                for name, tensor in zip(("q", "k", "v"), value.chunk(3, dim=0), strict=True):
                    put(original, base + f"self_attn.{name}_proj.{suffix}", tensor.contiguous())
            else:
                replacements = {
                    "norm1.": "layer_norm1.",
                    "norm2.": "layer_norm2.",
                    "attn.out_proj.": "self_attn.out_proj.",
                    "mlp.": "mlp.",
                }
                prefix = next((p for p in replacements if tail.startswith(p)), None)
                if prefix is None:
                    raise ValueError(f"Unknown vision key: {original}")
                put(original, base + replacements[prefix] + tail[len(prefix) :], value)
        elif match := re.fullmatch(r"llm.layers.(\d+).(.+)", key):
            index, tail = match.groups()
            if attn := re.fullmatch(r"attn.(q_proj|k_proj|v_proj|o_proj).([01]).weight", tail):
                projection, expert = attn.groups()
                base = und if expert == "0" else gen + "generator_model."
                put(original, base + f"layers.{index}.self_attn.{projection}.weight", value)
            elif mlp := re.fullmatch(r"mlps.([01]).(w_gating|w_linear)", tail):
                expert, name = mlp.groups()
                base = (und if expert == "0" else gen + "generator_model.") + f"layers.{index}.mlp."
                if name == "w_gating":
                    put(original, base + "gate_proj.weight", value[0].T.contiguous())
                    put(original, base + "up_proj.weight", value[1].T.contiguous())
                else:
                    put(original, base + "down_proj.weight", value.T.contiguous())
            elif norm := re.fullmatch(r"(pre_attention_norms|pre_ffw_norms).([01]).(.+)", tail):
                name, expert, suffix = norm.groups()
                if expert == "0" and suffix == "scale":
                    field = "input_layernorm" if name == "pre_attention_norms" else "post_attention_layernorm"
                    put(original, und + f"layers.{index}.{field}.weight", value)
                elif expert == "1" and suffix in {"ada_modulation.weight", "ada_modulation.bias"}:
                    field = "adarms_input_proj" if name == "pre_attention_norms" else "adarms_post_proj"
                    put(original, gen + f"{field}.{index}." + suffix.split(".")[-1], value)
                else:
                    raise ValueError(f"Unknown norm key: {original}")
            else:
                raise ValueError(f"Unknown decoder key: {original}")
        elif key == "llm.final_norms.0.scale":
            put(original, und + "norm.weight", value)
        elif key.startswith("llm.final_norms.1.ada_modulation."):
            put(original, gen + "adarms_final_proj." + key.split(".")[-1], value)
        else:
            dst = openpi_pi05_key_to_enactive_full_key(key)
            if dst is None:
                raise ValueError(f"Unmapped source tensor: {original}")
            put(original, dst, value)
    if not any(k.startswith("rlt_module.encoder.") for k in mapped):
        raise ValueError("Source checkpoint does not contain a trained RLT encoder")
    if not any(k.startswith("rlt_module.decoder.") for k in mapped):
        raise ValueError("Source checkpoint does not contain the full RLT decoder")
    return mapped, ledger


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _import_config(args, mapped):
    from tools.openpi.convert_openpi_pi05_to_policy import build_policy_pi05_config
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    steps = getattr(args, "num_inference_steps", 4)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("num-inference-steps must be a positive integer")
    prefix_len, width = mapped["rlt_module.encoder.prefix_pos_enc"].shape
    layers = {int(k.split(".")[3]) for k in mapped if k.startswith("rlt_module.encoder.layers.")}
    source = getattr(args, "config_source", None)
    if source:
        config = ActionFlowConfig.from_pretrained(source, local_files_only=True)
        if config.understander_backend != "paligemma" or config.rlt_actor is not None:
            raise ValueError("RLT import config must be a PaliGemma action-flow policy without an actor")
        if config.action_horizon != args.action_horizon:
            raise ValueError("Config source action horizon differs from explicit import contract")
        structure = config.rlt or {}
        for name, expected in {"embed_dim": width, "prefix_seq_len": prefix_len, "num_layers": len(layers)}.items():
            if structure.get(name) != expected:
                raise ValueError(f"Config source RLT {name} differs from source weights")
        if not config.use_absolute_trajectory or not config.dit_config["generator_cfg"].get("use_absolute_trajectory"):
            raise ValueError("Config source must preserve the explicit absolute-target action contract")
    else:
        config = build_policy_pi05_config(dtype=args.dtype, action_horizon=args.action_horizon)
        config.use_absolute_trajectory = True
        config.dit_config["generator_cfg"]["use_absolute_trajectory"] = True
        config.rlt = {
            "input_dim": width,
            "embed_dim": width,
            "prefix_seq_len": prefix_len,
            "num_layers": len(layers),
            "num_heads": 8,
            "mlp_ratio": 4.0,
        }
        config.rlt_actor = None
        config.vlm_config["vl_config"]["text_config"]["hidden_activation"] = "gelu"
        config.vlm_config["vl_config"]["vision_config"]["hidden_act"] = "gelu"
    config.dit_config["generator_cfg"]["num_inference_timesteps"] = steps
    config.dit_config["generator_cfg"]["time_condition_granularity"] = "chunk"
    return config


def convert_rlt_checkpoint(args):
    from tools.openpi.convert_openpi_pi05_to_policy import _write_paligemma_processor_assets
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
    from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
    from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
    from enactive.modeling.models.common.flow_matching_state import FLOW_TRAINING_BUFFER_NAMES
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint

    source = Path(args.openpi_checkpoint).expanduser()
    if source.is_dir():
        source = source / "actor/model_state_dict/full_weights.pt"
    output = Path(args.output_dir).expanduser()
    if output.exists() and any(output.iterdir()) and not args.skip_save:
        raise FileExistsError(f"Refusing to replace existing checkpoint: {output}")
    if not args.normalization_json or not args.policy_tokenizer or not args.action_horizon or not args.metadata_json:
        raise ValueError("RLT import requires explicit normalization, tokenizer, metadata and action horizon")
    from enactive.core.common.joint_action import joint_position_action_contract_from_metadata

    metadata = json.loads(Path(args.metadata_json).read_text())
    action_contract = joint_position_action_contract_from_metadata(metadata)
    if action_contract is None or not action_contract.is_absolute_target:
        raise ValueError("RLinf RLT import requires explicit absolute-target joint metadata")
    if action_contract.action_dim != args.valid_action_dim:
        raise ValueError("Metadata action dimension differs from --valid-action-dim")
    stats = json.loads(Path(args.normalization_json).read_text())
    stats = stats.get("norm_stats", stats)
    stats = {"state": stats["state"], "actions": stats.get("actions", stats.get("action"))}
    # State and action widths need not match (for example two finger positions
    # in state, but one gripper command). Preserve the source state contract.
    stats["actions"]["valid_dim"] = args.valid_action_dim
    normalization_arithmetic = getattr(args, "normalization_arithmetic", None)
    if normalization_arithmetic is not None:
        for value in stats.values():
            value["normalization_arithmetic"] = normalization_arithmetic
    PolicyNormalizer(stats)
    source_state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    preserve_storage = getattr(args, "preserve_source_storage", False)
    effective_state, weight_load_report = apply_weight_load_semantics(
        source_state,
        semantics=getattr(args, "weight_load_semantics", "source"),
        preserve_source_storage=preserve_storage,
    )
    mapped, ledger = map_rlt_checkpoint(effective_state)
    config = _import_config(args, mapped)

    assert config.use_absolute_trajectory and config.dit_config["generator_cfg"]["use_absolute_trajectory"]
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = LayerwiseModel(config)
    missing, unexpected = model.load_state_dict(mapped, strict=False, assign=True)
    allowed = re.compile(
        r"generator\.flow_model\.(generator_model\.(layers\.\d+\.(input_layernorm|post_attention_layernorm)|norm)\.weight|state_proj\.(weight|bias)|action_min|action_max|traj_min|traj_max)"
    )
    training_buffers = {f"generator.flow_model.{name}" for name in FLOW_TRAINING_BUFFER_NAMES}
    unexplained = [key for key in missing if not allowed.fullmatch(key) and key not in training_buffers]
    if unexpected or unexplained:
        raise ValueError(f"Checkpoint coverage failed: missing={unexplained}, unexpected={unexpected}")
    # Unused state projections are native construction details, not source
    # policy parameters. Materialize them without allocating a second full model.
    for key in missing:
        parent_name, field = key.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        value = getattr(parent, field)
        if value.is_meta:
            materialized = torch.zeros(tuple(value.shape), dtype=getattr(torch, args.dtype))
            if isinstance(value, torch.nn.Parameter):
                setattr(parent, field, torch.nn.Parameter(materialized))
            else:
                parent.register_buffer(field, materialized)
    # assign=True preserves source tensor storage, but installs separate
    # Parameter objects for serialized aliases. Restore the model-owned ties.
    model.tie_weights()
    assert model.generator.config.generator_cfg.use_absolute_trajectory, "generator lost absolute action semantics"
    if not preserve_storage:
        model.to(dtype=getattr(torch, args.dtype))
    persistent_state = model.state_dict()
    storage = build_parameter_storage_metadata(
        model.named_parameters(remove_duplicate=False),
        named_buffers=((name, value) for name, value in model.named_buffers() if name in persistent_state),
    )
    report = {
        "source_format": "rlinf_rlt",
        "source_sha256": sha256_file(source),
        "normalization_sha256": sha256_file(args.normalization_json),
        "tokenizer_sha256": sha256_file(args.policy_tokenizer),
        "source_tensor_count": len(source_state),
        "weight_load": weight_load_report,
        "export_storage_selection": "source" if preserve_storage else args.dtype,
        "mapped_tensor_count": len(mapped),
        "mapping": ledger,
        "unused_native_tensors": missing,
        "action_frame": action_contract.reference_frame,
        "action_representation": "absolute_target",
        "action_horizon": args.action_horizon,
        "num_inference_steps": config.dit_config["generator_cfg"]["num_inference_timesteps"],
        "preserve_source_storage": preserve_storage,
        "parameter_storage": storage,
        "config_source": str(args.config_source) if getattr(args, "config_source", None) else None,
        "config_source_sha256": sha256_file(Path(args.config_source) / "config.json")
        if getattr(args, "config_source", None)
        else None,
        "normalization_arithmetic": {
            name: value.get("normalization_arithmetic", "float32") for name, value in stats.items()
        },
    }
    if args.skip_save:
        return report
    output.mkdir(parents=True, exist_ok=True)
    begin_policy_export(output)
    model.save_pretrained(output, safe_serialization=True, max_shard_size=args.max_shard_size)
    _write_paligemma_processor_assets(output, Path(args.policy_tokenizer))
    saved_config = json.loads((output / "config.json").read_text())
    if not saved_config["dit_config"]["generator_cfg"]["use_absolute_trajectory"]:
        raise RuntimeError("Native serialization lost the absolute action contract")

    (output / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_policy_export_contract(
        output,
        artifact_stage="converted_policy",
        action_horizon=args.action_horizon,
        runtime={
            "online_policy_contract": "manipulation",
            "valid_action_dim": args.valid_action_dim,
            "trajectory_representation": "absolute_target",
            "num_inference_steps": report["num_inference_steps"],
            **storage,
        },
        metadata_payload=metadata,
        normalization_payload=stats,
        policy_tokenizer_path=args.policy_tokenizer,
    )
    finalize_policy_checkpoint(output, purpose="load")
    return {k: v for k, v in report.items() if k != "mapping"}


def main():
    import argparse
    from enactive.core.common.quantiles import NORMALIZATION_ARITHMETICS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--normalization-json", required=True)
    parser.add_argument("--policy-tokenizer", required=True)
    parser.add_argument("--metadata-json", required=True)
    parser.add_argument("--action-horizon", type=int, required=True)
    parser.add_argument("--valid-action-dim", type=int, required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument(
        "--preserve-source-storage",
        action="store_true",
        help="Preserve every mapped tensor's source dtype; --dtype only initializes unused tensors",
    )
    parser.add_argument(
        "--weight-load-semantics",
        choices=WEIGHT_LOAD_SEMANTICS,
        default="source",
        help="Source values (default), or explicit RLinf selective-BF16 post-load rounding; "
        "not a repair to source training weights. Source-storage preservation requires matching dtypes.",
    )
    parser.add_argument(
        "--config-source",
        type=Path,
        help="Checkpoint-local ActionFlow config directory; retain its explicit arithmetic and RLT structure",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=4,
        help="Denoising steps saved in both model config and portable runtime metadata",
    )
    parser.add_argument(
        "--normalization-arithmetic",
        choices=NORMALIZATION_ARITHMETICS,
        help="Explicit state/action normalization arithmetic saved with the source statistics",
    )
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--skip-save", action="store_true")
    print(json.dumps(convert_rlt_checkpoint(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
