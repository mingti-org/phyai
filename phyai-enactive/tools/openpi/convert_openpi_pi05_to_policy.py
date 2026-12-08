#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
from pathlib import Path

import torch
from transformers import GemmaTokenizer, PaliGemmaProcessor, SiglipImageProcessor
from transformers.models.auto import CONFIG_MAPPING

from tools.openpi import pi05_mapper as mapper
from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload, finalize_policy_checkpoint
from enactive.modeling.models.common.flow_matching_state import FLOW_TRAINING_BUFFER_NAMES
from enactive.modeling.models.common.state_input import DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.runtime import OPENPI_MODEL_STATE_DIM
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
)


CONVERSION_REPORT_FILENAME = "conversion_report.json"
PALIGEMMA_IMAGE_SIZE = 224
PALIGEMMA_IMAGE_SEQ_LENGTH = 256


def _resolve_checkpoint_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_dir():
        for name in ("model.safetensors", "pytorch_model.bin"):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found under {path}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _paligemma_config_dict() -> dict:
    """Return the HF PaliGemma config used by OpenPI's pi0.5 PyTorch model."""

    cfg = CONFIG_MAPPING["paligemma"]()
    cfg._vocab_size = 257_152  # noqa: SLF001 - matches OpenPI gemma_pytorch.py
    cfg.image_token_index = 257_152

    text = cfg.text_config
    text.hidden_size = 2048
    text.intermediate_size = 16_384
    text.num_attention_heads = 8
    text.num_key_value_heads = 1
    text.head_dim = 256
    text.num_hidden_layers = 18
    text.hidden_activation = "gelu_pytorch_tanh"
    text.torch_dtype = "float32"
    text.vocab_size = 257_152
    text.use_adarms = False
    text.adarms_cond_dim = None

    vision = cfg.vision_config
    vision.intermediate_size = 4304
    vision.projection_dim = 2048
    vision.projector_hidden_act = "gelu_fast"
    vision.torch_dtype = "float32"
    return cfg.to_dict()


def build_policy_pi05_config(
    *,
    dtype: str = "float32",
    action_horizon: int = 50,
    discrete_state_input: bool = True,
    normalization_payload: dict | None = None,
) -> ActionFlowConfig:
    hidden_size = 2048
    generator_hidden = 1024
    state_prompt_width = DEFAULT_UNDERSTANDER_STATE_PROMPT_DIMS
    if discrete_state_input and normalization_payload is not None:
        state_prompt_width = PolicyNormalizer(normalization_payload).state_dim
        if state_prompt_width > OPENPI_MODEL_STATE_DIM:
            raise ValueError(f"OpenPI state has {state_prompt_width} dims; maximum is {OPENPI_MODEL_STATE_DIM}")
    return ActionFlowConfig(
        dtype=dtype,
        operators={
            "mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER,
            "vision_attention": VISION_ATTENTION_INPUT_DTYPE_EAGER,
            "gelu": GELU_FLAX_TANH_EAGER,
            "glu": GLU_PRODUCT_EAGER,
        },
        max_token_len=200,
        inject_rel_pose_generator=False,
        understander_state_prompt_dims=state_prompt_width,
        # The checkpoint records the exact prompt recipe instead of a second
        # input-mode field. A repository-relative path keeps it relocatable.
        prompt_path=(
            "scripts/configs/prompts/openpi_pi05_state_instruction.py"
            if discrete_state_input
            else "scripts/configs/prompts/openpi_pi05_instruction.py"
        ),
        # OpenPI loops over camera views, so batch-1 policy inference invokes
        # SigLIP once per image. Preserve that CUDA kernel/batching contract.
        visual_memory={"type": "native", "image_batch_size": 1},
        understander_backend="paligemma",
        has_understander_weights=True,
        vlm_config={
            "backend": "paligemma",
            "model_class": "PaliGemmaForConditionalGeneration",
            "vl_config": _paligemma_config_dict(),
            "processor_class": "AutoProcessor",
            "processor_path": ".",
            "dtype": dtype,
            "trust_remote_code": False,
            "attn_implementation": {"text_config": "eager"},
        },
        dit_config={
            "generator_cfg": {
                "action_dim": 32,
                "action_horizon": int(action_horizon),
                "add_pos_embed": False,
                "und_embedding_dim": hidden_size,
                "diffusion_model_cfg": {
                    "attention_head_dim": 256,
                    "cross_attention_dim": hidden_size,
                    "dropout": 0.0,
                    "final_dropout": False,
                    "interleave_self_attention": False,
                    "norm_type": "layer_norm",
                    "num_attention_heads": 8,
                    "num_key_value_heads": 1,
                    "num_layers": 18,
                    "output_dim": generator_hidden,
                    "positional_embeddings": None,
                },
                "hidden_size": generator_hidden,
                "input_embedding_dim": hidden_size,
                "max_action_dim": 32,
                "max_state_dim": 64,
                "model_dtype": dtype,
                "state_input_mode": "und",
                "generator_hidden_size": generator_hidden,
                "generator_intermediate_size": 4096,
                "noise_beta_alpha": 1.5,
                "noise_beta_beta": 1.0,
                "noise_s": 0.999,
                "num_inference_timesteps": 10,
                "num_timestep_buckets": 1000,
                "tune_diffusion_model": True,
                "tune_projector": True,
                "use_vlln": False,
                "pi0_use_cfg": False,
                "vl_self_attention_cfg": None,
            },
        },
    )


def _is_expected_missing_policy_key(key: str) -> bool:
    # Source weights do not contain Enactive's training-only normalization and
    # adaptive-loss state. Keep constructor defaults only at this import boundary.
    if key in {f"generator.flow_model.{name}" for name in FLOW_TRAINING_BUFFER_NAMES}:
        return True
    # OpenPI pi0.5 replaces these RMSNorm scale parameters with adaRMS dense
    # projections. Enactive keeps the HF module attributes for construction, but
    # the openpi action path bypasses these weights.
    if re.fullmatch(
        r"generator\.flow_model\.generator_model\.layers\.\d+\."
        r"(input_layernorm|post_attention_layernorm)\.weight",
        key,
    ):
        return True
    if key == "generator.flow_model.generator_model.norm.weight":
        return True
    # und-state pi0.5 carries state in language tokens, so the gen
    # state projection is present in Enactive for mode switching but unused here.
    if key in {
        "generator.flow_model.state_proj.weight",
        "generator.flow_model.state_proj.bias",
    }:
        return True
    return False


def _is_expected_unmapped_openpi_key(key: str) -> bool:
    # The action generator has no token embedding input and Enactive never calls its
    # lm_head; OpenPI's PyTorch wrapper leaves this tied/output head in state.
    return key == "paligemma_with_expert.gemma_expert.lm_head.weight"


def _copy_sidecars(source: Path, output: Path) -> list[str]:
    copied: list[str] = []
    if not source.is_dir():
        source = source.parent
    for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        src = source / name
        if src.exists():
            dst = output / f"openpi_{name}"
            shutil.copy2(src, dst)
            copied.append(dst.name)
    return copied


def _first_existing_file(candidates: list[Path]) -> Path | None:
    return next((path for path in candidates if path.is_file()), None)


def _resolve_policy_sidecars(
    *,
    source_dir: Path,
    normalization_json: str | None,
    policy_tokenizer: str | None,
    discrete_state_input: bool,
) -> tuple[Path | None, Path | None]:
    normalization_path = (
        Path(normalization_json).expanduser().resolve()
        if normalization_json
        else _first_existing_file(
            [
                source_dir / "physical-intelligence" / "libero" / "norm_stats.json",
                source_dir / "norm_stats.json",
            ]
        )
    )
    tokenizer_path = (
        Path(policy_tokenizer).expanduser().resolve()
        if policy_tokenizer
        else _first_existing_file(
            [
                source_dir / "paligemma_tokenizer.model",
            ]
        )
    )
    for name, path in (("normalization JSON", normalization_path), ("policy tokenizer", tokenizer_path)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"{name} not found: {path}")
    if not discrete_state_input:
        missing = []
        if normalization_path is None:
            missing.append("--normalization-json")
        if tokenizer_path is None:
            missing.append("--policy-tokenizer")
        if missing:
            raise FileNotFoundError(
                "Continuous-state OpenPI conversion requires checkpoint-local sidecars or explicit "
                + " and ".join(missing)
                + "; repository-global LIBERO assets are never selected implicitly"
            )
    return normalization_path, tokenizer_path


def _write_paligemma_processor_assets(output_dir: Path, policy_tokenizer_path: Path | None) -> list[str]:
    if policy_tokenizer_path is None:
        raise FileNotFoundError(
            "OpenPI pi0.5 conversion requires paligemma_tokenizer.model or --policy-tokenizer "
            "so the self-contained Enactive checkpoint can load a PaliGemma processor."
        )
    tokenizer = GemmaTokenizer(str(policy_tokenizer_path), add_bos_token=False, add_eos_token=False)
    image_processor = SiglipImageProcessor(
        size={"height": PALIGEMMA_IMAGE_SIZE, "width": PALIGEMMA_IMAGE_SIZE},
    )
    image_processor.image_seq_length = PALIGEMMA_IMAGE_SEQ_LENGTH
    PaliGemmaProcessor(image_processor=image_processor, tokenizer=tokenizer).save_pretrained(str(output_dir))
    return sorted(
        path.name
        for path in output_dir.iterdir()
        if path.name
        in {
            "added_tokens.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "tokenizer_config.json",
        }
    )


def _load_policy_normalization(path: Path | None) -> dict | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Policy normalization must contain an object: {path}")
    stats = payload.get("norm_stats", payload)
    if not isinstance(stats, dict):
        raise ValueError(f"Policy normalization norm_stats must contain an object: {path}")
    state = stats.get("state")
    actions = stats.get("actions", stats.get("action"))
    for name, item in (("state", state), ("actions", actions)):
        if not isinstance(item, dict) or item.get("q01") is None or item.get("q99") is None:
            raise ValueError(f"Policy normalization is missing {name}.q01/q99: {path}")
        if len(item["q01"]) != len(item["q99"]):
            raise ValueError(f"Policy normalization has mismatched {name} quantiles: {path}")
    return {"state": state, "actions": actions}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an OpenPI pi0.5 PyTorch checkpoint into a portable policy checkpoint."
    )
    parser.add_argument("--openpi-checkpoint", required=True, help="OpenPI PyTorch checkpoint file/dir.")
    parser.add_argument("--output-dir", required=True, help="Output policy checkpoint directory.")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"), help="Saved policy model dtype.")
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=None,
        help="Runtime action horizon. Defaults to the source config.json value, then 50.",
    )
    parser.add_argument(
        "--discrete-state-input",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Whether the selected OpenPI prompt recipe places normalized state in the language prefix. "
            "Defaults to the source config value, then true. pi05_libero requires "
            "--no-discrete-state-input."
        ),
    )
    parser.add_argument("--max-shard-size", default="5GB", help="save_pretrained shard size.")
    parser.add_argument(
        "--normalization-json",
        help=(
            "OpenPI norm_stats.json. Auto-detects only checkpoint-local sidecars; "
            "continuous-state conversion otherwise requires this option."
        ),
    )
    parser.add_argument(
        "--policy-tokenizer",
        help=(
            "PaliGemma tokenizer.model. Auto-detects only a checkpoint-local sidecar; "
            "continuous-state conversion otherwise requires this option."
        ),
    )
    parser.add_argument("--skip-save", action="store_true", help="Only run mapping/load checks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = _resolve_checkpoint_file(args.openpi_checkpoint)
    output_dir = Path(args.output_dir).expanduser().resolve()
    assert_brand_neutral_checkpoint_payload(
        output_dir.name,
        artifact_name="checkpoint directory name",
    )
    source_config_path = checkpoint.parent / "config.json"
    source_config = json.loads(source_config_path.read_text(encoding="utf-8")) if source_config_path.is_file() else {}
    action_horizon = int(args.action_horizon or source_config.get("action_horizon") or 50)
    source_discrete_state_input = source_config.get("discrete_state_input")
    discrete_state_input = (
        bool(args.discrete_state_input)
        if args.discrete_state_input is not None
        else bool(source_discrete_state_input)
        if source_discrete_state_input is not None
        else True
    )
    normalization_path, policy_tokenizer_path = _resolve_policy_sidecars(
        source_dir=checkpoint.parent,
        normalization_json=args.normalization_json,
        policy_tokenizer=args.policy_tokenizer,
        discrete_state_input=discrete_state_input,
    )
    normalization_payload = _load_policy_normalization(normalization_path)
    config = build_policy_pi05_config(
        dtype=args.dtype,
        action_horizon=action_horizon,
        discrete_state_input=discrete_state_input,
        normalization_payload=normalization_payload,
    )

    print(f"openpi_checkpoint={checkpoint}")
    openpi_state = mapper.load_openpi_pi05_generator_state_dict(checkpoint)
    mapped, report = mapper.map_openpi_pi05_full_state_dict(
        openpi_state,
        generator_prefix="generator.flow_model",
        understander_key_base="understander",
    )

    unexpected_unmapped = [key for key in report.unmapped if not _is_expected_unmapped_openpi_key(key)]
    if unexpected_unmapped:
        raise RuntimeError(f"Unexpected unmapped OpenPI keys: {unexpected_unmapped[:20]}")

    model = LayerwiseModel(config)
    if args.dtype == "bfloat16":
        model = model.to(dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    unexpected_missing = [key for key in missing if not _is_expected_missing_policy_key(key)]
    if unexpected:
        raise RuntimeError(f"Unexpected Enactive load keys: {unexpected[:20]}")
    if unexpected_missing:
        raise RuntimeError(f"Unexpected Enactive missing keys: {unexpected_missing[:20]}")

    report_data = {
        "source_format": "openpi_pi05",
        "policy_recipe": "pi05_base" if discrete_state_input else "pi05_libero",
        "dtype": args.dtype,
        "action_horizon": action_horizon,
        "prompt_recipe": Path(config.prompt_path).name,
        "openpi_keys": len(openpi_state),
        "mapped_keys": len(mapped),
        "unmapped_openpi_keys": list(report.unmapped),
        "load_missing_keys": list(missing),
        "load_unexpected_keys": list(unexpected),
        "expected_unmapped_openpi_keys": [key for key in report.unmapped if _is_expected_unmapped_openpi_key(key)],
        "expected_missing_policy_keys": [key for key in missing if _is_expected_missing_policy_key(key)],
        "policy_runtime_sidecars": {
            "normalization": normalization_path.name if normalization_path else None,
            "tokenizer": policy_tokenizer_path.name if policy_tokenizer_path else None,
        },
        "notes": [
            "input_layernorm.dense/post_attention_layernorm.dense/norm.dense are mapped to split adaRMS projections.",
            "The source generator lm_head and policy prompt-mode state_proj / unused HF RMSNorm weights are not on the pi0.5 forward path.",
        ],
    }
    assert_brand_neutral_checkpoint_payload(
        report_data,
        artifact_name=CONVERSION_REPORT_FILENAME,
    )

    if args.skip_save:
        print(json.dumps(report_data, indent=2, ensure_ascii=False))
        return

    begin_policy_export(output_dir)
    model.save_pretrained(str(output_dir), safe_serialization=True, max_shard_size=args.max_shard_size)
    processor_assets = _write_paligemma_processor_assets(output_dir, policy_tokenizer_path)
    copied = _copy_sidecars(checkpoint.parent, output_dir)
    report_data["copied_sidecars"] = copied
    report_data["processor_assets"] = processor_assets
    assert_brand_neutral_checkpoint_payload(
        report_data,
        artifact_name=CONVERSION_REPORT_FILENAME,
    )
    (output_dir / CONVERSION_REPORT_FILENAME).write_text(
        json.dumps(report_data, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    write_policy_export_contract(
        output_dir,
        artifact_stage="converted_policy",
        action_horizon=action_horizon,
        runtime={
            "num_inference_steps": 10,
            "online_policy_contract": "manipulation",
        },
        normalization_payload=normalization_payload,
        policy_tokenizer_path=policy_tokenizer_path,
    )
    finalize_policy_checkpoint(output_dir, purpose="load")
    print(json.dumps(report_data, indent=2, ensure_ascii=False))
    print(f"saved_policy_checkpoint={output_dir}")

    del model, openpi_state, mapped
    gc.collect()


if __name__ == "__main__":
    main()
