from __future__ import annotations

import json
import os
import tempfile
from logging import Logger
from pathlib import PurePosixPath, PureWindowsPath

import torch
from transformers import TrainerCallback

from enactive.core.checkpoint.training_callbacks import should_write_checkpoint_artifacts

from enactive.core.checkpoint.action_tokenizer_assets import (
    bpe_asset_from_directory,
    validate_bpe_asset,
)
from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload


def _portable_prompt_recipe(prompt_path: str) -> str:
    value = str(prompt_path)
    return PureWindowsPath(value).name if "\\" in value else PurePosixPath(value).name


def _portable_sidecar_value(value):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            normalized_key = str(key).lower()
            if normalized_key.endswith("path") or normalized_key.endswith("_dir"):
                continue
            result[key] = _portable_sidecar_value(child)
        return result
    if isinstance(value, (list, tuple)):
        return [_portable_sidecar_value(child) for child in value]
    return value


def distributed_barrier_if_initialized() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def persist_action_tokenizer_config_once(
    action_tokenizer,
    output_dir: str,
    *,
    prompt_path: str,
    understander_memory_size: int,
    state_input_mode: str,
    visual_memory_type: str,
    geometry_memory: dict | None,
    is_main_process: bool,
) -> None:
    """Persist eval/runtime tokenizer metadata without multi-rank NFS races."""
    action_tokenizer_config_path = os.path.join(output_dir, "action_tokenizer_config.json")
    if is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
        try:
            action_tokenizer.save_config(tmp_path)
            with open(tmp_path, "r", encoding="utf-8") as f:
                action_tokenizer_config = json.load(f)
            tokenizer_type = str(action_tokenizer_config.get("type", "")).strip().lower()
            bpe_dir = action_tokenizer_config.pop("bpe_dir", None)
            bpe_asset = action_tokenizer_config.get("bpe_asset")
            if tokenizer_type == "pi_fast":
                if bpe_asset is None:
                    if bpe_dir is None:
                        raise ValueError("pi_fast tokenizer config requires bpe_asset or bpe_dir")
                    bpe_asset = bpe_asset_from_directory(bpe_dir)
                    action_tokenizer_config["bpe_asset"] = bpe_asset
                action_tokenizer_config["bpe_asset"] = validate_bpe_asset(str(bpe_asset))
            elif bpe_dir is not None or bpe_asset is not None:
                raise ValueError(f"BPE assets are only valid for pi_fast, got tokenizer type {tokenizer_type!r}")
            action_tokenizer_config.update(
                {
                    "prompt_recipe": _portable_prompt_recipe(prompt_path),
                    "understander_memory_size": int(understander_memory_size),
                    "state_input_mode": state_input_mode,
                    "visual_memory_type": visual_memory_type,
                    "geometry_memory": _portable_sidecar_value(geometry_memory or {"enabled": False, "type": "none"}),
                }
            )
            assert_brand_neutral_checkpoint_payload(
                action_tokenizer_config,
                artifact_name="action_tokenizer_config.json",
            )
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(action_tokenizer_config, f, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, action_tokenizer_config_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    if os.environ.get("ENACTIVE_SYNC_ACTION_TOKENIZER_CONFIG", "0").strip().lower() in ("1", "true", "yes", "on"):
        distributed_barrier_if_initialized()


class ActionTokenizerCheckpointCallback(TrainerCallback):
    """Write the training tokenizer contract into every periodic checkpoint."""

    def __init__(
        self,
        action_tokenizer,
        *,
        prompt_path: str,
        understander_memory_size: int,
        state_input_mode: str,
        visual_memory_type: str,
        geometry_memory: dict | None,
    ) -> None:
        self.action_tokenizer = action_tokenizer
        self.prompt_path = prompt_path
        self.understander_memory_size = int(understander_memory_size)
        self.state_input_mode = state_input_mode
        self.visual_memory_type = visual_memory_type
        self.geometry_memory = geometry_memory

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        persist_action_tokenizer_config_once(
            self.action_tokenizer,
            checkpoint_dir,
            prompt_path=self.prompt_path,
            understander_memory_size=self.understander_memory_size,
            state_input_mode=self.state_input_mode,
            visual_memory_type=self.visual_memory_type,
            geometry_memory=self.geometry_memory,
            is_main_process=should_write_checkpoint_artifacts(args, state),
        )
        return control


def resize_understander_token_embeddings(understander, new_size: int) -> None:
    if hasattr(understander, "resize_token_embeddings"):
        try:
            understander.resize_token_embeddings(new_size, mean_resizing=False)
        except TypeError:
            understander.resize_token_embeddings(new_size)
        return
    embed = getattr(understander, "embed_tokens", None)
    lm_head = getattr(understander, "lm_head", None)
    if embed is None or int(getattr(embed, "num_embeddings", 0)) >= int(new_size):
        return
    old_embed = embed
    old_size, dim = old_embed.weight.shape
    new_embed = torch.nn.Embedding(new_size, dim, device=old_embed.weight.device, dtype=old_embed.weight.dtype)
    new_embed.weight.data[:old_size].copy_(old_embed.weight.data)
    new_embed.weight.data[old_size:].normal_(mean=0.0, std=float(old_embed.weight.data.std().item()))
    understander.embed_tokens = new_embed
    if lm_head is not None and getattr(lm_head, "out_features", old_size) == old_size:
        new_lm = torch.nn.Linear(
            lm_head.in_features,
            new_size,
            bias=lm_head.bias is not None,
            device=lm_head.weight.device,
            dtype=lm_head.weight.dtype,
        )
        new_lm.weight.data[:old_size].copy_(lm_head.weight.data)
        new_lm.weight.data[old_size:].normal_(mean=0.0, std=float(lm_head.weight.data.std().item()))
        if lm_head.bias is not None:
            new_lm.bias.data[:old_size].copy_(lm_head.bias.data)
            new_lm.bias.data[old_size:].zero_()
        understander.lm_head = new_lm
    cfg = getattr(understander, "config", None)
    if cfg is not None:
        setattr(cfg, "vocab_size", int(new_size))


def create_and_attach_action_tokenizer(
    *,
    model,
    processor,
    runtime_args,
    action_dim: int,
    action_horizon: int,
    logger: Logger,
    is_main_process: bool,
    log_label: str,
):
    from enactive.modeling.components.fast_tokenizer import create_action_tokenizer

    if processor is None or not hasattr(processor, "tokenizer"):
        raise ValueError(
            f"{log_label} action tokenizer requires a processor with a tokenizer; "
            "AutoProcessor could not load the checkpoint and model.understander_processor is unavailable."
        )
    get_existing_tokenizer = getattr(model, "get_action_tokenizer", None)
    existing_tokenizer = get_existing_tokenizer() if callable(get_existing_tokenizer) else None
    action_tokenizer = create_action_tokenizer(
        runtime_args.fast_tokenizer_type,
        num_bins=runtime_args.fast_num_bins,
        action_dim=int(action_dim),
        bpe_dir=runtime_args.fast_bpe_dir or None,
        K_hist=int(action_horizon),
        H_fut=int(action_horizon),
        with_summary=bool(runtime_args.enable_summary),
        clip_input=getattr(existing_tokenizer, "clip_input", True),
    )
    tokenizer = processor.tokenizer
    prepare_vocabulary = getattr(model, "prepare_action_tokenizer_vocabulary", None)
    num_added = (
        prepare_vocabulary(action_tokenizer, tokenizer)
        if callable(prepare_vocabulary)
        else action_tokenizer.add_tokens_to_tokenizer(tokenizer)
    )
    if num_added > 0 and hasattr(model, "understander"):
        resize_understander_token_embeddings(model.understander, len(tokenizer))
        if is_main_process:
            summary_note = " (+summary)" if bool(runtime_args.enable_summary) else ""
            logger.info(
                "✓ %s: added %d action/context tokens (%s)%s, vocab → %d",
                log_label,
                num_added,
                runtime_args.fast_tokenizer_type,
                summary_note,
                len(tokenizer),
            )
    if getattr(model, "understander_processor", None) is not None:
        model.understander_processor.tokenizer = tokenizer
    if hasattr(model, "set_action_tokenizer"):
        model.set_action_tokenizer(action_tokenizer)
    return action_tokenizer


def wire_action_tokenizer_for_common_collator(
    model,
    processor,
    collator,
    model_args,
    runtime_args,
    *,
    model_type: str,
    is_main_process: bool,
    logger: Logger,
    output_dir: str | None = None,
    prompt_path: str | None = None,
    understander_memory_size: int = 0,
    visual_memory_type: str = "native",
    geometry_memory: dict | None = None,
):
    if processor is None or not hasattr(processor, "tokenizer"):
        return None
    action_horizon = getattr(getattr(model, "config", None), "action_horizon", None)
    if action_horizon is None:
        raise ValueError(
            f"{type(model).__name__} checkpoint config does not record action_horizon; "
            "training tokenizers only consume the validated checkpoint Horizon"
        )
    action_horizon = int(action_horizon)
    if action_horizon <= 0:
        raise ValueError(f"{type(model).__name__} checkpoint action_horizon must be positive, got {action_horizon}")
    action_tokenizer = create_and_attach_action_tokenizer(
        model=model,
        processor=processor,
        runtime_args=runtime_args,
        action_dim=int(model_args.action_dim),
        action_horizon=action_horizon,
        logger=logger,
        is_main_process=is_main_process,
        log_label=model_type,
    )
    collator.set_action_tokenizer(action_tokenizer)
    if output_dir is not None and prompt_path is not None:
        persist_action_tokenizer_config_once(
            action_tokenizer,
            output_dir,
            prompt_path=prompt_path,
            understander_memory_size=int(understander_memory_size),
            state_input_mode=str(getattr(model_args, "state_input_mode", "gen")),
            visual_memory_type=visual_memory_type,
            geometry_memory=geometry_memory,
            is_main_process=is_main_process,
        )
    return action_tokenizer
