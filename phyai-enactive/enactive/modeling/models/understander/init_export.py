"""Export a self-contained autoregressive VLM policy through the shared lifecycle."""

from __future__ import annotations

from pathlib import Path

import torch

from enactive.core.common.dtype import coerce_torch_dtype
from enactive.core.config.precision import normalize_parameter_precision_overrides
from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.components.fast_tokenizer import create_action_tokenizer
from enactive.modeling.components.vlm import build_understander_backend, infer_understander_backend_name_from_path
from enactive.core.config.visual_memory import visual_memory_config_from_model
from enactive.modeling.models.understander.config import UnderstanderConfig
from enactive.modeling.models.understander.model import UnderstanderModel


def prepare_init_export_contract(
    model_args, data_args, *, action_dim, action_horizon, torch_dtype, runtime_args=None,
):
    vlm_path = getattr(model_args, "vlm_path", None)
    if not vlm_path:
        raise ValueError("vlm_path is required to export an understander init checkpoint")
    if model_args.state_input_mode != "und":
        raise ValueError("understander requires state_input_mode='und'")
    max_tokens = getattr(model_args, "action_token_max_length", None)
    if max_tokens is None:
        max_tokens = UnderstanderConfig().action_token_max_length
    values = {
        "action_dim": int(action_dim), "action_horizon": int(action_horizon),
        "action_token_max_length": int(max_tokens), "state_input_mode": "und",
        "visual_memory": visual_memory_config_from_model(vars(model_args)),
    }
    overrides = normalize_parameter_precision_overrides(
        getattr(runtime_args, "parameter_precision_overrides", None)
    )
    if "understander" in overrides:
        torch_dtype = coerce_torch_dtype(overrides["understander"], default=torch_dtype)
    return {
        **values,
        "vlm_path": vlm_path,
        "understander_backend": model_args.understander_backend or "auto",
        "prompt_path": data_args.prompt_path,
        "fast_tokenizer_type": getattr(runtime_args, "fast_tokenizer_type", 'nvidia'),
        "fast_num_bins": getattr(runtime_args, "fast_num_bins", 1000),
        "fast_bpe_dir": getattr(runtime_args, "fast_bpe_dir", None) or None,
        "torch_dtype": torch_dtype,
    }, {"expected_config_values": values}


def export_understander_init(
    *, vlm_path: str, output_dir: str, prompt_path: str,
    understander_backend: str = "auto", action_dim: int = 32,
    action_horizon: int = 16, state_input_mode: str = "und",
    action_token_max_length: int = 256,
    fast_tokenizer_type: str = "pi_fast", fast_num_bins: int = 1000,
    fast_bpe_dir: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
    visual_memory: dict | None = None,
    online_policy_contract: str = "manipulation", device: str = "cpu", verify: bool = False,
):
    backend_name = understander_backend
    if backend_name == "auto":
        backend_name = infer_understander_backend_name_from_path(vlm_path)
    backend = build_understander_backend(backend_name)
    vlm_config = backend.build_vlm_config_dict(
        vlm_config=backend.load_config(vlm_path), vlm_path=vlm_path,
        torch_dtype=torch_dtype, device=device,
    )
    vlm_config["model_path"] = vlm_path
    config = UnderstanderConfig(
        vlm_config=vlm_config, understander_backend=backend.name,
        dtype=torch_dtype, action_dim=action_dim, action_horizon=action_horizon,
        prompt_path=prompt_path, state_input_mode=state_input_mode,
        action_token_max_length=action_token_max_length, visual_memory=visual_memory,
    )
    model = UnderstanderModel(config).to(device=device, dtype=torch_dtype)
    processor = model.understander_processor
    if processor is None:
        raise ValueError("VLM initialization requires an available processor")
    tokenizer = create_action_tokenizer(
        fast_tokenizer_type, num_bins=fast_num_bins, action_dim=action_dim,
        K_hist=action_horizon, H_fut=action_horizon, bpe_dir=fast_bpe_dir,
    )
    added = tokenizer.add_tokens_to_tokenizer(processor.tokenizer)
    if added:
        model.understander.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    model.set_action_tokenizer(tokenizer)
    output = Path(output_dir).expanduser()
    begin_policy_export(output)
    model.save_pretrained(output)
    write_policy_export_contract(
        output, artifact_stage="initialization", action_horizon=action_horizon,
        runtime={"online_policy_contract": online_policy_contract},
    )
    finalize_policy_checkpoint(output, purpose="load")
    if verify:
        from enactive.modeling.models.common.registry import load_enactive_model

        load_enactive_model(str(output), torch_dtype=torch_dtype)
    return str(output)
