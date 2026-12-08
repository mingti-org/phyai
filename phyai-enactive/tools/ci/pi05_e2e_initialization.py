"""Construct a complete random policy from architecture and input sidecars only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any


def build_random_model(payload: dict[str, Any], *, processor_path: Path, seed: int) -> Any:
    """Use each component's own initializer, including norm scales and zero gates.

    No checkpoint tensor is loaded. This is the full vision/language/action
    model, not a pretrained VLM with a newly initialized action head.
    """
    import torch
    from transformers import set_seed

    from enactive.modeling.models.common.registry import build_enactive_model
    from enactive.modeling.models.layerwise.config import LayerwiseConfig

    config_data = deepcopy(payload)
    if (config_data.get("model_type"), config_data.get("generator_core"),
            config_data.get("understander_backend")) != ("layerwise", "action_flow", "paligemma"):
        raise ValueError("The random pi05 canary requires layerwise/action_flow with PaliGemma")
    if (config_data.get("visual_memory", {}).get("type") != "native"
            or config_data.get("geometry_memory", {}).get("enabled", False)
            or config_data.get("cognitive_map", {}).get("enabled", False)
            or config_data.get("generator_memory", {}).get("type", "none") != "none"
            or any(config_data.get(name) for name in ("peft_config", "rlt", "rlt_actor"))):
        raise ValueError("The random pi05 canary requires the native vision/action architecture without extensions")
    config_data.update(has_understander_weights=False, dtype="float32", _name_or_path="")
    vlm = config_data["vlm_config"]
    vlm.pop("model_path", None)
    vlm.pop("device_map", None)
    vlm.update(processor_path=str(processor_path), dtype="float32", trust_remote_code=False)
    config = LayerwiseConfig.from_dict(config_data)
    set_seed(seed)
    with torch.device("cpu"):
        model = build_enactive_model(config)
    if model.understander_processor is None:
        raise ValueError("Random initialization requires the reference checkpoint's local processor")
    return model


def parameter_identity(model: Any) -> dict[str, Any]:
    """Hash every initialized parameter without materializing another model copy."""
    import torch

    digest = hashlib.sha256()
    count = tensors = 0
    components: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
            raise AssertionError(f"Random initializer must construct FP32 CPU parameters: {name}")
        tensor = parameter.detach().contiguous()
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode() + b"\0")
        flat = tensor.reshape(-1)
        for chunk in flat.split(1024 * 1024):
            if not torch.isfinite(chunk).all():
                raise AssertionError(f"Random initialization produced nonfinite parameters: {name}")
            digest.update(memoryview(chunk.view(torch.uint8).numpy()))
        count += tensor.numel()
        tensors += 1
        component = name.split(".", 1)[0]
        components[component] = components.get(component, 0) + tensor.numel()
    return {"sha256": digest.hexdigest(), "parameters": count, "tensors": tensors,
            "dtype": "float32", "components": components}


def export_random_initializer(reference: Path, output: Path, *, seed: int) -> dict[str, Any]:
    """Export through the shared checkpoint owner; reference weights are unused."""
    from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
    from enactive.core.checkpoint.policy_normalization import (
        load_policy_normalization_stats, resolve_policy_normalization_path,
    )
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint, load_checkpoint_manifest

    output.mkdir(parents=True, exist_ok=False)
    config_bytes = (reference / "config.json").read_bytes()
    manifest = load_checkpoint_manifest(reference / "checkpoint_manifest.json",
                                        config_path=reference / "config.json", require_sidecars=True)
    model = build_random_model(json.loads(config_bytes), processor_path=reference, seed=seed)
    stats = load_policy_normalization_stats(resolve_policy_normalization_path(reference, manifest))
    normalization = {"state": stats["state"], "action": stats["actions"]}
    # Match the shared training builder before the first update: normalization
    # bounds are persistent model state, even though they are not learned.
    model.set_action_normalization(normalization)
    provenance = {
        "schema": "enactive.random-initialization.v1", "seed": seed,
        "method": "config_construction_with_component_native_initializers",
        "pretrained_parameters_loaded": 0,
        "reference_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "parameters": parameter_identity(model),
    }
    runtime = deepcopy(manifest["runtime"])
    runtime.pop("artifact_stage", None)
    tokenizer_name = runtime.pop("policy_tokenizer_file", None)
    begin_policy_export(output)
    # Match FSDP's gathered export: retain every state key, including tied
    # embeddings, so the zero-LR gate can compare all tensors without exceptions.
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.save_pretrained(str(output), state_dict=state, safe_serialization=True, max_shard_size="5GB")
    (output / "initialization.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n")
    write_policy_export_contract(
        output, artifact_stage="initialization", action_horizon=int(model.config.action_horizon),
        runtime=runtime, metadata_payload=json.loads((reference / manifest["metadata_file"]).read_text()),
        normalization_payload=normalization,
        policy_tokenizer_path=reference / tokenizer_name if tokenizer_name else None,
    )
    finalize_policy_checkpoint(output, purpose="load")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Architecture, processor and normalization source; model tensors are never loaded")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    export_random_initializer(args.reference.expanduser().absolute(), args.output.expanduser().absolute(), seed=args.seed)


if __name__ == "__main__":
    main()
