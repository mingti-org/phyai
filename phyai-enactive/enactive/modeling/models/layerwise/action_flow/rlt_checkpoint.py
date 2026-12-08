"""Publish an attached actor through the shared portable policy contract."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import chain
import json
from pathlib import Path

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.core.prompt.resources import prompt_source_digest, read_bundled_prompt_sources


def export_rlt_policy(model, *, output_dir, actor_config, actor_state, feature_checkpoint, num_inference_steps,
                      expected_prompt_sha256=None):
    from enactive.modeling.models.common.rlt_actor import RLTActor

    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError("RLT policy export requires a positive integer num_inference_steps from rollout")
    source, output = Path(feature_checkpoint), Path(output_dir)
    manifest = validate_loadable_policy_checkpoint(source)
    if output.exists():
        raise FileExistsError(output)
    if model.rlt_module is None or model.rlt_actor is not None:
        raise ValueError("Actor export requires a feature policy with representation tokens and no actor")
    actor = RLTActor(**actor_config)
    # This temporary export module has no optimizer. Preserve the supplied
    # tensor storage, including precision-sensitive actor statistics.
    actor.load_state_dict(
        {name: value.detach() for name, value in actor_state.items()},
        strict=True,
        assign=True,
    )
    if actor.z_dim != model.rlt_module.z_dim:
        raise ValueError("Actor z_dim differs from the frozen representation width")
    if actor.chunk_size > model.config.action_horizon:
        raise ValueError("Actor horizon exceeds the reference-policy horizon")
    weights = dict(model.state_dict())
    weights.update({f"rlt_actor.{key}": value for key, value in actor.state_dict().items()})
    runtime = dict(manifest["runtime"])
    runtime.pop("artifact_stage", None)
    runtime["num_inference_steps"] = num_inference_steps
    runtime.update(
        build_parameter_storage_metadata(
            chain(
                model.named_parameters(),
                ((f"rlt_actor.{name}", value) for name, value in actor.named_parameters()),
            ),
            named_buffers=(
                (name, weights[name])
                for name, _ in chain(
                    model.named_buffers(remove_duplicate=False),
                    ((f"rlt_actor.{name}", value) for name, value in actor.named_buffers(remove_duplicate=False)),
                )
                if name in weights
            ),
        )
    )
    original_config = model.config
    generator = model.generator
    flow = generator.flow_model
    original_generator_configs = generator.config, flow.config
    config = deepcopy(original_config)
    config.set_rlt_head(None)
    config.rlt_actor = dict(actor_config)
    if expected_prompt_sha256 is not None:
        prompt, _ = resolve_prompt_path(source, repo_root=Path(__file__).resolve().parents[5], require_checkpoint=False)
        config.prompt_path = str(Path(prompt).resolve())
    output.mkdir(parents=True)
    begin_policy_export(output)
    try:
        model.config = config
        generator.config, flow.config = deepcopy(original_generator_configs)
        model._update_generator_config({"num_inference_timesteps": num_inference_steps})
        model.save_pretrained(output, state_dict=weights, safe_serialization=True, max_shard_size="5GB")
    finally:
        model.config = original_config
        generator.config, flow.config = original_generator_configs
    if expected_prompt_sha256 is not None:
        entry = output / Path(config.prompt_path).name
        if prompt_source_digest(read_bundled_prompt_sources(entry, required=True)) != expected_prompt_sha256:
            raise ValueError("Exported prompt bundle differs from the frozen Stage1 identity")
    normalization_name = manifest.get("normalization_file")
    tokenizer_name = runtime.get("policy_tokenizer_file")
    processor = getattr(model, "understander_processor", None)
    if processor is None:
        processor_files = ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json")
        if any((source / name).is_file() for name in processor_files):
            from transformers import AutoProcessor

            AutoProcessor.from_pretrained(source, trust_remote_code=False, local_files_only=True).save_pretrained(
                output
            )
        elif tokenizer_name is None:
            raise ValueError("Feature checkpoint must declare its policy tokenizer or contain processor assets")
        # Native SentencePiece policies use the manifest-owned tokenizer copied
        # by write_policy_export_contract; they have no Hugging Face processor.
    (output / "rl_export.json").write_text(
        json.dumps(
            {
                "feature_config_sha256": hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
                "actor_chunk_size": actor.chunk_size,
                "actor_deterministic": True,
                "execution_mode": "actor_only",
                "action_encoding": actor_config["action_encoding"],
            },
            indent=2,
        )
        + "\n"
    )
    write_policy_export_contract(
        output,
        artifact_stage="converted_policy",
        action_horizon=int(model.config.action_horizon),
        runtime=runtime,
        metadata_payload=json.loads((source / manifest["metadata_file"]).read_text()),
        normalization_payload=(json.loads((source / normalization_name).read_text()) if normalization_name else None),
        policy_tokenizer_path=source / tokenizer_name if tokenizer_name else None,
    )
    finalize_policy_checkpoint(output, purpose="load")
    return str(output)
