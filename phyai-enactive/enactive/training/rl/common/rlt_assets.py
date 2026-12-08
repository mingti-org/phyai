"""Content identity of the frozen feature policy used by an RLT session."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.prompt.resources import prompt_source_digest, read_prompt_sources
from enactive.modeling.models.common.rlt_actor import RLTActor


FEATURE_IDENTITY_VERSION = 5


def feature_identity(root, *, compute_precision, parameter_precision):
    root = Path(root)
    manifest = validate_loadable_policy_checkpoint(root)
    files = {"config.json", "checkpoint_manifest.json", manifest["metadata_file"]}
    if manifest.get("normalization_file"):
        files.add(manifest["normalization_file"])
    tokenizer = manifest["runtime"].get("policy_tokenizer_file")
    if tokenizer:
        files.add(tokenizer)
    for name in (
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "action_tokenizer_config.json",
    ):
        if (root / name).is_file():
            files.add(name)
    weights = sorted(root.glob("*.safetensors"))
    files.update(path.name for path in weights)
    hashes = {}
    for name in sorted(files):
        digest = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    identity = {"version": FEATURE_IDENTITY_VERSION, "files": hashes, "compute_precision": compute_precision,
                "parameter_precision": parameter_precision}
    resolved, _ = resolve_prompt_path(
        root,
        env_var="ENACTIVE_SIM_PROMPT_PATH",
        repo_root=Path(__file__).resolve().parents[4],
        require_checkpoint=False,
    )
    entry = Path(resolved).resolve()
    sources = read_prompt_sources(entry)
    identity["prompt_recipe_sha256"] = hashlib.sha256(sources[entry.stem]).hexdigest()
    identity["prompt_resource_sha256"] = prompt_source_digest(sources)
    return identity


def feature_execution_identity(root: str | Path, settings: Mapping) -> dict:
    identity = feature_identity(
        root, compute_precision=settings["compute_precision"], parameter_precision=settings["parameter_precision"],
    )
    return {**identity, "num_inference_steps": settings["num_inference_steps"]}


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite actor tensor: {name}')
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def actor_sync_report(config: dict, state: dict[str, torch.Tensor], version: int) -> dict:
    # Identical CPU probes avoid backend rounding differences and preserve RNG.
    with torch.random.fork_rng(devices=[]):
        actor = RLTActor(**config).cpu().eval()
    actor.load_state_dict({k: v.detach().cpu() for k, v in state.items()}, strict=True)
    generator = torch.Generator().manual_seed(5613)
    proprio = torch.randn(3, actor.proprio_dim, generator=generator) * .1
    normalized = torch.randn(3, actor.chunk_size, actor.action_dim, generator=generator) * .1
    obs = {'proprio': proprio, 'z_rl': torch.randn(3, actor.z_dim, generator=generator),
           'ref_chunk': actor.encoding.decode(normalized, proprio)}
    with torch.no_grad():
        actions = actor.physical_actions(obs, deterministic=True)
    return {'version': int(version), 'state_sha256': tensor_digest(state),
            'probe_sha256': tensor_digest({'actions': actions})}


def verify_actor_sync(expected: dict, received: dict) -> None:
    if expected != received:
        raise RuntimeError('Accepted actor / rollout synchronization verification failed')
