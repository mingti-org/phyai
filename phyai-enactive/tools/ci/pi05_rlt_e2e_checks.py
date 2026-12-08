"""Verify native RLT updates, simulator receipts, and exact three-worker resume."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch


def _shared_tensor_names(state: dict, serialized: set[str], missing: set[str]) -> dict[str, str]:
    """Resolve only actual whole-tensor storage ties, never equal-looking weights."""

    def identity(tensor):
        return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype

    stored = {identity(state[name]): name for name in sorted(serialized) if name in state and state[name].numel()}
    aliases = {
        name: stored[identity(state[name])]
        for name in missing
        if name in state and state[name].numel() and identity(state[name]) in stored
    }
    if aliases.keys() != missing:
        raise AssertionError(
            f"Frozen feature tensor keys missing without a storage tie: {sorted(missing - aliases.keys())}"
        )
    return aliases


def verify_frozen_features(
    source: Path,
    exported: Path,
    *,
    prefix: str = "",
    added_component: str = "rlt_actor",
    allow_dtype_cast: bool = True,
) -> dict:
    """Require original tensors, normalization and local prompt to survive each export."""
    from contextlib import ExitStack
    from safetensors import safe_open
    from enactive.core.checkpoint.loading import resolve_prompt_path

    if added_component not in {"rlt_actor", "rlt_module"}:
        raise ValueError("The added component must be rlt_actor or rlt_module")

    def archives(root: Path, stack: ExitStack) -> dict:
        result = {}
        for path in sorted(root.glob("model*.safetensors")):
            archive = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for name in archive.keys():
                if name in result:
                    raise AssertionError(f"Duplicate portable weight: {name}")
                result[name] = archive
        return result

    with ExitStack() as stack:
        old, new = archives(source, stack), archives(exported, stack)
        names = {name for name in old if name.startswith(prefix)}
        extras = {name for name in new if name.startswith(prefix)} - names
        missing = names - new.keys()
        if (
            not names
            or any(not name.startswith(f"{added_component}.") for name in extras)
            or missing
            and not (exported / "config.json").is_file()
        ):
            raise AssertionError(
                f"Frozen feature tensor keys changed: missing={sorted(names - new.keys())}, extra={sorted(extras)}"
            )
        aliases = {}
        if missing:
            from enactive.modeling.models.common.registry import infer_model_type_from_path, resolve_enactive_model_class

            # Portable HF serialization removes tied heads. Let the ordinary
            # checkpoint loader establish their storage identity and compare
            # their source values against the actual serialized shared tensor.
            cls = resolve_enactive_model_class(infer_model_type_from_path(str(exported)))
            loaded = cls.from_pretrained(str(exported), torch_dtype="auto", low_cpu_mem_usage=True)
            aliases = _shared_tensor_names(loaded.state_dict(), set(new), missing)
            del loaded
        parameters = 0
        dtypes = set()
        for name in sorted(names):
            key = aliases.get(name, name)
            expected, actual = old[name].get_tensor(name), new[key].get_tensor(key)
            if allow_dtype_cast and expected.is_floating_point() and actual.is_floating_point():
                expected = expected.to(actual.dtype)
            _equal(expected, actual, f"frozen_feature/{name}")
            parameters += actual.numel()
            dtypes.add(str(actual.dtype))
        for name in extras:
            value = new[name].get_tensor(name)
            _equal(value, value, f"added_component/{name}")
    _equal(_json(source / "normalization.json"), _json(exported / "normalization.json"), "frozen_normalization")
    prompts = []
    for checkpoint in (source, exported):
        path = Path(resolve_prompt_path(checkpoint, env_var=None, require_checkpoint=False)[0]).resolve()
        if not path.is_relative_to(checkpoint.resolve()):
            raise AssertionError("Frozen feature prompt must be checkpoint-local; external fallback is not portable")
        content = path.read_bytes()
        if not content.strip():
            raise AssertionError("Frozen feature checkpoint prompt must not be empty")
        prompts.append(content)
    _equal(*prompts, "frozen_prompt")
    return {
        "passed": True,
        "tensors": len(names),
        "parameters": parameters,
        "prefix": prefix,
        "export_dtypes": sorted(dtypes),
        "shared_tensors": aliases,
        "added_tensors": sorted(extras),
        "normalization_unchanged": True,
        "prompt_unchanged": True,
        "comparison": "bitwise after explicit export dtype cast" if allow_dtype_cast else "exact dtype and values",
    }


def verify_representation_updates(root: Path, source: Path, *, steps: int = 2) -> dict:
    """Prove only the new representation learns while the complete SFT core stays exact."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("Representation steps must be a positive integer")
    changed = set()
    for rank in range(2):
        start = _json(root / f"training-start-rank{rank}.json")
        end = _json(root / f"training-end-rank{rank}.json")
        trace = _json(root / f"training-trace-rank{rank}.json")
        if (
            start["global_step"] != 0
            or start["max_steps"] != steps
            or start["world_size"] != 2
            or end["global_step"] != steps
            or end["zero_learning_rate_control"]
        ):
            raise AssertionError("Representation training did not execute the declared two-rank update budget")
        if [row["step"] for row in trace] != list(range(1, steps + 1)):
            raise AssertionError("Representation trace omits or duplicates an update")
        if any(
            not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm"]) or row["grad_norm"] <= 0
            for row in trace
        ):
            raise AssertionError("Representation updates require finite losses and positive finite gradients")
        before, after = start["witnesses"], end["witnesses"]
        if before.keys() != after.keys():
            raise AssertionError("Representation trainable parameter keys changed")
        # An FSDP rank may own no trainable slice. Check ownership across both
        # ranks and compare every original serialized tensor below; witnesses
        # sample trainable values only and cannot establish backbone freezing.
        for name, witness in after.items():
            canonical = name.replace("_fsdp_wrapped_module.", "")
            if not canonical.startswith("rlt_module."):
                raise AssertionError(f"Original SFT parameter remains trainable: {name}")
            for field in ("shape", "dtype"):
                _equal(before[name][field], witness[field], f"representation_witness/{name}/{field}")
            if before[name]["sha256"] != witness["sha256"]:
                changed.add(canonical)
    for component in ("encoder", "decoder"):
        if not any(name.startswith(f"rlt_module.{component}.") for name in changed):
            raise AssertionError(f"Representation {component} has no observed parameter update")
    frozen = verify_frozen_features(source, root, added_component="rlt_module", allow_dtype_cast=False)
    for component in ("encoder", "decoder"):
        if not any(name.startswith(f"rlt_module.{component}.") for name in frozen["added_tensors"]):
            raise AssertionError(f"Representation checkpoint omits the new {component}")
    return {
        "passed": True,
        "steps": steps,
        "changed_parameter_witnesses": sorted(changed),
        "encoder_and_decoder_updated": True,
        "frozen_sft_core": frozen,
        "normalization_unchanged": True,
        "prompt_unchanged": True,
    }


def verify_exported_actor(exported: Path, snapshot: Path) -> dict:
    """Require the portable actor to preserve every final native learner tensor."""
    from safetensors import safe_open

    native = _load(snapshot / "actor/model_state_dict/full_weights.pt")
    expected = {name.removeprefix("actor."): tensor for name, tensor in native.items() if name.startswith("actor.")}
    actual = {}
    for path in sorted(exported.glob("model*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as archive:
            for name in archive.keys():
                if name.startswith("rlt_actor."):
                    key = name.removeprefix("rlt_actor.")
                    if key in actual:
                        raise AssertionError(f"Duplicate exported actor tensor: {name}")
                    actual[key] = archive.get_tensor(name)
    if not expected:
        raise AssertionError("Final native checkpoint has no trained actor tensors")
    _equal(expected, actual, "exported_actor")
    return {
        "passed": True,
        "tensors": len(expected),
        "parameters": sum(tensor.numel() for tensor in expected.values()),
        "comparison": "exact keys, dtype and values from the final native actor",
    }


def export_initial_actor(feature: Path, trained: Path, snapshot: Path, output: Path) -> dict:
    """Attach an exact saved actor snapshot through the ordinary policy exporter."""
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION, feature_identity
    from enactive.training.rl.common.rlt_journal import contract_digest

    actor_config = _json(trained / "config.json")["rlt_actor"]
    runner = _load(snapshot / "runner.pt")
    contract = runner["contract_payload"]
    _equal(contract["actor"], actor_config, "export_reference_actor_config")
    if (snapshot / "complete").read_text().strip() != "three-worker-rlt-v2":
        raise AssertionError("Actor export requires a complete native snapshot")
    _equal(runner["contract"], contract_digest(contract), "export_snapshot_contract")
    recorded = dict(contract["feature"])
    if recorded.get("version") != FEATURE_IDENTITY_VERSION:
        raise ValueError("Actor export requires a snapshot with the complete frozen Stage1 prompt identity")
    steps = recorded.pop("num_inference_steps", None)
    if type(steps) is not int or steps < 1:
        raise ValueError("Actor export requires the snapshot's positive integer num_inference_steps")
    identity = feature_identity(feature, compute_precision=recorded["compute_precision"],
                                parameter_precision=recorded["parameter_precision"])
    _equal(recorded, identity, "export_frozen_feature_identity")
    weights = _load(snapshot / "actor/model_state_dict/full_weights.pt")
    actor_state = {name.removeprefix("actor."): value for name, value in weights.items() if name.startswith("actor.")}
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[recorded["parameter_precision"]]
    model = load_enactive_model(str(feature), torch_dtype=dtype).eval()
    model.export_rl_policy(
        output_dir=output, actor_config=actor_config, actor_state=actor_state, feature_checkpoint=feature,
        num_inference_steps=steps, expected_prompt_sha256=recorded["prompt_resource_sha256"],
    )
    return verify_exported_actor(output, snapshot)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _load(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=False)


def _equal(left: Any, right: Any, path: str) -> None:
    """Compare every numeric state value; never use tolerance for recovery."""
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or not torch.equal(left, right):
            raise AssertionError(f"Exact RLT state differs: {path}")
        if left.is_floating_point() and not torch.isfinite(left).all():
            raise AssertionError(f"Nonfinite RLT state: {path}")
    elif isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.dtype != right.dtype or not np.array_equal(left, right):
            raise AssertionError(f"Exact RLT state differs: {path}")
    elif isinstance(left, Mapping):
        if not isinstance(right, Mapping) or left.keys() != right.keys():
            raise AssertionError(f"RLT state keys differ: {path}")
        for key in left:
            _equal(left[key], right[key], f"{path}/{key}")
    elif isinstance(left, (tuple, list)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError(f"RLT state sequence differs: {path}")
        for index, (old, new) in enumerate(zip(left, right, strict=True)):
            _equal(old, new, f"{path}/{index}")
    elif left != right or isinstance(left, float) and not math.isfinite(left):
        raise AssertionError(f"Exact RLT state differs: {path}: {left!r} != {right!r}")


def _native_learner(actor: Path) -> dict:
    """Decode upstream DCP or its explicit one-rank local-shard checkpoint."""
    dcp, local = actor / "dcp_checkpoint", actor / "local_shard_checkpoint"
    if dcp.is_dir() == local.is_dir():
        raise AssertionError("Require exactly one native RLinf learner checkpoint format")
    if dcp.is_dir():
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        with tempfile.TemporaryDirectory(prefix="enactive-rlt-state-") as directory:
            path = Path(directory) / "state.pt"
            dcp_to_torch_save(dcp, path)
            state = _load(path)["fsdp_checkpoint"]
    else:
        paths = sorted(local.glob("checkpoint_rank_*.pt"))
        if len(paths) != 1 or paths[0].name != "checkpoint_rank_0.pt":
            raise AssertionError("The RLT canary requires one native learner rank")
        state = _load(paths[0])
    if not {"model", "optimizers", "lr_schedulers", "fsdp_version", "rng"} <= state.keys():
        raise AssertionError("Native checkpoint omits model, optimizer, scheduler or RNG state")
    if not state["optimizers"] or len(state["lr_schedulers"]) != 2 or not state["rng"]:
        raise AssertionError("Native actor/critic optimization and RNG state must be populated")
    _equal(state, state, "native_learner")
    return state


def _snapshot(path: Path) -> dict:
    if (path / "complete").read_text().strip() != "three-worker-rlt-v2":
        raise AssertionError("RLT snapshot is not a complete three-worker checkpoint")
    actor = path / "actor"
    learner = _native_learner(actor)
    weights = _load(actor / "model_state_dict/full_weights.pt")
    _equal(learner["model"], weights, "native/portable_learner_weights")
    replay = actor / "sac_components/replay_buffer/rank_0"
    index = _json(replay / "trajectory_index.json")
    trajectories = []
    for identity in index["trajectory_id_list"]:
        entry = index["trajectory_index"][str(identity)]
        trajectories.append(_load(replay / f"trajectory_{identity}_{entry['model_weights_id']}.pt"))
    return {
        "runner": _load(path / "runner.pt"),
        "env": _load(path / "env.pt"),
        "rollout": _load(path / "rollout.pt"),
        "native": _load(actor / "native_state.pt"),
        "learner": learner,
        "target": _load(actor / "sac_components/target_model/checkpoint_rank_0.pt"),
        "replay_metadata": _json(replay / "metadata.json"),
        "replay_index": index,
        "trajectories": trajectories,
    }


def _read_journals(root: Path, identities) -> list[dict]:
    episodes = []
    for identity in identities:
        path = root / identity
        episodes.append(
            {
                "identity": identity,
                "metadata": _load(path / "metadata.pt"),
                "outcome": _load(path / "outcome.pt"),
                "chunks": [_load(item) for item in sorted(path.glob("chunk-*.pt"))],
                "intents": [_load(item) for item in sorted(path.glob("intent-*.pt"))],
            }
        )
        if list(path.glob("cancelled-*.pt")):
            raise AssertionError("Native canary must not contain cancelled or uncertain commands")
    return episodes


def _journals(state: dict) -> list[dict]:
    episodes = _read_journals(Path(state["runner"]["journal_dir"]), state["native"]["ingested"])
    return sorted(
        episodes,
        key=lambda episode: (episode["metadata"]["policy_version"], episode["metadata"]["environment_episode_id"]),
    )


def _replay_episodes(state: dict, replay_import: dict | None = None) -> list[dict]:
    """Bind every retained trajectory to its original confirmed native journal."""
    contract = state["runner"]["contract_payload"]
    episodes = []
    if contract.get("replay_import_digest") != (replay_import["digest"] if replay_import else None):
        raise AssertionError("Native replay import differs from the accepted warmup manifest")
    if replay_import:
        from enactive.training.rl.common.rlt_import import imported_episodes, source_identity

        source_identity(replay_import["snapshot"], contract)
        # The production importer checks the manifest and every journal file hash.
        list(imported_episodes(replay_import))
        episodes = _read_journals(
            Path(replay_import["journal_dir"]), [item["id"] for item in replay_import["episodes"]]
        )
    online = _journals(state)
    if len(online) != state["runner"]["rounds"]:
        raise AssertionError("Native episode journal lost an online episode")
    episodes.extend(online)
    if len(episodes) != len(state["trajectories"]):
        raise AssertionError("Native replay lost an imported or online episode")
    return episodes


def _verify_trajectory(
    episode: dict, trajectory: dict, ordinal: int, *, updates_per_episode: int = 4, source: str = "actor"
) -> int:
    if source not in {"actor", "vla"}:
        raise ValueError("Native canary requires an explicit actor or VLA source")
    chunks, intents = episode["chunks"], episode["intents"]
    label = episode["outcome"]
    if label["reliable"] is not True or label["outcome"] not in {"success", "failure"}:
        raise AssertionError("RLT must train only reliably finalized native episodes")
    if not chunks or len(chunks) != len(intents):
        raise AssertionError("Every native action intent needs a nonempty execution receipt")
    if episode["metadata"]["policy_version"] != ordinal * updates_per_episode or trajectory["model_weights_id"] != str(
        ordinal * updates_per_episode
    ):
        raise AssertionError("Replay episode uses the wrong actor policy version")
    valid = trajectory["forward_inputs"]["valid_mask"]
    if valid.ndim != 3 or valid.shape[:2] != (len(chunks), 1):
        raise AssertionError("Native replay must preserve one complete episode and every chunk")
    horizon = valid.shape[-1]
    step = 0
    for index, (row, intent) in enumerate(zip(chunks, intents, strict=True)):
        count = row["valid_count"]
        if (
            type(count) is not int
            or not 0 < count <= horizon
            or row["source"] != source
            or row.get("q_eligible") is not True
        ):
            raise AssertionError("Replay contains unconfirmed actions or the wrong policy source")
        if intent["policy_version"] != ordinal * updates_per_episode:
            raise AssertionError("Action intent uses the wrong actor policy version")
        _equal(intent["obs"], row["obs"], "journal/intent_observation")
        for short, complete in (
            ("requested_normalized", "requested_chunk_normalized"),
            ("requested_physical", "requested_chunk_physical"),
        ):
            _equal(intent[short], row[complete], f"journal/{short}")
            _equal(torch.as_tensor(row[short]), torch.as_tensor(row[complete])[:count], f"journal/{short}_prefix")
        evidence = row.get("forward_evidence")
        if not isinstance(evidence, list) or len(evidence) != 1:
            raise AssertionError("Native execution receipt is missing simulator evidence")
        native = evidence[0]
        if (
            native["kind"] != "native_action_input_v1"
            or native["action_semantics"] != "native_action_input"
            or native["episode_id"] != episode["metadata"]["environment_episode_id"]
            or native["action_steps_before"] != step
            or native["action_steps_after"] != step + count
        ):
            raise AssertionError("Native receipt changed episode, action meaning or confirmed step count")
        for key in ("executed_physical", "robot_targets"):
            _equal(torch.as_tensor(row[key]), torch.as_tensor(row["requested_physical"]), f"receipt/{key}")
        _equal(torch.as_tensor(native["actions"]), torch.as_tensor(row["executed_physical"]), "receipt/native_actions")
        final = index == len(chunks) - 1
        if not final and (native["done"] or native["success"] or row["truncated"]):
            raise AssertionError("A native episode continued after simulator termination")
        if final and (
            native["done"] is not True
            or bool(native["success"]) != (label["outcome"] == "success")
            or bool(row["truncated"]) != (label["outcome"] == "failure")
        ):
            raise AssertionError("Native termination and finalized reward label disagree")
        mask = torch.arange(horizon) < count
        _equal(valid[index, 0], mask, "replay/valid_mask")
        rewards = torch.zeros(horizon)
        if final and label["outcome"] == "success":
            rewards[count - 1] = 1
        _equal(trajectory["rewards"][index, 0], rewards, "replay/rewards")
        for key in ("terminations", "dones"):
            _equal(trajectory[key][index, 0], torch.tensor([final]), f"replay/{key}")
        _equal(trajectory["truncations"][index, 0], torch.tensor([bool(row["truncated"])]), "replay/truncations")
        extras = trajectory["forward_inputs"]
        _equal(extras["bootstrap"][index, 0], torch.tensor([not final]), "replay/bootstrap")
        _equal(extras["source_actor"][index, 0], torch.tensor([source == "actor"]), "replay/source_actor")
        for side, name in (("curr_obs", "obs"), ("next_obs", "next_obs")):
            for key, value in trajectory[side].items():
                _equal(value[index], row[name][key], f"replay/{side}/{key}")
        action = torch.as_tensor(row["requested_chunk_normalized"])
        _equal(trajectory["actions"][index, 0], action, "replay/actions")
        for key in ("requested_physical", "executed_physical", "robot_targets"):
            padded = torch.zeros_like(extras[key][index, 0])
            padded[:count] = torch.as_tensor(row[key])
            _equal(extras[key][index, 0], padded, f"replay/{key}")
        for key in ("requested_chunk_normalized", "requested_chunk_physical", "feedback_after"):
            _equal(extras[key][index, 0], torch.as_tensor(row[key]), f"replay/{key}")
        step += count
    return step


def _updates(root: Path) -> list[dict]:
    return [row for row in _rows(root / "training_updates.jsonl") if "sac/critic_loss" in row]


def verify_vla_warmup(root: Path, expected_episodes: int) -> tuple[dict, dict]:
    """Verify collection without optimization and bind its import to exact bytes."""
    from enactive.training.rl.common.rlt_import import prepare_replay_import

    result, workers = _json(root / "result.json"), _json(root / "workers.json")
    if result.get("fixture") is not False or result["episodes"] != expected_episodes:
        raise AssertionError("VLA warmup requires the fixed real native episode budget")
    if any(
        result[key]
        for key in ("critic_updates", "actor_updates", "policy_version", "candidate_pending", "training_paused")
    ):
        raise AssertionError("VLA collection must not optimize or change the actor")
    if result["replay_episodes"] != expected_episodes:
        raise AssertionError("VLA transitions did not enter native replay")
    pids = [workers[name]["pid"] for name in ("env", "rollout", "actor")]
    if len(set(pids)) != 3 or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise AssertionError("VLA warmup requires three distinct native workers")
    snapshot = root / "checkpoints" / f"round-{expected_episodes:06d}"
    state = _snapshot(snapshot)
    if state["runner"]["rounds"] != expected_episodes:
        raise AssertionError("VLA collection checkpoint differs from its reported episode budget")
    if state["native"]["update_step"] or state["native"]["pending_updates"] or state["rollout"]["version"]:
        raise AssertionError("VLA warmup checkpoint contains pending or completed updates")
    sync = _rows(root / "actor_sync.jsonl")
    if len(sync) != expected_episodes + 1 or any(
        row.get("verified") is not True or row["version"] != 0 for row in sync
    ):
        raise AssertionError("VLA collection lost its initial or per-episode actor synchronization")
    if any(
        (row["state_sha256"], row["probe_sha256"]) != (sync[0]["state_sha256"], sync[0]["probe_sha256"]) for row in sync
    ):
        raise AssertionError("VLA collection changed the actor weights or outputs")
    from enactive.training.rl.common.rlt_assets import tensor_digest

    actor = {
        name.removeprefix("actor."): tensor
        for name, tensor in state["learner"]["model"].items()
        if name.startswith("actor.")
    }
    if tensor_digest(actor) != sync[0]["state_sha256"]:
        raise AssertionError("VLA collection checkpoint differs from its initial actor")
    episodes = _replay_episodes(state)
    # Collection order, including equal policy versions, must match replay order.
    steps = [
        _verify_trajectory(episode, trajectory, 0, source="vla")
        for episode, trajectory in zip(episodes, state["trajectories"], strict=True)
    ]
    spec = {"snapshot": str(snapshot), "episode_ids": [episode["identity"] for episode in episodes]}
    manifest = prepare_replay_import(spec, state["runner"]["contract_payload"])
    return {
        "passed": True,
        "episodes": expected_episodes,
        "worker_pids": pids,
        "confirmed_native_steps": steps,
        "import": manifest,
        "successes": sum(episode["outcome"]["outcome"] == "success" for episode in episodes),
    }, spec


def _validate_stationary_actor_contract(contract: dict, expected_q_weight: float, start: int) -> None:
    """Admit only the fresh, exact-anchor, deterministic imitation control."""
    algorithm = contract["algorithm"]
    anchor = contract.get("bc_target", {})
    if (
        start != 0
        or expected_q_weight != 0
        or algorithm.get("q_weight") != 0
        or algorithm.get("bc_prediction_source") != "mean"
        or algorithm.get("bc_target_source") != "initial_actor"
        or algorithm.get("reference_dropout_prob") != 0
        or not isinstance(algorithm.get("bc_weight"), (int, float))
        or not math.isfinite(algorithm["bc_weight"])
        or algorithm["bc_weight"] <= 0
        or anchor.get("source") != "initial_actor"
        or not anchor.get("initialization")
        or anchor["initialization"] != contract.get("initialization")
    ):
        raise AssertionError(
            "Stationary control requires fresh mean BC, original anchor, positive BC and zero Q/dropout"
        )


def _verify_actor_step(row: dict, expect_stationary_actor: bool) -> None:
    if expect_stationary_actor:
        if (
            row.get("actor/bc_prediction_mean") != 1
            or row.get("actor/bc_target_initial_actor") != 1
            or any(
                row.get(key) != 0
                for key in (
                    "sac/actor_loss",
                    "actor/grad_norm",
                    "actor/weighted_bc",
                    "actor/bc_loss",
                    "actor/weighted_q",
                )
            )
        ):
            raise AssertionError("Stationary actor control needs exact zero loss, gradient and Q contribution")
    elif row["sac/actor_loss"] == 0 or row["actor/grad_norm"] <= 0:
        raise AssertionError("Actor update needs a nonzero loss and gradient")


def _verify_actor_sync(old: dict, new: dict, expect_stationary_actor: bool) -> None:
    if expect_stationary_actor:
        if any(not old.get(key) or old[key] != new.get(key) for key in ("state_sha256", "probe_sha256")):
            raise AssertionError("Stationary actor weights and synchronized outputs must remain exact")
    elif old["state_sha256"] == new["state_sha256"] or old["probe_sha256"] == new["probe_sha256"]:
        raise AssertionError("Actor weights and synchronized action outputs must change")


def _verify_stationary_actor_checkpoints(root: Path, episodes: int, initial_actor: dict, expected_anchor: dict) -> None:
    """Check every actual learner snapshot, including buffers, against its original anchor."""
    from enactive.training.rl.common.rlt_assets import tensor_digest

    if (
        not initial_actor
        or expected_anchor.get("source") != "initial_actor"
        or expected_anchor.get("frozen") is not True
        or tensor_digest(initial_actor) != expected_anchor.get("tensor_digest")
    ):
        raise AssertionError("Stationary learner must start exactly at the original frozen anchor")
    paths = sorted((root / "checkpoints").glob("round-*"))
    if [p.name for p in paths] != [f"round-{i:06d}" for i in range(episodes + 1)]:
        raise AssertionError("Stationary control requires every native checkpoint")
    for path in paths:
        if (path / "complete").read_text().strip() != "three-worker-rlt-v2":
            raise AssertionError("Incomplete stationary native checkpoint")
        weights = _load(path / "actor/model_state_dict/full_weights.pt")
        actor = {key.removeprefix("actor."): value for key, value in weights.items() if key.startswith("actor.")}
        _equal(initial_actor, actor, "stationary_actor/" + path.name)
        _equal(expected_anchor, _load(path / "actor/native_state.pt").get("bc_target"), "stationary_anchor")


def _validate_actor_weight_schedule(schedule: dict) -> None:
    """Admit an explicit monotone Q delay, with constant positive imitation weight."""
    keys = {
        "enable",
        "warmup_updates",
        "ramp_updates",
        "warmup_bc_weight",
        "online_bc_weight",
        "warmup_q_weight",
        "online_q_weight",
    }
    if not isinstance(schedule, dict) or schedule.keys() != keys or schedule["enable"] is not True:
        raise ValueError("Expected actor weight schedule must declare every supported key and enable=True")
    for key in ("warmup_updates", "ramp_updates"):
        if type(schedule[key]) is not int or schedule[key] < 0:
            raise ValueError("Actor weight schedule durations must be nonnegative integers")
    for key in keys - {"enable", "warmup_updates", "ramp_updates"}:
        if type(schedule[key]) not in (int, float) or not math.isfinite(schedule[key]):
            raise ValueError("Actor weight schedule weights must be finite numbers")
    if (
        schedule["warmup_q_weight"] != 0
        or schedule["online_q_weight"] <= 0
        or schedule["warmup_bc_weight"] <= 0
        or schedule["warmup_bc_weight"] != schedule["online_bc_weight"]
    ):
        raise ValueError("Expected schedule requires zero warmup Q, positive online Q and constant positive BC")


def _validate_scheduled_actor_contract(contract: dict, schedule: dict, expected_q_weight: float) -> None:
    _validate_actor_weight_schedule(schedule)
    algorithm, anchor = contract["algorithm"], contract.get("bc_target", {})
    actual = algorithm.get("actor_weight_schedule")
    _validate_actor_weight_schedule(actual)
    _equal(actual, schedule, "expected_actor_weight_schedule")
    if (
        "online_schedule" in contract
        or algorithm.get("q_weight") != expected_q_weight
        or expected_q_weight != schedule["online_q_weight"]
        or algorithm.get("bc_weight") != schedule["online_bc_weight"]
        or algorithm.get("bc_prediction_source") != "mean"
        or algorithm.get("bc_target_source") != "initial_actor"
        or algorithm.get("reference_dropout_prob") != 0
        or anchor.get("source") != "initial_actor"
        or not anchor.get("initialization")
        or anchor["initialization"] != contract.get("initialization")
    ):
        raise AssertionError("Scheduled acceptance requires original-anchor mean BC and only Q coefficient timing")


def _actor_schedule_metrics(schedule: dict, step: int) -> dict:
    """Independent acceptance formula; step is the absolute zero-based critic step."""
    if type(step) is not int or step < 0:
        raise ValueError("Actor schedule requires a nonnegative absolute critic step")
    warmup = step < schedule["warmup_updates"]
    ramp = schedule["ramp_updates"]
    if warmup:
        progress = 0.0
    elif ramp:
        progress = min(1.0, (step - schedule["warmup_updates"] + 1) / ramp)
    else:
        progress = 1.0
    return {
        "bc_weight": float(schedule["online_bc_weight"]),
        "q_weight": progress * float(schedule["online_q_weight"]),
        "actor_weight_schedule_enabled": 1.0,
        "actor_weight_in_warmup": float(warmup),
        "actor_weight_ramp_progress": progress,
    }


def _first_active_actor_step(schedule: dict) -> int:
    return 4 * ((schedule["warmup_updates"] + 3) // 4)


def _scheduled_critic_count(row: dict) -> int:
    """RLinf emits metric counts as floats; accept only finite exact positive integers."""
    count = row.get("train/critic_updates")
    if (
        type(count) not in (int, float)
        or (type(count) is float and not math.isfinite(count))
        or count <= 0
        or count != int(count)
    ):
        raise AssertionError("Scheduled critic update count must be a finite positive integer value")
    return int(count)


def _verify_scheduled_actor_step(row: dict, schedule: dict) -> None:
    count = _scheduled_critic_count(row)
    if (count - 1) % 4:
        raise AssertionError("Scheduled actor receipt needs an absolute critic count at an actor slot")
    step = count - 1
    expected = _actor_schedule_metrics(schedule, step)
    for key, value in expected.items():
        if type(row.get("actor/" + key)) not in (int, float) or row["actor/" + key] != value:
            raise AssertionError("Actual absolute-step actor schedule differs: " + key)
    if row.get("actor/bc_prediction_mean") != 1 or row.get("actor/bc_target_initial_actor") != 1:
        raise AssertionError("Scheduled actor update lost mean prediction or original anchor")
    _verify_actor_step(row, step < _first_active_actor_step(schedule))
    for term, raw in (("bc", "bc_loss"), ("q", "q_pi")):
        if not math.isclose(
            row["actor/weighted_" + term], expected[term + "_weight"] * row["actor/" + raw], rel_tol=1e-6, abs_tol=1e-7
        ):
            raise AssertionError("Scheduled weighted actor contribution differs: " + term)


def _scheduled_checkpoint_history(root: Path, episodes: int) -> dict[int, Path]:
    """Follow real resume sources to round zero, retaining every consumed prefix snapshot."""
    visited = set()

    def visit(directory, end):
        directory = directory.resolve()
        if directory in visited:
            raise AssertionError("Cyclic scheduled resume provenance")
        visited.add(directory)
        start = _json(directory / "workers.json")["actor"]["episodes"]
        if type(start) is not int or not 0 <= start <= end:
            raise AssertionError("Invalid scheduled resume episode count")
        source = _json(directory / "tracking.json").get("resume_source")
        if source is not None:
            source = Path(source).resolve()
            if source.name != f"round-{start:06d}" or source.parent.name != "checkpoints":
                raise AssertionError("Scheduled resume path differs from its absolute starting round")
            paths = visit(source.parent.parent, start)
            first = start + 1
        else:
            if start != 0:
                raise AssertionError("Scheduled segment lost its original resume source")
            paths, first = {}, 0
        paths.update({i: directory / "checkpoints" / f"round-{i:06d}" for i in range(first, end + 1)})
        return paths

    paths = visit(Path(root), episodes)
    if list(paths) != list(range(episodes + 1)):
        raise AssertionError("Scheduled run lost a native prefix checkpoint")
    return paths


def _verify_scheduled_actor_checkpoints(
    root: Path, episodes: int, updates_per_episode: int, schedule: dict, contract: dict
) -> None:
    """Require every preactivation actor tensor/buffer, anchor and sync probe to remain exact."""
    from enactive.training.rl.common.rlt_assets import tensor_digest
    from enactive.training.rl.common.rlt_journal import contract_digest

    paths = _scheduled_checkpoint_history(root, episodes)
    initial = _load(paths[0] / "actor/model_state_dict/full_weights.pt")
    initial_actor = {k.removeprefix("actor."): v for k, v in initial.items() if k.startswith("actor.")}
    anchor = _load(paths[0] / "actor/native_state.pt").get("bc_target", {})
    if (
        not initial_actor
        or anchor.get("source") != "initial_actor"
        or anchor.get("frozen") is not True
        or anchor.get("initialization") != contract["bc_target"]["initialization"]
        or tensor_digest(initial_actor) != anchor.get("tensor_digest")
    ):
        raise AssertionError("Scheduled actor must start exactly at its original frozen anchor")
    first_active = _first_active_actor_step(schedule)
    owners = {path.parent.parent for path in paths.values()} | {Path(root).resolve()}
    sync = {owner: _rows(owner / "actor_sync.jsonl") for owner in owners}
    baseline = sync[paths[0].parent.parent][0]
    if (
        baseline.get("version") != 0
        or baseline.get("verified") is not True
        or baseline.get("state_sha256") != tensor_digest(initial_actor)
    ):
        raise AssertionError("Scheduled original actor synchronization differs from its native anchor")
    for number, path in paths.items():
        if (path / "complete").read_text().strip() != "three-worker-rlt-v2":
            raise AssertionError("Incomplete scheduled native checkpoint")
        runner, native = _load(path / "runner.pt"), _load(path / "actor/native_state.pt")
        _equal(runner["contract_payload"], contract, "scheduled_prefix_contract")
        digest = contract_digest(contract)
        if (
            runner["contract"] != digest
            or native["contract"] != digest
            or any(_load(path / name)["contract"] != digest for name in ("env.pt", "rollout.pt"))
        ):
            raise AssertionError("Scheduled prefix worker contract identity differs")
        if (
            runner["rounds"] != number
            or native["update_step"] != number * updates_per_episode
            or native["pending_updates"]
        ):
            raise AssertionError("Scheduled snapshot differs from its absolute critic budget")
        _equal(anchor, native.get("bc_target"), "scheduled_frozen_anchor")
        if number * updates_per_episode <= first_active:
            weights = _load(path / "actor/model_state_dict/full_weights.pt")
            learner = _native_learner(path / "actor")
            _equal(learner["model"], weights, "scheduled_native/published_learner_weights/" + path.name)
            actor = {k.removeprefix("actor."): v for k, v in weights.items() if k.startswith("actor.")}
            _equal(initial_actor, actor, "scheduled_stationary_actor/" + path.name)
    for owner in owners:
        end = max((n for n, path in paths.items() if path.parent.parent == owner), default=episodes)
        start = _json(owner / "workers.json")["actor"]["episodes"]
        receipts = [row for row in sync[owner] if row["version"] <= end * updates_per_episode]
        if [row["version"] for row in receipts] != list(
            range(start * updates_per_episode, end * updates_per_episode + 1, updates_per_episode)
        ):
            raise AssertionError("Scheduled prefix lost an actor synchronization receipt")
        for row in receipts:
            if row.get("verified") is not True:
                raise AssertionError("Scheduled prefix contains unverified synchronization")
            if row["version"] <= first_active:
                _verify_actor_sync(baseline, row, True)
        updates = [row for row in _updates(owner) if _scheduled_critic_count(row) <= end * updates_per_episode]
        counts = [_scheduled_critic_count(row) for row in updates]
        if counts != list(range(start * updates_per_episode + 1, end * updates_per_episode + 1)):
            raise AssertionError("Scheduled prefix lost an absolute critic update")
        for row, count in zip(updates, counts, strict=True):
            _equal(row, row, "scheduled_prefix_metrics")
            if row["sac/critic_loss"] <= 0 or row["critic/grad_norm"] <= 0:
                raise AssertionError("Scheduled prefix needs real ordered critic updates")
            actor_step = (count - 1) % 4 == 0
            if ("sac/actor_loss" in row) != actor_step:
                raise AssertionError("Scheduled prefix actor update ratio differs")
            if actor_step:
                _verify_scheduled_actor_step(row, schedule)


def verify_online_run(
    root: Path,
    expected_episodes: int,
    *,
    expected_q_weight: float = 0.1,
    updates_per_episode: int = 4,
    replay_import: dict | None = None,
    expect_stationary_actor: bool = False,
    expected_actor_weight_schedule: dict | None = None,
) -> dict:
    """Gate real online execution and native learner state for an explicit budget."""
    if type(updates_per_episode) is not int or updates_per_episode <= 0 or updates_per_episode % 4:
        raise ValueError("The RLT update budget must be a positive multiple of four")
    if type(expect_stationary_actor) is not bool:
        raise ValueError("expect_stationary_actor must be an explicit boolean")
    result = _json(root / "result.json")  # A checkpoint cannot replace the terminal run receipt.
    return _verify_online_evidence(
        root,
        expected_episodes,
        result=result,
        expected_q_weight=expected_q_weight,
        updates_per_episode=updates_per_episode,
        replay_import=replay_import,
        expect_stationary_actor=expect_stationary_actor,
        expected_actor_weight_schedule=expected_actor_weight_schedule,
    )


def _verify_online_evidence(
    root,
    expected_episodes,
    *,
    result,
    expected_q_weight,
    updates_per_episode,
    replay_import,
    expect_stationary_actor,
    expected_actor_weight_schedule=None,
):
    workers = _json(root / "workers.json")
    if result.get("fixture") is not False:
        raise AssertionError("Mock RLT runs cannot satisfy the native GPU canary")
    pids = [workers[name]["pid"] for name in ("env", "rollout", "actor")]
    if len(set(pids)) != 3 or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise AssertionError("RLT requires three distinct live worker processes")
    imported_count = len(replay_import["episodes"]) if replay_import else 0
    for key, target in {
        "episodes": expected_episodes,
        "critic_updates": expected_episodes * updates_per_episode,
        "actor_updates": expected_episodes * (updates_per_episode // 4),
        "policy_version": expected_episodes * updates_per_episode,
        "replay_episodes": expected_episodes + imported_count,
    }.items():
        if result[key] != target:
            raise AssertionError(f"Incorrect RLT update budget: {key}={result[key]}, expected {target}")
    if result["gpu_peak_allocated_bytes"] <= 0 or result["training_paused"] or result["candidate_pending"]:
        raise AssertionError("RLT did not finish active CUDA training")
    start = workers["actor"]["episodes"]
    schedule = expected_actor_weight_schedule
    if schedule is not None:
        if expect_stationary_actor:
            raise ValueError("Schedule acceptance and whole-run stationary control are distinct expectations")
        if type(start) is not int or not 0 <= start < expected_episodes:
            raise AssertionError("Scheduled segment requires actual absolute starting episodes")
        contract = _load(root / "checkpoints" / f"round-{expected_episodes:06d}" / "runner.pt")["contract_payload"]
        _validate_scheduled_actor_contract(contract, schedule, expected_q_weight)
        segment_active = expected_episodes * updates_per_episode > _first_active_actor_step(schedule)
    if expect_stationary_actor:
        contract = _load(root / "checkpoints" / f"round-{expected_episodes:06d}" / "runner.pt")["contract_payload"]
        _validate_stationary_actor_contract(contract, expected_q_weight, start)
    updates = _updates(root)
    counts = [_scheduled_critic_count(row) if schedule is not None else row["train/critic_updates"] for row in updates]
    if counts != list(range(start * updates_per_episode + 1, expected_episodes * updates_per_episode + 1)):
        raise AssertionError("Missing, duplicate or out-of-order native critic update")
    for row, count in zip(updates, counts, strict=True):
        _equal(row, row, "training_metrics")
        if row["sac/critic_loss"] <= 0 or row["critic/grad_norm"] <= 0:
            raise AssertionError("Critic update needs a nonzero loss and gradient")
        actor_step = (int(count) - 1) % 4 == 0
        if ("sac/actor_loss" in row) != actor_step:
            raise AssertionError("Actor updates do not follow the fixed four-to-one schedule")
        if actor_step:
            if schedule is not None:
                _verify_scheduled_actor_step(row, schedule)
                q_weight = _actor_schedule_metrics(schedule, count - 1)["q_weight"]
            else:
                _verify_actor_step(row, expect_stationary_actor)
                q_weight = expected_q_weight
            if row["actor/q_weight"] != q_weight:
                raise AssertionError("Actual actor Q weight differs from the requested control")
            if q_weight == 0 and row["actor/weighted_q"] != 0:
                raise AssertionError("BC-only control still contributes Q to its actor loss")
            if not math.isclose(
                row["sac/actor_loss"], row["actor/weighted_bc"] - row["actor/weighted_q"], rel_tol=1e-6, abs_tol=1e-7
            ):
                raise AssertionError("Actual actor loss differs from its weighted Q and BC contributions")
    sync = _rows(root / "actor_sync.jsonl")
    if [row["version"] for row in sync] != list(
        range(start * updates_per_episode, expected_episodes * updates_per_episode + 1, updates_per_episode)
    ):
        raise AssertionError("Actor synchronization skipped a version")
    if any(row.get("verified") is not True for row in sync):
        raise AssertionError("Actor/rollout synchronization was not verified")
    for old, new in zip(sync, sync[1:]):
        stationary_interval = (
            new["version"] <= _first_active_actor_step(schedule) if schedule is not None else expect_stationary_actor
        )
        _verify_actor_sync(old, new, stationary_interval)
    state = _snapshot(root / "checkpoints" / f"round-{expected_episodes:06d}")
    if state["runner"]["contract_payload"]["algorithm"]["update_epoch"] != updates_per_episode:
        raise AssertionError("Saved update schedule differs from the requested budget")
    if (
        state["runner"]["rounds"] != expected_episodes
        or state["native"]["update_step"] != expected_episodes * updates_per_episode
    ):
        raise AssertionError("Saved native state does not reach the requested round")
    if state["native"]["pending_updates"] or state["rollout"]["version"] != expected_episodes * updates_per_episode:
        raise AssertionError("Snapshot was saved before updates and rollout synchronization completed")
    beginning = Path(_json(root / "tracking.json")["resume_source"]) if start else root / "checkpoints/round-000000"
    if schedule is not None and _json(root / "tracking.json").get("resume_source") is not None:
        beginning = Path(_json(root / "tracking.json")["resume_source"])
    initial = _snapshot(beginning)
    if initial["runner"]["rounds"] != start or initial["native"]["update_step"] != start * updates_per_episode:
        raise AssertionError("Initial or resumed snapshot differs from the worker starting state")
    if schedule is not None:
        _verify_scheduled_actor_checkpoints(root, expected_episodes, updates_per_episode, schedule, contract)
    from enactive.training.rl.common.rlt_assets import tensor_digest

    for snapshot, published in ((initial, sync[0]), (state, sync[-1])):
        actor = {
            name.removeprefix("actor."): tensor
            for name, tensor in snapshot["learner"]["model"].items()
            if name.startswith("actor.")
        }
        if tensor_digest(actor) != published["state_sha256"]:
            raise AssertionError("Published actor hash does not match actual native checkpoint weights")
    for name, section, namespace in (
        ("actor", "learner", "actor."),
        ("critic", "learner", "q_head."),
        ("target critic", "target", "q_head."),
    ):
        old, new = initial[section], state[section]
        if section == "learner":
            old, new = old["model"], new["model"]
        if name == "actor" and schedule is not None and not segment_active:
            _equal(
                {k: v for k, v in old.items() if k.startswith("actor.")},
                {k: v for k, v in new.items() if k.startswith("actor.")},
                "scheduled_stationary_segment",
            )
        elif name == "actor" and expect_stationary_actor:
            initial_actor = {
                key.removeprefix("actor."): value for key, value in old.items() if key.startswith("actor.")
            }
            anchor = initial["native"].get("bc_target", {})
            if anchor.get("initialization") != contract["bc_target"]["initialization"]:
                raise AssertionError("Stationary native anchor differs from the admitted contract")
            _verify_stationary_actor_checkpoints(root, expected_episodes, initial_actor, anchor)
        else:
            _require_changed(old, new, namespace, name)
    episodes = _replay_episodes(state, replay_import)
    steps = [
        _verify_trajectory(
            episode,
            trajectory,
            max(0, ordinal - imported_count),
            updates_per_episode=updates_per_episode,
            source="vla" if ordinal < imported_count else "actor",
        )
        for ordinal, (episode, trajectory) in enumerate(zip(episodes, state["trajectories"], strict=True))
    ]
    return {
        "passed": True,
        "episodes": expected_episodes,
        "critic_updates": expected_episodes * updates_per_episode,
        **({"actor_update_expectation": "stationary_control"} if expect_stationary_actor else {}),
        **(
            {
                "actor_update_expectation": "scheduled_active" if segment_active else "scheduled_stationary_prefix",
                "expected_actor_weight_schedule": dict(schedule),
                "first_active_actor_step": _first_active_actor_step(schedule),
                "segment_critic_step_start": start * updates_per_episode,
                "segment_critic_step_end": expected_episodes * updates_per_episode,
                "active_q_actor_updates": sum(
                    row.get("actor/q_weight", 0) > 0 for row in updates if "sac/actor_loss" in row
                ),
                "zero_q_actor_updates": sum(
                    row.get("actor/q_weight") == 0 for row in updates if "sac/actor_loss" in row
                ),
                "changed_components": (["actor"] if segment_active else []) + ["critic", "target critic"],
            }
            if schedule is not None
            else {}
        ),
        "imported_episodes": imported_count,
        "actor_updates": expected_episodes * (updates_per_episode // 4),
        "worker_pids": pids,
        "confirmed_native_steps": steps,
        "actor_versions": [row["version"] for row in sync],
        "native_checkpoint": "complete",
        "actual_actor_q_weights": [row["actor/q_weight"] for row in updates if "sac/actor_loss" in row],
        "actual_actor_weighted_q": [row["actor/weighted_q"] for row in updates if "sac/actor_loss" in row],
    }


def _checkpoint_metrics(root: Path, expected_episodes: int, updates_per_episode: int, imported_count: int) -> dict:
    """Validate durable pre-export status; never write a synthetic result receipt."""
    workers, tracking = _json(root / "workers.json"), _json(root / "tracking.json")
    if workers["actor"]["episodes"] != 0 or tracking.get("resume_source") is not None:
        raise AssertionError("Checkpoint-only acceptance requires a fresh complete run")
    rows = _rows(root / "metrics.jsonl")
    if len(rows) != expected_episodes or not rows:
        raise AssertionError("Missing complete per-episode native metrics")
    ids = []
    for number, row in enumerate(rows, 1):
        checkpoint = root / "checkpoints" / f"round-{number:06d}"
        if Path(row["checkpoint"]).resolve() != checkpoint.resolve():
            raise AssertionError("Metrics checkpoint path differs")
        if (checkpoint / "complete").read_text().strip() != "three-worker-rlt-v2":
            raise AssertionError("Incomplete metrics checkpoint")
        for key, value in {
            "episodes": number,
            "critic_updates": number * updates_per_episode,
            "actor_updates": number * updates_per_episode // 4,
            "policy_version": number * updates_per_episode,
            "candidate_policy_version": number * updates_per_episode,
            "accepted_policy_version": number * updates_per_episode,
            "replay_episodes": number + imported_count,
        }.items():
            if type(row.get(key)) not in (int, float) or row[key] != value:
                raise AssertionError("Per-episode native status budget differs: " + key)
        if (
            row.get("pid") != workers["actor"]["pid"]
            or row.get("training_paused") is not False
            or row.get("candidate_pending") is not False
            or not isinstance(row.get("gpu_peak_allocated_bytes"), (int, float))
            or not math.isfinite(row["gpu_peak_allocated_bytes"])
            or row["gpu_peak_allocated_bytes"] <= 0
        ):
            raise AssertionError("Missing native CUDA worker status or active training")
        runner, native = _load(checkpoint / "runner.pt"), _load(checkpoint / "actor/native_state.pt")
        rollout = _load(checkpoint / "rollout.pt")
        environment_state = _load(checkpoint / "env.pt")
        from enactive.training.rl.common.rlt_journal import contract_digest

        if (
            contract_digest(runner["contract_payload"]) != runner["contract"]
            or environment_state["contract"] != runner["contract"]
            or workers["env"]["contract"] != runner["contract"]
            or workers["rollout"]["contract"] != runner["contract"]
        ):
            raise AssertionError("Native environment or source contract identity differs")
        if (
            runner["rounds"] != number
            or native["update_step"] != row["critic_updates"]
            or native["pending_updates"]
            or rollout["version"] != row["policy_version"]
        ):
            raise AssertionError("Metrics disagree with persisted native progress")
        if runner["contract"] != native["contract"] or runner["contract"] != rollout["contract"]:
            raise AssertionError("Native worker contract differs")
        environment = runner["contract_payload"]["environment"]
        if environment.get("env_profile") != "libero":
            raise AssertionError("Checkpoint recovery requires actual native LIBERO evidence")
        if row["rollout"].get("policy_version") != (number - 1) * updates_per_episode:
            raise AssertionError("Collection used an unexpected policy version")
        episode = row["episode"]
        if episode.get("reliable") is not True or episode.get("outcome") not in ("success", "failure"):
            raise AssertionError("Unconfirmed native episode")
        identity = episode["episode_id"]
        ids.append(identity)
        journal = Path(runner["journal_dir"]) / identity
        outcome = _load(journal / "outcome.pt")
        if outcome["outcome"] != episode["outcome"] or len(list(journal.glob("chunk-*.pt"))) != episode["chunks"]:
            raise AssertionError("Metrics disagree with confirmed journal")
        if set(native["ingested"]) != set(ids) or len(set(ids)) != number:
            raise AssertionError("Metrics duplicate or omit native ingestion")
    # _verify_online_evidence independently checks complete replay and every native receipt.
    return rows[-1]


def verify_online_checkpoint(
    root: Path,
    expected_episodes: int,
    *,
    expected_q_weight: float = 0.1,
    updates_per_episode: int = 4,
    replay_import: dict | None = None,
    expect_stationary_actor: bool = False,
    expected_actor_weight_schedule: dict | None = None,
) -> dict:
    """Verify completed native training before a failed export, not original run success."""
    if type(expected_episodes) is not int or expected_episodes <= 0:
        raise ValueError("Positive complete episode budget required")
    if type(updates_per_episode) is not int or updates_per_episode <= 0 or updates_per_episode % 4:
        raise ValueError("Positive four-to-one update budget required")
    if type(expect_stationary_actor) is not bool:
        raise ValueError("expect_stationary_actor must be an explicit boolean")
    root = Path(root)
    final = _checkpoint_metrics(
        root, expected_episodes, updates_per_episode, len(replay_import["episodes"]) if replay_import else 0
    )
    # Native receipts are validated below; this is an in-memory status adapter, not a run report.
    result = _verify_online_evidence(
        root,
        expected_episodes,
        result={**final, "fixture": False},
        expected_q_weight=expected_q_weight,
        updates_per_episode=updates_per_episode,
        replay_import=replay_import,
        expect_stationary_actor=expect_stationary_actor,
        expected_actor_weight_schedule=expected_actor_weight_schedule,
    )
    result.pop("passed")
    return {
        **result,
        "native_training_verified": True,
        "export_verified": False,
        "original_run_success_verified": False,
        "evidence": "durable per-episode status and complete native checkpoints",
    }


def _semantic_state(state: dict) -> dict:
    episodes = _journals(state)
    identities = {episode["identity"]: f"episode-{index}" for index, episode in enumerate(episodes)}
    state["runner"]["journal_dir"] = "<episode-journal>"
    state["native"]["ingested"] = sorted(identities.values())
    state["journals"] = [{key: value for key, value in episode.items() if key != "identity"} for episode in episodes]
    return state


def _require_changed(before: dict, after: dict, prefix: str, label: str) -> None:
    names = [name for name in before if name.startswith(prefix) and before[name].is_floating_point()]
    if not names or not any(not torch.equal(before[name], after[name]) for name in names):
        raise AssertionError(f"Real native updates did not change {label} weights")


def compare_online_runs(
    full: Path,
    prefix: Path,
    resumed: Path,
    *,
    episodes: int = 2,
    split_episode: int = 1,
    updates_per_episode: int = 4,
    expected_q_weight: float = 0.1,
    replay_import: dict | None = None,
    expected_actor_weight_schedule: dict | None = None,
) -> dict:
    """Compare all learned, optimizer, simulator, RNG and replay state exactly."""
    if not 0 < split_episode < episodes:
        raise ValueError("Resume split must lie inside the complete episode budget")
    reports = [
        verify_online_run(
            root,
            count,
            updates_per_episode=updates_per_episode,
            expected_q_weight=expected_q_weight,
            replay_import=replay_import,
            expected_actor_weight_schedule=expected_actor_weight_schedule,
        )
        for root, count in ((full, episodes), (prefix, split_episode), (resumed, episodes))
    ]
    pids = [pid for report in reports for pid in report["worker_pids"]]
    if len(set(pids)) != 9:
        raise AssertionError("Continuous, prefix and resumed RLT runs must launch fresh worker processes")
    _equal(_updates(full), _updates(prefix) + _updates(resumed), "continuous/resume_training_trace")
    matched = []
    for rounds, other in ((0, prefix), (split_episode, prefix), (episodes, resumed)):
        expected = _semantic_state(_snapshot(full / "checkpoints" / f"round-{rounds:06d}"))
        actual = _semantic_state(_snapshot(other / "checkpoints" / f"round-{rounds:06d}"))
        _equal(expected, actual, f"round-{rounds}/complete_native_state")
        matched.append(rounds)
    return {
        "passed": True,
        "runs": reports,
        "matched_rounds": matched,
        "comparison": "exact model, target, optimizer, scheduler, all worker RNG, replay and native receipts",
        "changed_components": reports[0].get("changed_components", ["actor", "critic", "target critic"]),
    }
