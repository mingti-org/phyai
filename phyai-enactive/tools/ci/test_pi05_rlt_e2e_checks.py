"""Independent failure cases for native RLT acceptance evidence."""

from copy import deepcopy
import json

import pytest
import torch

from tools.ci.pi05_rlt_e2e_checks import (
    _equal,
    _native_learner,
    _shared_tensor_names,
    _verify_trajectory,
    verify_exported_actor,
    verify_frozen_features,
    verify_representation_updates,
)


def _write_feature_sidecars(directory):
    normalization = {"action": {"q01": [-0.5, -1.0], "q99": [0.5, 1.0]}}
    (directory / "normalization.json").write_text(json.dumps(normalization))
    (directory / "action_tokenizer_config.json").write_text(json.dumps({"prompt_recipe": "prompt.py"}))
    (directory / "prompt.py").write_text('def format_prompt(instruction):\n    return "Task: " + instruction\n')


def _declare_feature_prompt(directory, recipe):
    (directory / "config.json").write_text(json.dumps({"prompt_path": recipe}))
    (directory / "action_tokenizer_config.json").write_text(json.dumps({"prompt_recipe": recipe}))


@pytest.mark.parametrize("mutation", [None, "stale", "missing", "extra", "dtype", "shape"])
def test_portable_actor_must_match_final_native_training_state(tmp_path, mutation):
    from safetensors.torch import save_file

    snapshot, exported = tmp_path / "snapshot", tmp_path / "policy"
    native = snapshot / "actor/model_state_dict"
    native.mkdir(parents=True)
    exported.mkdir()
    weights = {"weight": torch.tensor([[0.125, 0.25]]), "bias": torch.tensor([0.375])}
    torch.save(
        {**{f"actor.{name}": tensor for name, tensor in weights.items()}, "q_head.weight": torch.ones(2)},
        native / "full_weights.pt",
    )
    portable = {f"rlt_actor.{name}": tensor.clone() for name, tensor in weights.items()}
    if mutation == "stale":
        portable["rlt_actor.weight"].zero_()
    elif mutation == "missing":
        del portable["rlt_actor.bias"]
    elif mutation == "extra":
        portable["rlt_actor.untrained"] = torch.ones(1)
    elif mutation == "dtype":
        portable["rlt_actor.weight"] = portable["rlt_actor.weight"].bfloat16()
    elif mutation == "shape":
        portable["rlt_actor.weight"] = portable["rlt_actor.weight"].flatten()
    save_file({**portable, "understander.weight": torch.ones(2)}, exported / "model.safetensors")
    if mutation:
        with pytest.raises(AssertionError, match="exported_actor"):
            verify_exported_actor(exported, snapshot)
    else:
        assert verify_exported_actor(exported, snapshot)["tensors"] == 2


def test_frozen_export_allows_declared_cast_but_rejects_changed_or_missing_weights(tmp_path):
    from safetensors.torch import save_file

    source, exported = tmp_path / "source", tmp_path / "exported"
    source.mkdir()
    exported.mkdir()
    for directory in (source, exported):
        _write_feature_sidecars(directory)
    weights = {"understander.weight": torch.tensor([0.127, 0.31]), "generator.count": torch.tensor(3)}
    save_file(weights, source / "model.safetensors")
    target = {
        **weights,
        "understander.weight": weights["understander.weight"].bfloat16(),
        "rlt_actor.weight": torch.ones(2),
    }
    save_file(target, exported / "model.safetensors")
    assert verify_frozen_features(source, exported)["tensors"] == 2
    target["understander.weight"][0] += 1
    save_file(target, exported / "model.safetensors")
    with pytest.raises(AssertionError, match="frozen_feature"):
        verify_frozen_features(source, exported)
    del target["understander.weight"]
    save_file(target, exported / "model.safetensors")
    with pytest.raises(AssertionError, match="missing"):
        verify_frozen_features(source, exported)


def test_missing_serialized_head_requires_real_storage_tying():
    embedding = torch.ones(3, 2)
    assert _shared_tensor_names({"embedding": embedding, "head": embedding}, {"embedding"}, {"head"}) == {
        "head": "embedding"
    }
    with pytest.raises(AssertionError, match="missing without a storage tie"):
        _shared_tensor_names({"embedding": embedding, "head": embedding.clone()}, {"embedding"}, {"head"})


def _representation_artifacts(tmp_path, *, steps=2):
    from safetensors.torch import save_file
    from tools.ci.pi05_e2e_training import _tensor_digest

    source, trained = tmp_path / "sft", tmp_path / "representation"
    source.mkdir()
    trained.mkdir()
    original = {
        "understander.weight": torch.tensor([0.127, 0.31]),
        "generator.weight": torch.tensor([0.25, 0.5]),
        "bridge.weight": torch.ones(2),
        "generator.action_min": torch.tensor([-0.5, -1.0]),
        "generator.count": torch.tensor(3),
    }
    added = {f"rlt_module.{part}.weight": torch.tensor([0.375, 0.625]) for part in ("encoder", "decoder")}
    save_file(original, source / "model.safetensors")
    save_file({**original, **added}, trained / "model.safetensors")
    for directory in (source, trained):
        _write_feature_sidecars(directory)
    for rank in range(2):
        before, after = {}, {}
        if rank == 1:
            for name, value in added.items():
                key = f"_fsdp_wrapped_module.{name}"
                common = {"shape": list(value.shape), "dtype": str(value.dtype)}
                before[key] = {**common, "sha256": _tensor_digest(value - 0.125)}
                after[key] = {**common, "sha256": _tensor_digest(value)}
        (trained / f"training-start-rank{rank}.json").write_text(
            json.dumps(
                {
                    "global_step": 0,
                    "max_steps": steps,
                    "world_size": 2,
                    "witnesses": before,
                }
            )
        )
        (trained / f"training-end-rank{rank}.json").write_text(
            json.dumps(
                {
                    "global_step": steps,
                    "zero_learning_rate_control": False,
                    "witnesses": after,
                }
            )
        )
        (trained / f"training-trace-rank{rank}.json").write_text(
            json.dumps([{"step": step, "loss": 1 / step, "grad_norm": 0.5} for step in range(1, steps + 1)])
        )
    return source, trained


@pytest.mark.parametrize("steps", [2, 256])
def test_representation_updates_require_full_frozen_core_and_allow_empty_fsdp_rank(tmp_path, steps):
    source, trained = _representation_artifacts(tmp_path, steps=steps)
    report = verify_representation_updates(trained, source, steps=steps)
    assert report["steps"] == steps
    assert report["frozen_sft_core"]["tensors"] == 5
    assert report["frozen_sft_core"]["comparison"] == "exact dtype and values"
    assert report["normalization_unchanged"]
    assert report["prompt_unchanged"]
    assert report["changed_parameter_witnesses"] == [
        "rlt_module.decoder.weight",
        "rlt_module.encoder.weight",
    ]


@pytest.mark.parametrize("name", ["understander.weight", "generator.weight", "bridge.weight", "generator.action_min"])
def test_representation_cannot_hide_core_drift_outside_trainable_witnesses(tmp_path, name):
    from safetensors.torch import load_file, save_file

    source, trained = _representation_artifacts(tmp_path)
    state = load_file(trained / "model.safetensors")
    state[name][0] += 0.125
    save_file(state, trained / "model.safetensors")
    with pytest.raises(AssertionError, match=f"frozen_feature/{name}"):
        verify_representation_updates(trained, source)


@pytest.mark.parametrize(
    "mutation", ["dtype", "actor", "unknown", "missing_encoder", "nonfinite", "normalization", "prompt"]
)
def test_representation_export_rejects_wrong_components_or_contract_drift(tmp_path, mutation):
    from safetensors.torch import load_file, save_file

    source, trained = _representation_artifacts(tmp_path)
    state = load_file(trained / "model.safetensors")
    if mutation == "dtype":
        state["understander.weight"] = state["understander.weight"].bfloat16()
    elif mutation == "actor":
        state["rlt_actor.weight"] = torch.ones(2)
    elif mutation == "unknown":
        state["extra_module.weight"] = torch.ones(2)
    elif mutation == "missing_encoder":
        del state["rlt_module.encoder.weight"]
    elif mutation == "nonfinite":
        state["rlt_module.encoder.weight"][0] = float("nan")
    elif mutation == "prompt":
        (trained / "prompt.py").write_text('def format_prompt(instruction):\n    return "Wrong task"\n')
    else:
        (trained / "normalization.json").write_text(json.dumps({"action": {"q01": [0, 0], "q99": [1, 1]}}))
    save_file(state, trained / "model.safetensors")
    with pytest.raises(AssertionError):
        verify_representation_updates(trained, source)


@pytest.mark.parametrize(
    "mutation",
    [
        "budget",
        "omitted_update",
        "nonfinite_loss",
        "zero_gradient",
        "trainable_core",
        "missing_decoder_update",
        "shape",
        "witness_keys",
    ],
)
def test_representation_training_evidence_must_match_the_actual_update_contract(tmp_path, mutation):
    source, trained = _representation_artifacts(tmp_path)
    end_path = trained / "training-end-rank1.json"
    start_path = trained / "training-start-rank1.json"
    trace_path = trained / "training-trace-rank1.json"
    start, end, trace = [json.loads(path.read_text()) for path in (start_path, end_path, trace_path)]
    decoder = "_fsdp_wrapped_module.rlt_module.decoder.weight"
    if mutation == "budget":
        end["global_step"] += 1
    elif mutation == "omitted_update":
        trace.pop()
    elif mutation == "nonfinite_loss":
        trace[-1]["loss"] = float("inf")
    elif mutation == "zero_gradient":
        trace[-1]["grad_norm"] = 0
    elif mutation == "trainable_core":
        # Even an unchanged original parameter must be frozen, not merely lucky.
        start["witnesses"]["bridge.weight"] = end["witnesses"]["bridge.weight"] = start["witnesses"][decoder]
    elif mutation == "missing_decoder_update":
        end["witnesses"][decoder] = start["witnesses"][decoder]
    elif mutation == "shape":
        end["witnesses"][decoder]["shape"] = [1, 2]
    else:
        del end["witnesses"][decoder]
    for path, payload in ((start_path, start), (end_path, end), (trace_path, trace)):
        path.write_text(json.dumps(payload))
    with pytest.raises(AssertionError):
        verify_representation_updates(trained, source)


def test_feature_verification_only_allows_the_explicit_rlt_addition(tmp_path):
    source, trained = _representation_artifacts(tmp_path)
    with pytest.raises(AssertionError, match="extra"):
        verify_frozen_features(source, trained)
    assert verify_frozen_features(source, trained, added_component="rlt_module")["passed"]
    with pytest.raises(ValueError, match="added component"):
        verify_frozen_features(source, trained, added_component="extra_module")


@pytest.mark.parametrize("stage", ["representation", "initial", "full", "resumed", "bc_only"])
@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "prompt",
        "missing_prompt",
        "empty_prompt",
        "external_prompt",
        "symlink_prompt",
        "normalization",
        "missing_normalization",
    ],
)
def test_every_frozen_transition_preserves_local_prompt_and_normalization(tmp_path, monkeypatch, stage, mutation):
    from safetensors.torch import load_file, save_file

    source, exported = _representation_artifacts(tmp_path)
    added_component = "rlt_module"
    if stage != "representation":
        source, exported = exported, tmp_path / stage
        exported.mkdir()
        save_file(
            {**load_file(source / "model.safetensors"), "rlt_actor.weight": torch.ones(2)},
            exported / "model.safetensors",
        )
        _write_feature_sidecars(exported)
        added_component = "rlt_actor"
    # A matching repository recipe must never rescue a nonportable export.
    monkeypatch.chdir(tmp_path)
    fallback = tmp_path / "scripts/configs/prompts/prompt.py"
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes((source / "prompt.py").read_bytes())
    expected_error = "frozen_prompt"
    if mutation == "prompt":
        # The resolver-selected recipe, not another same-named local file, is authoritative.
        (exported / "changed.py").write_text('def format_prompt(instruction):\n    return "Wrong task"\n')
        _declare_feature_prompt(exported, "changed.py")
    elif mutation == "missing_prompt":
        (exported / "prompt.py").unlink()
        expected_error = "checkpoint-local"
    elif mutation == "empty_prompt":
        for directory in (source, exported):
            (directory / "prompt.py").write_text(" \n")
        expected_error = "must not be empty"
    elif mutation == "external_prompt":
        external = fallback.with_name("external.py")
        external.write_bytes(fallback.read_bytes())
        _declare_feature_prompt(exported, str(external))
        expected_error = "checkpoint-local"
    elif mutation == "symlink_prompt":
        (exported / "prompt.py").unlink()
        (exported / "prompt.py").symlink_to(fallback)
        expected_error = "checkpoint-local"
    elif mutation == "normalization":
        (exported / "normalization.json").write_text(json.dumps({"action": {"q01": [0, 0], "q99": [1, 1]}}))
        expected_error = "frozen_normalization"
    elif mutation == "missing_normalization":
        (exported / "normalization.json").unlink()
        expected_error = "normalization.json"
    if mutation:
        with pytest.raises((AssertionError, FileNotFoundError), match=expected_error):
            verify_frozen_features(source, exported, added_component=added_component, allow_dtype_cast=False)
    else:
        report = verify_frozen_features(source, exported, added_component=added_component, allow_dtype_cast=False)
        assert report["passed"] and report["prompt_unchanged"] and report["normalization_unchanged"]
        assert report["tensors"] == (5 if stage == "representation" else 7)


def test_frozen_source_prompt_cannot_be_supplied_by_external_environment(tmp_path, monkeypatch):
    source, trained = _representation_artifacts(tmp_path)
    # An override with the original content must not hide a missing source asset.
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(trained / "prompt.py"))
    (source / "prompt.py").unlink()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="Checkpoint prompt does not exist"):
        verify_frozen_features(source, trained, added_component="rlt_module")


def test_frozen_prompt_identity_is_content_not_filename_or_environment(tmp_path, monkeypatch):
    source, trained = _representation_artifacts(tmp_path)
    (trained / "prompt.py").rename(trained / "renamed.py")
    _declare_feature_prompt(trained, "renamed.py")
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(tmp_path / "nonexistent-override.py"))
    report = verify_frozen_features(source, trained, added_component="rlt_module")
    assert report["prompt_unchanged"]


@pytest.mark.parametrize("section", ["optimizer", "scheduler", "rng", "replay"])
def test_resume_checks_every_numeric_state(section):
    original = {name: {"value": torch.tensor([1.0, 2.0])} for name in ("optimizer", "scheduler", "rng", "replay")}
    altered = deepcopy(original)
    altered[section]["value"][1] += 0.01
    with pytest.raises(AssertionError, match=section):
        _equal(original, altered, "resume")


def test_official_dcp_format_is_decoded_without_dropping_optimizer_or_rng(tmp_path):
    from torch.distributed.checkpoint import save

    state = {
        "model": {"actor.weight": torch.tensor([1.0])},
        "optimizers": [
            {"state": {"actor": {"exp_avg": torch.tensor([0.2])}}},
            {"state": {"critic": {"exp_avg": torch.tensor([0.3])}}},
        ],
        "lr_schedulers": [{"last_epoch": 1}, {"last_epoch": 4}],
        "fsdp_version": 1,
        "rng": {"torch": torch.get_rng_state()},
    }
    save({"fsdp_checkpoint": state}, checkpoint_id=tmp_path / "dcp_checkpoint")
    _equal(state, _native_learner(tmp_path), "all_native_state")


def _native_episode():
    horizon, width = 3, 7
    command = torch.arange(horizon * width, dtype=torch.float32).reshape(horizon, width) / 100
    obs = {"z_rl": torch.zeros(1, 4), "proprio": torch.zeros(1, 8), "ref_chunk": command[None]}
    rows, intents = [], []
    for index, count in enumerate((3, 1)):
        final = index == 1
        row = {
            "valid_count": count,
            "source": "actor",
            "q_eligible": True,
            "obs": obs,
            "next_obs": obs,
            "requested_normalized": command[:count],
            "requested_physical": command[:count],
            "requested_chunk_normalized": command,
            "requested_chunk_physical": command,
            "executed_physical": command[:count],
            "robot_targets": command[:count],
            "feedback_after": obs["proprio"][0],
            "truncated": False,
            "forward_evidence": [
                {
                    "kind": "native_action_input_v1",
                    "action_semantics": "native_action_input",
                    "episode_id": "trial-0",
                    "action_steps_before": index * 3,
                    "action_steps_after": index * 3 + count,
                    "actions": command[:count],
                    "done": final,
                    "success": final,
                }
            ],
        }
        rows.append(row)
        intents.append(
            {"obs": obs, "requested_normalized": command, "requested_physical": command, "policy_version": 0}
        )
    episode = {
        "chunks": rows,
        "intents": intents,
        "outcome": {"reliable": True, "outcome": "success"},
        "metadata": {"policy_version": 0, "environment_episode_id": "trial-0"},
    }
    actions = torch.stack([command, torch.cat([command[:1], torch.zeros(2, 7)])])[:, None]
    flags = torch.tensor([[[False]], [[True]]])
    trajectory = {
        "model_weights_id": "0",
        "actions": torch.stack([command, command])[:, None],
        "rewards": torch.tensor([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]),
        "terminations": flags,
        "dones": flags,
        "truncations": torch.zeros_like(flags),
        "curr_obs": {k: torch.stack([v, v]) for k, v in obs.items()},
        "next_obs": {k: torch.stack([v, v]) for k, v in obs.items()},
        "forward_inputs": {
            "valid_mask": torch.tensor([[[True, True, True]], [[True, False, False]]]),
            "bootstrap": ~flags,
            "source_actor": torch.ones_like(flags),
            "requested_physical": actions,
            "executed_physical": actions,
            "robot_targets": actions,
            "requested_chunk_normalized": torch.stack([command, command])[:, None],
            "requested_chunk_physical": torch.stack([command, command])[:, None],
            "feedback_after": torch.zeros(2, 1, 8),
        },
    }
    return episode, trajectory


def test_native_success_and_partial_final_chunk_match_independent_replay():
    assert _verify_trajectory(*_native_episode(), ordinal=0) == 4


def test_vla_receipts_preserve_their_source_and_need_explicit_confirmation():
    episode, trajectory = deepcopy(_native_episode())
    for row in episode["chunks"]:
        row["source"] = "vla"
    trajectory["forward_inputs"]["source_actor"].zero_()
    assert _verify_trajectory(episode, trajectory, 0, source="vla") == 4
    with pytest.raises(AssertionError, match="wrong policy source"):
        _verify_trajectory(episode, trajectory, 0)
    del episode["chunks"][0]["q_eligible"]
    with pytest.raises(AssertionError, match="unconfirmed"):
        _verify_trajectory(episode, trajectory, 0, source="vla")


@pytest.mark.parametrize(
    "mutation",
    ["reward", "bootstrap", "action", "padded_action", "receipt", "mask", "outcome", "termination", "version"],
)
def test_inconsistent_native_evidence_cannot_pass(mutation):
    episode, replay = deepcopy(_native_episode())
    if mutation == "reward":
        replay["rewards"][0, 0, 0] = 1
    elif mutation == "bootstrap":
        replay["forward_inputs"]["bootstrap"][-1] = True
    elif mutation == "action":
        replay["actions"][0, 0, 0, 0] += 1
    elif mutation == "padded_action":
        replay["actions"][-1, 0, 1:] = 0
    elif mutation == "receipt":
        episode["chunks"][0]["forward_evidence"][0]["action_steps_after"] += 1
    elif mutation == "mask":
        replay["forward_inputs"]["valid_mask"][-1, 0, 2] = True
    elif mutation == "termination":
        episode["chunks"][-1]["forward_evidence"][0]["done"] = False
    elif mutation == "version":
        episode["intents"][0]["policy_version"] = 4
    else:
        episode["outcome"]["outcome"] = "failure"
    with pytest.raises(AssertionError):
        _verify_trajectory(episode, replay, ordinal=0)


def test_replay_versions_follow_the_explicit_longer_update_budget():
    episode, replay = _native_episode()
    episode["metadata"]["policy_version"] = 64
    replay["model_weights_id"] = "64"
    for intent in episode["intents"]:
        intent["policy_version"] = 64
    assert _verify_trajectory(episode, replay, ordinal=2, updates_per_episode=32) == 4
    with pytest.raises(AssertionError, match="wrong actor policy version"):
        _verify_trajectory(episode, replay, ordinal=2)
