"""Real representation/actor weights survive the ordinary portable checkpoint path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.core.common.joint_action import JointPositionActionContract
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_rlt_native import encoding, observation
from tools.ci.test_rlt_representation import batch


class _ProcessorAssets:
    """Record asset forwarding without claiming this fixture is an image tokenizer."""

    def save_pretrained(self, output):
        (Path(output) / "preprocessor_config.json").write_text('{"fixture": true}')


def test_representation_checkpoint_roundtrip_preserves_actual_forward(tmp_path):
    torch.manual_seed(91)
    model = LayerwiseModel(tiny_rlt_config()).float().eval()
    path = tmp_path / "features"
    model.save_pretrained(path)
    restored = LayerwiseModel.from_pretrained(path, torch_dtype="auto").eval()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    expected, actual = model(**batch()), restored(**batch())
    for key in ("loss", "loss_action", "loss_representation"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert restored.config.rlt["input_dim"] == 8


@pytest.mark.parametrize("with_processor", [False, True])
@pytest.mark.parametrize("activation", [None, "identity"])
def test_actor_export_uses_shared_checkpoint_and_preserves_master_frame(tmp_path, with_processor, activation):
    model = LayerwiseModel(tiny_rlt_config()).float().eval()
    model.understander_processor = _ProcessorAssets() if with_processor else None
    source = tmp_path / "features"
    model.save_pretrained(source)
    tokenizer = tmp_path / "source-tokenizer.model"
    tokenizer.write_bytes(b"fixture tokenizer bytes copied exactly")
    metadata = {
        "joint_position": {
            "modalities": {
                "action": {
                    "joint_position": JointPositionActionContract(
                        2, "absolute_target", (False, False), reference_frame="master"
                    ).action_metadata()
                }
            }
        }
    }
    normalization = {name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("state", "actions")}
    write_policy_export_contract(
        source,
        artifact_stage="initialization",
        action_horizon=3,
        runtime={"online_policy_contract": "manipulation"},
        metadata_payload=metadata,
        normalization_payload=normalization,
        policy_tokenizer_path=tokenizer,
    )
    actor_config = dict(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=2, hidden_dim=16, action_encoding=encoding())
    if activation is not None:
        actor_config["action_encoding"]["output_activation"] = activation
    actor = RLTActor(**actor_config).eval()
    with torch.no_grad():
        actor.actor_mean.bias.fill_(2.0)
    destination = tmp_path / "policy"
    original_config = model.config
    model.export_rl_policy(
        output_dir=destination, actor_config=actor_config, actor_state=actor.state_dict(), feature_checkpoint=source,
        num_inference_steps=2,
    )
    assert model.config is original_config and model.config.rlt_actor is None
    manifest = finalize_policy_checkpoint(destination, purpose="load")
    assert manifest["model_family"] == "layerwise"
    assert manifest["runtime"]["action_horizon"] == 3
    assert json.loads((destination / manifest["metadata_file"]).read_text()) == metadata
    assert json.loads((destination / manifest["normalization_file"]).read_text()) == normalization
    assert (destination / manifest["runtime"]["policy_tokenizer_file"]).read_bytes() == tokenizer.read_bytes()
    assert (destination / "preprocessor_config.json").is_file() == with_processor
    restored = LayerwiseModel.from_pretrained(destination, torch_dtype="auto").eval()
    assert restored.rlt_actor.chunk_size == 2
    assert restored.rlt_actor.output_activation == (activation or "tanh")
    assert json.loads((destination / "rl_export.json").read_text())["action_encoding"] == actor_config["action_encoding"]
    assert not restored.supports_policy_action_prefix_conditioning
    assert not restored.supports_policy_action_prefix_guidance
    from types import SimpleNamespace
    from enactive.core.common.joint_action import joint_position_action_contract_from_metadata
    from enactive.modeling.models.layerwise.action_flow.runtime import pi05_policy_input_metadata
    from enactive.runtime.simulator.base import SimulatorActionPlan
    from enactive.runtime.simulator.canonical import CanonicalAdapter

    restored._pi05_joint_position_action_contract = joint_position_action_contract_from_metadata(metadata)
    restored._pi05_policy_action_dim = 2
    restored._pi05_policy_action_horizon = 3
    restored._pi05_policy_normalizer = SimpleNamespace(action_dim=2)
    runtime_metadata = pi05_policy_input_metadata(restored)
    assert runtime_metadata["action_reference_frame"] == "master"
    obs = observation(chunk=3)
    assert bool((restored.rlt_actor(obs).abs() > 1).all()) == (activation == "identity")
    torch.testing.assert_close(restored.rlt_actor.physical_actions(obs), actor.physical_actions(obs), rtol=0, atol=0)
    wire = CanonicalAdapter(debug_dir_fallback=tmp_path).action_response(SimulatorActionPlan(
        wants_stop=False, action_chunk=restored.rlt_actor.physical_actions(obs)[0].detach().numpy(),
        trajectory_representation="joint", execute_horizon=2,
        extra={"action_reference_frame": runtime_metadata["action_reference_frame"]},
    ))
    assert wire["action_reference_frame"] == "master"
    assert wire["chunk_execute_horizon"] == 2
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    if not with_processor:
        (source / "processor_config.json").write_text("{broken-json")
        with pytest.raises((OSError, ValueError)):
            model.export_rl_policy(
                output_dir=tmp_path / "invalid-processor",
                actor_config=actor_config,
                actor_state=actor.state_dict(),
                feature_checkpoint=source,
                num_inference_steps=2,
            )
        assert not (tmp_path / "invalid-processor" / "checkpoint_manifest.json").exists()
        (source / "processor_config.json").unlink()
    with pytest.raises(FileExistsError):
        model.export_rl_policy(
            output_dir=destination, actor_config=actor_config, actor_state=actor.state_dict(), feature_checkpoint=source,
            num_inference_steps=2,
        )


def test_rollout_and_snapshot_exports_reproduce_default_actions(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from transformers import BatchFeature

    from enactive.core.checkpoint.loading import resolve_prompt_path
    from enactive.core.prompt.config import load_prompt_module
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive.runtime.inference.common.checkpoint import resolve_num_inference_steps
    from enactive.training.rl.common.rlt_assets import feature_identity
    from enactive.training.rl.common.rlt_journal import contract_digest
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTRolloutWorker
    from tools.ci.pi05_rlt_e2e_checks import export_initial_actor

    torch.manual_seed(91)
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    config = tiny_rlt_config()
    config.dit_config["generator_cfg"]["num_inference_timesteps"] = 4
    source = tmp_path / "stage1"
    model = LayerwiseModel(config).float().eval()
    model.save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"tokenizer fixture")
    write_policy_export_contract(source, artifact_stage="initialization", action_horizon=3,
                                 runtime={"num_inference_steps": 4}, policy_tokenizer_path=tokenizer)
    entry = tmp_path / "rollout_prompt.py"
    entry.write_text("from .instruction import format_user_text\n")
    sibling = tmp_path / "instruction.py"
    sibling.write_text("def format_user_text(instruction): return 'rollout ' + instruction\n")
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(entry))
    feature = feature_identity(source, compute_precision="fp32", parameter_precision="fp32")
    actor_config = dict(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=2, hidden_dim=16, action_encoding=encoding())
    actor = RLTActor(**actor_config).eval()
    worker = object.__new__(EnactiveRLTRolloutWorker)
    worker.features, worker.actor, worker.version = model, actor, 7
    worker._feature_versions = {name: value._version for name, value in model.named_parameters()}
    worker.cfg = OmegaConf.create({"model": {"model_path": str(source)}, "actor": {"model": {"native_actor": actor_config}},
                                   "contract": {"feature": feature}, "summary": {"num_inference_steps": 2}})
    live = tmp_path / "live"
    assert worker.export_policy(str(live))["policy_version"] == 7

    snapshot = tmp_path / "snapshot"
    weights = snapshot / "actor/model_state_dict"
    weights.mkdir(parents=True)
    torch.save({f"actor.{name}": value for name, value in actor.state_dict().items()}, weights / "full_weights.pt")
    (snapshot / "complete").write_text("three-worker-rlt-v2\n")
    contract = {"actor": actor_config, "feature": {**feature, "num_inference_steps": 3}}
    torch.save({"contract": contract_digest(contract), "contract_payload": contract}, snapshot / "runner.pt")
    recovered = tmp_path / "recovered"
    assert export_initial_actor(source, live, snapshot, recovered)["passed"]

    sibling.write_text("def format_user_text(instruction): return 'changed ' + instruction\n")
    with pytest.raises(AssertionError, match="export_frozen_feature_identity/prompt_resource_sha256"):
        export_initial_actor(source, live, snapshot, tmp_path / "wrong-feature")
    with pytest.raises(ValueError, match="prompt bundle differs"):
        worker.export_policy(str(tmp_path / "wrong-prompt"))
    assert not (tmp_path / "wrong-prompt" / "checkpoint_manifest.json").exists()
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH")
    entry.unlink()
    sibling.unlink()

    inputs = batch()
    arguments = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                     action_input=BatchFeature({"state": inputs["action_input"]["state"]}),
                     initial_noise=inputs["noise"], action_dim=2)

    @torch.no_grad()
    def actions(policy, head, **steps):
        reference = policy.get_action(**arguments, **steps)["action_pred_full"]
        obs = {"ref_chunk": reference, "proprio": torch.zeros(2, head.proprio_dim), "z_rl": torch.zeros(2, head.z_dim)}
        return reference, head.physical_actions(obs, deterministic=True)

    original = actions(model, actor)
    for path, steps in ((live, 2), (recovered, 3)):
        moved = path.rename(tmp_path / f"moved-{path.name}")
        prompt, _ = resolve_prompt_path(moved)
        assert load_prompt_module(prompt).format_user_text("turn") == "rollout turn"
        restored = load_enactive_model(str(moved), torch_dtype="auto").eval()
        expected = actions(model, actor, num_inference_steps=steps)
        default = actions(restored, restored.rlt_actor)
        handler = actions(restored, restored.rlt_actor, num_inference_steps=resolve_num_inference_steps(moved))
        for source_default, rollout, reloaded, served in zip(original, expected, default, handler, strict=True):
            assert not torch.equal(source_default, rollout)
            torch.testing.assert_close(reloaded, rollout, rtol=0, atol=0)
            torch.testing.assert_close(served, rollout, rtol=0, atol=0)
