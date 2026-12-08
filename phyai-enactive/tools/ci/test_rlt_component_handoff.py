"""Model-owned v2 Actor–Critic component admission and restore for online warm start."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
import yaml

pytest.importorskip("rlinf")

from enactive.modeling.components.rlt.config import bind_rlt_actor_critic_inputs, normalize_rlt_policy_model
from enactive.modeling.models.common.rlt_initialization import (
    digest_payload,
    file_digest,
    load_actor_critic_component,
    read_actor_critic_initialization,
)
from enactive.training.rl.common.rlt_feature_contract import joint_feature_contract
from enactive.training.rl.common.rlt_offline_data import write_feature_cache
from enactive.training.rl.rlt_bc_mc import train_bc_monte_carlo
from enactive.training.rl.rlt_bc_mc_config import _expected_cache
from tools.ci.test_arx_rlt_backend import _checkpoint_fixture


REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE2_PRESET = REPO_ROOT / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
OFFLINE_RUNTIME = REPO_ROOT / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
ARX_DATA = REPO_ROOT / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml"


def _fit_v2_component(tmp_path: Path, *, projection: dict | None = None, name: str = "fit"):
    checkpoint = _checkpoint_fixture(tmp_path / f"{name}-stage1")
    data = yaml.safe_load(ARX_DATA.read_text())
    metadata_path = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_path.write_text(json.dumps(metadata))

    summary = joint_feature_contract(
        checkpoint,
        {
            "chunk_size": 2,
            "compute_precision": "fp32",
            "parameter_precision": "fp32",
            "output_activation": "identity",
            "action_std": 0.002,
            "num_inference_steps": 4,
        },
        coordinates=data["joint_action_coordinates"],
    )
    cache_contract = _expected_cache(checkpoint, summary, summary["action_std"])
    cache = tmp_path / f"{name}-cache"
    row = {
        "episode_id": "demo-0",
        "frame_index": 0,
        "obs": {
            "z_rl": torch.linspace(-0.5, 0.5, summary["z_dim"]),
            "proprio": torch.linspace(-0.2, 0.2, 14),
            "ref_chunk": torch.zeros(50, 14),
        },
        "valid_mask": torch.ones(2, dtype=torch.bool),
        "demonstration": {
            "actions": torch.linspace(-0.1, 0.1, 28).reshape(2, 14),
            "rewards": torch.tensor([0.0, 1.0]),
            "terminal": True,
        },
    }
    write_feature_cache(
        [row],
        cache,
        **cache_contract,
        source={
            "demonstration_annotations_sha256": "fixture",
            "joint_action_coordinates": data["joint_action_coordinates"],
        },
    )

    saved = json.loads((checkpoint / "config.json").read_text())
    preset = yaml.safe_load(STAGE2_PRESET.read_text())
    head = deepcopy(preset["model"]["rlt_head"])
    head["actor"].update(hidden_dims=[16, 8], output_activation="identity", action_std=0.004)
    head["critic"].update(hidden_dims=[12, 8], num_q_heads=2, input_projection=projection)
    selected_yaml = {
        "model": {
            **{key: saved[key] for key in ("model_type", "generator_core", "operators", "rlt")},
            "rlt_head": head,
        }
    }
    model_path = tmp_path / f"{name}-model.yaml"
    model_path.write_text(yaml.safe_dump(selected_yaml))

    runtime = yaml.safe_load(OFFLINE_RUNTIME.read_text())
    runtime["runtime"].update(
        device="cpu",
        chunk_size=2,
        num_inference_steps=4,
        feature_compute_precision="fp32",
        feature_parameter_precision="fp32",
    )
    runtime["runtime"]["objectives"]["behavior_cloning"].pop("weight_schedule", None)
    runtime["runtime"]["objectives"]["behavior_cloning"]["reference_dropout_prob"] = 0.0
    runtime["training"].update(use_cpu=True, max_steps=2, per_device_train_batch_size=1, critic_actor_ratio=1)
    runtime_path = tmp_path / f"{name}-runtime.yaml"
    runtime_path.write_text(yaml.safe_dump(runtime))

    result = train_bc_monte_carlo(
        runtime_path,
        model_path=model_path,
        init=checkpoint,
        features=cache,
        output_dir=tmp_path / f"{name}-out",
    )
    component_dir = Path(result["component"])
    manifest = json.loads((component_dir / "component_manifest.json").read_text())
    normalized_model = normalize_rlt_policy_model(selected_yaml, checkpoint_rlt=saved["rlt"])
    bound_head = bind_rlt_actor_critic_inputs(normalized_model["rlt_head"], manifest["input_contract"], strict_inputs=True)
    return {
        "dir": component_dir,
        "manifest": manifest,
        "feature": cache_contract["feature"],
        "model": normalized_model,
        "head_component": bound_head,
        "row": row,
    }


def _resign_manifest(component_dir: Path, manifest: dict) -> None:
    updated = {key: value for key, value in manifest.items() if key != "digest"}
    updated["digest"] = digest_payload(updated)
    (component_dir / "component_manifest.json").write_text(json.dumps(updated))


@pytest.mark.parametrize(
    "projection",
    [None, {"z_dim": 8, "proprio_dim": 6, "action_dim": 8}],
    ids=["unprojected", "projected"],
)
def test_read_actor_critic_initialization_admits_v2_weights_and_preserves_rng(tmp_path, projection):
    artifact = _fit_v2_component(tmp_path, projection=projection)
    rng_before = torch.get_rng_state()

    policy, manifest = read_actor_critic_initialization(
        artifact["dir"],
        feature=artifact["feature"],
        model=artifact["model"],
        head_component=artifact["head_component"],
    )

    assert torch.equal(torch.get_rng_state(), rng_before)
    assert manifest == artifact["manifest"]
    assert not policy.training

    standalone = load_actor_critic_component(artifact["dir"])
    assert policy.state_dict().keys() == standalone.state_dict().keys()
    for key, expected in standalone.state_dict().items():
        assert torch.equal(policy.state_dict()[key], expected), key

    if projection is not None:
        assert any(".z_proj." in key for key in policy.state_dict())
        assert any(".proprio_proj." in key for key in policy.state_dict())
        assert any(".action_proj." in key for key in policy.state_dict())

    obs = {key: value[None] for key, value in artifact["row"]["obs"].items()}
    actions = artifact["row"]["demonstration"]["actions"][None]
    with torch.no_grad():
        torch.testing.assert_close(policy.actor(obs, deterministic=True), standalone.actor(obs, deterministic=True), rtol=0, atol=0)
        torch.testing.assert_close(policy.q_values(obs, actions), standalone.q_values(obs, actions), rtol=0, atol=0)


def test_read_actor_critic_initialization_rejects_v1_while_standalone_loader_keeps_v1(tmp_path):
    artifact = _fit_v2_component(tmp_path, projection=None)
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    (v1_dir / "model.safetensors").write_bytes((artifact["dir"] / "model.safetensors").read_bytes())
    v1_manifest = {
        "schema": "enactive_rlt_actor_critic_component",
        "version": 1,
        "model": artifact["model"]["rlt_head"],
        "input_contract": artifact["manifest"]["input_contract"],
        "weights_sha256": artifact["manifest"]["weights_sha256"],
    }
    _resign_manifest(v1_dir, v1_manifest)

    standalone = load_actor_critic_component(v1_dir)
    assert standalone.q_head.num_q_heads == 2
    with pytest.raises(ValueError, match="v2 component with a complete Model"):
        read_actor_critic_initialization(
            v1_dir,
            feature=artifact["feature"],
            model=artifact["model"],
            head_component=artifact["head_component"],
        )


@pytest.mark.parametrize(
    "mutator,pattern",
    [
        (lambda f: f.update(num_inference_steps=10), "Stage1 feature identity differs"),
        (lambda f: f.update(compute_precision="bf16"), "Stage1 feature identity differs"),
        (lambda f: f.update(parameter_precision="bf16"), "Stage1 feature identity differs"),
        (lambda f: f.update(prompt_resource_sha256="0" * 64), "Stage1 feature identity differs"),
        (lambda f: f["files"].update({"config.json": "0" * 64}), "Stage1 feature identity differs"),
        (lambda f: f.pop("num_inference_steps"), "bound Stage1 feature identity"),
        (lambda f: f.pop("compute_precision"), "bound Stage1 feature identity"),
        (lambda f: f.update(num_inference_steps=0), "bound Stage1 feature identity"),
        (lambda f: f.update(files={}), "bound Stage1 feature identity"),
    ],
)
def test_read_actor_critic_initialization_enforces_strict_feature_identity(tmp_path, mutator, pattern):
    artifact = _fit_v2_component(tmp_path, projection=None)
    feature = deepcopy(artifact["feature"])
    mutator(feature)
    with pytest.raises(ValueError, match=pattern):
        read_actor_critic_initialization(
            artifact["dir"],
            feature=feature,
            model=artifact["model"],
            head_component=artifact["head_component"],
        )


def test_read_actor_critic_initialization_rejects_model_and_bound_head_mismatches(tmp_path):
    artifact = _fit_v2_component(tmp_path, projection={"z_dim": 8, "proprio_dim": 6, "action_dim": 8})

    different_model = deepcopy(artifact["model"])
    different_model["rlt_head"]["critic"]["num_q_heads"] = 3
    with pytest.raises(ValueError, match="complete Model differs"):
        read_actor_critic_initialization(
            artifact["dir"],
            feature=artifact["feature"],
            model=different_model,
            head_component=artifact["head_component"],
        )

    different_operator = deepcopy(artifact["model"])
    different_operator["operators"]["mot_attention"] = {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}
    with pytest.raises(ValueError, match="complete Model differs"):
        read_actor_critic_initialization(
            artifact["dir"],
            feature=artifact["feature"],
            model=different_operator,
            head_component=artifact["head_component"],
        )

    different_head = deepcopy(artifact["head_component"])
    different_head["actor_config"]["action_encoding"]["scale"][0] += 0.1
    with pytest.raises(ValueError, match="bound head_component differs"):
        read_actor_critic_initialization(
            artifact["dir"],
            feature=artifact["feature"],
            model=artifact["model"],
            head_component=different_head,
        )

    bool_typed_head = deepcopy(artifact["head_component"])
    bool_typed_head["component_version"] = True
    with pytest.raises(ValueError, match="bound head_component differs"):
        read_actor_critic_initialization(
            artifact["dir"],
            feature=artifact["feature"],
            model=artifact["model"],
            head_component=bool_typed_head,
        )


@pytest.mark.parametrize("tamper", ["manifest_digest", "weights_bytes", "nonfinite_actor", "nonfinite_q", "dtype", "shape", "extra_key", "buffer"])
def test_read_actor_critic_initialization_rejects_tampered_tensors_and_buffers(tmp_path, tamper):
    artifact = _fit_v2_component(tmp_path, projection={"z_dim": 8, "proprio_dim": 6, "action_dim": 8})
    root = artifact["dir"]
    weights_path = root / "model.safetensors"
    manifest = deepcopy(artifact["manifest"])
    saved = load_file(str(weights_path))

    if tamper == "manifest_digest":
        manifest["digest"] = "0" * 64
        (root / "component_manifest.json").write_text(json.dumps(manifest))
        pattern = "manifest digest differs"
    elif tamper == "weights_bytes":
        weights_path.write_bytes(weights_path.read_bytes() + b"\x00")
        pattern = "weights digest differs"
    else:
        if tamper == "nonfinite_actor":
            saved["policy.actor.actor_mean.bias"] = torch.full_like(saved["policy.actor.actor_mean.bias"], float("nan"))
            pattern = "nonfinite"
        elif tamper == "nonfinite_q":
            q_key = next(key for key in saved if ".z_proj." in key and key.endswith(".weight"))
            saved[q_key] = torch.full_like(saved[q_key], float("inf"))
            pattern = "nonfinite"
        elif tamper == "dtype":
            saved["policy.actor.actor_mean.bias"] = saved["policy.actor.actor_mean.bias"].to(torch.float16)
            pattern = "tensors differ"
        elif tamper == "shape":
            saved["policy.actor.actor_mean.bias"] = torch.zeros(1, dtype=saved["policy.actor.actor_mean.bias"].dtype)
            pattern = "tensors differ"
        elif tamper == "extra_key":
            saved["policy.extra_tensor"] = torch.zeros(1)
            pattern = "tensor names differ"
        elif tamper == "buffer":
            saved["policy.actor.action_std"] = saved["policy.actor.action_std"] + 1.0
            pattern = "buffers differ"
        save_file(saved, str(weights_path))
        manifest["weights_sha256"] = file_digest(weights_path)
        _resign_manifest(root, manifest)

    with pytest.raises(ValueError, match=pattern):
        read_actor_critic_initialization(
            root,
            feature=artifact["feature"],
            model=artifact["model"],
            head_component=artifact["head_component"],
        )
