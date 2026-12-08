"""Paired VLA evaluation contracts without simulator or GPU claims."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tools.ci import pi05_maniskill_eval as evaluation


@pytest.fixture
def original_receipt(tmp_path, monkeypatch):
    source = {
        "root": str(tmp_path / "upstream"),
        "commit": evaluation.PIN,
        "clean": True,
        "files_sha256": {"owner.py": "fixture"},
    }
    monkeypatch.setattr(evaluation, "source_provenance", lambda root, stage: source)
    cfg = {
        "runner": {"only_eval": True, "task_type": "embodied_eval", "logger": {}},
        "cluster": {"component_placement": {"env,rollout": "0-0"}},
        "rollout": {
            "model": {
                "model_type": "openpi_rlinf",
                "model_path": "old-model",
                "policy_setup": "panda-qpos",
                "action_dim": 8,
                "num_action_chunks": 10,
                "precision": "bf16",
                "num_steps": 5,
                "is_lora": False,
                "openpi": {"task": "eval", "action_horizon": 10, "use_rlt": False},
            },
            "rlt_feature_model": None,
            "expert_model": None,
        },
        "env": {
            "eval": {
                "env_type": "maniskill_rlt",
                "wrap_obs_mode": "rlt_openpi_joint",
                "init_params": {"id": evaluation.TASK.split("/")[1]},
                "auto_reset": False,
                "ignore_terminations": False,
                "use_fixed_reset_state_ids": True,
                "seed": 2026,
                "total_num_envs": 16,
                "rlt_policy_switch": {"enable": False},
                "video_cfg": {"save_video": True, "video_base_dir": "original-videos"},
            }
        },
    }
    (tmp_path / "resolved.yaml").write_text(json.dumps(cfg))
    receipt = {
        "stage": "evaluate",
        "policy": "P0",
        "task": evaluation.TASK,
        "config_resolved": True,
        "source": source,
        "runtime_python": sys.executable,
        "resolved_sha256": evaluation.sha256(tmp_path / "resolved.yaml"),
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    return path, cfg, receipt


def prepare(path, **kwargs):
    return evaluation.prepare_config(
        path,
        arm=kwargs.get("arm", "original"),
        checkpoint=path.parent / "checkpoint",
        output=path.parent / "out",
        noise_seed=17,
    )


def test_original_config_preserves_environment_and_topology(original_receipt):
    path, original, _ = original_receipt
    cfg, report = prepare(path)
    expected = deepcopy(original["env"])
    expected["eval"]["video_cfg"]["video_base_dir"] = str(path.parent / "out/results/videos")
    assert cfg["env"] == expected
    assert cfg["cluster"] == original["cluster"]
    assert cfg["rollout"]["model"]["model_type"] == "openpi_rlinf"
    assert report["compute"]["autocast"] is False
    assert report["noise"]["requires_identical_topology"]
    assert report["simulation_verified"] is False


@pytest.mark.parametrize("policy, expected", [("preserve", None), ("enabled", True), ("disabled", False)])
def test_eval_explicit_mha_policy_is_saved_without_changing_model_or_environment(original_receipt, policy, expected):
    path, _, _ = original_receipt
    baseline, _ = prepare(path)
    cfg, report = evaluation.prepare_config(
        path,
        arm="original",
        checkpoint=path.parent / "checkpoint",
        output=path.parent / "out",
        noise_seed=17,
        mha_fastpath=policy,
    )
    assert cfg["rollout"] == baseline["rollout"] and cfg["env"] == baseline["env"]
    assert cfg["paired_eval"]["compute"] == report["compute"]
    assert report["compute"].get("mha_fastpath_enabled") is expected


@pytest.mark.parametrize("damage", ["P2", "digest", "interpreter", "source", "switch", "expert", "autoreset"])
def test_wrong_control_contract_is_rejected(original_receipt, damage):
    path, cfg, receipt = original_receipt
    if damage == "P2":
        receipt["policy"] = "P2"
    elif damage == "digest":
        receipt["resolved_sha256"] = "wrong"
    elif damage == "interpreter":
        receipt["runtime_python"] = "/wrong/python"
    elif damage == "source":
        receipt["source"] = {**receipt["source"], "commit": "wrong"}
    else:
        if damage == "switch":
            cfg["env"]["eval"]["rlt_policy_switch"]["enable"] = True
        elif damage == "expert":
            cfg["rollout"]["expert_model"] = {"model_path": "expert"}
        else:
            cfg["env"]["eval"]["auto_reset"] = True
        (path.parent / "resolved.yaml").write_text(json.dumps(cfg))
        receipt["resolved_sha256"] = evaluation.sha256(path.parent / "resolved.yaml")
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        prepare(path)


class TinyVLA(torch.nn.Module):
    def __init__(self, *, rlt=False):
        super().__init__()
        self.stem = torch.nn.Linear(2, 2, bias=False)
        self.backbone = torch.nn.Linear(2, 2, bias=False).bfloat16()
        self.config = SimpleNamespace(policy_input=None)
        self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)
        self.rlt_module, self.rlt_actor = object() if rlt else None, None
        self.calls, self.noise = 0, None

    def configure_policy_input_runtime(self, **kwargs):
        self.runtime = kwargs

    def build_policy_inputs(self, *, instruction, rgb_views, proprio_state, device):
        return {
            "action_input": {"state": torch.as_tensor(proprio_state)[None]},
            "pixel_values": torch.as_tensor(rgb_views["base"])[None],
        }

    def infer_policy(self, inputs):
        self.calls += 1
        self.noise = inputs["initial_noise"]
        assert not torch.is_autocast_enabled("cpu")
        return {"action_pred_full": self.noise}

    def decode_policy_actions(self, output, *, proprio_state):
        return output["action_pred_full"][0, :, :8].numpy() + proprio_state[:8]


@pytest.fixture
def adapter(monkeypatch):
    pytest.importorskip("rlinf")
    from enactive.core.checkpoint import policy_loader
    from enactive.modeling.models.common import registry
    from enactive.training.rl.policies.rlt_batched import BatchedVLAEvalPolicy

    model = TinyVLA()
    manifest = {
        "runtime": {
            "action_horizon": 10,
            "valid_action_dim": 8,
            "parameter_precision": "fp32",
            "parameter_precision_overrides": {"backbone": "bf16"},
        }
    }
    monkeypatch.setattr(policy_loader, "validate_loadable_policy_checkpoint", lambda _: manifest)

    def load(path, **kwargs):
        assert kwargs == {"torch_dtype": "auto"}
        return model

    monkeypatch.setattr(registry, "load_enactive_model", load)
    cfg = OmegaConf.create(
        {
            "model_path": "fixture",
            "compute_contract": "checkpoint_selective_no_autocast",
            "policy": "P0",
            "num_action_chunks": 10,
            "action_dim": 8,
            "num_steps": 5,
        }
    )
    return BatchedVLAEvalPolicy, cfg, model


def test_p0_without_rlt_uses_one_shared_inference_and_explicit_noise(adapter):
    policy_cls, cfg, model = adapter
    policy = policy_cls(cfg)
    states = torch.arange(18, dtype=torch.float32).reshape(2, 9)
    obs = {
        "states": states,
        "task_descriptions": ["insert", "insert"],
        "main_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
    }
    noise = torch.arange(640, dtype=torch.float32).reshape(2, 10, 32)
    rng = torch.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actions, result = policy.predict_action_batch(obs, noise=noise)
    assert model.calls == 1 and torch.equal(model.noise, noise)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(actions, noise[:, :, :8] + states[:, None, :8])
    assert result["model_actions"] is model.noise
    assert model.stem.weight.dtype == torch.float32 and model.backbone.weight.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="evaluation-only"):
        policy.predict_action_batch(obs, mode="train", noise=noise)
    with pytest.raises(ValueError, match="explicit FP32"):
        policy.predict_action_batch(obs)


def test_p1_requires_representation_and_rejects_embedded_actor(adapter):
    policy_cls, cfg, model = adapter
    cfg.policy = "P1"
    with pytest.raises(ValueError, match="representation"):
        policy_cls(cfg)
    model.rlt_module = object()
    policy_cls(cfg)
    model.rlt_actor = object()
    with pytest.raises(ValueError, match="embedded RL actor"):
        policy_cls(cfg)


def test_loader_storage_mismatch_is_rejected(adapter):
    policy_cls, cfg, model = adapter
    model.stem.bfloat16()
    with pytest.raises(ValueError, match="storage"):
        policy_cls(cfg)


def test_enactive_config_only_replaces_registered_policy_and_output(original_receipt, adapter):
    path, original, _ = original_receipt
    cfg, report = prepare(path, arm="enactive")
    assert cfg["rollout"]["model"]["model_type"] == "enactive_vla_eval"
    assert cfg["rollout"]["model"]["policy"] == "P0"
    assert cfg["rollout"]["rlt_feature_model"] is None
    assert cfg["env"]["eval"]["seed"] == original["env"]["eval"]["seed"]
    assert cfg["cluster"] == original["cluster"]
    assert report["compute"]["parameter_storage"] == "checkpoint"


@pytest.mark.parametrize("policy", ["P0", "P1"])
def test_workflow_pairs_interpreter_receipt_and_noise_for_both_arms(policy):
    from tools.ci.rlt_upstream_workflow import command

    spec = {
        "original": {
            "policy": policy,
            "python": "native-python",
            "evaluation_control_receipt": "native-receipt",
            "evaluation_noise_seed": 7,
            "base_model": "native-base",
            "feature_model": "native-stage1",
        },
        "enactive": {
            "python": "unused-other-python",
            "checkpoint": "enactive-base",
            "feature_checkpoint": "enactive-stage1",
        },
    }
    for arm in ("original", "enactive"):
        argv = command(spec, arm=arm, stage="evaluate", output=Path("out"), dry_run=True)
        assert argv[:3] == ["native-python", "-m", "tools.ci.pi05_maniskill_eval"]
        assert argv[argv.index("--original-receipt") + 1] == "native-receipt"
        assert argv[argv.index("--noise-seed") + 1] == "7"
        assert argv[-1] == "--dry-run"
    spec["original"]["policy"] = "P2"
    with pytest.raises(ValueError, match="P2 evaluation"):
        command(spec, arm="enactive", stage="evaluate", output=Path("out"), dry_run=False)


def test_cpu_capture_is_safe_to_replay_with_weights_only(tmp_path):
    from transformers.feature_extraction_utils import BatchFeature

    value = {
        "observation": {"states": np.ones((2, 9), np.float32), "task_descriptions": ["insert"] * 2},
        "noise": torch.zeros(2, 10, 32),
        "action_input": BatchFeature({"state": torch.ones(2, 9)}),
    }
    path = tmp_path / "observation.pt"
    torch.save(evaluation.cpu_tree(value), path)
    loaded = torch.load(path, weights_only=True)
    assert loaded["observation"]["states"].shape == (2, 9)
    assert evaluation.tensor_digest(loaded["noise"]) == evaluation.tensor_digest(value["noise"])
    assert type(loaded["action_input"]) is dict
    assert torch.equal(loaded["action_input"]["state"], value["action_input"]["state"])


def test_original_import_guard_blocks_enactive_in_fresh_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tools.ci.pi05_maniskill_eval import guard_original_imports; "
            "guard_original_imports('original'); import enactive",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Original RLinf control forbids Enactive runtime imports" in result.stderr


@pytest.mark.parametrize("arm", ["original", "enactive"])
def test_prepared_capture_observes_owner_without_changing_result(tmp_path, arm):
    calls = []

    def forward(value):
        calls.append(value)
        return value

    inputs = {"state": torch.ones(2, 9), "pixels": torch.ones(2, 3, 4, 4)}
    if arm == "original":
        policy = SimpleNamespace(build_prefix_cache=forward)
        owner, method, value = policy, "build_prefix_cache", SimpleNamespace(**inputs)
    else:
        policy = SimpleNamespace(model=SimpleNamespace(infer_policy=forward))
        owner, method, value = policy.model, "infer_policy", inputs
    path = tmp_path / "prepared.pt"
    evaluation.capture_prepared_inputs(policy, arm, path)
    assert getattr(owner, method)(value) is value
    first = path.read_bytes()
    assert getattr(owner, method)(value) is value
    assert path.read_bytes() == first and len(calls) == 2
    saved = torch.load(path, weights_only=True)
    torch.testing.assert_close(saved["state"], inputs["state"])


@pytest.mark.parametrize("mode", ["dry-run", "observation", "closed-loop"])
def test_local_modes_do_not_initialize_cluster_but_closed_loop_validates(tmp_path, monkeypatch, mode):
    from types import ModuleType

    native = ModuleType("rlinf")
    native.__file__ = str(tmp_path / "upstream/rlinf/__init__.py")
    native_config = ModuleType("rlinf.config")
    calls = []

    def validate(cfg):
        calls.append("cluster")
        raise RuntimeError("cluster validation reached")

    native_config.validate_cfg = validate
    monkeypatch.setitem(sys.modules, "rlinf", native)
    monkeypatch.setitem(sys.modules, "rlinf.config", native_config)
    monkeypatch.setattr(evaluation, "guard_original_imports", lambda arm: None)
    monkeypatch.setattr(evaluation, "register_policy", lambda cfg: None)
    monkeypatch.setattr(evaluation, "input_identity", lambda *a, **kw: {"exists": True})
    monkeypatch.setattr(
        evaluation,
        "prepare_config",
        lambda *a, **kw: (
            {"paired_eval": {"arm": "enactive"}},
            {"source": {"root": str(tmp_path / "upstream")}, "policy": "P1"},
        ),
    )
    monkeypatch.setattr(evaluation, "run_observation", lambda *a: calls.append("observation"))
    output = tmp_path / "result"
    argv = [
        "--original-receipt",
        str(tmp_path / "receipt.json"),
        "--arm",
        "enactive",
        "--checkpoint",
        str(tmp_path / "checkpoint"),
        "--output",
        str(output),
        "--noise-seed",
        "2026",
    ]
    if mode == "closed-loop":
        with pytest.raises(RuntimeError, match="cluster validation reached"):
            evaluation.main(argv)
        assert calls == ["cluster"]
    else:
        argv += ["--dry-run"] if mode == "dry-run" else ["--observation", str(tmp_path / "observation.pt")]
        assert evaluation.main(argv) == 0
        assert calls == ([] if mode == "dry-run" else ["observation"])
        assert json.loads((output / "receipt.json").read_text())["validation_scope"].endswith("without_cluster")
