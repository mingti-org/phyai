"""RLT learning recipes preserve frozen SFT, train-only calibration and raw references."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_imitation import evaluate_actor
from enactive.modeling.models.common.rlt_initialization import export_actor_initialization, load_actor_initialization
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_feature_contract import episode_feature_contract
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, write_feature_cache
from tools.ci.pi05_e2e import RECIPES as SFT_RECIPES, REPORT_SCHEMA, SEED, checkpoint_digest, config_digests
from tools.ci.pi05_rlt_e2e import (
    RECIPES,
    online_config,
    prepare_actor_fit,
    representation_configs,
    run,
    verify_sft_assets,
    verify_sft_output,
)
from tools.ci.pi05_rlt_e2e_checks import verify_representation_updates


def test_missing_representation_evidence_cannot_pass(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_representation_updates(tmp_path / "representation", tmp_path / "sft")


@pytest.fixture
def stage1(tmp_path):
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config

    config = tiny_rlt_config()
    config.action_horizon = 10
    config.dit_config["generator_cfg"].update(action_dim=16, max_action_dim=16, action_horizon=10)
    config.rlt["sdpa_backend"] = "math"
    config.apply_operators_override({"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}})
    config.set_rlt_head({
        "component_type": "rlt_actor_critic",
        "component_version": 1,
        "actor": {"hidden_dims": [16, 11], "action_std": 0.007, "output_activation": "tanh"},
        "critic": {"hidden_dims": [13], "num_q_heads": 3, "input_projection": None},
    })
    declaration = {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "understander_backend": "qwen3_vl",
        "generator_hidden_size": 8,
        "generator_intermediate_size": 16,
        "action_dim": 16,
        "operators": config.operators,
        "rlt": config.rlt,
        "rlt_head": config.rlt_head,
    }
    source = tmp_path / "model.yaml"
    source.write_text(yaml.safe_dump({"model": declaration}))
    feature = tmp_path / "representation"
    LayerwiseModel(config).float().eval().save_pretrained(feature)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"fixture policy tokenizer")
    write_policy_export_contract(
        feature,
        artifact_stage="initialization",
        action_horizon=10,
        runtime={
            "online_policy_contract": "manipulation",
            "trajectory_representation": "step_delta",
            "valid_action_dim": 7,
            "parameter_precision": "fp32",
        },
        policy_tokenizer_path=tokenizer,
    )
    return feature, source


def _episode_job(stage1, *, recipe="smoke"):
    feature, source = stage1
    args = SimpleNamespace(libero_root=source.parent, libero_python=sys.executable)
    return online_config(feature, args, recipe=recipe, stage1_model=source)


def _raw_features(root, *, holdout_value=3.0, horizon=5):
    config = {
        "z_dim": 8,
        "proprio_dim": 8,
        "action_dim": 7,
        "chunk_size": horizon,
        "action_encoding": {
            "version": "direct_affine_v1",
            "scale": [1.0] * 7,
            "center": [0.0] * 7,
            "source_to_robot_scale": [1.0] * 7,
            "source_to_robot_offset": [0.0] * 7,
        },
    }
    # Holdout and padded values are intentionally larger than all valid training
    # references, so leaking either into calibration changes the fitted scale.
    training_max = torch.tensor([2.0, 0.5, 1.5, 0.2, 4.0, 0.75, 1.0])
    rows = []
    for episode, sign in (("source000-train0", 1), ("source000-train1", -1), ("source001-heldout", 1)):
        holdout = episode == "source001-heldout"
        reference = torch.full((10, 7), 9999.0)
        reference[0] = holdout_value if holdout else sign * training_max
        reference[1] = -holdout_value if holdout else -sign * training_max * 0.5
        rows.append(
            {
                "episode_id": episode,
                "frame_index": 0,
                "obs": {
                    "z_rl": torch.full((8,), 1000.0 if holdout else float(sign)),
                    "proprio": torch.full((8,), 1000.0 if holdout else float(sign)),
                    "ref_chunk": reference,
                },
                "valid_mask": torch.arange(horizon) < 2,
            }
        )
    write_feature_cache(
        rows,
        root,
        actor_config=config,
        feature={"version": FEATURE_IDENTITY_VERSION, "teacher": "fixed-sft"},
        reference_horizon=10,
        source={"dataset": "train-and-independent-actor-holdout"},
    )
    return training_max


@pytest.mark.parametrize("horizon", [5, 10])
def test_actor_calibration_uses_valid_training_targets_and_preserves_every_raw_reference(
    tmp_path, stage1, horizon, capsys,
):
    from cli.app import run as run_cli

    raw = tmp_path / "raw"
    maximum = _raw_features(raw, horizon=horizon)
    online = _episode_job(stage1, recipe="learning" if horizon == 5 else "smoke")
    source = stage1[1].read_bytes()
    original_model = episode_feature_contract(online)["model_config"]
    fit_path, calibration = prepare_actor_fit(raw, tmp_path, online, ["source001-heldout"])
    fitted = RLTFeatureDataset(tmp_path / "actor-features")
    original = RLTFeatureDataset(raw)
    expected_scale = maximum.clamp_min(1).mul(1.1)
    assert calibration["training_episodes"] == ["source000-train0", "source000-train1"]
    torch.testing.assert_close(torch.tensor(calibration["training_max_abs_reference"]), maximum, rtol=0, atol=0)
    torch.testing.assert_close(torch.tensor(calibration["scale"]), expected_scale, rtol=0, atol=0)
    assert fitted.manifest["feature"] == original.manifest["feature"]
    assert fitted.manifest["source"]["encoding_calibration"]["source_cache_digest"] == original.manifest["digest"]
    assert online["env"]["mujoco"]["action_encoding"] == {
        **original.manifest["actor_config"]["action_encoding"], "scale": expected_scale.tolist(),
    }
    assert "action_std" not in online["algorithm"]
    expected_std = [std / size for std, size in zip([0.02] * 6 + [0.005], expected_scale.tolist(), strict=True)]
    original_model["rlt_head"]["actor"]["action_std"] = expected_std
    assert online["model"]["config"] == {"model": original_model}
    assert stage1[1].read_bytes() == source
    assert fitted.manifest["actor_config"] == episode_feature_contract(online)["head_component"]["actor_config"]
    assert fitted.manifest["actor_config"]["hidden_dims"] == [16, 11]
    assert fitted.manifest["actor_config"]["chunk_size"] == horizon
    assert fitted.manifest["reference_horizon"] == 10
    assert fitted.episode_ids == original.episode_ids
    for before, after in zip(original, fitted, strict=True):
        for name in before["obs"]:
            assert torch.equal(before["obs"][name], after["obs"][name])
        assert torch.equal(before["valid_mask"], after["valid_mask"])
    assert fitted[0]["obs"]["ref_chunk"].abs().max() == 9999.0
    assert run_cli(["train", "--config", str(fit_path), "--dry-run", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    contract = plan["training_contract"]
    assert contract["train_episodes"] == calibration["training_episodes"]
    assert contract["validation_episodes"] == ["source001-heldout"]
    assert contract["actor"]["input_normalization"] is True
    assert plan["training"]["max_steps"] == 2000
    assert not (tmp_path / "actor-imitation").exists()


def test_actor_fit_rejects_cache_with_different_execution_window(tmp_path, stage1):
    raw = tmp_path / "raw"
    _raw_features(raw, horizon=5)
    with pytest.raises(ValueError, match="Raw actor feature coordinates"):
        prepare_actor_fit(raw, tmp_path, _episode_job(stage1, recipe="smoke"), ["source001-heldout"])
    assert not (tmp_path / "actor-features").exists()


def test_holdout_changes_never_recalibrate_range_and_unrepresentable_targets_block_actor_admission(tmp_path, stage1):
    calibrations = []
    for name, value in (("ordinary", 0.5), ("outlier", 100.0)):
        output = tmp_path / name
        output.mkdir()
        raw = output / "raw"
        _raw_features(raw, holdout_value=value)
        fit_path, calibration = prepare_actor_fit(
            raw, output, _episode_job(stage1, recipe="learning"), ["source001-heldout"]
        )
        calibrations.append(calibration)
        fitted = RLTFeatureDataset(output / "actor-features", ["source001-heldout"])
        actor_config = fitted.manifest["actor_config"]
        actor = RLTActor(**actor_config)
        report = evaluate_actor(actor, fitted, yaml.safe_load(fit_path.read_text())["validation"])
        assert report["checks"]["reference_representable"] is (name == "ordinary")
        if name == "outlier":
            assert report["metrics"]["reference_outside_fraction"] == 1.0
            assert not report["passed"]
            assert fitted[0]["obs"]["ref_chunk"][0, 0] == 100.0
            export_actor_initialization(
                actor,
                output / "component",
                actor_config=actor_config,
                feature=fitted.manifest["feature"],
                training_episodes=calibration["training_episodes"],
                validation_episodes=["source001-heldout"],
                validation=report,
            )
            with pytest.raises(ValueError, match="not passed episode holdout"):
                load_actor_initialization(RLTActor(**actor_config), output / "component")
    for key in ("training_episodes", "training_max_abs_reference", "scale"):
        assert calibrations[0][key] == calibrations[1][key]
    assert calibrations[0]["source_cache_digest"] != calibrations[1]["source_cache_digest"]


@pytest.mark.parametrize("holdout", [[], ["missing"], ["source000-train0", "source000-train1", "source001-heldout"]])
def test_actor_calibration_requires_known_holdout_and_nonempty_training(tmp_path, holdout):
    raw = tmp_path / "raw"
    _raw_features(raw)
    with pytest.raises(ValueError):
        prepare_actor_fit(raw, tmp_path, {"algorithm": {}}, holdout)
    assert not (tmp_path / "actor-features").exists()


@pytest.mark.parametrize("with_rlt", [False, True])
def test_representation_configuration_preserves_the_sft_policy_and_freezes_all_core_owners(tmp_path, stage1, with_rlt):
    source, output = tmp_path / "sft", tmp_path / "rlt"
    source.mkdir()
    output.mkdir()
    model = yaml.safe_load(stage1[1].read_text())
    if not with_rlt:
        del model["model"]["rlt_head"], model["model"]["rlt"]
    model["model"]["model_name_or_path"] = "original-initializer"
    runtime = {
        "runtime": {
            "tune_vlm": True,
            "tune_dit": True,
            "tune_bridge": True,
            "export_precision": "fp32",
            "compute_precision": "bf16",
            "objectives": {"action": 1.0},
        },
        "training": {"learning_rate": 1e-4},
    }
    data = {
        "action_horizon": 10,
        "datasets": [
            {"path": "/retired-machine/train", "norm_stats_path": "/retired-machine/train/meta/openpi_norm_stats.json"}
        ],
    }
    for name, payload in (("model", model), ("runtime", runtime), ("data", data)):
        (source / f"{name}.yaml").write_text(yaml.safe_dump(payload))
    checkpoint = source / "full"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"prompt_path": "prompt.py"}))
    (checkpoint / "prompt.py").write_text('PROMPT = "Task: {instruction}, State: {state}"\n')
    dataset = tmp_path / "new-machine-assets/train"
    before = config_digests(source)
    paths = representation_configs(source, output, dataset=dataset)
    actual_model, actual_runtime, actual_data = [yaml.safe_load(path.read_text()) for path in paths]
    expected_model = deepcopy(model)
    expected_model["model"].pop("model_name_or_path")
    expected_model["model"].pop("rlt_head", None)
    args = SimpleNamespace(libero_root=tmp_path, libero_python=sys.executable)
    job = online_config(stage1[0], args, stage1_model=paths[0])
    stage2 = deepcopy(job["model"]["config"])
    head = stage2["model"].pop("rlt_head")
    assert stage2 == actual_model
    assert head["actor"] == {"output_activation": "tanh", "action_std": 0.002}
    assert head["critic"]["input_projection"] is None
    if not with_rlt:
        actual_rlt = actual_model["model"].pop("rlt")
        assert actual_rlt["embed_dim"] > 0 and actual_rlt["num_layers"] > 0
    assert actual_model == expected_model
    assert actual_data == {
        "action_horizon": 10,
        "datasets": [{"path": str(dataset), "norm_stats_path": str(dataset / "meta/openpi_norm_stats.json")}],
    }
    assert config_digests(source) == before
    assert all(actual_runtime["runtime"][key] is False for key in ("tune_vlm", "tune_dit", "tune_bridge"))
    assert actual_runtime["runtime"]["objectives"] == {"action": 0.0, "representation": 1.0, "language": 0.0}
    assert actual_runtime["runtime"]["export_precision"] == "fp32"
    assert actual_runtime["runtime"]["prompt_path"] == str(checkpoint / "prompt.py")
    assert actual_runtime["training"] == runtime["training"]


def test_episode_worker_uses_the_model_bound_in_the_v5_contract(tmp_path, stage1):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    job = _episode_job(stage1)
    assert job["model"]["config"] == str(stage1[1])
    resolved = build_rlinf_config(
        job, config_path=tmp_path / "job.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    contract = resolved["contract"]
    assert contract["version"] == 5
    assert contract["model"] == resolved["model"]["config"]["model"]
    assert contract["model"]["rlt"]["sdpa_backend"] == "math"
    assert contract["model"]["generator_hidden_size"] == 8
    assert contract["model"]["action_dim"] == 16 and contract["actor"]["action_dim"] == 7
    assert contract["model"]["operators"] == yaml.safe_load(stage1[1].read_text())["model"]["operators"]
    head = contract["head_component"]
    assert head == resolved["actor"]["model"]["head_component"]
    assert head["actor_config"] == contract["actor"]
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(resolved)
    policy = worker.model_provider_func()
    assert [layer.out_features for layer in policy.actor.backbone if isinstance(layer, torch.nn.Linear)] == [16, 11]
    assert policy.actor.output_activation == "tanh"
    torch.testing.assert_close(policy.actor.action_std, torch.full((7,), 0.007))
    assert len(policy.q_head.qs) == 3 and policy.critic_input_projection is None


def test_historical_joint_receipt_adds_only_the_libero_head_in_memory(stage1):
    from tools.ci.pi05_rlt_upstream import online_config as joint_config

    feature, source = stage1
    declaration = yaml.safe_load(source.read_text())
    del declaration["model"]["rlt_head"]
    source.write_text(yaml.safe_dump(declaration))
    before = source.read_bytes()
    args = SimpleNamespace(libero_root=source.parent, libero_python=sys.executable, online_episodes=5000)
    job = joint_config(feature, args)
    resolved = episode_feature_contract(job)
    selected = deepcopy(job["model"]["config"])
    head = selected["model"].pop("rlt_head")
    assert selected == declaration
    assert head["actor"] == {"action_std": 0.002, "output_activation": "tanh"}
    assert resolved["head_component"]["critic_input_projection"] is None
    assert source.read_bytes() == before


@pytest.mark.parametrize("section,field,value", [
    ("rlt", "embed_dim", 16),
    ("operators", "mot_attention", {"numerics": "scaled_dot_product", "backend": "torch_sdpa"}),
])
def test_online_model_rejects_mismatched_stage1_representation_or_operators(stage1, section, field, value):
    source = stage1[1]
    declaration = yaml.safe_load(source.read_text())
    declaration["model"][section][field] = value
    source.write_text(yaml.safe_dump(declaration))
    with pytest.raises(ValueError, match="[Mm]ismatch|checkpoint-owned"):
        episode_feature_contract(_episode_job(stage1))


@pytest.mark.parametrize("recipe", ["smoke", "learning"])
def test_online_budget_and_heldout_states_follow_the_same_recipe(stage1, recipe):
    config = _episode_job(stage1, recipe=recipe)
    assert {"action_std", "output_activation", "critic_input_projection", "action_encoding"}.isdisjoint(
        config["algorithm"]
    )
    settings = RECIPES[recipe]
    assert config["env"]["mujoco"]["num_episodes"] == config["training"]["max_episodes"] == settings["episodes"]
    assert config["training"]["updates_per_episode"] == settings["updates_per_episode"]
    assert settings["updates_per_episode"] % config["training"]["critic_actor_ratio"] == 0
    assert config["training"]["replay_episodes"] >= settings["episodes"]
    assert config["training"]["replay_episodes"] == settings["episodes"] + settings["warmup_episodes"]
    assert 0 < settings["warmup_episodes"] <= settings["episodes"]
    assert 0 < settings["split_episode"] < settings["episodes"]
    assert settings["episodes"] <= settings["evaluation_offset"]
    assert settings["evaluation_offset"] + settings["evaluation_episodes"] <= settings["trials_per_task"]
    assert config["algorithm"]["q_weight"] > 0
    if recipe == "learning":
        assert settings["representation_steps"] == 256
        assert settings["episodes"] == 30 and settings["updates_per_episode"] == 64
        assert config["algorithm"]["reference_dropout_prob"] == 0
        assert config["algorithm"]["gamma"] == 0.995
        assert config["rollout"]["chunk_size"] == 5


def _accepted_sft(tmp_path):
    from safetensors.torch import save_file

    source = tmp_path / "sft"
    checkpoint = source / "full"
    checkpoint.mkdir(parents=True)
    save_file({"generator.weight": torch.tensor([0.125, 0.375])}, checkpoint / "model.safetensors")
    (checkpoint / "normalization.json").write_text(json.dumps({"action": {"q01": [-1], "q99": [1]}}))
    (checkpoint / "config.json").write_text(json.dumps({"prompt_path": "prompt.py"}))
    (checkpoint / "prompt.py").write_text('PROMPT = "Task: {instruction}"\n')
    for name in ("model", "runtime", "data"):
        (source / f"{name}.yaml").write_text(yaml.safe_dump({name: {"path": "/old-node/assets"}}))
    (source / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "action_horizon": 10,
                "datasets": [{"path": "/old-node/assets/train", "norm_stats_path": "/old-node/assets/stats.json"}],
            }
        )
    )
    settings = SFT_RECIPES["learning"]
    report = {
        "schema": REPORT_SCHEMA,
        "passed": True,
        "baseline": {"passed": True},
        "recipe": "learning",
        "recipe_settings": settings,
        "initialization": "random",
        "reference_checkpoint_sha256": "reviewed",
        "seed": SEED,
        "git_revision": "accepted-revision",
        "source_sha256": "accepted-source",
        "initializer_sha256": "random-initializer",
        "steps": settings["steps"],
        "split_step": settings["split_step"],
        "task_learning": {"proven": True},
        "trained_checkpoint_sha256": checkpoint_digest(checkpoint),
        "config_sha256": config_digests(source),
    }
    (source / "report.json").write_text(json.dumps(report))
    return source, report


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"passed": False}, "completed SFT"),
        ({"schema": "enactive.pi05-e2e.v1"}, "current receipt schema"),
        ({"recipe": "smoke"}, "requested RLT suite: recipe"),
        ({"initialization": "pretrained"}, "requested RLT suite: initialization"),
        ({"reference_checkpoint_sha256": "unreviewed"}, "reference_checkpoint_sha256"),
        ({"task_learning": {"proven": False}}, "random SFT"),
        ({"steps": 4}, "requested RLT suite: steps"),
        ({"recipe_settings": {"steps": 2048}}, "requested RLT suite: recipe_settings"),
        ({"config_sha256": {}}, "training configurations"),
    ],
)
def test_rlt_rejects_unproven_or_mismatched_sft_before_starting_work(tmp_path, changes, message):
    source, report = _accepted_sft(tmp_path)
    (source / "report.json").write_text(json.dumps({**report, **changes}))
    args = SimpleNamespace(
        sft_output=source,
        output=tmp_path / "rlt",
        recipe="learning",
        initialization="random",
        checkpoint_sha256="reviewed",
        record_baseline=None,
    )
    with pytest.raises(ValueError, match=message):
        run(args)
    assert not args.output.exists()


@pytest.mark.parametrize("mutation", ["weights", "normalization", "prompt", "missing_digest"])
def test_sft_task_learning_receipt_is_bound_to_the_actual_weights_and_input_contract(tmp_path, monkeypatch, mutation):
    from safetensors.torch import save_file

    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    source, receipt = _accepted_sft(tmp_path)
    checkpoint = source / "full"
    if mutation == "weights":
        save_file({"generator.weight": torch.tensor([0.125, 0.5])}, checkpoint / "model.safetensors")
    elif mutation == "normalization":
        (checkpoint / "normalization.json").write_text(json.dumps({"action": {"q01": [-2], "q99": [2]}}))
    elif mutation == "prompt":
        (checkpoint / "prompt.py").write_text('PROMPT = "Task: {instruction}, State: {state}"\n')
    else:
        del receipt["trained_checkpoint_sha256"]
    (source / "report.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="checkpoint differs from the artifact"):
        verify_sft_output(source, recipe="learning", initialization="random", checkpoint_sha256="reviewed")


def test_accepted_sft_is_reusable_after_removing_its_original_machine_directory(tmp_path):
    source, receipt = _accepted_sft(tmp_path)
    relocated = tmp_path / "another-runner/accepted-sft"
    shutil.copytree(source, relocated)
    shutil.rmtree(source)
    assert (
        verify_sft_output(relocated, recipe="learning", initialization="random", checkpoint_sha256="reviewed")
        == receipt
    )
    (relocated / "data.yaml").write_text("action_horizon: 5\n")
    with pytest.raises(ValueError, match="training configurations"):
        verify_sft_output(relocated, recipe="learning", initialization="random", checkpoint_sha256="reviewed")


def test_sft_calibration_result_cannot_enter_a_regular_rlt_ci(tmp_path):
    source, receipt = _accepted_sft(tmp_path)
    receipt["baseline"] = {"recorded": "/old-node/candidate-baseline.json", "verified": False}
    (source / "report.json").write_text(json.dumps(receipt))
    expected = {"recipe": "learning", "initialization": "random", "checkpoint_sha256": "reviewed"}
    with pytest.raises(ValueError, match="reviewed baseline"):
        verify_sft_output(source, **expected)
    assert verify_sft_output(source, **expected, allow_calibration=True) == receipt


@pytest.mark.parametrize("cached", [False, True])
def test_rlt_recreates_assets_on_the_new_runner_without_changing_the_accepted_source(tmp_path, monkeypatch, cached):
    import tools.ci.pi05_rlt_e2e as runner
    import tools.ci.pi05_e2e_assets as assets_module

    source, receipt = _accepted_sft(tmp_path)
    source_assets = {
        "dataset": "libero",
        "dataset_revision": "fixed",
        "libero_revision": "fixed-sdk",
        "suite": "libero_spatial",
        "task_id": 0,
        "files": {"episode.parquet": {"sha256": "fixed"}},
        "splits": {"train": {"root": "/old-node/train", "episode_ids": [1], "frames": 85}},
    }
    receipt["assets"] = source_assets
    (source / "report.json").write_text(json.dumps(receipt))
    relocated = tmp_path / "another-runner/accepted-sft"
    shutil.copytree(source, relocated)
    shutil.rmtree(source)
    before = {path.relative_to(relocated): path.read_bytes() for path in relocated.rglob("*") if path.is_file()}
    output = tmp_path / "another-runner/rlt"
    assets_root = tmp_path / "verified-cache" if cached else output / "assets"
    assets = deepcopy(source_assets)
    assets["splits"]["train"]["root"] = str(assets_root / "train")

    def prepare_assets(root, **kwargs):
        assert root == assets_root
        return assets

    class RepresentationReady(Exception):
        pass

    def subprocess_run(command, **kwargs):
        stage = kwargs["stdout"].name.rsplit("/", 1)[-1]
        if stage == "learning-contract.log":
            (output / "learning-contract.xml").write_text('<testsuites><testsuite tests="1"/></testsuites>')
        if stage == "train-representation.log":
            model = yaml.safe_load((output / "model.yaml").read_text())
            data = yaml.safe_load((output / "data.yaml").read_text())
            assert "model_name_or_path" not in model["model"]
            assert command[command.index("--init") + 1] == str(relocated / "full")
            assert data["datasets"][0]["path"] == str(assets_root / "train")
            assert data["datasets"][0]["norm_stats_path"] == str(assets_root / "train/meta/openpi_norm_stats.json")
            raise RepresentationReady
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(assets_module, "prepare_learning_assets", prepare_assets)
    monkeypatch.setattr(assets_module, "verify_libero_environment", lambda *args: {})
    monkeypatch.setattr(runner, "source_digest", lambda: "new-runner-source")
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: f"fixture-{name}")
    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)
    args = SimpleNamespace(
        sft_output=relocated,
        output=output,
        recipe="learning",
        initialization="random",
        checkpoint_sha256="reviewed",
        require_task_learning=False,
        assets=assets_root if cached else None,
        record_baseline=tmp_path / "candidate-baseline.json",
        libero_root=tmp_path,
        libero_python=tmp_path,
    )
    with pytest.raises(RepresentationReady):
        run(args)
    assert {path.relative_to(relocated): path.read_bytes() for path in relocated.rglob("*") if path.is_file()} == before
    report = json.loads((output / "report.json").read_text())
    assert report["sft_provenance"]["source_sha256"] == "accepted-source"
    assert report["sft_provenance"]["trained_checkpoint_sha256"] == receipt["trained_checkpoint_sha256"]
    assert report["source_sha256"] == "new-runner-source"
    assert [stage["name"] for stage in report["stages"]] == [
        "learning-contract",
        "validate-sft",
        "train-representation",
    ]


@pytest.mark.parametrize("corrupt", [False, True])
def test_rlt_runs_offline_with_a_revalidated_cache_and_rejects_changed_bytes(tmp_path, monkeypatch, corrupt):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tools.ci.pi05_rlt_e2e as runner
    import tools.ci.pi05_e2e_assets as assets_module

    cache = tmp_path / "offline-cache"
    raw = cache / "source"
    (raw / "meta").mkdir(parents=True)
    metadata = []
    for selection in assets_module.SPLITS.values():
        episode, frames = selection["episode_index"], selection["frames"]
        metadata.append({"episode_index": episode, "length": frames, "tasks": [assets_module.TASK]})
        path = assets_module._episode_path(raw, episode)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {"episode_index": [episode] * frames, "frame_index": list(range(frames)), "task_index": [34] * frames}
            ),
            path,
        )
    (raw / "meta/episodes.jsonl").write_text("\n".join(json.dumps(row) for row in metadata))
    (raw / "meta/openpi_norm_stats.json").write_text("{}")
    (raw / "paligemma_tokenizer.model").write_bytes(b"fixture tokenizer")
    hashes = {path.relative_to(raw).as_posix(): assets_module.sha256(path) for path in raw.rglob("*") if path.is_file()}
    monkeypatch.setattr(assets_module, "FILE_HASHES", hashes)
    monkeypatch.setattr(assets_module, "_download_file", lambda *args: pytest.fail("Offline RLT attempted a download"))
    assets = assets_module.prepare_assets(cache)
    source, receipt = _accepted_sft(tmp_path)
    receipt.update(recipe="smoke", recipe_settings=SFT_RECIPES["smoke"], steps=4, split_step=2, assets=assets)
    (source / "report.json").write_text(json.dumps(receipt))
    if corrupt:
        (raw / "meta/openpi_norm_stats.json").write_text('{"tampered": true}')

    output = tmp_path / "rlt"

    class RepresentationReady(Exception):
        pass

    def subprocess_run(command, **kwargs):
        if "--junitxml" in command:
            (output / "learning-contract.xml").write_text('<testsuites><testsuite tests="1"/></testsuites>')
        if "tools.ci.pi05_e2e_training" in command:
            data = yaml.safe_load((output / "data.yaml").read_text())
            assert data["datasets"][0]["path"] == str(cache / "train")
            assert data["datasets"][0]["norm_stats_path"] == str(cache / "train/meta/openpi_norm_stats.json")
            assert not (output / "assets").exists()
            raise RepresentationReady
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(assets_module, "verify_libero_environment", lambda *args: {})
    monkeypatch.setattr(runner, "source_digest", lambda: "offline-runner-source")
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: f"fixture-{name}")
    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)
    args = SimpleNamespace(
        sft_output=source,
        output=output,
        recipe="smoke",
        initialization="random",
        checkpoint_sha256="reviewed",
        require_task_learning=False,
        assets=cache,
        record_baseline=tmp_path / "candidate-baseline.json",
        libero_root=tmp_path,
        libero_python=tmp_path,
    )
    if corrupt:
        with pytest.raises(ValueError, match="Pinned asset checksum mismatch"):
            run(args)
        assert not (output / "data.yaml").exists()
    else:
        with pytest.raises(RepresentationReady):
            run(args)
        report = json.loads((output / "report.json").read_text())
        assert report["assets"]["splits"]["train"]["root"] == str(cache / "train")
        assert report["assets"]["files"] == assets["files"]


@pytest.mark.parametrize("change", [None, "dataset_revision", "source", "selection", "normalization"])
def test_relocated_assets_require_the_original_bytes_and_selections(change):
    source = {
        "dataset": "libero",
        "dataset_revision": "fixed",
        "libero_revision": "fixed-sdk",
        "suite": "libero_spatial",
        "task_id": 0,
        "files": {"episode.parquet": {"sha256": "fixed"}},
        "splits": {"train": {"root": "/retired-machine/train", "episode_ids": [1, 2], "frames": 85}},
        "normalization": {"path": "/retired-machine/stats.json", "sha256": "train-only"},
    }
    assets = deepcopy(source)
    assets["splits"]["train"]["root"] = "/current-machine/train"
    assets["normalization"]["path"] = "/current-machine/stats.json"
    if change == "dataset_revision":
        assets[change] = "different"
    elif change == "source":
        assets["files"]["episode.parquet"]["sha256"] = "changed"
    elif change == "selection":
        assets["splits"]["train"]["episode_ids"] = [3, 4]
    elif change == "normalization":
        assets["normalization"]["sha256"] = "includes-holdout"
    if change is None:
        verify_sft_assets(source, assets)
    else:
        with pytest.raises(ValueError, match="Recreated SFT assets differ"):
            verify_sft_assets(source, assets)
