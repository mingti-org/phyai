"""BC+MC demonstration returns and the offline training entry point."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, write_feature_cache
from enactive.training.rl.common.rlt_returns import complete_demonstration_returns


def _feature_model(checkpoint):
    repo = Path(__file__).resolve().parents[2]
    preset = yaml.safe_load((repo / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml").read_text())
    saved = json.loads((checkpoint / "config.json").read_text())
    return {"model": {**{key: saved[key] for key in ("model_type", "generator_core", "operators", "rlt")},
                      "rlt_head": preset["model"]["rlt_head"]}}


def _write_feature_model(checkpoint, path):
    path.write_text(yaml.safe_dump(_feature_model(checkpoint)))
    return path


def test_pi05_rlt_full_model_matches_serialized_stage1_configuration(tmp_path):
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.training.rl.rlt_bc_mc_config import load_bc_mc_training
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    repo = Path(__file__).resolve().parents[2]
    stage1_path = repo / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_gelu_tanh.yaml"
    model_path = repo / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
    stage1_yaml = yaml.safe_load(stage1_path.read_text())["model"]
    assert "rlt_head" not in stage1_yaml
    selected = normalize_rlt_policy_model(yaml.safe_load(model_path.read_text()))
    construction = {key: value for key, value in selected.items() if key != "rlt_head"}
    construction["vlm_config"] = {"vl_config": construction.pop("understander_architecture")}
    construction["dit_config"] = {"generator_cfg": {
        field: construction.pop(field) for field in ("generator_hidden_size", "generator_intermediate_size")
    }}
    construction["rlt"] = {**selected["rlt"], "input_dim": selected["understander_architecture"]["text_config"]["hidden_size"]}
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    saved = json.loads((checkpoint / "config.json").read_text())
    config = ActionFlowConfig(**construction, action_horizon=50, use_absolute_trajectory=True,
                              prompt_path=saved["prompt_path"])
    assert config.rlt_head is None
    (checkpoint / "config.json").write_text(json.dumps(config.to_dict()))
    data = yaml.safe_load((repo / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
    metadata_path = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_path.write_text(json.dumps(metadata))
    loaded = load_bc_mc_training(repo / "scripts/configs/runtime/rlt__offline_actor_critic.yaml",
                                model_path=model_path, init=checkpoint,
                                features=tmp_path / "cache", output_dir=tmp_path / "fit")
    assert loaded.model == selected
    assert loaded.expected_cache["input_contract"]["z_dim"] == 2048
    assert loaded.expected_cache["input_contract"]["action_dim"] == 14
    assert not (tmp_path / "fit").exists()
    with pytest.raises(ValueError, match="rlt_head"):
        load_bc_mc_training(repo / "scripts/configs/runtime/rlt__offline_actor_critic.yaml",
                            model_path=stage1_path, init=checkpoint,
                            features=tmp_path / "cache", output_dir=tmp_path / "fit")


@pytest.mark.parametrize("field,value", [
    ("understander_backend", "paligemma"),
    ("understander_architecture", {"text_config": {"hidden_size": 2048}}),
    ("generator_hidden_size", 1024),
    ("rlt", {"embed_dim": 16}),
    ("operators", {"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}}),
])
def test_offline_fit_rejects_a_different_frozen_model_before_opening_features(tmp_path, field, value):
    from enactive.core.checkpoint.training_init import validate_frozen_training_model
    from enactive.training.rl.rlt_bc_mc_config import load_bc_mc_training, validate_offline_actor_critic_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    model = _feature_model(checkpoint)
    canonical = validate_offline_actor_critic_model(model)
    assert validate_frozen_training_model(checkpoint, canonical, trainable_components=("rlt_head",)) == str(checkpoint)
    model["model"][field] = value
    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump(model))
    runtime = Path(__file__).resolve().parents[2] / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
    with pytest.raises(ValueError, match="mismatch|checkpoint-owned"):
        load_bc_mc_training(runtime, model_path=model_path, init=checkpoint,
                            features=tmp_path / "missing-cache", output_dir=tmp_path / "fit")
    assert not (tmp_path / "fit").exists()


def test_returns_discount_actual_steps_and_stop_at_the_demonstration_end():
    rewards = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mask = torch.tensor([[True, True], [True, False], [True, True]])
    terminal = torch.tensor([False, True, True])
    result = complete_demonstration_returns(rewards, mask, terminal, ["a", "a", "b"], [10, 12, 30], 0.9)
    torch.testing.assert_close(result[:, 0], torch.tensor([0.81, 1.0, 0.9]))
    with pytest.raises(ValueError, match="gaps"):
        complete_demonstration_returns(rewards, mask, terminal, ["a", "a", "b"], [10, 13, 30], 0.9)
    with pytest.raises(ValueError, match="terminate"):
        complete_demonstration_returns(rewards, mask, terminal & False, ["a", "a", "b"], [10, 12, 30], 0.9)


@pytest.fixture
def demo_cache(tmp_path):
    root = tmp_path / "features"
    actor = {
        "z_dim": 4, "proprio_dim": 2, "action_dim": 2, "chunk_size": 2,
        "action_std": [0.002, 0.002], "action_encoding": {
            "version": "chunk_anchor_v1", "delta_mask": [True, False],
            "scale": [0.3, 0.1], "center": [0.0, 0.0],
            "source_to_robot_scale": [1.0, 1.0], "source_to_robot_offset": [0.0, 0.0],
        },
    }
    rows = [{
        "episode_id": "demo", "frame_index": 10 + 2 * i,
        "obs": {"z_rl": torch.zeros(4), "proprio": torch.zeros(2), "ref_chunk": torch.zeros(2, 2)},
        "valid_mask": torch.tensor([True, i == 0]),
        "demonstration": {
            "actions": torch.tensor([[0.6, 0.2], [0.0, 0.0]]),
            "rewards": torch.tensor([float(i), 0.0]), "terminal": bool(i),
        },
    } for i in range(2)]
    write_feature_cache(
        rows, root, actor_config=actor, feature={"version": FEATURE_IDENTITY_VERSION, "fixture": True}, reference_horizon=2,
        source={"demonstration_annotations_sha256": "fixture"},
    )
    return root


def test_actor_bc_is_unclipped_and_critic_only_step_has_no_actor_gradient(demo_cache):
    pytest.importorskip("rlinf")
    from torch.utils.data import default_collate

    from enactive.training.rl.policies.rlt import RLTActorCritic
    from enactive.training.rl.rlt_bc_mc import BCMonteCarloModel, DemonstrationDataset

    dataset = DemonstrationDataset(demo_cache, gamma=0.9)
    policy = RLTActorCritic(dataset.features.manifest["actor_config"], critic_mask_execution=True)
    torch.nn.init.zeros_(policy.actor.actor_mean.weight)
    torch.nn.init.zeros_(policy.actor.actor_mean.bias)
    model = BCMonteCarloModel(policy, bc_weight=5, reference_dropout=0, critic_actor_ratio=2)
    batch = default_collate([dataset[1]])
    batch["returns"].requires_grad_(True)
    result = model(**batch)
    torch.testing.assert_close(result["bc_mse"], torch.tensor(4.0))
    result["loss_action"].backward()
    assert all(parameter.grad is None for parameter in policy.q_head.parameters())
    model.zero_grad(set_to_none=True)
    model(**batch, update_step=1)["loss"].backward()
    assert all(parameter.grad is None for parameter in policy.actor.parameters())
    assert any(parameter.grad is not None for parameter in policy.q_head.parameters())
    assert batch["returns"].grad is None
    assert "demonstration" not in RLTFeatureDataset(demo_cache)[0]


def test_bc_mc_cli_trains_and_writes_an_experiment_component(tmp_path, demo_cache):
    pytest.importorskip("rlinf")
    from cli.app import run

    output = tmp_path / "run"
    recipe = tmp_path / "bc-mc.yaml"
    recipe.write_text(yaml.safe_dump({
        "features": str(demo_cache), "output_dir": str(output),
        "training": {"use_cpu": True, "max_steps": 2, "per_device_train_batch_size": 1},
    }))
    command = ["train", "--config", str(recipe)]
    assert run(["train", "bc-mc", "train", str(recipe), "--dry-run"]) == 0
    assert run(command) == 0
    manifest = json.loads((output / "model" / "component_manifest.json").read_text())
    assert manifest["schema"] == "enactive_rlt_bc_mc_experiment"
    assert manifest["result"]["critic_updates"] == 2 and manifest["result"]["actor_updates"] == 1
    assert manifest["chunks"] == 2
    assert (output / "model" / "model.safetensors").is_file()
    assert run(command) != 0


def test_component_fit_reuses_features_but_constructs_and_reloads_the_selected_model(tmp_path):
    pytest.importorskip("rlinf")
    from copy import deepcopy

    from enactive.modeling.models.common.component_factory import build_component
    from enactive.modeling.components.rlt.config import bind_rlt_actor_critic_inputs, normalize_rlt_policy_model
    from enactive.modeling.models.common.rlt_initialization import digest_payload, load_actor_critic_component
    from enactive.training.rl.common.rlt_feature_contract import joint_feature_contract
    from enactive.training.rl.rlt_bc_mc import BCMonteCarloModel, train_bc_monte_carlo
    from enactive.training.rl.rlt_bc_mc_config import _expected_cache, feature_input_contract
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    repo = Path(__file__).resolve().parents[2]
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    config_path = checkpoint / "config.json"
    frozen = json.loads(config_path.read_text())
    frozen["rlt"]["sdpa_backend"] = "math"
    config_path.write_text(json.dumps(frozen))
    metadata_file = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_file.read_text())
    data = yaml.safe_load((repo / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_file.write_text(json.dumps(metadata))
    summary = joint_feature_contract(checkpoint, {
        "chunk_size": 2, "compute_precision": "fp32", "parameter_precision": "fp32",
        "output_activation": "tanh", "action_std": 0.002,
    }, coordinates=data["joint_action_coordinates"])
    cache_contract = _expected_cache(checkpoint, summary, summary["action_std"])
    cache, runtime_path, model_path = tmp_path / "cache", tmp_path / "runtime.yaml", tmp_path / "model.yaml"
    row = {
        "episode_id": "demo", "frame_index": 0,
        "obs": {"z_rl": torch.zeros(summary["z_dim"]), "proprio": torch.zeros(14), "ref_chunk": torch.zeros(50, 14)},
        "valid_mask": torch.ones(2, dtype=torch.bool),
        "demonstration": {"actions": torch.zeros(2, 14), "rewards": torch.tensor([0., 1.]), "terminal": True},
    }
    write_feature_cache([row], cache, **cache_contract, source={
        "demonstration_annotations_sha256": "fixture", "critic_input_projection": None,
        "joint_action_coordinates": data["joint_action_coordinates"],
    })
    cache_bytes = (cache / "features.json").read_bytes()
    runtime = yaml.safe_load((repo / "scripts/configs/runtime/rlt__offline_actor_critic.yaml").read_text())
    runtime["runtime"].update(device="cpu", chunk_size=2, feature_compute_precision="fp32", feature_parameter_precision="fp32")
    runtime["runtime"]["objectives"]["behavior_cloning"].pop("weight_schedule")
    runtime["runtime"]["objectives"]["behavior_cloning"]["reference_dropout_prob"] = 0.
    runtime["training"].update(use_cpu=True, max_steps=1, per_device_train_batch_size=1)
    selected = _feature_model(checkpoint)
    del selected["model"]["rlt"]["sdpa_backend"]
    selected["model"]["rlt_head"]["actor"]["hidden_dims"] = [16, 8]
    selected["model"]["rlt_head"]["critic"].update(hidden_dims=[12, 6], num_q_heads=3)
    models, contracts = [], []
    for variant in range(3):
        current = deepcopy(selected)
        if variant == 1:
            current["model"]["rlt"]["sdpa_backend"] = "math"
        if variant == 2:
            current["model"]["rlt_head"]["actor"].update(hidden_dims=[10], output_activation="tanh", action_std=0.03)
            current["model"]["rlt_head"]["critic"].update(hidden_dims=[9], num_q_heads=1, input_projection=None)
        if variant:
            runtime["runtime"]["objectives"]["behavior_cloning"]["weight"] = 2.
            runtime["runtime"]["objectives"]["monte_carlo_return"].update(weight=0.5, gamma=0.8)
            runtime["training"]["critic_actor_ratio"] = 1
        model_path.write_text(yaml.safe_dump(current))
        runtime_path.write_text(yaml.safe_dump(runtime))
        result = train_bc_monte_carlo(
            runtime_path, model_path=model_path, init=checkpoint, features=cache, output_dir=tmp_path / f"fit-{variant}",
        )
        component = Path(result["component"])
        restored = load_actor_critic_component(component)
        contract = json.loads((component / "component_manifest.json").read_text())
        assert contract["model"]["rlt"]["sdpa_backend"] == "math"
        assert contract["model"] == normalize_rlt_policy_model(current, checkpoint_rlt=frozen["rlt"])
        assert contract["version"] == 2 and contract["trainable_component"] == "rlt_head"
        assert contract["input_contract"] == feature_input_contract(cache_contract["actor_config"])
        assert "actor_config" not in contract and "critic_config" not in contract
        fresh = build_component(bind_rlt_actor_critic_inputs(contract["model"]["rlt_head"], contract["input_contract"]))
        fresh.load_state_dict(restored.state_dict(), strict=True)
        observations = {key: value[None] for key, value in row["obs"].items()}
        torch.testing.assert_close(fresh.actor(observations), restored.actor(observations), rtol=0, atol=0)
        torch.testing.assert_close(fresh.q_values(observations, row["demonstration"]["actions"][None]),
                                   restored.q_values(observations, row["demonstration"]["actions"][None]), rtol=0, atol=0)
        models.append(restored)
        contracts.append(contract)
    selected["model"]["rlt"]["sdpa_backend"] = "auto"
    model_path.write_text(yaml.safe_dump(selected))
    with pytest.raises(ValueError, match=r"frozen model\.rlt\.sdpa_backend"):
        train_bc_monte_carlo(runtime_path, model_path=model_path, init=checkpoint, features=cache,
                             output_dir=tmp_path / "rejected", dry_run=True)
    assert not (tmp_path / "rejected").exists()
    for field, value, message in (("version", 3, "versioned"), ("trainable_component", "actor", "rlt_head")):
        changed = {**contracts[0], field: value}
        changed.pop("digest")
        component = tmp_path / "fit-0/model"
        (component / "component_manifest.json").write_text(json.dumps({**changed, "digest": digest_payload(changed)}))
        with pytest.raises(ValueError, match=message):
            load_actor_critic_component(component)
    (tmp_path / "fit-0/model/component_manifest.json").write_text(json.dumps(contracts[0]))
    shapes = [{key: tuple(value.shape) for key, value in model.state_dict().items()} for model in models]
    assert shapes[0] == shapes[1] and shapes[1] != shapes[2]
    assert contracts[0]["model"] == contracts[1]["model"]
    assert contracts[0]["objective"] != contracts[1]["objective"]
    assert models[0].actor.output_activation == "identity" and models[2].actor.output_activation == "tanh"
    assert models[0].q_head.num_q_heads == 3 and models[2].q_head.num_q_heads == 1
    assert (cache / "features.json").read_bytes() == cache_bytes
    batch = {"obs": observations, "valid_mask": row["valid_mask"][None],
             "actions": row["demonstration"]["actions"][None], "returns": torch.ones(1, 1)}
    losses = [BCMonteCarloModel(models[0], bc_weight=1., mc_weight=weight, reference_dropout=0.,
                               critic_actor_ratio=1)(**batch) for weight in (1., 3.)]
    torch.testing.assert_close(losses[1]["loss_critic"], losses[0]["loss_critic"] * 3)
    torch.testing.assert_close(losses[1]["loss_action"], losses[0]["loss_action"])
    manifest_path = tmp_path / "fit-2/model/component_manifest.json"
    contract = contracts[2]
    contract["model"]["rlt_head"]["actor"]["action_std"] = 0.5
    contract.pop("digest")
    manifest_path.write_text(json.dumps({**contract, "digest": digest_payload(contract)}))
    with pytest.raises(ValueError, match="buffers differ"):
        load_actor_critic_component(manifest_path.parent)


class _FrozenFeatures(torch.nn.Module):
    def __init__(self, width, horizon):
        super().__init__()
        self.width, self.horizon = width, horizon
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(visual_memory=None)
        self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)

    def configure_policy_input_runtime(self, **kwargs):
        pass

    def extract_rl_observation(self, *, proprio_state, **kwargs):
        return {
            "z_rl": torch.zeros(1, self.width), "proprio": torch.as_tensor(proprio_state)[None],
            "ref_chunk": torch.zeros(1, self.horizon, len(proprio_state)),
        }


def _write_arx_bc_mc_source(root, *, action_names=None):
    from tools.ci.test_joint_position_trajectory import _write_v3_fixture

    _write_v3_fixture(root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["robot_type"] = "ARX_X5"
    info["features"]["action"]["names"] = action_names
    info["features"]["observation.state"]["names"] = action_names
    info_path.write_text(json.dumps(info))


@pytest.fixture
def demo_preparation(tmp_path, monkeypatch):
    from enactive.core.common.joint_action import openpi_bimanual_joint_delta_mask
    from enactive.modeling.models.common import registry
    from enactive.training.rl.config import load_rl_config
    from tools.ci.fixtures.rlt_model import tiny_rlt_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture
    from tools.ci.test_joint_position_trajectory import _config

    names = [f"{arm}.joint{joint}" for arm in ("left", "right") for joint in range(1, 8)]
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runtime"]["action_horizon"] = 10
    manifest_path.write_text(json.dumps(manifest))
    (checkpoint / "vla_metadata.json").write_text(json.dumps({"joint_position": {
        "robot_type": "ARX_X5", "modalities": {"state": {"joint_position": {
            "shape": [14], "absolute": True, "dimension_names": names,
        }}, "action": {"joint_position": {
            "shape": [14], "absolute": False, "representation": "chunk_anchor", "dimension_names": names,
            "delta_mask": list(openpi_bimanual_joint_delta_mask(14)),
        }}},
    }}))
    model = _FrozenFeatures(8, 10)
    monkeypatch.setattr(registry, "load_enactive_model", lambda *args, **kwargs: model)
    dataset = tmp_path / "dataset"
    _write_arx_bc_mc_source(dataset, action_names=names)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump(_config(dataset)))
    recipe = tmp_path / "recipe.yaml"
    repo = Path(__file__).resolve().parents[2]
    source = load_rl_config(repo / "scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml")
    source["model"].update(config=tiny_rlt_model(), model_path=str(checkpoint),
                           compute_precision="fp32", parameter_precision="fp32")
    source["rollout"]["chunk_size"] = 2
    recipe.write_text(yaml.safe_dump(source))
    annotations = tmp_path / "intervals.json"
    annotations.write_text(json.dumps({"episodes": [
        {"source_index": 0, "episode_index": 0, "start_frame": 1, "end_frame": 1, "outcome": "success"},
    ]}))
    output = tmp_path / "features"
    return SimpleNamespace(dataset=dataset, data=data, recipe=recipe, annotations=annotations, output=output,
                           model=model, action_names=names, checkpoint=checkpoint)


def test_legacy_prepare_fit_and_draft_resolve_model_in_selected_repo(demo_preparation, tmp_path, monkeypatch):
    from cli.app import run
    from enactive.core.config.training_drafts import validate_training_draft

    repo = tmp_path / "checkout"
    (repo / "enactive").mkdir(parents=True)
    (repo / "pyproject.toml").touch()
    presets = repo / "cli/presets"
    presets.mkdir(parents=True)
    jobs = repo / "jobs"
    jobs.mkdir()
    source = yaml.safe_load(demo_preparation.recipe.read_text())
    (repo / "model.yaml").write_text(yaml.safe_dump(source["model"]["config"]))
    (presets / "models.yaml").write_text("entries: {full: model.yaml}\naliases: {checkout-only: full}\n")
    source["model"]["config"] = "checkout-only"
    (jobs / "online.yaml").write_text(yaml.safe_dump(source))
    legacy = {"rl_config": "online.yaml", "features": "cache", "output_dir": "fit",
              "prepare": {"data": str(demo_preparation.data), "annotations": str(demo_preparation.annotations)}}
    legacy_path = jobs / "offline.yaml"
    legacy_path.write_text(yaml.safe_dump(legacy))
    monkeypatch.chdir(tmp_path)
    command = ["--repo", str(repo), "train"]
    assert run([*command, "prepare", "--config", "jobs/online.yaml", "--data", str(demo_preparation.data),
                "--output", str(tmp_path / "preview"), "--dry-run"]) == 0
    validate_training_draft("offline_actor_critic", legacy, source_path=legacy_path,
                            destination_dir=repo / "exports", repo=repo)
    assert run([*command, "prepare", "--config", "jobs/offline.yaml"]) == 0
    assert len(RLTFeatureDataset(jobs / "cache", demonstrations=True)) == 1
    assert run([*command, "--config", "jobs/offline.yaml", "--dry-run"]) == 0
    assert not (jobs / "fit").exists()


def test_episode_cache_carries_model_actor_widths_into_imitation_initialization(demo_preparation, tmp_path):
    from safetensors import safe_open
    from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from enactive.training.rl.rlt_initialization import train_actor_initialization
    from tools.ci.test_rlt_offline_initialization import thresholds

    job = demo_preparation
    source = yaml.safe_load(job.recipe.read_text())
    source["model"]["config"]["model"]["rlt_head"]["actor"].update(hidden_dims=[13, 7], action_std=0.017)
    job.recipe.write_text(yaml.safe_dump(source))
    prepared = prepare_features(job.recipe, job.data, job.output)
    imitation = tmp_path / "imitation.yaml"
    imitation.write_text(yaml.safe_dump({
        "features": str(job.output), "output_dir": str(tmp_path / "imitation"), "input_normalization": False,
        "validation_episodes": [prepared["episode_ids"][1]], "validation": thresholds(),
        "training": {"use_cpu": True, "max_steps": 1, "per_device_train_batch_size": 1},
    }))
    component = Path(train_actor_initialization(imitation)["component"])
    actor = validate_actor_initialization(component, require_validated=False)["actor_config"]
    assert actor["hidden_dims"] == [13, 7] and actor["action_std"] == [0.017] * 14
    with safe_open(str(component / "actor.safetensors"), framework="pt") as weights:
        assert weights.get_slice("backbone.2.weight").get_shape() == [7, 13]


@pytest.mark.parametrize("representation", ["absolute_target", "chunk_anchor"])
def test_bc_mc_prepare_reads_only_reviewed_physical_actions(demo_preparation, representation):
    from cli.app import run
    import pyarrow as pa
    import pyarrow.parquet as pq

    job = demo_preparation
    config = yaml.safe_load(job.data.read_text())
    config["trajectory_representation"] = representation
    job.data.write_text(yaml.safe_dump(config))
    path = job.dataset / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[2]["frame_index"] = 100
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert run(["train", "bc-mc", "prepare", str(job.recipe), "--data", str(job.data),
                "--annotations", str(job.annotations), "--output", str(job.output)]) == 0
    prepared = RLTFeatureDataset(job.output, demonstrations=True)
    assert len(prepared) == 1 and prepared.entries[0]["frame_index"] == 1
    torch.testing.assert_close(prepared[0]["demonstration"]["actions"][0], torch.arange(10, 24).float())
    assert prepared[0]["valid_mask"].tolist() == [True, False]
    assert prepared[0]["demonstration"]["rewards"].tolist() == [1.0, 0.0]
    assert prepared.manifest["source"]["critic_input_projection"] is None


@pytest.mark.parametrize("mismatch", ["robot_type", "action_order", "delta_action_mask"])
def test_bc_mc_prepare_checks_every_reviewed_source_before_extraction(demo_preparation, monkeypatch, mismatch):
    from enactive.training.rl.common.rlt_offline_data import prepare_features

    job = demo_preparation
    second = job.dataset.with_name("second")
    names = job.action_names[::-1] if mismatch == "action_order" else job.action_names
    _write_arx_bc_mc_source(second, action_names=names)
    config = yaml.safe_load(job.data.read_text())
    second_source = {**config["datasets"][0], "path": str(second)}
    config["datasets"].append(second_source)
    if mismatch == "robot_type":
        path = second / "meta/info.json"
        info = json.loads(path.read_text())
        info["robot_type"] = "other_bimanual"
        path.write_text(json.dumps(info))
    elif mismatch == "delta_action_mask":
        second_source["delta_action_mask"] = [True] * 14
    job.data.write_text(yaml.safe_dump(config))
    review = json.loads(job.annotations.read_text())
    review["episodes"].append({**review["episodes"][0], "source_index": 1})
    job.annotations.write_text(json.dumps(review))

    def extract(**kwargs):
        pytest.fail("The frozen model ran before all source contracts were checked")

    monkeypatch.setattr(job.model, "extract_rl_observation", extract)
    with pytest.raises(ValueError, match=r"source 1 .*differs from the checkpoint"):
        prepare_features(job.recipe, job.data, job.output, demonstration_annotations=job.annotations)
    assert not job.output.exists()


@pytest.mark.parametrize("names, error", [
    (None, "chunk_anchor axis 0 requires matching named state/action axes"),
    ([f"axis{index}_m" for index in range(14)], "unit"),
])
def test_bc_mc_prepare_rejects_unverifiable_arx_axis_contract(demo_preparation, names, error):
    from enactive.training.rl.common.rlt_offline_data import prepare_features

    job = demo_preparation
    info_path = job.dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    for field in ("action", "observation.state"):
        info["features"][field]["names"] = names
    info_path.write_text(json.dumps(info))
    metadata_path = job.checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    for modality in ("action", "state"):
        metadata["joint_position"]["modalities"][modality]["joint_position"]["dimension_names"] = names
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match=error):
        prepare_features(job.recipe, job.data, job.output, demonstration_annotations=job.annotations)
    assert not job.output.exists()


@pytest.mark.parametrize("column", ["episode_index", "frame_index"])
def test_bc_mc_prepare_rejects_misaligned_action_between_anchors(demo_preparation, column):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from enactive.training.rl.common.rlt_offline_data import prepare_features

    job = demo_preparation
    review = json.loads(job.annotations.read_text())
    review["episodes"][0].update(start_frame=0, end_frame=2)
    job.annotations.write_text(json.dumps(review))
    path = job.dataset / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1][column] = 2
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="Annotated action row mismatch at episode 0 frame 1"):
        prepare_features(job.recipe, job.data, job.output, demonstration_annotations=job.annotations)
    assert not job.output.exists()


def test_legacy_offline_job_editor_validation_and_save_as(tmp_path, monkeypatch):
    from copy import deepcopy
    from enactive.training.rl.rlt_bc_mc_config import resolve_bc_mc_paths, validate_bc_mc_config

    repo = Path(__file__).resolve().parents[2]
    path = tmp_path / "original" / "legacy.yaml"
    monkeypatch.delenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", raising=False)
    monkeypatch.delenv("ANNOTATION_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    job = {
        "rl_config": str(repo / "scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml"),
        "features": "features",
        "output_dir": "fit",
        "prepare": {
            "data": str(repo / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml"),
            "annotations": "${ANNOTATION_ROOT}/reviewed.json",
        },
        "training": {"max_steps": 20000},
    }
    original = deepcopy(job)
    summary = validate_bc_mc_config(job, source_path=path)
    assert summary["algorithm"]["bc_weight"] == 30.6
    assert Path(summary["prepare"]["data"]).is_file()
    assert Path(summary["features"]) == path.parent / "features"
    with pytest.raises(ValueError, match=r"prepare\.annotations.*before saving"):
        resolve_bc_mc_paths(job, source_path=path)
    monkeypatch.setenv("ANNOTATION_ROOT", "relative-reviews")
    saved = resolve_bc_mc_paths(job, source_path=path)
    assert Path(saved["prepare"]["annotations"]) == (path.parent / "relative-reviews/reviewed.json").resolve()
    assert job == original and "seed" not in saved["training"]
    moved = tmp_path / "nested/copy.yaml"
    summary = validate_bc_mc_config(job, source_path=path)
    monkeypatch.setenv("ANNOTATION_ROOT", "other-reviews")
    assert validate_bc_mc_config(saved, source_path=moved) == summary
    assert not moved.parent.exists()
    for bad in ({"training": {"actor_lr": 1}}, {"objective": {"gamma": 1}}, {"actor_config": {}},
                {"critic_input_projection": None}, {"prepare": {"stride": 1}}, {"training": {"seed": True}},
                {"output_dir": job["features"]}):
        with pytest.raises(ValueError):
            validate_bc_mc_config({**job, **bad}, source_path=path)


def test_runtime_preset_matches_legacy_paper_fit_contract(tmp_path, monkeypatch):
    from enactive.training.rl.config import load_rl_config
    from enactive.training.rl.rlt_bc_mc_config import (
        feature_input_contract, load_bc_mc_training, resolve_bc_mc_paths, validate_bc_mc_config,
    )
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    root = Path(__file__).resolve().parents[2]
    runtime = root / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    metadata_path = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    data = yaml.safe_load((root / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    model_path = _write_feature_model(checkpoint, tmp_path / "model.yaml")
    source = load_rl_config(root / "scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml")
    source["model"]["config"] = model_path.name
    source_path = tmp_path / "online.yaml"
    source_path.write_text(yaml.safe_dump(source))
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(yaml.safe_dump({
        "rl_config": source_path.name,
        "features": "features", "output_dir": "fit",
    }))
    expected = load_bc_mc_training(legacy)
    current = load_bc_mc_training(
        runtime, model_path=model_path,
        init=checkpoint, features=expected.features, output_dir=expected.output,
    )
    config = yaml.safe_load(runtime.read_text())
    saved_runtime = tmp_path / "saved.yaml"
    saved_runtime.write_text(yaml.safe_dump({"training": config["training"], "runtime": {"bc_mc": {
        "device": "cuda", "feature_compute_precision": "bf16", "feature_parameter_precision": "bf16",
        "chunk_size": 25, "action_std": 0.002, "output_activation": "identity", "gamma": 0.99,
        "critic_input_projection": {"z_dim": 128, "action_dim": 128, "proprio_dim": 32},
        "bc_weight": 30.6, "reference_dropout_prob": 0.5,
        "actor_weight_schedule": {"enable": True, "update_unit": "critic_updates", "warmup_updates": 3000,
                                  "ramp_updates": 8000, "online_bc_weight": 12.25},
    }}}))
    saved = load_bc_mc_training(saved_runtime, init=checkpoint, features=expected.features, output_dir=expected.output)
    assert saved.model is None
    assert (current.features, current.output, current.trainer, current.critic_actor_ratio) == (
        expected.features, expected.output, expected.trainer, expected.critic_actor_ratio,
    )
    assert current.expected_cache == expected.expected_cache
    assert current.expected_cache["input_contract"] == feature_input_contract(saved.expected_cache["actor_config"])
    assert current.model == expected.model
    assert current.model["rlt_head"]["critic"]["input_projection"] == saved.algorithm["critic_input_projection"]
    assert current.algorithm["mc_weight"] == expected.algorithm["mc_weight"] == 1.0
    for algorithm in (current.algorithm, expected.algorithm):
        for key in ("warmup_q_weight", "online_q_weight"):
            del algorithm["actor_weight_schedule"][key]
    assert current.algorithm == expected.algorithm

    monkeypatch.delenv("ENACTIVE_RLT_FEATURE_CHECKPOINT")
    assert resolve_bc_mc_paths(config, source_path=runtime) == config
    assert validate_bc_mc_config(config, source_path=tmp_path / "copied.yaml")["training"]["max_grad_norm"] == 10.0
    for key in ("env", "rollout", "model", "data", "rl_config", "features"):
        with pytest.raises(ValueError, match=key):
            validate_bc_mc_config({**config, key: {}}, source_path=runtime)
    config["runtime"]["objectives"]["behavior_cloning"]["action_encoding"] = {"gripper_ranges_rad": [[-2.8, 0.1]] * 2}
    with pytest.raises(ValueError, match=r"runtime\.objectives\.behavior_cloning\.action_encoding"):
        validate_bc_mc_config(config, source_path=runtime)


@pytest.mark.parametrize(("section", "field", "value"), [
    ("behavior_cloning", "weight", "monte_carlo_return"), ("behavior_cloning", "weight", None),
    ("monte_carlo_return", "weight", "behavior_cloning"), ("monte_carlo_return", "weight", None),
    ("behavior_cloning", "gamma", 0.8), ("monte_carlo_return", "bc_weight", 2),
    ("behavior_cloning", "output_activation", "identity"), ("monte_carlo_return", "input_projection", None),
])
def test_offline_recipe_rejects_missing_or_unsupported_objectives_before_io(tmp_path, section, field, value):
    from enactive.training.rl.rlt_bc_mc_config import (
        load_bc_mc_training, prepare_bc_monte_carlo, validate_offline_actor_critic_config,
    )

    runtime = {"recipe": "offline_actor_critic", "objectives": {
        "behavior_cloning": {"weight": 1.0}, "monte_carlo_return": {"weight": 1.0},
    }}
    if value is None and field == "weight":
        del runtime["objectives"][section][field]
    else:
        runtime["objectives"][section][field] = value
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({"runtime": runtime}))
    error = rf"runtime\.objectives\.{section}\.{field}"
    with pytest.raises(ValueError, match=error):
        validate_offline_actor_critic_config({"runtime": runtime})
    for execute in (prepare_bc_monte_carlo, load_bc_mc_training):
        with pytest.raises(ValueError, match=error):
            execute(path)


@pytest.mark.parametrize("profile", ["arx", "cobot_master", "single_arm_sim"])
def test_same_offline_runtime_fits_three_action_contracts(tmp_path, monkeypatch, profile):
    pytest.importorskip("rlinf")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from cli.app import run
    from enactive.data.vla import build_vla_data
    from enactive.modeling.models.common import registry
    from enactive.modeling.models.common.rlt_action import RLTActionEncoding
    from enactive.training.rl import backends
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture
    from tools.ci.test_joint_position_trajectory import _config, _write_v3_fixture

    repo = Path(__file__).resolve().parents[2]
    corpus = tmp_path / "corpus"
    _write_v3_fixture(corpus)
    single_arm, master = profile == "single_arm_sim", profile == "cobot_master"
    width = 7 if single_arm else 14
    names = [f"arm{index // 7}.joint{index % 7}_rad" for index in range(width)]
    for index in range(6, width, 7):
        names[index] = f"arm{index // 7}.gripper_{'normalized' if single_arm else 'm' if master else 'rad'}"
    info_path = corpus / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["robot_type"] = {"arx": "ARX_X5", "cobot_master": "cobot_magic", "single_arm_sim": "sim_arm"}[profile]
    frame = "master" if master else "robot"
    info["features"]["action"].update(shape=[width], names=names, reference_frame=frame)
    info["features"]["observation.state"].update(shape=[width], names=names)
    if master:
        for key in ("action", "observation.state"):
            info["features"][key].update(units=["m" if index % 7 == 6 else "rad" for index in range(width)],
                                         gripper_unit="m", gripper_convention="positive_opens")
    info_path.write_text(json.dumps(info))
    path = corpus / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        for column in ("action", "observation.state"):
            row[column] = [value / 1000 for value in row[column][:width]]
    pq.write_table(pa.Table.from_pylist(rows), path)
    data = {**_config(corpus), "action_horizon": 50}
    mask = [index % 7 != 6 for index in range(width)]
    if master:
        data.update(trajectory_representation="absolute_target", joint_action_coordinates={
            "delta_mask": mask, "lower": [-0.8 if arm else 0.0 for arm in mask],
            "upper": [0.8 if arm else 0.1 for arm in mask], "gripper_unit": "m",
            "source_to_robot_scale": [-2.0 if arm else 1.0 for arm in mask],
            "source_to_robot_offset": [0.04 if arm else 0.0 for arm in mask],
        })
        data["datasets"][0]["action_reference_frame"] = frame
    elif single_arm:
        data["datasets"][0].update(adapter="joint_position_7d", delta_action_mask=mask)
    else:
        arx_data = yaml.safe_load((repo / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
        data["joint_action_coordinates"] = arx_data["joint_action_coordinates"]
    data_path = tmp_path / "data.yaml"
    data_path.write_text(yaml.safe_dump(data))
    built = build_vla_data(config_path=data_path, config_data=data, data_args=SimpleNamespace(visual_memory_config=None),
                           training_args=SimpleNamespace(seed=7), traj_repr=data["trajectory_representation"],
                           resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=False)
    if master:
        for modality, field in (("action", "action"), ("state", "observation.state")):
            persisted = built.checkpoint_metadata["joint_position"]["modalities"][modality]["joint_position"]
            for key in ("units", "gripper_unit", "gripper_convention"):
                assert persisted[key] == info["features"][field][key]
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    (checkpoint / "vla_metadata.json").write_text(json.dumps(built.checkpoint_metadata))
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runtime"].update(valid_action_dim=width, trajectory_representation=data["trajectory_representation"])
    manifest_path.write_text(json.dumps(manifest))
    recipe = yaml.safe_load((repo / "scripts/configs/runtime/rlt__offline_actor_critic.yaml").read_text())
    recipe["runtime"].update(device="cpu", feature_compute_precision="fp32", feature_parameter_precision="fp32")
    recipe["training"].update(use_cpu=True, max_steps=1, per_device_train_batch_size=1)
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(recipe))
    review = tmp_path / "intervals.json"
    review.write_text(json.dumps({"episodes": [
        {"source_index": 0, "episode_index": 0, "start_frame": 1, "end_frame": 2, "outcome": "success"},
    ]}))
    monkeypatch.setattr(backends, "get_backend_from_config", lambda *_: pytest.fail("Offline fit selected a backend"))
    monkeypatch.setattr(registry, "load_enactive_model", lambda *args, **kwargs: _FrozenFeatures(8, 50))
    inputs = ["--runtime", str(runtime), "--init", str(checkpoint)]
    cache, output = tmp_path / "cache", tmp_path / "fit"
    prepare = ["train", "prepare", *inputs, "--data", str(data_path), "--annotations", str(review), "--output", str(cache)]
    assert run([*prepare, "--dry-run"]) == 0 and not cache.exists()
    assert run(prepare) == 0
    features = RLTFeatureDataset(cache, demonstrations=True)
    actor = features.manifest["actor_config"]
    assert actor["action_std"] == [0.002] * width and actor["proprio_dim"] == width
    assert actor["action_encoding"]["delta_mask"] == mask
    sample = features[0]
    actions = sample["demonstration"]["actions"]
    torch.testing.assert_close(actions[:2], torch.tensor([rows[index]["action"] for index in (1, 2)]))
    if master:
        encoding = RLTActionEncoding(width, actor["action_encoding"])
        normalized = encoding.encode(actions[None], sample["obs"]["proprio"][None])
        torch.testing.assert_close(normalized[0, :2, 0], (-2 * actions[:2, 0] + 0.04 - rows[1]["observation.state"][0]) / 0.8)
    if single_arm:
        bounds = built.checkpoint_metadata["joint_position"]["statistics"]["action"]["joint_position"]
        assert actor["action_encoding"]["scale"][-1] == pytest.approx((bounds["q99"][6] - bounds["q01"][6]) / 2)
    model_path = _write_feature_model(checkpoint, tmp_path / "model.yaml")
    fit = ["train", "--model", str(model_path), *inputs, "--features", str(cache), "--output", str(output)]
    data_path.unlink()
    review.unlink()
    assert run([*fit, "--dry-run"]) == 0 and run(fit) == 0
    component = json.loads((output / "model/component_manifest.json").read_text())
    from enactive.training.rl.rlt_bc_mc_config import feature_input_contract
    from enactive.modeling.models.common.rlt_initialization import load_actor_critic_component

    assert component["input_contract"] == feature_input_contract(actor)
    assert component["result"]["actor_updates"] == 1
    restored = load_actor_critic_component(output / "model")
    assert restored.actor.action_dim == width and restored.actor.output_activation == "identity"


def test_checkpoint_coordinates_never_guess_calibration_or_reinterpret_a_constant_axis(tmp_path):
    from enactive.training.rl.common.rlt_feature_contract import joint_feature_contract
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    checkpoint = _checkpoint_fixture(tmp_path / "policy")
    metadata_path = checkpoint / "vla_metadata.json"
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runtime"]["trajectory_representation"] = "absolute_target"
    manifest_path.write_text(json.dumps(manifest))
    metadata = json.loads(metadata_path.read_text())
    joint = metadata["joint_position"]
    action = joint["modalities"]["action"]["joint_position"] = {
        "shape": [14], "absolute": True, "representation": "absolute_target", "reference_frame": "master",
    }
    stats = {"q01": [-1.0] * 14, "q99": [2.0] * 14}
    joint["statistics"] = {"action": {"joint_position": stats}}
    metadata_path.write_text(json.dumps(metadata))
    feature = {"action_std": 0.01, "output_activation": "identity"}
    with pytest.raises(ValueError, match="explicit calibration"):
        joint_feature_contract(checkpoint, feature, coordinates=None)
    coords = {"delta_mask": [False] * 14, "lower": stats["q01"], "upper": stats["q99"]}
    with pytest.raises(ValueError, match="source_to_robot_offset"):
        joint_feature_contract(checkpoint, feature, coordinates=coords)
    action["reference_frame"] = "robot"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="another source-to-robot calibration"):
        joint_feature_contract(checkpoint, feature, coordinates={**coords, "source_to_robot_scale": [-1.0] * 14,
                                                                  "source_to_robot_offset": [0.0] * 14})
    direct = joint_feature_contract(checkpoint, feature, coordinates=None)["action_encoding"]
    assert direct["version"] == "direct_affine_v1" and "delta_mask" not in direct
    assert direct["center"] == [0.5] * 14 and direct["scale"] == [1.5] * 14
    joint["statistics"]["action"]["joint_position"] = {**stats, "q99": [2.0] * 13 + [-1.0]}
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="degenerate"):
        joint_feature_contract(checkpoint, feature, coordinates=None)
    joint["action_coordinates"] = coords
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="differs from the Stage 1 checkpoint"):
        joint_feature_contract(checkpoint, feature, coordinates={**coords, "upper": [1.0] * 14})


@pytest.mark.parametrize("ramp, expected", [(2, [7.0, 5.5, 4.0]), (0, [7.0, 4.0, 4.0])])
def test_offline_job_uses_rlinf_weight_timing(tmp_path, ramp, expected):
    from enactive.training.rl.common.rlt_schedule import resolve_actor_weight_schedule
    from enactive.training.rl.config import load_rl_config, validate_rl_config
    from enactive.training.rl.rlt_bc_mc_config import validate_bc_mc_config
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    root = Path(__file__).resolve().parents[2]
    source = load_rl_config(root / "scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml")
    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    source["model"].update(model_path=str(checkpoint), config=_feature_model(checkpoint))
    source["training"] = {"schedule": "rlinf"}
    source["algorithm"]["actor_weight_schedule"] = {
        "warmup_updates": 1, "ramp_updates": ramp, "online_bc_weight": 4.0,
    }
    recipe = tmp_path / "rlt.yaml"
    recipe.write_text(yaml.safe_dump(source))
    assert validate_rl_config(load_rl_config(recipe))["schedule"] == "rlinf"
    job = {"rl_config": recipe.name, "features": "cache", "output_dir": "fit"}
    algorithm = validate_bc_mc_config(job, source_path=tmp_path / "job.yaml")["algorithm"]
    mode = algorithm["actor_weight_schedule_mode"]
    assert mode == "rlinf"
    assert [resolve_actor_weight_schedule(algorithm, step, mode=mode)["bc_weight"] for step in range(3)] == expected


def test_bc_mc_prepare_rejects_missing_and_double_inputs(tmp_path, capsys):
    from cli.app import run

    config = {"rl_config": "rlt.yaml", "features": "cache",
              "prepare": {"data": "data.yaml", "annotations": "review.json", "seed": 7, "device": "cpu"}}
    recipe = tmp_path / "job.yaml"
    recipe.write_text(yaml.safe_dump(config))
    prepare = ["train", "prepare", "--config", str(recipe)]
    for key, value in (("data", "data.yaml"), ("annotations", "review.json"), ("output", "cache"),
                       ("seed", "7"), ("device", "cpu")):
        assert run([*prepare, f"--{key}", value]) != 0
        assert f"--{key} once" in capsys.readouterr().err
    with pytest.raises(SystemExit) as duplicate:
        run([*prepare, "--seed", "7", "--seed", "8"])
    assert duplicate.value.code == 2 and "--seed once" in capsys.readouterr().err
    del config["prepare"]["annotations"]
    recipe.write_text(yaml.safe_dump(config))
    assert run(prepare) != 0
    assert "--annotations" in capsys.readouterr().err
    recipe.write_text("features: x\noutput_dir: y\ntraining:\n  max_steps: 1\n  max_steps: 2\n")
    assert run(["train", "--config", str(recipe)]) != 0
    assert "duplicate key 'max_steps'" in capsys.readouterr().err
    assert not (tmp_path / "cache").exists()


def test_cache_projection_compatibility_and_conflicts(demo_cache, tmp_path):
    from enactive.modeling.models.common.rlt_initialization import digest_payload
    from enactive.training.rl.rlt_bc_mc import train_bc_monte_carlo

    projection = {"z_dim": 8, "proprio_dim": 4, "action_dim": 6}
    recipe = tmp_path / "legacy.yaml"
    job = {"features": str(demo_cache), "output_dir": str(tmp_path / "fit"), "critic_input_projection": projection}
    recipe.write_text(yaml.safe_dump(job))
    # e966c042 caches lack projection provenance. Their explicit legacy setting still works.
    assert train_bc_monte_carlo(recipe, dry_run=True)["critic_config"]["critic_input_projection"] == projection
    manifest_path = demo_cache / "features.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["digest"]
    manifest["source"]["critic_input_projection"] = projection
    manifest_path.write_text(json.dumps({**manifest, "digest": digest_payload(manifest)}))
    for key in ("omitted", "equal"):
        source = job if key == "equal" else {k: v for k, v in job.items() if k != "critic_input_projection"}
        recipe.write_text(yaml.safe_dump(source))
        assert train_bc_monte_carlo(recipe, dry_run=True)["critic_config"]["critic_input_projection"] == projection
    for other in (None, {**projection, "action_dim": 1}, {"z_dim": 4}):
        recipe.write_text(yaml.safe_dump({**job, "critic_input_projection": other}))
        with pytest.raises(ValueError, match="critic_input_projection"):
            train_bc_monte_carlo(recipe)
    manifest["source"]["critic_input_projection"] = None
    manifest_path.write_text(json.dumps({**manifest, "digest": digest_payload(manifest)}))
    recipe.write_text(yaml.safe_dump(job))
    with pytest.raises(ValueError, match="critic_input_projection conflicts"):
        train_bc_monte_carlo(recipe, dry_run=True)
    assert not (tmp_path / "fit").exists()


@pytest.mark.parametrize("schedule", ["constant", "warmup_cosine"])
def test_shared_recipe_drives_prepare_trainer_optimizer_and_saved_model(tmp_path, monkeypatch, schedule, capsys):
    pytest.importorskip("rlinf")
    from safetensors.torch import load_file
    from cli.app import run
    from enactive.modeling.models.common import registry
    from enactive.modeling.models.common.rlt_initialization import load_actor_critic_component
    from enactive.training.rl.config import load_rl_config
    from enactive.training.rl.rlt_bc_mc import BCMonteCarloModel
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture
    from tools.ci.test_joint_position_trajectory import _config

    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    root = Path(__file__).resolve().parents[2]
    rlt = load_rl_config(root / "scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml")
    selected = _feature_model(checkpoint)
    actor = selected["model"]["rlt_head"]["actor"]
    actor.update(hidden_dims=[14, 11], action_std=0.013)
    critic = selected["model"]["rlt_head"]["critic"]
    critic.update(hidden_dims=[19, 7], input_projection={"z_dim": 6, "proprio_dim": 4, "action_dim": 8})
    rlt["model"].update(config=selected, compute_precision="fp32", parameter_precision="fp32")
    rlt["rollout"]["chunk_size"] = 2
    rlt["training"]["replay_stride"] = 1
    rlt["env"]["arx"].update(mode="executor", executor_token_file=str(tmp_path / "missing-token"),
                             robot_config=str(tmp_path / "missing-robot"))
    weights = rlt["algorithm"]["actor_weight_schedule"]
    weights.update(warmup_updates=0, ramp_updates=2, warmup_bc_weight=3.0, online_bc_weight=0.75)
    rlt["algorithm"].update(gamma=0.5, actor_lr=0.002, critic_lr=0.0008, clip_grad=0.3, reference_dropout_prob=0.25,
                            critic_lr_schedule={"type": "warmup_cosine", "total_steps": 4, "warmup_steps": 1,
                                                "min_lr": 0.0002})
    if schedule == "constant":
        rlt["algorithm"]["critic_lr_schedule"] = {"type": "constant"}
        del rlt["algorithm"]["actor_lr"]  # Inherit the RLT base learning rate.
    rl_file = tmp_path / "rlt.yaml"
    rl_file.write_text(yaml.safe_dump(rlt))
    dataset = tmp_path / "dataset"
    names = [f"{arm}.joint{joint}" for arm in ("left", "right") for joint in range(1, 8)]
    metadata_path = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["joint_position"]["modalities"]["action"]["joint_position"]["dimension_names"] = names
    metadata["joint_position"]["modalities"]["state"] = {
        "joint_position": {"shape": [14], "absolute": True, "dimension_names": names},
    }
    metadata_path.write_text(json.dumps(metadata))
    _write_arx_bc_mc_source(dataset, action_names=names)
    data = yaml.safe_load((root / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({**_config(dataset), "action_horizon": 50,
                                                        "joint_action_coordinates": data["joint_action_coordinates"]}))
    (tmp_path / "review.json").write_text(json.dumps({"episodes": [
        {"source_index": 0, "episode_index": 0, "start_frame": 0, "end_frame": 1, "outcome": "success"},
    ]}))
    job = {"rl_config": "rlt.yaml", "features": "cache", "output_dir": "fit",
           "prepare": {"data": "data.yaml", "annotations": "review.json", "seed": 9},
           "training": {"use_cpu": True, "seed": 51, "max_steps": 3, "per_device_train_batch_size": 1,
                        "logging_steps": 2}}
    recipe = tmp_path / "job.yaml"
    recipe.write_text(yaml.safe_dump(job))

    monkeypatch.setattr(registry, "load_enactive_model", lambda *args, **kwargs: _FrozenFeatures(8, 50))
    prepare = ["train", "prepare", "--config", str(recipe)]
    assert run([*prepare, "--dry-run"]) == 0 and not (tmp_path / "cache").exists()
    assert run(prepare) == 0
    cache = json.loads((tmp_path / "cache/features.json").read_text())
    projection = critic["input_projection"]
    assert cache["source"]["critic_input_projection"] == projection and cache["source"]["seed"] == 9
    assert cache["actor_config"]["action_std"] == [actor["action_std"]] * 14
    assert cache["actor_config"]["hidden_dims"] == actor["hidden_dims"]
    command = ["train", "--config", str(recipe)]
    assert run([*command, "--dry-run"]) == 0 and not (tmp_path / "fit").exists()
    if schedule == "constant":
        from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm

        runtime = root / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
        canonical = yaml.safe_load(runtime.read_text())
        canonical["runtime"].update(
            chunk_size=2, feature_compute_precision="fp32", feature_parameter_precision="fp32", device="cpu",
        )
        canonical["runtime"]["objectives"]["monte_carlo_return"]["gamma"] = 0.5
        canonical["runtime"]["objectives"]["behavior_cloning"]["reference_dropout_prob"] = 0.25
        canonical["runtime"]["objectives"]["behavior_cloning"]["weight_schedule"].update(
            warmup_updates=0, ramp_updates=2, warmup_bc_weight=3.0, online_bc_weight=0.75,
        )
        canonical["training"].update(job["training"], critic_lr=0.0008, max_grad_norm=0.3)
        runtime = tmp_path / "runtime.yaml"
        runtime.write_text(yaml.safe_dump(canonical))
        canonical_cache = tmp_path / "runtime-cache"

        def unexpected_online_validation(*args, **kwargs):
            pytest.fail("The offline runtime recipe invoked the online RLT validator")

        prepare = [
            "train", "prepare", "--runtime", str(runtime), "--init", str(checkpoint),
            "--data", str(tmp_path / "data.yaml"), "--annotations", str(tmp_path / "review.json"),
            "--output", str(canonical_cache), "--seed", "9",
        ]
        with monkeypatch.context() as offline_only:
            offline_only.delenv("ENACTIVE_RLT_FEATURE_CHECKPOINT")
            offline_only.setattr(RLTAlgorithm, "validate", unexpected_online_validation)
            assert run([*prepare, "--dry-run"]) == 0 and not canonical_cache.exists()
            assert run(prepare) == 0
            prepared = json.loads((canonical_cache / "features.json").read_text())
            for key in ("feature", "reference_horizon", "samples"):
                assert prepared[key] == cache[key]
            from enactive.training.rl.rlt_bc_mc_config import feature_input_contract

            assert feature_input_contract(prepared["actor_config"]) == feature_input_contract(cache["actor_config"])
            assert prepared["source"]["joint_action_coordinates"]["lower"] == data["joint_action_coordinates"]["lower"]
            selected_path = tmp_path / "model.yaml"
            selected_path.write_text(yaml.safe_dump(selected))
            command = [
                "train", "--model", str(selected_path),
                "--runtime", str(runtime), "--init", str(checkpoint),
                "--features", str(canonical_cache), "--output", str(tmp_path / "fit"),
            ]
            assert run([*command, "--dry-run"]) == 0 and not (tmp_path / "fit").exists()

    seen = {"lr": [], "bc": [], "steps": [], "dropout": []}
    trainer_train, model_forward = VLACoTrainer.train, BCMonteCarloModel.forward

    def train(trainer, *args, **kwargs):
        policy = trainer.model.policy
        seen["trainer"] = trainer.args
        seen["returns"] = trainer.train_dataset.returns.clone()
        seen["before"] = {k: v.clone() for k, v in policy.state_dict().items()}
        policy.actor.register_forward_pre_hook(lambda mod, args, kw: seen["dropout"].append(kw["reference_dropout"]),
                                               with_kwargs=True)
        def record_lrs(optimizer, args, kwargs):
            by_param = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
            critic_weight = policy.q_head.qs[1].action_proj[0].weight
            seen["lr"].append((by_param[id(policy.actor.actor_mean.weight)], by_param[id(critic_weight)]))
        trainer.optimizer.register_step_pre_hook(record_lrs)
        return trainer_train(trainer, *args, **kwargs)

    def forward(model, obs, valid_mask, actions, returns, update_step=0):
        losses = model_forward(model, obs, valid_mask, actions, returns, update_step)
        seen["steps"].append(update_step)
        torch.testing.assert_close(losses["loss"].detach(), losses["loss_critic"] + losses.get("loss_action", 0))
        if "bc_mse" in losses:
            seen["bc"].append((losses["loss_action"].detach() / losses["bc_mse"]).item())
        return losses

    monkeypatch.setattr(VLACoTrainer, "train", train)
    monkeypatch.setattr(BCMonteCarloModel, "forward", forward)
    assert run(command) == 0
    args = seen["trainer"]
    assert (args.max_steps, args.per_device_train_batch_size, args.seed) == (3, 1, 51)
    assert (args.logging_steps, args.use_cpu) == (2, True)
    assert args.max_grad_norm == 0.3
    torch.testing.assert_close(seen["returns"], torch.tensor([[0.5]]))
    assert seen["steps"] == [0, 1, 2] and seen["bc"] == pytest.approx([3.0, 0.75])
    assert seen["dropout"] == [0.25, 0.25]
    actor_lr = 0.002 if schedule == "warmup_cosine" else rlt["algorithm"]["lr"]
    critic_lrs = [0.0004, 0.0008, 0.00065] if schedule == "warmup_cosine" else [0.0008] * 3
    assert [v[0] for v in seen["lr"]] == pytest.approx([actor_lr] * 3)
    assert [v[1] for v in seen["lr"]] == pytest.approx(critic_lrs)
    component = tmp_path / "fit/model"
    manifest = json.loads((component / "component_manifest.json").read_text())
    assert manifest["version"] == 2 and manifest["model"]["rlt_head"] == selected["model"]["rlt_head"]
    assert manifest["objective"]["mc_weight"] == 1.0
    restored = load_actor_critic_component(component)
    state = {k.removeprefix("policy."): v for k, v in load_file(str(component / "model.safetensors")).items()}
    restored.load_state_dict(state, strict=True)
    assert restored.actor.output_activation == "identity"
    for head in (0, 1):
        key = f"q_head.qs.{head}.action_proj.0.weight"
        assert state[key].shape == (projection["action_dim"], 28)
        assert not torch.equal(state[key], seen["before"][key])
    assert not torch.equal(state["actor.actor_mean.weight"], seen["before"]["actor.actor_mean.weight"])
    assert (manifest["result"]["critic_updates"], manifest["result"]["actor_updates"]) == (3, 2)

    actor.update(output_activation="tanh", hidden_dims=[9])
    critic["input_projection"] = None
    rl_file.write_text(yaml.safe_dump(rlt))
    from enactive.training.rl.rlt_bc_mc import train_bc_monte_carlo

    next_fit = train_bc_monte_carlo(recipe, dry_run=True)
    assert next_fit["model"]["rlt_head"] == selected["model"]["rlt_head"]
    assert next_fit["input_contract"] == manifest["input_contract"]
    rlt["algorithm"]["output_activation"] = "tanh"
    rl_file.write_text(yaml.safe_dump(rlt))
    assert run(["train", "--config", str(recipe), "--dry-run"]) != 0
    assert "rlt_head.actor.output_activation" in capsys.readouterr().err
