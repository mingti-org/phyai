"""CPU contracts at the online episode RLT algorithm/backend boundary."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from enactive.training.rl.config import load_rl_config, validate_rl_config


def _recipe(backend, tmp_path, monkeypatch):
    if backend == "arx":
        from tools.ci.test_arx_rlt_backend import _checkpoint_fixture, _PRESET
        from tools.ci.fixtures.rlt_model import tiny_rlt_model

        monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(_checkpoint_fixture(tmp_path / "feature")))
        recipe = load_rl_config(_PRESET)
        recipe["model"]["config"] = tiny_rlt_model()
        return recipe
    if backend == "mujoco":
        from tools.ci.test_rlt_mujoco import _rl_config

        return _rl_config(tmp_path)
    assert backend == "agx_cobot"
    from tools.ci.test_rlt_resume import _config

    return _config(tmp_path)


def _build(recipe, tmp_path):
    from enactive.training.rl.launcher import build_rlinf_config

    return build_rlinf_config(
        recipe, config_path=tmp_path / "job.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False,
    )


def test_execution_guard_requires_a_capable_registered_backend_not_just_an_encoding(tmp_path, monkeypatch):
    from enactive.training.rl.backends import registry
    from tools.ci.test_rlt_control_collection import LIMITS

    recipe = _recipe("agx_cobot", tmp_path, monkeypatch)
    encoding = validate_rl_config(recipe)["action_encoding"]
    backend = SimpleNamespace(
        name="receipt_only_fixture", validate_config=lambda config, *, common: {"action_encoding": encoding, "proprio_dim": 14},
    )
    monkeypatch.setattr(registry, "_BACKENDS", registry._BACKENDS.copy())
    registry.register_rl_env_backend(backend)
    recipe["env"] = {"backend": backend.name}
    recipe["training"]["actor_execution_guard"] = dict(LIMITS)
    with pytest.raises(ValueError, match="actor_execution_guard.*receipt_only_fixture"):
        validate_rl_config(recipe)


def test_cobot_guard_is_required_in_full_and_preserved_for_execution(tmp_path, monkeypatch):
    from tools.ci.test_rlt_control_collection import LIMITS

    recipe = _recipe("agx_cobot", tmp_path, monkeypatch)
    for invalid in ({}, {**LIMITS, "max_joint_step_rad": True}, {**LIMITS, "max_gripper_step_m": float("inf")}):
        recipe["training"]["actor_execution_guard"] = invalid
        with pytest.raises(ValueError, match="six explicit positive physical limits"):
            validate_rl_config(recipe)
    recipe["training"]["actor_execution_guard"] = dict(LIMITS)
    generated = _build(recipe, tmp_path)
    assert generated["training"]["actor_execution_guard"] == generated["contract"]["actor_execution_guard"] == LIMITS


def test_cobot_recipe_preserves_bounded_actor_and_unprojected_critic(tmp_path, monkeypatch):
    from enactive.training.rl.common.rlt_feature_contract import episode_feature_contract
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    root = Path(__file__).resolve().parents[2]
    source = load_rl_config(root / "scripts/configs/rl/agx_cobot_phone_rlt_ac_1agx_cobot_1slot.yaml")
    recipe = _recipe("agx_cobot", tmp_path, monkeypatch)
    recipe["model"]["config"]["model"]["rlt_head"] = source["model"]["config"]["model"]["rlt_head"]
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(_build(recipe, tmp_path))
    model = worker.model_provider_func()
    assert model.critic_input_projection is None
    assert model.actor.output_activation == "tanh"
    with torch.no_grad():
        model.actor.actor_mean.weight.zero_()
        model.actor.actor_mean.bias.fill_(2)
        observations = {"z_rl": torch.zeros(1, 8), "proprio": torch.zeros(1, 14), "ref_chunk": torch.zeros(1, 3, 14)}
        actual = model.actor(observations, deterministic=True)
    torch.testing.assert_close(actual, torch.full_like(actual, 2).tanh())
    recipe["model"]["config"]["model"]["rlt_head"]["actor"]["output_activation"] = "identity"
    for validate in (validate_rl_config, episode_feature_contract):
        with pytest.raises(ValueError, match="output_activation.*backend action bounds"):
            validate(recipe)


@pytest.mark.parametrize("backend", ["agx_cobot", "mujoco"])
def test_unsupported_measured_actions_do_not_load_arx_replay(backend, tmp_path, monkeypatch):
    recipe = _recipe(backend, tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "enactive.training.rl.common.rlt_arx_replay", None)
    recipe["training"]["critic_use_measured_positions"] = True
    with pytest.raises(ValueError, match="requires the backend to activate measured Critic actions"):
        validate_rl_config(recipe)


def test_arx_measured_contract_does_not_imply_metre_based_guards(tmp_path, monkeypatch):
    from tools.ci.test_rlt_control_collection import LIMITS

    recipe = _recipe("arx", tmp_path, monkeypatch)
    recipe["training"]["critic_use_measured_positions"] = True
    contract = _build(recipe, tmp_path)["contract"]
    assert contract["critic_action"] == "measured_position_normalized_v1"
    assert contract["replay_semantics"] == "confirmed_robot_executed_windows_v1"
    recipe["training"]["actor_execution_guard"] = dict(LIMITS)
    with pytest.raises(ValueError, match="actor_execution_guard.*arx"):
        validate_rl_config(recipe)
    del recipe["training"]["actor_execution_guard"]
    recipe["training"]["candidate_guard"] = {"thresholds": {"max_gripper_mae_m": 0.01}}
    with pytest.raises(ValueError, match="candidate_guard.*metres"):
        validate_rl_config(recipe)


def test_arx_row_selection_cannot_treat_requested_actions_as_executed():
    from enactive.training.rl.common.rlt_arx_replay import eligible_arx_rows

    receipt = {"source": "actor", "result_id": "confirmed", "q_eligible": True}
    with pytest.raises(ValueError, match="critic_action"):
        eligible_arx_rows([receipt], critic_action="requested_normalized", action_dim=14)


@pytest.mark.parametrize(("backend", "gripper_unit"), [("agx_cobot", "m"), ("arx", "rad"), ("mujoco", None)])
def test_learner_metrics_use_declared_units_and_output_bounds(backend, gripper_unit, tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss

    recipe = _recipe(backend, tmp_path, monkeypatch)
    recipe["rollout"]["chunk_size"] = 2
    if backend == "arx":
        recipe["model"]["config"]["model"]["rlt_head"]["actor"]["output_activation"] = "identity"
    learner = NativeRLTMaskedLoss()
    learner.cfg = OmegaConf.create(_build(recipe, tmp_path))
    encoding = learner.cfg.actor.model.native_actor.action_encoding
    learner._rlt_valid_mask = torch.tensor([[True, False]])
    predicted = torch.full((1, 2, len(encoding.scale)), 0.25)
    predicted[:, 1] = 100
    reference = torch.zeros_like(predicted)

    def metrics():
        loss, values = learner._bc_metrics(predicted, predicted, reference, None)
        assert loss.item() == pytest.approx(0.25**2)
        assert values["reference_normalized_mae"] == pytest.approx(0.25)
        return values

    values = metrics()
    bounded = encoding.get("output_activation", "tanh") == "tanh"
    assert ("action_saturation_fraction" in values) == bounded
    assert ("reference_outside_fraction" in values) == bounded
    if bounded:
        assert values["action_saturation_fraction"] == values["reference_outside_fraction"] == 0
    if gripper_unit:
        assert values["requested_delta/d0_rad_mean"] == pytest.approx(0.25 * encoding.scale[0])
        assert values[f"reference_error/d6_{gripper_unit}_mae"] == pytest.approx(0.25 * encoding.scale[6])
        assert not any(key.startswith("requested_delta/d6_") for key in values)
        del learner.cfg.summary.action_units
        values = metrics()
    assert not any(key.startswith(("reference_error/", "requested_delta/")) for key in values)
