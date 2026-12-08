"""Resolve the paper warmup recipe through the ordinary ARX RLinf plan."""

from copy import deepcopy
from pathlib import Path

import pytest

from enactive.training.rl.config import load_rl_config
from tools.ci.fixtures.rlt_model import tiny_rlt_model
from tools.ci.test_arx_rlt_backend import _checkpoint_fixture


def test_arx_paper_recipe_materializes_the_executed_contract(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm
    from enactive.training.rl.common.rlt_schedule import resolve_actor_weight_schedule

    root = Path(__file__).resolve().parents[2]
    preset = root / "scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml"
    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    config = load_rl_config(preset)
    config["model"]["config"] = tiny_rlt_model(rlt_head=config["model"]["config"]["model"]["rlt_head"])
    plan = RLTAlgorithm().build_config(
        config, config_path=preset, rlinf_root=root / "third_party/RLinf", evaluate=False,
    )
    component = plan["actor"]["model"]["head_component"]
    assert component == plan["contract"]["head_component"]
    assert component["actor_config"] == plan["actor"]["model"]["native_actor"]
    assert component["actor_config"]["action_encoding"]["output_activation"] == "identity"
    assert component["critic_input_projection"] == {"z_dim": 128, "action_dim": 128, "proprio_dim": 32}
    assert plan["actor"]["critic_optim"]["lr_scheduler"] == "torch_constant"
    assert plan["training"]["vla_warmup"]["actor_enable_after_critic_updates"] == 3000
    assert plan["training"]["utd_ratio"] == 5
    assert plan["env"]["train"]["phased_replay"]["replay_stride"] == 5
    assert plan["env"]["train"]["dashboard_port"] > 0
    assert resolve_actor_weight_schedule(plan["algorithm"], 3000)["bc_weight"] == 30.6
    assert resolve_actor_weight_schedule(plan["algorithm"], 11000)["q_weight"] == 0.5

    # The original paper recipe explicitly repeated its shared optimizer rate and warmup weights.
    import torch
    from enactive.training.rl.rlinf.rlt_config import resume_contracts

    original = deepcopy(config)
    original["algorithm"].update(actor_lr=0.0001, critic_lr=0.0001)
    original["algorithm"]["actor_weight_schedule"].update(warmup_bc_weight=30.6, warmup_q_weight=0.05)
    previous = RLTAlgorithm().build_config(
        original, config_path=preset, rlinf_root=root / "third_party/RLinf", evaluate=False,
    )
    assert plan["actor"] == previous["actor"]
    assert plan["algorithm"]["actor_weight_schedule"] == previous["algorithm"]["actor_weight_schedule"]
    assert plan["contract_digest"] == previous["contract_digest"]
    # Older compact recipes omitted inherited rates in the persisted contract.
    from enactive.training.rl.common.rlt_journal import contract_digest

    compact = deepcopy(previous["contract"])
    del compact["algorithm"]["actor_lr"], compact["algorithm"]["critic_lr"]
    (tmp_path / "complete").touch()
    torch.save({"contract": contract_digest(compact), "contract_payload": compact}, tmp_path / "runner.pt")
    assert contract_digest(compact) in resume_contracts(plan["contract"], {"resume_dir": str(tmp_path)})
    changed = deepcopy(plan["contract"])
    changed["algorithm"]["actor_lr"] = 0.001
    with pytest.raises(ValueError, match="exact scheduling/replay contract"):
        resume_contracts(changed, {"resume_dir": str(tmp_path)})
