"""CPU-only contracts for the optional episode warmup and update budget."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from enactive.training.rl.algorithms.rlt_config import _validate_training_counts, validate_rlinf_schedule
from enactive.training.rl.common.rlt_schedule import episode_update_budget, validate_utd_ratio, validate_vla_warmup


_WARMUP = {
    "schema": "replay_chunks_critic_updates_v1",
    "min_replay_records": 1000,
    "actor_enable_after_critic_updates": 3000,
}


def test_warmup_normalization_is_optional_and_does_not_mutate_source():
    assert validate_vla_warmup({}) is None
    assert validate_vla_warmup({"vla_warmup": None}) is None
    assert validate_utd_ratio({}) is None
    assert validate_utd_ratio({"utd_ratio": None}) is None
    assert validate_utd_ratio({"utd_ratio": 5}) == 5.0
    assert validate_utd_ratio({"utd_ratio": 2.5}) == 2.5

    source = dict(_WARMUP)
    assert validate_vla_warmup({"vla_warmup": source}) == {**_WARMUP, "warmup_post_collect_updates": 0}
    assert source == _WARMUP


@pytest.mark.parametrize(
    "spec, field",
    [
        (True, "vla_warmup"),
        ({}, "schema"),
        ({**_WARMUP, "schema": "loss_threshold_warmup_v2"}, "schema"),
        ({**_WARMUP, "critic_loss_threshold": 1.0}, "critic_loss_threshold"),
        ({"schema": _WARMUP["schema"]}, "min_replay_records"),
        ({**_WARMUP, "min_replay_records": True}, "min_replay_records"),
        ({**_WARMUP, "actor_enable_after_critic_updates": 0}, "actor_enable_after_critic_updates"),
        ({**_WARMUP, "warmup_post_collect_updates": -1}, "warmup_post_collect_updates"),
        ({**_WARMUP, "warmup_post_collect_updates": 3000.0}, "warmup_post_collect_updates"),
    ],
)
def test_warmup_rejects_ambiguous_or_invalid_schema(spec, field):
    with pytest.raises(ValueError, match=field):
        validate_vla_warmup({"vla_warmup": spec})


@pytest.mark.parametrize("value", [True, "5", 0, -1, float("nan"), float("inf"), 10**400])
def test_utd_ratio_requires_a_finite_positive_number(value):
    with pytest.raises(ValueError, match=r"training\.utd_ratio must be a finite positive number"):
        validate_utd_ratio({"utd_ratio": value})


def test_cadence_stays_four_unless_two_is_explicitly_selected_with_warmup():
    warmup = validate_vla_warmup({"vla_warmup": _WARMUP})
    assert _validate_training_counts({}, None)["critic_actor_ratio"] == 4
    assert _validate_training_counts({}, warmup)["critic_actor_ratio"] == 4
    with pytest.raises(ValueError, match="RLT derives critic_actor_ratio=4"):
        _validate_training_counts({"critic_actor_ratio": 2}, None)
    with pytest.raises(ValueError, match="positive multiple of four"):
        _validate_training_counts({"updates_per_episode": 6}, None)

    training = {"critic_actor_ratio": 2, "updates_per_episode": 6}
    assert _validate_training_counts(training, warmup)["critic_actor_ratio"] == 2
    with pytest.raises(ValueError, match="positive multiple of critic_actor_ratio"):
        _validate_training_counts({**training, "updates_per_episode": 7}, warmup)
    with pytest.raises(ValueError, match="warmup_post_collect_updates must be a multiple"):
        _validate_training_counts(training, {**warmup, "warmup_post_collect_updates": 3})


@pytest.mark.parametrize("field", ["vla_warmup", "utd_ratio"])
def test_native_rlinf_schedule_rejects_episode_options(field):
    with pytest.raises(ValueError, match=f"training.schedule=rlinf conflicts.*{field}"):
        validate_rlinf_schedule({"schedule": "rlinf", field: None}, {})


def test_episode_config_validates_warmup_and_the_measured_critic_capability(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from enactive.training.rl import backends
    from enactive.training.rl.algorithms import rlt_config
    from enactive.training.rl.common.rlt_arx_replay import MEASURED_CRITIC_ACTION
    from tools.ci.fixtures.rlt_model import tiny_rlt_model
    from tools.ci.test_arx_rlt_backend import _checkpoint_fixture

    checkpoint = _checkpoint_fixture(tmp_path / "stage1")
    model_cfg = tiny_rlt_model()
    model_cfg["model"]["rlt_head"]["actor"]["action_std"] = [0.1] * 14
    backend_summary = {
        "proprio_dim": 14,
        "action_encoding": {
            "version": "direct_affine_v1",
            "scale": [1.0] * 14,
            "center": [0.0] * 14,
            "source_to_robot_scale": [1.0] * 14,
            "source_to_robot_offset": [0.0] * 14,
        },
    }
    backend = SimpleNamespace(name="mock", validate_config=lambda config, *, common: dict(backend_summary))
    monkeypatch.setattr(backends, "get_backend_from_config", lambda config: backend)
    training = {"vla_warmup": _WARMUP, "utd_ratio": 5, "critic_actor_ratio": 2}
    config = {
        "contract": {"execution": "episode"},
        "model": {"model_path": str(checkpoint), "config": model_cfg},
        "algorithm": {"name": "rlt_ac"},
        "training": training,
    }

    validate = rlt_config.RLTAlgorithm().validate
    summary = validate(config)
    assert summary["vla_warmup"] == {**_WARMUP, "warmup_post_collect_updates": 0}
    assert summary["utd_ratio"] == 5.0
    assert summary["critic_actor_ratio"] == 2
    assert "critic_action" not in summary

    training["critic_use_measured_positions"] = "true"
    with pytest.raises(ValueError, match="critic_use_measured_positions must be a YAML boolean"):
        validate(config)
    training["critic_use_measured_positions"] = True
    with pytest.raises(ValueError, match="requires the backend to activate measured Critic actions"):
        validate(config)
    backend_summary["critic_action"] = MEASURED_CRITIC_ACTION
    assert validate(config)["critic_action"] == MEASURED_CRITIC_ACTION


@pytest.mark.parametrize(
    "samples, critic_updates, seeded, waiting, expected",
    [
        (999, 0, False, False, 0),
        (1000, 0, False, True, 0),
        (1000, 0, False, False, 3000),
        (1000, 2940, True, False, 160),
        (1000, 3000, True, False, 160),
        (240, 0, True, False, 1200),
        (240, 1200, True, False, 0),
        (240, 1400, True, False, 0),
        (243, 1200, True, False, 14),
        (243, 1201, True, False, 13),
        (243, 1201, False, False, 0),
        (0, 1200, True, False, 0),
    ],
)
def test_warmup_episode_budget_respects_the_seed_latch_and_cumulative_utd(
    samples, critic_updates, seeded, waiting, expected
):
    warmup = validate_vla_warmup({"vla_warmup": {**_WARMUP, "warmup_post_collect_updates": 3000}})
    assert (
        episode_update_budget(
            wait_for_samples=waiting,
            critic_updates=critic_updates,
            sampling_chunk_samples=samples,
            update_epoch=160,
            critic_actor_ratio=2,
            vla_warmup=warmup,
            utd_ratio=5.0,
            replay_seeded=seeded,
        )
        == expected
    )


def test_utd_without_warmup_uses_the_current_window_and_preserves_the_default_budget():
    inputs = {
        "wait_for_samples": False,
        "critic_updates": 7,
        "sampling_chunk_samples": 9,
        "update_epoch": 32,
        "critic_actor_ratio": 4,
    }
    assert episode_update_budget(**inputs) == 32
    # floor(9 * 1.5) rounds to 12 at a cadence of four. Seven updates are already complete.
    assert episode_update_budget(**inputs, utd_ratio=1.5) == 5
    assert episode_update_budget(**inputs, utd_ratio=1e308) == 32


@pytest.mark.parametrize("previous_ratio, current_ratio", [(4, 2), (2, 4), (2, 2)])
def test_resume_contract_pins_the_cadence(previous_ratio, current_ratio, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from enactive.training.rl.rlinf.rlt_config import contract_digest, resume_contracts

    previous = {"algorithm": {"critic_actor_ratio": previous_ratio, "update_epoch": 32}}
    current = {"algorithm": {"critic_actor_ratio": current_ratio, "update_epoch": 32}}
    snapshot = {"contract": contract_digest(previous), "contract_payload": previous}
    monkeypatch.setattr(Path, "is_file", lambda path: path.name == "complete")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: snapshot)
    training = {"resume_dir": "/unused-snapshot", "resume_allow_schedule_change": True}
    if current_ratio != previous_ratio:
        with pytest.raises(ValueError, match="Only updates_per_episode may change"):
            resume_contracts(current, training)
    else:
        assert resume_contracts(current, training) == [contract_digest(current)]
