from __future__ import annotations

import inspect
import json

import pytest

from enactive.core.checkpoint.ensure import ensure_enactive_init_checkpoint
from enactive.core.checkpoint.validate import load_checkpoint_config, validate_enactive_checkpoint


def test_checkpoint_ensure_has_model_agnostic_parameter_surface() -> None:
    parameters = inspect.signature(ensure_enactive_init_checkpoint).parameters
    assert "export_kwargs" in parameters
    assert "validation_kwargs" in parameters
    assert "auto_export_init" not in parameters
    assert "vlm_path" not in parameters
    assert "source_checkpoint_path" not in parameters


def test_checkpoint_ensure_delegates_export_to_registered_model(tmp_path) -> None:
    checkpoint = tmp_path / "tiny-init"
    resolved = ensure_enactive_init_checkpoint(
        model_name_or_path=str(checkpoint),
        model_type="tiny",
        export_kwargs={"action_dim": 6, "action_horizon": 3},
    )

    assert resolved == str(checkpoint)
    config = load_checkpoint_config(checkpoint)
    assert config["model_type"] == "tiny"
    assert not {
        "architectures",
        "checkpoint_format",
        "checkpoint_version",
        "model_family",
    }.intersection(config)
    assert config["action_dim"] == 6
    assert config["action_horizon"] == 3

    reused = ensure_enactive_init_checkpoint(
        model_name_or_path=str(checkpoint),
        model_type="tiny",
        export_kwargs={"action_dim": 99, "action_horizon": 99},
    )
    assert reused == str(checkpoint)
    assert load_checkpoint_config(checkpoint)["action_dim"] == 6

    # A complete checkpoint remains reusable when the caller lets its own
    # config provide the model identity; only a new export needs model_type.
    assert ensure_enactive_init_checkpoint(model_name_or_path=str(checkpoint), model_type=None) == str(checkpoint)


def test_checkpoint_ensure_rejects_a_config_only_reuse_candidate(tmp_path) -> None:
    checkpoint = tmp_path / "config-only"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="requires model.safetensors"):
        ensure_enactive_init_checkpoint(
            model_name_or_path=str(checkpoint),
            model_type="tiny",
        )


def test_checkpoint_ensure_rejects_reuse_after_weights_are_removed(tmp_path) -> None:
    checkpoint = tmp_path / "tiny-init"
    ensure_enactive_init_checkpoint(
        model_name_or_path=str(checkpoint),
        model_type="tiny",
    )
    (checkpoint / "model.safetensors").unlink()

    with pytest.raises(ValueError, match="requires model.safetensors"):
        ensure_enactive_init_checkpoint(
            model_name_or_path=str(checkpoint),
            model_type="tiny",
        )


def test_checkpoint_validation_accepts_model_owned_config_expectations(tmp_path) -> None:
    checkpoint = tmp_path / "config-contract"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
                "runtime_contract": {"attention": "explicit"},
            }
        ),
        encoding="utf-8",
    )

    assert validate_enactive_checkpoint(
        checkpoint,
        expected_model_type="tiny",
        expected_config_values={"runtime_contract.attention": "explicit"},
    ) == "tiny"
    with pytest.raises(ValueError, match="runtime_contract.attention"):
        validate_enactive_checkpoint(
            checkpoint,
            expected_model_type="tiny",
            expected_config_values={"runtime_contract.attention": "fused"},
        )


def test_checkpoint_validation_applies_only_explicit_legacy_defaults(tmp_path) -> None:
    checkpoint = tmp_path / "legacy-config-contract"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "tiny"}),
        encoding="utf-8",
    )
    defaults = {"runtime_contract.attention": "explicit"}

    assert validate_enactive_checkpoint(
        checkpoint,
        expected_model_type="tiny",
        expected_config_values={"runtime_contract.attention": "explicit"},
        legacy_config_defaults=defaults,
    ) == "tiny"
    with pytest.raises(ValueError, match="runtime_contract.attention"):
        validate_enactive_checkpoint(
            checkpoint,
            expected_model_type="tiny",
            expected_config_values={"runtime_contract.attention": "fused"},
            legacy_config_defaults=defaults,
        )


def test_checkpoint_validation_accepts_explicit_legacy_aliases(tmp_path) -> None:
    checkpoint = tmp_path / "legacy-alias-contract"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
                "legacy": {"attention_layout": "match_understander"},
            }
        ),
        encoding="utf-8",
    )

    assert validate_enactive_checkpoint(
        checkpoint,
        expected_model_type="tiny",
        expected_config_values={"generator_attention_layout": "match_understander"},
        legacy_config_aliases={
            "generator_attention_layout": ("legacy.attention_layout",),
        },
    ) == "tiny"
