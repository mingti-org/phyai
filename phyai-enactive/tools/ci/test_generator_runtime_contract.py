from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.runtime.client.openpi import droid_openpi_to_canonical
from enactive.modeling.models.generator.runtime import (
    _checkpoint_action_horizon,
    build_generator_policy_inputs,
    configure_generator_runtime,
    decode_generator_policy_actions,
)


def _stats() -> dict[str, np.ndarray]:
    return {
        "state_joint_q01": np.full(7, -2.0),
        "state_joint_q99": np.full(7, 2.0),
        "state_gripper_q01": np.array([-1.0]),
        "state_gripper_q99": np.array([1.0]),
        "action_joint_q01": np.full(7, -0.5),
        "action_joint_q99": np.full(7, 0.5),
        "action_gripper_q01": np.array([0.0]),
        "action_gripper_q99": np.array([1.0]),
    }


def test_droid_client_maps_to_canonical_multiview_proprio() -> None:
    request = {
        "observation/exterior_image_1_left": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.ones((8, 8, 3), dtype=np.uint8),
        "observation/joint_position": np.arange(7, dtype=np.float32),
        "observation/gripper_position": np.array([0.5], dtype=np.float32),
        "prompt": "pick up the object",
    }

    canonical = droid_openpi_to_canonical(request)["observation"]

    assert canonical["backend"] == "isaac"
    assert canonical["task_type"] == "droid"
    assert set(canonical["rgb_views"]) == {"base", "left_wrist"}
    np.testing.assert_array_equal(canonical["proprio_state"], np.r_[np.arange(7), 0.5])


def test_generator_runtime_owns_state_normalization_and_action_decode() -> None:
    model = SimpleNamespace(
        _generator_policy_stats=_stats(),
        _generator_policy_image_hw=(8, 8),
    )
    state = np.r_[np.arange(7, dtype=np.float32) / 10.0, 0.25]
    inputs = build_generator_policy_inputs(
        model,
        instruction="pick up the object",
        rgb_views={
            "base": np.zeros((8, 8, 3), dtype=np.uint8),
            "left_wrist": np.ones((8, 8, 3), dtype=np.uint8),
        },
        proprio_state=state,
        device=torch.device("cpu"),
    )

    assert set(key for key in inputs if key.startswith("video.")) == {
        "video.exterior_image_1_left",
        "video.exterior_image_2_left",
        "video.wrist_image_left",
    }
    np.testing.assert_allclose(inputs["state.joint_position"][0], state[:7] / 2.0)
    np.testing.assert_allclose(inputs["state.gripper_position"][0], state[7:8])

    normalized = torch.zeros((1, 24, 32), dtype=torch.float32)
    actions = decode_generator_policy_actions(
        model,
        {"action_pred": normalized},
        proprio_state=state,
    )
    assert actions.shape == (24, 8)
    np.testing.assert_allclose(
        actions[:, :7],
        np.broadcast_to(state[None, :7], (24, 7)),
        atol=1e-7,
    )
    np.testing.assert_allclose(actions[:, 7], 0.5, atol=1e-7)


def test_generator_runtime_requires_checkpoint_horizon() -> None:
    with pytest.raises(ValueError, match="checkpoint does not record"):
        _checkpoint_action_horizon(SimpleNamespace(action_horizon=None))

    assert _checkpoint_action_horizon(SimpleNamespace(action_horizon=24)) == 24


@pytest.mark.parametrize("prompt_source", ["checkpoint", "bundled", "explicit", "environment"])
def test_generator_runtime_resolves_prompt_before_rendering(tmp_path, monkeypatch, prompt_source):
    from enactive.modeling.models.generator.input_normalizer import GeneratorInputNormalizer

    root = Path(__file__).resolve().parents[2]
    recipe = root / "scripts/configs/prompts/wam_cotrain.py"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    declared_name = recipe.name if prompt_source == "bundled" else "recipe.py"
    (checkpoint / "config.json").write_text(json.dumps({"prompt_path": declared_name}))
    expected_prompt = recipe if prompt_source == "bundled" else checkpoint / declared_name
    if prompt_source != "bundled":
        expected_prompt.write_text(recipe.read_text())
    override = None
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    monkeypatch.delenv("ENACTIVE_POLICY_EMBODIMENT", raising=False)
    if prompt_source in {"explicit", "environment"}:
        expected_prompt = tmp_path / "override.py"
        expected_prompt.write_text(recipe.read_text().replace("A multi-view video", "An override video"))
        if prompt_source == "explicit":
            override = str(expected_prompt)
        else:
            monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(expected_prompt))
    monkeypatch.chdir(tmp_path)
    normalizer = GeneratorInputNormalizer(prompt_path=declared_name, tokenizer_path=str(checkpoint))
    # Exercise the actual recipe loader and renderer without downloading a tokenizer.
    normalizer._tokenizer = object()
    initializations = []
    model = SimpleNamespace(
        config=SimpleNamespace(prompt_path=declared_name, embodiment_tag="oxe_droid"),
        input_normalizer=normalizer,
        post_initialize=lambda: initializations.append(True),
    )

    configure_generator_runtime(model, checkpoint=checkpoint, prompt_path=override)
    rendered = normalizer._format_prompt("PICK UP THE OBJECT")
    configure_generator_runtime(model, checkpoint=checkpoint, prompt_path=override)

    assert Path(normalizer.prompt_path) == expected_prompt
    assert "robot pick up the object" in rendered
    assert ("An override video" in rendered) == (prompt_source in {"explicit", "environment"})
    assert normalizer.tokenizer_path == str(checkpoint)
    assert initializations == [True]


def test_generator_runtime_rejects_missing_explicit_prompt_before_initialization(tmp_path, monkeypatch):
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    model = SimpleNamespace(
        config=SimpleNamespace(prompt_path="wam_cotrain.py"),
        input_normalizer=SimpleNamespace(configure=lambda **_: pytest.fail("must validate first")),
        post_initialize=lambda: pytest.fail("must validate first"),
    )
    with pytest.raises(FileNotFoundError, match="Explicit prompt does not exist"):
        configure_generator_runtime(model, checkpoint=tmp_path, prompt_path=str(tmp_path / "absent.py"))
