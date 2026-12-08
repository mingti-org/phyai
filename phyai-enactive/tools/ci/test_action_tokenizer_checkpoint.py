from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import enactive.modeling.components.fast_tokenizer as fast_tokenizer_module
import enactive.training.sft.action_tokenizer_wiring as action_tokenizer_wiring
from enactive.training.sft.action_tokenizer_wiring import ActionTokenizerCheckpointCallback
from enactive.training.sft.action_tokenizer_wiring import persist_action_tokenizer_config_once


class _FakeActionTokenizer:
    def save_config(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": "nvidia",
                    "action_dim": 4,
                    "K_hist": 16,
                    "H_fut": 16,
                },
                f,
            )


class _FakePiActionTokenizer:
    def __init__(self, bpe_dir: str) -> None:
        self.bpe_dir = bpe_dir

    def save_config(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": "pi_fast",
                    "bpe_dir": self.bpe_dir,
                    "action_dim": 4,
                    "K_hist": 16,
                    "H_fut": 16,
                    "scale": 10.0,
                    "min_token": -354,
                    "vocab_size": 2048,
                },
                f,
            )


def test_common_action_tokenizer_reads_validated_checkpoint_horizon(monkeypatch):
    captured = {}
    tokenizer = object()

    def fake_create_and_attach_action_tokenizer(**kwargs):
        captured.update(kwargs)
        return tokenizer

    monkeypatch.setattr(
        action_tokenizer_wiring,
        "create_and_attach_action_tokenizer",
        fake_create_and_attach_action_tokenizer,
    )
    collator = SimpleNamespace(set_action_tokenizer=lambda value: captured.setdefault("wired", value))

    result = action_tokenizer_wiring.wire_action_tokenizer_for_common_collator(
        SimpleNamespace(config=SimpleNamespace(action_horizon=50)),
        SimpleNamespace(tokenizer=object()),
        collator,
        SimpleNamespace(action_dim=32),
        SimpleNamespace(),
        model_type="layerwise",
        is_main_process=True,
        logger=SimpleNamespace(),
    )

    assert result is tokenizer
    assert captured["action_horizon"] == 50
    assert captured["wired"] is tokenizer


def test_common_action_tokenizer_rejects_checkpoint_without_horizon():
    with pytest.raises(ValueError, match="checkpoint config does not record action_horizon"):
        action_tokenizer_wiring.wire_action_tokenizer_for_common_collator(
            SimpleNamespace(config=SimpleNamespace()),
            SimpleNamespace(tokenizer=object()),
            SimpleNamespace(),
            SimpleNamespace(action_dim=32),
            SimpleNamespace(),
            model_type="layerwise",
            is_main_process=True,
            logger=SimpleNamespace(),
        )


def _callback() -> ActionTokenizerCheckpointCallback:
    return ActionTokenizerCheckpointCallback(
        _FakeActionTokenizer(),
        prompt_path="scripts/configs/prompts/cot_10img_current4view.py",
        understander_memory_size=10,
        state_input_mode="gen",
        visual_memory_type="video_vit",
        geometry_memory={"enabled": False, "type": "none"},
    )


def test_action_tokenizer_callback_writes_checkpoint_local_config_atomically(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint-20000"
    checkpoint_dir.mkdir()
    target = checkpoint_dir / "action_tokenizer_config.json"
    target.write_text('{"stale": true}\n', encoding="utf-8")

    control = object()
    result = _callback().on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(global_step=20000, is_world_process_zero=True),
        control,
    )

    assert result is control
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "type": "nvidia",
        "action_dim": 4,
        "K_hist": 16,
        "H_fut": 16,
        "prompt_recipe": "cot_10img_current4view.py",
        "understander_memory_size": 10,
        "state_input_mode": "gen",
        "visual_memory_type": "video_vit",
        "geometry_memory": {"enabled": False, "type": "none"},
    }
    assert list(checkpoint_dir.iterdir()) == [target]


def test_action_tokenizer_callback_only_writes_on_world_process_zero(tmp_path):
    control = object()
    result = _callback().on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(global_step=5000, is_world_process_zero=False),
        control,
    )

    assert result is control
    assert not (tmp_path / "checkpoint-5000").exists()


def test_action_tokenizer_callback_writes_on_each_node_local_writer(tmp_path):
    control = object()
    result = _callback().on_save(
        SimpleNamespace(output_dir=str(tmp_path), should_save=True),
        SimpleNamespace(global_step=5000, is_world_process_zero=False),
        control,
    )

    assert result is control
    assert (tmp_path / "checkpoint-5000/action_tokenizer_config.json").is_file()


def test_action_tokenizer_checkpoint_accepts_current_project_prompt_recipe(tmp_path):
    callback = ActionTokenizerCheckpointCallback(
        _FakeActionTokenizer(),
        prompt_path="enactive_prompt.py",
        understander_memory_size=2,
        state_input_mode="gen",
        visual_memory_type="native",
        geometry_memory=None,
    )
    control = object()
    result = callback.on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(global_step=1, is_world_process_zero=True),
        control,
    )

    payload = json.loads((tmp_path / "checkpoint-1/action_tokenizer_config.json").read_text(encoding="utf-8"))
    assert result is control
    assert payload["prompt_recipe"] == "enactive_prompt.py"


def test_action_tokenizer_checkpoint_rejects_retired_prompt_recipe(tmp_path):
    retired_prompt = "".join(("x", "nav", "_prompt.py"))
    callback = ActionTokenizerCheckpointCallback(
        _FakeActionTokenizer(),
        prompt_path=retired_prompt,
        understander_memory_size=2,
        state_input_mode="gen",
        visual_memory_type="native",
        geometry_memory=None,
    )
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        callback.on_save(
            SimpleNamespace(output_dir=str(tmp_path)),
            SimpleNamespace(global_step=1, is_world_process_zero=True),
            object(),
        )


def test_pi_fast_checkpoint_serializes_a_portable_bpe_asset(tmp_path):
    output = tmp_path / "checkpoint-2"
    persist_action_tokenizer_config_once(
        _FakePiActionTokenizer("/srv/assets/bpe_assets_pi_native"),
        str(output),
        prompt_path="scripts/configs/prompts/cot_10img.py",
        understander_memory_size=10,
        state_input_mode="gen",
        visual_memory_type="video_vit",
        geometry_memory=None,
        is_main_process=True,
    )

    payload = json.loads((output / "action_tokenizer_config.json").read_text(encoding="utf-8"))
    assert payload["bpe_asset"] == "pi_native"
    assert "bpe_dir" not in payload


def test_pi_fast_checkpoint_rejects_an_unknown_custom_bpe_asset(tmp_path):
    output = tmp_path / "checkpoint-3"
    with pytest.raises(ValueError, match="unknown custom BPE asset"):
        persist_action_tokenizer_config_once(
            _FakePiActionTokenizer("/srv/assets/custom_navigation_bpe"),
            str(output),
            prompt_path="scripts/configs/prompts/cot_10img.py",
            understander_memory_size=10,
            state_input_mode="gen",
            visual_memory_type="video_vit",
            geometry_memory=None,
            is_main_process=True,
        )
    assert not (output / "action_tokenizer_config.json").exists()


def test_load_action_tokenizer_resolves_bpe_asset_without_checkpoint_paths(tmp_path, monkeypatch):
    config_path = tmp_path / "action_tokenizer_config.json"
    config_path.write_text(
        json.dumps(
            {
                "type": "pi_fast",
                "bpe_asset": "vln_h16_v1",
                "action_dim": 4,
                "K_hist": 16,
                "H_fut": 16,
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def _capture(tokenizer_type, **kwargs):
        captured["tokenizer_type"] = tokenizer_type
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(fast_tokenizer_module, "create_action_tokenizer", _capture)
    fast_tokenizer_module.load_action_tokenizer(str(config_path))

    assert captured["tokenizer_type"] == "pi_fast"
    assert captured["bpe_dir"].replace("\\", "/").endswith("/bpe_assets_vln_h16_v1")


def test_load_action_tokenizer_rejects_path_based_checkpoint_config(tmp_path):
    config_path = tmp_path / "action_tokenizer_config.json"
    config_path.write_text(
        json.dumps({"type": "pi_fast", "bpe_dir": "/srv/assets/bpe_assets_pi_native"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Path-based bpe_dir"):
        fast_tokenizer_module.load_action_tokenizer(str(config_path))
