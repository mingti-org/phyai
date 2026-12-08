"""Saved policies retain their selected prompt after source removal and relocation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.training_callbacks import ensure_checkpoint_config
from enactive.core.prompt.config import load_prompt_adapter
from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME
from enactive.modeling.models.tiny.config import EnactiveTinyConfig
from enactive.modeling.models.tiny.model import EnactiveTiny
from enactive.training.sft.vla_trainer import _save_pretrained_safetensors


RECIPE = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/openpi_pi05_state_instruction.py"


def custom_recipe(directory: Path, marker: str = "Checkpoint-owned task") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    recipe = directory / RECIPE.name
    recipe.write_text(RECIPE.read_text().replace('return f"Task:', f'return f"{marker}:'))
    return recipe


def rendered_prompt(checkpoint: Path) -> str:
    path, _ = resolve_prompt_path(checkpoint, env_var=None, require_checkpoint=False)
    return render_state_prompt(path)


def render_state_prompt(path: str | Path) -> str:
    return load_prompt_adapter(path).render_sample(
        processor=None, instruction="pick bowl", state=[0.0, 0.5],
        frames=[Image.new("RGB", (2, 2)) for _ in range(2)],
    ).prompt_text


@pytest.mark.parametrize("writer", ["bare", "bare_symlink", "final", "periodic", "periodic_existing"])
def test_save_and_reexport_preserve_prompt_after_relocation(tmp_path, monkeypatch, writer):
    recipe = custom_recipe(tmp_path / "runtime")
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(RECIPE))
    model = EnactiveTiny(EnactiveTinyConfig(prompt_path=str(recipe)))
    output = tmp_path / "output"
    if writer in {"bare", "bare_symlink"}:
        if writer == "bare_symlink":
            output.mkdir()
            (output / recipe.name).symlink_to(recipe)
        model.save_pretrained(output)
    elif writer == "final":
        _save_pretrained_safetensors(model, model.state_dict(), output, max_shard_size="5GB")
    else:
        if writer == "periodic_existing":
            output.mkdir()
            (output / "config.json").write_text(json.dumps({**model.config.to_dict(), "prompt_path": str(recipe)}))
        ensure_checkpoint_config(output, SimpleNamespace(module=model))
    assert model.config.prompt_path == str(recipe)
    moved = tmp_path / "relocated"
    shutil.move(output, moved)
    shutil.rmtree(recipe.parent)
    config = EnactiveTinyConfig.from_pretrained(moved)
    assert config.prompt_path == RECIPE.name
    assert rendered_prompt(moved) == "Checkpoint-owned task: pick bowl, State: 128 192;\nAction: "

    if writer in {"bare", "bare_symlink", "final"}:
        write_policy_export_contract(moved, artifact_stage="initialization", action_horizon=4)
        loaded = EnactiveTiny.from_pretrained(moved)
        reexported = tmp_path / "reexported"
        loaded.save_pretrained(reexported)
        shutil.rmtree(moved)
        assert rendered_prompt(reexported).startswith("Checkpoint-owned task:")
        torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)


def test_selected_runtime_prompt_overrides_loaded_checkpoint_prompt(tmp_path):
    original = custom_recipe(tmp_path / "source", "Original")
    model = EnactiveTiny(EnactiveTinyConfig(prompt_path=original.name))
    model.config.name_or_path = str(original.parent)
    selected = custom_recipe(tmp_path / "selected", "Selected")
    model.config.prompt_path = str(selected)
    output = tmp_path / "output"
    model.save_pretrained(output)
    shutil.rmtree(original.parent)
    shutil.rmtree(selected.parent)
    assert rendered_prompt(output).startswith("Selected:")


def test_save_rejects_missing_explicit_prompt_instead_of_using_repo_namesake(tmp_path):
    model = EnactiveTiny(EnactiveTinyConfig(prompt_path=str(tmp_path / RECIPE.name)))
    with pytest.raises(FileNotFoundError, match="Explicit prompt does not exist"):
        model.save_pretrained(tmp_path / "output")
    assert not (tmp_path / "output" / "config.json").exists()


def test_saved_recipe_keeps_transitive_siblings_after_source_removal(tmp_path, monkeypatch):
    from enactive.core.prompt import resources

    def apply_chat_template(conversation, *, tokenize, add_generation_prompt):
        assert not tokenize
        assert add_generation_prompt
        return "\n".join(
            block["text"]
            for message in conversation
            for block in message["content"]
            if block["type"] == "text"
        )

    recipe_source = tmp_path / "runtime"
    recipe_source.mkdir()
    for name in ("cot_4img", "cot_10img", "cot_10img_current4view"):
        shutil.copy2(RECIPE.with_name(f"{name}.py"), recipe_source)
    base = recipe_source / "cot_4img.py"
    base.write_text(base.read_text().replace("Instruction:", "Checkpoint task:"))
    recipe = recipe_source / "cot_10img_current4view.py"
    model = EnactiveTiny(EnactiveTinyConfig(prompt_path=str(recipe)))
    output = tmp_path / "output"
    model.save_pretrained(output)
    write_policy_export_contract(output, artifact_stage="initialization", action_horizon=4)

    moved = output.rename(tmp_path / "relocated")
    shutil.rmtree(recipe_source)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(resources, "_SHIPPED_PROMPTS", tmp_path / "unavailable")
    (moved / "cot_4img.py").write_text("raise AssertionError('loose sibling selected')\n")
    path, source = resolve_prompt_path(moved, env_var=None)
    assert source == "model.config.prompt_path"
    adapter = load_prompt_adapter(path)
    images = [Image.new("RGB", (2, 2), color) for color in ("red", "green", "blue", "white")]
    render_context = {
        "processor": SimpleNamespace(apply_chat_template=apply_chat_template),
        "instruction": "turn right",
        "current_view_images": images,
        "inference": True,
    }
    rendered = adapter.render_sample(**render_context)
    assert "Checkpoint task:\nturn right" in rendered.prompt_text
    assert [line for line in rendered.prompt_text.splitlines() if line.startswith("Current ")] == [
        f"Current {view} view:" for view in ("front", "left", "right", "rear")
    ]
    assert rendered.images == images
    manifest = json.loads((moved / "checkpoint_manifest.json").read_text())
    assert manifest["prompt_resource_file"] == PROMPT_RESOURCE_FILENAME

    loaded = EnactiveTiny.from_pretrained(moved)
    exported = tmp_path / "reexported"
    loaded.save_pretrained(exported)
    shutil.rmtree(moved)
    adapter = load_prompt_adapter(resolve_prompt_path(exported, env_var=None, require_checkpoint=False)[0])
    reexported = adapter.render_sample(**render_context)
    assert reexported.prompt_text == rendered.prompt_text
    assert reexported.images == images


@pytest.mark.parametrize(
    ("model_declared", "tokenizer_field"),
    [(True, None), (False, "prompt_recipe"), (False, "prompt_path"), (True, "prompt_recipe"), (True, "prompt_path")],
    ids=["model-only", "tokenizer-recipe-only", "tokenizer-path-only", "model-and-recipe", "model-and-path"],
)
def test_legacy_prompt_declarations_resolve_after_checkpoint_relocation(
    tmp_path, monkeypatch, model_declared, tokenizer_field,
):
    recipe = custom_recipe(tmp_path / "runtime")
    model = EnactiveTiny(EnactiveTinyConfig(prompt_path=str(recipe)))
    output = tmp_path / "output"
    model.save_pretrained(output)
    (output / PROMPT_RESOURCE_FILENAME).unlink()
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    if model_declared:
        config["prompt_path"] = str(recipe)
    elif tokenizer_field == "prompt_path":
        config["prompt_path"] = ""
    else:
        config.pop("prompt_path")
    config_path.write_text(json.dumps(config))
    if tokenizer_field is not None:
        (output / "action_tokenizer_config.json").write_text(json.dumps({tokenizer_field: recipe.name}))
    write_policy_export_contract(output, artifact_stage="initialization", action_horizon=4)

    moved = output.rename(tmp_path / "relocated")
    shutil.rmtree(recipe.parent)
    monkeypatch.chdir(tmp_path)
    path, owner = resolve_prompt_path(moved / "model.safetensors", env_var=None)
    assert Path(path) == moved / recipe.name
    assert owner == ("model.config.prompt_path" if model_declared else f"action_tokenizer_config.{tokenizer_field}")
    assert render_state_prompt(path).startswith("Checkpoint-owned task:")
    loaded = EnactiveTiny.from_pretrained(moved)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
    original_prompt = loaded.config.prompt_path
    reexported = tmp_path / "reexported"
    loaded.save_pretrained(reexported)
    assert loaded.config.prompt_path == original_prompt
    write_policy_export_contract(reexported, artifact_stage="initialization", action_horizon=4)
    shutil.rmtree(moved)
    path, owner = resolve_prompt_path(reexported, env_var=None)
    assert owner == "model.config.prompt_path"
    assert EnactiveTinyConfig.from_pretrained(reexported).prompt_path == recipe.name
    assert (reexported / PROMPT_RESOURCE_FILENAME).is_file()
    assert render_state_prompt(path).startswith("Checkpoint-owned task:")


@pytest.mark.parametrize("versioned", [False, True])
def test_prompt_declarations_agree_on_local_identity_and_honor_overrides(tmp_path, monkeypatch, versioned):
    recipe = custom_recipe(tmp_path / "runtime")
    output = tmp_path / "output"
    EnactiveTiny(EnactiveTinyConfig(prompt_path=str(recipe))).save_pretrained(output)
    if not versioned:
        (output / PROMPT_RESOURCE_FILENAME).unlink()
        config_path = output / "config.json"
        config = json.loads(config_path.read_text())
        config["prompt_path"] = f"scripts/configs/prompts/{recipe.name}"
        config_path.write_text(json.dumps(config))
        write_policy_export_contract(output, artifact_stage="initialization", action_horizon=4)
    tok = output / "action_tokenizer_config.json"
    tok.write_text(json.dumps({"prompt_recipe": recipe.name}))
    resolution = dict(require_checkpoint=not versioned)
    assert Path(resolve_prompt_path(output, env_var=None, **resolution)[0]) == output / recipe.name

    (output / "different.py").write_bytes(recipe.read_bytes())
    tok.write_text(json.dumps({"prompt_recipe": "different.py"}))
    with pytest.raises(ValueError, match="model.config.prompt_path and action_tokenizer_config.prompt_recipe"):
        resolve_prompt_path(output, env_var=None, **resolution)
    if versioned:
        with pytest.raises(ValueError, match="Checkpoint prompt declarations disagree"):
            write_policy_export_contract(output, artifact_stage="initialization", action_horizon=4)
        assert not (output / "checkpoint_manifest.json").exists()

    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(recipe))
    assert resolve_prompt_path(output, **resolution) == (str(recipe), "env:ENACTIVE_SIM_PROMPT_PATH")
    assert resolve_prompt_path(output, prompt_path=RECIPE, **resolution) == (str(RECIPE), "explicit")


def test_default_manipulation_runtime_resolves_checkpoint_and_explicit_prompts(tmp_path, monkeypatch):
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore

    checkpoint = tmp_path / "policy"
    saved = custom_recipe(checkpoint)
    override = custom_recipe(tmp_path / "explicit", "Explicit task")
    ambient = custom_recipe(tmp_path / "ambient", "Environment task")
    (checkpoint / "config.json").write_text(json.dumps({"prompt_path": saved.name}))
    model = SimpleNamespace(
        understander_processor=object(),
        config=SimpleNamespace(
            action_horizon=4,
            prompt_path=str(override),
            policy_input={"state_dim": 2, "valid_action_dim": 2, "normalization_required": False},
            dit_config={"generator_cfg": {"action_dim": 2}},
        ),
    )

    def rendered_policy_prompt(*, prompt_path=None):
        ActionFlowCore.configure_policy_input_runtime(
            model, checkpoint=checkpoint, manifest={}, num_inference_steps=1, prompt_path=prompt_path,
        )
        return model._default_policy_prompt_adapter.render_sample(
            processor=None, instruction="pick bowl", state=[0.0, 0.5],
            frames=[Image.new("RGB", (2, 2)) for _ in range(2)],
        ).prompt_text

    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    assert rendered_policy_prompt().startswith("Checkpoint-owned task:")
    (checkpoint / "other.py").write_bytes(saved.read_bytes())
    (checkpoint / "action_tokenizer_config.json").write_text(json.dumps({"prompt_recipe": "other.py"}))
    with pytest.raises(ValueError, match="Checkpoint prompt declarations disagree"):
        rendered_policy_prompt()
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(ambient))
    assert rendered_policy_prompt().startswith("Environment task:")
    assert rendered_policy_prompt(prompt_path=override).startswith("Explicit task:")


@pytest.mark.parametrize("failure", ["missing_entry", "missing_resource", "digest_mismatch", "unknown_version"])
def test_published_prompt_resource_fails_closed(tmp_path, failure):
    output = tmp_path / "output"
    EnactiveTiny(EnactiveTinyConfig(prompt_path=str(RECIPE))).save_pretrained(output)
    write_policy_export_contract(output, artifact_stage="initialization", action_horizon=4)
    entry = output / RECIPE.name
    marker = output / PROMPT_RESOURCE_FILENAME
    if failure == "missing_entry":
        entry.unlink()
        error = "checkpoint-local prompt recipe"
    elif failure == "missing_resource":
        marker.unlink()
        error = "prompt_resource.json"
    elif failure == "digest_mismatch":
        entry.write_text(entry.read_text() + "\n")
        error = "digest does not match"
    else:
        payload = json.loads(marker.read_text())
        marker.write_text(json.dumps({**payload, "version": 5}))
        error = "Unsupported checkpoint prompt resource version"
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        resolve_prompt_path(output, env_var=None)


@pytest.mark.parametrize("writer", ["bare", "final", "periodic"])
def test_loaded_model_binds_basename_runtime_override_before_save(tmp_path, monkeypatch, writer):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config

    original = custom_recipe(tmp_path / "original", "Original")
    config = tiny_rlt_config()
    config.prompt_path = str(original)
    source = tmp_path / "source"
    LayerwiseModel(config).float().eval().save_pretrained(source)
    loaded = LayerwiseModel.from_pretrained(source, torch_dtype="auto").eval()
    selected = custom_recipe(tmp_path / "runtime", "Selected")
    monkeypatch.chdir(selected.parent)
    loaded.configure_action_data(
        action_horizon=3, trajectory_representation="step_delta", prompt_path=selected.name,
    )
    assert loaded.config.prompt_path == str(selected)
    training_text = load_prompt_adapter(loaded.config.prompt_path).render_sample(
        processor=None, instruction="pick bowl", state=[0.0, 0.5],
        frames=[Image.new("RGB", (2, 2)) for _ in range(2)],
    ).prompt_text
    assert training_text.startswith("Selected:")
    output = tmp_path / "output"
    if writer == "bare":
        loaded.save_pretrained(output)
    elif writer == "final":
        _save_pretrained_safetensors(loaded, loaded.state_dict(), output, max_shard_size="5GB")
    else:
        ensure_checkpoint_config(output, SimpleNamespace(module=loaded))
    monkeypatch.chdir(tmp_path)
    shutil.rmtree(original.parent)
    shutil.rmtree(selected.parent)
    shutil.rmtree(source)
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    assert rendered_prompt(moved) == training_text
    if writer != "periodic":
        restored = LayerwiseModel.from_pretrained(moved, torch_dtype="auto").eval()
        torch.testing.assert_close(restored.state_dict(), loaded.state_dict(), rtol=0, atol=0)


def test_rlt_actor_export_preserves_loaded_feature_prompt(tmp_path):
    from enactive.modeling.models.common.rlt_actor import RLTActor
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.rlt_test_support import tiny_rlt_config
    from tools.ci.test_rlt_native import encoding, observation

    recipe = custom_recipe(tmp_path / "runtime")
    config = tiny_rlt_config()
    config.prompt_path = str(recipe)
    source = tmp_path / "features"
    LayerwiseModel(config).float().eval().save_pretrained(source)
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"fixture tokenizer bytes")
    write_policy_export_contract(
        source, artifact_stage="initialization", action_horizon=3,
        policy_tokenizer_path=tokenizer,
    )
    shutil.rmtree(recipe.parent)
    model = LayerwiseModel.from_pretrained(source, torch_dtype="auto").eval()
    actor_config = dict(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=2, hidden_dim=16, action_encoding=encoding())
    actor = RLTActor(**actor_config).eval()
    output = tmp_path / "actor"
    model.export_rl_policy(
        output_dir=output, actor_config=actor_config, actor_state=actor.state_dict(), feature_checkpoint=source,
        num_inference_steps=2,
    )
    moved = tmp_path / "moved-actor"
    shutil.move(output, moved)
    shutil.rmtree(source)
    tokenizer.unlink()
    restored = LayerwiseModel.from_pretrained(moved, torch_dtype="auto").eval()
    assert rendered_prompt(moved).startswith("Checkpoint-owned task:")
    obs = observation(chunk=3)
    torch.testing.assert_close(restored.rlt_actor.physical_actions(obs), actor.physical_actions(obs), rtol=0, atol=0)
