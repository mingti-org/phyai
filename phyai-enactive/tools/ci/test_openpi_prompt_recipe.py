"""CI contracts for the unified prompt recipe layer."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from cli.core.config import apply_overrides, load_yaml
from cli.core.presets import PresetResolver
from enactive.modeling.components.vlm.paligemma import PaliGemmaBackend, build_paligemma_prompt_inputs
from enactive.core.checkpoint.schema import VLA_METADATA_FILENAME
from enactive.core.config.validation import validate_config_bundle
from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.prompt.adapters import LM_ONLY_SYSTEM_PROMPT, PromptAdapter
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module
from enactive.core.prompt.context_mix import (
    CONTEXT_SAMPLE_MODES,
    context_mix_requires_cot_label,
    context_mix_requires_future_tokens,
    context_mix_uses_only_none,
    get_context_mode_spec,
    resolve_context_mix_for_inference,
)
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from enactive.modeling.models.layerwise.video_action_flow.video_generation import _encode_prompt
from enactive.modeling.models.layerwise.components import generator_core_spec


STATE_INSTRUCTION_PROMPT = "scripts/configs/prompts/openpi_pi05_state_instruction.py"
INSTRUCTION_PROMPT = "scripts/configs/prompts/openpi_pi05_instruction.py"
INSTRUCTION_3VIEW_PROMPT = "scripts/configs/prompts/openpi_pi05_instruction_3view.py"
SUBTASK_CONTEXT_3VIEW_PROMPT = (
    "scripts/configs/prompts/openpi_pi05_subtask_context_3view.py"
)
CURRENT4_PROMPT = "scripts/configs/prompts/cot_10img_current4view.py"
COSMOS3_PROMPT = "scripts/configs/prompts/video_generation.py"
WAM_PROMPT = "scripts/configs/prompts/wam_cotrain.py"
CORE_PROMPT_CALLERS = (
    "enactive/training/sft/vla_collator.py",
    "enactive/evaluation/open_loop/batch.py",
    "enactive/evaluation/open_loop/single/inputs.py",
    "enactive/runtime/inference/navigation/handler.py",
    "enactive/training/rl/policies/enactive.py",
    "enactive/modeling/models/generator/input_normalizer.py",
    "tools/profiling/profile_enactive_speed.py",
    "tools/model_interpretability/enactive_analyze_text_image_shuffle_occlusion.py",
    "tools/model_interpretability/enactive_visualize_generator_attention.py",
    "tools/model_interpretability/enactive_inspect_visual_memory_tokens.py",
    "tools/model_interpretability/enactive_prove_visual_info_transfer.py",
)


@pytest.mark.parametrize(
    ("base_mode", "visible_mode", "visible_sub_mode"),
    (
        ("cot_only", "cot_only_gen", 4),
        ("cot_fut", "cot_fut_gen", 5),
        ("fut_only", "fut_only_gen", 6),
    ),
)
def test_generator_visible_context_modes_only_change_generator_visibility(
    base_mode: str,
    visible_mode: str,
    visible_sub_mode: int,
) -> None:
    base = get_context_mode_spec(base_mode)
    visible = get_context_mode_spec(visible_mode)

    assert CONTEXT_SAMPLE_MODES[visible_mode] == visible_sub_mode
    assert visible.prompt_sub_mode == base.prompt_sub_mode
    assert visible.has_cot_label == base.has_cot_label
    assert visible.has_future_tokens == base.has_future_tokens
    assert visible.action_loss_enabled == base.action_loss_enabled
    assert not base.generator_sees_labels
    assert visible.generator_sees_labels

    mode, prompt_sub_mode, generator_prompt_only, infer_generate = resolve_context_mix_for_inference(
        f"{visible_mode}=1.0"
    )
    assert mode == visible_mode
    assert prompt_sub_mode == visible_sub_mode
    assert not generator_prompt_only
    assert infer_generate

    prompt_module = load_prompt_module("scripts/configs/prompts/cot_4img.py")
    visible_inference_text = prompt_module.format_user_text(
        "go forward",
        sub_mode=visible_sub_mode,
        inference=True,
    )
    base_inference_text = prompt_module.format_user_text(
        "go forward",
        sub_mode=base.sub_mode,
        inference=True,
    )
    assert visible_inference_text == prompt_module.USER_PROMPT_MODES[base.prompt_sub_mode].format("go forward")
    assert base_inference_text == prompt_module.USER_PROMPT_MODES[3].format("go forward")


def _write_runtime_checkpoint(path: Path, **config_overrides) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "operators": generator_core_spec("action_flow").operators.default_selections(),
        **config_overrides,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00" * 4
    )


def test_source_model_configs_never_select_prompt_recipe() -> None:
    for path in Path("scripts/configs/models").glob("*.yaml"):
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        assert "prompt_path" not in (payload.get("model") or {}), path


def test_openpi_prompt_recipes_are_selected_by_runtime() -> None:
    expected = {
        "scripts/configs/runtime/vla__openpi_pi05_base.yaml": STATE_INSTRUCTION_PROMPT,
        "scripts/configs/runtime/vla__openpi_pi05_libero.yaml": INSTRUCTION_PROMPT,
    }
    for path, prompt_path in expected.items():
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        assert payload["runtime"]["prompt_path"] == prompt_path


@pytest.mark.parametrize(("runtime_name", "data_name", "eager"), (
    ("vla__openpi_pi05_libero", "openpi__libero__h10", False),
    ("vla__openpi_pi05_base", "joint_position__red_cube_on_green__h50", True),
    ("vla__pi05_joint_position", "joint_position__red_cube_on_green__h50", True),
))
def test_openpi_model_runtime_pairs_validate(runtime_name, data_name, eager) -> None:
    model = load_yaml(PresetResolver(Path.cwd()).resolve("models", "pi05-openpi").path)
    if eager:
        model = apply_overrides(model, [
            ("model.operators.mot_attention", {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}),
            ("model.training_attention_execution", "split"),
        ])
    runtime = load_yaml(f"scripts/configs/runtime/{runtime_name}.yaml")
    if runtime_name == "vla__pi05_joint_position":
        runtime = apply_overrides(runtime, [("runtime.rtc_training_max_delay_steps", 5)])
    data = load_yaml(f"scripts/configs/data/{data_name}.yaml")
    report = validate_config_bundle(model_config=model, runtime_config=runtime, data_config=data)
    assert not report.errors, report.errors


def test_config_validation_rejects_prompt_coupled_to_model() -> None:
    model = {
        "model": {
            "model_type": "layerwise", "generator_core": "action_flow",

            "understander_backend": "paligemma",
            "visual_memory_type": "native",
            "action_dim": 32,
            "prompt_path": INSTRUCTION_PROMPT,
        }
    }
    runtime = {"runtime": {"prompt_path": INSTRUCTION_PROMPT}}
    report = validate_config_bundle(model_config=model, runtime_config=runtime)
    assert "model.prompt_coupling" in {issue.code for issue in report.errors}


def test_all_prompt_files_use_one_adapter_class() -> None:
    for path in sorted(Path("scripts/configs/prompts").glob("*.py")):
        adapter = load_prompt_adapter(str(path))
        assert type(adapter) is PromptAdapter, path
        assert adapter.prompt_serialization in {"chat_template", "raw_text"}, path
        assert callable(adapter.prompt_module.format_user_text), path


def test_prompt_recipes_contain_no_cross_layer_configuration() -> None:
    cross_layer_fields = {
        "CAPABILITIES",
        "MEDIA_SELECTION",
        "MODEL_REQUIREMENTS",
        "STATE_INPUT",
        "TOKENIZATION",
    }
    legacy_fields = {
        "MESSAGE_FORMAT",
        "DEFAULT_INSTRUCTION",
        "DEFAULT_NEGATIVE_PROMPT",
        "USER_PROMPT_HIST_ACT",
        "USER_PROMPT_HIST_ACT_MODES",
        "USER_PROMPT_HIST_ACT_INFERENCE",
        "build_user_content",
        "format_prompt",
        "get_system_prompt",
    }
    for path in Path("scripts/configs/prompts").glob("*.py"):
        prompt_module = load_prompt_module(str(path))
        assert not (cross_layer_fields | legacy_fields).intersection(vars(prompt_module)), path
    adapter_source = Path("enactive/core/prompt/adapters.py").read_text(encoding="utf-8")
    for field in cross_layer_fields:
        assert field not in adapter_source
    assert "paligemma" not in adapter_source.lower()
    assert "model_requirements" not in adapter_source
    assert "validate_model_options" not in adapter_source


def test_prompt_features_are_derived_from_layout_and_formatters() -> None:
    navigation = load_prompt_adapter("scripts/configs/prompts/cot_4img.py")
    assert navigation.allow_goal_text_labels
    assert navigation.allow_prompt_only_branch_training
    assert navigation.allow_context_mix
    assert navigation.uses_action_tokenizer
    assert not navigation.allow_summary
    assert not navigation.allow_geometry_memory
    assert not navigation.allow_cognitive_map

    summary = load_prompt_adapter("scripts/configs/prompts/cot_summary_4img.py")
    geometry = load_prompt_adapter("scripts/configs/prompts/cot_current_vggt_hist.py")
    cognitive_map = load_prompt_adapter("scripts/configs/prompts/cot_10img_cognitive_map.py")
    assert summary.allow_summary
    assert geometry.allow_geometry_memory
    assert cognitive_map.allow_cognitive_map


def test_video_action_flow_video_prompt_uses_common_adapter_and_tokenizer_suffix() -> None:
    class _Tokenizer:
        eos_token_id = 91

        def __init__(self):
            self.conversation = None

        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            assert add_generation_prompt
            self.conversation = conversation
            return "serialized-chat"

        def encode(self, text, *, add_special_tokens):
            assert text == "serialized-chat"
            assert not add_special_tokens
            return [11, 12]

        def convert_tokens_to_ids(self, token):
            assert token == "<|vision_start|>"
            return 92

    prompt_module = load_prompt_module(COSMOS3_PROMPT)
    adapter = load_prompt_adapter(COSMOS3_PROMPT)
    tokenizer = _Tokenizer()
    instruction = "A robot carries a crate through a warehouse."
    ids = _encode_prompt(
        tokenizer,
        instruction,
        torch.device("cpu"),
        adapter,
    )
    assert tokenizer.conversation == [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompt_module.SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": instruction}],
        },
    ]
    assert ids.tolist() == [11, 12, 91, 92]


def test_core_callers_cannot_bypass_prompt_adapter() -> None:
    assert not Path("enactive/core/prompt/openpi.py").exists()
    for path in CORE_PROMPT_CALLERS:
        source = Path(path).read_text(encoding="utf-8")
        assert "build_prompt_turn" not in source, path
        assert "format_prompt_text" not in source, path
        assert ".apply_chat_template" not in source, path
    for path in Path("scripts/configs/prompts").glob("*.py"):
        assert "PROMPT_ADAPTER" not in path.read_text(encoding="utf-8"), path


def test_system_prompt_has_one_role_semantics() -> None:
    class _Processor:
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            return "rendered"

    cot = load_prompt_adapter("scripts/configs/prompts/cot_4img.py").render_sample(
        processor=_Processor(),
        instruction="go forward",
        inference=True,
    )
    assert [turn["role"] for turn in cot.conversation] == ["system", "user"]

    no_think = load_prompt_adapter("scripts/configs/prompts/nothink.py").render_sample(
        processor=_Processor(),
        instruction="go to the kitchen",
        inference=True,
    )
    assert [turn["role"] for turn in no_think.conversation] == ["user"]
    assert "go to the kitchen" in no_think.user_text


def test_wam_adapter_backed_by_generator_renders_common_prompt() -> None:
    adapter = load_prompt_adapter(WAM_PROMPT)
    rendered = adapter.render_sample(
        processor=None,
        instruction="Pick Up The Cup",
        embodiment="gr1_unified",
    )
    assert rendered.prompt_text == "A single view video shows that a human pick up the cup"
    assert rendered.conversation == [
        {
            "role": "user",
            "content": [{"type": "text", "text": rendered.prompt_text}],
        }
    ]
    assert adapter.negative_prompt.startswith("Vibrant colors, overexposed")
    source = Path("enactive/modeling/models/generator/input_normalizer.py").read_text(encoding="utf-8")
    assert "load_prompt_adapter" in source
    assert "load_prompt_module" not in source


def test_default_chat_recipe_renders_through_common_adapter() -> None:
    class _Processor:
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            assert conversation[-1]["role"] == "user"
            return "chat-prompt" if add_generation_prompt else "chat-full"

    adapter = load_prompt_adapter("scripts/configs/prompts/cot_4img.py")
    rendered = adapter.render_training_sample(
        processor=_Processor(),
        instruction="go forward",
        frames=[],
        sub_mode=1,
        assistant_text=None,
        lm_only_prompt=False,
    )
    assert rendered.prompt_text == "chat-prompt"
    assert rendered.full_text == "chat-prompt"


def test_navigation_context_prompt_has_no_implicit_default_mode() -> None:
    class _Processor:
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            return "rendered"

    for path in (
        "scripts/configs/prompts/cot_4img.py",
        "scripts/configs/prompts/cot_summary_4img.py",
        "scripts/configs/prompts/cot_progress_4img.py",
    ):
        adapter = load_prompt_adapter(path)
        assert not hasattr(adapter.prompt_module, "USER_PROMPT")
        assert not hasattr(adapter.prompt_module, "USER_PROMPT_INFERENCE")
        with pytest.raises(ValueError, match="explicit sub_mode"):
            adapter.render_training_sample(
                processor=_Processor(),
                instruction="go forward",
                frames=[],
                assistant_text=None,
                lm_only_prompt=False,
            )

        inference = adapter.render_sample(
            processor=_Processor(),
            instruction="go forward",
            frames=[],
            sub_mode=1,
            inference=True,
        )
        assert inference.user_text == "Instruction:\ngo forward"


def test_lm_only_vqa_uses_neutral_prompt_in_shared_collator() -> None:
    class _Tokenizer:
        padding_side = "right"

    class _Processor:
        tokenizer = _Tokenizer()

        def __init__(self):
            self.conversations = []

        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            self.conversations.append(conversation)
            return "vqa-prompt" if add_generation_prompt else "vqa-full"

    processor = _Processor()
    collator = VLACoTrainDataCollator(
        processor,
        include_goal_text_labels=True,
        prompt_path=CURRENT4_PROMPT,
        context_mix="",
    )
    images = [np.full((4, 4, 3), fill_value=value, dtype=np.uint8) for value in range(6)]
    result = collator._build_prompt_texts(
        batch={"action_input": {"state": torch.zeros(1, 1, 4)}},
        texts=["What color is the door?"],
        np_images=[images[-1]],
        np_videos=None,
        np_video_seqs=[images[:-1]],
        np_current_view_images=None,
        goal_texts=["The door is red."],
        features=[
            {
                "lm_only": True,
                "force_image_prompt": True,
                "vqa_prompt_image_count": len(images),
            }
        ],
        hist_codes_per_sample=[],
        sub_modes_per_sample=[],
        per_sample_labels=[True],
    )

    text_prompts, text_fulls, batch_images = result[:3]
    assert text_prompts == ["vqa-prompt"]
    assert text_fulls == ["vqa-full"]
    assert len(batch_images[0]) == len(images)
    conversation = processor.conversations[-1]
    assert [turn["role"] for turn in conversation] == ["system", "user", "assistant"]
    assert conversation[0]["content"] == [{"type": "text", "text": LM_ONLY_SYSTEM_PROMPT}]
    assert all(item["type"] == "image" for item in conversation[1]["content"][:-1])
    assert conversation[1]["content"][-1] == {
        "type": "text",
        "text": "What color is the door?",
    }
    assert conversation[2]["content"] == [{"type": "text", "text": "The door is red."}]
    prompt_text = "\n".join(
        str(item.get("text", ""))
        for turn in conversation[:2]
        for item in turn["content"]
    ).lower()
    assert "navigation" not in prompt_text
    assert "future trajectory" not in prompt_text
    assert "generate actions" not in prompt_text


def test_vqa_prompt_image_count_keeps_real_images_and_falls_back_to_one() -> None:
    class _Tokenizer:
        padding_side = "left"

    class _Processor:
        tokenizer = _Tokenizer()

        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            return "chat-prompt" if add_generation_prompt else "chat-full"

    collator = VLACoTrainDataCollator(
        _Processor(),
        prompt_path=CURRENT4_PROMPT,
        context_mix="",
    )
    frames = [np.full((4, 4, 3), fill_value=value, dtype=np.uint8) for value in range(4)]
    cases = (
        ({"vqa_prompt_image_count": 3}, [1, 2, 3]),
        ({}, [3]),
        ({"vqa_prompt_image_count": "invalid"}, [3]),
        ({"vqa_prompt_image_count": 0}, [3]),
        ({"vqa_prompt_image_count": -2}, [3]),
        ({"vqa_prompt_image_count": 99}, [0, 1, 2, 3]),
    )

    for count_feature, expected_values in cases:
        feature = {"lm_only": True, **count_feature}
        result = collator._build_prompt_texts(
            {"action_input": {"state": torch.zeros(1, 1, 4)}},
            ["What is visible?"],
            [frames[-1]],
            None,
            [frames[:-1]],
            None,
            ["A road."],
            [feature],
            [],
            [],
            [True],
        )
        selected_images = result[2][0]
        assert [int(image[0, 0, 0]) for image in selected_images] == expected_values


def test_runtime_prompt_can_override_checkpoint_recipe(tmp_path, monkeypatch) -> None:
    _write_runtime_checkpoint(tmp_path, prompt_path=INSTRUCTION_PROMPT)
    monkeypatch.setenv("EVAL_PROMPT_PATH", "scripts/configs/prompts/cot_4img.py")
    path, source = resolve_prompt_path(tmp_path, env_var="EVAL_PROMPT_PATH")
    assert path == "scripts/configs/prompts/cot_4img.py"
    assert source == "env:EVAL_PROMPT_PATH"


def test_runtime_prompt_resolves_repo_relative_checkpoint_recipe(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    checkpoint = tmp_path / "checkpoint"
    prompt = repo_root / "custom/prompts/test_recipe.py"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("MESSAGE_FORMAT = 'raw_text'\n", encoding="utf-8")
    _write_runtime_checkpoint(
        checkpoint,
        prompt_path="custom/prompts/test_recipe.py",
    )

    path, source = resolve_prompt_path(checkpoint, env_var=None, repo_root=repo_root)

    assert path == str(prompt)
    assert source == "model.config.prompt_path"


def test_runtime_prompt_resolves_config_when_model_path_is_weight_file(tmp_path) -> None:
    repo_root = tmp_path / "repo"
    checkpoint = tmp_path / "checkpoint"
    prompt = repo_root / "custom/prompts/test_recipe.py"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("MESSAGE_FORMAT = 'raw_text'\n", encoding="utf-8")
    _write_runtime_checkpoint(checkpoint, prompt_path="custom/prompts/test_recipe.py")

    path, source = resolve_prompt_path(
        checkpoint / "model.safetensors",
        env_var=None,
        repo_root=repo_root,
    )

    assert path == str(prompt)
    assert source == "model.config.prompt_path"


@pytest.mark.parametrize(
    ("legacy_name", "canonical_relative"),
    (
        ("openpi_pi05_joint_position_3view.py", INSTRUCTION_3VIEW_PROMPT),
        (
            "nothink_glx_2img.py",
            "scripts/configs/prompts/nothink_directional_cm_2img.py",
        ),
        (
            "nothink_glx_8img.py",
            "scripts/configs/prompts/nothink_directional_cm_8img.py",
        ),
    ),
)
def test_runtime_prompt_rejects_renamed_checkpoint_recipe(
    tmp_path,
    legacy_name: str,
    canonical_relative: str,
) -> None:
    repo_root = tmp_path / "repo"
    checkpoint = tmp_path / "checkpoint"
    prompt = repo_root / canonical_relative
    prompt.parent.mkdir(parents=True)
    prompt.write_text("PROMPT_SERIALIZATION = 'raw_text'\n", encoding="utf-8")
    _write_runtime_checkpoint(
        checkpoint,
        prompt_path=legacy_name,
    )

    with pytest.raises(FileNotFoundError, match="Checkpoint prompt"):
        resolve_prompt_path(checkpoint, env_var=None, repo_root=repo_root)


def test_openpi_state_instruction_recipe_formats_reference_state() -> None:
    adapter = load_prompt_adapter(STATE_INSTRUCTION_PROMPT)
    rendered = adapter.render_training_sample(
        processor=None,
        instruction="  pick_up\nblock  ",
        frames=[np.zeros((3, 4, 4), dtype=np.uint8)],
        state=torch.tensor([-1.0, -0.5, 0.0, 1.0]),
        lm_only_prompt=False,
    )
    assert rendered.prompt_text == "Task: pick up block, State: 0 64 128 255;\nAction: "
    assert len(rendered.images) == 1


def test_openpi_instruction_recipe_omits_state() -> None:
    adapter = load_prompt_adapter(INSTRUCTION_PROMPT)
    rendered = adapter.render_training_sample(
        processor=None,
        instruction="move_to_bowl",
        frames=[np.zeros((3, 4, 4), dtype=np.uint8)],
        state=torch.ones(8),
        lm_only_prompt=False,
    )
    assert rendered.prompt_text == "move to bowl\n"
    assert not adapter.allow_context_mix
    assert not adapter.uses_action_tokenizer
    runtime = adapter.resolve_runtime("none=1.0", recipe_name="openpi_pi05_instruction")
    assert runtime.context_mix == ""
    assert runtime.context_mode == "openpi_pi05_instruction"


def test_openpi_instruction_3view_recipe_uses_three_real_views() -> None:
    adapter = load_prompt_adapter(INSTRUCTION_3VIEW_PROMPT)
    assert adapter.prompt_module.NUM_UNDERSTANDER_IMAGES == 3
    rendered = adapter.render_training_sample(
        processor=None,
        instruction="place_red_cube",
        frames=[np.zeros((3, 4, 4), dtype=np.uint8)] * 3,
        state=torch.ones(14),
        lm_only_prompt=False,
    )
    assert rendered.prompt_text == "place red cube\n"
    assert len(rendered.images) == 3


def test_openpi_subtask_context_recipe_serializes_raw_labels_and_defaults_to_cot_fut_gen() -> None:
    adapter = load_prompt_adapter(SUBTASK_CONTEXT_3VIEW_PROMPT)
    assert adapter.prompt_serialization == "raw_text"
    assert adapter.prompt_module.NUM_UNDERSTANDER_IMAGES == 3
    assert adapter.allow_context_mix
    assert adapter.allow_goal_text_labels
    assert adapter.uses_action_tokenizer

    rendered = adapter.render_training_sample(
        processor=None,
        instruction="place_red_cube",
        frames=[np.zeros((3, 4, 4), dtype=np.uint8)] * 3,
        state=torch.ones(14),
        sub_mode=1,
        assistant_text="pick up red cube\n",
        lm_only_prompt=False,
    )
    assert rendered.prompt_text == "Task: place red cube\nSubtask: "
    assert rendered.full_text == "Task: place red cube\nSubtask: pick up red cube\n"
    assert len(rendered.images) == 3

    runtime = adapter.resolve_runtime(None, recipe_name="openpi_pi05_subtask_context_3view")
    assert runtime.context_mix == "cot_fut_gen=1.0"
    assert runtime.context_sub_mode == CONTEXT_SAMPLE_MODES["cot_fut_gen"]
    assert not runtime.generator_prompt_only
    assert runtime.infer_generate


def test_openpi_subtask_context_none_mode_matches_instruction_only_prompt() -> None:
    adapter = load_prompt_adapter(SUBTASK_CONTEXT_3VIEW_PROMPT)
    rendered = adapter.render_training_sample(
        processor=None,
        instruction="place_red_cube",
        frames=[np.zeros((3, 4, 4), dtype=np.uint8)] * 3,
        state=torch.ones(14),
        sub_mode=CONTEXT_SAMPLE_MODES["none"],
        lm_only_prompt=False,
    )
    runtime = adapter.resolve_runtime("none=1.0", recipe_name="openpi_pi05_subtask_context_3view")

    assert rendered.prompt_text == "place red cube\n"
    assert rendered.full_text == "place red cube\n"
    assert runtime.context_mix == "none=1.0"
    assert runtime.context_mode == "none"
    assert runtime.generator_prompt_only
    assert not runtime.infer_generate
    assert context_mix_uses_only_none("none=1.0")
    assert not context_mix_requires_cot_label("none=1.0")
    assert not context_mix_requires_future_tokens("none=1.0")


def test_openpi_subtask_context_collator_builds_label_without_point_goal() -> None:
    collator = VLACoTrainDataCollator(
        None,
        prompt_path=SUBTASK_CONTEXT_3VIEW_PROMPT,
        include_goal_text_labels=True,
        enable_prompt_only_branch_training=False,
        context_mix="cot_fut_gen=1.0",
    )

    goal_texts, cots, _, _, label_mask = collator._build_goal_texts(
        [{"cot": "pick_up_red_cube"}],
        {},
    )

    assert cots == ["pick_up_red_cube"]
    assert goal_texts == ["pick up red cube\n"]
    assert label_mask == [True]


def test_openpi_subtask_context_raw_inference_uses_default_and_explicit_modes() -> None:
    adapter = load_prompt_adapter(SUBTASK_CONTEXT_3VIEW_PROMPT)
    context = {
        "processor": None,
        "instructions": ["place_red_cube"],
        "states": [torch.zeros(14)],
        "batch_images": [[np.zeros((4, 4, 3), dtype=np.uint8)] * 3],
    }

    default_texts, _, _ = adapter._render_raw_text_inference_batch(**context)
    future_only_texts, _, _ = adapter._render_raw_text_inference_batch(
        **context,
        sub_mode=CONTEXT_SAMPLE_MODES["fut_only_gen"],
    )

    assert default_texts == ["Task: place red cube\nSubtask: "]
    assert future_only_texts == ["place red cube\n"]


def test_openpi_reference_cleaning_and_bins_are_prompt_functions() -> None:
    prompt_module = load_prompt_module(STATE_INSTRUCTION_PROMPT)
    assert prompt_module.clean_instruction(" a_b\nc ") == "a b c"
    values = np.asarray([-1.1, -1.0, 1.1], dtype=np.float32)
    assert prompt_module.discretize_state(values).tolist() == [-1, 0, 255]


def test_openpi_collator_uses_layout_without_chat_template() -> None:
    class _Tokenizer:
        padding_side = "left"

    class _Processor:
        tokenizer = _Tokenizer()

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("raw_text PROMPT_SERIALIZATION must not call apply_chat_template")

    collator = VLACoTrainDataCollator(
        _Processor(),
        include_goal_text_labels=False,
        prompt_path=INSTRUCTION_PROMPT,
        context_mix="",
    )
    front = np.zeros((3, 8, 8), dtype=np.uint8)
    wrist = np.ones((3, 8, 8), dtype=np.uint8)
    result = collator._build_prompt_texts(
        {"action_input": {"state": torch.zeros(1, 1, 8)}},
        ["pick_up_block"],
        [front],
        None,
        None,
        [np.stack([front, wrist])],
        ["must not be appended"],
        [{}],
        [],
        [],
        [False],
    )
    text_prompts, text_fulls, batch_images = result[:3]
    assert text_prompts == ["pick up block\n"]
    assert text_fulls == text_prompts
    assert len(batch_images[0]) == 2


def test_current4view_is_declarative_layout_with_front_fallback() -> None:
    class _Processor:
        def __init__(self):
            self.conversation = None

        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            assert add_generation_prompt
            self.conversation = conversation
            return "rendered"

    prompt_module = load_prompt_module(CURRENT4_PROMPT)
    assert not hasattr(prompt_module, "build_user_content")
    image = np.zeros((3, 4, 4), dtype=np.uint8)
    current_views = [np.full((3, 4, 4), fill_value=index, dtype=np.uint8) for index in range(4)]
    processor = _Processor()
    rendered = load_prompt_adapter(CURRENT4_PROMPT).render_sample(
        processor=processor,
        instruction="go forward",
        frames=[image],
        use_video_mode=True,
        current_image_only=True,
        current_view_images=current_views,
        current_view_names=("front", "left", "right", "rear"),
        inference=True,
    )
    content = processor.conversation[-1]["content"]
    assert len(rendered.images) == 4
    assert all(actual is expected for actual, expected in zip(rendered.images, current_views, strict=True))
    media = [item["image"] for item in content if item.get("type") == "image"]
    assert all(actual is expected for actual, expected in zip(media, current_views, strict=True))
    assert sum(item.get("type") == "text" for item in content) == 5

    fallback = load_prompt_adapter(CURRENT4_PROMPT).render_sample(
        processor=_Processor(),
        instruction="go forward",
        frames=[image],
        use_video_mode=True,
        current_image_only=True,
        current_view_images=[image],
        current_view_names=("front",),
        inference=True,
    )
    assert len(fallback.images) == 1


def test_openpi_libero_recipe_tokenizes_newline_separately() -> None:
    class _Tokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, *, add_special_tokens):
            self.calls.append((text, add_special_tokens))
            return [2, 10] if add_special_tokens else [20]

    class _ImageProcessor:
        def __call__(self, *, images, return_tensors):
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}

    processor = SimpleNamespace(
        image_token_id=99,
        image_seq_length=2,
        image_processor=_ImageProcessor(),
        tokenizer=_Tokenizer(),
    )
    inputs = build_paligemma_prompt_inputs(
        processor,
        texts=["pick up\n"],
        batch_images=[[object()]],
        padding=False,
        max_text_length=200,
    )
    assert inputs["input_ids"][0].tolist() == [99, 99, 2, 10, 20]
    assert processor.tokenizer.calls == [("pick up", True), ("\n", False)]


def test_openpi_base_recipe_does_not_append_a_trailing_token() -> None:
    class _Tokenizer:
        def __init__(self):
            self.calls = []

        def encode(self, text, *, add_special_tokens):
            self.calls.append((text, add_special_tokens))
            return [2, 10]

    class _ImageProcessor:
        def __call__(self, *, images, return_tensors):
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}

    processor = SimpleNamespace(
        image_token_id=99,
        image_seq_length=2,
        image_processor=_ImageProcessor(),
        tokenizer=_Tokenizer(),
    )
    text = "Task: pick block, State: 0 1;\nAction: "
    inputs = build_paligemma_prompt_inputs(
        processor,
        texts=[text],
        batch_images=[[object()]],
        padding=False,
        max_text_length=200,
    )
    assert inputs["input_ids"][0].tolist() == [99, 99, 2, 10]
    assert processor.tokenizer.calls == [(text, True)]


def test_openpi_recipe_builds_image_prefix_from_processor_contract() -> None:
    class _Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [2, 10] if add_special_tokens else [20]

    class _ImageProcessor:
        def __call__(self, *, images, return_tensors):
            assert len(images) == 2
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros(2, 3, 4, 4)}

    class _Processor:
        image_token_id = 99
        image_seq_length = 2
        image_processor = _ImageProcessor()
        tokenizer = _Tokenizer()

    image = np.zeros((3, 4, 4), dtype=np.uint8)
    adapter = load_prompt_adapter(INSTRUCTION_PROMPT)
    processor = _Processor()
    PaliGemmaBackend().prepare_processor_for_prompt(
        processor,
        model_config=SimpleNamespace(max_token_len=200),
    )
    formatted_texts = []
    inputs, _, _ = adapter.build_inference_inputs(
        default_builder=lambda: ({}, {}, None),
        processor=processor,
        instructions=["pick_up"],
        batch_images=[[image, image]],
        states=[None],
        device="cpu",
        visual_modes=None,
        formatted_texts=formatted_texts,
    )
    assert formatted_texts == ["pick up\n"]
    assert inputs["input_ids"][0].tolist() == [99, 99, 99, 99, 2, 10, 20]
    assert inputs["attention_mask"][0].tolist() == [1] * 7


def test_openpi_training_tokenization_uses_processor_contract() -> None:
    class _Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [2, 10] if add_special_tokens else [20]

    class _ImageProcessor:
        def __call__(self, *, images, return_tensors):
            assert len(images) == 2
            assert return_tensors == "pt"
            return {"pixel_values": torch.zeros(2, 3, 4, 4)}

    class _Processor:
        image_token_id = 99
        image_seq_length = 2
        image_processor = _ImageProcessor()
        tokenizer = _Tokenizer()

    image = np.zeros((3, 4, 4), dtype=np.uint8)
    processor = _Processor()
    PaliGemmaBackend().prepare_processor_for_prompt(
        processor,
        model_config=SimpleNamespace(max_token_len=200),
    )
    inputs, visual_inputs, prompt_ids, image_counts = load_prompt_adapter(INSTRUCTION_PROMPT).tokenize_training_batch(
        processor=processor,
        text_fulls=["pick up\n"],
        text_prompts=["pick up\n"],
        batch_images=[[image, image]],
        batch_video_seqs=[],
        batch_visual_memory_video_seqs=[],
        any_has_labels=False,
        enable_prompt_only_branch_training=False,
    )
    assert inputs["input_ids"][0].tolist() == [99, 99, 99, 99, 2, 10, 20]
    assert visual_inputs is None
    assert prompt_ids is None
    assert image_counts == [2]


def test_prompt_resolution_requires_explicit_recipe_and_honors_checkpoint_local_file(tmp_path):
    from enactive.core.checkpoint.loading import resolve_prompt_path

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="declare a prompt"):
        resolve_prompt_path(tmp_path, env_var=None, require_checkpoint=False)
    (tmp_path / "recipe.py").write_text("MESSAGE_FORMAT = 'raw_text'", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "recipe.py"}), encoding="utf-8")
    path, _ = resolve_prompt_path(tmp_path, env_var=None, require_checkpoint=False)
    assert Path(path) == tmp_path / "recipe.py"
    with pytest.raises(FileNotFoundError, match="Explicit prompt"):
        resolve_prompt_path(tmp_path, prompt_path=tmp_path / "missing.py", require_checkpoint=False)
    (tmp_path / "config.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        resolve_prompt_path(tmp_path, env_var=None, require_checkpoint=False)


@pytest.mark.parametrize("layout, declarations, message", [
    ([{"type": "text", "kind": "image"}], "", "type and .kind disagree"),
    ([{"type": "images", "optinal": True}], "", "unknown fields: optinal"),
    ([{"type": "current_views", "min_items": 3, "max_items": 2}], "", "max_items"),
    ([{"type": "current_views", "min_items": 2}], "CURRENT_VIEW_NAMES = ('front',)\n", "CURRENT_VIEW_NAMES"),
    ([{"type": "labeled_images", "labels": ["front", "front"]}], "", "distinct non-empty names"),
    ([{"type": "image", "source": "current_image"}], "NUM_UNDERSTANDER_IMAGES = 2\n", "fixed image slots"),
])
def test_prompt_layout_validation_happens_at_adapter_load(tmp_path, layout, declarations, message):
    recipe = tmp_path / "recipe.py"
    recipe.write_text(
        f'PROMPT_SERIALIZATION = "raw_text"\nSYSTEM_PROMPT = None\nUSER_CONTENT_LAYOUT = {layout!r}\n'
        f"{declarations}\ndef format_user_text(instruction, **context):\n    return instruction\n"
    )
    with pytest.raises(ValueError, match=message):
        load_prompt_adapter(str(recipe))


def test_prompt_derives_static_slot_count_and_preserves_kind_alias(tmp_path):
    from enactive.core.prompt.config import resolve_num_understander_images

    recipe = tmp_path / "recipe.py"
    recipe.write_text(
        'PROMPT_SERIALIZATION = "raw_text"\nSYSTEM_PROMPT = None\n'
        'USER_CONTENT_LAYOUT = [{"kind": "labeled_images", "source": "prompt_images", "labels": ("front", "wrist")}]\n'
        'def format_user_text(instruction, **context):\n    return instruction\n'
    )
    assert resolve_num_understander_images(str(recipe)) == 2
    adapter = load_prompt_adapter(str(recipe))
    frames = [object(), object()]
    assert adapter.render_sample(processor=None, instruction="move", frames=frames).images == frames
