from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    BatchFeature,
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    Gemma3ImageProcessor,
    Gemma3Processor,
    PreTrainedTokenizerFast,
)
from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.components.vlm import build_understander_backend, implemented_understander_backend_names
from enactive.modeling.components.vlm.base import infer_understander_backend_name_from_hf_config
from enactive.modeling.components.vlm.gemma3 import (
    Gemma3Backend,
    Gemma3DecoderAdapter,
    load_local_gemma3_processor,
    normalize_gemma3_config_dict,
)
from enactive.core.config.accelerate_materialization import model_fsdp_wrap_classes
from enactive.core.config.composition import selected_components
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.registry import registered_model_types
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import (
    LayerwiseFlowMatchingGenerator,
    create_sinusoidal_pos_embedding,
)
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.action_flow.runtime import (
    Pi05TrainingFeatureAdapter,
    build_pi05_policy_inputs,
)
from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_EAGER
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2,
)
from enactive.core.prompt.config import load_prompt_adapter
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from tools.opendm.convert_dm05_to_pi import (
    build_pi_import_config,
    load_mapped_source_weights,
    map_source_key,
)


def _tiny_gemma3_config() -> Gemma3Config:
    return Gemma3Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 16,
            "patch_size": 8,
        },
        mm_tokens_per_image=4,
        boi_token_index=120,
        eoi_token_index=121,
        image_token_index=122,
    )


def _source_config() -> dict:
    vlm_config = _tiny_gemma3_config().to_dict()
    action_config = dict(vlm_config["text_config"])
    action_config["hidden_size"] = 16
    action_config["intermediate_size"] = 48
    return {
        "model_type": "dm05",
        "vlm_config": vlm_config,
        "action_config": action_config,
        "action_dim": 4,
        "chunk_size": 2,
    }


def _write_tiny_gemma3_processor_assets(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tokens = [f"<token_{index}>" for index in range(128)]
    for index, token in (
        (0, "<pad>"),
        (1, "<eos>"),
        (2, "<bos>"),
        (3, "<unk>"),
        (120, "<start_of_image>"),
        (121, "<end_of_image>"),
        (122, "<image_soft_token>"),
    ):
        tokens[index] = token
    tokenizer_backend = Tokenizer(
        WordLevel(
            {token: index for index, token in enumerate(tokens)},
            unk_token="<unk>",
        )
    )
    tokenizer_backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "<start_of_turn>{{ message['role'] }}\n"
        "{% for item in message['content'] %}"
        "{% if item['type'] == 'image' %}<start_of_image>"
        "{% else %}{{ item['text'] }}\n{% endif %}"
        "{% endfor %}<end_of_turn>\n{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
    )
    tokenizer.save_pretrained(root)
    tokenizer_config_path = root / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    tokenizer_config["processor_class"] = "Gemma3Processor"
    tokenizer_config["model_specific_special_tokens"] = {
        "boi_token": "<start_of_image>",
        "eoi_token": "<end_of_image>",
        "image_token": "<image_soft_token>",
    }
    tokenizer_config.update(tokenizer_config["model_specific_special_tokens"])
    tokenizer_config.pop("extra_special_tokens", None)
    tokenizer_config_path.write_text(json.dumps(tokenizer_config), encoding="utf-8")
    Gemma3ImageProcessor(
        size={"height": 448, "width": 448},
        do_pan_and_scan=False,
    ).save_pretrained(root)
    (root / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Gemma3Processor",
                "image_seq_length": 4,
            }
        ),
        encoding="utf-8",
    )


def _pi_config(tmp_path, *, include_history: bool = False) -> object:
    config = build_pi_import_config(
        source_config=_source_config(),
        source_path=str(tmp_path / "external-source"),
        torch_dtype=torch.float32,
    )
    if include_history:
        config.visual_memory = {
            "type": "video_vit", "temporal_attn_mode": "same_patch",
            "temporal_weight_sharing": "shared", "temporal_placement": "before_spatial",
            "pose_dim": 0,
            "history": {
                "num_frames": 3, "interval_seconds": 1.0,
                "views": ["base"],
            },
        }
    return config


def test_dm05_import_identity_is_pi_with_gemma3_backend(tmp_path) -> None:
    config = _pi_config(tmp_path)
    payload = config.to_dict()

    assert config.model_type == "layerwise"
    assert payload["model_type"] == "layerwise"
    assert payload["understander_backend"] == "gemma3"
    assert payload["vlm_config"]["backend"] == "gemma3"
    assert payload["state_input_mode"] == "und"
    assert payload["dit_config"]["generator_cfg"]["state_input_mode"] == "und"
    assert payload["understander_state_prompt_dims"] == 14
    assert payload["dit_config"]["generator_cfg"]["vlm_und_causal"] is True
    assert config.operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    generator_config = payload["dit_config"]["generator_cfg"]
    assert generator_config["generator_hidden_size"] == 16
    assert generator_config["generator_intermediate_size"] == 48
    assert generator_config["hidden_size"] == 16
    assert generator_config["diffusion_model_cfg"]["output_dim"] == 16
    assert generator_config["flow_matching_padding_mode"] == "valid_only"
    assert "pi_operator_contract" not in payload
    assert payload["vlm_config"]["attn_implementation"]["text_config"] == "eager"
    assert "dm05" not in json.dumps(payload).lower()
    assert "dm05" not in implemented_understander_backend_names()
    assert "dm05" not in registered_model_types()
    assert isinstance(build_understander_backend("gemma3"), Gemma3Backend)
    assert infer_understander_backend_name_from_hf_config(_tiny_gemma3_config()) == "gemma3"
    assert selected_components(
        {"model": {"model_type": "layerwise", "generator_core": "action_flow", "understander_backend": "gemma3"}}
    )["vlm_backend"] == ["gemma3"]
    assert model_fsdp_wrap_classes(
        {"model": {"model_type": "layerwise", "generator_core": "action_flow", "understander_backend": "gemma3"}}
    ) == ("Gemma3DecoderLayer", "SiglipEncoderLayer")


def test_dm05_import_rejects_suffix_kv_shape_mismatch(tmp_path) -> None:
    source = _source_config()
    source["action_config"]["num_key_value_heads"] = 1

    with pytest.raises(ValueError, match="num_key_value_heads"):
        build_pi_import_config(
            source_config=source,
            source_path=str(tmp_path / "external-source"),
            torch_dtype=torch.float32,
        )


def test_gemma3_processor_normalizes_transformers5_special_token_metadata(tmp_path) -> None:
    source = tmp_path / "source-processor"
    _write_tiny_gemma3_processor_assets(source)

    processor = load_local_gemma3_processor(source)

    assert processor.image_seq_length == 4
    assert processor.image_token_id == 122
    assert processor.tokenizer.boi_token_id == 120
    assert processor.tokenizer.eoi_token_id == 121

    exported = tmp_path / "exported-processor"
    processor.save_pretrained(exported)
    reloaded = Gemma3Processor.from_pretrained(exported, trust_remote_code=False)
    assert reloaded.image_token_id == 122
    assert reloaded.image_seq_length == 4
    saved_tokenizer_config = json.loads(
        (exported / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert saved_tokenizer_config["extra_special_tokens"] == {
        "boi_token": "<start_of_image>",
        "eoi_token": "<end_of_image>",
        "image_token": "<image_soft_token>",
    }


def test_dm05_chat_prompt_matches_training_and_online_with_14_state_bins(tmp_path) -> None:
    processor_root = tmp_path / "processor"
    _write_tiny_gemma3_processor_assets(processor_root)
    processor = load_local_gemma3_processor(processor_root)
    processor.image_processor.do_pan_and_scan = False
    prompt_path = "scripts/configs/prompts/cobot_joint_state_3view.py"
    prompt_adapter = load_prompt_adapter(prompt_path)
    assert prompt_adapter.uses_processor_collation("")
    assert not prompt_adapter.processor_add_special_tokens
    physical_state = np.linspace(-0.93, 0.87, 14, dtype=np.float32)
    padded_state = np.pad(physical_state, (0, 18))
    state = torch.from_numpy(padded_state).reshape(1, 1, 32)
    frames = [
        np.full((8, 8, 3), fill_value=value, dtype=np.uint8)
        for value in (0, 64, 128)
    ]
    collator = VLACoTrainDataCollator(
        processor,
        prompt_path=prompt_path,
        state_input_mode="und",
        understander_state_prompt_dims=14,
        context_mix="",
        include_goal_text_labels=False,
    )
    prompt_parts = collator._build_prompt_texts(
        batch={"action_input": {"state": state}},
        texts=["fold_the_cloth"],
        np_images=[frames[-1]],
        np_videos=None,
        np_video_seqs=[frames[:2]],
        np_current_view_images=None,
        goal_texts=[""],
        features=[{}],
        hist_codes_per_sample=[],
        sub_modes_per_sample=[],
        per_sample_labels=[False],
    )
    text_prompts, text_fulls, batch_images, batch_videos, memory_videos = prompt_parts[:5]
    rendered_text = text_prompts[0]
    assert rendered_text.index("Robot: Aloha") < rendered_text.index("Overall speed: 0.5")
    assert rendered_text.index("Overall speed: 0.5") < rendered_text.index("Task: fold the cloth.")
    assert rendered_text.index("Task: fold the cloth.") < rendered_text.index("Head image:")
    assert rendered_text.index("Head image:") < rendered_text.index("Left wrist image:")
    assert rendered_text.index("Left wrist image:") < rendered_text.index("Right wrist image:")
    assert rendered_text.index("Right wrist image:") < rendered_text.index("States:")
    assert "Task: fold the cloth.\nHead image:" in rendered_text
    state_text = rendered_text.split("States:", 1)[1].split("<end_of_turn>", 1)[0]
    actual_state_bins = [int(value) for value in state_text.split()]
    expected_state_bins = np.floor(((physical_state + 1.0) / 2.0) * 255).astype(np.int64)
    assert actual_state_bins == expected_state_bins.tolist()
    assert ";" not in state_text

    training_inputs, _, _, _ = collator._tokenize_prompts(
        text_prompts,
        text_fulls,
        batch_images,
        batch_videos,
        memory_videos,
        False,
    )
    model = type("RuntimeModel", (), {})()
    model.config = ActionFlowConfig(
        state_input_mode="und",
        understander_state_prompt_dims=14,
    )
    model._pi05_policy_tokenizer = None
    model._pi05_policy_image_token_id = processor.image_token_id
    model._pi05_policy_image_seq_len = processor.image_seq_length
    model._pi05_policy_max_token_len = 200
    model._pi05_policy_normalizer = type(
        "IdentityNormalizer",
        (),
        {"normalize_state": staticmethod(lambda value: np.asarray(value, dtype=np.float32))},
    )()
    model._pi05_policy_prompt_adapter = prompt_adapter
    model._pi05_policy_prompt_runtime = prompt_adapter.resolve_runtime(None)
    model.understander_processor = processor
    online_inputs = build_pi05_policy_inputs(
        model,
        instruction="fold_the_cloth",
        rgb_views={
            "base": frames[0],
            "left_wrist": frames[1],
            "right_wrist": frames[2],
        },
        proprio_state=physical_state,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(
        online_inputs["input_ids"],
        torch.as_tensor(training_inputs["input_ids"]),
    )
    assert tuple(online_inputs["pixel_values"].shape) == (3, 3, 448, 448)
    assert tuple(np.asarray(training_inputs["pixel_values"]).shape) == (3, 3, 448, 448)
    assert "token_type_ids" in online_inputs
    assert int((online_inputs["token_type_ids"] == 1).sum()) == 3 * processor.image_seq_length

    stats = {
        key: {
            "q01": [-1.0] * 14 + [0.0] * 18,
            "q99": [1.0] * 14 + [0.0] * 18,
            "valid_dim": 14,
        }
        for key in ("state", "action")
    }
    feature_adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None,
        norm_stats=stats,
        image_token_id=processor.image_token_id,
        image_seq_len=processor.image_seq_length,
        image_size=448,
        prompt_collator_enabled=True,
    )

    def training_feature(instruction: str, frame_index: int):
        return feature_adapter(
            {
                "rgb_views": {
                    "base": frames[0],
                    "left_wrist": frames[1],
                    "right_wrist": frames[2],
                },
                "state": physical_state,
                "actions": np.zeros((2, 14), dtype=np.float32),
                "instruction": instruction,
                "cot": instruction.replace("_", " "),
                "sample_meta": {
                    "source": "dm05-test",
                    "episode_index": 0,
                    "frame_index": frame_index,
                    "action_is_pad": [False, False],
                },
            }
        )

    full_batch = collator(
        [
            training_feature("fold_the_cloth", 0),
            training_feature(
                "carefully fold the cloth in half and align every corner",
                1,
            ),
        ]
    )
    assert isinstance(full_batch["pixel_values"], torch.Tensor)
    assert tuple(full_batch["pixel_values"].shape) == (6, 3, 448, 448)
    assert tuple(full_batch["input_ids"].shape[:1]) == (2,)
    token_lengths = full_batch["attention_mask"].sum(dim=1)
    assert int(token_lengths[0]) != int(token_lengths[1])
    single_ids = torch.as_tensor(training_inputs["input_ids"][0])
    torch.testing.assert_close(full_batch["input_ids"][0, : len(single_ids)], single_ids)
    for row, mask in zip(
        full_batch["input_ids"],
        full_batch["attention_mask"],
        strict=True,
    ):
        assert int((row[mask.bool()] == processor.image_token_id).sum()) == (
            3 * processor.image_seq_length
        )
        assert torch.all(row[~mask.bool()] == processor.tokenizer.pad_token_id)

    labeled_prompts = [
        prompt_adapter.render_sample(
            processor=processor,
            instruction=instruction,
            prompt_images=frames,
            state=physical_state,
            assistant_text=assistant_text,
        )
        for instruction, assistant_text in (
            ("fold the cloth", "done"),
            ("carefully fold the cloth in half", "the cloth is folded in half"),
        )
    ]
    labeled_full, _, labeled_prompt_ids, _ = prompt_adapter.tokenize_training_batch(
        processor=processor,
        text_fulls=[item.full_text for item in labeled_prompts],
        text_prompts=[item.prompt_text for item in labeled_prompts],
        batch_images=[item.images for item in labeled_prompts],
        batch_video_seqs=[None, None],
        batch_visual_memory_video_seqs=[],
        any_has_labels=True,
        enable_prompt_only_branch_training=False,
    )
    labeled_sequences = collator._build_token_sequences(
        labeled_full["input_ids"],
        labeled_prompt_ids,
        [True, True],
        True,
        [],
        [],
        [],
        [],
        -1,
    )
    for full_ids, prompt_ids, labels in zip(
        labeled_full["input_ids"],
        labeled_prompt_ids,
        labeled_sequences["labels"],
        strict=True,
    ):
        assert full_ids[: len(prompt_ids)] == prompt_ids
        assert torch.all(labels[: len(prompt_ids)] == -100)
        assert labels[len(prompt_ids) :].tolist() == full_ids[len(prompt_ids) :]


def test_pi_path_is_one_composable_prefix_kv_suffix_attention_path() -> None:
    config = ActionFlowConfig(
        model_type="layerwise", generator_core="action_flow",
        understander_backend="gemma3",
        state_input_mode="und",
        adarms_layout="split_per_norm",
        generator_attention_layout="match_understander",
        operators={
            "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            "gelu": GELU_FLAX_TANH_EAGER,
        },
    )
    serialized = config.to_dict()
    assert serialized["model_type"] == "layerwise"
    assert "pi_operator_contract" not in serialized
    assert "pi_operator_contract" not in serialized["dit_config"]["generator_cfg"]


def test_auto_understander_backend_preserves_nested_backend_contract() -> None:
    config = ActionFlowConfig(
        model_type="layerwise", generator_core="action_flow",
        understander_backend="auto",
        vlm_config={"backend": "gemma3"},
    )

    assert config.understander_backend == "gemma3"
    assert config.vlm_config["backend"] == "gemma3"


def test_gemma3_pi_model_config_is_explicit_and_source_neutral() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/configs/models/enactive_layerwise__gemma3_action_native_und_state.yaml"
    )
    model = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]

    assert model["model_type"] == "layerwise"
    assert model["understander_backend"] == "gemma3"
    assert model["state_input_mode"] == "und"
    assert model["adarms_layout"] == "split_per_norm"
    assert model["operators"]["mot_attention"] == {"numerics": "scaled_dot_product", "backend": "torch_sdpa"}
    assert "dm05" not in json.dumps(model).lower()

    default_config = Gemma3Config()
    default_pi = Gemma3Backend().build_action_flow_config_dict(
        vlm_config=default_config,
        vlm_path="output/gemma3-4b-it",
        torch_dtype=torch.bfloat16,
        device="cpu",
    )
    assert default_pi["model_type"] == "layerwise"
    assert default_pi["dit_config"]["generator_cfg"]["und_embedding_dim"] == 2304
    assert default_pi["dit_config"]["generator_cfg"]["diffusion_model_cfg"]["attention_head_dim"] == 256
    assert default_pi["vlm_config"]["attn_implementation"] == {
        "": "auto",
        "text_config": "auto",
        "vision_config": "auto",
    }


def test_gemma3_attention_auto_resolves_text_and_vision_independently() -> None:
    backend = Gemma3Backend()
    resolved = backend.resolve_attention_implementation(
        {"": "auto", "text_config": "auto", "vision_config": "auto"},
        torch_dtype=torch.float32,
    )

    assert resolved[""] == resolved["text_config"]
    assert resolved["text_config"] == "sdpa"
    # FA2 is never selected for an FP32 vision tower; the MoT selector is not
    # involved in this decision.
    assert resolved["vision_config"] == "sdpa"

    explicit = backend.resolve_attention_implementation(
        {"text_config": "sdpa", "vision_config": "flash_attention_2"},
        torch_dtype=torch.bfloat16,
    )
    assert explicit == {
        "": "sdpa",
        "text_config": "sdpa",
        "vision_config": "flash_attention_2",
    }


def test_dm05_import_preserves_explicit_vision_attention_request(tmp_path) -> None:
    config = build_pi_import_config(
        source_config=_source_config(),
        source_path=str(tmp_path / "external-source"),
        torch_dtype=torch.float32,
        vision_attention=VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2.to_dict(),
    )
    payload = config.to_dict()
    attention = payload["vlm_config"]["attn_implementation"]
    assert attention == {
        "": "eager",
        "text_config": "eager",
    }
    assert payload["operators"]["vision_attention"] == {
        "numerics": "provider_default", "backend": "flash_attention_2",
    }

    alias_config = build_pi_import_config(
        source_config=_source_config(),
        source_path=str(tmp_path / "external-source-alias"),
        torch_dtype=torch.float32,
        vision_attention=VISION_ATTENTION_PROVIDER_FLASH_ATTENTION_2.to_dict(),
    )
    assert alias_config.to_dict()["operators"]["vision_attention"] == payload["operators"]["vision_attention"]


def test_opendm_transformers5_rope_config_is_normalized_without_changing_identity(tmp_path) -> None:
    source = _source_config()
    rope_parameters = {
        "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
    }
    source["vlm_config"]["text_config"]["rope_parameters"] = rope_parameters
    source["action_config"]["rope_parameters"] = rope_parameters
    normalized = normalize_gemma3_config_dict(source["vlm_config"])
    assert normalized["text_config"]["rope_theta"] == 1_000_000.0
    assert normalized["text_config"]["rope_local_base_freq"] == 10_000.0
    native_root = tmp_path / "native-gemma3"
    native_root.mkdir()
    (native_root / "config.json").write_text(
        json.dumps(source["vlm_config"]),
        encoding="utf-8",
    )
    loaded = Gemma3Backend().load_config(str(native_root))
    assert loaded.text_config.rope_theta == 1_000_000.0
    assert loaded.text_config.rope_local_base_freq == 10_000.0

    config = build_pi_import_config(
        source_config=source,
        source_path=str(tmp_path / "external-source"),
        torch_dtype=torch.float32,
    )
    assert config.model_type == "layerwise"
    assert config.understander_backend == "gemma3"
    assert (
        config.dit_config["generator_cfg"]["flow_matching_padding_mode"]
        == "valid_only"
    )


def test_gemma3_decoder_adapter_preserves_native_layer_math() -> None:
    torch.manual_seed(11)
    model = Gemma3ForConditionalGeneration(_tiny_gemma3_config())
    adapter = Gemma3DecoderAdapter(model)
    layers = adapter.layers(adapter.und_model)

    backend = Gemma3Backend()
    context = backend.create_und_context_builder(model).build(torch.tensor([[3, 4, 5]]))
    assert context["position_ids"].tolist() == [[0, 1, 2]]
    assert adapter.q_norm_path == "self_attn.q_norm"
    assert adapter.k_norm_path == "self_attn.k_norm"

    hidden = torch.randn(1, 3, 32)
    position_ids = torch.tensor([[0, 7, 23]])
    rope = adapter.rotary_embeddings(adapter.und_model, hidden, position_ids)
    global_rope = rope["full_attention"]
    local_rope = rope["sliding_attention"]
    query = torch.randn(1, 4, 3, 8)
    key = torch.randn(1, 2, 3, 8)
    sliding_q, sliding_k = adapter.apply_rotary(layers[0], query, key, (global_rope, local_rope))
    full_q, full_k = adapter.apply_rotary(layers[1], query, key, (global_rope, local_rope))
    expected_sliding = apply_rotary_pos_emb(query, key, *local_rope)
    expected_full = apply_rotary_pos_emb(query, key, *global_rope)
    torch.testing.assert_close(sliding_q, expected_sliding[0])
    torch.testing.assert_close(sliding_k, expected_sliding[1])
    torch.testing.assert_close(full_q, expected_full[0])
    torch.testing.assert_close(full_k, expected_full[1])

    attention = torch.randn(1, 3, 32)
    expected_attention = layers[0].post_attention_layernorm(layers[0].self_attn.o_proj(attention))
    torch.testing.assert_close(adapter.split_adarms_attention_output(layers[0], attention), expected_attention)
    mlp_input = torch.randn(1, 3, 32)
    expected_mlp = layers[0].post_feedforward_layernorm(layers[0].mlp(mlp_input))
    torch.testing.assert_close(adapter.split_adarms_mlp_output(layers[0], mlp_input), expected_mlp)

    class CombinedRotary(torch.nn.Module):
        def __init__(self, global_rotary, local_rotary) -> None:
            super().__init__()
            self.global_rotary = global_rotary
            self.local_rotary = local_rotary

        def forward(self, states, ids, layer_type=None):
            rotary = self.local_rotary if layer_type == "sliding_attention" else self.global_rotary
            return rotary(states, ids)

    text_model = adapter.und_model
    combined_rotary = CombinedRotary(text_model.rotary_emb, text_model.rotary_emb_local)
    delattr(text_model, "rotary_emb_local")
    text_model.rotary_emb = combined_rotary
    combined_rope = adapter.rotary_embeddings(text_model, hidden, position_ids)
    torch.testing.assert_close(combined_rope["full_attention"][0], global_rope[0])
    torch.testing.assert_close(combined_rope["sliding_attention"][0], local_rope[0])

    visual_context = backend.create_und_context_builder(model).build(
        torch.tensor([[122, 122, 122, 122, 3]]),
        pixel_values=torch.randn(1, 3, 16, 16),
    )
    assert visual_context["inputs_embeds"].shape == (1, 5, 32)
    assert visual_context["visual_pos_masks"].tolist() == [[True, True, True, True, False]]
    native_mask = visual_context["understander_attention_mask"]
    assert native_mask.shape == (1, 5, 5)
    assert native_mask[0, :4, :4].all()
    assert not native_mask[0, :4, 4].any()
    assert native_mask[0, 4].all()

    oov_config = _tiny_gemma3_config()
    oov_config.image_token_index = 200
    oov_model = Gemma3ForConditionalGeneration(oov_config)
    oov_context = Gemma3Backend().create_und_context_builder(oov_model).build(
        torch.tensor([[200, 200, 200, 200, 3]]),
        pixel_values=torch.randn(1, 3, 16, 16),
    )
    assert oov_context["inputs_embeds"].shape == (1, 5, 32)


def test_gemma3_prefix_matches_hf_eager_cache_from_vlm_config() -> None:
    torch.manual_seed(19)
    dtype = torch.bfloat16
    model = Gemma3ForConditionalGeneration(_tiny_gemma3_config()).to(dtype=dtype).eval()
    backend = Gemma3Backend()
    adapter = backend.create_layer_aligned_decoder_adapter(model)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            state_input_mode="und",
            adarms_layout="split_per_norm",
            operators={"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA},
        )
    )
    flow.bind_vlm(model, decoder_adapter=adapter)
    flow.to(dtype=dtype).eval()
    context = backend.create_und_context_builder(model).build(torch.tensor([[3, 4, 5]]))
    model.config._attn_implementation = "eager"
    adapter.und_model.config._attn_implementation = "eager"

    target_cache, _, _ = flow._encode_prefix(context)
    mask = context["understander_attention_mask"]
    attention_bias = torch.zeros(
        (1, 1, mask.shape[-2], mask.shape[-1]),
        dtype=dtype,
    )
    attention_bias.masked_fill_(~mask[:, None], torch.finfo(dtype).min)
    language_model = adapter.und_model
    previous_attention = language_model.config._attn_implementation
    try:
        language_model.config._attn_implementation = "eager"
        expected = language_model(
            inputs_embeds=context["inputs_embeds"],
            attention_mask=attention_bias,
            position_ids=context["position_ids"],
            use_cache=True,
        )
    finally:
        language_model.config._attn_implementation = previous_attention

    expected_cache = [(layer.keys, layer.values) for layer in expected.past_key_values.layers]
    assert len(target_cache) == len(expected_cache)
    for actual, reference in zip(target_cache, expected_cache, strict=True):
        torch.testing.assert_close(actual[0], reference[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(actual[1], reference[1], rtol=0.0, atol=0.0)


def test_gemma3_generic_config_composition_matches_numeric_boundaries() -> None:
    torch.manual_seed(23)
    dtype = torch.bfloat16
    model = Gemma3ForConditionalGeneration(_tiny_gemma3_config()).to(dtype=dtype).eval()
    backend = Gemma3Backend()
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            state_input_mode="und",
            adarms_layout="split_per_norm",
        )
    )
    flow.bind_vlm(model, decoder_adapter=backend.create_layer_aligned_decoder_adapter(model))
    flow.to(dtype=dtype).eval()

    actions = torch.randn(1, 2, 4, dtype=dtype)
    time = torch.tensor([0.1234567], dtype=torch.float32)
    action_features, condition = flow._build_action_gen(actions, time)

    expected_features = torch.nn.functional.linear(
        actions.float(),
        flow.action_in_proj.weight.float(),
        flow.action_in_proj.bias.float(),
    ).to(dtype=dtype)
    time_embedding = create_sinusoidal_pos_embedding(
        time,
        dimension=32,
        min_period=4e-3,
        max_period=4.0,
        calculation_dtype=torch.float32,
    )
    expected_hidden = torch.nn.functional.silu(
        torch.nn.functional.linear(
            time_embedding,
            flow.action_time_mlp_in.weight.float(),
            flow.action_time_mlp_in.bias.float(),
        )
    )
    expected_condition = torch.nn.functional.linear(
        expected_hidden,
        flow.action_time_mlp_out.weight.float(),
        flow.action_time_mlp_out.bias.float(),
    )

    torch.testing.assert_close(action_features, expected_features, rtol=0.0, atol=0.0)
    torch.testing.assert_close(condition, torch.nn.functional.silu(expected_condition), rtol=0.0, atol=0.0)
    assert action_features.dtype == dtype
    assert condition.dtype == torch.float32

    projected = flow._project_action_output(torch.randn(1, 2, 32, dtype=dtype))
    assert projected.dtype == torch.float32


def test_pi_config_round_trip_preserves_typed_operator_selection() -> None:
    config = ActionFlowConfig(
        model_type="layerwise", generator_core="action_flow",
        understander_backend="gemma3",
        operators={"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA},
    )
    serialized = config.to_dict()

    generator_cfg = serialized["dit_config"]["generator_cfg"]
    assert "pi_operator_contract" not in serialized
    assert "pi_operator_contract" not in generator_cfg

    restored = ActionFlowConfig.from_dict(serialized)
    assert restored.operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA


def test_retired_pi_operator_fields_require_checkpoint_migration() -> None:
    current = ActionFlowConfig().to_dict()
    axes = {
        "understander_attention_implementation": "eager",
        "action_projection_compute_dtype": "fp32",
        "time_embedding_calculation_dtype": "fp32",
        "time_input_dtype": "native",
        "time_mlp_compute_dtype": "native",
    }
    with pytest.raises(ValueError, match="Retired Pi operator fields"):
        ActionFlowConfig.from_dict({**current, **axes})
    with pytest.raises(ValueError, match="Retired Pi operator fields"):
        ActionFlowConfig.from_dict(
            {**current, "dit_config": {"generator_cfg": axes}}
        )


def test_gemma3_backend_materializes_directly_in_requested_dtype() -> None:
    backend = Gemma3Backend()
    default_dtype = torch.get_default_dtype()
    model, dtype = backend.load_model_from_config(
        {
            "vl_config": _tiny_gemma3_config().to_dict(),
            "dtype": "bfloat16",
        }
    )

    assert dtype == torch.bfloat16
    assert next(model.parameters()).dtype == torch.bfloat16
    assert model.config._attn_implementation in {"flex_attention", "sdpa"}
    assert model.config.text_config._attn_implementation == model.config._attn_implementation
    assert model.config.vision_config._attn_implementation in {"flash_attention_2", "sdpa"}
    assert torch.get_default_dtype() == default_dtype


def test_gemma3_nested_attention_map_reaches_vision_tower() -> None:
    backend = Gemma3Backend()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, _ = backend.load_model_from_config(
        {
            "vl_config": _tiny_gemma3_config().to_dict(),
            "dtype": dtype,
            "attn_implementation": {
                "": "sdpa",
                "text_config": "sdpa",
                "vision_config": "sdpa",
            },
        }
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=dtype)
    image_features = model.model.get_image_features(
        torch.randn(1, 3, 16, 16, device=device, dtype=dtype)
    )
    assert image_features.shape == (1, 4, 32)
    assert torch.isfinite(image_features).all()


def test_gemma3_pi_forward_uses_the_shared_prefix_suffix_path() -> None:
    torch.manual_seed(13)
    model = Gemma3ForConditionalGeneration(_tiny_gemma3_config())
    backend = Gemma3Backend()
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=32,
            generator_intermediate_size=64,
            adarms_layout="split_per_norm",
            num_inference_timesteps=2,
        )
    )
    flow.bind_vlm(model, decoder_adapter=backend.create_layer_aligned_decoder_adapter(model))
    flow.gradient_checkpointing_enable({"use_reentrant": False})
    context = backend.create_und_context_builder(model).build(torch.tensor([[3, 4, 5]]))
    output = flow(
        BatchFeature({"pi_und_context": context}),
        BatchFeature({}),
        BatchFeature(
            {
                "action": torch.randn(1, 2, 4),
                "action_mask": torch.ones(1, 2, 4, dtype=torch.bool),
                "state": torch.zeros(1, 1, 4),
            }
        ),
        noise=torch.zeros(1, 2, 4),
        time=torch.tensor([0.5]),
    )

    assert flow._vlm_und_causal() is True
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert flow.action_in_proj.weight.grad is not None


def test_gemma3_valid_only_flow_masks_padding_before_the_action_expert() -> None:
    torch.manual_seed(29)
    model = Gemma3ForConditionalGeneration(_tiny_gemma3_config())
    backend = Gemma3Backend()
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            state_input_mode="und",
            generator_hidden_size=32,
            generator_intermediate_size=64,
            adarms_layout="split_per_norm",
            flow_matching_padding_mode="valid_only",
        )
    )
    flow.bind_vlm(model, decoder_adapter=backend.create_layer_aligned_decoder_adapter(model))
    context = backend.create_und_context_builder(model).build(torch.tensor([[3, 4, 5]]))
    actions = torch.randn(1, 2, 4)
    noise = torch.randn_like(actions)
    action_mask = torch.ones_like(actions, dtype=torch.bool)
    action_mask[..., 3] = False
    time = torch.tensor([0.625])
    captured = {}
    original_build_action_gen = flow._build_action_gen

    def capture_action_gen(noisy_trajectory, token_time):
        captured["noisy_trajectory"] = noisy_trajectory.detach().clone()
        return original_build_action_gen(noisy_trajectory, token_time)

    flow._build_action_gen = capture_action_gen
    output = flow(
        BatchFeature({"pi_und_context": context}),
        BatchFeature({}),
        BatchFeature(
            {
                "action": actions,
                "action_mask": action_mask,
                "state": torch.zeros(1, 1, 4),
            }
        ),
        noise=noise,
        time=time,
    )

    expected_noisy = (
        time[:, None, None] * noise
        + (1.0 - time[:, None, None]) * (actions * action_mask)
    ) * action_mask
    torch.testing.assert_close(captured["noisy_trajectory"], expected_noisy)
    output["loss"].backward()
    assert torch.count_nonzero(flow.action_out_proj.weight.grad[3]).item() == 0


def _target_to_source_key(target_key: str) -> str | None:
    if target_key.startswith("understander."):
        return "model.vlm." + target_key[len("understander.") :]
    layer_prefix = "generator.flow_model.generator_model.layers."
    if target_key.startswith(layer_prefix):
        return "model.action_expert.layers." + target_key[len(layer_prefix) :]
    module_map = {
        "generator.flow_model.adarms_input_proj.": "model.action_expert.input_time_modulators.",
        "generator.flow_model.adarms_post_proj.": "model.action_expert.mlp_time_modulators.",
        "generator.flow_model.adarms_final_proj.": "model.action_expert.final_time_modulator.",
        "generator.flow_model.action_in_proj.": "model.action_in_proj.",
        "generator.flow_model.action_out_proj.": "model.action_out_proj.",
        "generator.flow_model.action_time_mlp_in.": "model.time_mlp_in.",
        "generator.flow_model.action_time_mlp_out.": "model.time_mlp_out.",
    }
    for target_prefix, source_prefix in module_map.items():
        if target_key.startswith(target_prefix):
            return source_prefix + target_key[len(target_prefix) :]
    return None


def test_opendm_tensor_namespace_imports_into_pi_modules(tmp_path) -> None:
    torch.manual_seed(17)
    model = LayerwiseModel(_pi_config(tmp_path))
    context = model.understander_runtime.build_context(input_ids=torch.tensor([[3, 4, 5]]))
    refreshed = model._insert_understander_tokens(context, torch.randn(1, 2, 32))
    assert refreshed["understander_attention_mask"].shape == (1, 5, 5)

    expected = {}
    source_state = {}
    for target_key, value in model.state_dict().items():
        # Gemma3 serializes one side of this tied pair; exercise that layout.
        if target_key == "understander.lm_head.weight":
            continue
        source_key = _target_to_source_key(target_key)
        if source_key is None:
            continue
        replacement = torch.randn_like(value) if value.is_floating_point() else value.clone()
        source_state[source_key] = replacement.clone()
        expected[target_key] = replacement
    source_root = tmp_path / "source"
    source_root.mkdir()
    save_file(source_state, str(source_root / "model.safetensors"))

    report = load_mapped_source_weights(model, source_root, torch_dtype=torch.float32)
    actual = model.state_dict()
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value)

    assert report["loaded_tensor_count"] == len(expected)
    assert report["ignored_tensor_count"] == 0
    assert map_source_key("model.vlm.model.language_model.norm.weight") == (
        "understander.model.language_model.norm.weight"
    )
    assert map_source_key("model.action_expert.input_time_modulators.0.weight") == (
        "generator.flow_model.adarms_input_proj.0.weight"
    )

    processor_root = tmp_path / "processor"
    _write_tiny_gemma3_processor_assets(processor_root)
    model.understander_processor = load_local_gemma3_processor(processor_root)
    output_root = tmp_path / "policy-pi-gemma3"
    begin_policy_export(output_root)
    model.save_pretrained(output_root)
    manifest = write_policy_export_contract(
        output_root,
        artifact_stage="initialization",
        action_horizon=2,
        runtime={"online_policy_contract": "manipulation"},
    )
    finalize_policy_checkpoint(output_root, purpose="load")
    saved_config = json.loads((output_root / "config.json").read_text(encoding="utf-8"))
    assert saved_config["model_type"] == "layerwise"
    assert saved_config["understander_backend"] == "gemma3"
    assert saved_config["action_horizon"] == 2
    assert saved_config["dit_config"]["generator_cfg"]["action_horizon"] == 2
    assert (
        saved_config["dit_config"]["generator_cfg"]["flow_matching_padding_mode"]
        == "valid_only"
    )
    assert manifest["runtime"]["action_horizon"] == 2
    assert "policy_tokenizer_file" not in manifest["runtime"]
    assert not (output_root / "policy_tokenizer.model").exists()
    assert (output_root / "tokenizer.json").is_file()
    assert (output_root / "processor_config.json").is_file()
    assert "dm05" not in json.dumps(saved_config).lower()
    reloaded = LayerwiseModel.from_pretrained(output_root, torch_dtype=torch.float32)
    assert reloaded.config.model_type == "layerwise"
    assert reloaded.understander_backend.name == "gemma3"
    assert reloaded.generator.flow_model.config.flow_matching_padding_mode == "valid_only"
    assert reloaded.shape_invariant_checkpoint_contract() == {
        "generator_memory": {"type": "none"},
        "training_attention_execution": "split",
        "flow_matching_padding_mode": "valid_only",
        "flow_matching_loss_reduction": "masked_mean",
    }
    assert reloaded.understander_processor.image_token_id == 122


@pytest.mark.parametrize("include_history", [False, True])
def test_visual_memory_without_proprio_preserves_parameters_and_rng(tmp_path, include_history) -> None:
    torch.manual_seed(901)
    baseline = LayerwiseModel(_pi_config(tmp_path))
    baseline_rng = torch.random.get_rng_state().clone()
    config = _pi_config(tmp_path, include_history=True) if include_history else _pi_config(tmp_path)
    if not include_history:
        config.visual_memory = {
            "type": "video_vit", "temporal_attn_mode": "same_patch",
            "temporal_weight_sharing": "shared", "temporal_placement": "before_spatial",
            "pose_dim": 0,
        }
    torch.manual_seed(901)
    model = LayerwiseModel(config)
    assert model.state_dict().keys() == baseline.state_dict().keys()
    assert not hasattr(model.understander, "visual_memory_state_proj")
    torch.testing.assert_close(torch.random.get_rng_state(), baseline_rng, rtol=0, atol=0)
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, baseline.state_dict()[name], rtol=0, atol=0)
    context = model.understander_runtime.build_context(input_ids=torch.tensor([[3, 4, 5]]))
    assert context["inputs_embeds"].shape[1] == 3








def test_visual_history_reaches_shared_action_training_forward(tmp_path) -> None:
    torch.manual_seed(813)
    config = _pi_config(tmp_path, include_history=True)
    config.visual_memory["temporal_attention_every"] = 1
    config.visual_memory["history"]["views"] = "all"
    model = LayerwiseModel(config)
    model.configure_training(ModelTrainingPolicy(use_gradient_checkpointing=True))
    model.set_knowledge_insulation(False)
    memory = torch.randn(1, 3, 3, 3, 16, 16, requires_grad=True)
    input_ids = torch.tensor([[122] * 12 + [3, 4, 5]])
    output = model(
        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
        pixel_values=memory[:, :, -1].detach().reshape(3, 3, 16, 16),
        visual_memory_pixel_values_videos=memory,
        visual_memory_video_grid_thw=torch.tensor([[[3, 2, 2]] * 3]),
        visual_memory_view_indices=torch.tensor([[0, 1, 2]]),
        visual_memory_frame_gaps=torch.tensor([[-2., -1., 0.]]),
        noise=torch.zeros(1, 2, 4), time=torch.tensor([0.5]),
        action_input=BatchFeature({"state": torch.zeros(1, 1, 32),
                                  "action": torch.randn(1, 2, 4),
                                  "action_mask": torch.ones(1, 2, 4, dtype=torch.bool)}),
        compute_lm_loss=False,
    )
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert memory.grad is not None and torch.isfinite(memory.grad).all()
