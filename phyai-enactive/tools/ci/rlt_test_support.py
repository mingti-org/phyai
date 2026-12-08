import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig, Qwen3VLConfig
from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig


def tiny_rlt_config(dtype=torch.float32) -> ActionFlowConfig:
    text_config = Qwen3VLTextConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 0, 1]},
    ).to_dict()
    vision_config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        patch_size=2,
        spatial_merge_size=1,
        temporal_patch_size=1,
        out_hidden_size=8,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    ).to_dict()
    hf_config = Qwen3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=20,
        video_token_id=21,
        vision_start_token_id=22,
        vision_end_token_id=23,
    )
    backend = build_understander_backend("qwen3_vl")
    config = backend.build_action_flow_config_dict(
        vlm_config=hf_config,
        vlm_path="unused",
        torch_dtype=dtype,
        device="cpu",
        action_dim=2,
        action_horizon=3,
        generator_hidden_size=8,
        generator_intermediate_size=16,
        generator_attention_layout="full",
    )
    config["vlm_config"].pop("processor_path")
    config["vlm_config"]["attn_implementation"] = "sdpa"
    config["model_type"] = "layerwise"
    config["generator_core"] = "action_flow"
    config["rlt"] = {"embed_dim": 8, "prefix_seq_len": 16, "num_layers": 1, "num_heads": 2}
    return ActionFlowConfig(**config)
