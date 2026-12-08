"""Exercise checkpoint-owned visual structure through a real CPU policy reload."""
from pathlib import Path

from transformers import Gemma3ImageProcessor

from enactive.core.checkpoint.export import write_policy_export_contract
from enactive.core.checkpoint.sidecars import write_checkpoint_prompt_resource
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
from enactive.runtime.inference.common.precision import InferencePrecision, InferenceRuntime
from enactive.runtime.inference.manipulation.handler import ManipulationPolicyHandler
from tools.ci.test_layerwise_physical_history import _case
from tools.ci.test_pi_gemma3_backend import _write_tiny_gemma3_processor_assets


def test_deployment_reloads_checkpoint_visual_structure_and_explicit_history(tmp_path, monkeypatch):
    model, _ = _case("action_flow", "gemma3", 3)
    model.config.vlm_config["vl_config"].update(image_token_index=122, boi_token_index=120, eoi_token_index=121)
    model.config.image_pad_token_id = 122
    memory = {**model.config.visual_memory, "temporal_causal": True}
    model.set_visual_memory_config(memory)
    model.config.policy_input = {
        "image_view_count": 1, "image_view_order": ["base"], "state_dim": 4,
        "valid_action_dim": 4, "normalization_required": False,
    }
    recipe = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/images_then_instruction.py"
    model.config.prompt_path = recipe.name
    model.save_pretrained(tmp_path)
    write_checkpoint_prompt_resource(tmp_path, recipe)
    _write_tiny_gemma3_processor_assets(tmp_path)
    Gemma3ImageProcessor(size={"height": 8, "width": 8}, do_pan_and_scan=False).save_pretrained(tmp_path)
    write_policy_export_contract(
        tmp_path, artifact_stage="converted_policy", action_horizon=2,
        runtime={"online_policy_contract": "manipulation", "visual_memory": memory},
    )

    monkeypatch.setenv("ENACTIVE_SIM_VISUAL_MEMORY_TYPE", "native")
    monkeypatch.setenv("ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY", "4")
    monkeypatch.setenv("ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_CAUSAL", "false")
    monkeypatch.setenv("ENACTIVE_SIM_VIDEO_VIT_OUTPUT_MODE", "full_tokens")
    monkeypatch.setenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", '{"num_frames":2}')
    handler = ManipulationPolicyHandler(
        tmp_path, runtime=InferenceRuntime(InferencePrecision("bf16")), device="cpu",
        num_inference_steps=2, debug_dir=tmp_path,
    )
    try:
        understander = handler.model.understander_runtime
        attention = understander.visual_memory_host.temporal_config
        adapter = understander.context_builder.visual_memory
        assert attention.temporal_causal is True and attention.temporal_attention_every == 1
        assert (adapter.memory_type, adapter.output_mode) == ("video_vit", "current_only")
        assert adapter.config["history"]["num_frames"] == 2
        history = handler.status()["visual_memory_history_resolution"]
        assert history["checkpoint_history"]["num_frames"] == 3
        assert history["history_override"] == {"num_frames": 2}
        assert history["effective_history"] == adapter.config["history"]

        experiment = resolve_visual_memory_config(
            tmp_path, use_environment=False,
            experimental_structure_env={"ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_CAUSAL": "false"},
        )
        handler.model.set_visual_memory_config(experiment)
        assert understander.visual_memory_host.temporal_config.temporal_causal is False
        assert understander.context_builder.visual_memory.config["history"]["num_frames"] == 3
    finally:
        handler.close()
