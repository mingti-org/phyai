from __future__ import annotations

import json
import struct
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from enactive.core.checkpoint.loading import (
    checkpoint_sidecar_source_dirs,
    find_action_tokenizer_config,
)
from enactive.runtime.inference.common.checkpoint import (
    resolve_num_inference_steps,
    resolve_state_input_mode,
    resolve_visual_memory_config,
)
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_hist_token_horizon
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_canonical_history_target_path_length_m,
    resolve_embodiment_id,
    resolve_reduce_action_horizon_stats,
    resolve_trajectory_representation,
    resolve_valid_action_dim,
    resolve_hist_key_action_horizon,
    resolve_understander_image_size_from_checkpoint,
)
from enactive.runtime.inference.navigation.realworld_explain import _resolve_denoise_steps
from enactive.modeling.models.layerwise.components import generator_core_spec


def _write_config(path, payload) -> None:
    path.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "operators": generator_core_spec("action_flow").operators.default_selections(),
        **payload,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _write_weights(path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00" * 4
    )


def _write_runtime_sidecar(path, runtime) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "vla_metadata_manifest.json").write_text(
        json.dumps(runtime),
        encoding="utf-8",
    )


def _write_checkpoint(path, config, runtime_sidecar=None) -> None:
    _write_config(path, config)
    _write_weights(path)
    if runtime_sidecar is not None:
        _write_runtime_sidecar(path, runtime_sidecar)


def test_generator_builder_default_does_not_override_online_contract(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    _write_checkpoint(
        tmp_path,
        {"dit_config": {"generator_cfg": {"num_inference_timesteps": 17}}},
    )

    assert resolve_num_inference_steps(tmp_path) == 4


def test_explain_last_denoise_step_uses_zero_based_inference_index() -> None:
    assert _resolve_denoise_steps("last", 4) == [3]
    assert _resolve_denoise_steps("0,last", 4) == [0, 3]
    assert _resolve_denoise_steps("all", 4) == [0, 1, 2, 3]


def test_top_level_inference_steps_pin_is_respected(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    _write_checkpoint(tmp_path, {"num_inference_steps": 6})

    assert resolve_num_inference_steps(tmp_path) == 6


def test_runtime_sidecar_inference_steps_override_config(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    _write_checkpoint(
        tmp_path,
        {"num_inference_steps": 6},
        runtime_sidecar={"num_inference_steps": 9},
    )

    assert resolve_num_inference_steps(tmp_path) == 9


def test_runtime_sidecar_state_input_mode_override_config(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_STATE_INPUT_MODE", raising=False)
    _write_checkpoint(
        tmp_path,
        {"state_input_mode": "und"},
        runtime_sidecar={"state_input_mode": "gen"},
    )

    assert resolve_state_input_mode(tmp_path) == "gen"


@pytest.mark.parametrize(("steps_field", "published"), [
    ("num_inference_steps", True),
    ("num_inference_steps", False),
    ("online_num_inference_steps", False),
])
def test_serving_and_eval_use_same_checkpoint_inference_steps(tmp_path, monkeypatch, steps_field, published):
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.evaluation.open_loop.config import OpenLoopEvalConfig
    from enactive.runtime.inference.common.server_config import OnlinePolicyServerConfig

    repo = Path(__file__).resolve().parents[2]
    checkpoint = tmp_path / "policy"
    _write_checkpoint(checkpoint, {
        steps_field: 6,
        "prompt_path": str(repo / "scripts/configs/prompts/images_then_instruction.py"),
    })
    expected = 6
    if published:
        write_policy_export_contract(
            checkpoint,
            artifact_stage="converted_policy",
            runtime={"online_policy_contract": "navigation", "num_inference_steps": 9},
        )
        expected = 9
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("EVAL_MODEL_PATH", str(checkpoint))
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    monkeypatch.delenv("EVAL_NUM_INFERENCE_STEPS", raising=False)

    def server_steps():
        return OnlinePolicyServerConfig.from_env(default_port=9998, default_debug_dir=tmp_path).num_inference_steps

    assert server_steps() == OpenLoopEvalConfig.from_env(repo).num_inference_steps == expected
    monkeypatch.setenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", "11")
    monkeypatch.setenv("EVAL_NUM_INFERENCE_STEPS", "12")
    assert server_steps() == 11
    assert OpenLoopEvalConfig.from_env(repo).num_inference_steps == 12


@pytest.mark.parametrize("config", [
    {"state_input_mode": "und"},
    {"dit_config": {"generator_cfg": {"state_input_mode": "und"}}},
])
def test_versioned_manifest_rejects_conflicting_state_input_mode(tmp_path, config):
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

    _write_checkpoint(tmp_path, config)
    write_policy_export_contract(
        tmp_path,
        artifact_stage="converted_policy",
        runtime={"online_policy_contract": "navigation", "state_input_mode": "und_state"},
    )
    validate_loadable_policy_checkpoint(tmp_path)

    manifest_file = tmp_path / "checkpoint_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["runtime"]["state_input_mode"] = "gen"
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"manifest/config state_input_mode mismatch.*runtime.state_input_mode='gen'"):
        validate_loadable_policy_checkpoint(tmp_path)


def test_hist_token_horizon_uses_runtime_contract_and_checks_tokenizer(tmp_path) -> None:
    _write_checkpoint(
        tmp_path,
        {"action_horizon": 16},
        runtime_sidecar={"action_horizon": 16},
    )
    (tmp_path / "action_tokenizer_config.json").write_text(
        json.dumps({"H_fut": 16}),
        encoding="utf-8",
    )

    assert resolve_hist_token_horizon(tmp_path) == 16


def test_hist_token_horizon_rejects_stale_tokenizer_contract(tmp_path) -> None:
    _write_checkpoint(
        tmp_path,
        {"action_horizon": 16},
        runtime_sidecar={"action_horizon": 16},
    )
    (tmp_path / "action_tokenizer_config.json").write_text(
        json.dumps({"H_fut": 8}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="action horizon mismatch"):
        resolve_hist_token_horizon(tmp_path)


def test_hist_token_horizon_accepts_weight_file_path(tmp_path) -> None:
    _write_checkpoint(
        tmp_path,
        {"action_horizon": 16},
        runtime_sidecar={"action_horizon": 16},
    )
    (tmp_path / "action_tokenizer_config.json").write_text(
        json.dumps({"H_fut": 16}),
        encoding="utf-8",
    )

    assert resolve_hist_token_horizon(tmp_path / "model.safetensors") == 16


def test_hist_key_action_horizon_reads_tokenizer_k_hist(tmp_path, monkeypatch) -> None:
    _write_checkpoint(
        tmp_path,
        {"action_horizon": 16},
        runtime_sidecar={"action_horizon": 16},
    )
    (tmp_path / "action_tokenizer_config.json").write_text(
        json.dumps({"K_hist": 16, "H_fut": 16}),
        encoding="utf-8",
    )

    monkeypatch.delenv("ENACTIVE_SIM_HIST_KEY_ACTION_HORIZON", raising=False)
    assert resolve_hist_key_action_horizon(tmp_path, default=8) == 16


def test_invalid_checkpoint_image_resolution_fails_closed(tmp_path) -> None:
    _write_checkpoint(
        tmp_path,
        {"understander_image_resolution": "broken"},
    )
    # The manifest-free loader rejects this runtime before the resolver runs.
    with pytest.raises(ValueError, match="understander_image_resolution"):
        resolve_understander_image_size_from_checkpoint(tmp_path)


def test_invalid_explicit_image_resolution_override_fails_closed(tmp_path, monkeypatch) -> None:
    _write_checkpoint(tmp_path, {})
    monkeypatch.setenv("ENACTIVE_SIM_UNDERSTANDER_IMAGE_RESOLUTION", "broken")

    with pytest.raises(ValueError, match="understander_image_resolution"):
        resolve_understander_image_size_from_checkpoint(tmp_path)


def test_invalid_explicit_navigation_overrides_do_not_fall_back(tmp_path, monkeypatch) -> None:
    _write_checkpoint(tmp_path, {})
    cases = (
        ("ENACTIVE_SIM_TRAJECTORY_REPRESENTATION", "not-a-representation", resolve_trajectory_representation),
        ("ENACTIVE_SIM_VALID_ACTION_DIM", "not-an-int", resolve_valid_action_dim),
        ("ENACTIVE_SIM_HIST_KEY_ACTION_HORIZON", "0", resolve_hist_key_action_horizon),
        ("ENACTIVE_SIM_EMBODIMENT_ID", "not-an-id", resolve_embodiment_id),
        (
            "ENACTIVE_SIM_CANONICAL_HISTORY_TARGET_PATH_LENGTH_M",
            "not-a-number",
            resolve_canonical_history_target_path_length_m,
        ),
        ("ENACTIVE_REDUCE_ACTION_HORIZON_STATS", "maybe", resolve_reduce_action_horizon_stats),
    )
    for name, value, resolver in cases:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError):
            resolver(tmp_path)
        monkeypatch.delenv(name, raising=False)


def test_invalid_sampling_and_visual_memory_overrides_do_not_fall_back(tmp_path, monkeypatch) -> None:
    _write_checkpoint(tmp_path, {})
    monkeypatch.setenv("ENACTIVE_SIM_UNDERSTANDER_SAMPLING_CONFIG", "[]")
    from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_understander_sampling_config

    with pytest.raises(ValueError, match="Retired history override"):
        resolve_understander_sampling_config(tmp_path)

    monkeypatch.delenv("ENACTIVE_SIM_UNDERSTANDER_SAMPLING_CONFIG", raising=False)
    monkeypatch.setenv("ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY", "bad")
    assert resolve_visual_memory_config(tmp_path) == {"type": "native"}
    with pytest.raises(ValueError, match="must be an integer"):
        resolve_visual_memory_config(
            tmp_path, experimental_structure_env={"ENACTIVE_SIM_VIDEO_VIT_TEMPORAL_ATTENTION_EVERY": "bad"},
        )


def test_frame_pose_history_consumer_uses_shared_override(tmp_path, monkeypatch) -> None:
    from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_understander_sampling_config

    _write_checkpoint(tmp_path, {"visual_memory": {"type": "native", "history": {
        "num_frames": 3, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
    }}})
    monkeypatch.setenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", json.dumps({
        "sampling": {"mode": "latest", "include_start": False},
    }))
    assert resolve_understander_sampling_config(tmp_path) == {"mode": "latest", "include_start": False}


@pytest.mark.parametrize("sampling,error", [
    ({"mode": "timestamp"}, "does not provide the timestamp axis"),
    ({"mode": "weighted_mixed", "choices": [{"mode": "timestamp", "weight": 1.0}]}, "timestamp"),
])
def test_frame_pose_history_rejects_missing_timestamp_axis(sampling, error) -> None:
    from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_understander_sampling_config

    with pytest.raises(ValueError, match=error):
        resolve_understander_sampling_config(visual_memory_config={"history": {"sampling": sampling}})


@pytest.mark.parametrize("retired_value", [True, False])
def test_frame_pose_history_rejects_retired_proprio_field(retired_value) -> None:
    from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_understander_sampling_config

    with pytest.raises(ValueError, match="include_proprio has been removed"):
        resolve_understander_sampling_config(visual_memory_config={"history": {
            "sampling": {"mode": "latest"}, "include_proprio": retired_value,
        }})


@pytest.mark.parametrize("views,expected_count,error", [
    (["front"], 3, None),
    (["left"], None, "no temporal input stream"),
    (["unknown"], None, "no current image slot"),
    ("all", None, "no temporal input stream"),
])
def test_navigation_startup_obeys_history_count_and_temporal_view_support(views, expected_count, error) -> None:
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames, validate_visual_history_views

    # Execute the actual lightweight startup contract without loading a model.
    source = Path("enactive/runtime/inference/navigation/handler.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    handler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NavigationPolicyHandler")
    startup = next(node for node in handler.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    nodes = [node for node in startup.body if (
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "num_understander_images" for target in node.targets)
    ) or (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "validate_visual_history_views"
    )]
    assert len(nodes) == 2
    instance = SimpleNamespace(
        config=SimpleNamespace(visual_memory_config={"type": "native", "history": {
            "num_frames": 3, "views": views, "sampling": {"mode": "latest"},
        }}),
        prompt_module=SimpleNamespace(NUM_UNDERSTANDER_IMAGES=10, CURRENT_VIEW_NAMES=("front", "left", "right", "rear")),
    )
    namespace = {
        "self": instance,
        "resolve_visual_history_num_frames": resolve_visual_history_num_frames,
        "validate_visual_history_views": validate_visual_history_views,
    }
    compiled = compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec")
    if error:
        with pytest.raises(ValueError, match=error):
            exec(compiled, namespace)
    else:
        exec(compiled, namespace)
        assert instance.num_understander_images == expected_count


def test_navigation_config_records_checkpoint_and_experiment_history(tmp_path, monkeypatch) -> None:
    from enactive.runtime.inference.navigation.server_config import NavigationServerConfig

    history = {"num_frames": 3, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3.0}}
    _write_checkpoint(tmp_path, {
        "action_horizon": 16, "prompt_path": "scripts/configs/prompts/cot_10img.py",
        "visual_memory": {"type": "native", "history": history},
    })
    (tmp_path / "vla_metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", json.dumps({"sampling": {"mode": "latest"}}))
    cfg = NavigationServerConfig.from_env(Path.cwd())
    assert cfg.visual_memory_config["history"]["num_frames"] == 3
    assert cfg.understander_sampling_config == {"mode": "latest"}
    assert cfg.visual_memory_history_diagnostics["checkpoint_history"]["sampling"]["mode"] == "frame_ebbinghaus"
    assert cfg.visual_memory_history_diagnostics["effective_history"]["sampling"]["mode"] == "latest"


@pytest.mark.parametrize("host", [None, " 127.0.0.1 "])
def test_navigation_entrypoint_uses_configured_listener(tmp_path, monkeypatch, host) -> None:
    from enactive.runtime.inference.navigation import handler

    _write_checkpoint(tmp_path, {
        "action_horizon": 16, "prompt_path": "scripts/configs/prompts/cot_10img.py",
        "visual_memory": {"type": "native", "history": {
            "num_frames": 3, "views": ["front"], "sampling": {"mode": "latest"},
        }},
    })
    (tmp_path / "vla_metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "off")
    monkeypatch.setenv("ENACTIVE_SIM_PORT", "18095")
    if host is None:
        monkeypatch.delenv("ENACTIVE_SIM_HOST", raising=False)
    else:
        monkeypatch.setenv("ENACTIVE_SIM_HOST", host)
    app = object()
    listener = []
    monkeypatch.setattr(handler, "NavigationPolicyHandler", lambda *args, **kwargs: SimpleNamespace(app=app))
    monkeypatch.setattr(handler, "run_policy_service", lambda app, **kwargs: listener.append((app, kwargs)))

    handler.main()

    assert listener == [(app, {"host": host.strip() if host else "0.0.0.0", "port": 18095})]


def test_inference_steps_env_overrides_checkpoint(tmp_path, monkeypatch) -> None:
    _write_checkpoint(tmp_path, {"num_inference_timesteps": 10})
    monkeypatch.setenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", "24")

    assert resolve_num_inference_steps(tmp_path) == 24


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_inference_steps_reject_invalid_explicit_override(tmp_path, monkeypatch, value) -> None:
    _write_checkpoint(tmp_path, {})
    monkeypatch.setenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", value)

    with pytest.raises(ValueError, match="positive integer"):
        resolve_num_inference_steps(tmp_path)


def test_inference_steps_use_fixed_online_default_when_checkpoint_has_no_value(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    _write_checkpoint(tmp_path, {})

    assert resolve_num_inference_steps(tmp_path) == 4


def test_runtime_does_not_inherit_parent_sidecars(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", raising=False)
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint, {"num_inference_steps": 6})
    _write_runtime_sidecar(tmp_path, {"num_inference_steps": 9})

    assert resolve_num_inference_steps(checkpoint) == 6
    assert checkpoint_sidecar_source_dirs(checkpoint) == [checkpoint]


def test_action_tokenizer_lookup_is_checkpoint_local(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    parent_config = tmp_path / "action_tokenizer_config.json"
    parent_config.write_text("{}", encoding="utf-8")

    assert find_action_tokenizer_config(checkpoint) is None

    local_config = checkpoint / "action_tokenizer_config.json"
    local_config.write_text("{}", encoding="utf-8")
    assert find_action_tokenizer_config(checkpoint) == local_config


def test_runtime_applies_environment_override_without_manifest(
    tmp_path, monkeypatch
) -> None:
    _write_checkpoint(tmp_path, {})
    monkeypatch.setenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", "24")

    assert resolve_num_inference_steps(tmp_path) == 24


@pytest.mark.parametrize("override,expected_mode", [
    (None, "arc_eqfar"), ({"num_frames": 6}, "arc_eqfar"),
    ({"sampling": {"mode": "latest"}}, "latest"),
])
def test_explicit_sampling_experiment_takes_precedence_over_planner_profile(override, expected_mode, monkeypatch):
    from enactive.runtime.inference.navigation import handler as module
    diagnostics = {"history_override": override, "source": "checkpoint"}
    handler = module.NavigationPolicyHandler.__new__(module.NavigationPolicyHandler)
    handler.config = SimpleNamespace(understander_sampling_config={"mode": "latest"}, visual_memory_history_diagnostics=diagnostics)
    handler.high_policy_history_profiles = {}
    runtime = SimpleNamespace(episode_state=SimpleNamespace(last_high_policy_output=object(), act_call_index=1))
    monkeypatch.setattr(module, "resolve_high_policy_history_override", lambda *args, **kwargs: ({"mode": "arc_eqfar"}, {"selected_config": {"mode": "arc_eqfar"}}))
    sampling, debug = handler._select_history_sampling(runtime, SimpleNamespace(history_samples=[], step_id=1))
    assert sampling["mode"] == expected_mode
    assert debug["history_resolution"] == diagnostics
