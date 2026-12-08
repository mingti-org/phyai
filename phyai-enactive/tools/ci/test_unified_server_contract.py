from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _source(path: str) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


def test_policy_server_keeps_canonical_http_for_manipulation_runtime() -> None:
    source = _source("enactive/runtime/inference/navigation/handler.py")
    entrypoint = _source("enactive/runtime/inference/server.py")

    assert "CanonicalAdapter" in source
    assert "create_simulator_adapter" not in source
    assert "CFG.simulator_name" not in source
    assert "ENACTIVE_SIMULATOR" not in source
    assert "CanonicalAdapter(debug_dir_fallback=self.config.debug_dir)" in source
    assert "checkpoint_online_policy_contract" in entrypoint
    assert "ONLINE_POLICY_CONTRACT_MANIPULATION" in entrypoint
    assert "run_manipulation_policy_server" in entrypoint
    assert "if runtime_path" not in entrypoint


def _navigation_sources() -> str:
    return "\n".join(
        _source(path)
        for path in (
            "enactive/runtime/inference/navigation/handler.py",
            "enactive/runtime/inference/navigation/act_pipeline.py",
            "enactive/runtime/inference/navigation/act_stages.py",
        )
    )


def test_free_form_vlm_text_never_owns_navigation_stop() -> None:
    source = _navigation_sources()

    assert "parse_online_local_goal(raw_text) if raw_text.strip() else None" in source
    assert "Failed to parse VLM output" not in source
    assert '"STOP" in raw_text' not in source
    assert "is_keyword_stop" not in source
    assert "is_stagnation_stop" not in source
    assert "is_active_stop" not in source


def test_navigation_canonical_lifecycle_has_no_generated_identity_fallbacks() -> None:
    source = _source("enactive/runtime/inference/navigation/handler.py")

    assert 'detail="canonical request requires request_id"' in source
    assert 'detail="episode_end requires event_id"' in source
    assert "episode-end-{_payload_digest(payload)}" not in source


def test_http_host_is_owned_only_by_the_shared_service() -> None:
    service = _source("enactive/runtime/inference/service.py")
    assert "FastAPI(" in service
    assert "uvicorn.run" in service
    for path in (
        "enactive/runtime/inference/navigation/handler.py",
        "enactive/runtime/inference/manipulation/handler.py",
        "enactive/runtime/inference/server.py",
    ):
        source = _source(path)
        assert "FastAPI(" not in source
        assert "uvicorn.run" not in source


def test_rtc_negotiation_is_task_neutral_and_handlers_share_prefix_validation() -> None:
    chunking = _source("enactive/core/common/action_chunking.py")
    navigation = _navigation_sources()
    manipulation = _source("enactive/runtime/inference/manipulation/handler.py")
    client = _source("enactive/runtime/client/deploy.py")
    transport = _source("enactive/runtime/client/policy.py")
    open_loop = _source("enactive/evaluation/open_loop/physical.py")

    assert "def resolve_action_chunking_mode(" in chunking
    assert "def resolve_rtc_strategy(" in chunking
    assert "def resolve_action_prefix_request(" in chunking
    assert "def resolve_rtc_overlap_window(" in chunking
    assert "def validate_rtc_response_horizons(" in chunking
    assert "resolve_action_prefix_request" in navigation
    assert "resolve_action_prefix_request" in manipulation
    assert "rtc_strategies" in navigation
    assert "rtc_strategies" in manipulation
    assert "supported_action_chunking_modes" in navigation
    assert "supported_action_chunking_modes" in manipulation
    assert "validate_rtc_response_horizons" in navigation
    assert "validate_rtc_response_horizons" in manipulation
    assert '["auto", "sync", "rtc"]' not in navigation
    assert '["auto", "sync", "rtc"]' not in manipulation
    assert "action_prefix=encoded_action_prefix" in navigation
    assert "action_prefix_strategy=rtc_strategy" in navigation
    assert 'response_extra["rtc_prefix_length"] = rtc_prefix_length' in navigation
    assert 'response_extra["rtc_strategy"] = rtc_strategy' in navigation
    assert 'original_obs["rtc_action_prefix"]' not in client
    assert 'act_obs["rtc_action_prefix"]' in client
    assert 'original_obs["rtc_strategy"]' in transport
    for owner in (client, transport):
        assert "previous_action_chunk" not in owner
        assert "rtc_action_mask" not in owner
        assert "_previous_action_result" not in owner
    assert "_pending_rtc_overlap" in transport
    assert '"online_policy_contract": "manipulation"' not in open_loop
    assert "resolve_rtc_overlap_window" in transport
    assert "resolve_rtc_overlap_window" in open_loop
    assert "supported_action_chunking_modes" in open_loop


def test_launchers_select_precision_runtime_not_simulator_flag() -> None:
    for path in (
        "enactive/runtime/inference/navigation/server_config.py",
        "enactive/training/rl/validation.py",
        "cli/commands/launch.py",
        "scripts/entrypoints/realworld/run_server.sh",
        "scripts/entrypoints/eval/policy_server_eval.sh",
    ):
        source = _source(path)
        assert "ENACTIVE_SIMULATOR" not in source
        assert "simulator_name" not in source

    assert '"--simulator"' not in _source("cli/commands/launch.py")
    assert '"--inference-runtime"' in _source("cli/commands/launch.py")
    assert "--simulator" not in _source("scripts/entrypoints/realworld/run_server.sh")
    assert '"ENACTIVE_CLIENT_BACKEND": "habitat"' in _source("enactive/training/rl/validation.py")


def test_precision_runtime_does_not_select_policy_handler() -> None:
    entrypoint = _source("enactive/runtime/inference/server.py")
    navigation = _navigation_sources()
    assert "policy_contract == ONLINE_POLICY_CONTRACT_MANIPULATION" in entrypoint
    assert "load_inference_runtime" in navigation
    assert 'torch_dtype="auto"' in navigation
    assert "MODEL_STORAGE_DTYPE" not in navigation
    assert "torch.autocast" in navigation


@pytest.mark.parametrize("command,extra", [("server", []), ("closed-loop", ["--prompt", "prompt.py", "--port", "9876", "--gpu", "0"])])
@pytest.mark.parametrize("with_preset", [True, False])
def test_online_cli_overrides_reach_child_service(monkeypatch, tmp_path, command, extra, with_preset):
    from cli.app import build_parser
    from cli.commands import eval as eval_commands, launch
    from enactive.runtime.inference.manipulation.server_config import ManipulationServerConfig
    from enactive.runtime.inference.common.precision import load_inference_runtime

    preset = tmp_path / "inference.yaml"
    monkeypatch.delenv("ENACTIVE_SIM_INFERENCE_RUNTIME", raising=False)
    if with_preset:
        preset.write_text("inference:\n  compute_precision: bf16\n  compile_mode: default\n")
    def high_policy(checkpoint, mode, *, high_policy_config, repo):
        assert high_policy_config == "high-policy.yaml"
        return {}

    monkeypatch.setattr(launch, "resolve_server_high_policy_env", high_policy)
    engine = launch if command == "server" else eval_commands

    def run_child(args, cmd, *, env, cwd):
        for key, value in env.items():
            if value is not None:
                monkeypatch.setenv(key, str(value))
        monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(tmp_path / "policy"))
        cfg = ManipulationServerConfig.from_env()
        assert cfg.runtime_path == (preset if with_preset else None)
        runtime = load_inference_runtime(cfg.runtime_path, compute_precision=cfg.compute_precision, compile_mode=cfg.compile_mode)
        assert runtime.precision.compute_precision == "fp32"
        assert runtime.compile_mode == "none"
        return 0

    monkeypatch.setattr(engine, "run_process", run_child)
    args = build_parser().parse_args(["--repo", str(REPO_ROOT), "online", command, "policy", *extra,
        *(["--inference-runtime", str(preset)] if with_preset else []),
        "--compute-precision", "fp32", "--compile-mode", "none",
        "--high-policy-config", "high-policy.yaml"])
    assert args.func(args) == 0


def test_manipulation_server_configuration_is_explicit(monkeypatch, tmp_path: Path) -> None:
    from enactive.runtime.inference.manipulation.server_config import ManipulationServerConfig

    checkpoint = tmp_path / "checkpoint"
    runtime = tmp_path / "inference.yaml"
    high_policy = tmp_path / "high_policy.yaml"
    high_policy.write_text(
        """provider: codex_harness
codex_harness:
  progress_timeout_s: 135
  summary_stall_timeout_s: 18
  max_stalled_tool_rounds: 4
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("ENACTIVE_SIM_INFERENCE_RUNTIME", str(runtime))
    monkeypatch.setenv("ENACTIVE_SIM_HOST", "127.0.0.1")
    monkeypatch.setenv("ENACTIVE_SIM_PORT", "8012")
    monkeypatch.setenv("ENACTIVE_SIM_NUM_INFERENCE_STEPS", "12")
    monkeypatch.setenv("ENACTIVE_SIM_POLICY_SEED", "7")
    monkeypatch.setenv("ENACTIVE_SIM_COMPUTE_PRECISION", "bf16")
    monkeypatch.setenv("ENACTIVE_SIM_COMPILE_MODE", "reduce-overhead")
    monkeypatch.setenv("ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG", str(high_policy))

    config = ManipulationServerConfig.from_env()

    assert config.checkpoint == checkpoint.resolve()
    assert config.runtime_path == runtime.resolve()
    assert config.host == "127.0.0.1"
    assert config.port == 8012
    assert config.num_inference_steps == 12
    assert config.seed == 7
    assert config.compute_precision == "bf16"
    assert config.compile_mode == "reduce-overhead"
    assert config.high_policy.mode == "codex_harness"
    assert config.high_policy.codex_harness.progress_timeout_s == 135.0
    assert config.high_policy.codex_harness.summary_stall_timeout_s == 18.0
    assert config.high_policy.codex_harness.max_stalled_tool_rounds == 4


def test_checkpoint_declares_policy_handler_independently_from_precision(tmp_path: Path) -> None:
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.modeling.models.common.registry import checkpoint_online_policy_contract
    from enactive.modeling.models.generator.config import GeneratorConfig
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    for name in ("navigation.py", "same.py", "unrelated.py"):
        (tmp_path / name).write_text(_source("scripts/configs/prompts/images_then_instruction.py"))
    navigation = tmp_path / "navigation"
    ActionFlowConfig(prompt_path=str(tmp_path / "navigation.py")).save_pretrained(navigation)
    write_policy_export_contract(
        navigation,
        artifact_stage="initialization",
        runtime={"online_policy_contract": "navigation"},
    )
    assert checkpoint_online_policy_contract(navigation) == "navigation"

    manipulation = tmp_path / "manipulation"
    ActionFlowConfig(prompt_path=str(tmp_path / "same.py")).save_pretrained(manipulation)
    write_policy_export_contract(
        manipulation,
        artifact_stage="initialization",
        runtime={"online_policy_contract": "manipulation"},
    )
    manipulation_config = json.loads(
        (manipulation / "config.json").read_text(encoding="utf-8")
    )
    assert "online_policy_contract" not in manipulation_config
    assert checkpoint_online_policy_contract(manipulation) == "manipulation"

    legacy_libero = tmp_path / "legacy_libero"
    ActionFlowConfig(prompt_path=str(tmp_path / "unrelated.py")).save_pretrained(legacy_libero)
    legacy_config_path = legacy_libero / "config.json"
    legacy_config = json.loads(legacy_config_path.read_text(encoding="utf-8"))
    legacy_config["online_policy_contract"] = "model_owned"
    legacy_config_path.write_text(json.dumps(legacy_config), encoding="utf-8")
    with pytest.raises(ValueError, match="online_policy_contract"):
        checkpoint_online_policy_contract(legacy_libero)

    dreamzero = tmp_path / "dreamzero"
    GeneratorConfig().save_pretrained(dreamzero)
    with pytest.raises(ValueError, match="checkpoint_manifest.json"):
        checkpoint_online_policy_contract(dreamzero)
    write_policy_export_contract(
        dreamzero, artifact_stage="initialization",
        runtime={"online_policy_contract": "manipulation"},
    )
    assert checkpoint_online_policy_contract(dreamzero) == "manipulation"

    reference_model = _source(
        "scripts/configs/models/"
        "enactive_layerwise__paligemma_action_native_und_state.yaml"
    )
    libero_runtime = _source("scripts/configs/runtime/vla__openpi_pi05_libero.yaml")
    assert "online_policy_contract" not in reference_model
    assert "artifact:\n  online_policy_contract: manipulation" in libero_runtime


def test_server_high_policy_selector_projects_through_checkpoint_contract(tmp_path: Path) -> None:
    from enactive.core.checkpoint.export import write_policy_export_contract
    from cli.commands.launch import resolve_server_high_policy_env
    from cli.core.errors import CliError
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    for name in ("navigation.py", "same.py"):
        (tmp_path / name).write_text(_source("scripts/configs/prompts/images_then_instruction.py"))
    navigation = tmp_path / "navigation"
    manipulation = tmp_path / "manipulation"
    ActionFlowConfig(prompt_path=str(tmp_path / "navigation.py")).save_pretrained(navigation)
    ActionFlowConfig(prompt_path=str(tmp_path / "same.py")).save_pretrained(manipulation)
    write_policy_export_contract(
        navigation,
        artifact_stage="initialization",
        runtime={"online_policy_contract": "navigation"},
    )
    write_policy_export_contract(
        manipulation,
        artifact_stage="initialization",
        runtime={"online_policy_contract": "manipulation"},
    )

    empty_configs = {
        "ENACTIVE_SIM_HIGH_POLICY_CONFIG": "",
        "ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG": "",
    }
    assert resolve_server_high_policy_env(str(navigation), "codex_agent") == {
        "ENACTIVE_SIM_HIGH_POLICY": "codex_agent",
        "ENACTIVE_MANIPULATION_HIGH_POLICY": "off",
        **empty_configs,
    }
    assert resolve_server_high_policy_env(str(manipulation), "codex_harness") == {
        "ENACTIVE_SIM_HIGH_POLICY": "off",
        "ENACTIVE_MANIPULATION_HIGH_POLICY": "codex_harness",
        **empty_configs,
    }
    assert resolve_server_high_policy_env(str(manipulation), "off") == {
        "ENACTIVE_SIM_HIGH_POLICY": "off",
        "ENACTIVE_MANIPULATION_HIGH_POLICY": "off",
        **empty_configs,
    }
    with pytest.raises(CliError, match="不适用于 manipulation checkpoint"):
        resolve_server_high_policy_env(str(manipulation), "codex_agent")
    with pytest.raises(CliError, match="不适用于 navigation checkpoint"):
        resolve_server_high_policy_env(str(navigation), "codex_harness")

    for provider in ("codex_agent", "mrr"):
        config_path = REPO_ROOT / f"scripts/configs/high_policy/navigation__{provider}.yaml"
        resolved_navigation = resolve_server_high_policy_env(
            str(navigation),
            None,
            high_policy_config=config_path,
        )
        assert resolved_navigation == {
            "ENACTIVE_SIM_HIGH_POLICY": provider,
            "ENACTIVE_MANIPULATION_HIGH_POLICY": "off",
            "ENACTIVE_SIM_HIGH_POLICY_CONFIG": str(config_path.resolve()),
            "ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG": "",
        }

    manipulation_config = tmp_path / "manipulation_high_policy.yaml"
    manipulation_config.write_text(
        "provider: codex_harness\ncodex_harness:\n  progress_timeout_s: 150\n",
        encoding="utf-8",
    )
    resolved = resolve_server_high_policy_env(
        str(manipulation),
        None,
        high_policy_config=manipulation_config,
    )
    assert resolved == {
        "ENACTIVE_SIM_HIGH_POLICY": "off",
        "ENACTIVE_MANIPULATION_HIGH_POLICY": "codex_harness",
        "ENACTIVE_SIM_HIGH_POLICY_CONFIG": "",
        "ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG": str(manipulation_config.resolve()),
    }
    assert (
        resolve_server_high_policy_env(
            str(manipulation),
            "off",
            high_policy_config=manipulation_config,
        )["ENACTIVE_MANIPULATION_HIGH_POLICY"]
        == "off"
    )
    with pytest.raises(CliError, match="does not match configured provider"):
        resolve_server_high_policy_env(
            str(manipulation),
            "codex_agent",
            high_policy_config=manipulation_config,
        )


def test_navigation_high_policy_yaml_covers_registered_providers(tmp_path: Path) -> None:
    from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig
    from enactive.runtime.inference.navigation.high_policy.registry import registered_high_policy_modes

    configs = {}
    for provider in registered_high_policy_modes():
        config_path = REPO_ROOT / f"scripts/configs/high_policy/navigation__{provider}.yaml"
        assert config_path.is_file(), f"missing canonical config for navigation provider {provider}"
        configs[provider] = HighPolicyConfig.from_yaml(
            config_path,
        )

    assert set(configs) == {"codex_agent", "mrr"}
    assert {provider: config.mode for provider, config in configs.items()} == {
        provider: provider for provider in configs
    }
    assert configs["codex_agent"].scheduler == "segment"
    assert configs["codex_agent"].codex_agent.reasoning_effort == "medium"
    assert configs["mrr"].scheduler == "env_steps"
    assert configs["mrr"].mrr.max_candidates == 5
    assert configs["mrr"].mrr.lingbot.model_path == ""

    config_path = REPO_ROOT / "scripts/configs/high_policy/navigation__codex_agent.yaml"
    disabled = HighPolicyConfig.from_yaml(
        config_path,
        provider_override="off",
    )
    assert disabled.mode == "off"
    assert disabled.scheduler == "env_steps"

    invalid = tmp_path / "invalid_navigation_high_policy.yaml"
    invalid.write_text(
        "provider: codex_agent\nmrr:\n  max_candidates: 3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inactive providers: mrr"):
        HighPolicyConfig.from_yaml(
            invalid,
        )

    invalid.write_text("provider: codex_agent\nmode: mrr\n", encoding="utf-8")
    with pytest.raises(ValueError, match="use the top-level provider field"):
        HighPolicyConfig.from_yaml(
            invalid,
        )


def test_high_policy_yaml_rejects_embedded_api_keys(tmp_path: Path) -> None:
    from enactive.runtime.inference.manipulation.high_policy.config import ManipulationHighPolicyConfig

    config_path = tmp_path / "secret.yaml"
    config_path.write_text(
        "provider: codex_harness\nclient:\n  api_key: do-not-store-this\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must come from auth or the environment"):
        ManipulationHighPolicyConfig.from_yaml(config_path)


def test_high_policy_yaml_rejects_wrong_scalar_types() -> None:
    from enactive.runtime.inference.manipulation.high_policy.config import ManipulationHighPolicyConfig
    from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig

    with pytest.raises(ValueError, match=r"codex_agent\.strict must be bool, got str"):
        HighPolicyConfig.from_mapping(
            {"provider": "codex_agent", "codex_agent": {"strict": "false"}},
        )
    with pytest.raises(ValueError, match=r"codex_agent\.max_images must be int, got str"):
        HighPolicyConfig.from_mapping(
            {"provider": "codex_agent", "codex_agent": {"max_images": "13"}},
        )
    with pytest.raises(ValueError, match=r"codex_harness\.learn_memory must be bool, got str"):
        ManipulationHighPolicyConfig.from_mapping(
            {"provider": "codex_harness", "codex_harness": {"learn_memory": "false"}}
        )


def test_server_cli_has_one_checkpoint_routed_high_policy_selector() -> None:
    source = _source("cli/commands/launch.py")
    eval_source = _source("cli/commands/eval.py")

    assert '"--high-policy"' in source
    assert '"--high-policy-config"' in source
    assert '"--manipulation-high-policy",' not in source
    assert '"--manipulation-high-policy-model"' not in source
    assert '"--navigation-high-policy"' not in source
    assert "checkpoint_online_policy_contract" in source
    assert '"--navigation-high-policy"' not in eval_source


def test_server_path_has_no_backend_name_branching() -> None:
    joined = "\n".join(
        _source(path)
        for path in (
            "enactive/runtime/inference/navigation/handler.py",
            "enactive/runtime/inference/navigation/server_config.py",
            "cli/commands/launch.py",
            "scripts/entrypoints/realworld/run_server.sh",
        )
    )

    backend_name = r"(\bhabitat\b|\bue\b|\bgo2\b)"
    assert re.search(rf"\bif\b[^\n]*{backend_name}", joined, re.IGNORECASE) is None
    assert re.search(rf"\belif\b[^\n]*{backend_name}", joined, re.IGNORECASE) is None


def test_simulator_clients_use_one_registry_owned_factory() -> None:
    simulator = _source("enactive/runtime/simulator/__init__.py")
    deploy_cli = _source("cli/commands/deploy.py")
    deploy_entrypoint = _source("scripts/entrypoints/realworld/deploy_client.py")

    assert "_SIMULATOR_CLIENT_BUILDERS" in simulator
    assert "SIMULATOR_CLIENTS = tuple(sorted(_SIMULATOR_CLIENT_BUILDERS))" in simulator
    assert "if normalized ==" not in simulator
    assert "SIMULATOR_CLIENTS = (" not in deploy_cli
    assert "from enactive.runtime.simulator import SIMULATOR_CLIENTS" in deploy_cli
    assert "from enactive.runtime.simulator import SIMULATOR_CLIENTS" in deploy_entrypoint
    assert '"mujoco": "enactive.runtime.simulator.mujoco.client:build_simulator_client"' in simulator


def test_libero_worker_owns_only_native_environment_execution() -> None:
    mujoco = _source("enactive/runtime/simulator/mujoco/client.py")
    profile = _source("enactive/runtime/simulator/mujoco/libero_profile.py")
    worker = _source("enactive/runtime/simulator/mujoco/libero_worker.py")

    assert "_MUJOCO_ENV_PROFILE_BUILDERS" in mujoco
    assert "if profile ==" not in mujoco
    assert "_LiberoWorkerProcess" not in mujoco
    assert "benchmark_task_id" not in mujoco
    assert "unknown LIBERO task id" not in mujoco
    assert "class LiberoEnvironmentProfile" in profile
    assert "class _LiberoWorkerProcess" in profile
    assert "OffScreenRenderEnv" in worker
    assert "enactive.runtime.inference" not in worker
    assert "enactive.runtime.client" not in worker
    assert "requests" not in worker
    assert "websocket" not in worker.lower()


def test_libero_uses_client_bridge_without_a_dedicated_policy_server() -> None:
    handler = _source("enactive/runtime/inference/manipulation/handler.py")
    assert "configure_policy_input_runtime" in handler
    assert "CanonicalAdapter" in handler
    assert "PolicyNormalizer" not in handler
    assert "infer_policy" in handler
    assert "decode_policy_actions" in handler
    assert "build_model_input_adapter" not in handler
    assert not list((REPO_ROOT / "enactive/runtime/inference/model_inputs").glob("*.py"))
    assert not (REPO_ROOT / "enactive/runtime/inference/benchmarks").exists()
    assert not (REPO_ROOT / "enactive/runtime/inference/transports").exists()
    assert not list((REPO_ROOT / "enactive/runtime/inference/policies").glob("*.py"))
    assert not (REPO_ROOT / "enactive/runtime/inference/clients").exists()
    assert (REPO_ROOT / "enactive/runtime/client/openpi.py").is_file()
    assert (REPO_ROOT / "enactive/runtime/client/deploy.py").is_file()

    suite = _source("scripts/entrypoints/eval/openpi_libero_suite.py")
    assert '"-m",\n            "enactive.runtime.inference.server"' in suite
    assert '"-m",\n            "enactive.runtime.client.openpi"' in suite
    assert "openpi_libero_policy_server.py" not in suite
    assert not (REPO_ROOT / "scripts/entrypoints/eval/openpi_libero_policy_server.py").exists()
    assert not (REPO_ROOT / "enactive/runtime/inference/policies/enactive.py").exists()


def test_manipulation_policy_handler_has_no_family_name_branching() -> None:
    handler = _source("enactive/runtime/inference/manipulation/handler.py")
    assert "pi05" not in handler.lower()
    assert "dreamzero" not in handler.lower()
    assert "libero" not in handler.lower()


def test_common_eval_and_explain_do_not_import_model_families() -> None:
    eval_runtime = _source("enactive/evaluation/open_loop/runtime.py")
    explain = _source("enactive/runtime/inference/navigation/realworld_explain.py")
    assert "enactive.modeling.models.layerwise.action_flow" not in eval_runtime
    assert "enactive.modeling.models.layerwise.action_flow" not in explain
    for source in ("enactive/evaluation/open_loop/batch.py", "enactive/evaluation/open_loop/single/runtime.py"):
        assert "register_enactive_auto_configs" in _source(source)
