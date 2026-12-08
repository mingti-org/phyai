from __future__ import annotations

import argparse
from pathlib import Path
import re
import shlex
from string import Template

import pytest
import yaml

from cli.app import build_parser
from cli.commands import COMMANDS
from cli.commands.deploy import add_client_args
from cli.commands.eval import register as register_eval
from cli.commands.online import register as register_online
from cli.core.config import apply_overrides
from cli.core.presets import PresetResolver
from enactive.core.common.action_chunking import ACTION_CHUNKING_MODES, RTC_STRATEGY_CLI_CHOICES
from enactive.core.config.validation import validate_config_bundle
from enactive.core.config.yaml_io import parse_config_yaml
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    FlowmatchingGeneratorConfig,
)
from enactive.modeling.models.common.model_catalog import (
    built_in_model_types,
    model_execution_spec,
    model_stream_capabilities,
)
from enactive.modeling.models.layerwise.components import generator_core_spec
from enactive.modeling.ops.config import normalize_operator_selection


REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"
MODEL_CONFIG_ROOT = REPO_ROOT / "scripts/configs/models"
MODEL_DOC_ROOT = DOCS_ROOT / "architecture/models"
RLT_STAGE1_MODEL = MODEL_CONFIG_ROOT / "enactive_layerwise__paligemma_action_native_und_state_rlt_gelu_tanh.yaml"
RLT_STAGE2_MODEL = (
    MODEL_CONFIG_ROOT / "enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
)
OFFLINE_RUNTIME = REPO_ROOT / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
PI_DIAGNOSTICS_RUNTIME = (
    REPO_ROOT
    / "scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml"
)
_MEDIA_REFERENCE = re.compile(
    r'''(?:\(|(?:src|poster)=["'])([^)"']+\.(?:gif|jpe?g|mp4|png|webp))(?:\)|["'])''',
    re.IGNORECASE,
)


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def _yaml_excerpt(document: str, anchor: str) -> dict:
    section = _read(document).split("{#" + anchor + "}", 1)[1].split("\n##", 1)[0]
    return parse_config_yaml(section.split("```yaml\n", 1)[1].split("\n```", 1)[0])


def _skill_reference(skill: str, reference: str) -> str:
    """Verify that detailed guidance is reachable from the concise skill entry point."""
    root = REPO_ROOT / "agents/skills" / skill
    entry = (root / "SKILL.md").read_text(encoding="utf-8")
    targets = re.findall(r"\[[^\]]+\]\(([^)]+)\)", entry)
    assert reference in targets, (skill, reference)
    return (root / reference).read_text(encoding="utf-8")


def _eval_data_args(*extra: str) -> argparse.Namespace:
    parser = build_parser()
    return parser.parse_args(["eval", "data", "checkpoint", *extra])


def _online_client_args(*extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_client_args(parser)
    return parser.parse_args(["--backend", "agx_cobot", *extra])


def _subcommand_names(register) -> set[str]:
    parser = argparse.ArgumentParser()
    register(parser)
    subcommands = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    return set(subcommands.choices)


def test_online_workflows_have_one_cli_owner() -> None:
    assert "launch" not in COMMANDS
    assert "deploy" not in COMMANDS
    assert _subcommand_names(register_eval) == {"data", "droid"}
    assert _subcommand_names(register_online) == {
        "server",
        "client",
        "closed-loop",
        "habitat",
        "evtbench",
        "hm3d",
        "ovon",
        "insight",
        "render-videos",
    }


def test_rtc_public_surface_has_one_structured_runtime_and_cli_contract() -> None:
    runtime = apply_overrides(
        yaml.safe_load(PI_DIAGNOSTICS_RUNTIME.read_text(encoding="utf-8")),
        [("runtime.rtc_training_max_delay_steps", 10)],
    )

    assert runtime["runtime"]["rtc_training_max_delay_steps"] == 10
    assert runtime["runtime"]["context_mix"] == {"cot_fut_gen": 1.0}
    assert not list((REPO_ROOT / "scripts/configs/runtime").glob("*pi05*rtc*.yaml"))
    action_capabilities = model_stream_capabilities("layerwise", config={"generator_core": "action_flow"})
    video_action_capabilities = model_stream_capabilities("layerwise", config={"generator_core": "video_action_flow"})
    assert action_capabilities.supports_action_prefix_conditioning is True
    assert action_capabilities.supports_action_prefix_guidance is True
    assert video_action_capabilities.supports_action_prefix_conditioning is False
    assert video_action_capabilities.supports_action_prefix_guidance is False
    assert model_stream_capabilities("conditioned").supports_action_prefix_conditioning is True
    assert model_stream_capabilities("conditioned").supports_action_prefix_guidance is False

    assert tuple(ACTION_CHUNKING_MODES) == ("auto", "sync", "rtc")
    assert tuple(RTC_STRATEGY_CLI_CHOICES) == ("auto", "trained-prefix", "training-free")
    assert _eval_data_args().action_chunking == "auto"
    assert _eval_data_args().rtc_strategy == "auto"
    assert _eval_data_args("--action-chunking", "rtc").action_chunking == "rtc"
    assert _eval_data_args("--rtc-strategy", "training-free").rtc_strategy == "training-free"
    assert _online_client_args().action_chunking == "auto"
    assert _online_client_args().rtc_strategy == "auto"
    assert _online_client_args("--action-chunking", "sync").action_chunking == "sync"
    assert _online_client_args("--rtc-strategy", "trained-prefix").rtc_strategy == "trained-prefix"


def test_rtc_public_symbols_are_registered_in_every_authoritative_doc_owner() -> None:
    required_anchors = {
        "rtc_training_max_delay_steps": (
            "docs/configuration/index.md",
            "docs/training/runtime.md",
            "docs/training/losses.md",
            "docs/training/pi05_finetuning.md",
            "docs/training/evaluation.md",
            "docs/cli.md",
            "cli/README.md",
        ),
        "--action-chunking": (
            "docs/cli.md",
            "cli/README.md",
            "docs/training/evaluation.md",
            "docs/closed_loop/deployment.md",
            "docs/closed_loop/simulator.md",
        ),
        "--rtc-strategy": (
            "docs/cli.md",
            "cli/README.md",
            "docs/training/evaluation.md",
            "docs/closed_loop/deployment.md",
            "docs/closed_loop/simulator.md",
        ),
        "rtc_strategies": (
            "docs/configuration/index.md",
            "docs/architecture/models/index.md",
            "docs/architecture/models/layerwise_action_flow.md",
            "docs/closed_loop/simulator.md",
        ),
        "supports_action_prefix_conditioning": (
            "docs/configuration/index.md",
            "docs/architecture/models/index.md",
            "docs/architecture/models/layerwise_action_flow.md",
            "docs/architecture/models/conditioned.md",
            "docs/development/add_model.md",
        ),
        "supports_action_prefix_guidance": (
            "docs/configuration/index.md",
            "docs/architecture/models/index.md",
            "docs/architecture/models/layerwise_action_flow.md",
            "docs/development/add_model.md",
        ),
        "temporal_action_chunks": (
            "docs/closed_loop/simulator.md",
            "docs/development/add_simulator.md",
        ),
        "rtc_measured_delay_steps": (
            "docs/closed_loop/simulator.md",
            "docs/closed_loop/deployment.md",
        ),
        "online_policy_contract": ("docs/closed_loop/simulator.md",),
    }

    missing = {
        anchor: [path for path in paths if anchor not in _read(path)]
        for anchor, paths in required_anchors.items()
    }
    missing = {anchor: paths for anchor, paths in missing.items() if paths}
    assert not missing, f"public surface documentation anchors are missing: {missing}"


def test_flow_matching_padding_mode_has_one_checkpoint_owned_public_contract() -> None:
    config = FlowmatchingGeneratorConfig()
    assert config.flow_matching_padding_mode == FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE
    assert {
        FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
        FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    } == {"padded_denoise", "valid_only"}

    required_docs = (
        "docs/architecture/models/layerwise_action_flow.md",
        "docs/configuration/index.md",
        "docs/training/losses.md",
        "docs/training/diagnostics.md",
        "docs/cli.md",
        "cli/README.md",
        "tools/opendm/README.md",
    )
    missing = [path for path in required_docs if "flow_matching_padding_mode" not in _read(path)]
    assert not missing
    for skill, reference in (
        ("enactive-eval", "references/canary_protocol.md"),
        ("enactive-training", "references/monitoring_protocol.md"),
    ):
        assert "flow_matching_padding_mode" in _skill_reference(skill, reference)

    model_yaml_owners = sorted(MODEL_CONFIG_ROOT.glob("*.yaml"))
    assert all("flow_matching_padding_mode" not in path.read_text(encoding="utf-8") for path in model_yaml_owners)
    converter = _read("tools/opendm/convert_dm05_to_pi.py")
    assert "FLOW_MATCHING_PADDING_MODE_VALID_ONLY" in converter


def test_skills_link_public_surface_changes_to_shared_guidance() -> None:
    reference = "references/public_surface_change.md"
    docs_reader = _skill_reference("enactive-docs", "reader.md")
    engineering = _read("agents/skills/enactive-engineering-principles/SKILL.md")
    cli_skill = _read("agents/skills/enactive-cli/SKILL.md")
    _skill_reference("enactive-docs", reference)
    cli_rules = _skill_reference("enactive-cli", "references/configs.md")
    pull_request_template = _read(".github/pull_request_template.md")

    assert reference in docs_reader
    assert "docs/closed_loop/index.md" in docs_reader and "deployment.md" in docs_reader
    assert (DOCS_ROOT / "closed_loop/deployment.md").is_file()
    assert "enactive-docs/references/public_surface_change.md" in engineering
    assert "enactive-docs" in cli_skill
    assert "enactive-docs/references/public_surface_change.md" in cli_rules
    assert "enactive-docs/references/public_surface_change.md" in pull_request_template
    _skill_reference("enactive-engineering-principles", "references/architecture_boundaries.md")


def test_documented_model_types_match_the_registry() -> None:
    model_index = _read("docs/architecture/models/index.md")

    architecture_table = model_index.split("| `model_type` |", 1)[1].split("\n\n", 1)[0]
    documented_architectures = set(re.findall(r"^\| `([^`]+)` \|", architecture_table, re.MULTILINE))
    assert documented_architectures == set(built_in_model_types())
    assert not any(name.endswith(("_like", "-like")) for name in documented_architectures)


def test_documented_joint_action_coordinates_match_the_example_data() -> None:
    data = yaml.safe_load(_read("scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml"))
    coords = _yaml_excerpt("docs/data/configuration.md", "joint-action-coordinates")["joint_action_coordinates"]
    assert {"delta_mask", "lower", "upper", "axis_units", "gripper_unit"} <= coords.keys()
    assert coords == {key: data["joint_action_coordinates"][key] for key in coords}


def test_documented_rlt_models_split_stage1_features_and_stage2_head() -> None:
    section = _read("docs/training/rlt.md").split("{#stage-1-feature-checkpoint}", 1)[1]
    command = section.split("```bash\n", 1)[1].split("\n```", 1)[0].replace("\\\n", " ")
    stage1 = build_parser().parse_args(["--repo", str(REPO_ROOT), *shlex.split(command)[1:]])
    resolver = PresetResolver(REPO_ROOT)
    assert resolver.resolve("models", stage1.model_config or stage1.model).path == RLT_STAGE1_MODEL

    stage1_preset = yaml.safe_load(RLT_STAGE1_MODEL.read_text(encoding="utf-8"))
    stage2_preset = yaml.safe_load(RLT_STAGE2_MODEL.read_text(encoding="utf-8"))
    assert "rlt" in stage1_preset["model"] and "rlt_head" not in stage1_preset["model"]
    assert {k: v for k, v in stage2_preset["model"].items() if k != "rlt_head"} == stage1_preset["model"]
    excerpt = _yaml_excerpt("docs/configuration/yaml-models.md", "rlt-head")["model"]
    assert (excerpt["model_type"], excerpt["generator_core"]) == ("layerwise", "action_flow")
    assert {"rlt", "rlt_head"} <= excerpt.keys()
    assert excerpt == {key: stage2_preset["model"][key] for key in excerpt}
    runtime = yaml.safe_load(OFFLINE_RUNTIME.read_text(encoding="utf-8"))
    report = validate_config_bundle(model_config=stage2_preset, runtime_config=runtime, repo=REPO_ROOT)
    assert report.ok, report.errors
    stage1_report = validate_config_bundle(model_config=stage1_preset, runtime_config=runtime, repo=REPO_ROOT)
    assert not stage1_report.ok

    handoff = _yaml_excerpt("docs/training/rlt.md", "episode-component-initialization")
    assert handoff["model"]["config"] == "pi05-rlt-actor-critic"
    assert handoff["training"]["component_init_dir"]


def test_documented_offline_actor_critic_yaml_matches_the_runtime() -> None:
    example = _yaml_excerpt("docs/training/rlt.md", "offline-stage2-actor-critic")
    runtime = example["runtime"]
    assert runtime["recipe"] == "offline_actor_critic"
    assert runtime["objectives"]["behavior_cloning"]["weight"] > 0
    assert runtime["objectives"]["monte_carlo_return"]["weight"] > 0
    assert "actor" not in runtime and "critic" not in runtime
    assert {"device", "chunk_size", "feature_compute_precision", "feature_parameter_precision"} <= runtime.keys()
    assert "critic_actor_ratio" in example["training"]

    report = validate_config_bundle(runtime_config=example, repo=REPO_ROOT)
    assert report.ok, report.errors
    preset = yaml.safe_load(OFFLINE_RUNTIME.read_text(encoding="utf-8"))
    for section, fields in example.items():
        assert fields == {key: preset[section][key] for key in fields}


@pytest.mark.parametrize("document", (
    "docs/cli.md", "cli/README.md", "docs/training/rlt.md", "docs/configuration/yaml-guide.md",
    "agents/skills/enactive-cli/references/workflows.md",
))
def test_documented_offline_workflow_connects_prepare_to_fit(document: str) -> None:
    blocks = re.findall(r"^```bash\n(.*?)^```$", _read(document), re.MULTILINE | re.DOTALL)
    example, = (block for block in blocks if "--annotations" in block and "--features" in block)
    bindings = dict(re.findall(r"^(\w+)=(\S+)$", example, re.MULTILINE))
    commands = [
        shlex.split(Template(line).safe_substitute(bindings))[1:]
        for line in example.replace("\\\n", " ").splitlines() if line.startswith("enactive train ")
    ]
    prepare_command, fit_command = commands
    assert prepare_command[:2] == ["train", "prepare"] and "--runtime" in prepare_command
    assert "--model" not in prepare_command
    assert fit_command[0] == "train" and "--runtime" in fit_command and "--model" in fit_command
    parser = build_parser()
    prepare, fit = (parser.parse_args(["--repo", str(REPO_ROOT), *command]) for command in commands)
    assert (prepare.offline_command, fit.offline_command) == ("prepare", "train")
    assert prepare.config == fit.config == OFFLINE_RUNTIME
    assert PresetResolver(REPO_ROOT).resolve("models", fit.model).path == RLT_STAGE2_MODEL
    assert prepare.init is not None and prepare.init == fit.init
    assert prepare.data is not None and prepare.annotations is not None
    assert prepare.output is not None and prepare.output == fit.features
    assert fit.output_dir is not None and fit.output_dir != fit.features


def test_documented_episode_examples_keep_physical_conversion_with_the_backend() -> None:
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
    from enactive.training.rl.common.rlt_feature_contract import episode_action_encoding
    from enactive.training.rl.common.rlt_model_config import read_rlt_model_selection

    paper_job = yaml.safe_load(_read("scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml"))
    for anchor, backend in (("episode-action-config", "arx"), ("native-configuration", "mujoco")):
        example = _yaml_excerpt("docs/training/rlt.md", anchor)
        assert example["env"]["backend"] == backend
        assert not {"action_encoding", "action_std", "output_activation", "critic_input_projection"} & example["algorithm"].keys()
        assert example["model"]["config"] and example["model"]["model_path"]
        assert "output_activation" not in example["env"][backend]["action_encoding"]
        encoding = episode_action_encoding(example, backend)
        if backend == "arx":
            assert example["model"]["config"] == paper_job["model"]["config"]
            model = normalize_rlt_policy_model(read_rlt_model_selection(example["model"]["config"], repo=REPO_ROOT))
            assert model["rlt_head"]["actor"]["output_activation"] == "identity"
            assert encoding == episode_action_encoding(paper_job, backend)
        else:
            assert encoding["version"] == "direct_affine_v1"
            assert encoding["scale"] == [1] * 7 and encoding["center"] == [0] * 7


def test_config_naming_contract_has_one_documented_public_owner() -> None:
    naming_contract = _read("docs/configuration/index.md")
    for required in (
        "{#config-naming-contract}",
        "{#model-config-finite-grammar}",
        "enactive_layerwise__<understander>_action_<visual>_<state>",
        "enactive_layerwise__<understander_route>_video_action_<generator_variant>[_memory_ttt].yaml",
        "enactive_conditioned__qwen3_vl_cross_attention_dit.yaml",
        "enactive_generator__<wan>_<text_encoder>_<image_encoder>_<embodiment>.yaml",
        "<source>__<dataset_or_mix>__hN.yaml",
        "<paradigm>__<training_recipe>.yaml",
        OFFLINE_RUNTIME.name,
        "<backend>_<sharding>_gN[_<variant>][_multinode].yaml",
        "--inference-runtime <path>",
        "<task>__<provider_variant>.yaml",
        "<backend>__<robot_variant>.yaml",
        "<message_recipe>.py",
        "<owner>_<stage>.yaml",
        "<environment>_<purpose>_<algorithm>_<workers>_<slots>.yaml",
        "accelerate_prefer_backend",
    ):
        assert required in naming_contract

    ci_docs = _read("docs/development/ci.md")
    for required in (
        "tools/ci/test_config_validation.py",
        "tools/ci/test_cli_train_gpu_contract.py",
    ):
        assert required in ci_docs

    cli_config_rules = _skill_reference("enactive-cli", "references/configs.md")
    assert "docs/configuration/index.md#config-naming-contract" in cli_config_rules
    for scope in (
        "scripts/configs/models/*.yaml",
        "scripts/configs/data/*.yaml",
        "scripts/configs/runtime/*.yaml",
        "scripts/configs/runtime/accelerate/*.yaml",
        "--inference-runtime <path>",
        "scripts/configs/high_policy/*.yaml",
        "scripts/configs/robots/*.yaml",
        "scripts/configs/prompts/*.py",
        "scripts/configs/dagger/*.yaml",
        "scripts/configs/rl/*.yaml",
    ):
        assert scope in cli_config_rules
    assert "__hN" in cli_config_rules and "action_horizon" in cli_config_rules


def test_every_model_config_has_a_family_owned_explanation() -> None:
    model_index_document = _read("docs/architecture/models/index.md")
    mkdocs = _read("mkdocs.yml")
    missing: list[tuple[str, str]] = []

    for config_path in sorted(MODEL_CONFIG_ROOT.glob("*.yaml")):
        model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["model"]
        assert model_config.get("model_type") and "component_type" not in model_config, config_path.name
        model_type = model_config["model_type"]
        execution = model_execution_spec(model_type, model_config)
        target_parts = execution.config_target.split(":", 1)[0].split(".")
        models_segment = target_parts.index("models")
        owner = "_".join(target_parts[models_segment + 1 : -1])
        if owner == "tiny":
            owner = "enactive_tiny"
        document = MODEL_DOC_ROOT / f"{owner}.md"
        if not document.is_file():
            missing.append((config_path.name, f"missing family document {document.name}"))
            continue

        relative_document = document.relative_to(DOCS_ROOT).as_posix()
        if f"./{document.name}" not in model_index_document:
            missing.append((config_path.name, "family document is missing from model index"))
        if relative_document not in mkdocs:
            missing.append((config_path.name, "family document is missing from MkDocs nav"))

        marker = f"`{config_path.name}`"
        table_rows = [
            line
            for line in document.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith("|") and marker in line
        ]
        explained = False
        for row in table_rows:
            cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
            other_cells = [cell for cell in cells if marker not in cell]
            if any(cell.strip("`* ") for cell in other_cells):
                explained = True
                break
        if not explained:
            missing.append(
                (config_path.name, "missing a descriptive table row in its family document")
            )
            continue

        if model_type == "layerwise" and model_config["generator_core"] == "action_flow":
            selections = generator_core_spec("action_flow").operators.default_selections() | model_config.get(
                "operators", {}
            )
            expected_operator_labels = []
            for operator in ("mot_attention", "gelu", "glu"):
                selection = normalize_operator_selection(
                    operator,
                    selections[operator],
                    path=f"operators.{operator}",
                )
                expected_operator_labels.append(
                    {f"`{selection.numerics} / {selection.backend}`"}
                )
            if not any(
                all(any(label in row for label in labels) for labels in expected_operator_labels)
                for row in table_rows
            ):
                missing.append(
                    (
                        config_path.name,
                        "Model table row must document the effective MoT, GELU, and GLU pairs",
                    )
                )

    assert not missing, missing


def test_conditioned_external_source_examples_match_source_neutral_model_configs() -> None:
    document = _read("docs/architecture/models/conditioned.md")
    gr00t = yaml.safe_load(
        _read(
            "scripts/configs/models/"
            "enactive_conditioned__qwen3_vl_cross_attention_dit.yaml"
        )
    )["model"]
    psi0 = yaml.safe_load(
        _read(
            "scripts/configs/models/"
            "enactive_conditioned__qwen3_vl_joint_attention_dit.yaml"
        )
    )["model"]

    assembly_fields = (
        "conditioned_action_core",
        "conditioned_condition_source",
        "conditioned_condition_projector",
        "conditioned_condition_layer_index",
        "conditioned_condition_visual_layer_index",
    )
    assert {field: gr00t[field] for field in assembly_fields} == {
        "conditioned_action_core": "cross_attention_dit",
        "conditioned_condition_source": "understander_hidden_states",
        "conditioned_condition_projector": "qformer",
        "conditioned_condition_layer_index": -1,
        "conditioned_condition_visual_layer_index": 14,
    }
    assert {field: psi0[field] for field in assembly_fields} == {
        "conditioned_action_core": "joint_attention_dit",
        "conditioned_condition_source": "understander_hidden_states",
        "conditioned_condition_projector": "identity",
        "conditioned_condition_layer_index": -1,
        "conditioned_condition_visual_layer_index": None,
    }

    for required in (
        "{#conditioned-gr00t-example}",
        "{#conditioned-psi0-example}",
        "enactive_conditioned__qwen3_vl_cross_attention_dit.yaml",
        "enactive_conditioned__qwen3_vl_joint_attention_dit.yaml",
        "enactive psi0 train-lockstep",
    ):
        assert required in document

    ci_document = _read("docs/development/ci.md")
    for required in (
        "test_conditioned_generator_component_checkpoint.py",
        "test_conditioned_joint_attention_dit.py",
    ):
        assert required in ci_document


def test_documentation_local_media_references_resolve_from_source_files() -> None:
    missing: list[str] = []
    outside_docs: list[str] = []
    for document in sorted(DOCS_ROOT.rglob("*.md")):
        source = document.read_text(encoding="utf-8")
        for match in _MEDIA_REFERENCE.finditer(source):
            reference = match.group(1).split("?", 1)[0].split("#", 1)[0]
            if "://" in reference or reference.startswith("/"):
                continue
            target = (document.parent / reference).resolve()
            label = f"{document.relative_to(REPO_ROOT)} -> {reference}"
            if not target.is_relative_to(DOCS_ROOT.resolve()):
                outside_docs.append(label)
            elif not target.is_file():
                missing.append(label)
    assert not outside_docs, f"documentation media escapes docs/: {outside_docs}"
    assert not missing, f"documentation media is missing: {missing}"
