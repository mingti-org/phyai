from __future__ import annotations

import ast
import configparser
from pathlib import Path
import posixpath
import re

import yaml

from tools.ci import architecture_contract
from tools.ci.architecture_contract import (
    DYNAMIC_IMPORT_OWNERS,
    REPO_ROOT,
    SERVICE_INVENTORY,
    TASK_NEUTRAL_CAPABILITY_RESOLVERS,
    control_flow_string_literals,
    dynamic_import_primitives,
    imported_modules,
    listener_primitives,
    mapping_key_string_literals,
    model_load_primitives,
    python_files,
    dataset_source_kinds,
    registered_model_names,
    registered_simulator_names,
    source_loading_sites,
)


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def test_benchmark_submodules_follow_owner_branches() -> None:
    config = configparser.ConfigParser()
    config.read(REPO_ROOT.parent / ".gitmodules", encoding="utf-8")
    expected = {
        "benchmarks/Habitat-Navigation-Benchmark": (
            "https://github.com/mingti-org/Habitat-Navigation-Benchmark.git",
            "main",
        ),
        "benchmarks/UE-Navigation-Benchmark": (
            "https://github.com/mingti-org/NavBench.git",
            "main",
        ),
        "benchmarks/EVTBench": (
            "https://github.com/mingti-org/EVTBench.git",
            "main",
        ),
    }
    actual = {}
    for section in config.sections():
        path = config.get(section, "path", fallback="")
        if not path.startswith("phyai-enactive/"):
            continue
        path = path.removeprefix("phyai-enactive/")
        if path in expected:
            actual[path] = (
                config.get(section, "url", fallback=""),
                config.get(section, "branch", fallback=""),
            )
    assert actual == expected


def test_workflows_do_not_unconditionally_clone_private_benchmark_submodules() -> None:
    workflows = REPO_ROOT / ".github" / "workflows"
    ci = (workflows / "ci.yml").read_text(encoding="utf-8")
    canary = (workflows / "canary.yml").read_text(encoding="utf-8")
    gpu_smoke = (workflows / "gpu-smoke.yml").read_text(encoding="utf-8")
    golden_path = (workflows / "golden-path.yml").read_text(encoding="utf-8")

    assert "submodules: recursive" not in "\n".join(
        (ci, canary, gpu_smoke, golden_path)
    )
    assert "NAVBENCH_READ_TOKEN: ${{ secrets.NAVBENCH_READ_TOKEN }}" in ci
    assert 'if [[ -z "$NAVBENCH_READ_TOKEN" ]]' in ci
    assert "benchmarks/UE-Navigation-Benchmark" in ci
    assert "git submodule update --init --recursive" in canary
    assert "benchmarks/Habitat-Navigation-Benchmark" in canary
    assert "benchmarks/UE-Navigation-Benchmark" not in canary


def test_network_services_match_the_declared_inventory_and_do_not_load_models() -> None:
    detected = {
        _relative(path): listener_primitives(path)
        for path in python_files(
            REPO_ROOT / "enactive",
            REPO_ROOT / "cli",
            REPO_ROOT / "scripts",
        )
        if listener_primitives(path)
    }
    assert set(detected) == set(SERVICE_INVENTORY), (
        f"Network service inventory mismatch: detected={detected}, declared={SERVICE_INVENTORY}"
    )
    assert [path for path, kind in SERVICE_INVENTORY.items() if kind == "policy_http_host"] == [
        "enactive/runtime/inference/service.py"
    ]
    violations = {
        path: sorted(model_load_primitives(REPO_ROOT / path))
        for path in SERVICE_INVENTORY
        if model_load_primitives(REPO_ROOT / path)
    }
    assert not violations, f"Network listeners must not load policy models directly: {violations}"


def test_dynamic_imports_are_owned_by_declared_registries_or_loaders() -> None:
    detected = {
        _relative(path): sorted(dynamic_import_primitives(path))
        for path in python_files(
            REPO_ROOT / "enactive",
            REPO_ROOT / "cli",
            REPO_ROOT / "scripts",
        )
        if dynamic_import_primitives(path)
    }
    assert set(detected) == set(DYNAMIC_IMPORT_OWNERS), (
        f"Dynamic import ownership mismatch: detected={detected}, declared={DYNAMIC_IMPORT_OWNERS}"
    )


def test_machine_specific_launch_tree_cannot_bypass_cli_entrypoints() -> None:
    launch_root = REPO_ROOT / ".launch"
    files = (
        sorted(path.relative_to(REPO_ROOT).as_posix() for path in launch_root.rglob("*") if path.is_file())
        if launch_root.exists()
        else []
    )
    assert not files, (
        "Machine-specific .launch scripts bypass the shared CLI/watchdog path; "
        f"move reusable behavior to scripts/entrypoints and keep deployment inputs external: {files}"
    )


def test_current_documentation_does_not_contain_personal_absolute_paths() -> None:
    roots = (
        REPO_ROOT / "README.md",
        REPO_ROOT / "agents",
        REPO_ROOT / "cli",
        REPO_ROOT / "docs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "tools",
    )
    markdown_files = []
    for root in roots:
        if root.is_file():
            markdown_files.append(root)
        elif root.is_dir():
            markdown_files.extend(root.rglob("*.md"))
    violations = {}
    for path in markdown_files:
        lines = path.read_text(encoding="utf-8").splitlines()
        matches = [
            f"{line_number}:{line.strip()}"
            for line_number, line in enumerate(lines, start=1)
            if re.search(r"(?<![A-Za-z0-9_.-])/(?:home|data|Users)/", line)
        ]
        if matches:
            violations[_relative(path)] = matches
    assert not violations, (
        f"Current docs/examples must use <repo>, relative paths, or environment variables: {violations}"
    )


def _mkdocs_config() -> dict:
    # These checks inspect navigation/theme strings only; Python plugin tags
    # belong to MkDocs, not to this dependency-light architecture check.
    return yaml.load((REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_experiment_log_is_not_in_documentation_navigation() -> None:
    # Experiment logs are ignored local artifacts, absent in clean checkouts.
    # The public contract governs published docs, not a developer's log contents.
    config = _mkdocs_config()
    assert "experiment_log_pi.md" not in {
        path for _label, path in _mkdocs_nav_pages(config["nav"])
    }


def _mkdocs_nav_pages(items: list[object]) -> list[tuple[str, str]]:
    pages: list[tuple[str, str]] = []
    for item in items:
        assert isinstance(item, dict) and len(item) == 1, f"Invalid mkdocs nav item: {item!r}"
        label, target = next(iter(item.items()))
        if isinstance(target, str):
            pages.append((str(label), target))
        else:
            assert isinstance(target, list), f"Invalid mkdocs nav target for {label!r}: {target!r}"
            pages.extend(_mkdocs_nav_pages(target))
    return pages


def test_mkdocs_navigation_labels_match_article_titles() -> None:
    config = _mkdocs_config()
    pages = _mkdocs_nav_pages(config["nav"])
    nav_paths = {relative_path for _label, relative_path in pages}
    docs_root = REPO_ROOT / str(config.get("docs_dir", "docs"))
    markdown_paths = {path.relative_to(docs_root).as_posix() for path in docs_root.rglob("*.md")}
    assert nav_paths == markdown_paths, (
        "Every documentation article must appear exactly once in mkdocs nav: "
        f"missing={sorted(markdown_paths - nav_paths)}, unknown={sorted(nav_paths - markdown_paths)}"
    )

    mismatches = {}
    for label, relative_path in pages:
        lines = (docs_root / relative_path).read_text(encoding="utf-8").splitlines()
        heading = lines[0][2:].strip() if lines and lines[0].startswith("# ") else None
        if heading != label:
            mismatches[relative_path] = {"nav": label, "h1": heading}
    assert not mismatches, f"MkDocs leaf labels must exactly match article H1 titles: {mismatches}"


def test_raw_html_images_resolve_from_mkdocs_output_routes() -> None:
    config = _mkdocs_config()
    docs_root = REPO_ROOT / str(config.get("docs_dir", "docs"))
    unresolved = {}
    for markdown_path in docs_root.rglob("*.md"):
        relative_path = markdown_path.relative_to(docs_root)
        output_route = relative_path.parent if relative_path.name == "index.md" else relative_path.with_suffix("")
        source = markdown_path.read_text(encoding="utf-8")
        for src in re.findall(r'<img\s+[^>]*src="([^"]+)"', source):
            if src.startswith(("data:", "http://", "https://")):
                continue
            clean_src = src.split("?", 1)[0].split("#", 1)[0]
            resolved = posixpath.normpath(posixpath.join(output_route.as_posix(), clean_src))
            target = docs_root / resolved.lstrip("/")
            if resolved == ".." or resolved.startswith("../") or not target.is_file():
                unresolved.setdefault(relative_path.as_posix(), []).append(
                    {"src": src, "resolved": resolved}
                )
    assert not unresolved, f"Raw HTML image paths must resolve from MkDocs output routes: {unresolved}"


def test_model_input_action_context_is_nested_under_architecture() -> None:
    config = _mkdocs_config()
    top_level = {label: target for item in config["nav"] for label, target in item.items()}
    assert "模型输入、动作与上下文" not in top_level

    architecture = top_level["架构设计"]
    architecture_groups = {
        label: target for item in architecture for label, target in item.items()
    }
    component_pages = architecture_groups["通用能力与组件"]
    assert {"动作分词器": "architecture/components/action_tokenizer.md"} in component_pages
    assert (REPO_ROOT / "docs/architecture/components/action_tokenizer.md").is_file()
    assert not (REPO_ROOT / "docs/action_context/action_tokens.md").exists()

    contract_pages = architecture_groups["模型输入、动作与上下文"]
    assert contract_pages == [
        {"模型输入、动作与上下文": "action_context/index.md"},
        {"Prompt 与上下文": "action_context/prompt.md"},
        {"Summary 状态": "action_context/summary.md"},
    ]


def test_mkdocs_palette_follows_system_theme() -> None:
    config = _mkdocs_config()
    palettes = config["theme"]["palette"]
    assert [palette["media"] for palette in palettes] == [
        "(prefers-color-scheme: light)",
        "(prefers-color-scheme: dark)",
    ]
    assert [palette["scheme"] for palette in palettes] == ["default", "slate"]
    assert all(palette["toggle"]["name"] for palette in palettes)


def test_legacy_python_package_and_placeholder_entrypoint_do_not_exist() -> None:
    legacy_paths = [REPO_ROOT / "xnav", REPO_ROOT / "main.py"]
    existing = [path.relative_to(REPO_ROOT).as_posix() for path in legacy_paths if path.exists()]
    assert not existing, (
        "Use the enactive package and cli/main.py entrypoint; remove legacy packages, root "
        f"placeholders, re-exports, and bytecode caches: {existing}"
    )


def test_high_policy_has_one_navigation_runtime_owner() -> None:
    legacy_root = REPO_ROOT / "high_policy"
    owner = REPO_ROOT / "enactive/runtime/inference/navigation/high_policy"
    assert not legacy_root.exists(), "High-policy runtime must not live in a top-level second package"
    assert {
        "contract.py",
        "config.py",
        "registry.py",
        "schedule.py",
    }.issubset({path.name for path in owner.glob("*.py")})
    assert not (owner / "providers").exists()
    assert {path.name for path in owner.iterdir() if path.is_dir() and (path / "__init__.py").is_file()} == {
        "mrr",
        "codex_agent",
    }

    env_readers = []
    for path in owner.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "os.getenv(" in source:
            env_readers.append(path.relative_to(REPO_ROOT).as_posix())
    assert env_readers == ["enactive/runtime/inference/navigation/high_policy/config.py"]

    server = (REPO_ROOT / "enactive/runtime/inference/navigation/handler.py").read_text(encoding="utf-8")
    assert "from high_policy" not in server
    assert "enactive.runtime.inference.navigation.high_policy" in server
    config_source = (owner / "config.py").read_text(encoding="utf-8")
    assert "_PROVIDERS" not in config_source
    assert "_SEGMENT_MODES" not in config_source
    assert "registered_high_policy_modes" in config_source
    assert "high_policy_supports_segment_scheduler" in config_source


def test_navigation_and_manipulation_have_distinct_inference_owners() -> None:
    inference = REPO_ROOT / "enactive/runtime/inference"
    navigation = inference / "navigation"
    manipulation = inference / "manipulation"
    runtime = inference / "common"
    assert {path.name for path in inference.glob("*.py")} == {
        "__init__.py",
        "server.py",
        "service.py",
    }, "The inference package root is reserved for the one shared policy service"
    assert (navigation / "handler.py").is_file()
    assert {"handler.py", "server_config.py"}.issubset({path.name for path in manipulation.glob("*.py")})
    assert {
        "action_noise.py",
        "checkpoint.py",
        "image_utils.py",
        "model_modes.py",
        "precision.py",
    }.issubset({path.name for path in runtime.glob("*.py")})
    assert not (inference / "policy_server.py").exists()
    assert not (inference / "common/handler.py").exists()

    task_imports = {
        "enactive.runtime.inference.navigation",
        "enactive.runtime.inference.manipulation",
    }
    runtime_violations = {}
    for path in runtime.rglob("*.py"):
        violations = sorted(
            f"{lineno}:{module}"
            for lineno, module in imported_modules(path)
            if any(module == owner or module.startswith(owner + ".") for owner in task_imports)
        )
        if violations:
            runtime_violations[_relative(path)] = violations
    assert not runtime_violations, (
        f"Task-neutral inference runtime must not depend on task owners: {runtime_violations}"
    )

    handler = (manipulation / "handler.py").read_text(encoding="utf-8")
    assert "ManipulationPolicyHandler" in handler
    assert "enactive.runtime.inference.navigation" not in handler
    assert "os.getenv(" not in handler

    env_readers = []
    for path in manipulation.rglob("*.py"):
        if "os.getenv(" in path.read_text(encoding="utf-8"):
            env_readers.append(path.relative_to(REPO_ROOT).as_posix())
    assert env_readers == ["enactive/runtime/inference/manipulation/server_config.py"]

    server = (inference / "server.py").read_text(encoding="utf-8")
    assert "ONLINE_POLICY_CONTRACT_MANIPULATION" in server
    assert "enactive.runtime.inference.manipulation.handler" in server

    manipulation_high_policy = manipulation / "high_policy"
    assert {"contract.py", "config.py", "registry.py"}.issubset(
        {path.name for path in manipulation_high_policy.glob("*.py")}
    )
    assert not (manipulation_high_policy / "providers").exists()
    assert (manipulation_high_policy / "codex_harness/policy.py").is_file()
    high_policy_contract = (manipulation_high_policy / "contract.py").read_text(encoding="utf-8")
    assert "state_xyzyaw" not in high_policy_contract
    assert "move_to" in high_policy_contract
    manipulation_config = (manipulation_high_policy / "config.py").read_text(encoding="utf-8")
    assert "_PROVIDERS" not in manipulation_config
    assert "registered_manipulation_high_policy_modes" in manipulation_config

    harness_provider = manipulation_high_policy / "codex_harness"
    harness_modules = {
        "execution.py",
        "memory.py",
        "perception.py",
        "policy.py",
        "prompt.py",
        "sam3.py",
        "session.py",
        "tools.py",
    }
    assert harness_modules.issubset({path.name for path in harness_provider.glob("*.py")})
    harness_sources = {path.name: path.read_text(encoding="utf-8") for path in harness_provider.glob("*.py")}
    policy_source = harness_sources["policy.py"]
    for implementation in (
        "def _response(",
        "def _execute_local_tool(",
        "def _segment(",
        "def _start_vla_macro(",
        "def _read_task_memory(",
    ):
        assert implementation not in policy_source
    assert "def tools_for(" in harness_sources["prompt.py"]
    assert "def _execute_local_tool(" in harness_sources["tools.py"]
    embedded_task_recipes = {
        path.relative_to(REPO_ROOT).as_posix(): "microwave"
        for path in harness_provider.glob("*.py")
        if "microwave" in path.read_text(encoding="utf-8").casefold()
    }
    assert not embedded_task_recipes, (
        "Task-specific manipulation recipes belong to Task/Global Memory, not the generic provider: "
        f"{embedded_task_recipes}"
    )


def test_runtime_does_not_depend_on_external_reference_projects() -> None:
    forbidden_roots = ("robots.libero", "rpent")
    violations: dict[str, list[str]] = {}
    for path in python_files(
        REPO_ROOT / "enactive",
        REPO_ROOT / "cli",
        REPO_ROOT / "scripts",
        REPO_ROOT / "tools",
    ):
        matches = sorted(
            f"{lineno}:{module}"
            for lineno, module in imported_modules(path)
            if any(module == root or module.startswith(root + ".") for root in forbidden_roots)
        )
        if matches:
            violations[_relative(path)] = matches
    assert not violations, (
        "External parity repositories are not Enactive Python dependencies: "
        f"{violations}"
    )

    # These owners load explicit assets or isolate simulator SDKs. Policy model
    # implementations must use installed packages, never arbitrary source trees.
    allowed = {
        ("enactive/modeling/models/common/model_catalog.py", "model_component_specs"),
        ("enactive/core/prompt/config.py", "load_prompt_module"),
        ("enactive/runtime/simulator/remote/ue/tasks.py", "_load_navbench_api"),
        ("enactive/runtime/simulator/habitat.py", "HabitatSimulatorClient._import_habitat"),
        # Native subprocesses remove their script directory so habitat.py cannot
        # shadow the installed SDK. Their helpers load only the pinned dataset/
        # metric implementation or the local shadow simulator, never a policy.
        ("enactive/runtime/simulator/hm3d_worker.py", "main"),
        ("enactive/runtime/simulator/hm3d_worker.py", "NativeRuntime._teacher_plan"),
        ("enactive/runtime/simulator/ovon_worker.py", "main"),
        ("enactive/runtime/simulator/ovon_worker.py", "_load_module"),
        # Isaac runs in its native interpreter against the pinned INSIGHT SDK.
        ("enactive/evaluation/online/insight_runner.py", "main"),
            ("enactive/runtime/simulator/evtbench_worker.py", ""),
        # ROS Python loads only dependency-neutral pipe and image helpers.
        ("enactive/runtime/simulator/agx_cobot/worker.py", ""),
        ("enactive/runtime/simulator/arx_worker.py", ""),
        ("enactive/runtime/simulator/mujoco/libero_worker.py", ""),
        # Native manipulation subprocesses remove the local script directory
        # to avoid shadowing installed simulator SDK modules.
        ("enactive/runtime/simulator/robotwin_worker.py", ""),
        ("enactive/runtime/simulator/mujoco/robocasa_worker.py", ""),
        ("enactive/modeling/models/layerwise/video_action_flow/video_generation.py", "generate_video_reference"),
    }
    actual = {
        (_relative(path), scope)
        for path in python_files(REPO_ROOT / "enactive", REPO_ROOT / "cli")
        for scope, _line in source_loading_sites(path)
    }
    assert actual == allowed, (
        f"Source loading must remain in its declared asset/SDK/parity owner: "
        f"unexpected={actual - allowed}, retired={allowed - actual}"
    )

    def source_path_keys(value, location=""):
        if isinstance(value, dict):
            for key, item in value.items():
                field = f"{location}.{key}" if location else str(key)
                if key == "code_path" or str(key).endswith("_code_path"):
                    yield field
                yield from source_path_keys(item, field)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from source_path_keys(item, f"{location}[{index}]")

    config_violations = {}
    for owner in ("models", "high_policy", "inference"):
        for path in (REPO_ROOT / "scripts/configs" / owner).glob("*.yaml"):
            fields = list(source_path_keys(yaml.safe_load(path.read_text())))
            if fields:
                config_violations[_relative(path)] = fields
    assert not config_violations, f"Runtime presets must not locate source checkouts: {config_violations}"


def test_vlm_layer_aligned_decoder_contract_is_model_family_neutral() -> None:
    vlm_root = REPO_ROOT / "enactive/modeling/components/vlm"
    backend_tree = ast.parse((vlm_root / "backend.py").read_text(encoding="utf-8"))
    reexports = {
        alias.asname or alias.name: node.module
        for node in backend_tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert reexports.get("LayerAlignedDecoderAdapter") == "enactive.modeling.components.vlm.decoder"
    assert reexports.get("LayerAlignedDecoderSpec") == "enactive.modeling.components.vlm.context"

    forbidden = {
        "PiDecoderAdapter",
        "PiVLMArchitectureSpec",
        "create_pi_decoder_adapter",
        "get_pi_architecture_spec",
        "pi_decoder_adapter_cls",
    }
    violations = {
        _relative(path): sorted(token for token in forbidden if token in path.read_text(encoding="utf-8"))
        for path in vlm_root.glob("*.py")
        if any(token in path.read_text(encoding="utf-8") for token in forbidden)
    }
    assert not violations, f"Layer-aligned decoder access is a VLM capability, not a Pi-owned interface: {violations}"


def _routing_violations(roots: tuple[Path, ...], names: set[str]) -> list[str]:
    violations: list[str] = []
    for path in python_files(*roots):
        for lineno, value in control_flow_string_literals(path):
            if value in names:
                violations.append(f"{_relative(path)}:{lineno}: routes on {value!r}")
    return violations


def test_generic_layers_do_not_route_on_registered_model_names() -> None:
    names = registered_model_names()
    assert names
    violations = _routing_violations(
        tuple(
            REPO_ROOT / "enactive" / name
            for name in ("checkpoint", "client", "dataset", "eval", "inference", "rl", "simulator", "trainer")
        ),
        names,
    )
    assert not violations, "Generic layers must dispatch through model hooks/registry:\n" + "\n".join(violations)


def test_parameter_namespace_exception_preserves_model_identity_checks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(architecture_contract, "REPO_ROOT", tmp_path)
    diagnostics = tmp_path / "enactive/training/sft/diagnostics.py"
    diagnostics.parent.mkdir(parents=True)
    source = (
        "def _param_group(name, model_type, config):\n"
        "    clean = name.removeprefix('module.')\n"
        "    if 'generator' in clean: return 'generator'\n"
        "    if model_type == 'generator': return 'bad'\n"
        "    if config.model_type == 'generator': return 'bad'\n"
        "    if config['model_type'] == 'generator': return 'bad'\n"
        "    if 'generator' in model_type: return 'bad'\n"
        "def other_function(clean):\n"
        "    if 'generator' in clean: return 'bad'\n"
    )
    diagnostics.write_text(source, encoding="utf-8")
    assert sorted(
        lineno for lineno, value in control_flow_string_literals(diagnostics) if value == "generator"
    ) == [4, 5, 6, 7, 9]

    other_module = diagnostics.with_name("other.py")
    other_module.write_text(source, encoding="utf-8")
    assert sorted(
        lineno for lineno, value in control_flow_string_literals(other_module) if value == "generator"
    ) == [3, 4, 5, 6, 7, 9]


def test_policy_and_training_layers_do_not_route_on_simulator_names() -> None:
    names = registered_simulator_names()
    assert names
    violations = _routing_violations(
        tuple(REPO_ROOT / "enactive" / name for name in ("checkpoint", "client", "inference", "trainer"))
        + (REPO_ROOT / "scripts/entrypoints/realworld",),
        names,
    )
    assert not violations, "Use SimulatorClient capabilities/registry instead of backend names:\n" + "\n".join(
        violations
    )


def test_task_neutral_capability_resolvers_do_not_read_identity_fields() -> None:
    identity_fields = {
        "adapter",
        "backend",
        "dataset_type",
        "model_type",
        "online_policy_contract",
        "profile",
        "simulator_name",
        "task",
        "task_type",
    }
    owners = tuple(REPO_ROOT / path for path in TASK_NEUTRAL_CAPABILITY_RESOLVERS)
    assert all(path.is_file() for path in owners)
    violations = {
        _relative(path): sorted(
            f"{lineno}:{key}"
            for lineno, key in mapping_key_string_literals(path)
            if key in identity_fields
        )
        for path in owners
    }
    violations = {path: values for path, values in violations.items() if values}
    assert not violations, (
        "Task-neutral capability negotiation must consume explicit capabilities, "
        f"not task/model/dataset/backend identity fields: {violations}"
    )
    action_chunking_keys = {
        key
        for _lineno, key in mapping_key_string_literals(
            REPO_ROOT / "enactive/core/common/action_chunking.py"
        )
    }
    assert {
        "action_chunking",
        "action_chunking_modes",
        "client_capabilities",
        "rtc_action_prefix",
        "rtc_max_prefix_steps",
        "rtc_strategies",
        "rtc_strategy",
        "rtc_training_max_delay_steps",
    }.issubset(action_chunking_keys)


def test_non_data_layers_do_not_route_on_dataset_source_kinds() -> None:
    names = dataset_source_kinds()
    assert names
    violations = _routing_violations(
        tuple(
            REPO_ROOT / "enactive" / name for name in ("checkpoint", "client", "dagger", "eval", "inference", "trainer")
        ),
        names,
    )
    assert not violations, "Dataset behavior must be exposed as a contract, not source-kind routing:\n" + "\n".join(
        violations
    )


def test_relative_imports_are_resolved_for_layer_checks() -> None:
    imports = dict(imported_modules(REPO_ROOT / "enactive/runtime/simulator/canonical.py"))
    assert "enactive.runtime.simulator.base" in imports.values()
