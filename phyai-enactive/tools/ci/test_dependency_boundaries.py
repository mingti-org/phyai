from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

from tools.ci.architecture_contract import imported_modules, module_matches


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOTS = (REPO_ROOT / "enactive", REPO_ROOT / "scripts")
TEXT_SUFFIXES = {".bash", ".json", ".sh", ".toml", ".yaml", ".yml"}
TOOLS_PATH_RE = re.compile(r"(?:^|[/\\])tools(?:[/\\]|$)")
TOOLS_MODULE_RE = re.compile(r"(?:^|[\s\"'=])tools(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
TOOLS_CLI_RE = re.compile(r"(?:^|\s)(?:enactive|cli)\s+tools?(?:\s|$)")


def test_precision_validation_does_not_import_torch() -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "from enactive.core.checkpoint.schema import training_precision_contract, validate_checkpoint_runtime_abi; "
            "from enactive.training.sft.runtime_config import TrainerRuntimeConfig; "
            "import sys; "
            "contract = training_precision_contract({'training_compute_precision': 'bf16', "
            "'training_parameter_precision': 'bf16', 'optimizer_precision': 'fp32', 'reduction_precision': 'fp32', "
            "'training_parameter_precision_overrides': {'bridge': 'float32'}}); "
            "validate_checkpoint_runtime_abi(contract); "
            "assert contract['training_parameter_precision_overrides'] == {'bridge': 'fp32'}; "
            "assert TrainerRuntimeConfig(compute_precision='bf16').parameter_precision == 'bf16'; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _is_indirect_tools_cli_import(module: str, imported_name: str | None = None) -> bool:
    if module == "cli.commands.tool" or module.startswith("cli.commands.tool."):
        return True
    return module == "cli.commands" and imported_name == "tool"


def _python_violations(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []
    mapping_keys = {
        id(key)
        for candidate in ast.walk(tree)
        if isinstance(candidate, ast.Dict)
        for key in candidate.keys
        if key is not None
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "tools" or alias.name.startswith("tools."):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
                if _is_indirect_tools_cli_import(alias.name):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: indirect tools CLI import")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and (module == "tools" or module.startswith("tools.")):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: from {module} import ...")
            if node.level == 0 and any(_is_indirect_tools_cli_import(module, alias.name) for alias in node.names):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: indirect tools CLI import")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in mapping_keys:
                continue
            value = node.value.strip()
            if (
                TOOLS_PATH_RE.search(value)
                or TOOLS_MODULE_RE.search(value)
                or TOOLS_CLI_RE.search(value)
                or "cli.commands.tool" in value
            ):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: tools runtime string {value!r}")
        elif isinstance(node, (ast.List, ast.Tuple)):
            values = [item.value for item in node.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
            command = " ".join(values)
            if TOOLS_CLI_RE.search(command):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: indirect tools CLI command")
    return violations


def test_relative_tools_module_is_not_a_top_level_tools_dependency(tmp_path: Path) -> None:
    package = tmp_path / "enactive" / "example"
    package.mkdir(parents=True)
    source = package / "policy.py"
    source.write_text("from .tools import LocalTools\n", encoding="utf-8")
    assert _python_violations(source) == []


def _text_violations(path: Path) -> list[str]:
    violations: list[str] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if (
            TOOLS_PATH_RE.search(line)
            or TOOLS_MODULE_RE.search(line)
            or TOOLS_CLI_RE.search(line)
            or "cli.commands.tool" in line
        ):
            violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line}")
    return violations


def test_enactive_and_scripts_do_not_depend_on_tools() -> None:
    violations: list[str] = []
    for root in SOURCE_ROOTS:
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if path.suffix == ".py":
                violations.extend(_python_violations(path))
            elif path.suffix in TEXT_SUFFIXES:
                violations.extend(_text_violations(path))
            if path.is_symlink() and "tools" in path.resolve().parts:
                violations.append(f"{path.relative_to(REPO_ROOT)}: symlink targets tools/")

    assert not violations, "Reverse dependencies on tools/ are forbidden:\n" + "\n".join(violations)


def _forbidden_layer_imports(
    root: Path,
    *,
    forbidden_prefixes: tuple[str, ...],
) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        for lineno, module in imported_modules(path):
            if any(module_matches(module, prefix) for prefix in forbidden_prefixes):
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{lineno}: imports {module}"
                )
    return violations


def test_common_layer_does_not_depend_on_product_subsystems() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "core" / "common",
        forbidden_prefixes=(
            "enactive.runtime.client",
            "enactive.data",
            "enactive.evaluation",
            "enactive.runtime.inference",
            "enactive.modeling.models",
            "enactive.training.rl",
            "enactive.runtime.simulator",
            "enactive.training.sft",
        ),
    )
    assert not violations, "Common-layer reverse dependencies are forbidden:\n" + "\n".join(violations)


def test_dataset_layer_does_not_select_models_or_runtimes() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "data" / "trajectory",
        forbidden_prefixes=(
            "enactive.core.checkpoint",
            "enactive.runtime.client",
            "enactive.evaluation",
            "enactive.runtime.inference",
            "enactive.modeling.models",
            "enactive.training.rl",
            "enactive.runtime.simulator",
            "enactive.training.sft",
        ),
    )
    assert not violations, "Dataset-layer responsibility violations:\n" + "\n".join(violations)


def test_dataset_layer_does_not_own_trainer_callbacks() -> None:
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "enactive" / "data" / "trajectory").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {
                base.id if isinstance(base, ast.Name) else base.attr
                for base in node.bases
                if isinstance(base, (ast.Name, ast.Attribute))
            }
            if "TrainerCallback" in bases:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {node.name}"
                )
    assert not violations, "Dataset code may build payloads but cannot own Trainer callbacks:\n" + "\n".join(violations)


def test_simulator_layer_does_not_depend_on_inference_runtime() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "runtime" / "simulator",
        forbidden_prefixes=("enactive.runtime.inference",),
    )
    assert not violations, "Simulator must depend on common wire contracts, not inference:\n" + "\n".join(violations)


def test_inference_layer_does_not_depend_on_eval_or_data_implementations() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "runtime" / "inference",
        forbidden_prefixes=(
            "enactive.runtime.client",
            "enactive.data.adapters",
            "enactive.data.common",
            "enactive.data.trajectory",
            "enactive.data.vla",
            "enactive.data.vqa",
            "enactive.evaluation",
            "enactive.training.rl",
            "enactive.training.sft",
        ),
    )
    assert not violations, "Inference must own runtime logic instead of importing eval/data:\n" + "\n".join(violations)


def test_model_layer_does_not_depend_on_runtime_consumers() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "modeling" / "models",
        forbidden_prefixes=(
            "enactive.runtime.client",
            "enactive.data",
            "enactive.evaluation",
            "enactive.runtime.inference",
            "enactive.training.rl",
            "enactive.runtime.simulator",
            "enactive.training.sft",
        ),
    )
    assert not violations, "Models must expose hooks without importing runtime consumers:\n" + "\n".join(violations)


def test_checkpoint_layer_does_not_depend_on_dataset_implementations() -> None:
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "core" / "checkpoint",
        forbidden_prefixes=("enactive.data",),
    )
    assert not violations, "Checkpoint publication must consume payloads without importing data implementations:\n" + "\n".join(
        violations
    )


def test_core_checkpoint_and_trainer_do_not_import_model_families() -> None:
    from tools.ci.architecture_contract import registered_model_names

    model_prefixes = tuple(f"enactive.modeling.models.{name}" for name in sorted(registered_model_names()))
    violations = _forbidden_layer_imports(
        REPO_ROOT / "enactive" / "core" / "checkpoint",
        forbidden_prefixes=model_prefixes,
    )
    violations.extend(
        _forbidden_layer_imports(
            REPO_ROOT / "enactive" / "training" / "sft",
            forbidden_prefixes=model_prefixes,
        )
    )
    assert not violations, "Core checkpoint/trainer code must use model hooks and registries:\n" + "\n".join(violations)
