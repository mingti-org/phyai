"""Pure-stdlib static analysis helpers for Enactive architecture contracts."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

SERVICE_INVENTORY = {
    "enactive/runtime/client/dashboard.py": "operator_dashboard",
    "enactive/runtime/client/openpi.py": "protocol_bridge",
    "enactive/data/trajectory/studio/server.py": "dataset_visualizer",
    "enactive/runtime/inference/service.py": "policy_http_host",
    "enactive/runtime/simulator/remote/habitat/service.py": "environment_worker",
    "enactive/runtime/simulator/remote/ue/gateway.py": "environment_worker",
    "enactive/runtime/simulator/ue_bridge.py": "simulator_bridge",
    "scripts/entrypoints/realworld/agx_cobot_rlt_gateway.py": "environment_worker",
    "enactive/runtime/simulator/behavior/client.py": "protocol_bridge",
}

DYNAMIC_IMPORT_OWNERS = {
    "cli/commands/__init__.py": "CLI command registry",
    "enactive/modeling/components/vlm/__init__.py": "VLM backend registry",
    "enactive/modeling/components/vlm/base.py": "VLM backend loader",
    "enactive/modeling/components/vlm/utils.py": "VLM dependency loader",
    "enactive/data/adapters.py": "dataset adapter registry",
    "enactive/data/trajectory/sharded/data_types/__init__.py": "sharded adapter implementations",
    "enactive/modeling/models/common/__init__.py": "lazy public exports",
    "enactive/modeling/models/common/component_factory.py": "model component factory",
    "enactive/modeling/models/common/model_catalog.py": "architecture model and execution capability catalog",
    "enactive/modeling/models/layerwise/components.py": "registered generator component codecs",
    "enactive/modeling/models/common/registry.py": "model registry",
    "enactive/core/prompt/config.py": "prompt module loader",
    "enactive/runtime/simulator/__init__.py": "simulator registry",
    "enactive/runtime/simulator/ovon_worker.py": "OVON native worker loader",
    "enactive/runtime/simulator/hm3d_worker.py": "HM3D native worker loader",
}

TASK_NEUTRAL_CAPABILITY_RESOLVERS = (
    "enactive/core/common/action_chunking.py",
)

_DYNAMIC_IMPORT_CALLS = {
    "__import__",
    "import_module",
    "importlib.import_module",
    "importlib.util.module_from_spec",
    "importlib.util.spec_from_file_location",
    "module_from_spec",
    "spec_from_file_location",
}


def parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def source_loading_sites(path: Path) -> list[tuple[str, int]]:
    """Find source-file imports and import-search mutations independent of project names."""
    tree = parse_python(path)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def resolved(node: ast.AST) -> str:
        name = dotted_name(node)
        head, _, tail = name.partition(".")
        return aliases.get(head, head) + ("." + tail if tail else "")

    sites = []

    def visit(node: ast.AST, scope: tuple[str, ...] = ()) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
        mutation = False
        if isinstance(node, ast.Call):
            name = resolved(node.func)
            mutation = name in {
                "sys.path.insert", "sys.path.append", "sys.path.extend", "sys.path.remove",
                "sys.path.pop", "sys.path.clear", "site.addsitedir", "importlib.util.spec_from_file_location",
            }
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            mutation = any(
                resolved(target.value if isinstance(target, ast.Subscript) else target) == "sys.path"
                for target in targets
            )
        if mutation:
            sites.append((".".join(scope), node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree)
    return sites


def module_name_for_path(path: Path) -> str:
    relative = path.resolve().relative_to(REPO_ROOT)
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_import_from(path: Path, node: ast.ImportFrom) -> tuple[str, ...]:
    if node.level <= 0:
        return (node.module or "",)
    module_name = module_name_for_path(path)
    package = module_name.split(".") if path.name == "__init__.py" else module_name.split(".")[:-1]
    parent_hops = node.level - 1
    if parent_hops > len(package):
        return ()
    base = package[: len(package) - parent_hops]
    if node.module:
        base.extend(node.module.split("."))
        return (".".join(base),)
    return tuple(".".join((*base, alias.name)) for alias in node.names)


def imported_modules(path: Path) -> list[tuple[int, str]]:
    imports: list[tuple[int, str]] = []
    for node in ast.walk(parse_python(path)):
        if isinstance(node, ast.Import):
            imports.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend((node.lineno, module) for module in _resolve_import_from(path, node) if module)
    return imports


def module_matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def listener_primitives(path: Path) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(parse_python(path)):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                name = dotted_name(base)
                if name.rsplit(".", 1)[-1] in {"HTTPServer", "ThreadingHTTPServer"}:
                    result.add(f"class:{name}")
        elif isinstance(node, ast.Call):
            name = dotted_name(node.func)
            tail = name.rsplit(".", 1)[-1]
            if (
                tail in {"FastAPI", "HTTPServer", "ThreadingHTTPServer"}
                or name in {"app.run", "uvicorn.run"}
                or name.endswith(".serve")
            ):
                result.add(f"call:{name}")
    return result


def model_load_primitives(path: Path) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(parse_python(path)):
        if not isinstance(node, ast.Call):
            continue
        name = dotted_name(node.func)
        tail = name.rsplit(".", 1)[-1]
        if tail in {
            "build_enactive_model",
            "load_enactive_model",
            "resolve_enactive_model_class",
        } or tail == "from_pretrained":
            result.add(name)
    return result


def dynamic_import_primitives(path: Path) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(parse_python(path)):
        if isinstance(node, ast.Call):
            name = dotted_name(node.func)
            if name in _DYNAMIC_IMPORT_CALLS:
                result.add(name)
    return result


def _string_dict_keys(path: Path, variable_names: set[str]) -> set[str]:
    result: set[str] = set()
    for node in parse_python(path).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(target, ast.Name) and target.id in variable_names for target in targets):
            continue
        value = node.value
        if isinstance(value, ast.Dict):
            result.update(key.value for key in value.keys if isinstance(key, ast.Constant) and isinstance(key.value, str))
    return result


def _string_collection_values(path: Path, variable_names: set[str]) -> set[str]:
    result: set[str] = set()
    for node in parse_python(path).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(target, ast.Name) and target.id in variable_names for target in targets):
            continue
        value = node.value
        if isinstance(value, ast.Call) and dotted_name(value.func) == "frozenset" and value.args:
            value = value.args[0]
        if isinstance(value, (ast.Set, ast.List, ast.Tuple)):
            result.update(
                item.value
                for item in value.elts
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            )
    return result


def registered_model_names() -> set[str]:
    names = _string_dict_keys(
        REPO_ROOT / "enactive/modeling/models/common/model_catalog.py",
        {"_MODEL_FAMILIES"},
    )
    names.update(
        path.parent.name
        for path in (REPO_ROOT / "enactive/modeling/models").glob("*/model.py")
        if path.parent.name != "common"
    )
    return names


def registered_simulator_names() -> set[str]:
    return _string_dict_keys(
        REPO_ROOT / "enactive/runtime/simulator/__init__.py",
        {"_SIMULATOR_ADAPTERS", "_SIMULATOR_CLIENT_BUILDERS"},
    ) - {"canonical"}


def dataset_source_kinds() -> set[str]:
    return _string_collection_values(
        REPO_ROOT / "enactive/core/config/validation.py",
        {"DATA_SOURCE_KINDS"},
    )


def control_flow_string_literals(path: Path) -> list[tuple[int, str]]:
    tree = parse_python(path)
    parameter_namespace_checks: set[ast.AST] = set()
    if path.resolve() == REPO_ROOT / "enactive/training/sft/diagnostics.py":
        # This existing diagnostic groups named parameters; "generator" here
        # names a weight namespace, not the equally named model architecture.
        # Match only this expression in its owner, never the whole function.
        namespace_test = ast.dump(ast.parse("'generator' in clean", mode="eval").body)
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef) and function.name == "_param_group":
                parameter_namespace_checks.update(
                    statement.test
                    for statement in function.body
                    if isinstance(statement, ast.If) and ast.dump(statement.test) == namespace_test
                )
    result: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if node in parameter_namespace_checks:
            continue
        if isinstance(node, ast.Compare):
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    result.append((node.lineno, child.value))
        elif isinstance(node, ast.MatchValue) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                result.append((node.lineno, node.value.value))
    return result


def mapping_key_string_literals(path: Path) -> list[tuple[int, str]]:
    """Return literal mapping keys read through ``value[key]`` or ``value.get(key)``."""

    result: list[tuple[int, str]] = []
    for node in ast.walk(parse_python(path)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            result.append((node.lineno, node.args[0].value))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            result.append((node.lineno, node.slice.value))
    return result


def python_files(*roots: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for root in roots for path in root.rglob("*.py") if path.is_file()))
