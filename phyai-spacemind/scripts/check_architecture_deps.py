"""Static AST architecture dependency and zero-cycle gate for SpaceMind."""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]

# Canonical layer classification: module prefix -> layer key
LAYER_RULES: Dict[str, Set[str]] = {
    "src.contracts": set(),
    "src.kinematics": {"src.contracts"},
    "src.recording": {"src.contracts"},
    "src.gpu_probe": set(),
    "src.skills": {"src.contracts", "src.kinematics"},
    "src.vlm": {"src.contracts", "src.vlm", "src.prompts"},
    "src.prompts": {"src.contracts", "src.vlm", "src.prompts"},
    "src.core.grounding": {"src.contracts", "src.kinematics", "src.vlm"},
    "src.core.execution": {
        "src.contracts",
        "src.kinematics",
        "src.recording",
        "src.skills",
        "src.vlm",
        "src.core.grounding",
    },
    "src.core.mission": {
        "src.contracts",
        "src.kinematics",
        "src.recording",
        "src.vlm",
        "src.prompts",
        "src.core.grounding",
        "src.core.execution",
    },
    "adapters.registry": {
        "src.contracts",
        "src.kinematics",
        "adapters.spacesim",
        "adapters.libero",
        "adapters.xarm6",
    },
    "adapters.spacesim": {"src.contracts", "src.kinematics", "adapters.spacesim"},
    "adapters.libero": {"src.contracts", "src.kinematics", "adapters.libero"},
    "adapters.xarm6": {"src.contracts", "src.kinematics", "adapters.xarm6"},
    "evals": {
        "src.contracts",
        "src.kinematics",
        "src.recording",
        "src.gpu_probe",
        "src.skills",
        "src.vlm",
        "src.prompts",
        "src.core.grounding",
        "src.core.execution",
        "src.core.mission",
        "adapters.registry",
        "adapters.spacesim",
        "adapters.libero",
        "adapters.xarm6",
        "evals",
    },
    "web": {
        "src.contracts",
        "src.kinematics",
        "src.recording",
        "src.skills",
        "src.vlm",
        "src.prompts",
        "src.core.grounding",
        "src.core.execution",
        "src.core.mission",
        "adapters.registry",
        "adapters.spacesim",
        "adapters.libero",
        "adapters.xarm6",
        "web",
    },
    "tools": {
        "src.contracts",
        "src.kinematics",
        "src.recording",
        "src.gpu_probe",
        "src.vlm",
        "src.prompts",
        "adapters.registry",
        "adapters.spacesim",
        "adapters.libero",
        "adapters.xarm6",
        "tools",
    },
    "training": {"training"},
}

INTERNAL_TOP_LEVELS = {"src", "adapters", "evals", "web", "tools", "training"}
LIGHTWEIGHT_WEB_FORBIDDEN = {
    "adapters",
    "src.core",
    "src.skills",
    "src.vlm",
    "mujoco",
    "libero",
}
FORBIDDEN_SRC_TOKENS = ("spacesim", "_wb_", "SpacesimWorkbench")
STDLIB_NAMES: Set[str] = set(getattr(sys, "stdlib_module_names", ()))


def _module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_of(mod: str) -> Optional[str]:
    if mod in LAYER_RULES:
        return mod
    for prefix in sorted(LAYER_RULES.keys(), key=len, reverse=True):
        if mod == prefix or mod.startswith(prefix + "."):
            return prefix
    return None


def _resolve_relative(
    cur_mod: str, is_pkg: bool, module: Optional[str], level: int
) -> str:
    parts = cur_mod.split(".") if cur_mod else []
    if not is_pkg and parts:
        parts = parts[:-1]
    up = max(0, level - 1)
    base = parts[: len(parts) - up] if up <= len(parts) else []
    if module:
        return ".".join([*base, module]) if base else module
    return ".".join(base)


def _extract_imports(path: Path, cur_mod: str) -> Tuple[List[Tuple[int, str]], ast.AST]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    is_pkg = path.name == "__init__.py"
    imports: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            target = (
                _resolve_relative(cur_mod, is_pkg, node.module, node.level)
                if node.level > 0
                else (node.module or "")
            )
            if target:
                imports.append((node.lineno, target))
                for alias in node.names:
                    if alias.name != "*":
                        imports.append((node.lineno, f"{target}.{alias.name}"))
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                imports.append((node.lineno, node.args[0].value))
    return imports, tree


def _tarjan_sccs(graph: Dict[str, Set[str]]) -> List[List[str]]:
    index = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[List[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sccs


def _collect_files(root: Path, scopes: Sequence[str]) -> List[Path]:
    targets = (
        [root / s for s in scopes]
        if scopes
        else [root / d for d in sorted(INTERNAL_TOP_LEVELS)]
    )
    files: List[Path] = []
    for base in targets:
        if base.is_file() and base.suffix == ".py":
            files.append(base)
        elif base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    return files


def check_repo(root: Path, scopes: Sequence[str] = ()) -> List[str]:
    files = _collect_files(root, scopes)
    mod_set = {_module_name(p, root) for p in files}
    mod_graph: Dict[str, Set[str]] = defaultdict(set)
    pkg_graph: Dict[str, Set[str]] = defaultdict(set)
    errors: List[str] = []

    for path in files:
        mod = _module_name(path, root)
        layer = _layer_of(mod)
        imports, tree = _extract_imports(path, mod)
        rel = path.relative_to(root).as_posix()

        # Check D3: src/ must contain zero simulator-specific tokens
        if mod.startswith("src.") or mod == "src":
            raw_text = path.read_text(encoding="utf-8")
            for tok in FORBIDDEN_SRC_TOKENS:
                if tok in raw_text:
                    errors.append(
                        f"[D3-SRC-PURE] {rel}: forbidden token {tok!r} in generic src/"
                    )

        # Check D3: training/ & src/gpu_probe.py stdlib-only
        stdlib_only = (
            mod == "src.gpu_probe" or mod == "training" or mod.startswith("training.")
        )
        for lineno, target in imports:
            top = target.split(".")[0]
            if (
                stdlib_only
                and top not in STDLIB_NAMES
                and top not in {"__future__", "training"}
            ):
                errors.append(
                    f"[D3-STDLIB] {rel}:{lineno}: non-stdlib import {target!r}"
                )
            if rel in ("web/replay.py", "web/catalog.py"):
                for forb in LIGHTWEIGHT_WEB_FORBIDDEN:
                    if target == forb or target.startswith(forb + "."):
                        errors.append(
                            f"[D3-WEB-LIGHT] {rel}:{lineno}: forbidden import {target!r}"
                        )

            if top not in INTERNAL_TOP_LEVELS:
                continue
            target_layer = _layer_of(target)
            if layer is not None and target_layer is not None and target_layer != layer:
                allowed = LAYER_RULES[layer]
                if target_layer not in allowed:
                    errors.append(
                        f"[D1-LAYER] {rel}:{lineno}: {layer} -> {target_layer} (via {target!r}) is forbidden"
                    )
            if target in mod_set and target != mod:
                mod_graph[mod].add(target)
            if layer and target_layer and target_layer != layer:
                pkg_graph[layer].add(target_layer)

        # Ensure every node appears in graph
        mod_graph.setdefault(mod, set())
        if layer:
            pkg_graph.setdefault(layer, set())

    for scc in _tarjan_sccs(mod_graph):
        errors.append(f"[D2-MOD-SCC] module cycle detected: {' -> '.join(scc)}")
    for scc in _tarjan_sccs(pkg_graph):
        errors.append(f"[D2-PKG-SCC] layer/package cycle detected: {' -> '.join(scc)}")
    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SpaceMind architecture dependency gate."
    )
    parser.add_argument(
        "--scope",
        nargs="*",
        default=[],
        help="Optional relative directories/files to check.",
    )
    args = parser.parse_args(argv)
    errors = check_repo(ROOT, args.scope)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"FAILED: {len(errors)} architecture dependency violation(s).",
            file=sys.stderr,
        )
        return 1
    scope_desc = ", ".join(args.scope) if args.scope else "full repo"
    print(
        f"OK: architecture dependencies clean ({scope_desc}, 0 violations, 0 cycles)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
